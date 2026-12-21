"""An EEG-only E2T student that makes IMU-like features from its EEG features.

The idea comes from Vanajamba and Surendran (2026), "Knowledge-Distilled Conformer for
On-Device Sleep Assessment", Informatics 13:166, Section 3.2.3. There, an EEG-only
student makes fake EOG and EMG features from its EEG features, a loss pulls them toward
the teacher's real features, and the student fuses them with its EEG features.

Here the student is built like `E2TTeacher`, but a hallucinator replaces the IMU
encoder: it makes IMU-like features from the student's own EEG features, one per
velocity time step. The student never receives the IMU, so it can predict MI trials.
The loss that compares the IMU-like features with the teacher's real IMU features can
use only ME trials, because the IMU of the MI trials is not a measured movement.

`hallucination_checks` tests whether the IMU-like features hold more than the timing of
the movement, on the ME test trials.
"""

import numpy as np
import torch
from torch import nn

from mtp.modeling.e2t.controls import other_eeg_sources
from mtp.modeling.e2t.data import make_loader, reconstruct
from mtp.modeling.e2t.models import E2TStudent, architecture
from mtp.modeling.e2t.training import score

HALLUC_HEADS = ("linear", "mlp", "conv")
HALLUC_MI = ("freeze", "train", "freeze_fusion")
IMU_FEATURE_KINDS = ("real", "hallucinated", "timing", "other_trial")


class ImuHallucinator(nn.Module):
    """Make IMU-like features from EEG features, shape (batch, time, model_dim).

    Parameters
    ----------
    model_dim : int
        Number of features in and out.
    dropout : float
        Dropout rate; only the "mlp" head uses it.
    kind : {"linear", "mlp", "conv"}
        "linear": one linear layer at each time step, like the paper's single layer.
        "mlp": two linear layers with an ELU between them. "conv": a convolution over
        time with kernel 9, so each output also sees 4 time steps on each side.
    """

    def __init__(self, model_dim, dropout, kind="linear"):
        super().__init__()
        if kind not in HALLUC_HEADS:
            raise ValueError(f"Unknown hallucinator kind {kind!r}; expected one of {HALLUC_HEADS}")
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(model_dim, model_dim)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(model_dim, model_dim),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(model_dim, model_dim),
            )
        else:
            self.net = nn.Conv1d(model_dim, model_dim, kernel_size=9, padding=4)

    def forward(self, shared):
        """Map EEG features of shape (batch, time, model_dim) to IMU-like features."""
        if self.kind == "conv":
            return self.net(shared.transpose(1, 2)).transpose(1, 2).contiguous()
        return self.net(shared)


class E2THallucStudent(nn.Module):
    """EEG-only E2T student with a hallucinator in place of the teacher's IMU encoder.

    The EEG features of an `E2TStudent` (``eeg_model``) are fused with the IMU-like
    features of the ``hallucinator`` before the Transformer, as in `E2TTeacher`. The
    student has its own fusion, Transformer and regressor.

    Parameters
    ----------
    halluc_head : {"linear", "mlp", "conv"}
        Kind of `ImuHallucinator`.
    halluc_time : bool
        Add the position code of the Transformer (``eeg_model.pos``) to the EEG
        features that the hallucinator receives. It adds no weights. The code gives
        the position within the window, which is the time within the trial only when
        the model receives whole trials.

    The other parameters are those of `E2TStudent`.
    """

    def __init__(
        self,
        n_channels,
        out_dim,
        target_len,
        model_dim=64,
        num_heads=4,
        num_layers=2,
        ff_dim=128,
        dropout=0.2,
        sinc_filters=8,
        sinc_kernel=251,
        halluc_head="linear",
        halluc_time=False,
    ):
        super().__init__()
        self.eeg_model = E2TStudent(
            n_channels=n_channels,
            out_dim=out_dim,
            target_len=target_len,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            sinc_filters=sinc_filters,
            sinc_kernel=sinc_kernel,
        )
        self.hallucinator = ImuHallucinator(model_dim, dropout, kind=halluc_head)
        self.halluc_time = halluc_time
        # The same layout as E2TTeacher.fusion.
        self.fusion = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.LayerNorm(model_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

    @classmethod
    def from_config(cls, cfg, n_channels, out_dim, target_len):
        """Create the model with fresh random weights; see `E2TStudent.from_config`.

        Besides the architecture, it takes the kind of hallucinator and whether it gets
        the time code from `cfg`.
        """
        return cls(
            n_channels,
            out_dim,
            target_len,
            **architecture(cfg),
            halluc_head=cfg.halluc_head,
            halluc_time=cfg.halluc_time,
        )

    @property
    def feature_projector(self):
        """The `E2TStudent.feature_projector` of the EEG part, used by the proposed KD loss."""
        return self.eeg_model.feature_projector

    def freeze_for_mi(self, how="freeze"):
        """Stop training the parts that MI fine-tuning keeps as they were learned on ME.

        MI trials have no measured IMU to train the hallucinator with, so MI training
        could turn it into an ordinary layer; keeping it prevents that.

        Parameters
        ----------
        how : {"freeze", "train", "freeze_fusion"}
            "freeze" keeps the hallucinator, "freeze_fusion" also keeps the fusion, and
            "train" trains every part.

        Returns
        -------
        E2THallucStudent
            The model itself.
        """
        if how not in HALLUC_MI:
            raise ValueError(f"Unknown MI setting {how!r}; expected one of {HALLUC_MI}")
        frozen = {"freeze": [self.hallucinator], "freeze_fusion": [self.hallucinator, self.fusion]}
        for part in frozen.get(how, []):
            part.requires_grad_(False)
        return self

    def forward(self, eeg, return_features=False):
        """Predict velocities from EEG.

        Parameters
        ----------
        eeg : Tensor, shape (batch, channels, time)
        return_features : bool
            Also return the features.

        Returns
        -------
        pred : Tensor, shape (batch, target_len, out_dim)
        features : dict of Tensor
            "shared": EEG features before fusion; "imu_hat": IMU-like features before
            fusion; "contextual": fused features after the Transformer. Only if
            `return_features` is True.
        """
        shared = self.eeg_model.encode_eeg_shared(eeg)
        # The EEG features carry no position code before the Transformer, but the
        # teacher's IMU features depend mostly on the time. The code tells only the
        # position within the window, not the time within the trial.
        imu_hat = self.hallucinator(self.eeg_model.pos(shared) if self.halluc_time else shared)
        fused = self.fusion(torch.cat([shared, imu_hat], dim=-1))
        contextual = self.eeg_model.contextualize(fused)
        pred = self.eeg_model.regressor(contextual)
        if return_features:
            return pred, {"shared": shared, "imu_hat": imu_hat, "contextual": contextual}
        return pred


def teacher_with_imu_features(teacher, eeg, imu_features):
    """Predict with the teacher, given IMU features in place of its features of the IMU.

    With the teacher's own features of the IMU, the prediction is that of
    ``teacher(eeg, imu)``.

    Parameters
    ----------
    teacher : E2TTeacher
    eeg : Tensor, shape (batch, channels, time)
    imu_features : Tensor, shape (batch, target_len, model_dim)

    Returns
    -------
    Tensor, shape (batch, target_len, out_dim)
    """
    shared = teacher.eeg_model.encode_eeg_shared(eeg)
    fused = teacher.fusion(torch.cat([shared, imu_features], dim=-1))
    return teacher.eeg_model.regressor(teacher.eeg_model.contextualize(fused))


def feature_r2(real, fake, timing):
    """Return how well some features match the teacher's features of the real IMU.

    Parameters
    ----------
    real, fake, timing : ndarray, shape (n_windows, window_len, model_dim)
        The teacher's features of the real IMU, the features to judge, and the
        timing-only fake (see `hallucination_checks`).

    Returns
    -------
    r2 : float
        ``1 - SS(real - fake) / SS(real - mean of real)``, with the mean of each feature
        over all windows and time steps, and the sums over all features.
    residual_r2 : float
        ``1 - SS(real - fake) / SS(real - timing)``. It is 0 for the timing-only fake,
        and above 0 only if `fake` holds something about each trial beyond the timing.
    """
    real = np.asarray(real, dtype=np.float64)
    error = np.square(real - fake).sum()
    total = np.square(real - real.mean(axis=(0, 1), keepdims=True)).sum()
    beyond_timing = np.square(real - timing).sum()
    return float(1.0 - error / total), float(1.0 - error / beyond_timing)


@torch.no_grad()
def hallucination_checks(student, teacher, me, split, slices, scaling, batch_size, device, seed=0):
    """Check the IMU-like features of a hallucination student on the ME test trials.

    Each kind of IMU features is judged in two ways: by its R² against the teacher's
    features of the real IMU (`feature_r2`), and by the teacher's scores when the
    teacher is given these features in place of its own (`teacher_with_imu_features`).
    The kinds are:

    - "real": the teacher's features of the trial's own IMU.
    - "hallucinated": the student's IMU-like features, made from the trial's EEG.
    - "timing": the timing-only fake, the mean of the real features of the training
      trials at the same time step of the same window. It knows when the movement
      happens, but nothing about the trial itself.
    - "other_trial": the real features of another test trial.

    A high R² alone shows nothing, because the timing-only fake already reaches one.
    The hallucinated features hold something about each trial only if they beat the
    timing-only fake, that is, if their residual R² is above 0.

    Parameters
    ----------
    student : E2THallucStudent
        After distillation on ME.
    teacher : E2TTeacher
    me : ConditionData
        The scaled ME data.
    split : tuple of ndarray
        Training, validation and test trial indices of ME.
    slices : list of tuple
        Sliding windows from `make_window_slices`.
    scaling : dict
        From `scale_condition_data`; the teacher's predictions are unscaled with it.
    batch_size : int
    device : str
    seed : int
        Seed of the choice of the other trials.

    Returns
    -------
    list of dict
        One row per kind of IMU features: "imu_features", "feature_r2",
        "feature_residual_r2", and the teacher's "teacher_r_mean", "teacher_rmse_mean",
        "teacher_mae_mean" and "teacher_nrmse_mean", as in
        `mtp.modeling.e2t.training.score`.
    """
    student.eval()
    teacher.eval()

    def loader(idx):
        return make_loader(me, idx, slices, batch_size, with_imu=True)

    def features(idx):
        real, fake = [], []
        for eeg, imu, _y in loader(idx):
            eeg, imu = eeg.to(device), imu.to(device)
            _, s = student(eeg, return_features=True)
            _, t, _ = teacher(eeg, imu, return_features=True)
            real.append(t["imu"].cpu().numpy())
            fake.append(s["imu_hat"].cpu().numpy())
        return np.concatenate(real), np.concatenate(fake)

    train_idx, test_idx = split[0], split[2]
    n_windows, n_test = len(slices), len(test_idx)
    train_real, _ = features(train_idx)
    # The windows are in trial-major order, so this averages each window over trials.
    timing = train_real.reshape(len(train_idx), n_windows, *train_real.shape[1:]).mean(axis=0)
    real, fake = features(test_idx)
    other = other_eeg_sources(me.ids[test_idx], "other_trial", np.random.default_rng(seed))
    kinds = {
        "real": real,
        "hallucinated": fake,
        "timing": np.tile(timing, (n_test, 1, 1)),
        "other_trial": real.reshape(n_test, n_windows, *real.shape[1:])[other].reshape(real.shape),
    }

    y_mu, y_sd = scaling["target_mean"], scaling["target_std"]
    true = me.y[test_idx]
    rows = []
    for kind in IMU_FEATURE_KINDS:
        given = kinds[kind]
        r2, residual_r2 = feature_r2(real, given, kinds["timing"])
        windows, start = [], 0
        for eeg, _imu, _y in loader(test_idx):
            part = torch.from_numpy(np.ascontiguousarray(given[start : start + len(eeg)]))
            pred = teacher_with_imu_features(teacher, eeg.to(device), part.to(device))
            windows.append(pred.cpu().numpy())
            start += len(eeg)
        pred = reconstruct(np.concatenate(windows), n_test, slices, true.shape[1]) * y_sd + y_mu
        scores, _ = score(true, pred, me.names, y_sd)
        rows.append(
            {
                "imu_features": kind,
                "feature_r2": r2,
                "feature_residual_r2": residual_r2,
                **{f"teacher_{k}": v for k, v in scores.items()},
            }
        )
    return rows
