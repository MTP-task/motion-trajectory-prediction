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
"""

import torch
from torch import nn

from mtp.modeling.e2t.models import E2TStudent, architecture

HALLUC_HEADS = ("linear", "mlp", "conv")
HALLUC_MI = ("freeze", "train", "freeze_fusion")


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

        Besides the architecture, it takes the kind of hallucinator from `cfg`.
        """
        return cls(
            n_channels, out_dim, target_len, **architecture(cfg), halluc_head=cfg.halluc_head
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
        imu_hat = self.hallucinator(shared)
        fused = self.fusion(torch.cat([shared, imu_hat], dim=-1))
        contextual = self.eeg_model.contextualize(fused)
        pred = self.eeg_model.regressor(contextual)
        if return_features:
            return pred, {"shared": shared, "imu_hat": imu_hat, "contextual": contextual}
        return pred
