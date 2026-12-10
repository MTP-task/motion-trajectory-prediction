"""Data for the E2T experiment: model input, cross-validation splits and sliding windows.

The trials are split first; sliding windows are cut from the trials of each split
afterwards, so the windows of one trial are never in two splits.
"""

from dataclasses import dataclass
import logging

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch.utils.data import DataLoader, Dataset

from mtp.config import EEG_FS, TARGET_LEN, TARGET_STREAMS, TRAJ_FS
from mtp.dataset import (
    build_target_sequence,
    find_data_file,
    load_eeg_and_trajectory,
    load_labels_clean,
)
from mtp.features import make_eeg_input

log = logging.getLogger(__name__)


@dataclass
class ConditionData:
    """All trials of one condition (ME or MI) of one subject.

    Attributes
    ----------
    X : ndarray of float32, shape (n_trials, n_channels, 2560)
        EEG from 0 to 5 s, z-scored per trial and channel and clipped at 8.
    y : ndarray of float32, shape (n_trials, 150, n_outputs)
        Velocities in their original units.
    imu : ndarray of float32, shape (n_trials, 150, 6), or None
        IMU signals; only ME has them.
    ids : ndarray of int64, shape (n_trials,)
        Target index (0 to 3) of each trial.
    names : list of str
        Name of each output.
    y_scaled, imu_scaled : ndarray of float32 or None
        `y` and `imu` after scaling, set by `scale_condition_data`.
    """

    X: np.ndarray
    y: np.ndarray
    imu: np.ndarray | None
    ids: np.ndarray
    names: list[str]
    y_scaled: np.ndarray | None = None
    imu_scaled: np.ndarray | None = None


def build_e2t_targets(cfg, traj, labels):
    """Return the selected target columns, trial class indices and ordered axis names."""
    # The shared target builder has no joint-pair presets, so build all_xyz and select from it.
    stream = cfg.target_stream if cfg.target_stream in TARGET_STREAMS else "all_xyz"
    y, ids, names = build_target_sequence(traj, stream, labels)
    axes = cfg.output_axes
    if axes != names:
        y = np.ascontiguousarray(y[..., [names.index(axis) for axis in axes]])
    return y, ids, axes


def load_condition(cfg, subject, condition) -> ConditionData:
    """Load one condition of one subject and build the model input.

    The EEG is cropped to 0-5 s, z-scored per trial and channel and clipped at 8
    standard deviations, with no filter bank: E2T learns its own filters.

    Parameters
    ----------
    cfg : E2TConfig
    subject : str
    condition : {"ME", "MI"}

    Raises
    ------
    ValueError
        If the files do not match each other or contain non-finite values.
    """
    paths = {
        kind: find_data_file(cfg.data_dir, kind, subject, condition)
        for kind in ("eeg", "trajectory", "labels")
    }
    eeg, traj = load_eeg_and_trajectory(paths["eeg"], paths["trajectory"], condition)
    labels = load_labels_clean(paths["labels"], condition)
    if len(labels) != len(eeg):
        raise ValueError(f"{subject} {condition}: EEG and labels mismatch")
    y, ids, names = build_e2t_targets(cfg, traj, labels)
    if len(y) != len(eeg):
        raise ValueError(f"{subject} {condition}: targets and EEG mismatch")
    imu = None
    if condition == "ME":
        imu = build_target_sequence(traj, "imu", labels)[0]
        if imu.shape != (len(eeg), y.shape[1], 6):
            raise ValueError(f"ME IMU shape is incorrect: {imu.shape}")
    X = make_eeg_input(eeg, use_filterbank=False)[:, 0]
    if y.shape[1] != TARGET_LEN:
        raise ValueError(f"{condition} target time length {y.shape[1]} != {TARGET_LEN}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()) or (
        imu is not None and not np.isfinite(imu).all()
    ):
        raise ValueError(f"{condition} contains non-finite data")
    log.info(
        "[%s] %s: EEG=%s targets=%s IMU=%s",
        subject,
        condition,
        X.shape,
        y.shape,
        None if imu is None else imu.shape,
    )
    return ConditionData(X=X, y=y, imu=imu, ids=ids, names=names)


def cv_split(target_ids, fold, seed=42, n_splits=5):
    """Split the trials of one condition into training, validation and test sets for a fold.

    Stratified k-fold cross-validation selects the test trials, so each trial is tested in
    exactly one fold. 15% of the remaining trials, again stratified, form the
    validation set. With 5 folds that is about 68% training, 12% validation and 20% test.

    Parameters
    ----------
    target_ids : ndarray, shape (n_trials,)
        Target index of each trial.
    fold : int
        Fold number, from 0 to n_splits - 1.
    seed : int
        Random seed of the shuffles.
    n_splits : int
        Number of folds.

    Returns
    -------
    train_idx, val_idx, test_idx : ndarray of int

    Raises
    ------
    ValueError
        If `fold` is out of range or a target has fewer than `n_splits` trials.
    """
    target_ids = np.asarray(target_ids).ravel()
    if not 0 <= fold < n_splits:
        raise ValueError(f"fold must be in 0..{n_splits - 1}; got {fold}")
    counts = np.unique(target_ids, return_counts=True)[1]
    if not len(counts) or counts.min() < n_splits:
        raise ValueError(
            f"Each class must have >= {n_splits} trials for stratified CV; "
            f"class counts are {counts.tolist()}"
        )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    trainval_idx, test_idx = list(skf.split(np.zeros(len(target_ids)), target_ids))[fold]
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.15, random_state=seed, stratify=target_ids[trainval_idx]
    )
    return train_idx, val_idx, test_idx


def safe_std(x, axis):
    """Return the standard deviation along `axis`, at least 1e-6, with dimensions kept."""
    return np.maximum(x.std(axis=axis, keepdims=True), 1e-6)


def scale_condition_data(me, mi, me_split, mi_split, mode):
    """Scale the targets of both conditions and the ME IMU, in place.

    Parameters
    ----------
    me, mi : ConditionData
    me_split, mi_split : tuple of ndarray
        (train, val, test) trial indices of each condition.
    mode : {"mi_train_only", "me_mi_train"}
        Which training trials give the target mean and standard deviation.

    Returns
    -------
    dict
        "target_mean" and "target_std", each of shape (1, 1, n_outputs), and
        "imu_mean" and "imu_std", each of shape (1, 1, 6).
    """
    tr_me, tr_mi = me_split[0], mi_split[0]
    if mode == "mi_train_only":
        y_train = mi.y[tr_mi]
    else:
        y_train = np.concatenate((mi.y[tr_mi], me.y[tr_me]), axis=0)
    y_mu = y_train.mean(axis=(0, 1), keepdims=True)
    y_sd = safe_std(y_train, axis=(0, 1))
    for d in (me, mi):
        d.y_scaled = ((d.y - y_mu) / y_sd).astype(np.float32)
    imu_mu = me.imu[tr_me].mean(axis=(0, 1), keepdims=True)
    imu_sd = safe_std(me.imu[tr_me], axis=(0, 1))
    me.imu_scaled = ((me.imu - imu_mu) / imu_sd).astype(np.float32)
    return {"target_mean": y_mu, "target_std": y_sd, "imu_mean": imu_mu, "imu_std": imu_sd}


def make_window_slices(cfg, eeg_len, target_len):
    """Return where each sliding window starts and ends in the EEG and in the targets.

    Parameters
    ----------
    cfg : E2TConfig
        Gives `whole_epochs`, `window_sec` and `stride_sec`.
    eeg_len, target_len : int
        Number of EEG and velocity samples per trial.

    Returns
    -------
    list of tuple
        (eeg_start, eeg_end, target_start, target_end) of each window, in time order.
        With the defaults: 5 windows of 1536 EEG and 90 velocity samples.

    Raises
    ------
    ValueError
        If the windows do not cover the whole trial.
    """
    if cfg.whole_epochs:
        return [(0, eeg_len, 0, target_len)]
    ewin = round(cfg.window_sec * EEG_FS)
    ywin = round(cfg.window_sec * TRAJ_FS)
    max_start = min((eeg_len - ewin) / EEG_FS, (target_len - ywin) / TRAJ_FS)
    if max_start < -1e-7:
        raise ValueError("Window is longer than available EEG/trajectory time")
    slices = []
    for t0 in np.arange(0, max_start + 1e-8, cfg.stride_sec):
        es, ys = round(t0 * EEG_FS), round(t0 * TRAJ_FS)
        slices.append((es, es + ewin, ys, ys + ywin))
    if not slices or slices[0][2] != 0 or slices[-1][3] != target_len:
        raise ValueError("Sliding window configuration must cover complete target epoch")
    return slices


class TrialWindowDataset(Dataset):
    """Windows of some trials, cut when they are read.

    Items are in trial-major order (all windows of the first trial, then of the next),
    which `reconstruct` relies on.

    Parameters
    ----------
    data : ConditionData
        A condition whose targets have been scaled.
    idx : ndarray of int
        Trials to include.
    slices : list of tuple
        Windows from `make_window_slices`.
    with_imu : bool
        Include the IMU; only possible for ME.
    """

    def __init__(self, data, idx, slices, with_imu=False):
        if with_imu and data.imu is None:
            raise ValueError("IMU can only be supplied from ME trials")
        self.X = torch.from_numpy(data.X)
        self.y = torch.from_numpy(data.y_scaled)
        self.imu = torch.from_numpy(data.imu_scaled) if with_imu else None
        self.idx = np.asarray(idx, dtype=np.int64)
        self.slices = slices

    def __len__(self):
        """Return the number of windows."""
        return len(self.idx) * len(self.slices)

    def __getitem__(self, k):
        """Return (eeg, target), or (eeg, imu, target) with the IMU, of window k."""
        trial = int(self.idx[k // len(self.slices)])
        es, ee, ys, ye = self.slices[k % len(self.slices)]
        eeg = self.X[trial, :, es:ee]
        target = self.y[trial, ys:ye]
        if self.imu is None:
            return eeg, target
        return eeg, self.imu[trial, ys:ye], target


def make_loader(data, idx, slices, batch_size, with_imu=False, shuffle=False):
    """Return a DataLoader over the windows of some trials; see `TrialWindowDataset`."""
    return DataLoader(
        TrialWindowDataset(data, idx, slices, with_imu=with_imu),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
    )


def reconstruct(pred, n_trials, slices, n_steps):
    """Average overlapping window predictions back into whole trials.

    Parameters
    ----------
    pred : ndarray, shape (n_trials * n_windows, window_len, n_outputs)
        Window predictions in trial-major order.
    n_trials : int
    slices : list of tuple
        Windows from `make_window_slices`.
    n_steps : int
        Velocity samples per trial.

    Returns
    -------
    ndarray of float32, shape (n_trials, n_steps, n_outputs)

    Raises
    ------
    ValueError
        If the number of windows is wrong or a time step has no prediction.
    """
    if len(pred) != n_trials * len(slices):
        raise ValueError(f"Expected {n_trials * len(slices)} predicted windows; got {len(pred)}")
    out = np.zeros((n_trials, n_steps, pred.shape[-1]), dtype=np.float64)
    weight = np.zeros((n_trials, n_steps, 1), dtype=np.float64)
    k = 0
    for trial in range(n_trials):
        for _es, _ee, ys, ye in slices:
            out[trial, ys:ye] += pred[k]
            weight[trial, ys:ye] += 1.0
            k += 1
    if (weight <= 0).any():
        raise ValueError("Predictions do not cover full 5s trajectory")
    return (out / weight).astype(np.float32)
