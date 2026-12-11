"""Training loop, prediction and scoring for the E2T experiment.

Every training stage has a kind, which says what a batch holds and what the model sees:

- "mi": MI batches (eeg, y); EEG-only model.
- "me_control": ME batches (eeg, imu, y); EEG-only model, the IMU is ignored.
- "teacher": ME batches; the teacher sees EEG and IMU.
- "kd": ME batches; an EEG-only student learns from the labels and the frozen teacher.

The loop follows our original script exactly, including a second pass over the
validation set each epoch to compute the validation correlation, because changing the
number of passes would change the random numbers drawn and so the results.
"""

import logging

import numpy as np
import torch
from torch import nn

from mtp.modeling.e2t.losses import kd_student_loss, task_loss

log = logging.getLogger(__name__)

KINDS = ("mi", "me_control", "teacher", "kd")


def batch_loss(model, batch, kind, cfg, teacher=None, mode=None):
    """Compute the loss of one batch.

    Parameters
    ----------
    model : E2TStudent, E2THallucStudent or E2TTeacher
    batch : tuple of Tensor
        (eeg, y) for kind "mi", otherwise (eeg, imu, y).
    kind : {"mi", "me_control", "teacher", "kd"}
    cfg : E2TConfig
    teacher : E2TTeacher, optional
        Frozen teacher; needed for kind "kd".
    mode : {"feature", "new", "halluc"}, optional
        KD loss for kind "kd".

    Returns
    -------
    loss : Tensor
    components : dict of float
        The total loss and its parts, as logged in the training history.
    """
    if kind == "mi":
        eeg, y = batch
        loss = task_loss(model(eeg), y, cfg.task_corr_weight)
        return loss, {"total": float(loss.detach()), "supervised": float(loss.detach())}
    eeg, imu, y = batch
    if kind == "teacher":
        pred, _features, aux = model(
            eeg, imu, return_features=True, compute_aux=cfg.teacher_eeg_aux_weight > 0
        )
        supervised = task_loss(pred, y, cfg.task_corr_weight)
        aux_loss = (
            task_loss(aux, y, cfg.task_corr_weight)
            if aux is not None
            else supervised.new_zeros(())
        )
        loss = supervised + cfg.teacher_eeg_aux_weight * aux_loss
        return loss, {
            "total": float(loss.detach()),
            "supervised": float(supervised.detach()),
            "teacher_eeg_aux": float(aux_loss.detach()),
        }
    if kind == "me_control":
        loss = task_loss(model(eeg), y, cfg.task_corr_weight)
        return loss, {"total": float(loss.detach()), "supervised": float(loss.detach())}
    if kind == "kd":
        if teacher is None:
            raise ValueError("KD requires a trained teacher")
        return kd_student_loss(model, teacher, eeg, imu, y, mode, cfg)
    raise ValueError(f"Unknown kind {kind!r}; expected one of {KINDS}")


@torch.no_grad()
def predict(model, loader, kind, device):
    """Return the predictions for every window of a loader, in order.

    Returns
    -------
    ndarray of float32, shape (n_windows, window_len, n_outputs)
    """
    preds, _targets = _predict_with_targets(model, loader, kind, device)
    return preds


@torch.no_grad()
def _predict_with_targets(model, loader, kind, device):
    model.eval()
    preds, targets = [], []
    for batch in loader:
        b = tuple(v.to(device) for v in batch)
        if kind == "teacher":
            eeg, imu, y = b
            pred = model(eeg, imu)
        elif kind in ("me_control", "kd"):
            eeg, _imu, y = b
            pred = model(eeg)
        else:
            eeg, y = b
            pred = model(eeg)
        preds.append(pred.cpu().numpy())
        targets.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(targets)


def mean_window_r(model, loader, kind, device):
    """Return the Pearson r per output over all windows of a loader, averaged over outputs.

    Outputs that are constant in the targets or the predictions count as r = 0.
    """
    pred, y = _predict_with_targets(model, loader, kind, device)
    pred = pred.reshape(-1, pred.shape[-1])
    y = y.reshape(-1, y.shape[-1])
    r = []
    for i in range(y.shape[-1]):
        if y[:, i].std() < 1e-9 or pred[:, i].std() < 1e-9:
            r.append(0.0)
        else:
            r.append(float(np.corrcoef(y[:, i], pred[:, i])[0, 1]))
    return float(np.nanmean(r))


def _run_phase(model, loader, kind, cfg, device, teacher, mode, optimizer=None):
    """Make one pass over a loader, training if an optimizer is given; return mean components."""
    training = optimizer is not None
    model.train(training)
    count, sums = 0, {}
    for batch in loader:
        b = tuple(v.to(device) for v in batch)
        with torch.set_grad_enabled(training):
            loss, components = batch_loss(model, b, kind, cfg, teacher=teacher, mode=mode)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        n = int(b[0].shape[0])
        count += n
        for k, v in components.items():
            sums[k] = sums.get(k, 0.0) + v * n
    if not count:
        raise ValueError("empty loader")
    return {k: v / count for k, v in sums.items()}


def train(
    stage,
    model,
    train_loader,
    val_loader,
    cfg,
    device,
    history,
    *,
    kind,
    epochs,
    lr,
    teacher=None,
    mode=None,
    log_epoch=None,
):
    """Train a model for one stage and keep the weights of its best epoch.

    AdamW with gradient clipping at norm 5; the learning rate halves after 4 epochs
    without a lower validation loss. The best epoch is chosen by
    ``cfg.checkpoint_monitor``, and training stops after ``cfg.patience`` epochs
    without a better one.

    Parameters
    ----------
    stage : str
        Stage name in the logs and the training history.
    model : E2TStudent, E2THallucStudent or E2TTeacher
        Trained in place.
    train_loader, val_loader : DataLoader
    cfg : E2TConfig
    device : str
    history : list of dict
        One row per epoch is appended.
    kind : {"mi", "me_control", "teacher", "kd"}
    epochs : int
        Maximum number of epochs.
    lr : float
        Learning rate.
    teacher : E2TTeacher, optional
        Frozen teacher for kind "kd".
    mode : {"feature", "new", "halluc"}, optional
        KD loss for kind "kd".
    log_epoch : callable, optional
        Called with each new history row, for example to send it to wandb.

    Returns
    -------
    nn.Module
        The model, with the weights of its best epoch.
    """
    model = model.to(device)
    if teacher is not None:
        teacher = teacher.to(device).eval()
        teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    best, best_state, stale = -float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        averages = {
            "train": _run_phase(model, train_loader, kind, cfg, device, teacher, mode, optimizer),
            "val": _run_phase(model, val_loader, kind, cfg, device, teacher, mode),
        }
        scheduler.step(averages["val"]["total"])
        val_r = mean_window_r(model, val_loader, kind, device)
        row = {"stage": stage, "kd_mode": mode or "none", "epoch": epoch, "val_r_mean": val_r}
        for phase in ("train", "val"):
            row.update({f"{phase}_{k}": v for k, v in averages[phase].items()})
        history.append(row)
        if log_epoch is not None:
            log_epoch(row)

        score = {
            "val_loss": -averages["val"]["total"],
            "val_task": -averages["val"]["supervised"],
            "val_r_mean": val_r,
        }[cfg.checkpoint_monitor]
        if score > best + 1e-8:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % cfg.log_every == 0 or epoch == epochs or stale >= cfg.patience:
            log.info(
                "[%-25s] epoch=%03d train=%.4f val=%.4f val_r=%.4f",
                stage,
                epoch,
                averages["train"]["total"],
                averages["val"]["total"],
                val_r,
            )
        if stale >= cfg.patience:
            log.info("[%s] early stopping at epoch %d", stage, epoch)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def score(y, pred, names, target_std):
    """Score predicted velocities against the true ones, over all trials and time steps.

    Parameters
    ----------
    y, pred : ndarray, shape (n_trials, n_steps, n_outputs)
        True and predicted velocities in their original units.
    names : list of str
        Name of each output.
    target_std : ndarray, shape (1, 1, n_outputs)
        Standard deviation used to scale the targets; NRMSE = RMSE / target_std.

    Returns
    -------
    summary : dict of float
        "r_mean", "rmse_mean", "mae_mean" and "nrmse_mean", averaged over the outputs.
    axis_rows : list of dict
        One row per output with "axis", "r", "rmse", "mae" and "nrmse".
    """
    flat = y.reshape(-1, y.shape[-1])
    out = pred.reshape(-1, pred.shape[-1])
    rmse = np.sqrt(np.mean((flat - out) ** 2, axis=0))
    mae = np.mean(np.abs(flat - out), axis=0)
    r = []
    for i in range(flat.shape[1]):
        if flat[:, i].std() < 1e-9 or out[:, i].std() < 1e-9:
            ri = 0.0
        else:
            ri = float(np.corrcoef(flat[:, i], out[:, i])[0, 1])
        r.append(ri if np.isfinite(ri) else 0.0)
    nrmse = rmse / target_std.reshape(-1)
    summary = {
        "r_mean": float(np.mean(r)),
        "rmse_mean": float(np.mean(rmse)),
        "mae_mean": float(np.mean(mae)),
        "nrmse_mean": float(np.mean(nrmse)),
    }
    axis_rows = [
        {"axis": name, "r": float(ri), "rmse": float(er), "mae": float(ea), "nrmse": float(en)}
        for name, ri, er, ea, en in zip(names, r, rmse, mae, nrmse)
    ]
    return summary, axis_rows
