"""Losses of the E2T experiment: the regression loss and the distillation losses."""

import torch
import torch.nn.functional as F

from mtp.modeling.metrics import sequence_corrcoef

KD_MODES = ("feature", "new", "halluc")


def task_loss(y_pred, y, corr_weight=0.10):
    """Return the E2T regression loss: Huber (beta 0.5) plus ``corr_weight * (1 - r)``.

    Parameters
    ----------
    y_pred, y : Tensor, shape (batch, time, n_outputs)
        Predicted and true velocities.
    corr_weight : float
        Weight of the correlation term; 0 or less gives the Huber loss alone.
    """
    huber = F.smooth_l1_loss(y_pred, y, beta=0.5)
    if corr_weight <= 0:
        return huber
    return huber + corr_weight * (1.0 - sequence_corrcoef(y_pred, y))


def temporal_ccc(student, teacher, eps=1e-8):
    """Return the concordance correlation over time, averaged over trials and outputs.

    CCC = 2 cov(s, t) / (var(s) + var(t) + (mean(s) - mean(t))^2). Unlike Pearson's r,
    it drops when the two curves differ in scale or offset.

    Parameters
    ----------
    student, teacher : Tensor, shape (batch, time, n_outputs)
    eps : float
        Lower limit of the denominator.

    Returns
    -------
    Tensor
        A scalar; non-finite values count as 0.
    """
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError(
            f"CCC expects matching (batch, time, outputs): {student.shape}, {teacher.shape}"
        )
    s_mean = student.mean(dim=1, keepdim=True)
    t_mean = teacher.mean(dim=1, keepdim=True)
    s_zero = student - s_mean
    t_zero = teacher - t_mean
    cov = (s_zero * t_zero).mean(dim=1)
    s_var = s_zero.square().mean(dim=1)
    t_var = t_zero.square().mean(dim=1)
    denom = s_var + t_var + (s_mean - t_mean).squeeze(1).square()
    ccc = (2.0 * cov) / denom.clamp_min(eps)
    return ccc.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).mean()


def kd_student_loss(student, teacher, eeg, imu, y, mode, cfg):
    """Return the loss of an EEG-only student distilled from the frozen teacher on ME data.

    ``mode="feature"`` (BLEND-style feature distillation)::

        task_loss(y_s, y) + feature_weight * MSE(contextual_s, contextual_t)
            + traj_weight * Huber(y_s, y_t)

    where contextual_t are the teacher's fused EEG+IMU features after the Transformer.

    ``mode="new"`` (the proposed loss)::

        task_loss(y_s, y, new_task_corr_weight)
            + feature_weight * L1(P(shared_s), shared_t)
            + traj_weight * Huber(y_s, y_t) + temporal_weight * (1 - CCC(y_s, y_t))

    where shared_t are the teacher's EEG-only features before fusion and P is the
    student's `feature_projector`.

    ``mode="halluc"`` (the hallucination student,
    `mtp.modeling.e2t.hallucination.E2THallucStudent`)::

        the "new" loss + halluc_weight * MSE(imu_hat_s, imu_t)

    where imu_hat_s are the student's IMU-like features and imu_t the teacher's
    features of the real IMU. The teacher's outputs never receive gradients.

    Parameters
    ----------
    student : E2TStudent or E2THallucStudent
        An `E2THallucStudent` for mode "halluc".
    teacher : E2TTeacher
    eeg, imu, y : Tensor
        One ME batch.
    mode : {"feature", "new", "halluc"}
    cfg : E2TConfig
        Gives the loss weights.

    Returns
    -------
    loss : Tensor
    components : dict of float
        "supervised", "feature_kd", "trajectory_kd", "temporal_kd", "halluc_kd" (mode
        "halluc" only) and "total".
    """
    if mode not in KD_MODES:
        raise ValueError(f"Unknown KD mode: {mode}")
    student_pred, s = student(eeg, return_features=True)
    with torch.no_grad():
        teacher_pred, t, _ = teacher(eeg, imu, return_features=True)
    # The terms are computed in the same order as in our original script, which fixes
    # the order in which their gradients are summed.
    if mode in ("new", "halluc"):
        supervised = task_loss(student_pred, y, cfg.new_task_corr_weight)
        feat = F.l1_loss(student.feature_projector(s["shared"]), t["shared"])
        trajectory = F.smooth_l1_loss(student_pred, teacher_pred, beta=0.5)
        temporal = 1.0 - temporal_ccc(student_pred, teacher_pred)
    else:
        supervised = task_loss(student_pred, y, cfg.task_corr_weight)
        feat = F.mse_loss(s["contextual"], t["contextual"])
        trajectory = F.smooth_l1_loss(student_pred, teacher_pred, beta=0.5)
        temporal = student_pred.new_zeros(())
    total = (
        supervised
        + cfg.feature_weight * feat
        + cfg.traj_weight * trajectory
        + cfg.temporal_weight * temporal
    )
    components = {
        "supervised": supervised,
        "feature_kd": feat,
        "trajectory_kd": trajectory,
        "temporal_kd": temporal,
    }
    if mode == "halluc":
        halluc = F.mse_loss(s["imu_hat"], t["imu"])
        total = total + cfg.halluc_weight * halluc
        components["halluc_kd"] = halluc
    components["total"] = total
    return total, {k: float(v.detach()) for k, v in components.items()}
