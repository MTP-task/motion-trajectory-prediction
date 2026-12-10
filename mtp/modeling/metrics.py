"""Scores shared by every experiment: Pearson r, RMSE and MAE of predicted velocities."""

import numpy as np
import torch


def sequence_corrcoef(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8):
    """Return the Pearson correlation per output dimension, averaged over the dimensions.

    All trials and time steps are pooled before the correlation is computed.

    Parameters
    ----------
    y_pred, y_true : Tensor, shape (batch, n_times, n_outputs)
        Predicted and true velocities.
    eps : float
        Keeps the division stable when a signal is constant.

    Returns
    -------
    Tensor
        A scalar.
    """
    yp = y_pred.reshape(-1, y_pred.shape[-1])
    yt = y_true.reshape(-1, y_true.shape[-1])
    yp = yp - yp.mean(dim=0, keepdim=True)
    yt = yt - yt.mean(dim=0, keepdim=True)
    num = (yp * yt).sum(dim=0)
    den = torch.sqrt((yp**2).sum(dim=0) * (yt**2).sum(dim=0) + eps)
    return (num / (den + eps)).mean()


def compute_metrics_np(y_true: np.ndarray, y_pred: np.ndarray, dim_names: list[str]):
    """Score predicted velocities against the true ones.

    For each output dimension, all trials and time steps are pooled before computing the
    Pearson correlation r, the RMSE and the MAE. A dimension that is constant in either
    array is given r = 0.

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (n_trials, n_times, n_outputs)
        True and predicted velocities, in their original units.
    dim_names : list of str
        Name of each output dimension, such as "wrist_Vx".

    Returns
    -------
    dict of float
        ``r_mean``, ``rmse_mean`` and ``mae_mean`` (averaged over the dimensions), and
        ``r_<name>``, ``rmse_<name>`` and ``mae_<name>`` for each dimension.
    """
    yt = y_true.reshape(-1, y_true.shape[-1])
    yp = y_pred.reshape(-1, y_pred.shape[-1])

    rmse = np.sqrt(np.mean((yt - yp) ** 2, axis=0))
    mae = np.mean(np.abs(yt - yp), axis=0)

    r_list = []
    for d in range(yt.shape[1]):
        if np.std(yt[:, d]) < 1e-9 or np.std(yp[:, d]) < 1e-9:
            r = 0.0
        else:
            r = float(np.corrcoef(yt[:, d], yp[:, d])[0, 1])
        r_list.append(r)

    metrics = {
        "r_mean": float(np.mean(r_list)),
        "rmse_mean": float(np.mean(rmse)),
        "mae_mean": float(np.mean(mae)),
    }

    for name, r, e, a in zip(dim_names, r_list, rmse, mae):
        metrics[f"r_{name}"] = float(r)
        metrics[f"rmse_{name}"] = float(e)
        metrics[f"mae_{name}"] = float(a)

    return metrics
