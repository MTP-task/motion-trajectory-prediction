"""Saving the E2T results: test predictions, plots, checkpoints and the CSV tables.

Results go to ``<results_dir>/fold_<k>/<subject>/``: ``summary.csv``,
``axis_metrics.csv``, ``training_history.csv``, ``run_config.json`` (with the code and
library versions from `mtp.provenance`), ``split_indices.npz``, ``SUCCESS.json`` and the folders ``predictions``,
``checkpoints`` and ``plots``. Each fold folder and the results folder also contain tables
that combine all finished subjects and folds. Runs with ``--halluc-kd`` also write
``hallucination.csv``, and the results folder combines these files.
"""

from dataclasses import asdict
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mtp.config import TRAJ_FS
from mtp.modeling.e2t.data import reconstruct
from mtp.modeling.e2t.training import predict, score
from mtp.provenance import provenance

log = logging.getLogger(__name__)

TABLES = ("summary", "axis_metrics", "training_history")


class SubjectResults:
    """Collect and save the results of one subject in one fold.

    Parameters
    ----------
    cfg : E2TConfig
    subject : str
    fold : int
    outdir : Path
        The subject's folder in the fold folder.
    scaling : dict
        Target and IMU scaling from `scale_condition_data`.
    slices : list of tuple
        Sliding windows from `make_window_slices`.
    tracker : WandbTracker, optional
        Also sends the test scores to wandb.

    Attributes
    ----------
    history, summary, axes : list of dict
        Rows of ``training_history.csv``, ``summary.csv`` and ``axis_metrics.csv``.
    hallucination : list of dict
        Rows of ``hallucination.csv``, which is written only if there are any (see
        `mtp.modeling.e2t.hallucination.hallucination_checks`).
    """

    def __init__(self, cfg, subject, fold, outdir, scaling, slices, tracker=None):
        self.cfg = cfg
        self.subject = subject
        self.fold = fold
        self.outdir = Path(outdir)
        self.scaling = scaling
        self.slices = slices
        self.tracker = tracker
        self.history, self.summary, self.axes = [], [], []
        self.hallucination = []

    def evaluate(self, name, model, loader, kind, task, data, test_idx, device):
        """Score a model on the test trials of one condition and save its predictions.

        The window predictions are averaged back into whole trials and unscaled before
        scoring.

        Parameters
        ----------
        name : str
            Model name in the results, such as "B1_MI_only".
        model : E2TStudent or E2TTeacher
        loader : DataLoader
            The test windows, in trial-major order.
        kind : str
            Type of the loader's batches; see `mtp.modeling.e2t.training`.
        task : {"ME", "MI"}
        data : ConditionData
        test_idx : ndarray of int
        device : str

        Returns
        -------
        ndarray, shape (n_test_trials, n_steps, n_outputs)
            The prediction of each test trial, in velocity units.
        """
        y_mu, y_sd = self.scaling["target_mean"], self.scaling["target_std"]
        windows = predict(model, loader, kind, device)
        pred = reconstruct(windows, len(test_idx), self.slices, data.y.shape[1]) * y_sd + y_mu
        true = data.y[test_idx]
        results, axis_rows = score(true, pred, data.names, y_sd)
        row_id = {"subject": self.outdir.name, "model": name, "task": f"{task}_test"}
        self.summary.append({**row_id, **results})
        self.axes.extend({**row_id, **row} for row in axis_rows)
        if self.cfg.predictions:
            dest = self.outdir / "predictions"
            dest.mkdir(exist_ok=True)
            np.savez_compressed(
                dest / f"{name}_{task}_test.npz",
                actual=true,
                predicted=pred,
                axes=np.asarray(data.names),
                trial_indices=test_idx,
            )
        if task == "MI" and self.cfg.plots and self.cfg.plot_trials > 0:
            self._plot(name, true, pred, data.names)
        if self.tracker is not None:
            self.tracker.log_test(name, task, results)
        log.info(
            "  %-25s %s_test: r=%.4f, RMSE=%.4f, MAE=%.4f",
            name,
            task,
            results["r_mean"],
            results["rmse_mean"],
            results["mae_mean"],
        )
        return pred

    def _plot(self, name, true, pred, names):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dest = self.outdir / "plots"
        dest.mkdir(exist_ok=True)
        t = np.arange(true.shape[1]) / TRAJ_FS
        n_axes, ncols = true.shape[-1], 3
        nrows = math.ceil(n_axes / ncols)
        for trial in range(min(self.cfg.plot_trials, len(true))):
            fig, axs = plt.subplots(nrows, ncols, figsize=(13, 2.6 * nrows), sharex=True)
            for i, ax in enumerate(axs.flat):
                if i >= n_axes:
                    ax.axis("off")
                    continue
                ax.plot(t, true[trial, :, i], label="Actual")
                ax.plot(t, pred[trial, :, i], label=name, alpha=0.85)
                ax.set_title(names[i])
                ax.grid(alpha=0.2)
                if i // ncols == nrows - 1:
                    ax.set_xlabel("Time (s)")
            axs.flat[0].legend(fontsize=7)
            fig.suptitle(f"{self.outdir.name} MI test trial #{trial} - {name}")
            fig.tight_layout()
            fig.savefig(dest / f"{name}_MI_trial_{trial}.png", dpi=150)
            plt.close(fig)

    def save_checkpoint(self, name, model, meta, teacher=False):
        """Save a model's weights with the settings and scaling needed to use it again."""
        if not self.cfg.checkpoints:
            return
        dest = self.outdir / "checkpoints"
        dest.mkdir(exist_ok=True)
        torch.save(
            {
                "model_state_dict": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
                "model_name": name,
                "model_class": type(model).__name__,
                "subject": self.subject,
                "requires_imu": teacher,
                "architecture": "E2T SincConv Conv1d Transformer with privileged ME-only IMU",
                "configuration": config_dict(self.cfg),
                **meta,
            },
            dest / f"{name}.pt",
        )

    def save(self, duration_seconds):
        """Write the subject's tables, settings and ``SUCCESS.json``."""
        for row in self.history:
            row["subject"] = self.subject
            row["fold"] = self.fold
        for row in self.summary + self.axes:
            row["fold"] = self.fold
        pd.DataFrame(self.summary).to_csv(self.outdir / "summary.csv", index=False)
        pd.DataFrame(self.axes).to_csv(self.outdir / "axis_metrics.csv", index=False)
        pd.DataFrame(self.history).to_csv(self.outdir / "training_history.csv", index=False)
        halluc_path = self.outdir / "hallucination.csv"
        if self.hallucination:
            ids = {"subject": self.subject, "fold": self.fold}
            pd.DataFrame([ids | row for row in self.hallucination]).to_csv(
                halluc_path, index=False
            )
        else:
            # A file from an earlier run in this folder would not match the other tables.
            halluc_path.unlink(missing_ok=True)
        output_axes = self.cfg.output_axes
        run_config = {
            **config_dict(self.cfg),
            "fold": self.fold,
            "output_axes": output_axes,
            "versions": provenance(),
        }
        (self.outdir / "run_config.json").write_text(
            json.dumps(run_config, indent=2), encoding="utf-8"
        )
        success = {
            "subject": self.subject,
            "fold": self.fold,
            "target_stream": self.cfg.target_stream,
            "output_axes": output_axes,
            "duration_seconds": duration_seconds,
            "models": [row["model"] for row in self.summary],
        }
        (self.outdir / "SUCCESS.json").write_text(json.dumps(success, indent=2), encoding="utf-8")


def config_dict(cfg):
    """Return the settings as a JSON-friendly dict, with folders as text."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}


def check_output_axes(root, output_axes):
    """Require finished runs in the results directory to have the same ordered axes."""
    for marker in sorted(Path(root).glob("fold_*/*/SUCCESS.json")):
        saved = json.loads(marker.read_text(encoding="utf-8")).get("output_axes")
        if saved is None:
            # Runs made before axis selection recorded the order in the metrics table.
            metrics = marker.with_name("axis_metrics.csv")
            if metrics.is_file():
                saved = pd.read_csv(metrics, usecols=["axis"])["axis"].drop_duplicates().tolist()
        if not saved:
            raise ValueError(
                f"Cannot verify the output axes used in {marker.parent}. "
                "Use a separate --results-dir."
            )
        if saved != output_axes:
            raise ValueError(
                f"Existing results in {marker.parent} used output axes {saved}, "
                f"but this run requests {output_axes}. Use a separate --results-dir."
            )


def _finished_tables(subject_dirs, name):
    frames = [pd.read_csv(d / f"{name}.csv") for d in subject_dirs if (d / f"{name}.csv").exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_fold(fold_dir):
    """Combine the tables of the finished subjects of one fold into ``*_all_subjects.csv``."""
    subject_dirs = [p.parent for p in sorted(Path(fold_dir).glob("*/SUCCESS.json"))]
    for name in TABLES:
        _finished_tables(subject_dirs, name).to_csv(
            Path(fold_dir) / f"{name}_all_subjects.csv", index=False
        )


def aggregate_all_folds(root):
    """Combine all finished subjects and folds, with mean and SD over folds.

    Writes ``*_all_folds.csv`` for each table, and ``summary_mean_std_by_subject.csv``
    and ``axis_metrics_mean_std_by_subject.csv`` with the mean, SD and count of each
    metric over folds, per subject, model and test task (and axis). If any subject has
    ``hallucination.csv``, these files are combined into ``hallucination_all_folds.csv``.
    """
    root = Path(root)
    subject_dirs = [p.parent for p in sorted(root.glob("fold_*/*/SUCCESS.json"))]
    halluc = _finished_tables(subject_dirs, "hallucination")
    if not halluc.empty:
        halluc.to_csv(root / "hallucination_all_folds.csv", index=False)
    else:
        (root / "hallucination_all_folds.csv").unlink(missing_ok=True)
    for name in TABLES:
        all_rows = _finished_tables(subject_dirs, name)
        all_rows.to_csv(root / f"{name}_all_folds.csv", index=False)
        if name == "training_history" or all_rows.empty:
            continue
        group_cols = ["subject", "model", "task"]
        metric_cols = ["r_mean", "rmse_mean", "mae_mean", "nrmse_mean"]
        if name == "axis_metrics":
            group_cols.append("axis")
            metric_cols = ["r", "rmse", "mae", "nrmse"]
        aggregations = {
            f"{metric}_{stat}": pd.NamedAgg(column=metric, aggfunc=stat)
            for metric in metric_cols
            for stat in ("mean", "std", "count")
        }
        stats = all_rows.groupby(group_cols, dropna=False).agg(**aggregations).reset_index()
        stats.to_csv(root / f"{name}_mean_std_by_subject.csv", index=False)
