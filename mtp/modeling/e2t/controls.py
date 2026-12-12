"""Control analyses of an E2T run, which show how much of each score needs the EEG.

    python -m mtp.modeling.e2t.controls --results-dir D:/MTP_task/results/e2t_kd_kfold_all_kin

Every trial follows the same reach, rotate and return movement at about the same time
after the go cue, so a prediction that does not use the EEG can already reach a high
Pearson r. For each finished subject and fold, on the same test trials as the models,
this module scores:

- No-EEG baselines, with no model (``eeg`` = "none"):

  - ``mean_trajectory``: every test trial is given the mean velocities of the non-test
    (training and validation) trials.
  - ``class_template``: each test trial is given the mean velocities of the non-test trials
    of the same class (ball). It is given the true class, which the models never are,
    so it is a perfect class decoder that knows nothing else about the trial.
  - ``true_velocities``: the true velocities themselves; only their class accuracy is
    of interest, as the most a prediction can reach.

- The models' saved test predictions (``eeg`` = "own").
- The saved MI models run again with the EEG of other test trials:

  - ``other_trial``: each test trial is given the EEG of another test trial.
  - ``other_class``: each test trial is given the EEG of a test trial of another class.

  If the score drops only slightly, the model's output depends little on the EEG of
  the trial itself, beyond what all trials share, such as the response to the go cue.

Each row has the models' metrics (r, RMSE, MAE and NRMSE, as in ``summary.csv``) and:

- ``residual_r``: r after subtracting the mean trajectory from both the true and the
  predicted velocities. It is 0 when a prediction adds nothing to the mean trajectory.
- ``class_accuracy``: the share of test trials whose prediction is closest to the
  template of their own class; chance is about 0.25. A bias that a model has on every
  trial does not count. See `class_accuracy`.

Writes to ``<results-dir>/controls/``:

- ``per_fold/fold_<k>_<subject>.csv``: the rows of one subject and fold. Subjects and
  folds that already have this file are not computed again (unless ``--redo``).
- ``controls_per_fold.csv``: all of these rows together.
- ``controls_MI.csv``, ``controls_ME.csv``: mean ± SD over subjects, where each subject
  counts once with its mean over folds.
- ``paired_controls_MI.csv``: paired comparisons of each MI model with the mean
  trajectory, and of its own EEG with other trials' EEG.

Only finished subjects and folds (with ``SUCCESS.json``) are used, so this can run
while the experiment is in progress.
"""

import argparse
from dataclasses import fields
import gc
import json
import logging
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd
import torch

from mtp.config import N_TARGETS
from mtp.dataset import find_data_file, load_labels_clean
from mtp.modeling.device import resolve_device
from mtp.modeling.e2t.config import E2TConfig
from mtp.modeling.e2t.data import (
    ConditionData,
    build_e2t_targets,
    load_condition,
    make_loader,
    reconstruct,
    safe_std,
)
from mtp.modeling.e2t.names import ME_MODELS, MI_MODELS
from mtp.modeling.e2t.report import paired_comparison
from mtp.modeling.e2t.training import predict, score

log = logging.getLogger(__name__)

BASELINES = ("mean_trajectory", "class_template", "true_velocities")
EEG_SWAPS = ("other_trial", "other_class")
METRICS = ("r_mean", "residual_r", "class_accuracy", "rmse_mean", "mae_mean", "nrmse_mean")
# A re-run model must give the saved predictions to within this share of each output's
# standard deviation; otherwise it was not rebuilt correctly.
RERUN_TOLERANCE = 1e-3


def load_run_config(subject_dir, data_dir=None):
    """Return the `E2TConfig` and fold of a finished subject folder.

    Parameters
    ----------
    subject_dir : Path
        A ``fold_<k>/<subject>`` folder with ``run_config.json``.
    data_dir : Path, optional
        Use this data folder instead of the one in ``run_config.json``.
    """
    saved = json.loads((Path(subject_dir) / "run_config.json").read_text(encoding="utf-8"))
    names = {f.name for f in fields(E2TConfig)}
    cfg = E2TConfig(**{k: v for k, v in saved.items() if k in names})
    if data_dir is not None:
        cfg.data_dir = Path(data_dir)
    return cfg, int(saved["fold"])


def load_targets(data_dir, subject, condition, target_stream, target_axes=()):
    """Return the velocities, class indices and output names of one condition, without the EEG."""
    traj_path = find_data_file(data_dir, "trajectory", subject, condition)
    # The trajectory file holds a Python dict, which np.save stores with pickle.
    traj = np.load(traj_path, allow_pickle=True).item()
    labels = load_labels_clean(find_data_file(data_dir, "labels", subject, condition), condition)
    cfg = E2TConfig(target_stream=target_stream, target_axes=list(target_axes))
    return build_e2t_targets(cfg, traj, labels)


def class_templates(y, ids, idx):
    """Return the mean velocities of the trials `idx` per class, shape (4, n_steps, n_outputs)."""
    idx = np.asarray(idx)
    return np.stack([y[idx[ids[idx] == c]].mean(axis=0) for c in range(N_TARGETS)])


def class_accuracy(pred, ids, templates, mean, scale):
    """Return the share of trials whose prediction is closest to the template of their class.

    "Closest" means the highest correlation between how the trial's prediction differs
    from the average prediction of all the given trials, and how each template differs
    from the mean trajectory, over all time steps and outputs, with each output divided
    by its standard deviation.

    Differences, not the velocities themselves, so the movement that all trials share
    does not count. The prediction is compared with the average prediction, not with the
    mean trajectory, so a bias that a model has on every trial does not count either: a
    model that predicts too small a movement on every trial would otherwise have every
    trial assigned to the class with the smallest movement. Correlation, not distance,
    so a prediction that is right but too small still counts.

    Parameters
    ----------
    pred : ndarray, shape (n_trials, n_steps, n_outputs)
    ids : ndarray of int, shape (n_trials,)
        True class of each trial.
    templates : ndarray, shape (n_classes, n_steps, n_outputs)
    mean : ndarray, shape (n_steps, n_outputs)
        Mean trajectory.
    scale : ndarray, shape (1, 1, n_outputs)

    Returns
    -------
    float
        NaN if all predictions are the same.
    """

    def unit_rows(x, centre):
        x = ((x - centre) / scale).reshape(len(x), -1)
        x = x - x.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norm > 1e-12, norm, np.inf), norm.ravel() > 1e-12

    pred = np.asarray(pred, dtype=np.float64)
    p, varies = unit_rows(pred, pred.mean(axis=0))
    if not varies.any():
        return float("nan")
    t, _ = unit_rows(np.asarray(templates, dtype=np.float64), mean)
    return float(((p @ t.T).argmax(axis=1) == ids).mean())


def evaluate(true, pred, ids, names, mean, templates, target_std):
    """Return the metrics of one prediction of the test trials; see the module docstring."""
    summary, _ = score(true, pred, names, target_std)
    residual, _ = score(true - mean, pred - mean, names, target_std)
    return {
        **summary,
        "residual_r": residual["r_mean"],
        "class_accuracy": class_accuracy(pred, ids, templates, mean, target_std),
    }


def other_eeg_sources(ids, kind, rng):
    """Choose, for each test trial, the test trial whose EEG it is given.

    Parameters
    ----------
    ids : ndarray of int, shape (n_trials,)
        Class of each test trial.
    kind : {"other_trial", "other_class"}
        "other_trial": a random reordering in which no trial keeps its own EEG.
        "other_class": for each trial, a random trial of another class.
    rng : numpy.random.Generator

    Returns
    -------
    ndarray of int, shape (n_trials,)
        Positions in the test set.
    """
    n = len(ids)
    if kind == "other_trial":
        if n < 2:
            raise ValueError("other_trial needs at least two test trials")
        while True:
            order = rng.permutation(n)
            if not (order == np.arange(n)).any():
                return order
    if kind == "other_class":
        return np.array([rng.choice(np.flatnonzero(ids != ids[i])) for i in range(n)])
    raise ValueError(f"Unknown kind {kind!r}; expected one of {EEG_SWAPS}")


def load_model(path, cfg, n_channels, device):
    """Load a saved E2T student and the scaling it was trained with.

    The student is of the class that its checkpoint names, for example an
    `E2THallucStudent`; see `mtp.modeling.e2t.train.MODEL_CLASSES`.
    """
    from mtp.modeling.e2t.train import MODEL_CLASSES, make_model

    # Our own checkpoints: besides the weights they hold NumPy arrays (the scaling).
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if list(ckpt["output_axes"]) != cfg.output_axes:
        raise ValueError(f"{path} holds different output axes than the run configuration")
    # Checkpoints saved before "model_class" existed hold only E2TStudent MI models.
    cls = MODEL_CLASSES[ckpt.get("model_class", "E2TStudent")]
    model = make_model(cfg, n_channels, len(ckpt["output_axes"]), ckpt["target_len"], cls)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


def predict_trials(model, X, ckpt, n_steps, device, batch_size=64):
    """Predict whole trials from their EEG, in velocity units, as in the experiment.

    Parameters
    ----------
    X : ndarray of float32, shape (n_trials, n_channels, n_samples)
        Model input from `load_condition`.
    ckpt : dict
        The model's checkpoint; gives the windows and the target scaling.
    n_steps : int
        Velocity samples per trial.
    """
    slices = [tuple(int(v) for v in s) for s in ckpt["window_slices"]]
    n_out = len(ckpt["output_axes"])
    data = ConditionData(
        X=np.ascontiguousarray(X),
        y=np.zeros((len(X), n_steps, n_out), dtype=np.float32),
        imu=None,
        ids=np.zeros(len(X), dtype=np.int64),
        names=list(ckpt["output_axes"]),
        y_scaled=np.zeros((len(X), n_steps, n_out), dtype=np.float32),
    )
    loader = make_loader(data, np.arange(len(X)), slices, batch_size)
    windows = predict(model, loader, "mi", device)
    return reconstruct(windows, len(X), slices, n_steps) * ckpt["target_std"] + ckpt["target_mean"]


def training_target_std(cfg, targets, split):
    """Return the SD of each output over the training trials, scaled as in the experiment.

    It is used for the NRMSE and the class accuracy.
    """
    y_train = targets["MI"][0][split["mi_train"]]
    if cfg.target_scaler_mode != "mi_train_only":
        y_train = np.concatenate((y_train, targets["ME"][0][split["me_train"]]), axis=0)
    return safe_std(y_train, axis=(0, 1))


class ControlRows:
    """Collect the rows of the control table of one subject and fold.

    Parameters
    ----------
    subject : str
    fold : int
    target_std : ndarray
        From `training_target_std`.

    Attributes
    ----------
    rows : list of dict
        One row per task, prediction ("source") and EEG ("eeg").
    tasks : dict
        For "MI" and "ME": the true velocities and classes of the test trials, the
        output names, the mean trajectory and the class templates.
    """

    def __init__(self, subject, fold, target_std):
        self.subject = subject
        self.fold = fold
        self.target_std = target_std
        self.rows = []
        self.tasks = {}

    def add(self, task, source, eeg, *preds):
        """Score predictions of the test trials of `task` and add one row.

        With several predictions, the row holds the mean of their metrics.
        """
        true, test_ids, names, mean, templates = self.tasks[task]
        metrics = [
            evaluate(true, p, test_ids, names, mean, templates, self.target_std) for p in preds
        ]
        self.rows.append(
            {
                "subject": self.subject,
                "fold": self.fold,
                "task": task,
                "source": source,
                "eeg": eeg,
            }
            | pd.DataFrame(metrics).mean().to_dict()
        )


def add_no_eeg_and_saved_rows(table, task, targets, split, subject_dir):
    """Add the no-EEG baselines of `task` and the models' saved test predictions."""
    y, ids, names = targets
    key = task.lower()
    test = split[f"{key}_test"]
    nontest = np.concatenate((split[f"{key}_train"], split[f"{key}_val"]))
    mean = y[nontest].mean(axis=0)
    templates = class_templates(y, ids, nontest)
    table.tasks[task] = (y[test], ids[test], names, mean, templates)
    table.add(task, "mean_trajectory", "none", np.broadcast_to(mean, y[test].shape))
    table.add(task, "class_template", "none", templates[ids[test]])
    table.add(task, "true_velocities", "none", y[test])
    for model in MI_MODELS if task == "MI" else ME_MODELS:
        path = subject_dir / "predictions" / f"{model}_{task}_test.npz"
        if not path.exists():
            continue
        saved = np.load(path)
        if not np.array_equal(saved["trial_indices"], test):
            raise ValueError(f"{path} holds other trials than the split's test trials")
        if saved["axes"].tolist() != names:
            raise ValueError(f"{path} holds different output axes than the run configuration")
        table.add(task, model, "own", saved["predicted"])


def add_other_eeg_rows(table, cfg, subject_dir, split, device, repeats, seed):
    """Run the saved MI models again with other trials' EEG, and add their rows.

    Each model is first run on the test trials' own EEG and must reproduce its saved
    predictions to within `RERUN_TOLERANCE`.
    """
    checkpoints = [m for m in MI_MODELS if (subject_dir / "checkpoints" / f"{m}.pt").exists()]
    if not checkpoints:
        return
    subject, fold = table.subject, table.fold
    mi = load_condition(cfg, subject, "MI")
    X_test = mi.X[split["mi_test"]]
    del mi
    gc.collect()
    true, test_ids = table.tasks["MI"][:2]
    rng = np.random.default_rng([seed, fold, zlib.crc32(subject.encode())])
    sources = {
        kind: [other_eeg_sources(test_ids, kind, rng) for _ in range(repeats)]
        for kind in EEG_SWAPS
    }
    for name in checkpoints:
        model, ckpt = load_model(
            subject_dir / "checkpoints" / f"{name}.pt", cfg, X_test.shape[1], device
        )
        own = predict_trials(model, X_test, ckpt, true.shape[1], device)
        saved_path = subject_dir / "predictions" / f"{name}_MI_test.npz"
        if saved_path.exists():
            saved = np.load(saved_path)["predicted"]
            worst = (np.abs(own - saved).max(axis=(0, 1)) / table.target_std.ravel()).max()
            if worst > RERUN_TOLERANCE:
                raise ValueError(
                    f"{subject} fold {fold} {name}: the re-run model differs from its "
                    f"saved predictions by {worst:.2e} standard deviations"
                )
        else:
            # A run with --no-predictions: score the model's own EEG from the re-run.
            table.add("MI", name, "own", own)
        for kind, choices in sources.items():
            preds = [
                predict_trials(model, X_test[order], ckpt, true.shape[1], device)
                for order in choices
            ]
            table.add("MI", name, kind, *preds)
        del model
    del X_test
    gc.collect()


def subject_fold_controls(subject_dir, data_dir=None, device="cpu", repeats=3, seed=0):
    """Compute every control of one finished subject and fold.

    Parameters
    ----------
    subject_dir : Path
        A finished ``fold_<k>/<subject>`` folder.
    data_dir : Path, optional
        Data folder, if not the one in ``run_config.json``.
    device : str
        Where to run the saved models.
    repeats : int
        How many random choices of other trials' EEG to average over.
    seed : int
        Seed of those choices, combined with the subject and fold.

    Returns
    -------
    list of dict
        One row per task, prediction ("source") and EEG ("eeg"); see the module docstring.

    Raises
    ------
    ValueError
        If the saved predictions are not of the saved test trials, or a re-run model
        does not reproduce its saved predictions.
    """
    subject_dir = Path(subject_dir)
    cfg, fold = load_run_config(subject_dir, data_dir)
    subject = subject_dir.name
    split = np.load(subject_dir / "split_indices.npz")
    targets = {
        c: load_targets(cfg.data_dir, subject, c, cfg.target_stream, cfg.target_axes)
        for c in ("ME", "MI")
    }
    table = ControlRows(subject, fold, training_target_std(cfg, targets, split))
    for task in ("MI", "ME"):
        add_no_eeg_and_saved_rows(table, task, targets[task], split, subject_dir)
    add_other_eeg_rows(table, cfg, subject_dir, split, device, repeats, seed)
    return table.rows


def finished_subject_dirs(results_dir):
    """Return the finished ``fold_<k>/<subject>`` folders of a run, in order."""
    return [p.parent for p in sorted(Path(results_dir).glob("fold_*/*/SUCCESS.json"))]


def collect(results_dir, data_dir=None, device="cpu", repeats=3, seed=0, redo=False):
    """Compute the controls of every finished subject and fold that has none yet.

    Returns
    -------
    DataFrame
        All rows, also written to ``controls/controls_per_fold.csv``.
    """
    out = Path(results_dir) / "controls" / "per_fold"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for subject_dir in finished_subject_dirs(results_dir):
        path = out / f"{subject_dir.parent.name}_{subject_dir.name}.csv"
        if redo or not path.exists():
            log.info("Controls of %s %s", subject_dir.parent.name, subject_dir.name)
            rows = subject_fold_controls(subject_dir, data_dir, device, repeats, seed)
            pd.DataFrame(rows).to_csv(path, index=False)
        frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No finished subjects in {results_dir}")
    per_fold = pd.concat(frames, ignore_index=True)
    per_fold.to_csv(out.parent / "controls_per_fold.csv", index=False)
    return per_fold


def subject_means(per_fold, task):
    """Average each subject's rows of one task over its folds."""
    df = per_fold[per_fold["task"] == task]
    grouped = df.groupby(["subject", "source", "eeg"], sort=False)
    means = grouped[list(METRICS)].mean()
    means["n_folds"] = grouped["fold"].nunique()
    return means.reset_index()


def summary_table(per_fold, task):
    """Return mean ± SD over subjects of each prediction's metrics for one task.

    The rows are the baselines first, then each model with its own EEG followed by
    other trials' EEG.
    """
    means = subject_means(per_fold, task)
    sources = [*BASELINES, *(MI_MODELS if task == "MI" else ME_MODELS)]
    eegs = ["none", "own", *EEG_SWAPS]

    def order(key):
        source, eeg = key
        return (sources.index(source) if source in sources else len(sources), eegs.index(eeg))

    rows = []
    groups = dict(list(means.groupby(["source", "eeg"], sort=False)))
    for source, eeg in sorted(groups, key=order):
        s = groups[(source, eeg)]
        row = {"source": source, "eeg": eeg, "n_subjects": len(s)}
        for metric in METRICS:
            row[metric] = s[metric].mean()
            row[f"{metric}_sd"] = s[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_controls(per_fold, task="MI"):
    """Compare each model's r with the mean trajectory, and its own EEG with other trials'."""
    means = subject_means(per_fold, task)
    means["name"] = means["source"] + " | " + means["eeg"]
    wide = means.pivot_table(index="subject", columns="name", values="r_mean")
    models = MI_MODELS if task == "MI" else ME_MODELS
    pairs = [(f"{m} | own", "mean_trajectory | none") for m in models]
    pairs += [(f"{m} | own", f"{m} | {kind}") for m in models for kind in EEG_SWAPS]
    rows = []
    for a, b in pairs:
        if a not in wide or b not in wide:
            continue
        both = wide[[a, b]].dropna()
        if len(both) < 2:
            continue
        rows.append({"comparison": f"{a} vs {b}", **paired_comparison(both[a], both[b])})
    columns = ["comparison", "mean_diff", "ci_low", "ci_high", "p", "improved", "n"]
    return pd.DataFrame(rows, columns=columns)


def make_controls(results_dir, data_dir=None, device="cpu", repeats=3, seed=0, redo=False):
    """Compute the controls and write every table to ``<results_dir>/controls/``.

    Returns
    -------
    Path
        The controls folder.
    """
    per_fold = collect(results_dir, data_dir, device, repeats, seed, redo)
    out = Path(results_dir) / "controls"
    for task in ("MI", "ME"):
        summary_table(per_fold, task).to_csv(out / f"controls_{task}.csv", index=False)
    paired_controls(per_fold).to_csv(out / "paired_controls_MI.csv", index=False)
    return out


def main(argv=None):
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results-dir", type=Path, required=True, help="results folder of a run")
    parser.add_argument(
        "--data-dir", type=Path, help="data folder (default: the one the run used)"
    )
    parser.add_argument("--device", default="auto", help="cpu, cuda or auto (default: auto)")
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="random choices of other trials' EEG to average over (default: 3)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of those choices")
    parser.add_argument(
        "--torch-threads", type=int, default=0, help="CPU threads for PyTorch (default: all)"
    )
    parser.add_argument(
        "--redo", action="store_true", help="compute again subjects and folds already done"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr
    )
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    out = make_controls(
        args.results_dir,
        args.data_dir,
        resolve_device(args.device),
        args.repeats,
        args.seed,
        args.redo,
    )
    columns = [
        "source",
        "eeg",
        "n_subjects",
        "r_mean",
        "r_mean_sd",
        "residual_r",
        "class_accuracy",
    ]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for task in ("MI", "ME"):
            table = pd.read_csv(out / f"controls_{task}.csv")
            print(f"\n== {task}\n" + table[columns].to_string(index=False))
        paired = pd.read_csv(out / "paired_controls_MI.csv")
        if not paired.empty:
            print("\n== paired MI\n" + paired.to_string(index=False))
    print(f"\nControls written to {out}")


if __name__ == "__main__":
    main()
