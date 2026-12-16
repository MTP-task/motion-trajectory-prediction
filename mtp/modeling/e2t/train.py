"""Run the E2T knowledge-distillation experiment with k-fold cross-validation.

Examples, run from the repository root:

    python -m mtp.modeling.e2t.train --subject s013 --folds 0
    python -m mtp.modeling.e2t.train --subject s013 --target-stream elbow_wrist --target-axes wrist_Vz elbow_Vx --results-dir reports/e2t_two_axes
    python -m mtp.modeling.e2t.train --subject all --skip-existing
    python -m mtp.modeling.e2t.train --subject s008 s009 --me-epochs 80 --mi-epochs 80

For every fold and subject, these models are trained and tested (model names as in
the results):

    B1_MI_only            E2T trained on MI EEG only
    ME_EEG_only_control   E2T trained on ME EEG (tested on ME) ...
    B2_ME_EEG_to_MI       ... then fine-tuned and tested on MI
    ME_EEG_IMU_teacher    teacher trained on ME EEG + IMU (tested on ME)
    ME_KD_feature         EEG-only student distilled from the teacher on ME (feature KD) ...
    Feature_KD_to_MI      ... then fine-tuned and tested on MI
    ME_KD_new             EEG-only student distilled with the proposed three-term loss ...
    New_KD_to_MI          ... then fine-tuned and tested on MI

With --halluc-kd, the hallucination student (`mtp.modeling.e2t.hallucination`) is also
trained, after the others:

    ME_KD_halluc          EEG-only student that makes IMU-like features, distilled with
                          the proposed loss plus a term on these features ...
    Halluc_KD_to_MI       ... then fine-tuned and tested on MI

Only the teacher sees the IMU, and only on ME trials; no MI model ever receives an IMU
signal. Every student starts from the same initial weights.

The code was developed from our script run_e2t_kd_all_subjects_kfold.py and gives the
same results on the same data. Results go to <results-dir>/fold_<k>/<subject>/ (see
`mtp.modeling.e2t.results`), with a log of each subject and fold next to its tables.
The folds run one after the other, each over all subjects. A subject that fails is
logged and the others continue; the exit code is 1 if any failed.
"""

import argparse
import gc
import logging
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

from mtp.config import add_config_arguments, config_from_args
from mtp.dataset import list_subjects
from mtp.modeling.device import resolve_device
from mtp.modeling.e2t import data as e2t_data
from mtp.modeling.e2t import names
from mtp.modeling.e2t.config import E2TConfig
from mtp.modeling.e2t.hallucination import E2THallucStudent, hallucination_checks
from mtp.modeling.e2t.losses import KD_MODES
from mtp.modeling.e2t.models import E2TStudent, E2TTeacher
from mtp.modeling.e2t.results import (
    SubjectResults,
    aggregate_all_folds,
    aggregate_fold,
    check_output_axes,
)
from mtp.modeling.e2t.tracking import WandbTracker
from mtp.modeling.e2t.training import train

log = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATEFMT = "%H:%M:%S"

# Offsets added to --seed. Every training stage sets the seed again before it starts, so
# it begins from the same random state whichever other models are trained. The values
# are those of our original script.
SEED_STUDENT_INIT = 100  # the initial weights that every student starts from
SEED_ME_STAGE = 200  # ME training of the EEG-only control and of the teacher
SEED_KD_STAGE = 300  # ME distillation of the students
SEED_MI_STAGE = 500  # MI training and MI fine-tuning


def set_seed(seed):
    """Seed Python, NumPy and PyTorch, and make cuDNN pick deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clean_memory():
    """Free unused memory, including the GPU cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Every E2T model class, by the name that a checkpoint saves as "model_class".
MODEL_CLASSES = {cls.__name__: cls for cls in (E2TStudent, E2TTeacher, E2THallucStudent)}


def make_model(cfg, n_channels, out_dim, target_len, cls=E2TStudent):
    """Create a `cls` model with fresh random weights; see `E2TStudent.from_config`.

    `cls` is one of the classes in `MODEL_CLASSES`.
    """
    return cls.from_config(cfg, n_channels, out_dim, target_len)


class SubjectRun:
    """The data, loaders and results of one subject in one fold, shared by every model.

    Creating it loads the ME and MI data, splits the trials for the fold (saved in
    ``split_indices.npz``), scales the targets and the IMU with the training trials,
    makes the loaders and draws the initial weights that every student starts from.
    Only the ME loaders carry the IMU, for the teacher.

    Parameters
    ----------
    cfg : E2TConfig
    subject : str
    fold : int
    outdir : Path
        The subject's folder in the fold folder.
    device : str
    tracker : WandbTracker, optional
        Also sends every epoch and the test scores to wandb.

    Attributes
    ----------
    me, mi : ConditionData
        The scaled data of each condition.
    me_split, mi_split : tuple of ndarray
        Training, validation and test trial indices of each condition.
    results : SubjectResults
    meta : dict
        Settings saved with every checkpoint.
    """

    def __init__(self, cfg, subject, fold, outdir, device, tracker=None):
        self.cfg = cfg
        self.device = device
        self.tracker = tracker
        me = self.me = e2t_data.load_condition(cfg, subject, "ME")
        mi = self.mi = e2t_data.load_condition(cfg, subject, "MI")
        if me.X.shape[1] != mi.X.shape[1] or me.names != mi.names:
            raise ValueError("ME and MI EEG channel/target definitions differ")
        self.me_split = e2t_data.cv_split(me.ids, fold=fold, seed=cfg.seed, n_splits=cfg.n_folds)
        self.mi_split = e2t_data.cv_split(mi.ids, fold=fold, seed=cfg.seed, n_splits=cfg.n_folds)
        tr_me, va_me, te_me = self.me_split
        tr_mi, va_mi, te_mi = self.mi_split
        np.savez_compressed(
            outdir / "split_indices.npz",
            me_train=tr_me,
            me_val=va_me,
            me_test=te_me,
            mi_train=tr_mi,
            mi_val=va_mi,
            mi_test=te_mi,
        )

        scaling = e2t_data.scale_condition_data(
            me, mi, self.me_split, self.mi_split, cfg.target_scaler_mode
        )
        slices = e2t_data.make_window_slices(cfg, me.X.shape[-1], me.y.shape[1])
        if mi.X.shape[-1] != me.X.shape[-1] or mi.y.shape[1] != me.y.shape[1]:
            raise ValueError("ME / MI epoch time lengths do not match")
        self.n_channels, self.out_dim = me.X.shape[1], me.y.shape[-1]
        self.target_len = slices[0][3] - slices[0][2]
        log.info(
            "[%s fold %d] splits ME=%s, MI=%s, windows/trial=%d, output dimensions=%d",
            subject,
            fold,
            [len(q) for q in self.me_split],
            [len(q) for q in self.mi_split],
            len(slices),
            self.out_dim,
        )

        def loader(data, idx, imu=False, shuffle=False):
            return e2t_data.make_loader(data, idx, slices, cfg.batch_size, imu, shuffle)

        # (training, validation, test) loaders of each condition.
        self.loaders = {
            "ME": (
                loader(me, tr_me, imu=True, shuffle=True),
                loader(me, va_me, imu=True),
                loader(me, te_me, imu=True),
            ),
            "MI": (loader(mi, tr_mi, shuffle=True), loader(mi, va_mi), loader(mi, te_mi)),
        }

        self.results = SubjectResults(cfg, subject, fold, outdir, scaling, slices, tracker)
        self.meta = {
            "fold": fold,
            "n_folds": cfg.n_folds,
            "target_stream": cfg.target_stream,
            "output_axes": me.names,
            "target_len": self.target_len,
            **scaling,
            "window_slices": slices,
            "me_test_indices": te_me,
            "mi_test_indices": te_mi,
            "no_imu_inference": True,
            "teacher_shared_feature": "EEG_pre_fusion",
            "feature_comparator": "post_fusion_teacher_Transformer_vs_student_Transformer",
        }

        set_seed(cfg.seed + SEED_STUDENT_INIT)
        self.student_init = {
            k: v.detach().cpu().clone() for k, v in self.make_model().state_dict().items()
        }

    def make_model(self, cls=E2TStudent):
        """Create a `cls` model with fresh random weights; see `make_model`."""
        return make_model(self.cfg, self.n_channels, self.out_dim, self.target_len, cls)

    def new_student(self):
        """Return an EEG-only student with the initial weights that every student shares."""
        model = self.make_model()
        model.load_state_dict(self.student_init)
        return model

    def new_halluc_student(self):
        """Return a hallucination student whose EEG part has the shared initial weights.

        Only its hallucinator and fusion get fresh random weights.
        """
        model = self.make_model(E2THallucStudent)
        model.eeg_model.load_state_dict(self.student_init)
        return model

    def fit(self, stage, model, condition, kind, teacher=None, mode=None):
        """Train `model` on the training trials of `condition` ("ME" or "MI").

        `stage` names the stage in ``training_history.csv``; `kind`, `teacher` and
        `mode` are passed to `mtp.modeling.e2t.training.train`.
        """
        cfg = self.cfg
        train_dl, val_dl, _ = self.loaders[condition]
        epochs, lr = (
            (cfg.me_epochs, cfg.me_lr) if condition == "ME" else (cfg.mi_epochs, cfg.mi_lr)
        )
        return train(
            stage,
            model,
            train_dl,
            val_dl,
            cfg,
            self.device,
            self.results.history,
            kind=kind,
            epochs=epochs,
            lr=lr,
            teacher=teacher,
            mode=mode,
            log_epoch=self.tracker.log_epoch if self.tracker is not None else None,
        )

    def test(self, name, model, condition, kind):
        """Score `model` on the test trials of `condition` and save its predictions."""
        data, split = (self.me, self.me_split) if condition == "ME" else (self.mi, self.mi_split)
        test_dl = self.loaders[condition][2]
        self.results.evaluate(name, model, test_dl, kind, condition, data, split[2], self.device)

    def check_hallucination(self, student, teacher):
        """Add the hallucination checks of `student` on the ME test trials to the results.

        See `mtp.modeling.e2t.hallucination.hallucination_checks`.
        """
        rows = hallucination_checks(
            student,
            teacher,
            self.me,
            self.me_split,
            self.results.slices,
            self.results.scaling,
            self.cfg.batch_size,
            self.device,
            seed=self.cfg.seed,
        )
        self.results.hallucination.extend(rows)
        for row in rows:
            log.info(
                "  hallucination %-12s feature R2=%.4f, residual R2=%.4f, teacher r=%.4f",
                row["imu_features"],
                row["feature_r2"],
                row["feature_residual_r2"],
                row["teacher_r_mean"],
            )

    def save_checkpoint(self, name, model, teacher=False):
        """Save the weights of `model` with `meta`."""
        self.results.save_checkpoint(name, model, self.meta, teacher=teacher)


def train_b1(run):
    """B1: train a student on MI only."""
    set_seed(run.cfg.seed + SEED_MI_STAGE)
    model = run.fit("B1 MI-only", run.new_student(), "MI", "mi")
    run.test(names.B1_MI_ONLY, model, "MI", "mi")
    run.save_checkpoint(names.B1_MI_ONLY, model)
    del model
    clean_memory()


def train_b2(run):
    """B2: train a student on ME EEG (the EEG-only control), then fine-tune it on MI."""
    set_seed(run.cfg.seed + SEED_ME_STAGE)
    model = run.fit("B2 ME EEG-only", run.new_student(), "ME", "me_control")
    run.test(names.ME_EEG_ONLY, model, "ME", "me_control")
    set_seed(run.cfg.seed + SEED_MI_STAGE)
    model = run.fit("B2 MI fine-tune", model, "MI", "mi")
    run.test(names.B2_ME_TO_MI, model, "MI", "mi")
    run.save_checkpoint(names.B2_ME_TO_MI, model)
    del model
    clean_memory()


def train_teacher(run):
    """Train the teacher on ME EEG and IMU, and return it frozen for distillation."""
    set_seed(run.cfg.seed + SEED_ME_STAGE)
    teacher = run.fit("ME EEG+IMU teacher", run.make_model(E2TTeacher), "ME", "teacher")
    teacher.eval().requires_grad_(False)
    run.test(names.TEACHER, teacher, "ME", "teacher")
    run.save_checkpoint(names.TEACHER, teacher, teacher=True)
    return teacher


def train_kd_student(run, teacher, mode):
    """Distill `teacher` into a student on ME with `mode`, then fine-tune it on MI.

    Mode "halluc" trains an `E2THallucStudent`. After distillation, its IMU-like features
    are checked on the ME test trials (`SubjectRun.check_hallucination`), and its MI
    fine-tuning keeps the parts that ``cfg.halluc_mi`` names.
    """
    set_seed(run.cfg.seed + SEED_KD_STAGE)
    # Built after the seed is set, so the new layers of the hallucination student start
    # from the same weights whichever other models are trained.
    student = run.new_halluc_student() if mode == "halluc" else run.new_student()
    model = run.fit(f"ME KD {mode}", student, "ME", "kd", teacher=teacher, mode=mode)
    run.test(names.KD_ON_ME[mode], model, "ME", "kd")
    if mode == "halluc":
        run.check_hallucination(model, teacher)
        model.freeze_for_mi(run.cfg.halluc_mi)
    # Distillation stops here: MI fine-tuning and testing use EEG and MI targets only.
    set_seed(run.cfg.seed + SEED_MI_STAGE)
    model = run.fit(f"{mode} KD -> MI", model, "MI", "mi")
    run.test(names.KD_TO_MI[mode], model, "MI", "mi")
    run.save_checkpoint(names.KD_TO_MI[mode], model)
    del model
    clean_memory()


def run_subject(cfg, subject, fold, fold_dir, device, tracker=None):
    """Train and test every model for one subject in one fold, and save the results.

    The order of the seeds, models and training stages is the same as in our original
    script, so the results match it.

    Parameters
    ----------
    cfg : E2TConfig
    subject : str
    fold : int
    fold_dir : Path
        The fold's results folder; each subject has a subfolder in it.
    device : str
    tracker : WandbTracker, optional
        Also sends every epoch and the test scores to wandb.

    Returns
    -------
    SubjectResults
    """
    set_seed(cfg.seed)
    outdir = fold_dir / subject
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "SUCCESS.json").unlink(missing_ok=True)
    started = time.time()

    run = SubjectRun(cfg, subject, fold, outdir, device, tracker)
    if cfg.b1:
        train_b1(run)
    if cfg.b2:
        train_b2(run)
    teacher = train_teacher(run)
    kd_enabled = {"feature": cfg.feature_kd, "new": cfg.new_kd, "halluc": cfg.halluc_kd}
    for mode in KD_MODES:
        if kd_enabled[mode]:
            train_kd_student(run, teacher, mode)

    run.results.save(time.time() - started)
    log.info("[%s] finished. %d train/test condition rows.", subject, len(run.results.summary))
    return run.results


def run_subject_logged(cfg, subject, fold, fold_dir, device):
    """Run `run_subject`, logging to ``<subject folder>/run.log`` and, with ``--wandb``, to wandb."""
    log_path = fold_dir / subject / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, "%Y-%m-%d " + LOG_DATEFMT))
    logging.getLogger().addHandler(handler)
    tracker = WandbTracker(cfg, subject, fold) if cfg.wandb else None
    try:
        results = run_subject(cfg, subject, fold, fold_dir, device, tracker)
    except Exception:
        log.exception("Subject %s fold %d failed", subject, fold)
        if tracker is not None:
            tracker.finish(failed=True)
        raise
    else:
        if tracker is not None:
            tracker.finish(results.summary, results.axes)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


FAILURE_COLUMNS = ["fold", "subject", "type", "message"]


def build_parser():
    """Return the command-line parser: the options below and every `E2TConfig` field."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--subject",
        nargs="+",
        default=["all"],
        help="subject IDs, or 'all' for every subject in --data-dir (default: all)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip subjects and folds that already have SUCCESS.json in --results-dir",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="stop at the first subject that fails"
    )
    add_config_arguments(parser, E2TConfig)
    return parser


def log_settings(cfg, device, subjects):
    """Log the settings of the run, with a warning when the IMU is also an output."""
    if cfg.wandb:
        log.info("Logging each subject and fold to wandb")
    if any(axis.startswith("IMU_") for axis in cfg.output_axes):
        log.warning(
            "The IMU signals are both teacher inputs and outputs, so the teacher can copy "
            "them and its scores on these axes are not a fair comparison with the students. "
            "For a fair comparison, leave them out (for example --target-stream all_xyz)."
        )
    log.info(
        "Device=%s Output=%s Subjects=%s Folds=%s of %d Target=%s Axes=%s Mode=%s",
        device,
        cfg.results_dir,
        subjects,
        cfg.fold_ids,
        cfg.n_folds,
        cfg.target_stream,
        cfg.output_axes,
        "whole" if cfg.whole_epochs else "sliding",
    )


def run_fold(cfg, fold, subjects, device, skip_existing=False, fail_fast=False):
    """Run every subject in one fold, and update the fold's combined tables after each.

    A subject that fails is logged and the others continue, unless `fail_fast` is True.

    Returns
    -------
    list of dict
        One row per failed subject, also saved in ``fold_<k>/failures.csv``.
    """
    fold_dir = cfg.results_dir / f"fold_{fold}"
    log.info("FOLD %d/%d -> %s", fold, cfg.n_folds - 1, fold_dir)
    failures = []
    for i, subject in enumerate(subjects, 1):
        log.info("FOLD %d | SUBJECT %d/%d: %s", fold, i, len(subjects), subject)
        if skip_existing and (fold_dir / subject / "SUCCESS.json").exists():
            log.info("Skipped existing successful subject %s fold %d", subject, fold)
            continue
        try:
            run_subject_logged(cfg, subject, fold, fold_dir, device)
        except Exception as exc:
            failures.append(
                {"fold": fold, "subject": subject, "type": type(exc).__name__, "message": str(exc)}
            )
            if fail_fast:
                raise
        finally:
            clean_memory()
            aggregate_fold(fold_dir)
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(fold_dir / "failures.csv", index=False)
    return failures


def main(argv=None):
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. By default they are read from ``sys.argv``.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = config_from_args(args, E2TConfig)
        check_output_axes(cfg.results_dir, cfg.output_axes)
    except (ValueError, TypeError) as err:
        parser.error(str(err))

    logging.basicConfig(
        level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATEFMT, stream=sys.stderr
    )
    subjects = list_subjects(cfg.data_dir) if args.subject == ["all"] else args.subject
    if cfg.torch_threads:
        torch.set_num_threads(cfg.torch_threads)
    device = resolve_device(cfg.device)
    root = cfg.results_dir
    root.mkdir(parents=True, exist_ok=True)
    log_settings(cfg, device, subjects)

    for fold in cfg.fold_ids:
        (root / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
    failures = []
    for fold in cfg.fold_ids:
        failures += run_fold(cfg, fold, subjects, device, args.skip_existing, args.fail_fast)
        aggregate_all_folds(root)
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(root / "failures.csv", index=False)
    aggregate_all_folds(root)
    log.info(
        "Done. Folds=%s, subjects per fold=%d, failures=%d. Results at %s",
        cfg.fold_ids,
        len(subjects),
        len(failures),
        root,
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
