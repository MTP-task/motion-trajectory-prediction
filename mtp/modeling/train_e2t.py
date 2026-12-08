"""Run the E2T knowledge-distillation experiment with k-fold cross-validation.

Examples, run from the repository root:

    python -m mtp.modeling.train_e2t --subject s013 --folds 0
    python -m mtp.modeling.train_e2t --subject s013 --target-stream elbow_wrist --target-axes wrist_Vz elbow_Vx --results-dir reports/e2t_two_axes
    python -m mtp.modeling.train_e2t --subject all --skip-existing
    python -m mtp.modeling.train_e2t --subject s008 s009 --me-epochs 80 --mi-epochs 80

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

from mtp.config import E2TConfig, add_config_arguments, config_from_args
from mtp.dataset import list_subjects
from mtp.modeling.e2t import data as e2t_data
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
from mtp.modeling.experiment import resolve_device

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


def make_model(cfg, n_channels, out_dim, target_len, teacher=False):
    """Create an `E2TStudent`, or an `E2TTeacher` if `teacher` is True."""
    cls = E2TTeacher if teacher else E2TStudent
    return cls(
        n_channels=n_channels,
        out_dim=out_dim,
        target_len=target_len,
        model_dim=cfg.model_dim,
        num_heads=cfg.heads,
        num_layers=cfg.layers,
        ff_dim=cfg.ff_dim,
        dropout=cfg.dropout,
        sinc_filters=cfg.sinc_filters,
        sinc_kernel=cfg.sinc_kernel,
    )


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

    me = e2t_data.load_condition(cfg, subject, "ME")
    mi = e2t_data.load_condition(cfg, subject, "MI")
    if me.X.shape[1] != mi.X.shape[1] or me.names != mi.names:
        raise ValueError("ME and MI EEG channel/target definitions differ")
    me_split = e2t_data.cv_split(me.ids, fold=fold, seed=cfg.seed, n_splits=cfg.n_folds)
    mi_split = e2t_data.cv_split(mi.ids, fold=fold, seed=cfg.seed, n_splits=cfg.n_folds)
    tr_me, va_me, te_me = me_split
    tr_mi, va_mi, te_mi = mi_split
    np.savez_compressed(
        outdir / "split_indices.npz",
        me_train=tr_me,
        me_val=va_me,
        me_test=te_me,
        mi_train=tr_mi,
        mi_val=va_mi,
        mi_test=te_mi,
    )

    scaling = e2t_data.scale_condition_data(me, mi, me_split, mi_split, cfg.target_scaler_mode)
    slices = e2t_data.make_window_slices(cfg, me.X.shape[-1], me.y.shape[1])
    if mi.X.shape[-1] != me.X.shape[-1] or mi.y.shape[1] != me.y.shape[1]:
        raise ValueError("ME / MI epoch time lengths do not match")
    n_channels, out_dim = me.X.shape[1], me.y.shape[-1]
    target_len = slices[0][3] - slices[0][2]
    log.info(
        "[%s fold %d] splits ME=%s, MI=%s, windows/trial=%d, output dimensions=%d",
        subject,
        fold,
        [len(q) for q in me_split],
        [len(q) for q in mi_split],
        len(slices),
        out_dim,
    )

    def loader(data, idx, imu=False, shuffle=False):
        return e2t_data.make_loader(data, idx, slices, cfg.batch_size, imu, shuffle)

    me_train = loader(me, tr_me, imu=True, shuffle=True)
    me_val, me_test = loader(me, va_me, imu=True), loader(me, te_me, imu=True)
    mi_train = loader(mi, tr_mi, shuffle=True)
    mi_val, mi_test = loader(mi, va_mi), loader(mi, te_mi)

    results = SubjectResults(cfg, subject, fold, outdir, scaling, slices, tracker)
    meta = {
        "fold": fold,
        "n_folds": cfg.n_folds,
        "target_stream": cfg.target_stream,
        "output_axes": me.names,
        "target_len": target_len,
        **scaling,
        "window_slices": slices,
        "me_test_indices": te_me,
        "mi_test_indices": te_mi,
        "no_imu_inference": True,
        "teacher_shared_feature": "EEG_pre_fusion",
        "feature_comparator": "post_fusion_teacher_Transformer_vs_student_Transformer",
    }

    def fit(stage, model, train_dl, val_dl, kind, epochs, lr, teacher=None, mode=None):
        return train(
            stage,
            model,
            train_dl,
            val_dl,
            cfg,
            device,
            results.history,
            kind=kind,
            epochs=epochs,
            lr=lr,
            teacher=teacher,
            mode=mode,
            log_epoch=tracker.log_epoch if tracker is not None else None,
        )

    def new_student():
        model = make_model(cfg, n_channels, out_dim, target_len)
        model.load_state_dict(common_init)
        return model

    set_seed(cfg.seed + SEED_STUDENT_INIT)
    common_init = {
        k: v.detach().cpu().clone()
        for k, v in make_model(cfg, n_channels, out_dim, target_len).state_dict().items()
    }

    if cfg.b1:
        set_seed(cfg.seed + SEED_MI_STAGE)
        model = fit("B1 MI-only", new_student(), mi_train, mi_val, "mi", cfg.mi_epochs, cfg.mi_lr)
        results.evaluate("B1_MI_only", model, mi_test, "mi", "MI", mi, te_mi, device)
        results.save_checkpoint("B1_MI_only", model, meta)
        del model
        clean_memory()

    if cfg.b2:
        set_seed(cfg.seed + SEED_ME_STAGE)
        model = fit(
            "B2 ME EEG-only",
            new_student(),
            me_train,
            me_val,
            "me_control",
            cfg.me_epochs,
            cfg.me_lr,
        )
        results.evaluate(
            "ME_EEG_only_control", model, me_test, "me_control", "ME", me, te_me, device
        )
        set_seed(cfg.seed + SEED_MI_STAGE)
        model = fit("B2 MI fine-tune", model, mi_train, mi_val, "mi", cfg.mi_epochs, cfg.mi_lr)
        results.evaluate("B2_ME_EEG_to_MI", model, mi_test, "mi", "MI", mi, te_mi, device)
        results.save_checkpoint("B2_ME_EEG_to_MI", model, meta)
        del model
        clean_memory()

    set_seed(cfg.seed + SEED_ME_STAGE)
    teacher = make_model(cfg, n_channels, out_dim, target_len, teacher=True)
    teacher = fit(
        "ME EEG+IMU teacher", teacher, me_train, me_val, "teacher", cfg.me_epochs, cfg.me_lr
    )
    teacher.eval().requires_grad_(False)
    results.evaluate("ME_EEG_IMU_teacher", teacher, me_test, "teacher", "ME", me, te_me, device)
    results.save_checkpoint("ME_EEG_IMU_teacher", teacher, meta, teacher=True)

    for mode in KD_MODES:
        if not (cfg.feature_kd if mode == "feature" else cfg.new_kd):
            continue
        set_seed(cfg.seed + SEED_KD_STAGE)
        model = fit(
            f"ME KD {mode}",
            new_student(),
            me_train,
            me_val,
            "kd",
            cfg.me_epochs,
            cfg.me_lr,
            teacher=teacher,
            mode=mode,
        )
        results.evaluate(f"ME_KD_{mode}", model, me_test, "kd", "ME", me, te_me, device)
        # Distillation stops here: MI fine-tuning and testing use EEG and MI targets only.
        set_seed(cfg.seed + SEED_MI_STAGE)
        model = fit(f"{mode} KD -> MI", model, mi_train, mi_val, "mi", cfg.mi_epochs, cfg.mi_lr)
        label = f"{mode.capitalize()}_KD_to_MI"
        results.evaluate(label, model, mi_test, "mi", "MI", mi, te_mi, device)
        results.save_checkpoint(label, model, meta)
        del model
        clean_memory()

    results.save(time.time() - started)
    log.info("[%s] finished. %d train/test condition rows.", subject, len(results.summary))
    return results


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


def main(argv=None):
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. By default they are read from ``sys.argv``.
    """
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
    add_config_arguments(parser, config_cls=E2TConfig)
    args = parser.parse_args(argv)
    try:
        cfg = config_from_args(args, config_cls=E2TConfig)
        output_axes = cfg.output_axes
        check_output_axes(cfg.results_dir, output_axes)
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
    if cfg.wandb:
        log.info("Logging each subject and fold to wandb")
    if any(axis.startswith("IMU_") for axis in output_axes):
        log.warning(
            "The IMU signals are both teacher inputs and outputs, so the teacher can copy "
            "them and its scores on these axes are not a fair comparison with the students. "
            "For a fair comparison, leave them out (for example --target-stream all_xyz)."
        )
    log.info(
        "Device=%s Output=%s Subjects=%s Folds=%s of %d Target=%s Axes=%s Mode=%s",
        device,
        root,
        subjects,
        cfg.fold_ids,
        cfg.n_folds,
        cfg.target_stream,
        output_axes,
        "whole" if cfg.whole_epochs else "sliding",
    )

    for fold in cfg.fold_ids:
        (root / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
    failures = []
    for fold in cfg.fold_ids:
        fold_dir = root / f"fold_{fold}"
        log.info("FOLD %d/%d -> %s", fold, cfg.n_folds - 1, fold_dir)
        fold_failures = []
        for i, subject in enumerate(subjects, 1):
            log.info("FOLD %d | SUBJECT %d/%d: %s", fold, i, len(subjects), subject)
            if args.skip_existing and (fold_dir / subject / "SUCCESS.json").exists():
                log.info("Skipped existing successful subject %s fold %d", subject, fold)
                continue
            try:
                run_subject_logged(cfg, subject, fold, fold_dir, device)
            except Exception as exc:
                failure = {
                    "fold": fold,
                    "subject": subject,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                failures.append(failure)
                fold_failures.append(failure)
                if args.fail_fast:
                    raise
            finally:
                clean_memory()
                aggregate_fold(fold_dir)
        pd.DataFrame(fold_failures, columns=["fold", "subject", "type", "message"]).to_csv(
            fold_dir / "failures.csv", index=False
        )
        aggregate_all_folds(root)
    pd.DataFrame(failures, columns=["fold", "subject", "type", "message"]).to_csv(
        root / "failures.csv", index=False
    )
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
