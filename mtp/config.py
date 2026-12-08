"""Project settings.

The module-level constants describe the recordings and stay the same for every run. EEG
is sampled at ``EEG_FS`` = 512 Hz and the velocity targets at ``TRAJ_FS`` = 30 Hz. Each
epoch covers -2 to 7 s around movement onset, and the models use the part from 0 to 5 s:
``MODEL_EEG_SAMPLES`` = 2560 EEG samples and ``TARGET_LEN`` = 150 velocity samples. The
IMU gives ``IMU_DIM`` = 6 signals: rotation velocity around x, y and z at the elbow and
at the wrist.

`TRAJECTORY_STREAMS` lists the signals in the step 3 trajectory files, with their key in
the file and the names of their outputs. `TARGET_STREAMS` lists the signals that make up
each choice of `Config.target_stream`, in output order.

Each trial has a label from 101 to 104 for its target, ball 1 to 4.
`LABEL_TO_TARGET_ID` turns the labels into the target indices 0 to 3 used in the code.

The ``*_DIR`` constants are the folders of the Cookiecutter Data Science layout. The step 3
output goes in ``PROCESSED_DATA_DIR`` and the results in ``REPORTS_DIR``.

`Config` holds the settings of one run of the baselines and `E2TConfig` those of the E2T
knowledge-distillation experiment. Every setting can also be given on the command line;
see ``python -m mtp.modeling.baselines.train --help`` and ``python -m mtp.modeling.e2t.train --help``.
"""

import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path
import re
import typing

PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EEG_FS = 512.0
TRAJ_FS = 30.0
IMU_DIM = 6

EEG_EPOCH_TMIN = -2.0
EEG_EPOCH_TMAX = 7.0
EEG_CROP_TMIN = 0.0
EEG_CROP_TMAX = 5.0
MODEL_EEG_SEC = EEG_CROP_TMAX - EEG_CROP_TMIN
MODEL_EEG_SAMPLES = round(EEG_FS * MODEL_EEG_SEC)
TARGET_LEN = round(TRAJ_FS * MODEL_EEG_SEC)

BANDS = {
    "slow": (0.5, 1.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
    # If final low-pass is exactly 40 Hz, change this to (30.0, 40.0).
    "low_gamma": (30.0, 45.0),
}

TRAJECTORY_STREAMS = {
    "shoulder": ("shoulder", ["shoulder_Vx", "shoulder_Vy", "shoulder_Vz"]),
    "elbow": ("elbow", ["elbow_Vx", "elbow_Vy", "elbow_Vz"]),
    # The step 3 files spell the wrist key "wirst".
    "wrist": ("wirst", ["wrist_Vx", "wrist_Vy", "wrist_Vz"]),
    "imu": (
        "IMU",
        [
            "IMU_elbow_rotVx",
            "IMU_elbow_rotVy",
            "IMU_elbow_rotVz",
            "IMU_wrist_rotVx",
            "IMU_wrist_rotVy",
            "IMU_wrist_rotVz",
        ],
    ),
}

TARGET_STREAMS = {
    "shoulder": ["shoulder"],
    "elbow": ["elbow"],
    "wrist": ["wrist"],
    "imu": ["imu"],
    "all_xyz": ["shoulder", "elbow", "wrist"],
    "all_kin": ["shoulder", "elbow", "wrist", "imu"],
}

E2T_TARGET_STREAMS = {
    **TARGET_STREAMS,
    "elbow_wrist": ["elbow", "wrist"],
    "shoulder_elbow": ["shoulder", "elbow"],
    "shoulder_wrist": ["shoulder", "wrist"],
}

LABEL_TO_TARGET_ID = {101: 0, 102: 1, 103: 2, 104: 3}
N_TARGETS = len(LABEL_TO_TARGET_ID)

BASELINE_IDS = tuple(range(8))


@dataclass
class Config:
    """Settings for one training run on one subject.

    The defaults reproduce the original experiment.

    Attributes
    ----------
    subject : str
        Subject ID, such as "s026".
    data_dir : Path
        Folder with the step 3 output files.
    results_dir : Path
        Folder for the Excel results and log files.
    baselines : list of int
        Baselines to run, from 0 to 7. `mtp.modeling.baselines.baselines` describes each one.
    target_stream : str
        Which velocities the models predict. "shoulder", "elbow" or "wrist" gives the x,
        y and z velocity of one joint (3 outputs), and "imu" the 6 IMU rotation
        velocities. "all_xyz" covers all three joints (9 outputs) and "all_kin" adds the
        IMU (15 outputs).
    use_filterbank : bool
        Split the EEG into the frequency bands in `BANDS`. If False, the models receive one
        broadband signal.
    eeg_clip_value : float
        EEG is z-scored per trial and channel, then clipped to this many standard
        deviations either side of zero, which limits the effect of leftover artifacts.
    test_fraction : float
        Share of all trials held out for testing.
    val_fraction : float
        Share of the remaining trials used for validation. 0.1765 of the remaining 85%
        is about 15% of all trials.
    device : str
        "auto" uses the GPU when there is one. Otherwise "cpu", "cuda" or
        "cuda:<index>".
    seed : int
        Random seed. It is reset before each baseline, so a baseline's results do not
        depend on which other baselines run.
    deterministic : bool
        Use only deterministic algorithms, so that a rerun with the same seed gives
        identical results. Without this, results on the GPU vary slightly between runs.
    batch_size : int
        Trials per training batch.
    pretrain_epochs, finetune_epochs : int
        Maximum number of epochs for ME pretraining and for MI training.
    patience_pretrain, patience_finetune : int
        A training stage stops early after this many epochs without a lower validation
        loss.
    pretrain_lr, finetune_lr : float
        AdamW learning rates for ME pretraining and for MI training.
    weight_decay : float
        AdamW weight decay.
    grad_clip_norm : float
        Gradients are scaled down when their total norm is larger than this.
    lr_decay_factor : float
        The learning rate is multiplied by this factor when the validation loss stops
        improving.
    lr_decay_patience : int
        Number of epochs without improvement that are allowed before the learning rate
        decays.
    latent_dim : int
        Number of feature channels inside the models.
    dropout : float
        Dropout rate used throughout the models.
    lag_radius : int
        Baseline 5: the lag-aware fusion compares the EEG with the IMU shifted by up to
        this many samples in either direction.
    cross_attention_heads : int
        Number of attention heads in the cross-modal fusion of Baseline 6.
    normal_mha_heads : int
        Number of attention heads in the self-attention fusion of Baseline 7.
    corr_loss_weight : float
        The regression loss is the Huber loss plus this weight times (1 - correlation).
        The correlation term rewards getting the shape of each velocity curve right.
    huber_beta : float
        Threshold of the Huber part of the regression loss.
    teacher_loss_weight, student_sup_loss_weight, kd_loss_weight : float
        Baselines 4 and 5 train a teacher and a student together. These weights set how
        much the teacher's error, the student's error and the gap between the student
        and the teacher count in the loss.
    kd_beta : float
        SmoothL1 threshold for the gap between the student and the teacher.
    proto_loss_weight : float
        Baseline 5: weight of the term that pulls MI features toward the ME prototype of
        the same target.
    baseline0_use_ridge : bool
        Baseline 0: use ridge regression. If False, use ordinary least squares.
    baseline0_ridge_alpha : float
        Baseline 0: strength of the ridge penalty.
    linear_lags_sec : list of float
        Baseline 0: lags in seconds. The velocity at time t is predicted from the EEG
        around t + lag for each lag, so -0.3 means 300 ms before t.
    linear_lag_window_sec : float
        Baseline 0: length in seconds of the EEG window averaged around each lag.
    """

    subject: str = "s026"
    data_dir: Path = PROCESSED_DATA_DIR
    results_dir: Path = REPORTS_DIR / "baseline_results"

    baselines: list[int] = field(
        default_factory=lambda: [0, 1, 2, 3, 6, 7], metadata={"choices": BASELINE_IDS}
    )
    target_stream: str = field(default="all_xyz", metadata={"choices": TARGET_STREAMS})

    use_filterbank: bool = True
    eeg_clip_value: float = 8.0
    test_fraction: float = 0.15
    val_fraction: float = 0.1765

    device: str = "auto"
    seed: int = 42
    deterministic: bool = True
    batch_size: int = 8
    pretrain_epochs: int = 80
    finetune_epochs: int = 60
    patience_pretrain: int = 12
    patience_finetune: int = 12
    pretrain_lr: float = 1e-3
    finetune_lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    lr_decay_factor: float = 0.5
    lr_decay_patience: int = 4

    latent_dim: int = 64
    dropout: float = 0.20
    lag_radius: int = 3
    cross_attention_heads: int = 4
    normal_mha_heads: int = 4

    corr_loss_weight: float = 0.10
    huber_beta: float = 0.5
    teacher_loss_weight: float = 1.0
    student_sup_loss_weight: float = 1.0
    kd_loss_weight: float = 0.5
    kd_beta: float = 0.5
    proto_loss_weight: float = 0.2

    baseline0_use_ridge: bool = True
    baseline0_ridge_alpha: float = 10.0
    linear_lags_sec: list[float] = field(default_factory=lambda: [-0.300, -0.200, -0.100, 0.000])
    linear_lag_window_sec: float = 0.050

    def __post_init__(self):
        """Check the settings and turn the folder settings into `Path` objects."""
        if not isinstance(self.subject, str):
            raise TypeError(f"subject must be one ID such as 's026', got {self.subject!r}")
        self.data_dir = Path(self.data_dir)
        self.results_dir = Path(self.results_dir)
        _check_choices(self)
        self._check_ranges()

    def _check_ranges(self):
        for name in ("test_fraction", "val_fraction"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)}")
        _check_at_least(
            self,
            1,
            "batch_size",
            "pretrain_epochs",
            "finetune_epochs",
            "patience_pretrain",
            "patience_finetune",
            "latent_dim",
        )

    @property
    def result_xlsx_path(self) -> Path:
        """Path of the Excel file with this run's results."""
        return self.results_dir / f"baseline_results_{self.subject}_multihead.xlsx"


def _check_choices(cfg):
    """Check the fields that have a list of choices, and the device name."""
    for f in fields(cfg):
        choices = f.metadata.get("choices")
        if choices is None:
            continue
        value = getattr(cfg, f.name)
        for item in value if isinstance(value, list) else [value]:
            if item not in choices:
                raise ValueError(f"{f.name}: {item!r} is not one of {list(choices)}")

    if not re.fullmatch(r"auto|cpu|cuda(:\d+)?", cfg.device):
        raise ValueError(f"device: {cfg.device!r} must be 'auto', 'cpu', 'cuda' or 'cuda:<index>'")


def _check_at_least(cfg, minimum, *names):
    for name in names:
        if getattr(cfg, name) < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {getattr(cfg, name)}")


@dataclass
class E2TConfig:
    """Settings for the E2T knowledge-distillation experiment (`mtp.modeling.e2t.train`).

    The defaults are those of our original script, ``run_e2t_kd_all_subjects_kfold.py``.
    Unlike `Config`, one run covers several subjects and cross-validation folds; the
    subjects are given on the command line.

    Attributes
    ----------
    data_dir : Path
        Folder with the step 3 output files.
    results_dir : Path
        Folder for the results: one subfolder per fold, and in it one per subject.
    target_stream : str
        What to predict, a key of `E2T_TARGET_STREAMS`. "all_xyz" predicts the 9 joint
        velocities. "all_kin" adds the 6 IMU signals, which the teacher also receives
        as input, so it can copy them.
    target_axes : list of str
        Axes of `target_stream` to predict, in this order. Empty predicts all of them.
    seed : int
        Random seed. Each training stage reseeds from it.
    n_folds : int
        Number of stratified cross-validation folds. Each trial is tested in one fold.
    folds : list of int
        Folds to run, counted from 0. Empty runs all folds.
    whole_epochs : bool
        Feed the whole 0-5 s trial to the model instead of sliding windows.
    window_sec, stride_sec : float
        Length and step of the sliding windows, in seconds.
    target_scaler_mode : {"mi_train_only", "me_mi_train"}
        Which training trials set the mean and standard deviation used to scale the
        velocity targets. "mi_train_only" keeps the MI-only model free of ME data.
    batch_size : int
        Windows per training batch.
    me_epochs, mi_epochs : int
        Maximum number of epochs for ME training and for MI training.
    patience : int
        A stage stops after this many epochs without a better validation score.
    me_lr, mi_lr : float
        AdamW learning rates for ME and MI training.
    weight_decay : float
        AdamW weight decay.
    model_dim, heads, layers, ff_dim : int
        Width of the E2T model, attention heads, Transformer layers and the size of
        their feed-forward part. `model_dim` must be divisible by `heads`.
    dropout : float
        Dropout rate.
    sinc_filters, sinc_kernel : int
        Number of learnable band-pass filters and their length in samples.
    task_corr_weight : float
        Weight of the (1 - correlation) term in the regression loss of the MI-only,
        ME-to-MI, teacher and feature-KD models.
    new_task_corr_weight : float
        The same weight for the proposed KD student. Zero gives Huber loss only.
    feature_weight : float
        Weight of the feature-matching term in both KD losses.
    traj_weight : float
        Weight of the term that pulls the student's velocities toward the teacher's.
    temporal_weight : float
        Proposed KD only: weight of (1 - CCC) between student and teacher over time.
    teacher_eeg_aux_weight : float
        Weight of the teacher's extra EEG-only prediction in its loss, which keeps the
        teacher's EEG features useful without the IMU.
    checkpoint_monitor : {"val_loss", "val_task", "val_r_mean"}
        What selects the best epoch: total validation loss, its supervised part, or
        the mean validation correlation.
    b1, b2, feature_kd, new_kd : bool
        Which student models to train. The teacher is always trained.
    checkpoints, predictions, plots : bool
        Save model weights, test predictions and MI plots.
    plot_trials : int
        Number of MI test trials to plot for each model.
    log_every : int
        Log every this many epochs.
    wandb : bool
        Also log every subject and fold to Weights & Biases, with the account settings
        from ``.env`` (see ``sample.env`` and `mtp.modeling.e2t.tracking`).
    torch_threads : int
        CPU threads for PyTorch; 0 keeps PyTorch's default.
    device : str
        "auto" uses the GPU when there is one. Otherwise "cpu", "cuda" or
        "cuda:<index>".
    """

    data_dir: Path = PROCESSED_DATA_DIR
    results_dir: Path = REPORTS_DIR / "e2t_kd"
    target_stream: str = field(default="all_xyz", metadata={"choices": E2T_TARGET_STREAMS})
    target_axes: list[str] = field(
        default_factory=list,
        metadata={
            "help": "axes to predict, in this order (e.g. wrist_Vz elbow_Vx); "
            "default: all axes of --target-stream"
        },
    )
    seed: int = 42
    n_folds: int = 5
    folds: list[int] = field(default_factory=list)
    whole_epochs: bool = False
    window_sec: float = 3.0
    stride_sec: float = 0.5
    target_scaler_mode: str = field(
        default="mi_train_only", metadata={"choices": ("mi_train_only", "me_mi_train")}
    )
    batch_size: int = 8
    me_epochs: int = 200
    mi_epochs: int = 200
    patience: int = 100
    me_lr: float = 1e-3
    mi_lr: float = 1e-4
    weight_decay: float = 1e-4
    model_dim: int = 64
    heads: int = 4
    layers: int = 2
    ff_dim: int = 128
    dropout: float = 0.2
    sinc_filters: int = 8
    sinc_kernel: int = 251
    task_corr_weight: float = 0.10
    new_task_corr_weight: float = 0.0
    feature_weight: float = 0.1
    traj_weight: float = 0.5
    temporal_weight: float = 0.1
    teacher_eeg_aux_weight: float = 0.2
    checkpoint_monitor: str = field(
        default="val_loss", metadata={"choices": ("val_loss", "val_task", "val_r_mean")}
    )
    b1: bool = True
    b2: bool = True
    feature_kd: bool = True
    new_kd: bool = True
    checkpoints: bool = True
    predictions: bool = True
    plots: bool = True
    plot_trials: int = 0
    log_every: int = 5
    wandb: bool = False
    torch_threads: int = 0
    device: str = "auto"

    def __post_init__(self):
        """Check the settings and turn the folder settings into `Path` objects."""
        self.data_dir = Path(self.data_dir)
        self.results_dir = Path(self.results_dir)
        _check_choices(self)
        if len(set(self.target_axes)) != len(self.target_axes):
            raise ValueError(f"Duplicate target axes: {self.target_axes}")
        available = self._stream_axes()
        unknown = [axis for axis in self.target_axes if axis not in available]
        if unknown:
            raise ValueError(
                f"Unknown axes {unknown} for --target-stream {self.target_stream}; "
                f"available axes: {available}"
            )
        _check_at_least(self, 1, "model_dim", "heads", "layers", "sinc_filters", "sinc_kernel")
        if self.model_dim % self.heads:
            raise ValueError(f"model_dim ({self.model_dim}) must be divisible by heads")
        _check_at_least(self, 1, "batch_size", "me_epochs", "mi_epochs", "patience", "log_every")
        _check_at_least(self, 0, "plot_trials", "torch_threads")
        _check_at_least(self, 2, "n_folds")
        if any(not 0 <= f < self.n_folds for f in self.folds) or len(set(self.folds)) != len(
            self.folds
        ):
            raise ValueError(f"folds must be different numbers from 0 to {self.n_folds - 1}")
        if self.window_sec <= 0 or self.stride_sec <= 0:
            raise ValueError("window_sec and stride_sec must be positive")
        _check_at_least(
            self,
            0,
            "feature_weight",
            "traj_weight",
            "temporal_weight",
            "teacher_eeg_aux_weight",
            "task_corr_weight",
            "new_task_corr_weight",
        )

    def _stream_axes(self) -> list[str]:
        return [
            axis
            for part in E2T_TARGET_STREAMS[self.target_stream]
            for axis in TRAJECTORY_STREAMS[part][1]
        ]

    @property
    def output_axes(self) -> list[str]:
        """Return the selected axes in model output order."""
        return list(self.target_axes) or self._stream_axes()

    @property
    def fold_ids(self) -> list[int]:
        """The folds to run: `folds`, or all of them if it is empty."""
        return self.folds or list(range(self.n_folds))


def add_config_arguments(parser: argparse.ArgumentParser, skip=("subject",), config_cls=Config):
    """Add a command-line option for each field of a settings class.

    Field names become options with dashes, so ``pretrain_epochs`` becomes
    ``--pretrain-epochs``. Boolean fields have a pair of options, such as
    ``--use-filterbank`` and ``--no-use-filterbank``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to.
    skip : tuple of str
        Fields to leave out.
    config_cls : type
        `Config` or `E2TConfig`.
    """
    defaults = config_cls()
    for f in fields(config_cls):
        if f.name in skip:
            continue
        flag = "--" + f.name.replace("_", "-")
        help_text = f.metadata.get("help", f"default: {getattr(defaults, f.name)}")
        choices = f.metadata.get("choices")
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, help=help_text)
        elif typing.get_origin(f.type) is list:
            (item_type,) = typing.get_args(f.type)
            parser.add_argument(flag, nargs="+", type=item_type, choices=choices, help=help_text)
        else:
            parser.add_argument(flag, type=f.type, choices=choices, help=help_text)


def config_from_args(args: argparse.Namespace, skip=("subject",), config_cls=Config, **overrides):
    """Build a settings object from parsed command-line arguments.

    Options that were not given keep their default values.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments parsed with the options from `add_config_arguments`.
    skip : tuple of str
        Fields not to read from `args`. ``subject`` is skipped by default because the
        command line accepts several subjects; pass one in `overrides` instead.
    config_cls : type
        `Config` or `E2TConfig`.
    **overrides
        Field values that take precedence over `args`.

    Returns
    -------
    Config or E2TConfig

    Raises
    ------
    ValueError
        If a setting has an invalid value.
    TypeError
        If `subject` is not a single string.
    """
    values = {
        f.name: getattr(args, f.name)
        for f in fields(config_cls)
        if f.name not in skip and getattr(args, f.name, None) is not None
    }
    return config_cls(**{**values, **overrides})
