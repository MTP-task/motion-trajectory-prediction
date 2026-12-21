"""Settings of the E2T knowledge-distillation experiment.

Every field of `E2TConfig` is also a command-line option of
``python -m mtp.modeling.e2t.train``. `E2T_TARGET_STREAMS` adds three pairs of joints
to the choices of ``target_stream`` in `mtp.config.TARGET_STREAMS`.
"""

from dataclasses import dataclass, field
from pathlib import Path

from mtp.config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TARGET_STREAMS,
    TRAJECTORY_STREAMS,
    check_at_least,
    check_choices,
)

E2T_TARGET_STREAMS = {
    **TARGET_STREAMS,
    "elbow_wrist": ["elbow", "wrist"],
    "shoulder_elbow": ["shoulder", "elbow"],
    "shoulder_wrist": ["shoulder", "wrist"],
}


@dataclass
class E2TConfig:
    """Settings for the E2T knowledge-distillation experiment (`mtp.modeling.e2t.train`).

    The defaults are those of our original script, ``run_e2t_kd_all_subjects_kfold.py``.
    Unlike a run of the baselines, one run covers several subjects and cross-validation
    folds; the subjects are given on the command line.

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
        Which student models to train. The teacher is always trained, unless
        `reuse_teacher_from` is given.
    halluc_kd : bool
        Also train the hallucination student (`mtp.modeling.e2t.hallucination`), after
        the other students. Off by default; it does not change the other models.
    halluc_weight : float
        Hallucination student only: weight of the MSE between its IMU-like features and
        the teacher's IMU features, which the loss compares on ME trials only.
    halluc_head : {"linear", "mlp", "conv"}
        Kind of hallucinator; see `mtp.modeling.e2t.hallucination.ImuHallucinator`.
    halluc_time : bool
        Give the hallucinator the position within the window: the position code that
        the Transformer adds later is added to the EEG features it receives. With
        sliding windows, this is not the time within the trial, because windows that
        start at different times get the same code; it is the time within the trial
        only with `whole_epochs`. Off by default.
    halluc_mi : {"freeze", "train", "freeze_fusion"}
        What MI fine-tuning of the hallucination student keeps as it was learned on
        ME: the hallucinator, nothing, or the hallucinator and the fusion.
    reuse_teacher_from : str
        Results folder of an earlier run. If given, each subject and fold loads the
        teacher that this run saved, instead of training it again; see
        `mtp.modeling.e2t.train.reuse_teacher`. Empty trains the teacher.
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
    halluc_kd: bool = False
    halluc_weight: float = 0.8
    halluc_head: str = field(default="linear", metadata={"choices": ("linear", "mlp", "conv")})
    halluc_time: bool = False
    halluc_mi: str = field(
        default="freeze", metadata={"choices": ("freeze", "train", "freeze_fusion")}
    )
    reuse_teacher_from: str = field(
        default="",
        metadata={
            "help": "results folder of an earlier run whose saved teachers to load "
            "instead of training them; default: train the teacher"
        },
    )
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
        check_choices(self)
        if len(set(self.target_axes)) != len(self.target_axes):
            raise ValueError(f"Duplicate target axes: {self.target_axes}")
        available = self._stream_axes()
        unknown = [axis for axis in self.target_axes if axis not in available]
        if unknown:
            raise ValueError(
                f"Unknown axes {unknown} for --target-stream {self.target_stream}; "
                f"available axes: {available}"
            )
        check_at_least(self, 1, "model_dim", "heads", "layers", "sinc_filters", "sinc_kernel")
        if self.model_dim % self.heads:
            raise ValueError(f"model_dim ({self.model_dim}) must be divisible by heads")
        check_at_least(self, 1, "batch_size", "me_epochs", "mi_epochs", "patience", "log_every")
        check_at_least(self, 0, "plot_trials", "torch_threads")
        check_at_least(self, 2, "n_folds")
        if any(not 0 <= f < self.n_folds for f in self.folds) or len(set(self.folds)) != len(
            self.folds
        ):
            raise ValueError(f"folds must be different numbers from 0 to {self.n_folds - 1}")
        if self.window_sec <= 0 or self.stride_sec <= 0:
            raise ValueError("window_sec and stride_sec must be positive")
        check_at_least(
            self,
            0,
            "feature_weight",
            "traj_weight",
            "temporal_weight",
            "teacher_eeg_aux_weight",
            "task_corr_weight",
            "new_task_corr_weight",
            "halluc_weight",
        )
        if self.reuse_teacher_from and (
            Path(self.reuse_teacher_from).resolve() == self.results_dir.resolve()
        ):
            # This run writes new tables into results_dir, which would replace the
            # tables of the run that the teachers come from.
            raise ValueError("reuse_teacher_from must be another folder than results_dir")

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
