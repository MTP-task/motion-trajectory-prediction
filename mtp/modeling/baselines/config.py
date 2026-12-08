"""Settings of the baselines.

Every field of `Config` is also a command-line option of
``python -m mtp.modeling.baselines.train``.
"""

from dataclasses import dataclass, field
from pathlib import Path

from mtp.config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TARGET_STREAMS,
    check_at_least,
    check_choices,
)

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
        Split the EEG into the frequency bands in `mtp.config.BANDS`. If False, the
        models receive one broadband signal.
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
        check_choices(self)
        self._check_ranges()

    def _check_ranges(self):
        for name in ("test_fraction", "val_fraction"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)}")
        check_at_least(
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
