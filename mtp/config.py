"""Constants and settings helpers shared by every experiment.

The module-level constants describe the recordings and stay the same for every run. EEG
is sampled at ``EEG_FS`` = 512 Hz and the velocity targets at ``TRAJ_FS`` = 30 Hz. Each
epoch covers -2 to 7 s around movement onset, and the models use the part from 0 to 5 s:
``MODEL_EEG_SAMPLES`` = 2560 EEG samples and ``TARGET_LEN`` = 150 velocity samples. The
IMU gives ``IMU_DIM`` = 6 signals: rotation velocity around x, y and z at the elbow and
at the wrist.

`TRAJECTORY_STREAMS` lists the signals in the step 3 trajectory files, with their key in
the file and the names of their outputs. `TARGET_STREAMS` lists the signals that make up
each choice of the ``target_stream`` setting, in output order.

Each trial has a label from 101 to 104 for its target, ball 1 to 4.
`LABEL_TO_TARGET_ID` turns the labels into the target indices 0 to 3 used in the code.

The ``*_DIR`` constants are the folders of the Cookiecutter Data Science layout. The step 3
output goes in ``PROCESSED_DATA_DIR`` and the results in ``REPORTS_DIR``.

The settings of each experiment are in its own package: `Config` in
`mtp.modeling.baselines.config` and `E2TConfig` in `mtp.modeling.e2t.config`. The
functions in this module check such settings and turn each of their fields into a
command-line option; see ``python -m mtp.modeling.baselines.train --help`` and
``python -m mtp.modeling.e2t.train --help``.
"""

import argparse
from dataclasses import fields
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

LABEL_TO_TARGET_ID = {101: 0, 102: 1, 103: 2, 104: 3}
N_TARGETS = len(LABEL_TO_TARGET_ID)


def check_choices(cfg):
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


def check_at_least(cfg, minimum, *names):
    """Check that each of the fields `names` of `cfg` is at least `minimum`."""
    for name in names:
        if getattr(cfg, name) < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {getattr(cfg, name)}")


def add_config_arguments(parser: argparse.ArgumentParser, config_cls, skip=("subject",)):
    """Add a command-line option for each field of a settings class.

    Field names become options with dashes, so ``pretrain_epochs`` becomes
    ``--pretrain-epochs``. Boolean fields have a pair of options, such as
    ``--use-filterbank`` and ``--no-use-filterbank``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to.
    config_cls : type
        The settings class of an experiment, such as `Config` or `E2TConfig`.
    skip : tuple of str
        Fields to leave out.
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


def config_from_args(args: argparse.Namespace, config_cls, skip=("subject",), **overrides):
    """Build a settings object from parsed command-line arguments.

    Options that were not given keep their default values.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments parsed with the options from `add_config_arguments`.
    config_cls : type
        The settings class of an experiment, such as `Config` or `E2TConfig`.
    skip : tuple of str
        Fields not to read from `args`. ``subject`` is skipped by default because the
        command line accepts several subjects; pass one in `overrides` instead.
    **overrides
        Field values that take precedence over `args`.

    Returns
    -------
    object
        An instance of `config_cls`.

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
