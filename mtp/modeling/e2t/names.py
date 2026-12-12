"""Names of the E2T models in the result files, and their labels in tables and figures.

Each name is a column value in ``summary.csv`` and part of the file names of the
predictions, checkpoints and plots, so it must not change between runs.
"""

B1_MI_ONLY = "B1_MI_only"
ME_EEG_ONLY = "ME_EEG_only_control"
B2_ME_TO_MI = "B2_ME_EEG_to_MI"
TEACHER = "ME_EEG_IMU_teacher"
# One student per distillation mode of `mtp.modeling.e2t.losses.KD_MODES`.
KD_ON_ME = {"feature": "ME_KD_feature", "new": "ME_KD_new", "halluc": "ME_KD_halluc"}
KD_TO_MI = {"feature": "Feature_KD_to_MI", "new": "New_KD_to_MI", "halluc": "Halluc_KD_to_MI"}

# Every model a run can train; a run trains only the ones its settings switch on.
MI_MODELS = (B1_MI_ONLY, B2_ME_TO_MI, *KD_TO_MI.values())
ME_MODELS = (ME_EEG_ONLY, TEACHER, *KD_ON_ME.values())

LABELS = {
    B1_MI_ONLY: "B1 MI-only",
    B2_ME_TO_MI: "B2 ME→MI",
    KD_TO_MI["feature"]: "MI Feature KD",
    KD_TO_MI["new"]: "MI New KD",
    KD_TO_MI["halluc"]: "MI Halluc KD",
    ME_EEG_ONLY: "ME EEG-only control",
    TEACHER: "ME EEG+IMU teacher",
    KD_ON_ME["feature"]: "ME Feature KD",
    KD_ON_ME["new"]: "ME New KD",
    KD_ON_ME["halluc"]: "ME Halluc KD",
}
