"""E2T knowledge-distillation experiment, run with ``python -m mtp.modeling.e2t.train``.

The code was developed from our script ``run_e2t_kd_all_subjects_kfold.py`` (with
``e2t_core.py`` and ``e2t_kd_models.py``) and gives the same results. It has these
modules:

- `train`: the command line, which trains and tests the five models for each fold
  and subject.
- `config`: the settings of a run, `E2TConfig`.
- `models`: the E2T model (learnable band-pass filters, convolution, Transformer), the
  EEG-only student and the EEG+IMU teacher.
- `losses`: the regression loss and the two distillation losses.
- `data`: model input, cross-validation splits and sliding windows.
- `training`: the training loop, prediction and scoring.
- `results`: checkpoints, predictions, plots and the CSV tables.
- `names`: the model names in the results and their labels in tables and figures.
- `tracking`: optional logging to Weights & Biases (``--wandb``).
- `report`: summary tables and figures of a finished run
  (``python -m mtp.modeling.e2t.report``).
- `controls`: no-EEG baselines and the saved MI models run on other trials' EEG,
  which show how much of a score needs the EEG
  (``python -m mtp.modeling.e2t.controls``).
"""
