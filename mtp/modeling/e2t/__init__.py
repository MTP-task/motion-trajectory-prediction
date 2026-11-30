"""E2T knowledge-distillation experiment, run with ``python -m mtp.modeling.train_e2t``.

A port of ``run_e2t_kd_all_subjects_kfold.py`` (with ``e2t_core.py`` and
``e2t_kd_models.py``) that gives the same numbers:

- `models`: the E2T model (learnable band-pass filters, convolution, Transformer), the
  EEG-only student and the EEG+IMU teacher.
- `losses`: the regression loss and the two distillation losses.
- `data`: model input, cross-validation splits and sliding windows.
- `training`: the training loop, prediction and scoring.
- `results`: checkpoints, predictions, plots and the CSV tables.
"""
