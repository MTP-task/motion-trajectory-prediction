"""Baselines 0 to 7, run with ``python -m mtp.modeling.baselines.train``.

It has these modules:

- `train`: the command line, which runs the selected baselines for each subject.
- `config`: the settings of a run, `Config`.
- `experiment`: the data, loaders, training settings and results of one subject,
  shared by every baseline.
- `baselines`: one function per baseline; it describes each one.
- `linear`: Baseline 0, linear regression from time-lagged EEG.
- `encoders`, `fusion` and `models`: the EEG and IMU encoders, the blocks that fuse
  them and the whole models.
- `objectives`: what each training stage computes per batch.
- `losses`: the regression loss and the prototype alignment loss.
- `training`: the training loop with early stopping.
- `results`: the result rows and the Excel file.
"""
