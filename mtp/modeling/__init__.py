"""The experiments, one subpackage each, and the code they share.

- `baselines`: baselines 0 to 7.
- `e2t`: the E2T knowledge-distillation experiment.
- `metrics`: the scores, used by every experiment.
- `device`: the choice of the CPU or the GPU.

A new experiment goes into a new subpackage with its own ``train`` module, so that
its code does not mix with that of the others.
"""
