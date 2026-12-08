# Contributing

## Before you commit

```bash
ruff format
ruff check
python -m pytest
```

`make format`, `make lint` and `make test` do the same if you have GNU make. While you work, `python -m pytest -m "not slow"` runs only the unit tests and takes a few seconds.

## Code style

- Docstrings follow the [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html). Put array shapes and units in the `Parameters` and `Returns` sections, for example `eeg : ndarray, shape (n_trials, n_channels, n_samples)`.
- Every module, class and public function has a docstring. Private helpers (names starting with `_`) only need one when what they do is not obvious.
- Keep comments for what the code cannot say by itself, usually why something is done in a surprising way. Explanations of what a function does belong in its docstring.
- Ruff checks formatting, import order and docstrings, so `ruff check` catches most style problems.

## When a change alters the results

`tests/test_golden.py` runs every baseline on small random data and compares the result tables with the ones saved in `tests/golden/`. `tests/test_e2t_golden.py` does the same for the E2T experiment with `tests/golden_e2t/`. If one fails, your change altered the results.

If that is a mistake, fix the change. If you meant to change the results, regenerate the tables and say why in the commit message:

```bash
python tests/make_golden.py       # baselines
python tests/make_golden_e2t.py   # E2T experiment
```

Keep such changes in their own commit, so the history shows which commit changed the results.

## Settings and data

| Content | Location |
|---|---|
| Settings of the baselines (`Config`) | `mtp/modeling/baselines/config.py` |
| Settings of the E2T experiment (`E2TConfig`) | `mtp/modeling/e2t/config.py` |
| Recording constants, data folders, and the functions that convert settings into command-line options | `mtp/config.py` |
| Code of one experiment | `mtp/modeling/<experiment>/`, where `config.py` holds its settings and `train.py` its command line |
| Code used by more than one experiment | `mtp/modeling/`, for example `metrics.py` and `device.py` |

Each field of a settings class is also a command-line option. A new setting requires a default value that preserves the current behavior and an entry in the `Attributes` section of its class.

Never commit data. `data/` is ignored by git, and the recordings are human-subject data.

## AI coding assistants

GitHub Copilot reads the rules in `.github/copilot-instructions.md` by itself; `AGENTS.md` and `CLAUDE.md` point other tools to the same rules. Add to that file when an AI tool repeats the same mistake. The rules lower the risk but do not remove it: read an AI tool's changes before you commit them, as you would your own.
