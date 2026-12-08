# Instructions for AI coding assistants

These rules are for GitHub Copilot and any other AI tool that works in this repository. The team pulls each other's work, so a change that breaks one of these rules reaches everyone. If a request would break a rule, say so and ask before you continue.

## The project in short

- It decodes arm velocity (shoulder, elbow and wrist; x, y and z; 30 times a second for 5 s) from 64-channel EEG, during real reaches (ME) and imagined reaches (MI). README.md explains the method.
- `mtp/` is the Python package. `python -m mtp.modeling.baselines.train` runs baselines 0 to 7 (code in `mtp/modeling/baselines/`), and `python -m mtp.modeling.e2t.train` runs the E2T knowledge-distillation experiment (code in `mtp/modeling/e2t/`).
- `notebooks/` are data-preparation steps 1 to 3. `experimental_program/` runs on the lab PC that records the data.
- The settings of a run are `Config` in `mtp/modeling/baselines/config.py` and `E2TConfig` in `mtp/modeling/e2t/config.py`; each field becomes a command-line option. `mtp/config.py` holds the constants that every experiment shares.

## Never

- Never commit data, results or secrets. That means `data/`, anything made from the recordings (result tables, predictions, checkpoints, plots of subjects, `wandb/` folders, including the ones in `reports/` and `models/`), `.env` and `context/`. The recordings are human-subject data. Never print what is in `.env`.
- Never force-push or rewrite history that is already pushed.
- Never edit `tests/golden/` or `tests/golden_e2t/` by hand, loosen a test's tolerance, or skip or delete a test to make the tests pass. A failing golden test means the results changed: find the cause.
- Never change the versions in `requirements.txt` unless asked. Other versions change the results slightly; going from scipy 1.16 to 1.18 did.

## Ask first

- Changing a default setting, the name of a command-line option, an output file or column, or the data format.
- Adding a dependency.
- Deleting or moving files, or changing code that the request is not about.
- Anything that changes results. The E2T code was developed from our script `run_e2t_kd_all_subjects_kfold.py` and must give the same results, so "improvements" to how it computes need their own, agreed change.
- Starting a run on the real data. One subject and fold takes 1 to 2 hours, the whole E2T experiment about a week, and the GPU may already be busy with a run.

## Steps and approval

- Work in small steps, one commit each. After each step, show the person what changed and why. They approve every step before it is pushed: never push or merge without their approval.
- A job that needs more than a few commits goes on a new branch made from the current one. Merge it back only when all of its problems are solved and the person agrees.

## Keep the meaning of the text

- Do not soften, drop or reword a scientific caveat while you edit the text around it. In this repo: the teacher receives the IMU as input, so its scores on IMU outputs are not a fair comparison with the students; the MI targets are not measured movements; a prediction that ignores the EEG already scores a high r (see the E2T controls).
- Write documentation for a new lab member, not from your own machine: no personal paths, user names, links to local files, or the state of your environment ("if you already have ...").
- Keep the quirks of the data as they are. For example, the step 3 files spell the wrist key `wirst`.

## Writing style

- Use formal, plain English. Many readers are not native speakers, so keep the sentences short and prefer exact words to casual ones (for example "subtracted" rather than "taken out", and "results" rather than "numbers").
- This repository is our project, so refer to its code, data and slides as ours ("our original script", "our results slides"). Avoid wording that makes them sound like someone else's, such as "the lab script", "a port of" or "the file we received".
- Do not guess about our data or methods. If a detail is known but not yet documented, state that it will be added.

## How to make a change

- One purpose per commit. Keep the change small and on topic; do not reformat or rename code that has nothing to do with it.
- Follow CONTRIBUTING.md: NumPy-style docstrings, comments only to say why, and new settings with a default that keeps the current behavior.
- Match the style of the text around your change (see "Writing style" above).
- Before you call a change done, run these in the `torchEEG` conda environment and report any failure as it is:

  ```bash
  ruff format
  ruff check
  python -m pytest -m "not slow"   # a few seconds
  python -m pytest                 # all tests, about 8 minutes on a laptop CPU
  ```

- If you meant to change the results, regenerate the golden tables in a commit of their own and say why (see CONTRIBUTING.md).
- Commit messages: a short subject that starts with a verb ("Add ...", "Fix ..."), then a body that says why. If an AI tool wrote a large part of the change, say so, for example with a `Co-Authored-By:` line.
