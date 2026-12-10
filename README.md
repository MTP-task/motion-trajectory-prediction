# Motion Trajectory Prediction (MTP)

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This repository contains the experiment program, the preprocessing notebooks and the model-training code of an EEG-based **3D movement trajectory prediction** project. The project decodes continuous movement information from the EEG during **motor execution (ME)** and **motor imagery (MI)**. Some of the training methods also use the signals of inertial measurement units (IMUs).

In the experiment, participants sat at a table with four numbered ping-pong balls in front of them. When a ball's number appeared on screen, they either reached out and picked it up (ME) or kept still and only imagined doing so (MI). Throughout, 64-channel EEG was recorded. During real reaches, a Kinect camera tracked the shoulder, elbow and wrist, and two IMUs on the arm measured its angular velocity. Each subject performed about 240 real and 240 imagined reaches. The design of the experiment is described in [Participants and experimental paradigm](https://docs.google.com/document/d/1y3-T7zNQfSTVXOaqpaMZzKOZvc6PtGJ4gtaEkH0EEes/edit?usp=sharing).

The models take five seconds of EEG, starting at the go cue, and predict the velocity of the shoulder, elbow and wrist in x, y and z, 30 times a second. The go cue is the trigger that the task program sends when the camera starts recording, after the ball's number has been shown. Our figures call this moment "onset", but it is not the start of the movement. The main question is whether real reaches, and the IMU signals recorded during them, help a model decode imagined ones.

## Method

### Overall workflow

```text
ME/MI experiment + EEG, Kinect/camera, and IMU recordings
                          │
                          ▼
Step 1: EEG artifact processing / ICA / epoching
                          │
                          ▼
Step 2: Movement-label cleanup / trial rejection
                          │
                          ▼
Step 3: Match EEG epochs, labels, and trajectory sequences
                          │
                          ▼
Step 4: Train the baselines and the E2T experiment, and evaluate 3D trajectory decoding
```

### Recording the data

`experimental_program/` contains the code of the movement experiment and of the IMU recording. It runs on the lab PC that records the data.

| File | Description |
|---|---|
| `arduino_imu/MPU6050_calAngle.ino` | Arduino firmware for two MPU6050 sensors (I²C addresses `0x68` and `0x69`). It calibrates the gyroscope offsets and streams the accelerometer and angular-velocity measurements over serial at about 100 Hz. |
| `experiment_task/MI_pygame_kinect_main.py` | The ME/MI task in Pygame, with visual cues, serial triggers, camera or Kinect tracking, and synchronized IMU recording. Odd-numbered blocks run **ME** trials with Kinect tracking; even-numbered blocks run **MI** trials with webcam capture. |

The experiment script reads its settings, such as the subject, the block, the stimulus timing, the number of trials and the serial ports, from a local `config.json`. **This configuration file is not included in the repository.** The recordings are written to `./data/<subject>_block_<block>_MTPTask.xlsx`, with the sheets `frames` and `imu_100hz`.

### Preparing the data

The recordings are processed in four steps. The first three are Jupyter notebooks, run one subject at a time; the fourth is the `mtp` package in this repo.

| Step | Code | What it does |
|---|---|---|
| 1 | `notebooks/step1_ICA_Epoch.ipynb` | Prepares the EEG epochs and handles artifacts. It filters the EEG (0.1 to 50 Hz, 50 Hz notch), re-references it to two external electrodes, cuts epochs around the go cue and removes artifacts such as eye movements and muscle activity with independent component analysis (ICA) |
| 2 | `notebooks/step2_LabelNoiseRemoval.ipynb` | Cleans the movement-trajectory labels. It converts the camera positions into joint velocities, filters them, and records the real reaches with jerky movement so that step 3 can reject them |
| 3 | `notebooks/step3_get_epoch_label.ipynb` | Separates the ME and MI EEG epochs, removes the auxiliary EEG channels, applies the ME trial rejections recorded in step 2, and aligns the trajectories with the order of the EEG event labels. It exports the arrays for model training |
| 4 | `python -m mtp.modeling.baselines.train` and `python -m mtp.modeling.e2t.train` | Builds the model input, trains and tests the models, and saves the results |

Step 3 reads the ICA-cleaned EEG epochs (`.fif`), the trajectories (`.pkl`) and, for ME, the rejected-trial labels (`.pkl`). It crops the EEG epochs to −2 to 7 s and keeps 150 time points of each trajectory (5 s at 30 Hz). The file paths and the choice of subjects and conditions are set inside the notebook. For each subject and condition (`ME` or `MI`), it saves:

```text
EEG_data_<subject>_<condition>.npy
trajectory_<subject>_<condition>.npy
labels_clean_<subject>_<condition>.npy
```

In step 4, the EEG of each trial (−2 to 7 s around the go cue) is split into six frequency bands: 0.5–1, 1–4, 4–8, 8–13, 13–30 and 30–45 Hz. Each band is filtered over the whole epoch before the 0–5 s window is extracted, so the edge effects of the filter fall outside the window that the model uses. This holds for the bands from 1 Hz up. For the slowest band (0.5–1 Hz), 2 s of EEG on each side of the window is too short, so this band is still distorted inside the window, most at its start (by about 1 SD in a test with random noise). Each band is then normalized per trial and channel.

**A note on the imagined trials.** An imagined reach has no movement to measure, so each MI trial is given a target curve instead. Step 2 in this repo gives every imagined trial the same target: the average of that subject's real reaches to the same ball. In our current data (November 2026), the MI targets are made with a different method. The code of this method will be added to this repo. Each subject has 24 target curves, one per ball in each of the 6 MI runs (40 trials per run, 10 per ball), and the trials of one ball within a run share the same curve. Each curve has the shape of a single real reach, not an average, but it is not one of the ME trials in this data. The EEG, labels and ME targets did not change. Because the curve changes with the run, a model could also learn the run from slow changes in the EEG over the session, which is not imagery. Either way the MI targets are not measured movements, and a model can score well on MI by recognizing which ball was imagined. Keep this in mind when you compare ME and MI results.

### Models

All deep models share an EEG encoder, a CNN-TCN. It runs temporal convolutions on each frequency band, combines the 64 channels with a spatial convolution, and models the time course with dilated temporal convolutions (a temporal convolutional network, TCN). Models that also use the IMU have an IMU encoder and a block that fuses the two. During MI there is no IMU signal, so these models receive zeros in its place.

Each baseline tests one idea:

| # | What it trains | Runs by default |
|---|---|---|
| 0 | Time-lagged multiple linear regression (MLR) from the EEG, with optional ridge regularization (on by default) | yes |
| 1 | A CNN-TCN on the MI EEG only | yes |
| 2 | A CNN-TCN pretrained on the ME EEG, then fine-tuned on MI (EEG only) | yes |
| 3 | An EEG and IMU fusion model pretrained on ME, then fine-tuned on MI with the IMU set to zero | yes |
| 4 | A multimodal teacher (EEG and IMU) and an EEG-only student trained with knowledge distillation on ME, then the student fine-tuned on MI | no |
| 5 | The full model: Baseline 4 with lag-aware fusion, subject adaptation (a learned scale and shift for each subject) and alignment to ME prototypes | no |
| 6 | Baseline 3 with bidirectional cross-modal multi-head attention fusion: the EEG attends to the IMU, and the IMU to the EEG | yes |
| 7 | Baseline 3 with standard multi-head self-attention over the fused EEG and IMU features | yes |

`mtp/modeling/baselines/baselines.py` describes each one in more detail.

### Training and scoring

The models are trained and tested for each subject separately. Each subject's trials are split into about 70% for training, 15% for validation and 15% for testing, with the same proportion of balls in each part. Training stops when the validation loss stops improving, and the best weights are kept. The loss combines the error in each velocity with how well the shape of the predicted curve follows the real one.

The models are scored on the test trials with the Pearson correlation (r), the RMSE and the MAE between predicted and real velocity, for each joint and axis. The main score of each baseline is on the MI test trials.

### The E2T distillation experiment

A second, separate experiment (`python -m mtp.modeling.e2t.train`) asks the same question with a different model and with knowledge distillation. Its model is E2T (EEG-to-Trajectory Transformer): learnable band-pass filters on each EEG channel, a convolution across channels and a Transformer over time. It sees 3-second windows of EEG every 0.5 s and predicts the velocities of each window; the windows of a trial are averaged back into the whole 5-second trial for scoring.

For every subject it trains:

| Model | What it is |
|---|---|
| `B1_MI_only` | E2T trained on MI only |
| `ME_EEG_only_control` → `B2_ME_EEG_to_MI` | E2T trained on ME, then fine-tuned on MI |
| `ME_EEG_IMU_teacher` | A teacher that sees EEG and IMU, trained on ME |
| `ME_KD_feature` → `Feature_KD_to_MI` | An EEG-only student that learns from the labels and from the teacher's predictions and fused features, then fine-tuned on MI |
| `ME_KD_new` → `New_KD_to_MI` | As above, but it copies the teacher's EEG-only features and also matches the shape of its curves over time (CCC) |

Only the teacher ever sees the IMU, and only on ME trials. All students start from the same weights. Instead of one split, the experiment uses 5-fold cross-validation: each trial is tested in exactly one fold, and the results are given as mean and standard deviation over the folds. The code was developed from our script `run_e2t_kd_all_subjects_kfold.py`, and it gives the same results.

## Usage

### Setup

We use a conda environment named `torchEEG`, with Python 3.14. To create it:

```bash
conda create -n torchEEG python=3.14 -y
conda activate torchEEG
python -m pip install -r requirements.txt
```

`requirements.txt` pins every package, because other versions can change the results slightly. It installs the CUDA 12.8 build of PyTorch, which uses an NVIDIA GPU if there is one and the CPU otherwise (on Windows or Linux). In VS Code, new terminals in this folder open in `torchEEG`.

The notebooks and the experiment program contain local file paths and hardware-dependent settings, such as the serial ports. Update these for your computer before you run them. The tables above describe steps 1 and 2 only at a high level; the cells of their notebooks contain the complete processing parameters.

### Data

The recordings are not in this repository. Our dataset contains the raw EEG and camera recordings of subjects 8 to 28, without subjects 12, 20 and 27, and the same data after preprocessing steps 1 to 3. The dataset will be uploaded to our NX server, and a link to it will be added here.

Put the output of step 3 in `data/processed/`, in the subfolders `EEG_data/`, `Kinematics_data/label/` and `Kinematics_data/trajectory/`. If all the files are in one folder instead, pass that folder with `--data-dir`. `references/data_dictionary.md` describes what is in each file.

### Training

From the repository root:

```bash
python -m mtp.modeling.baselines.train                                 # subject s026, the default baselines
python -m mtp.modeling.baselines.train --subject s008 s009 --baselines 3 6 7
python -m mtp.modeling.baselines.train --subject all --skip-existing   # every subject; skips finished subjects
python -m mtp.modeling.baselines.train --data-dir path/to/step3_output # all files in one folder
```

The older command `python -m mtp.modeling.train` runs the same code.

`--target-stream` sets what the models predict: the velocity (Vx, Vy and Vz) of the `shoulder`, `elbow` or `wrist` alone, or of all three joints together (`all_xyz`, the default). `imu` gives the 6 IMU angular velocities, and `all_kin` the three joints and the IMU together.

Every setting, from the number of epochs to the loss weights, can be changed on the command line; `--help` lists them with their defaults.

On the same machine, a run with the same settings and seed gives exactly the same results every time. Results on a CPU and on a GPU differ slightly from each other.

### Results

The results of each subject are saved in `reports/baseline_results/baseline_results_<subject>_multihead.xlsx`, with a log of the run next to it. The Excel file has four sheets:

- `summary`: one row per evaluation, with the mean r, RMSE and MAE
- `axis_metrics`: the same scores for each joint and axis
- `stages`: the training and validation loss of every epoch
- `config`: every setting used for the run, the git commit of the code and the library versions

### The E2T experiment

```bash
python -m mtp.modeling.e2t.train --subject s013 --folds 0     # one subject, one fold
python -m mtp.modeling.e2t.train --skip-existing              # all subjects and folds; resumes
```

The older command `python -m mtp.modeling.train_e2t` runs the same code.

With the default settings, each of the 8 training stages runs 100 to 200 epochs, and an epoch takes about 3.5 s on a laptop RTX 4060. One subject and fold therefore takes one to two hours, and the full run of 18 subjects and 5 folds takes about a week. `--skip-existing` skips the subject-fold pairs that are already finished, so an interrupted run can be resumed. `--help` lists every setting.

Results go to `reports/e2t_kd/` (change it with `--results-dir`):

- `fold_<k>/<subject>/`: `summary.csv` (r, RMSE, MAE and NRMSE of each model), `axis_metrics.csv` (the same per joint and axis), `training_history.csv` (losses of every epoch), `run.log`, `run_config.json` (the settings, the git commit of the code and the library versions), `split_indices.npz`, and the folders `predictions/` and `checkpoints/`
- `fold_<k>/*_all_subjects.csv`: the tables of all finished subjects in that fold
- `*_all_folds.csv` and `*_mean_std_by_subject.csv`: all folds, and the mean and SD over folds per subject and model

`--target-stream` sets what the models predict. The default, `all_xyz`, is the 9 joint velocities: x, y and z of the shoulder, elbow and wrist. `shoulder`, `elbow` and `wrist` give one joint, and `shoulder_elbow`, `shoulder_wrist` and `elbow_wrist` two. `imu` gives the 6 IMU signals, and `all_kin` all 15 outputs, as in our results slides. The teacher always receives the IMU signals as input, so when they are also outputs it can copy them, and its scores on them are not a fair comparison with the students.

To predict only some of these axes, list them with `--target-axes` in the order you want, for example `--target-axes wrist_Vz elbow_Vx`. An invalid name gives an error that lists the valid names. The tables, plots, predictions and checkpoints then contain only these axes, in this order. Each results folder contains one set of axes: if it already has results for other axes, the command stops and asks for another `--results-dir`.

```bash
python -m mtp.modeling.e2t.train --subject s013 --folds 0 --target-stream elbow_wrist --results-dir reports/e2t_elbow_wrist
python -m mtp.modeling.e2t.train --subject s013 --folds 0 --target-axes wrist_Vz elbow_Vx --results-dir reports/e2t_two_axes
```

To summarize a run as in our results slides:

```bash
python -m mtp.modeling.e2t.report --results-dir reports/e2t_kd
```

This creates a `report/` folder in the results folder. It contains:

- r as mean ± SD over subjects, and the RMSE, MAE and NRMSE of each model. Each subject contributes one value: its mean over the folds.
- r for each axis.
- Paired comparisons of the MI models: the mean Δr with its 95% CI, a paired t-test and the number of subjects who improved.
- The same comparisons for each axis, with Holm's correction.
- Figures of r for each axis, with stars for the significant differences.

#### Controls: how much of the score comes from the EEG?

Every trial follows the same movement at about the same time after the go cue, so a prediction that does not use the EEG can already score a high r. To see what the EEG adds:

```bash
python -m mtp.modeling.e2t.controls --results-dir reports/e2t_kd
```

For every finished subject and fold, on the same test trials, it scores:

- Two baselines that do not use the EEG: the mean trajectory of the training trials, and the mean trajectory of the trial's own ball. The second baseline is given the true ball, so it shows the best score that a perfect ball decoder could reach.
- The saved MI models, run again with the EEG of another trial (`other_trial`) or of a trial of another ball (`other_class`). If the score drops only slightly, the model makes little use of the EEG of the trial itself.

Two further scores show whether a prediction contains information about the trial or the ball:

- `residual_r`: r after the mean trajectory is subtracted from both curves. A value of 0 means no information beyond the mean trajectory.
- `class_accuracy`: how often a prediction is closest to the template of its own ball (chance is about 0.25). The model's average prediction is subtracted first, so a bias that the model has on every trial does not decide the ball.

The tables are saved in `controls/` in the results folder. The command can be run while the experiment is in progress: it skips the subjects and folds that are already done.

#### Logging to Weights & Biases

Add `--wandb` to send every subject and fold to [wandb.ai](https://wandb.ai): the losses of every epoch, the test scores and the result tables. Each subject and fold is one run, named for example `s013-fold0`, in a group named after the results folder.

1. Copy `sample.env` to `.env` and set `WANDB_API_KEY` to your API key from https://wandb.ai/authorize. `.env` is ignored by git.
2. Run with `--wandb`, for example `python -m mtp.modeling.e2t.train --wandb --skip-existing`.

Without a key, the runs are saved offline in `<results-dir>/wandb/`; upload them later with `wandb sync <results-dir>/wandb/offline-run-*`. `.env` is read again before each subject and fold, so a key added during a long run is used from the next one. Logging does not change the results.

### Tests

```bash
python -m pytest
```

The tests check data loading, the metrics and the models, and run every baseline and the E2T experiment on small random data to check that the results do not change. They take about eight minutes on a laptop CPU.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the code style and how to work with the tests. [docs/code_map.md](docs/code_map.md) shows where each step of the method is in the code, and which test checks it.

## Project layout

```
├── LICENSE
├── Makefile               <- Shortcuts: make requirements, test, lint, format (needs GNU make)
├── README.md
├── CONTRIBUTING.md        <- Code style and how to work with the tests
├── .github                <- copilot-instructions.md: the rules for AI coding assistants
├── AGENTS.md, CLAUDE.md   <- Point other AI tools to the same rules
├── pyproject.toml         <- Package metadata and the ruff and pytest settings
├── requirements.txt       <- Dependencies; the libraries that affect results are pinned
├── sample.env             <- Template for .env, the private settings such as the wandb key
│
├── data                   <- Local data, not in git
│   ├── external
│   ├── interim
│   ├── processed          <- Step 3 output: EEG_data/, Kinematics_data/{label,trajectory}/
│   └── raw
│
├── docs                   <- code_map.md: where each step of the method is in the code
├── models                 <- Trained models
├── notebooks              <- Steps 1 to 3
├── references             <- data_dictionary.md (the step 3 files) and its two figures; protocols and manuals also belong here
├── reports                <- Generated results
│   ├── baseline_results   <- Excel results and logs from step 4
│   └── figures
│
├── experimental_program   <- Code for the lab PC that runs the experiment
│   ├── arduino_imu        <- Firmware for the MPU6050 IMUs
│   ├── experiment_task    <- The pygame and Kinect task
│   └── requirements.txt
│
├── tests
│   ├── golden             <- Expected results for the golden test of the baselines
│   ├── golden_e2t         <- Expected results for the golden test of the E2T experiment
│   ├── harness.py         <- Mock data, running the command line, comparing results
│   ├── make_golden.py     <- Regenerates tests/golden/
│   ├── make_golden_e2t.py <- Regenerates tests/golden_e2t/
│   └── test_*.py
│
└── mtp                    <- The Python package
    ├── config.py          <- Recording constants, folders, and the helpers that turn
    │                         settings into command-line options
    ├── dataset.py         <- Loads the step 3 output, builds targets, splits, scales
    ├── features.py        <- EEG filter bank, cropping and normalization
    ├── provenance.py      <- The git commit and library versions saved with each result
    └── modeling           <- One folder per experiment, and the code they share
        ├── metrics.py     <- Scores: r, RMSE and MAE
        ├── device.py      <- Chooses the CPU or the GPU
        ├── train.py       <- The older command of the baselines; runs baselines/train.py
        ├── train_e2t.py   <- The older command of the E2T experiment; runs e2t/train.py
        ├── baselines
        │   ├── train.py       <- Command-line entry point
        │   ├── config.py      <- Settings of a run (Config)
        │   ├── baselines.py   <- One function per baseline
        │   ├── experiment.py  <- Data, loaders and results shared by the baselines of a subject
        │   ├── objectives.py  <- What each training stage computes per batch
        │   ├── training.py    <- The training loop
        │   ├── losses.py      <- Regression loss and prototype alignment loss
        │   ├── models.py      <- The model of each deep baseline
        │   ├── encoders.py    <- EEG and IMU encoders
        │   ├── fusion.py      <- Blocks that fuse EEG and IMU features
        │   ├── linear.py      <- Baseline 0
        │   └── results.py     <- Result tables and the Excel export
        └── e2t
            ├── train.py    <- Command-line entry point
            ├── config.py   <- Settings of a run (E2TConfig)
            ├── models.py   <- E2T, its EEG-only student and its EEG+IMU teacher
            ├── losses.py   <- Regression loss and the two distillation losses
            ├── data.py     <- Model input, cross-validation splits, sliding windows
            ├── training.py <- Training loop, prediction and scoring
            ├── results.py  <- Checkpoints, predictions, plots and CSV tables
            ├── names.py    <- Model names in the results and their labels
            ├── tracking.py <- Optional logging to Weights & Biases
            ├── report.py   <- Summary tables and figures of a finished run
            └── controls.py <- No-EEG baselines and other-trial-EEG controls of a run
```
