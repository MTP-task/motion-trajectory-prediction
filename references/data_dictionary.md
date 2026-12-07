# Data dictionary

This file describes the output of step 3, which the `mtp` package reads. The files are not in git, because they are human-subject data. Put them in `data/processed/` (see the README).

## Files

For each subject and condition (`ME`: real reaches, motor execution; `MI`: imagined reaches, motor imagery), step 3 writes three NumPy files:

| File in `data/processed/` | What it holds |
|---|---|
| `EEG_data/EEG_data_<subject>_<condition>.npy` | EEG epochs |
| `Kinematics_data/trajectory/trajectory_<subject>_<condition>.npy` | Joint velocities and IMU signals |
| `Kinematics_data/label/labels_clean_<subject>_<condition>.npy` | The ball of each trial |

The three files of one condition have the same trials in the same order. The code also finds the files when they are all in one folder, as on the lab PC.

There are 18 subjects: s008 to s011, s013 to s019, s021 to s026 and s028. There is no s012, s020 or s027. All files together take about 19 GB.

## Time

In every file, t = 0 is the trigger (101 to 104) that the task program sends when the camera starts recording, after the ball's number has been shown (the go cue). We call this moment "onset" (as in `kinematics_axes.png`), but it is not a detected movement onset. A tick sound then paces the movement: it plays after 5, 40, 75 and 110 camera frames, about 0.17, 1.33, 2.5 and 3.67 s at 30 frames per second. A real reach has four parts that follow the ticks (reach, rotate clockwise, rotate counter-clockwise, return), so the arm is back at about 4.8 s. The task code is in `experimental_program/experiment_task/`: odd-numbered blocks are real reaches tracked with the Kinect, even-numbered blocks are imagined reaches.

## EEG: `EEG_data_<subject>_<condition>.npy`

- `float64` array of shape `(n_trials, 64, 4609)`, in volts.
- 4609 samples at 512 Hz, from −2 to 7 s (9 s × 512 Hz, plus one). The models use 0 to 5 s: samples 1024 up to but not including 3584, which is 2560 samples.
- 64 channels of the BioSemi cap. The file holds no channel names; the order is the one of the recording:
  Fp1, AF7, AF3, F1, F3, F5, F7, FT7, FC5, FC3, FC1, C1, C3, C5, T7, TP7, CP5, CP3, CP1, P1, P3, P5, P7, P9, PO7, PO3, O1, Iz, Oz, POz, Pz, CPz, Fpz, Fp2, AF8, AF4, AFz, Fz, F2, F4, F6, F8, FT8, FC6, FC4, FC2, FCz, Cz, C2, C4, C6, T8, TP8, CP6, CP4, CP2, P2, P4, P6, P8, P10, PO8, PO4, O2.
- The external electrodes EXG1 to EXG8 are not included. The average of EXG1 and EXG2 is the reference.
- Step 1 filtered the EEG from 0.1 to 50 Hz with a 50 Hz notch and removed artifacts with ICA (components labeled by ICLabel).

## Velocities and IMU: `trajectory_<subject>_<condition>.npy`

A Python dict saved with `np.save`. Load it with `np.load(path, allow_pickle=True).item()`. Loading a pickle can run code, so only load files that come from our own pipeline.

| Key | Shape | Unit | What it is |
|---|---|---|---|
| `shoulder` | `(n_trials, 150, 3)` | m/s | Velocity of the shoulder in x, y and z |
| `elbow` | `(n_trials, 150, 3)` | m/s | Velocity of the elbow in x, y and z |
| `wirst` | `(n_trials, 150, 3)` | m/s | Velocity of the wrist in x, y and z. The key is spelled `wirst` in the files. |
| `IMU` | `(n_trials, 150, 6)` | rad/s | Rotation velocity around x, y and z of the elbow IMU, then of the wrist IMU |

- All arrays are `float64`, with 150 samples at 30 Hz, at 0, 1/30, ..., 149/30 s. The sample at 5 s is missing: it was left out by mistake when the trials were cut (`[0:150]` instead of `[0:151]`), so the last sample is at about 4.97 s.
- A Kinect v1 camera tracked the joint positions at 30 frames per second, and two MPU6050 IMUs on the arm measured its rotation. Step 2 low-pass filtered both at 2 Hz (4th-order Butterworth, run forward and backward) and turned the positions into velocities.
- `kinematics_axes.png` sketches the directions of x, y and z ("Frame Converted") and the IMU rotation around each of them, and lists the columns in the same order as this table.
- In the code, the outputs are called `shoulder_Vx` to `wrist_Vz` and `IMU_elbow_rotVx` to `IMU_wrist_rotVz` (`TRAJECTORY_STREAMS` in `mtp/config.py`).
- **In the MI files, these arrays are targets, not movements measured during the trial.** The subject kept still and only imagined the reach. See the note on the imagined trials in the README.

## Labels: `labels_clean_<subject>_<condition>.npy`

- `int32` array of shape `(n_trials,)`.
- 101, 102, 103 or 104 for ball 1, 2, 3 or 4. The code turns them into 0 to 3 (`LABEL_TO_TARGET_ID` in `mtp/config.py`).

## Trials per subject

- MI: always 240 trials, 60 per ball, recorded in 6 runs of 40.
- ME: 195 to 233 trials. Step 2 drops real reaches with jerky movement: a trial is dropped if the peak speed of any joint is above that joint's median + 3 × 1.4826 × MAD over the subject's ME trials.

## Our original plan and the files

`methodology_plan.png` shows the processing we first planned ("Current Methodology"). The files differ from it in places, and this dictionary follows the files:

- The EEG was filtered from 0.1 to 50 Hz, not 0.1 to 40 Hz, and it stays at 512 Hz instead of being down-sampled to 30 Hz.
- The frequency bands that `mtp` makes are different from the plan's (see the README).
- In our current data (November 2026), the MI targets are not the average of the subject's real reaches (see the README's note on the imagined trials).

## To be added

The following details are known to the team and will be added to this document:

- Which ICA components step 1 removed, and whether any were chosen by hand.
- How the MI targets were made, and the code that made them.
