# Code map

This page links each step of the method in the README to the code that does it and to the tests that check it. It gives function names rather than line numbers, so the links stay valid when the code changes.

All paths are relative to the repository root. Tests marked "golden" are checked by the golden tests (see the end of this page).

## Baselines: `python -m mtp.modeling.baselines.train`

| Step | Code | Checked by |
|---|---|---|
| Read the settings from the command line | `Config` in [mtp/modeling/baselines/config.py](../mtp/modeling/baselines/config.py); `main` in [mtp/modeling/baselines/train.py](../mtp/modeling/baselines/train.py) | [test_config.py](../tests/test_config.py), [test_cli.py](../tests/test_cli.py) |
| Find and load the step 3 files of a subject | `find_data_file`, `load_eeg_and_trajectory` and `load_labels_clean` in [mtp/dataset.py](../mtp/dataset.py) | `test_find_data_file_in_both_layouts`, `test_wrist_reads_the_wirst_key` |
| Build the targets (the chosen joints and axes) and the ball of each trial | `build_target_sequence` in [mtp/dataset.py](../mtp/dataset.py) | `test_target_streams`, `test_all_kin_order_and_names`, `test_unknown_label_is_rejected` |
| Split the trials into 70% training, 15% validation and 15% test, with the same proportion of balls in each | `stratified_split_indices` in [mtp/dataset.py](../mtp/dataset.py) | `test_split_is_stratified_and_disjoint` |
| Filter the EEG into six bands, extract 0–5 s, z-score and clip | `make_eeg_input` in [mtp/features.py](../mtp/features.py) | `test_filter_edge_effects_fall_outside_the_model_window` (bands from 1 Hz up; see the README for the slow band) |
| Scale the IMU and the targets with the training trials only | `_normalize_imu` in [mtp/dataset.py](../mtp/dataset.py); `fit_target_scaler`, called by `Experiment` in [mtp/modeling/baselines/experiment.py](../mtp/modeling/baselines/experiment.py) | `test_scaling_uses_only_the_training_trials` in [test_data.py](../tests/test_data.py) |
| Make the batches; MI has no IMU | `make_loaders` in [mtp/dataset.py](../mtp/dataset.py), called by `Experiment` | `test_mi_has_no_imu_and_only_training_is_shuffled` |
| Baseline 0: linear regression from time-lagged EEG | `make_time_lagged_linear_features` and `run_baseline0_linear` in [mtp/modeling/baselines/linear.py](../mtp/modeling/baselines/linear.py) | `test_lag_features_average_the_right_windows`, `test_lag_windows_before_the_crop_are_zero` |
| Baselines 1 to 7 | One function each in [mtp/modeling/baselines/baselines.py](../mtp/modeling/baselines/baselines.py): `baseline_1`, `baseline_2`, `fusion_baseline` (3, 6 and 7), `baseline_4`, `baseline_5` | golden |
| The parts of the deep models | `EEGEncoder` and `IMUEncoder` in [encoders.py](../mtp/modeling/baselines/encoders.py); the fusion blocks in [fusion.py](../mtp/modeling/baselines/fusion.py); the whole models in [models.py](../mtp/modeling/baselines/models.py) | `test_eeg_only_shapes`, `test_fusion_model_with_zero_imu`, `test_teacher_student_models_share_one_interface` |
| What each training stage computes per batch | [mtp/modeling/baselines/objectives.py](../mtp/modeling/baselines/objectives.py) | golden |
| The training loop, with early stopping on the validation loss | `fit` and `EarlyStopping` in [mtp/modeling/baselines/training.py](../mtp/modeling/baselines/training.py) | `test_early_stopping_keeps_the_best_weights` |
| The loss: Huber loss plus a weight times (1 − r) | `SequenceRegressionLoss` in [mtp/modeling/baselines/losses.py](../mtp/modeling/baselines/losses.py) | `test_regression_loss_is_zero_for_a_perfect_prediction` |
| The scores: r, RMSE and MAE | `compute_metrics_np` in [mtp/modeling/metrics.py](../mtp/modeling/metrics.py) | `test_metrics_match_numpy`, `test_constant_prediction_has_zero_correlation` |
| Save the Excel results | `ResultsLog` in [mtp/modeling/baselines/results.py](../mtp/modeling/baselines/results.py) | golden |

## E2T experiment: `python -m mtp.modeling.e2t.train`

| Step | Code | Checked by |
|---|---|---|
| Read the settings from the command line | `E2TConfig` in [mtp/modeling/e2t/config.py](../mtp/modeling/e2t/config.py); `build_parser` and `main` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | `test_defaults_and_cli_flags`, `test_invalid_settings_are_rejected`, `test_cli_rejects_invalid_values_before_loading_data` in [test_e2t.py](../tests/test_e2t.py) |
| Run every fold and subject, and continue when a subject fails | `main` and `run_fold` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | `test_e2t_failed_subject_does_not_stop_the_others`, `test_e2t_subfolder_layout_whole_epochs_and_skip_existing` |
| Load one condition: the EEG from 0 to 5 s, z-scored per trial and channel, and the targets. There is no filter bank, because E2T learns its own band-pass filters | `load_condition` and `build_e2t_targets` in [mtp/modeling/e2t/data.py](../mtp/modeling/e2t/data.py) | `test_target_presets`, `test_e2t_targets_keep_requested_column_order` |
| 5-fold cross-validation, with 15% of the remaining trials for validation | `cv_split` in [mtp/modeling/e2t/data.py](../mtp/modeling/e2t/data.py) | `test_cv_split_tests_every_trial_once`, `test_cv_split_needs_enough_trials_per_target` |
| Scale the targets and the IMU with the training trials only | `scale_condition_data` in [mtp/modeling/e2t/data.py](../mtp/modeling/e2t/data.py) | `test_scaling_uses_only_the_training_trials` in [test_e2t.py](../tests/test_e2t.py) |
| Set up one subject and fold: the splits, the scaling, the loaders (with the IMU for ME only) and the initial weights that every student shares | `SubjectRun` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | `test_only_the_me_loaders_carry_the_imu_and_splits_do_not_share_trials` |
| Cut 3 s windows every 0.5 s, and average the window predictions back into whole trials | `make_window_slices`, `TrialWindowDataset` and `reconstruct` in [mtp/modeling/e2t/data.py](../mtp/modeling/e2t/data.py) | `test_default_windows_cover_the_trial`, `test_windows_are_put_back_together` |
| The models: the student (EEG only) and the teacher (EEG and IMU) | `E2TStudent` and `E2TTeacher` in [mtp/modeling/e2t/models.py](../mtp/modeling/e2t/models.py) | `test_model_shapes_and_teacher_eeg_features` |
| The losses: regression, feature distillation and the new distillation with CCC | `task_loss`, `kd_student_loss` and `temporal_ccc` in [mtp/modeling/e2t/losses.py](../mtp/modeling/e2t/losses.py) | `test_temporal_ccc_penalizes_scale`, `test_kd_loss_trains_only_the_student` |
| Train one model with early stopping, and score it | `train` and `score` in [mtp/modeling/e2t/training.py](../mtp/modeling/e2t/training.py) | golden |
| The five models, in training order | `train_b1`, `train_b2`, `train_teacher` and `train_kd_student`, called by `run_subject` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | golden |
| The seed of each training stage | The `SEED_*` constants in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | golden |
| Save the tables, predictions, checkpoints and plots, and combine the subjects and folds | `SubjectResults`, `aggregate_fold` and `aggregate_all_folds` in [mtp/modeling/e2t/results.py](../mtp/modeling/e2t/results.py) | `test_legacy_results_axis_order_is_checked_before_resuming`, golden |
| The model names in the results | [mtp/modeling/e2t/names.py](../mtp/modeling/e2t/names.py) | `test_every_kd_mode_has_model_names` |
| The report: mean ± SD over subjects, paired t-tests and Holm's correction | `make_report` and its helpers in [mtp/modeling/e2t/report.py](../mtp/modeling/e2t/report.py) | `test_report_statistics` |
| The controls: baselines without EEG, and the MI models run with other trials' EEG | `subject_fold_controls` and its helpers in [mtp/modeling/e2t/controls.py](../mtp/modeling/e2t/controls.py) | `test_class_accuracy_and_residual_r`, `test_other_eeg_sources_never_give_a_trial_its_own_eeg`, `test_controls_rerun_the_saved_models` |
| The hallucination student (`--halluc-kd`): an EEG-only student that makes IMU-like features, its loss, and its training stages | `E2THallucStudent` and `ImuHallucinator` in [mtp/modeling/e2t/hallucination.py](../mtp/modeling/e2t/hallucination.py); mode "halluc" of `kd_student_loss` in [mtp/modeling/e2t/losses.py](../mtp/modeling/e2t/losses.py); `train_kd_student` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | `test_halluc_loss_is_the_new_kd_loss_plus_the_imu_term`, `test_halluc_stage_starts_from_the_shared_weights_and_keeps_the_hallucinator_on_mi`, `test_switching_the_halluc_student_on_changes_no_other_model` in [test_e2t_hallucination.py](../tests/test_e2t_hallucination.py) |
| The checks of the IMU-like features: R² against the real features and against the timing-only features, and the teacher given each kind of features | `hallucination_checks`, `feature_r2` and `teacher_with_imu_features` in [mtp/modeling/e2t/hallucination.py](../mtp/modeling/e2t/hallucination.py) | `test_feature_r2_against_the_timing_only_fake`, `test_hallucination_checks_score_each_kind_of_imu_features` in [test_e2t_hallucination.py](../tests/test_e2t_hallucination.py) |
| Load the teacher of an earlier run instead of training it (`--reuse-teacher-from`) | `reuse_teacher` in [mtp/modeling/e2t/train.py](../mtp/modeling/e2t/train.py) | `test_a_reused_teacher_gives_the_results_of_a_run_that_trains_it` and the other tests in [test_e2t_reuse_teacher.py](../tests/test_e2t_reuse_teacher.py) |
| Logging to Weights & Biases | `WandbTracker` in [mtp/modeling/e2t/tracking.py](../mtp/modeling/e2t/tracking.py) | `test_wandb_mode_reads_env_file_and_falls_back_to_offline`, `test_wandb_logging_does_not_change_results` |

## How the results are protected

- **Golden tests.** [test_golden.py](../tests/test_golden.py) and [test_e2t_golden.py](../tests/test_e2t_golden.py) run all baselines and the E2T experiment on small random data and compare the result tables with [tests/golden/](../tests/golden/) and [tests/golden_e2t/](../tests/golden_e2t/). A change that alters the results makes them fail. CONTRIBUTING.md explains what to do then.
- **Repeatable runs.** `test_gpu_runs_are_repeatable` checks that two runs with the same settings and seed give the same results.
- **Code and library versions.** Every result records the git commit of the code, whether the code had uncommitted changes, and the versions of Python and the main libraries ([mtp/provenance.py](../mtp/provenance.py), checked by [test_provenance.py](../tests/test_provenance.py)). For the baselines they are in the `config` sheet; for E2T, under `versions` in `run_config.json`. If `git_uncommitted_changes` is True, the result may not come exactly from that commit.
