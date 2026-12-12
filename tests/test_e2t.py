"""Tests of the E2T experiment: settings, splits, windows, models, losses and the CLI."""

import argparse
import inspect
import json

import numpy as np
import pytest
import torch

import harness
from mtp.config import add_config_arguments, config_from_args
from mtp.modeling.e2t import names
from mtp.modeling.e2t.config import E2TConfig
from mtp.modeling.e2t.data import (
    ConditionData,
    TrialWindowDataset,
    build_e2t_targets,
    cv_split,
    make_window_slices,
    reconstruct,
    scale_condition_data,
)
from mtp.modeling.e2t.losses import KD_MODES, kd_student_loss, temporal_ccc
from mtp.modeling.e2t.models import E2TStudent, E2TTeacher
from mtp.modeling.e2t.results import check_output_axes
from mtp.modeling.e2t.train import SubjectRun, main


def parse(*argv):
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, E2TConfig)
    return config_from_args(parser.parse_args(list(argv)), E2TConfig)


def test_defaults_and_cli_flags():
    assert E2TConfig().fold_ids == [0, 1, 2, 3, 4]
    cfg = parse("--no-b1", "--folds", "2", "0", "--me-epochs", "3", "--no-checkpoints")
    assert (cfg.b1, cfg.b2, cfg.checkpoints) == (False, True, False)
    assert cfg.fold_ids == [2, 0]
    assert cfg.me_epochs == 3


@pytest.mark.parametrize(
    ("preset", "joints"),
    [
        ("elbow", ["elbow"]),
        ("elbow_wrist", ["elbow", "wrist"]),
        ("shoulder_elbow", ["shoulder", "elbow"]),
        ("shoulder_wrist", ["shoulder", "wrist"]),
    ],
)
def test_target_presets(preset, joints):
    assert parse("--target-stream", preset).output_axes == [
        f"{joint}_V{axis}" for joint in joints for axis in "xyz"
    ]


def test_e2t_targets_keep_requested_column_order():
    cfg = parse("--target-stream", "elbow_wrist", "--target-axes", "wrist_Vz", "elbow_Vx")
    values = np.arange(6).reshape(2, 1, 3)
    traj = {"shoulder": values, "elbow": values + 10, "wirst": values + 20}
    y, ids, names = build_e2t_targets(cfg, traj, np.array([104, 101]))

    assert names == ["wrist_Vz", "elbow_Vx"]
    assert y.dtype == np.float32
    np.testing.assert_array_equal(y[:, 0], [[22, 10], [25, 13]])
    np.testing.assert_array_equal(ids, [3, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heads": 3},
        {"folds": [5]},
        {"folds": [1, 1]},
        {"n_folds": 1},
        {"target_stream": "ankle"},
        {"target_stream": "elbow", "target_axes": ["wrist_Vz"]},
        {"target_axes": ["elbow_Vx", "elbow_Vx"]},
        {"traj_weight": -1.0},
        {"device": "gpu"},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        E2TConfig(**kwargs)


def test_cli_rejects_invalid_values_before_loading_data(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--heads", "3"])
    assert exit_info.value.code == 2
    assert "divisible" in capsys.readouterr().err


def test_legacy_results_axis_order_is_checked_before_resuming(tmp_path, capsys):
    subject_dir = tmp_path / "fold_0" / "s001"
    subject_dir.mkdir(parents=True)
    (subject_dir / "SUCCESS.json").write_text("{}", encoding="utf-8")
    (subject_dir / "axis_metrics.csv").write_text("axis\nwrist_Vz\nelbow_Vx\n", encoding="utf-8")

    check_output_axes(tmp_path, ["wrist_Vz", "elbow_Vx"])
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--results-dir",
                str(tmp_path),
                "--target-axes",
                "elbow_Vx",
                "wrist_Vz",
                "--skip-existing",
            ]
        )
    assert exit_info.value.code == 2
    assert "Use a separate --results-dir" in capsys.readouterr().err


def test_cv_split_tests_every_trial_once():
    ids = np.repeat(np.arange(4), [12, 12, 11, 13])
    tested = []
    for fold in range(5):
        train, val, test = cv_split(ids, fold)
        assert (
            not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
        )
        assert len(train) + len(val) + len(test) == len(ids)
        # Stratified: each target has about a fifth of its trials in the test set.
        assert np.all(np.abs(np.bincount(ids[test], minlength=4) - np.bincount(ids) / 5) < 1)
        tested.extend(test)
    assert sorted(tested) == list(range(len(ids)))


def test_cv_split_needs_enough_trials_per_target():
    with pytest.raises(ValueError, match="class counts"):
        cv_split(np.array([0] * 10 + [1] * 3), fold=0)


def test_default_windows_cover_the_trial():
    slices = make_window_slices(E2TConfig(), eeg_len=2560, target_len=150)
    assert slices[0] == (0, 1536, 0, 90)
    assert slices[-1] == (1024, 2560, 60, 150)
    assert len(slices) == 5
    assert make_window_slices(E2TConfig(whole_epochs=True), 2560, 150) == [(0, 2560, 0, 150)]


def test_windows_are_put_back_together():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(3, 150, 2)).astype(np.float32)
    data = ConditionData(
        X=np.zeros((3, 4, 2560), np.float32),
        y=y,
        imu=None,
        ids=np.zeros(3, np.int64),
        names=["a", "b"],
        y_scaled=y,
    )
    slices = make_window_slices(E2TConfig(), 2560, 150)
    dataset = TrialWindowDataset(data, [2, 0], slices)
    windows = np.stack([dataset[k][1].numpy() for k in range(len(dataset))])
    assert windows.shape == (2 * 5, 90, 2)
    np.testing.assert_allclose(reconstruct(windows, 2, slices, 150), y[[2, 0]], rtol=1e-6)
    with pytest.raises(ValueError, match="IMU"):
        TrialWindowDataset(data, [0], slices, with_imu=True)


def test_model_shapes_and_teacher_eeg_features():
    torch.manual_seed(0)
    student = E2TStudent(n_channels=4, out_dim=9, target_len=90).eval()
    teacher = E2TTeacher(n_channels=4, out_dim=9, target_len=90).eval()
    eeg, imu = torch.randn(2, 4, 1536), torch.randn(2, 90, 6)
    assert student(eeg).shape == (2, 90, 9)
    pred, features, aux = teacher(eeg, imu, return_features=True, compute_aux=True)
    assert pred.shape == aux.shape == (2, 90, 9)
    # The teacher's "shared" features come from the EEG alone.
    _, other, _ = teacher(eeg, torch.zeros_like(imu), return_features=True)
    torch.testing.assert_close(features["shared"], other["shared"])
    assert not torch.allclose(features["contextual"], other["contextual"])
    # Its "imu" features come from the IMU alone.
    assert features["imu"].shape == (2, 90, 64)
    _, same_imu, _ = teacher(torch.randn_like(eeg), imu, return_features=True)
    torch.testing.assert_close(features["imu"], same_imu["imu"])
    assert not torch.allclose(features["imu"], other["imu"])


def test_every_kd_mode_has_model_names():
    assert set(names.KD_ON_ME) == set(names.KD_TO_MI) == set(KD_MODES)
    assert set(names.LABELS) == {*names.MI_MODELS, *names.ME_MODELS}


def test_temporal_ccc_penalizes_scale():
    x = torch.randn(2, 50, 3)
    assert temporal_ccc(x, x).item() == pytest.approx(1.0)
    assert temporal_ccc(2 * x, x).item() < 0.9


@pytest.mark.parametrize("mode", ["feature", "new"])
def test_kd_loss_trains_only_the_student(mode):
    torch.manual_seed(0)
    student = E2TStudent(n_channels=4, out_dim=3, target_len=90)
    teacher = E2TTeacher(n_channels=4, out_dim=3, target_len=90).eval()
    loss, parts = kd_student_loss(
        student,
        teacher,
        torch.randn(2, 4, 1536),
        torch.randn(2, 90, 6),
        torch.randn(2, 90, 3),
        mode,
        E2TConfig(),
    )
    loss.backward()
    assert list(parts) == ["supervised", "feature_kd", "trajectory_kd", "temporal_kd", "total"]
    assert all(p.grad is None for p in teacher.parameters())
    assert student.regressor[0].weight.grad is not None


def run_e2t(data_dir, *extra):
    args = [
        "--data-dir",
        str(data_dir),
        "--results-dir",
        str(data_dir / "out"),
        "--folds",
        "0",
        "--me-epochs",
        "1",
        "--mi-epochs",
        "1",
        "--no-checkpoints",
        "--device",
        "cpu",
        *extra,
    ]
    return harness.run_cli(args, check=False, module="mtp.modeling.e2t.train")


@pytest.mark.slow
def test_e2t_subfolder_layout_whole_epochs_and_skip_existing(tmp_path):
    harness.write_mock_data(tmp_path, subject="s001", layout="subfolders")
    proc = run_e2t(tmp_path, "--whole-epochs", "--no-b2", "--no-feature-kd", "--plot-trials", "1")
    assert proc.returncode == 0, proc.stderr[-2000:]
    subject_dir = tmp_path / "out" / "fold_0" / "s001"
    assert (subject_dir / "SUCCESS.json").exists()
    assert (subject_dir / "plots" / "B1_MI_only_MI_trial_0.png").exists()
    assert "ME_KD_new" in (subject_dir / "summary.csv").read_text()
    assert (tmp_path / "out" / "summary_mean_std_by_subject.csv").exists()

    proc = run_e2t(tmp_path, "--whole-epochs", "--skip-existing")
    assert proc.returncode == 0
    assert "Skipped existing" in proc.stderr


@pytest.mark.slow
def test_e2t_failed_subject_does_not_stop_the_others(tmp_path):
    harness.write_mock_data(tmp_path, subject="s001")
    harness.write_mock_data(tmp_path, subject="s002")
    (tmp_path / "labels_clean_s001_MI.npy").unlink()

    proc = run_e2t(
        tmp_path,
        "--subject",
        "s001",
        "s002",
        "--whole-epochs",
        "--no-b1",
        "--no-b2",
        "--no-feature-kd",
        "--no-new-kd",
    )

    assert proc.returncode == 1
    failures = (tmp_path / "out" / "failures.csv").read_text()
    assert "s001" in failures and "FileNotFoundError" in failures
    assert (tmp_path / "out" / "fold_0" / "s002" / "SUCCESS.json").exists()


def test_wandb_mode_reads_env_file_and_falls_back_to_offline(tmp_path, monkeypatch):
    from pathlib import Path

    from mtp.modeling.e2t.tracking import wandb_mode

    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no ~/.netrc from `wandb login`
    for key in ("WANDB_API_KEY", "WANDB_MODE"):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=\nWANDB_MODE=\n")
    assert wandb_mode(env_file) == "offline"
    env_file.write_text("WANDB_API_KEY=abc123\n")
    assert wandb_mode(env_file) == "online"
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert wandb_mode(env_file) == "disabled"


def test_report_statistics():
    import pandas as pd

    from mtp.modeling.e2t.report import holm, overall_table, paired_comparison

    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    result = paired_comparison([0.6, 0.7, 0.8], [0.5, 0.65, 0.8])
    assert result["mean_diff"] == pytest.approx(0.05)
    assert (result["improved"], result["n"]) == (2, 3)
    assert result["ci_low"] < 0.05 < result["ci_high"]

    # Each subject counts once, with the mean over its folds.
    summary = pd.DataFrame(
        {
            "subject": ["s1", "s1", "s2"],
            "model": "B1_MI_only",
            "task": "MI_test",
            "fold": [0, 1, 0],
            "r_mean": [0.4, 0.6, 0.8],
            "rmse_mean": 1.0,
            "mae_mean": 1.0,
            "nrmse_mean": 1.0,
        }
    )
    row = overall_table(summary, {"B1_MI_only": "B1"}, "MI_test").iloc[0]
    assert row["r_mean"] == pytest.approx(0.65)
    assert row["n_subjects"] == 2


def test_class_accuracy_and_residual_r():
    from mtp.modeling.e2t.controls import class_accuracy, evaluate

    rng = np.random.default_rng(0)
    mean = rng.normal(size=(30, 3))
    templates = mean + rng.normal(size=(4, 30, 3))
    ids = np.repeat(np.arange(4), 3)
    scale = np.ones((1, 1, 3))
    true = templates[ids]
    # A prediction of the right class that is too small still counts.
    shrunk = mean + 0.2 * (true - mean)
    assert class_accuracy(shrunk, ids, templates, mean, scale) == 1.0
    # So does one with the same bias on every trial, here towards class 3 (as a model that
    # predicts too small a movement is biased towards the class with the smallest one).
    biased = shrunk + (templates[3] - mean)
    assert class_accuracy(biased, ids, templates, mean, scale) == 1.0
    assert class_accuracy(templates[(ids + 1) % 4], ids, templates, mean, scale) == 0.0
    flat = np.broadcast_to(mean, true.shape)
    assert np.isnan(class_accuracy(flat, ids, templates, mean, scale))
    assert np.isnan(class_accuracy(0.5 * flat, ids, templates, mean, scale))

    names = ["a", "b", "c"]
    no_eeg = evaluate(true, flat, ids, names, mean, templates, scale)
    assert no_eeg["r_mean"] > 0.5
    assert no_eeg["residual_r"] == 0.0
    assert evaluate(true, shrunk, ids, names, mean, templates, scale)["residual_r"] == (
        pytest.approx(1.0)
    )


def test_other_eeg_sources_never_give_a_trial_its_own_eeg():
    from mtp.modeling.e2t.controls import other_eeg_sources

    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(4), 5)
    for _ in range(20):
        order = other_eeg_sources(ids, "other_trial", rng)
        assert sorted(order) == list(range(len(ids)))
        assert not (order == np.arange(len(ids))).any()
        assert (ids[other_eeg_sources(ids, "other_class", rng)] != ids).all()


@pytest.mark.slow
def test_controls_rerun_the_saved_models(tmp_path):
    import pandas as pd

    from mtp.modeling.e2t import controls

    harness.write_mock_data(tmp_path, subject="s001")
    out = tmp_path / "out"
    axes = ["wrist_Vz", "elbow_Vx"]
    args = ["--data-dir", str(tmp_path), "--results-dir", str(out), "--folds", "0"]
    args += ["--me-epochs", "1", "--mi-epochs", "1", "--device", "cpu"]
    args += ["--target-stream", "elbow_wrist", "--target-axes", *axes, "--plot-trials", "1"]
    harness.run_cli(args, module="mtp.modeling.e2t.train")
    subject_dir = out / "fold_0" / "s001"
    summary = pd.read_csv(subject_dir / "summary.csv").set_index("model")
    metrics = pd.read_csv(out / "axis_metrics_all_folds.csv")
    assert all(group["axis"].tolist() == axes for _, group in metrics.groupby("model"))
    for name in ("run_config.json", "SUCCESS.json"):
        assert json.loads((subject_dir / name).read_text(encoding="utf-8"))["output_axes"] == axes
    run_config = json.loads((subject_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["versions"]["numpy"] == np.__version__
    assert "git_commit" in run_config["versions"]
    predictions = subject_dir / "predictions" / "B1_MI_only_MI_test.npz"
    with np.load(predictions) as saved:
        assert saved["axes"].tolist() == axes
        assert saved["actual"].shape == saved["predicted"].shape == (10, 150, 2)
    assert (subject_dir / "plots" / "B1_MI_only_MI_trial_0.png").exists()
    # Without saved predictions, the model's own EEG is scored by running it again.
    predictions.unlink()

    # The re-run models must reproduce their saved predictions, or this raises.
    controls.main(["--results-dir", str(out), "--device", "cpu", "--repeats", "2"])

    per_fold = pd.read_csv(out / "controls" / "controls_per_fold.csv")
    assert set(per_fold["eeg"]) == {"none", "own", "other_trial", "other_class"}
    # Every MI model the run trained is run again, once per kind of other EEG.
    trained = set(summary.index[summary["task"] == "MI_test"])
    assert trained == set(controls.MI_MODELS) - {"Halluc_KD_to_MI"}
    other_class = per_fold.loc[per_fold["eeg"] == "other_class", "source"]
    assert sorted(other_class) == sorted(trained)
    # The own-EEG rows give the experiment's own scores.
    own = per_fold[per_fold["eeg"] == "own"].set_index("source")
    assert "B1_MI_only" in own.index
    np.testing.assert_allclose(own["r_mean"], summary.loc[own.index, "r_mean"], rtol=1e-6)
    table = pd.read_csv(out / "controls" / "controls_MI.csv")
    assert table["source"].iloc[0] == "mean_trajectory"
    assert table["n_subjects"].eq(1).all()


@pytest.mark.parametrize("mode", ["mi_train_only", "me_mi_train"])
def test_scaling_uses_only_the_training_trials(mode):
    rng = np.random.default_rng(0)

    def condition(with_imu):
        return ConditionData(
            X=np.zeros((20, 1, 1), dtype=np.float32),
            y=rng.normal(size=(20, 150, 3)),
            imu=rng.normal(size=(20, 150, 6)) if with_imu else None,
            ids=np.zeros(20, dtype=np.int64),
            names=["a", "b", "c"],
        )

    me, mi = condition(with_imu=True), condition(with_imu=False)
    split = (np.arange(10), np.arange(10, 15), np.arange(15, 20))
    before = scale_condition_data(me, mi, split, split, mode)
    for data in (me, mi):
        data.y[10:] += 100.0
    me.imu[10:] += 100.0
    after = scale_condition_data(me, mi, split, split, mode)
    for key, value in before.items():
        np.testing.assert_array_equal(value, after[key])


def test_only_the_me_loaders_carry_the_imu_and_splits_do_not_share_trials(tmp_path):
    harness.write_mock_data(tmp_path, subject="s001")
    cfg = E2TConfig(data_dir=tmp_path, results_dir=tmp_path / "out")
    outdir = tmp_path / "out" / "fold_0" / "s001"
    outdir.mkdir(parents=True)
    run = SubjectRun(cfg, "s001", 0, outdir, "cpu")

    for condition, n_trials in (("ME", 48), ("MI", 48)):
        loaders = run.loaders[condition]
        trials = [set(loader.dataset.idx.tolist()) for loader in loaders]
        # Every window of a trial is in the same split, and every trial is used once.
        assert not (trials[0] & trials[1] or trials[0] & trials[2] or trials[1] & trials[2])
        assert set.union(*trials) == set(range(n_trials))
        for loader in loaders:
            batch = next(iter(loader))
            # ME batches are (eeg, imu, target) for the teacher; MI batches (eeg, target).
            assert len(batch) == (3 if condition == "ME" else 2)
    # The students cannot take the IMU at all; only the teacher has an IMU input.
    assert "imu" not in inspect.signature(E2TStudent.forward).parameters
    assert "imu" in inspect.signature(E2TTeacher.forward).parameters
