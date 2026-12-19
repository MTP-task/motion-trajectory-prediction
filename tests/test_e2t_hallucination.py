"""Tests of the E2T hallucination student."""

import argparse
import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import harness
from mtp.config import add_config_arguments, config_from_args
from mtp.modeling.e2t.config import E2TConfig
from mtp.modeling.e2t.data import ConditionData, make_loader, reconstruct
from mtp.modeling.e2t.hallucination import (
    HALLUC_HEADS,
    HALLUC_MI,
    IMU_FEATURE_KINDS,
    E2THallucStudent,
    ImuHallucinator,
    feature_r2,
    hallucination_checks,
    teacher_with_imu_features,
)
from mtp.modeling.e2t.losses import kd_student_loss
from mtp.modeling.e2t.models import E2TStudent, E2TTeacher
from mtp.modeling.e2t.results import SubjectResults
from mtp.modeling.e2t.train import SubjectRun, make_model, train_kd_student
from mtp.modeling.e2t.training import predict, score

HALLUC_MODELS = {"ME_KD_halluc", "Halluc_KD_to_MI"}


@pytest.mark.parametrize(
    "kind, changed", [("linear", [15]), ("mlp", [15]), ("conv", list(range(11, 20)))]
)
def test_hallucinator_heads_and_the_time_steps_they_see(kind, changed):
    torch.manual_seed(0)
    head = ImuHallucinator(model_dim=64, dropout=0.2, kind=kind).eval()
    x = torch.randn(2, 30, 64)
    assert head(x).shape == (2, 30, 64)
    # Changing time step 15 of the input changes only the outputs that see it.
    x2 = x.clone()
    x2[:, 15] += 1.0
    diff = (head(x2) - head(x)).abs().sum(dim=(0, 2))
    assert torch.nonzero(diff).flatten().tolist() == changed


def test_hallucinator_rejects_an_unknown_kind():
    assert set(HALLUC_HEADS) == {"linear", "mlp", "conv"}
    with pytest.raises(ValueError, match="hallucinator kind"):
        ImuHallucinator(model_dim=64, dropout=0.2, kind="gru")


@pytest.mark.parametrize("kind", HALLUC_HEADS)
def test_halluc_student_shapes_and_features(kind):
    torch.manual_seed(0)
    model = E2THallucStudent(n_channels=4, out_dim=9, target_len=90, halluc_head=kind).eval()
    eeg = torch.randn(2, 4, 1536)
    pred, features = model(eeg, return_features=True)
    assert pred.shape == (2, 90, 9)
    assert set(features) == {"shared", "imu_hat", "contextual"}
    assert all(f.shape == (2, 90, 64) for f in features.values())
    torch.testing.assert_close(features["imu_hat"], model.hallucinator(features["shared"]))
    torch.testing.assert_close(model(eeg), pred)


def test_halluc_student_starts_from_the_weights_of_the_other_students():
    torch.manual_seed(0)
    student = E2TStudent(n_channels=4, out_dim=9, target_len=90).eval()
    model = E2THallucStudent(n_channels=4, out_dim=9, target_len=90).eval()
    # Every key of the EEG-only student must match, so all students start alike.
    model.eeg_model.load_state_dict(student.state_dict())
    eeg = torch.randn(2, 4, 1536)
    _, features = model(eeg, return_features=True)
    torch.testing.assert_close(features["shared"], student.encode_eeg_shared(eeg))


@pytest.mark.parametrize("cls", [E2TStudent, E2TTeacher, E2THallucStudent])
def test_every_model_class_takes_its_settings_from_the_run(cls):
    cfg = E2TConfig(
        model_dim=32,
        heads=2,
        layers=1,
        ff_dim=48,
        dropout=0.1,
        sinc_filters=4,
        sinc_kernel=65,
        halluc_head="mlp",
    )
    torch.manual_seed(0)
    model = make_model(cfg, 4, 9, 90, cls)
    settings = {
        "model_dim": 32,
        "num_heads": 2,
        "num_layers": 1,
        "ff_dim": 48,
        "dropout": 0.1,
        "sinc_filters": 4,
        "sinc_kernel": 65,
    }
    if cls is E2THallucStudent:
        settings["halluc_head"] = "mlp"
    torch.manual_seed(0)
    expected = cls(n_channels=4, out_dim=9, target_len=90, **settings)
    # The layers and their sizes and dropout rates (repr), and the initial weights, are
    # the same as when every setting is passed by hand.
    assert type(model) is cls
    assert repr(model) == repr(expected)
    assert model.state_dict().keys() == expected.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[key])


def test_halluc_settings_are_off_by_default_and_checked():
    cfg = E2TConfig()
    assert (cfg.halluc_kd, cfg.halluc_weight, cfg.halluc_head, cfg.halluc_mi) == (
        False,
        0.8,
        "linear",
        "freeze",
    )
    choices = {f.name: f.metadata.get("choices") for f in dataclasses.fields(E2TConfig)}
    assert choices["halluc_head"] == HALLUC_HEADS
    assert choices["halluc_mi"] == HALLUC_MI

    parser = argparse.ArgumentParser()
    add_config_arguments(parser, E2TConfig)
    argv = ["--halluc-kd", "--halluc-weight", "0", "--halluc-head", "conv", "--halluc-mi", "train"]
    cfg = config_from_args(parser.parse_args(argv), E2TConfig)
    assert (cfg.halluc_kd, cfg.halluc_weight, cfg.halluc_head, cfg.halluc_mi) == (
        True,
        0.0,
        "conv",
        "train",
    )
    for bad in ({"halluc_weight": -1.0}, {"halluc_head": "gru"}, {"halluc_mi": "all"}):
        with pytest.raises(ValueError):
            E2TConfig(**bad)


def test_halluc_time_gives_the_hallucinator_the_position_code():
    from mtp.modeling.e2t.results import config_dict
    from mtp.modeling.e2t.train import teacher_setting_differences

    assert E2TConfig().halluc_time is False
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, E2TConfig)
    cfg = config_from_args(parser.parse_args(["--halluc-time"]), E2TConfig)
    assert cfg.halluc_time is True

    torch.manual_seed(0)
    with_time = make_model(cfg, 4, 9, 90, E2THallucStudent).eval()
    torch.manual_seed(0)
    without = make_model(E2TConfig(), 4, 9, 90, E2THallucStudent).eval()
    # The code adds no weights: both start alike, and checkpoints of either load in both.
    assert with_time.state_dict().keys() == without.state_dict().keys()
    for key, value in with_time.state_dict().items():
        torch.testing.assert_close(value, without.state_dict()[key])

    eeg = torch.randn(2, 4, 1536)
    _, features = with_time(eeg, return_features=True)
    _, plain = without(eeg, return_features=True)
    torch.testing.assert_close(features["shared"], plain["shared"])
    position = with_time.eeg_model.pos(features["shared"])
    torch.testing.assert_close(features["imu_hat"], with_time.hallucinator(position))
    assert not torch.allclose(features["imu_hat"], plain["imu_hat"])

    # A teacher saved before this setting existed can be reused by a run that sets it.
    saved = config_dict(E2TConfig())
    del saved["halluc_time"]
    assert teacher_setting_differences(saved, cfg) == []


def test_halluc_loss_is_the_new_kd_loss_plus_the_imu_term():
    torch.manual_seed(0)
    student = E2THallucStudent(n_channels=4, out_dim=3, target_len=90).eval()
    teacher = E2TTeacher(n_channels=4, out_dim=3, target_len=90).eval()
    eeg, imu, y = torch.randn(2, 4, 1536), torch.randn(2, 90, 6), torch.randn(2, 90, 3)
    cfg = E2TConfig()

    loss, parts = kd_student_loss(student, teacher, eeg, imu, y, "halluc", cfg)
    _, new_parts = kd_student_loss(student, teacher, eeg, imu, y, "new", cfg)

    assert list(parts) == [
        "supervised",
        "feature_kd",
        "trajectory_kd",
        "temporal_kd",
        "halluc_kd",
        "total",
    ]
    for key in ("supervised", "feature_kd", "trajectory_kd", "temporal_kd"):
        assert parts[key] == pytest.approx(new_parts[key])
    _, s = student(eeg, return_features=True)
    _, t, _ = teacher(eeg, imu, return_features=True)
    assert parts["halluc_kd"] == pytest.approx(F.mse_loss(s["imu_hat"], t["imu"]).item())
    assert parts["total"] == pytest.approx(new_parts["total"] + 0.8 * parts["halluc_kd"])
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert student.hallucinator.net.weight.grad is not None


@pytest.mark.parametrize(
    "how, frozen",
    [
        ("freeze", {"hallucinator"}),
        ("freeze_fusion", {"hallucinator", "fusion"}),
        ("train", set()),
    ],
)
def test_freeze_for_mi(how, frozen):
    model = E2THallucStudent(n_channels=4, out_dim=3, target_len=90).freeze_for_mi(how)
    for name, param in model.named_parameters():
        assert param.requires_grad == (name.split(".")[0] not in frozen), name


def test_freeze_for_mi_rejects_an_unknown_setting():
    with pytest.raises(ValueError, match="MI setting"):
        E2THallucStudent(n_channels=4, out_dim=3, target_len=90).freeze_for_mi("all")


@pytest.mark.slow
def test_halluc_stage_starts_from_the_shared_weights_and_keeps_the_hallucinator_on_mi(
    tmp_path, monkeypatch
):
    harness.write_mock_data(tmp_path, subject="s001")
    cfg = E2TConfig(
        data_dir=tmp_path,
        results_dir=tmp_path / "out",
        whole_epochs=True,
        me_epochs=1,
        mi_epochs=1,
        checkpoints=False,
        predictions=False,
        halluc_kd=True,
    )
    outdir = tmp_path / "out" / "fold_0" / "s001"
    outdir.mkdir(parents=True)
    run = SubjectRun(cfg, "s001", 0, outdir, "cpu")
    teacher = run.make_model(E2TTeacher)

    stages = []
    fit = run.fit

    def recording_fit(stage, model, *args, **kwargs):
        before = copy.deepcopy(model.state_dict())
        trained = fit(stage, model, *args, **kwargs)
        stages.append((stage, before, copy.deepcopy(trained.state_dict())))
        return trained

    monkeypatch.setattr(run, "fit", recording_fit)
    train_kd_student(run, teacher, "halluc")

    (me_stage, me_start, _), (mi_stage, mi_start, mi_end) = stages
    assert (me_stage, mi_stage) == ("ME KD halluc", "halluc KD -> MI")
    # The EEG part starts from the weights that every other student starts from.
    for key, value in run.student_init.items():
        torch.testing.assert_close(me_start[f"eeg_model.{key}"], value)
    # MI fine-tuning keeps the hallucinator as it was learned on ME and trains the rest.
    for key in mi_start:
        if key.startswith("hallucinator."):
            torch.testing.assert_close(mi_end[key], mi_start[key])
    assert not torch.equal(mi_end["fusion.0.weight"], mi_start["fusion.0.weight"])
    names = set(pd.DataFrame(run.results.summary)["model"])
    assert names == HALLUC_MODELS
    # The checks ran once, after distillation on ME.
    assert [row["imu_features"] for row in run.results.hallucination] == list(IMU_FEATURE_KINDS)


@pytest.mark.slow
def test_switching_the_halluc_student_on_changes_no_other_model(tmp_path):
    harness.write_mock_data(tmp_path, subject="s001")
    tables, check_files = {}, {}
    for switch in ("--no-halluc-kd", "--halluc-kd"):
        out = tmp_path / switch.lstrip("-")
        args = [
            "--data-dir",
            str(tmp_path),
            "--results-dir",
            str(out),
            "--folds",
            "0",
            "--me-epochs",
            "1",
            "--mi-epochs",
            "1",
            "--whole-epochs",
            "--no-b1",
            "--no-feature-kd",
            "--no-checkpoints",
            "--device",
            "cpu",
            switch,
        ]
        harness.run_cli(args, module="mtp.modeling.e2t.train")
        subject_dir = out / "fold_0" / "s001"
        tables[switch] = [
            pd.read_csv(subject_dir / f"{t}.csv") for t in ("summary", "training_history")
        ]
        check_files[switch] = [
            (subject_dir / "hallucination.csv").exists(),
            (out / "hallucination_all_folds.csv").exists(),
        ]

    assert check_files == {"--no-halluc-kd": [False, False], "--halluc-kd": [True, True]}

    (off_summary, off_history), (on_summary, on_history) = tables.values()
    assert HALLUC_MODELS.isdisjoint(off_summary["model"])
    assert HALLUC_MODELS <= set(on_summary["model"])
    others = ~on_summary["model"].isin(HALLUC_MODELS)
    pd.testing.assert_frame_equal(on_summary[others].reset_index(drop=True), off_summary)

    # The history gains the hallucination term only in the ME rows of the new student.
    assert {"train_halluc_kd", "val_halluc_kd"}.isdisjoint(off_history.columns)
    halluc_rows = on_history["stage"].isin(["ME KD halluc", "halluc KD -> MI"])
    has_term = on_history["train_halluc_kd"].notna()
    assert has_term.eq(on_history["stage"].eq("ME KD halluc")).all()
    pd.testing.assert_frame_equal(
        on_history.loc[~halluc_rows, off_history.columns].reset_index(drop=True),
        off_history,
    )


def test_report_compares_the_halluc_student_only_when_the_results_have_it():
    from mtp.modeling.e2t.report import paired_table

    scores = {
        "B1_MI_only": [0.50, 0.55, 0.60],
        "B2_ME_EEG_to_MI": [0.52, 0.56, 0.63],
        "Feature_KD_to_MI": [0.51, 0.58, 0.61],
        "New_KD_to_MI": [0.53, 0.57, 0.64],
        "Halluc_KD_to_MI": [0.54, 0.60, 0.62],
    }
    rows = [
        {"subject": f"s{i}", "fold": 0, "model": model, "task": "MI_test", "r_mean": r}
        | {"rmse_mean": 1.0, "mae_mean": 1.0, "nrmse_mean": 1.0}
        for model, values in scores.items()
        for i, r in enumerate(values)
    ]
    summary = pd.DataFrame(rows)
    without = paired_table(summary[summary["model"] != "Halluc_KD_to_MI"])
    with_halluc = paired_table(summary)

    assert len(without) == 4
    assert with_halluc["comparison"].tolist()[4:] == [
        "MI Halluc KD vs B2 ME→MI",
        "MI Halluc KD vs MI New KD",
    ]
    pd.testing.assert_frame_equal(with_halluc.iloc[:4], without)
    assert with_halluc["mean_diff"].iloc[5] == pytest.approx((0.01 + 0.03 - 0.02) / 3)


@pytest.mark.parametrize(
    ("models", "n_comparisons", "figures"),
    [
        (["New_KD_to_MI", "Halluc_KD_to_MI"], 1, ["axes_MI_B2_vs_KD.png"]),
        (["Halluc_KD_to_MI"], 0, []),
    ],
)
def test_report_of_a_run_that_trains_only_some_students(tmp_path, models, n_comparisons, figures):
    from mtp.modeling.e2t import report

    # The two folders of the pilot: the hallucination student with and without New KD.
    # Each also has the ME scores of the teacher, which it loads and tests again.
    scores = {"New_KD_to_MI": [0.53, 0.57, 0.64], "Halluc_KD_to_MI": [0.54, 0.60, 0.62]}
    scores["ME_EEG_IMU_teacher"] = [0.90, 0.88, 0.87]
    summary, axes = [], []
    for model in ["ME_EEG_IMU_teacher", *models]:
        task = "ME_test" if model == "ME_EEG_IMU_teacher" else "MI_test"
        for i, r in enumerate(scores[model]):
            row = {"subject": f"s{i}", "fold": 0, "model": model, "task": task}
            summary.append(
                row | {"r_mean": r, "rmse_mean": 1.0, "mae_mean": 1.0, "nrmse_mean": 1.0}
            )
            axes += [
                row | {"axis": axis, "r": r - k / 10}
                for k, axis in enumerate(("wirst_Vx", "wirst_Vy"))
            ]
    pd.DataFrame(summary).to_csv(tmp_path / "summary_all_folds.csv", index=False)
    pd.DataFrame(axes).to_csv(tmp_path / "axis_metrics_all_folds.csv", index=False)

    report.main(["--results-dir", str(tmp_path)])

    out = tmp_path / "report"
    paired = pd.read_csv(out / "paired_MI.csv")
    tests = pd.read_csv(out / "axis_tests_MI.csv")
    assert list(paired.columns) == ["comparison", *report.paired_comparison([0, 1], [1, 1])]
    assert list(tests.columns) == ["comparison", "axis", *report.COMPARISON_COLUMNS, "p_holm"]
    assert (len(paired), len(tests)) == (n_comparisons, 2 * n_comparisons)
    assert sorted(path.name for path in out.glob("*.png")) == figures


@pytest.mark.slow
def test_controls_and_report_include_the_halluc_student(tmp_path):
    from mtp.modeling.e2t import controls
    from mtp.modeling.e2t.report import make_report

    harness.write_mock_data(tmp_path, subject="s001")
    out = tmp_path / "out"
    args = ["--data-dir", str(tmp_path), "--results-dir", str(out), "--folds", "0"]
    args += ["--me-epochs", "1", "--mi-epochs", "1", "--whole-epochs", "--device", "cpu"]
    args += ["--no-b1", "--no-feature-kd", "--halluc-kd"]
    harness.run_cli(args, module="mtp.modeling.e2t.train")
    checkpoints = out / "fold_0" / "s001" / "checkpoints"
    classes = {
        path.stem: torch.load(path, map_location="cpu", weights_only=False)["model_class"]
        for path in checkpoints.glob("*.pt")
    }
    assert classes == {
        "B2_ME_EEG_to_MI": "E2TStudent",
        "ME_EEG_IMU_teacher": "E2TTeacher",
        "New_KD_to_MI": "E2TStudent",
        "Halluc_KD_to_MI": "E2THallucStudent",
    }

    # The controls rebuild the hallucination student; if it does not give its saved
    # predictions again, this raises.
    controls.main(["--results-dir", str(out), "--device", "cpu", "--repeats", "1"])
    per_fold = pd.read_csv(out / "controls" / "controls_per_fold.csv")
    halluc = per_fold[per_fold["source"] == "Halluc_KD_to_MI"]
    assert sorted(halluc["eeg"]) == ["other_class", "other_trial", "own"]
    assert "ME_KD_halluc" in set(per_fold.loc[per_fold["task"] == "ME", "source"])

    report = make_report(out)
    overall = pd.read_csv(report / "overall_MI.csv")
    assert "MI Halluc KD" in set(overall["model"])
    paired = pd.read_csv(report / "paired_MI.csv")
    assert {"MI Halluc KD vs B2 ME→MI", "MI Halluc KD vs MI New KD"} <= set(paired["comparison"])


def test_teacher_with_its_own_imu_features_predicts_as_usual():
    torch.manual_seed(0)
    teacher = E2TTeacher(n_channels=4, out_dim=3, target_len=90).eval()
    eeg, imu = torch.randn(2, 4, 1536), torch.randn(2, 90, 6)
    pred, features, _ = teacher(eeg, imu, return_features=True)
    torch.testing.assert_close(teacher_with_imu_features(teacher, eeg, features["imu"]), pred)


def test_feature_r2_against_the_timing_only_fake():
    rng = np.random.default_rng(0)
    timing = np.tile(rng.normal(size=(2, 30, 4)), (5, 1, 1))
    trial_part = rng.normal(scale=0.5, size=timing.shape)
    real = timing + trial_part
    assert feature_r2(real, real, timing) == (1.0, 1.0)
    r2, residual_r2 = feature_r2(real, timing, timing)
    assert 0.5 < r2 < 1.0
    assert residual_r2 == pytest.approx(0.0)
    # Recovering half of each trial's own part leaves a quarter of its variance.
    assert feature_r2(real, timing + 0.5 * trial_part, timing)[1] == pytest.approx(0.75)


def make_condition(n_trials=16, n_channels=4, n_samples=1024, n_steps=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(n_trials, n_steps, 3)).astype(np.float32)
    imu = rng.normal(size=(n_trials, n_steps, 6)).astype(np.float32)
    return ConditionData(
        X=rng.normal(size=(n_trials, n_channels, n_samples)).astype(np.float32),
        y=y,
        imu=imu,
        ids=np.arange(n_trials) % 4,
        names=["a", "b", "c"],
        y_scaled=y,
        imu_scaled=imu,
    )


def test_hallucination_checks_score_each_kind_of_imu_features():
    torch.manual_seed(0)
    me = make_condition()
    # Two overlapping windows of 40 of the 60 velocity samples.
    slices = [(0, 683, 0, 40), (341, 1024, 20, 60)]
    split = (np.arange(8), np.arange(8, 12), np.arange(12, 16))
    scaling = {"target_mean": np.zeros((1, 1, 3)), "target_std": np.ones((1, 1, 3))}
    student = E2THallucStudent(n_channels=4, out_dim=3, target_len=40)
    teacher = E2TTeacher(n_channels=4, out_dim=3, target_len=40).eval()

    rows = hallucination_checks(student, teacher, me, split, slices, scaling, 3, "cpu")
    table = pd.DataFrame(rows).set_index("imu_features")

    assert table.index.tolist() == list(IMU_FEATURE_KINDS)
    assert table.loc["real", ["feature_r2", "feature_residual_r2"]].tolist() == [1.0, 1.0]
    assert table.loc["timing", "feature_residual_r2"] == pytest.approx(0.0, abs=1e-6)
    assert table.loc["other_trial", "feature_r2"] < 1.0
    # With the real features, the teacher gets its usual scores.
    test_loader = make_loader(me, split[2], slices, 3, with_imu=True)
    usual = reconstruct(predict(teacher, test_loader, "teacher", "cpu"), 4, slices, 60)
    expected, _ = score(me.y[split[2]], usual, me.names, scaling["target_std"])
    for key, value in expected.items():
        assert table.loc["real", f"teacher_{key}"] == pytest.approx(value, rel=1e-5)
    # The timing-only fake is the mean over the training trials of each window.
    with torch.no_grad():
        windows = [
            teacher.imu_encoder(torch.from_numpy(me.imu_scaled[split[0], ys:ye])).mean(dim=0)
            for _es, _ee, ys, ye in slices
        ]
        real = [
            teacher.imu_encoder(torch.from_numpy(me.imu_scaled[split[2], ys:ye]))
            for _es, _ee, ys, ye in slices
        ]
    timing = np.tile(torch.stack(windows).numpy(), (4, 1, 1))
    real = torch.stack(real, dim=1).flatten(0, 1).numpy()
    assert table.loc["timing", "feature_r2"] == pytest.approx(
        feature_r2(real, timing, timing)[0], rel=1e-4
    )


def test_hallucination_csv_is_written_only_with_checks(tmp_path):
    results = SubjectResults(E2TConfig(), "s001", 0, tmp_path, {}, [])
    (tmp_path / "hallucination.csv").write_text("left over from an earlier run\n")
    results.save(1.0)
    assert not (tmp_path / "hallucination.csv").exists()

    results.hallucination = [{"imu_features": "real", "feature_r2": 1.0}]
    results.save(1.0)
    saved = pd.read_csv(tmp_path / "hallucination.csv")
    assert saved.columns.tolist() == ["subject", "fold", "imu_features", "feature_r2"]
