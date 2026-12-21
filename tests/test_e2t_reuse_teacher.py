"""Tests of --reuse-teacher-from: loading a saved E2T teacher instead of training it."""

import argparse
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

import harness
from mtp.config import add_config_arguments, config_from_args
from mtp.modeling.e2t import names
from mtp.modeling.e2t.config import E2TConfig
from mtp.modeling.e2t.models import E2TTeacher
from mtp.modeling.e2t.results import config_dict
from mtp.modeling.e2t.train import (
    NOT_TEACHER_SETTINGS,
    SubjectRun,
    reuse_teacher,
    teacher_setting_differences,
)

SUBJECT = "s001"


def test_reuse_teacher_setting_is_off_by_default_and_needs_another_folder(tmp_path):
    assert E2TConfig().reuse_teacher_from == ""
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, E2TConfig)
    args = parser.parse_args(["--reuse-teacher-from", str(tmp_path / "earlier")])
    assert config_from_args(args, E2TConfig).reuse_teacher_from == str(tmp_path / "earlier")
    # The run would replace the tables of the run that its teachers come from.
    with pytest.raises(ValueError, match="another folder"):
        E2TConfig(results_dir=tmp_path, reuse_teacher_from=str(tmp_path))


def test_teacher_settings_are_all_settings_but_the_listed_ones():
    assert NOT_TEACHER_SETTINGS <= {f.name for f in dataclasses.fields(E2TConfig)}
    cfg = E2TConfig()
    saved = config_dict(cfg)
    assert teacher_setting_differences(saved, cfg) == []
    changed = E2TConfig(me_lr=5e-4, seed=1, halluc_kd=True, mi_lr=1e-3, device="cpu")
    assert teacher_setting_differences(saved, changed) == ["seed", "me_lr"]
    # A setting that the checkpoint lacks is compared with its default.
    del saved["target_axes"]
    assert teacher_setting_differences(saved, cfg) == []
    assert teacher_setting_differences(saved, E2TConfig(target_axes=["wrist_Vz"])) == [
        "target_axes"
    ]


def make_run(tmp_path, results, **settings):
    cfg = E2TConfig(
        data_dir=tmp_path, results_dir=tmp_path / results, whole_epochs=True, **settings
    )
    outdir = cfg.results_dir / "fold_0" / SUBJECT
    outdir.mkdir(parents=True, exist_ok=True)
    return SubjectRun(cfg, SUBJECT, 0, outdir, "cpu"), outdir


@pytest.fixture
def saved_teacher(tmp_path):
    """Test an untrained teacher and save it, like a trained one, in tmp_path/earlier."""
    harness.write_mock_data(tmp_path, subject=SUBJECT)
    run, outdir = make_run(tmp_path, "earlier")
    torch.manual_seed(0)
    teacher = run.make_model(E2TTeacher).eval()
    run.test(names.TEACHER, teacher, "ME", "teacher")
    run.save_checkpoint(names.TEACHER, teacher, teacher=True)
    return teacher, run.results.summary[-1], outdir


def test_a_saved_teacher_is_loaded_and_tested_again(tmp_path, saved_teacher):
    teacher, saved_row, source = saved_teacher
    # Settings that do not change the teacher may differ.
    run, outdir = make_run(
        tmp_path, "new", reuse_teacher_from=str(tmp_path / "earlier"), halluc_kd=True, mi_lr=1e-3
    )
    loaded = reuse_teacher(run, source)

    assert type(loaded) is E2TTeacher and not loaded.training
    assert not any(p.requires_grad for p in loaded.parameters())
    for key, value in teacher.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    assert run.results.summary == [saved_row]
    ckpt = torch.load(outdir / "checkpoints" / f"{names.TEACHER}.pt", weights_only=False)
    assert ckpt["configuration"]["reuse_teacher_from"] == str(tmp_path / "earlier")


SPLITS = [f"{c}_{part} trials" for c in ("me", "mi") for part in ("train", "val", "test")]


@pytest.mark.parametrize(
    "settings, differences",
    [
        ({"me_lr": 5e-4}, ["me_lr"]),
        # Another seed gives other trials in every split, so also another scaling.
        (
            {"seed": 1},
            ["seed", "target_mean", "target_std", "imu_mean", "imu_std", *SPLITS],
        ),
        (
            {"target_scaler_mode": "me_mi_train"},
            ["target_scaler_mode", "target_mean", "target_std"],
        ),
    ],
)
def test_a_teacher_with_other_settings_or_data_is_not_reused(
    tmp_path, saved_teacher, settings, differences
):
    *_, source = saved_teacher
    run, _ = make_run(tmp_path, "new", **settings)
    with pytest.raises(ValueError, match="differs from this run in") as error:
        reuse_teacher(run, source)
    assert str(error.value).split("differs from this run in ")[1].split(", ") == differences
    assert run.results.summary == []


def test_a_teacher_that_does_not_give_its_saved_predictions_again_is_not_reused(
    tmp_path, saved_teacher
):
    *_, source = saved_teacher
    path = source / "predictions" / f"{names.TEACHER}_ME_test.npz"
    ckpt = torch.load(source / "checkpoints" / f"{names.TEACHER}.pt", weights_only=False)
    saved = dict(np.load(path))
    # 1% of each output's standard deviation, ten times the tolerance.
    saved["predicted"] = saved["predicted"] + 0.01 * ckpt["target_std"]
    np.savez_compressed(path, **saved)
    run, outdir = make_run(tmp_path, "new")
    with pytest.raises(ValueError, match="saved ME test predictions"):
        reuse_teacher(run, source)
    assert not (outdir / "checkpoints").exists()


def test_a_missing_teacher_is_an_error(tmp_path):
    harness.write_mock_data(tmp_path, subject=SUBJECT)
    run, _ = make_run(tmp_path, "new")
    with pytest.raises(FileNotFoundError):
        reuse_teacher(run, tmp_path / "earlier" / "fold_0" / SUBJECT)


@pytest.mark.slow
def test_a_reused_teacher_gives_the_results_of_a_run_that_trains_it(tmp_path):
    harness.write_mock_data(tmp_path, subject=SUBJECT)
    earlier, new = tmp_path / "earlier", tmp_path / "new"
    common = ["--data-dir", str(tmp_path), "--folds", "0", "--me-epochs", "1"]
    common += ["--mi-epochs", "1", "--whole-epochs", "--device", "cpu"]
    common += ["--no-b1", "--no-b2", "--no-feature-kd", "--halluc-kd"]
    harness.run_cli([*common, "--results-dir", str(earlier)], module="mtp.modeling.e2t.train")
    # As in our pilot: only the hallucination student, with the teacher of the earlier run.
    harness.run_cli(
        [*common, "--results-dir", str(new), "--no-new-kd", "--reuse-teacher-from", str(earlier)],
        module="mtp.modeling.e2t.train",
    )

    def tables(root):
        folder = root / "fold_0" / SUBJECT
        files = ("summary", "axis_metrics", "training_history", "hallucination")
        return {name: pd.read_csv(folder / f"{name}.csv") for name in files}

    full, reused = tables(earlier), tables(new)
    models = [names.TEACHER, "ME_KD_halluc", "Halluc_KD_to_MI"]
    assert reused["summary"]["model"].tolist() == models
    for name in ("summary", "axis_metrics"):
        expected = full[name][full[name]["model"].isin(models)].reset_index(drop=True)
        pd.testing.assert_frame_equal(reused[name], expected, check_exact=True)
    pd.testing.assert_frame_equal(reused["hallucination"], full["hallucination"], check_exact=True)
    # The teacher is not trained again; the student's training is the same.
    history = reused["training_history"]
    assert history["stage"].unique().tolist() == ["ME KD halluc", "halluc KD -> MI"]
    expected = full["training_history"]
    expected = expected[expected["stage"].isin(history["stage"])][history.columns]
    pd.testing.assert_frame_equal(history, expected.reset_index(drop=True), check_exact=True)

    def teacher_weights(root):
        path = root / "fold_0" / SUBJECT / "checkpoints" / f"{names.TEACHER}.pt"
        return torch.load(path, weights_only=False)["model_state_dict"]

    saved, copied = teacher_weights(earlier), teacher_weights(new)
    assert all(torch.equal(copied[key], value) for key, value in saved.items())
    run_config_path = new / "fold_0" / SUBJECT / "run_config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    assert run_config["reuse_teacher_from"] == str(earlier)

    # A teacher trained with other settings is not used: the subject fails.
    other = tmp_path / "other"
    proc = harness.run_cli(
        [*common, "--results-dir", str(other), "--me-lr", "5e-4"]
        + ["--reuse-teacher-from", str(earlier)],
        check=False,
        module="mtp.modeling.e2t.train",
    )
    assert proc.returncode == 1
    failures = pd.read_csv(other / "failures.csv")
    assert failures["type"].tolist() == ["ValueError"]
    assert "differs from this run in me_lr" in failures["message"].iloc[0]
