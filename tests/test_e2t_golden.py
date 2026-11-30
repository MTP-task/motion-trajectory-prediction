"""Golden-output regression test for the E2T experiment.

Runs two folds with two epochs per stage on small random data (CPU, fixed seed) and
checks that the combined tables match tests/golden_e2t/. Those were first produced by
the original script, run_e2t_kd_all_subjects_kfold.py (received 2026-11-29), with the
same settings; the package reproduced them byte for byte.

A failure means the experiment's behaviour changed. If the change is intended,
regenerate the expected results with `python tests/make_golden_e2t.py`.
"""

import pytest

import harness

pytestmark = pytest.mark.slow


def test_e2t_results_match_golden(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    harness.write_mock_data(data_dir, subject=harness.E2T_SUBJECT)

    harness.run_e2t_package(data_dir, tmp_path / "out")

    actual = harness.read_e2t_results(tmp_path / "out")
    harness.assert_same_results(actual, harness.load_e2t_golden())
