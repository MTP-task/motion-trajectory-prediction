"""Regenerate tests/golden_e2t/, the expected results used by test_e2t_golden.py.

Only do this when you intend to change the E2T results, and say why in the commit
message.

    python tests/make_golden_e2t.py
"""

from pathlib import Path
import sys
import tempfile

# Lets this script import mtp from the repo even when the package is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness


def main():
    """Run the E2T experiment on mock data and save its tables as the new expected results."""
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        data_dir.mkdir()
        harness.write_mock_data(data_dir, subject=harness.E2T_SUBJECT)
        harness.run_e2t_package(data_dir, Path(tmp) / "out")
        results = harness.read_e2t_results(Path(tmp) / "out")

    harness.save_e2t_golden(results)
    print(f"Wrote golden results to {harness.E2T_GOLDEN_DIR}")


if __name__ == "__main__":
    main()
