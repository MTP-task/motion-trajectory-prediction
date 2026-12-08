"""Recording the code and library versions with every result."""

import re

import numpy as np
import torch

from mtp.config import PROJ_ROOT
from mtp.modeling.baselines.config import Config
from mtp.modeling.baselines.results import ResultsLog
from mtp.provenance import git_state, library_versions, provenance


def test_git_state_of_this_repository():
    state = git_state(PROJ_ROOT)
    assert re.fullmatch(r"[0-9a-f]{40}", state["git_commit"])
    assert isinstance(state["git_uncommitted_changes"], bool)


def test_git_state_outside_a_repository(tmp_path):
    assert git_state(tmp_path) == {"git_commit": "unknown", "git_uncommitted_changes": None}


def test_library_versions():
    versions = library_versions()
    assert versions["numpy"] == np.__version__
    assert versions["torch"] == torch.__version__
    assert {"python", "scipy", "pandas", "scikit-learn", "torch_cuda"} <= versions.keys()


def test_baseline_config_sheet_holds_the_versions():
    rows = dict(ResultsLog(Config(), ["wrist_Vx"]).config_rows())
    for name, value in provenance().items():
        assert rows[name] == str(value)
