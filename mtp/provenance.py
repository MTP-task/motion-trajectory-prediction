"""Record which code and library versions produced a result.

Every result file says which git commit of this repository made it, whether the code
had uncommitted changes, and which versions of Python and of the libraries that affect
the numbers were installed. With these, a result can be checked or made again later.
"""

import platform
import subprocess

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from mtp.config import PROJ_ROOT


def git_state(repo=PROJ_ROOT):
    """Return the git commit of `repo` and whether its tracked files had changes.

    Parameters
    ----------
    repo : Path
        A folder in the git repository.

    Returns
    -------
    dict
        "git_commit": the full commit hash, or "unknown" if git or the repository is
        not available. "git_uncommitted_changes": True if tracked files differed from
        that commit, so the result may not come from the commit exactly; None if
        unknown.
    """
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        changes = _git(repo, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_uncommitted_changes": None}
    return {"git_commit": commit, "git_uncommitted_changes": bool(changes)}


def _git(repo, *args):
    """Run a git command in `repo` and return its output."""
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def library_versions():
    """Return the versions of Python and of the libraries that affect the results."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def provenance(repo=PROJ_ROOT):
    """Return `git_state` and `library_versions` in one dict."""
    return {**git_state(repo), **library_versions()}
