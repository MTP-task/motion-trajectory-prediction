"""Optional logging of E2T runs to Weights & Biases (wandb.ai), turned on with ``--wandb``.

Each subject and fold becomes one wandb run, named for example "s013-fold0" and grouped
by the results folder, so all runs of one experiment are listed together. A run logs every epoch of
every training stage (losses and validation r, plotted against that stage's epoch),
the test scores of each model in its summary, and the result tables at the end.

The account settings are read from the environment, normally from the ``.env`` file in
the repository root (see ``sample.env``): ``WANDB_API_KEY``, ``WANDB_PROJECT``,
``WANDB_ENTITY`` and ``WANDB_MODE``. Without an API key the runs are written offline,
into ``<results_dir>/wandb``, and can be uploaded later with ``wandb sync``. The file is
read again before each subject and fold.

Logging never changes the results: it draws no random numbers from PyTorch or NumPy.
"""

import logging
import netrc
import os
from pathlib import Path

import pandas as pd

from mtp.config import PROJ_ROOT

log = logging.getLogger(__name__)

DEFAULT_PROJECT = "motion-trajectory-prediction"
# Per-epoch fields that are labels, not metrics.
_NOT_METRICS = ("stage", "kd_mode", "subject", "fold")


def wandb_mode(env_file=PROJ_ROOT / ".env"):
    """Load the wandb settings from `env_file` and return the mode to use.

    Settings already in the environment win over the file. The file is read again for
    each run, so a key added to ``.env`` during a long run is used from the next subject
    or fold on. Without an API key, in the environment or from ``wandb login``, wandb
    would stop and ask for one, so the runs are written offline instead.

    Returns
    -------
    str
        "online", "offline" or "disabled": ``WANDB_MODE`` if it is set, otherwise
        "online" with an API key and "offline" without one.
    """
    from dotenv import load_dotenv

    load_dotenv(env_file, override=False)
    # Empty lines such as "WANDB_MODE=" in .env mean "not set".
    for key in [k for k, v in os.environ.items() if k.startswith("WANDB_") and not v.strip()]:
        del os.environ[key]
    mode = os.environ.get("WANDB_MODE")
    if mode:
        return mode
    if _has_api_key():
        return "online"
    log.warning(
        "No wandb API key found (WANDB_API_KEY in .env, or `wandb login`); writing this run "
        "offline. Upload it later with: wandb sync <results-dir>/wandb/offline-run-*"
    )
    return "offline"


def _has_api_key():
    if os.environ.get("WANDB_API_KEY"):
        return True
    for name in (".netrc", "_netrc"):
        path = Path.home() / name
        try:
            if path.exists() and netrc.netrc(path).authenticators("api.wandb.ai"):
                return True
        except (netrc.NetrcParseError, OSError):
            continue
    return False


class WandbTracker:
    """Log one subject and fold to wandb.

    If the run cannot be started, for example without a network connection, a warning
    is logged and every method does nothing, so training goes on.

    Parameters
    ----------
    cfg : E2TConfig
    subject : str
    fold : int
    """

    def __init__(self, cfg, subject, fold):
        self.run = None
        self._stages = set()
        try:
            import wandb

            self._wandb = wandb
            mode = wandb_mode()
            config = {
                k: v
                for k, v in vars(cfg).items()
                # Local folder paths are left out; the group gives the results folder.
                if k not in ("data_dir", "results_dir")
            }
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT,
                entity=os.environ.get("WANDB_ENTITY") or None,
                group=cfg.results_dir.name,
                job_type=cfg.target_stream,
                name=f"{subject}-fold{fold}",
                tags=[cfg.target_stream, f"fold{fold}"],
                config={
                    **config,
                    "output_axes": cfg.output_axes,
                    "subject": subject,
                    "fold": fold,
                },
                dir=str(cfg.results_dir),
                mode=mode,
            )
        except Exception as exc:  # noqa: BLE001 - logging must never stop training
            log.warning(
                "wandb run not started (%s: %s); continuing without it", type(exc).__name__, exc
            )
            self.run = None

    def log_epoch(self, row):
        """Log one row of the training history; see `mtp.modeling.e2t.training.train`."""
        if self.run is None:
            return
        stage = row["stage"]
        if stage not in self._stages:
            self._stages.add(stage)
            self.run.define_metric(f"{stage}/epoch")
            self.run.define_metric(f"{stage}/*", step_metric=f"{stage}/epoch")
        self.run.log({f"{stage}/{k}": v for k, v in row.items() if k not in _NOT_METRICS})

    def log_test(self, model, task, results):
        """Put one model's test scores in the run summary, as "<model>/<task>_test/<metric>"."""
        if self.run is None:
            return
        for metric, value in results.items():
            self.run.summary[f"{model}/{task}_test/{metric}"] = value

    def finish(self, summary=None, axes=None, failed=False):
        """Upload the result tables, if given, and close the run."""
        if self.run is None:
            return
        for name, rows in (("summary", summary), ("axis_metrics", axes)):
            if rows:
                self.run.log({name: self._wandb.Table(dataframe=pd.DataFrame(rows))})
        self.run.finish(exit_code=1 if failed else 0)
        self.run = None
