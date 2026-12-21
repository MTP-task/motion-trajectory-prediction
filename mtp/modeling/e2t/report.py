"""Summary tables and figures of an E2T run, as in our results slides.

    python -m mtp.modeling.e2t.report --results-dir D:/MTP_task/results/e2t_kd_kfold_all_kin

Reads ``summary_all_folds.csv`` and ``axis_metrics_all_folds.csv`` from the results
folder and writes to ``<results-dir>/report/``:

- ``overall_MI.csv``, ``overall_ME.csv``: per model, Pearson r as mean ± SD over
  subjects, and the mean RMSE, MAE and NRMSE.
- ``axes_MI.csv``, ``axes_ME.csv``: per axis, the mean r of each model.
- ``paired_MI.csv``: paired comparisons of the MI models: mean difference in r with
  its 95% confidence interval, the paired t-test p value (not adjusted) and how many
  subjects improved. The hallucination student (``--halluc-kd``) is compared with B2
  and with New KD when the results have it.
- ``axis_tests_MI.csv``: the same comparisons per axis, with p values adjusted for
  the number of axes by Holm's method.
- ``axes_MI_B1_vs_B2.png`` and ``axes_MI_B2_vs_KD.png``: r per axis, mean ± SD over
  subjects, with the subjects as dots and stars for Holm-adjusted p < .05, .01, .001.
  A figure is left out when the results have none of its models, as the results of a
  run that trains only the hallucination student have not.

Every subject counts once: its score is the mean over the folds it finished. Only
subjects with the same folds finished for all models are compared.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mtp.modeling.e2t import names

# Model name -> label in the tables and figures.
MI_MODELS = {name: names.LABELS[name] for name in names.MI_MODELS}
ME_MODELS = {name: names.LABELS[name] for name in names.ME_MODELS}
FEATURE_KD_TO_MI = names.KD_TO_MI["feature"]
NEW_KD_TO_MI = names.KD_TO_MI["new"]
HALLUC_KD_TO_MI = names.KD_TO_MI["halluc"]
# (better, worse): the first model's r minus the second's. A comparison is left out when
# the results lack one of its models, as they lack the hallucination student unless the
# run used --halluc-kd.
MI_COMPARISONS = [
    (names.B2_ME_TO_MI, names.B1_MI_ONLY),
    (FEATURE_KD_TO_MI, names.B2_ME_TO_MI),
    (NEW_KD_TO_MI, names.B2_ME_TO_MI),
    (NEW_KD_TO_MI, FEATURE_KD_TO_MI),
    (HALLUC_KD_TO_MI, names.B2_ME_TO_MI),
    (HALLUC_KD_TO_MI, NEW_KD_TO_MI),
]
# The keys of `paired_comparison`, so that a table without comparisons still has its
# columns and can be read back.
COMPARISON_COLUMNS = ["mean_diff", "ci_low", "ci_high", "p", "improved", "n"]


def subject_means(df, keys):
    """Average the metrics of each subject over its folds.

    Parameters
    ----------
    df : DataFrame
        Rows of ``summary_all_folds.csv`` or ``axis_metrics_all_folds.csv``.
    keys : list of str
        Columns that identify a score besides the subject, such as ["model", "task"].

    Returns
    -------
    DataFrame
        One row per subject and `keys`, with the number of folds in "n_folds".
    """
    metrics = [c for c in df.columns if c not in ("subject", "fold", *keys)]
    grouped = df.groupby(["subject", *keys], sort=False)
    out = grouped[metrics].mean()
    out["n_folds"] = grouped["fold"].nunique()
    return out.reset_index()


def overall_table(summary, models, task):
    """Return mean ± SD over subjects of r, and mean RMSE, MAE and NRMSE, per model."""
    per_subject = subject_means(summary[summary["task"] == task], ["model", "task"])
    rows = []
    for model, label in models.items():
        s = per_subject[per_subject["model"] == model]
        if s.empty:
            continue
        rows.append(
            {
                "model": label,
                "r_mean": s["r_mean"].mean(),
                "r_sd": s["r_mean"].std(ddof=1),
                "r_text": f"{s['r_mean'].mean():.4f} ± {s['r_mean'].std(ddof=1):.4f}",
                "rmse": s["rmse_mean"].mean(),
                "mae": s["mae_mean"].mean(),
                "nrmse": s["nrmse_mean"].mean(),
                "n_subjects": len(s),
            }
        )
    return pd.DataFrame(rows)


def axes_table(axes, models, task):
    """Return the mean r over subjects of each axis (rows) and model (columns)."""
    per_subject = subject_means(axes[axes["task"] == task], ["model", "task", "axis"])
    table = per_subject.pivot_table(index="axis", columns="model", values="r", aggfunc="mean")
    order = list(dict.fromkeys(axes["axis"]))
    present = [m for m in models if m in table.columns]
    return table.loc[order, present].rename(columns=models)


def paired_comparison(a, b):
    """Compare two paired arrays of per-subject r.

    Returns
    -------
    dict
        "mean_diff" (a - b), its 95% t confidence interval "ci_low" and "ci_high",
        the paired t-test "p", and "improved" (subjects with a > b) out of "n".
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean = diff.mean()
    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    p = stats.ttest_rel(a, b).pvalue if n > 1 else np.nan
    return {
        "mean_diff": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "p": p,
        "improved": int((diff > 0).sum()),
        "n": n,
    }


def holm(p_values):
    """Return Holm-adjusted p values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def _paired_scores(per_subject, value, a, b, by=()):
    wide = per_subject.pivot_table(index=["subject", *by], columns="model", values=value)
    wide = wide[[a, b]].dropna()
    return wide


def paired_table(summary, task="MI", comparisons=MI_COMPARISONS):
    """Return the paired comparisons of overall r between models, one row each."""
    per_subject = subject_means(summary[summary["task"] == f"{task}_test"], ["model", "task"])
    rows = []
    for a, b in comparisons:
        if not {a, b} <= set(per_subject["model"]):
            continue
        wide = _paired_scores(per_subject, "r_mean", a, b)
        label = names.LABELS
        rows.append(
            {"comparison": f"{label[a]} vs {label[b]}", **paired_comparison(wide[a], wide[b])}
        )
    return pd.DataFrame(rows, columns=["comparison", *COMPARISON_COLUMNS])


def axis_tests(axes, task="MI", comparisons=MI_COMPARISONS):
    """Return paired t-tests of r per axis, Holm-adjusted over the axes of each comparison."""
    per_subject = subject_means(axes[axes["task"] == f"{task}_test"], ["model", "task", "axis"])
    rows = []
    for a, b in comparisons:
        if not {a, b} <= set(per_subject["model"]):
            continue
        wide = _paired_scores(per_subject, "r", a, b, by=("axis",))
        part = []
        for axis in dict.fromkeys(axes["axis"]):
            w = wide.xs(axis, level="axis")
            part.append(
                {"comparison": f"{a} vs {b}", "axis": axis, **paired_comparison(w[a], w[b])}
            )
        p_holm = holm([r["p"] for r in part])
        for r, ph in zip(part, p_holm):
            r["p_holm"] = ph
        rows.extend(part)
    return pd.DataFrame(rows, columns=["comparison", "axis", *COMPARISON_COLUMNS, "p_holm"])


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def axis_figure(axes, models, tests, title, path, task="MI"):
    """Plot r per axis for some models: mean ± SD over subjects, subjects as dots.

    Stars mark the Holm-adjusted p of the first comparison in `tests` that matches the
    first and last model.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_subject = subject_means(axes[axes["task"] == f"{task}_test"], ["model", "task", "axis"])
    axis_names = list(dict.fromkeys(axes["axis"]))
    colors = ["#333333", "#1f88c2", "#f26b2a"] if len(models) == 3 else ["#333333", "#f26b2a"]
    width = 0.25 if len(models) == 3 else 0.35
    fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(axis_names)), 4.8))
    for k, (model, color) in enumerate(zip(models, colors)):
        offset = (k - (len(models) - 1) / 2) * width
        for i, axis in enumerate(axis_names):
            values = per_subject[(per_subject["model"] == model) & (per_subject["axis"] == axis)][
                "r"
            ]
            ax.scatter(np.full(len(values), i + offset), values, s=8, color=color, alpha=0.25)
            ax.errorbar(
                i + offset,
                values.mean(),
                values.std(ddof=1),
                fmt="o",
                color=color,
                capsize=3,
                label=MI_MODELS.get(model, model) if i == 0 else None,
            )
    first, last = models[0], models[-1]
    sel = tests[tests["comparison"].isin([f"{last} vs {first}", f"{first} vs {last}"])]
    for i, axis in enumerate(axis_names):
        row = sel[sel["axis"] == axis]
        if not row.empty and _stars(row["p_holm"].iloc[0]):
            ax.text(
                i,
                0.97,
                _stars(row["p_holm"].iloc[0]),
                ha="center",
                color="#b5450b",
                transform=ax.get_xaxis_transform(),
            )
    ax.set_xticks(range(len(axis_names)))
    ax.set_xticklabels([a.replace("_", "\n", 1) for a in axis_names], fontsize=8)
    ax.set_ylabel("Held-out Pearson correlation (r)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.text(
        0.99,
        0.01,
        "Points/error bars: mean ± SD over subjects | stars: Holm-adjusted paired t-test",
        ha="right",
        fontsize=7,
        color="gray",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_report(results_dir):
    """Write every table and figure of the report to ``<results_dir>/report/``.

    Returns
    -------
    Path
        The report folder.
    """
    results_dir = Path(results_dir)
    summary = pd.read_csv(results_dir / "summary_all_folds.csv")
    axes = pd.read_csv(results_dir / "axis_metrics_all_folds.csv")
    out = results_dir / "report"
    out.mkdir(exist_ok=True)

    for task, models in (("MI", MI_MODELS), ("ME", ME_MODELS)):
        overall_table(summary, models, f"{task}_test").to_csv(
            out / f"overall_{task}.csv", index=False
        )
        axes_table(axes, models, f"{task}_test").to_csv(out / f"axes_{task}.csv")
    paired_table(summary).to_csv(out / "paired_MI.csv", index=False)
    tests = axis_tests(axes)
    tests.to_csv(out / "axis_tests_MI.csv", index=False)

    n = summary["subject"].nunique()
    folds = summary["fold"].nunique()
    mi_models = set(axes.loc[axes["task"] == "MI_test", "model"])
    figures = [
        ([names.B1_MI_ONLY, names.B2_ME_TO_MI], "B1 MI-only vs B2 ME→MI", "axes_MI_B1_vs_B2.png"),
        (
            [names.B2_ME_TO_MI, FEATURE_KD_TO_MI, NEW_KD_TO_MI],
            "B2 ME→MI vs Feature KD vs New KD",
            "axes_MI_B2_vs_KD.png",
        ),
    ]
    for models, compared, filename in figures:
        # Without any of its models, the figure would have no points.
        if mi_models.isdisjoint(models):
            continue
        axis_figure(
            axes,
            models,
            tests,
            f"E2T — MI — {compared} ({n} subjects, {folds} folds)",
            out / filename,
        )
    return out


def main(argv=None):
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results-dir", type=Path, required=True, help="results folder of a run")
    args = parser.parse_args(argv)
    out = make_report(args.results_dir)
    for name in ("overall_MI", "overall_ME", "paired_MI"):
        print(f"\n== {name}\n" + pd.read_csv(out / f"{name}.csv").to_string(index=False))
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
