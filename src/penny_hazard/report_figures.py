"""Figures for FULL_REPORT.md, built only from committed result tables -> results/report/.

No model is fitted and no outcome is looked at again: every figure re-presents numbers
already in results/ (and xgb/results/). Colours: development blue, validation orange,
Test A aqua (reference categorical slots 1-3, validated all-pairs); single-series
figures use slot 1.

Usage: uv run python -m penny_hazard.report_figures
"""

from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.km import GRID, INK, INK_2, MUTED, SURFACE

ROOT = Path(__file__).parents[2]
OUT = ROOT / "results" / "report"
XGB = ROOT / "xgb" / "results"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PERIODS = {
    "development": ("Development walk-forward 2018-22", BLUE),
    "validation": ("Validation 2023-24", ORANGE),
    "test_a": ("Test A 2025-26", AQUA),
}
EVENT_TITLES = {
    "E1": "E1: volatility-scaled crash (primary)",
    "E2": "E2: 30% crash (secondary)",
}
MODELS = {
    "B2_recal": "B2 recalibrated (the bar)",
    "B1_cox_sigma": "B1: Cox on log sigma",
    "B2_raw": "B2 raw (no recalibration)",
    "L1_t_recal": "Level 1: Student-t, recal.",
    "L2_cox_strat": "Level 2: stratified Cox",
    "L2_dth": "Level 2: discrete-time hazard",
    "X1_xgb_dth": "Extension: XGBoost (descriptive)",
}


# --------------------------------------------------------------------------- data


def summaries() -> pd.DataFrame:
    """Every model x event x period with its Brier difference vs B2 and slope."""
    parts = [
        ("development", ROOT / "results" / "baselines" / "wf_summary.csv", None),
        ("development", ROOT / "results" / "models" / "develop_summary.csv", "L2_"),
        ("development", XGB / "develop_summary.csv", "X1_"),
        ("validation", ROOT / "results" / "models" / "validation_summary.csv", None),
        ("validation", XGB / "validation_summary.csv", "X1_"),
        ("test_a", ROOT / "results" / "test_a" / "survival_summary.csv", None),
        ("test_a", XGB / "test_a_summary.csv", "X1_"),
    ]
    rows = []
    for period, path, prefix in parts:
        table = pd.read_csv(path)
        if prefix:
            table = table[table["model"].str.startswith(prefix)]
        rows.append(table.assign(period=period))
    out = pd.concat(rows, ignore_index=True)
    return out[out["model"].isin(MODELS)]


# --------------------------------------------------------------------------- style


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
        }
    )
    return plt


def style(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    return path


def period_legend(fig, periods=("development", "validation", "test_a")):
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=PERIODS[p][1], marker="o", linewidth=2, markersize=6)
        for p in periods
    ]
    fig.legend(
        handles,
        [PERIODS[p][0] for p in periods],
        loc="upper center",
        ncol=len(periods),
        frameon=False,
        fontsize=8.5,
        labelcolor=INK_2,
        bbox_to_anchor=(0.5, 1.02),
    )


# --------------------------------------------------------------------------- figures


def fig_timeline(plt) -> Path:
    spans = [
        (
            "Development 2016-01 to 2022-12\n(walk-forward test years 2018-22)",
            "2016-01-04",
            "2022-12-31",
            BLUE,
            False,
        ),
        (
            "Validation 2023-24\n(selection, once)",
            "2023-01-01",
            "2024-12-31",
            ORANGE,
            False,
        ),
        ("Test A 2025-01 to 2026-10\n(once)", "2025-01-01", "2026-10-21", AQUA, False),
        (
            "Test B, forward\n(evaluated on or after 2027-05-31)",
            "2026-10-22",
            "2027-04-30",
            MUTED,
            True,
        ),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.6), facecolor=SURFACE)
    style(ax)
    for i, (label, start, end, color, pending) in enumerate(spans):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        y = len(spans) - 1 - i
        ax.barh(
            y,
            (e - s).days,
            left=s,
            height=0.55,
            color="none" if pending else color,
            edgecolor=color,
            hatch="////" if pending else None,
            linewidth=1.5,
        )
        ax.text(e + pd.Timedelta(days=40), y, label, va="center", fontsize=8, color=INK)
    ax.barh(
        len(spans) - 1,
        (pd.Timestamp("2022-12-31") - pd.Timestamp("2018-01-01")).days,
        left=pd.Timestamp("2018-01-01"),
        height=0.18,
        color=SURFACE,
        alpha=0.6,
    )
    ax.axvline(pd.Timestamp("2026-10-21"), color=INK_2, linewidth=1, linestyle="--")
    ax.text(
        pd.Timestamp("2026-10-21"),
        len(spans) - 0.45,
        " copied data ends 2026-10-21",
        fontsize=7.5,
        color=INK_2,
        va="bottom",
    )
    ax.set_yticks([])
    ax.set_xlim(pd.Timestamp("2015-10-01"), pd.Timestamp("2031-06-01"))
    ax.set_title("Time-ordered splits (purged, 20-bar embargo at each boundary)")
    for side in ("left",):
        ax.spines[side].set_visible(False)
    return save(fig, "fig_timeline.png")


def dot_panels(
    plt,
    table,
    value,
    lo,
    hi,
    models,
    xlabel,
    name,
    reference=None,
    band=None,
    scale=1.0,
):
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 0.45 * len(models) + 1.6), facecolor=SURFACE
    )
    offsets = {"development": 0.24, "validation": 0.0, "test_a": -0.24}  # legend order
    for ax, event in zip(axes, ("E1", "E2"), strict=True):
        style(ax)
        if band:
            ax.axvspan(*band, color=GRID, alpha=0.6, linewidth=0)
        if reference is not None:
            ax.axvline(reference, color=INK_2, linewidth=1, linestyle="--")
        for i, model in enumerate(models):
            y = len(models) - 1 - i
            for period, dy in offsets.items():
                row = table[
                    (table["event"] == event)
                    & (table["model"] == model)
                    & (table["period"] == period)
                ]
                if row.empty:
                    continue
                row = row.iloc[0]
                color = PERIODS[period][1]
                if lo and not np.isnan(row[lo]):
                    ax.plot(
                        [row[lo] * scale, row[hi] * scale],
                        [y + dy] * 2,
                        color=color,
                        linewidth=2,
                        solid_capstyle="round",
                    )
                ax.plot(
                    row[value] * scale,
                    y + dy,
                    "o",
                    color=color,
                    markersize=6,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1.5,
                )
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODELS[m] for m in reversed(models)], fontsize=8.5)
        ax.set_title(EVENT_TITLES[event])
        ax.set_ylim(-0.6, len(models) - 0.4)
    axes[1].set_yticklabels([])
    fig.supxlabel(xlabel, fontsize=9, color=INK_2)
    period_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, name)


def fig_brier_forest(plt, table) -> Path:
    models = [
        "B1_cox_sigma",
        "B2_raw",
        "L1_t_recal",
        "L2_cox_strat",
        "L2_dth",
        "X1_xgb_dth",
    ]
    return dot_panels(
        plt,
        table,
        "diff_brier_20",
        "diff_brier_20_lo",
        "diff_brier_20_hi",
        models,
        "Brier at 20 minus B2's (x 1/1000); left of 0 = better than B2; 95% CI",
        "fig_brier_vs_b2.png",
        reference=0.0,
        scale=1000,
    )


def fig_slopes(plt, table) -> Path:
    models = [
        "B2_recal",
        "B1_cox_sigma",
        "B2_raw",
        "L1_t_recal",
        "L2_cox_strat",
        "L2_dth",
        "X1_xgb_dth",
    ]
    return dot_panels(
        plt,
        table,
        "slope",
        None,
        None,
        models,
        "Calibration slope (shaded: the [0.8, 1.2] band of the decision rule)",
        "fig_calibration_slopes.png",
        reference=1.0,
        band=(0.8, 1.2),
    )


def fig_hazard_ratios(plt) -> Path:
    coef = pd.read_csv(ROOT / "results" / "models" / "validation_coefficients.csv")
    cox = coef[coef["model"] == "L2_cox_strat"].copy()
    cox["lo"] = np.exp(cox["coef"] - 1.96 * cox["se"])
    cox["hi"] = np.exp(cox["coef"] + 1.96 * cox["se"])
    order = cox.groupby("term")["coef"].mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 7.2), facecolor=SURFACE, sharey=True)
    for ax, event in zip(axes, ("E1", "E2"), strict=True):
        style(ax)
        ax.axvline(1.0, color=INK_2, linewidth=1, linestyle="--")
        sub = cox[cox["event"] == event].set_index("term").reindex(order)
        for y, (term, row) in enumerate(sub.iterrows()):
            clear = row["lo"] > 1 or row["hi"] < 1
            ax.plot(
                [row["lo"], row["hi"]],
                [y, y],
                color=BLUE,
                linewidth=2,
                solid_capstyle="round",
            )
            ax.plot(
                row["hazard_ratio"],
                y,
                "o",
                markersize=6,
                markeredgewidth=1.5,
                color=BLUE if clear else SURFACE,
                markeredgecolor=BLUE,
            )
        ax.set_xscale("log")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8)
        ax.set_title(EVENT_TITLES[event])
        ax.set_xlabel(
            "Hazard ratio per 1 SD (log scale), 95% CI\nfilled: CI excludes 1; hollow: it does not"
        )
        from matplotlib.ticker import FixedLocator, NullLocator

        ticks = (
            [0.3, 0.5, 0.7, 1.0, 1.4] if event == "E1" else [0.8, 0.9, 1.0, 1.1, 1.2]
        )
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    fig.suptitle(
        "Level-2 stratified Cox, fitted on all development landmarks (within sigma terciles)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, "fig_cox_hazard_ratios.png")


def fig_shap(plt) -> Path:
    shap = pd.read_csv(XGB / "shap_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor=SURFACE)
    for ax, event in zip(axes, ("E1", "E2"), strict=True):
        style(ax)
        top = (
            shap[shap["event"] == event]
            .nlargest(12, "mean_abs_contribution")
            .iloc[::-1]
        )
        ax.barh(top["input"], top["mean_abs_contribution"], height=0.7, color=BLUE)
        ax.set_title(EVENT_TITLES[event])
        ax.set_xlabel("Mean |SHAP contribution| to the daily hazard's log-odds")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(
        "XGBoost extension: top 12 inputs (tune-test, 20,000 landmarks; descriptive)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "fig_xgb_shap.png")


def fig_skill(plt, table) -> Path:
    main = {
        "validation": pd.read_csv(
            ROOT / "results" / "models" / "validation_summary.csv"
        ),
        "test_a": pd.read_csv(ROOT / "results" / "test_a" / "survival_summary.csv"),
    }
    selected = {"E1": "L2_cox_strat", "E2": "L2_dth"}
    rows = []
    for event in ("E1", "E2"):
        for period in ("validation", "test_a"):
            m = main[period].set_index(["event", "model"])["brier_20"]
            b0, b2, l2 = (
                m[(event, "B0_km")],
                m[(event, "B2_recal")],
                m[(event, selected[event])],
            )
            x = table[
                (table["event"] == event)
                & (table["period"] == period)
                & (table["model"] == "X1_xgb_dth")
            ]["brier_20"].iloc[0]
            label = f"{event} {'validation' if period == 'validation' else 'Test A'}"
            rows.append(
                (label, 100 * (b0 - b2) / b0, 100 * (b2 - l2) / b0, 100 * (l2 - x) / b0)
            )
    parts = [
        ("B2: volatility forecast", BLUE),
        ("Level 2: 22 features, additive", ORANGE),
        ("XGBoost: interactions (extension)", AQUA),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor=SURFACE)
    style(ax)
    for y, (label, *steps) in enumerate(reversed(rows)):
        left = 0.0
        for (name, color), width in zip(parts, steps, strict=True):
            ax.barh(
                y,
                width,
                left=left,
                height=0.6,
                color=color,
                edgecolor=SURFACE,
                linewidth=2,
                label=name if y == 0 else None,
            )
            left += width
        ax.text(left + 0.3, y, f"{left:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlabel(
        "Brier skill vs the constant Kaplan-Meier forecast B0 (%), split by layer"
    )
    ax.set_title("Where the predictive skill comes from")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right")
    ax.set_xlim(0, 25)
    return save(fig, "fig_skill_decomposition.png")


def fig_overlay(plt) -> Path:
    labels = {
        "R3|cox_E1 vs R1": "R3 vs R1: exclude by E1 Cox (primary)",
        "R3|b2_E1 vs R1": "R3 vs R1: exclude by B2's P(E1)",
        "R3|dth_E2 vs R1": "R3 vs R1: exclude by E2 hazard (secondary)",
        "R2|cox_E1 vs R0": "R2 vs R0: exclude by E1 Cox",
        "R2|b2_E1 vs R0": "R2 vs R0: exclude by B2's P(E1)",
        "R2|dth_E2 vs R0": "R2 vs R0: exclude by E2 hazard",
    }
    data = {
        "validation": pd.read_csv(
            ROOT / "results" / "overlay" / "overlay_differences.csv"
        ),
        "test_a": pd.read_csv(ROOT / "results" / "test_a" / "overlay_differences.csv"),
    }
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    style(ax)
    ax.axvline(0, color=INK_2, linewidth=1, linestyle="--")
    keys = list(labels)
    for i, key in enumerate(keys):
        y = len(keys) - 1 - i
        for period, dy in (("validation", 0.15), ("test_a", -0.15)):
            row = data[period].set_index("comparison").loc[key]
            color = PERIODS[period][1]
            ax.plot(
                [100 * row["cvar_diff_lo"], 100 * row["cvar_diff_hi"]],
                [y + dy] * 2,
                color=color,
                linewidth=2,
                solid_capstyle="round",
            )
            ax.plot(
                100 * row["cvar_diff"],
                y + dy,
                "o",
                color=color,
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([labels[k] for k in reversed(keys)], fontsize=8.5)
    ax.set_xlabel(
        "Change in CVaR 5% of trade returns (percentage points; right of 0 = smaller tail loss), 95% CI"
    )
    ax.set_title(
        "Risk overlay: does excluding the day's riskiest decile cut tail losses?"
    )
    period_legend(fig, periods=("validation", "test_a"))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, "fig_overlay_cvar.png")


def main() -> None:
    plt = setup()
    table = summaries()
    paths = [
        fig_timeline(plt),
        fig_brier_forest(plt, table),
        fig_slopes(plt, table),
        fig_hazard_ratios(plt),
        fig_shap(plt),
        fig_skill(plt, table),
        fig_overlay(plt),
    ]
    for path in paths:
        print(path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
