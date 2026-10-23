"""Descriptive Kaplan-Meier, level 0 (PROJECT.md section 6) -> results/km/.

Development landmarks only (2016-2022, window inside the period): validation and test
outcomes are not looked at before their single evaluation. Events are the frozen ones
(low-based, H = 20): E1 (kappa = 2.0, primary) and E2 (30%).

Discrete time k = 1..H; a landmark is at risk at bar k when time >= k (survivors
followed through H have time = H). Overlapping landmarks make Greenwood intervals far
too narrow, so every interval is a calendar-month block bootstrap.

Groups: penny universe vs mid-cap reference; by year; by sigma quintile (quintile
edges pooled over the development landmarks of each set).

Usage: uv run python -m penny_hazard.km   (after `penny_hazard.midcap build`)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.evaluate import block_bootstrap

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results" / "km"
HORIZON = 20
N_BOOT = 1000
EVENTS = {"E1": "E1_k2.0", "E2": "E2"}

# Chart tokens (dataviz reference palette, light surface; validated 2026-10-23)
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = {"penny": "#2a78d6", "mid-cap": "#eb6834"}
ORDINAL_5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]


def kaplan_meier(
    time: np.ndarray,
    event: np.ndarray,
    horizon: int = HORIZON,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """S(k) for k = 0..horizon (S(0) = 1)."""
    time = np.asarray(time, dtype=int)
    event = np.asarray(event, dtype=bool)
    w = np.ones(len(time)) if weights is None else np.asarray(weights, dtype=float)
    keep = time >= 1  # landmarks without any follow-up bar carry no information
    time, event, w = time[keep], event[keep], w[keep]
    exits = np.bincount(time, weights=w, minlength=horizon + 1)[: horizon + 1]
    deaths = np.bincount(time[event], weights=w[event], minlength=horizon + 1)[
        : horizon + 1
    ]
    at_risk = w.sum() - np.concatenate([[0.0], np.cumsum(exits)[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        hazard = np.where(at_risk > 0, deaths / at_risk, 0.0)
    hazard[0] = 0.0
    return np.cumprod(1 - hazard)


def km_summary(
    frame: pd.DataFrame, name: str, n_boot: int = N_BOOT, seed: int = 0
) -> dict:
    """Counts, S(5), S(10), S(20) and a month-block bootstrap CI of 1 - S(20)."""
    time = frame[f"time_{name}"].to_numpy()
    event = frame[f"event_{name}"].to_numpy()
    surv = kaplan_meier(time, event)
    months = frame["date"].dt.to_period("M").astype(str).to_numpy()
    reps = block_bootstrap(
        lambda w: 1 - kaplan_meier(time, event, weights=w)[HORIZON],
        months,
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "landmarks": len(frame),
        "events": int(event.sum()),
        "months": len(np.unique(months)),
        "S5": surv[5],
        "S10": surv[10],
        "S20": surv[20],
        "F20": 1 - surv[20],
        "F20_lo": float(np.percentile(reps, 2.5)),
        "F20_hi": float(np.percentile(reps, 97.5)),
    }


def sigma_quintile(sigma: pd.Series) -> pd.Series:
    """Quintile 1 (calm) .. 5 (wild), edges pooled over the given landmarks."""
    return pd.qcut(sigma, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def tables(
    penny: pd.DataFrame, midcap: pd.DataFrame, n_boot: int = N_BOOT
) -> dict[str, pd.DataFrame]:
    rows = {"groups": [], "year": [], "sigma": []}
    sets = {"penny": penny, "mid-cap": midcap}
    for label, name in EVENTS.items():
        for group, frame in sets.items():
            rows["groups"].append(
                {"event": label, "set": group, **km_summary(frame, name, n_boot)}
            )
            for year, part in frame.groupby(frame["date"].dt.year):
                rows["year"].append(
                    {
                        "event": label,
                        "set": group,
                        "year": year,
                        **km_summary(part, name, n_boot),
                    }
                )
            quintile = sigma_quintile(frame["sigma"])
            for q, part in frame.groupby(quintile):
                rows["sigma"].append(
                    {
                        "event": label,
                        "set": group,
                        "quintile": q,
                        "sigma_min": part["sigma"].min(),
                        "sigma_max": part["sigma"].max(),
                        **km_summary(part, name, n_boot),
                    }
                )
    return {key: pd.DataFrame(value) for key, value in rows.items()}


def curves(frame: pd.DataFrame, name: str) -> np.ndarray:
    """Cumulative incidence 1 - S(k), k = 0..H."""
    return 1 - kaplan_meier(frame[f"time_{name}"], frame[f"event_{name}"])


def _style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")


def plot_all(
    penny: pd.DataFrame,
    midcap: pd.DataFrame,
    year_table: pd.DataFrame,
    rw_e1: np.ndarray,
    out: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    paths = []
    k = np.arange(HORIZON + 1)

    # 1. penny vs mid-cap, E1 and E2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, (label, name) in zip(axes, EVENTS.items(), strict=True):
        for group, frame in (("penny", penny), ("mid-cap", midcap)):
            f = curves(frame, name)
            ax.step(k, f, where="post", color=SERIES[group], linewidth=2, label=group)
            ax.annotate(
                f"{group} {f[-1]:.1%}",
                (k[-1], f[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=INK_2,
                fontsize=9,
            )
        if label == "E1":
            ax.plot(
                k,
                rw_e1,
                color=MUTED,
                linewidth=1.5,
                linestyle="--",
                label="random walk, own sigma",
            )
        _style(ax, f"{label}: probability of a crash within k bars")
        ax.set_xlabel("bars after the landmark (k)", color=INK_2)
        ax.set_xlim(0, HORIZON + 6)
        ax.set_xticks(range(0, HORIZON + 1, 5))
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.text(
        0.01,
        0.01,
        "Development landmarks 2016-2022; Kaplan-Meier; low-based events, H = 20.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths.append(out / "km_penny_vs_midcap.png")
    fig.savefig(paths[-1], dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 2. by year: 1 - S(20) per year with bootstrap CI, two series
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, label in zip(axes, EVENTS, strict=True):
        part = year_table[year_table["event"] == label]
        for group, shift in (("penny", -0.08), ("mid-cap", 0.08)):
            g = part[part["set"] == group]
            ax.errorbar(
                g["year"] + shift,
                g["F20"],
                yerr=[g["F20"] - g["F20_lo"], g["F20_hi"] - g["F20"]],
                color=SERIES[group],
                linewidth=2,
                marker="o",
                markersize=5,
                capsize=3,
                label=group,
            )
        _style(ax, f"{label}: probability of a crash within 20 bars, by year")
        ax.set_xlabel("landmark year", color=INK_2)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.text(
        0.01,
        0.01,
        "Bars: 95% calendar-month block-bootstrap intervals.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths.append(out / "km_by_year.png")
    fig.savefig(paths[-1], dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 3. by sigma quintile (penny), E1 and E2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    quintile = sigma_quintile(penny["sigma"])
    for ax, (label, name) in zip(axes, EVENTS.items(), strict=True):
        for q in range(1, 6):
            f = curves(penny[quintile == q], name)
            ax.step(
                k,
                f,
                where="post",
                color=ORDINAL_5[q - 1],
                linewidth=2,
                label=f"Q{q}" + (" (calm)" if q == 1 else " (wild)" if q == 5 else ""),
            )
            ax.annotate(
                f"Q{q} {f[-1]:.1%}",
                (k[-1], f[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=INK_2,
                fontsize=8,
            )
        _style(ax, f"{label}: penny universe by sigma quintile")
        ax.set_xlabel("bars after the landmark (k)", color=INK_2)
        ax.set_xlim(0, HORIZON + 6)
        ax.set_xticks(range(0, HORIZON + 1, 5))
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.text(
        0.01,
        0.01,
        "Quintiles of the 60-bar sigma at the landmark, pooled over development.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths.append(out / "km_by_sigma_quintile.png")
    fig.savefig(paths[-1], dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return paths


def development_events(lm: pd.DataFrame) -> pd.DataFrame:
    keep = (lm["period"] == "development") & ~lm["purged"] & (lm["n_follow"] > 0)
    return lm[keep].reset_index(drop=True)


def main() -> None:
    from penny_hazard.baselines import simulate_drawdown_table
    from penny_hazard.midcap import OUT

    penny = development_events(pd.read_parquet(OUT / "penny_landmarks_h20.parquet"))
    midcap = development_events(pd.read_parquet(OUT / "landmarks_h20.parquet"))
    out = tables(penny, midcap)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for key, table in out.items():
        table.to_csv(RESULTS / f"km_{key}.csv", index=False)
    table = simulate_drawdown_table(HORIZON)
    rw_e1 = np.concatenate(
        [
            [0.0],
            [
                table(np.array([2.0 * np.sqrt(HORIZON)]), k)[0]
                for k in range(1, HORIZON + 1)
            ],
        ]
    )
    paths = plot_all(penny, midcap, out["year"], rw_e1, RESULTS)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for key, table in out.items():
            print(f"--- {key}")
            print(table.round(4).to_string(index=False))
    print("random walk (closes, own sigma) P(E1 by 20):", round(rw_e1[-1], 4))
    print("plots:", ", ".join(p.name for p in paths))


if __name__ == "__main__":
    main()
