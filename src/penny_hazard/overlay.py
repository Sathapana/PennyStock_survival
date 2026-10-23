"""Phase 8 risk overlay on validation (PROJECT.md sections 8 and 8.1) -> results/overlay/.

Risk reduction, not profitability. One hypothetical trade per validation landmark: entry
at the open of bar t+1, exit at the close of bar t+20 (or the last close if the series
ends first), split-adjusted prices, round-trip cost subtracted per trade.

Rules, weights per landmark date with mean 1 over the day's (kept) landmarks:
  R0 equal weight, R1 inverse volatility (B2's HAR sigma_hat), R2 exclude the day's top
  decile of predicted P(E1 by 20) (Phase 6 selected E1 model), R3 = R1 + R2.
Pre-registered: R3 vs R1 works iff CVaR 5% improves with the 95% CI above 0 and the mean
return difference is >= 0 (point estimate). Month-block bootstrap, paired across rules.

Usage: uv run python -m penny_hazard.overlay   (clean git tree; run once)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results" / "overlay"
ALPHA = 0.05  # CVaR level
LOSS = -0.30  # "losing >= 30%"
EXCLUDE = 0.10  # top decile
PRIMARY = ("R1", "R3|cox_E1")
SECONDARY = ("R1", "R3|dth_E2")  # added for Test A / Test B (PROJECT.md section 7.4)
PERIODS = {
    "validation": ("validation_2023_2024", "validation 2023-2024"),
    "test_a": ("test_a_2025_2026", "Test A 2025-2026"),
    "test_b": ("test_b_2026_2027", "Test B 2026-2027"),
}


# --------------------------------------------------------------------------- trades


def trade_paths(panel: pd.DataFrame, keys: pd.DataFrame, horizon: int) -> dict:
    """Entry open of bar t+1; closes and dates of bars t+1..t+H within the series
    (NaN / NaT past its end); exit = last of those closes."""
    p = panel.sort_values(["series", "date"], kind="stable", ignore_index=True)
    index = pd.MultiIndex.from_frame(p[["series", "date"]])
    pos = index.get_indexer(pd.MultiIndex.from_frame(keys[["series", "date"]]))
    if (pos < 0).any():
        raise KeyError(f"{int((pos < 0).sum())} landmarks not in the panel")
    series = p["series"].to_numpy()
    idx = pos[:, None] + np.arange(1, horizon + 1)[None, :]
    inside = idx < len(p)
    idx = np.where(inside, idx, len(p) - 1)
    valid = inside & (series[idx] == series[pos][:, None])
    valid = np.cumprod(valid, axis=1).astype(bool)
    if not valid[:, 0].all():
        raise ValueError("a landmark has no bar t+1")
    close = np.where(valid, p["close"].to_numpy()[idx], np.nan)
    raw_dates = p["date"].to_numpy()
    dates = np.where(valid, raw_dates[idx], np.array("NaT", dtype=raw_dates.dtype))
    entry = p["open"].to_numpy()[pos + 1]
    n_bars = valid.sum(axis=1)
    exit_close = close[np.arange(len(pos)), n_bars - 1]
    return {
        "entry": entry,
        "close": close,
        "dates": dates,
        "n_bars": n_bars,
        "gross": exit_close / entry - 1,
    }


# --------------------------------------------------------------------------- rules


def rule_weights(day, inv_vol=None, score=None, exclude: float = EXCLUDE) -> np.ndarray:
    """Per-day weights with mean 1 over the kept landmarks. `score` drops the
    floor(n * exclude) highest-scoring landmarks of each day (ties: first in order)."""
    day = pd.Series(np.asarray(day))
    keep = np.ones(len(day), dtype=bool)
    if score is not None:
        score = np.asarray(score, dtype=float)
        if np.isnan(score).any():
            raise ValueError("missing exclusion scores")
        rank = pd.Series(score).groupby(day).rank(method="first", ascending=False)
        n = day.map(day.value_counts())
        keep = (rank > np.floor(n * exclude)).to_numpy()
    base = np.ones(len(day)) if inv_vol is None else np.asarray(inv_vol, dtype=float)
    if np.isnan(base).any() or (base <= 0).any():
        raise ValueError("inverse-volatility weights must be positive")
    w = np.where(keep, base, 0.0)
    total = pd.Series(w).groupby(day).transform("sum").to_numpy()
    kept = pd.Series(keep.astype(float)).groupby(day).transform("sum").to_numpy()
    return w * kept / total


def weighted_cvar(
    values: np.ndarray, weights: np.ndarray, alpha: float = ALPHA
) -> float:
    """Weighted mean of the worst `alpha` share of total weight (fractional boundary)."""
    order = np.argsort(values, kind="stable")
    return _cvar_sorted(values[order], weights[order], alpha)


def _cvar_sorted(v: np.ndarray, w: np.ndarray, alpha: float) -> float:
    cw = np.cumsum(w)
    cut = alpha * cw[-1]
    j = int(np.searchsorted(cw, cut))
    before = cw[j - 1] if j > 0 else 0.0
    return float((np.sum(w[:j] * v[:j]) + (cut - before) * v[j]) / cut)


def metrics(net: np.ndarray, w: np.ndarray, order: np.ndarray | None = None) -> dict:
    order = np.argsort(net, kind="stable") if order is None else order
    total = w.sum()
    return {
        "mean": float(np.sum(w * net) / total),
        "cvar": _cvar_sorted(net[order], w[order], ALPHA),
        "share_loss_30": float(np.sum(w * (net <= LOSS)) / total),
    }


# --------------------------------------------------------------------------- book


def book_values(
    day_idx: np.ndarray,
    entry: np.ndarray,
    close: np.ndarray,
    bar_idx: np.ndarray,
    weights: np.ndarray,
    cost: float,
    horizon: int,
    n_days: int,
) -> tuple[np.ndarray, int, int]:
    """Value of the 20-sleeve book (starts at 1) on calendar days first..last, the first
    day index, and the number of trades closed early because of missing bars.

    The cohort of calendar day i is held by sleeve i mod horizon: invested at the t+1
    opens with weights normalized to sum 1, marked at each trade's last close on or
    before each day, closed at the close of day i + horizon with the cost deducted."""
    cohorts = np.unique(day_idx)
    first, last = int(cohorts[0]), int(cohorts[-1]) + horizon
    if last >= n_days:
        raise ValueError("calendar too short for the book")
    values = np.full((horizon, n_days), np.nan)
    values[:, first] = 1.0 / horizon
    current = np.full(horizon, 1.0 / horizon)
    steps = np.arange(1, horizon + 1)
    late = 0
    for i in cohorts:
        s = i % horizon
        rows = np.flatnonzero((day_idx == i) & (weights > 0))
        v = current[s]
        values[s, i] = v
        if len(rows) == 0:
            continue
        w = weights[rows] / weights[rows].sum()
        seen = (
            bar_idx[rows][:, None, :] <= (i + steps)[None, :, None]
        )  # (r, day j, bar)
        count = seen.sum(axis=2)  # bars closed by day i + j
        marks = np.where(
            count > 0,
            np.take_along_axis(close[rows], np.maximum(count - 1, 0), axis=1),
            entry[rows][:, None],
        )
        late += int((count[:, -1] < (~np.isnan(close[rows])).sum(axis=1)).sum())
        path = v * (w[:, None] * marks / entry[rows][:, None]).sum(axis=0)
        path[-1] -= v * cost
        values[s, i + 1 : i + horizon + 1] = path
        current[s] = path[-1]
    filled = pd.DataFrame(values[:, first : last + 1].T).ffill().to_numpy()
    return filled.sum(axis=1), first, late


def max_drawdown(values: np.ndarray) -> float:
    peak = np.maximum.accumulate(values)
    return float(np.max(1 - values / peak))


def maxdd_bootstrap(
    returns: dict[str, np.ndarray], months: np.ndarray, n_boot: int, seed: int = 0
) -> dict[str, np.ndarray]:
    """Max drawdown of daily book returns resampled by calendar month (blocks drawn
    with replacement, concatenated in drawn order); the same draws for every rule."""
    codes, uniques = pd.factorize(months)
    blocks = [np.flatnonzero(codes == k) for k in range(len(uniques))]
    rng = np.random.default_rng(seed)
    out = {name: np.empty(n_boot) for name in returns}
    for b in range(n_boot):
        rows = np.concatenate(
            [blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]
        )
        for name, r in returns.items():
            out[name][b] = max_drawdown(np.cumprod(1 + r[rows]))
    return out


def overlay_works(row: dict) -> bool:
    """PROJECT.md section 8.1: CVaR(R3) - CVaR(R1) CI entirely above 0 and the mean
    return difference (point estimate) not below 0."""
    return bool(row["cvar_diff_lo"] > 0 and row["mean_diff"] >= 0)


# --------------------------------------------------------------------------- run


def calendar_index(cal: pd.DatetimeIndex, dates: np.ndarray) -> np.ndarray:
    flat = pd.DatetimeIndex(np.asarray(dates).ravel())
    out = cal.get_indexer(flat)
    out = np.where(flat.isna(), np.iinfo(np.int64).max, out)
    if (out < 0).any():
        raise ValueError("bar dates missing from the trading calendar")
    return out.reshape(np.shape(dates))


def fit_inputs(config: dict, period: str = "validation") -> tuple[pd.DataFrame, dict]:
    """Landmarks of `period` and the model inputs, all fitted on development."""
    from penny_hazard.baselines import RandomWalkBaseline, simulate_drawdown_table
    from penny_hazard.evaluate import brier_contributions, censoring_km
    from penny_hazard.models import (
        CoxFeatures,
        DiscreteHazard,
        load_ph_decision,
        validation_split,
    )
    from penny_hazard.walkforward import build_frames

    horizon = config["events"]["horizon"]
    frames = build_frames(config, ("development", period), with_features=True)
    if period == "validation":
        [(_, train, test)] = validation_split(frames["E1"], config)
    else:
        from penny_hazard.holdout import test_split

        [(_, train, test)] = test_split(frames["E1"], config, period)
    e1, e2 = frames["E1"], frames["E2"]
    tr1, te1, tr2, te2 = e1[train], e1[test], e2[train], e2[test]
    g1 = censoring_km(tr1["time"], tr1["event"], horizon=horizon)
    g2 = censoring_km(tr2["time"], tr2["event"], horizon=horizon)
    selected = pd.read_csv(ROOT / "results" / "models" / "validation_summary.csv")
    selected = selected[selected["selected"]].set_index("event")["model"].to_dict()
    if selected != {"E1": "L2_cox_strat", "E2": "L2_dth"}:
        raise ValueError(f"unexpected Phase 6 selection: {selected}")
    ph = load_ph_decision()["events"]
    b2 = RandomWalkBaseline(
        horizon, "gaussian", recalibrate=True, table=simulate_drawdown_table(horizon)
    ).fit(tr1, g1)
    cox = CoxFeatures(horizon, stratify_sigma=ph["E1"]["stratify_sigma"]).fit(tr1)
    dth = DiscreteHazard(horizon).fit(tr2)
    f = {
        "B2_recal": b2.predict(te1),
        "L2_cox_strat": cox.predict(te1),
        "L2_dth": dth.predict(te2),
    }
    check = {}
    for name, pred in f.items():
        te, g = (te2, g2) if name == "L2_dth" else (te1, g1)
        terms = brier_contributions(
            te["time"].to_numpy(),
            te["event"].to_numpy(),
            1 - pred[:, -1],
            horizon,
            g=g,
            horizon=horizon,
        )
        check[name] = float(terms.mean())
    inputs = {
        "sigma_hat": b2.har.predict_sigma(te1),
        "scores": {
            "cox_E1": f["L2_cox_strat"][:, -1],
            "b2_E1": f["B2_recal"][:, -1],
            "dth_E2": f["L2_dth"][:, -1],
        },
        "brier_check": check,
    }
    return te1.reset_index(drop=True), inputs


def all_weights(day, sigma_hat, scores: dict) -> dict[str, np.ndarray]:
    inv = 1 / np.asarray(sigma_hat, dtype=float)
    out = {"R0": rule_weights(day), "R1": rule_weights(day, inv)}
    for source, score in scores.items():
        out[f"R2|{source}"] = rule_weights(day, score=score)
        out[f"R3|{source}"] = rule_weights(day, inv, score)
    return out


def comparisons(weights: dict) -> list[tuple[str, str]]:
    pairs = [PRIMARY]
    for name in weights:
        if name.startswith("R3|") and name != PRIMARY[1]:
            pairs.append(("R1", name))
        if name.startswith("R2|"):
            pairs.append(("R0", name))
    return pairs


def run(
    config: dict, commit: str, n_boot: int = 1000, period: str = "validation"
) -> None:
    from penny_hazard import events as ev
    from penny_hazard.evaluate import block_bootstrap
    from penny_hazard.walkforward import append_trials

    horizon = config["events"]["horizon"]
    ov = config["overlay"]
    if ov["holding_bars"] != horizon or ov["entry"] != "next_open":
        raise ValueError("overlay config does not match PROJECT.md section 8.1")
    costs = [ov["round_trip_cost"], *ov["cost_sensitivity"]]
    test, inputs = fit_inputs(config, period)
    out_dir = RESULTS if period == "validation" else ROOT / "results" / period
    panel = pd.read_parquet(
        ev.PROCESSED / "daily_panel.parquet",
        columns=["series", "date", "open", "close"],
    )
    paths = trade_paths(panel, test, horizon)
    cal = pd.DatetimeIndex(pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"])
    day_idx = calendar_index(cal, test["date"].to_numpy())
    bar_idx = calendar_index(cal, paths["dates"])
    weights = all_weights(
        test["date"].to_numpy(), inputs["sigma_hat"], inputs["scores"]
    )
    months = test["month"].to_numpy()
    gross = paths["gross"]
    order = np.argsort(gross, kind="stable")  # the same order at every cost

    rows, books = [], {}
    for cost in costs:
        net = gross - cost
        for name, w in weights.items():
            values, first, late = book_values(
                day_idx,
                paths["entry"],
                paths["close"],
                bar_idx,
                w,
                cost,
                horizon,
                len(cal),
            )
            if cost == costs[0]:
                books[name] = pd.Series(values, index=cal[first : first + len(values)])
            rows.append(
                {
                    "cost": cost,
                    "rule": name.split("|")[0],
                    "source": name.split("|")[1] if "|" in name else "",
                    "key": name,
                    "trades": int((w > 0).sum()),
                    **metrics(net, w, order),
                    "max_drawdown": max_drawdown(values),
                    "late_trades": late,
                }
            )
    summary = pd.DataFrame(rows)

    # paired month-block bootstrap at the main cost
    net = gross - costs[0]
    names = list(weights)

    def stat(wb):
        out = []
        for name in names:
            m = metrics(net, weights[name] * wb, order)
            out += [m["mean"], m["cvar"], m["share_loss_30"]]
        return np.array(out)

    reps = block_bootstrap(stat, months, n_boot=n_boot, seed=0).reshape(
        n_boot, len(names), 3
    )
    book_returns = {k: b.pct_change().fillna(0.0).to_numpy() for k, b in books.items()}
    book_months = next(iter(books.values())).index.to_period("M").astype(str).to_numpy()
    dd_reps = maxdd_bootstrap(book_returns, book_months, n_boot)
    main = summary[summary["cost"] == costs[0]].set_index("key")
    for j, metric in enumerate(["mean", "cvar", "share_loss_30"]):
        for i, name in enumerate(names):
            main.loc[name, f"{metric}_lo"] = np.percentile(reps[:, i, j], 2.5)
            main.loc[name, f"{metric}_hi"] = np.percentile(reps[:, i, j], 97.5)
    for name in names:
        main.loc[name, "max_drawdown_lo"] = np.percentile(dd_reps[name], 2.5)
        main.loc[name, "max_drawdown_hi"] = np.percentile(dd_reps[name], 97.5)

    diffs = []
    for base, other in comparisons(weights):
        i, k = names.index(base), names.index(other)
        row = {"comparison": f"{other} vs {base}", "base": base, "rule": other}
        for j, metric in enumerate(["mean", "cvar", "share_loss_30"]):
            d = reps[:, k, j] - reps[:, i, j]
            row[f"{metric}_diff"] = main.loc[other, metric] - main.loc[base, metric]
            row[f"{metric}_diff_lo"] = np.percentile(d, 2.5)
            row[f"{metric}_diff_hi"] = np.percentile(d, 97.5)
        d = dd_reps[other] - dd_reps[base]
        row["max_drawdown_diff"] = (
            main.loc[other, "max_drawdown"] - main.loc[base, "max_drawdown"]
        )
        row["max_drawdown_diff_lo"] = np.percentile(d, 2.5)
        row["max_drawdown_diff_hi"] = np.percentile(d, 97.5)
        diffs.append(row)
    diffs = pd.DataFrame(diffs)
    primary = diffs.iloc[0].to_dict()
    decision = {
        "commit": commit,
        "comparison": f"{PRIMARY[1]} vs {PRIMARY[0]}",
        "cost": costs[0],
        "works": overlay_works(primary),
        "cvar_diff": primary["cvar_diff"],
        "cvar_diff_ci": [primary["cvar_diff_lo"], primary["cvar_diff_hi"]],
        "mean_diff": primary["mean_diff"],
        "mean_diff_ci": [primary["mean_diff_lo"], primary["mean_diff_hi"]],
        "trades": len(test),
        "days": len(np.unique(day_idx)),
        "short_trades": int((paths["n_bars"] < horizon).sum()),
        "brier_check": inputs["brier_check"],
    }
    if period != "validation":
        secondary = diffs[diffs["rule"] == SECONDARY[1]].iloc[0].to_dict()
        decision["secondary"] = {
            "comparison": f"{SECONDARY[1]} vs {SECONDARY[0]}",
            "chosen_after_validation": True,
            "works": overlay_works(secondary),
            "cvar_diff": secondary["cvar_diff"],
            "cvar_diff_ci": [secondary["cvar_diff_lo"], secondary["cvar_diff_hi"]],
            "mean_diff": secondary["mean_diff"],
            "mean_diff_ci": [secondary["mean_diff_lo"], secondary["mean_diff_hi"]],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summary.merge(
        main.reset_index()[
            ["key", *[c for c in main.columns if c.endswith(("_lo", "_hi"))]]
        ],
        on="key",
        how="left",
    )
    summary.loc[
        summary["cost"] != costs[0], [c for c in summary if c.endswith(("_lo", "_hi"))]
    ] = np.nan
    summary.to_csv(out_dir / "overlay_summary.csv", index=False)
    diffs.to_csv(out_dir / "overlay_differences.csv", index=False)
    pd.DataFrame(books).to_csv(out_dir / "overlay_book.csv", index_label="date")
    (out_dir / "overlay_decision.json").write_text(
        json.dumps(decision, indent=2, default=float) + "\n", encoding="utf-8"
    )
    plot_book(books, out_dir / "overlay_book.png", PERIODS[period][1])
    phase = 8 if period == "validation" else 9
    append_trials(trial_rows(main, costs[0], phase, PERIODS[period][0]), commit)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        cols = [
            "cost",
            "key",
            "trades",
            "mean",
            "cvar",
            "share_loss_30",
            "max_drawdown",
        ]
        print(summary[cols].round(5).to_string(index=False))
        print(
            diffs[
                [
                    "comparison",
                    "mean_diff",
                    "mean_diff_lo",
                    "mean_diff_hi",
                    "cvar_diff",
                    "cvar_diff_lo",
                    "cvar_diff_hi",
                    "max_drawdown_diff",
                ]
            ]
            .round(5)
            .to_string(index=False)
        )
    print(json.dumps(decision, indent=2, default=float))


def trial_rows(
    main: pd.DataFrame,
    cost: float,
    phase: int = 8,
    period: str = "validation_2023_2024",
) -> list[dict]:
    out = []
    for key, row in main.iterrows():
        source = key.split("|")[1] if "|" in key else ""
        out.append(
            {
                "phase": phase,
                "event": "E2" if source == "dth_E2" else "E1",
                "model": f"overlay_{key.split('|')[0]}",
                "period": period,
                "setting": {"source": source, "cost": cost, "exclude_top": EXCLUDE},
                "brier_20": np.nan,
                "diff_vs_b2": np.nan,
                "diff_lo": np.nan,
                "diff_hi": np.nan,
                "metrics": {
                    k: v for k, v in row.items() if k not in ("rule", "source")
                },
            }
        )
    return out


def plot_book(
    books: dict[str, pd.Series], path: Path, period: str = "validation 2023-2024"
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from penny_hazard.km import GRID, INK, INK_2, MUTED, SURFACE

    shown = {"R0": "#2a78d6", "R1": "#1baf7a", "R3|cox_E1": "#eb6834"}
    labels = {
        "R0": "R0 equal weight",
        "R1": "R1 inverse volatility",
        "R3|cox_E1": "R3 = R1 + exclude top decile",
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for name, color in shown.items():
        ax.plot(
            books[name].index,
            books[name].to_numpy(),
            color=color,
            linewidth=2,
            label=labels[name],
        )
    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylabel("book value (start = 1, 3% cost)", color=INK_2)
    ax.set_title(
        f"Daily book, {period} (20 staggered sleeves)",
        loc="left",
        color=INK,
        fontsize=10,
    )
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    from penny_hazard import events as ev
    from penny_hazard.design import git_commit

    commit = git_commit(require_clean=True)
    run(ev.load_config(), commit)


if __name__ == "__main__":
    main()
