"""Design experiments P1-P7 (PROBLEMATICS.md) -> design_log.csv, results/design/.

Every decision rule below is copied from PROBLEMATICS.md, where it was written before
any run. Outcome-based measurements use development landmarks only (2016-2022, window
inside the period). No model with the 22 features is fitted. Each run appends one row
to design_log.csv with the git commit; runs refuse a dirty working tree so the commit
identifies the code. Earlier decisions are read from config/frozen.yaml.

Usage: uv run python -m penny_hazard.design {p1,p2,p3,p4,p5,p6,p7}
"""

import argparse
import json
import subprocess
import sys
import time as clock
import urllib.error
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from penny_hazard import events as ev
from penny_hazard.baselines import (
    HAR,
    HAR_FEATURES,
    LIQUIDITY_FEATURES,
    add_variance_features,
    forward_variance,
    log_variance,
    rw_crash_probability,
    simulate_drawdown_table,
)
from penny_hazard.evaluate import (
    block_bootstrap,
    brier_ipcw,
    calibration_fit,
    calibration_rows,
    censoring_km,
    uno_c,
)

ROOT = Path(__file__).parents[2]
DESIGN_LOG = ROOT / "design_log.csv"
RESULTS = ROOT / "results" / "design"
LOG_COLUMNS = ["experiment", "run_at", "commit", "setting", "result", "decision"]
N_BOOT = 200
MIN_PRIMARY_EVENTS = 15_000
TEST_B_LANDMARKS = 125 * 250  # ~125 forward trading days x ~250 members


# --------------------------------------------------------------------------- decisions


def decide_p1(spike_share: float) -> str:
    """>= 20% spikes -> close; < 20% -> low; tie zone 15-25% -> close (default)."""
    if 0.15 <= spike_share <= 0.25 or spike_share >= 0.20:
        return "close"
    return "low"


def decide_p2(projected: dict[tuple[str, int], float], candidates: list[str]) -> dict:
    """H = 20 unless the primary event projects < 1,000 Test B events at H = 20 and
    >= 1,000 at H = 10. The primary (P3) is not chosen yet: the rule is applied to
    every candidate; if all candidates agree, the horizon is decided."""
    per_event = {
        e: 10 if projected[(e, 20)] < 1000 and projected[(e, 10)] >= 1000 else 20
        for e in candidates
    }
    values = set(per_event.values())
    return {
        "per_event": per_event,
        "horizon": values.pop() if len(values) == 1 else None,
    }


def decide_p3(c_index: dict[str, float], n_events: dict[str, int]) -> dict:
    """kappa = 2.0 unless E1 at 2.0 has < 15,000 development events (then 1.5).
    Primary = lower sigma-only Uno's C among E1(kappa) and E2, provided it has >= 15,000
    development events; |difference| < 0.02 -> E2."""
    kappa = 2.0 if n_events["E1_k2.0"] >= MIN_PRIMARY_EVENTS else 1.5
    e1 = f"E1_k{kappa}"
    enough = {e: n_events[e] >= MIN_PRIMARY_EVENTS for e in (e1, "E2")}
    if abs(c_index[e1] - c_index["E2"]) < 0.02:
        primary = "E2"
    else:
        primary = e1 if c_index[e1] < c_index["E2"] else "E2"
    if not enough[primary]:
        other = "E2" if primary == e1 else e1
        primary = other if enough[other] else None
    return {"kappa": kappa, "primary": None if primary is None else primary[:2]}


P4_ORDER = ["trailing", "ewma", "har", "har_liq"]  # a < b < c < d (simpler first)


def decide_p4(brier: dict[str, float], slope: dict[str, float]) -> dict:
    """Lowest mean Brier; if within 1% of a simpler option, the simpler one. Its
    calibration slope must lie in [0.8, 1.2], otherwise the next option that passes
    (next = next-lowest Brier). NaN slope (constant prediction) fails."""
    best = min(brier, key=brier.get)
    chosen = next(o for o in P4_ORDER if brier[o] <= brier[best] * 1.01)
    ranking = [chosen] + sorted((o for o in brier if o != chosen), key=brier.get)
    for option in ranking:
        if 0.8 <= slope[option] <= 1.2:
            return {"option": option, "first_choice": chosen}
    return {"option": None, "first_choice": chosen}


def decide_p5(runs: list[dict], ram_bytes: float) -> int | None:
    """Smallest m whose fit uses < 50% of RAM and takes < 30 min."""
    ok = [
        r["m"]
        for r in runs
        if r["peak_bytes"] < 0.5 * ram_bytes and r["seconds"] < 30 * 60
    ]
    return min(ok) if ok else None


def decide_p6(min_eligible: dict[int, int]) -> int | None:
    """$20M if >= 300 eligible symbols on every day; else $10M if so; else None
    (enlarge the sample to 3,000 and repeat once)."""
    for threshold in (20_000_000, 10_000_000):
        if min_eligible[threshold] >= 300:
            return threshold
    return None


def decide_p7(measured_round_trip: float | None) -> float:
    """3% stays the main cost unless the measured cost (median spread + 0.5% slippage
    per side) differs from 3% by more than a factor of 2."""
    if measured_round_trip is None:
        return 0.03
    ratio = measured_round_trip / 0.03
    return measured_round_trip if ratio > 2 or ratio < 0.5 else 0.03


# --------------------------------------------------------------------------- logging


def git_commit(require_clean: bool = True) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    if require_clean and git("status", "--porcelain"):
        raise RuntimeError("working tree is dirty: commit the code before a run")
    return git("rev-parse", "HEAD")


def append_log(
    experiment: str, setting: dict, result: dict, decision, commit: str, path=DESIGN_LOG
) -> None:
    row = {
        "experiment": experiment,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "setting": json.dumps(setting, default=str),
        "result": json.dumps(result, default=float),
        "decision": json.dumps(decision, default=str),
    }
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(
        path, mode="a", header=not path.exists(), index=False
    )


def save_table(frame: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / name, index=False)


def ci(replicates: np.ndarray) -> list[float]:
    return [
        float(np.nanpercentile(replicates, 2.5)),
        float(np.nanpercentile(replicates, 97.5)),
    ]


def development(lm: pd.DataFrame) -> np.ndarray:
    return (
        (lm["period"] == "development") & ~lm["purged"] & (lm["n_follow"] > 0)
    ).to_numpy()


def subset(paths: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in paths.items()}


# --------------------------------------------------------------------------- P1


def p1_core(lm: pd.DataFrame, paths: dict) -> tuple[dict, pd.DataFrame]:
    """E2 (30%) at the paths' horizon, close-based (a) vs low-based (b)."""
    threshold = ev.crash_threshold("E2", lm["sigma"], horizon=paths["close"].shape[1])
    t_a, e_a = ev.first_passage(paths["c0"], paths["close"], threshold)
    t_b, e_b = ev.first_passage(
        paths["c0"], paths["close"], threshold, fwd_low=paths["low"]
    )
    low_only = np.flatnonzero(e_b & ~e_a)
    k = t_b[low_only] - 1
    peak = ev.running_peak(paths["c0"], paths["close"])[low_only, k]
    level = peak + threshold[low_only]
    low = paths["low"][low_only, k]
    close = paths["close"][low_only, k]
    vwap = paths["vwap"][low_only, k]
    spike = (low <= level) & (close > level) & (low < np.log(0.8) + vwap)
    both = e_a & e_b
    detail = lm.iloc[low_only][["series", "date"]].assign(
        k=k + 1, spike=spike, low_vs_vwap=np.exp(low - vwap)
    )
    bars = detail.assign(bar_pos=lm["pos"].to_numpy()[low_only] + k + 1)
    unique_bars = bars.drop_duplicates("bar_pos")
    result = {
        "landmarks": len(lm),
        "events_close": int(e_a.sum()),
        "events_low": int(e_b.sum()),
        "low_only": len(low_only),
        "low_only_spikes": int(spike.sum()),
        "spike_share": float(spike.mean()) if len(spike) else 0.0,
        "low_only_unique_bars": len(unique_bars),
        "spike_share_unique_bars": float(unique_bars["spike"].mean())
        if len(unique_bars)
        else 0.0,
        "both": int(both.sum()),
        "median_shift_bars": float(np.median(t_a[both] - t_b[both]))
        if both.any()
        else 0.0,
        "mean_shift_bars": float(np.mean(t_a[both] - t_b[both])) if both.any() else 0.0,
    }
    return result, detail


def run_p1(config: dict, commit: str) -> None:
    horizon = 20
    lm, paths = ev.landmark_table(config, horizon)
    dev = development(lm)
    result, detail = p1_core(lm[dev].reset_index(drop=True), subset(paths, dev))
    decision = {"price": decide_p1(result["spike_share"])}
    save_table(detail, "P1_low_only_events.csv")
    append_log(
        "P1",
        {
            "event": "E2",
            "horizon": horizon,
            "period": "development",
            "spike": "low<0.8*vwap",
        },
        result,
        decision,
        commit,
    )
    print(json.dumps(result, indent=1), "\ndecision:", decision)


# --------------------------------------------------------------------------- P2


def design_effect(event: np.ndarray, months: np.ndarray, n_boot: int = N_BOOT) -> float:
    """Block-bootstrap variance of the event rate / binomial variance."""
    event = event.astype(float)
    reps = block_bootstrap(
        lambda w: np.sum(w * event) / np.sum(w), months, n_boot=n_boot, seed=2
    )
    p, n = event.mean(), len(event)
    return float(np.var(reps, ddof=1) / (p * (1 - p) / n))


def p2_core(tables: dict[int, tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    """tables[h] = (landmarks, event columns); counts, projection, design effect."""
    rows = []
    for horizon, (lm, events) in tables.items():
        for name in ["E1_k2.0", "E2"]:
            for period in ["development", "validation"]:
                keep = (
                    (lm["period"] == period) & ~lm["purged"] & (lm["n_follow"] > 0)
                ).to_numpy()
                if not keep.any():
                    continue
                event = events[f"event_{name}"].to_numpy()[keep]
                row = {
                    "horizon": horizon,
                    "event": name,
                    "period": period,
                    "landmarks": int(keep.sum()),
                    "events": int(event.sum()),
                    "rate": float(event.mean()),
                }
                if period == "development":
                    months = (
                        lm.loc[keep, "date"].dt.to_period("M").astype(str).to_numpy()
                    )
                    row["design_effect"] = design_effect(event, months)
                    row["effective_n"] = row["landmarks"] / row["design_effect"]
                    row["projected_test_b_events"] = TEST_B_LANDMARKS * row["rate"]
                    row["projected_test_b_effective_events"] = (
                        row["projected_test_b_events"] / row["design_effect"]
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def run_p2(config: dict, commit: str) -> None:
    price = config["events"]["price"]
    tables = {}
    for horizon in (20, 10):
        lm, paths = ev.landmark_table(config, horizon)
        tables[horizon] = (
            lm,
            ev.event_columns(lm, paths, config, horizon, price=price, kappas=(2.0,)),
        )
    table = p2_core(tables)
    dev = table[table["period"] == "development"]
    projected = {
        (r.event[:2], r.horizon): r.projected_test_b_events for r in dev.itertuples()
    }
    decision = decide_p2(projected, ["E1", "E2"])
    save_table(table, "P2_counts.csv")
    append_log(
        "P2",
        {
            "price": price,
            "events": ["E1_k2.0", "E2"],
            "test_b_landmarks": TEST_B_LANDMARKS,
        },
        {"table": table.round(6).to_dict("records")},
        decision,
        commit,
    )
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))
    print("decision:", decision)


# --------------------------------------------------------------------------- P3


def p3_core(
    lm: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int,
    table,
    n_boot: int = N_BOOT,
    names: tuple[str, ...] = ("E1_k1.5", "E1_k2.0", "E1_k2.5", "E2"),
) -> pd.DataFrame:
    """sigma-only and random-walk Uno's C at tau = H on development landmarks."""
    months = lm["date"].dt.to_period("M").astype(str).to_numpy()
    sigma = lm["sigma"].to_numpy()
    rows = []
    for name in names:
        time = events[f"time_{name}"].to_numpy()
        event = events[f"event_{name}"].to_numpy()
        kappa = float(name.split("_k")[1]) if name.startswith("E1") else 2.0
        threshold = ev.crash_threshold(name.split("_")[0], sigma, horizon, kappa)
        rw = rw_crash_probability(table, threshold, sigma, horizon)

        def c_sigma(w, time=time, event=event):
            return uno_c(time, event, sigma, tau=horizon, horizon=horizon, weights=w)

        reps = block_bootstrap(c_sigma, months, n_boot=n_boot, seed=3)
        rows.append(
            {
                "event": name,
                "landmarks": len(lm),
                "events": int(event.sum()),
                "rate": float(event.mean()),
                "rw_mean_probability": float(rw.mean()),
                "c_sigma": c_sigma(None),
                "c_sigma_lo": ci(reps)[0],
                "c_sigma_hi": ci(reps)[1],
                "c_rw": uno_c(time, event, rw, tau=horizon, horizon=horizon),
            }
        )
    return pd.DataFrame(rows)


def run_p3(config: dict, commit: str) -> None:
    horizon, price = config["events"]["horizon"], config["events"]["price"]
    lm, paths = ev.landmark_table(config, horizon)
    events = ev.event_columns(lm, paths, config, horizon, price=price)
    dev = development(lm)
    table = simulate_drawdown_table(horizon)
    result = p3_core(
        lm[dev].reset_index(drop=True),
        events[dev].reset_index(drop=True),
        horizon,
        table,
    )
    c_index = dict(zip(result["event"], result["c_sigma"], strict=True))
    n_events = dict(zip(result["event"], result["events"], strict=True))
    decision = decide_p3(c_index, n_events)
    save_table(result, "P3_sigma_concordance.csv")
    append_log(
        "P3",
        {
            "price": price,
            "horizon": horizon,
            "period": "development",
            "n_boot": N_BOOT,
            "bootstrap": "calendar-month blocks",
        },
        {"table": result.round(6).to_dict("records")},
        decision,
        commit,
    )
    with pd.option_context("display.width", 200):
        print(result.round(4).to_string(index=False))
    print("decision:", decision)


# --------------------------------------------------------------------------- P4


def volatility_inputs(
    lm: pd.DataFrame, panel: pd.DataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """HAR / EWMA / liquidity inputs per landmark (data <= t)."""
    variance = add_variance_features(panel)
    extra = universe[["series", "date", "close_raw", "median_dollar_volume"]]
    frame = lm[["series", "date"]].merge(variance, on=["series", "date"], how="left")
    frame = frame.merge(extra, on=["series", "date"], how="left")
    out = pd.DataFrame(index=lm.index)
    out["log_rv1"] = log_variance(frame["rv1"])
    out["log_rv5"] = log_variance(frame["rv5"])
    out["log_rv22"] = log_variance(frame["rv22"])
    out["ewma_sigma"] = np.sqrt(frame["ewma_var"].to_numpy())
    out["log_price"] = np.log(frame["close_raw"].to_numpy())
    out["log_dollar_volume"] = np.log(frame["median_dollar_volume"].to_numpy())
    return out


def p4_core(
    lm: pd.DataFrame,
    paths: dict,
    inputs: pd.DataFrame,
    time: np.ndarray,
    event: np.ndarray,
    threshold: np.ndarray,
    horizon: int,
    table,
    years: range = range(2018, 2023),
) -> tuple[pd.DataFrame, dict]:
    """Walk-forward by year: fit on landmarks whose window ends before 1 Jan y, evaluate
    on landmarks of year y whose window ends inside y."""
    fwd_var = forward_variance(paths["c0"], paths["close"])
    sigma = lm["sigma"].to_numpy()
    rows, pooled = [], {o: [] for o in P4_ORDER}
    for year in years:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
        train = (lm["window_end"] < start).to_numpy()
        test = (lm["date"].between(start, end) & (lm["window_end"] <= end)).to_numpy()
        g = censoring_km(time[train], event[train], horizon=horizon)
        full = train & ~np.isnan(fwd_var) & inputs.notna().all(axis=1).to_numpy()
        forecasts = {
            "trailing": sigma[test],
            "ewma": inputs["ewma_sigma"].to_numpy()[test],
        }
        for option, features in [
            ("har", HAR_FEATURES),
            ("har_liq", HAR_FEATURES + LIQUIDITY_FEATURES),
        ]:
            model = HAR(features).fit(inputs[full], fwd_var[full])
            forecasts[option] = model.predict_sigma(inputs[test])
        for option in P4_ORDER:
            p = rw_crash_probability(table, threshold[test], forecasts[option], horizon)
            brier = brier_ipcw(
                time[test], event[test], 1 - p, t=horizon, horizon=horizon, g=g
            )
            pooled[option].append(
                calibration_rows(
                    time[test], event[test], p, t=horizon, horizon=horizon, g=g
                )
            )
            rows.append(
                {
                    "year": year,
                    "option": option,
                    "train": int(train.sum()),
                    "test": int(test.sum()),
                    "brier": brier,
                    "mean_p": float(p.mean()),
                    "event_rate": float(event[test].mean()),
                }
            )
    per_year = pd.DataFrame(rows)
    summary = {}
    for option in P4_ORDER:
        rows_ = {
            k: np.concatenate([r[k] for r in pooled[option]]) for k in ("y", "p", "w")
        }
        calibration = calibration_fit(rows_)
        summary[option] = {
            "brier": float(per_year.loc[per_year["option"] == option, "brier"].mean()),
            "slope": calibration["slope"],
            "intercept": calibration["intercept"],
            "observed": calibration["observed"],
            "predicted": calibration["predicted"],
        }
    return per_year, summary


def run_p4(config: dict, commit: str) -> None:
    cfg = config["events"]
    horizon, price, primary, kappa = (
        cfg["horizon"],
        cfg["price"],
        cfg["primary"],
        cfg["kappa"],
    )
    lm, paths = ev.landmark_table(config, horizon)
    dev = development(lm)
    lm, paths = lm[dev].reset_index(drop=True), subset(paths, dev)
    panel, universe, _ = ev.load_inputs()
    inputs = volatility_inputs(lm, panel, universe)
    threshold = ev.crash_threshold(primary, lm["sigma"], horizon, kappa)
    low = paths["low"] if price == "low" else None
    time, event = ev.first_passage(paths["c0"], paths["close"], threshold, fwd_low=low)
    table = simulate_drawdown_table(horizon)
    per_year, summary = p4_core(
        lm, paths, inputs, time, event, threshold, horizon, table
    )
    decision = decide_p4(
        {o: s["brier"] for o, s in summary.items()},
        {o: s["slope"] for o, s in summary.items()},
    )
    save_table(per_year, "P4_walk_forward.csv")
    append_log(
        "P4",
        {
            "event": primary,
            "kappa": kappa,
            "price": price,
            "horizon": horizon,
            "years": "2018-2022",
            "steps": "gaussian",
            "mc_paths": 1_000_000,
        },
        summary,
        decision,
        commit,
    )
    print(per_year.round(5).to_string(index=False))
    print(json.dumps(summary, indent=1), "\ndecision:", decision)


# --------------------------------------------------------------------------- P5

P5_FEATURES = 22
P5_SPLINE_COLUMNS = 6 + 5 * 4  # k spline + splines of 5 main features (4 columns each)


def person_period_size(
    lm: pd.DataFrame, m: int, horizon: int
) -> tuple[pd.DataFrame, int]:
    """Every m-th landmark per series; each contributes min(H, n_follow) rows.

    Rows until the end of follow-up, ignoring events: an upper bound on the size that
    needs no outcome."""
    keep = lm.groupby("series").cumcount() % m == 0
    chosen = lm[keep]
    return chosen, int(np.minimum(chosen["n_follow"], horizon).sum())


def p5_worker(m: int, n_rows: int, solver: str = "glm") -> dict:
    """Fit a logistic model on random features and random labels; report cost.

    solver: "glm" = statsmodels GLM (IRLS), "lbfgs" = scikit-learn, no penalty.

    Only the model is built here (row count from the parent), so the process peak
    memory is the fit's own. A MemoryError is a result: that m does not fit."""
    import psutil
    import statsmodels.api as sm

    rng = np.random.default_rng(m)
    n_cols = P5_FEATURES + P5_SPLINE_COLUMNS
    row = {
        "m": m,
        "solver": solver,
        "rows": n_rows,
        "columns": n_cols + 1,
        "status": "ok",
    }
    start = clock.perf_counter()
    try:
        x = sm.add_constant(rng.standard_normal((n_rows, n_cols)), prepend=True)
        y = (rng.uniform(size=n_rows) < 0.005).astype(float)
        if solver == "glm":
            fit = sm.GLM(y, x, family=sm.families.Binomial()).fit()
            row["iterations"] = int(fit.fit_history["iteration"])
        else:
            from sklearn.linear_model import LogisticRegression

            fit = LogisticRegression(C=np.inf, max_iter=200).fit(x[:, 1:], y)
            row["iterations"] = int(fit.n_iter_[0])
    except MemoryError:
        row["status"] = "memory_error"
    row["seconds"] = clock.perf_counter() - start
    info = psutil.Process().memory_info()
    row["peak_bytes"] = int(getattr(info, "peak_wset", None) or info.rss)
    return row


def run_p5(config: dict, commit: str) -> None:
    import psutil

    horizon = config["events"]["horizon"]
    lm, _ = ev.landmark_table(config, horizon)
    lm = lm[development(lm)]
    ram = psutil.virtual_memory().total
    runs = []
    for solver, m in [(s, m) for s in ("lbfgs", "glm") for m in (1, 2, 5)]:
        _, n_rows = person_period_size(lm, m, horizon)
        out = subprocess.run(
            [
                sys.executable,
                "-m",
                "penny_hazard.design",
                "p5-worker",
                "--m",
                str(m),
                "--rows",
                str(n_rows),
                "--solver",
                solver,
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        if out.returncode == 0:
            runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
        else:  # crashed outside Python's MemoryError (e.g. killed): does not fit
            error = (out.stderr.strip().splitlines() or ["?"])[-1]
            runs.append(
                {
                    "m": m,
                    "solver": solver,
                    "rows": n_rows,
                    "status": f"failed: {error[:200]}",
                    "seconds": np.nan,
                    "peak_bytes": np.inf,
                }
            )
        print(runs[-1], flush=True)
    passed = [r for r in runs if r["status"] == "ok"]
    decision = {"m": decide_p5(passed, ram)}
    fitting = [
        r
        for r in passed
        if r["m"] == decision["m"]
        and r["peak_bytes"] < 0.5 * ram
        and r["seconds"] < 30 * 60
    ]
    decision["solvers_passing"] = [r["solver"] for r in fitting]
    save_table(pd.DataFrame(runs), "P5_compute.csv")
    append_log(
        "P5",
        {
            "model": "logistic: sklearn lbfgs (no penalty) and statsmodels GLM (IRLS)",
            "columns": 1 + P5_FEATURES + P5_SPLINE_COLUMNS,
            "features": "random normal",
            "labels": "random, p=0.005",
            "ram_bytes": ram,
            "rows": "min(H, n_follow) per landmark (no outcome used)",
        },
        {"runs": runs},
        decision,
        commit,
    )
    print("decision:", decision)


# --------------------------------------------------------------------------- P6

P6_DIR = ROOT / "data" / "derived" / "midcap_sample"
P6_SAMPLE = 1_500
P6_MIN_CLOSE = 10.0
P6_THRESHOLDS = (10_000_000, 20_000_000)


def p6_core(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Eligible symbols per trading day for each dollar-volume threshold."""
    from penny_hazard.quality import add_series

    panel = add_series(panel)
    median_dv = panel.groupby("series")["dollar_volume"].transform(
        lambda d: d.rolling(20, min_periods=20).median()
    )
    out = pd.DataFrame(index=calendar)
    for threshold in P6_THRESHOLDS:
        eligible = (panel["close_raw"] >= P6_MIN_CLOSE) & (median_dv >= threshold)
        counts = panel[eligible].groupby("date")["symbol"].nunique()
        out[threshold] = counts.reindex(calendar, fill_value=0)
    return out


def run_p6(config: dict, commit: str, sample: int = P6_SAMPLE) -> None:
    from dotenv import load_dotenv

    from penny_hazard.download import CANDIDATE_KINDS, VALID_TICKER, download_symbols
    from penny_hazard.quality import drop_filler_bars, load_daily

    load_dotenv(ROOT / ".env")
    pipeline = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    assets = pd.read_parquet(ev.ASSETS)
    in_panel = set(
        pd.read_parquet(ev.PROCESSED / "daily_panel.parquet", columns=["symbol"])[
            "symbol"
        ]
    )
    candidates = (
        assets[assets["kind"].isin(CANDIDATE_KINDS) & ~assets["symbol"].isin(in_panel)]
        .sort_values(["symbol", "status"])
        .drop_duplicates("symbol")
    )
    candidates = candidates[
        candidates["symbol"].map(lambda s: bool(VALID_TICKER.match(s)))
    ]
    chosen = candidates.sample(n=sample, random_state=0)
    kinds = dict(zip(chosen["symbol"], chosen["kind"], strict=True))
    out = P6_DIR / f"n{sample}"
    logs = {}
    for adjustment, sub in (("split", "day"), ("raw", "day_raw")):
        logs[adjustment] = download_symbols(
            kinds, "day", adjustment, pipeline["data"]["start"], out / sub
        )
    ok = set(logs["split"].query("status == 'ok'").symbol) & set(
        logs["raw"].query("status == 'ok'").symbol
    )
    panel, _ = load_daily(
        sorted(ok), raw_dir=out / "day", unadjusted_dir=out / "day_raw"
    )
    panel = drop_filler_bars(panel)
    calendar = pd.DatetimeIndex(
        pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"]
    )
    calendar = calendar[19:]  # the first 19 days cannot have a 20-day median
    counts = p6_core(panel, calendar)
    yearly = counts.groupby(counts.index.year).agg(["min", "median", "max"])
    min_eligible = {t: int(counts[t].min()) for t in P6_THRESHOLDS}
    decision = {"min_dollar_volume": decide_p6(min_eligible)}
    yearly.columns = [f"{t}_{s}" for t, s in yearly.columns]
    save_table(yearly.reset_index(names="year"), f"P6_eligible_per_year_n{sample}.csv")
    append_log(
        "P6",
        {
            "sample": sample,
            "seed": 0,
            "symbols_with_bars": len(ok),
            "min_close": P6_MIN_CLOSE,
            "days": f"{calendar[0]:%Y-%m-%d}..{calendar[-1]:%Y-%m-%d}",
        },
        {
            "min_eligible": min_eligible,
            "yearly": yearly.reset_index(names="year").to_dict("records"),
        },
        decision,
        commit,
    )
    print(yearly.to_string())
    print("min eligible:", min_eligible, "decision:", decision)


# --------------------------------------------------------------------------- P7

QUOTES_URL = "https://data.alpaca.markets/v2/stocks/quotes?"
P7_SAMPLE = 300
P7_MAX_PAGES = 10


def relative_spreads(quotes: pd.DataFrame) -> np.ndarray:
    bid, ask = quotes["bp"].to_numpy(float), quotes["ap"].to_numpy(float)
    valid = (bid > 0) & (ask > bid)
    mid = (ask[valid] + bid[valid]) / 2
    return (ask[valid] - bid[valid]) / mid


def stratified_member_days(
    universe: pd.DataFrame, n: int, seed: int = 0
) -> pd.DataFrame:
    """n member-days spread evenly over (year, price bucket) strata, 2016-2024."""
    u = universe[universe["date"] <= "2024-12-31"].copy()
    u["year"] = u["date"].dt.year
    u["bucket"] = pd.cut(u["close_raw"], [0, 1, 2, np.inf], labels=["<1", "1-2", ">=2"])
    groups = list(u.groupby(["year", "bucket"], observed=True))
    per, extra = divmod(n, len(groups))
    picks = [
        g.sample(n=per + (i < extra), random_state=seed)
        for i, (_, g) in enumerate(groups)
    ]
    return pd.concat(picks, ignore_index=True)


def fetch_open_quotes(
    symbol: str, day: pd.Timestamp, limiter
) -> tuple[pd.DataFrame, bool]:
    from penny_hazard.download import get_json

    open_ = day.tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
    params = {
        "symbols": symbol,
        "start": open_.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": (open_ + pd.Timedelta(minutes=30))
        .tz_convert("UTC")
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": "sip",
        "limit": 10000,
    }
    frames = []
    for _ in range(P7_MAX_PAGES):
        page = get_json(QUOTES_URL + urllib.parse.urlencode(params), limiter)
        rows = (page.get("quotes") or {}).get(symbol) or []
        frames.append(pd.DataFrame(rows))
        if not page.get("next_page_token"):
            return pd.concat(frames, ignore_index=True), False
        params["page_token"] = page["next_page_token"]
    return pd.concat(frames, ignore_index=True), True


def run_p7(config: dict, commit: str) -> None:
    from dotenv import load_dotenv

    from penny_hazard.download import CALLS_PER_MINUTE, RateLimiter

    load_dotenv(ROOT / ".env")
    limiter = RateLimiter(CALLS_PER_MINUTE)
    universe = pd.read_parquet(ev.PROCESSED / "universe.parquet")
    try:
        fetch_open_quotes("AAPL", pd.Timestamp("2020-03-02"), limiter)
    except urllib.error.HTTPError as e:
        result = {"historical_sip_quotes": False, "http_status": e.code}
        decision = {"main_cost": decide_p7(None), "measured": None}
        append_log("P7", {"probe": "AAPL 2020-03-02"}, result, decision, commit)
        print(result, decision)
        return
    sample = stratified_member_days(universe, P7_SAMPLE)
    rows = []
    for r in sample.itertuples():
        quotes, capped = fetch_open_quotes(r.symbol, r.date, limiter)
        spreads = relative_spreads(quotes) if len(quotes) else np.array([])
        rows.append(
            {
                "symbol": r.symbol,
                "date": r.date,
                "year": r.year,
                "bucket": r.bucket,
                "quotes": len(quotes),
                "capped": capped,
                "median_spread": float(np.median(spreads)) if len(spreads) else np.nan,
            }
        )
    detail = pd.DataFrame(rows)
    median_spread = float(detail["median_spread"].median())
    measured = median_spread + 2 * 0.005
    by_bucket = detail.groupby("bucket", observed=True)["median_spread"].median()
    result = {
        "historical_sip_quotes": True,
        "member_days": len(detail),
        "with_quotes": int(detail["median_spread"].notna().sum()),
        "capped": int(detail["capped"].sum()),
        "median_relative_spread": median_spread,
        "measured_round_trip": measured,
        "median_spread_by_bucket": by_bucket.to_dict(),
    }
    decision = {"main_cost": decide_p7(measured)}
    save_table(detail, "P7_spreads.csv")
    append_log(
        "P7",
        {
            "sample": P7_SAMPLE,
            "strata": "year x price bucket, 2016-2024",
            "window": "09:30-10:00 ET on the member-day",
            "slippage_per_side": 0.005,
        },
        result,
        decision,
        commit,
    )
    print(json.dumps(result, indent=1, default=str), "\ndecision:", decision)


# --------------------------------------------------------------------------- CLI

RUNNERS = {
    "p1": run_p1,
    "p2": run_p2,
    "p3": run_p3,
    "p4": run_p4,
    "p5": run_p5,
    "p6": run_p6,
    "p7": run_p7,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=[*RUNNERS, "p5-worker"])
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--solver", choices=["glm", "lbfgs"], default="glm")
    parser.add_argument("--sample", type=int, default=P6_SAMPLE)
    args = parser.parse_args()
    if args.experiment == "p5-worker":
        print(json.dumps(p5_worker(args.m, args.rows, args.solver)))
        return
    commit = git_commit(require_clean=True)
    config = ev.load_config()
    if args.experiment == "p6":
        run_p6(config, commit, sample=args.sample)
    else:
        RUNNERS[args.experiment](config, commit)


if __name__ == "__main__":
    main()
