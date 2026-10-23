"""Landmarks and crash events (PROJECT.md section 4) -> data/derived/.

A landmark is a universe member-day t whose series has >= min_prior_bars bars before t.
Time k counts bars of the same series after t (k = 1..H); nothing crosses a series cut.

Crash events, first k in [1, H] with
    price_{t+k} - M_{t,k-1} <= threshold,   M_{t,k-1} = max(c_t, ..., c_{t+k-1}),
on log split-adjusted prices; `price` is the close (main) or the low (P1 sensitivity).
The running peak starts at t and never looks before t. For closes this is the same as
D_{t,k} = c_{t+k} - M_{t,k} <= threshold; for lows it compares the bar's low with the
highest close seen before that bar.
- E1: threshold = -kappa * sigma_t * sqrt(H)
- E2: log(0.70); E2b: log(0.50)
- E3 (liquidity death): first k whose 5-bar mean as-traded dollar volume (bars up to
  t+k, including bars before t) is below $50,000.

Censoring: a landmark without an event is censored at min(H, n_follow), where n_follow
is the number of series bars after t (series end = delisting, ticker change, cut or
data end). Informative-censoring sensitivity: a censored landmark of a dead series
(last series of a symbol Alpaca lists as inactive, ending before the data end) becomes
an event at its last bar.

Usage: uv run python -m penny_hazard.events   (landmarks + event counts per period)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[2]
PROCESSED = ROOT / "data" / "processed"
DERIVED = ROOT / "data" / "derived"
ASSETS = ROOT / "data" / "reference" / "alpaca_assets_2026-10-22.parquet"
PANEL_COLUMNS = [
    "series",
    "symbol",
    "date",
    "high",
    "low",
    "close",
    "vwap",
    "close_raw",
    "dollar_volume",
]


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "frozen.yaml").read_text(encoding="utf-8"))


def sort_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """The row order every landmark position (`pos`) refers to."""
    return panel.sort_values(["series", "date"], kind="stable", ignore_index=True)


def build_landmarks(
    panel: pd.DataFrame,
    universe: pd.DataFrame,
    horizon: int,
    min_prior_bars: int,
    inactive_symbols: set[str] | None = None,
    data_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    panel = sort_panel(panel)
    pos = np.arange(len(panel))
    by_series = panel.groupby("series", sort=False)
    last_pos = (
        by_series["date"].transform("size").to_numpy()
        + (pos - by_series.cumcount().to_numpy())
        - 1
    )
    frame = pd.DataFrame(
        {
            "series": panel["series"],
            "symbol": panel["symbol"],
            "date": panel["date"],
            "bar": by_series.cumcount().to_numpy(),
            "pos": pos,
            "last_pos": last_pos,
        }
    )
    lm = frame.merge(universe[["series", "date", "sigma"]], on=["series", "date"])
    lm = lm[lm["bar"] >= min_prior_bars].sort_values("pos", ignore_index=True)
    lm["n_follow"] = np.minimum(horizon, lm["last_pos"] - lm["pos"])
    dates = panel["date"].to_numpy()
    lm["window_end"] = dates[lm["pos"] + lm["n_follow"]]

    data_end = panel["date"].max() if data_end is None else data_end
    series_last = by_series["date"].max()
    symbol_of = by_series["symbol"].first()
    symbol_last = series_last.groupby(symbol_of).transform("max")
    dead = (
        (series_last == symbol_last)
        & symbol_of.isin(inactive_symbols or set())
        & (series_last < data_end)
    )
    lm["series_dead"] = lm["series"].map(dead).astype(bool)
    return lm.drop(columns="last_pos")


def forward_paths(
    panel: pd.DataFrame, lm: pd.DataFrame, horizon: int, dv_window: int = 5
) -> dict[str, np.ndarray]:
    """Log close / log low / mean dollar volume at t+1..t+H; NaN past the series end."""
    panel = sort_panel(panel)
    dv_mean = (
        panel.groupby("series", sort=False)["dollar_volume"]
        .transform(lambda d: d.rolling(dv_window, min_periods=dv_window).mean())
        .to_numpy()
    )
    pos = lm["pos"].to_numpy()
    steps = np.arange(1, horizon + 1)
    valid = steps[None, :] <= lm["n_follow"].to_numpy()[:, None]
    index = np.where(valid, pos[:, None] + steps[None, :], 0)

    def gather(values: np.ndarray) -> np.ndarray:
        return np.where(valid, values[index], np.nan)

    log_close = np.log(panel["close"].to_numpy())
    return {
        "c0": log_close[pos],
        "close": gather(log_close),
        "low": gather(np.log(panel["low"].to_numpy())),
        "vwap": gather(np.log(panel["vwap"].to_numpy())),
        "dv_mean": gather(dv_mean),
    }


def _first_hit(hit: np.ndarray, n_follow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    event = hit.any(axis=1)
    time = np.where(event, hit.argmax(axis=1) + 1, n_follow)
    return time.astype(int), event


def running_peak(c0: np.ndarray, fwd_close: np.ndarray) -> np.ndarray:
    """peak[:, k-1] = M_{t,k-1} = max(c_t, ..., c_{t+k-1}); missing bars never count."""
    closes = np.where(np.isnan(fwd_close), -np.inf, fwd_close)
    return np.maximum.accumulate(np.column_stack([c0, closes[:, :-1]]), axis=1)


def first_passage(
    c0: np.ndarray,
    fwd_close: np.ndarray,
    threshold: np.ndarray,
    fwd_low: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(time, event) of the first drop to `threshold` below the running peak from t."""
    observed = ~np.isnan(fwd_close)
    peak = running_peak(c0, fwd_close)
    price = fwd_close if fwd_low is None else fwd_low
    with np.errstate(invalid="ignore"):
        hit = observed & (price - peak <= threshold[:, None])
    return _first_hit(hit, observed.sum(axis=1))


def liquidity_death(
    paths: dict[str, np.ndarray], threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    observed = ~np.isnan(paths["close"])
    with np.errstate(invalid="ignore"):
        hit = observed & (paths["dv_mean"] < threshold)
    return _first_hit(hit, observed.sum(axis=1))


def crash_threshold(
    event: str, sigma: np.ndarray, horizon: int, kappa: float = 2.0
) -> np.ndarray:
    sigma = np.asarray(sigma, dtype=float)
    if event == "E1":
        return -kappa * sigma * np.sqrt(horizon)
    drops = {"E2": 0.30, "E2b": 0.50}
    if event not in drops:
        raise ValueError(f"unknown event {event}")
    return np.full(sigma.shape, np.log(1 - drops[event]))


def add_dead_series_events(
    time: np.ndarray, event: np.ndarray, lm: pd.DataFrame, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Upper-bound sensitivity: censoring at the end of a dead series becomes an event."""
    n_follow = lm["n_follow"].to_numpy()
    turned = (
        ~event
        & lm["series_dead"].to_numpy()
        & (n_follow < horizon)
        & (time == n_follow)
    )
    return time.copy(), event | turned


def assign_periods(lm: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Period of the landmark date; purged when its window ends after the period end."""
    lm = lm.copy()
    lm["period"] = None
    lm["purged"] = False
    for name, (start, end) in splits.items():
        inside = lm["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        lm.loc[inside, "period"] = name
        lm.loc[inside, "purged"] = lm.loc[inside, "window_end"] > pd.Timestamp(end)
    return lm


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    panel = pd.read_parquet(PROCESSED / "daily_panel.parquet", columns=PANEL_COLUMNS)
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    assets = pd.read_parquet(ASSETS, columns=["symbol", "status"])
    active = set(assets.loc[assets["status"] == "active", "symbol"])
    inactive = set(assets.loc[assets["status"] == "inactive", "symbol"]) - active
    return panel, universe, inactive


def landmark_table(config: dict, horizon: int | None = None) -> tuple:
    """Landmarks with periods + forward paths, built from the copied snapshot."""
    horizon = horizon or config["events"]["horizon"]
    panel, universe, inactive = load_inputs()
    lm = build_landmarks(
        panel,
        universe,
        horizon=horizon,
        min_prior_bars=config["landmarks"]["min_prior_bars"],
        inactive_symbols=inactive,
    )
    splits = {k: v for k, v in config["splits"].items() if k != "embargo_bars"}
    lm = assign_periods(lm, splits)
    paths = forward_paths(
        panel, lm, horizon=horizon, dv_window=config["events"]["e3_window"]
    )
    return lm, paths


def event_columns(
    lm: pd.DataFrame,
    paths: dict,
    config: dict,
    horizon: int,
    price: str = "close",
    kappas: tuple[float, ...] = (1.5, 2.0, 2.5),
) -> pd.DataFrame:
    """time_<id>, event_<id> for E1 (each kappa), E2, E2b and E3."""
    low = paths["low"] if price == "low" else None
    out = {}
    specs = [(f"E1_k{k}", "E1", k) for k in kappas] + [
        ("E2", "E2", 0),
        ("E2b", "E2b", 0),
    ]
    for name, event, kappa in specs:
        threshold = crash_threshold(event, lm["sigma"], horizon, kappa)
        out[f"time_{name}"], out[f"event_{name}"] = first_passage(
            paths["c0"], paths["close"], threshold, fwd_low=low
        )
    out["time_E3"], out["event_E3"] = liquidity_death(
        paths, config["events"]["e3_dollar_volume"]
    )
    return pd.DataFrame(out, index=lm.index)


def count_events(lm: pd.DataFrame, events: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Counts per period (purged landmarks and landmarks without follow-up dropped)."""
    keep = lm["period"].notna() & ~lm["purged"] & (lm["n_follow"] > 0)
    rows = []
    for period, group in lm[keep].groupby("period", sort=False):
        ev = events.loc[group.index]
        for name in [c.removeprefix("event_") for c in ev if c.startswith("event_")]:
            time, event = ev[f"time_{name}"].to_numpy(), ev[f"event_{name}"].to_numpy()
            _, dead_event = add_dead_series_events(time, event, group, horizon)
            rows.append(
                {
                    "period": period,
                    "horizon": horizon,
                    "event": name,
                    "landmarks": len(group),
                    "full_window": int((group["n_follow"] == horizon).sum()),
                    "events": int(event.sum()),
                    "rate": event.mean(),
                    "events_dead_as_event": int(dead_event.sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config()
    counts = []
    for horizon in (20, 10):
        lm, paths = landmark_table(config, horizon)
        events = event_columns(lm, paths, config, horizon)
        counts.append(count_events(lm, events, horizon))
        if horizon == config["events"]["horizon"]:
            DERIVED.mkdir(parents=True, exist_ok=True)
            pd.concat([lm, events], axis=1).to_parquet(
                DERIVED / f"landmarks_h{horizon}.parquet", index=False
            )
            total = len(lm)
            print(f"landmarks (>= min prior bars): {total}")
            print(f"  without follow-up bar: {int((lm['n_follow'] == 0).sum())}")
            print(f"  purged at a split boundary: {int(lm['purged'].sum())}")
    counts = pd.concat(counts, ignore_index=True)
    counts.to_csv(DERIVED / "event_counts.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(counts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
