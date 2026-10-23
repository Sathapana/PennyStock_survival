"""Mid-cap reference set (PROJECT.md section 2.3, P6) -> data/derived/midcap/.

Descriptive comparison only (Kaplan-Meier level 0). A series is a mid-cap member on
day t when, from data <= t: as-traded close >= $10, 20-bar median as-traded dollar
volume >= $20M (P6), and sigma (60 returns before t) is defined. No top-N cap.

Members come from two sources, so that mid-caps that later collapsed are kept:
- the copied penny panel (every symbol that traded below $5 at some point keeps its
  full history there, including its mid-cap days);
- new SIP downloads (split + raw) of every other exchange-listed candidate (common /
  ADR / unknown, valid ticker) of the 2026-10-22 Alpaca asset list, cleaned with the
  ported quality pipeline. Bars identical to a panel bar (ticker changes) are dropped.

Usage: uv run python -m penny_hazard.midcap download   (resumes; seeded from P6)
       uv run python -m penny_hazard.midcap build      (panel + universe + landmarks)
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

from penny_hazard import events as ev

ROOT = Path(__file__).parents[2]
OUT = ROOT / "data" / "derived" / "midcap"
P6_DIR = ROOT / "data" / "derived" / "midcap_sample" / "n1500"
DUPLICATE_KEY = ["date", "close_raw", "volume", "trade_count"]


def load_frozen() -> dict:
    return yaml.safe_load((ROOT / "config" / "frozen.yaml").read_text(encoding="utf-8"))


def candidates() -> dict[str, str]:
    """symbol -> kind for every candidate not in the copied penny panel."""
    from penny_hazard.download import CANDIDATE_KINDS, VALID_TICKER

    assets = pd.read_parquet(ev.ASSETS)
    in_panel = set(
        pd.read_parquet(ev.PROCESSED / "daily_panel.parquet", columns=["symbol"])[
            "symbol"
        ]
    )
    chosen = (
        assets[assets["kind"].isin(CANDIDATE_KINDS) & ~assets["symbol"].isin(in_panel)]
        .sort_values(["symbol", "status"])  # "active" sorts before "inactive"
        .drop_duplicates("symbol")
    )
    chosen = chosen[chosen["symbol"].map(lambda s: bool(VALID_TICKER.match(s)))]
    return dict(zip(chosen["symbol"], chosen["kind"], strict=True))


def seed_from_p6() -> None:
    """Copy the P6 sample (same candidates, same endpoint) so it is not fetched again."""
    for sub in ("day", "day_raw"):
        target = OUT / "raw" / sub
        if target.exists() or not (P6_DIR / sub).exists():
            continue
        shutil.copytree(P6_DIR / sub, target)


def download() -> None:
    from dotenv import load_dotenv

    from penny_hazard.download import download_symbols

    load_dotenv(ROOT / ".env")
    start = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )["data"]["start"]
    seed_from_p6()
    kinds = candidates()
    for adjustment, sub in (("split", "day"), ("raw", "day_raw")):
        download_symbols(kinds, "day", adjustment, start, OUT / "raw" / sub)


PANEL_COLUMNS = [
    "series",
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "close_raw",
    "volume",
    "dollar_volume",
    "trade_count",
]


def drop_panel_duplicates(bars: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Remove downloaded bars identical to a panel bar (same security, other ticker)."""
    seen = panel[DUPLICATE_KEY].drop_duplicates().assign(_in_panel=True)
    merged = bars.merge(seen, on=DUPLICATE_KEY, how="left")
    return bars[merged["_in_panel"].isna().to_numpy()]


def select_midcap(panel: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Member-days: close_raw >= min_close, median dollar volume >= threshold, sigma."""
    from penny_hazard.universe import add_universe_features

    features = add_universe_features(
        panel, rules["volatility_window"], rules["dollar_volume_window"]
    )
    eligible = (
        (features["close_raw"] >= rules["min_close"])
        & (features["median_dollar_volume"] >= rules["min_median_dollar_volume"])
        & features["sigma"].notna()
    )
    return features.loc[
        eligible,
        ["date", "series", "symbol", "close_raw", "median_dollar_volume", "sigma"],
    ].sort_values(["date", "series"], ignore_index=True)


def load_downloads(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    from penny_hazard.download import read_log
    from penny_hazard.quality import clean_panel, load_daily

    ok = set(
        read_log(OUT / "raw" / "day" / "_download_log.csv")
        .query("status == 'ok'")
        .symbol
    )
    ok &= set(
        read_log(OUT / "raw" / "day_raw" / "_download_log.csv")
        .query("status == 'ok'")
        .symbol
    )
    bars, counts = load_daily(
        sorted(ok), raw_dir=OUT / "raw" / "day", unadjusted_dir=OUT / "raw" / "day_raw"
    )
    bars = bars[bars["date"] <= calendar[-1]]  # same data end as the snapshot
    before = len(bars)
    bars = drop_panel_duplicates(bars, panel)
    cleaned, _, duplicates = clean_panel(bars, calendar=calendar)
    print(
        f"downloaded symbols with bars: {len(ok)}  bars: {before}"
        f"  identical to panel bars: {before - len(bars)}"
        f"  duplicate listings: {duplicates}  filler: {counts['filler']}"
    )
    return cleaned


def build() -> None:
    config = load_frozen()
    pipeline = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    rules = {
        "volatility_window": pipeline["universe"]["volatility_window"],
        "dollar_volume_window": pipeline["universe"]["dollar_volume_window"],
        **config["midcap_reference"],
    }
    horizon = config["events"]["horizon"]
    penny_panel = pd.read_parquet(
        ev.PROCESSED / "daily_panel.parquet", columns=PANEL_COLUMNS
    )
    calendar = pd.DatetimeIndex(
        pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"]
    )
    downloads = load_downloads(penny_panel, calendar)
    combined = pd.concat(
        [
            penny_panel.assign(source="penny_panel"),
            downloads[PANEL_COLUMNS].assign(source="download"),
        ],
        ignore_index=True,
    )
    universe = select_midcap(combined, rules)
    source = combined.drop_duplicates("series").set_index("series")["source"]
    universe["source"] = universe["series"].map(source)

    _, _, inactive = ev.load_inputs()
    splits = {k: v for k, v in config["splits"].items() if k != "embargo_bars"}
    lm = ev.build_landmarks(
        combined,
        universe,
        horizon=horizon,
        min_prior_bars=config["landmarks"]["min_prior_bars"],
        inactive_symbols=inactive,
        data_end=calendar[-1],
    )
    lm = ev.assign_periods(lm, splits)
    paths = ev.forward_paths(combined, lm, horizon=horizon)
    events = ev.event_columns(
        lm, paths, config, horizon, price=config["events"]["price"], kappas=(2.0,)
    )
    lm = pd.concat([lm, events], axis=1)
    lm["source"] = lm["series"].map(source)

    # penny landmarks with the same event columns, for the comparison
    plm, ppaths = ev.landmark_table(config, horizon)
    pev = ev.event_columns(
        plm, ppaths, config, horizon, price=config["events"]["price"], kappas=(2.0,)
    )
    OUT.mkdir(parents=True, exist_ok=True)
    downloads.to_parquet(OUT / "download_panel.parquet", index=False)
    universe.to_parquet(OUT / "universe.parquet", index=False)
    lm.to_parquet(OUT / "landmarks_h20.parquet", index=False)
    pd.concat([plm, pev], axis=1).to_parquet(
        OUT / "penny_landmarks_h20.parquet", index=False
    )

    size = universe.groupby("date").size()
    print(
        f"mid-cap member-days: {len(universe)}  series: {universe['series'].nunique()}"
        f"  per day min/median/max: {size.min()}/{int(size.median())}/{size.max()}"
    )
    print("member-days by source:", universe["source"].value_counts().to_dict())
    print(
        f"mid-cap landmarks (>= {config['landmarks']['min_prior_bars']} prior bars): {len(lm)}"
    )
    print(lm.groupby("period", dropna=False).size().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "build"])
    args = parser.parse_args()
    if args.step == "download":
        download()
    else:
        build()


if __name__ == "__main__":
    main()
