"""Point-in-time daily universe (PROJECT.md §3) → data/derived/universe.parquet.

Ported from the sibling `penny_entry.universe` (commit 1c7094c). Changes: rules from
`config/pipeline.yaml`; the rebuild is written to data/derived/ and compared with the
copied data/processed/universe.parquet (Phase 1 exit check), which is never overwritten.

At the close of day t, using only data <= t, a series is eligible when:
- as-traded close (`close_raw`) is within [min_close, max_close];
- median dollar volume over the last 20 bars (including t) >= min_median_dollar_volume;
- σ (std of daily log returns of the split-adjusted close over the previous 60 bars,
  excluding t — the PROJECT.md §5 definition) is defined.
The top_n_by_volatility eligible series by σ form the universe on t.

Exchange membership is not point-in-time: candidates are today's / last-known
NYSE, Nasdaq and NYSE American listings, and OTC trades are not on the SIP tape.

Usage: uv run python -m penny_hazard.universe [--panel PATH] [--out PATH]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[2]
PROCESSED = ROOT / "data" / "processed"
DERIVED = ROOT / "data" / "derived"
KEY = ["date", "series"]


def add_universe_features(
    panel: pd.DataFrame, sigma_window: int, dollar_volume_window: int
) -> pd.DataFrame:
    panel = panel.sort_values(["series", "date"]).copy()
    by_series = panel.groupby("series")
    log_return = np.log(panel["close"]).groupby(panel["series"]).diff()
    panel["sigma"] = log_return.groupby(panel["series"]).transform(
        lambda r: r.shift(1).rolling(sigma_window, min_periods=sigma_window).std()
    )
    panel["median_dollar_volume"] = by_series["dollar_volume"].transform(
        lambda d: d.rolling(
            dollar_volume_window, min_periods=dollar_volume_window
        ).median()
    )
    return panel


def select_universe(panel: pd.DataFrame, rules: dict) -> pd.DataFrame:
    eligible = panel[
        panel["close_raw"].between(rules["min_close"], rules["max_close"])
        & (panel["median_dollar_volume"] >= rules["min_median_dollar_volume"])
        & panel["sigma"].notna()
    ].copy()
    eligible["vol_rank"] = (
        eligible.groupby("date")["sigma"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    universe = eligible[eligible["vol_rank"] <= rules["top_n_by_volatility"]]
    return universe[
        [
            "date",
            "series",
            "symbol",
            "close_raw",
            "median_dollar_volume",
            "sigma",
            "vol_rank",
        ]
    ].sort_values(["date", "vol_rank"], ignore_index=True)


def compare_universes(rebuilt: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Membership, ranks and values of two universes, matched on (date, series)."""
    merged = rebuilt.merge(
        reference, on=KEY, how="outer", suffixes=("", "_ref"), indicator=True
    )
    both = merged[merged["_merge"] == "both"]
    result = {
        "rows": len(rebuilt),
        "rows_ref": len(reference),
        "only_rebuilt": int((merged["_merge"] == "left_only").sum()),
        "only_ref": int((merged["_merge"] == "right_only").sum()),
        "columns_equal": list(rebuilt.columns) == list(reference.columns),
    }
    for column in rebuilt.columns.difference(KEY):
        if pd.api.types.is_float_dtype(rebuilt[column]):
            diff = (both[column] - both[f"{column}_ref"]).abs()
            result[f"max_abs_diff_{column}"] = float(diff.max()) if len(diff) else 0.0
        else:
            result[f"mismatch_{column}"] = int(
                (both[column] != both[f"{column}_ref"]).sum()
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=PROCESSED / "daily_panel.parquet")
    parser.add_argument("--out", type=Path, default=DERIVED / "universe.parquet")
    parser.add_argument(
        "--reference", type=Path, default=PROCESSED / "universe.parquet"
    )
    args = parser.parse_args()
    if args.out.resolve() == args.reference.resolve():
        raise ValueError("refusing to overwrite the reference universe")

    config = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    rules = config["universe"]
    panel = pd.read_parquet(args.panel)
    panel = add_universe_features(
        panel, rules["volatility_window"], rules["dollar_volume_window"]
    )
    universe = select_universe(panel, rules)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    universe.to_parquet(args.out, index=False)

    size = universe.groupby("date").size()
    print(
        f"universe rows: {len(universe)}  dates: {len(size)}"
        f"  series ever in: {universe['series'].nunique()}"
    )
    print(
        "size per date: min",
        size.min(),
        "median",
        int(size.median()),
        "max",
        size.max(),
    )
    print("dates with < 250 members:", int((size < rules["top_n_by_volatility"]).sum()))
    if args.reference.exists():
        reference = pd.read_parquet(args.reference)
        print(f"compared with {args.reference.name}:")
        for name, value in compare_universes(universe, reference).items():
            print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
