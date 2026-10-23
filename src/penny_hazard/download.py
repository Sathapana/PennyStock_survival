"""Download SIP, split-adjusted bars for the candidate symbols → data/raw/<timeframe>/.

Ported from the sibling `penny_entry.download` (commit 1c7094c). Changes: config from
`config/pipeline.yaml`; `--universe-only` reads the universe given by `--universe`.

Candidates = reference snapshot rows of kind common / adr / unknown (blank-name inactive
symbols are downloaded and filtered later by their bars). One parquet per symbol, plus
`_download_log.csv` with per-symbol status, bar count, date range, min close and the
longest calendar gap between bars (a large gap can mean a ticker reused by another
company — checked in Phase 2).

Usage: uv run python -m penny_hazard.download [--timeframe day|hour]
       [--adjustment split|raw] [--universe-only [--universe PATH]] [--limit N]
       (raw -> data/raw/<timeframe>_raw/; --universe-only after Phase 2, for hourly bars)
Reruns skip symbols already logged.
"""

import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).parents[2]
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars?"
TIMEFRAMES = {"day": "1Day", "hour": "1Hour"}
CANDIDATE_KINDS = {"common", "adr", "unknown"}
# Anything else (renamed delisted symbols such as FOO_DELISTED or H040527, CVR codes)
# is rejected by the bars endpoint as "invalid symbol" and logged as a survivorship gap.
VALID_TICKER = re.compile(r"^[A-Z]{1,5}([./][A-Z]{1,2})?$")
LOG_COLUMNS = [
    "symbol",
    "kind",
    "status",
    "n_bars",
    "first",
    "last",
    "min_close",
    "max_gap_days",
]
BATCH_SIZE = {"day": 100, "hour": 10}  # hourly: ~40k bars per symbol
CALLS_PER_MINUTE = 190  # free plan limit is 200
WORKERS = 8  # concurrent batches; the shared limiter keeps the total under the cap


class RateLimiter:
    """Sliding one-minute window, shared by all worker threads."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return
                pause = 60 - (now - self.calls[0]) + 0.05
            time.sleep(pause)


def get_json(url: str, limiter: RateLimiter, retries: int = 5) -> dict:
    headers = {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
    }
    for attempt in range(retries):
        limiter.wait()
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=120
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"giving up after {retries} attempts: {url[:120]}")


def fetch_bars(
    symbols: list[str],
    timeframe: str,
    adjustment: str,
    start: str,
    end: datetime,
    limiter: RateLimiter,
) -> dict[str, pd.DataFrame]:
    params = {
        "symbols": ",".join(symbols),
        "timeframe": TIMEFRAMES[timeframe],
        "start": start,
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": "sip",
        "adjustment": adjustment,
        "limit": 10000,
    }
    # Convert each page right away: raw JSON for a batch of hourly bars is too big.
    pages: dict[str, list[pd.DataFrame]] = {}
    while True:
        page = get_json(BARS_URL + urllib.parse.urlencode(params), limiter)
        for symbol, rows in (page.get("bars") or {}).items():
            pages.setdefault(symbol, []).append(to_frame(rows))
        if not page.get("next_page_token"):
            return {
                symbol: pd.concat(frames, ignore_index=True)
                .sort_values("timestamp")
                .reset_index(drop=True)
                for symbol, frames in pages.items()
            }
        params["page_token"] = page["next_page_token"]


def to_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows).rename(
        columns={
            "t": "timestamp",
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "v": "volume",
            "n": "trade_count",
            "vw": "vwap",
        }
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("timestamp").reset_index(drop=True)


def log_row(symbol: str, kind: str, status: str, bars: pd.DataFrame | None) -> dict:
    row = {"symbol": symbol, "kind": kind, "status": status, "n_bars": 0}
    if bars is not None and not bars.empty:
        gaps = bars["timestamp"].diff().dt.days
        row |= {
            "n_bars": len(bars),
            "first": bars["timestamp"].iloc[0].date(),
            "last": bars["timestamp"].iloc[-1].date(),
            "min_close": bars["close"].min(),
            "max_gap_days": int(gaps.max()) if len(bars) > 1 else 0,
        }
    return row


def read_log(path: Path) -> pd.DataFrame:
    # Tickers such as "NA" must not be parsed as missing values. Explicit names: older
    # logs got a short header when the first batch held only invalid symbols.
    return pd.read_csv(
        path,
        names=LOG_COLUMNS,
        header=None,
        skiprows=1,
        keep_default_na=False,
        na_values=[""],
    )


def append_log(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(
        path, mode="a", header=not path.exists(), index=False
    )


def session_end(timeframe: str, now: datetime) -> datetime:
    """Last moment to request: drop the still-forming bar of the current session/hour.

    Free plan also hides the latest 15 minutes.
    """
    if timeframe == "day":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    hour = (now - timedelta(minutes=16)).replace(minute=0, second=0, microsecond=0)
    return hour - timedelta(seconds=1)  # bars are stamped with their start time


def latest_reference() -> Path:
    return max((ROOT / "data" / "reference").glob("alpaca_assets_*.parquet"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeframe", choices=TIMEFRAMES, default="day")
    # split: returns and labels. raw: as-traded price/volume for point-in-time filters
    # (split-adjusted history embeds future reverse splits, e.g. CETX 2017 at $6e8).
    parser.add_argument("--adjustment", choices=["split", "raw"], default="split")
    parser.add_argument("--limit", type=int, help="only the first N symbols (testing)")
    parser.add_argument(
        "--universe-only",
        action="store_true",
        help="only symbols that ever enter the universe given by --universe",
    )
    parser.add_argument(
        "--universe",
        type=Path,
        default=ROOT / "data" / "processed" / "universe.parquet",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    assets = pd.read_parquet(latest_reference())
    # A symbol can be listed twice (active + inactive); bars are per symbol, keep one.
    candidates = (
        assets[assets["kind"].isin(CANDIDATE_KINDS)]
        .sort_values(["symbol", "status"])  # "active" sorts before "inactive"
        .drop_duplicates("symbol")
    )
    kinds = dict(zip(candidates["symbol"], candidates["kind"], strict=True))
    if args.universe_only:
        members = set(pd.read_parquet(args.universe, columns=["symbol"])["symbol"])
        kinds = {s: k for s, k in kinds.items() if s in members}

    suffix = "_raw" if args.adjustment == "raw" else ""
    out_dir = ROOT / "data" / "raw" / f"{args.timeframe}{suffix}"
    download_symbols(
        kinds,
        args.timeframe,
        args.adjustment,
        config["data"]["start"],
        out_dir,
        limit=args.limit,
    )


def download_symbols(
    kinds: dict[str, str],
    timeframe: str,
    adjustment: str,
    start: str,
    out_dir: Path,
    limit: int | None = None,
) -> pd.DataFrame:
    """Download bars for `kinds` (symbol -> kind) into out_dir; returns the log."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "_download_log.csv"
    done = set(read_log(log_path)["symbol"]) if log_path.exists() else set()
    todo = [s for s in kinds if s not in done][:limit]
    print(f"{len(kinds)} candidates, {len(done)} already logged, {len(todo)} to do")

    end = session_end(timeframe, datetime.now(UTC))
    limiter = RateLimiter(CALLS_PER_MINUTE)
    valid = [s for s in todo if VALID_TICKER.match(s)]
    invalid = [s for s in todo if not VALID_TICKER.match(s)]
    log = [log_row(s, kinds[s], "invalid_symbol", None) for s in invalid]

    size = BATCH_SIZE[timeframe]
    batches = [valid[i : i + size] for i in range(0, len(valid), size)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(
                fetch_bars, batch, timeframe, adjustment, start, end, limiter
            ): batch
            for batch in batches
        }
        finished = 0
        # Files and the log are written only here, in the main thread.
        for future in as_completed(futures):
            batch, bars = futures[future], future.result()
            for symbol in batch:
                if symbol in bars:
                    frame = bars[symbol]
                    frame.to_parquet(
                        out_dir / f"{symbol.replace('/', '_')}.parquet", index=False
                    )
                    log.append(log_row(symbol, kinds[symbol], "ok", frame))
                else:
                    log.append(log_row(symbol, kinds[symbol], "no_data", None))
            # Append after every batch so an interrupted run resumes where it stopped.
            append_log(log, log_path)
            log = []
            finished += len(batch)
            print(f"  {finished}/{len(valid)} symbols")

    if log:  # only invalid symbols left over
        append_log(log, log_path)
    summary = read_log(log_path)
    print(summary.groupby(["kind", "status"]).size().unstack(fill_value=0))
    return summary


if __name__ == "__main__":
    main()
