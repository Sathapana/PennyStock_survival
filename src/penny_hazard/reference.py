"""Snapshot Alpaca's active + inactive US equity assets -> data/reference/.

Ported from the sibling `penny_entry.reference` (commit 1c7094c). Changes: config from
`config/pipeline.yaml`; an existing snapshot is never overwritten (the copied
`alpaca_assets_2026-10-22.parquet` is a read-only input).

The inactive list is the free survivorship baseline: it has no delisting dates, so those
are inferred from each symbol's last bar.

Usage: uv run python -m penny_hazard.reference
"""

import json
import os
import re
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).parents[2]
ASSETS_URL = (
    "https://paper-api.alpaca.markets/v2/assets?status={}&asset_class=us_equity"
)

# Alpaca has no security-type field; tag from the name instead of dropping rows here.
# Order matters: first match wins (ADRs before the "depositary shares" preferred rule).
_KIND_PATTERNS = [
    ("adr", r"american depositary|\badrs?\b|\bads\b"),
    ("debt", r"\bnotes?\b|\bdebentures?\b|\bsubordinated\b|fixed income securities"),
    ("warrant", r"\bwarrants?\b|\bwts?\b"),
    ("unit", r"(?<!common )\bunits?\b"),  # MLP "common units" are equity
    ("right", r"\brights?\b"),
    ("preferred", r"\bpreferred\b|\bpfd\b|\bdepositary shares?\b|% series\b"),
    (
        "fund",
        r"\betf\b|\betn\b|\bfund\b|\bproshares\b|\bishares\b|\bmunicipal\b|bond trust",
    ),
]


def security_kind(name: str) -> str:
    """Best-effort security type from the asset name; 'unknown' when the name is blank."""
    if not name.strip():
        return "unknown"
    lowered = name.lower()
    for kind, pattern in _KIND_PATTERNS:
        if re.search(pattern, lowered):
            return kind
    return "common"


def fetch_assets(status: str) -> list[dict]:
    # Raw REST: alpaca-py 0.44 fails to parse newer exchange codes (e.g. TXSE).
    request = urllib.request.Request(
        ASSETS_URL.format(status),
        headers={
            "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
            "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def main() -> None:
    out = ROOT / "data" / "reference" / f"alpaca_assets_{date.today():%Y-%m-%d}.parquet"
    if out.exists():
        raise FileExistsError(f"snapshot already exists: {out.relative_to(ROOT)}")
    load_dotenv(ROOT / ".env")
    config = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    exchanges = set(config["universe"]["exchanges"])

    assets = pd.DataFrame(fetch_assets("active") + fetch_assets("inactive"))
    assets = assets[assets["exchange"].isin(exchanges)]
    assets = assets[["symbol", "name", "exchange", "status", "tradable", "id"]].copy()
    assets["kind"] = assets["name"].fillna("").map(security_kind)
    assets["snapshot_date"] = date.today()

    out.parent.mkdir(parents=True, exist_ok=True)
    assets.to_parquet(out, index=False)
    print(f"saved {len(assets)} assets -> {out.relative_to(ROOT)}")
    print(assets.groupby(["status", "kind"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
