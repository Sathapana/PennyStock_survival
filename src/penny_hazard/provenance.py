"""Copy the data snapshot from the sibling project and verify it (PROJECT.md section 2.1).

The sibling project `PenyStock_prediction` is never imported. Its processed data is
copied once into `data/`; `provenance.json` (committed) records, per file, the source
path, the sibling's git commit, SHA-256, size and row count. `PROVENANCE.md` is a
human-readable rendering of the same record.

Usage:
    uv run python -m penny_hazard.provenance copy [--sibling ../PenyStock_prediction] [--force]
    uv run python -m penny_hazard.provenance verify

Printed output is ASCII only (the Windows console is cp874).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RECORD_JSON = ROOT / "provenance.json"
RECORD_MD = ROOT / "PROVENANCE.md"
DEFAULT_SIBLING = ROOT.parent / "PenyStock_prediction"

# (path in the sibling project, path in this project, purpose)
FILES: list[tuple[str, str, str]] = [
    (
        "data/processed/daily_panel.parquet",
        "data/processed/daily_panel.parquet",
        "cleaned daily bars (split-adjusted OHLC + as-traded close_raw, dollar_volume)",
    ),
    (
        "data/processed/universe.parquet",
        "data/processed/universe.parquet",
        "point-in-time universe member-days, with sigma",
    ),
    (
        "data/processed/calendar.parquet",
        "data/processed/calendar.parquet",
        "trading calendar",
    ),
    (
        "data/processed/quality_report.parquet",
        "data/processed/quality_report.parquet",
        "record of cleaning cuts",
    ),
    (
        "data/raw/day_ref/IWM.parquet",
        "data/raw/day_ref/IWM.parquet",
        "Russell 2000 ETF, market regime",
    ),
    (
        "data/reference/alpaca_assets_2026-10-22.parquet",
        "data/reference/alpaca_assets_2026-10-22.parquet",
        "active/inactive asset status, censoring sensitivity",
    ),
    (
        "data/processed/lr/features.parquet",
        "data/reference/sibling_features.parquet",
        "cross-check only for the ported features (never a model input)",
    ),
]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def git_state(repo: Path) -> tuple[str, bool]:
    """Return (HEAD commit, working tree dirty?) of the sibling repository."""
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head, bool(status)


def describe(path: Path) -> dict:
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "rows": parquet_rows(path),
    }


def copy(sibling: Path, root: Path = ROOT, force: bool = False, files=FILES) -> dict:
    sibling = sibling.resolve()
    commit, dirty = git_state(sibling)
    entries = []
    for src_rel, dst_rel, purpose in files:
        src, dst = sibling / src_rel, root / dst_rel
        if not src.exists():
            raise FileNotFoundError(f"missing in sibling: {src_rel}")
        if dst.exists() and not force:
            raise FileExistsError(
                f"already copied: {dst_rel} (use --force to overwrite)"
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        src_info, dst_info = describe(src), describe(dst)
        if src_info != dst_info:
            raise RuntimeError(f"copy mismatch for {dst_rel}")
        entries.append(
            {
                "source": src_rel,
                "dest": dst_rel,
                "purpose": purpose,
                "source_mtime": datetime.fromtimestamp(
                    src.stat().st_mtime, UTC
                ).isoformat(timespec="seconds"),
                **dst_info,
            }
        )
        print(
            f"copied {dst_rel}  rows={dst_info['rows']}  sha256={dst_info['sha256'][:12]}"
        )
    record = {
        "source_project": sibling.name,
        "source_commit": commit,
        "source_worktree_dirty": dirty,
        "note": "data/ is git-ignored in the sibling: the commit identifies the code that produced the files",
        "copied_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": entries,
    }
    return record


def write_record(record: dict, root: Path = ROOT) -> None:
    (root / RECORD_JSON.name).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Provenance of copied data",
        "",
        "> Generated by `uv run python -m penny_hazard.provenance copy`. Machine-readable record: `provenance.json`.",
        "> Check with `uv run python -m penny_hazard.provenance verify`.",
        "",
        f"- Source project: `{record['source_project']}`",
        f"- Source commit: `{record['source_commit']}`"
        + (
            " (working tree dirty)"
            if record["source_worktree_dirty"]
            else " (clean working tree)"
        ),
        f"- Note: {record['note']}",
        f"- Copied at (UTC): {record['copied_at']}",
        "",
        "| Destination | Source | Rows | Size (MB) | SHA-256 | Purpose |",
        "|---|---|---|---|---|---|",
    ]
    for e in record["files"]:
        lines.append(
            f"| `{e['dest']}` | `{e['source']}` | {e['rows']:,} | {e['bytes'] / 1e6:.1f} "
            f"| `{e['sha256']}` | {e['purpose']} |"
        )
    lines += [
        "",
        "Copied files are read-only inputs: never modify them. New outputs go to `data/derived/`.",
        "",
    ]
    (root / RECORD_MD.name).write_text("\n".join(lines), encoding="utf-8")


def verify(root: Path = ROOT) -> bool:
    record = json.loads((root / RECORD_JSON.name).read_text(encoding="utf-8"))
    ok = True
    for e in record["files"]:
        path = root / e["dest"]
        if not path.exists():
            print(f"MISSING  {e['dest']}")
            ok = False
            continue
        got = describe(path)
        good = (
            got["sha256"] == e["sha256"]
            and got["rows"] == e["rows"]
            and got["bytes"] == e["bytes"]
        )
        ok &= good
        print(f"{'OK      ' if good else 'MISMATCH'} {e['dest']}  rows={got['rows']}")
    print("all files verified" if ok else "VERIFICATION FAILED")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("copy", help="copy the snapshot from the sibling project")
    c.add_argument("--sibling", type=Path, default=DEFAULT_SIBLING)
    c.add_argument("--force", action="store_true")
    sub.add_parser("verify", help="recompute checksums and row counts")
    args = parser.parse_args(argv)
    if args.command == "copy":
        write_record(copy(args.sibling, force=args.force))
        return 0 if verify() else 1
    return 0 if verify() else 1


if __name__ == "__main__":
    sys.exit(main())
