"""Inputs and provenance.

This project lives in the `xgb/` folder of the PennyStock_survival repository (branch
`PennyStock_survival_xgb`). The landmark frames come from the Phase 7 bundles exported by
the main project (`results/flex/colab_inputs.json`), each verified by SHA-256 on load; the
raw copied data is never read here. `penny_hazard` is the enclosing repository (editable
path dependency `..`), so its config and results files (frozen config, Phase 6 selection,
PH decision) are available.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

import penny_hazard

ROOT = Path(__file__).parents[2]
MAIN = Path(penny_hazard.__file__).parents[
    2
]  # the enclosing PennyStock_survival checkout
RESULTS = ROOT / "results"
TRIALS_LOG = ROOT / "trials_log.csv"


def bundle_dir() -> Path:
    """$PENNY_BUNDLE, else the export folder of the PennyStock_survival checkout."""
    return Path(
        os.environ.get("PENNY_BUNDLE", MAIN / "data" / "derived" / "flex" / "bundle")
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_bundle(
    name: str, directory: Path | None = None, record_file: str = "bundle.json"
) -> pd.DataFrame:
    """A bundle file verified against its SHA-256 in `record_file` (Test A files are
    recorded in bundle_test_a.json, so the Phase 7 bundle.json is never rewritten)."""
    directory = directory or bundle_dir()
    record = json.loads((directory / record_file).read_text(encoding="utf-8"))
    path = directory / f"{name}.parquet"
    if sha256(path) != record["files"][path.name]["sha256"]:
        raise ValueError(f"{path.name}: checksum mismatch")
    return pd.read_parquet(path)


def git_commit(repo: Path, require_clean: bool = True) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    if require_clean and git("status", "--porcelain"):
        raise RuntimeError(f"{repo}: commit or stash changes before an outcome run")
    return git("rev-parse", "HEAD")


def provenance(require_clean: bool = True) -> dict:
    """Commit of the checkout (clean for an outcome run). Both keys are kept so that
    trials stay comparable if the extension moves to its own repository again."""
    return {
        "extension_commit": git_commit(ROOT, require_clean),
        "main_commit": git_commit(MAIN, require_clean),
    }
