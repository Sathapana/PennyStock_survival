"""Phase 0: data snapshot provenance and exit criterion (PROJECT.md section 12)."""

import json
import subprocess

import pandas as pd
import pytest

from penny_hazard import provenance as prov

EXPECTED_ROWS = {
    "data/processed/daily_panel.parquet": 5_264_241,
    "data/processed/universe.parquet": 589_609,
}


def _fake_sibling(tmp_path):
    sib = tmp_path / "sibling"
    (sib / "data").mkdir(parents=True)
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(sib / "data" / "x.parquet")
    subprocess.run(["git", "init", "-q", str(sib)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(sib),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "x",
        ],
        check=True,
    )
    return sib


def test_sha256_known_value(tmp_path):
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc")
    assert (
        prov.sha256(f)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_copy_then_verify_roundtrip(tmp_path):
    sib, root = _fake_sibling(tmp_path), tmp_path / "proj"
    root.mkdir()
    files = [("data/x.parquet", "data/processed/x.parquet", "test")]
    record = prov.copy(sib, root=root, files=files)
    prov.write_record(record, root=root)
    assert record["files"][0]["rows"] == 3
    assert prov.verify(root=root)
    with pytest.raises(FileExistsError):
        prov.copy(sib, root=root, files=files)


def test_verify_detects_tampering(tmp_path):
    sib, root = _fake_sibling(tmp_path), tmp_path / "proj"
    root.mkdir()
    files = [("data/x.parquet", "data/processed/x.parquet", "test")]
    prov.write_record(prov.copy(sib, root=root, files=files), root=root)
    pd.DataFrame({"a": [9, 9, 9]}).to_parquet(root / "data/processed/x.parquet")
    assert not prov.verify(root=root)


@pytest.mark.skipif(not prov.RECORD_JSON.exists(), reason="snapshot not copied yet")
def test_real_snapshot_matches_record_and_exit_criterion():
    record = json.loads(prov.RECORD_JSON.read_text(encoding="utf-8"))
    rows = {e["dest"]: e["rows"] for e in record["files"]}
    for dest, n in EXPECTED_ROWS.items():
        assert rows[dest] == n
    assert prov.verify()
