from datetime import UTC, datetime

import pandas as pd
import pytest

from penny_hazard.download import (
    VALID_TICKER,
    append_log,
    log_row,
    read_log,
    session_end,
    to_frame,
)


@pytest.mark.parametrize(
    ("symbol", "valid"),
    [
        ("SNDL", True),
        ("A", True),
        ("BRK.B", True),
        ("KTWO_DELISTED", False),
        ("H040527", False),
        ("266CVR018", False),
        ("MS.PRE", False),
    ],
)
def test_valid_ticker(symbol, valid):
    assert bool(VALID_TICKER.match(symbol)) is valid


def test_log_row_reports_longest_gap_and_min_close():
    rows = [
        {"t": "2018-01-02T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 3.0, "v": 1},
        {"t": "2018-01-03T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 2.5, "v": 1},
        {"t": "2021-06-01T04:00:00Z", "o": 1, "h": 1, "l": 1, "c": 9.0, "v": 1},
    ]
    row = log_row("XYZ", "common", "ok", to_frame(rows))
    assert row["n_bars"] == 3
    assert row["min_close"] == 2.5
    assert row["max_gap_days"] > 1000  # possible ticker reuse
    assert str(row["first"]) == "2018-01-02"


def test_log_row_without_bars():
    assert log_row("XYZ", "unknown", "no_data", None)["n_bars"] == 0
    assert log_row("XYZ", "unknown", "no_data", pd.DataFrame())["n_bars"] == 0


def test_read_log_keeps_na_ticker(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("symbol,kind\nNA,common\nSNDL,common\n", encoding="utf-8")
    assert read_log(path)["symbol"].tolist() == ["NA", "SNDL"]


def test_session_end_excludes_forming_bars():
    now = datetime(2026, 10, 22, 14, 50, tzinfo=UTC)
    assert session_end("day", now) == datetime(2026, 10, 22, tzinfo=UTC)
    assert session_end("hour", now) == datetime(2026, 10, 22, 13, 59, 59, tzinfo=UTC)
    early = datetime(2026, 10, 22, 14, 10, tzinfo=UTC)  # inside the 15-min blackout
    assert session_end("hour", early) == datetime(2026, 10, 22, 12, 59, 59, tzinfo=UTC)


def test_log_keeps_all_columns_when_first_batch_is_invalid_only(tmp_path):
    path = tmp_path / "log.csv"
    append_log([log_row("H040527", "unknown", "invalid_symbol", None)], path)
    rows = [
        {"t": "2020-01-02T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 2.0, "v": 1},
        {"t": "2020-01-03T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 3.0, "v": 1},
    ]
    append_log([log_row("SNDL", "common", "ok", to_frame(rows))], path)
    log = read_log(path)
    assert log.loc[log.symbol == "SNDL", "min_close"].item() == 2.0
