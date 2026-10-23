"""Phase 9 test-set definition (no outcome)."""

import pandas as pd
import pytest

from penny_hazard import events as ev
from penny_hazard import holdout

CONFIG = {
    "events": {"horizon": 20},
    "splits": {
        "test_a": ["2025-01-01", "2026-10-21"],
        "embargo_bars": 20,
    },
}


@pytest.mark.skipif(
    not (ev.PROCESSED / "calendar.parquet").exists(), reason="copied data not present"
)
def test_test_a_embargo_and_full_windows():
    cal = pd.DatetimeIndex(pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"])
    days = cal[cal >= "2022-12-01"]
    frame = pd.DataFrame(
        {
            "date": days,
            "period": [
                "development"
                if d.year <= 2022
                else ("validation" if d.year <= 2024 else "test_a")
                for d in days
            ],
        }
    )
    [(label, train, test)] = holdout.test_split(frame, CONFIG, "test_a")
    tested = frame.loc[test, "date"]
    assert label == "test_a"
    assert tested.min() == cal[cal.searchsorted(pd.Timestamp("2025-01-01")) + 20]
    assert tested.max() == cal[len(cal) - 21]  # window t+1..t+20 inside the data
    assert (frame.loc[train, "period"] == "development").all()
    assert not (frame.loc[test, "period"] == "validation").any()
