"""Phase 7 runner rules (no outcome)."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard import events as ev
from penny_hazard.phase7 import GRIDS, TIE, beats_level2, tune_split

CONFIG = {"splits": {"embargo_bars": 20}}


@pytest.mark.skipif(
    not (ev.PROCESSED / "calendar.parquet").exists(), reason="copied data not present"
)
def test_tune_split_applies_embargo():
    cal = pd.DatetimeIndex(pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"])
    days = cal[(cal >= "2020-11-01") & (cal <= "2022-12-30")]
    frame = pd.DataFrame(
        {
            "date": days,
            "window_end": days.shift(28, freq="D"),
            "period": "development",
        }
    )
    train, test = tune_split(frame, CONFIG)
    first = cal[cal.searchsorted(pd.Timestamp("2021-01-01")) + 20]
    assert frame.loc[test, "date"].min() == first
    assert (frame.loc[train, "window_end"] < "2021-01-01").all()
    assert not (train & test).any()


def test_beats_level2_rule():
    base = {"diff_l2_brier_20_hi": -0.0001, "slope": 0.9}
    assert beats_level2(pd.Series(base))
    assert not beats_level2(pd.Series({**base, "diff_l2_brier_20_hi": 0.0}))
    assert not beats_level2(pd.Series({**base, "slope": 0.79}))
    assert not beats_level2(pd.Series({**base, "slope": np.nan}))


def test_grids_match_approaches():
    assert (
        len(GRIDS["rsf"]) == 6
        and len(GRIDS["deepsurv"]) == 8
        and len(GRIDS["wtte"]) == 3
    )
    assert GRIDS["rsf"][0] == {"min_samples_leaf": 800, "max_features": "sqrt"}
    assert GRIDS["deepsurv"][0] == {"layers": 1, "width": 32, "dropout": 0.3}
    assert GRIDS["wtte"][0] == {"hidden": 16}
    assert TIE == 1e-5
