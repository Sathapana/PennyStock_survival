import numpy as np
import pandas as pd
import pytest
from lifelines import KaplanMeierFitter

from penny_hazard.km import kaplan_meier, km_summary, sigma_quintile, tables


def test_kaplan_meier_by_hand():
    # 4 landmarks: event at 2, censored at 3, event at 5, survivor through H = 5
    time = np.array([2, 3, 5, 5])
    event = np.array([True, False, True, False])
    s = kaplan_meier(time, event, horizon=5)
    np.testing.assert_allclose(s, [1, 1, 0.75, 0.75, 0.75, 0.75 * 0.5])


def test_kaplan_meier_matches_lifelines():
    rng = np.random.default_rng(0)
    n = 5000
    time = rng.integers(1, 21, n)
    event = rng.uniform(size=n) < 0.3
    s = kaplan_meier(time, event, horizon=20)
    kmf = KaplanMeierFitter().fit(time, event)
    expected = kmf.survival_function_at_times(np.arange(21)).to_numpy()
    np.testing.assert_allclose(s, expected, rtol=1e-10)


def test_landmarks_without_follow_up_are_ignored_and_weights_duplicate():
    time = np.array([0, 2, 4, 4])
    event = np.array([False, True, False, True])
    np.testing.assert_allclose(
        kaplan_meier(time, event, 4), kaplan_meier(time[1:], event[1:], 4)
    )
    w = np.array([1.0, 2.0, 1.0, 3.0])
    rep = np.repeat(np.arange(4), w.astype(int))
    np.testing.assert_allclose(
        kaplan_meier(time, event, 4, weights=w), kaplan_meier(time[rep], event[rep], 4)
    )


def synthetic(n=3000, seed=1, rate=0.1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", "2022-12-30")
    event = rng.uniform(size=n) < rate
    frame = pd.DataFrame(
        {
            "date": rng.choice(dates, n),
            "sigma": rng.uniform(0.02, 0.2, n),
            "time_E1_k2.0": np.where(event, rng.integers(1, 21, n), 20),
            "event_E1_k2.0": event,
        }
    )
    frame["time_E2"] = frame["time_E1_k2.0"]
    frame["event_E2"] = frame["event_E1_k2.0"]
    return frame


def test_km_summary_interval_contains_estimate():
    out = km_summary(synthetic(), "E1_k2.0", n_boot=100)
    assert out["F20"] == pytest.approx(0.1, abs=0.02)
    assert out["F20_lo"] <= out["F20"] <= out["F20_hi"]
    assert out["months"] == 84


def test_sigma_quintiles_and_tables_shape():
    frame = synthetic()
    q = sigma_quintile(frame["sigma"])
    assert sorted(q.unique()) == [1, 2, 3, 4, 5]
    assert frame.groupby(q)["sigma"].max().is_monotonic_increasing
    out = tables(frame, synthetic(seed=2, rate=0.03), n_boot=20)
    assert len(out["groups"]) == 4  # 2 events x 2 sets
    assert len(out["year"]) == 2 * 2 * 7
    assert len(out["sigma"]) == 2 * 2 * 5
