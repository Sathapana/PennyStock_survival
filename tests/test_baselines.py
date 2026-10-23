import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from penny_hazard.baselines import (
    HAR,
    add_variance_features,
    forward_variance,
    rw_crash_probability,
    simulate_drawdown_table,
)


@pytest.fixture(scope="module")
def table():
    return simulate_drawdown_table(horizon=20, n_paths=200_000, seed=1)


def test_first_bar_probability_is_normal_tail(table):
    z = np.array([0.5, 1.0, 2.0])
    np.testing.assert_allclose(table(z, 1), norm.cdf(-z), atol=0.004)


def test_probability_monotone_in_threshold_and_time(table):
    assert np.all(np.diff(table.prob, axis=0) <= 0)
    assert np.all(np.diff(table.prob, axis=1) >= 0)
    assert table(np.array([0.0]), 5)[0] == 1.0
    assert table(np.array([50.0]), 20)[0] == 0.0


def test_matches_brute_force_simulation(table):
    rng = np.random.default_rng(99)
    sigma, b, n = 0.08, 0.357, 100_000
    level = np.cumsum(rng.normal(0, sigma, (n, 20)), axis=1)
    peak = np.maximum.accumulate(np.column_stack([np.zeros(n), level[:, :-1]]), axis=1)
    brute = ((level - peak) <= -b).any(axis=1).mean()
    got = rw_crash_probability(table, np.array([-b]), np.array([sigma]), 20)[0]
    assert got == pytest.approx(brute, abs=0.005)


def test_e1_probability_is_the_same_for_every_sigma(table):
    sigma = np.array([0.03, 0.1, 0.3])
    threshold = -2.0 * sigma * np.sqrt(20)
    p = rw_crash_probability(table, threshold, sigma, 20)
    assert np.ptp(p) == 0


def test_variance_features_use_bars_up_to_t_only():
    rng = np.random.default_rng(0)
    n = 60
    close = np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    panel = pd.DataFrame(
        {"series": "A", "date": pd.bdate_range("2020-01-01", periods=n), "close": close}
    )
    full = add_variance_features(panel)
    cut = add_variance_features(panel.iloc[:40])
    pd.testing.assert_frame_equal(full.iloc[:40], cut)
    r = np.diff(np.log(close))
    assert full["rv5"].iloc[30] == pytest.approx(np.mean(r[25:30] ** 2))
    assert full["rv1"].iloc[30] == pytest.approx(r[29] ** 2)


def test_forward_variance_needs_full_window():
    c0 = np.log([1.0, 1.0])
    fwd = np.log([[1.1, 1.0, 1.1], [1.1, np.nan, np.nan]])
    out = forward_variance(c0, fwd)
    assert out[0] == pytest.approx(np.mean(np.diff(np.log([1, 1.1, 1.0, 1.1])) ** 2))
    assert np.isnan(out[1])


def test_har_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 20_000
    frame = pd.DataFrame(
        rng.normal(-6, 1, (n, 3)), columns=["log_rv1", "log_rv5", "log_rv22"]
    )
    true = np.array([-1.0, 0.1, 0.3, 0.45])
    y = np.column_stack([np.ones(n), frame.to_numpy()]) @ true + rng.normal(0, 0.3, n)
    har = HAR(["log_rv1", "log_rv5", "log_rv22"]).fit(frame, np.exp(y))
    np.testing.assert_allclose(har.coef, true, atol=0.02)
    assert har.smearing == pytest.approx(np.exp(0.3**2 / 2), rel=0.02)
