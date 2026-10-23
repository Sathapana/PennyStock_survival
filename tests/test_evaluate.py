import numpy as np
import pytest
from sksurv.metrics import brier_score, concordance_index_ipcw
from sksurv.util import Surv

from penny_hazard.evaluate import (
    block_bootstrap,
    brier_ipcw,
    calibration_ipcw,
    censoring_km,
    uno_c,
)


def continuous_sample(n=400, seed=0):
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    t_event = rng.exponential(1 / np.exp(0.8 * risk))
    t_cens = rng.exponential(2.0, size=n)
    time = np.minimum(t_event, t_cens)
    event = t_event <= t_cens
    return time, event, risk


def test_censoring_km_matches_hand_computation():
    time = np.array([1, 2, 2, 3, 4, 5], dtype=float)
    event = np.array([True, False, True, False, True, False])
    g = censoring_km(time, event)
    # censoring at 2: at risk 5, one event at 2 first -> 1 - 1/4
    # censoring at 3: at risk 3 -> 1 - 1/3; censoring at 5: at risk 1 -> 0
    np.testing.assert_allclose(g.values, [0.75, 0.75 * 2 / 3, 0.0])
    assert g.before(np.array([2.0]))[0] == 1.0
    assert g.at(np.array([2.0]))[0] == 0.75


def test_censoring_km_ignores_survivors_at_horizon():
    time = np.array([3, 5, 5, 5], dtype=float)
    event = np.array([False, False, False, True])
    g = censoring_km(time, event, horizon=5)
    np.testing.assert_allclose(g.at(np.array([5.0])), [0.75])


def test_uno_c_matches_sksurv():
    time, event, risk = continuous_sample()
    y = Surv.from_arrays(event, time)
    tau = np.quantile(time, 0.8)
    expected = concordance_index_ipcw(y, y, risk, tau=tau)[0]
    assert uno_c(time, event, risk, tau=tau) == pytest.approx(expected, rel=1e-6)


def test_uno_c_ties_and_extremes():
    time = np.array([1, 2, 3, 4], dtype=float)
    event = np.array([True, True, True, False])
    assert uno_c(time, event, -time, tau=4) == pytest.approx(1.0)
    assert uno_c(time, event, time, tau=4) == pytest.approx(0.0)
    assert uno_c(time, event, np.zeros(4), tau=4) == pytest.approx(0.5)


def test_brier_matches_sksurv():
    time, event, risk = continuous_sample()
    y = Surv.from_arrays(event, time)
    t = float(np.quantile(time, 0.5))
    surv = np.exp(-0.7 * t * np.exp(0.8 * risk))
    expected = brier_score(y, y, surv[:, None], [t])[1][0]
    assert brier_ipcw(time, event, surv, t) == pytest.approx(expected, rel=1e-6)


def test_brier_counts_survivors_at_horizon():
    # three survivors followed through H=20, one event at 5: no censoring before H
    time = np.array([20, 20, 20, 5], dtype=float)
    event = np.array([False, False, False, True])
    surv = np.array([0.9, 0.9, 0.9, 0.9])
    expected = (3 * 0.1**2 + 0.9**2) / 4
    assert brier_ipcw(time, event, surv, t=20, horizon=20) == pytest.approx(expected)


def test_weights_equal_duplicated_rows():
    time, event, risk = continuous_sample(n=200)
    w = np.random.default_rng(1).integers(0, 3, len(time)).astype(float)
    rep = np.repeat(np.arange(len(time)), w.astype(int))
    tau = float(np.quantile(time, 0.8))
    assert uno_c(time, event, risk, tau=tau, weights=w) == pytest.approx(
        uno_c(time[rep], event[rep], risk[rep], tau=tau)
    )
    surv = np.full(len(time), 0.6)
    assert brier_ipcw(time, event, surv, t=tau, weights=w) == pytest.approx(
        brier_ipcw(time[rep], event[rep], surv[rep], t=tau)
    )


def test_calibration_slope_one_for_true_probabilities():
    rng = np.random.default_rng(0)
    n = 50_000
    p = rng.uniform(0.02, 0.4, n)
    died = rng.uniform(size=n) < p
    time = np.where(died, rng.integers(1, 21, n), 20).astype(float)
    out = calibration_ipcw(time, died, p, t=20, horizon=20)
    assert out["slope"] == pytest.approx(1.0, abs=0.05)
    assert out["observed"] == pytest.approx(out["predicted"], abs=0.01)
    flat = calibration_ipcw(time, died, np.full(n, 0.2), t=20, horizon=20)
    assert np.isnan(flat["slope"])


def test_block_bootstrap_resamples_whole_blocks():
    blocks = np.array(["a", "a", "b", "c"])
    reps = block_bootstrap(lambda w: w.copy(), blocks, n_boot=50, seed=3)
    assert reps.shape == (50, 4)
    assert (reps[:, 0] == reps[:, 1]).all()  # same block, same multiplicity
    assert (reps[:, [0, 2, 3]].sum(axis=1) == 3).all()  # 3 blocks drawn


def test_auc_matches_sksurv():
    from sksurv.metrics import cumulative_dynamic_auc

    from penny_hazard.evaluate import auc_ipcw

    time, event, risk = continuous_sample(n=600, seed=4)
    y = Surv.from_arrays(event, time)
    t = float(np.quantile(time[event], 0.5))
    expected = cumulative_dynamic_auc(y, y, risk, [t])[0][0]
    assert auc_ipcw(time, event, risk, t) == pytest.approx(expected, rel=1e-6)


def test_auc_at_horizon_uses_survivors_as_controls():
    from penny_hazard.evaluate import auc_ipcw

    time = np.array([3, 5, 20, 20], dtype=float)
    event = np.array([True, True, False, False])
    assert (
        auc_ipcw(time, event, np.array([0.9, 0.8, 0.1, 0.2]), t=20, horizon=20) == 1.0
    )


def test_brier_contributions_average_to_brier():
    from penny_hazard.evaluate import brier_contributions

    time, event, risk = continuous_sample()
    t = float(np.quantile(time, 0.5))
    surv = np.exp(-0.7 * t * np.exp(0.8 * risk))
    g = censoring_km(time, event)
    terms = brier_contributions(time, event, surv, t, g=g)
    assert terms.mean() == pytest.approx(brier_ipcw(time, event, surv, t, g=g))
