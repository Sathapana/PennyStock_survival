"""Decision rules of PROBLEMATICS.md and smoke tests of the experiment cores
(synthetic data only: no real outcome is touched here)."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard import design as d
from penny_hazard import events as ev
from penny_hazard.baselines import simulate_drawdown_table


@pytest.mark.parametrize(
    ("share", "price"),
    [
        (0.05, "low"),
        (0.149, "low"),
        (0.15, "close"),
        (0.19, "close"),
        (0.20, "close"),
        (0.30, "close"),
    ],
)
def test_decide_p1(share, price):
    assert d.decide_p1(share) == price


def test_decide_p2():
    many = {("E1", 20): 2300, ("E1", 10): 1800, ("E2", 20): 5100, ("E2", 10): 1700}
    assert d.decide_p2(many, ["E1", "E2"])["horizon"] == 20
    few = {("E1", 20): 900, ("E1", 10): 1200, ("E2", 20): 5100, ("E2", 10): 1700}
    out = d.decide_p2(few, ["E1", "E2"])
    assert out["per_event"] == {"E1": 10, "E2": 20} and out["horizon"] is None


def test_decide_p3():
    n = {"E1_k2.0": 25_000, "E1_k1.5": 50_000, "E2": 56_000}
    assert d.decide_p3({"E1_k2.0": 0.55, "E2": 0.65}, n) == {
        "kappa": 2.0,
        "primary": "E1",
    }
    assert d.decide_p3({"E1_k2.0": 0.64, "E2": 0.65}, n)["primary"] == "E2"  # < 0.02
    assert d.decide_p3({"E1_k2.0": 0.70, "E2": 0.65}, n)["primary"] == "E2"
    few = {"E1_k2.0": 12_000, "E1_k1.5": 30_000, "E2": 56_000}
    assert d.decide_p3({"E1_k1.5": 0.55, "E2": 0.65}, few) == {
        "kappa": 1.5,
        "primary": "E1",
    }
    rare_e2 = {"E1_k2.0": 25_000, "E1_k1.5": 50_000, "E2": 9_000}
    assert d.decide_p3({"E1_k2.0": 0.60, "E2": 0.55}, rare_e2)["primary"] == "E1"


def test_decide_p4():
    slope_ok = dict.fromkeys(d.P4_ORDER, 1.0)
    brier = {"trailing": 0.070, "ewma": 0.0690, "har": 0.0685, "har_liq": 0.0680}
    # har_liq best; ewma within 1% of it (0.069 <= 0.0687) -> no; har within 1% -> yes
    assert d.decide_p4(brier, slope_ok)["option"] == "har"
    slopes = slope_ok | {"har": 1.5}
    assert d.decide_p4(brier, slopes)["option"] == "har_liq"  # next-lowest Brier
    slopes = slope_ok | {"trailing": np.nan}
    flat = dict.fromkeys(d.P4_ORDER, 0.07)
    assert d.decide_p4(flat, slopes)["option"] == "ewma"  # NaN slope fails


def test_decide_p5():
    gb = 1e9
    runs = [
        {"m": 1, "peak_bytes": 9 * gb, "seconds": 100},
        {"m": 2, "peak_bytes": 5 * gb, "seconds": 100},
        {"m": 5, "peak_bytes": 2 * gb, "seconds": 50},
    ]
    assert d.decide_p5(runs, 16 * gb) == 2
    assert d.decide_p5(runs, 3 * gb) is None


def test_decide_p6_and_p7():
    assert d.decide_p6({20_000_000: 310, 10_000_000: 500}) == 20_000_000
    assert d.decide_p6({20_000_000: 250, 10_000_000: 300}) == 10_000_000
    assert d.decide_p6({20_000_000: 100, 10_000_000: 200}) is None
    assert d.decide_p7(None) == 0.03
    assert d.decide_p7(0.05) == 0.03
    assert d.decide_p7(0.07) == 0.07
    assert d.decide_p7(0.01) == 0.01


def test_append_log_roundtrip(tmp_path):
    path = tmp_path / "log.csv"
    d.append_log("P1", {"a": 1}, {"x": 0.5}, {"price": "close"}, "abc", path=path)
    d.append_log("P2", {}, {}, {}, "abc", path=path)
    log = pd.read_csv(path)
    assert log["experiment"].tolist() == ["P1", "P2"]
    assert list(log.columns) == d.LOG_COLUMNS


def synthetic_panel(n_series=40, n_bars=600, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        sigma = rng.uniform(0.02, 0.10)
        log_close = np.cumsum(rng.standard_t(4, n_bars) * sigma / np.sqrt(2))
        close = np.exp(log_close)
        low = close * np.exp(-np.abs(rng.normal(0, sigma, n_bars)))
        low[rng.uniform(size=n_bars) < 0.01] *= 0.5  # bad prints
        frames.append(
            pd.DataFrame(
                {
                    "series": f"S{i}",
                    "symbol": f"S{i}",
                    "date": pd.bdate_range("2016-01-04", periods=n_bars),
                    "open": close,
                    "high": close * 1.02,
                    "low": low,
                    "close": close,
                    "vwap": close,
                    "close_raw": 2.0,
                    "dollar_volume": 1e6,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def synthetic():
    panel = synthetic_panel()
    universe = panel[["series", "date"]].copy()
    r = np.log(panel["close"]).groupby(panel["series"]).diff()
    universe["sigma"] = r.groupby(panel["series"]).transform(
        lambda x: x.shift(1).rolling(60).std()
    )
    universe["close_raw"] = 2.0
    universe["median_dollar_volume"] = 1e6
    universe = universe.dropna()
    lm = ev.build_landmarks(panel, universe, horizon=20, min_prior_bars=80)
    lm = ev.assign_periods(lm, {"development": ["2016-01-01", "2022-12-31"]})
    paths = ev.forward_paths(panel, lm, horizon=20)
    keep = d.development(lm)
    return panel, universe, lm[keep].reset_index(drop=True), d.subset(paths, keep)


@pytest.fixture(scope="module")
def table():
    return simulate_drawdown_table(20, n_paths=100_000)


def test_p1_core_runs_and_finds_spikes(synthetic):
    _, _, lm, paths = synthetic
    result, detail = d.p1_core(lm, paths)
    assert result["events_low"] >= result["events_close"]
    assert result["low_only"] == len(detail) > 0
    assert 0 <= result["spike_share"] <= 1
    assert result["median_shift_bars"] >= 0


def test_p3_core_runs(synthetic, table):
    _, _, lm, paths = synthetic
    config = {"events": {"e3_dollar_volume": 50_000}}
    events = ev.event_columns(lm, paths, config, 20)
    out = d.p3_core(lm, events, 20, table, n_boot=5)
    assert set(out["event"]) == {"E1_k1.5", "E1_k2.0", "E1_k2.5", "E2"}
    e1 = out.set_index("event").loc["E1_k2.0"]
    assert e1["c_rw"] == pytest.approx(0.5)  # constant random-walk probability
    assert (out["c_sigma_lo"] <= out["c_sigma"]).all()


def test_p4_core_runs(synthetic, table):
    panel, universe, lm, paths = synthetic
    inputs = d.volatility_inputs(lm, panel, universe)
    threshold = ev.crash_threshold("E1", lm["sigma"], 20, 2.0)
    time, event = ev.first_passage(paths["c0"], paths["close"], threshold)
    per_year, summary = d.p4_core(
        lm, paths, inputs, time, event, threshold, 20, table, years=range(2017, 2018)
    )
    assert set(per_year["option"]) == set(d.P4_ORDER)
    assert np.isnan(summary["trailing"]["slope"])  # E1 + trailing sigma is constant
    assert np.isfinite(summary["har"]["slope"])


def test_p2_core_runs(synthetic):
    _, _, lm, paths = synthetic
    config = {"events": {"e3_dollar_volume": 50_000}}
    events = ev.event_columns(lm, paths, config, 20, kappas=(2.0,))
    out = d.p2_core({20: (lm, events)})
    dev = out[out["period"] == "development"]
    assert (dev["design_effect"] > 0).all()


def test_person_period_size_upper_bound(synthetic):
    _, _, lm, _ = synthetic
    _, rows1 = d.person_period_size(lm, 1, 20)
    _, rows5 = d.person_period_size(lm, 5, 20)
    assert rows1 == int(np.minimum(lm["n_follow"], 20).sum())
    assert rows5 == pytest.approx(rows1 / 5, rel=0.05)


def test_p6_core_counts_per_day():
    panel = pd.DataFrame(
        {
            "symbol": ["A"] * 25 + ["B"] * 25,
            "date": list(pd.bdate_range("2020-01-01", periods=25)) * 2,
            "close_raw": [12.0] * 25 + [8.0] * 25,
            "dollar_volume": [15e6] * 25 + [50e6] * 25,
        }
    )
    calendar = pd.bdate_range("2020-01-01", periods=25)
    out = d.p6_core(panel, calendar)
    assert out[10_000_000].tolist() == [0] * 19 + [1] * 6
    assert out[20_000_000].sum() == 0


def test_relative_spreads_and_strata():
    quotes = pd.DataFrame({"bp": [1.0, 0.0, 1.0], "ap": [1.02, 1.0, 0.99]})
    np.testing.assert_allclose(d.relative_spreads(quotes), [0.02 / 1.01])
    universe = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2018-05-01"] * 30 + ["2019-05-01"] * 30 + ["2025-01-02"] * 30
            ),
            "symbol": "X",
            "close_raw": np.tile(np.r_[[0.7] * 10, [1.5] * 10, [3.0] * 10], 3),
        }
    )
    sample = d.stratified_member_days(universe, 12)
    assert len(sample) == 12
    assert sample["date"].max() <= pd.Timestamp("2024-12-31")
    assert sample.groupby(["year", "bucket"], observed=True).size().tolist() == [2] * 6
