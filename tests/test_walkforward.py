"""Walk-forward machinery and baselines on synthetic random walks (no real outcome)."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard import events as ev
from penny_hazard.baselines import (
    CoxSigma,
    KaplanMeierBaseline,
    RandomWalkBaseline,
    fit_student_t_df,
    forward_variance,
    simulate_drawdown_table,
)
from penny_hazard.walkforward import (
    append_trials,
    folds,
    paired_summary,
    per_year_metrics,
    pooled_calibration,
    walk_forward,
)

H = 20


def synthetic_frame(n_series=120, n_bars=1300, seed=0):
    """Gaussian random walks with per-series sigma; E2-style fixed 15% drop event."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        sigma = rng.uniform(0.02, 0.08)
        close = np.exp(np.cumsum(rng.normal(0, sigma, n_bars)))
        frames.append(
            pd.DataFrame(
                {
                    "series": f"S{i}",
                    "symbol": f"S{i}",
                    "date": pd.bdate_range("2016-01-04", periods=n_bars),
                    "high": close,
                    "low": close,
                    "close": close,
                    "vwap": close,
                    "close_raw": 2.0,
                    "dollar_volume": 1e6,
                    "true_sigma": sigma,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    universe = panel[["series", "date"]].assign(sigma=panel["true_sigma"])
    universe = universe[universe["date"] >= "2016-06-01"]
    lm = ev.build_landmarks(panel, universe, horizon=H, min_prior_bars=80)
    lm = lm[lm["n_follow"] > 0].reset_index(drop=True)
    paths = ev.forward_paths(panel, lm, horizon=H)
    threshold = np.full(len(lm), np.log(0.85))
    time, event = ev.first_passage(paths["c0"], paths["close"], threshold)
    var = np.log(lm["sigma"].to_numpy() ** 2)
    return pd.DataFrame(
        {
            "series": lm["series"],
            "date": lm["date"],
            "window_end": lm["window_end"],
            "sigma": lm["sigma"],
            "log_rv1": var + rng.normal(0, 1.0, len(lm)),
            "log_rv5": var + rng.normal(0, 0.3, len(lm)),
            "log_rv22": var + rng.normal(0, 0.1, len(lm)),
            "fwd_var": forward_variance(paths["c0"], paths["close"]),
            "ret_1_z": rng.standard_t(5, len(lm)),
            "month": lm["date"].dt.to_period("M").astype(str),
            "time": time,
            "event": event,
            "threshold": threshold,
        }
    )


@pytest.fixture(scope="module")
def frame():
    return synthetic_frame()


@pytest.fixture(scope="module")
def run(frame):
    table = simulate_drawdown_table(H, n_paths=200_000)
    models = [
        KaplanMeierBaseline(H),
        CoxSigma(H),
        RandomWalkBaseline(H, "gaussian", recalibrate=False, table=table),
        RandomWalkBaseline(H, "gaussian", recalibrate=True, table=table),
        RandomWalkBaseline(H, "t", recalibrate=True, n_paths=100_000),
    ]
    return walk_forward(frame, models, H, years=range(2018, 2020))


def test_folds_purge_and_stay_in_year(frame):
    for year, train, test in folds(frame, range(2018, 2020)):
        assert (frame.loc[train, "window_end"] < f"{year}-01-01").all()
        assert (frame.loc[test, "date"].dt.year == year).all()
        assert (frame.loc[test, "window_end"] <= f"{year}-12-31").all()
        assert not (train & test).any()


def test_predictions_are_cumulative_probabilities(run):
    for name, f in run["pred"].items():
        assert f.shape[1] == H
        assert np.all((f >= 0) & (f <= 1)), name
        assert np.all(np.diff(f, axis=1) >= -1e-12), name  # non-decreasing in k


def test_random_walk_baselines_are_calibrated_on_a_random_walk(run):
    # the data ARE Gaussian random walks; HAR inputs carry the true sigma
    for name in ("B2_raw", "B2_recal"):
        fit, _ = pooled_calibration(run, name, H)
        assert fit["slope"] == pytest.approx(1.0, abs=0.15), name
        assert fit["observed"] == pytest.approx(fit["predicted"], abs=0.01), name


def test_sigma_models_beat_km_on_a_random_walk(run):
    table = per_year_metrics(run, H).groupby("model")[["brier_20", "uno_c"]].mean()
    assert table.loc["B2_recal", "brier_20"] < table.loc["B0_km", "brier_20"]
    assert table.loc["B1_cox_sigma", "uno_c"] > 0.6
    assert table.loc["B0_km", "uno_c"] == pytest.approx(0.5)


def test_paired_summary_and_design_effect(run):
    out = paired_summary(run, n_boot=50).set_index("model")
    assert out.loc["B2_recal", "diff_brier_20"] == 0
    assert out.loc["B0_km", "diff_brier_20"] > 0
    lo, hi = out.loc["B0_km", ["diff_brier_20_lo", "diff_brier_20_hi"]]
    assert lo <= out.loc["B0_km", "diff_brier_20"] <= hi
    assert out.loc["B0_km", "design_effect_paired"] > 0
    assert np.isnan(out.loc["B2_recal"].get("design_effect_paired", np.nan))


def test_student_t_df_recovered():
    z = np.random.default_rng(0).standard_t(4, 100_000) * 1.7
    assert fit_student_t_df(z) == pytest.approx(4, abs=0.3)


def test_t_table_has_fatter_tails_than_gaussian():
    gauss = simulate_drawdown_table(H, n_paths=200_000)
    fat = simulate_drawdown_table(H, n_paths=200_000, df=3, z_max=40)
    assert fat(np.array([8.0]), 1)[0] > gauss(np.array([8.0]), 1)[0]


def test_append_trials_numbers_rows(tmp_path):
    path = tmp_path / "trials.csv"
    row = {
        "phase": 5,
        "event": "E1",
        "model": "B0",
        "period": "dev",
        "setting": {},
        "brier_20": 0.1,
        "diff_vs_b2": 0.0,
        "diff_lo": 0.0,
        "diff_hi": 0.0,
        "metrics": {"x": 1.0},
    }
    append_trials([row, row], "abc", path)
    append_trials([row], "abc", path)
    assert pd.read_csv(path)["trial"].tolist() == [1, 2, 3]


@pytest.mark.skipif(
    not (ev.ROOT / "data" / "derived" / "features.parquet").exists(),
    reason="derived features not built",
)
def test_build_frames_carries_every_feature_by_name():
    from penny_hazard.features import FEATURES
    from penny_hazard.walkforward import build_frames

    frames = build_frames(ev.load_config(), ("development",), with_features=True)
    for frame in frames.values():
        assert set(FEATURES) <= set(frame.columns)
        assert not any(c.endswith(("_x", "_y")) for c in frame.columns)
        assert frame["log_price"].notna().all()
