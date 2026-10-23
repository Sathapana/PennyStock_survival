"""Level 2 models on synthetic data (no real outcome)."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard.features import FEATURES
from penny_hazard.models import (
    CoxFeatures,
    DiscreteHazard,
    Preprocessor,
    adds_value,
    person_period,
    ph_test,
    validation_split,
)

H = 20


def test_preprocessor_uses_train_statistics_only():
    train = pd.DataFrame({"x": np.arange(100.0), "b": [0.0, 1.0] * 50})
    tune = pd.DataFrame({"x": [1e6, np.nan], "b": [1.0, np.nan]})
    prep = Preprocessor(["x"], ["b"]).fit(train)
    out = prep.transform(tune)
    hi = train["x"].quantile(0.99)
    assert out["x"].iloc[0] == pytest.approx((hi - prep.mean["x"]) / prep.std["x"])
    assert out["x"].iloc[1] == pytest.approx(
        (train["x"].median() - prep.mean["x"]) / prep.std["x"]
    )
    assert list(out.columns) == ["x", "b"]  # no missing flags: train had no NaN


def test_person_period_expansion():
    idx, k, y = person_period(np.array([3, 1, 2]), np.array([True, False, True]))
    assert idx.tolist() == [0, 0, 0, 1, 2, 2]
    assert k.tolist() == [1, 2, 3, 1, 1, 2]
    assert y.tolist() == [0, 0, 1, 0, 0, 1]


def synthetic_landmarks(n=30_000, seed=0, beta=0.6):
    """Discrete hazard h(k|x) = sigmoid(-4.5 + beta * x1), 22 feature columns."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    frame["sigma"] = np.exp(rng.normal(-3, 0.3, n))
    frame["market_regime"] = rng.integers(0, 2, n).astype(float)
    frame.loc[rng.uniform(size=n) < 0.05, "dist_ma200"] = np.nan
    x1 = frame["ret_5_z"].to_numpy()
    hazard = 1 / (1 + np.exp(-(-4.5 + beta * x1)))
    u = rng.uniform(size=(n, H))
    hit = u < hazard[:, None]
    event = hit.any(axis=1)
    time = np.where(event, hit.argmax(axis=1) + 1, H)
    censor = rng.uniform(size=n) < 0.05  # some series end early
    cut = rng.integers(1, H, n)
    early = censor & (cut < time)
    frame["time"] = np.where(early, cut, time)
    frame["event"] = event & ~early
    frame["date"] = pd.Timestamp("2018-01-02")
    return frame, hazard


def test_discrete_hazard_recovers_hazard():
    frame, hazard = synthetic_landmarks()
    model = DiscreteHazard(H, compute_se=True).fit(frame)
    f = model.predict(frame.iloc[:2000])
    expected = 1 - (1 - hazard[:2000, None]) ** np.arange(1, H + 1)
    assert np.abs(f - expected).mean() < 0.01
    summary = model.summary().set_index("term")
    assert summary.loc["ret_5_z", "coef"] == pytest.approx(0.6, abs=0.06)
    assert summary.loc["ret_5_z", "se"] > 0
    assert abs(summary.loc["clv", "z"]) < 4  # a noise feature
    assert np.all(np.diff(f, axis=1) >= 0)


def test_cox_recovers_direction_and_predicts_curves():
    frame, _ = synthetic_landmarks(n=10_000)
    model = CoxFeatures(H).fit(frame)
    summary = model.summary().set_index("term")
    assert summary.loc["ret_5_z", "coef"] == pytest.approx(0.6, abs=0.08)
    f = model.predict(frame.iloc[:100])
    assert f.shape == (100, H) and np.all(np.diff(f, axis=1) >= -1e-12)
    table = ph_test(model)
    assert set(table.columns) == {"term", "test_statistic", "p"}
    strat = CoxFeatures(H, stratify_sigma=True).fit(frame)
    assert strat.predict(frame.iloc[:100]).shape == (100, H)


def test_stratified_cox_keeps_row_order():
    frame, _ = synthetic_landmarks(n=10_000)
    frame.index += 1000  # walk-forward folds keep the frame's index
    model = CoxFeatures(H, stratify_sigma=True).fit(frame)
    rows = frame.iloc[:2000]
    f = model.predict(rows)[:, -1]
    assert np.corrcoef(f, rows["ret_5_z"])[0, 1] > 0.5
    one = np.vstack([model.predict(rows.iloc[[i]])[0] for i in range(5)])
    np.testing.assert_allclose(model.predict(rows.iloc[:5]), one)


def test_adds_value_rule():
    base = {"diff_brier_20_hi": -0.0001, "slope": 1.1}
    assert adds_value(pd.Series(base))
    assert not adds_value(pd.Series(base | {"diff_brier_20_hi": 0.0001}))
    assert not adds_value(pd.Series(base | {"slope": 1.3}))
    assert not adds_value(pd.Series(base | {"slope": np.nan}))


def test_validation_split_applies_embargo():
    from penny_hazard import events as ev

    calendar = pd.DatetimeIndex(
        pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"]
    )
    days = calendar[(calendar >= "2022-12-01") & (calendar <= "2023-03-01")]
    frame = pd.DataFrame(
        {
            "date": days,
            "period": np.where(days < "2023-01-01", "development", "validation"),
        }
    )
    config = {
        "splits": {"validation": ["2023-01-01", "2024-12-31"], "embargo_bars": 20}
    }
    [(_, train, test)] = validation_split(frame, config)
    first = calendar[calendar.searchsorted(pd.Timestamp("2023-01-01")) + 20]
    assert frame.loc[test, "date"].min() == first
    assert (frame.loc[train, "date"] < "2023-01-01").all()
