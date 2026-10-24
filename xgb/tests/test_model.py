"""Discrete-time XGBoost on synthetic data, CPU (APPROACHES.md section 9.6; no outcome)."""

import json

import numpy as np
import pandas as pd
import pytest
from penny_xgb import data
from penny_xgb.model import FIXED, GRID, INPUTS, DiscreteTimeXGB, person_period_matrix

from penny_hazard.evaluate import brier_ipcw, censoring_km
from penny_hazard.features import FEATURES
from penny_hazard.models import DiscreteHazard, person_period

H = 20


def landmarks(n: int, seed: int, logit) -> pd.DataFrame:
    """22-feature frame whose discrete hazard is sigmoid(logit(frame))."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    frame["sigma"] = np.exp(rng.normal(-3, 0.3, n))
    frame["market_regime"] = rng.integers(0, 2, n).astype(float)
    frame.loc[rng.uniform(size=n) < 0.05, "dist_ma200"] = np.nan
    hazard = 1 / (1 + np.exp(-np.asarray(logit(frame))))
    hit = rng.uniform(size=(n, H)) < hazard[:, None]
    event = hit.any(axis=1)
    frame["time"] = np.where(event, hit.argmax(axis=1) + 1, H)
    frame["event"] = event
    return frame


def linear(f):
    return -4.0 + 0.6 * f["ret_5_z"]


def brier20(model, train, test) -> float:
    g = censoring_km(train["time"], train["event"], horizon=H)
    s20 = 1 - model.predict(test)[:, -1]
    return brier_ipcw(
        test["time"].to_numpy(), test["event"].to_numpy(), s20, H, g=g, horizon=H
    )


def test_protocol_constants():
    assert INPUTS == [*FEATURES, "k"]
    assert GRID == [
        {"max_depth": 3, "min_child_weight": 100},
        {"max_depth": 3, "min_child_weight": 20},
        {"max_depth": 6, "min_child_weight": 100},
        {"max_depth": 6, "min_child_weight": 20},
    ]
    assert FIXED["learning_rate"] == 0.05 and FIXED["tree_method"] == "hist"
    assert FIXED["subsample"] == FIXED["colsample_bytree"] == 0.8


def test_person_period_matrix_matches_level2():
    frame = landmarks(500, 1, linear)
    x, y = person_period_matrix(frame)
    idx, k, y2 = person_period(frame["time"].to_numpy(), frame["event"].to_numpy())
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(x[:, -1], k)
    np.testing.assert_array_equal(x[:, :-1], frame[FEATURES].to_numpy(np.float32)[idx])


def test_contract_row_order_and_monotone():
    train = landmarks(4000, 2, linear)
    train.index += 1000
    model = DiscreteTimeXGB(H, rounds=50).fit(train)
    rows = train.iloc[:6].set_axis(range(50, 56))
    batch = model.predict(rows)
    single = np.vstack([model.predict(rows.iloc[[i]]) for i in range(6)])
    np.testing.assert_allclose(batch, single, rtol=1e-6)
    full = model.predict(train)
    assert full.shape == (len(train), H)
    assert np.all((full >= 0) & (full <= 1)) and np.all(np.diff(full, axis=1) >= 0)


def test_beats_level2_on_an_interaction():
    def interaction(f):
        return -4.0 + 1.5 * f["ret_5_z"] * f["clv"]

    train, test = landmarks(15_000, 3, interaction), landmarks(6_000, 4, interaction)
    xgb_model = DiscreteTimeXGB(H, max_depth=3, min_child_weight=20, rounds=300).fit(
        train
    )
    level2 = DiscreteHazard(H).fit(train)
    assert brier20(xgb_model, train, test) < brier20(level2, train, test) - 0.002


def test_early_stopping_fixes_rounds():
    train, monitor = landmarks(5000, 5, linear), landmarks(2000, 6, linear)
    stopped = DiscreteTimeXGB(H, max_rounds=400, early_stopping=20).fit(
        train, monitor=monitor
    )
    assert 1 <= stopped.best_rounds <= 400
    fixed = DiscreteTimeXGB(H, rounds=stopped.best_rounds).fit(train)
    np.testing.assert_allclose(
        stopped.predict(monitor), fixed.predict(monitor), rtol=1e-6
    )


def test_same_seed_same_predictions_cpu():
    train = landmarks(3000, 7, linear)
    a = DiscreteTimeXGB(H, rounds=40, seed=3).fit(train).predict(train.iloc[:100])
    b = DiscreteTimeXGB(H, rounds=40, seed=3).fit(train).predict(train.iloc[:100])
    np.testing.assert_array_equal(a, b)


def test_saved_models_reload(tmp_path, monkeypatch):
    from penny_xgb import run

    train = landmarks(3000, 8, linear)
    members = [DiscreteTimeXGB(H, rounds=30, seed=s).fit(train) for s in (0, 1)]
    manifest = {"horizon": H, "versions": run.versions(), "files": {}}
    for seed, member in enumerate(members):
        path = tmp_path / f"X1_xgb_dth_E1_seed{seed}.ubj"
        member.booster.save_model(path)
        manifest["files"][path.name] = {
            "kind": "booster",
            "model": "X1_xgb_dth",
            "event": "E1",
            "seed": seed,
            "rounds": 30,
            "sha256": data.sha256(path),
        }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = run.load_models(tmp_path, device="cpu")[("E1", "X1_xgb_dth")]
    assert all(m.params["device"] == "cpu" for m in loaded.members)
    config = json.loads(loaded.members[0].booster.save_config())
    assert config["learner"]["generic_param"]["device"] == "cpu"
    expected = np.mean([m.predict(train.iloc[:50]) for m in members], axis=0)
    np.testing.assert_array_equal(
        loaded.predict(train.iloc[:50]), expected
    )  # same device
    (tmp_path / "X1_xgb_dth_E1_seed0.ubj").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        run.load_models(tmp_path)


def test_prefitted_models_evaluate_as_fitted():
    from penny_xgb import run

    from penny_hazard.walkforward import walk_forward

    frame = landmarks(6000, 10, linear)
    days = pd.to_timedelta(np.arange(6000) % 300, unit="D")
    frame["date"] = pd.Timestamp("2020-01-02") + days
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    train = np.arange(6000) < 4000
    splits = [("held", train, ~train)]
    fresh = walk_forward(
        frame, [DiscreteTimeXGB(H, rounds=30), DiscreteHazard(H)], H, splits=splits
    )
    fitted = [
        DiscreteTimeXGB(H, rounds=30).fit(frame[train]),
        DiscreteHazard(H).fit(frame[train]),
    ]
    reused = walk_forward(frame, [run.Prefitted(m) for m in fitted], H, splits=splits)
    for name in fresh["brier"]:
        np.testing.assert_array_equal(reused["brier"][name], fresh["brier"][name])


def test_bundle_record_file(tmp_path):
    frame = landmarks(50, 11, linear)
    path = tmp_path / "test_a_E1.parquet"
    frame.to_parquet(path, index=False)
    record = {"files": {path.name: {"sha256": data.sha256(path)}}}
    (tmp_path / "bundle_test_a.json").write_text(json.dumps(record), encoding="utf-8")
    loaded = data.load_bundle("test_a_E1", tmp_path, record_file="bundle_test_a.json")
    pd.testing.assert_frame_equal(loaded, frame)
    with pytest.raises(FileNotFoundError):
        data.load_bundle("test_a_E1", tmp_path)  # not in the Phase 7 bundle.json


def test_bundle_checksum(tmp_path):
    frame = landmarks(100, 9, linear)
    path = tmp_path / "dev_E1.parquet"
    frame.to_parquet(path, index=False)
    record = {"files": {path.name: {"sha256": data.sha256(path), "rows": len(frame)}}}
    (tmp_path / "bundle.json").write_text(json.dumps(record), encoding="utf-8")
    pd.testing.assert_frame_equal(data.load_bundle("dev_E1", tmp_path), frame)
    frame.iloc[:50].to_parquet(path, index=False)
    with pytest.raises(ValueError):
        data.load_bundle("dev_E1", tmp_path)
