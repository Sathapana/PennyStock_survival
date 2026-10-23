"""Phase 7 models on synthetic data (APPROACHES.md section 4; no real outcome)."""

import numpy as np
import pandas as pd
import pytest
import torch
from test_models import synthetic_landmarks

from penny_hazard.evaluate import brier_ipcw, censoring_km
from penny_hazard.flex import (
    WTTE,
    DeepSurv,
    EfronIndex,
    RandomSurvivalForestModel,
    SeedEnsemble,
    SimulatedCrash,
    breslow,
    efron_nll,
    weibull_nll,
)
from penny_hazard.models import CoxFeatures
from penny_hazard.sequences import WINDOW, SequenceStore

H = 20


def brier20(model, train, test):
    g = censoring_km(train["time"], train["event"], horizon=H)
    s20 = 1 - model.predict(test)[:, -1]
    return brier_ipcw(
        test["time"].to_numpy(), test["event"].to_numpy(), s20, H, g=g, horizon=H
    )


def landmarks_with_hazard(logit, n, seed):
    """22-feature frame whose discrete hazard is sigmoid(logit(frame))."""
    frame, _ = synthetic_landmarks(n=n, seed=seed, beta=0.0)
    rng = np.random.default_rng(seed + 100)
    hazard = 1 / (1 + np.exp(-np.asarray(logit(frame))))
    hit = rng.uniform(size=(n, H)) < hazard[:, None]
    event = hit.any(axis=1)
    frame["time"] = np.where(event, hit.argmax(axis=1) + 1, H)
    frame["event"] = event
    return frame


# --------------------------------------------------------------------------- contract


def check_contract(model, frame):
    batch = model.predict(frame.iloc[:6])
    single = np.vstack([model.predict(frame.iloc[[i]]) for i in range(6)])
    np.testing.assert_allclose(batch, single, rtol=1e-5, atol=1e-6)
    assert batch.shape == (6, H)
    full = model.predict(frame)
    assert np.all((full >= 0) & (full <= 1)) and np.all(np.diff(full, axis=1) >= 0)


def test_rsf_contract_and_interaction():
    logit = lambda f: -4.0 + 1.5 * f["ret_5_z"] * f["clv"]
    train = landmarks_with_hazard(logit, 8_000, 1)
    test = landmarks_with_hazard(logit, 3_000, 2)
    train.index += 500  # walk-forward frames keep their index
    rsf = RandomSurvivalForestModel(H, min_samples_leaf=50, n_estimators=50).fit(train)
    check_contract(rsf, test.set_axis(test.index + 7))
    cox = CoxFeatures(H).fit(train)
    assert brier20(rsf, train, test) < brier20(cox, train, test) - 0.002


def test_extra_trees_variant_contract():
    frame, _ = synthetic_landmarks(n=4000, seed=12)
    extra = RandomSurvivalForestModel(
        H, n_estimators=30, min_samples_leaf=50, estimator="extra"
    ).fit(frame)
    assert extra.name == "L3_extra"
    assert type(extra.model).__name__ == "ExtraSurvivalTrees"
    check_contract(extra, frame.iloc[:300].set_axis(frame.index[:300] + 9))
    with pytest.raises(ValueError):
        RandomSurvivalForestModel(H, estimator="gbm")


def test_rsf_subsample_is_capped():
    frame, _ = synthetic_landmarks(n=3000)
    rsf = RandomSurvivalForestModel(H, n_estimators=10, max_rows=1000).fit(frame)
    assert rsf.n_train == 1000
    assert rsf.model.n_features_in_ == len(rsf.columns)


# --------------------------------------------------------------------------- DeepSurv


def linear_fit(x, time, event, strata, n_strata):
    """Minimize the Efron loss for a linear score with LBFGS (float64)."""
    index = EfronIndex(time, event, strata, n_strata, H)
    xt = torch.as_tensor(x, dtype=torch.float64)
    beta = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [beta], max_iter=500, tolerance_grad=1e-12, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = efron_nll(xt @ beta, index)
        loss.backward()
        return loss

    opt.step(closure)
    return beta.detach().numpy()


@pytest.mark.parametrize("stratified", [False, True])
def test_efron_loss_matches_lifelines(stratified):
    from lifelines import CoxPHFitter

    frame, _ = synthetic_landmarks(n=6000, seed=3)
    cols = ["ret_5_z", "clv", "gap"]
    strata = (
        np.digitize(frame["sigma"], frame["sigma"].quantile([1 / 3, 2 / 3]))
        if stratified
        else np.zeros(len(frame), int)
    )
    data = frame[cols].assign(T=frame["time"], E=frame["event"])
    if stratified:
        data["s"] = strata
    cph = CoxPHFitter().fit(data, "T", "E", strata=["s"] if stratified else None)
    beta = linear_fit(
        frame[cols].to_numpy(),
        frame["time"],
        frame["event"],
        strata,
        3 if stratified else 1,
    )
    np.testing.assert_allclose(beta, cph.params_[cols].to_numpy(), atol=1e-3)
    # Breslow baseline + linear score reproduces lifelines' survival curves
    eta = frame[cols].to_numpy() @ cph.params_[cols].to_numpy()
    h0 = breslow(eta, frame["time"], frame["event"], strata, 3 if stratified else 1, H)
    ours = np.exp(-h0[strata] * np.exp(eta)[:, None])[:200]
    theirs = cph.predict_survival_function(data.iloc[:200], times=np.arange(1, H + 1))
    theirs = theirs[data.index[:200]].to_numpy().T
    np.testing.assert_allclose(ours, theirs, atol=1e-3)


def test_deepsurv_learns_nonlinear_hazard():
    logit = lambda f: -4.2 + 0.9 * f["ret_5_z"] ** 2
    train = landmarks_with_hazard(logit, 15_000, 4)
    test = landmarks_with_hazard(logit, 6_000, 5)
    kw = {"steps": 400, "lr": 1e-2, "weight_decay": 0.0}
    deep = DeepSurv(H, layers=1, width=32, dropout=0.1, **kw).fit(train)
    linear = DeepSurv(H, layers=0, **kw).fit(train)
    check_contract(deep, test.set_axis(test.index + 3))
    assert brier20(deep, train, test) < brier20(linear, train, test) - 0.003


def test_deepsurv_early_stopping_and_reproducibility():
    frame, _ = synthetic_landmarks(n=6000, seed=6)
    train, monitor = frame.iloc[:4000], frame.iloc[4000:]
    a = DeepSurv(H, max_steps=200, patience=10, lr=1e-2).fit(train, monitor=monitor)
    b = DeepSurv(H, max_steps=200, patience=10, lr=1e-2).fit(train, monitor=monitor)
    assert 1 <= a.best_steps <= 200 and len(a.trace) >= a.best_steps
    np.testing.assert_array_equal(a.predict(monitor), b.predict(monitor))
    fixed = DeepSurv(H, steps=a.best_steps, lr=1e-2).fit(train)
    assert fixed.best_steps == a.best_steps


# --------------------------------------------------------------------------- WTTE-RNN


def test_weibull_likelihood_by_hand():
    alpha, beta = torch.tensor([7.0, 7.0]), torch.tensor([1.3, 1.3])
    time, event = torch.tensor([3, 3]), torch.tensor([True, False])
    s = lambda k: np.exp(-((k / 7.0) ** 1.3))
    expected = -(np.log(s(2) - s(3)) + np.log(s(3))) / 2
    assert float(weibull_nll(alpha, beta, time, event)) == pytest.approx(
        expected, rel=1e-5
    )
    # P(T = k) over k = 1..K sums to 1 - S(K): one event per k, so the mean nll is
    # minus the mean log-probability
    k = torch.arange(1, 3001)
    a = torch.full((3000,), 5.0, dtype=torch.float64)
    b = torch.full((3000,), 0.8, dtype=torch.float64)
    probs = np.array(
        [
            float(
                torch.exp(
                    -weibull_nll(
                        a[i : i + 1], b[i : i + 1], k[i : i + 1], torch.tensor([True])
                    )
                )
            )
            for i in range(3000)
        ]
    )
    assert probs.sum() == pytest.approx(1 - np.exp(-((3000 / 5.0) ** 0.8)), abs=1e-6)


def wtte_data(n=4000, seed=7):
    """Sequences whose last return sets alpha (30 if positive else 8), beta = 1.5."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, WINDOW, 6)).astype(np.float32)
    sign = rng.choice([-1.0, 1.0], n)
    x[:, -1, 0] = 2 * sign
    alpha = np.where(sign > 0, 30.0, 8.0)
    surv = lambda k: np.exp(-((k / alpha[:, None]) ** 1.5))
    u = rng.uniform(size=n)
    s = surv(np.arange(0, H + 1))  # S(0..H)
    t = (s[:, 1:] < u[:, None]).argmax(axis=1) + 1
    event = (s[:, 1:] < u[:, None]).any(axis=1)
    frame = pd.DataFrame(
        {
            "series": [f"S{i}" for i in range(n)],
            "date": pd.Timestamp("2020-01-02"),
            "sigma": 0.05,
            "time": np.where(event, t, H),
            "event": event,
        }
    )
    store = SequenceStore(
        pd.MultiIndex.from_frame(frame[["series", "date"]]),
        x,
        np.log(frame["sigma"].to_numpy()),
    )
    return frame, store, alpha


def test_wtte_recovers_weibull_parameters():
    frame, store, alpha = wtte_data()
    model = WTTE(
        H, store, hidden=8, epochs=40, lr=1e-2, batch=256, checkpoint_dir=None
    ).fit(frame)
    a_hat, b_hat = model.weibull(frame)
    for truth in (8.0, 30.0):
        assert np.median(a_hat[alpha == truth]) == pytest.approx(truth, rel=0.3)
    assert np.median(b_hat) == pytest.approx(1.5, rel=0.3)
    check_contract(model, frame.set_axis(frame.index + 11))


def test_wtte_checkpoint_resume_equals_uninterrupted(tmp_path):
    frame, store, _ = wtte_data(n=1500)
    kw = {"hidden": 8, "epochs": 4, "batch": 256, "seed": 3}
    whole = WTTE(H, store, checkpoint_dir=tmp_path / "a", **kw).fit(frame)
    crashed = WTTE(H, store, checkpoint_dir=tmp_path / "b", **kw)
    crashed._stop_after = 2
    with pytest.raises(SimulatedCrash):
        crashed.fit(frame)
    assert len(list((tmp_path / "b").glob("*.pt"))) == 1
    resumed = WTTE(H, store, checkpoint_dir=tmp_path / "b", **kw).fit(frame)
    np.testing.assert_array_equal(whole.predict(frame), resumed.predict(frame))
    assert not list((tmp_path / "b").glob("*.pt"))  # removed once the fit completes


def test_wtte_early_stopping_and_reproducibility():
    frame, store, _ = wtte_data(n=2000, seed=9)
    train, monitor = frame.iloc[:1500], frame.iloc[1500:]
    kw = {
        "hidden": 8,
        "max_epochs": 6,
        "patience": 2,
        "batch": 256,
        "checkpoint_dir": None,
    }
    a = WTTE(H, store, **kw).fit(train, monitor=monitor)
    b = WTTE(H, store, **kw).fit(train, monitor=monitor)
    assert 1 <= a.best_epochs <= 6
    np.testing.assert_array_equal(a.predict(monitor), b.predict(monitor))


def test_seed_ensemble_averages_members():
    frame, _ = synthetic_landmarks(n=3000, seed=8)
    ens = SeedEnsemble(
        "L4_deepsurv", lambda s: DeepSurv(H, steps=20, seed=s), seeds=(0, 1)
    ).fit(frame)
    expected = np.mean([m.predict(frame.iloc[:50]) for m in ens.members], axis=0)
    np.testing.assert_allclose(ens.predict(frame.iloc[:50]), expected)
    assert not np.allclose(
        ens.members[0].predict(frame.iloc[:50]), ens.members[1].predict(frame.iloc[:50])
    )
