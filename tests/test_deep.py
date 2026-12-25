"""Phase 7 deep learning runner on a synthetic bundle (no real outcome): every step from
probe to validate, the run-once guards, checksums, saved models and the trial import."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from test_models import synthetic_landmarks

from penny_hazard import deep, phase7
from penny_hazard import events as ev
from penny_hazard.flex import WTTE, EfronIndex, efron_nll
from penny_hazard.sequences import CHANNELS, WINDOW

H = 20
SMALL_GRIDS = {
    "deepsurv": [{"layers": 1, "width": 4, "dropout": 0.1}],
    "wtte": [{"hidden": 4}, {"hidden": 6}],
}


def synthetic_part(start: str, end: str, period: str, n: int, seed: int):
    """Landmark frame with the bundle's columns; the outcome depends on ret_5_z only."""
    frame, _ = synthetic_landmarks(n=n, seed=seed, beta=1.0)
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    frame["date"] = np.sort(rng.choice(days, n))
    frame["series"] = [f"{period}{i}" for i in range(n)]
    frame["window_end"] = frame["date"] + pd.Timedelta(days=28)
    frame = frame[frame["window_end"] <= pd.Timestamp(end)].reset_index(drop=True)
    noise = lambda: rng.normal(0, 0.3, len(frame))
    log_var = 2 * np.log(frame["sigma"])
    for name in ("log_rv1", "log_rv5", "log_rv22"):
        frame[name] = log_var + noise()
    frame["ewma_sigma"] = frame["sigma"]
    frame["fwd_var"] = np.exp(log_var + noise())
    frame["threshold"] = 2.0 * frame["sigma"] * np.sqrt(H)
    frame["period"] = period
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    return frame


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The four Colab steps on a synthetic bundle, on the CPU."""
    root = tmp_path_factory.mktemp("deep")
    bundle, out, models = root / "bundle", root / "out", root / "models"
    for folder in (bundle, out):
        folder.mkdir()
    parts = {
        "dev": synthetic_part("2016-06-01", "2022-12-30", "development", 6000, 1),
        "val": synthetic_part("2023-02-01", "2024-12-31", "validation", 1500, 2),
    }
    dates = parts["dev"]["date"]
    parts["dev"]["tune"] = np.select(
        [parts["dev"]["window_end"] < "2021-01-01", dates >= "2021-02-01"],
        ["train", "test"],
        default="none",
    )
    files, sequences = {}, {}
    for part, frame in parts.items():
        for label in ("E1", "E2"):
            path = bundle / f"{part}_{label}.parquet"
            frame.to_parquet(path, index=False)
            files[path.name] = {"sha256": deep.sha256(path)}
        rng = np.random.default_rng(5)
        x = rng.normal(size=(len(frame), WINDOW, len(CHANNELS))).astype(np.float32)
        np.save(bundle / f"seq_{part}_x.npy", x)
        keys = frame[["series", "date"]].assign(log_sigma=np.log(frame["sigma"]))
        keys.to_parquet(bundle / f"seq_{part}_keys.parquet", index=False)
        for name in (f"seq_{part}_x.npy", f"seq_{part}_keys.parquet"):
            sequences[name] = {"sha256": deep.sha256(bundle / name)}
    deep.write_json(bundle / "bundle.json", {"files": files})
    deep.write_json(bundle / "bundle_seq.json", {"files": sequences})

    patch = pytest.MonkeyPatch()
    patch.setenv("PENNY_BUNDLE", str(bundle))
    patch.setenv("PENNY_DEEP_OUT", str(out))
    patch.setenv("PENNY_DEEP_MODELS", str(models))
    patch.setattr(phase7, "GRIDS", {**phase7.GRIDS, **SMALL_GRIDS})
    patch.setattr(phase7, "MAX_ITER", {"deepsurv": 30, "wtte": 2})
    made = phase7.make

    def short(kind, horizon, params, store, seed=0, fixed=None):
        model = made(kind, horizon, params, store, seed, fixed)
        if kind == "deepsurv":
            model.max_steps, model.lr = 30, 1e-2
        else:
            model.max_epochs, model.checkpoint_dir = 2, None
        return model

    patch.setattr(phase7, "make", short)
    config = ev.load_config()
    for step in ("probe", "tune", "develop", "validate"):
        deep.STEPS[step](config, "test-commit")
    yield {"bundle": bundle, "out": out, "models": models, "config": config, **parts}
    patch.undo()


def test_steps_write_results_and_log_every_trial(ran):
    out = ran["out"]
    probe = json.loads((out / "probe.json").read_text())
    for label in ("E1", "E2"):
        for kind in deep.KINDS:
            assert probe["events"][label][kind]["same_seed_max_gap"] == 0
    assert "brier" not in json.dumps(probe)  # the probe scores nothing
    tuning = pd.read_csv(out / "tuning.csv")
    assert len(tuning) == 6 and tuning["brier_20"].between(0, 1).all()
    for step in ("develop", "validation"):
        summary = pd.read_csv(out / f"{step}_summary.csv")
        assert list(summary["model"].unique()) == [
            "B2_recal",
            "L2_cox_strat",
            "L2_dth",
            "L4_deepsurv",
            "L4_wtte",
        ]
    trials = pd.read_csv(out / "trials_log.csv")
    assert len(trials) == 6 + 4 + 4  # tuning fits, then 2 models x 2 events, twice
    assert (trials["phase"] == 7).all() and trials["trial"].is_monotonic_increasing


@pytest.mark.parametrize("step", ["probe", "tune", "develop", "validate"])
def test_each_step_runs_once(ran, step):
    with pytest.raises(SystemExit, match="already been run"):
        deep.STEPS[step](ran["config"], "test-commit")


def test_inputs_are_checksummed(ran, monkeypatch, tmp_path):
    for path in ran["bundle"].iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with open(tmp_path / "seq_dev_x.npy", "r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x01")
    monkeypatch.setenv("PENNY_BUNDLE", str(tmp_path))
    with pytest.raises(ValueError, match="checksum mismatch"):
        deep.load_store(("dev",))


def test_saved_models_reproduce_the_validation_predictions(ran):
    manifest = json.loads((ran["models"] / "manifest.json").read_text())["files"]
    store = deep.load_store(deep.PARTS)
    val = ran["val"]
    for label in ("E1", "E2"):
        saved = np.load(ran["models"] / f"validation_pred_{label}.npz")
        for name in ("L4_deepsurv", "L4_wtte"):
            members = []
            for seed in phase7.SEEDS:
                path = ran["models"] / f"{name}_{label}_seed{seed}.pt"
                assert deep.sha256(path) == manifest[path.name]["sha256"]
                members.append(deep.load_member(path, store).predict(val))
            np.testing.assert_allclose(np.mean(members, axis=0), saved[name], atol=1e-6)


def test_import_trials_renumbers_and_refuses_a_second_time(ran, tmp_path):
    source, main = ran["out"] / "trials_log.csv", tmp_path / "main.csv"
    pd.read_csv(source).head(3).assign(run_at="2026-10-23").to_csv(main, index=False)
    n = deep.import_trials(source, main)
    log = pd.read_csv(main)
    assert n == 14 and log["trial"].tolist() == list(range(1, 18))
    with pytest.raises(SystemExit, match="already in the main log"):
        deep.import_trials(source, main)


def test_efron_loss_equals_a_direct_sum():
    """The matrix-product risk sets equal risk sets counted one event at a time."""
    rng = np.random.default_rng(0)
    n = 300
    time, event = rng.integers(1, H + 1, n), rng.uniform(size=n) < 0.4
    strata, eta = rng.integers(0, 3, n), rng.normal(size=n)
    total = 0.0
    for s in range(3):
        for k in range(1, H + 1):
            dead = (strata == s) & (time == k) & event
            risk = np.exp(eta[(strata == s) & (time >= k)]).sum()
            for rank in range(dead.sum()):
                share = rank / dead.sum() * np.exp(eta[dead]).sum()
                total -= np.log(risk - share)
            total += eta[dead].sum()
    loss = efron_nll(torch.as_tensor(eta), EfronIndex(time, event, strata, 3, H))
    assert float(loss) == pytest.approx(-total / event.sum(), rel=1e-10)


def test_wtte_keeps_alpha0_for_reloading(ran):
    frame = ran["val"]
    model = WTTE(H, deep.load_store(("val",)), hidden=4, epochs=1, checkpoint_dir=None)
    model.fit(frame)
    assert model.alpha0 == pytest.approx(frame["time"].mean())
