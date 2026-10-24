"""Runners (PennyStock_survival APPROACHES.md section 9), each step run once.

  probe     timing only (no outcome): one fit of the largest configuration for a fixed
            number of rounds on each event's tune-train -> results/probe.json
  tune      grid of section 9.3 on the development inner split (tune-train / tune-test),
            early stopping on tune-test log-loss; lowest IPCW Brier at 20 wins
            -> results/tuning.csv, results/chosen.json, results/shap_importance.csv
  develop   walk-forward 2018-2022 with the chosen settings (3-seed ensemble), next to
            B2 and level 2 -> results/develop_summary.csv
  validate  fit on all development, evaluate on validation once; save every final model
            (boosters in XGBoost's own format, references with joblib), predictions and a
            manifest -> results/validation_summary.csv, $PENNY_XGB_MODELS (default models/)

  export-test-a  local only (needs the main project's data): Test A landmark frames
            with the main project's own split (PROJECT.md 7.4) -> bundle test_a_E1/E2,
            recorded in bundle_test_a.json; results/test_a_inputs.json
  test-a    descriptive only (APPROACHES.md 9.5), once: the SAVED validate-step models (all
            fitted on development; the same fits serve the tests, PROJECT.md 7.4) are
            evaluated on Test A next to B2 and level 2 -> results/test_a_summary.csv

Usage: uv run python -m penny_xgb.run
         {probe, tune, develop, validate, export-test-a, test-a} [--device cuda|cpu]
  (clean trees in this repository and in the PennyStock_survival checkout)
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from penny_xgb.data import RESULTS, ROOT, TRIALS_LOG, load_bundle, provenance, sha256
from penny_xgb.model import GRID, MAX_ROUNDS, DiscreteTimeXGB

SEEDS = (0, 1, 2)
TIE = 1e-5
PROBE_ROUNDS = 200
NAME = DiscreteTimeXGB.name


def models_dir() -> Path:
    return Path(os.environ.get("PENNY_XGB_MODELS", ROOT / "models"))


def versions() -> dict:
    import lifelines
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "xgboost": xgboost.__version__,
        "scikit-learn": sklearn.__version__,
        "lifelines": lifelines.__version__,
    }


def device_info(device: str) -> dict:
    import xgboost

    info = {
        "device": device,
        "xgboost_cuda": bool(xgboost.build_info().get("USE_CUDA")),
    }
    if device == "cuda":
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        info["gpu"] = out.stdout.strip()
    return info


def horizon() -> int:
    from penny_hazard import events as ev

    return ev.load_config()["events"]["horizon"]


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame[frame["tune"] == "train"], frame[frame["tune"] == "test"]


def guard(path: Path) -> None:
    if path.exists():
        raise SystemExit(
            f"{path.name} exists: this step has already been run (run once)"
        )


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8")


def log(rows: list[dict], commits: dict) -> None:
    from penny_hazard.walkforward import append_trials

    append_trials(rows, commits["extension_commit"], path=TRIALS_LOG)


def ensemble(h: int, choice: dict, device: str):
    from penny_hazard.flex import SeedEnsemble

    return SeedEnsemble(
        NAME,
        lambda seed: DiscreteTimeXGB(
            h, **choice["params"], rounds=choice["rounds"], seed=seed, device=device
        ),
        SEEDS,
    )


# --------------------------------------------------------------------------- steps


def run_probe(device: str) -> None:
    from penny_hazard.walkforward import EVENTS, folds

    h, commits = horizon(), provenance()
    out = {**commits, **device_info(device), "rounds": PROBE_ROUNDS, "events": {}}
    for label in EVENTS:
        frame = load_bundle(f"dev_{label}")
        tr, te = split(frame)
        fold_rows = sum(int(train.sum()) for _, train, _ in folds(frame))
        model = DiscreteTimeXGB(h, **GRID[-1], rounds=PROBE_ROUNDS, device=device)
        start = time.perf_counter()
        model.fit(tr)
        per_round = (time.perf_counter() - start) / PROBE_ROUNDS
        start = time.perf_counter()
        model.predict(te.iloc[:20_000])
        predict_s = time.perf_counter() - start
        # upper bounds: every fit runs the maximum rounds
        tune = len(GRID) * MAX_ROUNDS * per_round * (1 + len(te) / len(tr))
        # cost per round grows with the training rows: scale from tune-train
        develop = len(SEEDS) * MAX_ROUNDS * per_round * fold_rows / len(tr)
        validate = len(SEEDS) * MAX_ROUNDS * per_round * len(frame) / len(tr)
        out["events"][label] = {
            "tune_train_landmarks": len(tr),
            "seconds_per_round": per_round,
            "predict_seconds_20000_landmarks": predict_s,
            "upper_bound_hours": {
                "tune": tune / 3600,
                "develop": develop / 3600,
                "validate": validate / 3600,
            },
        }
        print(
            label, json.dumps(out["events"][label], indent=2, default=float), flush=True
        )
    write_json(RESULTS / "probe.json", out)


def run_tune(device: str) -> None:
    from penny_hazard import phase7
    from penny_hazard.walkforward import EVENTS

    guard(RESULTS / "chosen.json")
    h, commits = horizon(), provenance()
    rows, chosen, shap, trials = [], {}, [], []
    for label in EVENTS:
        tr, te = split(load_bundle(f"dev_{label}"))
        fitted = []
        for i, params in enumerate(GRID):
            start = time.perf_counter()
            model = DiscreteTimeXGB(h, **params, device=device).fit(tr, monitor=te)
            brier = phase7.brier_20(model, tr, te, h)
            seconds = time.perf_counter() - start
            row = {
                "event": label,
                "model": NAME,
                "config": i,
                "params": json.dumps(params),
                "rounds": model.best_rounds,
                "brier_20": brier,
                "seconds": seconds,
            }
            rows.append(row)
            fitted.append(model)
            print(json.dumps(row), flush=True)
            trials.append(
                {
                    "phase": "X1",
                    "event": label,
                    "model": NAME,
                    "period": "tune_2021_2022",
                    "setting": {
                        "params": params,
                        "rounds": model.best_rounds,
                        **commits,
                        **device_info(device),
                    },
                    "brier_20": brier,
                    "diff_vs_b2": None,
                    "diff_lo": None,
                    "diff_hi": None,
                    "metrics": {"seconds": seconds, "config": i},
                }
            )
        event_rows = [r for r in rows if r["event"] == label]
        best = min(r["brier_20"] for r in event_rows)
        pick = next(r for r in event_rows if r["brier_20"] <= best + TIE)
        chosen[label] = {
            "params": json.loads(pick["params"]),
            "rounds": pick["rounds"],
            "config": pick["config"],
            "tune_brier_20": pick["brier_20"],
        }
        sample = te.sample(min(20_000, len(te)), random_state=0)
        contrib = fitted[pick["config"]].contributions(sample)
        shap.append(
            contrib.drop(columns="bias")
            .abs()
            .mean()
            .rename("mean_abs_contribution")
            .sort_values(ascending=False)
            .rename_axis("input")
            .reset_index()
            .assign(event=label)
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "tuning.csv", index=False)
    pd.concat(shap).to_csv(RESULTS / "shap_importance.csv", index=False)
    write_json(RESULTS / "chosen.json", {**commits, "chosen": chosen})
    log(trials, commits)
    print(json.dumps(chosen, indent=2))


def load_chosen() -> dict:
    path = RESULTS / "chosen.json"
    if not path.exists():
        raise SystemExit("run `python -m penny_xgb.run tune` first")
    return json.loads(path.read_text(encoding="utf-8"))["chosen"]


def reference_and_extension(label: str, h: int, choice: dict, device: str) -> list:
    from penny_hazard import phase7
    from penny_hazard.models import load_ph_decision

    stratify = load_ph_decision()["events"][label]["stratify_sigma"]
    return [
        phase7.b2_recal(h),
        *phase7.level2_models(h, stratify),
        ensemble(h, choice, device),
    ]


def summarize(run: dict, h: int, label: str) -> pd.DataFrame:
    from penny_hazard import phase7

    return phase7.compare(run, h, label, phase7.selected_level2()[label])


def trials_for(summary: pd.DataFrame, period: str, setting: dict) -> list[dict]:
    from penny_hazard.models import trial_rows

    return trial_rows(summary[summary["model"] == NAME], period, setting, phase="X1")


COLUMNS = [
    "event",
    "model",
    "brier_20",
    "diff_brier_20",
    "diff_brier_20_lo",
    "diff_brier_20_hi",
    "diff_l2_brier_20",
    "diff_l2_brier_20_lo",
    "diff_l2_brier_20_hi",
    "slope",
    "adds_value_vs_b2",
    "beats_level2",
]


def run_develop(device: str) -> None:
    from penny_hazard.walkforward import EVENTS, walk_forward

    guard(RESULTS / "develop_summary.csv")
    h, commits, chosen = horizon(), provenance(), load_chosen()
    summaries = []
    for label in EVENTS:
        frame = load_bundle(f"dev_{label}")
        models = reference_and_extension(label, h, chosen[label], device)
        run = walk_forward(frame, models, h)
        summaries.append(summarize(run, h, label))
        print(label, "done", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(RESULTS / "develop_summary.csv", index=False)
    setting = {"chosen": chosen, "seeds": list(SEEDS), **commits, **device_info(device)}
    log(trials_for(summary, "development_walk_forward_2018_2022", setting), commits)
    print(summary[COLUMNS].round(5).to_string(index=False))


def run_validate(device: str) -> None:
    import joblib

    from penny_hazard import phase7
    from penny_hazard.walkforward import EVENTS, walk_forward

    guard(RESULTS / "validation_summary.csv")
    h, commits, chosen = horizon(), provenance(), load_chosen()
    out = models_dir()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        **commits,
        "trained_on": "all development landmarks 2016-2022 (window inside the period)",
        "chosen": chosen,
        "seeds": list(SEEDS),
        "horizon": h,
        "versions": versions(),
        **device_info(device),
        "files": {},
    }

    def record(path: Path, **info) -> None:
        manifest["files"][path.name] = {**info, "sha256": sha256(path)}

    summaries = []
    for label in EVENTS:
        dev, val = load_bundle(f"dev_{label}"), load_bundle(f"val_{label}")
        frame = pd.concat([dev.drop(columns="tune"), val], ignore_index=True)
        train = (frame["period"] == "development").to_numpy()
        test = np.r_[np.zeros(len(dev), dtype=bool), np.ones(len(val), dtype=bool)]
        models = reference_and_extension(label, h, chosen[label], device)
        run = walk_forward(frame, models, h, splits=[("validation", train, test)])
        # save first: fitted models and predictions survive any later failure
        *references, extension = models
        for member, seed in zip(extension.members, SEEDS, strict=True):
            path = out / f"{NAME}_{label}_seed{seed}.ubj"
            member.booster.save_model(path)
            record(
                path,
                kind="booster",
                model=NAME,
                event=label,
                seed=seed,
                rounds=member.best_rounds,
            )
        for model in references:
            path = out / f"{model.name}_{label}.joblib"
            joblib.dump(model, path, compress=3)
            record(path, kind="reference", model=model.name, event=label)
        path = out / f"validation_pred_{label}.npz"
        np.savez_compressed(path, **run["pred"])
        record(path, kind="predictions", event=label)
        path = out / f"validation_keys_{label}.parquet"
        frame.loc[test, ["series", "date"]].reset_index(drop=True).to_parquet(
            path, index=False
        )
        record(path, kind="prediction_keys", event=label)
        write_json(out / "manifest.json", manifest)
        write_json(RESULTS / "models_manifest.json", manifest)
        summaries.append(summarize(run, h, label))
        print(label, "done; models saved to", out, flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(RESULTS / "validation_summary.csv", index=False)
    setting = {"chosen": chosen, "seeds": list(SEEDS), **commits, **device_info(device)}
    log(trials_for(summary, "validation_2023_2024", setting), commits)
    phase7.reproduce_phase6(summary)
    print(summary[COLUMNS].round(5).to_string(index=False))


# --------------------------------------------------------------------------- Test A


TEST_A_RECORD = "bundle_test_a.json"
REFERENCES = ("B2_recal", "L2_cox_strat", "L2_dth")


class Prefitted:
    """A fitted model inside walk_forward: fit is a no-op, so saved models are evaluated
    exactly as fitted (walk_forward still computes G from the training rows)."""

    def __init__(self, model):
        self.model, self.name = model, model.name

    def fit(self, train, g=None):
        return self

    def predict(self, frame):
        return self.model.predict(frame)


def run_export_test_a(device: str) -> None:
    from penny_hazard import events as ev
    from penny_hazard.holdout import test_split
    from penny_hazard.walkforward import build_frames
    from penny_xgb.data import bundle_dir

    commits = provenance()
    directory = bundle_dir()
    if (directory / TEST_A_RECORD).exists():
        raise SystemExit(
            f"{TEST_A_RECORD} exists in {directory}: Test A already exported"
        )
    config = ev.load_config()
    frames = build_frames(config, ("development", "test_a"), with_features=True)
    record = {
        **commits,
        "definition": "PROJECT.md section 7.4 (holdout.test_split)",
        "files": {},
    }
    for label, frame in frames.items():
        [(_, _, test)] = test_split(frame, config, "test_a")
        part = frame[test].reset_index(drop=True)
        path = directory / f"test_a_{label}.parquet"
        part.to_parquet(path, index=False)
        record["files"][path.name] = {
            "sha256": sha256(path),
            "rows": len(part),
            "first_date": str(part["date"].min().date()),
            "last_date": str(part["date"].max().date()),
        }
    write_json(directory / TEST_A_RECORD, record)
    write_json(RESULTS / "test_a_inputs.json", record)
    print(json.dumps(record, indent=2))


def run_test_a(device: str) -> None:
    from penny_hazard.walkforward import EVENTS, walk_forward

    guard(RESULTS / "test_a_summary.csv")
    h, commits = horizon(), provenance()
    # "cuda" means: the training device if a GPU is present, else the CPU (float noise
    # only, at most CROSS_DEVICE_TOLERANCE); "cpu" forces the CPU
    models = load_models(device="cpu" if device == "cpu" else None)
    used = models[("E1", NAME)].members[0].params["device"]
    manifest = json.loads((models_dir() / "manifest.json").read_text(encoding="utf-8"))
    out = models_dir()
    summaries, saved = [], {}
    for label in EVENTS:
        dev = load_bundle(f"dev_{label}").drop(columns="tune")
        test = load_bundle(f"test_a_{label}", record_file=TEST_A_RECORD)
        frame = pd.concat([dev, test], ignore_index=True)
        train = (frame["period"] == "development").to_numpy()
        held = np.r_[np.zeros(len(dev), dtype=bool), np.ones(len(test), dtype=bool)]
        fitted = [Prefitted(models[(label, name)]) for name in (*REFERENCES, NAME)]
        run = walk_forward(frame, fitted, h, splits=[("test_a", train, held)])
        path = out / f"test_a_pred_{label}.npz"
        np.savez_compressed(path, **run["pred"])
        saved[path.name] = sha256(path)
        path = out / f"test_a_keys_{label}.parquet"
        keys = frame.loc[held, ["series", "date"]].reset_index(drop=True)
        keys.to_parquet(path, index=False)
        saved[path.name] = sha256(path)
        summaries.append(summarize(run, h, label))
        print(label, "done", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(RESULTS / "test_a_summary.csv", index=False)
    models_commit = manifest["extension_commit"]
    write_json(
        RESULTS / "test_a_outputs.json",
        {**commits, "models_commit": models_commit, "files": saved},
    )
    setting = {
        "descriptive": True,
        "models": "saved validate-step fits (all development)",
        "models_commit": models_commit,
        **commits,
        **device_info(used),
    }
    log(trials_for(summary, "test_a_2025_2026", setting), commits)
    reproduce_main_test_a(summary)
    print(summary[COLUMNS].round(5).to_string(index=False))


def reproduce_main_test_a(summary: pd.DataFrame) -> None:
    """B2 and level 2 must equal the main project's Test A run (same fits, same rows)."""
    from penny_xgb.data import MAIN

    main = pd.read_csv(MAIN / "results" / "test_a" / "survival_summary.csv")
    merged = summary.merge(
        main[["event", "model", "brier_20"]],
        on=["event", "model"],
        suffixes=("", "_main"),
    )
    gap = (merged["brier_20"] - merged["brier_20_main"]).abs().max()
    print(
        f"reference models vs main Test A: {len(merged)} rows, max |Brier difference| = {gap:.2e}"
    )


# --------------------------------------------------------------------------- reuse


CROSS_DEVICE_TOLERANCE = 1e-5  # GPU vs CPU float summation order (observed max 1.4e-6)


def gpu_available() -> bool:
    import subprocess

    try:
        return (
            subprocess.run(["nvidia-smi"], capture_output=True, check=False).returncode
            == 0
        )
    except FileNotFoundError:
        return False


def load_models(directory: Path | None = None, device: str | None = None) -> dict:
    """{(event, model name): fitted model} from a saved models folder: the extension as
    a 3-seed ensemble of reloaded boosters, the references from joblib.

    XGBoost's model file does not keep the device, so the boosters are put on `device`:
    by default the one they were trained on if a GPU is present, else the CPU. On the
    training device predictions equal the saved ones exactly; across devices they differ
    by float noise only (at most CROSS_DEVICE_TOLERANCE)."""
    import joblib
    import xgboost as xgb

    from penny_hazard.flex import SeedEnsemble

    directory = directory or models_dir()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if device is None:
        trained = manifest.get("device", "cpu")
        device = trained if trained == "cpu" or gpu_available() else "cpu"
    current = versions()
    for library, saved in manifest["versions"].items():
        if current.get(library) != saved:
            print(f"WARNING: {library} {current.get(library)} here, {saved} when saved")
    members, out = {}, {}
    for name, info in manifest["files"].items():
        path = directory / name
        if info["kind"] not in ("booster", "reference"):
            continue
        if sha256(path) != info["sha256"]:
            raise ValueError(f"{name}: checksum mismatch")
        if info["kind"] == "reference":
            out[(info["event"], info["model"])] = joblib.load(path)
            continue
        model = DiscreteTimeXGB(manifest["horizon"], device=device)
        model.booster = xgb.Booster()
        model.booster.load_model(path)
        model.booster.set_param({"device": device})
        model.best_rounds = info["rounds"]
        members.setdefault(info["event"], []).append(model)
    for event, fitted in members.items():
        ens = SeedEnsemble(NAME, factory=None, seeds=SEEDS)
        ens.members = fitted
        out[(event, NAME)] = ens
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step",
        choices=["probe", "tune", "develop", "validate", "export-test-a", "test-a"],
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    {
        "probe": run_probe,
        "tune": run_tune,
        "develop": run_develop,
        "validate": run_validate,
        "export-test-a": run_export_test_a,
        "test-a": run_test_a,
    }[args.step](args.device)


if __name__ == "__main__":
    main()
