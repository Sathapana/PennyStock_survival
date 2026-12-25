"""Phase 7 deep learning runs, PyTorch on a GPU (APPROACHES.md sections 2-5 and the
2026-12-26 amendment): DeepSurv and WTTE-RNN, without the random survival forest.

The models are those of `flex.py` and the grids, splits and rules those of `phase7.py`.
This module only adds what a Colab run needs: inputs from checksummed files instead of the
raw data, one output folder that can live on Google Drive, run-once guards, progress lines
and saved models.

  export    local only: the 60-bar sequences of the landmarks in the Phase 7 bundle
            -> seq_dev_*, seq_val_* and bundle_seq.json in the bundle folder
  probe     timing and a same-seed repeat; no forecast is scored -> probe.json
  tune      grids of section 3 on the development inner split -> tuning.csv, chosen.json
  develop   walk-forward 2018-2022, 3-seed ensembles, next to B2 and level 2
            -> develop_summary.csv
  validate  fit on all development, evaluate on validation ONCE (needs the val files);
            saves models and predictions -> validation_summary.csv, models/
  import-trials  local only: append the run's trials to the main trials_log.csv

Usage: uv run python -m penny_hazard.deep <step>   (clean git tree)
Folders: $PENNY_BUNDLE (default data/derived/flex/bundle), $PENNY_DEEP_OUT (default
results/deep), $PENNY_DEEP_MODELS (default data/derived/flex/deep_models).
"""

import argparse
import hashlib
import json
import os
import platform
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard import phase7
from penny_hazard.flex import WTTE, DeepSurv, SeedEnsemble, machine_info, wtte_net
from penny_hazard.sequences import SequenceStore

ROOT = Path(__file__).parents[2]
FLEX_DATA = ROOT / "data" / "derived" / "flex"
KINDS = ("deepsurv", "wtte")
PARTS = ("dev", "val")
PROBE_STEPS = 20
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
    "uno_c",
    "slope",
    "adds_value_vs_b2",
    "beats_level2",
]


def bundle_dir() -> Path:
    return Path(os.environ.get("PENNY_BUNDLE", FLEX_DATA / "bundle"))


def out_dir() -> Path:
    return Path(os.environ.get("PENNY_DEEP_OUT", ROOT / "results" / "deep"))


def models_dir() -> Path:
    return Path(os.environ.get("PENNY_DEEP_MODELS", FLEX_DATA / "deep_models"))


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: this step has already been run (run once)")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_info(commit: str) -> dict:
    return {"commit": commit, "python": platform.python_version(), **machine_info()}


# --------------------------------------------------------------------------- inputs


def verified(name: str, record_file: str) -> Path:
    """A bundle file, after its SHA-256 has been checked against the record."""
    path = bundle_dir() / name
    if sha256(path) != read_json(bundle_dir() / record_file)["files"][name]["sha256"]:
        raise ValueError(f"{name}: checksum mismatch")
    return path


def load_frame(part: str, label: str) -> pd.DataFrame:
    return pd.read_parquet(verified(f"{part}_{label}.parquet", "bundle.json"))


def load_store(parts: tuple[str, ...]) -> SequenceStore:
    keys, x = [], []
    for part in parts:
        keys.append(
            pd.read_parquet(verified(f"seq_{part}_keys.parquet", "bundle_seq.json"))
        )
        x.append(np.load(verified(f"seq_{part}_x.npy", "bundle_seq.json")))
    table = pd.concat(keys, ignore_index=True)
    return SequenceStore(
        pd.MultiIndex.from_frame(table[["series", "date"]]),
        np.concatenate(x) if len(x) > 1 else x[0],
        table["log_sigma"].to_numpy(),
    )


def tune_frames(label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = load_frame("dev", label)
    return frame[frame["tune"] == "train"], frame[frame["tune"] == "test"]


def run_export(config: dict, commit: str) -> None:
    from penny_hazard import events as ev
    from penny_hazard.features import load_iwm

    guard(bundle_dir() / "bundle_seq.json")
    panel = pd.read_parquet(
        ev.PROCESSED / "daily_panel.parquet",
        columns=["series", "date", "open", "high", "low", "close", "dollar_volume"],
    )
    record = {"commit": commit, "definition": "APPROACHES.md section 3.3", "files": {}}
    for part in PARTS:
        frame = load_frame(part, "E1")
        other = load_frame(part, "E2")
        if not frame[["series", "date"]].equals(other[["series", "date"]]):
            raise ValueError(f"{part}: E1 and E2 landmarks differ")
        store = SequenceStore.build(panel, load_iwm(), frame)
        keys = store.keys.to_frame(index=False).assign(log_sigma=store.log_sigma)
        keys.to_parquet(bundle_dir() / f"seq_{part}_keys.parquet", index=False)
        np.save(bundle_dir() / f"seq_{part}_x.npy", store.x)
        for name in (f"seq_{part}_keys.parquet", f"seq_{part}_x.npy"):
            path = bundle_dir() / name
            record["files"][name] = {
                "sha256": sha256(path),
                "rows": len(keys),
                "megabytes": round(path.stat().st_size / 1e6, 1),
            }
    write_json(bundle_dir() / "bundle_seq.json", record)
    write_json(out_dir() / "inputs.json", record)
    print(json.dumps(record, indent=2))


# --------------------------------------------------------------------------- probe


def run_probe(config: dict, commit: str) -> None:
    """Seconds per step / epoch of the largest networks, upper-bound hours per step, and
    whether a repeat with the same seed is identical. No forecast is scored."""
    from penny_hazard.walkforward import EVENTS, folds

    guard(out_dir() / "probe.json")
    horizon = config["events"]["horizon"]
    store = load_store(("dev",))
    out = {**run_info(commit), "events": {}}
    for label in EVENTS:
        tr, te = tune_frames(label)
        frame = load_frame("dev", label)
        fold_rows = sum(int(train.sum()) for _, train, _ in folds(frame))
        rows = {"develop": fold_rows / len(tr), "validate": len(frame) / len(tr)}
        info, sample = {}, te.iloc[:5000]
        for kind, units in (("deepsurv", PROBE_STEPS), ("wtte", 1)):
            grid = phase7.GRIDS[kind]
            fits = []
            for _ in range(2):
                model = phase7.make(kind, horizon, grid[-1], store, fixed=units)
                if kind == "wtte":
                    model.checkpoint_dir = None
                fits.append(model.fit(tr))
            unit = fits[-1].fit_seconds / units  # the first fit includes GPU start-up
            start = clock.perf_counter()
            fits[-1].eta(te) if kind == "deepsurv" else fits[-1].weibull(te)
            monitor = clock.perf_counter() - start
            hours = {"tune": len(grid) * (unit + monitor)}
            hours |= {s: len(phase7.SEEDS) * unit * r for s, r in rows.items()}
            info[kind] = {
                "seconds_per_unit": unit,
                "monitor_seconds": monitor,
                "same_seed_max_gap": float(
                    np.abs(fits[0].predict(sample) - fits[1].predict(sample)).max()
                ),
                "upper_bound_hours": {
                    s: v * phase7.MAX_ITER[kind] / 3600 for s, v in hours.items()
                },
            }
        out["events"][label] = info
        print(label, json.dumps(info, indent=1), flush=True)
    # section 6.3, point 4: a walk-forward above the limit is skipped
    develop = {
        k: sum(e[k]["upper_bound_hours"]["develop"] for e in out["events"].values())
        for k in KINDS
    }
    out["skip_develop"] = {k: v > phase7.LIMIT_HOURS for k, v in develop.items()}
    write_json(out_dir() / "probe.json", out)
    print("skip develop:", out["skip_develop"])


def load_probe() -> dict:
    path = out_dir() / "probe.json"
    if not path.exists():
        raise SystemExit("run the probe step first")
    return read_json(path)


# --------------------------------------------------------------------------- tune


def run_tune(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS, append_trials

    guard(out_dir() / "chosen.json")
    load_probe()
    horizon, info = config["events"]["horizon"], run_info(commit)
    store = load_store(("dev",))
    rows, traces, chosen, trials = [], [], {}, []
    for label in EVENTS:
        tr, te = tune_frames(label)
        chosen[label] = {}
        for kind in KINDS:
            fitted = []
            for i, params in enumerate(phase7.GRIDS[kind]):
                model = phase7.make(kind, horizon, params, store)
                model.fit(tr, monitor=te)
                fixed = model.best_steps if kind == "deepsurv" else model.best_epochs
                row = {
                    "event": label,
                    "model": phase7.NAMES[kind],
                    "config": i,
                    "params": json.dumps(params),
                    "fixed": fixed,
                    "hit_limit": len(model.trace) == phase7.MAX_ITER[kind],
                    "brier_20": phase7.brier_20(model, tr, te, horizon),
                    "fit_seconds": model.fit_seconds,
                }
                fitted.append(row)
                print(json.dumps(row), flush=True)
                traces.append(
                    pd.DataFrame({"monitor_loss": model.trace})
                    .rename_axis("iteration")
                    .reset_index()
                    .assign(event=label, model=phase7.NAMES[kind], config=i)
                )
                trials.append(
                    {
                        "phase": 7,
                        "event": label,
                        "model": phase7.NAMES[kind],
                        "period": "tune_2021_2022",
                        "setting": {"params": params, "fixed": fixed, **info},
                        "brier_20": row["brier_20"],
                        "diff_vs_b2": np.nan,
                        "diff_lo": np.nan,
                        "diff_hi": np.nan,
                        "metrics": {"fit_seconds": model.fit_seconds, "config": i},
                    }
                )
            rows += fitted
            best = min(r["brier_20"] for r in fitted)
            pick = next(r for r in fitted if r["brier_20"] <= best + phase7.TIE)
            chosen[label][kind] = {
                "params": json.loads(pick["params"]),
                "fixed": pick["fixed"],
                "config": pick["config"],
                "tune_brier_20": pick["brier_20"],
            }
    pd.DataFrame(rows).to_csv(out_dir() / "tuning.csv", index=False)
    pd.concat(traces).to_csv(out_dir() / "tuning_traces.csv", index=False)
    append_trials(trials, commit, path=out_dir() / "trials_log.csv")
    write_json(out_dir() / "chosen.json", {**info, "chosen": chosen})
    print(json.dumps(chosen, indent=2))


def load_chosen() -> dict:
    path = out_dir() / "chosen.json"
    if not path.exists():
        raise SystemExit("run the tune step first")
    return read_json(path)["chosen"]


# --------------------------------------------------------------------------- evaluate


class LoudEnsemble(SeedEnsemble):
    """SeedEnsemble that prints one line per fitted seed."""

    def fit(self, train: pd.DataFrame, g=None):
        self.members = []
        for seed in self.seeds:
            member = self.factory(seed).fit(train)
            self.members.append(member)
            print(
                f"  {self.name} seed {seed}: {len(train)} landmarks,"
                f" {member.fit_seconds:.0f} s",
                flush=True,
            )
        return self


def ensemble(kind: str, horizon: int, choice: dict, store) -> LoudEnsemble:
    def factory(seed: int):
        return phase7.make(
            kind, horizon, choice["params"], store, seed, choice["fixed"]
        )

    return LoudEnsemble(phase7.NAMES[kind], factory, phase7.SEEDS)


def evaluate(label, frame, config, choice, store, kinds, splits=None) -> tuple:
    from penny_hazard.models import load_ph_decision
    from penny_hazard.walkforward import walk_forward

    horizon = config["events"]["horizon"]
    stratify = load_ph_decision()["events"][label]["stratify_sigma"]
    models = [
        phase7.b2_recal(horizon),
        *phase7.level2_models(horizon, stratify),
        *[ensemble(k, horizon, choice[k], store) for k in kinds],
    ]
    print(label, flush=True)
    return models, walk_forward(frame, models, horizon, splits=splits)


def finish(summaries: list, step: str, period: str, setting: dict, commit: str):
    from penny_hazard.walkforward import append_trials

    summary = pd.concat(summaries, ignore_index=True)
    trials = phase7.phase7_trials(summary, period, setting)
    append_trials(trials, commit, path=out_dir() / "trials_log.csv")
    summary.to_csv(out_dir() / f"{step}_summary.csv", index=False)
    with pd.option_context("display.width", 250):
        print(summary[COLUMNS].round(5).to_string(index=False))
    return summary


def run_develop(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS

    guard(out_dir() / "develop_summary.csv")
    chosen, skip = load_chosen(), load_probe()["skip_develop"]
    kinds = [k for k in KINDS if not skip[k]]
    if not kinds:
        raise SystemExit("every walk-forward is above the time limit: skipped")
    store, summaries = load_store(("dev",)), []
    level2 = phase7.selected_level2()
    for label in EVENTS:
        frame = load_frame("dev", label)
        _, run = evaluate(label, frame, config, chosen[label], store, kinds)
        horizon = config["events"]["horizon"]
        summaries.append(phase7.compare(run, horizon, label, level2[label]))
    setting = {"chosen": chosen, "seeds": list(phase7.SEEDS), **run_info(commit)}
    period = "development_walk_forward_2018_2022"
    finish(summaries, "develop", period, setting, commit)


def run_validate(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS

    guard(out_dir() / "validation_summary.csv")
    chosen, info = load_chosen(), run_info(commit)
    horizon, level2 = config["events"]["horizon"], phase7.selected_level2()
    store, summaries = load_store(PARTS), []
    manifest = {**info, "horizon": horizon, "chosen": chosen, "files": {}}
    models_dir().mkdir(parents=True, exist_ok=True)
    for label in EVENTS:
        dev, val = load_frame("dev", label), load_frame("val", label)
        frame = pd.concat([dev.drop(columns="tune"), val], ignore_index=True)
        # the val file holds exactly the validation landmarks of Phase 6
        test = np.arange(len(frame)) >= len(dev)
        splits = [("validation", ~test, test)]
        models, run = evaluate(
            label, frame, config, chosen[label], store, KINDS, splits
        )
        # save first: models and predictions survive a later failure
        saved = [
            save_member(member, models_dir() / f"{ens.name}_{label}_seed{seed}.pt")
            for ens in models[-len(KINDS) :]
            for member, seed in zip(ens.members, ens.seeds, strict=True)
        ]
        predictions = models_dir() / f"validation_pred_{label}.npz"
        np.savez_compressed(predictions, **run["pred"])
        keys = models_dir() / f"validation_keys_{label}.parquet"
        val[["series", "date"]].to_parquet(keys, index=False)
        for path in (*saved, predictions, keys):
            manifest["files"][path.name] = {"sha256": sha256(path)}
        write_json(models_dir() / "manifest.json", manifest)
        write_json(out_dir() / "models_manifest.json", manifest)
        summaries.append(phase7.compare(run, horizon, label, level2[label]))
    setting = {"chosen": chosen, "seeds": list(phase7.SEEDS), **info}
    summary = finish(summaries, "validation", "validation_2023_2024", setting, commit)
    phase7.reproduce_phase6(summary)


# --------------------------------------------------------------------------- saved models


def save_member(model: DeepSurv | WTTE, path: Path) -> Path:
    """One fitted network: weights on the CPU and every other fitted attribute. The
    sequences are not saved; `load_member` takes them."""
    import torch

    skip = {"net", "store", "device", "checkpoint_dir"}
    fitted = {k: v for k, v in vars(model).items() if k not in skip}
    weights = {k: v.cpu() for k, v in model.net.state_dict().items()}
    kind = "deepsurv" if isinstance(model, DeepSurv) else "wtte"
    torch.save({"kind": kind, "fitted": fitted, "weights": weights}, path)
    return path


def load_member(path: Path, store: SequenceStore | None = None) -> DeepSurv | WTTE:
    """A network saved by `save_member`, on the GPU if there is one. The file is a
    pickle: load only files whose SHA-256 is in the manifest."""
    import torch

    from penny_hazard.flex import mlp, torch_setup

    saved = torch.load(path, map_location="cpu", weights_only=False)
    fitted, weights = saved["fitted"], saved["weights"]
    if saved["kind"] == "deepsurv":
        model = DeepSurv(fitted["horizon"])
        vars(model).update(fitted)
        n_in = weights["0.weight"].shape[1]
        model.net = mlp(n_in, model.layers, model.width, model.dropout)
    else:
        model = WTTE(fitted["horizon"], store, checkpoint_dir=None)
        vars(model).update(fitted)
        n_channels = weights["lstm.weight_ih_l0"].shape[1]
        model.net = wtte_net(n_channels, model.hidden, model.dropout, model.alpha0)
    model.net.load_state_dict(weights)
    model.device = torch_setup(model.seed)
    model.net.to(model.device).eval()
    return model


# --------------------------------------------------------------------------- trials


def import_trials(source: Path, target: Path) -> int:
    """Append the run's trials to the main log, renumbered; commit, time and settings are
    kept. Rows already in the main log are refused."""
    rows, log = pd.read_csv(source), pd.read_csv(target)
    key = ["run_at", "commit", "event", "model", "period"]
    known = set(log[key].astype(str).itertuples(index=False, name=None))
    if any(k in known for k in rows[key].astype(str).itertuples(index=False)):
        raise SystemExit("these trials are already in the main log")
    rows["trial"] = np.arange(len(log) + 1, len(log) + len(rows) + 1)
    rows[log.columns].to_csv(target, mode="a", header=False, index=False)
    return len(rows)


def run_import_trials(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import TRIALS_LOG

    n = import_trials(out_dir() / "trials_log.csv", TRIALS_LOG)
    print(f"{n} trials appended to {TRIALS_LOG.name}")


STEPS = {
    "export": run_export,
    "probe": run_probe,
    "tune": run_tune,
    "develop": run_develop,
    "validate": run_validate,
    "import-trials": run_import_trials,
}


def run_step(step: str) -> None:
    from penny_hazard import events as ev
    from penny_hazard.design import git_commit

    # importing happens after the run's files were copied into the tree
    commit = git_commit(require_clean=step != "import-trials")
    out_dir().mkdir(parents=True, exist_ok=True)
    STEPS[step](ev.load_config(), commit)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=list(STEPS))
    run_step(parser.parse_args().step)


if __name__ == "__main__":
    main()
