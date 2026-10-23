"""Phase 7 runners (APPROACHES.md section 5) -> results/flex/.

Steps, each run once at a clean committed state:
  compute-check  time partial fits, estimate every later step, apply the placement and
                 skip rules of APPROACHES.md section 6.3 (no outcome is computed)
  tune           grids of section 3 on the inner development split (train: windows
                 ending before 2021; test: 2021-2022 after a 20-bar embargo), per event;
                 lowest IPCW Brier at 20 wins (ties within 1e-5: first in grid order)
  develop        walk-forward 2018-2022 with the chosen settings, next to B2 and level 2
  validate       fit on all development, evaluate on validation once; section 7.3 vs B2
                 and section 2.5 vs the selected level-2 model

Usage: uv run python -m penny_hazard.phase7 {compute-check, tune, develop, validate}
"""

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.flex import (
    WTTE,
    DeepSurv,
    RandomSurvivalForestModel,
    SeedEnsemble,
    machine_info,
)

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results" / "flex"
COMPUTE_CHECK = RESULTS / "compute_check.json"
CHOSEN = RESULTS / "chosen.json"
LEVEL2_SUMMARY = ROOT / "results" / "models" / "validation_summary.csv"
LIMIT_HOURS = 8.0
TUNE_START = "2021-01-01"
TIE = 1e-5
SEEDS = (0, 1, 2)
KINDS = ("rsf", "deepsurv", "wtte")
NAMES = {"rsf": "L3_rsf", "deepsurv": "L4_deepsurv", "wtte": "L4_wtte"}
LEVEL3_EXTRA = "L3_extra"  # ExtraSurvivalTrees variant of level 3 (notebook option)
GRIDS = {  # simpler configurations first (tie-breaking order)
    "rsf": [
        {"min_samples_leaf": leaf, "max_features": feat}
        for leaf in (800, 200, 50)
        for feat in ("sqrt", 0.5)
    ],
    "deepsurv": [
        {"layers": layers, "width": width, "dropout": dropout}
        for layers in (1, 2)
        for width in (32, 64)
        for dropout in (0.3, 0.1)
    ],
    "wtte": [{"hidden": hidden} for hidden in (16, 32, 64)],
}
MAX_ITER = {"deepsurv": 1000, "wtte": 40}  # steps / epochs (upper bounds)


# --------------------------------------------------------------------------- data


def load(config: dict, periods: tuple[str, ...], need_store: bool):
    from penny_hazard import events as ev
    from penny_hazard.features import load_iwm
    from penny_hazard.sequences import SequenceStore
    from penny_hazard.walkforward import build_frames

    frames = build_frames(config, periods, with_features=True)
    store = None
    if need_store:
        panel = pd.read_parquet(
            ev.PROCESSED / "daily_panel.parquet",
            columns=["series", "date", "open", "high", "low", "close", "dollar_volume"],
        )
        store = SequenceStore.build(panel, load_iwm(), frames["E1"])
    return frames, store


def calendar() -> pd.DatetimeIndex:
    from penny_hazard import events as ev

    return pd.DatetimeIndex(pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"])


def tune_split(frame: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Train: development windows ending before 2021; test: 2021-2022 after the embargo."""
    cal = calendar()
    start = pd.Timestamp(TUNE_START)
    first = cal[cal.searchsorted(start) + config["splits"]["embargo_bars"]]
    dev = frame["period"] == "development"
    train = (dev & (frame["window_end"] < start)).to_numpy()
    test = (dev & (frame["date"] >= first)).to_numpy()
    return train, test


def selected_level2() -> dict:
    table = pd.read_csv(LEVEL2_SUMMARY)
    return (
        table.loc[table["selected"], ["event", "model"]]
        .set_index("event")["model"]
        .to_dict()
    )


# --------------------------------------------------------------------------- models


def make(kind: str, horizon: int, params: dict, store, seed: int = 0, fixed=None):
    if kind == "rsf":
        return RandomSurvivalForestModel(horizon, **params, seed=seed)
    if kind == "deepsurv":
        return DeepSurv(horizon, **params, stratify_sigma=True, steps=fixed, seed=seed)
    return WTTE(horizon, store, **params, epochs=fixed, seed=seed)


def final_model(kind: str, horizon: int, choice: dict, store):
    if kind == "rsf":
        return make(kind, horizon, choice["params"], store)
    return SeedEnsemble(
        NAMES[kind],
        lambda seed: make(
            kind, horizon, choice["params"], store, seed, choice["fixed"]
        ),
        SEEDS,
    )


def level2_models(horizon: int, stratify: bool) -> list:
    from penny_hazard.models import CoxFeatures, DiscreteHazard

    return [CoxFeatures(horizon, stratify_sigma=stratify), DiscreteHazard(horizon)]


def b2_recal(horizon: int):
    from penny_hazard.baselines import RandomWalkBaseline, simulate_drawdown_table

    return RandomWalkBaseline(
        horizon, "gaussian", recalibrate=True, table=simulate_drawdown_table(horizon)
    )


def brier_20(model, train, test, horizon: int) -> float:
    from penny_hazard.evaluate import brier_contributions, censoring_km

    g = censoring_km(train["time"], train["event"], horizon=horizon)
    s20 = 1 - model.predict(test)[:, -1]
    terms = brier_contributions(
        test["time"].to_numpy(),
        test["event"].to_numpy(),
        s20,
        horizon,
        g=g,
        horizon=horizon,
    )
    return float(terms.mean())


# --------------------------------------------------------------------------- step 0


def run_compute_check(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS, folds

    horizon = config["events"]["horizon"]
    frames, store = load(config, ("development",), need_store=True)
    out = {"commit": commit, "machine": machine_info(), "limit_hours": LIMIT_HOURS}
    out["basis"] = (
        "partial fits on the tune-train set of each event: RSF one full fit of the most "
        "expensive grid point; DeepSurv 5 full-batch steps and one monitor pass of the "
        "largest network; WTTE-RNN one epoch and one monitor pass of the largest network. "
        "Estimates use the maximum step / epoch counts (1,000 / 40), cost proportional to "
        "training rows for the neural networks, RSF fit cost fixed (50k subsample)."
    )
    measured, estimates = {}, {}
    for label in EVENTS:
        frame = frames[label]
        train, test = tune_split(frame, config)
        tr, te = frame[train], frame[test]
        n_tr, n_te = len(tr), len(te)
        fold_train = [int(m.sum()) for _, m, _ in folds(frame)]
        fold_test = [int(t.sum()) for _, _, t in folds(frame)]
        n_dev = len(frame)
        m = {
            "tune_train": n_tr,
            "tune_test": n_te,
            "fold_train": fold_train,
            "fold_test": fold_test,
            "development": n_dev,
        }

        rsf = make("rsf", horizon, GRIDS["rsf"][-1], store)
        t0 = clock.perf_counter()
        rsf.fit(tr)
        m["rsf_fit_s"] = clock.perf_counter() - t0
        t0 = clock.perf_counter()
        rsf.predict(te.iloc[:5000])
        m["rsf_predict_per_row_s"] = (clock.perf_counter() - t0) / 5000

        deep = make("deepsurv", horizon, GRIDS["deepsurv"][-1], store, fixed=5).fit(tr)
        m["deepsurv_step_s"] = deep.fit_seconds / 5
        t0 = clock.perf_counter()
        deep.eta(te)
        m["deepsurv_monitor_s"] = clock.perf_counter() - t0

        wtte = make("wtte", horizon, GRIDS["wtte"][-1], store, fixed=1)
        wtte.checkpoint_dir = None
        wtte.fit(tr)
        m["wtte_epoch_s"] = wtte.fit_seconds
        t0 = clock.perf_counter()
        wtte.weibull(te)
        m["wtte_monitor_s"] = clock.perf_counter() - t0
        measured[label] = m

        rows_dev = sum(fold_train) / n_tr
        rows_val = n_dev / n_tr
        h = 3600.0
        rsf_one = m["rsf_fit_s"]
        per_row = m["rsf_predict_per_row_s"]
        estimates[label] = {
            "rsf": {
                "tune": len(GRIDS["rsf"]) * (rsf_one + per_row * n_te) / h,
                "develop": (len(fold_train) * rsf_one + per_row * sum(fold_test)) / h,
                "validate": (rsf_one + per_row * n_te) / h,
            },
            "deepsurv": {
                "tune": len(GRIDS["deepsurv"])
                * MAX_ITER["deepsurv"]
                * (m["deepsurv_step_s"] + m["deepsurv_monitor_s"])
                / h,
                "develop": len(SEEDS)
                * MAX_ITER["deepsurv"]
                * m["deepsurv_step_s"]
                * rows_dev
                / h,
                "validate": len(SEEDS)
                * MAX_ITER["deepsurv"]
                * m["deepsurv_step_s"]
                * rows_val
                / h,
            },
            "wtte": {
                "tune": len(GRIDS["wtte"])
                * MAX_ITER["wtte"]
                * (m["wtte_epoch_s"] + m["wtte_monitor_s"])
                / h,
                "develop": len(SEEDS)
                * MAX_ITER["wtte"]
                * m["wtte_epoch_s"]
                * rows_dev
                / h,
                "validate": len(SEEDS)
                * MAX_ITER["wtte"]
                * m["wtte_epoch_s"]
                * rows_val
                / h,
            },
        }
        print(
            label,
            json.dumps(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}
            ),
        )
    totals = {
        kind: {
            step: sum(estimates[label][kind][step] for label in EVENTS)
            for step in ("tune", "develop", "validate")
        }
        for kind in KINDS
    }
    placement = {"rsf": "local", "deepsurv": "local"}
    wtte_total = sum(totals["wtte"].values())
    placement["wtte"] = "local" if wtte_total <= LIMIT_HOURS else "colab"
    skip_develop = {
        kind: bool(totals[kind]["develop"] > LIMIT_HOURS)
        for kind in KINDS
        if placement[kind] == "local"
    }
    if placement["wtte"] == "colab":
        skip_develop["wtte"] = (
            "pending Colab timing (APPROACHES.md section 6.3, point 3)"
        )
    out.update(
        measured=measured,
        estimates_hours=estimates,
        totals_hours={
            k: {s: round(v, 3) for s, v in d.items()} for k, d in totals.items()
        },
        placement=placement,
        skip_develop=skip_develop,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    COMPUTE_CHECK.write_text(
        json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "totals_hours": out["totals_hours"],
                "placement": placement,
                "skip_develop": skip_develop,
            },
            indent=2,
        )
    )


def load_compute_check() -> dict:
    if not COMPUTE_CHECK.exists():
        raise FileNotFoundError(
            "run `python -m penny_hazard.phase7 compute-check` first"
        )
    return json.loads(COMPUTE_CHECK.read_text(encoding="utf-8"))


def local_kinds(check: dict) -> list[str]:
    kinds = [k for k in KINDS if check["placement"][k] == "local"]
    missing = [k for k in KINDS if k not in kinds]
    if missing:
        print(f"not run here (placement {check['placement']}): {missing}")
    return kinds


# --------------------------------------------------------------------------- step 1


def run_tune(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS, append_trials

    horizon = config["events"]["horizon"]
    kinds = local_kinds(load_compute_check())
    frames, store = load(config, ("development",), need_store="wtte" in kinds)
    machine = machine_info()
    rows, chosen, trials, importance = [], {}, [], []
    for label in EVENTS:
        frame = frames[label]
        train, test = tune_split(frame, config)
        tr, te = frame[train], frame[test]
        chosen[label] = {}
        for kind in kinds:
            fitted = []
            for i, params in enumerate(GRIDS[kind]):
                model = make(kind, horizon, params, store)
                t0 = clock.perf_counter()
                model.fit(tr) if kind == "rsf" else model.fit(tr, monitor=te)
                seconds = clock.perf_counter() - t0
                fixed = getattr(model, "best_steps", None) or getattr(
                    model, "best_epochs", None
                )
                row = {
                    "event": label,
                    "model": NAMES[kind],
                    "config": i,
                    "params": json.dumps(params),
                    "fixed": fixed,
                    "brier_20": brier_20(model, tr, te, horizon),
                    "fit_seconds": seconds,
                }
                rows.append(row)
                fitted.append((row, model))
                print(json.dumps(row))
                trials.append(
                    {
                        "phase": 7,
                        "event": label,
                        "model": NAMES[kind],
                        "period": "tune_2021_2022",
                        "setting": {"params": params, "fixed": fixed, **machine},
                        "brier_20": row["brier_20"],
                        "diff_vs_b2": np.nan,
                        "diff_lo": np.nan,
                        "diff_hi": np.nan,
                        "metrics": {"fit_seconds": seconds, "config": i},
                    }
                )
            best = min(r["brier_20"] for r, _ in fitted)
            row, model = next((r, m) for r, m in fitted if r["brier_20"] <= best + TIE)
            chosen[label][kind] = {
                "params": json.loads(row["params"]),
                "fixed": row["fixed"],
                "config": row["config"],
                "tune_brier_20": row["brier_20"],
            }
            if kind == "rsf":
                importance.append(
                    rsf_importance(model, tr, te, horizon).assign(event=label)
                )
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "tuning.csv", index=False)
    if importance:
        pd.concat(importance).to_csv(RESULTS / "rsf_importance.csv", index=False)
    CHOSEN.write_text(
        json.dumps({"commit": commit, "chosen": chosen}, indent=2) + "\n",
        encoding="utf-8",
    )
    append_trials(trials, commit)
    print(json.dumps(chosen, indent=2))


def rsf_importance(model, train, test, horizon: int, seed: int = 0) -> pd.DataFrame:
    """Permutation importance: rise in tune-test Brier at 20 when a column is shuffled."""
    from penny_hazard.evaluate import brier_contributions, censoring_km

    g = censoring_km(train["time"], train["event"], horizon=horizon)
    time, event = test["time"].to_numpy(), test["event"].to_numpy()
    x = model.pre.transform(test).to_numpy(np.float32)

    def score(matrix):
        s20 = model.survival_at_k(matrix)[:, -1]
        return float(
            brier_contributions(time, event, s20, horizon, g=g, horizon=horizon).mean()
        )

    base = score(x)
    rng = np.random.default_rng(seed)
    out = []
    for j, column in enumerate(model.columns):
        shuffled = x.copy()
        shuffled[:, j] = rng.permutation(shuffled[:, j])
        out.append({"feature": column, "brier_increase": score(shuffled) - base})
    return pd.DataFrame(out).sort_values("brier_increase", ascending=False)


# --------------------------------------------------------------------------- steps 3-4


def load_chosen() -> dict:
    if not CHOSEN.exists():
        raise FileNotFoundError("run `python -m penny_hazard.phase7 tune` first")
    return json.loads(CHOSEN.read_text(encoding="utf-8"))["chosen"]


def beats_level2(row: pd.Series) -> bool:
    """APPROACHES.md section 2.5."""
    return bool(row["diff_l2_brier_20_hi"] < 0 and 0.8 <= row["slope"] <= 1.2)


def compare(run: dict, horizon: int, label: str, reference_l2: str) -> pd.DataFrame:
    from penny_hazard.models import adds_value, summarize_run
    from penny_hazard.walkforward import paired_summary

    summary = summarize_run(run, horizon, label)
    vs_l2 = paired_summary(run, reference=reference_l2)[
        ["model", "diff_brier_20", "diff_brier_20_lo", "diff_brier_20_hi"]
    ].rename(columns=lambda c: c.replace("diff_", "diff_l2_") if c != "model" else c)
    summary = summary.merge(vs_l2, on="model")
    summary["level2_reference"] = reference_l2
    summary["adds_value_vs_b2"] = summary.apply(adds_value, axis=1)
    summary["beats_level2"] = summary.apply(beats_level2, axis=1)
    return summary


def phase7_trials(summary, period: str, setting: dict) -> list[dict]:
    from penny_hazard.models import trial_rows

    phase7 = summary[summary["model"].isin([*NAMES.values(), LEVEL3_EXTRA])]
    return trial_rows(phase7, period, setting, phase=7)


def run_evaluation(config: dict, commit: str, step: str) -> None:
    from penny_hazard.models import load_ph_decision, print_summary, validation_split
    from penny_hazard.walkforward import (
        EVENTS,
        append_trials,
        plot_reliability,
        pooled_calibration,
        walk_forward,
    )

    horizon = config["events"]["horizon"]
    check, chosen = load_compute_check(), load_chosen()
    kinds = local_kinds(check)
    if step == "develop":
        kinds = [k for k in kinds if check["skip_develop"].get(k) is not True]
    periods = ("development",) if step == "develop" else ("development", "validation")
    frames, store = load(config, periods, need_store="wtte" in kinds)
    ph = load_ph_decision()["events"]
    level2 = selected_level2()
    machine = machine_info()
    summaries, reliabilities = [], []
    trials = []
    for label in EVENTS:
        frame = frames[label]
        models = [
            b2_recal(horizon),
            *level2_models(horizon, ph[label]["stratify_sigma"]),
            *[final_model(k, horizon, chosen[label][k], store) for k in kinds],
        ]
        splits = validation_split(frame, config) if step == "validate" else None
        run = walk_forward(frame, models, horizon, splits=splits)
        summary = compare(run, horizon, label, level2[label])
        summaries.append(summary)
        shown = {"B2_recal": "#1baf7a", level2[label]: "#2a78d6"}
        shown.update(
            dict(zip([NAMES[k] for k in kinds], ["#eb6834", "#eda100", "#8a5cf6"]))
        )
        for name in shown:
            _, reliability = pooled_calibration(run, name, horizon)
            reliabilities.append(reliability.assign(event=label))
        period_text = (
            "validation 2023-2024"
            if step == "validate"
            else "development walk-forward 2018-2022"
        )
        plot_reliability(
            pd.concat(reliabilities).query("event == @label"),
            label,
            RESULTS / f"{step}_reliability_{label}.png",
            shown=shown,
            period=period_text,
        )
        period = (
            "validation_2023_2024"
            if step == "validate"
            else "development_walk_forward_2018_2022"
        )
        trials += phase7_trials(
            summary,
            period,
            {
                "chosen": {k: chosen[label][k] for k in kinds},
                "seeds": list(SEEDS),
                **machine,
            },
        )
    summary = pd.concat(summaries, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / f"{step}_summary.csv", index=False)
    pd.concat(reliabilities, ignore_index=True).to_csv(
        RESULTS / f"{step}_reliability.csv", index=False
    )
    append_trials(trials, commit)
    print_summary(summary)
    cols = [
        "event",
        "model",
        "diff_l2_brier_20",
        "diff_l2_brier_20_lo",
        "diff_l2_brier_20_hi",
        "slope",
        "adds_value_vs_b2",
        "beats_level2",
    ]
    with pd.option_context("display.width", 250):
        print(summary[cols].round(5).to_string(index=False))
    if step == "validate":
        reproduce_phase6(summary)


def reproduce_phase6(summary: pd.DataFrame) -> None:
    """B2 and level 2 are refitted here; they must equal the Phase 6 validation run."""
    phase6 = pd.read_csv(LEVEL2_SUMMARY)[["event", "model", "brier_20"]]
    merged = summary.merge(phase6, on=["event", "model"], suffixes=("", "_phase6"))
    gap = (merged["brier_20"] - merged["brier_20_phase6"]).abs().max()
    print(f"reference models vs Phase 6 validation: max |Brier difference| = {gap:.2e}")


def main() -> None:
    from penny_hazard import events as ev
    from penny_hazard.design import git_commit

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["compute-check", "tune", "develop", "validate"]
    )
    args = parser.parse_args()
    commit = git_commit(require_clean=True)
    config = ev.load_config()
    if args.step == "compute-check":
        run_compute_check(config, commit)
    elif args.step == "tune":
        run_tune(config, commit)
    else:
        run_evaluation(config, commit, args.step)


if __name__ == "__main__":
    main()
