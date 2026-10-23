"""Phase 9: Test A (and later Test B), each run once (PROJECT.md section 7.4).

Every model is used as fitted on all development landmarks (2016-2022), exactly as in
the Phase 6 validation run; nothing is refitted on validation. Test landmarks are dated
from the 21st trading day of the period (20-bar embargo) to the last day whose 20-bar
window lies inside the data. One run does both parts:

  survival  all models of the validation run; per event, the Phase 6 selected model vs
            B2 (recalibrated) under section 7.3 -> results/<period>/survival_*.csv
  overlay   section 8.1 unchanged; primary R3 (E1 Cox) vs R1, secondary R3 (E2
            discrete-time hazard) vs R1 -> results/<period>/overlay_*

Usage: uv run python -m penny_hazard.holdout test-a   (clean git tree; run once)
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[2]
LEVEL2_SUMMARY = ROOT / "results" / "models" / "validation_summary.csv"


def test_split(frame: pd.DataFrame, config: dict, period: str) -> list:
    """Train on all development landmarks; test on `period` landmarks after the
    embargo whose full window lies inside the data (calendar end)."""
    from penny_hazard import events as ev

    cal = pd.DatetimeIndex(pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"])
    horizon = config["events"]["horizon"]
    start, end = (pd.Timestamp(d) for d in config["splits"][period])
    first = cal[cal.searchsorted(start) + config["splits"]["embargo_bars"]]
    last_in_period = cal[cal.searchsorted(end, side="right") - 1]
    last = min(last_in_period, cal[len(cal) - 1 - horizon])
    train = (frame["period"] == "development").to_numpy()
    test = ((frame["period"] == period) & frame["date"].between(first, last)).to_numpy()
    return [(period, train, test)]


def selected_models() -> dict:
    table = pd.read_csv(LEVEL2_SUMMARY)
    return table.loc[table["selected"]].set_index("event")["model"].to_dict()


def run_survival(config: dict, commit: str, period: str) -> dict:
    from penny_hazard.models import (
        adds_value,
        candidate_models,
        load_ph_decision,
        print_summary,
        summarize_run,
        trial_rows,
    )
    from penny_hazard.overlay import PERIODS
    from penny_hazard.walkforward import (
        EVENTS,
        append_trials,
        default_models,
        plot_reliability,
        pooled_calibration,
        walk_forward,
    )

    horizon = config["events"]["horizon"]
    ph = load_ph_decision()["events"]
    selected = selected_models()
    out_dir = ROOT / "results" / period
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = build_test_frames(config, period)
    summaries, reliabilities, trials, decision = [], [], [], {"commit": commit}
    for label in EVENTS:
        frame = frames[label]
        models = default_models(horizon) + candidate_models(
            horizon, ph[label]["stratify_sigma"]
        )
        splits = test_split(frame, config, period)
        run = walk_forward(frame, models, horizon, splits=splits)
        summary = summarize_run(run, horizon, label)
        summary["selected"] = summary["model"] == selected[label]
        summary["adds_value"] = summary.apply(adds_value, axis=1)
        summaries.append(summary)
        shown = {"B2_recal": "#1baf7a", "L2_cox_strat": "#2a78d6", "L2_dth": "#eb6834"}
        for name in shown:
            _, reliability = pooled_calibration(run, name, horizon)
            reliabilities.append(reliability.assign(event=label))
        plot_reliability(
            pd.concat(reliabilities).query("event == @label"),
            label,
            out_dir / f"survival_reliability_{label}.png",
            shown=shown,
            period=PERIODS[period][1],
        )
        row = summary[summary["selected"]].iloc[0]
        decision[label] = {
            "model": row["model"],
            "adds_value": bool(row["adds_value"]),
            "diff_brier_20": row["diff_brier_20"],
            "diff_ci": [row["diff_brier_20_lo"], row["diff_brier_20_hi"]],
            "slope": row["slope"],
            "landmarks": int(splits[0][2].sum()),
            "first_date": str(frame.loc[splits[0][2], "date"].min().date()),
            "last_date": str(frame.loc[splits[0][2], "date"].max().date()),
        }
        trials += trial_rows(
            summary,
            PERIODS[period][0],
            {"train": "development", "refit": False, "embargo_bars": 20},
            phase=9,
        )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "survival_summary.csv", index=False)
    pd.concat(reliabilities, ignore_index=True).to_csv(
        out_dir / "survival_reliability.csv", index=False
    )
    (out_dir / "survival_decision.json").write_text(
        json.dumps(decision, indent=2, default=float) + "\n", encoding="utf-8"
    )
    append_trials(trials, commit)
    print_summary(summary)
    print(json.dumps(decision, indent=2, default=float))
    return decision


def build_test_frames(config: dict, period: str) -> dict:
    from penny_hazard.walkforward import build_frames

    if period == "test_b":
        raise NotImplementedError(
            "Test B needs the forward download (PROJECT.md section 7.4); "
            "evaluate on or after 2027-05-31"
        )
    return build_frames(config, ("development", period), with_features=True)


def main() -> None:
    from penny_hazard import events as ev
    from penny_hazard import overlay
    from penny_hazard.design import git_commit

    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=["test-a", "test-b"])
    args = parser.parse_args()
    period = args.test.replace("-", "_")
    commit = git_commit(require_clean=True)
    config = ev.load_config()
    done = ROOT / "results" / period
    parts = {
        "survival": done / "survival_decision.json",
        "overlay": done / "overlay_decision.json",
    }
    if all(path.exists() for path in parts.values()):
        raise SystemExit(f"{period} has already been run (results/{period}/): run once")
    # each part runs once: a crash in the overlay never repeats the survival look
    if not parts["survival"].exists():
        run_survival(config, commit, period)
    if not parts["overlay"].exists():
        overlay.run(config, commit, period=period)


if __name__ == "__main__":
    main()
