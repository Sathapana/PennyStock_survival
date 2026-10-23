"""Development walk-forward evaluation (PROJECT.md section 7) -> results/baselines/.

Folds: for each year y = 2018..2022, fit on development landmarks whose 20-bar window
ends before 1 January y (so the purge is built in), evaluate on landmarks of year y
whose window ends inside y. Censoring G is Kaplan-Meier on each fold's training set.
Pooled out-of-sample metrics weight every test landmark by its own fold's G.

Metrics (section 7.2): IPCW Brier at k = 20 (primary), integrated Brier over k = 1..20,
Uno's C at tau = 20, cumulative/dynamic AUC at k = 5 and 20, calibration slope and
intercept at k = 20 with decile reliability. Differences vs the reference model (B2
recalibrated) get a calendar-month block-bootstrap 95% CI (1,000 replicates). The design
effect of the *paired* Brier difference is measured, with the standard error a
6-month test (Test B) would have.

Every model x event is one trial in trials_log.csv. Runs need a clean git tree.

Usage: uv run python -m penny_hazard.walkforward
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard import events as ev
from penny_hazard.baselines import (
    CoxSigma,
    KaplanMeierBaseline,
    RandomWalkBaseline,
    forward_variance,
    simulate_drawdown_table,
)
from penny_hazard.evaluate import (
    auc_ipcw,
    block_bootstrap,
    brier_contributions,
    calibration_fit,
    calibration_rows,
    censoring_km,
    uno_c,
)

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results" / "baselines"
TRIALS_LOG = ROOT / "trials_log.csv"
FOLD_YEARS = range(2018, 2023)
REFERENCE = "B2_recal"
EVENTS = {"E1": "E1_k2.0", "E2": "E2"}
TEST_B_MONTHS = 6


# --------------------------------------------------------------------------- data


def build_frames(
    config: dict,
    periods: tuple[str, ...] = ("development",),
    with_features: bool = False,
) -> dict[str, pd.DataFrame]:
    """One frame per event: landmarks of `periods` (window inside the period, at least
    one follow-up bar) with outcome, baseline inputs and, optionally, the 22 features."""
    from penny_hazard.design import volatility_inputs
    from penny_hazard.features import FEATURES

    cfg = config["events"]
    horizon = cfg["horizon"]
    lm, paths = ev.landmark_table(config, horizon)
    keep = (
        lm["period"].isin(periods) & ~lm["purged"] & (lm["n_follow"] > 0)
    ).to_numpy()
    lm = lm[keep].reset_index(drop=True)
    paths = {k: v[keep] for k, v in paths.items()}
    events = ev.event_columns(
        lm, paths, config, horizon, price=cfg["price"], kappas=(cfg["kappa"],)
    )
    panel, universe, _ = ev.load_inputs()
    inputs = volatility_inputs(lm, panel, universe)
    columns = [f for f in FEATURES if f != "sigma"] if with_features else ["ret_1_z"]
    features = pd.read_parquet(
        ROOT / "data" / "derived" / "features.parquet",
        columns=["series", "date", *columns],
    )
    base = lm[["series", "date", "window_end", "period", "sigma"]].copy()
    base = pd.concat([base, inputs], axis=1)
    base["fwd_var"] = forward_variance(paths["c0"], paths["close"])
    # log_price / log_dollar_volume are also HAR liquidity inputs (same definition):
    # keep the feature table's columns so every feature has its own name
    base = base.drop(columns=[c for c in columns if c in base.columns])
    base = base.merge(features, on=["series", "date"], how="left")
    base["month"] = base["date"].dt.to_period("M").astype(str)
    frames = {}
    for label, name in EVENTS.items():
        kind = "E1" if name.startswith("E1") else name
        frame = base.copy()
        frame["time"] = events[f"time_{name}"].to_numpy()
        frame["event"] = events[f"event_{name}"].to_numpy()
        frame["threshold"] = ev.crash_threshold(
            kind, base["sigma"], horizon, cfg["kappa"]
        )
        frames[label] = frame
    return frames


def folds(frame: pd.DataFrame, years=FOLD_YEARS):
    for year in years:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
        train = (frame["window_end"] < start).to_numpy()
        test = (
            frame["date"].between(start, end) & (frame["window_end"] <= end)
        ).to_numpy()
        yield year, train, test


# --------------------------------------------------------------------------- running


def default_models(horizon: int, n_paths: int = 1_000_000) -> list:
    table = simulate_drawdown_table(horizon, n_paths=n_paths)
    return [
        KaplanMeierBaseline(horizon),
        CoxSigma(horizon),
        RandomWalkBaseline(horizon, "gaussian", recalibrate=False, table=table),
        RandomWalkBaseline(horizon, "gaussian", recalibrate=True, table=table),
        RandomWalkBaseline(horizon, "t", recalibrate=False, n_paths=n_paths),
        RandomWalkBaseline(horizon, "t", recalibrate=True, n_paths=n_paths),
    ]


def walk_forward(
    frame: pd.DataFrame, models: list, horizon: int, years=FOLD_YEARS, splits=None
) -> dict:
    """Pooled out-of-sample predictions and per-row Brier terms for every model.

    `splits` (label, train mask, test mask) replaces the yearly folds when given."""
    out = {
        "rows": [],
        "pred": {m.name: [] for m in models},
        "brier": {m.name: [] for m in models},
        "fits": [],
    }
    for year, train, test in splits if splits is not None else folds(frame, years):
        tr, te = frame[train], frame[test]
        g = censoring_km(tr["time"], tr["event"], horizon=horizon)
        time, event = te["time"].to_numpy(), te["event"].to_numpy()
        rows = te[["date", "month", "time", "event"]].assign(year=year)
        rows["g_before"] = g.before(time)
        rows["g_h"] = g.at(np.full(len(te), horizon))
        out["rows"].append(rows)
        for model in models:
            model.fit(tr, g)
            f = model.predict(te)
            out["pred"][model.name].append(f)
            out["brier"][model.name].append(
                np.column_stack(
                    [
                        brier_contributions(
                            time, event, 1 - f[:, k - 1], k, g=g, horizon=horizon
                        )
                        for k in range(1, horizon + 1)
                    ]
                )
            )
            fit = {
                "year": year,
                "model": model.name,
                "train": int(train.sum()),
                "test": int(test.sum()),
            }
            if hasattr(model, "coef"):
                fit["cox_coef_log_sigma"] = model.coef
            if getattr(model, "df", None) is not None:
                fit["t_df"] = model.df
            if getattr(model, "coefs", None):
                fit["recal_a20"], fit["recal_b20"] = model.coefs[-1]
            out["fits"].append(fit)
        out.setdefault("g", {})[year] = g
    out["rows"] = pd.concat(out["rows"], ignore_index=True)
    out["pred"] = {k: np.vstack(v) for k, v in out["pred"].items()}
    out["brier"] = {k: np.vstack(v) for k, v in out["brier"].items()}
    return out


# --------------------------------------------------------------------------- metrics


def per_year_metrics(run: dict, horizon: int) -> pd.DataFrame:
    rows = run["rows"]
    out = []
    for year in rows["year"].unique():
        sel = (rows["year"] == year).to_numpy()
        g = run["g"][year]
        time, event = (
            rows.loc[sel, "time"].to_numpy(),
            rows.loc[sel, "event"].to_numpy(),
        )
        for name, pred in run["pred"].items():
            f = pred[sel]
            brier = run["brier"][name][sel]
            out.append(
                {
                    "year": year,
                    "model": name,
                    "landmarks": int(sel.sum()),
                    "event_rate": float(event.mean()),
                    "mean_pred_20": float(f[:, -1].mean()),
                    "brier_20": float(brier[:, -1].mean()),
                    "ibs": float(brier.mean()),
                    "uno_c": uno_c(
                        time, event, f[:, -1], tau=horizon, horizon=horizon, g=g
                    ),
                    "auc_5": auc_ipcw(time, event, f[:, 4], 5, horizon=horizon, g=g),
                    "auc_20": auc_ipcw(
                        time, event, f[:, -1], horizon, horizon=horizon, g=g
                    ),
                }
            )
    return pd.DataFrame(out)


def pooled_calibration(run: dict, name: str, horizon: int) -> tuple[dict, pd.DataFrame]:
    rows = run["rows"]
    parts = []
    for year in rows["year"].unique():
        sel = (rows["year"] == year).to_numpy()
        parts.append(
            calibration_rows(
                rows.loc[sel, "time"].to_numpy(),
                rows.loc[sel, "event"].to_numpy(),
                run["pred"][name][sel, -1],
                t=horizon,
                horizon=horizon,
                g=run["g"][year],
            )
        )
    pooled = {k: np.concatenate([p[k] for p in parts]) for k in ("y", "p", "w")}
    fit = calibration_fit(pooled)
    decile = pd.qcut(pooled["p"], 10, labels=False, duplicates="drop")
    frame = pd.DataFrame(
        {"decile": decile, "y": pooled["y"], "p": pooled["p"], "w": pooled["w"]}
    )
    reliability = (
        frame.groupby("decile")
        .apply(
            lambda d: pd.Series(
                {
                    "predicted": np.average(d["p"], weights=d["w"]),
                    "observed": np.average(d["y"], weights=d["w"]),
                    "landmarks": len(d),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return fit, reliability.assign(model=name)


def paired_summary(
    run: dict, n_boot: int = 1000, seed: int = 0, reference: str = REFERENCE
) -> pd.DataFrame:
    """Pooled Brier at 20 and IBS per model, differences vs `reference` with CIs, and
    the design effect of the paired difference."""
    months = run["rows"]["month"].to_numpy()
    ref20 = run["brier"][reference][:, -1]
    ref_ibs = run["brier"][reference].mean(axis=1)
    out = []
    for name, terms in run["brier"].items():
        b20, ibs = terms[:, -1], terms.mean(axis=1)
        d20, dibs = b20 - ref20, ibs - ref_ibs

        def stat(w, d20=d20, dibs=dibs, b20=b20):
            s = w.sum()
            return np.array(
                [np.sum(w * b20) / s, np.sum(w * d20) / s, np.sum(w * dibs) / s]
            )

        reps = block_bootstrap(stat, months, n_boot=n_boot, seed=seed)
        row = {
            "model": name,
            "brier_20": float(b20.mean()),
            "brier_20_lo": float(np.percentile(reps[:, 0], 2.5)),
            "brier_20_hi": float(np.percentile(reps[:, 0], 97.5)),
            "ibs": float(ibs.mean()),
            "diff_brier_20": float(d20.mean()),
            "diff_brier_20_lo": float(np.percentile(reps[:, 1], 2.5)),
            "diff_brier_20_hi": float(np.percentile(reps[:, 1], 97.5)),
            "diff_ibs": float(dibs.mean()),
            "diff_ibs_lo": float(np.percentile(reps[:, 2], 2.5)),
            "diff_ibs_hi": float(np.percentile(reps[:, 2], 97.5)),
        }
        if name != reference:
            naive = np.var(d20, ddof=1) / len(d20)
            boot = np.var(reps[:, 1], ddof=1)
            monthly = pd.Series(d20).groupby(months).mean()
            row["design_effect_paired"] = float(boot / naive)
            row["monthly_sd_diff"] = float(monthly.std(ddof=1))
            row["test_b_se_diff"] = float(monthly.std(ddof=1) / np.sqrt(TEST_B_MONTHS))
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- logging


def append_trials(rows: list[dict], commit: str, path: Path = TRIALS_LOG) -> None:
    columns = [
        "trial",
        "run_at",
        "commit",
        "phase",
        "event",
        "model",
        "period",
        "setting",
        "brier_20",
        "diff_vs_b2",
        "diff_lo",
        "diff_hi",
        "metrics",
    ]
    start = len(pd.read_csv(path)) if path.exists() else 0
    now = datetime.now(UTC).isoformat(timespec="seconds")
    frame = pd.DataFrame(
        [
            {
                "trial": start + i + 1,
                "run_at": now,
                "commit": commit,
                **row,
                "setting": json.dumps(row["setting"], default=str),
                "metrics": json.dumps(row["metrics"], default=float),
            }
            for i, row in enumerate(rows)
        ],
        columns=columns,
    )
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


# --------------------------------------------------------------------------- plots


RELIABILITY_SHOWN = {
    "B1_cox_sigma": "#2a78d6",
    "B2_raw": "#eb6834",
    "B2_recal": "#1baf7a",
    "L1_t_recal": "#eda100",
}


def plot_reliability(
    reliability: pd.DataFrame,
    label: str,
    path: Path,
    shown: dict | None = None,
    period: str = "development walk-forward 2018-2022",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from penny_hazard.km import GRID, INK, INK_2, MUTED, SURFACE

    shown = shown or RELIABILITY_SHOWN
    fig, ax = plt.subplots(figsize=(5.5, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    top = float(reliability[["predicted", "observed"]].max().max()) * 1.08
    ax.plot(
        [0, top],
        [0, top],
        color=MUTED,
        linewidth=1,
        linestyle="--",
        label="perfect calibration",
    )
    for name, color in shown.items():
        r = reliability[reliability["model"] == name]
        ax.plot(
            r["predicted"],
            r["observed"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            label=name,
        )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("mean predicted P(crash by 20 bars), decile", color=INK_2)
    ax.set_ylabel("observed (IPCW)", color=INK_2)
    ax.set_title(
        f"{label}: calibration, {period}",
        loc="left",
        color=INK,
        fontsize=10,
    )
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    from penny_hazard.design import git_commit

    commit = git_commit(require_clean=True)
    config = ev.load_config()
    horizon = config["events"]["horizon"]
    frames = build_frames(config)
    RESULTS.mkdir(parents=True, exist_ok=True)
    by_year, summaries, reliabilities, fits, trials = [], [], [], [], []
    for label, frame in frames.items():
        run = walk_forward(frame, default_models(horizon), horizon)
        year_table = per_year_metrics(run, horizon).assign(event=label)
        summary = paired_summary(run).assign(event=label)
        for name in run["pred"]:
            calibration, reliability = pooled_calibration(run, name, horizon)
            reliabilities.append(reliability.assign(event=label))
            means = year_table[year_table["model"] == name][
                ["uno_c", "auc_5", "auc_20"]
            ].mean()
            for key, value in {**calibration, **means.to_dict()}.items():
                summary.loc[summary["model"] == name, key] = value
        by_year.append(year_table)
        summaries.append(summary)
        fits.append(pd.DataFrame(run["fits"]).assign(event=label))
        plot_reliability(
            pd.concat(reliabilities).query("event == @label"),
            label,
            RESULTS / f"reliability_{label}.png",
        )
        for row in summary.to_dict("records"):
            trials.append(
                {
                    "phase": 5,
                    "event": label,
                    "model": row["model"],
                    "period": "development_walk_forward_2018_2022",
                    "setting": {
                        "horizon": horizon,
                        "price": config["events"]["price"],
                        "kappa": config["events"]["kappa"],
                        "folds": list(FOLD_YEARS),
                    },
                    "brier_20": row["brier_20"],
                    "diff_vs_b2": row["diff_brier_20"],
                    "diff_lo": row["diff_brier_20_lo"],
                    "diff_hi": row["diff_brier_20_hi"],
                    "metrics": {
                        k: v for k, v in row.items() if k not in ("model", "event")
                    },
                }
            )
    by_year = pd.concat(by_year, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    by_year.to_csv(RESULTS / "wf_by_year.csv", index=False)
    summary.to_csv(RESULTS / "wf_summary.csv", index=False)
    pd.concat(reliabilities, ignore_index=True).to_csv(
        RESULTS / "reliability.csv", index=False
    )
    pd.concat(fits, ignore_index=True).to_csv(RESULTS / "wf_fits.csv", index=False)
    append_trials(trials, commit)
    columns = [
        "event",
        "model",
        "brier_20",
        "diff_brier_20",
        "diff_brier_20_lo",
        "diff_brier_20_hi",
        "ibs",
        "uno_c",
        "auc_20",
        "slope",
        "intercept",
        "observed",
        "predicted",
        "design_effect_paired",
        "test_b_se_diff",
    ]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[columns].round(5).to_string(index=False))
        print(pd.concat(fits).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
