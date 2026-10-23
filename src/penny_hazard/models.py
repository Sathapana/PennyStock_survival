"""Level 2 interpretable models on the 22 frozen features (PROJECT.md section 6).

Pre-specified in PROJECT.md section 6.1 before any of these models saw an outcome:
- Preprocessing per training set (ported from the sibling): winsorize at the training
  1% / 99% quantiles, median-impute with missing flags, standardize.
- Cox PH (lifelines, Efron ties) on the 22 features. Proportional-hazards check first
  (`ph-check`, all development landmarks, scaled Schoenfeld residuals vs rank of time):
  if any covariate rejects at 0.05 / 22, the Cox model is stratified by sigma tercile
  (tercile edges from the training set).
- Discrete-time hazard: person-period rows (bars 1..T of every training landmark),
  unpenalized logistic regression (lbfgs, P5): logit h(k | x) = eta(x) + gamma(k), with a
  cubic B-spline in k (5 knots), cubic B-splines (3 quantile knots) for 5 main features
  chosen a priori (sigma, sigma_10_over_60, ret_20_z, drawdown_20, log_dollar_volume)
  and the other 17 linear. Standard errors from a chunked Hessian (final fit only).

Usage: uv run python -m penny_hazard.models {ph-check, develop, validate}
  (clean git tree; develop/validate append to trials_log.csv)
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.features import BINARY_FEATURES, FEATURES

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results" / "models"
PH_DECISION = RESULTS / "ph_check.json"
SPLINE_FEATURES = [
    "sigma",
    "sigma_10_over_60",
    "ret_20_z",
    "drawdown_20",
    "log_dollar_volume",
]
CONTINUOUS = [f for f in FEATURES if f not in BINARY_FEATURES]


@dataclass
class Preprocessor:
    """Winsorize 1/99%, median-impute + missing flags, standardize; fitted on train."""

    continuous: list[str]
    binary: list[str]
    bounds: dict = field(default_factory=dict)
    medians: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    mean: pd.Series | None = None
    std: pd.Series | None = None

    def fit(self, frame: pd.DataFrame) -> "Preprocessor":
        for c in self.continuous:
            self.bounds[c] = tuple(frame[c].quantile([0.01, 0.99]))
        clipped = self._clip(frame)
        cols = self.continuous + self.binary
        self.medians = clipped[cols].median().to_dict()
        self.flags = [c for c in cols if frame[c].isna().any()]
        matrix = self._impute(clipped)
        self.mean, self.std = matrix.mean(), matrix.std().replace(0, 1.0)
        return self

    def _clip(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        for c, (lo, hi) in self.bounds.items():
            out[c] = out[c].clip(lo, hi)
        return out

    def _impute(self, frame: pd.DataFrame) -> pd.DataFrame:
        cols = self.continuous + self.binary
        out = frame[cols].fillna(self.medians)
        for c in self.flags:
            out[f"{c}_missing"] = frame[c].isna().astype(float)
        return out

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return (self._impute(self._clip(frame)) - self.mean) / self.std


def sigma_terciles(sigma: pd.Series, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, sigma.to_numpy(), side="right")


class CoxFeatures:
    """Cox PH on the 22 preprocessed features, optionally stratified by sigma tercile."""

    def __init__(self, horizon: int, stratify_sigma: bool = False):
        self.horizon = horizon
        self.stratify_sigma = stratify_sigma
        self.name = "L2_cox_strat" if stratify_sigma else "L2_cox"

    def design(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = self.pre.transform(frame).reset_index(drop=True)
        if self.stratify_sigma:
            x["sigma_tercile"] = sigma_terciles(frame["sigma"], self.edges)
        return x

    def fit(self, train: pd.DataFrame, g=None) -> "CoxFeatures":
        from lifelines import CoxPHFitter

        self.pre = Preprocessor(CONTINUOUS, BINARY_FEATURES).fit(train)
        self.edges = train["sigma"].quantile([1 / 3, 2 / 3]).to_numpy()
        data = self.design(train)
        data["T"] = train["time"].to_numpy()
        data["E"] = train["event"].to_numpy()
        strata = ["sigma_tercile"] if self.stratify_sigma else None
        self.model = CoxPHFitter().fit(data, "T", "E", strata=strata)
        self.data = data
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.design(frame)
        surv = self.model.predict_survival_function(
            x, times=np.arange(1, self.horizon + 1)
        )
        # with strata, lifelines returns the columns grouped by stratum
        return 1 - surv[x.index].to_numpy().T

    def summary(self) -> pd.DataFrame:
        s = self.model.summary
        return pd.DataFrame(
            {
                "term": s.index,
                "coef": s["coef"].to_numpy(),
                "se": s["se(coef)"].to_numpy(),
                "hazard_ratio": s["exp(coef)"].to_numpy(),
                "p": s["p"].to_numpy(),
            }
        )


def ph_test(model: CoxFeatures) -> pd.DataFrame:
    """Scaled Schoenfeld residuals vs rank of time, per covariate."""
    from lifelines.statistics import proportional_hazard_test

    result = proportional_hazard_test(model.model, model.data, time_transform="rank")
    table = result.summary.reset_index()
    return table.rename(columns={table.columns[0]: "term"})[
        ["term", "test_statistic", "p"]
    ]


def person_period(
    time: np.ndarray, event: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(landmark index, bar k, outcome) for bars 1..T of every landmark."""
    time = np.asarray(time, dtype=int)
    idx = np.repeat(np.arange(len(time)), time)
    starts = np.repeat(np.cumsum(time) - time, time)
    k = np.arange(len(idx)) - starts + 1
    y = (np.asarray(event, dtype=bool)[idx] & (k == time[idx])).astype(float)
    return idx, k, y


class DiscreteHazard:
    """logit h(k | x) = eta(x) + gamma(k); splines for k and the 5 main features."""

    name = "L2_dth"

    def __init__(self, horizon: int, compute_se: bool = False, chunk: int = 500_000):
        self.horizon = horizon
        self.compute_se = compute_se
        self.chunk = chunk

    def landmark_design(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.pre.transform(frame)
        linear = x[[c for c in x.columns if c not in SPLINE_FEATURES]].to_numpy()
        splines = [
            self.splines[c].transform(x[[c]].to_numpy()) for c in SPLINE_FEATURES
        ]
        return np.column_stack([linear, *splines])

    def fit(self, train: pd.DataFrame, g=None) -> "DiscreteHazard":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import SplineTransformer

        self.pre = Preprocessor(CONTINUOUS, BINARY_FEATURES).fit(train)
        x = self.pre.transform(train)
        self.splines = {
            c: SplineTransformer(
                n_knots=3,
                degree=3,
                knots="quantile",
                include_bias=False,
                extrapolation="linear",
            ).fit(x[[c]].to_numpy())
            for c in SPLINE_FEATURES
        }
        self.k_spline = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(
            np.arange(1, self.horizon + 1)[:, None]
        )
        self.k_basis = self.k_spline.transform(np.arange(1, self.horizon + 1)[:, None])
        self.linear_names = [c for c in x.columns if c not in SPLINE_FEATURES]
        land = self.landmark_design(train)
        idx, k, y = person_period(train["time"].to_numpy(), train["event"].to_numpy())
        design = np.column_stack([land[idx], self.k_basis[k - 1]])
        self.model = LogisticRegression(C=np.inf, max_iter=1000).fit(design, y)
        self.rows = len(y)
        self.n_land = land.shape[1]
        self.se = self._standard_errors(design) if self.compute_se else None
        return self

    def _standard_errors(self, design: np.ndarray) -> np.ndarray:
        """sqrt(diag(inverse Fisher information)), accumulated in chunks."""
        full_dim = design.shape[1] + 1
        info = np.zeros((full_dim, full_dim))
        for start in range(0, len(design), self.chunk):
            block = np.column_stack(
                [
                    np.ones(min(self.chunk, len(design) - start)),
                    design[start : start + self.chunk],
                ]
            )
            p = 1 / (
                1 + np.exp(-(block @ np.r_[self.model.intercept_, self.model.coef_[0]]))
            )
            info += (block * (p * (1 - p))[:, None]).T @ block
        return np.sqrt(np.diag(np.linalg.pinv(info)))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        coef = self.model.coef_[0]
        eta = (
            self.landmark_design(frame) @ coef[: self.n_land] + self.model.intercept_[0]
        )
        gamma = self.k_basis @ coef[self.n_land :]
        hazard = 1 / (1 + np.exp(-(eta[:, None] + gamma[None, :])))
        return 1 - np.cumprod(1 - hazard, axis=1)

    def summary(self) -> pd.DataFrame:
        """Linear terms (per training SD) with standard errors when computed."""
        coef = self.model.coef_[0][: len(self.linear_names)]
        out = pd.DataFrame(
            {"term": self.linear_names, "coef": coef, "odds_ratio": np.exp(coef)}
        )
        if self.se is not None:
            out["se"] = self.se[1 : len(self.linear_names) + 1]
            out["z"] = out["coef"] / out["se"]
        return out


# --------------------------------------------------------------------------- runners


def load_ph_decision() -> dict:
    if not PH_DECISION.exists():
        raise FileNotFoundError("run `python -m penny_hazard.models ph-check` first")
    return json.loads(PH_DECISION.read_text(encoding="utf-8"))


def run_ph_check(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import EVENTS, build_frames

    horizon = config["events"]["horizon"]
    frames = build_frames(config, ("development",), with_features=True)
    tables, decision = (
        [],
        {"commit": commit, "alpha": 0.05 / len(FEATURES), "events": {}},
    )
    for label in EVENTS:
        model = CoxFeatures(horizon).fit(frames[label])
        table = ph_test(model).assign(event=label)
        violated = bool((table["p"] < decision["alpha"]).any())
        decision["events"][label] = {
            "violated": violated,
            "stratify_sigma": violated,
            "rejecting_terms": table.loc[
                table["p"] < decision["alpha"], "term"
            ].tolist(),
        }
        tables.append(table)
        print(table.round(4).to_string(index=False))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(RESULTS / "ph_check.csv", index=False)
    PH_DECISION.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


def candidate_models(horizon: int, stratify: bool, compute_se: bool = False) -> list:
    return [
        CoxFeatures(horizon, stratify_sigma=stratify),
        DiscreteHazard(horizon, compute_se),
    ]


def summarize_run(
    run: dict, horizon: int, label: str, n_boot: int = 1000
) -> pd.DataFrame:
    from penny_hazard.walkforward import (
        paired_summary,
        per_year_metrics,
        pooled_calibration,
    )

    summary = paired_summary(run, n_boot=n_boot).assign(event=label)
    by_split = per_year_metrics(run, horizon)
    for name in run["pred"]:
        calibration, _ = pooled_calibration(run, name, horizon)
        means = by_split[by_split["model"] == name][["uno_c", "auc_5", "auc_20"]].mean()
        for key, value in {**calibration, **means.to_dict()}.items():
            summary.loc[summary["model"] == name, key] = value
    return summary


def trial_rows(
    summary: pd.DataFrame, period: str, setting: dict, phase: int = 6
) -> list[dict]:
    return [
        {
            "phase": phase,
            "event": row["event"],
            "model": row["model"],
            "period": period,
            "setting": setting,
            "brier_20": row["brier_20"],
            "diff_vs_b2": row["diff_brier_20"],
            "diff_lo": row["diff_brier_20_lo"],
            "diff_hi": row["diff_brier_20_hi"],
            "metrics": {k: v for k, v in row.items() if k not in ("model", "event")},
        }
        for row in summary.to_dict("records")
    ]


def adds_value(row: pd.Series) -> bool:
    """PROJECT.md section 7.3: Brier better than B2 with the CI excluding 0, and a
    calibration slope in [0.8, 1.2]."""
    return bool(row["diff_brier_20_hi"] < 0 and 0.8 <= row["slope"] <= 1.2)


def run_develop(config: dict, commit: str) -> None:
    from penny_hazard.baselines import RandomWalkBaseline, simulate_drawdown_table
    from penny_hazard.walkforward import (
        EVENTS,
        append_trials,
        build_frames,
        walk_forward,
    )

    horizon = config["events"]["horizon"]
    ph = load_ph_decision()["events"]
    frames = build_frames(config, ("development",), with_features=True)
    table = simulate_drawdown_table(horizon)
    summaries, trials = [], []
    for label in EVENTS:
        models = [
            RandomWalkBaseline(horizon, "gaussian", recalibrate=True, table=table),
            *candidate_models(horizon, ph[label]["stratify_sigma"]),
        ]
        run = walk_forward(frames[label], models, horizon)
        summary = summarize_run(run, horizon, label)
        summaries.append(summary)
        trials += trial_rows(
            summary[summary["model"] != "B2_recal"],
            "development_walk_forward_2018_2022",
            {
                "stratify_sigma": ph[label]["stratify_sigma"],
                "spline_features": SPLINE_FEATURES,
            },
        )
    summary = pd.concat(summaries, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "develop_summary.csv", index=False)
    append_trials(trials, commit)
    print_summary(summary)


def validation_split(frame: pd.DataFrame, config: dict) -> list:
    """Train on all development landmarks, test on validation after the embargo."""
    from penny_hazard import events as ev

    calendar = pd.DatetimeIndex(
        pd.read_parquet(ev.PROCESSED / "calendar.parquet")["date"]
    )
    start = pd.Timestamp(config["splits"]["validation"][0])
    first = calendar[calendar.searchsorted(start) + config["splits"]["embargo_bars"]]
    train = (frame["period"] == "development").to_numpy()
    test = ((frame["period"] == "validation") & (frame["date"] >= first)).to_numpy()
    return [("validation", train, test)]


def run_validate(config: dict, commit: str) -> None:
    from penny_hazard.walkforward import (
        EVENTS,
        append_trials,
        build_frames,
        walk_forward,
    )

    horizon = config["events"]["horizon"]
    ph = load_ph_decision()["events"]
    frames = build_frames(config, ("development", "validation"), with_features=True)
    summaries, trials, coefficients = [], [], []
    from penny_hazard.walkforward import default_models

    for label in EVENTS:
        frame = frames[label]
        candidates = candidate_models(
            horizon, ph[label]["stratify_sigma"], compute_se=True
        )
        models = default_models(horizon) + candidates
        run = walk_forward(
            frame, models, horizon, splits=validation_split(frame, config)
        )
        summary = summarize_run(run, horizon, label)
        names = [m.name for m in candidates]
        level2 = summary[summary["model"].isin(names)]
        selected = level2.sort_values("brier_20").iloc[0]
        summary["selected"] = summary["model"] == selected["model"]
        summary["adds_value"] = summary.apply(adds_value, axis=1)
        summaries.append(summary)
        for model in candidates:
            coefficients.append(model.summary().assign(event=label, model=model.name))
        trials += trial_rows(
            summary,
            "validation_2023_2024",
            {
                "train": "development",
                "embargo_bars": config["splits"]["embargo_bars"],
                "stratify_sigma": ph[label]["stratify_sigma"],
            },
        )
    summary = pd.concat(summaries, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "validation_summary.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(
        RESULTS / "validation_coefficients.csv", index=False
    )
    append_trials(trials, commit)
    print_summary(summary)
    for row in summary[summary["selected"]].itertuples():
        print(
            f"{row.event}: selected {row.model}; adds value over B2 (section 7.3): "
            f"{row.adds_value} (diff {row.diff_brier_20:.5f} "
            f"[{row.diff_brier_20_lo:.5f}, {row.diff_brier_20_hi:.5f}], slope {row.slope:.2f})"
        )


def print_summary(summary: pd.DataFrame) -> None:
    columns = [
        c
        for c in [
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
            "selected",
            "adds_value",
        ]
        if c in summary
    ]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[columns].round(5).to_string(index=False))


def main() -> None:
    from penny_hazard import events as ev
    from penny_hazard.design import git_commit

    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["ph-check", "develop", "validate"])
    args = parser.parse_args()
    commit = git_commit(require_clean=True)
    config = ev.load_config()
    {"ph-check": run_ph_check, "develop": run_develop, "validate": run_validate}[
        args.step
    ](config, commit)


if __name__ == "__main__":
    main()
