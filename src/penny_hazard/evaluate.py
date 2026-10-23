"""Survival metrics with censoring weights (PROJECT.md section 7.2).

Conventions (discrete bars, k = 1..H):
- `time` is the event bar, or the last bar observed without an event (censoring).
  A landmark followed through all H bars has time = H, event = False: it is a survivor
  at H, not a censoring before H (`horizon` argument).
- G(t) = P(censoring time > t), Kaplan-Meier on the censored landmarks (time < H only),
  events at a bar counted before censorings at the same bar. G is estimated on the
  training landmarks and passed in, or on the evaluated sample when not given.
- Optional `weights` (block-bootstrap multiplicities) enter every sum.

Functions: censoring_km, brier_ipcw, uno_c, calibration_ipcw, block_bootstrap.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


@dataclass
class StepFunction:
    """Right-continuous step function: value at t = values[last x <= t], 1 before."""

    x: np.ndarray
    values: np.ndarray

    def at(self, t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.x, np.asarray(t, dtype=float), side="right")
        return np.concatenate([[1.0], self.values])[i]

    def before(self, t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.x, np.asarray(t, dtype=float), side="left")
        return np.concatenate([[1.0], self.values])[i]


def _weights(n: int, weights: np.ndarray | None) -> np.ndarray:
    return np.ones(n) if weights is None else np.asarray(weights, dtype=float)


def censoring_km(
    time: np.ndarray,
    event: np.ndarray,
    horizon: float | None = None,
    weights: np.ndarray | None = None,
) -> StepFunction:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    w = _weights(len(time), weights)
    censored = ~event if horizon is None else ~event & (time < horizon)
    x = np.unique(time[censored])
    order = np.argsort(time)
    t_sorted, w_sorted = time[order], w[order]
    total = w.sum()
    at_risk = (
        total
        - np.concatenate([[0], np.cumsum(w_sorted)])[
            np.searchsorted(t_sorted, x, side="left")
        ]
    )
    ev_at = np.bincount(
        np.searchsorted(x, time[event & np.isin(time, x)]),
        weights=w[event & np.isin(time, x)],
        minlength=len(x),
    )
    cens_at = np.bincount(
        np.searchsorted(x, time[censored]), weights=w[censored], minlength=len(x)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(at_risk - ev_at > 0, 1 - cens_at / (at_risk - ev_at), 1.0)
    return StepFunction(x, np.cumprod(factor))


def brier_ipcw(
    time: np.ndarray,
    event: np.ndarray,
    surv: np.ndarray,
    t: float,
    horizon: float | None = None,
    g: StepFunction | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """IPCW Brier score of the survival probability `surv` = S(t | x)."""
    w = _weights(len(time), weights)
    g = g or censoring_km(time, event, horizon, weights)
    score = brier_contributions(time, event, surv, t, horizon=horizon, g=g)
    return float(np.sum(w * score) / w.sum())


def _status_at(time, event, t, horizon):
    died = event & (time <= t)
    alive = (time >= t if horizon is not None and t >= horizon else time > t) & ~died
    return died, alive


def brier_contributions(
    time: np.ndarray,
    event: np.ndarray,
    surv: np.ndarray,
    t: float,
    g: StepFunction,
    horizon: float | None = None,
) -> np.ndarray:
    """Per-landmark IPCW Brier terms; their mean is the Brier score at t."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    died, alive = _status_at(time, event, t, horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(died, surv**2 / g.before(time), 0.0) + np.where(
            alive, (1 - surv) ** 2 / g.at(np.full(len(time), t)), 0.0
        )


def auc_ipcw(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    t: float,
    horizon: float | None = None,
    g: StepFunction | None = None,
) -> float:
    """Cumulative/dynamic AUC at t: cases = event by t (weight 1 / G(T_i)), controls =
    still event-free at t (survivors followed through H count when t >= horizon)."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    g = g or censoring_km(time, event, horizon)
    cases, controls = _status_at(time, event, t, horizon)
    r_ctrl = np.sort(risk[controls])
    lo = np.searchsorted(r_ctrl, risk[cases], side="left")
    hi = np.searchsorted(r_ctrl, risk[cases], side="right")
    w = 1 / g.at(time[cases])
    return float(np.sum(w * (lo + 0.5 * (hi - lo))) / (np.sum(w) * len(r_ctrl)))


def uno_c(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    tau: float,
    horizon: float | None = None,
    g: StepFunction | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Uno's concordance: pairs (i event at T_i <= tau, j still at risk after T_i),
    weighted by G(T_i-)^-2; higher risk should fail first; risk ties count 1/2."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    w = _weights(len(time), weights)
    g = g or censoring_km(time, event, horizon, weights)
    numerator = denominator = 0.0
    for s in np.unique(time[event & (time <= tau)]):
        cases = event & (time == s) & (w > 0)
        controls = (time > s) | ((time == s) & ~event)
        r_ctrl, w_ctrl = risk[controls], w[controls]
        order = np.argsort(r_ctrl)
        r_ctrl, cum = r_ctrl[order], np.concatenate([[0], np.cumsum(w_ctrl[order])])
        lo = cum[np.searchsorted(r_ctrl, risk[cases], side="left")]
        hi = cum[np.searchsorted(r_ctrl, risk[cases], side="right")]
        g2 = g.before(np.array([s]))[0] ** 2
        numerator += np.sum(w[cases] * (lo + 0.5 * (hi - lo))) / g2
        denominator += np.sum(w[cases]) * cum[-1] / g2
    return float(numerator / denominator) if denominator > 0 else np.nan


def calibration_rows(
    time: np.ndarray,
    event: np.ndarray,
    prob: np.ndarray,
    t: float,
    horizon: float | None = None,
    g: StepFunction | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Landmarks with a known status at t: outcome, probability and 1 / G weight."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    w = _weights(len(time), weights)
    g = g or censoring_km(time, event, horizon, weights)
    died = event & (time <= t)
    alive = (time >= t if horizon is not None and t >= horizon else time > t) & ~died
    known = (died | alive) & (w > 0)
    p = np.clip(np.asarray(prob, dtype=float), 1e-9, 1 - 1e-9)
    ipcw = np.where(died, 1 / g.before(time), 1 / g.at(np.full(len(time), t)))
    return {"y": died[known].astype(int), "p": p[known], "w": (w * ipcw)[known]}


def calibration_fit(rows: dict[str, np.ndarray]) -> dict:
    """Slope and intercept of a weighted logistic fit of the outcome on logit(p).

    Slope is NaN when the predictions do not vary (a constant has no slope)."""
    y, p, sample_weight = rows["y"], rows["p"], rows["w"]
    logit = np.log(p / (1 - p))
    observed = np.average(y, weights=sample_weight)
    predicted = np.average(p, weights=sample_weight)
    if np.ptp(logit) < 1e-12:
        slope, intercept = np.nan, np.nan
    else:
        fit = LogisticRegression(C=np.inf, max_iter=1000).fit(
            logit[:, None], y, sample_weight=sample_weight
        )
        slope, intercept = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    return {
        "slope": slope,
        "intercept": intercept,
        "observed": float(observed),
        "predicted": float(predicted),
    }


def calibration_ipcw(
    time: np.ndarray,
    event: np.ndarray,
    prob: np.ndarray,
    t: float,
    horizon: float | None = None,
    g: StepFunction | None = None,
    weights: np.ndarray | None = None,
) -> dict:
    """Calibration slope / intercept of 1{event by t} on logit(prob), IPCW-weighted."""
    return calibration_fit(
        calibration_rows(time, event, prob, t, horizon=horizon, g=g, weights=weights)
    )


def block_bootstrap(
    statistic: Callable[[np.ndarray], float | dict],
    blocks: pd.Series | np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Replicates of `statistic(weights)`, resampling whole blocks (calendar months).

    weights[i] = number of times the block of landmark i was drawn."""
    codes, uniques = pd.factorize(np.asarray(blocks))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        drawn = np.bincount(
            rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques)
        )
        out.append(statistic(drawn[codes].astype(float)))
    return np.asarray(out)
