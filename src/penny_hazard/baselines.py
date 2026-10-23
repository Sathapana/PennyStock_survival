"""Baseline B2 core: volatility forecasts + random-walk first-passage table (section 6).

Random walk: log price c_{t+k} = c_t + sigma_hat * (Z_1 + ... + Z_k), Z iid N(0, 1),
no drift. The crash event is a first drop of `b` below the running peak (peak from t,
as in events.py). By scaling, P(event by k) depends only on z = b / sigma_hat, so one
Monte-Carlo table over (z, k) with unit steps serves every stock, threshold and event.

Volatility forecasts (daily sigma for the next H bars), from returns <= t only:
- trailing: `sigma` of the universe (60 bars, excludes t)
- ewma: RiskMetrics variance recursion, lambda = 0.94, includes r_t
- har: pooled OLS of log forward realized variance on log past variances over 1, 5 and
  22 bars (+ log price and log dollar volume for "har_liq"); retransformed with the
  smearing factor mean(exp(residual)).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

EWMA_LAMBDA = 0.94
VARIANCE_FLOOR = 1e-6  # (0.1% daily move)^2, keeps log variances finite
HAR_FEATURES = ["log_rv1", "log_rv5", "log_rv22"]
LIQUIDITY_FEATURES = ["log_price", "log_dollar_volume"]


@dataclass
class DrawdownTable:
    z: np.ndarray  # grid of thresholds in units of sigma, ascending, z[0] = 0
    prob: np.ndarray  # prob[i, k-1] = P(drawdown <= -z[i] by bar k)

    def __call__(self, z: np.ndarray, k: int) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        p = np.interp(z, self.z, self.prob[:, k - 1], right=0.0)
        return np.where(z <= 0, 1.0, p)


def simulate_drawdown_table(
    horizon: int,
    n_paths: int = 1_000_000,
    z_max: float = 12.0,
    z_step: float = 0.01,
    seed: int = 0,
    chunk: int = 250_000,
) -> DrawdownTable:
    rng = np.random.default_rng(seed)
    z = np.arange(0, z_max + z_step / 2, z_step)
    counts = np.zeros((len(z), horizon))
    for start in range(0, n_paths, chunk):
        n = min(chunk, n_paths - start)
        level = np.cumsum(rng.standard_normal((n, horizon)), axis=1)
        previous_peak = np.maximum.accumulate(
            np.column_stack([np.zeros(n), level[:, :-1]]), axis=1
        )
        worst = np.minimum.accumulate(level - previous_peak, axis=1)  # <= 0 or > 0
        for k in range(horizon):
            # number of paths with worst drawdown <= -z, for every z on the grid
            depth = np.sort(-worst[:, k])
            counts[:, k] += n - np.searchsorted(depth, z, side="left")
    return DrawdownTable(z, counts / n_paths)


def rw_crash_probability(
    table: DrawdownTable, threshold: np.ndarray, sigma_hat: np.ndarray, k: int
) -> np.ndarray:
    """P(first drop of |threshold| below the running peak by bar k).

    z is rounded so that equal ratios (E1 with trailing sigma) give equal
    probabilities, not ties broken by floating-point noise."""
    z = np.round(-np.asarray(threshold) / np.asarray(sigma_hat), 9)
    return table(z, k)


def add_variance_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-series r_t^2 means over 1/5/22 bars and the EWMA variance, from bars <= t."""
    panel = panel.sort_values(["series", "date"], kind="stable", ignore_index=True)
    log_close = np.log(panel["close"])
    r2 = log_close.groupby(panel["series"]).diff() ** 2
    by_series = r2.groupby(panel["series"])
    out = panel[["series", "date"]].copy()
    out["rv1"] = r2
    out["rv5"] = by_series.transform(lambda x: x.rolling(5, min_periods=5).mean())
    out["rv22"] = by_series.transform(lambda x: x.rolling(22, min_periods=22).mean())
    out["ewma_var"] = by_series.transform(
        lambda x: x.ewm(alpha=1 - EWMA_LAMBDA, adjust=False, min_periods=22).mean()
    )
    return out


def log_variance(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.asarray(values, dtype=float), VARIANCE_FLOOR))


def forward_variance(c0: np.ndarray, fwd_close: np.ndarray) -> np.ndarray:
    """Mean squared log return over t+1..t+H (NaN unless the whole window exists)."""
    steps = np.diff(np.column_stack([c0, fwd_close]), axis=1)
    return np.mean(steps**2, axis=1)


@dataclass
class HAR:
    features: list[str]
    coef: np.ndarray | None = None
    smearing: float = 1.0

    def design(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(frame)), frame[self.features].to_numpy()])

    def fit(self, frame: pd.DataFrame, target_variance: np.ndarray) -> "HAR":
        x, y = self.design(frame), log_variance(target_variance)
        self.coef = np.linalg.lstsq(x, y, rcond=None)[0]
        self.smearing = float(np.mean(np.exp(y - x @ self.coef)))
        return self

    def predict_sigma(self, frame: pd.DataFrame) -> np.ndarray:
        return np.sqrt(np.exp(self.design(frame) @ self.coef) * self.smearing)
