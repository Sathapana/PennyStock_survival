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
    df: float | None = None,
) -> DrawdownTable:
    """Unit-variance steps: N(0, 1), or Student-t with `df` degrees of freedom scaled
    to variance 1 (so sigma_hat keeps its meaning; level 1 of the ladder)."""
    rng = np.random.default_rng(seed)
    z = np.arange(0, z_max + z_step / 2, z_step)
    counts = np.zeros((len(z), horizon))
    for start in range(0, n_paths, chunk):
        n = min(chunk, n_paths - start)
        if df is None:
            steps = rng.standard_normal((n, horizon))
        else:
            steps = rng.standard_t(df, (n, horizon)) * np.sqrt((df - 2) / df)
        level = np.cumsum(steps, axis=1)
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


# --------------------------------------------------------------------------- models
# Every baseline has fit(train, g) and predict(frame) -> F, F[:, k-1] = P(event by k).
# Frames carry: time, event, sigma, threshold (log drop that defines the event),
# HAR inputs (log_rv1, log_rv5, log_rv22), fwd_var (training target) and ret_1_z.


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class KaplanMeierBaseline:
    """B0: the training Kaplan-Meier curve, the same for every landmark."""

    name = "B0_km"

    def __init__(self, horizon: int):
        self.horizon = horizon

    def fit(self, train: pd.DataFrame, g=None) -> "KaplanMeierBaseline":
        from penny_hazard.km import kaplan_meier

        surv = kaplan_meier(train["time"], train["event"], self.horizon)
        self.incidence = 1 - surv[1:]
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile(self.incidence, (len(frame), 1))


class CoxSigma:
    """B1: Cox proportional hazards on log sigma_t (Efron ties)."""

    name = "B1_cox_sigma"

    def __init__(self, horizon: int):
        self.horizon = horizon

    def fit(self, train: pd.DataFrame, g=None) -> "CoxSigma":
        from lifelines import CoxPHFitter

        data = pd.DataFrame(
            {
                "T": train["time"].to_numpy(),
                "E": train["event"].to_numpy(),
                "log_sigma": np.log(train["sigma"].to_numpy()),
            }
        )
        self.model = CoxPHFitter().fit(data, "T", "E")
        self.coef = float(self.model.params_["log_sigma"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = pd.DataFrame({"log_sigma": np.log(frame["sigma"].to_numpy())})
        surv = self.model.predict_survival_function(
            x, times=np.arange(1, self.horizon + 1)
        )
        return 1 - surv.to_numpy().T


def fit_student_t_df(z: np.ndarray, sample: int = 50_000, seed: int = 0) -> float:
    """Degrees of freedom of a Student-t (location 0, free scale) fitted to z."""
    from scipy import stats

    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) > sample:
        z = np.random.default_rng(seed).choice(z, sample, replace=False)
    df, _, _ = stats.t.fit(z, floc=0)
    return float(max(df, 2.1))


class RandomWalkBaseline:
    """B2 (Gaussian steps) and level 1 (Student-t steps): HAR forecast -> first-passage
    table; optionally a logistic recalibration per bar k fitted on the training set
    (IPCW weights), made non-decreasing in k."""

    def __init__(
        self,
        horizon: int,
        steps: str = "gaussian",
        recalibrate: bool = True,
        table: DrawdownTable | None = None,
        n_paths: int = 1_000_000,
    ):
        self.horizon = horizon
        self.steps = steps
        self.recalibrate = recalibrate
        self.table = table
        self.n_paths = n_paths
        level = "B2" if steps == "gaussian" else "L1_t"
        self.name = f"{level}_{'recal' if recalibrate else 'raw'}"

    def raw(self, frame: pd.DataFrame) -> np.ndarray:
        sigma_hat = self.har.predict_sigma(frame)
        z = np.round(-frame["threshold"].to_numpy() / sigma_hat, 9)
        return np.column_stack([self.table(z, k) for k in range(1, self.horizon + 1)])

    def fit(self, train: pd.DataFrame, g=None) -> "RandomWalkBaseline":
        from sklearn.linear_model import LogisticRegression

        from penny_hazard.evaluate import calibration_rows, censoring_km

        full = train["fwd_var"].notna() & train[HAR_FEATURES].notna().all(axis=1)
        self.har = HAR(HAR_FEATURES).fit(train[full], train.loc[full, "fwd_var"])
        self.df = None
        if self.steps == "t":
            self.df = fit_student_t_df(train["ret_1_z"].to_numpy())
            self.table = simulate_drawdown_table(
                self.horizon, n_paths=self.n_paths, z_max=40.0, df=self.df
            )
        elif self.table is None:
            self.table = simulate_drawdown_table(self.horizon, n_paths=self.n_paths)
        self.coefs = None
        if self.recalibrate:
            time, event = train["time"].to_numpy(), train["event"].to_numpy()
            g = g or censoring_km(time, event, horizon=self.horizon)
            p = self.raw(train)
            self.coefs = []
            for k in range(1, self.horizon + 1):
                rows = calibration_rows(
                    time, event, p[:, k - 1], t=k, horizon=self.horizon, g=g
                )
                fit = LogisticRegression(C=np.inf, max_iter=1000).fit(
                    _logit(rows["p"])[:, None], rows["y"], sample_weight=rows["w"]
                )
                self.coefs.append((float(fit.intercept_[0]), float(fit.coef_[0, 0])))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        p = self.raw(frame)
        if not self.recalibrate:
            return p
        out = np.column_stack(
            [
                1 / (1 + np.exp(-(a + b * _logit(p[:, k]))))
                for k, (a, b) in enumerate(self.coefs)
            ]
        )
        return np.maximum.accumulate(out, axis=1)
