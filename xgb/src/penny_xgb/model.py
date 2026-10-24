"""Discrete-time hazard with gradient-boosted trees (PennyStock_survival APPROACHES.md
section 9).

Person-period rows (one per landmark and bar k = 1..T, target 1 at the event bar), the
22 frozen features as they are plus k as an input, XGBoost `binary:logistic` with the
`hist` method. h(k | x) = sigmoid(f(x, k)); S(k | x) = prod_{j <= k} (1 - h(j | x)).
Same walk-forward contract as every model of the main project: fit(train, g) and
predict(frame) -> F(k), k = 1..horizon, rows in input order, non-decreasing in k.
"""

import numpy as np
import pandas as pd

from penny_hazard.features import FEATURES
from penny_hazard.models import person_period

INPUTS = [*FEATURES, "k"]
FIXED = {  # section 9.3, fixed
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "max_bin": 256,
}
GRID = [  # section 9.3, simpler first (tie-breaking order)
    {"max_depth": 3, "min_child_weight": 100},
    {"max_depth": 3, "min_child_weight": 20},
    {"max_depth": 6, "min_child_weight": 100},
    {"max_depth": 6, "min_child_weight": 20},
]
MAX_ROUNDS = 3000
EARLY_STOPPING = 100


def person_period_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(features + k, outcome) for bars 1..T of every landmark (as level 2)."""
    idx, k, y = person_period(frame["time"].to_numpy(), frame["event"].to_numpy())
    x = frame[FEATURES].to_numpy(np.float32)
    return np.column_stack([x[idx], k.astype(np.float32)]), y


class DiscreteTimeXGB:
    """Gradient-boosted discrete-time hazard; `rounds` fixes the round count (after
    tuning), otherwise `monitor` drives early stopping (tuning only)."""

    name = "X1_xgb_dth"

    def __init__(
        self,
        horizon: int,
        max_depth: int = 3,
        min_child_weight: float = 100,
        max_rounds: int = MAX_ROUNDS,
        early_stopping: int = EARLY_STOPPING,
        rounds: int | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.horizon = horizon
        self.params = {
            **FIXED,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "seed": seed,
            "device": device,
        }
        self.max_rounds, self.early_stopping, self.rounds = (
            max_rounds,
            early_stopping,
            rounds,
        )

    def fit(self, train: pd.DataFrame, g=None, monitor: pd.DataFrame | None = None):
        import xgboost as xgb

        x, y = person_period_matrix(train)
        dtrain = xgb.QuantileDMatrix(x, y, feature_names=INPUTS)
        if monitor is not None and self.rounds is None:
            xm, ym = person_period_matrix(monitor)
            dmon = xgb.QuantileDMatrix(xm, ym, ref=dtrain, feature_names=INPUTS)
            self.booster = xgb.train(
                self.params,
                dtrain,
                num_boost_round=self.max_rounds,
                evals=[(dmon, "tune_test")],
                early_stopping_rounds=self.early_stopping,
                verbose_eval=False,
            )
            self.best_rounds = self.booster.best_iteration + 1
        else:
            n = self.rounds or self.max_rounds
            self.booster = xgb.train(self.params, dtrain, num_boost_round=n)
            self.best_rounds = n
        self.train_rows = len(y)
        return self

    def _landmark_rows(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[FEATURES].to_numpy(np.float32)
        k = np.tile(np.arange(1, self.horizon + 1, dtype=np.float32), len(frame))
        return np.column_stack([np.repeat(x, self.horizon, axis=0), k])

    def hazard(self, frame: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        d = xgb.DMatrix(self._landmark_rows(frame), feature_names=INPUTS)
        h = self.booster.predict(d, iteration_range=(0, self.best_rounds))
        return h.reshape(len(frame), self.horizon)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return 1 - np.cumprod(1 - self.hazard(frame), axis=1)

    def contributions(self, frame: pd.DataFrame) -> pd.DataFrame:
        """SHAP contributions per input (log-odds of the hazard), person-period rows."""
        import xgboost as xgb

        d = xgb.DMatrix(self._landmark_rows(frame), feature_names=INPUTS)
        c = self.booster.predict(
            d, iteration_range=(0, self.best_rounds), pred_contribs=True
        )
        return pd.DataFrame(c, columns=[*INPUTS, "bias"])
