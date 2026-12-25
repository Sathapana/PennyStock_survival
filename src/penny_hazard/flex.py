"""Phase 7 flexible models (APPROACHES.md section 3): RSF, DeepSurv, WTTE-RNN.

Every model follows the walk-forward contract (APPROACHES.md section 2.1): `fit(train,
g=None)` and `predict(frame)` returning F(k | x) = 1 - S(k | x) for k = 1..horizon, one
row per input landmark in input row order, non-decreasing in k. Neural fits also take
`monitor` (a held-out frame) for early stopping during tuning only.

- RSF: scikit-survival, a uniform subsample of <= 50,000 training landmarks.
- DeepSurv: own PyTorch code. Cox partial likelihood with Efron ties, stratified by sigma
  tercile (the PROJECT.md section 6.1 rule after the Phase 6 PH check), full batch,
  Breslow baseline per stratum.
- WTTE-RNN: one LSTM layer on 60-bar sequences (sequences.py) plus log sigma, Weibull
  output, discrete Weibull likelihood. Checkpoints every epoch, resumes after a crash.
"""

import hashlib
import json
import os
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.features import BINARY_FEATURES
from penny_hazard.models import CONTINUOUS, Preprocessor, sigma_terciles

ROOT = Path(__file__).parents[2]
CHECKPOINTS = Path(
    os.environ.get(
        "PENNY_CHECKPOINTS", ROOT / "data" / "derived" / "flex" / "checkpoints"
    )
)


class SimulatedCrash(RuntimeError):
    """Raised by tests to interrupt a fit after a given epoch."""


def torch_setup(seed: int):
    """Seed torch and ask for deterministic kernels. On a GPU an operation without one
    only warns (APPROACHES.md section 6.4: the run then says so); on the CPU it raises."""
    # needed by deterministic CUDA matrix products; read when CUDA is first used
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=torch.cuda.is_available())
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def machine_info() -> dict:
    import platform

    import torch

    cuda = torch.cuda.is_available()
    return {
        "machine": "colab" if "COLAB_RELEASE_TAG" in os.environ else "local",
        "device": torch.cuda.get_device_name(0)
        if cuda
        else platform.processor() or "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(),
    }


def monotone(f: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.clip(f, 0.0, 1.0), axis=1)


# --------------------------------------------------------------------------- RSF


class RandomSurvivalForestModel:
    """Random survival forest on the preprocessed 22 features (<= 50k landmarks)."""

    name = "L3_rsf"

    def __init__(
        self,
        horizon: int,
        min_samples_leaf: int = 200,
        max_features="sqrt",
        n_estimators: int = 300,
        max_rows: int = 50_000,
        seed: int = 0,
        n_jobs: int = 8,
    ):
        self.horizon = horizon
        self.params = {
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "n_estimators": n_estimators,
        }
        self.max_rows, self.seed, self.n_jobs = max_rows, seed, n_jobs

    def fit(self, train: pd.DataFrame, g=None, monitor=None):
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv

        self.pre = Preprocessor(CONTINUOUS, BINARY_FEATURES).fit(train)
        n = min(self.max_rows, len(train))
        rows = np.sort(
            np.random.default_rng(self.seed).choice(len(train), n, replace=False)
        )
        sub = train.iloc[rows]
        x = self.pre.transform(sub).to_numpy(np.float32)
        y = Surv.from_arrays(sub["event"].to_numpy(bool), sub["time"].to_numpy(float))
        self.model = RandomSurvivalForest(
            **self.params, n_jobs=self.n_jobs, random_state=self.seed
        ).fit(x, y)
        self.columns = list(self.pre.transform(sub.iloc[:1]).columns)
        self.n_train = n
        return self

    def survival_at_k(self, x: np.ndarray, chunk: int = 20_000) -> np.ndarray:
        times = self.model.unique_times_
        idx = np.searchsorted(times, np.arange(1, self.horizon + 1), side="right") - 1
        out = []
        for start in range(0, len(x), chunk):
            s = self.model.predict_survival_function(
                x[start : start + chunk], return_array=True
            )
            out.append(np.where(idx >= 0, s[:, np.maximum(idx, 0)], 1.0))
        return np.vstack(out)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.pre.transform(frame).to_numpy(np.float32)
        return monotone(1 - self.survival_at_k(x))


# --------------------------------------------------------------------------- DeepSurv


class EfronIndex:
    """Group bookkeeping for the stratified Efron partial likelihood in discrete time.

    group = stratum * horizon + (time - 1). For every event: its group and l / d, where
    l = 0..d-1 is its rank among the d events of its group."""

    def __init__(self, time, event, strata, n_strata: int, horizon: int):
        time = np.asarray(time, dtype=np.int64)
        event = np.asarray(event, dtype=bool)
        strata = np.asarray(strata, dtype=np.int64)
        self.n_strata, self.horizon = n_strata, horizon
        self.group = strata * horizon + time - 1
        self.event = event
        ev_group = np.sort(self.group[event], kind="stable")
        counts = np.bincount(ev_group, minlength=n_strata * horizon)
        starts = np.cumsum(counts) - counts
        rank = np.arange(len(ev_group)) - starts[ev_group]
        self.ev_group = ev_group
        self.ev_frac = rank / counts[ev_group]
        self.n_events = int(event.sum())


def efron_nll(eta, index: EfronIndex, tensors: dict | None = None):
    """Negative stratified Efron partial log-likelihood per event (torch)."""
    import torch

    t = tensors or efron_tensors(index, eta.device, eta.dtype)
    n_groups = index.n_strata * index.horizon
    c = eta.max().detach()
    w = torch.exp(eta - c)
    total = torch.zeros(n_groups, dtype=eta.dtype, device=eta.device).index_add(
        0, t["group"], w
    )
    dead = torch.zeros(n_groups, dtype=eta.dtype, device=eta.device).index_add(
        0, t["group_ev"], w[t["event"]]
    )
    # at risk in bar k = everyone whose time is >= k. A matrix product, not cumsum:
    # torch has no deterministic floating-point cumsum on CUDA
    later = torch.ones(
        index.horizon, index.horizon, dtype=eta.dtype, device=eta.device
    ).tril()
    risk = (total.view(index.n_strata, index.horizon) @ later).reshape(-1)
    denom = risk[t["ev_group"]] - t["ev_frac"] * dead[t["ev_group"]]
    loglik = eta[t["event"]].sum() - (torch.log(denom) + c).sum()
    return -loglik / max(index.n_events, 1)


def efron_tensors(index: EfronIndex, device, dtype) -> dict:
    import torch

    event = torch.as_tensor(index.event, device=device)
    group = torch.as_tensor(index.group, device=device)
    return {
        "group": group,
        "event": event,
        "group_ev": group[event],
        "ev_group": torch.as_tensor(index.ev_group, device=device),
        "ev_frac": torch.as_tensor(index.ev_frac, dtype=dtype, device=device),
    }


def breslow(
    eta: np.ndarray, time, event, strata, n_strata: int, horizon: int
) -> np.ndarray:
    """Cumulative baseline hazard H0[stratum, k-1] (Breslow), eta uncentred."""
    group = np.asarray(strata) * horizon + np.asarray(time, dtype=np.int64) - 1
    n_groups = n_strata * horizon
    w = np.exp(eta.astype(np.float64))
    total = np.bincount(group, weights=w, minlength=n_groups).reshape(n_strata, horizon)
    risk = total[:, ::-1].cumsum(axis=1)[:, ::-1]
    deaths = np.bincount(group[np.asarray(event, bool)], minlength=n_groups).reshape(
        n_strata, horizon
    )
    hazard = np.divide(deaths, risk, out=np.zeros_like(risk), where=risk > 0)
    return hazard.cumsum(axis=1)


def mlp(n_in: int, layers: int, width: int, dropout: float):
    from torch import nn

    parts, size = [], n_in
    for _ in range(layers):
        parts += [
            nn.Linear(size, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
        size = width
    parts.append(nn.Linear(size, 1, bias=False))
    return nn.Sequential(*parts)


class DeepSurv:
    """h(k | x) = h0_s(k) exp(g(x)), s = sigma tercile; Efron ties; full batch."""

    name = "L4_deepsurv"

    def __init__(
        self,
        horizon: int,
        layers: int = 1,
        width: int = 32,
        dropout: float = 0.3,
        stratify_sigma: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_steps: int = 1000,
        patience: int = 50,
        steps: int | None = None,
        seed: int = 0,
    ):
        self.horizon = horizon
        self.layers, self.width, self.dropout = layers, width, dropout
        self.stratify_sigma = stratify_sigma
        self.lr, self.weight_decay = lr, weight_decay
        self.max_steps, self.patience, self.steps = max_steps, patience, steps
        self.seed = seed

    def _strata(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.stratify_sigma:
            return np.zeros(len(frame), dtype=np.int64)
        return sigma_terciles(frame["sigma"], self.edges).astype(np.int64)

    def _x(self, frame: pd.DataFrame):
        import torch

        x = self.pre.transform(frame).to_numpy(np.float32)
        return torch.as_tensor(x, device=self.device)

    def _index(self, frame: pd.DataFrame) -> EfronIndex:
        return EfronIndex(
            frame["time"],
            frame["event"],
            self._strata(frame),
            self.n_strata,
            self.horizon,
        )

    def fit(self, train: pd.DataFrame, g=None, monitor: pd.DataFrame | None = None):
        import torch

        self.device = torch_setup(self.seed)
        self.pre = Preprocessor(CONTINUOUS, BINARY_FEATURES).fit(train)
        self.edges = train["sigma"].quantile([1 / 3, 2 / 3]).to_numpy()
        self.n_strata = 3 if self.stratify_sigma else 1
        x, index = self._x(train), self._index(train)
        tensors = efron_tensors(index, self.device, torch.float32)
        self.net = mlp(x.shape[1], self.layers, self.width, self.dropout).to(
            self.device
        )
        opt = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        if monitor is not None:
            xm, im = self._x(monitor), self._index(monitor)
            tm = efron_tensors(im, self.device, torch.float32)
        n_steps = self.steps or self.max_steps
        best, best_step, best_state, self.trace = np.inf, 0, None, []
        start = clock.perf_counter()
        for step in range(n_steps):
            self.net.train()
            opt.zero_grad()
            loss = efron_nll(self.net(x).squeeze(1), index, tensors)
            loss.backward()
            opt.step()
            if monitor is not None and self.steps is None:
                self.net.eval()
                with torch.no_grad():
                    val = float(efron_nll(self.net(xm).squeeze(1), im, tm))
                self.trace.append(val)
                if val < best:
                    best, best_step = val, step + 1
                    best_state = {
                        k: v.clone() for k, v in self.net.state_dict().items()
                    }
                elif step + 1 - best_step >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_steps = best_step if best_state is not None else n_steps
        self.fit_seconds = clock.perf_counter() - start
        self.h0 = breslow(
            self.eta(train),
            train["time"],
            train["event"],
            self._strata(train),
            self.n_strata,
            self.horizon,
        )
        return self

    def eta(self, frame: pd.DataFrame) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            return self.net(self._x(frame)).squeeze(1).double().cpu().numpy()

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        h = self.h0[self._strata(frame)] * np.exp(self.eta(frame))[:, None]
        return monotone(1 - np.exp(-h))


# --------------------------------------------------------------------------- WTTE-RNN


def weibull_nll(alpha, beta, time, event):
    """Discrete Weibull negative log-likelihood (mean): an event in bar T has
    probability S(T-1) - S(T); a censored landmark or a survivor at T has S(T),
    with S(k) = exp(-(k / alpha) ** beta)."""
    import torch

    t = time.to(alpha.dtype)
    upper = (t / alpha) ** beta
    lower = torch.where(t > 1, (torch.clamp(t - 1, min=1) / alpha) ** beta, 0.0)
    ll_event = -lower + torch.log(
        torch.clamp(-torch.expm1(-(upper - lower)), min=1e-12)
    )
    ll = torch.where(event, ll_event, -upper)
    return -ll.mean()


def wtte_net(n_channels: int, hidden: int, dropout: float, alpha0: float):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_channels, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden + 1, 2)
            with torch.no_grad():  # start at alpha = alpha0, beta = 1
                self.head.bias.copy_(torch.tensor([0.0, float(np.log(np.e - 1))]))
            self.log_alpha0 = float(np.log(alpha0))

        def forward(self, x, s):
            _, (h, _) = self.lstm(x)
            out = self.head(self.drop(torch.cat([h[-1], s[:, None]], dim=1)))
            alpha = torch.exp(out[:, 0] + self.log_alpha0)
            beta = torch.clamp(nn.functional.softplus(out[:, 1]), 0.05, 5.0)
            return alpha, beta

    return Net()


class WTTE:
    """One-layer LSTM on 60-bar sequences + log sigma -> Weibull (alpha, beta)."""

    name = "L4_wtte"

    def __init__(
        self,
        horizon: int,
        store,
        hidden: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch: int = 1024,
        max_epochs: int = 40,
        patience: int = 5,
        epochs: int | None = None,
        seed: int = 0,
        checkpoint_dir: Path | None = CHECKPOINTS,
    ):
        self.horizon, self.store = horizon, store
        self.hidden, self.dropout, self.lr, self.batch = hidden, dropout, lr, batch
        self.max_epochs, self.patience, self.epochs = max_epochs, patience, epochs
        self.seed, self.checkpoint_dir = seed, checkpoint_dir
        self._stop_after = None  # tests: simulate a crash after this many epochs

    def _inputs(self, frame: pd.DataFrame):
        import torch

        rows = self.store.rows(frame)
        s = (self.store.log_sigma[rows] - self.s_mean) / self.s_std
        return (
            torch.as_tensor(self.store.x[rows]),
            torch.as_tensor(s.astype(np.float32)),
        )

    def _key(self, train: pd.DataFrame, monitor) -> str:
        spec = {
            "hidden": self.hidden,
            "dropout": self.dropout,
            "lr": self.lr,
            "batch": self.batch,
            "epochs": self.epochs,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "horizon": self.horizon,
            "train": [
                len(train),
                int(train["time"].sum()),
                str(train["date"].min()),
                str(train["date"].max()),
            ],
            "monitor": None
            if monitor is None
            else [len(monitor), str(monitor["date"].min())],
        }
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[
            :20
        ]

    def _loss(self, x, s, time, event, device, train: bool):
        import torch

        self.net.train(train)
        total, n = 0.0, len(time)
        with torch.set_grad_enabled(train):
            for start in range(0, n, self.batch * 8):
                sl = slice(start, start + self.batch * 8)
                a, b = self.net(x[sl].to(device), s[sl].to(device))
                total += float(
                    weibull_nll(a, b, time[sl].to(device), event[sl].to(device))
                ) * len(time[sl])
        return total / n

    def fit(self, train: pd.DataFrame, g=None, monitor: pd.DataFrame | None = None):
        import torch

        device = torch_setup(self.seed)
        rows = self.store.rows(train)
        ls = self.store.log_sigma[rows]
        self.s_mean, self.s_std = float(ls.mean()), float(ls.std() or 1.0)
        x, s = self._inputs(train)
        time = torch.as_tensor(train["time"].to_numpy(np.int64))
        event = torch.as_tensor(train["event"].to_numpy(bool))
        self.alpha0 = float(train["time"].mean())
        self.net = wtte_net(x.shape[2], self.hidden, self.dropout, self.alpha0)
        self.net.to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        if monitor is not None:
            xm, sm = self._inputs(monitor)
            tm = torch.as_tensor(monitor["time"].to_numpy(np.int64))
            em = torch.as_tensor(monitor["event"].to_numpy(bool))
        n_epochs = self.epochs or self.max_epochs
        state = {
            "epoch": 0,
            "best": np.inf,
            "best_epoch": 0,
            "best_state": None,
            "trace": [],
        }
        path = None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            path = self.checkpoint_dir / f"wtte_{self._key(train, monitor)}.pt"
            if path.exists():
                saved = torch.load(path, weights_only=False)
                self.net.load_state_dict(saved["net"])
                opt.load_state_dict(saved["opt"])
                gen.set_state(saved["gen"])
                torch.set_rng_state(saved["rng"])
                if device.type == "cuda" and saved["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(saved["cuda_rng"])  # dropout on the GPU
                state = saved["state"]
        start = clock.perf_counter()
        while state["epoch"] < n_epochs:
            self.net.train()
            order = torch.randperm(len(time), generator=gen)
            for i in range(0, len(order), self.batch):
                idx = order[i : i + self.batch]
                a, b = self.net(x[idx].to(device), s[idx].to(device))
                loss = weibull_nll(a, b, time[idx].to(device), event[idx].to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            state["epoch"] += 1
            stop = False
            if monitor is not None and self.epochs is None:
                val = self._loss(xm, sm, tm, em, device, train=False)
                state["trace"].append(val)
                if val < state["best"]:
                    state["best"], state["best_epoch"] = val, state["epoch"]
                    state["best_state"] = {
                        k: v.detach().cpu().clone()
                        for k, v in self.net.state_dict().items()
                    }
                stop = state["epoch"] - state["best_epoch"] >= self.patience
            if path is not None:
                torch.save(
                    {
                        "net": self.net.state_dict(),
                        "opt": opt.state_dict(),
                        "gen": gen.get_state(),
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()
                        if device.type == "cuda"
                        else None,
                        "state": state,
                    },
                    path,
                )
            if self._stop_after is not None and state["epoch"] >= self._stop_after:
                raise SimulatedCrash(f"stopped after epoch {state['epoch']}")
            if stop:
                break
        if state["best_state"] is not None:
            self.net.load_state_dict(state["best_state"])
        self.best_epochs = (
            state["best_epoch"] if state["best_state"] is not None else n_epochs
        )
        self.trace = state["trace"]
        self.fit_seconds = clock.perf_counter() - start
        self.device = device
        if path is not None and path.exists():
            path.unlink()
        return self

    def weibull(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        import torch

        x, s = self._inputs(frame)
        self.net.eval()
        alphas, betas = [], []
        with torch.no_grad():
            for start in range(0, len(x), self.batch * 8):
                sl = slice(start, start + self.batch * 8)
                a, b = self.net(x[sl].to(self.device), s[sl].to(self.device))
                alphas.append(a.double().cpu().numpy())
                betas.append(b.double().cpu().numpy())
        return np.concatenate(alphas), np.concatenate(betas)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        alpha, beta = self.weibull(frame)
        k = np.arange(1, self.horizon + 1)
        return monotone(1 - np.exp(-((k[None, :] / alpha[:, None]) ** beta[:, None])))


# --------------------------------------------------------------------------- ensembles


class SeedEnsemble:
    """Average of survival curves over seeds (APPROACHES.md section 2.3)."""

    def __init__(self, name: str, factory, seeds=(0, 1, 2)):
        self.name, self.factory, self.seeds = name, factory, seeds

    def fit(self, train: pd.DataFrame, g=None):
        self.members = [self.factory(seed).fit(train) for seed in self.seeds]
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(frame) for m in self.members], axis=0)
