"""60-bar input sequences for WTTE-RNN (APPROACHES.md section 3.3).

For a landmark at bar t of a series, the window is the last 60 bars up to and including
t, never across a series cut (the >= 80 prior bars landmark rule leaves room for the
previous close of the first bar). Six channels per bar j (split-adjusted prices):

    return          log(close_j / close_{j-1}) / sigma_t          clip +-10
    range           log(high_j / low_j) / sigma_t                  clip [0, 10]
    close location  (2 close_j - high_j - low_j) / (high_j - low_j), 0 if high = low
    gap             log(open_j / close_{j-1}) / sigma_t            clip +-10
    dollar volume   log(dollar_volume_j / median of the 60 bars)   clip +-5 (as-traded)
    market          IWM log return on date_j / IWM 60-bar sigma at t (0 if no IWM bar)

sigma_t is the universe sigma at t (60-day, data <= t); log sigma_t is the static input.
Everything uses data <= t only (truncation test in tests/test_sequences.py).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

WINDOW = 60
CHANNELS = ["return", "range", "close_location", "gap", "dollar_volume", "market"]


def bar_channels(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-bar unscaled channels, in sort_panel order (series, date)."""
    p = panel.sort_values(["series", "date"], kind="stable", ignore_index=True)
    first = p["series"].ne(p["series"].shift())
    prev_close = p["close"].shift().where(~first)
    span = p["high"] - p["low"]
    return pd.DataFrame(
        {
            "series": p["series"],
            "date": p["date"],
            "bar": p.groupby("series").cumcount(),
            "ret": np.log(p["close"] / prev_close),
            "range": np.log(p["high"] / p["low"]),
            "close_location": np.where(
                span > 0,
                (2 * p["close"] - p["high"] - p["low"]) / span.where(span > 0),
                0.0,
            ),
            "gap": np.log(p["open"] / prev_close),
            "log_dv": np.log(p["dollar_volume"]),
        }
    )


def iwm_returns(iwm: pd.DataFrame) -> pd.DataFrame:
    """IWM log return per date and its 60-bar sigma (data <= that date)."""
    i = iwm.sort_values("date")[["date", "close"]].reset_index(drop=True)
    i["iwm_ret"] = np.log(i["close"] / i["close"].shift())
    i["iwm_sigma"] = i["iwm_ret"].rolling(WINDOW, min_periods=WINDOW).std()
    return i[["date", "iwm_ret", "iwm_sigma"]]


def build_sequences(
    channels: pd.DataFrame, iwm: pd.DataFrame, keys: pd.DataFrame, chunk: int = 100_000
) -> np.ndarray:
    """(n, 60, 6) float32 for landmarks `keys` (series, date, sigma), in keys order."""
    index = pd.MultiIndex.from_frame(channels[["series", "date"]])
    pos = index.get_indexer(pd.MultiIndex.from_frame(keys[["series", "date"]]))
    if (pos < 0).any():
        raise KeyError(f"{int((pos < 0).sum())} landmarks not in the panel")
    if (channels["bar"].to_numpy()[pos] < WINDOW).any():
        raise ValueError("a 60-bar window (plus previous close) crosses a series start")
    iw = iwm_returns(iwm)
    market = (
        channels[["date"]]
        .merge(iw[["date", "iwm_ret"]], on="date", how="left")["iwm_ret"]
        .fillna(0.0)
        .to_numpy()
    )
    dates = pd.DataFrame({"date": keys["date"].to_numpy(), "row": np.arange(len(keys))})
    sigma_iwm = (
        pd.merge_asof(
            dates.sort_values("date"),
            iw[["date", "iwm_sigma"]].dropna(),
            on="date",
            direction="backward",
        )
        .set_index("row")["iwm_sigma"]
        .sort_index()
        .to_numpy()
    )
    if np.isnan(sigma_iwm).any():
        raise ValueError("IWM sigma undefined for some landmark dates")
    raw = {
        c: channels[c].to_numpy()
        for c in ["ret", "range", "close_location", "gap", "log_dv"]
    }
    sigma = keys["sigma"].to_numpy()
    out = np.empty((len(keys), WINDOW, len(CHANNELS)), dtype=np.float32)
    offsets = np.arange(-WINDOW + 1, 1)
    for start in range(0, len(keys), chunk):
        sl = slice(start, start + chunk)
        idx = pos[sl, None] + offsets
        s = sigma[sl, None]
        log_dv = raw["log_dv"][idx]
        out[sl, :, 0] = np.clip(raw["ret"][idx] / s, -10, 10)
        out[sl, :, 1] = np.clip(raw["range"][idx] / s, 0, 10)
        out[sl, :, 2] = np.clip(raw["close_location"][idx], -1, 1)
        out[sl, :, 3] = np.clip(raw["gap"][idx] / s, -10, 10)
        out[sl, :, 4] = np.clip(
            log_dv - np.log(np.median(np.exp(log_dv), axis=1, keepdims=True)), -5, 5
        )
        out[sl, :, 5] = np.clip(market[idx] / sigma_iwm[sl, None], -10, 10)
    return out


@dataclass
class SequenceStore:
    """Sequences for a fixed set of landmarks, looked up by (series, date)."""

    keys: pd.MultiIndex
    x: np.ndarray
    log_sigma: np.ndarray

    @classmethod
    def build(cls, panel: pd.DataFrame, iwm: pd.DataFrame, keys: pd.DataFrame):
        keys = keys[["series", "date", "sigma"]].drop_duplicates(["series", "date"])
        keys = keys.reset_index(drop=True)
        x = build_sequences(bar_channels(panel), iwm, keys)
        return cls(
            pd.MultiIndex.from_frame(keys[["series", "date"]]),
            x,
            np.log(keys["sigma"].to_numpy()),
        )

    def rows(self, frame: pd.DataFrame) -> np.ndarray:
        rows = self.keys.get_indexer(
            pd.MultiIndex.from_frame(frame[["series", "date"]])
        )
        if (rows < 0).any():
            raise KeyError(f"{int((rows < 0).sum())} landmarks missing from the store")
        return rows
