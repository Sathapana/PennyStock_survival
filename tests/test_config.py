"""config/pipeline.yaml must stay identical to the sibling's data/universe settings."""

from pathlib import Path

import yaml

PIPELINE = yaml.safe_load(
    (Path(__file__).parents[1] / "config" / "pipeline.yaml").read_text(encoding="utf-8")
)


def test_data_feed_is_sip():
    assert PIPELINE["data"]["feed"] == "sip"
    assert PIPELINE["data"]["start"] == "2016-01-01"


def test_universe_rules_match_sibling_grid():
    assert PIPELINE["universe"] == {
        "exchanges": ["NYSE", "NASDAQ", "AMEX"],
        "min_close": 0.50,
        "max_close": 5.00,
        "dollar_volume_window": 20,
        "min_median_dollar_volume": 500000,
        "volatility_window": 60,
        "top_n_by_volatility": 250,
    }


FROZEN = yaml.safe_load(
    (Path(__file__).parents[1] / "config" / "frozen.yaml").read_text(encoding="utf-8")
)


def test_frozen_design_decisions():
    """Values decided in PROBLEMATICS.md P1-P7 (tag spec-frozen)."""
    e = FROZEN["events"]
    assert (e["price"], e["horizon"], e["primary"], e["kappa"]) == (
        "low",
        20,
        "E1",
        2.0,
    )
    assert FROZEN["baseline_b2"]["volatility"] == "har"
    assert FROZEN["baseline_b2"]["recalibration"] == "logistic"
    assert FROZEN["training"]["landmark_every_m"] == 1
    assert FROZEN["midcap_reference"]["min_median_dollar_volume"] == 20_000_000
    assert FROZEN["overlay"]["round_trip_cost"] == 0.03
    assert sum(len(v) for v in FROZEN["features"].values()) == 22


def test_frozen_splits_are_time_ordered():
    s = FROZEN["splits"]
    order = ["development", "validation", "test_a", "test_b"]
    bounds = [b for name in order for b in s[name]]
    assert bounds == sorted(bounds)
    assert s["embargo_bars"] == 20
