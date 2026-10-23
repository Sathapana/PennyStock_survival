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
