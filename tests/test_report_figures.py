"""The report figures read every model and period from the committed result tables."""

from penny_hazard import report_figures as rf


def test_summaries_cover_models_and_periods():
    table = rf.summaries()
    for period in ("development", "validation", "test_a"):
        for model in ("B2_recal", "L2_cox_strat", "L2_dth", "X1_xgb_dth"):
            rows = table[(table["period"] == period) & (table["model"] == model)]
            assert sorted(rows["event"]) == ["E1", "E2"], (period, model)
    assert (table.loc[table["model"] == "B2_recal", "diff_brier_20"] == 0).all()
