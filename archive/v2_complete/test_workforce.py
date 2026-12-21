import numpy as np
import pandas as pd
import pytest

import workforce as wf

PROGRAMS = pd.DataFrame({
    "Program": ["A", "B"], "Status": ["Booked", "Bid"], "Amount": [120000.0, 60000.0],
    "Start Date": pd.to_datetime(["2026-01-01", "2026-01-01"]), "End Date": pd.to_datetime(["2026-06-30", "2026-03-31"]),
    "Effective Probability": [1.0, 0.5],
})


def test_normalize_labor_costs_and_errors():
    labor = pd.DataFrame([["P", "a", "2026-02", 100, "mid"]], columns=wf.LABOR_COLUMNS)
    out = wf.normalize_labor(labor, wf.DEFAULT_GRADES, PROGRAMS, burden=1.5)
    assert out.loc[0, "Program"] == "A" and out.loc[0, "Labor Cost"] == pytest.approx(100 * 80 * 1.5)
    with pytest.raises(ValueError, match="not in the forecast"):
        wf.normalize_labor(labor.assign(Program="Z"), wf.DEFAULT_GRADES, PROGRAMS)
    with pytest.raises(ValueError, match="not defined"):
        wf.normalize_labor(labor.assign(**{"Pay Grade": "God"}), wf.DEFAULT_GRADES, PROGRAMS)


def test_profit_summary_and_probability():
    s = wf.profit_summary(np.array([100.0, 200.0]), np.array([50.0, 250.0]))
    assert s["Expected Profit"] == pytest.approx(0) and s["P(Profit > 0)"] == 0.5
    assert wf.probability_at_least([1, 2, 3, 4], 3) == 0.5


def test_optimizer_respects_capacity_and_margin():
    cands = pd.DataFrame([["X", "Mid", 8, "sig", 0.5, 160], ["Y", "Junior", 1, "other", 1.0, 160]], columns=wf.CANDIDATE_COLUMNS)
    needs = pd.DataFrame([["A", 100, "sig", 5], ["B", 100, "sig", 5]], columns=wf.NEEDS_COLUMNS)
    lab, cov = wf.optimize_allocation(PROGRAMS, cands, wf.DEFAULT_GRADES, needs, min_margin=0.2)
    per = lab.groupby(["Person", "Month"])["Hours"].sum()
    assert (per.loc["X"] <= 80.0 + 0.2).all()
    assert "Y" not in set(lab["Person"])  # no matching skill
    nl = wf.normalize_labor(lab, wf.DEFAULT_GRADES, PROGRAMS)
    pf = wf.program_financials(PROGRAMS, nl, PROGRAMS["Effective Probability"])
    assert (pf["Margin If Won"] >= 0.2 - 1e-3).all()
