import io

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


LABOR = pd.DataFrame([
    ["Ann", "A", "2026-01", 100, "Mid"], ["Bo", "B", "2026-01", 90, "Junior"],
    ["Ann", "A", "2026-02", 170, "Mid"], ["Ann", "B", "2026-02", 20, "Mid"],
], columns=wf.LABOR_COLUMNS)


def test_monthly_xlsx_round_trip_and_legacy_formats():
    data = wf.labor_to_monthly_xlsx(LABOR)
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(sheets) == ["2026-01", "2026-02"] and list(sheets["2026-01"].columns) == wf.MONTHLY_COLUMNS
    labor, grades, cands, needs = wf.read_labor_file("plan.xlsx", data)
    assert grades is None and cands is None and needs is None
    pd.testing.assert_frame_equal(labor, LABOR, check_dtype=False)
    tmpl, grades, cands, needs = wf.read_labor_file("t.xlsx", wf.template_xlsx())
    assert set(tmpl["Month"]) == {"2026-01", "2026-04"} and len(grades) == 4 and len(cands) == 4 and len(needs) == 3
    csv_labor, *_ = wf.read_labor_file("plan.csv", wf.labor_to_csv(LABOR))
    assert len(csv_labor) == 4 and "Month" in csv_labor
    # v2 workbook: a single all-months Allocations sheet
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        LABOR.to_excel(w, sheet_name="Allocations", index=False)
    legacy, *_ = wf.read_labor_file("old.xlsx", buf.getvalue())
    assert len(legacy) == 4


def test_month_sheet_validation():
    def book(sheets):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name, index=False)
        return buf.getvalue()
    rows = LABOR[wf.MONTHLY_COLUMNS].head(2)
    labor, *_ = wf.read_labor_file("x.xlsx", book({"January 2026": rows, "Feb 2026": rows}))
    assert set(labor["Month"]) == {"2026-01", "2026-02"}
    with pytest.raises(ValueError, match="both 2026-01"):
        wf.read_labor_file("x.xlsx", book({"2026-01": rows, "Jan 2026": rows}))
    with pytest.raises(ValueError, match="Month column is not 2026-03"):
        wf.read_labor_file("x.xlsx", book({"2026-03": LABOR.head(2)}))
    with pytest.raises(ValueError, match="missing column"):
        wf.read_labor_file("x.xlsx", book({"2026-03": rows[["Person", "Hours"]]}))


def test_replace_and_copy_month_keep_other_months():
    edited = pd.DataFrame([["Ann", "A", 50.0, "Mid"], [None, None, None, None]], columns=wf.MONTHLY_COLUMNS)
    out = wf.replace_month_rows(LABOR, "2026-01", edited)
    assert list(wf.month_rows(out, "2026-01")["Person"]) == ["Ann"]
    assert len(wf.month_rows(out, "2026-02")) == 2
    # program filter only replaces that program's rows; new blank program defaults to the filter
    new = pd.DataFrame([["Cy", None, 10.0, "Junior"]], columns=wf.MONTHLY_COLUMNS)
    out = wf.replace_month_rows(LABOR, "2026-02", new, program="B")
    feb = wf.month_rows(out, "2026-02")
    assert sorted(zip(feb["Person"], feb["Program"])) == [("Ann", "A"), ("Cy", "B")]
    copied, n = wf.copy_month(LABOR, "2026-01", "2026-03")
    assert n == 2 and len(wf.month_rows(copied, "2026-03")) == 2 and len(copied) == 6
    with pytest.raises(ValueError, match="overwrite"):
        wf.copy_month(LABOR, "2026-01", "2026-02")
    assert len(wf.copy_month(LABOR, "2026-01", "2026-02", overwrite=True)[0]) == 4
    with pytest.raises(ValueError, match="no allocations"):
        wf.copy_month(LABOR, "2026-05", "2026-06")


def test_monthly_summary_flags_overallocation_across_programs():
    cands = pd.DataFrame([["Ann", "Mid", 5, "x", 1.0, 180]], columns=wf.CANDIDATE_COLUMNS)
    m, people = wf.monthly_summary(wf.month_rows(LABOR, "2026-02"), wf.DEFAULT_GRADES, cands, burden=1.0)
    assert m["Total Hours"] == 190 and m["Capacity"] == 180 and m["Overallocated"] == 1
    assert m["Labor Cost"] == pytest.approx(190 * 80) and m["Utilization"] == pytest.approx(190 / 180)
    m, people = wf.monthly_summary(wf.month_rows(LABOR, "2026-01"), wf.DEFAULT_GRADES)  # default 160h capacity
    assert m["Capacity"] == 320 and m["Overallocated"] == 0


def test_clean_labor_drops_incomplete_rows():
    messy = pd.concat([LABOR, pd.DataFrame([["Zed", None, "2026-01", 10, "Mid"], [None, None, None, None, None]], columns=wf.LABOR_COLUMNS)])
    cleaned, dropped = wf.clean_labor(messy)
    assert dropped == 2 and len(cleaned) == 4
