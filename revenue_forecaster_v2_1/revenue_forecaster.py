import io
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import workforce as wf
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

st.set_page_config(page_title="Revenue Forecasting Simulator V2", page_icon="📈", layout="wide")

# SQLite needs a filesystem with working file locks; network/mounted drives often lack them.
DB_PATH = Path(os.environ.get("FORECAST_DB", Path.home() / ".revenue_forecaster" / "forecasts.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
STAGES = {
    "Booked": 1.00,
    "White Paper": 0.05,
    "Invited Proposal": 0.15,
    "Proposal Submitted": 0.30,
    "Competitive Range": 0.55,
    "Final Negotiation": 0.85,
    "Awaiting Award": 0.95,
}
COLUMNS = [
    "Program", "Status", "Opportunity Stage", "Amount", "Start Date", "End Date",
    "Win Probability", "Use Stage Probability", "Funding Agency", "Capture Manager",
    "Prime/Sub", "Prime Organization"
]
DEFAULT = pd.DataFrame([
    ["Booked Program Alpha", "Booked", "Booked", 1200000, "2026-01-01", "2026-12-31", 1.00, True, "DARPA", "A. Manager", "Prime", ""],
    ["Bid Program Beta", "Bid", "Proposal Submitted", 900000, "2026-04-01", "2027-03-31", 0.30, True, "AFRL", "B. Manager", "Sub", "Example Prime"],
    ["Bid Program Gamma", "Bid", "Competitive Range", 600000, "2026-07-01", "2027-06-30", 0.55, True, "ONR", "C. Manager", "Prime", ""],
], columns=COLUMNS)
DEFAULT["Start Date"] = pd.to_datetime(DEFAULT["Start Date"])
DEFAULT["End Date"] = pd.to_datetime(DEFAULT["End Date"])
DEFAULT["Use Stage Probability"] = DEFAULT["Use Stage Probability"].astype(bool)


def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("""CREATE TABLE IF NOT EXISTS forecasts (
        name TEXT PRIMARY KEY, description TEXT, created_at TEXT, updated_at TEXT,
        programs_json TEXT NOT NULL, settings_json TEXT NOT NULL)""")
    con.commit()
    return con


def db_list():
    with db() as con:
        return pd.read_sql_query("SELECT name, description, updated_at FROM forecasts ORDER BY updated_at DESC", con)


def save_forecast(name, description, programs, settings):
    payload = programs.copy()
    payload["Start Date"] = pd.to_datetime(payload["Start Date"]).dt.strftime("%Y-%m-%d")
    payload["End Date"] = pd.to_datetime(payload["End Date"]).dt.strftime("%Y-%m-%d")
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    with db() as con:
        old = con.execute("SELECT created_at FROM forecasts WHERE name=?", (name,)).fetchone()
        created = old[0] if old else now
        con.execute("""INSERT OR REPLACE INTO forecasts
            (name, description, created_at, updated_at, programs_json, settings_json)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (name, description, created, now, payload.to_json(orient="records"), json.dumps(settings)))
        con.commit()


def load_forecast(name):
    with db() as con:
        row = con.execute("SELECT description, programs_json, settings_json FROM forecasts WHERE name=?", (name,)).fetchone()
    if not row:
        raise ValueError("Forecast not found.")
    frame = pd.read_json(io.StringIO(row[1]), orient="records")
    frame["Start Date"] = pd.to_datetime(frame["Start Date"])
    frame["End Date"] = pd.to_datetime(frame["End Date"])
    frame["Use Stage Probability"] = frame["Use Stage Probability"].astype(bool)
    return row[0], frame[COLUMNS], json.loads(row[2])


def delete_forecast(name):
    with db() as con:
        con.execute("DELETE FROM forecasts WHERE name=?", (name,)); con.commit()


def normalized(df):
    d = df.copy()
    for c in COLUMNS:
        if c not in d.columns:
            if c == "Use Stage Probability": d[c] = True
            elif c in ["Capture Manager", "Prime Organization"]: d[c] = ""
            elif c == "Prime/Sub": d[c] = "Prime"
            elif c == "Opportunity Stage": d[c] = "Proposal Submitted"
            else: raise ValueError(f"Missing required column: {c}")
    d = d.dropna(subset=["Program", "Status", "Amount", "Start Date", "End Date"])
    d["Program"] = d["Program"].astype(str).str.strip()
    d["Status"] = d["Status"].astype(str).str.strip().str.title()
    d["Opportunity Stage"] = d["Opportunity Stage"].fillna("Proposal Submitted").astype(str)
    d["Amount"] = pd.to_numeric(d["Amount"], errors="coerce")
    d["Start Date"] = pd.to_datetime(d["Start Date"], errors="coerce")
    d["End Date"] = pd.to_datetime(d["End Date"], errors="coerce")
    d["Win Probability"] = pd.to_numeric(d["Win Probability"], errors="coerce").fillna(0).clip(0, 1)
    d["Use Stage Probability"] = d["Use Stage Probability"].fillna(True).astype(bool)
    for c in ["Funding Agency", "Capture Manager", "Prime/Sub", "Prime Organization"]:
        d[c] = d[c].fillna("Unspecified").astype(str)
    if d.empty: raise ValueError("Add at least one complete program.")
    if d[["Amount", "Start Date", "End Date"]].isna().any().any(): raise ValueError("Amounts and dates must be valid.")
    if (~d["Status"].isin(["Booked", "Bid"])).any(): raise ValueError("Status must be Booked or Bid.")
    if (d["Amount"] < 0).any(): raise ValueError("Amounts cannot be negative.")
    if (d["End Date"] < d["Start Date"]).any(): raise ValueError("Each end date must be on or after its start date.")
    d["Effective Probability"] = d.apply(lambda r: 1.0 if r["Status"] == "Booked" else (STAGES.get(r["Opportunity Stage"], r["Win Probability"]) if r["Use Stage Probability"] else r["Win Probability"]), axis=1)
    d.loc[d["Status"].eq("Booked"), "Opportunity Stage"] = "Booked"
    return d.reset_index(drop=True)


def allocations(d, labor=None):
    first, last = d["Start Date"].dt.to_period("M").min(), d["End Date"].dt.to_period("M").max()
    if labor is not None and len(labor):
        first, last = min(first, labor["Month"].min().to_period("M")), max(last, labor["Month"].max().to_period("M"))
    months = pd.period_range(first, last, freq="M")
    matrix = np.zeros((len(d), len(months)))
    for i, r in d.iterrows():
        mask = (months >= r["Start Date"].to_period("M")) & (months <= r["End Date"].to_period("M"))
        matrix[i, mask] = r["Amount"] / int(mask.sum())
    return months, matrix


def simulate(d, runs, seed, labor=None):
    months, alloc = allocations(d, labor)
    booked = d["Status"].eq("Booked").to_numpy()
    bids = np.where(d["Status"].eq("Bid").to_numpy())[0]
    rng = np.random.default_rng(int(seed))
    inclusion = np.tile(booked, (int(runs), 1))
    if len(bids):
        inclusion[:, bids] = rng.random((int(runs), len(bids))) < d.loc[bids, "Effective Probability"].to_numpy()
    revenues = inclusion.astype(float) @ alloc
    totals = revenues.sum(axis=1)
    cost_totals = np.zeros(len(totals)); costs = None
    if labor is not None and len(labor):
        cmat, _ = wf.cost_matrix(labor, d, months)
        costs = inclusion.astype(float) @ cmat
        cost_totals = costs.sum(axis=1)
    if len(bids):
        keys = [row.tobytes() for row in np.packbits(inclusion[:, bids], axis=1)]
        counts = pd.Series(keys).value_counts()
        mode_key, mode_count = counts.index[0], int(counts.iloc[0])
        mode_run = keys.index(mode_key)
    else:
        mode_count, mode_run = int(runs), 0
    monthly = pd.DataFrame({
        "Month": months.to_timestamp(),
        "Most Likely Specific Scenario": revenues[mode_run],
        "Average Scenario": revenues.mean(axis=0),
        "P10": np.percentile(revenues, 10, axis=0),
        "P50": np.percentile(revenues, 50, axis=0),
        "P90": np.percentile(revenues, 90, axis=0),
    })
    modal_wins = d.loc[inclusion[mode_run] & d["Status"].eq("Bid").to_numpy(), "Program"].tolist()
    sensitivity = d.loc[d["Status"].eq("Bid"), ["Program", "Amount", "Effective Probability", "Funding Agency"]].copy()
    sensitivity["Revenue Swing"] = sensitivity["Amount"]
    sensitivity["Expected Revenue"] = sensitivity["Amount"] * sensitivity["Effective Probability"]
    sensitivity = sensitivity.sort_values("Revenue Swing", ascending=False)
    return {"monthly": monthly, "totals": totals, "inclusion": inclusion, "mode_frequency": mode_count / int(runs), "modal_wins": modal_wins, "alloc": alloc, "months": months, "sensitivity": sensitivity, "revenues": revenues, "costs": costs, "cost_totals": cost_totals, "has_labor": costs is not None}


def fiscal_label(month, fy_start):
    return month.year + 1 if month.month >= fy_start and fy_start != 1 else month.year


def target_totals(r, period, fy_start):
    """Per-run revenue for the whole horizon or a single fiscal year."""
    if period == "Entire forecast":
        return r["totals"]
    fys = np.array([fiscal_label(m, fy_start) for m in r["months"].to_timestamp()])
    return r["revenues"][:, fys == int(period.replace("FY", ""))].sum(axis=1)


def cumulative_fiscal(r, fy_start):
    """Year-to-date cumulative revenue by month, restarting each fiscal year.

    Percentiles are taken across simulation runs of the cumulative path, so the last month
    of each fiscal year is the true distribution of that year's total revenue.
    """
    months = r["months"].to_timestamp()
    fys = np.array([fiscal_label(m, fy_start) for m in months])
    cum = np.zeros_like(r["revenues"])
    for fy in np.unique(fys):
        idx = np.where(fys == fy)[0]
        cum[:, idx] = np.cumsum(r["revenues"][:, idx], axis=1)
    return pd.DataFrame({"Month": months, "Fiscal Year": fys, "Average": cum.mean(axis=0),
                         "P10": np.percentile(cum, 10, axis=0), "P50": np.percentile(cum, 50, axis=0),
                         "P90": np.percentile(cum, 90, axis=0)})


def fiscal_summary(monthly, fy_start):
    x = monthly.copy()
    x["Fiscal Year"] = x["Month"].apply(lambda z: z.year + 1 if z.month >= fy_start and fy_start != 1 else z.year)
    return x.groupby("Fiscal Year", as_index=False)[["Most Likely Specific Scenario", "Average Scenario", "P10", "P50", "P90"]].sum()


def pdf_report(name, description, d, result, fy):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(letter), rightMargin=30, leftMargin=30, topMargin=30, bottomMargin=30)
    styles = getSampleStyleSheet(); story = []
    story += [Paragraph(f"Revenue Forecast Executive Report: {name}", styles["Title"]), Paragraph(description or "", styles["BodyText"]), Spacer(1, 12)]
    totals = result["totals"]
    metrics = [["Metric", "Value"], ["Average total", f"${totals.mean():,.0f}"], ["P10 total", f"${np.percentile(totals,10):,.0f}"], ["Median total", f"${np.percentile(totals,50):,.0f}"], ["P90 total", f"${np.percentile(totals,90):,.0f}"], ["Most likely scenario frequency", f"{result['mode_frequency']:.1%}"]]
    mt = Table(metrics, colWidths=[2.5*inch, 2.2*inch]); mt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0f766e")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.5,colors.grey),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("ALIGN",(1,1),(-1,-1),"RIGHT"),("PADDING",(0,0),(-1,-1),6)])); story += [mt, Spacer(1, 16)]
    story += [Paragraph("Most likely bid wins", styles["Heading2"]), Paragraph(", ".join(result["modal_wins"]) if result["modal_wins"] else "No bid programs won in the modal scenario.", styles["BodyText"]), Spacer(1, 12)]
    fs = fiscal_summary(result["monthly"], fy)
    data = [["FY", "Most Likely", "Average", "P10", "P50", "P90"]] + [[str(int(r["Fiscal Year"]))] + [f"${r[c]:,.0f}" for c in ["Most Likely Specific Scenario","Average Scenario","P10","P50","P90"]] for _,r in fs.iterrows()]
    ft = Table(data, repeatRows=1); ft.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1d4ed8")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.5,colors.grey),("ALIGN",(1,1),(-1,-1),"RIGHT"),("PADDING",(0,0),(-1,-1),5)])); story += [Paragraph("Fiscal-year forecast", styles["Heading2"]), ft, PageBreak()]
    pdata = [["Program","Status","Stage","Agency","Amount","P(win)"]] + [[str(r["Program"]),str(r["Status"]),str(r["Opportunity Stage"]),str(r["Funding Agency"]),f"${r['Amount']:,.0f}",f"{r['Effective Probability']:.0%}"] for _,r in d.iterrows()]
    pt = Table(pdata, repeatRows=1, colWidths=[2.1*inch,.7*inch,1.4*inch,1.0*inch,1.0*inch,.7*inch]); pt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#334155")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8),("ALIGN",(4,1),(-1,-1),"RIGHT")]))
    story += [Paragraph("Program portfolio", styles["Heading2"]), pt]
    doc.build(story); buf.seek(0); return buf.getvalue()

st.title("Revenue Forecasting Simulator V2.1")
st.caption("Saved scenarios, stage-based win probabilities, Monte Carlo forecasting, executive summaries, and report exports.")

ALL_PROGRAMS = "All Programs"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MONTH_NAMES = [pd.Timestamp(2026, m, 1).strftime("%B") for m in range(1, 13)]
if "programs" not in st.session_state: st.session_state.programs = DEFAULT.copy()
if "programs_base" not in st.session_state: st.session_state.programs_base = st.session_state.programs.copy(); st.session_state.programs_ver = 0
if "forecast_name" not in st.session_state: st.session_state.forecast_name = "Baseline Forecast"
if "description" not in st.session_state: st.session_state.description = ""
if "runs" not in st.session_state: st.session_state.runs = 10000
if "seed" not in st.session_state: st.session_state.seed = 42
if "fy_start" not in st.session_state: st.session_state.fy_start = 10
for k, v in {"target": 0.0, "target_period": "Entire forecast", "profit_target": 0.0, "burden": 1.0,
             "grades": wf.DEFAULT_GRADES.copy(), "labor": wf.DEFAULT_LABOR.copy(),
             "candidates": wf.DEFAULT_CANDIDATES.copy(), "needs": wf.DEFAULT_NEEDS.copy(), "use_labor": False,
             "labor_ver": 0, "labor_visit": 0, "labor_goto": None}.items():
    if k not in st.session_state: st.session_state[k] = v


def frame_json(df):
    x = df.copy()
    for c in x.columns:
        if pd.api.types.is_datetime64_any_dtype(x[c]): x[c] = x[c].dt.strftime("%Y-%m")
    return json.loads(x.to_json(orient="records"))


def current_settings():
    return {"runs": int(st.session_state.runs), "seed": int(st.session_state.seed), "fy_start": int(st.session_state.fy_start),
            "target": float(st.session_state.target), "target_period": st.session_state.target_period,
            "profit_target": float(st.session_state.profit_target), "burden": float(st.session_state.burden),
            "use_labor": bool(st.session_state.use_labor), "labor": frame_json(st.session_state.labor),
            "grades": frame_json(st.session_state.grades), "candidates": frame_json(st.session_state.candidates),
            "needs": frame_json(st.session_state.needs)}


def restore_settings(settings):
    st.session_state.runs = int(settings.get("runs", 10000)); st.session_state.seed = int(settings.get("seed", 42)); st.session_state.fy_start = int(settings.get("fy_start", 10))
    st.session_state.target = float(settings.get("target", 0.0)); st.session_state.target_period = settings.get("target_period", "Entire forecast")
    st.session_state.profit_target = float(settings.get("profit_target", 0.0)); st.session_state.burden = float(settings.get("burden", 1.0))
    st.session_state.use_labor = bool(settings.get("use_labor", False))
    for key, cols, default in [("labor", wf.LABOR_COLUMNS, wf.DEFAULT_LABOR), ("grades", wf.GRADE_COLUMNS, wf.DEFAULT_GRADES),
                               ("candidates", wf.CANDIDATE_COLUMNS, wf.DEFAULT_CANDIDATES), ("needs", wf.NEEDS_COLUMNS, wf.DEFAULT_NEEDS)]:
        rows = settings.get(key)
        st.session_state[key] = pd.DataFrame(rows, columns=cols) if rows else default.copy()
    set_labor_plan(st.session_state.labor)


def active_labor(d):
    """Normalized labor plan, or None when labor modeling is off."""
    if not st.session_state.use_labor: return None
    grades = wf.normalize_grades(st.session_state.grades)
    return wf.normalize_labor(st.session_state.labor, grades, d, st.session_state.burden)


def set_programs(frame):
    """Replace the program table from outside the editor. The editor's input stays fixed between replacements,
    because feeding its own output back in makes Streamlit replay pending edits on top of them."""
    st.session_state.programs = frame
    st.session_state.programs_base = frame.copy()
    st.session_state.programs_ver += 1


def set_labor_plan(labor):
    """Replace the whole labor plan (all months) and make the month editor reload and jump to its first month."""
    labor = labor.copy()
    labor["Month"] = wf.canonical_months(labor["Month"])
    st.session_state.labor = labor
    st.session_state.labor_ver += 1
    months = wf.labor_months(labor)
    st.session_state.labor_goto = months[0] if months else None


def labor_month_editor(program_names):
    """Month/year/program-scoped allocation editor. Edits are written back into the full all-months plan on every run."""
    if st.session_state.labor_goto:
        st.session_state.labor_year, st.session_state.labor_month = int(st.session_state.labor_goto[:4]), int(st.session_state.labor_goto[5:])
        st.session_state.labor_goto = None
    existing = wf.labor_months(st.session_state.labor)
    first = existing[0] if existing else "2026-01"
    st.session_state.setdefault("labor_year", int(first[:4])); st.session_state.setdefault("labor_month", int(first[5:]))
    st.session_state.setdefault("labor_program", ALL_PROGRAMS)
    years = sorted({2026, 2027, 2028, 2029, st.session_state.labor_year} | {int(m[:4]) for m in existing})
    program_opts = [ALL_PROGRAMS] + program_names
    if st.session_state.labor_program not in program_opts: st.session_state.labor_program = ALL_PROGRAMS
    sel1, sel2, sel3 = st.columns(3)
    year = sel1.selectbox("Year", years, key="labor_year")
    month = sel2.selectbox("Month", list(range(1, 13)), format_func=lambda m: MONTH_NAMES[m - 1], key="labor_month")
    program = sel3.selectbox("Program", program_opts, key="labor_program")
    ym, prog = f"{year}-{month:02d}", (None if program == ALL_PROGRAMS else program)
    prev = (pd.Period(ym) - 1).strftime("%Y-%m")

    summary_box = st.container()

    ctx = (st.session_state.labor_ver, ym, program)
    if st.session_state.get("labor_ctx") != ctx:
        st.session_state.labor_ctx = ctx; st.session_state.labor_visit += 1
        st.session_state.labor_base = wf.month_rows(st.session_state.labor, ym, prog)
    grade_names = [g for g in st.session_state.grades["Pay Grade"].dropna().astype(str)]
    base = st.session_state.labor_base
    prog_cfg = sorted(set(program_names) | set(base["Program"].dropna().astype(str)))
    grade_cfg = sorted(set(grade_names) | set(base["Pay Grade"].dropna().astype(str)))
    edited = st.data_editor(base, num_rows="dynamic", hide_index=True, width="stretch", key=f"labor_editor_{st.session_state.labor_visit}",
        column_config={"Hours": st.column_config.NumberColumn(min_value=0.0, format="%.1f"),
                       "Program": st.column_config.SelectboxColumn(options=prog_cfg),
                       "Pay Grade": st.column_config.SelectboxColumn(options=grade_cfg)})
    st.session_state.labor = wf.replace_month_rows(st.session_state.labor, ym, edited, prog)

    month_all = wf.month_rows(st.session_state.labor, ym)
    try:
        metrics, people = wf.monthly_summary(month_all, wf.normalize_grades(st.session_state.grades), st.session_state.candidates, st.session_state.burden)
    except ValueError as e:
        summary_box.warning(f"Staffing summary unavailable: {e}"); metrics = None
    if metrics:
        with summary_box:
            st.markdown(f"**Staffing summary — {MONTH_NAMES[month - 1]} {year}** (all programs)")
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Allocated hours", f"{metrics['Total Hours']:,.0f}"); k2.metric("Labor cost", f"${metrics['Labor Cost']:,.0f}")
            k3.metric("Available capacity (h)", f"{metrics['Capacity']:,.0f}"); k4.metric("Utilization", f"{metrics['Utilization']:.0%}")
            k5.metric("Overallocated", metrics["Overallocated"])
            over = people[people["Overallocated"]]
            if len(over):
                st.warning("Over capacity: " + "; ".join(f"{r.Person} ({r.Hours:,.0f} h of {r.Capacity:,.0f} h)" for r in over.itertuples()))
            if len(people):
                with st.expander("Personnel utilization this month"):
                    st.dataframe(people[["Person", "Hours", "Capacity", "Utilization", "Cost"]].style.format({"Hours": "{:,.1f}", "Capacity": "{:,.0f}", "Utilization": "{:.0%}", "Cost": "${:,.0f}"})
                                 .apply(lambda r: ["background-color: #fecaca" if people.loc[r.name, "Overallocated"] else "" for _ in r], axis=1), width="stretch", hide_index=True)

    a1, a2, a3 = st.columns([2, 1, 1])
    overwrite = a2.checkbox("Overwrite existing", help=f"Replace rows already in {ym} when copying.", key="labor_overwrite")
    if a1.button(f"Copy from previous month ({prev})", width="stretch"):
        try:
            plan, n = wf.copy_month(st.session_state.labor, prev, ym, prog, overwrite)
            st.session_state.labor = plan; st.session_state.labor_ver += 1; st.session_state.pop("result", None); st.rerun()
        except ValueError as e: st.error(str(e))
    if a3.button("Save changes", width="stretch", help="Drops incomplete rows and validates every month of the plan."):
        cleaned, dropped = wf.clean_labor(st.session_state.labor)
        try:
            wf.normalize_labor(cleaned, wf.normalize_grades(st.session_state.grades), st.session_state.programs, st.session_state.burden)
            st.session_state.labor = cleaned; st.session_state.labor_ver += 1
            st.success(f"Saved {len(cleaned)} allocations across {len(wf.labor_months(cleaned))} month(s)" + (f"; removed {dropped} incomplete row(s)." if dropped else "."))
        except ValueError as e: st.error(f"Not saved: {e}")


def fy_options(programs):
    try:
        p = programs.dropna(subset=["Start Date", "End Date"])
        fys = sorted({fiscal_label(m, st.session_state.fy_start) for m in pd.period_range(pd.to_datetime(p["Start Date"]).min().to_period("M"), pd.to_datetime(p["End Date"]).max().to_period("M"), freq="M").to_timestamp()})
        return ["Entire forecast"] + [f"FY{y}" for y in fys]
    except Exception:
        return ["Entire forecast"]

with st.sidebar:
    st.header("Forecast library")
    saved = db_list()
    selected = st.selectbox("Saved forecast", [""] + saved["name"].tolist())
    c1,c2 = st.columns(2)
    if c1.button("Load", width="stretch", disabled=not selected):
        desc, frame, settings = load_forecast(selected)
        set_programs(frame); st.session_state.forecast_name = selected; st.session_state.description = desc
        restore_settings(settings); st.session_state.pop("result",None); st.session_state.pop("opt",None); st.rerun()
    if c2.button("Delete", width="stretch", disabled=not selected): delete_forecast(selected); st.rerun()
    st.divider(); st.header("Simulation")
    st.session_state.runs = st.number_input("Monte Carlo runs", 100, 250000, st.session_state.runs, 1000)
    st.session_state.seed = st.number_input("Random seed", 0, value=st.session_state.seed, step=1)
    st.session_state.fy_start = st.selectbox("Fiscal year begins", list(range(1,13)), index=st.session_state.fy_start-1, format_func=lambda m: pd.Timestamp(2026,m,1).strftime("%B"))
    st.divider(); st.header("Targets")
    st.session_state.target = st.number_input("Revenue target ($, 0 = off)", 0.0, value=float(st.session_state.target), step=100000.0, format="%.0f")
    opts = fy_options(st.session_state.programs)
    st.session_state.target_period = st.selectbox("Target period", opts, index=opts.index(st.session_state.target_period) if st.session_state.target_period in opts else 0)
    st.session_state.profit_target = st.number_input("Profit target ($, 0 = off)", value=float(st.session_state.profit_target), step=50000.0, format="%.0f", help="Used when a labor plan is enabled; compared against the whole forecast.")
    st.divider()
    upload = st.file_uploader("Import CSV or XLSX", type=["csv","xlsx"])
    if not upload: st.session_state.pop("programs_loaded", None)
    elif st.session_state.get("programs_loaded") != (upload.name, upload.size):
        try:
            frame = pd.read_excel(upload, engine="openpyxl") if upload.name.lower().endswith("xlsx") else pd.read_csv(upload)
            frame["Start Date"] = pd.to_datetime(frame["Start Date"]); frame["End Date"] = pd.to_datetime(frame["End Date"])
            for col in COLUMNS:
                if col not in frame.columns:
                    if col == "Use Stage Probability": frame[col] = True
                    elif col == "Opportunity Stage": frame[col] = "Proposal Submitted"
                    else: frame[col] = ""
            set_programs(frame[COLUMNS]); st.session_state.programs_loaded = (upload.name, upload.size); st.session_state.pop("result",None); st.success("Imported. Review inputs, then run simulation.")
        except Exception as e: st.error(f"Import failed: {e}")

st.session_state.forecast_name = st.text_input("Forecast name", value=st.session_state.forecast_name)
st.session_state.description = st.text_area("Description / assumptions", value=st.session_state.description, height=80)

edited = st.data_editor(st.session_state.programs_base, num_rows="dynamic", width="stretch", hide_index=True,
    column_config={
        "Status": st.column_config.SelectboxColumn(options=["Booked","Bid"], required=True),
        "Opportunity Stage": st.column_config.SelectboxColumn(options=list(STAGES), required=True),
        "Amount": st.column_config.NumberColumn(min_value=0.0, format="$%.2f", required=True),
        "Start Date": st.column_config.DateColumn(format="YYYY-MM-DD", required=True),
        "End Date": st.column_config.DateColumn(format="YYYY-MM-DD", required=True),
        "Win Probability": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=.01, format="%.2f"),
        "Use Stage Probability": st.column_config.CheckboxColumn(help="When checked, the opportunity stage determines P(win)."),
        "Prime/Sub": st.column_config.SelectboxColumn(options=["Prime","Sub"]),
    }, key=f"program_editor_{st.session_state.programs_ver}")
st.session_state.programs = edited

with st.expander("Labor allocation (personnel × program × month)", expanded=st.session_state.use_labor):
    st.session_state.use_labor = st.checkbox("Include labor plan in simulation (profit, margin, utilization)", value=st.session_state.use_labor)
    st.caption("Pick a year and month to edit that month's allocations. Edits are kept for every month, and the simulation always uses the full plan. Labor cost on bid programs is incurred only in runs where that bid is won.")
    lc1, lc2 = st.columns([2, 1])
    labor_up = lc1.file_uploader("Import labor plan (XLSX with one worksheet per month, or an all-months CSV with a Month column)", type=["csv", "xlsx"], key="labor_upload")
    lc2.download_button("Download XLSX template", wf.template_xlsx(), "labor_template.xlsx", XLSX_MIME, width="stretch", help="Monthly worksheets plus Pay Grades, Candidates and Program Needs.")
    if labor_up and st.session_state.get("labor_loaded") != (labor_up.name, labor_up.size):
        try:
            lab, gr, cand, needs = wf.read_labor_file(labor_up.name, labor_up.getvalue())
            wf._require(lab, wf.LABOR_COLUMNS, "Allocation sheet")
            if gr is not None: st.session_state.grades = gr[wf.GRADE_COLUMNS]
            if cand is not None: st.session_state.candidates = cand
            if needs is not None: st.session_state.needs = needs
            set_labor_plan(lab[wf.LABOR_COLUMNS])
            st.session_state.labor_loaded = (labor_up.name, labor_up.size); st.session_state.use_labor = True; st.session_state.pop("result", None); st.rerun()
        except Exception as e: st.error(f"Labor import failed: {e}")
    st.session_state.burden = st.number_input("Cost burden multiplier (fringe/overhead on hourly rate)", 0.5, 5.0, float(st.session_state.burden), 0.05)
    st.markdown("**Pay grades**")
    st.session_state.grades = st.data_editor(st.session_state.grades, num_rows="dynamic", hide_index=True, width="stretch",
        column_config={"Hourly Rate": st.column_config.NumberColumn(min_value=0.0, format="$%.2f")}, key="grade_editor")
    st.markdown("**Monthly allocations**")
    labor_month_editor([p for p in edited["Program"].dropna().astype(str).str.strip().unique() if p])
    ex1, ex2 = st.columns(2)
    ex1.download_button("Export all months (CSV)", wf.labor_to_csv(st.session_state.labor), "labor_allocations.csv", "text/csv", width="stretch")
    ex2.download_button("Export monthly worksheets (XLSX)", wf.labor_to_monthly_xlsx(st.session_state.labor), "labor_allocations_by_month.xlsx", XLSX_MIME, width="stretch")

b1,b2,b3 = st.columns([1,1,2])
if b1.button("Save forecast", type="secondary", width="stretch"):
    try:
        d = normalized(edited)
        save_forecast(st.session_state.forecast_name.strip(), st.session_state.description, d[COLUMNS], current_settings()); st.success("Forecast saved to this app instance.")
    except Exception as e: st.error(str(e))
if b2.button("Run simulation", type="primary", width="stretch"):
    try:
        d=normalized(edited); st.session_state.result=(d,simulate(d,st.session_state.runs,st.session_state.seed,active_labor(d)),active_labor(d),current_settings()); st.rerun()
    except Exception as e: st.error(str(e))

if "result" in st.session_state:
    d,r,labor,run_settings = st.session_state.result; totals=r["totals"]; monthly=r["monthly"]
    tgt=run_settings["target"]; tper=run_settings["target_period"]
    m1,m2,m3,m4,m5=st.columns(5)
    m1.metric("Booked",f"${d.loc[d.Status.eq('Booked'),'Amount'].sum():,.0f}")
    m2.metric("Average total",f"${totals.mean():,.0f}")
    m3.metric("Median",f"${np.percentile(totals,50):,.0f}")
    m4.metric("P10",f"${np.percentile(totals,10):,.0f}")
    m5.metric("P90",f"${np.percentile(totals,90):,.0f}")
    if tgt > 0:
        tt = target_totals(r, tper, run_settings["fy_start"]); pt = wf.probability_at_least(tt, tgt)
        t1,t2,t3 = st.columns(3)
        t1.metric(f"Probability of reaching ${tgt:,.0f} ({tper})", f"{pt:.1%}")
        t2.metric(f"Expected revenue ({tper})", f"${tt.mean():,.0f}", f"{tt.mean()-tgt:+,.0f} vs target")
        t3.metric("Target as percentile of outcomes", f"P{(tt < tgt).mean()*100:.0f}")
    tabs=st.tabs(["Executive dashboard","Target probability","Labor & profit","Monthly forecast","Fiscal years","Agencies & managers","Sensitivity","Scenario detail","Exports"])
    tabs=[tabs[0],tabs[3],tabs[4],tabs[5],tabs[6],tabs[7],tabs[8],tabs[1],tabs[2]]
    with tabs[0]:
        left,right=st.columns([2,1])
        with left:
            fig=go.Figure(); fig.add_trace(go.Scatter(x=monthly.Month,y=monthly.P90,line=dict(width=0),showlegend=False)); fig.add_trace(go.Scatter(x=monthly.Month,y=monthly.P10,fill="tonexty",fillcolor="rgba(14,165,233,.15)",line=dict(width=0),name="P10–P90")); fig.add_trace(go.Scatter(x=monthly.Month,y=monthly["Average Scenario"],name="Average",line=dict(color="#10b981",width=3))); fig.add_trace(go.Scatter(x=monthly.Month,y=monthly["Most Likely Specific Scenario"],name="Most likely scenario",line=dict(color="#0ea5e9",width=3))); fig.update_layout(height=430,hovermode="x unified",yaxis_title="Revenue",legend_orientation="h",template="plotly_white"); st.plotly_chart(fig,width="stretch")
        with right:
            st.subheader("Executive highlights"); st.write(f"**Most likely scenario frequency:** {r['mode_frequency']:.1%}"); st.write("**Most likely bid wins:** " + (", ".join(r["modal_wins"]) if r["modal_wins"] else "None")); top=r["sensitivity"].head(3); st.write("**Largest opportunity swings:**"); [st.write(f"• {x.Program}: ${x['Revenue Swing']:,.0f}") for _,x in top.iterrows()]
    with tabs[1]:
        months_lbl=monthly.Month.dt.strftime("%Y-%m"); rev_m=r["revenues"].mean(axis=0)
        fig=go.Figure(go.Bar(x=months_lbl,y=rev_m,name="Revenue",marker_color="#0ea5e9"))
        if r["has_labor"]:
            lab_m=r["costs"].mean(axis=0)
            fig.add_trace(go.Bar(x=months_lbl,y=lab_m,name="Labor",marker_color="#f59e0b")); fig.add_trace(go.Bar(x=months_lbl,y=rev_m-lab_m,name="Profit",marker_color="#10b981"))
        else: st.caption("Enable the labor plan and re-run the simulation to add labor and profit bars.")
        fig.update_layout(height=400,barmode="group",template="plotly_white",hovermode="x unified",yaxis_title="Expected $ per month",xaxis=dict(type="category"),legend_orientation="h"); st.plotly_chart(fig,width="stretch")
        show=monthly.copy(); show.Month=show.Month.dt.strftime("%Y-%m"); st.dataframe(show.style.format({c:"${:,.0f}" for c in show.columns if c!="Month"}),width="stretch",hide_index=True)
    with tabs[2]:
        fy=fiscal_summary(monthly,st.session_state.fy_start); st.dataframe(fy.style.format({c:"${:,.0f}" for c in fy.columns if c!="Fiscal Year"}),width="stretch",hide_index=True)
        cum=cumulative_fiscal(r,run_settings["fy_start"]); st.subheader("Cumulative fiscal-year forecast")
        fy_list=sorted(cum["Fiscal Year"].unique()); default_fy=int(tper.replace("FY","")) if tper.startswith("FY") and int(tper.replace("FY","")) in fy_list else fy_list[0]
        sel=st.selectbox("Fiscal year",fy_list,index=fy_list.index(default_fy),format_func=lambda y:f"FY{y}"); cy=cum[cum["Fiscal Year"]==sel]
        fig=go.Figure(); fig.add_trace(go.Scatter(x=cy.Month,y=cy.P90,line=dict(width=0),showlegend=False)); fig.add_trace(go.Scatter(x=cy.Month,y=cy.P10,fill="tonexty",fillcolor="rgba(14,165,233,.15)",line=dict(width=0),name="P10–P90")); fig.add_trace(go.Scatter(x=cy.Month,y=cy.P50,name="Median",line=dict(color="#0ea5e9",width=2,dash="dash"))); fig.add_trace(go.Scatter(x=cy.Month,y=cy.Average,name="Average",line=dict(color="#10b981",width=3)))
        if tgt>0 and tper==f"FY{sel}": fig.add_hline(y=tgt,line_color="#ef4444",annotation_text="Target")
        fig.update_layout(height=380,hovermode="x unified",yaxis_title="Cumulative revenue",legend_orientation="h",template="plotly_white"); st.plotly_chart(fig,width="stretch")
        show=cy.drop(columns="Fiscal Year").copy(); show.Month=show.Month.dt.strftime("%Y-%m"); st.dataframe(show.style.format({c:"${:,.0f}" for c in show.columns if c!="Month"}),width="stretch",hide_index=True)
    with tabs[3]:
        agency=d.groupby("Funding Agency",as_index=False).agg(Booked=("Amount",lambda s:s[d.loc[s.index,"Status"].eq("Booked")].sum()),Expected=("Amount",lambda s:(s*d.loc[s.index,"Effective Probability"]).sum()))
        manager=d.groupby("Capture Manager",as_index=False).apply(lambda g:pd.Series({"Expected Revenue":(g.Amount*g["Effective Probability"]).sum(),"Pipeline Amount":g.Amount.sum()}),include_groups=False).reset_index(drop=True)
        c1,c2=st.columns(2); c1.subheader("Funding agency"); c1.bar_chart(agency.set_index("Funding Agency")); c1.dataframe(agency,width="stretch",hide_index=True); c2.subheader("Capture manager"); c2.dataframe(manager.sort_values("Expected Revenue",ascending=False).style.format({"Expected Revenue":"${:,.0f}","Pipeline Amount":"${:,.0f}"}),width="stretch",hide_index=True)
    with tabs[4]: st.dataframe(r["sensitivity"].style.format({"Amount":"${:,.0f}","Effective Probability":"{:.0%}","Revenue Swing":"${:,.0f}","Expected Revenue":"${:,.0f}"}),width="stretch",hide_index=True)
    with tabs[5]:
        st.write(f"Exact modal bid combination occurred in **{r['mode_frequency']:.1%}** of runs."); st.write("**Booked:** "+", ".join(d.loc[d.Status.eq("Booked"),"Program"])); st.write("**Bid wins:** "+(", ".join(r["modal_wins"]) if r["modal_wins"] else "None")); st.dataframe(d[["Program","Status","Opportunity Stage","Effective Probability","Funding Agency","Amount"]].style.format({"Effective Probability":"{:.0%}","Amount":"${:,.0f}"}),width="stretch",hide_index=True)
    with tabs[7]:
        if tgt <= 0: st.info("Set a revenue target in the sidebar and re-run to see the probability of hitting it.")
        else:
            fig=go.Figure(go.Histogram(x=tt,nbinsx=60,marker_color="#0ea5e9",name="Simulated outcomes")); fig.add_vline(x=tgt,line_color="#ef4444",line_width=3,annotation_text="Target"); fig.update_layout(height=380,template="plotly_white",xaxis_title=f"Revenue ({tper})",yaxis_title="Runs"); st.plotly_chart(fig,width="stretch")
            levels=sorted({0.5,0.75,0.9,1.0,1.1,1.25,1.5}); st.dataframe(pd.DataFrame({"Target":[tgt*x for x in levels],"% of target":levels,"Probability of reaching":[wf.probability_at_least(tt,tgt*x) for x in levels]}).style.format({"Target":"${:,.0f}","% of target":"{:.0%}","Probability of reaching":"{:.1%}"}),width="stretch",hide_index=True)
            st.caption("Probability reflects award uncertainty only (delay and funding changes are not modeled).")
    with tabs[8]:
        if labor is None: st.info("Enable and fill in the labor allocation section above, then re-run the simulation.")
        else:
            ps=wf.profit_summary(totals,r["cost_totals"]); p1,p2,p3,p4,p5=st.columns(5)
            p1.metric("Expected labor cost",f"${ps['Expected Labor Cost']:,.0f}"); p2.metric("Expected profit",f"${ps['Expected Profit']:,.0f}"); p3.metric("Expected margin",f"{ps['Expected Margin']:.1%}"); p4.metric("P(profit > 0)",f"{ps['P(Profit > 0)']:.1%}"); p5.metric("Profit P10 / P90",f"${ps['Profit P10']:,.0f} / ${ps['Profit P90']:,.0f}")
            if run_settings["profit_target"]: st.metric(f"Probability of reaching profit target ${run_settings['profit_target']:,.0f}",f"{wf.probability_at_least(ps['profit'],run_settings['profit_target']):.1%}")
            mp=pd.DataFrame({"Month":monthly.Month,"Expected Revenue":r["revenues"].mean(axis=0),"Expected Labor Cost":r["costs"].mean(axis=0)}); mp["Expected Profit"]=mp["Expected Revenue"]-mp["Expected Labor Cost"]
            fig=go.Figure(data=[go.Bar(x=mp.Month,y=mp[c],name=c) for c in ["Expected Revenue","Expected Labor Cost"]]); fig.add_trace(go.Scatter(x=mp.Month,y=mp["Expected Profit"],name="Expected Profit",line=dict(color="#10b981",width=3))); fig.update_layout(height=380,barmode="group",template="plotly_white"); st.plotly_chart(fig,width="stretch")
            st.subheader("Programs"); st.dataframe(wf.program_financials(d,labor,d["Effective Probability"]).style.format({"Amount":"${:,.0f}","P(win)":"{:.0%}","Hours":"{:,.0f}","Labor Cost":"${:,.0f}","Profit If Won":"${:,.0f}","Margin If Won":"{:.1%}","Expected Profit":"${:,.0f}"}),width="stretch",hide_index=True)
            st.subheader("Personnel (hours assume all programs are won)"); st.dataframe(wf.person_summary(labor).style.format({"Total Hours":"{:,.0f}","Labor Cost":"${:,.0f}","Peak Month Hours":"{:,.0f}","Avg Utilization":"{:.0%}"}),width="stretch",hide_index=True)
            st.subheader("Labor cost by pay grade"); st.dataframe(labor.groupby("Pay Grade",as_index=False)[["Hours","Labor Cost"]].sum().style.format({"Hours":"{:,.0f}","Labor Cost":"${:,.0f}"}),width="stretch",hide_index=True)
    with tabs[6]:
        csv=monthly.copy(); csv.Month=csv.Month.dt.strftime("%Y-%m"); settings=run_settings
        snapshot=d[COLUMNS].copy(); snapshot["Start Date"]=snapshot["Start Date"].dt.strftime("%Y-%m-%d"); snapshot["End Date"]=snapshot["End Date"].dt.strftime("%Y-%m-%d")
        archive={"forecast_name":st.session_state.forecast_name,"description":st.session_state.description,"settings":settings,"programs":json.loads(snapshot.to_json(orient="records"))}
        cumcsv=cumulative_fiscal(r,run_settings["fy_start"]); cumcsv.Month=cumcsv.Month.dt.strftime("%Y-%m")
        st.download_button("Download cumulative fiscal-year CSV",cumcsv.to_csv(index=False).encode(),"cumulative_fiscal_forecast.csv","text/csv",width="stretch")
        st.download_button("Download monthly forecast CSV",csv.to_csv(index=False).encode(),"monthly_revenue_forecast.csv","text/csv",width="stretch")
        st.download_button("Download portable scenario JSON",json.dumps(archive,indent=2).encode(),"forecast_scenario.json","application/json",width="stretch")
        st.download_button("Download executive PDF",pdf_report(st.session_state.forecast_name,st.session_state.description,d,r,st.session_state.fy_start),"revenue_forecast_executive_report.pdf","application/pdf",width="stretch")

st.divider()
st.header("Staffing optimizer")
with st.expander("Optimize resource allocation across candidate personnel", expanded=False):
    st.caption("Candidates: Person, Pay Grade, Experience Years, Skills (semicolon-separated), Direct Allocation (0–1 share of available hours that can be charged direct), Available Hours (per month, default 160). Program needs: hours per month, required skills, minimum experience years; blank needs default to a share of revenue.")
    st.markdown("**Candidate personnel**")
    st.session_state.candidates = st.data_editor(st.session_state.candidates, num_rows="dynamic", hide_index=True, width="stretch",
        column_config={"Direct Allocation": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=.05), "Experience Years": st.column_config.NumberColumn(min_value=0.0), "Available Hours": st.column_config.NumberColumn(min_value=0.0)}, key="cand_editor")
    st.markdown("**Program needs (optional)**")
    st.session_state.needs = st.data_editor(st.session_state.needs, num_rows="dynamic", hide_index=True, width="stretch", key="needs_editor")
    o1, o2, o3 = st.columns(3)
    w_success = o1.slider("Weight on project success (staffing coverage & fit)", 0.0, 2.0, 0.5, 0.1, help="0 = pure profit maximization; higher values staff programs more fully with better-fit people.")
    min_margin = o2.slider("Minimum program margin", 0.0, 0.9, 0.10, 0.01)
    labor_share = o3.slider("Default labor share of revenue (if hours not given)", 0.1, 0.95, 0.65, 0.05)
    if st.button("Optimize allocation", type="primary"):
        try:
            d = normalized(edited)
            grades = wf.normalize_grades(st.session_state.grades)
            lab, cov = wf.optimize_allocation(d, st.session_state.candidates, grades, st.session_state.needs, st.session_state.burden, w_success, min_margin, labor_share)
            st.session_state.opt = (d, lab, cov)
        except Exception as e: st.error(str(e))
    if "opt" in st.session_state:
        d_o, lab_o, cov_o = st.session_state.opt
        if lab_o.empty: st.warning("No profitable staffing found under these constraints. Try lowering the minimum margin or raising the success weight.")
        else:
            nl = wf.normalize_labor(lab_o, wf.normalize_grades(st.session_state.grades), d_o, st.session_state.burden)
            pf = wf.program_financials(d_o, nl, d_o["Effective Probability"])
            q1, q2, q3 = st.columns(3)
            q1.metric("Total labor cost (if all won)", f"${nl['Labor Cost'].sum():,.0f}")
            q2.metric("Expected profit", f"${pf['Expected Profit'].sum():,.0f}")
            q3.metric("Avg coverage (revenue-weighted)", f"{np.average(cov_o['Coverage'], weights=d_o['Amount'].clip(lower=1e-9)):.0%}")
            st.dataframe(cov_o.style.format({"Hours Needed / Month": "{:,.0f}", "Hours Staffed / Month": "{:,.0f}", "Coverage": "{:.0%}", "Staffing Cost": "${:,.0f}"}), width="stretch", hide_index=True)
            st.dataframe(wf.person_summary(nl).style.format({"Total Hours": "{:,.0f}", "Labor Cost": "${:,.0f}", "Peak Month Hours": "{:,.0f}", "Avg Utilization": "{:.0%}"}), width="stretch", hide_index=True)
            out = lab_o.assign(Month=lab_o["Month"].dt.strftime("%Y-%m"))
            oc1, oc2 = st.columns(2)
            oc1.download_button("Download optimized allocation CSV", out.to_csv(index=False).encode(), "optimized_allocation.csv", "text/csv", width="stretch")
            if oc2.button("Use as labor plan", width="stretch"):
                set_labor_plan(out); st.session_state.use_labor = True; st.session_state.pop("result", None); st.rerun()

with st.expander("V2 assumptions"):
    st.markdown("""- Booked programs occur in every run. Each bid is sampled independently.\n- Checked stage probabilities override manually entered P(win).\n- Revenue is spread evenly across inclusive calendar months.\n- SQLite saves are local to the running app instance. On ephemeral hosting, use the portable JSON/CSV downloads for durable retention.\n- P10/P50/P90 reflect award uncertainty only. Delay, funding reduction, and correlated-award modeling are reserved for V3.\n- Labor allocations are edited one month at a time, but the simulation always uses every month of the plan. Labor cost for a bid program is incurred only in runs where it is won; profit = revenue − labor cost (no other costs).\n- The optimizer is a linear program: constant monthly hours per person per program, capacity = available hours × direct allocation across concurrently active programs, revenue assumed proportional to quality-weighted staffing coverage.""")
