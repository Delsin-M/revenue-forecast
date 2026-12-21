"""Labor allocation, profit statistics, target probabilities and staffing optimization.

Pure pandas/numpy/scipy so it can be tested without Streamlit.
"""
import io

import numpy as np
import pandas as pd
from scipy.optimize import linprog

LABOR_COLUMNS = ["Person", "Program", "Month", "Hours", "Pay Grade"]
MONTHLY_COLUMNS = ["Person", "Program", "Hours", "Pay Grade"]
GRADE_COLUMNS = ["Pay Grade", "Hourly Rate"]
CANDIDATE_COLUMNS = ["Person", "Pay Grade", "Experience Years", "Skills", "Direct Allocation", "Available Hours"]
NEEDS_COLUMNS = ["Program", "Hours Per Month", "Required Skills", "Min Experience Years"]
DEFAULT_MONTHLY_CAPACITY = 160.0
SHEET_MONTH_FORMATS = ["%Y-%m", "%b %Y", "%B %Y", "%b-%Y", "%B-%Y"]

DEFAULT_GRADES = pd.DataFrame({
    "Pay Grade": ["Junior", "Mid", "Senior", "Principal"],
    "Hourly Rate": [55.0, 80.0, 115.0, 155.0],
})
DEFAULT_LABOR = pd.DataFrame([
    ["Avery Chen", "Booked Program Alpha", "2026-01", 100, "Senior"],
    ["Sam Ortiz", "Booked Program Alpha", "2026-01", 120, "Mid"],
    ["Avery Chen", "Bid Program Beta", "2026-04", 40, "Senior"],
], columns=LABOR_COLUMNS)
DEFAULT_CANDIDATES = pd.DataFrame([
    ["Avery Chen", "Senior", 12, "radar; ml", 0.85, 160],
    ["Sam Ortiz", "Mid", 6, "radar", 0.90, 160],
    ["Jo Park", "Junior", 2, "ml; software", 0.95, 160],
    ["Lee Nguyen", "Principal", 20, "radar; ml; systems", 0.60, 160],
], columns=CANDIDATE_COLUMNS)
DEFAULT_NEEDS = pd.DataFrame([
    ["Booked Program Alpha", 400, "radar", 5],
    ["Bid Program Beta", 250, "ml", 3],
    ["Bid Program Gamma", 200, "systems", 5],
], columns=NEEDS_COLUMNS)


def _key(s):
    return s.astype(str).str.strip().str.lower()


def _skills(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return set()
    return {s.strip().lower() for s in str(text).replace(",", ";").split(";") if s.strip()}


def _require(df, cols, label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing column(s): {', '.join(missing)}")


def _months(series, label="Month"):
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{label} values must be valid dates or YYYY-MM.")
    return parsed.dt.to_period("M").dt.to_timestamp()


def canonical_months(series):
    """Month values as 'YYYY-MM' strings; unparseable values are left as text."""
    series = pd.Series(series)
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return parsed.dt.strftime("%Y-%m").where(parsed.notna(), series.astype(str))


def sheet_month(name):
    """'YYYY-MM' for a worksheet named like 2026-01, Jan 2026 or January 2026; otherwise None."""
    for fmt in SHEET_MONTH_FORMATS:
        try:
            return pd.to_datetime(str(name).strip(), format=fmt).strftime("%Y-%m")
        except ValueError:
            continue
    return None


def _monthly_sheets_to_labor(sheets):
    frames, seen = [], {}
    for name, df in sheets.items():
        month = sheet_month(name)
        if month is None:
            continue
        if month in seen:
            raise ValueError(f"Worksheets '{seen[month]}' and '{name}' are both {month}.")
        seen[month] = name
        _require(df, MONTHLY_COLUMNS, f"Worksheet '{name}'")
        x = df.dropna(how="all", subset=MONTHLY_COLUMNS)
        if "Month" in x.columns and x["Month"].notna().any():
            stated = canonical_months(x["Month"].dropna())
            if (stated != month).any():
                raise ValueError(f"Worksheet '{name}' has rows whose Month column is not {month}.")
        frames.append(x[MONTHLY_COLUMNS].assign(Month=month)[LABOR_COLUMNS])
    return frames


def read_labor_file(name, data):
    """Return (labor, grades_or_None, candidates_or_None, needs_or_None) from a CSV or XLSX upload.

    CSV: one table with a Month column. XLSX sheets (case-insensitive): one worksheet per month named
    like 2026-01 (columns Person, Program, Hours, Pay Grade), an optional all-months Allocations sheet
    (with a Month column), Pay Grades, Candidates, Program Needs. Without any of those, the first sheet is used.
    """
    if name.lower().endswith("csv"):
        return pd.read_csv(io.BytesIO(data)), None, None, None
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
    lower = {k.strip().lower(): v for k, v in sheets.items()}
    frames = _monthly_sheets_to_labor(sheets)
    if "allocations" in lower and frames:
        _require(lower["allocations"], LABOR_COLUMNS, "Allocations sheet")
        frames.insert(0, lower["allocations"][LABOR_COLUMNS])
    if frames:
        labor = pd.concat(frames, ignore_index=True)
    else:
        labor = lower.get("allocations", next(iter(sheets.values())))
    return labor, lower.get("pay grades"), lower.get("candidates"), lower.get("program needs")


def clean_labor(labor):
    """Drop incomplete rows and return (cleaned labor with 'YYYY-MM' months, number of rows dropped)."""
    x = labor.copy()
    x["Month"] = canonical_months(x["Month"])
    for col in ["Person", "Program", "Pay Grade"]:
        x[col] = x[col].astype("object").where(x[col].notna(), None)
        x[col] = x[col].map(lambda v: v.strip() if isinstance(v, str) else v).replace("", None)
    x["Hours"] = pd.to_numeric(x["Hours"], errors="coerce")
    keep = x[["Person", "Program", "Pay Grade", "Hours"]].notna().all(axis=1)
    return x[keep][LABOR_COLUMNS].reset_index(drop=True), int((~keep).sum())


def labor_months(labor):
    """Sorted 'YYYY-MM' months that have at least one allocation row."""
    m = canonical_months(labor["Month"])
    return sorted({v for v in m if sheet_month(v)})


def month_rows(labor, month, program=None):
    """Allocations for one month (optionally one program) as Person, Program, Hours, Pay Grade."""
    mask = canonical_months(labor["Month"]).eq(month)
    if program:
        mask &= _key(labor["Program"]).eq(program.strip().lower())
    x = labor[mask][MONTHLY_COLUMNS].copy()
    x["Hours"] = pd.to_numeric(x["Hours"], errors="coerce").astype(float)
    return x.reset_index(drop=True)


def replace_month_rows(labor, month, rows, program=None):
    """Return labor with the month's rows (or just one program's rows in that month) replaced by `rows`."""
    out = labor.copy()
    out["Month"] = canonical_months(out["Month"])
    drop = out["Month"].eq(month)
    if program:
        drop &= _key(out["Program"]).eq(program.strip().lower())
    new = rows[MONTHLY_COLUMNS].dropna(how="all").copy()
    if program:
        new["Program"] = new["Program"].where(new["Program"].notna() & (new["Program"].astype(str).str.strip() != ""), program)
    new["Month"] = month
    parts = [out[~drop]] + ([new[LABOR_COLUMNS]] if len(new) else [])
    merged = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].reset_index(drop=True)
    return merged.sort_values("Month", kind="stable", ignore_index=True)


def copy_month(labor, source, target, program=None, overwrite=False):
    """Copy one month's allocations (optionally one program's) onto another month. Returns (labor, rows copied)."""
    src = month_rows(labor, source, program)
    if src.empty:
        raise ValueError(f"{source} has no allocations to copy.")
    if len(month_rows(labor, target, program)) and not overwrite:
        raise ValueError(f"{target} already has allocations; tick overwrite to replace them.")
    return replace_month_rows(labor, target, src, program), len(src)


def monthly_summary(rows, grades, candidates=None, burden=1.0, default_capacity=DEFAULT_MONTHLY_CAPACITY):
    """Staffing summary for one month's allocation rows (all programs).

    Capacity is each allocated person's Available Hours from Candidates (default 160 when absent).
    Returns (metrics dict, per-person DataFrame).
    """
    x = rows.dropna(subset=["Person", "Hours"]).copy()
    x["Hours"] = pd.to_numeric(x["Hours"], errors="coerce").fillna(0.0).astype(float)
    rates = dict(zip(_key(grades["Pay Grade"]), pd.to_numeric(grades["Hourly Rate"], errors="coerce")))
    x["Cost"] = x["Hours"] * _key(x["Pay Grade"]).map(rates).astype(float).fillna(0.0) * float(burden)
    caps = {}
    if candidates is not None and {"Person", "Available Hours"} <= set(candidates.columns):
        c = candidates.dropna(subset=["Person"])
        caps = dict(zip(_key(c["Person"]), pd.to_numeric(c["Available Hours"], errors="coerce")))
    x["_k"] = _key(x["Person"])
    people = x.groupby("_k", sort=False).agg(Person=("Person", "first"), Hours=("Hours", "sum"), Cost=("Cost", "sum")).reset_index(drop=True)
    people["Capacity"] = _key(people["Person"]).map(caps).fillna(default_capacity).astype(float)
    people["Utilization"] = np.where(people["Capacity"] > 0, people["Hours"] / people["Capacity"].where(people["Capacity"] > 0, 1.0), 0.0)
    people["Overallocated"] = people["Hours"] > people["Capacity"] + 1e-9
    cap = float(people["Capacity"].sum())
    hours = float(people["Hours"].sum())
    metrics = {
        "Total Hours": hours,
        "Labor Cost": float(people["Cost"].sum()),
        "Capacity": cap,
        "Utilization": hours / cap if cap > 0 else 0.0,
        "Overallocated": int(people["Overallocated"].sum()),
    }
    return metrics, people


def _write_month_sheets(writer, labor):
    clean, _ = clean_labor(labor)
    months = labor_months(clean)
    for m in months:
        month_rows(clean, m).to_excel(writer, sheet_name=m, index=False)
    if not months:
        pd.DataFrame(columns=LABOR_COLUMNS).to_excel(writer, sheet_name="Allocations", index=False)


def labor_to_monthly_xlsx(labor):
    """XLSX with one worksheet per month (named YYYY-MM) holding Person, Program, Hours, Pay Grade."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        _write_month_sheets(w, labor)
    return buf.getvalue()


def labor_to_csv(labor):
    """CSV bytes of all months (Month column included)."""
    clean, _ = clean_labor(labor)
    return clean.to_csv(index=False).encode()


def template_xlsx(labor=None):
    """Monthly worksheets plus Pay Grades, Candidates and Program Needs."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        _write_month_sheets(w, DEFAULT_LABOR if labor is None else labor)
        DEFAULT_GRADES.to_excel(w, sheet_name="Pay Grades", index=False)
        DEFAULT_CANDIDATES.to_excel(w, sheet_name="Candidates", index=False)
        DEFAULT_NEEDS.to_excel(w, sheet_name="Program Needs", index=False)
    return buf.getvalue()


def normalize_grades(grades):
    _require(grades, GRADE_COLUMNS, "Pay grades")
    g = grades[GRADE_COLUMNS].dropna(subset=["Pay Grade"]).copy()
    g["Pay Grade"] = g["Pay Grade"].astype(str).str.strip()
    g["Hourly Rate"] = pd.to_numeric(g["Hourly Rate"], errors="coerce")
    if g["Hourly Rate"].isna().any() or (g["Hourly Rate"] < 0).any():
        raise ValueError("Pay grade hourly rates must be non-negative numbers.")
    if _key(g["Pay Grade"]).duplicated().any():
        raise ValueError("Pay grade names must be unique.")
    return g.reset_index(drop=True)


def normalize_labor(labor, grades, programs, burden=1.0):
    """Validate a personnel allocation sheet and attach hourly rate and cost."""
    _require(labor, LABOR_COLUMNS, "Allocation sheet")
    x = labor.dropna(subset=["Person", "Program", "Month", "Hours"]).copy()
    if x.empty:
        raise ValueError("Allocation sheet has no complete rows.")
    x["Person"] = x["Person"].astype(str).str.strip()
    x["Hours"] = pd.to_numeric(x["Hours"], errors="coerce")
    if x["Hours"].isna().any() or (x["Hours"] < 0).any():
        raise ValueError("Hours must be non-negative numbers.")
    x["Month"] = _months(x["Month"])
    names = dict(zip(_key(programs["Program"]), programs["Program"]))
    pk = _key(x["Program"])
    unknown = sorted(set(x.loc[~pk.isin(names), "Program"].astype(str)))
    if unknown:
        raise ValueError("Allocation sheet references programs not in the forecast: " + ", ".join(unknown))
    x["Program"] = pk.map(names)
    rates = dict(zip(_key(grades["Pay Grade"]), grades["Hourly Rate"]))
    gk = _key(x["Pay Grade"])
    bad = sorted(set(x.loc[~gk.isin(rates), "Pay Grade"].astype(str)))
    if bad:
        raise ValueError("Pay grades not defined in the pay grade table: " + ", ".join(bad))
    x["Hourly Rate"] = gk.map(rates).astype(float) * float(burden)
    x["Labor Cost"] = x["Hours"] * x["Hourly Rate"]
    return x[["Person", "Program", "Month", "Hours", "Pay Grade", "Hourly Rate", "Labor Cost"]].reset_index(drop=True)


def cost_matrix(labor, programs, months):
    """Labor cost and hours per (program, month) aligned to the simulation grid."""
    cost = np.zeros((len(programs), len(months)))
    hours = np.zeros_like(cost)
    pidx = {p: i for i, p in enumerate(programs["Program"])}
    midx = {m: i for i, m in enumerate(months.to_timestamp())}
    for prog, month, h, lc in zip(labor["Program"], labor["Month"], labor["Hours"], labor["Labor Cost"]):
        i, j = pidx[prog], midx[month]
        cost[i, j] += lc
        hours[i, j] += h
    return cost, hours


def probability_at_least(values, target):
    values = np.asarray(values)
    return float((values >= target).mean())


def profit_summary(totals, cost_totals):
    """Distribution statistics from per-run revenue and labor cost totals."""
    profit = totals - cost_totals
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.where(totals > 0, profit / totals, 0.0)
    pct = lambda a, q: float(np.percentile(a, q))
    return {
        "profit": profit,
        "margin": margin,
        "Expected Revenue": float(totals.mean()),
        "Expected Labor Cost": float(cost_totals.mean()),
        "Expected Profit": float(profit.mean()),
        "Expected Margin": float(profit.mean() / totals.mean()) if totals.mean() > 0 else 0.0,
        "Profit P10": pct(profit, 10), "Profit P50": pct(profit, 50), "Profit P90": pct(profit, 90),
        "P(Profit > 0)": float((profit > 0).mean()),
    }


def program_financials(programs, labor, probabilities):
    """Per-program revenue, labor cost, profit if won, and probability-weighted values."""
    cost = labor.groupby("Program")["Labor Cost"].sum()
    hours = labor.groupby("Program")["Hours"].sum()
    f = programs[["Program", "Status", "Amount"]].copy()
    f["P(win)"] = np.asarray(probabilities, dtype=float)
    f["Hours"] = f["Program"].map(hours).fillna(0.0)
    f["Labor Cost"] = f["Program"].map(cost).fillna(0.0)
    f["Profit If Won"] = f["Amount"] - f["Labor Cost"]
    f["Margin If Won"] = np.where(f["Amount"] > 0, f["Profit If Won"] / f["Amount"], 0.0)
    f["Expected Profit"] = f["Profit If Won"] * f["P(win)"]
    return f


def person_summary(labor, hours_per_month=160.0):
    g = labor.groupby(["Person", "Month"], as_index=False)["Hours"].sum()
    s = labor.groupby("Person").agg(**{"Total Hours": ("Hours", "sum"), "Labor Cost": ("Labor Cost", "sum"),
                                       "Pay Grade": ("Pay Grade", "last")})
    s["Peak Month Hours"] = g.groupby("Person")["Hours"].max()
    s["Avg Utilization"] = g.groupby("Person")["Hours"].mean() / hours_per_month
    s["Overallocated Months"] = g[g["Hours"] > hours_per_month].groupby("Person").size()
    s["Overallocated Months"] = s["Overallocated Months"].fillna(0).astype(int)
    return s.reset_index()


def monthly_labor(labor):
    return labor.groupby("Month", as_index=False)[["Hours", "Labor Cost"]].sum()


def optimize_allocation(programs, candidates, grades, needs=None, burden=1.0, success_weight=0.5,
                        min_margin=0.0, default_labor_share=0.65, experience_target=5.0):
    """Linear-program staffing: choose monthly hours per (person, program).

    Delivery coverage q_j in [0,1] is the quality-weighted staffed hours over the hours needed.
    Objective: sum_j P_j * [Revenue_j * q_j * (1 + success_weight) - LaborCost_j].
    Each person's monthly hours across concurrently active programs are capped at
    Available Hours * Direct Allocation (all programs assumed staffed simultaneously),
    and each program's labor cost is capped at (1 - min_margin) * its amount.
    Returns (labor, coverage).
    """
    _require(candidates, CANDIDATE_COLUMNS[:5], "Candidates")
    c = candidates.dropna(subset=["Person"]).reset_index(drop=True).copy()
    if c.empty:
        raise ValueError("Add at least one candidate.")
    c["Person"] = c["Person"].astype(str).str.strip()
    c["Experience Years"] = pd.to_numeric(c["Experience Years"], errors="coerce").fillna(0.0)
    c["Direct Allocation"] = pd.to_numeric(c["Direct Allocation"], errors="coerce").fillna(1.0).clip(0, 1)
    avail = pd.to_numeric(c["Available Hours"], errors="coerce") if "Available Hours" in c else pd.Series(np.nan, index=c.index)
    c["Available Hours"] = avail.fillna(160.0).clip(lower=0)
    rates = dict(zip(_key(grades["Pay Grade"]), grades["Hourly Rate"]))
    bad = sorted(set(c.loc[~_key(c["Pay Grade"]).isin(rates), "Pay Grade"].astype(str)))
    if bad:
        raise ValueError("Candidate pay grades not defined: " + ", ".join(bad))
    rate = _key(c["Pay Grade"]).map(rates).to_numpy(float) * burden
    cap = (c["Available Hours"] * c["Direct Allocation"]).to_numpy(float)

    d = programs.reset_index(drop=True)
    n_p, n_j = len(c), len(d)
    months = pd.period_range(d["Start Date"].min().to_period("M"), d["End Date"].max().to_period("M"), freq="M")
    active = np.zeros((n_j, len(months)), dtype=bool)
    for j, r in d.iterrows():
        active[j] = (months >= r["Start Date"].to_period("M")) & (months <= r["End Date"].to_period("M"))
    n_mo = active.sum(axis=1)

    nd = pd.DataFrame({"Program": d["Program"]})
    if needs is not None and len(needs):
        _require(needs, ["Program"], "Program needs")
        n = needs.copy()
        n["_k"] = _key(n["Program"])
        n = n.drop_duplicates("_k").set_index("_k")
        k = _key(d["Program"])
        for col in NEEDS_COLUMNS[1:]:
            nd[col] = k.map(n[col]).to_numpy() if col in n.columns else np.nan
    else:
        for col in NEEDS_COLUMNS[1:]:
            nd[col] = np.nan
    avg_rate = float(rate.mean()) if len(rate) else 1.0
    default_hours = d["Amount"].to_numpy(float) / n_mo * default_labor_share / max(avg_rate, 1e-9)
    need = pd.to_numeric(nd["Hours Per Month"], errors="coerce").to_numpy(float)
    need = np.where(np.isnan(need) | (need <= 0), default_hours, need)
    req_years = pd.to_numeric(nd["Min Experience Years"], errors="coerce").fillna(experience_target).to_numpy(float)

    fit = np.zeros((n_p, n_j))
    cskills = [_skills(s) for s in c["Skills"]]
    for j in range(n_j):
        req = _skills(nd.loc[j, "Required Skills"])
        for p in range(n_p):
            skill = 1.0 if not req else len(req & cskills[p]) / len(req)
            exp = min(1.0, c.loc[p, "Experience Years"] / max(req_years[j], 1e-9))
            fit[p, j] = 0.5 * skill + 0.5 * exp if skill > 0 else 0.0

    prob = d["Effective Probability"].to_numpy(float) if "Effective Probability" in d else np.ones(n_j)
    amount = d["Amount"].to_numpy(float)
    nx = n_p * n_j
    xi = lambda p, j: p * n_j + j
    obj = np.zeros(nx + n_j)
    for j in range(n_j):
        obj[nx + j] = -prob[j] * amount[j] * (1 + success_weight)
        for p in range(n_p):
            obj[xi(p, j)] = prob[j] * rate[p] * n_mo[j]

    A, b = [], []
    for p in range(n_p):
        for m in range(len(months)):
            js = np.where(active[:, m])[0]
            if len(js):
                row = np.zeros(nx + n_j)
                row[[xi(p, j) for j in js]] = 1
                A.append(row); b.append(cap[p])
    for j in range(n_j):
        row = np.zeros(nx + n_j)
        row[nx + j] = 1
        for p in range(n_p):
            row[xi(p, j)] = -fit[p, j] / need[j]
        A.append(row); b.append(0.0)
        row = np.zeros(nx + n_j)
        for p in range(n_p):
            row[xi(p, j)] = rate[p] * n_mo[j]
        A.append(row); b.append((1 - min_margin) * amount[j])
    bounds = [(0, 0 if fit[p, j] == 0 else None) for p in range(n_p) for j in range(n_j)] + [(0, 1)] * n_j
    res = linprog(obj, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
    if not res.success:
        raise ValueError(f"Optimization failed: {res.message}")

    x = res.x[:nx].reshape(n_p, n_j)
    rows = []
    for p in range(n_p):
        for j in range(n_j):
            if x[p, j] >= 0.05:
                for m in np.where(active[j])[0]:
                    rows.append([c.loc[p, "Person"], d.loc[j, "Program"], months[m].to_timestamp(),
                                 round(float(x[p, j]), 1), c.loc[p, "Pay Grade"]])
    labor = pd.DataFrame(rows, columns=LABOR_COLUMNS)
    cov = pd.DataFrame({
        "Program": d["Program"],
        "Hours Needed / Month": need,
        "Hours Staffed / Month": x.sum(axis=0),
        "Coverage": res.x[nx:],
        "Staffing Cost": (x * rate[:, None]).sum(axis=0) * n_mo,
    })
    return labor, cov
