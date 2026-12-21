# Revenue Forecasting Simulator V2.1

This repository's root is the current app (V2.1: V2 plus a month-based labor allocation editor).

```bash
pip install -r requirements.txt
streamlit run revenue_forecaster.py
pytest test_workforce.py
```

Older versions are kept for reference in `archive/` (`previous_root/` is the original root app and legacy script; `v2_complete/` is V2). They are not maintained. The commit tagged `before-collapse` has the previous multi-folder layout.

## Deploy to Streamlit Community Cloud

Set the main file to `revenue_forecaster.py` at the repository root, then push to the branch Streamlit Cloud uses. `startup.sh` and the devcontainer already run that file.

## V2 features

- SQLite save/load/delete forecast library
- Portable scenario JSON export
- Stage-based win probabilities with manual override
- Capture manager, prime/sub, and prime organization inputs
- Monte Carlo monthly and fiscal-year forecasts
- Executive summary, agency and manager views
- Opportunity sensitivity ranking
- CSV and executive PDF export

## Important hosting note

Streamlit Community Cloud local files can be ephemeral. Treat downloaded JSON scenarios as the durable portable save format. A managed database should be used for durable multi-user storage.

## Targets, labor plans and staffing optimizer

- **Target probability**: set a revenue target (whole forecast or one fiscal year) in the sidebar; results show the probability of reaching it plus a histogram and threshold table.
- **Labor allocation (monthly)**: expand "Labor allocation" and choose a **Year** (2026-2029, plus any year already in the plan), **Month**, and optionally a **Program** (default *All Programs*). The table shows only that selection: `Person, Program, Hours, Pay Grade`.
  - Edit hours, add or remove rows, and reassign people to other programs. Edits are kept for every month as you navigate; the Monte Carlo simulation always uses the full all-months plan, regardless of the month on screen.
  - **Copy from previous month** copies the selected month (or program) from the month before; tick *Overwrite existing* to replace rows already there.
  - **Save changes** drops incomplete rows and validates every month (unknown programs or pay grades are reported).
  - The **staffing summary** above the table covers all programs in the month: allocated hours, labor cost (with burden), capacity, utilization, and overallocated people. Capacity is each allocated person's `Available Hours` from the Candidates table (160 if not listed); anyone over it is highlighted.
- **Import / export**
  - CSV: one file, all months, columns `Person, Program, Month (YYYY-MM), Hours, Pay Grade`.
  - XLSX: one worksheet per month named `2026-01` (or `Jan 2026` / `January 2026`) with columns `Person, Program, Hours, Pay Grade`; optional `Pay Grades`, `Candidates`, `Program Needs` sheets. V2 workbooks with a single all-months `Allocations` sheet still import.
  - The XLSX template contains monthly sheets plus Pay Grades, Candidates and Program Needs. "Export monthly worksheets" downloads the current plan, one sheet per month.
  - Results gain a "Labor & profit" tab (profit/margin distribution, P(profit>0), optional profit-target probability, per-program and per-person statistics).
- **Staffing optimizer**: fill in candidates (experience, skills, direct allocation, pay grade) and program needs, pick the success-vs-profit weight, and click "Optimize allocation". The result can be applied as the labor plan.
- Run tests with `pytest test_workforce.py`.

## Sample files

`samples/` has files you can import to try the app:

- `sample_program_capture.csv`: five programs (two booked, three bids). Import it in the sidebar's program import.
- `sample_labor_allocation.xlsx`: one worksheet per month (`2026-01` to `2026-08`) plus `Pay Grades`, `Candidates` and `Program Needs`. Import it in the Labor allocation section. Omar Haddad is deliberately over capacity in May (180 h of 160 h) to show the overallocation warning.

Import the programs first: labor program names must match the program names exactly.
