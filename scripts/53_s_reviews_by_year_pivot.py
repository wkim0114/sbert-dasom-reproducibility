"""
53_s_reviews_by_year_pivot.py  —  Supplementary table: reviews per year, analysis samples (E12-B task 3)
=======================================================================================================
Input : outputs/E12/E12_0_reviews_by_year.csv (city, stage ∈ {raw, analysis}, year, n) from E12-0.
Output: outputs/E12/S_reviews_by_year_pivot.csv  — columns year, nyc, chicago, la (counts in the ANALYSIS sets,
        i.e. the E0 samples after preprocessing; missing city-years = 0), a 'no_date' row (unparseable dates, <= 0.5%)
        and a final 'total' row equal to the E0 sample sizes (18,171 / 17,853 / 17,867). Checks: no year > 2024.
"""
import os, sys, io
import pandas as pd
if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
N_E0 = {"nyc": 18171, "chicago": 17853, "la": 17867}

df = pd.read_csv(os.path.join(OUT, "E12_0_reviews_by_year.csv"), encoding="utf-8")
a = df[df.stage == "analysis"]
pv = a.pivot_table(index="year", columns="city", values="n", aggfunc="sum", fill_value=0).astype(int)
pv = pv.reindex(columns=["nyc", "chicago", "la"], fill_value=0).sort_index()
assert pv.index.max() <= 2024, pv.index.max()
# reviews whose date could not be parsed (E12-0: parse rate >= 99.7%) carry no year -> explicit 'no_date' row so that
# the column totals equal the E0 sample sizes
no_date = {c: n - int(pv[c].sum()) for c, n in N_E0.items()}
for c, n in N_E0.items():
    assert 0 <= no_date[c] <= 0.005 * n, (c, int(pv[c].sum()), n)
pv.loc["no_date"] = pd.Series(no_date)
pv.loc["total"] = pv.drop(index="no_date").sum() + pv.loc["no_date"]
pv = pv.reset_index().rename(columns={"index": "year"})
pv["year"] = pv["year"].astype(str)
out = os.path.join(OUT, "S_reviews_by_year_pivot.csv")
pv.to_csv(out, index=False, encoding="utf-8")
print(pv.to_string(index=False))
print(f"[DONE] {out}")
