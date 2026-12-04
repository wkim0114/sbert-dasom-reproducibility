"""
30_e11_human_eval_extras.py  —  E11 P1-j: E8 supplementary statistics + protocol metadata
========================================================================================
- ICC(2,1) [single-rater, absolute agreement] per scale (pingouin 0.6.1 labels it "ICC(A,1)")
- Fleiss kappa bootstrap 95% CI (1,000 item-level resamples, seed 42) via 13's kappa function
- Anonymized rating matrix export (wide): outputs/E8_ratings_anonymized.csv
- Protocol metadata document: outputs/E11_human_eval_protocol.md (facts from scripts/logs only)
"""
import os, sys, io, datetime
import importlib.util
import numpy as np
import pandas as pd

_ORIG = sys.stdout; _KEEP = []
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:
        _KEEP.append(sys.stdout); sys.stdout = _ORIG
    return m

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m13 = _load("m13", os.path.join(BASE, "scripts", "13_human_eval_prep.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pingouin as pg

OUT = os.path.join(BASE, "outputs")
DIMS = ["coherence_1to5", "actionability_1to5", "distinctiveness_1to5"]

df = pd.read_csv(os.path.join(OUT, "E8_ratings_filled.csv"), encoding="utf-8")
df["target"] = df.city + "_" + df.cluster.astype(str)

# ── ICC(2,1) per scale ──────────────────────────────────────────────────────
res = []
for dim in DIMS:
    icc = pg.intraclass_corr(data=df, targets="target", raters="rater", ratings=dim)
    row1 = icc[icc["Type"] == "ICC(A,1)"].iloc[0]     # ICC(2,1) in pingouin 0.6.1 labeling
    rowk = icc[icc["Type"] == "ICC(A,k)"].iloc[0]
    ci_col = next((c for c in icc.columns if c.lower().startswith("ci95")), None)
    res.append({"metric": f"ICC21_{dim.split('_')[0]}", "value": round(float(row1.ICC), 4),
                "ci95": str(row1[ci_col]) if ci_col else "", "pval": float(row1.pval),
                "icc2k_ref": round(float(rowk.ICC), 4)})
    print(f"  ICC(2,1) {dim}: {row1.ICC:.4f} {row1[ci_col] if ci_col else ''}  (ICC(2,k)={rowk.ICC:.4f})")

# ── Fleiss kappa bootstrap CI ───────────────────────────────────────────────
items = sorted(df["target"].unique())
rng = np.random.RandomState(42)
boot = []
by_item = {t: g for t, g in df.groupby("target")}
for b in range(1000):
    pick = rng.choice(items, size=len(items), replace=True)
    bdf = pd.concat([by_item[t].assign(target=f"{t}_{i}", city=f"{t}_{i}", cluster=0)
                     for i, t in enumerate(pick)], ignore_index=True)
    try:
        boot.append(m13.fleiss_kappa_from_labels(bdf.rename(columns={})))
    except Exception:
        pass
boot = np.array(boot)
k_obs = m13.fleiss_kappa_from_labels(df)
lo, hi = np.percentile(boot, [2.5, 97.5])
res.append({"metric": "fleiss_kappa_bootstrap", "value": round(float(k_obs), 4),
            "ci95": f"[{lo:.3f}, {hi:.3f}]", "pval": np.nan, "icc2k_ref": np.nan,
            "n_boot": len(boot)})
print(f"  Fleiss kappa = {k_obs:.4f}, bootstrap 95% CI [{lo:.3f}, {hi:.3f}] (n_boot={len(boot)})")

rd = pd.DataFrame(res)
rd.to_csv(os.path.join(OUT, "E11_human_eval_stats.csv"), index=False, encoding="utf-8")
print("[out] E11_human_eval_stats.csv")

# ── anonymized wide matrix ──────────────────────────────────────────────────
wide = df.pivot_table(index=["city", "cluster", "polarity"], columns="rater",
                      values=DIMS, aggfunc="first")
wide.columns = [f"{r}_{d.split('_')[0]}" for d, r in wide.columns]
lab = df.pivot_table(index=["city", "cluster", "polarity"], columns="rater",
                     values="theme_label", aggfunc="first")
lab.columns = [f"{r}_label" for r in lab.columns]
mat = lab.join(wide).reset_index()
mat.to_csv(os.path.join(OUT, "E8_ratings_anonymized.csv"), index=False, encoding="utf-8")
print(f"[out] E8_ratings_anonymized.csv ({len(mat)} rows x {len(mat.columns)} cols; anonymous ids only)")

# ── protocol metadata ───────────────────────────────────────────────────────
ret = os.path.join(OUT, "E8_returned")
mt = {f: datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(ret, f))).strftime("%Y-%m-%d")
      for f in sorted(os.listdir(ret))} if os.path.exists(ret) else {}
md = f"""# E11 P1-j — E8 human-evaluation protocol metadata (records-based; generated {datetime.date.today()})

## Panel & collection
- Raters: 4-person panel = 1 external hotel-management professor (domain expert) + 3 raters who are
  not authors (anonymous ids hotel_prof, ext1-3). 6 workbooks were completed in total; panel selection
  was content-blind and independence-first, fixed before agreement was computed (scripts/19).
- Mode: **separate, individually scheduled and supervised sessions, with no communication among raters** —
  each rater completed a separate protected Excel workbook (instructions + rating sheet +
  representative-review cards); raters were instructed not to confer (independence stated in the
  workbook instructions sheet).
  [Corrected in release v1.1.0. The v1.0.0 text read 'remote, file-based, individual ... There were NO
  joint/face-to-face sessions'; that wording had been inferred from file records when this note was
  generated and was wrong. The mode stated here was confirmed by the corresponding author on 2026-11-13.]
- Rating window (last-saved timestamps of the completed workbooks): 2026-08-01 .. 2026-08-24.

## Materials & presentation
- Items: 30 clusters (3 cities x K=10, primary seed-42 M6-PM), each presented as top-15 c-TF-IDF
  keywords + 8 representative reviews = nearest to the cluster centroid by cosine on SBERT embeddings
  (selection rule: scripts/13_human_eval_prep.py build_cards()).
- Presentation order: **fixed, not randomized** — NYC -> Chicago -> LA, clusters 1..10 within city
  (identical for all raters). Disclose as a limitation; no order counterbalancing was applied.
- Scales: coherence / actionability / distinctiveness, 1-5, anchored definitions at 1/3/5 in the
  instructions sheet; theme label = 20-candidate dropdown + free-text option (warning-style validation).
- Candidate-label generation rule: 20 labels derived from the clusters' c-TF-IDF keywords plus the
  E7 cross-city theme skeleton (scripts/17_build_E8_excel.py THEME_LABELS); provided to make
  exact-match Fleiss kappa meaningful while preserving free text.
- One worked example (NYC c5) with values 5/3/5 appeared in the instructions; sensitivity without
  that item: kappa 0.767 (E8_agreement_sensitivity.csv).
- Label normalization at collection: typographic only (whitespace collapse, slash spacing); NA-like
  labels rejected (scripts/18).

## Statistics (E11_human_eval_stats.csv)
- ICC(2,1) single-rater + existing ICC(2,k); Fleiss kappa {k_obs:.3f} with bootstrap 95% CI
  [{lo:.3f}, {hi:.3f}] (1,000 item resamples, seed 42).
- Anonymized full rating matrix: E8_ratings_anonymized.csv (30 items x 4 raters x [label + 3 scales]).
"""
with open(os.path.join(OUT, "E11_human_eval_protocol.md"), "w", encoding="utf-8") as f:
    f.write(md)
print("[out] E11_human_eval_protocol.md")
print("[DONE] P1-j")
