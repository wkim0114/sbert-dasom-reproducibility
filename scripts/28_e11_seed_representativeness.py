"""
28_e11_seed_representativeness.py  —  E11 P1-f: is primary seed42 representative? (zero retraining)
==================================================================================================
(1) E0 seed42 M6-PM Purity / SI(fair) percentile within the E3 20-seed M6PM distribution, per city.
(2) Per-seed (E3 seeds 0-19) M6 cross-city universal-theme count (tau=0.15, greedy protocol of 12),
    built from models/E3 artifacts + 05 c-TF-IDF — gives the distribution in which the manuscript's
    seed42 "7/10" sits.
Output: outputs/E11_seed_representativeness.csv
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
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

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m05 = _load("m05", os.path.join(SRC, "05_evaluation_v2.py"))
m12 = _load("m12", os.path.join(BASE, "scripts", "12_cross_city_themes.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(BASE, "outputs")
E3R = os.path.join(BASE, "runs", "E3")
E3M = os.path.join(BASE, "models", "E3")
CITIES = ["nyc", "chicago", "la"]
SEEDS = list(range(20))
TAU = m12.TAU
jac = m12.jaccard

rows = []

# ── (1) seed42 percentile within E3 distribution ────────────────────────────
e0 = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
e3 = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))
for city in CITIES:
    ref = e3[(e3.model == "M6PM") & (e3.city == city)]
    s42 = e0[(e0.city == city) & (e0.model == "M6PM_polarity_merged")].iloc[0]
    for metric, col42, col3 in (("purity", "Purity", "purity"), ("SI_fair", "SI", "SI_fair")):
        v = float(s42[col42]); dist = ref[col3].astype(float).values
        pct = 100 * float((dist <= v).mean())
        rows.append({"section": "seed42_percentile", "city": city, "metric": metric,
                     "seed42_value": v, "e3_mean": round(dist.mean(), 4),
                     "e3_sd": round(dist.std(ddof=1), 4), "e3_min": round(dist.min(), 4),
                     "e3_max": round(dist.max(), 4), "percentile_of_seed42": round(pct, 1)})
        print(f"  [pct] {city} {metric}: seed42={v:.4f} vs E3 {dist.mean():.4f}±{dist.std(ddof=1):.4f} "
              f"-> percentile {pct:.0f}", flush=True)

# ── (2) per-seed M6 cross-city universal counts ─────────────────────────────
def kwsets(kw, top=10):
    return {int(c): set(g[g["rank"] <= top].keyword) for c, g in kw.groupby("cluster")}

univ_counts = []
for seed in SEEDS:
    sets = {}
    for city in CITIES:
        lab = np.load(os.path.join(E3M, city, f"seed{seed}", "stage1_labels.npy"))
        W = np.load(os.path.join(E3M, city, f"seed{seed}", "som_weights.npy"))
        pol_int = np.load(os.path.join(E3M, city, f"seed{seed}", "pol_int.npy"))
        meta = pd.read_csv(os.path.join(E3R, city, f"seed{seed}", "hotel_preprocessed.csv"), encoding="utf-8")
        pm, _, _ = m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
        kw = m05.extract_cluster_keywords_ctfidf(meta, pm, text_col="text_processed", top_n=15)
        sets[city] = kwsets(kw)
    pol_of = lambda cl: "positive" if cl <= 5 else "negative"
    n_univ = 0
    for cl in sorted(sets["nyc"]):
        pc = [k for k in sets["chicago"] if pol_of(k) == pol_of(cl)]
        pl = [k for k in sets["la"] if pol_of(k) == pol_of(cl)]
        bc = max(pc, key=lambda k: jac(sets["nyc"][cl], sets["chicago"][k]))
        bl = max(pl, key=lambda k: jac(sets["nyc"][cl], sets["la"][k]))
        if jac(sets["nyc"][cl], sets["chicago"][bc]) >= TAU and jac(sets["nyc"][cl], sets["la"][bl]) >= TAU:
            n_univ += 1
    univ_counts.append(n_univ)
    rows.append({"section": "per_seed_universal", "seed": seed, "n_universal": n_univ})
    print(f"  [univ] seed{seed}: {n_univ}/10", flush=True)

uc = np.array(univ_counts)
rows.append({"section": "universal_summary", "e3_mean": round(uc.mean(), 2),
             "e3_sd": round(uc.std(ddof=1), 2), "e3_min": int(uc.min()), "e3_max": int(uc.max()),
             "seed42_value": 7, "percentile_of_seed42": round(100 * float((uc <= 7).mean()), 1)})
print(f"  [univ] E3 distribution: {uc.mean():.2f}±{uc.std(ddof=1):.2f} (min {uc.min()}, max {uc.max()}); "
      f"seed42's 7/10 percentile={100 * float((uc <= 7).mean()):.0f}")

df = pd.DataFrame(rows)
p = os.path.join(OUT, "E11_seed_representativeness.csv")
df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
print(f"[out] E11_seed_representativeness.csv ({len(df)} rows)")
print("[DONE] P1-f")
