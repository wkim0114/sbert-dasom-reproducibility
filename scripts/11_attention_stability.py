import os
"""
11_attention_stability.py  —  E6 (reviewer R3-M7 / spec B7)
===========================================================
Is the "active dimension" set a STABLE STRUCTURAL subspace (across seeds, cities,
cluster assignments) — claimed ONLY as dimension selection for SOM stabilization,
never as semantic interpretation?

Reuses E3 artifacts (zero retraining):
  models/E3/{city}/seed{s}/alpha_mean.npy          (384,)  mean attention per run
  runs/E3/{city}/seed{s}/dasom_sbert_attention_weights.npy  (N,384)  full per-sample alpha
  models/E3/{city}/seed{s}/stage1_labels.npy, pol_int.npy

Per spec §4: active dims defined at BOTH thresholds, alpha_i > 1.0x uniform and > 1.5x
uniform (uniform = 1/384) — resolves the manuscript's "above-uniform 32" vs Fig6e
">1.5x uniform mean 32" inconsistency with one consistent table.

Analyses:
  1. WITHIN-CITY across 20 seeds: pairwise Jaccard of active sets; pairwise Pearson &
     Spearman of alpha-mean vectors; active-count distribution (mean±std).
  2. ACROSS CITIES: city-mean alpha profiles -> pairwise correlations + active-set Jaccard.
  3. ACROSS ASSIGNMENTS: per run, mean alpha per merged cluster (PM 5+5) -> mean pairwise
     Pearson among the 10 cluster profiles (high => attention is global/structural,
     not cluster-specific semantic — supports the B7 reframe).
  4. ENTROPY (honest): mean per-sample entropy of alpha vs uniform bound ln(384)=5.9512.

Outputs: outputs/E6_attention_stability.csv (+ summary print)
"""
import argparse, importlib, os, sys, io, itertools
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E3RUNS = os.path.join(BASE, "runs", "E3")
E3MODELS = os.path.join(BASE, "models", "E3")
OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]
D = 384
UNIFORM = 1.0 / D
LN_D = float(np.log(D))

sys.path.insert(0, SRC)
_e05 = importlib.import_module("05_evaluation_v2")   # polarity_aware_merge


def active_set(alpha, mult):
    return set(np.where(alpha > mult * UNIFORM)[0].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []

    alphas = {}          # (city, seed) -> alpha_mean (384,)
    for city in CITIES:
        for s in args.seeds:
            p = os.path.join(E3MODELS, city, f"seed{s}", "alpha_mean.npy")
            if os.path.exists(p):
                alphas[(city, s)] = np.load(p)

    # ── 1. within-city stability across seeds ─────────────────────────────
    print("=== 1. WITHIN-CITY stability across seeds ===")
    for city in CITIES:
        vs = [alphas[(city, s)] for s in args.seeds if (city, s) in alphas]
        if len(vs) < 2:
            continue
        for mult, tag in [(1.0, "1.0x"), (1.5, "1.5x")]:
            sets = [active_set(v, mult) for v in vs]
            counts = [len(x) for x in sets]
            n_empty = sum(1 for x in sets if not x)
            jacc = [jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
            pear = [pearsonr(a, b)[0] for a, b in itertools.combinations(vs, 2)]
            spear = [spearmanr(a, b)[0] for a, b in itertools.combinations(vs, 2)]
            rows.append({"analysis": "within_city", "city": city, "threshold": tag,
                         "n_runs": len(vs), "n_empty_active_sets": n_empty,
                         "active_dims_mean": round(float(np.mean(counts)), 1),
                         "active_dims_std": round(float(np.std(counts, ddof=1)), 1),
                         "active_dims_min": int(np.min(counts)), "active_dims_max": int(np.max(counts)),
                         "jaccard_mean": round(float(np.nanmean(jacc)), 4),
                         "jaccard_std": round(float(np.nanstd(jacc, ddof=1)), 4),
                         "pearson_mean": round(float(np.mean(pear)), 4),
                         "spearman_mean": round(float(np.mean(spear)), 4)})
            print(f"  {city:8s} {tag}: active={np.mean(counts):.1f}±{np.std(counts, ddof=1):.1f} "
                  f"[{np.min(counts)}-{np.max(counts)}] empty={n_empty}  "
                  f"Jaccard={np.nanmean(jacc):.3f}±{np.nanstd(jacc, ddof=1):.3f}  "
                  f"Pearson={np.mean(pear):.3f}  Spearman={np.mean(spear):.3f}")

    # ── 2. across-city stability ──────────────────────────────────────────
    print("\n=== 2. ACROSS-CITY stability (city-mean alpha profiles) ===")
    city_means = {c: np.mean([alphas[(c, s)] for s in args.seeds if (c, s) in alphas], axis=0)
                  for c in CITIES}
    for (c1, c2) in itertools.combinations(CITIES, 2):
        r_p = pearsonr(city_means[c1], city_means[c2])[0]
        r_s = spearmanr(city_means[c1], city_means[c2])[0]
        row = {"analysis": "across_city", "city": f"{c1}-{c2}", "n_runs": 2,
               "pearson_mean": round(float(r_p), 4), "spearman_mean": round(float(r_s), 4)}
        for mult, tag in [(1.0, "1.0x"), (1.5, "1.5x")]:
            j = jaccard(active_set(city_means[c1], mult), active_set(city_means[c2], mult))
            row[f"jaccard_{tag}"] = round(float(j), 4)
        rows.append(row)
        print(f"  {c1}-{c2}: Pearson={r_p:.3f}  Spearman={r_s:.3f}  "
              f"J(1.0x)={row['jaccard_1.0x']}  J(1.5x)={row['jaccard_1.5x']}")

    # ── 3. across-assignment consistency + 4. entropy (full alpha matrices) ──
    print("\n=== 3. CLUSTER-WISE consistency  +  4. ENTROPY (vs ln384=5.9512) ===")
    for city in CITIES:
        cons, ents = [], []
        for s in args.seeds:
            wd = os.path.join(E3RUNS, city, f"seed{s}")
            md = os.path.join(E3MODELS, city, f"seed{s}")
            fa = os.path.join(wd, "dasom_sbert_attention_weights.npy")
            if not os.path.exists(fa):
                continue
            A = np.load(fa).astype(np.float32)                     # (N, 384)
            labels = np.load(os.path.join(md, "stage1_labels.npy"))
            pol = np.load(os.path.join(md, "pol_int.npy"))
            som_w = np.load(os.path.join(md, "som_weights.npy"))
            merged, _, _ = _e05.polarity_aware_merge(som_w, labels, pol, k_pos=5, k_neg=5)
            profs = [A[merged == c].mean(axis=0) for c in np.unique(merged) if (merged == c).sum() >= 10]
            if len(profs) >= 2:
                cons.append(np.mean([pearsonr(a, b)[0] for a, b in itertools.combinations(profs, 2)]))
            ents.append(float(-(A * np.log(A + 1e-12)).sum(axis=1).mean()))
        rows.append({"analysis": "cluster_consistency", "city": city, "n_runs": len(cons),
                     "pearson_mean": round(float(np.mean(cons)), 4),
                     "pearson_std": round(float(np.std(cons, ddof=1)), 4)})
        rows.append({"analysis": "entropy", "city": city, "n_runs": len(ents),
                     "entropy_mean": round(float(np.mean(ents)), 4),
                     "entropy_std": round(float(np.std(ents, ddof=1)), 4),
                     "entropy_uniform_bound": round(LN_D, 4),
                     "entropy_ratio": round(float(np.mean(ents)) / LN_D, 4)})
        print(f"  {city:8s} cluster-profile Pearson={np.mean(cons):.3f}±{np.std(cons, ddof=1):.3f}  "
              f"entropy={np.mean(ents):.3f}±{np.std(ents, ddof=1):.3f} (ratio {np.mean(ents)/LN_D:.3f} of uniform)")

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "E6_attention_stability.csv"), index=False, encoding="utf-8")
    print(f"\n[DONE] -> outputs/E6_attention_stability.csv")


if __name__ == "__main__":
    main()
