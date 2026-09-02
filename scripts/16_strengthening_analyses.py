import os
"""
16_strengthening_analyses.py  —  optional strengthening (no training; reuse E0/E3 artifacts)
============================================================================================
A1. TOST equivalence test (R3-M5 strengthening): formally show the Chicago M6-PM vs M7 purity
    difference is EQUIVALENT (not merely non-significant) within a small margin. Reports the
    90% CI of the paired difference + TOST p-values at several SESOI margins, per city + pooled.

A2. SOM topology-preservation metrics (R3-P2/M5 strengthening): quantify the structural property
    that flat clustering (M7 K-means / HDBSCAN) lacks. For the trained SOM:
      - Topographic Error (TE): fraction of samples whose 1st & 2nd BMU are NOT grid-neighbors
        (8-neighbourhood). Lower = better topology preservation.
      - Trustworthiness (T) & Continuity (C): neighborhood fidelity of the 2D SOM grid embedding
        vs the SBERT z_som space (subsample 4000, n_neighbors=10).
    Computed per (city, seed) over the 20 E3 seeds -> mean±std; K-means/HDBSCAN = N/A (no map).

Outputs: outputs/E_TOST_equivalence.csv, outputs/E_topology_preservation.csv
"""
import importlib, os, sys, io, itertools
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs")
E3RUNS = os.path.join(BASE, "runs", "E3")
E3MODELS = os.path.join(BASE, "models", "E3")
CITIES = ["nyc", "chicago", "la"]
GRID = 10
SEEDS = list(range(20))

sys.path.insert(0, SRC)
_e05 = importlib.import_module("05_evaluation_v2")   # compute_z_som


# ── A1: TOST equivalence ─────────────────────────────────────────────────────
def tost_analysis():
    import pingouin as pg
    from scipy import stats
    df = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))
    piv = df.pivot_table(index=["city", "seed"], columns="model", values="purity").dropna()
    piv["diff"] = piv["M6PM"] - piv["M7"]
    margins = [0.010, 0.015, 0.020, 0.025]
    rows = []
    scopes = [("pooled", piv["diff"].values)] + [(c, piv.loc[c, "diff"].values) for c in CITIES]
    for scope, d in scopes:
        n = len(d); m = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / np.sqrt(n)
        tcrit = stats.t.ppf(0.95, n - 1)                  # 90% CI <-> TOST at alpha .05
        ci90 = (m - tcrit * se, m + tcrit * se)
        row = {"scope": scope, "n": n, "mean_diff": round(m, 5), "sd": round(sd, 5),
               "ci90_lo": round(ci90[0], 5), "ci90_hi": round(ci90[1], 5),
               "min_equiv_margin": round(max(abs(ci90[0]), abs(ci90[1])), 5)}
        for mar in margins:
            try:
                p = float(pg.tost(piv.loc[scope, "M6PM"] if scope in CITIES else piv["M6PM"],
                                  piv.loc[scope, "M7"] if scope in CITIES else piv["M7"],
                                  bound=mar, paired=True)["pval"].iloc[0])
            except Exception:
                # manual TOST: max of the two one-sided p-values
                t1 = (m - (-mar)) / se; p1 = stats.t.sf(t1, n - 1)
                t2 = (m - (mar)) / se; p2 = stats.t.cdf(t2, n - 1)
                p = max(p1, p2)
            row[f"TOST_p_±{mar}"] = round(p, 5)
            row[f"equiv_±{mar}"] = bool(p < 0.05)
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "E_TOST_equivalence.csv"), index=False, encoding="utf-8")
    print("=== A1. TOST equivalence (M6-PM − M7 purity) ===")
    show = ["scope", "n", "mean_diff", "ci90_lo", "ci90_hi", "min_equiv_margin",
            "equiv_±0.01", "equiv_±0.02"]
    print(res[show].to_string(index=False))
    ch = res[res.scope == "chicago"].iloc[0]
    print(f"\n  Chicago: diff={ch.mean_diff:+.4f}, 90% CI [{ch.ci90_lo:+.4f}, {ch.ci90_hi:+.4f}] "
          f"-> equivalent within ±{ch.min_equiv_margin:.4f} purity (TOST). "
          f"Not merely n.s. — demonstrably NOT worse beyond a {ch.min_equiv_margin*100:.1f}pp margin.")
    return res


# ── A2: topology preservation ────────────────────────────────────────────────
def bmu_topology(z_som, som_w):
    """1st & 2nd BMU per sample; topographic error (8-neighbourhood); BMU grid coords."""
    from scipy.spatial.distance import cdist
    d = cdist(z_som, som_w)                       # (N, 100)
    order = np.argsort(d, axis=1)[:, :2]
    b1, b2 = order[:, 0], order[:, 1]
    r1, c1 = b1 // GRID, b1 % GRID
    r2, c2 = b2 // GRID, b2 % GRID
    cheb = np.maximum(np.abs(r1 - r2), np.abs(c1 - c2))   # 8-neighbourhood adjacency
    te = float((cheb > 1).mean())
    coords2d = np.stack([r1, c1], axis=1).astype(np.float32)
    return te, coords2d


def topology_analysis():
    from sklearn.manifold import trustworthiness
    rng = np.random.RandomState(42)
    rows = []
    for city in CITIES:
        for s in SEEDS:
            md = os.path.join(E3MODELS, city, f"seed{s}")
            wd = os.path.join(E3RUNS, city, f"seed{s}")
            if not os.path.exists(os.path.join(md, "som_weights.npy")):
                continue
            som_w = np.load(os.path.join(md, "som_weights.npy")).astype(np.float32)
            emb = np.load(os.path.join(wd, "sbert_embeddings_processed.npy")).astype(np.float32)
            attn = np.load(os.path.join(wd, "dasom_sbert_attention_weights.npy")).astype(np.float32)
            z = _e05.compute_z_som(emb, attn).astype(np.float32)
            te, coords = bmu_topology(z, som_w)
            # trustworthiness / continuity on a fixed subsample
            n = len(z); idx = rng.choice(n, min(4000, n), replace=False)
            T = float(trustworthiness(z[idx], coords[idx], n_neighbors=10))
            C = float(trustworthiness(coords[idx], z[idx], n_neighbors=10))
            rows.append({"city": city, "seed": s, "topographic_error": round(te, 4),
                         "trustworthiness": round(T, 4), "continuity": round(C, 4)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "E_topology_preservation.csv"), index=False, encoding="utf-8")
    print("\n=== A2. SOM topology preservation (mean±std over 20 seeds; K-means/HDBSCAN = N/A, no map) ===")
    for city in CITIES:
        g = res[res.city == city]
        print(f"  {city:8s} TE={g.topographic_error.mean():.4f}±{g.topographic_error.std(ddof=1):.4f}  "
              f"Trust={g.trustworthiness.mean():.4f}±{g.trustworthiness.std(ddof=1):.4f}  "
              f"Cont={g.continuity.mean():.4f}±{g.continuity.std(ddof=1):.4f}  (n={len(g)})")
    print(f"  POOLED TE={res.topographic_error.mean():.4f}  Trust={res.trustworthiness.mean():.4f}  "
          f"Cont={res.continuity.mean():.4f}")
    print("  Interpretation: low TE + high trustworthiness/continuity => the SOM 2D map faithfully")
    print("  preserves SBERT-space neighborhoods — a structural/visual property absent from M7/M8/M9.")
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    tost_analysis()
    topology_analysis()
    print("\n[DONE] -> outputs/E_TOST_equivalence.csv, E_topology_preservation.csv")


if __name__ == "__main__":
    main()
