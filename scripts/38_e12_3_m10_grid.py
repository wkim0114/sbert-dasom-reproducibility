"""
38_e12_3_m10_grid.py  —  E12-3 (M10 part): grid size x cluster count sweep, seed-pair stability (R3-3)
======================================================================================================
DESIGN NOTE (reported to Claude AI): seed-pair ARI requires IDENTICAL data across seeds, so this sweep
uses the FIXED primary analysis sets (runs/E0/{city}) with 20 model-init seeds (0..19); seed 42 is run
too as the primary row. (E3's seeds 0-19 are RESAMPLES — different reviews — unusable for ARI.)
M10 = classical MiniSom, KM-init (Table 6 setting), on L2-normalized SBERT; grids 6,8,10,12,15;
merges K in {3+3,4+4,5+5,6+6,8+8} from the SAME trained map (no retraining per K).
Metrics: per (grid,seed): active_nodes, rho=active/G^2, kappa=max_node_share, TE (8-neighbour, as 16),
QE (mean ||z-w_bmu||), fit_sec. Per (grid,K,seed): merged purity/SI/DBI/CHI (fair), theme_jaccard
(Hungarian vs E0 primary M6PM top-10 keywords, same city), universal_themes (12's greedy tau=0.15
across cities, same seed/grid/K). Stability per (grid[,K]): mean ARI over all seed pairs.
Outputs (outputs/E12/): E12_3_grid_metrics.csv, E12_3_gridK_metrics.csv, E12_3_stability.csv  (model=M10)
"""
import os, sys, io, time, itertools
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
m06 = _load("m06", os.path.join(SRC, "06_sbert_baselines.py"))
m12 = _load("m12", os.path.join(BASE, "scripts", "12_cross_city_themes.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
E0R = os.path.join(BASE, "runs", "E0")
CITIES = ["nyc", "chicago", "la"]
GRIDS = [6, 8, 10, 12, 15]
KS = [3, 4, 5, 6, 8]
SEEDS = [42] + list(range(20))
TAU = m12.TAU; jac = m12.jaccard
SMOKE = "--smoke" in sys.argv
if SMOKE:
    GRIDS, SEEDS = [6, 10], [42, 0]
    OUT = os.path.join(BASE, "runs", "E12smoke"); os.makedirs(OUT, exist_ok=True)


def fit_m10(Xn, seed, G):
    t0 = time.time()
    som = MiniSom(G, G, Xn.shape[1], sigma=1.0, learning_rate=0.5, random_seed=seed)
    km = KMeans(n_clusters=G * G, random_state=seed, n_init=10, max_iter=300).fit(Xn)
    som._weights = km.cluster_centers_.reshape(G, G, Xn.shape[1]).astype(np.float64)
    som.train_random(Xn, 10000)
    lab = np.array([som.winner(x)[0] * G + som.winner(x)[1] for x in Xn])
    W = som.get_weights().reshape(G * G, Xn.shape[1])
    return lab, W, round(time.time() - t0, 1)


def topo_qe(Xn, W, G):
    d = cdist(Xn, W)
    order = np.argsort(d, axis=1)[:, :2]
    b1, b2 = order[:, 0], order[:, 1]
    cheb = np.maximum(np.abs(b1 // G - b2 // G), np.abs(b1 % G - b2 % G))
    te = float((cheb > 1).mean())                       # 8-neighbourhood, as 16_strengthening_analyses
    qe = float(d[np.arange(len(Xn)), b1].mean())
    return round(te, 4), round(qe, 4)


def kwsets(kw, top=10):
    return {int(c): set(g[g["rank"] <= top].keyword) for c, g in kw.groupby("cluster")}


def hungarian_mean_jaccard(sets_a, sets_b):
    ca, cb = sorted(sets_a), sorted(sets_b)
    J = np.array([[jac(sets_a[x], sets_b[y]) for y in cb] for x in ca])
    ri, ci = linear_sum_assignment(-J)
    return float(J[ri, ci].mean())


def n_universal(sets_by_city, k):
    """12's greedy within polarity: pos ids 1..k, neg ids k+1..2k."""
    pol_of = lambda cl: "positive" if cl <= k else "negative"
    n = 0
    for cl in sorted(sets_by_city["nyc"]):
        pc = [x for x in sets_by_city["chicago"] if pol_of(x) == pol_of(cl)]
        pl = [x for x in sets_by_city["la"] if pol_of(x) == pol_of(cl)]
        if not pc or not pl:
            continue
        bc = max(pc, key=lambda x: jac(sets_by_city["nyc"][cl], sets_by_city["chicago"][x]))
        bl = max(pl, key=lambda x: jac(sets_by_city["nyc"][cl], sets_by_city["la"][x]))
        if jac(sets_by_city["nyc"][cl], sets_by_city["chicago"][bc]) >= TAU and \
           jac(sets_by_city["nyc"][cl], sets_by_city["la"][bl]) >= TAU:
            n += 1
    return n


def main():
    ref_sets = {c: kwsets(pd.read_csv(os.path.join(E0R, c, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8"))
                for c in CITIES}
    grid_rows, gk_rows, stab_rows = [], [], []
    kw_store = {}    # (city, G, K, seed) -> kwsets
    for city in CITIES:
        emb = np.load(os.path.join(E0R, city, "sbert_embeddings_processed.npy")).astype(np.float32)
        meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
        pol_str = meta["polarity"].values
        pol_int = (meta["polarity"] == "positive").astype(int).values
        n = np.linalg.norm(emb, axis=1, keepdims=True); n[n == 0] = 1e-8
        Xn = (emb / n).astype(np.float64)
        for G in GRIDS:
            node_labels, merged_labels = {}, {k: {} for k in KS}
            for seed in SEEDS:
                lab, W, fsec = fit_m10(Xn, seed, G)
                vc = pd.Series(lab).value_counts()
                te, qe = topo_qe(Xn, W, G)
                grid_rows.append({"city": city, "model": "M10", "grid": G, "seed": seed,
                                  "active_nodes": int(vc.shape[0]), "rho": round(vc.shape[0] / (G * G), 4),
                                  "kappa": round(float(vc.iloc[0] / len(lab)), 4), "TE": te, "QE": qe,
                                  "fit_sec": fsec})
                node_labels[seed] = lab
                for k in KS:
                    pm, _, _ = m05.polarity_aware_merge(W, lab, pol_int, k_pos=k, k_neg=k)
                    m = m06.compute_metrics(emb, pm, pol_str)
                    kw = m05.extract_cluster_keywords_ctfidf(meta, pm, text_col="text_processed", top_n=10)
                    ks = kwsets(kw); kw_store[(city, G, k, seed)] = ks
                    gk_rows.append({"city": city, "model": "M10", "grid": G, "K": f"{k}+{k}", "seed": seed,
                                    "merged_purity": m["purity"], "merged_SI": m["silhouette"],
                                    "merged_DBI": m["davies_bouldin"], "merged_CHI": m["calinski_harabasz"],
                                    "n_clusters": m["n_clusters"],
                                    "theme_jaccard": round(hungarian_mean_jaccard(ks, ref_sets[city]), 4)})
                    merged_labels[k][seed] = pm
                print(f"  [{city} G={G} seed={seed}] active={vc.shape[0]} TE={te} fit={fsec}s "
                      f"K5 purity={[r for r in gk_rows if r['seed']==seed and r['grid']==G and r['city']==city and r['K']=='5+5'][0]['merged_purity']:.4f}",
                      flush=True)
            # stability over seed pairs (fixed data)
            pairs = list(itertools.combinations(SEEDS, 2))
            ari_node = np.mean([adjusted_rand_score(node_labels[a], node_labels[b]) for a, b in pairs])
            stab_rows.append({"city": city, "model": "M10", "grid": G, "K": "node", "n_pairs": len(pairs),
                              "ari_mean": round(float(ari_node), 4)})
            for k in KS:
                ari_m = np.mean([adjusted_rand_score(merged_labels[k][a], merged_labels[k][b]) for a, b in pairs])
                stab_rows.append({"city": city, "model": "M10", "grid": G, "K": f"{k}+{k}", "n_pairs": len(pairs),
                                  "ari_mean": round(float(ari_m), 4)})
            # checkpoint CSVs after each grid
            pd.DataFrame(grid_rows).to_csv(os.path.join(OUT, "E12_3_grid_metrics.csv"), index=False, encoding="utf-8")
            pd.DataFrame(gk_rows).to_csv(os.path.join(OUT, "E12_3_gridK_metrics.csv"), index=False, encoding="utf-8")
            pd.DataFrame(stab_rows).to_csv(os.path.join(OUT, "E12_3_stability.csv"), index=False, encoding="utf-8")
    # universal themes per (G, K, seed) across cities
    gk = pd.DataFrame(gk_rows)
    univ = []
    for G in GRIDS:
        for k in KS:
            for seed in SEEDS:
                sets = {c: kw_store[(c, G, k, seed)] for c in CITIES}
                univ.append({"grid": G, "K": f"{k}+{k}", "seed": seed, "universal_themes": n_universal(sets, k)})
    gk = gk.merge(pd.DataFrame(univ), on=["grid", "K", "seed"], how="left")
    gk.to_csv(os.path.join(OUT, "E12_3_gridK_metrics.csv"), index=False, encoding="utf-8")
    print("[out] E12_3_grid_metrics.csv, E12_3_gridK_metrics.csv (+universal_themes), E12_3_stability.csv")
    print(gk.groupby(["grid", "K"])[["merged_purity", "theme_jaccard", "universal_themes"]].mean().round(3).to_string())
    print("[DONE] E12-3 M10")


if __name__ == "__main__":
    main()
