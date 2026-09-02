"""
26_e11_m10_baseline.py  —  E11 P0-a: M10 baseline = L2-normalized SBERT + conventional SOM
=========================================================================================
Reviewer question: "does the AE / joint loss / differentiable SOM add anything beyond
fixed normalization?" -> train a CLASSICAL SOM (MiniSom, E0-M2 protocol: sigma=1.0,
lr=0.5, train_random 10,000 iters) on L2-normalized all-MiniLM-L6-v2 embeddings,
same 20 seeds x 3 cities as E3/E9/E10, TWO init conditions:
    M10_km   : K-means(100) initialization (same KMeans params as the DASOM init)
    M10_rand : MiniSom random_weights_init
Downstream: UNCHANGED imports (05 merges, 06 metrics, 08b mixed, 16 topology helper).
Fair space = raw SBERT embeddings (same convention as E4/E9/E10 rows).

Outputs: outputs/E11_M10_seeded.csv        (city,seed,condition x {stage1,PM,NM} rows
                                            + topology + runtime)
         outputs/E11_M10_paired_stats.csv  (vs ArmA-PM / m6-PM / M7: Wilcoxon,t,dz,CI95,
                                            per-city Bonferroni note, TOST ±0.01, MixedLM)
         outputs/E11_M10_themes.csv        (seed0 c-TF-IDF cross-city matching, tau=0.15)
Pre-registered branches (spec P0-a): Q1 M10≈ArmA(TOST) / Q2 M10<ArmA / Q3 M10>ArmA — report as-is.
Usage: python 26_e11_m10_baseline.py [--smoke]
"""
import os, sys, io, time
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
SCR = os.path.join(BASE, "scripts")
m05 = _load("m05", os.path.join(SRC, "05_evaluation_v2.py"))
m06 = _load("m06", os.path.join(SRC, "06_sbert_baselines.py"))
m08b = _load("m08b", os.path.join(SCR, "08b_merge_comparison.py"))
m16 = _load("m16", os.path.join(SCR, "16_strengthening_analyses.py"))
m12 = _load("m12", os.path.join(SCR, "12_cross_city_themes.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.manifold import trustworthiness
from scipy.stats import wilcoxon, ttest_rel, t as tdist

OUT = os.path.join(BASE, "outputs")
E3R = os.path.join(BASE, "runs", "E3")
CITIES = ["nyc", "chicago", "la"]
SEEDS = list(range(20))
PRIMARY = 0
CONDS = ["M10_km", "M10_rand"]
jac = m12.jaccard
TAU = m12.TAU

if "--smoke" in sys.argv:
    SEEDS = [0]
    OUT = os.path.join(BASE, "runs", "E11smoke"); os.makedirs(OUT, exist_ok=True)
    print(f"[SMOKE] seeds={SEEDS}, OUT={OUT}")

print("[V2] downstream functions reused verbatim: m05.polarity_aware_merge/hierarchical_merge_som, "
      "m06.compute_metrics, m08b.mixed_stats, m16.bmu_topology, m12 TAU/jaccard")


def fit_m10(Xn, seed, cond):
    """E0-M2 MiniSom protocol on L2-normalized embeddings; returns labels, prototypes, fit seconds."""
    t0 = time.time()
    som = MiniSom(10, 10, Xn.shape[1], sigma=1.0, learning_rate=0.5, random_seed=seed)
    if cond == "M10_km":
        km = KMeans(n_clusters=100, random_state=seed, n_init=10, max_iter=300).fit(Xn)
        som._weights = km.cluster_centers_.reshape(10, 10, Xn.shape[1]).astype(np.float64)
    else:
        som.random_weights_init(Xn)
    som.train_random(Xn, 10000)
    lab = np.array([som.winner(x)[0] * 10 + som.winner(x)[1] for x in Xn])
    W = som.get_weights().reshape(100, Xn.shape[1])
    return lab, W, round(time.time() - t0, 1)


def metr(X, lab, pol_str):
    m = m06.compute_metrics(X, lab, pol_str)
    return {"purity": m["purity"], "SI": m["silhouette"], "DBI": m["davies_bouldin"],
            "CHI": m["calinski_harabasz"], "n_clusters": m["n_clusters"]}


def topology(Xn, W, seed):
    te, coords = m16.bmu_topology(Xn, W)
    rng = np.random.RandomState(42)
    idx = rng.choice(len(Xn), size=min(4000, len(Xn)), replace=False)
    T = float(trustworthiness(Xn[idx], coords[idx], n_neighbors=10))
    C = float(trustworthiness(coords[idx], Xn[idx], n_neighbors=10))
    return {"topographic_error": round(te, 4), "trustworthiness": round(T, 4), "continuity": round(C, 4)}


def kwsets(kw, top=10):
    return {int(c): set(g[g["rank"] <= top].keyword) for c, g in kw.groupby("cluster")}


def main():
    rows = []
    kw_by_city = {c: {} for c in CITIES}
    for city in CITIES:
        for seed in SEEDS:
            emb = np.load(os.path.join(E3R, city, f"seed{seed}", "sbert_embeddings_processed.npy")).astype(np.float32)
            meta = pd.read_csv(os.path.join(E3R, city, f"seed{seed}", "hotel_preprocessed.csv"), encoding="utf-8")
            pol_str = meta["polarity"].values
            pol_int = (meta["polarity"] == "positive").astype(int).values
            n = np.linalg.norm(emb, axis=1, keepdims=True); n[n == 0] = 1e-8
            Xn = (emb / n).astype(np.float64)          # MiniSom works in float64
            for cond in CONDS:
                lab, W, fit_s = fit_m10(Xn, seed, cond)
                vc = pd.Series(lab).value_counts()
                active = int(vc.shape[0]); mx = round(100 * vc.iloc[0] / len(lab), 2)
                s1 = metr(emb, lab, pol_str)
                topo = topology(Xn, W, seed)
                rows.append({"city": city, "seed": seed, "condition": cond, "stage": "stage1",
                             **s1, "active_nodes": active, "max_node_pct": mx,
                             "collapsed": bool(active < 10 or mx > 50.0),
                             **m08b.mixed_stats(lab, pol_int), **topo, "fit_sec": fit_s})
                pm, _, _ = m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
                nm = m05.hierarchical_merge_som(W, lab, merge_targets=[10])[0][10]
                for stage, ml in (("PM", pm), ("NM", nm)):
                    rows.append({"city": city, "seed": seed, "condition": cond, "stage": stage,
                                 **metr(emb, ml, pol_str), **m08b.mixed_stats(ml, pol_int)})
                if seed == PRIMARY and cond == "M10_km":
                    kw_by_city[city] = m05.extract_cluster_keywords_ctfidf(
                        meta, pm, text_col="text_processed", top_n=15)
                print(f"  [{city} s{seed:2d} {cond}] active={active} max={mx}% "
                      f"s1_purity={s1['purity']:.4f} PM_purity={rows[-2]['purity']:.4f} ({fit_s}s)", flush=True)

    sd = pd.DataFrame(rows)
    p = os.path.join(OUT, "E11_M10_seeded.csv")
    sd.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
    print(f"[out] E11_M10_seeded.csv ({len(sd)} rows)")

    # ── themes (seed0, M10_km, PM): cross-city greedy tau matching ──
    trows = []
    sets = {c: kwsets(kw_by_city[c]) for c in CITIES}
    if all(sets.values()):
        pol_of = lambda cl: "positive" if cl <= 5 else "negative"
        for cl in sorted(sets["nyc"]):
            pc = [k for k in sets["chicago"] if pol_of(k) == pol_of(cl)]
            pl = [k for k in sets["la"] if pol_of(k) == pol_of(cl)]
            bc = max(pc, key=lambda k: jac(sets["nyc"][cl], sets["chicago"][k]))
            bl = max(pl, key=lambda k: jac(sets["nyc"][cl], sets["la"][k]))
            jc_, jl_ = jac(sets["nyc"][cl], sets["chicago"][bc]), jac(sets["nyc"][cl], sets["la"][bl])
            trows.append({"nyc_cl": cl, "chicago_match": bc, "la_match": bl,
                          "j_chicago": round(jc_, 3), "j_la": round(jl_, 3),
                          "universal": bool(jc_ >= TAU and jl_ >= TAU)})
        td = pd.DataFrame(trows)
        td.to_csv(os.path.join(OUT, "E11_M10_themes.csv"), index=False, encoding="utf-8")
        print(f"[out] E11_M10_themes.csv — universal {int(td.universal.sum())}/10")

    # ── paired stats vs ArmA-PM / m6-PM (E10) and M7 (E3) ──
    e10 = pd.read_csv(os.path.join(BASE, "outputs", "E10_armA_seeded.csv"))
    e3 = pd.read_csv(os.path.join(BASE, "outputs", "E3_seed_metrics.csv"))
    m10pm = sd[(sd.stage == "PM")].pivot_table(index=["city", "seed"], columns="condition", values="purity")
    ref = {"armA_PM": e10[e10.model_method == "armA_PM"].set_index(["city", "seed"]).purity,
           "m6_PM": e10[e10.model_method == "m6_PM"].set_index(["city", "seed"]).purity,
           "M7": e3[e3.model == "M7"].set_index(["city", "seed"]).purity}

    def pstats(d, label):
        d = np.asarray(d.dropna(), float); nn = len(d)
        mean, sdv = d.mean(), d.std(ddof=1)
        ci = tdist.ppf(0.975, nn - 1) * sdv / np.sqrt(nn)
        ci90 = tdist.ppf(0.95, nn - 1) * sdv / np.sqrt(nn)
        return {"comparison": label, "n": nn, "mean_diff": round(mean, 4),
                "ci95_lo": round(mean - ci, 4), "ci95_hi": round(mean + ci, 4),
                "dz": round(mean / sdv, 2) if sdv > 0 else np.inf,
                "wilcoxon_p": wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                "paired_t_p": ttest_rel(d, np.zeros_like(d)).pvalue,
                "tost_equiv_pm01": bool(mean - ci90 > -0.01 and mean + ci90 < 0.01)}

    stats = []
    for cond in CONDS:
        for rname, rser in ref.items():
            joined = m10pm[cond].to_frame("m10").join(rser.to_frame("ref")).dropna()
            d = joined.m10 - joined.ref
            stats.append(pstats(d, f"{cond}_PM - {rname} (pooled)"))
            for c in CITIES:
                stats.append(pstats(d.xs(c, level="city"), f"{cond}_PM - {rname} ({c})"))
            # MixedLM city random intercept (E3 protocol)
            try:
                import statsmodels.formula.api as smf
                dd = d.reset_index().rename(columns={0: "diff"})
                dd.columns = ["city", "seed", "diff"]
                mm = smf.mixedlm("diff ~ 1", dd, groups=dd["city"]).fit(reml=True)
                stats.append({"comparison": f"{cond}_PM - {rname} (MixedLM city RI)",
                              "n": len(dd), "mean_diff": round(float(mm.params["Intercept"]), 4),
                              "wilcoxon_p": float(mm.pvalues["Intercept"])})
            except Exception as e:
                stats.append({"comparison": f"{cond}_PM - {rname} (MixedLM FAILED)", "n": 0,
                              "mean_diff": np.nan, "wilcoxon_p": np.nan})
    st = pd.DataFrame(stats)
    st.to_csv(os.path.join(OUT, "E11_M10_paired_stats.csv"), index=False, encoding="utf-8")
    print("[out] E11_M10_paired_stats.csv")
    for _, r in st[st.comparison.str.contains("pooled")].iterrows():
        print(f"  {r.comparison}: {r.mean_diff:+.4f} CI95[{r.ci95_lo:+.4f},{r.ci95_hi:+.4f}] "
              f"dz={r.dz} p={r.wilcoxon_p:.2e} TOST±.01={r.tost_equiv_pm01}")

    print("\n=== M10 SUMMARY ===")
    for cond in CONDS:
        g = sd[(sd.condition == cond) & (sd.stage == "stage1")]
        gp = sd[(sd.condition == cond) & (sd.stage == "PM")]
        print(f"  {cond}: collapse {int(g.collapsed.astype(bool).sum())}/{len(g)}  "
              f"s1 purity {g.purity.mean():.4f}±{g.purity.std(ddof=1):.4f}  "
              f"PM purity {gp.purity.mean():.4f}±{gp.purity.std(ddof=1):.4f}  "
              f"TE {g.topographic_error.mean():.3f}  trust {g.trustworthiness.mean():.3f}  "
              f"fit {g.fit_sec.mean():.0f}s/run (vs M6/ArmA ≈2700s GPU)")
    print("[DONE] E11 P0-a")


if __name__ == "__main__":
    main()
