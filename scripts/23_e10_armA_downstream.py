"""
23_e10_armA_downstream.py  —  E10: downstream replication on the simplified variant (Arm A)
===========================================================================================
NO retraining. Applies the UNCHANGED downstream pipeline (05_evaluation_v2 merge functions,
06 compute_metrics, 08b mixed/NPMI/antonym helpers, 12's tau/jaccard protocol) to the 60
saved E9 Arm A runs, and recomputes the SAME quantities for M6 (models/E3 artifacts) with
the IDENTICAL code path — giving paired comparisons and a V3 regression check against
E3_seed_metrics.csv.

Tiers (preflight 2026-09-01: Arm A artifacts 60/60 complete, M6 E3 artifacts 60/60 -> Tier 1+2):
  Tier 1 (primary seed = seed0): merge metrics fair+native, PM vs NM (+NPMI/conflicts),
         c-TF-IDF themes + cross-city matching (tau=0.15), M6-vs-ArmA Hungarian theme match,
         ArmA-PM vs M6-PM partition agreement (ARI/NMI/Hungarian acc).
  Tier 2 (20 seeds x 3 cities): seeded distributions + paired ArmA-PM vs M6-PM / vs M7
         (Wilcoxon, paired t, Cohen d, CI95, per-city Bonferroni, TOST ±0.01), PM vs NM seeded,
         agreement distributions.

V-checks: V1 N consistency per run (NOTE: spec's 18,171/17,853/17,867 are the E0 seed42 sample
sizes and do NOT apply to per-seed resamples; V1 here = ArmA N == E3 meta N == E3_seed_metrics
n_samples). V2 function identity logged (imported module objects, zero copies). V3 recomputed
M6-PM vs E3_seed_metrics regression. V4 review alignment asserted via full text-column equality.

Outputs (outputs/): E10_armA_downstream_primary.csv, E10_armA_seeded.csv,
  E10_partition_agreement.csv, E10_theme_matching_armA.csv, E10_pm_vs_nm_armA.csv
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import importlib.util
import numpy as np
import pandas as pd

_ORIG = sys.stdout
_KEEP = []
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
m12 = _load("m12", os.path.join(SCR, "12_cross_city_themes.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon, ttest_rel, t as tdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

OUT = os.path.join(BASE, "outputs")
E9R = os.path.join(BASE, "runs", "E9")
E3R = os.path.join(BASE, "runs", "E3")
E3M = os.path.join(BASE, "models", "E3")
CITIES = ["nyc", "chicago", "la"]
SEEDS = list(range(20))
PRIMARY = 0
PFX = "dasom_sbert_uniAlpha"
TAU = m12.TAU
jac = m12.jaccard

print(f"[V2] pipeline functions reused verbatim (module objects, zero copied code):")
print(f"     merge: {m05.__name__}.polarity_aware_merge / hierarchical_merge_som (05_evaluation_v2.py)")
print(f"     metrics: {m06.__name__}.compute_metrics (06_sbert_baselines.py)")
print(f"     mixed/NPMI/conflicts: {m08b.__name__} (08b_merge_comparison.py)")
print(f"     theme tau/jaccard: {m12.__name__} TAU={TAU} (12_cross_city_themes.py)")

e3sm = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))


def atomic(df, name):
    p = os.path.join(OUT, name)
    df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
    print(f"[out] {name} ({len(df)} rows)")


def load_pair(city, seed):
    """Load ArmA artifacts + shared per-seed data + M6 artifacts; run V1/V4 asserts."""
    ad = os.path.join(E9R, city, f"seed{seed}", "no_attention_uniform_l2")
    a_lab = np.load(os.path.join(ad, f"{PFX}_cluster_labels.npy"))
    a_res = pd.read_csv(os.path.join(ad, f"{PFX}_result.csv"), encoding="utf-8")
    a_som = m05.load_som_weights(os.path.join(ad, f"{PFX}_model.pt"))
    a_ctx = np.load(os.path.join(ad, f"{PFX}_context_vectors.npy")).astype(np.float32)
    emb = np.load(os.path.join(E3R, city, f"seed{seed}", "sbert_embeddings_processed.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(E3R, city, f"seed{seed}", "hotel_preprocessed.csv"), encoding="utf-8")
    m_lab = np.load(os.path.join(E3M, city, f"seed{seed}", "stage1_labels.npy"))
    m_som = np.load(os.path.join(E3M, city, f"seed{seed}", "som_weights.npy"))
    # V4: exact review alignment between ArmA result and the shared meta
    assert (a_res["text"].values == meta["text"].values).all(), f"V4 FAIL {city}/s{seed}: text misalignment"
    # V1: N consistency (ArmA labels == meta == E3_seed_metrics record)
    n_e3 = int(e3sm[(e3sm.city == city) & (e3sm.seed == seed) & (e3sm.model == "M6PM")].n_samples.iloc[0])
    assert len(a_lab) == len(meta) == len(m_lab) == n_e3, f"V1 FAIL {city}/s{seed}"
    pol_str = meta["polarity"].values
    pol_int = (meta["polarity"] == "positive").astype(int).values
    return dict(a_lab=a_lab, a_som=a_som, a_ctx=a_ctx, m_lab=m_lab, m_som=m_som,
                emb=emb, meta=meta, pol_str=pol_str, pol_int=pol_int)


def merge_both(som_w, s1, pol_int):
    pm, _, _ = m05.polarity_aware_merge(som_w, s1, pol_int, k_pos=5, k_neg=5)
    nm = m05.hierarchical_merge_som(som_w, s1, merge_targets=[10])[0][10]
    return pm, nm


def metr(X, lab, pol_str):
    m = m06.compute_metrics(X, lab, pol_str)
    return {"purity": m["purity"], "SI": m["silhouette"], "DBI": m["davies_bouldin"],
            "CHI": m["calinski_harabasz"], "n_clusters": m["n_clusters"]}


def kwtable(meta, lab):
    return m05.extract_cluster_keywords_ctfidf(meta, lab, text_col="text_processed", top_n=15)


def kwsets(kw, top=10):
    return {int(c): set(g[g["rank"] <= top].keyword) for c, g in kw.groupby("cluster")}


def hungarian_theme(ka, kb):
    """max-Jaccard Hungarian match between two 10-cluster keyword-set dicts."""
    ca, cb = sorted(ka), sorted(kb)
    J = np.array([[jac(ka[x], kb[y]) for y in cb] for x in ca])
    ri, ci = linear_sum_assignment(-J)
    return [(ca[i], cb[j], round(float(J[i, j]), 3)) for i, j in zip(ri, ci)]


def hungarian_acc(a, b):
    ct = pd.crosstab(a, b).values
    ri, ci = linear_sum_assignment(-ct)
    return float(ct[ri, ci].sum() / ct.sum())


def paired_stats(d, label):
    d = np.asarray(d, float)
    n = len(d); mean = d.mean(); sd = d.std(ddof=1)
    ci = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)
    ci90 = tdist.ppf(0.95, n - 1) * sd / np.sqrt(n)
    w = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    tt = ttest_rel(d, np.zeros_like(d)).pvalue
    return {"comparison": label, "n": n, "mean_diff": round(mean, 4),
            "ci95_lo": round(mean - ci, 4), "ci95_hi": round(mean + ci, 4),
            "cohen_d": round(mean / sd, 2) if sd > 0 else np.inf,
            "wilcoxon_p": w, "paired_t_p": tt,
            "ci90_lo": round(mean - ci90, 4), "ci90_hi": round(mean + ci90, 4),
            "tost_equiv_pm01": bool(mean - ci90 > -0.01 and mean + ci90 < 0.01)}


def main():
    global SEEDS, OUT
    if "--smoke" in sys.argv:   # 1 seed x 3 cities, outputs isolated to scratch (never outputs/)
        SEEDS = [0]
        OUT = os.environ.get("E10_SMOKE_DIR", os.path.join(BASE, "runs", "E10smoke"))
        os.makedirs(OUT, exist_ok=True)
        print(f"[SMOKE] seeds={SEEDS}, OUT={OUT}")
    seeded_rows, agree_rows, v3 = [], [], []
    for city in CITIES:
        for seed in SEEDS:
            D = load_pair(city, seed)
            a_pm, a_nm = merge_both(D["a_som"], D["a_lab"], D["pol_int"])
            m_pm, m_nm = merge_both(D["m_som"], D["m_lab"], D["pol_int"])
            for tag, lab in (("armA_PM", a_pm), ("armA_NM", a_nm), ("m6_PM", m_pm), ("m6_NM", m_nm)):
                r = {"city": city, "seed": seed, "model_method": tag,
                     **metr(D["emb"], lab, D["pol_str"]), **m08b.mixed_stats(lab, D["pol_int"])}
                if tag.startswith("armA"):
                    nat = metr(D["a_ctx"], lab, D["pol_str"])
                    r.update({"SI_native": nat["SI"], "DBI_native": nat["DBI"], "CHI_native": nat["CHI"]})
                seeded_rows.append(r)
            # V3 regression: recomputed M6-PM vs E3_seed_metrics
            ref = e3sm[(e3sm.city == city) & (e3sm.seed == seed) & (e3sm.model == "M6PM")].iloc[0]
            got = [x for x in seeded_rows if x["city"] == city and x["seed"] == seed
                   and x["model_method"] == "m6_PM"][0]
            v3.append((city, seed, abs(got["purity"] - ref.purity), abs(got["SI"] - ref.SI_fair)))
            agree_rows.append({"city": city, "seed": seed,
                               "ARI": round(adjusted_rand_score(a_pm, m_pm), 4),
                               "NMI": round(normalized_mutual_info_score(a_pm, m_pm), 4),
                               "hungarian_acc": round(hungarian_acc(a_pm, m_pm), 4)})
            print(f"  [{city} s{seed:2d}] armA-PM purity={ [x for x in seeded_rows if x['city']==city and x['seed']==seed and x['model_method']=='armA_PM'][0]['purity']:.4f}"
                  f"  ARI={agree_rows[-1]['ARI']:.3f}", flush=True)

    sd = pd.DataFrame(seeded_rows); ag = pd.DataFrame(agree_rows)
    atomic(sd, "E10_armA_seeded.csv"); atomic(ag, "E10_partition_agreement.csv")
    mx = max(v3, key=lambda x: x[2])
    print(f"[V3] recomputed M6-PM vs E3_seed_metrics over {len(v3)} runs: max|dPurity|={mx[2]:.4f} "
          f"({mx[0]} s{mx[1]}), max|dSI|={max(x[3] for x in v3):.4f}")
    assert mx[2] <= 0.005, "V3 FAIL"

    # ── Tier 1: primary seed ──────────────────────────────────────────────
    prim_rows, theme_rows, pmnm_rows = [], [], []
    kw_by_city = {}
    for city in CITIES:
        D = load_pair(city, PRIMARY)
        a_pm, a_nm = merge_both(D["a_som"], D["a_lab"], D["pol_int"])
        m_pm, _ = merge_both(D["m_som"], D["m_lab"], D["pol_int"])
        s1_fair = metr(D["emb"], D["a_lab"], D["pol_str"])
        s1_nat = metr(D["a_ctx"], D["a_lab"], D["pol_str"])
        vc = pd.Series(D["a_lab"]).value_counts()
        for stage, lab in (("stage1", D["a_lab"]), ("PM", a_pm), ("NM", a_nm)):
            f = metr(D["emb"], lab, D["pol_str"]); nat = metr(D["a_ctx"], lab, D["pol_str"])
            prim_rows.append({"city": city, "stage": stage, **{k + "_fair": v for k, v in f.items()},
                              **{k + "_native": v for k, v in nat.items()},
                              "active_nodes": int(vc.shape[0]) if stage == "stage1" else f["n_clusters"],
                              "max_node_pct": round(100 * vc.iloc[0] / len(lab), 2) if stage == "stage1" else np.nan,
                              **m08b.mixed_stats(lab, D["pol_int"])})
        kwA = kwtable(D["meta"], a_pm); kwM = kwtable(D["meta"], m_pm); kwN = kwtable(D["meta"], a_nm)
        kw_by_city[city] = kwA
        for method, kw, lab in (("PM", kwA, a_pm), ("NM", kwN, a_nm)):
            pmnm_rows.append({"scope": f"seed0:{city}:{method}",
                              "purity": metr(D["emb"], lab, D["pol_str"])["purity"],
                              "npmi": round(m08b.npmi_coherence(kw, D["meta"]["text_processed"].tolist()), 4),
                              "antonym_conflicts": m08b.antonym_conflicts(kw),
                              **m08b.mixed_stats(lab, D["pol_int"])})
        for x, y, j in hungarian_theme(kwsets(kwA), kwsets(kwM)):
            theme_rows.append({"type": "vs_M6", "city": city, "armA_cluster": x, "m6_cluster": y, "jaccard": j})

    # cross-city matching of Arm A themes (12's greedy protocol, within polarity)
    sets = {c: kwsets(kw_by_city[c]) for c in CITIES}
    pol_of = lambda cl: "positive" if cl <= 5 else "negative"
    for cl in sorted(sets["nyc"]):
        pool_c = [k for k in sets["chicago"] if pol_of(k) == pol_of(cl)]
        pool_l = [k for k in sets["la"] if pol_of(k) == pol_of(cl)]
        bc = max(pool_c, key=lambda k: jac(sets["nyc"][cl], sets["chicago"][k]))
        bl = max(pool_l, key=lambda k: jac(sets["nyc"][cl], sets["la"][k]))
        jc_, jl_ = jac(sets["nyc"][cl], sets["chicago"][bc]), jac(sets["nyc"][cl], sets["la"][bl])
        theme_rows.append({"type": "cross_city", "city": "nyc", "armA_cluster": cl,
                           "chicago_match": bc, "la_match": bl, "j_chicago": round(jc_, 3),
                           "j_la": round(jl_, 3), "universal": bool(jc_ >= TAU and jl_ >= TAU)})

    atomic(pd.DataFrame(prim_rows), "E10_armA_downstream_primary.csv")
    atomic(pd.DataFrame(theme_rows), "E10_theme_matching_armA.csv")

    # ── Tier 2 paired stats ───────────────────────────────────────────────
    piv = sd[sd.model_method.isin(["armA_PM", "m6_PM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    m7 = e3sm[e3sm.model == "M7"].set_index(["city", "seed"]).purity
    stats = [paired_stats((piv["armA_PM"] - piv["m6_PM"]).dropna(), "armA_PM - m6_PM purity (pooled)")]
    stats.append(paired_stats((piv["armA_PM"] - m7).dropna(), "armA_PM - M7 purity (pooled)"))
    for c in CITIES:
        stats.append(paired_stats((piv["armA_PM"] - piv["m6_PM"]).xs(c, level="city"),
                                  f"armA_PM - m6_PM purity ({c})"))
    pivnm = sd[sd.model_method.isin(["armA_PM", "armA_NM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    stats.append(paired_stats((pivnm["armA_PM"] - pivnm["armA_NM"]).dropna(), "armA PM - NM purity (pooled)"))
    st = pd.DataFrame(stats)
    for _, r in st.iterrows():
        print(f"  [stats] {r.comparison}: {r.mean_diff:+.4f} CI95[{r.ci95_lo:+.4f},{r.ci95_hi:+.4f}] "
              f"d={r.cohen_d} wilcoxon_p={r.wilcoxon_p:.2e}")
    pm_mix = sd[sd.model_method == "armA_PM"].mixed_review_share_25pct.mean()
    nm_mix = sd[sd.model_method == "armA_NM"].mixed_review_share_25pct.mean()
    pmnm_rows.append({"scope": "seeded_summary", "note":
                      f"armA PM vs NM (60 pairs): dPurity see stats; mixed25 {100*pm_mix:.1f}% vs {100*nm_mix:.1f}%"})
    pmnm = pd.DataFrame(pmnm_rows); atomic(pmnm, "E10_pm_vs_nm_armA.csv")
    st.to_csv(os.path.join(OUT, "E10_paired_stats.csv"), index=False, encoding="utf-8")
    print("[out] E10_paired_stats.csv")

    print("\n=== E10 HEADLINES ===")
    cc = [r for r in theme_rows if r["type"] == "cross_city"]
    print(f"  cross-city universal themes (ArmA, tau={TAU}): {sum(r['universal'] for r in cc)}/10")
    vs = pd.DataFrame([r for r in theme_rows if r["type"] == "vs_M6"])
    for c in CITIES:
        print(f"  vs_M6 theme Jaccard median ({c}): {vs[vs.city == c].jaccard.median():.3f}")
    print(f"  partition agreement (60 runs): ARI {ag.ARI.mean():.3f}±{ag.ARI.std(ddof=1):.3f}, "
          f"NMI {ag.NMI.mean():.3f}, Hungarian acc {ag.hungarian_acc.mean():.3f}")
    print(f"  armA-PM purity (60): {piv['armA_PM'].mean():.4f}  m6-PM: {piv['m6_PM'].mean():.4f}  "
          f"M7: {m7.mean():.4f}")
    print("[DONE] E10")


if __name__ == "__main__":
    main()
