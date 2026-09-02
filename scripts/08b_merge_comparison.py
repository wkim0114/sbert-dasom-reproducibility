import os
"""
08b_merge_comparison.py  —  E5 (reviewer R3-M9 / spec B9)
=========================================================
Does polarity-aware merging DISCOVER sentiment structure, or merely ENFORCE purity?
Compare, on the SAME trained Stage-1 SOMs (E3 artifacts; zero retraining):

  M6-PM : polarity-aware merge  — split nodes by majority polarity, merge within group (5+5)
  M6-NM : naive merge           — hierarchical merge of all 100 nodes to K=10, polarity-blind
(Both use the same linkage as the published method: average linkage, cosine metric.)

Per (city, seed 0-19): Purity, fair-space (raw SBERT) SI/DBI/CHI, native z_som SI,
mixed-cluster diagnostics (clusters whose minority polarity >10% / >25%, + review share).
Key question: if NM purity ≈ PM purity → structure is DISCOVERED (sentiment separation
exists in the SOM topology itself); if NM purity collapses → purity is partly enforced.

--keywords (primary seed-42 E0 runs, per city): c-TF-IDF top-15 keywords for PM vs NM
clusters → antonym co-occurrence (e.g., clean & dirty in one cluster) + NPMI topic
coherence (non-polarity-dependent quality metric per spec).

Outputs: outputs/E5_merge_comparison.csv, outputs/E5_significance.csv,
         outputs/E5_keyword_quality.csv (with --keywords)
"""
import argparse, importlib, os, sys, time, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E3RUNS = os.path.join(BASE, "runs", "E3")
E3MODELS = os.path.join(BASE, "models", "E3")
E0RUNS = os.path.join(BASE, "runs", "E0")
OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]

sys.path.insert(0, SRC)
_b06 = importlib.import_module("06_sbert_baselines")      # compute_metrics
_e05 = importlib.import_module("05_evaluation_v2")        # merge fns, c-TF-IDF, load_som_weights

ANTONYM_PAIRS = [("clean", "dirty"), ("friendly", "rude"), ("quiet", "noisy"),
                 ("quiet", "loud"), ("comfortable", "uncomfortable"),
                 ("helpful", "unhelpful"), ("spacious", "cramped")]


def mixed_stats(labels, pol_int):
    """clusters whose minority-polarity share exceeds 10% / 25%, + share of reviews in them."""
    out = {}
    for thr, tag in [(0.10, "10pct"), (0.25, "25pct")]:
        mixed_k, mixed_n = 0, 0
        for c in np.unique(labels):
            m = labels == c
            ratio = pol_int[m].mean()
            if min(ratio, 1 - ratio) > thr:
                mixed_k += 1
                mixed_n += int(m.sum())
        out[f"mixed_clusters_{tag}"] = mixed_k
        out[f"mixed_review_share_{tag}"] = round(mixed_n / len(labels), 4)
    return out


def merge_rows(city, seed):
    mdir = os.path.join(E3MODELS, city, f"seed{seed}")
    wd3 = os.path.join(E3RUNS, city, f"seed{seed}")
    som_w = np.load(os.path.join(mdir, "som_weights.npy"))
    labels = np.load(os.path.join(mdir, "stage1_labels.npy"))
    pol_int = np.load(os.path.join(mdir, "pol_int.npy"))
    emb = np.load(os.path.join(wd3, "sbert_embeddings_processed.npy")).astype(np.float32)
    attn = np.load(os.path.join(wd3, "dasom_sbert_attention_weights.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(wd3, "hotel_preprocessed.csv"), encoding="utf-8")
    pol_str = meta["polarity"].values
    z_som = _e05.compute_z_som(emb, attn)

    pm, _, _ = _e05.polarity_aware_merge(som_w, labels, pol_int, k_pos=5, k_neg=5)
    nm = _e05.hierarchical_merge_som(som_w, labels, merge_targets=[10])[0][10]

    rows = []
    for method, lab in [("PM", pm), ("NM", nm)]:
        m_fair = _b06.compute_metrics(emb, lab, pol_str)
        m_nat = _b06.compute_metrics(z_som, lab, pol_str)
        rows.append({"city": city, "seed": seed, "method": method,
                     "K": int(len(np.unique(lab))),
                     "purity": m_fair["purity"], "SI_fair": m_fair["silhouette"],
                     "DBI_fair": m_fair["davies_bouldin"], "CHI_fair": m_fair["calinski_harabasz"],
                     "SI_native": m_nat["silhouette"], **mixed_stats(lab, pol_int)})
    return rows


def analyze(df):
    from scipy.stats import wilcoxon, ttest_rel
    piv = df.pivot_table(index=["city", "seed"], columns="method", values="purity").dropna()
    piv["diff"] = piv["PM"] - piv["NM"]
    out = []
    def block(d, label):
        d = np.asarray(d, float); n = len(d)
        if n < 5:
            return {"scope": label, "n_pairs": n, "note": "n<5"}
        w = wilcoxon(d) if np.any(d != 0) else (np.nan, 1.0)
        t = ttest_rel(d, np.zeros_like(d))
        sd = d.std(ddof=1)
        return {"scope": label, "n_pairs": n, "mean_diff_PM_minus_NM": round(float(d.mean()), 5),
                "median_diff": round(float(np.median(d)), 5),
                "cohen_d": round(float(d.mean() / sd), 3) if sd > 0 else np.nan,
                "wilcoxon_p": float(w[1]), "paired_t_p": float(t[1])}
    out.append(block(piv["diff"].values, "pooled"))
    for c in sorted(piv.index.get_level_values("city").unique()):
        out.append(block(piv.loc[c, "diff"].values, f"city:{c}"))
    # mixed-cluster comparison (means)
    for method in ["PM", "NM"]:
        g = df[df.method == method]
        out.append({"scope": f"mixed_summary:{method}",
                    "mean_diff_PM_minus_NM": np.nan,
                    "note": (f"K={g.K.mean():.1f}; purity={g.purity.mean():.4f}±{g.purity.std(ddof=1):.4f}; "
                             f"mixed>10%: {g.mixed_clusters_10pct.mean():.2f} clusters / "
                             f"{g.mixed_review_share_10pct.mean()*100:.1f}% reviews; "
                             f"mixed>25%: {g.mixed_clusters_25pct.mean():.2f} / "
                             f"{g.mixed_review_share_25pct.mean()*100:.1f}%")})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, "E5_significance.csv"), index=False, encoding="utf-8")
    print(res.to_string(index=False))


def npmi_coherence(kw_df, texts, top_n=10):
    """mean pairwise NPMI of each cluster's top keywords on the city corpus (binary doc-occurrence)."""
    from sklearn.feature_extraction.text import CountVectorizer
    vocab = sorted(set(kw_df.groupby("cluster").head(top_n)["keyword"]))
    if not vocab:
        return np.nan
    cv = CountVectorizer(vocabulary=vocab, binary=True, ngram_range=(1, 2),
                         token_pattern=r"[a-zA-Z_][a-zA-Z_]+")
    X = cv.fit_transform(texts)
    N = X.shape[0]
    p = np.asarray(X.mean(axis=0)).ravel()                      # P(w)
    co = (X.T @ X).toarray() / N                                # P(wi, wj)
    idx = {w: i for i, w in enumerate(cv.get_feature_names_out())}
    scores = []
    for c in kw_df["cluster"].unique():
        kws = [w for w in kw_df[kw_df.cluster == c].head(top_n)["keyword"] if w in idx]
        vals = []
        for a in range(len(kws)):
            for b in range(a + 1, len(kws)):
                i, j = idx[kws[a]], idx[kws[b]]
                pij = co[i, j]
                if pij > 0 and p[i] > 0 and p[j] > 0:
                    vals.append(np.log(pij / (p[i] * p[j])) / -np.log(pij))
        if vals:
            scores.append(np.mean(vals))
    return float(np.mean(scores)) if scores else np.nan


def antonym_conflicts(kw_df, top_n=15):
    """number of clusters whose top keywords contain BOTH poles of an antonym pair."""
    n_conf = 0
    for c in kw_df["cluster"].unique():
        kws = set(kw_df[kw_df.cluster == c].head(top_n)["keyword"])
        base = set()
        for k in kws:                       # also match within bigrams / negation tokens
            base.update(k.replace("_", " ").split())
        if any(a in base and b in base for a, b in ANTONYM_PAIRS):
            n_conf += 1
    return n_conf


def keyword_quality():
    """E5 phase 2 — primary seed-42 (E0 runs): PM vs NM keyword conflict + NPMI coherence."""
    rows = []
    for city in CITIES:
        d = os.path.join(E0RUNS, city)
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        meta["text_processed"] = meta["text_processed"].fillna("").astype(str)
        pol_int = (meta["polarity"] == "positive").astype(int).values
        res = pd.read_csv(os.path.join(d, "dasom_sbert_result.csv"), encoding="utf-8")
        stage1 = res["cluster"].values
        som_w = _e05.load_som_weights(os.path.join(d, "dasom_sbert_model.pt"))
        pm = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"),
                         encoding="utf-8")["cluster"].values
        nm = _e05.hierarchical_merge_som(som_w, stage1, merge_targets=[10])[0][10]
        for method, lab in [("PM", pm), ("NM", nm)]:
            kw = _e05.extract_cluster_keywords_ctfidf(
                df=meta.assign(cluster=lab, polarity=meta["polarity"].values),
                labels=lab, text_col="text_processed", top_n=15)
            rows.append({"city": city, "method": method, "K": int(len(np.unique(lab))),
                         "antonym_conflict_clusters": antonym_conflicts(kw),
                         "npmi_coherence": round(npmi_coherence(kw, meta["text_processed"].tolist()), 4),
                         **mixed_stats(lab, pol_int)})
            print(f"  [kw] {city} {method}: conflicts={rows[-1]['antonym_conflict_clusters']}  "
                  f"NPMI={rows[-1]['npmi_coherence']}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "E5_keyword_quality.csv"), index=False, encoding="utf-8")
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=CITIES, choices=CITIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--keywords", action="store_true", help="also run seed-42 keyword quality phase")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    all_rows = []
    for city in args.cities:
        for s in args.seeds:
            if not os.path.exists(os.path.join(E3MODELS, city, f"seed{s}", "som_weights.npy")):
                print(f"[skip] {city} seed{s}: no E3 artifact"); continue
            all_rows += merge_rows(city, s)
            print(f"[{city} seed{s}] PM purity={all_rows[-2]['purity']}  NM purity={all_rows[-1]['purity']}", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT, "E5_merge_comparison.csv"), index=False, encoding="utf-8")

    print("\n=== E5 SIGNIFICANCE / SUMMARY (PM vs NM) ===")
    analyze(df)

    if args.keywords:
        print("\n=== E5 KEYWORD QUALITY (primary seed 42, E0 runs) ===")
        keyword_quality()

    print(f"\n########## E5 DONE in {(time.time()-t0)/60:.1f} min ##########")


if __name__ == "__main__":
    main()
