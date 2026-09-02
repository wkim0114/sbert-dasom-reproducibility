"""
27_e11_K_sensitivity.py  —  E11 P1-d: merge-K sensitivity on primary-seed artifacts (zero retraining)
====================================================================================================
Models: M6 (E0 primary seed42 artifacts, runs/E0/{city}) and Arm A (E9 seed0 artifacts).
Configs: symmetric K in {6,8,10,12,16,20} (k_pos=k_neg=K/2) + asymmetric (4+6),(6+4),(3+7).
Per config: Purity / SI (fair SBERT) / NPMI (08b) / max-cluster share / mixed>=25% share /
keyword diversity (unique keywords across clusters' top-10 / (K*10)).
Downstream functions imported verbatim (05 merge + c-TF-IDF, 06 metrics, 08b mixed/NPMI).
Output: outputs/E11_K_sensitivity.csv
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
m06 = _load("m06", os.path.join(SRC, "06_sbert_baselines.py"))
m08b = _load("m08b", os.path.join(BASE, "scripts", "08b_merge_comparison.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]
CONFIGS = [(3, 3), (4, 4), (5, 5), (6, 6), (8, 8), (10, 10), (4, 6), (6, 4), (3, 7)]


def load_model(model, city):
    if model == "M6_seed42":
        d = os.path.join(BASE, "runs", "E0", city)
        lab = pd.read_csv(os.path.join(d, "dasom_sbert_result.csv"), encoding="utf-8")["cluster"].values
        W = m05.load_som_weights(os.path.join(d, "dasom_sbert_model.pt"))
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        emb = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
    else:  # ArmA_seed0
        d = os.path.join(BASE, "runs", "E9", city, "seed0", "no_attention_uniform_l2")
        lab = np.load(os.path.join(d, "dasom_sbert_uniAlpha_cluster_labels.npy"))
        W = m05.load_som_weights(os.path.join(d, "dasom_sbert_uniAlpha_model.pt"))
        e3 = os.path.join(BASE, "runs", "E3", city, "seed0")
        meta = pd.read_csv(os.path.join(e3, "hotel_preprocessed.csv"), encoding="utf-8")
        emb = np.load(os.path.join(e3, "sbert_embeddings_processed.npy")).astype(np.float32)
    return lab, W, meta, emb


def main():
    rows = []
    for model in ("M6_seed42", "ArmA_seed0"):
        for city in CITIES:
            lab, W, meta, emb = load_model(model, city)
            pol_str = meta["polarity"].values
            pol_int = (meta["polarity"] == "positive").astype(int).values
            texts = meta["text_processed"].tolist()
            for kp, kn in CONFIGS:
                merged, _, _ = m05.polarity_aware_merge(W, lab, pol_int, k_pos=kp, k_neg=kn)
                m = m06.compute_metrics(emb, merged, pol_str)
                vc = pd.Series(merged).value_counts()
                kw = m05.extract_cluster_keywords_ctfidf(meta, merged, text_col="text_processed", top_n=15)
                top10 = kw[kw["rank"] <= 10]
                uniq = top10.keyword.nunique(); total = len(top10)
                npmi = m08b.npmi_coherence(kw, texts)
                rows.append({"model": model, "city": city, "k_pos": kp, "k_neg": kn, "K": kp + kn,
                             "config": f"{kp}+{kn}", "purity": m["purity"], "SI_fair": m["silhouette"],
                             "n_clusters": m["n_clusters"],
                             "max_cluster_pct": round(100 * vc.iloc[0] / len(merged), 2),
                             **m08b.mixed_stats(merged, pol_int),
                             "npmi": round(npmi, 4),
                             "kw_diversity": round(uniq / total, 3) if total else np.nan})
                print(f"  [{model} {city} {kp}+{kn}] purity={m['purity']:.4f} SI={m['silhouette']:.4f} "
                      f"NPMI={npmi:.4f} maxcl={rows[-1]['max_cluster_pct']}% div={rows[-1]['kw_diversity']}", flush=True)
    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "E11_K_sensitivity.csv")
    df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
    print(f"[out] E11_K_sensitivity.csv ({len(df)} rows)")
    for model in ("M6_seed42", "ArmA_seed0"):
        g = df[(df.model == model) & (df.k_pos == df.k_neg)].groupby("K")[["purity", "npmi"]].mean()
        print(f"  {model} symmetric-K purity: " + " ".join(f"K{int(k)}={v:.3f}" for k, v in g.purity.items()))
    print("[DONE] P1-d")


if __name__ == "__main__":
    main()
