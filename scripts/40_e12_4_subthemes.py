"""
40_e12_4_subthemes.py  —  E12-4: sub-themes of the largest negative ("front-desk service") cluster (R3-4)
=======================================================================================================
Target (primary seed 42, M6PM): the merged cluster whose sizes match the manuscript — nyc c10 (5,532),
chicago c7 (4,805), la c9 (7,638); asserted. AF (seed 42, runs/E12/U3) counterpart = the AF negative
cluster with max top-10-keyword Jaccard to the M6PM target (reported with its Jaccard).
Method: the cluster's constituent stage-1 node prototypes -> average-linkage / cosine (05's linkage
convention) -> fcluster maxclust K_sub in {2,3,4,5}; per sub-cluster: n, c-TF-IDF top-15 (05 function on
the cluster's reviews), 5 centroid-nearest exemplars (fair space, PII-masked), silhouette (fair) over the
cluster's reviews with sub-labels. Baseline: KMeans(K_sub, rs=42) on the cluster's review embeddings -> ARI.
Outputs (outputs/E12/): E12_4_subclusters.csv, E12_4_exemplars.csv, E12_4_ari_vs_kmeans.csv
Usage: python 40_e12_4_subthemes.py [--models M6PM AF]
"""
import os, sys, io, re, argparse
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
m36 = _load("m36", os.path.join(BASE, "scripts", "36_e12_5_exemplars.py"))   # mask(), unit(), load_model()
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
E0R = os.path.join(BASE, "runs", "E0")
U3 = os.path.join(BASE, "runs", "E12", "U3")
TARGET = {"nyc": (10, 5532), "chicago": (7, 4805), "la": (9, 7638)}
KSUB = [2, 3, 4, 5]


def stage1_and_W(model, city):
    if model == "M6PM":
        d = os.path.join(E0R, city)
        s1 = pd.read_csv(os.path.join(d, "dasom_sbert_result.csv"), encoding="utf-8")["cluster"].values
        W = m05.load_som_weights(os.path.join(d, "dasom_sbert_model.pt"))
    else:
        d = os.path.join(U3, city, "seed42", "AF")
        s1 = np.load(os.path.join(d, "dasom_sbert_uniAlpha_cluster_labels.npy"))
        W = m05.load_som_weights(os.path.join(d, "dasom_sbert_uniAlpha_model.pt"))
    return s1, W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=["M6PM", "AF"])
    args = ap.parse_args()
    subs, exs, aris = [], [], []
    ref_kw = {}
    for model in args.models:
        for city in ["nyc", "chicago", "la"]:
            merged, meta, emb, kw = m36.load_model(model, city)
            m36.set_corpus(meta["text"])
            s1, W = stage1_and_W(model, city)
            top10 = {int(c): set(g.sort_values("rank").head(10).keyword) for c, g in kw.groupby("cluster")}
            if model == "M6PM":
                cid, n_exp = TARGET[city]
                assert int((merged == cid).sum()) == n_exp, f"{city}: target cluster {cid} size {(merged==cid).sum()} != {n_exp}"
                ref_kw[city] = top10[cid]; match_j = 1.0
            else:
                if city not in ref_kw:      # --models AF alone: reference top-10 comes from the E0 M6PM keywords
                    _, _, _, kw_ref = m36.load_model("M6PM", city)
                    ref_kw[city] = set(kw_ref[kw_ref.cluster == TARGET[city][0]].sort_values("rank").head(10).keyword)
                cands = {c: len(top10[c] & ref_kw[city]) / len(top10[c] | ref_kw[city]) for c in top10 if c > 5}
                cid = max(cands, key=cands.get); match_j = round(cands[cid], 3)
            idx = np.where(merged == cid)[0]
            nodes = sorted(np.unique(s1[idx]))
            E = m36.unit(emb)
            Z = linkage(W[nodes], method="average", metric="cosine")
            print(f"  [{model} {city}] target cluster {cid} n={len(idx):,} nodes={len(nodes)} (match J={match_j})", flush=True)
            for k in KSUB:
                node_sub = dict(zip(nodes, fcluster(Z, t=k, criterion="maxclust")))
                sub = np.array([node_sub[s] for s in s1[idx]])
                si = round(float(silhouette_score(emb[idx], sub, sample_size=min(5000, len(idx)), random_state=42)), 4) \
                    if len(np.unique(sub)) > 1 else np.nan
                kws = m05.extract_cluster_keywords_ctfidf(meta.iloc[idx].reset_index(drop=True), sub,
                                                          text_col="text_processed", top_n=15)
                for sid in sorted(np.unique(sub)):
                    sidx = idx[sub == sid]
                    cen = m36.unit(E[sidx].mean(axis=0)); top5 = sidx[np.argsort(-(E[sidx] @ cen))[:5]]
                    subs.append({"city": city, "model": model, "parent_cluster": cid, "match_jaccard_to_M6PM": match_j,
                                 "K_sub": k, "sub_id": int(sid), "n": int(len(sidx)),
                                 "share": round(len(sidx) / len(idx), 4), "n_nodes": int(sum(1 for s, v in node_sub.items() if v == sid)),
                                 "top15_keywords": ", ".join(kws[kws.cluster == sid].sort_values("rank").keyword.tolist()),
                                 "si": si})
                    for r, i in enumerate(top5, 1):
                        exs.append({"city": city, "model": model, "K_sub": k, "sub_id": int(sid), "rank": r,
                                    "review_id": int(i), "cos_to_sub_centroid": round(float(E[i] @ cen), 4),
                                    "text_masked": m36.mask(meta.loc[i, "text"])[:400]})
                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(emb[idx])
                aris.append({"city": city, "model": model, "K_sub": k, "ari_node_vs_kmeans": round(adjusted_rand_score(sub, km), 4),
                             "n_reviews": int(len(idx))})
    for name, rows in (("E12_4_subclusters.csv", subs), ("E12_4_exemplars.csv", exs), ("E12_4_ari_vs_kmeans.csv", aris)):
        p = os.path.join(OUT, name)
        df = pd.DataFrame(rows)
        if os.path.exists(p):   # merge with an earlier run (e.g. M6PM first, AF later)
            old = pd.read_csv(p, encoding="utf-8")
            old = old[~old.model.isin(df.model.unique())]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(p, index=False, encoding="utf-8-sig" if name == "E12_4_exemplars.csv" else "utf-8")
        print(f"[out] {name} ({len(df)} rows)")
    print(pd.DataFrame(aris).pivot_table(index=["model", "city"], columns="K_sub", values="ari_node_vs_kmeans").round(3).to_string())
    print("[DONE] E12-4", args.models)


if __name__ == "__main__":
    main()
