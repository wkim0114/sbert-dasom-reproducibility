import os
"""
09_baseline_sweeps.py  —  E2 (reviewer R3-M3 / spec B3)
=======================================================
HDBSCAN + BERTopic hyperparameter sweeps per city, to test honestly whether the high noise
of density-based baselines is a default-parameter artifact. The "best" tuned settings then
REPLACE the default-param M8/M9 rows in the E0 table (done in collect_and_verify).

Reuses E0 artifacts per city: runs/E0/{city}/sbert_embeddings_processed.npy (L2-normalized)
and hotel_preprocessed.csv (polarity + text_processed). Metrics identical to E0/06:
compute_metrics (SI cosine on fixed 10k subsample; noise -1 excluded, noise% reported).

HDBSCAN grid (spec §5 E2): min_cluster_size {10,25,50,100,200,500} x min_samples {1,5,10,None}
x cluster_selection_epsilon {0.0,0.1,0.25,0.5}, metric=euclidean. joblib Memory caches the
expensive MST per (X, min_samples) so mcs/eps variations are cheap (ms=None -> ms=mcs, so
those 6 cells each need their own MST).

BERTopic grid (spec): min_topic_size {10,25,50,100} x nr_topics {None,"auto",10,20}.
UMAP(15, 5d, cosine, random_state=42) fitted ONCE per city and shared across the grid
(identical to BERTopic's default reduction; sharing documented). min_df=10 with fallback 5
(same handling as the original paper's Set-2 fix). Metrics computed on ORIGINAL 384d space.

Outputs: outputs/E2_hdbscan_sweep.csv, outputs/E2_bertopic_sweep.csv, outputs/E2_best_settings.csv
Resumable: existing (city, params) rows are skipped; each row written immediately.

Usage:
  python 09_baseline_sweeps.py --city all
  python 09_baseline_sweeps.py --city chicago --quick     # smoke: 1 hdbscan + 2 bertopic combos
"""
import argparse, importlib, os, sys, time, io, traceback
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E0RUNS = os.path.join(BASE, "runs", "E0")
OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]

sys.path.insert(0, SRC)
compute_metrics = importlib.import_module("06_sbert_baselines").compute_metrics

HDB_MCS = [10, 25, 50, 100, 200, 500]
HDB_MS = [1, 5, 10, None]
HDB_EPS = [0.0, 0.1, 0.25, 0.5]
BT_MTS = [10, 25, 50, 100]
BT_NRT = [None, "auto", 10, 20]


def load_city(city):
    d = os.path.join(E0RUNS, city)
    X = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
    return X, meta


def append_row(row, csv_path):
    df = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    tmp = csv_path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)   # atomic: a crash mid-write cannot truncate the sweep CSV


def norm_param(v):
    """None survives CSV round-trip as NaN ('None' is in pandas' default na_values) — use a sentinel."""
    return "default" if v is None else str(v)


def done_keys(csv_path, cols):
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = df[df["error"].isna()]          # error rows are retried on resume, not skipped
    return set(tuple(str(r[c]) for c in cols) for _, r in df.iterrows())


def sweep_hdbscan(city, quick, suffix):
    import hdbscan
    from joblib import Memory
    X, meta = load_city(city)
    pol = meta["polarity"].values
    csv_path = os.path.join(OUT, f"E2_hdbscan_sweep{suffix}.csv")
    seen = done_keys(csv_path, ["city", "min_cluster_size", "min_samples", "epsilon"])
    mem = Memory(location=os.path.join(BASE, "runs", "E2", "hdbcache", city), verbose=0)
    grid_mcs, grid_ms, grid_eps = (HDB_MCS, HDB_MS, HDB_EPS) if not quick else ([100], [10], [0.0])
    total = len(grid_mcs) * len(grid_ms) * len(grid_eps)
    k = 0
    for ms in grid_ms:                      # outer loop: one expensive MST per ms value
        for mcs in grid_mcs:
            for eps in grid_eps:
                k += 1
                key = (city, str(mcs), norm_param(ms), str(eps))
                if key in seen:
                    continue
                t0 = time.time()
                try:
                    cl = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                                         cluster_selection_epsilon=float(eps),
                                         metric="euclidean", cluster_selection_method="eom",
                                         memory=mem, core_dist_n_jobs=8)
                    labels = cl.fit_predict(X)
                    m = compute_metrics(X, labels, pol)
                    noise_pct = round(100 * m["n_noise"] / len(X), 2)
                    row = {"city": city, "min_cluster_size": mcs, "min_samples": norm_param(ms), "epsilon": eps,
                           "n_clusters": m["n_clusters"], "noise_pct": noise_pct,
                           "SI": m["silhouette"], "DBI": m["davies_bouldin"],
                           "CHI": m["calinski_harabasz"], "purity": m["purity"],
                           "sec": round(time.time() - t0, 1)}
                except Exception as e:
                    row = {"city": city, "min_cluster_size": mcs, "min_samples": norm_param(ms), "epsilon": eps,
                           "error": str(e)[:200], "sec": round(time.time() - t0, 1)}
                append_row(row, csv_path)
                print(f"  [hdb {city} {k}/{total}] mcs={mcs} ms={ms} eps={eps} -> "
                      f"k={row.get('n_clusters','ERR')} noise={row.get('noise_pct','-')}% "
                      f"({row['sec']}s)", flush=True)


def sweep_bertopic(city, quick, suffix):
    from umap import UMAP
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.feature_extraction.text import CountVectorizer
    X, meta = load_city(city)
    pol = meta["polarity"].values
    docs = meta["text_processed"].fillna("").astype(str).tolist()
    csv_path = os.path.join(OUT, f"E2_bertopic_sweep{suffix}.csv")
    seen = done_keys(csv_path, ["city", "min_topic_size", "nr_topics"])

    # one shared UMAP reduction (= BERTopic default params, random_state pinned)
    u5 = os.path.join(BASE, "runs", "E2", f"umap5d_{city}.npy")
    os.makedirs(os.path.dirname(u5), exist_ok=True)
    if os.path.exists(u5):
        X5 = np.load(u5)
    else:
        print(f"  [bt {city}] fitting shared UMAP 384d->5d ...", flush=True)
        X5 = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                  random_state=42).fit_transform(X).astype(np.float32)
        np.save(u5, X5)

    grid_mts, grid_nrt = (BT_MTS, BT_NRT) if not quick else ([100], [None, "auto"])
    total = len(grid_mts) * len(grid_nrt)
    k = 0
    for mts in grid_mts:
        for nrt in grid_nrt:
            k += 1
            key = (city, str(mts), norm_param(nrt))
            if key in seen:
                continue
            t0 = time.time()
            row = {"city": city, "min_topic_size": mts, "nr_topics": norm_param(nrt)}
            try:
                topics = None
                # c-TF-IDF vectorizes ONE concatenated doc PER TOPIC, so min_df must not exceed
                # the topic count; nr_topics reduction can shrink it below 5 -> final fallback 1.
                # min_df only affects keyword vocab, never cluster assignment/metrics.
                for min_df in (10, 5, 1):     # Set-2-style fallback, extended
                    try:
                        vec = CountVectorizer(stop_words="english", min_df=min_df, ngram_range=(1, 2))
                        model = BERTopic(embedding_model=None,
                                         umap_model=BaseDimensionalityReduction(),
                                         vectorizer_model=vec, min_topic_size=mts,
                                         nr_topics=nrt, verbose=False)
                        topics, _ = model.fit_transform(docs, embeddings=X5)
                        row["min_df_used"] = min_df
                        break
                    except ValueError:
                        if min_df == 1:
                            raise
                labels = np.array(topics)
                m = compute_metrics(X, labels, pol)          # ORIGINAL 384d space, noise excluded
                noise_pct = round(100 * m["n_noise"] / len(X), 2)
                row.update({"n_topics": m["n_clusters"], "noise_pct": noise_pct,
                            "SI": m["silhouette"], "DBI": m["davies_bouldin"],
                            "CHI": m["calinski_harabasz"], "purity": m["purity"]})
            except Exception as e:
                row["error"] = str(e)[:200]
                traceback.print_exc()
            row["sec"] = round(time.time() - t0, 1)
            append_row(row, csv_path)
            print(f"  [bt {city} {k}/{total}] mts={mts} nrt={nrt} -> "
                  f"k={row.get('n_topics','ERR')} noise={row.get('noise_pct','-')}% "
                  f"({row['sec']}s)", flush=True)


def pick_best(suffix):
    """Best tuned setting per (city, method): minimize noise s.t. 5<=k<=30; ties -> higher purity."""
    out = []
    for method, csv_name, kcol in [("hdbscan", f"E2_hdbscan_sweep{suffix}.csv", "n_clusters"),
                                   ("bertopic", f"E2_bertopic_sweep{suffix}.csv", "n_topics")]:
        p = os.path.join(OUT, csv_name)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        df = df[df.get("error").isna()] if "error" in df.columns else df
        for city in sorted(df["city"].unique()):
            g = df[df.city == city]
            cand = g[(g[kcol] >= 5) & (g[kcol] <= 30)]
            scope = "5<=k<=30"
            if cand.empty:
                cand = g[g[kcol] >= 2]
                scope = "k>=2 (no cell reached 5<=k<=30)"
            if cand.empty:
                continue
            best = cand.sort_values(["noise_pct", "purity"], ascending=[True, False]).iloc[0]
            out.append({"city": city, "method": method, "selection_rule": scope,
                        **{c: best[c] for c in cand.columns if c not in ("sec",)}})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, f"E2_best_settings{suffix}.csv"), index=False, encoding="utf-8")
    print("\n=== E2 BEST TUNED SETTINGS (replace M8/M9 defaults) ===")
    print(res.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="all", choices=["all"] + CITIES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip_hdbscan", action="store_true")
    ap.add_argument("--skip_bertopic", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.quick else ""
    cities = CITIES if args.city == "all" else [args.city]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for city in cities:
        print(f"\n=== E2 {city} ===", flush=True)
        if not args.skip_hdbscan:
            sweep_hdbscan(city, args.quick, suffix)
        if not args.skip_bertopic:
            sweep_bertopic(city, args.quick, suffix)
    pick_best(suffix)
    print(f"\n########## E2 DONE in {(time.time()-t0)/60:.1f} min ##########")


if __name__ == "__main__":
    main()
