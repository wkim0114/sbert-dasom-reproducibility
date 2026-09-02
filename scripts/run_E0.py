import os
"""
run_E0.py  —  E0: 3-city main comparison (replaces manuscript Table 3)
=====================================================================
Per city, in an isolated work dir, runs the ORIGINAL pipeline (reused, not rewritten):
  01_preprocessing -> 02_tfidf -> 03_sbert
  M1 KMeans(K=20, TF-IDF)  +  M2 SOM(10x10, TF-IDF)        [inline]
  M3 04_dasom(tfidf) | M4 sbert -no_denoise | M5 sbert -no_attention | M6 sbert(full)  + 05 eval each
  M6-PM 05 polarity-merge (forced K=5+5 via --optimal_k 10)
  M7/M8/M9 06_sbert_baselines (default params; E2 will tune M8/M9)
Then aggregates everything into outputs/E0_main_metrics.csv with the spec schema.

Hyperparameters: spec §9 authoritative -> gamma target 1:1 (--gamma 1.0), noise sigma=0.5 (code default).
Primary seed = 42 (04_dasom HPARAMS random_seed=42; KMeans random_state=42).

Usage:
  python run_E0.py --city nyc                      # full (joint_epochs 3000)
  python run_E0.py --city nyc --joint_epochs 30    # SMOKE TEST (fast chain validation)
"""
import argparse, importlib, json, os, subprocess, sys, time, io
# OpenBLAS on this 24+ core box crashes (exit 127) above its precompiled NUM_THREADS.
# Must cap BEFORE numpy/sklearn load (here and inherited by all subprocess steps).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")                       # original pipeline scripts live here
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
PROC = os.path.join(BASE, "data_proc")
OUT = os.path.join(BASE, "outputs")
RUNS = os.path.join(BASE, "runs", "E0")
PY = sys.executable
SEED = 42

sys.path.insert(0, SRC)
_base = importlib.import_module("06_sbert_baselines")   # reuse compute_metrics
compute_metrics = _base.compute_metrics


FORCE = False


def sh(cmd, cwd, logf):
    """run a pipeline step as subprocess, stream to log, raise on failure."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONHASHSEED=str(SEED))
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n$ {' '.join(cmd)}\n")
        lf.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"step failed (rc={r.returncode}): {' '.join(cmd)}  (see {logf})")


def step(sentinel, cmd, cwd, logf, desc=""):
    """run sh() unless the sentinel output already exists (idempotent / resumable)."""
    if (not FORCE) and sentinel and os.path.exists(os.path.join(cwd, sentinel)):
        print(f"  [skip] {desc or sentinel} exists", flush=True)
        return
    sh(cmd, cwd, logf)


def cluster_stats(result_csv, cwd):
    """active_nodes, max_node_pct, noise_pct from a result CSV's 'cluster' column."""
    p = os.path.join(cwd, result_csv)
    if not os.path.exists(p):
        return {}
    c = pd.read_csv(p)["cluster"].values
    n = len(c)
    noise = int((c == -1).sum())
    valid = c[c != -1]
    if len(valid) == 0:
        return {"active_nodes": 0, "max_node_pct": np.nan, "noise_pct": round(100 * noise / n, 2)}
    vc = pd.Series(valid).value_counts()
    return {"active_nodes": int(vc.shape[0]),
            "max_node_pct": round(100 * vc.iloc[0] / len(valid), 2),
            "noise_pct": round(100 * noise / n, 2)}


def read_eval_metrics(csv_path, cwd):
    p = os.path.join(cwd, csv_path)
    if not os.path.exists(p):
        return None
    return pd.read_csv(p).iloc[0].to_dict()


def row(city, model, si, dbi, chi, purity, K, noise_pct, active_nodes, max_node_pct):
    return {"city": city, "model": model, "SI": si, "DBI": dbi, "CHI": chi,
            "Purity": purity, "K": K, "noise_pct": noise_pct,
            "active_nodes": active_nodes, "max_node_pct": max_node_pct, "seed": SEED}


def run_m1_m2(cwd, pol_arr):
    """M1 TF-IDF+KMeans(K=20), M2 TF-IDF+SOM(10x10) — inline."""
    import scipy.sparse as sp
    from sklearn.cluster import KMeans
    from minisom import MiniSom
    X = sp.load_npz(os.path.join(cwd, "tfidf_matrix.npz")).toarray().astype(np.float32)
    out = []
    # M1: KMeans K=20
    t = time.time()
    km = KMeans(n_clusters=20, random_state=SEED, n_init=10, max_iter=300).fit_predict(X)
    m = compute_metrics(X, km, pol_arr)
    vc = pd.Series(km).value_counts()
    out.append(row("", "M1_tfidf_kmeans", m["silhouette"], m["davies_bouldin"], m["calinski_harabasz"],
                   m["purity"], int(vc.shape[0]), 0.0, int(vc.shape[0]), round(100 * vc.iloc[0] / len(km), 2)))
    print(f"  M1 KMeans20: SI={m['silhouette']} Purity={m['purity']} ({time.time()-t:.0f}s)")
    # M2: SOM 10x10
    t = time.time()
    som = MiniSom(10, 10, X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=SEED)
    som.random_weights_init(X)
    som.train_random(X, 10000)
    lbl = np.array([som.winner(x)[0] * 10 + som.winner(x)[1] for x in X])
    m = compute_metrics(X, lbl, pol_arr)
    vc = pd.Series(lbl).value_counts()
    out.append(row("", "M2_tfidf_som", m["silhouette"], m["davies_bouldin"], m["calinski_harabasz"],
                   m["purity"], int(vc.shape[0]), 0.0, int(vc.shape[0]), round(100 * vc.iloc[0] / len(lbl), 2)))
    print(f"  M2 SOM10x10: SI={m['silhouette']} Purity={m['purity']} active={vc.shape[0]} ({time.time()-t:.0f}s)")
    return out


def main():
    global FORCE
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=["nyc", "chicago", "la"])
    ap.add_argument("--joint_epochs", type=int, default=3000)
    ap.add_argument("--force", action="store_true", help="re-run steps even if outputs exist")
    args = ap.parse_args()
    FORCE = args.force
    city, E = args.city, args.joint_epochs
    cwd = os.path.join(RUNS, city)
    os.makedirs(cwd, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(cwd, f"run_E0_{city}.log")
    sample = os.path.join(PROC, f"{city}_sample_20000_seed{SEED}.csv")
    t0 = time.time()
    print(f"=== E0 {city}  (joint_epochs={E}) cwd={cwd} ===", flush=True)

    def D(*a): return [PY, os.path.join(SRC, a[0])] + list(a[1:])

    # 1-3 preprocessing / tfidf / sbert
    print("[1] preprocessing", flush=True)
    step("hotel_preprocessed.csv", D("01_preprocessing.py", "--input", sample, "--output", "hotel_preprocessed.csv"), cwd, log, "preprocess")
    print("[2] tfidf", flush=True)
    step("tfidf_matrix.npz", D("02_tfidf_vectorizer.py", "--input", "hotel_preprocessed.csv"), cwd, log, "tfidf")
    print("[3] sbert", flush=True)
    step("sbert_embeddings_processed.npy", D("03_sbert_embedding.py", "--input", "hotel_preprocessed.csv", "--skip_clean"), cwd, log, "sbert")

    pre = pd.read_csv(os.path.join(cwd, "hotel_preprocessed.csv"))
    # STRING contract: 06_sbert_baselines.compute_metrics maps "positive"/"negative" via
    # pol_map.get(p, 0) — any non-string (e.g. int-cast 0/1) silently becomes constant 0
    # and Purity == 1.0 exactly (M1/M2 defect fixed 2026-08, patch_E0_m1m2_purity.py).
    pol_arr = pre["polarity"].astype(str).values
    _vc = pd.Series(pol_arr).value_counts(normalize=True)
    assert len(_vc) == 2 and _vc.min() > 0.30, f"polarity column invalid: {_vc.to_dict()}"

    rows = []
    # M1 / M2
    print("[M1/M2] tfidf baselines", flush=True)
    rows += run_m1_m2(cwd, pol_arr)

    # M3 tfidf-DASOM
    print("[M3] tfidf DASOM", flush=True)
    step("dasom_tfidf_result.csv", D("04_dasom_v2.py", "--mode", "tfidf", "--input_matrix", "tfidf_matrix.npz",
          "--meta", "hotel_preprocessed.csv", "--gamma", "1.0", "--joint_epochs", str(E)), cwd, log, "M3 train")
    step("dasom_tfidf_evaluation_metrics.csv", D("05_evaluation_v2.py", "--result", "dasom_tfidf_result.csv",
          "--preprocessed", "hotel_preprocessed.csv", "--input_matrix", "tfidf_matrix.npz"), cwd, log, "M3 eval")

    # M4 / M5 / M6 sbert-DASOM variants
    for tag, extra, prefix in [("M4 -Denoise", ["--no_denoise"], "dasom_sbert_noDenoise"),
                               ("M5 -Attention", ["--no_attention"], "dasom_sbert_noAttn"),
                               ("M6 Full", [], "dasom_sbert")]:
        print(f"[{tag}]", flush=True)
        step(f"{prefix}_result.csv", D("04_dasom_v2.py", "--mode", "sbert", "--input_emb", "sbert_embeddings_processed.npy",
              "--gamma", "1.0", "--joint_epochs", str(E)) + extra, cwd, log, f"{tag} train")
        ev = ["05_evaluation_v2.py", "--result", f"{prefix}_result.csv",
              "--preprocessed", "hotel_preprocessed.csv", "--input_emb", "sbert_embeddings_processed.npy"]
        if prefix == "dasom_sbert":   # M6 -> polarity merge forced 5+5
            ev += ["--attn", "dasom_sbert_attention_weights.npy", "--optimal_k", "10"]
        step(f"{prefix}_evaluation_metrics.csv", D(*ev), cwd, log, f"{tag} eval")

    # M7/M8/M9 baselines
    print("[M7/M8/M9] sbert baselines", flush=True)
    step("sbert_baseline_metrics.csv", D("06_sbert_baselines.py", "--set_dir", "."), cwd, log, "baselines")

    # ── aggregate ──
    print("[aggregate]", flush=True)
    dasom_map = {"M3_tfidf_dasom": ("dasom_tfidf", "dasom_tfidf_result.csv"),
                 "M4_sbert_noDenoise": ("dasom_sbert_noDenoise", "dasom_sbert_noDenoise_result.csv"),
                 "M5_sbert_noAttn": ("dasom_sbert_noAttn", "dasom_sbert_noAttn_result.csv"),
                 "M6_sbert_full": ("dasom_sbert", "dasom_sbert_result.csv")}
    for model, (prefix, rescsv) in dasom_map.items():
        m = read_eval_metrics(f"{prefix}_evaluation_metrics.csv", cwd)
        cs = cluster_stats(rescsv, cwd)
        if m:
            rows.append(row("", model, m.get("silhouette"), m.get("davies_bouldin"),
                            m.get("calinski_harabasz"), m.get("purity"),
                            m.get("n_active_clusters", cs.get("active_nodes")),
                            cs.get("noise_pct", 0.0), cs.get("active_nodes"), cs.get("max_node_pct")))
    # M6-PM
    pm = read_eval_metrics("dasom_sbert_merged_evaluation_metrics.csv", cwd)
    if pm:
        cs = cluster_stats("dasom_sbert_polarity_merged_result.csv", cwd)
        rows.append(row("", "M6PM_polarity_merged", pm.get("silhouette"), pm.get("davies_bouldin"),
                        pm.get("calinski_harabasz"), pm.get("purity"), pm.get("total_K"),
                        0.0, cs.get("active_nodes"), cs.get("max_node_pct")))
    # M7/M8/M9
    bl = os.path.join(cwd, "sbert_baseline_metrics.csv")
    if os.path.exists(bl):
        for _, r in pd.read_csv(bl).iterrows():
            nval = r.get("n_valid", np.nan); nnoise = r.get("n_noise", 0)
            tot = (nval + nnoise) if pd.notna(nval) else np.nan
            rows.append(row("", str(r["model"]), r.get("silhouette"), r.get("davies_bouldin"),
                            r.get("calinski_harabasz"), r.get("purity"), r.get("n_clusters"),
                            round(100 * nnoise / tot, 2) if pd.notna(tot) and tot else 0.0,
                            r.get("n_clusters"), np.nan))

    for r in rows:
        r["city"] = city
    df = pd.DataFrame(rows)
    df["joint_epochs"] = E
    # append/replace this city's rows in the master E0 csv
    master = os.path.join(OUT, "E0_main_metrics.csv")
    if os.path.exists(master):
        prev = pd.read_csv(master)
        prev = prev[prev["city"] != city]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(master, index=False, encoding="utf-8")
    print(f"\n[DONE] E0 {city} in {time.time()-t0:.0f}s -> {master}")
    print(df[df.city == city][["model", "SI", "DBI", "CHI", "Purity", "K", "active_nodes", "max_node_pct", "noise_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
