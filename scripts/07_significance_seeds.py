import os
"""
07_significance_seeds.py  —  E3 (reviewer R3-M5 / spec B5)
==========================================================
20-seed x 3-city paired significance test: M6-PM (SBERT-DASOM + polarity merge 5+5)
vs M7 (SBERT + K-means K=10) on the SAME per-seed data.

Per (city, seed s):
  1. stratified resample 20k (10k pos + 10k neg, natural star ratio) from the city POOL with seed s
  2. 01_preprocessing (spaCy)  ->  03_sbert (all-MiniLM-L6-v2)
  3. 04_dasom_v2 --mode sbert --gamma 1.0 --seed s   (3000 epochs, full determinism)
  4. polarity-aware merge (k_pos=5, k_neg=5) on the trained SOM  ->  M6-PM labels
  5. M7 = KMeans(n_clusters=10, random_state=s) on the SAME embeddings
  6. metrics for both in the SAME raw-SBERT space (fair protocol; SI on the same fixed
     10k subsample) + native z_som-space metrics for M6-PM; Purity is space-independent (PRIMARY).
  7. save per-seed artifacts for E6/E5: alpha_mean.npy (384,), som_weights.npy (100x384)
     -> models/E3/{city}/seed{s}/   (full attention_weights stays in the run dir)

Outputs:
  outputs/E3_seed_metrics.csv   long format: city, seed, model, purity, SI_fair, DBI_fair,
                                CHI_fair, SI_native, n_active_stage1, max_node_pct_stage1, ...
  outputs/E3_significance.csv   Wilcoxon signed-rank + paired t + Cohen's d + bootstrap 95% CI,
                                pooled and per-city (Bonferroni x3), + MixedLM (city random intercept)

Resumable: a (city, seed) pair found in E3_seed_metrics.csv is skipped; pipeline steps skip on
existing outputs. Honesty note: per-seed samples within a city OVERLAP by construction
(neg pools ~19-31k < 20x10k); this is standard resampling, documented in the analysis output.

Usage:
  python 07_significance_seeds.py                                    # full: 3 cities x seeds 0-19
  python 07_significance_seeds.py --cities chicago --seeds 0 --joint_epochs 30 --tag E3smoke
  python 07_significance_seeds.py --analyze                          # stats only, from existing CSV
"""
import argparse, importlib, json, os, subprocess, sys, time, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
RAW = os.environ.get("SBERTDASOM_DATA", "./data_raw")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
SCRIPTS = os.path.join(BASE, "scripts")
PROC = os.path.join(BASE, "data_proc")
OUT = os.path.join(BASE, "outputs")
MODELS = os.path.join(BASE, "models", "E3")
PY = sys.executable
CITIES = ["nyc", "chicago", "la"]

sys.path.insert(0, SRC)
sys.path.insert(0, SCRIPTS)
_b00 = importlib.import_module("00_build_city_dataset")   # robust_read, detect_english_mask, stratified_sample, CITY_FILES
_b06 = importlib.import_module("06_sbert_baselines")      # compute_metrics (SI cosine on fixed 10k subsample)
_e05 = importlib.import_module("05_evaluation_v2")        # load_som_weights, compute_z_som, polarity_aware_merge

_POOL_CACHE = {}


def sh(cmd, cwd, logf):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n$ {' '.join(cmd)}\n"); lf.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"step failed (rc={r.returncode}): {' '.join(cmd)}  (see {logf})")


def step(sentinel, cmd, cwd, logf):
    if sentinel and os.path.exists(os.path.join(cwd, sentinel)):
        return
    sh(cmd, cwd, logf)


def build_pool(city):
    """One-time per-city filtered pool (= builder steps without sampling). Cached on disk."""
    pool_csv = os.path.join(PROC, f"{city}_pool.csv")
    if os.path.exists(pool_csv):
        return pool_csv
    print(f"[pool] building {city} pool (one-time; NYC needs langdetect ~13min)...", flush=True)
    import ftfy
    df = pd.concat([_b00.robust_read(os.path.join(RAW, f)) for f in _b00.CITY_FILES[city]], ignore_index=True)
    df = df.rename(columns={"score": "rating", "published_at_datetime": "datetime"})
    df = df[[c for c in ["text", "rating", "datetime", "lang"] if c in df.columns]].copy()
    df["text"] = df["text"].astype(str).map(lambda s: ftfy.fix_text(s).strip())
    df = df[~df["text"].isin(["", "nan", "None"])]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df[df["rating"].notna()].copy(); df["rating"] = df["rating"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["word_count"] = df["text"].str.split().map(len)
    df = df[df["word_count"] >= 4].reset_index(drop=True)
    if "lang" in df.columns:
        df = df[df["lang"] == "en"].reset_index(drop=True)
    else:
        mask = _b00.detect_english_mask(df["text"].tolist(), seed=0)
        df = df[mask].reset_index(drop=True)
    df = df[df["rating"] != 3].copy()
    df["polarity"] = np.where(df["rating"] >= 4, "positive", "negative")
    if "datetime" not in df.columns:
        df["datetime"] = ""
    df = df[["datetime", "rating", "polarity", "text", "word_count"]]
    df.to_csv(pool_csv, index=False, encoding="utf-8")
    print(f"[pool] {city}: {len(df):,} rows (pos={int((df.polarity=='positive').sum()):,} "
          f"neg={int((df.polarity=='negative').sum()):,}) -> {pool_csv}", flush=True)
    return pool_csv


def get_pool(city):
    if city not in _POOL_CACHE:
        _POOL_CACHE[city] = pd.read_csv(build_pool(city), encoding="utf-8")
    return _POOL_CACHE[city]


def metrics_row(city, seed, model, m, extra=None):
    r = {"city": city, "seed": seed, "model": model,
         "purity": m.get("purity"), "SI_fair": m.get("silhouette"),
         "DBI_fair": m.get("davies_bouldin"), "CHI_fair": m.get("calinski_harabasz"),
         "n_clusters": m.get("n_clusters")}
    if extra:
        r.update(extra)
    return r


def run_pair(city, seed, joint_epochs, tag):
    wd = os.path.join(BASE, "runs", tag, city, f"seed{seed}")
    os.makedirs(wd, exist_ok=True)
    log = os.path.join(wd, "run.log")
    t0 = time.time()

    # 1) per-seed stratified resample from pool
    sample_csv = os.path.join(wd, "sample_20000.csv")
    if not os.path.exists(sample_csv):
        pool = get_pool(city)
        pos = _b00.stratified_sample(pool[pool.polarity == "positive"], 10000, seed)
        neg = _b00.stratified_sample(pool[pool.polarity == "negative"], 10000, seed)
        out = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        out.to_csv(sample_csv, index=False, encoding="utf-8")

    # 2-3) preprocessing -> embeddings -> DASOM (full determinism via --seed)
    step("hotel_preprocessed.csv",
         [PY, os.path.join(SRC, "01_preprocessing.py"), "--input", sample_csv, "--output", "hotel_preprocessed.csv"], wd, log)
    step("sbert_embeddings_processed.npy",
         [PY, os.path.join(SRC, "03_sbert_embedding.py"), "--input", "hotel_preprocessed.csv", "--skip_clean"], wd, log)
    step("dasom_sbert_result.csv",
         [PY, os.path.join(SRC, "04_dasom_v2.py"), "--mode", "sbert",
          "--input_emb", "sbert_embeddings_processed.npy", "--meta", "hotel_preprocessed.csv",
          "--gamma", "1.0", "--joint_epochs", str(joint_epochs), "--seed", str(seed)], wd, log)

    # 4-6) evaluate M6-PM and M7 on the same data
    emb = np.load(os.path.join(wd, "sbert_embeddings_processed.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(wd, "hotel_preprocessed.csv"), encoding="utf-8")
    pol_str = meta["polarity"].values                                  # STRING — contract of compute_metrics()
    pol_int = (meta["polarity"] == "positive").astype(int).values      # INT 0/1 — contract of polarity_aware_merge()
    labels = np.load(os.path.join(wd, "dasom_sbert_cluster_labels.npy"))
    attn = np.load(os.path.join(wd, "dasom_sbert_attention_weights.npy")).astype(np.float32)
    som_w = _e05.load_som_weights(os.path.join(wd, "dasom_sbert_model.pt"))

    merged, pos_nodes, neg_nodes = _e05.polarity_aware_merge(som_w, labels, pol_int, k_pos=5, k_neg=5)
    z_som = _e05.compute_z_som(emb, attn)

    # stage-1 collapse diagnostics
    vc = pd.Series(labels).value_counts()
    stage1 = {"n_active_stage1": int(vc.shape[0]), "max_node_pct_stage1": round(100 * vc.iloc[0] / len(labels), 2)}

    m_pm_fair = _b06.compute_metrics(emb, merged, pol_str)
    m_pm_native = _b06.compute_metrics(z_som, merged, pol_str)
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=10, random_state=seed, n_init=10, max_iter=300).fit_predict(emb)
    m_m7 = _b06.compute_metrics(emb, km, pol_str)

    # 7) artifacts for E6 (attention stability) / E5 (merge comparison)
    mdir = os.path.join(MODELS, city, f"seed{seed}")
    os.makedirs(mdir, exist_ok=True)
    np.save(os.path.join(mdir, "alpha_mean.npy"), attn.mean(axis=0))
    np.save(os.path.join(mdir, "som_weights.npy"), som_w)
    np.save(os.path.join(mdir, "stage1_labels.npy"), labels)
    np.save(os.path.join(mdir, "pol_int.npy"), pol_int)

    rows = [
        metrics_row(city, seed, "M6PM", m_pm_fair,
                    {"SI_native": m_pm_native.get("silhouette"), "n_samples": len(emb),
                     "n_pos_nodes": len(pos_nodes), "n_neg_nodes": len(neg_nodes),
                     "elapsed_sec": round(time.time() - t0, 1), **stage1}),
        metrics_row(city, seed, "M7", m_m7, {"n_samples": len(emb)}),
    ]
    return rows


def out_csv(tag):
    suffix = "" if tag == "E3" else f"_{tag}"
    return os.path.join(OUT, f"E3_seed_metrics{suffix}.csv"), os.path.join(OUT, f"E3_significance{suffix}.csv")


def append_rows(rows, csv_path):
    df = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    tmp = csv_path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)   # atomic: a crash mid-write cannot truncate the master CSV


def analyze(metrics_csv, sig_csv):
    from scipy.stats import wilcoxon, ttest_rel
    df = pd.read_csv(metrics_csv)
    piv = df.pivot_table(index=["city", "seed"], columns="model", values="purity").dropna()
    if len(piv) == 0:
        print("[analyze] no complete (city,seed) pairs yet"); return
    piv["diff"] = piv["M6PM"] - piv["M7"]

    def stats_block(d, label):
        d = np.asarray(d, dtype=float)
        n = len(d)
        if n < 5:
            return {"scope": label, "n_pairs": n, "note": "n<5 — too few pairs for tests"}
        w_stat, w_p = wilcoxon(d) if np.any(d != 0) else (np.nan, 1.0)
        t_stat, t_p = ttest_rel(d, np.zeros_like(d))
        sd = d.std(ddof=1)
        cohen_d = d.mean() / sd if sd > 0 else np.nan
        rng = np.random.RandomState(42)
        boots = np.array([rng.choice(d, size=n, replace=True).mean() for _ in range(10000)])
        return {"scope": label, "n_pairs": n,
                "mean_diff": round(float(d.mean()), 5), "median_diff": round(float(np.median(d)), 5),
                "sd_diff": round(float(sd), 5), "cohen_d_paired": round(float(cohen_d), 3),
                "wilcoxon_p": float(w_p), "paired_t_p": float(t_p),
                "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
                "ci95_hi": round(float(np.percentile(boots, 97.5)), 5)}

    out = [stats_block(piv["diff"].values, "pooled_all_cities")]
    cities_present = sorted(piv.index.get_level_values("city").unique())
    for c in cities_present:
        b = stats_block(piv.loc[c, "diff"].values, f"city:{c}")
        if "wilcoxon_p" in b:
            b["wilcoxon_p_bonf_x3"] = min(1.0, b["wilcoxon_p"] * 3)
        out.append(b)

    # mixed-effects: purity_diff ~ 1 with city random intercept (addresses pooling/independence critique)
    if len(cities_present) >= 2:
        try:
            import statsmodels.formula.api as smf
            mdat = piv.reset_index()[["city", "diff"]]
            mfit = smf.mixedlm("diff ~ 1", mdat, groups="city").fit(reml=True)
            out.append({"scope": "mixedlm_city_random_intercept", "n_pairs": len(mdat),
                        "mean_diff": round(float(mfit.params["Intercept"]), 5),
                        "wilcoxon_p": np.nan, "paired_t_p": float(mfit.pvalues["Intercept"]),
                        "note": "MixedLM intercept p; city as random effect"})
        except Exception as e:
            out.append({"scope": "mixedlm_city_random_intercept", "note": f"failed: {e}"})

    res = pd.DataFrame(out)
    res.to_csv(sig_csv, index=False, encoding="utf-8")
    print("\n=== E3 SIGNIFICANCE (M6-PM purity - M7 purity) ===")
    print(res.to_string(index=False))
    print("\nNOTE: per-seed samples within a city overlap by construction (finite pools); "
          "seeds vary sampling + all model RNG. Documented per Truth Protocol.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=CITIES, choices=CITIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--joint_epochs", type=int, default=3000)
    ap.add_argument("--tag", default="E3")
    ap.add_argument("--analyze", action="store_true", help="run significance analysis only")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    metrics_csv, sig_csv = out_csv(args.tag)

    if args.analyze:
        analyze(metrics_csv, sig_csv)
        return

    done = set()
    if os.path.exists(metrics_csv):
        prev = pd.read_csv(metrics_csv)
        cnt = prev.groupby(["city", "seed"])["model"].nunique()
        done = set(cnt[cnt >= 2].index)

    total = len(args.seeds) * len(args.cities)
    k = 0
    for s in args.seeds:
        for city in args.cities:
            k += 1
            if (city, s) in done:
                print(f"[{k}/{total}] skip {city} seed{s} (done)", flush=True)
                continue
            print(f"[{k}/{total}] {city} seed{s} ...", flush=True)
            t0 = time.time()
            rows = run_pair(city, s, args.joint_epochs, args.tag)
            append_rows(rows, metrics_csv)
            pm = rows[0]["purity"]; m7 = rows[1]["purity"]
            print(f"    M6PM purity={pm}  M7 purity={m7}  diff={pm-m7:+.4f}  ({time.time()-t0:.0f}s)", flush=True)

    analyze(metrics_csv, sig_csv)
    print("\n########## E3 COMPLETE ##########")


if __name__ == "__main__":
    main()
