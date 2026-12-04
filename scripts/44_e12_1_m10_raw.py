"""
44_e12_1_m10_raw.py  —  E12-1 steps 4-6, M10 part (R3-1: raw vs lemmatised input)
===================================================================================
For every analysis set (seed42 = E0 primary set; seed0..19 = E3 resample sets; 3 cities = 63 sets), on the SAME reviews:
  raw   : M10 (E11/T6-1 protocol via 26.fit_m10) on the L2-normalised raw-text SBERT embeddings
          (runs/E12/E12_1/<city>/<set>/sbert_raw.npy from 41)
  lemma : the same protocol on the lemmatised embeddings (E0/E3 sbert_embeddings_processed.npy).  The spec asked to
          copy lemma rows from E0/E11; they are RECOMPUTED here so both arms share one code path and are then
          verified against E11_M10_seeded.csv / E11_M10_primary_seed.csv (M10_km: PM purity and TE equal to 1e-4);
          the `source` column records the regression outcome per row.
  per arm: polarity merge 5+5 (05), Purity/SI/DBI/CHI (06, fair space = that arm's own input embedding), stage-1
           diagnostics, TE/QE (8-neighbour), c-TF-IDF on LEMMATISED tokens -> theme_jaccard (Hungarian vs E0 M6PM),
           ARI(raw, lemma) at node and merged level; M10-raw partitions saved next to the embeddings.
  stats : paired raw-lemma differences per (city, seed): Wilcoxon, Cohen d_z, bootstrap CI; per city and pooled.
Outputs: outputs/E12/E12_1_metrics.csv (model=M10 rows; 45 appends AF/M6PM), outputs/E12/E12_1_stats.csv
Usage: python 44_e12_1_m10_raw.py [--smoke] [--stats_only]
"""
import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()
from sklearn.metrics import adjusted_rand_score

SETS = ["seed42"] + [f"seed{s}" for s in range(20)]
R1 = os.path.join(C.RUNS, "E12_1")
OUT = C.OUT
CITIES = list(C.CITIES)
SMOKE = "--smoke" in sys.argv
if SMOKE:
    SETS, CITIES = ["seed42", "seed0"], ["nyc"]
    OUT = os.path.join(C.BASE, "runs", "E12smoke"); os.makedirs(OUT, exist_ok=True)
METRICS = os.path.join(OUT, "E12_1_metrics.csv")
STATS = os.path.join(OUT, "E12_1_stats.csv")
METRIC_COLS = ["purity", "SI", "DBI", "CHI", "theme_jaccard", "TE", "QE"]
KEY = ["city", "model", "seed", "set", "input"]


def m10_arm(X, meta, city, seed):
    Xn = C.unit_rows(X)
    lab, W, fsec = C.fit_m10(Xn, seed)
    pol_str = meta["polarity"].values
    pol_int = (pol_str == "positive").astype(int)
    pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
    m = C.m06.compute_metrics(X, pm, pol_str)
    te, qe = C.topo_qe(Xn, W)
    tj, _ = C.theme_jaccard(meta, pm, city)
    row = {"purity": m["purity"], "SI": m["silhouette"], "DBI": m["davies_bouldin"], "CHI": m["calinski_harabasz"],
           "n_clusters": m["n_clusters"], **C.stage1_diag(lab), "TE": te, "QE": qe, "fit_sec": fsec, "theme_jaccard": tj}
    return row, lab, pm


def compute_stats(df):
    rows = []
    for model in sorted(df.model.unique()):
        d = df[df.model == model]
        raw = d[d.input == "raw"].set_index(["city", "seed"])
        lem = d[d.input == "lemma"].set_index(["city", "seed"])
        common = raw.index.intersection(lem.index)
        raw, lem = raw.loc[common], lem.loc[common]
        for scope in C.CITIES + ["pooled"]:
            sel = common if scope == "pooled" else [i for i in common if i[0] == scope]
            if len(sel) < 2:
                continue
            for met in METRIC_COLS:
                a, b = raw.loc[sel, met].values, lem.loc[sel, met].values
                ok = ~(np.isnan(a) | np.isnan(b))
                if ok.sum() < 2:
                    continue
                s = C.paired_stats(a[ok], b[ok])
                rows.append({"model": model, "scope": scope, "metric": met, "n": s["n"], "mean_raw": s["mean_a"],
                             "mean_lemma": s["mean_b"], "mean_diff_raw_minus_lemma": s["mean_diff"], "sd_diff": s["sd_diff"],
                             "d_z": s["d_z"], "wilcoxon_p": s["wilcoxon_p"], "wilcoxon_method": s["wilcoxon_method"],
                             "wilcoxon_p_exact": s["wilcoxon_p_exact"], "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"]})
            # The M6PM lemma arm at seed 42 IS the E0 primary run that defines the theme_jaccard reference (J = 1.0 by
            # construction) -> also report the theme contrast with the self-referencing seed(s) removed.
            lem_tj = lem.loc[sel, "theme_jaccard"].values.astype(float)
            selfref = np.isclose(lem_tj, 1.0)
            if selfref.any() and int((~selfref).sum()) >= 2:
                a = raw.loc[sel, "theme_jaccard"].values.astype(float)[~selfref]
                s = C.paired_stats(a, lem_tj[~selfref])
                rows.append({"model": model, "scope": scope, "metric": "theme_jaccard_excl_selfref", "n": s["n"],
                             "mean_raw": s["mean_a"], "mean_lemma": s["mean_b"], "mean_diff_raw_minus_lemma": s["mean_diff"],
                             "sd_diff": s["sd_diff"], "d_z": s["d_z"], "wilcoxon_p": s["wilcoxon_p"],
                             "wilcoxon_method": s["wilcoxon_method"], "wilcoxon_p_exact": s["wilcoxon_p_exact"],
                             "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"]})
            for met in ("ari_raw_vs_lemma_node", "ari_raw_vs_lemma_merged"):
                v = raw.loc[sel, met].values.astype(float)
                rows.append({"model": model, "scope": scope, "metric": met, "n": int(len(v)), "mean_raw": round(float(v.mean()), 4),
                             "sd_diff": round(float(v.std(ddof=1)), 4), "ci95_lo": round(float(np.percentile(v, 2.5)), 4),
                             "ci95_hi": round(float(np.percentile(v, 97.5)), 4)})
    return pd.DataFrame(rows)


def main():
    if "--stats_only" in sys.argv:
        df = pd.read_csv(METRICS, encoding="utf-8")
        st = compute_stats(df); st.to_csv(STATS, index=False, encoding="utf-8")
        print(st[(st.scope == "pooled")].to_string(index=False)); return
    e11s = pd.read_csv(os.path.join(C.BASE, "outputs", "E11_M10_seeded.csv"), encoding="utf-8")
    e11p = pd.read_csv(os.path.join(C.BASE, "outputs", "E11_M10_primary_seed.csv"), encoding="utf-8")
    done = set()
    if os.path.exists(METRICS):
        old = pd.read_csv(METRICS, encoding="utf-8")
        done = set(old[old.model == "M10"][["city", "set"]].astype(str).agg("|".join, axis=1))
    n_reg_fail = 0
    for city in CITIES:
        for tag in SETS:
            if f"{city}|{tag}" in done:
                continue
            seed = 42 if tag == "seed42" else int(tag[4:])
            meta, X_lem = C.load_set(city, tag)
            X_raw = np.load(os.path.join(R1, city, tag, "sbert_raw.npy")).astype(np.float32)
            assert len(X_raw) == len(meta), f"{city}/{tag}: raw {len(X_raw)} vs meta {len(meta)}"
            r_raw, lab_r, pm_r = m10_arm(X_raw, meta, city, seed)
            r_lem, lab_l, pm_l = m10_arm(X_lem, meta, city, seed)
            ref = (e11p if tag == "seed42" else e11s)
            ref = ref[(ref.city == city) & (ref.seed == seed) & (ref.condition == "M10_km")]
            pm_ref = float(ref[ref.stage == "PM"].purity.iloc[0])
            te_ref = float(ref[ref.stage == "stage1"].topographic_error.iloc[0])
            reg_ok = abs(pm_ref - r_lem["purity"]) < 1e-4 and abs(te_ref - r_lem["TE"]) < 1e-4
            if not reg_ok:
                n_reg_fail += 1
                C.log(f"[E12-1] WARNING lemma-arm regression mismatch {city} {tag}: PM purity {r_lem['purity']} vs E11 {pm_ref}; "
                      f"TE {r_lem['TE']} vs {te_ref}")
            common = {"city": city, "model": "M10", "seed": seed, "set": tag, "n": len(meta),
                      "ari_raw_vs_lemma_node": round(adjusted_rand_score(lab_r, lab_l), 4),
                      "ari_raw_vs_lemma_merged": round(adjusted_rand_score(pm_r, pm_l), 4)}
            rows = [{**common, "input": "raw", "source": "E12-1 run (44) on sbert_raw.npy", **r_raw},
                    {**common, "input": "lemma", "source": f"recomputed (44); E11_M10 regression {'PASS' if reg_ok else 'FAIL'}", **r_lem}]
            if not SMOKE:
                np.save(os.path.join(R1, city, tag, "m10_raw_labels.npy"), lab_r)
                np.save(os.path.join(R1, city, tag, "m10_raw_merged.npy"), pm_r)
            C.append_csv(METRICS, pd.DataFrame(rows), KEY)
            print(f"  [{city} {tag}] purity raw {r_raw['purity']:.4f} / lemma {r_lem['purity']:.4f}  "
                  f"themeJ {r_raw['theme_jaccard']:.3f}/{r_lem['theme_jaccard']:.3f}  ARI node {common['ari_raw_vs_lemma_node']:.3f} "
                  f"merged {common['ari_raw_vs_lemma_merged']:.3f}  reg={'ok' if reg_ok else 'MISMATCH'}", flush=True)
    df = pd.read_csv(METRICS, encoding="utf-8")
    st = compute_stats(df)
    if os.path.exists(STATS):
        old = pd.read_csv(STATS, encoding="utf-8"); old = old[~old.model.isin(st.model.unique())]
        st = pd.concat([old, st], ignore_index=True)
    st.to_csv(STATS, index=False, encoding="utf-8")
    m10 = df[df.model == "M10"]
    if not SMOKE:
        C.log(f"[E12-1] M10 raw-vs-lemma DONE: {len(m10) // 2} sets x 2 arms -> E12_1_metrics.csv; "
              f"lemma-arm E11 regression failures: {n_reg_fail}; stats -> E12_1_stats.csv")
    print(st[(st.scope == "pooled") & (st.model == "M10")].to_string(index=False))
    print("[DONE] E12-1 M10")


if __name__ == "__main__":
    main()
