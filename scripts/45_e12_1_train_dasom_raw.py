"""
45_e12_1_train_dasom_raw.py  —  E12-1 steps 4-5, AF and M6PM arms (GPU)  (R3-1: raw vs lemmatised input)
=========================================================================================================
Seeds (default 42, 0, 1, 2, 3 — the no-regret subset of any seed plan; U3: AF 2,240 s / M6PM 2,918 s per run):
  seed42 -> E0 primary set, seed s -> E3 resample set s; the model init seed is the set's seed (as in E3/E9).
raw arm   : 04_dasom_v2.py --mode sbert --input_emb <set>/sbert_raw.npy (from 41) --meta <set>/hotel_preprocessed.csv
            --gamma 1.0 --joint_epochs 3000 --seed s [--uniform_alpha]   ->  runs/E12/E12_1/<city>/<set>/<model>/
lemma arm : archived artifacts, no retraining —
            M6PM: runs/E0/<city> (seed42), runs/E3/<city>/seed<s> (0-3);  AF: runs/E12/U3/<city>/seed42/AF (seed42),
            runs/E9/<city>/seed<s>/no_attention_uniform_l2 (0-3).  Stage-1 purity is checked against E9_clean_attention.csv
            (variants full / no_attention_uniform_l2) and the outcome recorded in `source` (non-blocking).
Per arm   : polarity merge 5+5 (05), Purity/SI/DBI/CHI (06; fair space = that arm's input embedding), stage-1 diagnostics,
            TE/QE on (context vectors z, SOM prototypes) with the 8-neighbour rule, c-TF-IDF on LEMMATISED tokens ->
            theme_jaccard (Hungarian vs E0 primary M6PM), ARI(raw, lemma) at node and merged level.
Outputs   : appends outputs/E12/E12_1_metrics.csv (key city,model,seed,set,input), E12_runtime.csv (train wall-clock),
            recomputes E12_1_stats.csv via 44.compute_stats; log lines in E12_run_log.md.  Resumable.
Usage     : python 45_e12_1_train_dasom_raw.py [--models AF M6PM] [--seeds 42 0 1 2 3] [--smoke]
"""
import os, sys, time, argparse, subprocess
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()
import torch
from sklearn.metrics import adjusted_rand_score

R1 = os.path.join(C.RUNS, "E12_1")
PY = sys.executable
DEV = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
PREFIX = {"M6PM": "dasom_sbert", "AF": "dasom_sbert_uniAlpha"}
FLAGS = {"M6PM": [], "AF": ["--uniform_alpha"]}
E9_VARIANT = {"M6PM": "full", "AF": "no_attention_uniform_l2"}
KEY = ["city", "model", "seed", "set", "input"]


def lemma_dir(model, city, tag):
    if model == "M6PM":
        return os.path.join(C.E0R, city) if tag == "seed42" else os.path.join(C.E3R, city, tag)
    return os.path.join(C.RUNS, "U3", city, "seed42", "AF") if tag == "seed42" \
        else os.path.join(C.BASE, "runs", "E9", city, tag, "no_attention_uniform_l2")


def wait_for_raw(path, n_expected, max_h=8):
    t0 = time.time()
    while True:
        if os.path.exists(path):
            try:
                X = np.load(path)
                if len(X) == n_expected:
                    return X.astype(np.float32)
            except Exception:
                pass
        if time.time() - t0 > max_h * 3600:
            raise RuntimeError(f"timeout waiting for {path}")
        time.sleep(60)


def evaluate_arm(X_in, meta, city, lab, W, Z):
    pol_str = meta["polarity"].values
    pol_int = (pol_str == "positive").astype(int)
    pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
    m = C.m06.compute_metrics(X_in, pm, pol_str)
    te, qe = C.topo_qe(Z, W)
    tj, _ = C.theme_jaccard(meta, pm, city)
    row = {"purity": m["purity"], "SI": m["silhouette"], "DBI": m["davies_bouldin"], "CHI": m["calinski_harabasz"],
           "n_clusters": m["n_clusters"], **C.stage1_diag(lab), "stage1_purity": C.purity(lab, pol_str),
           "TE": te, "QE": qe, "theme_jaccard": tj}
    return row, pm


def load_arm(d, prefix):
    lab = np.load(os.path.join(d, f"{prefix}_cluster_labels.npy"))
    W = C.m05.load_som_weights(os.path.join(d, f"{prefix}_model.pt"))
    Z = np.load(os.path.join(d, f"{prefix}_context_vectors.npy")).astype(np.float32)
    return lab, W, Z


def train_raw(model, city, tag, seed, wd, p_raw, p_meta, epochs):
    prefix = PREFIX[model]
    if os.path.exists(os.path.join(wd, f"{prefix}_cluster_labels.npy")):
        return None
    os.makedirs(wd, exist_ok=True)
    cmd = [PY, os.path.join(C.SRC, "04_dasom_v2.py"), "--mode", "sbert", "--input_emb", p_raw, "--meta", p_meta,
           "--gamma", "1.0", "--joint_epochs", str(epochs), "--seed", str(seed)] + FLAGS[model]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(os.path.join(wd, "run.log"), "a", encoding="utf-8") as lf:
        r = subprocess.run(cmd, cwd=wd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    sec = round(time.time() - t0, 1)
    if r.returncode != 0:
        C.log(f"[E12-1] {model} {city} {tag} raw training FAILED rc={r.returncode} after {sec}s (see {wd}\\run.log)")
        raise RuntimeError(f"{model} {city} {tag} failed")
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["AF", "M6PM"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT = C.OUT; epochs = 3000; cities = C.CITIES
    if args.smoke:
        OUT = os.path.join(C.BASE, "runs", "E12smoke"); os.makedirs(OUT, exist_ok=True)
        epochs, cities, args.seeds = 2, ["nyc"], [42]
    METRICS = os.path.join(OUT, "E12_1_metrics.csv")
    RT = os.path.join(OUT, "E12_runtime.csv")
    e9 = pd.read_csv(os.path.join(C.BASE, "outputs", "E9_clean_attention.csv"), encoding="utf-8")
    done = set()
    if os.path.exists(METRICS):
        old = pd.read_csv(METRICS, encoding="utf-8")
        done = set(old[old.input == "raw"][["city", "model", "set"]].astype(str).agg("|".join, axis=1))
    C.log(f"[E12-1] 45 start: models {args.models} seeds {args.seeds} epochs {epochs} device {DEV}" + (" (SMOKE)" if args.smoke else ""))
    for model in args.models:
        for city in cities:
            for seed in args.seeds:
                tag = f"seed{seed}"
                if f"{city}|{model}|{tag}" in done:
                    continue
                meta, X_lem = C.load_set(city, tag)
                p_meta = os.path.join(C.set_dir(city, tag), "hotel_preprocessed.csv")
                p_raw = os.path.join(R1, city, tag, "sbert_raw.npy")
                X_raw = wait_for_raw(p_raw, len(meta))
                wd = os.path.join(C.BASE, "runs", "E12smoke", "E12_1", city, tag, model) if args.smoke \
                    else os.path.join(R1, city, tag, model)
                sec = train_raw(model, city, tag, seed, wd, p_raw, p_meta, epochs)
                lab_r, W_r, Z_r = load_arm(wd, PREFIX[model])
                r_raw, pm_r = evaluate_arm(X_raw, meta, city, lab_r, W_r, Z_r)
                np.save(os.path.join(wd, f"{PREFIX[model]}_merged_labels.npy"), pm_r)
                # lemma arm from archived artifacts
                ld = lemma_dir(model, city, tag)
                lab_l, W_l, Z_l = load_arm(ld, PREFIX[model])
                assert len(lab_l) == len(meta), f"{model} {city} {tag}: lemma artifacts {len(lab_l)} vs meta {len(meta)}"
                r_lem, pm_l = evaluate_arm(X_lem, meta, city, lab_l, W_l, Z_l)
                ref = e9[(e9.city == city) & (e9.variant == E9_VARIANT[model]) & (e9.seed == seed)]
                if len(ref):
                    reg = "PASS" if abs(float(ref.Purity.iloc[0]) - r_lem["stage1_purity"]) < 1e-3 else \
                        f"FAIL ({r_lem['stage1_purity']} vs E9 {float(ref.Purity.iloc[0])})"
                    if reg != "PASS":
                        C.log(f"[E12-1] WARNING lemma-arm regression {model} {city} {tag}: {reg}")
                else:
                    reg = "n/a (no E9 row)"
                common = {"city": city, "model": model, "seed": seed, "set": tag, "n": len(meta),
                          "ari_raw_vs_lemma_node": round(adjusted_rand_score(lab_r, lab_l), 4),
                          "ari_raw_vs_lemma_merged": round(adjusted_rand_score(pm_r, pm_l), 4)}
                rows = [{**common, "input": "raw", "source": f"E12-1 run (45) {epochs} ep on sbert_raw.npy", "fit_sec": sec, **r_raw},
                        {**common, "input": "lemma", "source": f"archived {os.path.relpath(ld, C.BASE)}; E9 stage-1 regression {reg}",
                         "fit_sec": np.nan, **r_lem}]
                C.append_csv(METRICS, pd.DataFrame(rows), KEY)
                if sec is not None:
                    C.append_csv(RT, pd.DataFrame([{"model": model, "city": city, "seed": seed, "stage": f"train_{epochs}ep_raw",
                                                    "seconds": sec, "device": DEV}]), ["model", "city", "seed", "stage"])
                C.log(f"[E12-1] {model} {city} {tag}: raw purity {r_raw['purity']:.4f} (lemma {r_lem['purity']:.4f}) "
                      f"themeJ {r_raw['theme_jaccard']:.3f}/{r_lem['theme_jaccard']:.3f} ARI merged {common['ari_raw_vs_lemma_merged']:.3f} "
                      f"collapse={'YES' if (r_raw['active_nodes'] < 10 or r_raw['max_node_pct'] > 50) else 'no'} train {sec}s")
    if not args.smoke:
        import importlib.util
        spec = importlib.util.spec_from_file_location("m44", os.path.join(C.BASE, "scripts", "44_e12_1_m10_raw.py"))
        m44 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m44)
        df = pd.read_csv(METRICS, encoding="utf-8")
        st = m44.compute_stats(df)
        st.to_csv(os.path.join(OUT, "E12_1_stats.csv"), index=False, encoding="utf-8")
        C.log(f"[E12-1] 45 DONE: models {args.models}; E12_1_metrics.csv rows {len(df)}; stats recomputed for {sorted(df.model.unique())}")
    print("[DONE] E12-1 DASOM arms", args.models)


if __name__ == "__main__":
    main()
