"""
52_e12_3_dasom_grid.py  —  E12-3 AF / M6PM part (E12-B decisions ① ②): grid × K sweep of the full models (R3-3)
=================================================================================================================
Design (approved 2026-10-28): grids 6×6 / 10×10 / 15×15 × models M6PM, AF × 3 cities × init seeds 42, 0, 1, 2, 3
= 90 trainings (04_dasom_v2.py, 3,000 joint epochs, --som_size G, --seed s [, --uniform_alpha]); K ∈ {3+3, 4+4, 5+5,
6+6, 8+8} is cut from the SAME trained map (05 polarity-aware merge, no retraining).
Seed semantics: FIXED E0 primary sets + model-init seed (seed_type = "init"), exactly as the M10 sweep (38); the E12-1 /
E12-2 seeds 0–3 are resampling seeds and are NOT reused (decision ②), so the 10×10 rows are trained afresh.
Per map     : stage-1 active / rho / kappa (collapse rule active < 10 or kappa > 0.5), TE / QE on (context vectors z,
              prototypes W) with the 8-neighbour rule, training wall-clock (E12_runtime.csv stage train_3000ep_grid{G}).
Per (map,K) : merged purity / SI / DBI / CHI in the fair space (SBERT input embeddings, as 38 and 45), n_clusters,
              theme_jaccard (Hungarian vs E0 primary M6PM top-10 c-TF-IDF), universal_themes across the three cities
              (12's greedy rule, tau = 0.15; filled once all three cities exist for that (model, G, K, seed)).
Stability   : mean seed-pair ARI over C(5,2) = 10 pairs, node level and per K, once all five seeds of (model, city, G) exist.
Regression  : seed-42 10×10 maps re-train the E0 primary (M6PM) / U3 (AF) configuration -> PM purity (5+5) compared with the
              archived run via E12_1_metrics.csv (lemma arm, seed 42); |Δ| is logged (GPU nondeterminism ≈ 1e-3, E3 note).
Outputs     : upserts outputs/E12/E12_3_grid_metrics.csv, E12_3_gridK_metrics.csv, E12_3_stability.csv (columns model,
              seed_type added; existing M10 rows get seed_type = "init"), E12_runtime.csv; artefacts in
              runs/E12/E12_3/{model}/{city}/G{G}/seed{s}/ (04 outputs + merged_K{k}.npy + kw_K{k}.json).  Resumable.
Usage       : python 52_e12_3_dasom_grid.py [--models M6PM AF] [--grids 10 6 15] [--seeds 42 0 1 2 3] [--smoke]
              (smoke: run as --smoke --models M6PM --grids 6 --seeds 42 0 — three cities are kept so the universal / stability
              fills are exercised; a bare --smoke would run the full 90-config product at 2 epochs)
Notes       : 6×6 maps may have fewer than 8 active nodes on one polarity side -> polarity_aware_merge yields < 2k clusters for
              K = 8+8 (n_clusters records the true count, as in the M10 rows); E12_3_regression.csv keeps the seed-42 10×10
              deltas machine-readable; stability rows are only written when the full five-seed list is given.
"""
import os, sys, time, json, argparse, subprocess, itertools
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()
import torch
from sklearn.metrics import adjusted_rand_score

PY = sys.executable
DEV = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
PREFIX = {"M6PM": "dasom_sbert", "AF": "dasom_sbert_uniAlpha"}
FLAGS = {"M6PM": [], "AF": ["--uniform_alpha"]}
KS = [3, 4, 5, 6, 8]
SEED_TYPE = "init"
KEY_G = ["city", "model", "grid", "seed"]
KEY_GK = ["city", "model", "grid", "K", "seed"]
KEY_ST = ["city", "model", "grid", "K"]


def n_universal(sets_by_city, k):
    """12's greedy rule within polarity (pos ids 1..k, neg ids k+1..2k), identical to 38."""
    pol_of = lambda cl: "positive" if cl <= k else "negative"
    n = 0
    for cl in sorted(sets_by_city["nyc"]):
        pc = [x for x in sets_by_city["chicago"] if pol_of(x) == pol_of(cl)]
        pl = [x for x in sets_by_city["la"] if pol_of(x) == pol_of(cl)]
        if not pc or not pl:
            continue
        bc = max(pc, key=lambda x: C.jac(sets_by_city["nyc"][cl], sets_by_city["chicago"][x]))
        bl = max(pl, key=lambda x: C.jac(sets_by_city["nyc"][cl], sets_by_city["la"][x]))
        if C.jac(sets_by_city["nyc"][cl], sets_by_city["chicago"][bc]) >= C.TAU and \
           C.jac(sets_by_city["nyc"][cl], sets_by_city["la"][bl]) >= C.TAU:
            n += 1
    return n


def train(model, city, G, seed, wd, epochs):
    """Returns (seconds, recovered). Resume sentinel = {prefix}_config.json, the LAST file 04 writes, so a run killed mid-save
    is simply retrained (04 overwrites its outputs); a finished run returns its own wall-clock from config.json (review fix)."""
    prefix = PREFIX[model]
    cfg = os.path.join(wd, f"{prefix}_config.json")
    if os.path.exists(cfg):
        try:
            with open(cfg, encoding="utf-8") as f:
                return float(json.load(f).get("elapsed_sec", np.nan)), True
        except Exception:
            return np.nan, True
    os.makedirs(wd, exist_ok=True)
    cmd = [PY, os.path.join(C.SRC, "04_dasom_v2.py"), "--mode", "sbert",
           "--input_emb", os.path.join(C.E0R, city, "sbert_embeddings_processed.npy"),
           "--meta", os.path.join(C.E0R, city, "hotel_preprocessed.csv"),
           "--gamma", "1.0", "--joint_epochs", str(epochs), "--seed", str(seed), "--som_size", str(G)] + FLAGS[model]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(os.path.join(wd, "run.log"), "a", encoding="utf-8") as lf:
        r = subprocess.run(cmd, cwd=wd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    sec = round(time.time() - t0, 1)
    if r.returncode != 0:
        C.log(f"[E12-3] {model} {city} G={G} seed{seed} training FAILED rc={r.returncode} after {sec}s (see {wd}\\run.log)")
        raise RuntimeError(f"{model} {city} G{G} seed{seed} failed")
    return sec, False


def load_arm(wd, prefix):
    lab = np.load(os.path.join(wd, f"{prefix}_cluster_labels.npy"))
    W = C.m05.load_som_weights(os.path.join(wd, f"{prefix}_model.pt"))
    Z = np.load(os.path.join(wd, f"{prefix}_context_vectors.npy")).astype(np.float32)
    return lab, W, Z


def evaluate(model, city, G, seed, wd, meta, X, sec):
    lab, W, Z = load_arm(wd, PREFIX[model])
    assert W.shape[0] == G * G and len(lab) == len(meta) == len(Z), f"{model} {city} G{G} seed{seed}: shapes {W.shape} {len(lab)}"
    pol_str = meta["polarity"].values
    pol_int = (pol_str == "positive").astype(int)
    d = C.stage1_diag(lab, grid=G)
    te, qe = C.topo_qe(Z, W, grid=G)
    grow = {"city": city, "model": model, "grid": G, "seed": seed, "active_nodes": d["active_nodes"], "rho": d["rho"],
            "kappa": d["kappa"], "TE": te, "QE": qe, "fit_sec": sec, "seed_type": SEED_TYPE}
    gk_rows = []
    for k in KS:
        pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol_int, k_pos=k, k_neg=k)
        m = C.m06.compute_metrics(X, pm, pol_str)
        tj, ks = C.theme_jaccard(meta, pm, city)
        np.save(os.path.join(wd, f"merged_K{k}.npy"), pm)
        with open(os.path.join(wd, f"kw_K{k}.json"), "w", encoding="utf-8") as f:
            json.dump({str(c): sorted(s) for c, s in ks.items()}, f)
        gk_rows.append({"city": city, "model": model, "grid": G, "K": f"{k}+{k}", "seed": seed,
                        "merged_purity": m["purity"], "merged_SI": m["silhouette"], "merged_DBI": m["davies_bouldin"],
                        "merged_CHI": m["calinski_harabasz"], "n_clusters": m["n_clusters"], "theme_jaccard": tj,
                        "universal_themes": np.nan, "seed_type": SEED_TYPE})
    return grow, gk_rows, lab


def wd_of(root, model, city, G, seed):
    return os.path.join(root, model, city, f"G{G}", f"seed{seed}")


def fill_universal(root, OUT, models, grids, seeds):
    """universal_themes for every (model, G, K, seed) whose three city keyword sets exist; upsert into the gridK CSV."""
    p = os.path.join(OUT, "E12_3_gridK_metrics.csv")
    gk = pd.read_csv(p, encoding="utf-8")
    n_fill = 0
    for model in models:
        for G in grids:
            for seed in seeds:
                for k in KS:
                    paths = {c: os.path.join(wd_of(root, model, c, G, seed), f"kw_K{k}.json") for c in C.CITIES}
                    if not all(os.path.exists(x) for x in paths.values()):
                        continue
                    sel = (gk.model == model) & (gk.grid == G) & (gk.seed == seed) & (gk.K == f"{k}+{k}")
                    if sel.sum() == 3 and gk.loc[sel, "universal_themes"].notna().all():
                        continue
                    sets = {}
                    for c in C.CITIES:
                        with open(paths[c], encoding="utf-8") as f:
                            sets[c] = {int(cl): set(v) for cl, v in json.load(f).items()}
                    u = n_universal(sets, k)
                    gk.loc[sel, "universal_themes"] = u
                    n_fill += int(sel.sum())
    # always rewrite with a nullable-integer column so the archived M10 rows keep their integer text (review fix)
    gk["universal_themes"] = pd.to_numeric(gk["universal_themes"], errors="coerce").round().astype("Int64")
    tmp = p + ".tmp"; gk.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, p)
    return n_fill


def fill_stability(root, OUT, models, grids, seeds, cities):
    if len(seeds) != 5:      # stability rows are defined over the full seed set; a subset run must not overwrite them
        return 0
    p = os.path.join(OUT, "E12_3_stability.csv")
    st = pd.read_csv(p, encoding="utf-8") if os.path.exists(p) else pd.DataFrame(columns=KEY_ST + ["n_pairs", "ari_mean", "seed_type"])
    rows = []
    for model in models:
        for city in cities:
            for G in grids:
                dirs = [wd_of(root, model, city, G, s) for s in seeds]
                if not all(os.path.exists(os.path.join(d, f"merged_K{KS[-1]}.npy")) for d in dirs):
                    continue
                have = st[(st.model == model) & (st.city == city) & (st.grid == G)]
                if len(have) == 1 + len(KS) and (have.n_pairs == len(seeds) * (len(seeds) - 1) // 2).all():
                    continue
                labs = [np.load(os.path.join(d, f"{PREFIX[model]}_cluster_labels.npy")) for d in dirs]
                pairs = list(itertools.combinations(range(len(seeds)), 2))
                rows.append({"city": city, "model": model, "grid": G, "K": "node", "n_pairs": len(pairs),
                             "ari_mean": round(float(np.mean([adjusted_rand_score(labs[a], labs[b]) for a, b in pairs])), 4),
                             "seed_type": SEED_TYPE})
                for k in KS:
                    pms = [np.load(os.path.join(d, f"merged_K{k}.npy")) for d in dirs]
                    rows.append({"city": city, "model": model, "grid": G, "K": f"{k}+{k}", "n_pairs": len(pairs),
                                 "ari_mean": round(float(np.mean([adjusted_rand_score(pms[a], pms[b]) for a, b in pairs])), 4),
                                 "seed_type": SEED_TYPE})
    if rows:
        C.append_csv(p, pd.DataFrame(rows), KEY_ST)
    return len(rows)


def migrate_seed_type(OUT):
    """One-time: give the existing M10 rows (38: fixed E0 sets + init seeds) the explicit seed_type column."""
    for fn in ("E12_3_grid_metrics.csv", "E12_3_gridK_metrics.csv", "E12_3_stability.csv"):
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, encoding="utf-8")
        if "seed_type" not in df.columns:
            df["seed_type"] = SEED_TYPE
            tmp = p + ".tmp"; df.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, p)
            C.log(f"[E12-3] {fn}: seed_type column added (all existing rows = '{SEED_TYPE}'; decision ②)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M6PM", "AF"])
    ap.add_argument("--grids", nargs="+", type=int, default=[10, 6, 15])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT, epochs, cities = C.OUT, 3000, C.CITIES
    root = os.path.join(C.RUNS, "E12_3")
    if args.smoke:
        OUT = os.path.join(C.BASE, "runs", "E12smoke", "E12_3_out"); os.makedirs(OUT, exist_ok=True)
        root = os.path.join(C.BASE, "runs", "E12smoke", "E12_3")
        epochs = 2
    migrate_seed_type(OUT)
    G_CSV, GK_CSV, RT = (os.path.join(OUT, f) for f in ("E12_3_grid_metrics.csv", "E12_3_gridK_metrics.csv", "E12_runtime.csv"))
    done = set()
    if os.path.exists(GK_CSV):
        old = pd.read_csv(GK_CSV, encoding="utf-8")
        cnt = old[old.model.isin(args.models)].groupby(["city", "model", "grid", "seed"]).size()
        done = {k for k, v in cnt.items() if v == len(KS)}
    e121 = pd.read_csv(os.path.join(C.OUT, "E12_1_metrics.csv"), encoding="utf-8") if os.path.exists(os.path.join(C.OUT, "E12_1_metrics.csv")) else None
    C.log(f"[E12-3] 52 start: models {args.models} grids {args.grids} seeds {args.seeds} epochs {epochs} device {DEV}" + (" (SMOKE)" if args.smoke else ""))
    n_runs = 0
    for model in args.models:
        for G in args.grids:
            for city in cities:
                meta, X = C.load_set(city, "seed42")
                for seed in args.seeds:
                    if (city, model, G, seed) in done:
                        continue
                    wd = wd_of(root, model, city, G, seed)
                    sec, recovered = train(model, city, G, seed, wd, epochs)
                    grow, gk_rows, lab = evaluate(model, city, G, seed, wd, meta, X, sec)
                    C.append_csv(G_CSV, pd.DataFrame([grow]), KEY_G)
                    C.append_csv(GK_CSV, pd.DataFrame(gk_rows), KEY_GK)
                    if sec == sec:   # not NaN (fresh training, or wall-clock recovered from config.json)
                        C.append_csv(RT, pd.DataFrame([{"model": model, "city": city, "seed": seed, "stage": f"train_{epochs}ep_grid{G}",
                                                        "seconds": sec, "device": DEV}]), ["model", "city", "seed", "stage"])
                    p5 = [r for r in gk_rows if r["K"] == "5+5"][0]
                    reg = ""
                    if G == 10 and seed == 42 and e121 is not None and not args.smoke:
                        ref = e121[(e121.model == model) & (e121.city == city) & (e121.seed == 42) & (e121.input == "lemma")]
                        if len(ref):
                            r0 = float(ref.purity.iloc[0]); dlt = p5["merged_purity"] - r0
                            reg = f" | regression vs archived seed42 PM purity {r0:.4f}: d={dlt:+.4f}"
                            C.append_csv(os.path.join(OUT, "E12_3_regression.csv"),
                                         pd.DataFrame([{"model": model, "city": city, "grid": 10, "seed": 42, "new_pm_purity": p5["merged_purity"],
                                                        "archived_pm_purity": r0, "delta": round(dlt, 4), "abs_delta_gt_0.01": bool(abs(dlt) > 0.01),
                                                        "archived_source": "E12_1_metrics.csv lemma arm seed42 (E0 primary / U3 AF)"}]),
                                         ["model", "city"])
                    collapse = grow["active_nodes"] < 10 or grow["kappa"] > 0.5
                    C.log(f"[E12-3] {model} {city} G={G} seed{seed}: active={grow['active_nodes']}/{G*G} kappa={grow['kappa']:.3f} "
                          f"TE={grow['TE']:.3f} | 5+5 purity {p5['merged_purity']:.4f} themeJ {p5['theme_jaccard']:.3f} | "
                          f"collapse={'YES' if collapse else 'no'} train {sec}s{' (resumed)' if recovered else ''}{reg}")
                    n_runs += 0 if recovered else 1
                    nu = fill_universal(root, OUT, args.models, args.grids, args.seeds)
                    ns = fill_stability(root, OUT, args.models, args.grids, args.seeds, cities)
                    if nu or ns:
                        print(f"    [fill] universal_themes rows {nu}, stability rows {ns}", flush=True)
    nu = fill_universal(root, OUT, args.models, args.grids, args.seeds)
    ns = fill_stability(root, OUT, args.models, args.grids, args.seeds, cities)
    gk = pd.read_csv(GK_CSV, encoding="utf-8"); gk = gk[gk.model.isin(args.models)]
    C.log(f"[E12-3] 52 DONE: {n_runs} new trainings; rows for {args.models}: {len(gk)} (grid,K,seed); "
          f"universal filled {int(gk.universal_themes.notna().sum())}/{len(gk)}")
    if len(gk):
        print(gk.groupby(["model", "grid", "K"])[["merged_purity", "theme_jaccard", "universal_themes"]].mean().round(3).to_string())
    print("[DONE] E12-3 DASOM grids", args.models)


if __name__ == "__main__":
    main()
