import os
"""
08_ablation_components.py  —  E4 (reviewer R3-M6 / spec B6)
===========================================================
Component-wise ablation of the four SBERT-compatibility fixes, one at a time:
  noL2      = remove L2 normalization of the context vector  (--no_l2norm)
  noKMinit  = random SOM init instead of K-means              (--no_kminit)
  fixedG    = fixed gamma=1.0 instead of dynamic              (--fixed_gamma)
  noAEpre   = no AE pretraining (joint from scratch)          (--no_aepretrain)
(M4 −Denoise and M5 −Attention already exist from E0.)

PAIRED DESIGN (no wasted training): each variant trains on the SAME per-seed datasets
already built by E3 (runs/E3/{city}/seed{s}/: hotel_preprocessed.csv + sbert embeddings),
with the same --seed s. The 'full' reference rows are computed from E3's saved
stage-1 labels (models/E3/{city}/seed{s}/stage1_labels.npy) — zero retraining.

Metrics: fair-space (raw SBERT) SI/DBI/CHI/Purity via compute_metrics (identical to E0/E3),
plus active_nodes, max_node_pct, collapsed flag (active<10 OR max_node>50%).

Output: outputs/E4_component_ablation.csv  [city, variant, seed, SI, DBI, CHI, Purity,
        active_nodes, max_node_pct, collapsed, n_samples, elapsed_sec]
Resumable per (city, seed, variant); atomic CSV writes.

Usage:
  python 08_ablation_components.py                                          # full E4
  python 08_ablation_components.py --cities chicago --seeds 0 --variants noL2 --joint_epochs 30 --tag E4smoke
"""
import argparse, importlib, os, subprocess, sys, time, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E3RUNS = os.path.join(BASE, "runs", "E3")
E3MODELS = os.path.join(BASE, "models", "E3")
OUT = os.path.join(BASE, "outputs")
PY = sys.executable
CITIES = ["nyc", "chicago", "la"]

sys.path.insert(0, SRC)
compute_metrics = importlib.import_module("06_sbert_baselines").compute_metrics

VARIANTS = {           # variant key -> ([04 flags], output prefix)
    "noL2":     (["--no_l2norm"],     "dasom_sbert_noL2"),
    "noKMinit": (["--no_kminit"],     "dasom_sbert_noKMinit"),
    "fixedG":   (["--fixed_gamma"],   "dasom_sbert_fixedG"),
    "noAEpre":  (["--no_aepretrain"], "dasom_sbert_noAEpre"),
    # E9 (clean −attention ablation, same architecture as full — reviewer M6/M7 BLOCKER 2):
    #   Arm A: alpha fixed to uniform 1/d, everything else identical to full
    #   Arm B: Arm A + L2 normalization removed (completes the 2x2 with E4's noL2 row)
    "no_attention_uniform_l2":   (["--uniform_alpha"],                "dasom_sbert_uniAlpha"),
    "no_attention_uniform_nol2": (["--uniform_alpha", "--no_l2norm"], "dasom_sbert_uniAlpha_noL2"),
}
E4_DEFAULT_VARIANTS = ["noL2", "noKMinit", "fixedG", "noAEpre"]


def sh(cmd, cwd, logf):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n$ {' '.join(cmd)}\n"); lf.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"step failed (rc={r.returncode}): {' '.join(cmd)}  (see {logf})")


def append_rows(rows, csv_path):
    df = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    tmp = csv_path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)


def label_row(city, variant, seed, emb, labels, pol_str, t0=None):
    m = compute_metrics(emb, labels, pol_str)
    vc = pd.Series(labels).value_counts()
    active = int(vc.shape[0]); maxpct = round(100 * vc.iloc[0] / len(labels), 2)
    return {"city": city, "variant": variant, "seed": seed,
            "SI": m["silhouette"], "DBI": m["davies_bouldin"], "CHI": m["calinski_harabasz"],
            "Purity": m["purity"], "active_nodes": active, "max_node_pct": maxpct,
            "collapsed": bool(active < 10 or maxpct > 50.0), "n_samples": len(labels),
            "elapsed_sec": round(time.time() - t0, 1) if t0 else 0.0}


def load_seed_data(city, seed):
    wd3 = os.path.join(E3RUNS, city, f"seed{seed}")
    emb = np.load(os.path.join(wd3, "sbert_embeddings_processed.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(wd3, "hotel_preprocessed.csv"), encoding="utf-8")
    return wd3, emb, meta["polarity"].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=CITIES, choices=CITIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--variants", nargs="+", default=E4_DEFAULT_VARIANTS, choices=list(VARIANTS))
    ap.add_argument("--joint_epochs", type=int, default=3000)
    ap.add_argument("--tag", default="E4")
    ap.add_argument("--out_csv", default=None,
                    help="override output CSV name (e.g. E9_clean_attention.csv); default keeps E4 naming")
    args = ap.parse_args()
    suffix = "" if args.tag == "E4" else f"_{args.tag}"
    csv_path = os.path.join(OUT, args.out_csv if args.out_csv else f"E4_component_ablation{suffix}.csv")
    os.makedirs(OUT, exist_ok=True)

    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        done = set(zip(prev.city, prev.seed, prev.variant))

    # 1) 'full' reference rows from E3 saved stage-1 labels (no training)
    for city in args.cities:
        for s in args.seeds:
            if (city, s, "full") in done:
                continue
            lblp = os.path.join(E3MODELS, city, f"seed{s}", "stage1_labels.npy")
            if not os.path.exists(lblp):
                print(f"[full] missing E3 artifact for {city} seed{s} — skip"); continue
            _, emb, pol_str = load_seed_data(city, s)
            labels = np.load(lblp)
            append_rows([label_row(city, "full", s, emb, labels, pol_str)], csv_path)
            print(f"[full] {city} seed{s} reference row written", flush=True)

    # 2) train each variant on the same per-seed data
    total = len(args.seeds) * len(args.cities) * len(args.variants)
    k = 0
    for s in args.seeds:
        for city in args.cities:
            wd3, emb, pol_str = load_seed_data(city, s)
            for v in args.variants:
                k += 1
                if (city, s, v) in done:
                    print(f"[{k}/{total}] skip {city} seed{s} {v} (done)", flush=True)
                    continue
                flags, prefix = VARIANTS[v]
                wd = os.path.join(BASE, "runs", args.tag, city, f"seed{s}", v)
                os.makedirs(wd, exist_ok=True)
                log = os.path.join(wd, "run.log")
                t0 = time.time()
                print(f"[{k}/{total}] {city} seed{s} {v} ...", flush=True)
                sentinel = os.path.join(wd, f"{prefix}_cluster_labels.npy")
                if not os.path.exists(sentinel):
                    sh([PY, os.path.join(SRC, "04_dasom_v2.py"), "--mode", "sbert",
                        "--input_emb", os.path.join(wd3, "sbert_embeddings_processed.npy"),
                        "--meta", os.path.join(wd3, "hotel_preprocessed.csv"),
                        "--gamma", "1.0", "--joint_epochs", str(args.joint_epochs),
                        "--seed", str(s)] + flags, wd, log)
                labels = np.load(sentinel)
                row = label_row(city, v, s, emb, labels, pol_str, t0)
                append_rows([row], csv_path)
                print(f"    Purity={row['Purity']}  SI={row['SI']}  active={row['active_nodes']}  "
                      f"max={row['max_node_pct']}%  collapsed={row['collapsed']}  ({row['elapsed_sec']}s)", flush=True)

    # 3) summary
    df = pd.read_csv(csv_path)
    print("\n=== E4 SUMMARY (mean±std over city×seed; vs full) ===")
    for v in ["full"] + list(args.variants):
        g = df[df.variant == v]
        if len(g) == 0:
            continue
        col = int(g.collapsed.astype(bool).sum()) if "collapsed" in g else 0
        print(f"  {v:9s} n={len(g):2d}  Purity={g.Purity.mean():.4f}±{g.Purity.std(ddof=1):.4f}  "
              f"SI={g.SI.mean():+.4f}  active={g.active_nodes.mean():.1f}  collapsed={col}/{len(g)}")
    print("\n########## E4 COMPLETE ##########")


if __name__ == "__main__":
    main()
