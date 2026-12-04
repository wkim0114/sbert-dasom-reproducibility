"""
47_e12_2_train_dasom_3class.py  —  E12-2 steps 3-5, AF and M6PM arms (GPU)  (R3-2: natural distribution incl. 3-star)
========================================================================================================================
Data  : runs/E12/E12_2/<city>/hotel_preprocessed.csv + sbert_embeddings_processed.npy (one fixed natural sample per city,
        seed 42, polarity positive/neutral/negative) — identical data for every model-init seed.
Seeds : default 42, 0, 1, 2, 3 (init seeds; no-regret subset of any seed plan).  04_dasom_v2.py --mode sbert --gamma 1.0
        --joint_epochs 3000 --seed s [--uniform_alpha]  ->  runs/E12/E12_2/<city>/<model>/seed<s>/
Then the SAME three-class protocol as 46 (imported): node polarity = 3-class majority (tie -> neutral); merges 4+2+4 and
5+0+5 (neutral nodes absorbed into the majority polarity of their active pos/neg 8-neighbours); purity3 / purity2 /
stage-1 purity3, SI/DBI/CHI (06 protocol, fair = input embedding), theme_jaccard (pos/neg clusters), neutral-node geometry
(neu_boundary_share, ...), TE/QE on (context vectors, prototypes).  Figure per model for seed 42:
figures/E12/fig_E12_2_som_3class_<city>_<model>.png/.tiff.
Outputs: appends outputs/E12/E12_2_metrics.csv (key city,model,seed,variant), E12_runtime.csv; recomputes E12_2_stats.csv
via 46.compute_stats.  Resumable.
Usage: python 47_e12_2_train_dasom_3class.py [--models AF M6PM] [--seeds 42 0 1 2 3] [--smoke]
"""
import os, sys, argparse, importlib.util
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()


def _mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


m45 = _mod("m45", "45_e12_1_train_dasom_raw.py")      # train_raw, load_arm, PREFIX, DEV
m46 = _mod("m46", "46_e12_2_m10_3class.py")           # evaluate, draw_city, compute_stats, VARIANTS
R2 = os.path.join(C.RUNS, "E12_2")
KEY = ["city", "model", "seed", "variant"]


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
    METRICS = os.path.join(OUT, "E12_2_metrics.csv")
    RT = os.path.join(OUT, "E12_runtime.csv")
    done = set()
    if os.path.exists(METRICS):
        old = pd.read_csv(METRICS, encoding="utf-8")
        done = set(old[["city", "model", "seed"]].astype(str).agg("|".join, axis=1))
    C.log(f"[E12-2] 47 start: models {args.models} seeds {args.seeds} epochs {epochs} device {m45.DEV}" + (" (SMOKE)" if args.smoke else ""))
    for model in args.models:
        for city in cities:
            d = os.path.join(R2, city)
            meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
            X = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
            assert len(meta) == len(X)
            pol3 = meta["polarity"].values
            for seed in args.seeds:
                if f"{city}|{model}|{seed}" in done:
                    continue
                wd = os.path.join(C.BASE, "runs", "E12smoke", "E12_2", city, model, f"seed{seed}") if args.smoke \
                    else os.path.join(d, model, f"seed{seed}")
                sec = m45.train_raw(model, city, f"seed{seed}", seed, wd, os.path.join(d, "sbert_embeddings_processed.npy"),
                                    os.path.join(d, "hotel_preprocessed.csv"), epochs)
                lab, W, Z = m45.load_arm(wd, m45.PREFIX[model])
                node_pol, counts = C.node_polarity3(lab, pol3)
                te, qe = C.topo_qe(Z, W)
                base = {"city": city, "model": model, "seed": seed, "n": len(meta), **C.stage1_diag(lab), "TE": te, "QE": qe,
                        "fit_sec": sec, "star_neutral_share": round(float((pol3 == "neutral").mean()), 4)}
                rows = []
                for variant in m46.VARIANTS:
                    r, merged, _ = m46.evaluate(X, meta, city, lab, W, node_pol, counts, variant)
                    rows.append({**base, **r})
                    if seed == 42 and variant == "4+2+4":
                        np.save(os.path.join(wd, f"{m45.PREFIX[model]}_merged_4+2+4.npy"), merged)
                        m46.draw_city(city, lab, node_pol, counts, merged, f"fig_E12_2_som_3class_{city}_{model}" + ("_smoke" if args.smoke else ""))
                C.append_csv(METRICS, pd.DataFrame(rows), KEY)
                if sec is not None:
                    C.append_csv(RT, pd.DataFrame([{"model": model, "city": city, "seed": seed, "stage": f"train_{epochs}ep_natural",
                                                    "seconds": sec, "device": m45.DEV}]), ["model", "city", "seed", "stage"])
                r4 = rows[0]
                C.log(f"[E12-2] {model} {city} seed{seed}: active={base['active_nodes']} max={base['max_node_pct']}% neu_nodes={r4['n_neu_nodes']} "
                      f"boundary={r4['neu_boundary_share']} | 4+2+4 purity3 {r4['purity3']:.4f} purity2 {r4['purity2']:.4f} themeJ {r4['theme_jaccard']:.3f} "
                      f"| collapse={'YES' if (base['active_nodes'] < 10 or base['max_node_pct'] > 50) else 'no'} train {sec}s")
    if not args.smoke:
        df = pd.read_csv(METRICS, encoding="utf-8")
        st = m46.compute_stats(df)
        st.to_csv(os.path.join(OUT, "E12_2_stats.csv"), index=False, encoding="utf-8")
        C.log(f"[E12-2] 47 DONE: models {args.models}; E12_2_metrics.csv rows {len(df)}; stats recomputed for {sorted(df.model.unique())}")
    print("[DONE] E12-2 DASOM arms", args.models)


if __name__ == "__main__":
    main()
