"""
33_e11_m10_primary.py  —  T6-1: M10 (KM-init) primary-seed(42) run on the E0 analysis sets
=========================================================================================
Purpose: give Table 6's M10 row the same primary-seed three-city mean±SD basis as every other row.
CODE DIFF 0: fit/metrics/merge/mixed/topology are the SAME module objects as E11-a —
this script imports 26_e11_m10_baseline and calls m26.fit_m10 / m26.metr / m26.topology /
m26.m05.polarity_aware_merge / m26.m08b.mixed_stats verbatim; only seed(42), condition(M10_km)
and the data source (runs/E0 primary sets instead of runs/E3 seed dirs) differ.
V1: N == E0 analysis sets (18,171/17,853/17,867) asserted.
V3: seed-42 PM purity percentile within the 20-seed M10_km distribution (E11_M10_seeded.csv).
Output: outputs/E11_M10_primary_seed.csv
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

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m26 = _load("m26", os.path.join(BASE, "scripts", "26_e11_m10_baseline.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(BASE, "outputs")
E0R = os.path.join(BASE, "runs", "E0")
EXPECTED_N = {"nyc": 18171, "chicago": 17853, "la": 17867}
SEED = 42

print("[V2] code diff 0 — reused module objects from 26_e11_m10_baseline: "
      "fit_m10, metr, topology, m05.polarity_aware_merge, m08b.mixed_stats")

rows = []
for city in ["nyc", "chicago", "la"]:
    emb = np.load(os.path.join(E0R, city, "sbert_embeddings_processed.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
    assert len(meta) == len(emb) == EXPECTED_N[city], f"V1 FAIL {city}: N={len(meta)}"
    pol_str = meta["polarity"].values
    pol_int = (meta["polarity"] == "positive").astype(int).values
    n = np.linalg.norm(emb, axis=1, keepdims=True); n[n == 0] = 1e-8
    Xn = (emb / n).astype(np.float64)
    lab, W, fit_s = m26.fit_m10(Xn, SEED, "M10_km")
    vc = pd.Series(lab).value_counts()
    active = int(vc.shape[0]); mx = round(100 * vc.iloc[0] / len(lab), 2)
    s1 = m26.metr(emb, lab, pol_str)
    topo = m26.topology(Xn, W, SEED)
    rows.append({"city": city, "seed": SEED, "condition": "M10_km", "stage": "stage1",
                 **s1, "active_nodes": active, "max_node_pct": mx,
                 "collapsed": bool(active < 10 or mx > 50.0),
                 **m26.m08b.mixed_stats(lab, pol_int), **topo, "fit_sec": fit_s})
    pm, _, _ = m26.m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
    rows.append({"city": city, "seed": SEED, "condition": "M10_km", "stage": "PM",
                 **m26.metr(emb, pm, pol_str), **m26.m08b.mixed_stats(pm, pol_int)})
    print(f"  [{city}] V1 N={len(meta):,} OK | active={active} max={mx}% "
          f"s1_purity={s1['purity']:.4f} PM_purity={rows[-1]['purity']:.4f} ({fit_s}s)", flush=True)

df = pd.DataFrame(rows)
p = os.path.join(OUT, "E11_M10_primary_seed.csv")
df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)

pm = df[df.stage == "PM"]
s1 = df[df.stage == "stage1"]
print(f"\n[out] E11_M10_primary_seed.csv ({len(df)} rows)")
print(f"  PM purity 3-city mean±SD: {pm.purity.mean():.4f}±{pm.purity.std(ddof=1):.4f}  "
      f"(per city: " + ", ".join(f"{r.city} {r.purity:.4f}" for r in pm.itertuples()) + ")")
print(f"  PM SI/DBI/CHI mean: {pm.SI.mean():.4f} / {pm.DBI.mean():.3f} / {pm.CHI.mean():.1f}")
print(f"  stage1: active {s1.active_nodes.mean():.1f}, max_node {s1.max_node_pct.mean():.2f}%, "
      f"collapse {int(s1.collapsed.astype(bool).sum())}/3")

# V3: percentile within the 20-seed M10_km PM distribution
sd = pd.read_csv(os.path.join(OUT, "E11_M10_seeded.csv"))
dist = sd[(sd.condition == "M10_km") & (sd.stage == "PM")]
pooled = dist.purity.astype(float).values
v = pm.purity.mean()
print(f"\n[V3] seed-42 vs 20-seed M10_km PM purity distribution:")
print(f"  pooled dist {pooled.mean():.4f}±{pooled.std(ddof=1):.4f} (n=60); "
      f"seed42 3-city mean {v:.4f} -> percentile of per-city values:")
for r in pm.itertuples():
    dc = dist[dist.city == r.city].purity.astype(float).values
    print(f"    {r.city}: seed42 {r.purity:.4f} vs {dc.mean():.4f}±{dc.std(ddof=1):.4f} "
          f"-> percentile {100 * float((dc <= r.purity).mean()):.0f}")
print("[DONE] T6-1")
