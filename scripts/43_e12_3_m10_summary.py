"""
43_e12_3_m10_summary.py  —  E12-3: aggregate the grid x K sweep of ONE model for reporting (R3-3)
================================================================================================
Inputs (outputs/E12/, from 38 for M10 and 52 for AF / M6PM): E12_3_grid_metrics.csv (per city,grid,seed),
E12_3_gridK_metrics.csv (per city,grid,K,seed), E12_3_stability.csv (per city,grid,K incl. K='node': mean seed-pair ARI).
Outputs (outputs/E12/), file stem E12_3_m10_summary_* for M10 (unchanged names) and E12_3_{model}_summary_* otherwise:
  *_grid.csv  : city x grid -> n_seeds, active/rho/kappa/TE/QE/fit_sec mean+sd, seed42 value,
                n_collapsed (active<10 or kappa>0.5), ari_node
  *_gridK.csv : city x grid x K -> purity/SI/DBI/CHI/theme_jaccard mean+sd, seed42 value,
                universal_themes mean+sd (identical across cities by construction; checked), ari_merged
  rows with city='pooled' = unweighted mean of the three city means (sd = mean of city sds)
Appends a completion line to E12_run_log.md. No recomputation of any metric.
Usage: python 43_e12_3_m10_summary.py [--model M10|AF|M6PM]
"""
import os, io, sys, datetime, argparse
import numpy as np
import pandas as pd
if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
LOG = os.path.join(OUT, "E12_run_log.md")
CITIES = ["nyc", "chicago", "la"]
KORD = ["3+3", "4+4", "5+5", "6+6", "8+8"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="M10", choices=["M10", "AF", "M6PM"])
args = ap.parse_args()
MODEL = args.model
STEM = "E12_3_m10_summary" if MODEL == "M10" else f"E12_3_{MODEL}_summary"
N_SEEDS = 21 if MODEL == "M10" else 5

g = pd.read_csv(os.path.join(OUT, "E12_3_grid_metrics.csv"))
gk = pd.read_csv(os.path.join(OUT, "E12_3_gridK_metrics.csv"))
st = pd.read_csv(os.path.join(OUT, "E12_3_stability.csv"))
g, gk, st = g[g.model == MODEL].copy(), gk[gk.model == MODEL].copy(), st[st.model == MODEL].copy()
assert len(g), f"no rows for model {MODEL}"
GRIDS = sorted(g.grid.unique())
n_seeds = g.groupby(["city", "grid"]).seed.nunique()
assert (n_seeds == N_SEEDS).all(), n_seeds[n_seeds != N_SEEDS]
assert len(gk) == 3 * len(GRIDS) * 5 * N_SEEDS, (len(gk), len(GRIDS))
assert gk.universal_themes.notna().all(), "universal_themes not filled for every row"

# universal_themes is a cross-city count per (grid,K,seed): must be identical in the three city rows
u = gk.pivot_table(index=["grid", "K", "seed"], columns="city", values="universal_themes")
assert (u.nunique(axis=1) == 1).all(), "universal_themes differs across cities for the same (grid,K,seed)"


def msd(df, keys, cols, seed_col=True):
    agg = df.groupby(keys)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    if seed_col:
        s42 = df[df.seed == 42].set_index(keys)[cols].add_suffix("_seed42")
        agg = agg.join(s42)
    return agg.round(4).reset_index()


def pooled(summary, keys):
    num = summary.select_dtypes("number").columns.difference(["grid"])
    p = summary.groupby([k for k in keys if k != "city"])[list(num)].mean().round(4).reset_index()
    p.insert(0, "city", "pooled")
    return pd.concat([summary, p], ignore_index=True)


# ---- per grid ------------------------------------------------------------------------------------
g["collapsed"] = (g.active_nodes < 10) | (g.kappa > 0.5)
sg = msd(g, ["city", "grid"], ["active_nodes", "rho", "kappa", "TE", "QE", "fit_sec"])
sg["n_seeds"] = N_SEEDS
sg["n_collapsed"] = g.groupby(["city", "grid"]).collapsed.sum().values
sg = sg.merge(st[st.K == "node"].rename(columns={"ari_mean": "ari_node"})[["city", "grid", "ari_node"]],
              on=["city", "grid"], how="left")
sg = pooled(sg, ["city", "grid"])
sg.insert(0, "model", MODEL)
sg.to_csv(os.path.join(OUT, f"{STEM}_grid.csv"), index=False, encoding="utf-8")

# ---- per grid x K --------------------------------------------------------------------------------
sk = msd(gk, ["city", "grid", "K"], ["merged_purity", "merged_SI", "merged_DBI", "merged_CHI", "theme_jaccard",
                                     "universal_themes"])
sk = sk.merge(st[st.K != "node"].rename(columns={"ari_mean": "ari_merged"})[["city", "grid", "K", "ari_merged"]],
              on=["city", "grid", "K"], how="left")
sk = pooled(sk, ["city", "grid", "K"])
sk["K"] = pd.Categorical(sk["K"], KORD, ordered=True)
sk = sk.sort_values(["city", "grid", "K"]).reset_index(drop=True)
sk.insert(0, "model", MODEL)
sk.to_csv(os.path.join(OUT, f"{STEM}_gridK.csv"), index=False, encoding="utf-8")

# ---- console tables -------------------------------------------------------------------------------
pd.set_option("display.width", 200)
print(f"=== {MODEL}: per grid (pooled over cities; mean of {N_SEEDS} seeds) ===")
pg = sg[sg.city == "pooled"].set_index("grid")[["active_nodes_mean", "kappa_mean", "TE_mean", "TE_std", "QE_mean",
                                                "fit_sec_mean", "n_collapsed", "ari_node"]]
print(pg.round(3).to_string())
print(f"\n=== {MODEL}: per grid x K (pooled; mean of {N_SEEDS} seeds) ===")
pk = sk[sk.city == "pooled"].set_index(["grid", "K"])[["merged_purity_mean", "merged_SI_mean", "merged_DBI_mean",
                                                        "theme_jaccard_mean", "theme_jaccard_std",
                                                        "universal_themes_mean", "universal_themes_std", "ari_merged"]]
print(pk.round(3).to_string())
print(f"\n=== {MODEL}: reference grid 10, K 5+5 per city (manuscript setting) ===")
print(sk[(sk.grid == 10) & (sk.K == "5+5")].set_index("city")[["merged_purity_mean", "merged_purity_std",
                                                                 "merged_SI_mean", "theme_jaccard_mean",
                                                                 "theme_jaccard_seed42", "universal_themes_mean",
                                                                 "ari_merged"]].round(4).to_string())
print("\n=== collapse check: any (city,grid) with collapsed seeds ===")
print(sg[(sg.city != "pooled") & (sg.n_collapsed > 0)][["city", "grid", "n_collapsed"]].to_string(index=False)
      if (sg.n_collapsed > 0).any() else f"none (0/{len(g)} maps)")

with open(LOG, "a", encoding="utf-8") as f:
    f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} [E12-3] {MODEL} sweep summarised: 3 cities x {len(GRIDS)} grids x "
            f"{N_SEEDS} seeds = {len(g)} maps, {len(gk)} (grid,K,seed) rows; summaries -> {STEM}_grid.csv, {STEM}_gridK.csv (43)\n")
print(f"[DONE] E12-3 {MODEL} summary")
