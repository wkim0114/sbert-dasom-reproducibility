"""
46_e12_2_m10_3class.py  —  E12-2 steps 3-5, M10 part (R3-2: natural distribution incl. 3-star reviews)
=====================================================================================================
Data: runs/E12/E12_2/<city>/hotel_preprocessed.csv (polarity positive/neutral/negative) + sbert_embeddings_processed.npy
      (from 39/42; one fixed natural sample per city, seed 42).
Seeds: 21 model-init seeds (42, 0..19) on the fixed sample (data are identical across seeds by design).
Protocol per seed: M10 (E11 protocol, 10x10) -> node polarity = 3-class majority (tie -> neutral) ->
  variant 4+2+4 : group-wise average-linkage/cosine merge, K = 4 pos + 2 neu + 4 neg (ids 1-4 / 5-6 / 7-10)
  variant 5+0+5 : neutral nodes absorbed into the majority polarity of their active pos/neg 8-neighbours
                  (none or tie -> the node's own pos-vs-neg majority), then 5 + 5
Metrics: purity3 (3-class), purity2 (neutral reviews excluded), stage-1 purity3, SI/DBI/CHI (06 protocol), n_clusters,
  theme_jaccard (pos/neg clusters only, Hungarian vs E0 primary M6PM), active/rho/kappa/max_node_pct, TE/QE,
  neutral-node geometry: n_neu_nodes, neu_node_share, neu_boundary_share (both pos & neg among active 8-neighbours),
  neu_any_nonneu_nb_share, neu_review_recall (share of 3-star reviews that fall in neutral nodes).
Figure (seed 42): figures/E12/fig_E12_2_som_3class_<city>.png/.tiff — node 3-class majority map + merged 4+2+4 map.
Outputs: outputs/E12/E12_2_metrics.csv (model=M10; 47 appends AF/M6PM), outputs/E12/E12_2_stats.csv
Usage: python 46_e12_2_m10_3class.py [--smoke] [--stats_only]
"""
import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

SEEDS = [42] + list(range(20))
R2 = os.path.join(C.RUNS, "E12_2")
OUT, FIG = C.OUT, C.FIG
SMOKE = "--smoke" in sys.argv
if SMOKE:
    SEEDS = [42, 0]
    OUT = os.path.join(C.BASE, "runs", "E12smoke"); FIG = OUT; os.makedirs(OUT, exist_ok=True)
METRICS = os.path.join(OUT, "E12_2_metrics.csv")
STATS = os.path.join(OUT, "E12_2_stats.csv")
KEY = ["city", "model", "seed", "variant"]
VARIANTS = {"4+2+4": (4, 2, 4), "5+0+5": (5, 0, 5)}
STAT_COLS = ["purity3", "purity2", "majority_baseline3", "majority_baseline2", "stage1_purity3", "SI", "DBI", "CHI", "theme_jaccard", "n_clusters",
             "n_neu_nodes", "neu_node_share", "neu_boundary_share", "neu_review_recall", "TE", "QE", "active_nodes"]
POL_COL = {"positive": "#1a9850", "neutral": "#fdae61", "negative": "#d73027"}
CL_COL = {1: "#08306b", 2: "#2171b5", 3: "#6baed6", 4: "#00695c", 5: "#e6ab02", 6: "#a6761d",
          7: "#67000d", 8: "#cb181d", 9: "#ef6548", 10: "#fd8d3c"}
EMPTY = "#bdbdbd"


def evaluate(X, meta, city, lab, W, node_pol, counts, variant):
    kp, kn, kg = VARIANTS[variant]
    pol3 = meta["polarity"].values
    if variant == "5+0+5":
        npol = C.absorb_neutral(node_pol, counts)
    else:
        npol = node_pol
    merged, group_of = C.merge3(W, lab, npol, kp, kn, kg)
    si, dbi, chi = C.sil_dbi_chi(X, merged)
    non_neu = pol3 != "neutral"
    keep = {c for c, g in group_of.items() if g != "neutral"}
    tj, _ = C.theme_jaccard(meta, merged, city, keep_ids=keep)
    n_neu, bshare, anyshare = C.neu_boundary(node_pol)      # geometry of the ORIGINAL neutral nodes
    neu_nodes = {n for n, p in node_pol.items() if p == "neutral"}
    recall = float(np.isin(lab[pol3 == "neutral"], list(neu_nodes)).mean()) if (pol3 == "neutral").any() else np.nan
    vc = pd.Series(pol3).value_counts(normalize=True)
    return {"variant": variant, "purity3": C.purity(merged, pol3), "purity2": C.purity(merged[non_neu], pol3[non_neu]),
            # majority-class baselines: purity a single all-in-one cluster would score (natural samples are ~70-76% positive)
            "majority_baseline3": round(float(vc.max()), 4),
            "majority_baseline2": round(float(max(vc.get("positive", 0), vc.get("negative", 0)) / (vc.get("positive", 0) + vc.get("negative", 0))), 4),
            "stage1_purity3": C.purity(lab, pol3), "SI": si, "DBI": dbi, "CHI": chi, "n_clusters": int(len(np.unique(merged))),
            "n_pos_clusters": sum(g == "positive" for g in group_of.values()),
            "n_neu_clusters": sum(g == "neutral" for g in group_of.values()),
            "n_neg_clusters": sum(g == "negative" for g in group_of.values()),
            "theme_jaccard": tj, "n_neu_nodes": n_neu, "neu_node_share": round(n_neu / len(node_pol), 4),
            "neu_boundary_share": bshare, "neu_any_nonneu_nb_share": anyshare, "neu_review_recall": round(recall, 4),
            "neu_node_review_share": round(float(np.isin(lab, list(neu_nodes)).mean()), 4)}, merged, npol


def draw_city(city, lab, node_pol, counts, merged, out_name):
    grid = C.G
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))
    # (a) node 3-class majority, intensity = majority share, boundary neutral nodes outlined
    rgb = np.ones((grid, grid, 3))
    for node in range(grid * grid):
        if node not in node_pol:
            rgb[node // grid, node % grid] = matplotlib.colors.to_rgb(EMPTY); continue
        share = counts[node].max() / counts[node].sum()
        base = np.array(matplotlib.colors.to_rgb(POL_COL[node_pol[node]]))
        rgb[node // grid, node % grid] = 1 - (1 - base) * (0.35 + 0.65 * share)
    ax = axes[0]; ax.imshow(rgb)
    for node, p in node_pol.items():
        i, j = node // grid, node % grid
        ax.text(j, i, f"{counts[node].sum()}", ha="center", va="center", fontsize=4.6, color="black")
        if p == "neutral":
            nb = {node_pol[q] for q in C.neighbours8(node) if q in node_pol}
            if "positive" in nb and "negative" in nb:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.3))
    _style(ax, f"{city}: node majority polarity (3-class)")
    # (b) merged 4+2+4
    rgb2 = np.ones((grid, grid, 3))
    node_cluster = {}
    for node in node_pol:
        node_cluster[node] = int(merged[lab == node][0])
        rgb2[node // grid, node % grid] = matplotlib.colors.to_rgb(CL_COL[node_cluster[node]])
    for node in range(grid * grid):
        if node not in node_pol:
            rgb2[node // grid, node % grid] = matplotlib.colors.to_rgb(EMPTY)
    ax = axes[1]; ax.imshow(rgb2)
    for node, c in node_cluster.items():
        ax.text(node % grid, node // grid, f"{c}", ha="center", va="center", fontsize=5.4, color="white", fontweight="bold")
    _style(ax, f"{city}: merged clusters 4 pos + 2 neu + 4 neg")
    hs = [Patch(facecolor=POL_COL[p], label=p) for p in C.POL3] + [Patch(facecolor="white", edgecolor="black", label="neutral node on pos-neg boundary"),
          Patch(facecolor=EMPTY, label="empty node")]
    hs += [Patch(facecolor=CL_COL[k], label=f"C{k} ({'pos' if k <= 4 else 'neu' if k <= 6 else 'neg'})") for k in range(1, 11)]
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    for ext in ("png", "tiff"):
        fig.savefig(os.path.join(FIG, f"{out_name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    dpi = Image.open(os.path.join(FIG, f"{out_name}.png")).info.get("dpi", (0, 0))
    assert round(dpi[0]) == 300, f"{out_name}.png dpi={dpi}"
    print(f"  [fig] {out_name}.png/.tiff (300 dpi verified)")


def _style(ax, title):
    g = C.G
    ax.set_title(title, fontsize=7.5)
    ax.set_xticks(range(g)); ax.set_yticks(range(g)); ax.tick_params(labelsize=5, length=1.5)
    ax.set_xticks(np.arange(-0.5, g), minor=True); ax.set_yticks(np.arange(-0.5, g), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7); ax.tick_params(which="minor", length=0)


def compute_stats(df):
    rows = []
    for model in sorted(df.model.unique()):
        d = df[df.model == model]
        for scope in C.CITIES + ["pooled"]:
            s = d if scope == "pooled" else d[d.city == scope]
            if s.empty:
                continue
            for variant in VARIANTS:
                v = s[s.variant == variant]
                for met in STAT_COLS:
                    x = v[met].astype(float).dropna()
                    if len(x) == 0:
                        continue
                    rows.append({"model": model, "scope": scope, "variant": variant, "metric": met, "n": int(len(x)),
                                 "mean": round(float(x.mean()), 4), "sd": round(float(x.std(ddof=1)), 4) if len(x) > 1 else np.nan,
                                 "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)})
            # paired 4+2+4 vs 5+0+5 on the same (city, seed)
            a = s[s.variant == "4+2+4"].set_index(["city", "seed"]); b = s[s.variant == "5+0+5"].set_index(["city", "seed"])
            idx = a.index.intersection(b.index)
            if len(idx) >= 2:
                for met in ("purity3", "purity2", "SI", "DBI", "CHI", "theme_jaccard"):
                    st = C.paired_stats(a.loc[idx, met].values, b.loc[idx, met].values)
                    rows.append({"model": model, "scope": scope, "variant": "4+2+4 minus 5+0+5", "metric": met, "n": st["n"],
                                 "mean": st["mean_diff"], "sd": st["sd_diff"], "d_z": st["d_z"], "wilcoxon_p": st["wilcoxon_p"],
                                 "ci95_lo": st["ci95_lo"], "ci95_hi": st["ci95_hi"]})
    return pd.DataFrame(rows)


def main():
    if "--stats_only" in sys.argv:
        df = pd.read_csv(METRICS, encoding="utf-8"); st = compute_stats(df); st.to_csv(STATS, index=False, encoding="utf-8")
        print(st[st.scope == "pooled"].to_string(index=False)); return
    done = set()
    if os.path.exists(METRICS):
        old = pd.read_csv(METRICS, encoding="utf-8")
        done = set(old[old.model == "M10"][["city", "seed"]].astype(str).agg("|".join, axis=1))
    for city in C.CITIES:
        d = os.path.join(R2, city)
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        X = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
        assert len(meta) == len(X) and set(meta.polarity.unique()) <= set(C.POL3), city
        Xn = C.unit_rows(X)
        pol3 = meta["polarity"].values
        for seed in SEEDS:
            if f"{city}|{seed}" in done:
                continue
            lab, W, fsec = C.fit_m10(Xn, seed)
            node_pol, counts = C.node_polarity3(lab, pol3)
            te, qe = C.topo_qe(Xn, W)
            base = {"city": city, "model": "M10", "seed": seed, "n": len(meta), **C.stage1_diag(lab), "TE": te, "QE": qe,
                    "fit_sec": fsec, "star_neutral_share": round(float((pol3 == "neutral").mean()), 4)}
            rows = []
            for variant in VARIANTS:
                r, merged, npol = evaluate(X, meta, city, lab, W, node_pol, counts, variant)
                rows.append({**base, **r})
                if seed == 42 and variant == "4+2+4":
                    if not SMOKE:
                        np.save(os.path.join(d, "m10_seed42_labels.npy"), lab)
                        np.save(os.path.join(d, "m10_seed42_merged_4+2+4.npy"), merged)
                    draw_city(city, lab, node_pol, counts, merged, f"fig_E12_2_som_3class_{city}" + ("_smoke" if SMOKE else ""))
            C.append_csv(METRICS, pd.DataFrame(rows), KEY)
            r4, r5 = rows
            print(f"  [{city} seed={seed}] active={base['active_nodes']} neu_nodes={r4['n_neu_nodes']} boundary={r4['neu_boundary_share']} "
                  f"| 4+2+4 purity3 {r4['purity3']:.4f} purity2 {r4['purity2']:.4f} K={r4['n_clusters']} themeJ {r4['theme_jaccard']:.3f} "
                  f"| 5+0+5 purity3 {r5['purity3']:.4f} purity2 {r5['purity2']:.4f}", flush=True)
    df = pd.read_csv(METRICS, encoding="utf-8")
    st = compute_stats(df)
    if os.path.exists(STATS):
        old = pd.read_csv(STATS, encoding="utf-8"); old = old[~old.model.isin(st.model.unique())]
        st = pd.concat([old, st], ignore_index=True)
    st.to_csv(STATS, index=False, encoding="utf-8")
    if not SMOKE:
        C.log(f"[E12-2] M10 3-class DONE: {len(df[df.model == 'M10'])} rows (3 cities x {len(SEEDS)} seeds x 2 variants) -> E12_2_metrics.csv; "
              f"stats -> E12_2_stats.csv; figures fig_E12_2_som_3class_<city>")
    p = st[(st.model == "M10") & (st.scope == "pooled") & (st.metric.isin(["purity3", "purity2", "neu_boundary_share", "n_neu_nodes", "theme_jaccard"]))]
    print(p[["variant", "metric", "n", "mean", "sd"]].to_string(index=False))
    print("[DONE] E12-2 M10")


if __name__ == "__main__":
    main()
