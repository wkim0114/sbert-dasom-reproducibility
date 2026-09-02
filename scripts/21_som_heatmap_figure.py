"""
21_som_heatmap_figure.py  —  FIG-REQ-HEATMAP: SOM heatmaps (Stage 1 + polarity-aware merge)
===========================================================================================
Read-only figure generation from the primary-seed(42) E0 artifacts. NO retraining.

Inputs (verified to exist with these exact columns):
  runs/E0/{city}/dasom_sbert_result.csv                  'cluster' = BMU flat node id 0..99
  runs/E0/{city}/dasom_sbert_polarity_merged_result.csv  'cluster' = merged id 1..10 (1-5 pos, 6-10 neg)
  (rows of the two CSVs are the same reviews in the same order; asserted)
Node (i,j): flat = i*10 + j (row-major — DifferentiableSOM meshgrid indexing='ij').

Outputs (figures/, 300 dpi):
  fig_E0b_som_heatmaps.(png|tiff)      3 rows (NYC/Chicago/LA) x 2 cols (Stage-1 pos-ratio | merged K=5+5)
  fig_E0b_som_heatmap_nyc.(png|tiff)   NYC-only 1x2 variant
  fig_E0b_som_heatmaps_data.csv        node-level: city,i,j,node_id,n_reviews,pos_ratio,merged_cluster,cluster_polarity

Verification (all asserted BEFORE saving; failure aborts):
  V1 per-city totals == 18,171 / 17,853 / 17,867
  V2 active nodes + max-node share == E0_main_metrics.csv M6 row (±0.05pp)
  V3 exactly 5 pos + 5 neg merged clusters; node's cluster polarity == node majority polarity (Eq.12);
     cluster sizes == E7_cross_city_themes.csv 'size' (30/30 exact)
  V4 pos_ratio in [0,1]; empty nodes == 100 - active; saved PNG dpi metadata == 300
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
RUNS = os.path.join(BASE, "runs", "E0")
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(BASE, "figures")
CITIES = [("nyc", "New York"), ("chicago", "Chicago"), ("la", "Los Angeles")]
EXPECTED_N = {"nyc": 18171, "chicago": 17853, "la": 17867}
GRID = 10
EMPTY_GRAY = "#bdbdbd"
# categorical palette: merged ids 1-5 (positive) = cool hues, 6-10 (negative) = warm hues
COOL = ["#08306b", "#2171b5", "#6baed6", "#00695c", "#54278f"]
WARM = ["#67000d", "#cb181d", "#ef6548", "#fd8d3c", "#993404"]
CLUSTER_COLORS = {**{k + 1: c for k, c in enumerate(COOL)},
                  **{k + 6: c for k, c in enumerate(WARM)}}


def build_node_table(city):
    d = os.path.join(RUNS, city)
    s1 = pd.read_csv(os.path.join(d, "dasom_sbert_result.csv"), encoding="utf-8")
    mg = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8")
    assert len(s1) == len(mg) == EXPECTED_N[city], f"V1 FAIL {city}: N={len(s1)}/{len(mg)}"
    assert (s1["text"].values == mg["text"].values).all(), f"{city}: row order mismatch between CSVs"

    df = pd.DataFrame({"node": s1["cluster"].astype(int),
                       "polarity": s1["polarity"].values,
                       "merged": mg["cluster"].astype(int)})
    # each active node must map to exactly one merged cluster
    nn = df.groupby("node")["merged"].nunique()
    assert (nn == 1).all(), f"{city}: node->merged mapping not unique: {nn[nn > 1].index.tolist()}"

    rows = []
    for node in range(GRID * GRID):
        g = df[df.node == node]
        n = len(g)
        if n == 0:
            rows.append({"city": city, "i": node // GRID, "j": node % GRID, "node_id": node,
                         "n_reviews": 0, "pos_ratio": np.nan, "merged_cluster": np.nan,
                         "cluster_polarity": ""})
            continue
        pos_ratio = float((g.polarity == "positive").mean())
        mc = int(g.merged.iloc[0])
        cpol = "positive" if mc <= 5 else "negative"
        # Eq.(12): node majority polarity (pos-share >= 0.5 -> pos) must equal its cluster's polarity group
        node_pol = "positive" if pos_ratio >= 0.5 else "negative"
        assert node_pol == cpol, f"V3 FAIL {city} node {node}: majority {node_pol} but cluster {mc} ({cpol})"
        rows.append({"city": city, "i": node // GRID, "j": node % GRID, "node_id": node,
                     "n_reviews": n, "pos_ratio": round(pos_ratio, 4),
                     "merged_cluster": mc, "cluster_polarity": cpol})
    return pd.DataFrame(rows), df


def verify(city, tab, df, e0, e7):
    # V2 vs E0_main_metrics M6 row
    active = int((tab.n_reviews > 0).sum())
    mx = 100 * tab.n_reviews.max() / tab.n_reviews.sum()
    row = e0[(e0.city == city) & (e0.model == "M6_sbert_full")].iloc[0]
    assert active == int(row.active_nodes), f"V2 FAIL {city}: active {active} vs E0 {int(row.active_nodes)}"
    assert abs(mx - float(row.max_node_pct)) <= 0.05, \
        f"V2 FAIL {city}: max_node {mx:.2f} vs E0 {row.max_node_pct}"
    # V3 cluster structure + sizes vs E7
    sizes = df.groupby("merged").size()
    assert sorted(sizes.index) == list(range(1, 11)), f"V3 FAIL {city}: clusters {sorted(sizes.index)}"
    pols = tab[tab.n_reviews > 0].groupby("merged_cluster")["cluster_polarity"].first()
    assert (pols.loc[1:5] == "positive").all() and (pols.loc[6:10] == "negative").all(), \
        f"V3 FAIL {city}: polarity groups wrong"
    exp = e7[e7.city == city].set_index("cluster")["size"]
    mism = [(int(c), int(sizes[c]), int(exp[c])) for c in range(1, 11) if int(sizes[c]) != int(exp[c])]
    assert not mism, f"V3 FAIL {city}: size mismatches (cluster, got, expected): {mism}"
    # V4
    pr = tab.pos_ratio.dropna()
    assert ((pr >= 0) & (pr <= 1)).all(), f"V4 FAIL {city}: pos_ratio out of range"
    assert int((tab.n_reviews == 0).sum()) == 100 - active, f"V4 FAIL {city}: empty-node count"
    return active, mx


def draw_stage1(ax, tab, title, annot_fs=5.2):
    ratio = np.full((GRID, GRID), np.nan)
    for _, r in tab.iterrows():
        ratio[int(r.i), int(r.j)] = r.pos_ratio
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(EMPTY_GRAY)
    im = ax.imshow(np.ma.masked_invalid(ratio), cmap=cmap, vmin=0, vmax=1)
    for _, r in tab.iterrows():
        if r.n_reviews > 0:
            ax.text(r.j, r.i, f"{int(r.n_reviews)}", ha="center", va="center",
                    fontsize=annot_fs, color="black")
    _style_grid(ax, title)
    return im


def draw_merged(ax, tab, title):
    rgb = np.ones((GRID, GRID, 3))
    for _, r in tab.iterrows():
        col = EMPTY_GRAY if r.n_reviews == 0 else CLUSTER_COLORS[int(r.merged_cluster)]
        rgb[int(r.i), int(r.j)] = matplotlib.colors.to_rgb(col)
    ax.imshow(rgb)
    for _, r in tab.iterrows():
        if r.n_reviews > 0:
            ax.text(r.j, r.i, f"{int(r.merged_cluster)}", ha="center", va="center",
                    fontsize=5.6, color="white", fontweight="bold")
    _style_grid(ax, title)


def _style_grid(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(GRID)); ax.set_yticks(range(GRID))
    ax.tick_params(labelsize=5.5, length=1.5)
    ax.set_xticks(np.arange(-0.5, GRID), minor=True)
    ax.set_yticks(np.arange(-0.5, GRID), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)


def legend_handles():
    hs = [Patch(facecolor=CLUSTER_COLORS[k], label=f"C{k} (pos)") for k in range(1, 6)]
    hs += [Patch(facecolor=CLUSTER_COLORS[k], label=f"C{k} (neg)") for k in range(6, 11)]
    hs.append(Patch(facecolor=EMPTY_GRAY, label="empty node"))
    return hs


def save(fig, name):
    for ext in ("png", "tiff"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    dpi = Image.open(os.path.join(FIG, f"{name}.png")).info.get("dpi", (0, 0))
    assert round(dpi[0]) == 300, f"V4 FAIL: {name}.png dpi={dpi}"
    print(f"  [OK] {name}.png/.tiff (dpi 300 verified)")


def main():
    e0 = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    e7 = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))
    tabs, report = {}, []
    for city, label in CITIES:
        tab, df = build_node_table(city)
        active, mx = verify(city, tab, df, e0, e7)
        tabs[city] = tab
        report.append(f"{city}: N={EXPECTED_N[city]:,} V1 PASS | active={active} max={mx:.2f}% V2 PASS "
                      f"| 10 clusters, sizes==E7 30/30, Eq12 consistent V3 PASS | V4 PASS")
        print(report[-1])

    data = pd.concat(tabs.values(), ignore_index=True)
    data.to_csv(os.path.join(FIG, "fig_E0b_som_heatmaps_data.csv"), index=False, encoding="utf-8")

    # ── main figure: 3x2 ──
    fig, axes = plt.subplots(3, 2, figsize=(8.4, 12.2))
    ims = []
    for r, (city, label) in enumerate(CITIES):
        ims.append(draw_stage1(axes[r, 0], tabs[city], f"{label} — Stage 1 (positive ratio)"))
        draw_merged(axes[r, 1], tabs[city], f"{label} — Polarity-aware merge (K=5+5)")
    cbar = fig.colorbar(ims[0], ax=[axes[r, 0] for r in range(3)], fraction=0.035, pad=0.02)
    cbar.set_label("share of positive reviews", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    save(fig, "fig_E0b_som_heatmaps")

    # ── NYC-only 1x2 variant ──
    fig2, ax2 = plt.subplots(1, 2, figsize=(8.4, 4.4))
    im = draw_stage1(ax2[0], tabs["nyc"], "New York — Stage 1 (positive ratio)", annot_fs=5.6)
    draw_merged(ax2[1], tabs["nyc"], "New York — Polarity-aware merge (K=5+5)")
    cb = fig2.colorbar(im, ax=ax2[0], fraction=0.046, pad=0.03)
    cb.set_label("share of positive reviews", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig2.legend(handles=legend_handles(), loc="lower center", ncol=6, fontsize=6.5,
                frameon=False, bbox_to_anchor=(0.5, -0.06))
    save(fig2, "fig_E0b_som_heatmap_nyc")

    print("\n=== FIG-REQ-HEATMAP verification summary ===")
    for line in report:
        print(" ", line)


if __name__ == "__main__":
    main()
