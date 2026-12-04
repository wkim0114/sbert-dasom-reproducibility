"""
48_e12_3_heatmaps.py  —  E12-3 step 4 figures: fig_E12_3_<metric>_<model>.png (rows = grid, cols = K, one panel per city)
=========================================================================================================================
Input : outputs/E12/E12_3_m10_summary_gridK.csv (from 43; per city x grid x K means over 21 seeds + seed-pair ARI).
        For AF/M6PM grids (if/when run) pass --summary <csv> --model <tag>; the layout is identical.
Design: magnitude -> ONE sequential hue (Blues, light -> dark), shared colour scale across the city panels of a metric,
        every cell annotated (mean of seeds; ink switches to white on dark cells), recessive axes, no rainbow.
        universal_themes is a cross-city count (identical in every city row) -> single panel.
Output: figures/E12/fig_E12_3_<metric>_<model>.png/.tiff at 300 dpi (dpi asserted), one file per metric.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KORD = ["3+3", "4+4", "5+5", "6+6", "8+8"]
GRIDS = [6, 8, 10, 12, 15]
CITY_NAME = {"nyc": "New York", "chicago": "Chicago", "la": "Los Angeles", "pooled": "pooled (3 cities)"}
def metrics_for(model):
    """Titles carry the seed count of the model's sweep: M10 = 21 init seeds (210 pairs), AF / M6PM = 5 (10 pairs)."""
    n = 21 if model == "M10" else 5
    pairs = n * (n - 1) // 2
    return {   # column -> (title, value format, note)
        "merged_purity_mean": (f"Polarity-merged purity (mean of {n} seeds; invariant to K by construction)", "{:.3f}", ""),
        "merged_SI_mean": (f"Silhouette after merge (mean of {n} seeds)", "{:.3f}", ""),
        "merged_DBI_mean": (f"Davies-Bouldin after merge (mean of {n} seeds; lower is better)", "{:.2f}", ""),
        "theme_jaccard_mean": (f"Theme Jaccard vs E0 primary M6PM themes (Hungarian; mean of {n} seeds)", "{:.3f}", ""),
        "ari_merged": (f"Seed-pair ARI of the merged partition ({pairs} pairs, identical data)", "{:.3f}", ""),
        "universal_themes_mean": (f"Cross-city universal themes at tau = 0.15 (mean of {n} seeds; max = 2K)", "{:.1f}", "single panel"),
    }


def draw(df, col, title, fmt, model, out_name, fig_dir):
    panels = ["pooled"] if col == "universal_themes_mean" else C.CITIES
    grids = [g for g in GRIDS if g in set(df.grid.unique())]          # M10: 6/8/10/12/15; AF, M6PM: 6/10/15 (E12-B ①)
    vals = {c: df[df.city == c].pivot(index="grid", columns="K", values=col).reindex(index=grids, columns=KORD) for c in panels}
    allv = np.concatenate([v.values.ravel() for v in vals.values()])
    vmin, vmax = float(np.nanmin(allv)), float(np.nanmax(allv))
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n + 1.1, 3.6), squeeze=False)
    cmap = plt.get_cmap("Blues")
    for ax, c in zip(axes[0], panels):
        M = vals[c].values.astype(float)
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    continue
                frac = 0.5 if vmax == vmin else (v - vmin) / (vmax - vmin)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.6,
                        color="white" if frac > 0.6 else "#1a1a1a")
        ax.set_xticks(range(len(KORD))); ax.set_xticklabels(KORD, fontsize=6.5)
        ax.set_yticks(range(len(grids))); ax.set_yticklabels([f"{g}x{g}" for g in grids], fontsize=6.5)
        ax.set_xlabel("merge K (pos + neg)", fontsize=7)
        if c == panels[0]:
            ax.set_ylabel("SOM grid", fontsize=7)
        ax.set_title(CITY_NAME[c], fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    fig.suptitle(f"{model}: {title}", fontsize=8.5, y=0.99)
    for ext in ("png", "tiff"):
        fig.savefig(os.path.join(fig_dir, f"{out_name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    dpi = Image.open(os.path.join(fig_dir, f"{out_name}.png")).info.get("dpi", (0, 0))
    assert round(dpi[0]) == 300, f"{out_name}: dpi {dpi}"
    print(f"  [fig] {out_name}.png/.tiff (300 dpi verified)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=None, help="default: E12_3_m10_summary_gridK.csv (M10) or E12_3_<model>_summary_gridK.csv")
    ap.add_argument("--model", default="M10")
    args = ap.parse_args()
    if args.summary is None:
        stem = "E12_3_m10_summary" if args.model == "M10" else f"E12_3_{args.model}_summary"
        args.summary = os.path.join(C.OUT, f"{stem}_gridK.csv")
    df = pd.read_csv(args.summary, encoding="utf-8")
    if "model" in df.columns:
        assert (df.model == args.model).all(), f"summary file is for {df.model.unique()}, not {args.model}"
    assert set(KORD) <= set(df.K.unique()) and set(df.grid.unique()) <= set(GRIDS) and len(df.grid.unique()) >= 2
    for col, (title, fmt, _) in metrics_for(args.model).items():
        name = col.replace("_mean", "")
        draw(df, col, title, fmt, args.model, f"fig_E12_3_{name}_{args.model}", C.FIG)
    print("[DONE] E12-3 heatmaps", args.model)


if __name__ == "__main__":
    main()
