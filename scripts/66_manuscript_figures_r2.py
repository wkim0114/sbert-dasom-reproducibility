"""
66_manuscript_figures_r2.py  —  manuscript Fig. 2 to Fig. 7 (second revision), drawn from code and data
==================================================================================================================
This script draws Fig. 2-7 of the second revised manuscript.  Fig. 1 (pipeline overview, a drawing without data) is
not covered.
History: the manuscript carried earlier images of the same six figures; the drawing code of those images is not among
the project's scripts (15_paper_figures_revision.py and 21_som_heatmap_figure.py draw other versions or layouts).  The
decision letter asks for editable figures, so the six figures were drawn again here from the registered data, following
the layout, colours and wording of the earlier images, and these files replaced the earlier images in the manuscript.
Differences from the earlier images (those of the manuscript file of 2026-11-24):
    Fig. 2  reconstruction-loss box:  L_rec = ||x - x'||^2_2 / d (batch mean; Eq. 4)      (04_dasom_v2.py: nn.MSELoss())
    Fig. 3  Purity panel: the dashed line at 0.50 and the label "chance" are removed
    Fig. 7  the two-line title inside the image is removed; the two columns that enter the universal-theme criterion
            (NY-Chi, NY-LA) are printed in bold and separated from the Chi-LA and Mean columns (the earlier image printed
            the Mean column in bold, with one line before it); first row, Chi-LA prints 0.76 (13/17 = 0.7647), where
            the earlier image printed 0.77, which is what rounding the stored 0.765 a second time gives
    Fig. 2, 3 and 7: image size, font sizes, line widths and margins differ slightly.  Fig. 4 has the pixel size of the
    earlier image and differs from it in 0.5 % of the pixels; Fig. 5 is one pixel row shorter and differs in about 2 % of
    the pixels; no difference in content was found in either.  The PNG of Fig. 6 is pixel-identical to the earlier image.
Plotted numbers are read from the result files and tied to them by assert statements; typed text is limited to labels,
titles and the theme names of Table 11 (Fig. 5, Fig. 7), and Fig. 2 is a drawing whose statements were checked against
04_dasom_v2.py by reading the code.
Data:
    Fig. 3  M1-M7, M6-PM : outputs/E0_main_metrics.csv (mean, SD ddof=1 over the 3 cities, primary run)
            M8, M9 (tuned) : outputs/E2_best_settings.csv (selection rule 5<=k<=30; mean, SD over the 3 cities)
            M10            : outputs/E11_M10_primary_seed.csv (seed 42; purity/SI of the PM rows, nodes of the stage-1 rows)
    Fig. 4  runs/E0/{city}/dasom_sbert_result.csv and dasom_sbert_polarity_merged_result.csv (node counts, share of
            positive reviews, merged cluster), checked against figures/fig_E0b_som_heatmaps_data.csv (21_som_heatmap_figure.py)
    Fig. 5  outputs/E7_nyc_ctfidf_scores.csv, checked against runs/E0/nyc/dasom_sbert_polarity_merged_keywords.csv
    Fig. 6  outputs/E6_attention_stability.csv, recomputed from the 60 archived E3 runs (runs/E3, models/E3 must be present)
    Fig. 7  runs/E0/{city}/dasom_sbert_polarity_merged_keywords.csv (top-15 sets) with the matching of
            12_cross_city_themes.py recomputed here and asserted equal to outputs/E7_theme_matching.csv;
            cell values are the exact Jaccard indices rounded once to 2 decimals.
Outputs (figures/E12/manuscript_R2/): Fig2_architecture, Fig3_model_comparison, Fig4_som_maps, Fig5_nyc_ctfidf_keywords,
    Fig6_attention_stability, Fig7_cross_city_matching, each as .png and .tiff (300 dpi, RGB; TIFF with LZW), .pdf (vector,
    fonts embedded, text kept as text: the file to edit; written without a creation date) and .svg (text kept as text;
    needs the DejaVu Sans / STIX fonts of matplotlib to render the same; for Fig. 2 use the PDF, its SVG shows the
    calligraphic N only with those fonts), plus Fig3_data.csv ... Fig7_data.csv.  The heat-map cells and the colour bar
    of Fig. 4 are embedded in its PDF/SVG as 600-dpi images (the text stays text); everything else is vector.
    The public release holds the .png, .pdf and data files.  The .png, .pdf and data files come out byte-identical from
    run to run (same matplotlib and Pillow versions); the release builder draws them again and compares.
Usage: python 66_manuscript_figures_r2.py [--out DIR]      (DIR: write there instead of figures/E12/manuscript_R2/)
"""
import os, sys, io, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
if hasattr(sys.stdout, "buffer") and (sys.stdout.encoding or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUTD = os.path.join(BASE, "figures", "E12", "manuscript_R2")       # replaced by --out
DPI = 300
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "mathtext.default": "regular", "axes.unicode_minus": True})


def save(fig, name, tight=True):
    from PIL import Image
    bb = "tight" if tight else None
    png = os.path.join(OUTD, name + ".png")
    fig.savefig(png, dpi=DPI, bbox_inches=bb, facecolor="white")
    im = Image.open(png).convert("RGB")                 # no alpha channel in the raster files
    im.save(png, dpi=(DPI, DPI)); im.save(os.path.join(OUTD, name + ".tiff"), dpi=(DPI, DPI), compression="tiff_lzw")
    for ext, meta in (("pdf", {"CreationDate": None}), ("svg", {"Date": None})):     # no time stamp in the files
        fig.savefig(os.path.join(OUTD, f"{name}.{ext}"), dpi=600, bbox_inches=bb, facecolor="white", metadata=meta)   # dpi: embedded images (Fig. 4)
    plt.close(fig)
    print("  saved", name, "(.png .tiff .pdf .svg)")


# ───────────────────────────── Fig. 3 ─────────────────────────────
def fig3():
    raw = pd.read_csv(os.path.join(BASE, "outputs", "E0_main_metrics.csv"))
    e2 = pd.read_csv(os.path.join(BASE, "outputs", "E2_best_settings.csv"))
    m10 = pd.read_csv(os.path.join(BASE, "outputs", "E11_M10_primary_seed.csv"))
    assert sorted(e2.city.unique()) == ["chicago", "la", "nyc"] and set(e2.selection_rule) == {"5<=k<=30"}
    assert len(m10) == 6 and set(m10.seed) == {42}
    assert sorted(m10[m10.stage == "PM"].city) == sorted(m10[m10.stage == "stage1"].city) == ["chicago", "la", "nyc"]
    ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
    rows = []
    names = [("M1", "M1_tfidf_kmeans"), ("M2", "M2_tfidf_som"), ("M3", "M3_tfidf_dasom"), ("M4", "M4_sbert_noDenoise"),
             ("M5", "M5_sbert_noAttn"), ("M6", "M6_sbert_full"), ("M6-PM", "M6PM_polarity_merged"), ("M7", "M7_sbert_kmeans")]
    SOM = ["M2", "M3", "M4", "M5", "M6", "M10"]          # configurations with a stage-1 map: the bottom panels
    for lab, key in names:
        g = raw[raw.model == key]
        assert sorted(g.city) == ["chicago", "la", "nyc"] and set(g.seed) == {42}, key
        assert g.Purity.notna().all(), key
        p = ms(g.Purity)
        si = g.SI.dropna()
        s_ = ms(si) if len(si) == 3 else (float("nan"), float("nan"))        # M5: SI defined in one city only (collapsed)
        if lab in SOM:
            assert g.active_nodes.notna().all() and g.max_node_pct.notna().all(), key
            a, k = ms(g.active_nodes), ms(g.max_node_pct)
        else:                                            # not a SOM (or the merged stage): no node diagnostics plotted
            a = k = (float("nan"), float("nan"))
        rows.append({"model": lab, "purity_mean": p[0], "purity_sd": p[1], "si_mean": s_[0], "si_sd": s_[1],
                     "active_mean": a[0], "active_sd": a[1], "maxnode_mean": k[0], "maxnode_sd": k[1],
                     "source": "outputs/E0_main_metrics.csv"})
    g5 = raw[raw.model == "M5_sbert_noAttn"]
    assert sorted(g5.active_nodes.astype(int)) == [1, 1, 3] and int(g5.SI.notna().sum()) == 1   # "(1-3 active)", SI not reported
    # the figure data file of script 15 holds the same means and SDs (cross-check of the two routes)
    old = pd.read_csv(os.path.join(BASE, "figures", "fig_E0_model_bars_data.csv"), float_precision="round_trip").set_index("model")
    for r_, (lab, key) in zip(rows, names):
        assert np.isclose(r_["purity_mean"], old.loc[key, "Purity_mean"], atol=1e-12) and np.isclose(r_["purity_sd"], old.loc[key, "Purity_std"], atol=1e-12), key
        if lab != "M5":
            assert np.isclose(r_["si_mean"], old.loc[key, "SI_mean"], atol=1e-12) and np.isclose(r_["si_sd"], old.loc[key, "SI_std"], atol=1e-12), key
        if lab in SOM:
            assert np.isclose(r_["active_mean"], old.loc[key, "active_nodes_mean"], atol=1e-9) and np.isclose(r_["maxnode_mean"], old.loc[key, "max_node_pct_mean"], atol=1e-9), key
            assert np.isclose(r_["active_sd"], old.loc[key, "active_nodes_std"], atol=1e-9) and np.isclose(r_["maxnode_sd"], old.loc[key, "max_node_pct_std"], atol=1e-9), key
    for lab, meth in (("M8", "hdbscan"), ("M9", "bertopic")):
        g = e2[e2.method == meth]; assert sorted(g.city) == ["chicago", "la", "nyc"], meth
        p, s = ms(g.purity), ms(g.SI)
        rows.append({"model": lab, "purity_mean": p[0], "purity_sd": p[1], "si_mean": s[0], "si_sd": s[1],
                     "active_mean": np.nan, "active_sd": np.nan, "maxnode_mean": np.nan, "maxnode_sd": np.nan,
                     "source": "outputs/E2_best_settings.csv"})
    pm, st = m10[m10.stage == "PM"], m10[m10.stage == "stage1"]
    p, s, a, k = ms(pm.purity), ms(pm.SI), ms(st.active_nodes), ms(st.max_node_pct)
    rows.append({"model": "M10", "purity_mean": p[0], "purity_sd": p[1], "si_mean": s[0], "si_sd": s[1], "active_mean": a[0],
                 "active_sd": a[1], "maxnode_mean": k[0], "maxnode_sd": k[1], "source": "outputs/E11_M10_primary_seed.csv"})
    d = pd.DataFrame(rows).set_index("model")
    # values of manuscript Table 6 (3 decimals) as a regression test of the data sources
    t6 = {"M1": (0.769, 0.016), "M2": (0.793, 0.023), "M3": (0.609, -0.095), "M4": (0.780, -0.045), "M6": (0.797, -0.062),
          "M6-PM": (0.797, 0.030), "M7": (0.777, 0.059), "M8": (0.921, 0.261), "M9": (0.807, 0.049), "M10": (0.831, 0.030)}
    for m, (pu, si) in t6.items():
        assert abs(d.loc[m, "purity_mean"] - pu) < 6e-4 and abs(d.loc[m, "si_mean"] - si) < 6e-4, (m, d.loc[m].tolist())
    assert abs(d.loc["M5", "purity_mean"] - 0.535) < 6e-4
    # SDs of the three rows that do not come from the E0 table (manuscript Table 6), and the M10 node diagnostics (stage 1, seed 42)
    for m, (pu, si) in {"M8": (0.013, 0.027), "M9": (0.034, 0.008), "M10": (0.006, 0.007)}.items():
        assert abs(d.loc[m, "purity_sd"] - pu) < 6e-4 and abs(d.loc[m, "si_sd"] - si) < 6e-4, (m, d.loc[m].tolist())
    assert d.loc["M10", "active_mean"] == 100 and d.loc["M10", "active_sd"] == 0
    assert abs(d.loc["M10", "maxnode_mean"] - 2.79) < 0.006 and abs(d.loc["M10", "maxnode_sd"] - 0.30) < 0.006
    assert np.isnan(d.loc["M5", "si_mean"])             # collapsed: Silhouette not reported (Table 6)
    d.reset_index().to_csv(os.path.join(OUTD, "Fig3_data.csv"), index=False, encoding="utf-8")

    GREY, BLUE, GREEN = "#b0bec5", "#1565c0", "#2e7d32"
    col = lambda m: BLUE if m == "M6-PM" else GREEN if m == "M10" else GREY
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0))
    allm = ["M1", "M2", "M3", "M4", "M5", "M6", "M6-PM", "M7", "M8", "M9", "M10"]
    som = SOM
    panels = [(axes[0, 0], allm, "purity", "Purity ↑"),
              (axes[0, 1], allm, "si", "Silhouette (native space; model-internal) ↑"),
              (axes[1, 0], som, "active", "Active SOM nodes ρ·100 (stage-1, of 100) ↑"),
              (axes[1, 1], som, "maxnode", "Max-node share κ (stage-1, %) ↓")]
    for ax, models, key, title in panels:
        x = np.arange(len(models))
        y = d.loc[models, key + "_mean"].to_numpy(float); e = d.loc[models, key + "_sd"].to_numpy(float)
        ok = ~np.isnan(y)
        ax.bar(x[ok], y[ok], width=0.78, color=[col(m) for m, o in zip(models, ok) if o], zorder=2)
        ax.errorbar(x[ok], y[ok], yerr=e[ok], fmt="none", ecolor="black", elinewidth=1.3, capsize=2.0, capthick=1.0, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(models, rotation=45, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11); ax.grid(axis="y", alpha=0.35, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=9)
    axes[0, 0].set_ylim(0, 0.98)
    i5 = allm.index("M5")
    axes[0, 1].plot([i5 - 0.06, i5 + 0.06], [0, 0], color="black", lw=1.0, zorder=3)
    axes[0, 1].text(i5, 0.012, "collapsed\n(SI not reported)", ha="center", va="bottom", fontsize=7.5, color="#666666")
    j5 = som.index("M5")
    axes[1, 0].annotate("near-complete collapse\n(1–3 active)", xy=(j5, d.loc["M5", "active_mean"] + 2), xytext=(j5, 41),
                        ha="center", va="bottom", fontsize=8, color="#444444",
                        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0))
    axes[1, 0].set_ylim(0, 105); axes[1, 1].set_ylim(0, 105)
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    save(fig, "Fig3_model_comparison")
    return d


# ───────────────────────────── Fig. 7 ─────────────────────────────
THEMES = ["Food & breakfast satisfaction (+)", "Location–staff satisfaction (+)", "Staff warmth & comfort (+)",
          "Affective boutique praise (+)", "Rooftop & views (+)", "Front-desk service interactions (−)",
          "Billing disputes (−)", "Infrastructure & noise (−)", "Pests & hygiene incidents (−)", "Value-for-money complaints (−)"]
TOP_K, TAU = 15, 0.15


def match_one_to_one():
    """The matching of 12_cross_city_themes.py (lines 73-102), recomputed; returns exact Jaccard values.
    Exact ties are resolved as in script 12: max() keeps the first maximum, i.e. the smaller cluster id (the clusters of a
    city are in ascending id).  The negative group has such ties on the Chicago side; the other resolutions give 6 and 5
    universal themes (results_csv/UNIVERSAL_THEMES.md, section 6)."""
    def load(city):
        df = pd.read_csv(os.path.join(BASE, "runs", "E0", city, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
        out = []
        for cl, g in df.groupby("cluster"):
            g = g.sort_values("rank").head(TOP_K)
            out.append({"cluster": int(cl), "polarity": g["polarity_majority"].iloc[0], "size": int(g["cluster_size"].iloc[0]),
                        "kw": set(map(str, g["keyword"]))})
        return out
    jac = lambda a, b: len(a & b) / len(a | b) if (a | b) else 0.0
    C = {c: load(c) for c in ("nyc", "chicago", "la")}
    rows = []
    for pol in ("positive", "negative"):
        chi = [x for x in C["chicago"] if x["polarity"] == pol]; la = [x for x in C["la"] if x["polarity"] == pol]
        uc, ul = set(), set()
        for a in sorted([x for x in C["nyc"] if x["polarity"] == pol], key=lambda x: -x["size"]):
            bc = max([x for x in chi if x["cluster"] not in uc], key=lambda x: jac(a["kw"], x["kw"]))
            bl = max([x for x in la if x["cluster"] not in ul], key=lambda x: jac(a["kw"], x["kw"]))
            uc.add(bc["cluster"]); ul.add(bl["cluster"])
            jc, jl, jcl = jac(a["kw"], bc["kw"]), jac(a["kw"], bl["kw"]), jac(bc["kw"], bl["kw"])
            rows.append({"polarity": pol, "nyc_cl": a["cluster"], "chicago_cl": bc["cluster"], "la_cl": bl["cluster"],
                         "J_nyc_chi": jc, "J_nyc_la": jl, "J_chi_la": jcl, "mean_jaccard": (jc + jl + jcl) / 3,
                         "universal": bool(jc >= TAU and jl >= TAU)})
    return pd.DataFrame(rows)


def fig7():
    m = match_one_to_one()
    ref = pd.read_csv(os.path.join(BASE, "outputs", "E7_theme_matching.csv"))
    assert len(m) == len(ref) == 10
    for c in ("nyc_cl", "chicago_cl", "la_cl"):
        assert (m[c].to_numpy() == ref[c].to_numpy()).all(), c
    for c in ("J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard"):
        assert np.allclose(m[c].round(3), ref[c], atol=1e-9), c
    assert (m.universal.to_numpy() == ref.universal.to_numpy()).all() and int(m.universal.sum()) == 7
    assert ((m.mean_jaccard >= TAU) == m.universal).all()      # at tau = 0.15 both tests mark the same seven themes
    assert m.nyc_cl.tolist() == [2, 1, 3, 4, 5, 10, 8, 7, 9, 6]     # row order of Table 11 that the typed theme names follow
    assert float(M_MAX := m[["J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard"]].to_numpy().max()) <= 0.8     # colour scale not clipped
    assert all(t.endswith("(+)") == (p == "positive") and t.endswith("(−)") == (p == "negative") for t, p in zip(THEMES, m.polarity))
    m.insert(0, "theme", THEMES)
    m.to_csv(os.path.join(OUTD, "Fig7_data.csv"), index=False, encoding="utf-8")
    M = m[["J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard"]].to_numpy(float)
    CRIT_COLS = (0, 1)        # NY–Chi and NY–LA: the two overlaps of the criterion (both >= TAU), printed in bold
    fig, ax = plt.subplots(figsize=(7.9, 5.0))
    im = ax.pcolormesh(np.arange(5) - 0.5, np.arange(11) - 0.5, M, cmap="YlGn", vmin=0, vmax=0.8, edgecolors="face", linewidth=0.2)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(9.5, -0.5)
    for i in range(10):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.1,
                    color="white" if M[i, j] >= 0.5 else "black", fontweight="bold" if j in CRIT_COLS else "normal")
    ax.set_yticks(range(10)); ax.set_yticklabels([t + ("  ✓" if u else "") for t, u in zip(THEMES, m.universal)], fontsize=9.3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["NY–Chi", "NY–LA", "Chi–LA", "Mean"], fontsize=9.3)
    ax.axhline(4.5, color="black", lw=0.9, ls=":")
    ax.axvline(1.5, color="black", lw=1.2); ax.axvline(2.5, color="black", lw=0.8, ls="--")    # criterion columns | Chi–LA | Mean
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, shrink=0.74)
    cb.set_label("Top-keyword Jaccard overlap", fontsize=9.3); cb.ax.tick_params(labelsize=9.3)
    cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")
    fig.tight_layout()
    save(fig, "Fig7_cross_city_matching")
    return m


# ───────────────────────────── Fig. 2 ─────────────────────────────
def fig2():
    W, H = 2000.0, 1720.0                       # drawing units = pixels of the earlier manuscript image scaled to width 2000
    fig = plt.figure(figsize=(W / 244.0, H / 244.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    GREY, TEAL, ORNG = ("#efefed", "#777777"), ("#e0f2ec", "#0d6b55"), ("#faecd9", "#7a4a0a")
    DARK, ARW = "#1d1d1b", "#555555"

    def box(x0, y0, x1, y1, style, title, sub=None, tsize=10.5, ssize=7.7):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=12", fc=style[0], ec=style[1], lw=1.3, zorder=2))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if sub is None:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=DARK, zorder=3)
        else:
            ax.text(cx, cy - 20, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=DARK, zorder=3)
            ax.text(cx, cy + 22, sub, ha="center", va="center", fontsize=ssize, color="#444444", zorder=3)

    def arrow(p, q, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.5, color=ARW, shrinkA=0, shrinkB=0, zorder=1, **kw))

    def line(xs, ys):
        ax.plot(xs, ys, color=ARW, lw=1.5, solid_capstyle="butt", zorder=1)

    ax.add_patch(FancyBboxPatch((68, 80), 1807, 1207, boxstyle="round,pad=0,rounding_size=16", fc="none", ec="#999999", lw=1.2, ls=(0, (5, 4)), zorder=0))
    ax.text(110, 125, "Stage 1 — joint end-to-end training: two forward passes through the shared encoder", fontsize=8.6, color="#555555", va="center")
    box(730, 172, 1212, 286, GREY, "SBERT embedding", r"$x \in \mathbb{R}^{384}$ · all-MiniLM-L6-v2")
    ax.text(474, 284, "clean clustering path", ha="center", va="center", fontsize=8.6, fontweight="bold", color=TEAL[1])
    ax.text(1468, 284, "noisy reconstruction path", ha="center", va="center", fontsize=8.6, fontweight="bold", color=ORNG[1])
    line([971, 971], [286, 328]); line([474, 1468], [328, 328]); arrow((474, 328), (474, 401)); arrow((1468, 328), (1468, 401))
    # clean clustering path
    box(138, 401, 810, 520, GREY, r"Shared encoder $\mathbf{f}_{\mathbf{\theta}}$", "clean x: 384 → 256 → 128 → 384 (penult.)")
    box(138, 580, 810, 695, TEAL, "Feedforward attention", r"$\alpha = \mathrm{softmax}(\cdot) \in \mathbb{R}^{384}$, from the penult. layer")
    box(138, 755, 810, 870, TEAL, "L2-normalized context ★", r"$z = (\alpha \odot x)\,/\,\|\alpha \odot x\|_2$")
    box(138, 930, 810, 1048, TEAL, "Differentiable SOM ★", "10×10 · K-means init ★")
    for y0, y1 in ((520, 580), (695, 755), (870, 930)):
        arrow((474, y0), (474, y1))
    # noisy reconstruction path
    box(1132, 401, 1804, 520, GREY, "Add Gaussian noise", r"$\tilde{x} = x + \mathcal{N}(0, \sigma^2 I)$, σ = 0.5 (training only)")
    box(1132, 580, 1804, 695, GREY, r"Shared encoder $\mathbf{f}_{\mathbf{\theta}}$", r"noisy $\tilde{x}$: 384 → 256 → 128 → 384 → 64 (latent)")
    box(1132, 755, 1804, 870, GREY, r"Decoder $\mathbf{g}_{\mathbf{\varphi}}$", "64 → 384: reconstruct → x′")
    box(1132, 930, 1804, 1048, ORNG, "Reconstruction loss", r"$L_{\mathrm{rec}} = \|x - x'\|_2^2\,/\,d$  (batch mean; Eq. 4)")
    for y0, y1 in ((520, 580), (695, 755), (870, 930)):
        arrow((1468, y0), (1468, y1))
    ax.add_patch(FancyArrowPatch((818, 474), (1122, 632), arrowstyle="<->", mutation_scale=9, lw=1.0, color="#999999",
                                 ls=(0, (3.5, 2.5)), shrinkA=0, shrinkB=0, zorder=1))
    ax.text(971, 517, r"shared weights $\theta_e$", ha="center", va="center", fontsize=7.7, color="#777777", zorder=2)
    # total loss
    box(754, 1104, 1189, 1232, ORNG, "Total loss ★", r"$L_{\mathrm{tot}} = L_{\mathrm{clu}} + \gamma_b\,L_{\mathrm{rec}}$")
    line([474, 474], [1048, 1168]); arrow((474, 1168), (754, 1168))
    line([1468, 1468], [1048, 1168]); arrow((1468, 1168), (1189, 1168))
    ax.text(617, 1138, r"$L_{\mathrm{clu}}$", ha="center", va="center", fontsize=8.6, color="#444444")
    ax.text(1326, 1138, r"$\gamma_b\,L_{\mathrm{rec}}$", ha="center", va="center", fontsize=8.6, color="#444444")
    arrow((971, 1232), (971, 1343))
    box(470, 1343, 1473, 1443, GREY, "Stage 2 — polarity-aware merge → 5 + 5 clusters")
    ax.text(143, 1503, "then Hybrid XAI: c-TF-IDF keywords (word level) + attention-stability diagnostics", fontsize=8.2, color="#444444", va="center")
    ax.text(143, 1577, "★ SBERT-compatibility modifications: AE pre-training · L2 normalization · K-means SOM initialization · "
            r"dynamic loss balancing ($\gamma_b$)", fontsize=8.2, color="#444444", va="center")
    ax.text(143, 1650, "teal = attention-mediated clustering path (retained for comparability; dispensable under L2 — Section 5.2)",
            fontsize=8.2, color=TEAL[1], va="center")
    save(fig, "Fig2_architecture", tight=False)


# ───────────────────────────── Fig. 4 ─────────────────────────────
# typed text of this figure: city labels (panel titles) and the two registered checks per city
# (number of reviews, active Stage-1 nodes) that the node tables read from the run files must reproduce
FIG4_CITIES = [("nyc", "New York", 18171, 99), ("chicago", "Chicago", 17853, 100), ("la", "Los Angeles", 17867, 100)]


def fig4():
    """SOM maps, 2 rows x 3 cities: Stage-1 share of positive reviews with review counts (top), polarity-aware merge
    K = 5 + 5 (bottom).  Same data, colours and annotation rules as 21_som_heatmap_figure.py (3x2 layout there).
    Node tables are rebuilt from runs/E0/{city}/dasom_sbert_result.csv ('cluster' = BMU flat node id, node (i,j) = i*10+j)
    and dasom_sbert_polarity_merged_result.csv ('cluster' = merged id 1..10) and asserted against
    figures/fig_E0b_som_heatmaps_data.csv, outputs/E0_main_metrics.csv (M6 rows) and outputs/E7_cross_city_themes.csv."""
    from matplotlib.patches import Patch
    GRID, EMPTY = 10, "#bdbdbd"
    COOL = ["#08306b", "#2171b5", "#6baed6", "#00695c", "#54278f"]          # merged ids 1-5 (positive), as in script 21
    WARM = ["#67000d", "#cb181d", "#ef6548", "#fd8d3c", "#993404"]          # merged ids 6-10 (negative)
    CCOL = {**{k + 1: c for k, c in enumerate(COOL)}, **{k + 6: c for k, c in enumerate(WARM)}}
    ref = pd.read_csv(os.path.join(BASE, "figures", "fig_E0b_som_heatmaps_data.csv"))
    e0 = pd.read_csv(os.path.join(BASE, "outputs", "E0_main_metrics.csv"))
    e7 = pd.read_csv(os.path.join(BASE, "outputs", "E7_cross_city_themes.csv"))
    assert len(ref) == 3 * GRID * GRID and sorted(ref.city.unique()) == ["chicago", "la", "nyc"]
    rdylgn = plt.get_cmap("RdYlGn")
    tabs, long = {}, []
    for city, label, n_exp, act_exp in FIG4_CITIES:
        d = os.path.join(BASE, "runs", "E0", city)
        s1 = pd.read_csv(os.path.join(d, "dasom_sbert_result.csv"), encoding="utf-8")
        mg = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8")
        # V1 (script 21): totals, and the two run files hold the same reviews in the same order
        assert len(s1) == len(mg) == n_exp, (city, len(s1), len(mg))
        assert (s1["text"].values == mg["text"].values).all(), city
        assert set(s1["polarity"]) == {"positive", "negative"}, city
        node = s1["cluster"].to_numpy().astype(int); merged = mg["cluster"].to_numpy().astype(int)
        assert (node == s1["cluster"].to_numpy()).all() and node.min() >= 0 and node.max() < GRID * GRID, city
        n = np.bincount(node, minlength=GRID * GRID)
        npos = np.bincount(node[(s1["polarity"] == "positive").to_numpy()], minlength=GRID * GRID)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(n > 0, npos / n, np.nan)                         # exact share of positive reviews per node
        # the colour of a Stage-1 node is the share rounded once to 4 decimals (= pos_ratio of script 21 and of the
        # earlier manuscript image); the exact share is kept in Fig4_data.csv (value_exact)
        share4 = np.array([round(float(v), 4) for v in share])
        g = pd.DataFrame({"node": node, "merged": merged}).groupby("node")["merged"]
        assert (g.nunique() == 1).all(), city                                # each active node belongs to one merged cluster
        mcl = np.full(GRID * GRID, np.nan); mcl[g.first().index.to_numpy()] = g.first().to_numpy()
        active = int((n > 0).sum())
        # V1/V2 (script 21): totals, active nodes and max-node share against the registered values and the M6 row of E0
        assert int(n.sum()) == n_exp and active == act_exp, (city, int(n.sum()), active)
        m6 = e0[(e0.city == city) & (e0.model == "M6_sbert_full")]
        assert len(m6) == 1 and active == int(m6.active_nodes.iloc[0]), city
        assert abs(100.0 * n.max() / n.sum() - float(m6.max_node_pct.iloc[0])) <= 0.05, city
        # V3 (script 21): 5 positive + 5 negative merged clusters, node majority polarity == polarity group of its cluster
        #                 (Eq. 12), cluster sizes == E7_cross_city_themes.csv
        sizes = pd.Series(merged).value_counts()
        assert sorted(sizes.index) == list(range(1, 11)), city
        on = n > 0
        assert ((share[on] >= 0.5) == (mcl[on] <= 5)).all(), city
        assert sorted(set(mcl[on][mcl[on] <= 5])) == [1, 2, 3, 4, 5] and sorted(set(mcl[on][mcl[on] > 5])) == [6, 7, 8, 9, 10], city
        e7c = e7[e7.city == city].set_index("cluster")
        assert len(e7c) == 10 and all(int(sizes[c]) == int(e7c.loc[c, "size"]) for c in range(1, 11)), city
        assert all(e7c.loc[c, "polarity"] == ("positive" if c <= 5 else "negative") for c in range(1, 11)), city
        # V4 (script 21): shares in [0, 1], empty nodes == 100 - active
        assert ((share[on] >= 0) & (share[on] <= 1)).all() and int((~on).sum()) == GRID * GRID - active, city
        # the derived data file of script 21 must equal the node table rebuilt here from the run files
        r = ref[ref.city == city].sort_values("node_id").reset_index(drop=True)
        assert len(r) == GRID * GRID and (r.node_id.to_numpy() == np.arange(GRID * GRID)).all(), city
        assert (r.i.to_numpy() == np.arange(GRID * GRID) // GRID).all() and (r.j.to_numpy() == np.arange(GRID * GRID) % GRID).all(), city
        assert (r.n_reviews.to_numpy() == n).all(), city
        assert (np.isnan(r.pos_ratio.to_numpy(float)) == ~on).all(), city
        assert np.abs(r.pos_ratio.to_numpy(float)[on] - share4[on]).max() < 1e-12, city          # CSV: 4 decimals, rounded once
        assert np.abs(share4[on] - share[on]).max() <= 5e-5 + 1e-12, city
        assert (np.isnan(r.merged_cluster.to_numpy(float)) == ~on).all(), city
        assert (r.merged_cluster.to_numpy(float)[on] == mcl[on]).all(), city
        assert (r.cluster_polarity.fillna("").to_numpy()[on] == np.where(mcl[on] <= 5, "positive", "negative")).all(), city
        tabs[city] = (n, share4, mcl)
        for k in range(GRID * GRID):
            i, j = k // GRID, k % GRID
            base = {"city": city, "city_label": label, "i": i, "j": j, "node_id": k}
            P1, P2 = "Stage 1 (positive ratio)", "Polarity-aware merge (K = 5 + 5)"
            if n[k] == 0:
                for pan, q, v in ((P1, "n_reviews", 0), (P1, "share_positive", np.nan), (P2, "merged_cluster", np.nan)):
                    long.append({**base, "panel": pan, "quantity": q, "value": v, "value_exact": v, "printed": "", "colour": EMPTY})
                continue
            hexc = matplotlib.colors.to_hex(rdylgn(float(share4[k])))
            long.append({**base, "panel": P1, "quantity": "n_reviews", "value": int(n[k]), "value_exact": int(n[k]),
                         "printed": f"{int(n[k])}", "colour": hexc})
            long.append({**base, "panel": P1, "quantity": "share_positive", "value": float(share4[k]), "value_exact": float(share[k]),
                         "printed": "", "colour": hexc})
            long.append({**base, "panel": P2, "quantity": "merged_cluster", "value": int(mcl[k]), "value_exact": int(mcl[k]),
                         "printed": f"{int(mcl[k])}", "colour": CCOL[int(mcl[k])]})
    data = pd.DataFrame(long)
    assert len(data) == 3 * 3 * GRID * GRID
    assert int(data[data.quantity == "n_reviews"].value.sum()) == sum(c[2] for c in FIG4_CITIES) == 53891
    data.to_csv(os.path.join(OUTD, "Fig4_data.csv"), index=False, encoding="utf-8")

    # layout: axes, colour bar and legend are placed at the positions measured on the earlier manuscript image
    # (3814 x 2615 px at 300 dpi; pixels from the top-left corner), so the canvas is saved as it is (tight=False)
    W, H, S = 3814.0, 2615.0, 1134.6
    X0, YTOP, YBOT = (65.2, 1259.8, 2454.7), 82.6, 1334.8
    fig = plt.figure(figsize=(W / DPI, H / DPI))
    place = lambda x0, y0, w, h: fig.add_axes([x0 / W, 1 - (y0 + h) / H, w / W, h / H])

    def style(ax, title):
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(GRID)); ax.set_yticks(range(GRID))
        ax.tick_params(labelsize=5.5, length=1.5)
        ax.set_xticks(np.arange(-0.5, GRID), minor=True); ax.set_yticks(np.arange(-0.5, GRID), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", length=0)

    cmap = rdylgn.copy(); cmap.set_bad(EMPTY)
    im = None
    for c, (city, label, _, _) in enumerate(FIG4_CITIES):
        n, share4, mcl = tabs[city]
        dc = data[data.city == city]
        ax = place(X0[c], YTOP, S, S)
        im = ax.imshow(np.ma.masked_invalid(share4.reshape(GRID, GRID)), cmap=cmap, vmin=0, vmax=1)
        for k in np.flatnonzero(n > 0):
            ax.text(k % GRID, k // GRID, f"{int(n[k])}", ha="center", va="center", fontsize=5.0, color="black")
        style(ax, f"{label} — Stage 1 (positive ratio)")
        # what is drawn == what Fig4_data.csv holds (annotations in node order; one text per active node)
        assert [t.get_text() for t in ax.texts] == [v for v in dc[dc.quantity == "n_reviews"].printed if v != ""], city
        assert sum(int(t.get_text()) for t in ax.texts) == FIG4_CITIES[c][2] and len(ax.texts) == FIG4_CITIES[c][3], city
        assert np.array_equal(im.get_array().filled(np.nan).ravel(), dc[dc.quantity == "share_positive"].value.to_numpy(float),
                              equal_nan=True), city
        ax = place(X0[c], YBOT, S, S)
        rgb = np.ones((GRID, GRID, 3))
        for k in range(GRID * GRID):
            rgb[k // GRID, k % GRID] = matplotlib.colors.to_rgb(EMPTY if n[k] == 0 else CCOL[int(mcl[k])])
        ax.imshow(rgb)
        for k in np.flatnonzero(n > 0):
            ax.text(k % GRID, k // GRID, f"{int(mcl[k])}", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
        style(ax, f"{label} — Polarity-aware merge (K = 5 + 5)")
        assert [t.get_text() for t in ax.texts] == [v for v in dc[dc.quantity == "merged_cluster"].printed if v != ""], city
        assert len(ax.texts) == FIG4_CITIES[c][3], city
    cbar = fig.colorbar(im, cax=place(3623.6, 163.0, 35.0, 974.0))
    cbar.set_label("share of positive reviews", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    hs = [Patch(facecolor=CCOL[k], label=f"C{k} (pos)") for k in range(1, 6)]
    hs += [Patch(facecolor=CCOL[k], label=f"C{k} (neg)") for k in range(6, 11)]
    hs.append(Patch(facecolor=EMPTY, label="empty node"))
    fig.legend(handles=hs, loc="lower center", ncol=11, fontsize=7, frameon=False, borderaxespad=0,
               bbox_to_anchor=(1907.15 / W, 1 - 2600.3 / H))
    save(fig, "Fig4_som_maps", tight=False)
    # V4 (script 21): the saved PNG is 300 dpi; and it has the pixel size of the earlier manuscript image
    from PIL import Image
    with Image.open(os.path.join(OUTD, "Fig4_som_maps.png")) as png:
        assert round(png.info["dpi"][0]) == DPI == 300 and png.size == (int(W), int(H)), (png.info.get("dpi"), png.size)
    return data


# ───────────────────────────── Fig. 5 ─────────────────────────────
# TYPED TEXT OF FIG. 5 (the only typed text of this figure; copied character for character from the earlier manuscript image).
# FIG5_THEMES[i] is the theme name in the panel title of New York merged cluster C(i+1): C1-C5 positive, C6-C10 negative.
FIG5_THEMES = ["Location–staff satisfaction", "Food & breakfast", "Staff warmth & comfort", "Affective boutique praise",
               "Rooftop & views", "Value-for-money complaints", "Infrastructure & noise", "Billing disputes",
               "Pests & hygiene", "Front-desk service"]
FIG5_SUPTITLE = "New York: top-8 c-TF-IDF keywords per merged cluster (top row: positive C1–C5; bottom row: negative C6–C10)"
FIG5_XLABEL = "c-TF-IDF score"


def fig5():
    TOP_N = 8                                              # bars per panel (the eight highest-scoring terms)
    run_dir = os.path.join(BASE, "runs", "E0", "nyc")
    d = pd.read_csv(os.path.join(BASE, "outputs", "E7_nyc_ctfidf_scores.csv"), encoding="utf-8", keep_default_na=False)
    run = pd.read_csv(os.path.join(run_dir, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8", keep_default_na=False)
    assert ("top-%d " % TOP_N) in FIG5_SUPTITLE and "positive C1–C5" in FIG5_SUPTITLE and "negative C6–C10" in FIG5_SUPTITLE
    lab = pd.read_csv(os.path.join(run_dir, "dasom_sbert_polarity_merged_result.csv"), usecols=["cluster"], encoding="utf-8")
    # (a) the derived CSV is the rank <= 10 part of the run file (24_e7_appendix.py, block A3), value for value
    assert list(d.columns) == ["cluster", "polarity", "size", "rank", "keyword", "score"] and len(d) == 100
    assert sorted(d.cluster.unique()) == list(range(1, 11)) and sorted(run.cluster.unique()) == list(range(1, 11))
    assert (run.groupby("cluster")["rank"].apply(list).map(lambda v: sorted(v) == list(range(1, 16)))).all()
    ref = run[run["rank"] <= 10].sort_values(["cluster", "rank"]).reset_index(drop=True)
    dd = d.sort_values(["cluster", "rank"]).reset_index(drop=True)
    assert (dd["rank"].to_numpy() == np.tile(np.arange(1, 11), 10)).all()
    assert (dd.cluster.to_numpy() == ref.cluster.to_numpy()).all() and (dd["rank"].to_numpy() == ref["rank"].to_numpy()).all()
    assert (dd.keyword.astype(str).to_numpy() == ref.keyword.astype(str).to_numpy()).all()
    assert (dd.score.to_numpy(float) == ref.ctfidf_score.to_numpy(float)).all()          # exact, no tolerance
    assert (dd.polarity.to_numpy() == ref.polarity_majority.to_numpy()).all()
    assert (dd["size"].to_numpy() == ref.cluster_size.to_numpy()).all()
    # (b) cluster sizes = number of New York reviews assigned to each merged cluster in the run
    n_run = lab.cluster.value_counts()
    assert d.groupby("cluster")["size"].nunique().eq(1).all()
    size = d.groupby("cluster")["size"].first()
    assert all(int(size[c]) == int(n_run[c]) for c in range(1, 11)) and int(size.sum()) == len(lab)
    # (c) panel order of the figure: C1-C5 positive (top row), C6-C10 negative (bottom row)
    pol = d.groupby("cluster")["polarity"].first()
    assert d.groupby("cluster")["polarity"].nunique().eq(1).all()
    assert list(pol.loc[1:5]) == ["positive"] * 5 and list(pol.loc[6:10]) == ["negative"] * 5
    # (d) rank 1..8 are the eight highest-scoring terms of the cluster (of all 15 terms of the run file), in this order
    for cl, g in run.groupby("cluster"):
        g = g.sort_values("rank")
        s = g.ctfidf_score.to_numpy(float)
        assert (np.diff(s) <= 0).all() and s[TOP_N - 1] > 0, cl
        assert s[TOP_N - 1] >= s[TOP_N:].max(), cl
        assert g.keyword.is_unique, cl
    # (e) typed theme names: one per cluster, and each is the short form of the Table 11 name used in Fig. 7 (THEMES)
    assert len(FIG5_THEMES) == 10 and len(set(FIG5_THEMES)) == 10
    e7 = pd.read_csv(os.path.join(BASE, "outputs", "E7_theme_matching.csv"))
    assert sorted(e7.nyc_cl) == list(range(1, 11)) and len(THEMES) == len(e7)
    for long_name, cl, p in zip(THEMES, e7.nyc_cl, e7.polarity):
        assert long_name.startswith(FIG5_THEMES[int(cl) - 1]) and p == pol[int(cl)], (long_name, cl)

    top = dd[dd["rank"] <= TOP_N].copy()
    assert len(top) == 10 * TOP_N
    top.insert(0, "panel", ["C%d" % c for c in top.cluster])
    top.insert(3, "theme", [FIG5_THEMES[c - 1] for c in top.cluster])
    top["source"] = "E7_nyc_ctfidf_scores.csv"
    top = top[["panel", "cluster", "polarity", "theme", "size", "rank", "keyword", "score", "source"]]
    top.to_csv(os.path.join(OUTD, "Fig5_data.csv"), index=False, encoding="utf-8")

    GREEN, RED = "#3d8c55", "#bd3b4b"                      # bar colours measured in the earlier manuscript image
    fig, axes = plt.subplots(2, 5, figsize=(12.0, 6.4))
    fig.subplots_adjust(left=0.06, right=0.9897, top=0.8485, bottom=0.0695, wspace=0.6, hspace=0.3)
    for cl, ax in zip(range(1, 11), axes.ravel()):
        g = top[top.cluster == cl].sort_values("rank")
        y = np.arange(TOP_N)
        bars = ax.barh(y, g.score.to_numpy(float), height=0.8, color=GREEN if pol[cl] == "positive" else RED)
        ax.set_yticks(y); ax.set_yticklabels(list(g.keyword), fontsize=8)
        ax.invert_yaxis()                                  # rank 1 on top
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title("C%d · %s\n(n = %s)" % (cl, FIG5_THEMES[cl - 1], format(int(size[cl]), ",")), fontsize=8.5)
        # (f) what is drawn equals the source: bar lengths, bar order, tick labels and the n of the title
        src = run[run.cluster == cl].sort_values("rank").head(TOP_N)
        assert [b.get_width() for b in bars] == list(src.ctfidf_score.astype(float)), cl
        assert np.allclose([b.get_y() + b.get_height() / 2 for b in bars], np.arange(TOP_N), atol=1e-12) and all(b.get_x() == 0 for b in bars), cl
        assert [t.get_text() for t in ax.get_yticklabels()] == list(src.keyword.astype(str)), cl
        assert ax.get_title().endswith("(n = %s)" % format(int(n_run[cl]), ",")), cl
        assert ax.get_ylim()[0] > ax.get_ylim()[1] and ax.get_xlim()[0] == 0.0, cl
    fig.suptitle(FIG5_SUPTITLE, fontsize=10, x=0.5, y=0.98)
    fig.text(0.5, 0.001, FIG5_XLABEL, ha="center", va="bottom", fontsize=9)
    save(fig, "Fig5_nyc_ctfidf_keywords")
    return top


# ───────────────────────────── Fig. 6 ─────────────────────────────
FIG6_CITIES = [("nyc", "New York"), ("chicago", "Chicago"), ("la", "Los Angeles")]     # tick labels (typed)


def fig6():
    """Attention-weight stability (manuscript Fig. 6): plotted values = outputs/E6_attention_stability.csv (4 decimals, written by
    11_attention_stability.py), each one recomputed here from the E3 run files (models/E3, runs/E3; 20 seeded resamples per city)
    with the code of 11_attention_stability.py (lines 50-55, 74-93, 117-141) and asserted equal after rounding to 4 decimals."""
    import itertools
    from scipy.cluster.hierarchy import linkage, fcluster
    df = pd.read_csv(os.path.join(BASE, "outputs", "E6_attention_stability.csv"))
    assert df.equals(pd.read_csv(os.path.join(BASE, "figures", "fig_E6_attention_data.csv")))     # figure data file = E6 table
    cities = [c for c, _ in FIG6_CITIES]
    wc = df[(df.analysis == "within_city") & (df.threshold == "1.0x")].set_index("city")
    cc = df[df.analysis == "cluster_consistency"].set_index("city")
    en = df[df.analysis == "entropy"].set_index("city")
    for t in (wc, cc, en):
        assert sorted(t.index) == sorted(cities) and len(t) == 3
        assert set(t.n_runs.astype(int)) == {20}
    n_runs = int(wc.n_runs.iloc[0])
    assert set(wc.n_empty_active_sets.astype(int)) == {0}          # no undefined Jaccard among the pairs at the 1.0x threshold
    assert en.entropy_uniform_bound.nunique() == 1
    bound = float(en.entropy_uniform_bound.iloc[0])

    # ---- recomputation from the run files (the derived CSV must be what the runs give) ----
    def merge_pm(som_w, labels, pol, k_pos=5, k_neg=5):
        """polarity_aware_merge of 05_evaluation_v2.py (lines 298-365), recomputed."""
        node_pol = {}
        for node in range(som_w.shape[0]):
            msk = labels == node
            if msk.sum() > 0:
                node_pol[node] = "pos" if pol[msk].mean() >= 0.5 else "neg"
        full = {}
        for grp, k, off in (("pos", k_pos, 0), ("neg", k_neg, k_pos)):
            nodes = sorted(nd for nd, p in node_pol.items() if p == grp)
            if len(nodes) >= 2:
                cl = fcluster(linkage(som_w[nodes], method="average", metric="cosine"), t=min(k, len(nodes)), criterion="maxclust")
                full.update({nd: int(cl[i]) + off for i, nd in enumerate(nodes)})
            elif nodes:
                full[nodes[0]] = 1 + off
        return np.array([full.get(l, 0) for l in labels])

    jac = lambda a, b: len(a & b) / len(a | b) if (a | b) else np.nan
    D = None
    exact = {}
    for city in cities:
        sets, cons, ents = [], [], []
        for s in range(n_runs):
            md = os.path.join(BASE, "models", "E3", city, f"seed{s}")
            fa = os.path.join(BASE, "runs", "E3", city, f"seed{s}", "dasom_sbert_attention_weights.npy")
            assert os.path.exists(fa) and os.path.exists(os.path.join(md, "alpha_mean.npy")), (city, s)
            am = np.load(os.path.join(md, "alpha_mean.npy"))
            A = np.load(fa).astype(np.float32)
            D = am.shape[0] if D is None else D
            assert am.shape == (D,) and A.shape[1] == D
            assert np.allclose(A.mean(axis=0), am, rtol=0, atol=1e-6), (city, s)      # alpha_mean.npy = mean row of the matrix
            sets.append(set(np.where(am > 1.0 / D)[0].tolist()))                     # active set at 1.0x uniform
            merged = merge_pm(np.load(os.path.join(md, "som_weights.npy")), np.load(os.path.join(md, "stage1_labels.npy")),
                              np.load(os.path.join(md, "pol_int.npy")))
            profs = [A[merged == c].mean(axis=0) for c in np.unique(merged) if (merged == c).sum() >= 10]
            assert len(profs) >= 2, (city, s)
            cons.append(float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(profs, 2)])))
            ents.append(float(-(A * np.log(A + 1e-12)).sum(axis=1).mean()))
        jj = [jac(a, b) for a, b in itertools.combinations(sets, 2)]
        assert len(sets) == len(cons) == len(ents) == n_runs and len(jj) == n_runs * (n_runs - 1) // 2 and not np.isnan(jj).any()
        exact[city] = {"jaccard": (float(np.mean(jj)), float(np.std(jj, ddof=1))),
                       "pearson": (float(np.mean(cons)), float(np.std(cons, ddof=1))),
                       "entropy": (float(np.mean(ents)), float(np.std(ents, ddof=1)))}
    assert D == 384 and abs(bound - round(float(np.log(D)), 4)) < 1e-9             # uniform bound = ln(384)

    csvv = {c: {"jaccard": (float(wc.loc[c, "jaccard_mean"]), float(wc.loc[c, "jaccard_std"])),
                "pearson": (float(cc.loc[c, "pearson_mean"]), float(cc.loc[c, "pearson_std"])),
                "entropy": (float(en.loc[c, "entropy_mean"]), float(en.loc[c, "entropy_std"]))} for c in cities}
    rows = []
    panel_of = {"jaccard": "left", "pearson": "centre", "entropy": "right"}
    for key in ("jaccard", "pearson", "entropy"):
        for c, lab in FIG6_CITIES:
            for i, stat in enumerate(("mean", "sd")):
                v, e = csvv[c][key][i], exact[c][key][i]
                assert abs(round(e, 4) - v) < 1e-9, (key, c, stat, v, e)               # CSV value = run-file value, 4 decimals
                rows.append({"panel": panel_of[key], "quantity": key, "city": c, "city_label": lab, "stat": stat, "value": v,
                             "value_recomputed_from_runs": e, "n_runs": n_runs, "source": "outputs/E6_attention_stability.csv"})
    assert abs(float(en.loc["nyc", "entropy_ratio"]) - round(exact["nyc"]["entropy"][0] / float(np.log(D)), 4)) < 1e-9
    rows.append({"panel": "right", "quantity": "entropy_uniform_bound", "city": "all", "city_label": "all", "stat": "bound",
                 "value": bound, "value_recomputed_from_runs": float(np.log(D)), "n_runs": n_runs,
                 "source": "outputs/E6_attention_stability.csv"})
    d = pd.DataFrame(rows)
    assert len(d) == 19
    d.to_csv(os.path.join(OUTD, "Fig6_data.csv"), index=False, encoding="utf-8")

    # ---- drawing (layout, colours and wording of the earlier manuscript image) ----
    bound_txt = f"{float(np.log(D)):.2f}"                              # rounded once from the exact value
    assert bound_txt == f"{bound:.2f}"
    panels = [("jaccard", "#d95f02", "Across-resample active-set Jaccard", f"Jaccard overlap (mean ± SD, {n_runs} seeded resamples)", (0, 1)),
              ("pearson", "#1b7837", "Within-run cluster-profile consistency", "Pearson r (mean ± SD)", (0, 1.05)),
              ("entropy", "#5e6bc4", "Attention entropy vs. uniform", "Mean entropy (nats)", (5.4, 6.0))]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    x = np.arange(len(cities))
    for ax, (key, colr, title, ylab, ylim) in zip(axes, panels):
        y = np.array([csvv[c][key][0] for c in cities]); e = np.array([csvv[c][key][1] for c in cities])
        assert (y - e > ylim[0]).all() and (y + e < ylim[1]).all()                   # no bar or whisker is cut by the axis limits
        ax.bar(x, y, width=0.8, yerr=e, color=colr, capsize=4, error_kw=dict(ecolor="black", elinewidth=1.5, capthick=1.0))
        ax.set_ylim(*ylim)
        ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in FIG6_CITIES], fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_title(title, fontsize=10); ax.set_ylabel(ylab, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_color("#bbbbbb"); ax.spines[sp].set_alpha(0.6)
    assert panels[2][4][0] < bound < panels[2][4][1]                    # the uniform bound lies inside the entropy axis
    axes[2].axhline(bound, color="red", ls="--", lw=1.2, label=f"uniform bound ln({D}) = {bound_txt}")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout(pad=0.972)                                        # = 1.08 x 9 pt, the padding of the earlier manuscript image
    save(fig, "Fig6_attention_stability")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output folder (default: figures/E12/manuscript_R2 under the workspace)")
    args = ap.parse_args()
    if args.out:
        OUTD = os.path.abspath(args.out)
    os.makedirs(OUTD, exist_ok=True)
    print("[66] drawing manuscript Fig. 2 to Fig. 7 in", OUTD)
    fig2()
    d = fig3()
    fig4()
    fig5()
    fig6()
    m = fig7()
    print(d.round(4).to_string())
    print(m[["theme", "J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard", "universal"]].round(4).to_string())
