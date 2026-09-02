import os
"""
15_paper_figures_revision.py  —  revision figures (KBS: 300 dpi, PNG+TIFF, NOT pdf)
====================================================================================
Generates publication figures from the revision experiment outputs. Each figure also
dumps its underlying data CSV next to it (editable source per KBS checklist).

Figures (data-driven; architecture schematic is done separately in Claude AI):
  fig_E1_agreement      star-vs-text confusion matrices + kappa (E1)
  fig_E0_model_bars     4-metric model comparison, 3-city mean+/-std, collapse annotated (E0)
  fig_E2_noise_frontier noise% vs #clusters frontier, HDBSCAN+BERTopic, all cells (E2)
  fig_E3_significance   per-city M6PM-M7 purity diff (box + points) + pooled CI (E3)
  fig_E5_merge          PM vs NM purity + mixed-cluster review share (E5)
  fig_E6_attention      across-seed instability vs within-run stability + entropy (E6)
  fig_E7_themes         cross-city theme Jaccard heatmap (E7)
  fig_E4_ablation       component ablation purity + collapse rate (E4; --only fig_E4_ablation after E4 done)

Usage:
  python 15_paper_figures_revision.py                 # all currently-available figures
  python 15_paper_figures_revision.py --only fig_E4_ablation
  python 15_paper_figures_revision.py --tiff          # also write 300dpi TIFF copies
"""
import argparse, json, os, sys, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(BASE, "figures")
CITIES = ["nyc", "chicago", "la"]
CITY_LABEL = {"nyc": "NYC", "chicago": "Chicago", "la": "LA"}
DPI = 300
SAVE_TIFF = False
plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.dpi": DPI,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, name, data=None):
    os.makedirs(FIG, exist_ok=True)
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.95))   # leave headroom for suptitle; fixes row overlap
    except Exception:
        pass
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=DPI)
    if SAVE_TIFF:
        fig.savefig(os.path.join(FIG, name + ".tiff"), dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    if data is not None:
        data.to_csv(os.path.join(FIG, name + "_data.csv"), index=False, encoding="utf-8")
    print(f"  [OK] {name}.png" + (" (+tiff)" if SAVE_TIFF else "") + (" (+data)" if data is not None else ""))


def _exists(*names):
    return all(os.path.exists(os.path.join(OUT, n)) for n in names)


# ── E1 ──────────────────────────────────────────────────────────────────────
def fig_E1_agreement():
    if not _exists("E1_confusion_matrices.json", "E1_rating_text_agreement.csv"):
        print("  [skip] fig_E1_agreement (missing E1 outputs)"); return
    conf = json.load(open(os.path.join(OUT, "E1_confusion_matrices.json"), encoding="utf-8"))
    agg = pd.read_csv(os.path.join(OUT, "E1_rating_text_agreement.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, city in zip(axes, CITIES):
        key = f"{city}|SiEBERT"
        cm = np.array(conf[key]["matrix"], float)
        cmn = cm / cm.sum() * 100
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=60)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cmn[i,j]:.1f}%", ha="center", va="center",
                        color="white" if cmn[i, j] > 30 else "black", fontweight="bold")
        k = float(agg[(agg.city == city) & (agg.classifier == "SiEBERT")].cohen_kappa.iloc[0])
        ax.set_title(f"{CITY_LABEL[city]}  (κ={k:.3f})")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pos", "neg"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["pos", "neg"])
        ax.set_xlabel("SiEBERT text"); ax.set_ylabel("star polarity"); ax.grid(False)
    fig.suptitle("E1: Star polarity vs SiEBERT text sentiment (pooled κ=0.917)", fontsize=12)
    _save(fig, "fig_E1_agreement", agg)


# ── E0 ──────────────────────────────────────────────────────────────────────
def fig_E0_model_bars():
    if not _exists("E0_main_metrics.csv"):
        print("  [skip] fig_E0_model_bars"); return
    df = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    order = ["M1_tfidf_kmeans", "M2_tfidf_som", "M3_tfidf_dasom", "M4_sbert_noDenoise",
             "M5_sbert_noAttn", "M6_sbert_full", "M6PM_polarity_merged", "M7_sbert_kmeans",
             "M8_sbert_hdbscan", "M9_bertopic"]
    short = {m: m.split("_")[0].replace("M6PM", "M6-PM") for m in order}
    metrics = [("Purity", "Purity ↑", False), ("SI", "Silhouette ↑", False),
               ("active_nodes", "Active nodes ↑", False), ("max_node_pct", "Max-node % ↓", True)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    rows_data = []
    for ax, (col, title, _) in zip(axes.flat, metrics):
        means = [pd.to_numeric(df[df.model == m][col], errors="coerce").mean() for m in order]
        stds = [pd.to_numeric(df[df.model == m][col], errors="coerce").std(ddof=1) for m in order]
        colors = ["#b0bec5"] * len(order)
        colors[order.index("M6PM_polarity_merged")] = "#1565c0"
        colors[order.index("M5_sbert_noAttn")] = "#c62828"
        bars = ax.bar(range(len(order)), means, yerr=stds, capsize=2, color=colors, edgecolor="white")
        ax.set_title(title)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([short[m] for m in order], rotation=45, ha="right", fontsize=8)
        if col == "Purity":
            ax.axhline(0.5, ls="--", c="gray", lw=0.8)
            ax.text(0.2, 0.51, "chance", fontsize=7, color="gray")
        rows_data.append(pd.DataFrame({"model": order, f"{col}_mean": means, f"{col}_std": stds}))
    # annotate M5 collapse
    axes.flat[2].annotate("collapse", xy=(4, 1.7), xytext=(4, 40), fontsize=8, color="#c62828",
                          ha="center", arrowprops=dict(arrowstyle="->", color="#c62828"))
    fig.suptitle("E0: 3-city model comparison (mean±std; blue=proposed M6-PM, red=−attention collapse)", fontsize=12)
    data = rows_data[0]
    for d in rows_data[1:]:
        data = data.merge(d, on="model")
    _save(fig, "fig_E0_model_bars", data)


# ── E2 ──────────────────────────────────────────────────────────────────────
def fig_E2_noise_frontier():
    if not _exists("E2_hdbscan_sweep.csv", "E2_bertopic_sweep.csv"):
        print("  [skip] fig_E2_noise_frontier"); return
    h = pd.read_csv(os.path.join(OUT, "E2_hdbscan_sweep.csv"))
    b = pd.read_csv(os.path.join(OUT, "E2_bertopic_sweep.csv"))
    if "error" in h.columns:
        h = h[h.error.isna()]
    if "error" in b.columns:
        b = b[b.error.isna()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, dfm, kcol, title in [(axes[0], h, "n_clusters", "HDBSCAN (288 cells)"),
                                 (axes[1], b, "n_topics", "BERTopic (48 cells)")]:
        for city, mk in zip(CITIES, ["o", "s", "^"]):
            g = dfm[dfm.city == city]
            ax.scatter(g[kcol], g["noise_pct"], s=28, marker=mk, alpha=0.6, label=CITY_LABEL[city])
        ax.axvspan(5, 30, color="green", alpha=0.07)
        ax.text(13, 40, "usable k\n(5–30)", ha="center", fontsize=8, color="green")
        ax.axhline(0, color="#1565c0", ls="--", lw=1.2)
        ax.text(0.98, 0.05, "M6-PM: 0% noise, k=10", color="#1565c0", fontsize=8,
                ha="right", va="bottom", transform=ax.transAxes)
        ax.set_xscale("symlog"); ax.set_title(title)
        ax.set_xlabel("# clusters/topics"); ax.set_ylabel("noise discarded (%)"); ax.legend(fontsize=8)
    fig.suptitle("E2: density-baseline coverage–granularity frontier (usable k ⇒ high noise; low noise ⇒ k=2)", fontsize=11)
    _save(fig, "fig_E2_noise_frontier", pd.concat([h.assign(method="hdbscan"), b.assign(method="bertopic")]))


# ── E3 ──────────────────────────────────────────────────────────────────────
def fig_E3_significance():
    if not _exists("E3_seed_metrics.csv"):
        print("  [skip] fig_E3_significance"); return
    df = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))
    piv = df.pivot_table(index=["city", "seed"], columns="model", values="purity").dropna()
    piv["diff"] = piv["M6PM"] - piv["M7"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    data = [piv.loc[c, "diff"].values for c in CITIES] + [piv["diff"].values]
    labels = [CITY_LABEL[c] for c in CITIES] + ["Pooled"]
    bp = ax.boxplot(data, labels=labels, showmeans=True, widths=0.55, patch_artist=True)
    for patch, c in zip(bp["boxes"], ["#90caf9", "#90caf9", "#90caf9", "#1565c0"]):
        patch.set_facecolor(c)
    for i, d in enumerate(data, 1):
        ax.scatter(np.random.RandomState(0).normal(i, 0.06, len(d)), d, s=10, c="k", alpha=0.4, zorder=3)
    ax.axhline(0, color="red", ls="--", lw=1)
    ax.set_ylabel("Purity advantage  (M6-PM − M7)")
    ax.set_title("E3: 20-seed purity advantage per city\nNYC/LA significant (Bonferroni p<1e-4); Chicago equivalent")
    _save(fig, "fig_E3_significance", piv.reset_index())


# ── E5 ──────────────────────────────────────────────────────────────────────
def fig_E5_merge():
    if not _exists("E5_merge_comparison.csv"):
        print("  [skip] fig_E5_merge"); return
    df = pd.read_csv(os.path.join(OUT, "E5_merge_comparison.csv"))
    g = df.groupby("method")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    methods = ["NM", "PM"]
    colors = ["#9e9e9e", "#1565c0"]
    pur = [g.get_group(m).purity.mean() for m in methods]
    pur_e = [g.get_group(m).purity.std(ddof=1) for m in methods]
    axes[0].bar(methods, pur, yerr=pur_e, capsize=4, color=colors)
    axes[0].axhline(0.5, ls="--", c="gray", lw=0.8); axes[0].set_ylim(0, 1)
    axes[0].set_title("Purity (PM vs naive merge)"); axes[0].set_ylabel("Purity")
    for i, v in enumerate(pur):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    mix = [g.get_group(m).mixed_review_share_25pct.mean() * 100 for m in methods]
    axes[1].bar(methods, mix, color=colors)
    axes[1].set_title("Reviews in mixed-polarity clusters (>25%)"); axes[1].set_ylabel("% of reviews")
    for i, v in enumerate(mix):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    fig.suptitle("E5: polarity-aware merge — discovery + interpretability (not just enforced purity)", fontsize=11)
    _save(fig, "fig_E5_merge", df.groupby("method").mean(numeric_only=True).reset_index())


# ── E6 ──────────────────────────────────────────────────────────────────────
def fig_E6_attention():
    if not _exists("E6_attention_stability.csv"):
        print("  [skip] fig_E6_attention"); return
    df = pd.read_csv(os.path.join(OUT, "E6_attention_stability.csv"))
    wc = df[(df.analysis == "within_city") & (df.threshold == "1.0x")]
    cc = df[df.analysis == "cluster_consistency"]
    en = df[df.analysis == "entropy"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(CITIES))
    axes[0].bar(x, [wc[wc.city == c].jaccard_mean.iloc[0] for c in CITIES],
                yerr=[wc[wc.city == c].jaccard_std.iloc[0] for c in CITIES], capsize=4, color="#ef6c00")
    axes[0].set_title("Across-seed active-set Jaccard\n(identity NOT reproducible)")
    axes[0].set_ylim(0, 1); axes[0].set_xticks(x); axes[0].set_xticklabels([CITY_LABEL[c] for c in CITIES])
    axes[1].bar(x, [cc[cc.city == c].pearson_mean.iloc[0] for c in CITIES],
                yerr=[cc[cc.city == c].pearson_std.iloc[0] for c in CITIES], capsize=4, color="#2e7d32")
    axes[1].set_title("Within-run cluster-profile Pearson\n(function IS global/stable)")
    axes[1].set_ylim(0, 1); axes[1].set_xticks(x); axes[1].set_xticklabels([CITY_LABEL[c] for c in CITIES])
    ent = [en[en.city == c].entropy_mean.iloc[0] for c in CITIES]
    axes[2].bar(x, ent, color="#5c6bc0")
    axes[2].axhline(en.entropy_uniform_bound.iloc[0], ls="--", c="red", label="uniform ln(384)")
    axes[2].set_ylim(5.4, 6.0); axes[2].set_title("α entropy vs uniform\n(soft near-uniform reweighting)")
    axes[2].set_xticks(x); axes[2].set_xticklabels([CITY_LABEL[c] for c in CITIES]); axes[2].legend(fontsize=8)
    fig.suptitle("E6: attention — FUNCTION stable (r=0.97, 60/60 no collapse) but dimension IDENTITY not (Jaccard≈0.3)", fontsize=10.5)
    _save(fig, "fig_E6_attention", df)


# ── E7 ──────────────────────────────────────────────────────────────────────
def fig_E7_themes():
    if not _exists("E7_theme_matching.csv"):
        print("  [skip] fig_E7_themes"); return
    df = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv")).sort_values(["polarity", "nyc_cl"])
    labels = [f"{r.polarity[:3]}#{int(r.nyc_cl)}" for _, r in df.iterrows()]
    M = df[["J_nyc_chi", "J_nyc_la", "J_chi_la"]].values
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(M, cmap="YlGn", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["NYC–Chi", "NYC–LA", "Chi–LA"])
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.35 else "black")
    plt.colorbar(im, ax=ax, label="theme keyword Jaccard")
    ax.set_title("E7: cross-city theme reproduction\n(7/10 themes universal — Jaccard≥0.15 in both)")
    ax.grid(False)
    _save(fig, "fig_E7_themes", df)


# ── E4 (after completion) ────────────────────────────────────────────────────
def fig_E4_ablation():
    p = os.path.join(OUT, "E4_component_ablation.csv")
    if not os.path.exists(p):
        print("  [skip] fig_E4_ablation"); return
    df = pd.read_csv(p)
    order = ["full", "noL2", "noKMinit", "fixedG", "noAEpre"]
    lbl = {"full": "Full M6", "noL2": "−L2 norm", "noKMinit": "−KMinit", "fixedG": "−dyn γ", "noAEpre": "−AE pre"}
    g = df.groupby("variant")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    pur = [g.get_group(v).Purity.mean() if v in g.groups else np.nan for v in order]
    pur_e = [g.get_group(v).Purity.std(ddof=1) if v in g.groups else 0 for v in order]
    col = [g.get_group(v).collapsed.astype(bool).mean() * 100 if v in g.groups else np.nan for v in order]
    bars = axes[0].bar(range(len(order)), pur, yerr=pur_e, capsize=4,
                       color=["#1565c0", "#c62828", "#90a4ae", "#ef6c00", "#90a4ae"])
    axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels([lbl[v] for v in order], rotation=20)
    axes[0].axhline(0.5, ls="--", c="gray", lw=0.8); axes[0].set_title("Purity by component removed"); axes[0].set_ylabel("Purity")
    axes[1].bar(range(len(order)), col, color=["#1565c0", "#c62828", "#90a4ae", "#ef6c00", "#90a4ae"])
    axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels([lbl[v] for v in order], rotation=20)
    axes[1].set_title("SOM collapse rate"); axes[1].set_ylabel("% of runs collapsed"); axes[1].set_ylim(0, 105)
    n = len(df[df.variant != "full"])
    fig.suptitle(f"E4: component ablation (n={n}/60 trainings) — L2 norm is load-bearing (collapses every run)", fontsize=11)
    _save(fig, "fig_E4_ablation", g.mean(numeric_only=True).reset_index())


# ── A1 TOST forest ───────────────────────────────────────────────────────────
def fig_TOST_equivalence():
    if not _exists("E_TOST_equivalence.csv"):
        print("  [skip] fig_TOST_equivalence"); return
    df = pd.read_csv(os.path.join(OUT, "E_TOST_equivalence.csv"))
    order = ["la", "nyc", "pooled", "chicago"]
    lbl = {"la": "LA", "nyc": "NYC", "pooled": "Pooled", "chicago": "Chicago"}
    df = df.set_index("scope").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m, c, a in [(0.02, "#9e9e9e", 0.12), (0.01, "#bdbdbd", 0.18)]:
        ax.axvspan(-m, m, color=c, alpha=a, zorder=0)
    ax.axvline(0, color="red", ls="--", lw=1)
    for i, r in df.iterrows():
        sup = r.ci90_lo > 0
        color = "#1565c0" if sup else "#ef6c00"
        ax.errorbar(r.mean_diff, i, xerr=[[r.mean_diff - r.ci90_lo], [r.ci90_hi - r.mean_diff]],
                    fmt="o", color=color, capsize=4, ms=7, lw=2)
        tag = "superior" if sup else "equivalent (±%.3f)" % r.min_equiv_margin
        ax.text(r.ci90_hi + 0.001, i, tag, va="center", fontsize=8, color=color)
    ax.set_yticks(range(len(df))); ax.set_yticklabels([lbl[s] for s in df.scope])
    ax.set_xlabel("M6-PM − M7 purity  (point + 90% CI)")
    ax.set_title("A1: TOST equivalence — M6-PM superior in 2/3 cities,\nequivalent (never worse) in Chicago")
    ax.set_xlim(-0.025, 0.04)
    _save(fig, "fig_TOST_equivalence", df)


ALL = [fig_E1_agreement, fig_E0_model_bars, fig_E2_noise_frontier, fig_E3_significance,
       fig_E5_merge, fig_E6_attention, fig_E7_themes, fig_E4_ablation, fig_TOST_equivalence]


def main():
    global SAVE_TIFF
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    SAVE_TIFF = args.tiff
    fns = {f.__name__: f for f in ALL}
    targets = [fns[n] for n in args.only] if args.only else ALL
    print(f"Generating {len(targets)} figure(s) at {DPI} dpi -> {FIG}")
    for f in targets:
        f()
    print("[DONE]")


if __name__ == "__main__":
    main()
