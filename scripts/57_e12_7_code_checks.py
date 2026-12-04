"""
57_e12_7_code_checks.py  —  E12-7 §7: code checks C1–C5 (numbers behind E12_7_code_checks.md; no GPU training)
============================================================================================================
C1  reconstruction loss: values from the E0 primary training histories (definition is read from 04; see the md)
C2  final merged K vs target K in every reported run family that stores it (E0, E3, E5, E10, E11-M10, E12-1/2/3)
C3  E12-2 three-class merge: distribution of final K and of per-group cluster counts by model x variant
C4  number of cross-city universal themes (best-match rule: best same-polarity partner per city, reuse allowed; NOT 12's one-to-one rule; tau = 0.15, top-10 keywords, 5+5):
      M6PM  20 resample seeds  — recomputed from the archived E3 artefacts and compared with the stored E11-f values
      AF    20 resample seeds  — computed from the archived E9 uniform-alpha artefacts (no training)
      M10   20 resample seeds  — NO labels were archived; the deterministic CPU fit of E11 (KMeans-init MiniSom) is
                                 re-run and accepted only if its PM purity reproduces E11_M10_seeded.csv (flagged as re-fit)
      init seeds on the fixed E0 sample (E12-3, 10x10, 5+5): M6PM 5, AF 5, M10 21 — read from E12_3_gridK_metrics.csv
C5  E12-5 random sets were drawn from the cluster members EXCLUDING the 8 most-separated ("boundary") reviews
Outputs (outputs/E12/): E12_7_final_K_by_run_family.csv, E12_7_E12_2_final_K_distribution.csv,
                        E12_7_universal_themes_by_seed.csv, E12_7_universal_themes_summary.csv
"""
import os, sys, json
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import e12_common as C
C.utf8_stdout()

OUT0 = os.path.join(C.BASE, "outputs")
OUT = C.OUT
pd.set_option("display.width", 220)


def n_universal(sets_by_city, k=5):
    """Best-match rule within polarity (pos ids 1..k, neg ids k+1..2k; partners may be reused) — identical to 38 / 52; not 12's one-to-one rule."""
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


def kw_of(meta, pm):
    return C.kwsets(C.m05.extract_cluster_keywords_ctfidf(meta, pm, text_col="text_processed", top_n=10))


# ───────────────────────────── C1 ─────────────────────────────
def c1():
    print("=== C1 reconstruction loss (E0 primary histories; 04 uses nn.MSELoss() = mean over batch AND the 384 dimensions)")
    for city in C.CITIES:
        h = json.load(open(os.path.join(C.E0R, city, "dasom_sbert_history.json")))
        d = 384
        print(f"  {city}: epoch1 L_rec {h['L_rec'][0]:.6f} L_clu {h['L_clu'][0]:.4f} gamma {h['gamma_dynamic'][0]:.1f} "
              f"(L_clu/L_rec {h['L_clu'][0] / h['L_rec'][0]:.1f}) | last L_rec {h['L_rec'][-1]:.6f} L_clu {h['L_clu'][-1]:.4f} "
              f"gamma {h['gamma_dynamic'][-1]:.1f} | sum-over-dimensions equivalents: L_rec x {d} = {h['L_rec'][0] * d:.3f} .. {h['L_rec'][-1] * d:.3f}, "
              f"gamma / {d} = {h['gamma_dynamic'][0] / d:.1f} .. {h['gamma_dynamic'][-1] / d:.3f}")


# ───────────────────────────── C2 / C3 ─────────────────────────────
def c2_c3():
    rows = []

    def add(family, model, target, ks, note=""):
        ks = np.asarray(ks, float)
        rows.append({"run_family": family, "model": model, "target_K": target, "n_runs": int(len(ks)),
                     "n_final_K_equal_target": int((ks == target).sum()), "n_final_K_not_target": int((ks != target).sum()),
                     "final_K_min": int(ks.min()), "final_K_max": int(ks.max()), "note": note})
    e0 = pd.read_csv(os.path.join(OUT0, "E0_main_metrics.csv"))
    pm0 = e0[e0.model.astype(str).str.contains("PM")]
    add("E0 primary (seed 42, 3 cities)", "/".join(sorted(pm0.model.unique())), 10, pm0.K.values)
    e3 = pd.read_csv(os.path.join(OUT0, "E3_seed_metrics.csv"))
    for m, g in e3.groupby("model"):
        if "PM" in str(m):
            add("E3 (20 resample seeds x 3 cities)", m, 10, g.n_clusters.values,
                note=f"min pos nodes {int(g.n_pos_nodes.min())}, min neg nodes {int(g.n_neg_nodes.min())}")
    e5 = pd.read_csv(os.path.join(OUT0, "E5_merge_comparison.csv"))
    for m, g in e5.groupby("method"):
        add("E5 (merge comparison, 60 runs)", str(m), 10, g.K.values)
    e10 = pd.read_csv(os.path.join(OUT0, "E10_armA_seeded.csv"))
    for m, g in e10.groupby("model_method"):
        add("E10 (Arm A downstream, 60 runs)", str(m), 10, g.n_clusters.values)
    e11 = pd.read_csv(os.path.join(OUT0, "E11_M10_seeded.csv"))
    for (cnd, stg), g in e11.groupby(["condition", "stage"]):
        if str(stg).upper().startswith("PM"):
            add("E11 (M10, 60 runs per condition)", f"{cnd}/{stg}", 10, g.n_clusters.values)
    e121 = pd.read_csv(os.path.join(OUT, "E12_1_metrics.csv"))
    for (m, inp), g in e121.groupby(["model", "input"]):
        add("E12-1 (raw vs lemma)", f"{m}/{inp}", 10, g.n_clusters.values)
    e122 = pd.read_csv(os.path.join(OUT, "E12_2_metrics.csv"))
    for (m, v), g in e122.groupby(["model", "variant"]):
        add("E12-2 (natural sample, 3-class)", f"{m}/{v}", 10, g.n_clusters.values,
            note="4+2+4: K = 8, 9 or 10 with 0, 1 or at least 2 nodes labelled neutral (3-star plurality or a tie for the largest count; see C3 and E12_2_neutral_node_summary.csv)")
    gk = pd.read_csv(os.path.join(OUT, "E12_3_gridK_metrics.csv"))
    gk["target"] = gk.K.str.split("+").str[0].astype(int) * 2
    for (m, K), g in gk.groupby(["model", "K"]):
        t = int(g.target.iloc[0])
        add("E12-3 (grid x K, all grids)", f"{m}/{K}", t, g.n_clusters.values,
            note="by grid, runs below target: " + ", ".join(f"{G}x{G}:{int((gg.n_clusters != t).sum())}/{len(gg)}" for G, gg in g.groupby("grid")))
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(OUT, "E12_7_final_K_by_run_family.csv"), index=False, encoding="utf-8")
    print("\n=== C2 final K vs target K"); print(t2.drop(columns="note").to_string(index=False))
    print("  notes:"); [print("   -", r.run_family, r.model, "|", r.note) for r in t2.itertuples() if r.note]
    # C3
    d = e122.groupby(["model", "variant", "n_clusters", "n_pos_clusters", "n_neu_clusters", "n_neg_clusters"]).size().reset_index(name="n_runs")
    d.to_csv(os.path.join(OUT, "E12_7_E12_2_final_K_distribution.csv"), index=False, encoding="utf-8")
    print("\n=== C3 E12-2 final K distribution (model x variant x [K, pos, neu, neg clusters])"); print(d.to_string(index=False))
    print("  nodes labelled neutral per map (ties included):", e122[e122.variant == "4+2+4"].groupby("model").n_neu_nodes.value_counts().unstack(fill_value=0).to_string().replace("\n", "\n    "))


# ───────────────────────────── C4 ─────────────────────────────
def c4():
    rows = []
    stored = pd.read_csv(os.path.join(OUT0, "E11_seed_representativeness.csv"))
    stored = stored[stored.section == "per_seed_universal"].set_index("seed").n_universal
    e11 = pd.read_csv(os.path.join(OUT0, "E11_M10_seeded.csv"))
    e11 = e11[(e11.condition == "M10_km") & (e11.stage.astype(str).str.upper().str.startswith("PM"))].set_index(["city", "seed"]).purity
    n_reg_m6 = n_reg_m10 = 0
    for seed in range(20):
        sets = {"M6PM": {}, "AF": {}, "M10": {}}
        for city in C.CITIES:
            meta, X = C.load_set(city, f"seed{seed}")
            pol = (meta["polarity"].values == "positive").astype(int)
            d6 = os.path.join(C.E3R, city, f"seed{seed}")
            lab = np.load(os.path.join(d6, "dasom_sbert_cluster_labels.npy")); W = C.m05.load_som_weights(os.path.join(d6, "dasom_sbert_model.pt"))
            pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol, k_pos=5, k_neg=5); sets["M6PM"][city] = kw_of(meta, pm)
            da = os.path.join(C.BASE, "runs", "E9", city, f"seed{seed}", "no_attention_uniform_l2")
            lab = np.load(os.path.join(da, "dasom_sbert_uniAlpha_cluster_labels.npy")); W = C.m05.load_som_weights(os.path.join(da, "dasom_sbert_uniAlpha_model.pt"))
            pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol, k_pos=5, k_neg=5); sets["AF"][city] = kw_of(meta, pm)
            lab, W, _ = C.fit_m10(C.unit_rows(X), seed)                       # deterministic re-fit (no archived labels)
            pm, _, _ = C.m05.polarity_aware_merge(W, lab, pol, k_pos=5, k_neg=5)
            pur = C.m06.compute_metrics(X, pm, meta["polarity"].values)["purity"]
            n_reg_m10 += int(abs(pur - float(e11[(city, seed)])) < 1e-4)
            sets["M10"][city] = kw_of(meta, pm)
        for m in ("M6PM", "AF", "M10"):
            rows.append({"model": m, "seed_system": "resample (E3 sets 0-19)", "seed": seed, "n_universal": n_universal(sets[m]),
                         "source": {"M6PM": "archived E3 artefacts", "AF": "archived E9 uniform-alpha artefacts",
                                    "M10": "deterministic CPU re-fit (E11 protocol)"}[m]})
        n_reg_m6 += int(rows[-3]["n_universal"] == int(stored[seed]))
        print(f"  seed {seed:2d}: M6PM {rows[-3]['n_universal']} (stored {int(stored[seed])})  AF {rows[-2]['n_universal']}  M10 {rows[-1]['n_universal']}", flush=True)
    print(f"  regression: M6PM recomputed == stored E11-f in {n_reg_m6}/20 seeds; M10 re-fit PM purity == E11_M10_seeded in {n_reg_m10}/60 city-seeds")
    gk = pd.read_csv(os.path.join(OUT, "E12_3_gridK_metrics.csv"))
    q = gk[(gk.grid == 10) & (gk.K == "5+5")].drop_duplicates(["model", "seed"])
    for r in q.itertuples():
        rows.append({"model": r.model, "seed_system": "init (fixed E0 sample, E12-3 10x10)", "seed": int(r.seed), "n_universal": int(r.universal_themes),
                     "source": "E12_3_gridK_metrics.csv"})
    by = pd.DataFrame(rows)
    by.to_csv(os.path.join(OUT, "E12_7_universal_themes_by_seed.csv"), index=False, encoding="utf-8")
    sm = by.groupby(["model", "seed_system"]).n_universal.agg(n="count", mean="mean", sd=lambda x: x.std(ddof=1), min="min", max="max").round(3).reset_index()
    sm["regression"] = ""
    sm.loc[(sm.model == "M6PM") & sm.seed_system.str.startswith("resample"), "regression"] = f"recomputed == stored E11-f in {n_reg_m6}/20"
    sm.loc[(sm.model == "M10") & sm.seed_system.str.startswith("resample"), "regression"] = f"re-fit purity == E11 in {n_reg_m10}/60 (re-fit, not archived labels)"
    sm.to_csv(os.path.join(OUT, "E12_7_universal_themes_summary.csv"), index=False, encoding="utf-8")
    print("\n=== C4 universal themes (5+5, tau 0.15)"); print(sm.to_string(index=False))
    print("  value counts:", {k: g.n_universal.value_counts().sort_index().to_dict() for k, g in by.groupby(["model", "seed_system"])})


# ───────────────────────────── C5 ─────────────────────────────
def c5():
    ix = pd.read_csv(os.path.join(OUT, "E12_5_exemplar_indices.csv"))
    ov = tot = 0
    for _, g in ix.groupby(["model", "city", "cluster_id"]):
        s = {r.set_type: set(map(int, r.row_indices.split(","))) for r in g.itertuples()}
        ov += len(s["random"] & s["boundary"]); tot += 1
        assert len(s["random"]) == 8 and len(s["boundary"]) == 8
    print(f"\n=== C5 random ∩ most-separated ('boundary') over {tot} clusters: {ov} shared reviews "
          f"(36 line 331-332: permutation of the cluster members, members of the 'boundary' set skipped)")
    ro = sum(len(set(map(int, a.split(","))) & set(map(int, b.split(","))))
             for (_, a), (_, b) in zip(ix[ix.set_type == "random"].sort_values(["model", "city", "cluster_id"]).row_indices.items(),
                                       ix[ix.set_type == "centroid"].sort_values(["model", "city", "cluster_id"]).row_indices.items()))
    print(f"    for information: random ∩ centroid = {ro} shared reviews (the centroid set was NOT excluded from the random draw)")


if __name__ == "__main__":
    c1(); c2_c3(); c5(); c4()
    print("[DONE] E12-7 code checks")
