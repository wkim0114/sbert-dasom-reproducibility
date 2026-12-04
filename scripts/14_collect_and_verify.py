import os
"""
14_collect_and_verify.py  —  Truth-Protocol verification (spec §8)
==================================================================
Recomputes EVERY headline number from the raw output CSVs (the single source of truth)
and compares it to the value reported in key_numbers.md. Any mismatch beyond tolerance,
or any missing/duplicate (city,seed,model) record, FAILS the check and is listed.

This is the gate that must pass before the manuscript integration step: it guarantees
"reported number == raw output". Run after each experiment finishes (and finally after E4).

Usage:  python 14_collect_and_verify.py
        python 14_collect_and_verify.py --strict   # exit code 1 if any FAIL (for CI)
"""
import argparse, json, os, sys, io
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(os.environ.get("SBERTDASOM_ROOT", "."), r"outputs")
CITIES = ["nyc", "chicago", "la"]
RESULTS = []   # (experiment, check, expected, recomputed, status)


def chk(exp, name, expected, got, tol=0.01, kind="num"):
    if kind == "num":
        ok = (got is not None) and (not (isinstance(got, float) and np.isnan(got))) and abs(got - expected) <= tol
        g = f"{got:.4f}" if isinstance(got, (int, float)) and got == got else str(got)
        e = f"{expected:.4f}"
    else:  # bool / exact
        ok = (got == expected)
        g, e = str(got), str(expected)
    RESULTS.append((exp, name, e, g, "PASS" if ok else "FAIL"))


def have(*n):
    return all(os.path.exists(os.path.join(OUT, x)) for x in n)


def verify_D0():
    if not have("E0_dataset_stats.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E0_dataset_stats.csv"))
    chk("D0", "dataset stats rows == 3 cities", 3, int(len(df)), tol=0)
    chk("D0", "all samples 20k (10k+10k)", True,
        bool((df.sample_n_total == 20000).all() and (df.sample_n_per_polarity == 10000).all()), kind="bool")
    chk("D0", "NYC raw rows = 183,534 (audited, 0 skipped)", 183534,
        int(df.loc[df.city == "nyc", "raw_rows_loaded"].iloc[0]), tol=0)
    chk("D0", "all polarity pools >= 10k (spec §3 checkpoint)", True,
        bool((df.pos_pool_4_5star >= 10000).all() and (df.neg_pool_1_2star >= 10000).all()), kind="bool")


def verify_E1():
    if not have("E1_rating_text_agreement.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E1_rating_text_agreement.csv"))
    s = df[df.classifier == "SiEBERT"]
    chk("E1", "SiEBERT pooled kappa = 0.917", 0.917, float(s.cohen_kappa.mean()), 0.003)
    chk("E1", "SiEBERT pooled agreement = 95.87", 95.87, float(s.agreement_pct.mean()), 0.1)


def verify_E0():
    if not have("E0_main_metrics.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    pm = df[df.model == "M6PM_polarity_merged"]
    m5 = df[df.model == "M5_sbert_noAttn"]
    chk("E0", "M6-PM mean purity = 0.797", 0.797, float(pm.Purity.mean()), 0.005)
    chk("E0", "M5 mean purity = 0.535", 0.535, float(m5.Purity.mean()), 0.005)
    # M1/M2 purity patched 2026-08 (string-contract bug had made them exactly 1.0)
    m1 = df[df.model == "M1_tfidf_kmeans"]
    m2 = df[df.model == "M2_tfidf_som"]
    chk("E0", "M1 mean purity = 0.769 (patched, != 1.0)", 0.769, float(m1.Purity.mean()), 0.005)
    chk("E0", "M2 mean purity = 0.793 (patched, != 1.0)", 0.793, float(m2.Purity.mean()), 0.005)
    chk("E0", "M5 collapsed all cities (active<=3)", True,
        bool((m5.active_nodes <= 3).all()), kind="bool")
    # M6-PM > M7 purity in all 3 cities
    wins = 0
    for c in CITIES:
        a = df[(df.city == c) & (df.model == "M6PM_polarity_merged")].Purity.iloc[0]
        b = df[(df.city == c) & (df.model == "M7_sbert_kmeans")].Purity.iloc[0]
        wins += int(a > b)
    chk("E0", "M6-PM > M7 purity in all 3 cities", 3, wins, tol=0)


def verify_E2():
    if not have("E2_hdbscan_sweep.csv"):
        return
    h = pd.read_csv(os.path.join(OUT, "E2_hdbscan_sweep.csv"))
    if "error" in h.columns:
        h = h[h.error.isna()]
    # min noise among usable-k (5..30) HDBSCAN cells, per city, should be >= 85%
    bad = 0
    for c in CITIES:
        g = h[(h.city == c) & (h.n_clusters >= 5) & (h.n_clusters <= 30)]
        if len(g) and g.noise_pct.min() < 85:
            bad += 1
    chk("E2", "HDBSCAN usable-k min-noise >=85% all cities", 0, bad, tol=0)


def verify_E3():
    if not have("E3_seed_metrics.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))
    piv = df.pivot_table(index=["city", "seed"], columns="model", values="purity").dropna()
    chk("E3", "complete pairs == 60", 60, int(len(piv)), tol=0)
    diff = (piv["M6PM"] - piv["M7"])
    chk("E3", "pooled mean diff = +0.0125", 0.0125, float(diff.mean()), 0.0015)
    # duplicates
    dup = int((df.groupby(["city", "seed", "model"]).size() > 1).sum())
    chk("E3", "no duplicate (city,seed,model) rows", 0, dup, tol=0)
    # zero stage-1 collapses (M6PM rows)
    pm = df[df.model == "M6PM"]
    chk("E3", "zero stage-1 collapses (active>=90 all runs)", True,
        bool((pm.n_active_stage1 >= 90).all()), kind="bool")


def verify_E5():
    if not have("E5_merge_comparison.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E5_merge_comparison.csv"))
    g = df.groupby("method")
    pm_pur = float(g.get_group("PM").purity.mean())
    nm_pur = float(g.get_group("NM").purity.mean())
    chk("E5", "PM-NM purity = +0.083", 0.083, pm_pur - nm_pur, 0.005)
    chk("E5", "PM mixed-review-share(25%) = 19.7", 19.7,
        float(g.get_group("PM").mixed_review_share_25pct.mean() * 100), 1.0)
    chk("E5", "NM mixed-review-share(25%) = 60.9", 60.9,
        float(g.get_group("NM").mixed_review_share_25pct.mean() * 100), 1.5)


def verify_E6():
    if not have("E6_attention_stability.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E6_attention_stability.csv"))
    cc = df[df.analysis == "cluster_consistency"]
    chk("E6", "cluster-profile Pearson >= 0.95", True,
        bool((cc.pearson_mean >= 0.95).all()), kind="bool")
    wc = df[(df.analysis == "within_city") & (df.threshold == "1.0x")]
    chk("E6", "across-seed Jaccard in [0.2,0.4]", True,
        bool(((wc.jaccard_mean > 0.2) & (wc.jaccard_mean < 0.4)).all()), kind="bool")


def verify_E7():
    if not have("E7_theme_matching.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
    chk("E7", "universal themes == 7/10", 7, int(df.universal.sum()), tol=0)


def verify_E7appendix():
    if not have("E7_tau_sensitivity.csv", "E7_nyc_ctfidf_scores.csv", "E7_theme_matching.csv"):
        return
    t = pd.read_csv(os.path.join(OUT, "E7_tau_sensitivity.csv"))
    e7m = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
    n15 = int(t[(t.tau == 0.15) & (t.matching == "greedy")].n_universal_code_criterion.iloc[0])
    chk("E7a", "tau=0.15 universal (code criterion) == E7 flags", int(e7m.universal.sum()), n15, tol=0)
    a3 = pd.read_csv(os.path.join(OUT, "E7_nyc_ctfidf_scores.csv"))
    e7t = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))
    nyc = e7t[e7t.city == "nyc"].set_index("cluster")["size"]
    ok = all(int(g["size"].iloc[0]) == int(nyc[cl]) for cl, g in a3.groupby("cluster"))
    chk("E7a", "A3 cluster sizes == E7 (10/10)", True, ok, kind="bool")


def verify_E4():
    p = os.path.join(OUT, "E4_component_ablation.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    full = df[df.variant == "full"]
    nol2 = df[df.variant == "noL2"]
    chk("E4", "full: zero collapses", True, bool(~full.collapsed.astype(bool).any()), kind="bool")
    if len(nol2):
        chk("E4", "−L2: all runs collapse", True, bool(nol2.collapsed.astype(bool).all()), kind="bool")
    n = len(df[df.variant != "full"])
    print(f"  (E4 interim: {n}/60 variant trainings present)")


def verify_E0b():
    """fig_E0b SOM-heatmap data: totals, active nodes, merged sizes (FIG-REQ-HEATMAP V1-V3)."""
    p = os.path.normpath(os.path.join(OUT, "..", "figures", "fig_E0b_som_heatmaps_data.csv"))
    if not (os.path.exists(p) and have("E7_cross_city_themes.csv")):
        return
    df = pd.read_csv(p)
    e7 = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))
    exp_n = {"nyc": 18171, "chicago": 17853, "la": 17867}
    chk("E0b", "heatmap totals == analysis sets (3 cities)", True,
        bool(all(df[df.city == c].n_reviews.sum() == n for c, n in exp_n.items())), kind="bool")
    e0 = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    ok = all(int((df[df.city == c].n_reviews > 0).sum()) ==
             int(e0[(e0.city == c) & (e0.model == "M6_sbert_full")].active_nodes.iloc[0])
             for c in exp_n)
    chk("E0b", "heatmap active nodes == E0 M6 row", True, ok, kind="bool")
    sizes = df.dropna(subset=["merged_cluster"]).groupby(["city", "merged_cluster"]).n_reviews.sum()
    ok = all(int(sizes.get((r.city, float(r.cluster)), -1)) == int(r["size"]) for _, r in e7.iterrows())
    chk("E0b", "heatmap merged sizes == E7 (30/30)", True, ok, kind="bool")


def verify_E8():
    if not have("E8_ratings_filled.csv", "E8_agreement_results.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E8_ratings_filled.csv"))
    chk("E8", "panel rows == 120 (4 raters x 30)", 120, int(len(df)), tol=0)
    chk("E8", "panel raters == 4", 4, int(df.rater.nunique()), tol=0)
    res = pd.read_csv(os.path.join(OUT, "E8_agreement_results.csv")).set_index("metric")
    chk("E8", "Fleiss kappa (theme labels) = 0.776", 0.776,
        float(res.loc["fleiss_kappa_theme_label", "value"]), 0.003)
    chk("E8", "ICC(A,k) coherence = 0.851", 0.851, float(res.loc["ICC2k_coherence", "value"]), 0.003)
    chk("E8", "ICC(A,k) actionability = 0.792", 0.792, float(res.loc["ICC2k_actionability", "value"]), 0.003)
    chk("E8", "ICC(A,k) distinctiveness = 0.833", 0.833, float(res.loc["ICC2k_distinctiveness", "value"]), 0.003)


def verify_E9():
    if not have("E9_clean_attention.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E9_clean_attention.csv"))
    chk("E9", "rows == 135 (60 full + 60 ArmA + 15 ArmB)", 135, int(len(df)), tol=0)
    a = df[df.variant == "no_attention_uniform_l2"]
    b = df[df.variant == "no_attention_uniform_nol2"]
    chk("E9", "Arm A (uniform-a, +L2) collapse == 0/60", 0, int(a.collapsed.astype(bool).sum()), tol=0)
    chk("E9", "Arm B (uniform-a, -L2) collapse == 15/15", 15, int(b.collapsed.astype(bool).sum()), tol=0)
    chk("E9", "Arm A mean purity = 0.834 (n=60)", 0.834, float(a.Purity.mean()), 0.003)
    piv = df.pivot_table(index=["city", "seed"], columns="variant", values="Purity")
    d = (piv["no_attention_uniform_l2"] - piv["full"]).dropna()
    chk("E9", "paired ArmA-full dPurity = +0.045 (n=60)", 0.0447, float(d.mean()), 0.003)
    chk("E9", "ArmA > full purity in 60/60 pairs", 60, int((d > 0).sum()), tol=0)


def verify_E10():
    if not have("E10_armA_seeded.csv", "E10_partition_agreement.csv", "E10_theme_matching_armA.csv"):
        return
    sd = pd.read_csv(os.path.join(OUT, "E10_armA_seeded.csv"))
    chk("E10", "seeded rows == 240 (60 x 4 model_method)", 240, int(len(sd)), tol=0)
    piv = sd[sd.model_method.isin(["armA_PM", "m6_PM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    chk("E10", "paired armA_PM - m6_PM purity = +0.0447", 0.0447,
        float((piv["armA_PM"] - piv["m6_PM"]).mean()), 0.002)
    pn = sd[sd.model_method.isin(["armA_PM", "armA_NM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    chk("E10", "armA PM - NM purity = +0.093 (E5 replicates)", 0.0926,
        float((pn["armA_PM"] - pn["armA_NM"]).mean()), 0.003)
    ag = pd.read_csv(os.path.join(OUT, "E10_partition_agreement.csv"))
    chk("E10", "partition ARI mean = 0.261 (moderate-low)", 0.261, float(ag.ARI.mean()), 0.01)
    th = pd.read_csv(os.path.join(OUT, "E10_theme_matching_armA.csv"))
    cc = th[th.type == "cross_city"]
    chk("E10", "armA cross-city universal themes == 8/10", 8, int(cc.universal.sum()), tol=0)


def verify_E11():
    if not have("E11_M10_seeded.csv"):
        return
    sd = pd.read_csv(os.path.join(OUT, "E11_M10_seeded.csv"))
    chk("E11", "M10 seeded rows == 360 (120 runs x 3 stages)", 360, int(len(sd)), tol=0)
    s1 = sd[sd.stage == "stage1"]
    chk("E11", "M10 collapse == 0/120 (both conditions)", 0, int(s1.collapsed.astype(bool).sum()), tol=0)
    chk("E11", "M10_km PM purity = 0.8252", 0.8252,
        float(sd[(sd.condition == "M10_km") & (sd.stage == "PM")].purity.mean()), 0.002)
    if os.path.exists(os.path.join(OUT, "E10_armA_seeded.csv")):
        e10 = pd.read_csv(os.path.join(OUT, "E10_armA_seeded.csv"))
        arma = e10[e10.model_method == "armA_PM"].set_index(["city", "seed"]).purity
        m10 = sd[(sd.condition == "M10_rand") & (sd.stage == "PM")].set_index(["city", "seed"]).purity
        d = (m10 - arma).dropna()
        chk("E11", "paired M10_rand - armA_PM = -0.0086", -0.0086, float(d.mean()), 0.002)


def verify_E11_P1():
    if have("E11_K_sensitivity.csv", "E5_keyword_quality.csv"):
        k = pd.read_csv(os.path.join(OUT, "E11_K_sensitivity.csv"))
        chk("E11p", "K-sensitivity rows == 54", 54, int(len(k)), tol=0)
        e5k = pd.read_csv(os.path.join(OUT, "E5_keyword_quality.csv"))
        m = k[(k.model == "M6_seed42") & (k.k_pos == 5) & (k.k_neg == 5)].set_index("city")
        pm = e5k[e5k.method == "PM"].set_index("city")
        ok = all(abs(m.loc[c, "mixed_review_share_25pct"] - pm.loc[c, "mixed_review_share_25pct"]) < 1e-4
                 for c in ("nyc", "chicago", "la"))
        chk("E11p", "seed42 K=5+5 mixed25 == E5 phase-2 (regression)", True, ok, kind="bool")
        chk("E11p", "PM purity K-invariant (per model/city)", True,
            bool((k.groupby(["model", "city"]).purity.nunique() == 1).all()), kind="bool")
    if have("E11_human_eval_stats.csv"):
        h = pd.read_csv(os.path.join(OUT, "E11_human_eval_stats.csv")).set_index("metric")
        chk("E11p", "Fleiss kappa (bootstrap row) = 0.776", 0.776,
            float(h.loc["fleiss_kappa_bootstrap", "value"]), 0.003)
    if have("E11_M10_primary_seed.csv"):
        p = pd.read_csv(os.path.join(OUT, "E11_M10_primary_seed.csv"))
        chk("E11p", "M10 primary-seed rows == 6 (3 cities x 2 stages)", 6, int(len(p)), tol=0)
        chk("E11p", "M10 seed42 PM purity mean = 0.8308", 0.8308,
            float(p[p.stage == "PM"].purity.mean()), 0.002)
    if have("E11_external_label_purity.csv"):
        x = pd.read_csv(os.path.join(OUT, "E11_external_label_purity.csv"))
        chk("E11p", "external-purity rows == 9", 9, int(len(x)), tol=0)
        chk("E11p", "purity(siebert) within 0.005 of purity(star) for all", True,
            bool(((x.purity_star - x.purity_siebert).abs() <= 0.005).all()), kind="bool")


def verify_A1():
    if not have("E_TOST_equivalence.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E_TOST_equivalence.csv")).set_index("scope")
    chk("A1", "Chicago equivalent within ±0.01 (TOST)", True,
        bool(df.loc["chicago", "equiv_±0.01"]), kind="bool")
    chk("A1", "NYC superiority (90% CI lo > 0)", True, bool(df.loc["nyc", "ci90_lo"] > 0), kind="bool")
    chk("A1", "LA superiority (90% CI lo > 0)", True, bool(df.loc["la", "ci90_lo"] > 0), kind="bool")


def verify_A2():
    if not have("E_topology_preservation.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E_topology_preservation.csv"))
    chk("A2", "topology rows == 60 (20 seeds × 3 cities)", 60, int(len(df)), tol=0)
    chk("A2", "trustworthiness pooled = 0.834", 0.834, float(df.trustworthiness.mean()), 0.01)
    chk("A2", "TE pooled = 0.538 (HIGH — honest)", 0.538, float(df.topographic_error.mean()), 0.02)


E12 = os.path.join(OUT, "E12")


def have12(*n):
    return all(os.path.exists(os.path.join(E12, x)) for x in n)


def verify_E12():
    """R2 round (E12). Every block is guarded so a still-running step cannot FAIL the gate."""
    if have12("E12_0_date_range.csv", "E12_0_reviews_by_year.csv"):
        d = pd.read_csv(os.path.join(E12, "E12_0_date_range.csv"))
        y = pd.read_csv(os.path.join(E12, "E12_0_reviews_by_year.csv"))
        chk("E12", "E12-0 date-range rows == 6 (3 cities x raw/analysis)", 6, int(len(d)), tol=0)
        chk("E12", "E12-0 no review dated 2025+ anywhere (max year 2024)", True,
            bool(int(y.year.max()) == 2024 and pd.to_datetime(d.max_date).dt.year.max() == 2024), kind="bool")
        chk("E12", "E12-0 analysis sets start >= 2008", True,
            bool((pd.to_datetime(d[d.stage == "analysis"].min_date).dt.year >= 2008).all()), kind="bool")
        chk("E12", "E12-0 analysis N == E0 (18,171/17,853/17,867)", True,
            d[d.stage == "analysis"].set_index("city").n.to_dict() == {"nyc": 18171, "chicago": 17853, "la": 17867},
            kind="bool")
    if have12("E12_2_sample_stats.csv"):
        s = pd.read_csv(os.path.join(E12, "E12_2_sample_stats.csv"))
        smp = s[s.stage == "sample"].set_index("city")
        chk("E12", "E12-2 sample-stats rows == 6 (3 cities x pool3/sample)", 6, int(len(s)), tol=0)
        chk("E12", "E12-2 all natural samples n == 20,000", True, bool((smp.n == 20000).all()), kind="bool")
        chk("E12", "E12-2 3-star share nyc/chi/la = .1214/.0919/.1048", True,
            bool(np.allclose(smp.loc[CITIES, "star3_share"].values, [0.1214, 0.0919, 0.1048], atol=1e-4)), kind="bool")
    if have12("E12_3_grid_metrics.csv", "E12_3_gridK_metrics.csv", "E12_3_stability.csv"):
        g_all = pd.read_csv(os.path.join(E12, "E12_3_grid_metrics.csv"))
        gk_all = pd.read_csv(os.path.join(E12, "E12_3_gridK_metrics.csv"))
        st_all = pd.read_csv(os.path.join(E12, "E12_3_stability.csv"))
        g, gk, st = g_all[g_all.model == "M10"], gk_all[gk_all.model == "M10"], st_all[st_all.model == "M10"]
        das_g, das_gk, das_st = (d[d.model.isin(["AF", "M6PM"])] for d in (g_all, gk_all, st_all))
        if len(das_g):   # E12-B ①②: AF / M6PM grids 6/10/15 x 5 init seeds (scripts/52), partial while running
            chk("E12", "E12-3 AF/M6PM rows: seed_type == 'init' on every row", True,
                bool((das_g.seed_type == "init").all() and (das_gk.seed_type == "init").all()), kind="bool")
            chk("E12", "E12-3 AF/M6PM collapsed maps == 0", 0, int(((das_g.active_nodes < 10) | (das_g.kappa > 0.5)).sum()), tol=0)
            chk("E12", "E12-3 AF/M6PM PM purity K-invariant within (model,city,grid,seed)", True,
                bool((das_gk.groupby(["model", "city", "grid", "seed"]).merged_purity.nunique() == 1).all()), kind="bool")
            chk("E12", "E12-3 AF/M6PM 5 K rows per map", True,
                bool((das_gk.groupby(["model", "city", "grid", "seed"]).size() == 5).all()), kind="bool")
            if len(das_st):
                chk("E12", "E12-3 AF/M6PM stability n_pairs == 10 = C(5,2)", True, bool((das_st.n_pairs == 10).all()), kind="bool")
            if len(das_g) == 90:
                chk("E12", "E12-3 AF/M6PM maps == 90 (2 models x 3 cities x 3 grids x 5 seeds)", 90, int(len(das_g)), tol=0)
                chk("E12", "E12-3 AF/M6PM universal_themes filled on all 450 rows", True,
                    bool(len(das_gk) == 450 and das_gk.universal_themes.notna().all()), kind="bool")
                q = das_gk[(das_gk.grid == 10) & (das_gk.K == "5+5")]
                chk("E12", "E12-3 AF pooled PM purity 10x10 = 0.830", 0.8304, float(q[q.model == "AF"].merged_purity.mean()), 0.001)
                chk("E12", "E12-3 M6PM pooled PM purity 10x10 = 0.787", 0.7870, float(q[q.model == "M6PM"].merged_purity.mean()), 0.001)
                chk("E12", "E12-3 universal themes 10x10/5+5: AF 4.4, M6PM 6.2", True,
                    bool(abs(q[q.model == "AF"].drop_duplicates("seed").universal_themes.mean() - 4.4) < 0.05 and
                         abs(q[q.model == "M6PM"].drop_duplicates("seed").universal_themes.mean() - 6.2) < 0.05), kind="bool")
                s10 = das_st[(das_st.grid == 10) & (das_st.K == "5+5")].groupby("model").ari_mean.mean()
                chk("E12", "E12-3 seed-pair ARI merged 10x10/5+5: AF 0.649, M6PM 0.353", True,
                    bool(abs(s10["AF"] - 0.6489) < 0.002 and abs(s10["M6PM"] - 0.3533) < 0.002), kind="bool")
                chk("E12", "E12-3 PM purity rises with grid for both models (6 < 10 < 15)", True,
                    bool(all(das_gk[das_gk.model == m].groupby("grid").merged_purity.mean().is_monotonic_increasing for m in ("AF", "M6PM"))), kind="bool")
                if have12("E12_3_regression.csv"):
                    rg = pd.read_csv(os.path.join(E12, "E12_3_regression.csv"))
                    chk("E12", "E12-3 seed-42 10x10 retrain vs archived: 6 rows, max |dPM purity| < 0.01", True,
                        bool(len(rg) == 6 and rg.delta.abs().max() < 0.01), kind="bool")
                for m in ("AF", "M6PM"):
                    chk("E12", f"E12-3 {m} summary files present", True,
                        bool(have12(f"E12_3_{m}_summary_grid.csv", f"E12_3_{m}_summary_gridK.csv")), kind="bool")
        chk("E12", "E12-3 M10 maps == 315 (3 cities x 5 grids x 21 seeds)", 315, int(len(g)), tol=0)
        chk("E12", "E12-3 (grid,K,seed) rows == 1575", 1575, int(len(gk)), tol=0)
        chk("E12", "E12-3 collapsed maps == 0 (active<10 or max>50%)", 0,
            int(((g.active_nodes < 10) | (g.kappa > 0.5)).sum()), tol=0)
        chk("E12", "E12-3 PM purity K-invariant within (city,grid,seed)", True,
            bool((gk.groupby(["city", "grid", "seed"]).merged_purity.nunique() == 1).all()), kind="bool")
        chk("E12", "E12-3 pooled PM purity grid 10 = 0.823", 0.823, float(gk[gk.grid == 10].merged_purity.mean()), 0.002)
        chk("E12", "E12-3 universal themes 10x10 / 5+5 = 4.24", 4.238,
            float(gk[(gk.grid == 10) & (gk.K == "5+5")].drop_duplicates("seed").universal_themes.mean()), 0.01)
        chk("E12", "E12-3 stability n_pairs == 210 = C(21,2) in every row", True, bool((st.n_pairs == 210).all()), kind="bool")
        if have("E11_M10_primary_seed.csv"):
            p = pd.read_csv(os.path.join(OUT, "E11_M10_primary_seed.csv"))
            p = p[p.stage == "PM"].set_index("city").purity
            q = gk[(gk.grid == 10) & (gk.K == "5+5") & (gk.seed == 42)].set_index("city").merged_purity
            chk("E12", "E12-3 seed42 10x10 PM purity == T6-1 M10 (regression)", True,
                bool(all(abs(float(p[c]) - float(q[c])) < 1e-4 for c in CITIES)), kind="bool")
    if have12("E12_4_subclusters.csv", "E12_4_ari_vs_kmeans.csv"):
        sc = pd.read_csv(os.path.join(E12, "E12_4_subclusters.csv"))
        m = sc[sc.model == "M6PM"]
        tot = m.groupby(["city", "K_sub"]).n.sum().unstack()
        chk("E12", "E12-4 M6PM rows == 42 (2+3+4+5 sub-clusters x 3 cities)", 42, int(len(m)), tol=0)
        chk("E12", "E12-4 M6PM target sizes 5532/4805/7638 at every K_sub", True,
            bool(all((tot.loc[c] == n).all() for c, n in (("nyc", 5532), ("chicago", 4805), ("la", 7638)))), kind="bool")
    if have12("E12_4_subclusters.csv") and (pd.read_csv(os.path.join(E12, "E12_4_subclusters.csv")).model == "AF").any():
        af = pd.read_csv(os.path.join(E12, "E12_4_subclusters.csv")); af = af[af.model == "AF"]
        tot = af.groupby(["city", "K_sub"]).n.sum().unstack()
        chk("E12", "E12-4 AF rows == 42 and keyword J to M6PM = 0.818 (all cities)", True,
            bool(len(af) == 42 and np.allclose(af.match_jaccard_to_M6PM.unique(), [0.818], atol=1e-3)), kind="bool")
        chk("E12", "E12-4 AF target sizes 7979/7463/7989 at every K_sub", True,
            bool(all((tot.loc[c] == n).all() for c, n in (("nyc", 7979), ("chicago", 7463), ("la", 7989)))), kind="bool")
    if have12("E12_1_embedding_agreement.csv"):
        a = pd.read_csv(os.path.join(E12, "E12_1_embedding_agreement.csv"))
        al = a[a.polarity == "all"]
        chk("E12", "E12-1 agreement rows == 189 (63 sets x 3 polarity)", 189, int(len(a)), tol=0)
        chk("E12", "E12-1 cos(raw,lemma) pooled mean = 0.630", 0.630, float(al.cos_mean.mean()), 0.005)
        chk("E12", "E12-1 10-NN Jaccard pooled mean = 0.060", 0.060, float(al.knn10_jaccard_mean.mean()), 0.005)
        chk("E12", "E12-1 raw >256-token share 4.5-6.5% in every set", True,
            bool(((al.pct_over_maxseq >= 4.5) & (al.pct_over_maxseq <= 6.5)).all()), kind="bool")
    if have12("E12_2_validator_agreement.csv"):
        v = pd.read_csv(os.path.join(E12, "E12_2_validator_agreement.csv")).set_index("city")
        chk("E12", "E12-2 3-class kappa nyc/chi/la = .574/.576/.564", True,
            bool(np.allclose(v.loc[CITIES, "kappa_3class"].values, [0.5739, 0.5759, 0.5640], atol=1e-3)), kind="bool")
        chk("E12", "E12-2 2-class kappa (non-neutral) = .810/.786/.793", True,
            bool(np.allclose(v.loc[CITIES, "kappa_2class_nonneutral"].values, [0.8097, 0.7861, 0.7926], atol=1e-3)), kind="bool")
        chk("E12", "E12-2 text-neutral recall of 3-star reviews <= 12% everywhere", True,
            bool((v.recall_text_neutral_given_3star <= 0.12).all()), kind="bool")
    if have12("E12_5_panel_items.csv", "E12_5_rater_order_r1.csv", "E12_5_rater_order_r4.csv", "E12_5_key.csv"):
        import re
        it = pd.read_csv(os.path.join(E12, "E12_5_panel_items.csv"), encoding="utf-8-sig")
        comp = it.groupby(["model_code", "set_type"]).size()
        chk("E12", "E12-5 panel items == 90 with unique 8-digit ids", True,
            bool(len(it) == 90 and it.item_id.nunique() == 90 and it.item_id.astype(str).str.len().eq(8).all()), kind="bool")
        chk("E12", "E12-5 composition 30 random x 2 codes + 30 boundary x 1 code", True,
            bool(sorted(comp.tolist()) == [30, 30, 30] and int((it.set_type == "random").sum()) == 60), kind="bool")
        trans = int((it.model_code.values[1:] != it.model_code.values[:-1]).sum())
        chk("E12", "E12-5 row order not model-major (code transitions >= 25)", True, bool(trans >= 25), kind="bool")
        txt = " ".join(it[[f"review_{k}" for k in range(1, 9)]].astype(str).values.ravel())
        chk("E12", "E12-5 no e-mail / phone pattern left in review texts", True,
            bool(re.search(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", txt) is None and re.search(r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}", txt) is None), kind="bool")
        ok_orders = True
        for r in range(1, 5):
            o = pd.read_csv(os.path.join(E12, f"E12_5_rater_order_r{r}.csv"))
            ok_orders &= bool(len(o) == 90 and o.item_id.nunique() == 90 and set(o.item_id) == set(it.item_id)
                              and o.block.iloc[0] == ("a_main" if r in (1, 3) else "b_boundary"))
        chk("E12", "E12-5 rater orders: 4 x 90 unique items, counterbalanced blocks", True, bool(ok_orders), kind="bool")
    if have12("E12_1_metrics.csv", "E12_1_stats.csv"):
        m = pd.read_csv(os.path.join(E12, "E12_1_metrics.csv")); m10 = m[m.model == "M10"]
        s = pd.read_csv(os.path.join(E12, "E12_1_stats.csv"))
        chk("E12", "E12-1 M10 rows == 126 (63 sets x raw/lemma)", 126, int(len(m10)), tol=0)
        chk("E12", "E12-1 M10 lemma arm reproduces E11 in 63/63 sets", True,
            bool(m10[m10.input == "lemma"].source.str.contains("regression PASS").all()), kind="bool")
        p = s[(s.model == "M10") & (s.scope == "pooled") & (s.metric == "purity")].iloc[0]
        chk("E12", "E12-1 M10 pooled purity raw-lemma = +0.0329", 0.0329, float(p.mean_diff_raw_minus_lemma), 0.0005)
        chk("E12", "E12-1 M10 raw > lemma purity in every set (63/63)", True,
            bool((m10[m10.input == "raw"].set_index(["city", "seed"]).purity
                  > m10[m10.input == "lemma"].set_index(["city", "seed"]).purity).all()), kind="bool")
        das = m[m.model.isin(["AF", "M6PM"])]
        if len(das):   # GPU arms (45): 5 init seeds x 3 cities x 2 models x raw/lemma
            chk("E12", "E12-1 rows == 186 (M10 126 + AF 30 + M6PM 30)", 186, int(len(m)), tol=0)
            seeded = das[(das.input == "lemma") & (das.seed != 42)]
            chk("E12", "E12-1 AF/M6PM lemma arms reproduce E9 stage-1 purity (24/24)", True,
                bool(len(seeded) == 24 and seeded.source.str.contains("regression PASS").all()), kind="bool")
            chk("E12", "E12-1 AF/M6PM no collapsed map (active >= 10, max node < 50%)", True,
                bool((das.active_nodes >= 10).all() and (das.max_node_pct < 50).all()), kind="bool")
            chk("E12", "E12-1 AF/M6PM raw-input maps: active 100/100 (30/30)", True,
                bool((das[das.input == "raw"].active_nodes == 100).all()), kind="bool")
            for mod, exp in (("AF", 0.034), ("M6PM", 0.0431)):
                p = s[(s.model == mod) & (s.scope == "pooled") & (s.metric == "purity")].iloc[0]
                chk("E12", f"E12-1 {mod} pooled purity raw-lemma = +{exp} (n=15)", exp, float(p.mean_diff_raw_minus_lemma), 0.0005)
                r_ = das[(das.model == mod) & (das.input == "raw")].set_index(["city", "seed"]).purity
                l_ = das[(das.model == mod) & (das.input == "lemma")].set_index(["city", "seed"]).purity
                chk("E12", f"E12-1 {mod} raw > lemma purity in every seed (15/15)", True,
                    bool(len(r_) == 15 and (r_ > l_.loc[r_.index]).all()), kind="bool")
            if "wilcoxon_p_exact" in s.columns:      # 2026-11-13 correction: method recorded, exact value for tied samples
                pa = s[(s.model == "AF") & (s.scope == "pooled") & (s.metric == "purity")].iloc[0]
                chk("E12", "E12-1 AF pooled purity exact Wilcoxon p = 6.1e-5 (approx 6.5e-4)", True,
                    bool(abs(float(pa.wilcoxon_p_exact) - 2 / 2 ** 15) < 1e-12 and "ties" in str(pa.wilcoxon_method)
                         and abs(float(pa.wilcoxon_p) - 6.533e-4) < 1e-6), kind="bool")
                ex = s[s.wilcoxon_method == "exact"]
                chk("E12", "E12-1 exact-method rows: scipy p == enumeration p", True,
                    bool(len(ex) > 0 and (ex.wilcoxon_p - ex.wilcoxon_p_exact).abs().max() < 1e-12), kind="bool")
            chk("E12", "E12-1 M6PM theme-J contrast excl. self-reference seed present", True,
                bool(((s.model == "M6PM") & (s.metric == "theme_jaccard_excl_selfref") & (s.scope == "pooled")).any()), kind="bool")
    if have12("E12_2_metrics.csv", "E12_2_stats.csv"):
        m = pd.read_csv(os.path.join(E12, "E12_2_metrics.csv")); m10 = m[m.model == "M10"]
        chk("E12", "E12-2 M10 rows == 126 (3 x 21 seeds x 2 variants)", 126, int(len(m10)), tol=0)
        a = m10[m10.variant == "4+2+4"].set_index(["city", "seed"]); b = m10[m10.variant == "5+0+5"].set_index(["city", "seed"])
        chk("E12", "E12-2 M10 purity3 identical across merge variants (63 pairs)", True,
            bool((a.purity3 - b.loc[a.index].purity3).abs().max() < 1e-9), kind="bool")
        chk("E12", "E12-2 M10 maps with a neutral node == 9/63", 9, int((a.n_neu_nodes > 0).sum()), tol=0)
        chk("E12", "E12-2 M10 pooled purity3 = 0.7719", 0.7719, float(a.purity3.mean()), 0.0005)
        chk("E12", "E12-2 M10 purity2 > majority baseline2 in every map", True,
            bool((a.purity2 > a.majority_baseline2).all()), kind="bool")
        chk("E12", "E12-2 M10 cluster ids: negative group starts at 7 (4+2+4)", True,
            bool((a.n_pos_clusters <= 4).all() and (a.n_neg_clusters <= 4).all() and (a.n_clusters == a.n_pos_clusters + a.n_neu_clusters + a.n_neg_clusters).all()), kind="bool")
        das = m[m.model.isin(["AF", "M6PM"])]
        if len(das):   # GPU arms (47): 5 init seeds x 3 cities x 2 models x 2 merge variants
            chk("E12", "E12-2 rows == 186 (M10 126 + AF 30 + M6PM 30)", 186, int(len(m)), tol=0)
            a2 = das[das.variant == "4+2+4"].set_index(["model", "city", "seed"])
            b2 = das[das.variant == "5+0+5"].set_index(["model", "city", "seed"])
            chk("E12", "E12-2 AF/M6PM purity3 equal across variants (|d|<0.001, 30 pairs)", True,
                bool(len(a2) == 30 and (a2.purity3 - b2.loc[a2.index].purity3).abs().max() < 1e-3), kind="bool")
            chk("E12", "E12-2 AF pooled purity3 = 0.7762", 0.7762, float(a2.loc["AF"].purity3.mean()), 0.0005)
            chk("E12", "E12-2 M6PM pooled purity3 = 0.7549", 0.7549, float(a2.loc["M6PM"].purity3.mean()), 0.0005)
            chk("E12", "E12-2 AF/M6PM purity2 > majority baseline2 in every map (30/30)", True,
                bool((a2.purity2 > a2.majority_baseline2).all()), kind="bool")
            chk("E12", "E12-2 maps with a neutral node: AF 1/15, M6PM 8/15", True,
                bool(int((a2.loc["AF"].n_neu_nodes > 0).sum()) == 1 and int((a2.loc["M6PM"].n_neu_nodes > 0).sum()) == 8), kind="bool")
            chk("E12", "E12-2 AF/M6PM no collapsed map (active 100, max node < 50%)", True,
                bool((das.active_nodes == 100).all() and (das.max_node_pct < 50).all()), kind="bool")
            figs = [os.path.normpath(os.path.join(OUT, "..", "figures", "E12", f"fig_E12_2_som_3class_{c}_{mod}.png"))
                    for c in ("nyc", "chicago", "la") for mod in ("AF", "M6PM")]
            chk("E12", "E12-2 AF/M6PM figures present (6 png)", 6, int(sum(os.path.exists(f) for f in figs)), tol=0)
    if have12("E12_6_panel_stats.csv", "E12_6_panel_stats_blind.csv", "E12_6_item_means.csv", "panel_responses_r1.csv",
              "panel_responses_r2.csv", "panel_responses_r3.csv", "panel_responses_r4.csv"):
        # E12-6 (2026-11-13): registered panel aggregation on the four PI-designated workbooks (49 strict -> 50 defaults)
        import hashlib, re as _re
        SC = ["coherence", "actionability", "distinctiveness"]
        rr = pd.concat([pd.read_csv(os.path.join(E12, f"panel_responses_r{k}.csv")) for k in range(1, 5)], ignore_index=True)
        chk("E12", "E12-6 responses: 4 raters x 90 items = 360 rows, every item rated 4 times", True,
            bool(len(rr) == 360 and rr.rater.nunique() == 4 and (rr.groupby("rater").item_id.nunique() == 90).all()
                 and (rr.groupby("item_id").size() == 4).all()), kind="bool")
        chk("E12", "E12-6 responses: all 1,080 scale values in 1..5, no empty label", True,
            bool(rr[SC].isin([1, 2, 3, 4, 5]).all().all() and rr.theme_label.notna().all()), kind="bool")
        ps = pd.read_csv(os.path.join(E12, "E12_6_panel_stats.csv")); pb = pd.read_csv(os.path.join(E12, "E12_6_panel_stats_blind.csv"))
        ps["v"] = pd.to_numeric(ps.value, errors="coerce")
        sha = hashlib.sha256(open(os.path.join(E12, "E12_6_panel_stats_blind.csv"), "rb").read()).hexdigest()
        logged = _re.findall(r"KEY READ \(E12_5_key\.csv\) after saving (\d+) blind rows; blind snapshot E12_6_panel_stats_blind\.csv sha256=([0-9a-f]{64})",
                             open(os.path.join(E12, "E12_run_log.md"), encoding="utf-8").read())
        chk("E12", "E12-6 blind snapshot SHA-256 == hash logged at key read (117 rows)", True,
            bool(len(logged) == 1 and logged[0][1] == sha and int(logged[0][0]) == len(pb) == 117), kind="bool")
        head = ps.iloc[:len(pb)].reset_index(drop=True)
        same_txt = all((head[c].astype(str) == pb[c].astype(str)).all() for c in ("section", "metric"))
        same_num = bool(((head.v - pd.to_numeric(pb.value, errors="coerce")).abs().fillna(0) < 1e-12).all()
                        and ((head.ci_lo - pb.ci_lo).abs().fillna(0) < 1e-12).all() and ((head.p - pb.p).abs().fillna(0) < 1e-12).all())
        chk("E12", "E12-6 blind rows unchanged in the final file; only 'unblinded' rows appended", True,
            bool(same_txt and same_num and set(ps.iloc[len(pb):].section) == {"unblinded"}), kind="bool")
        g6 = lambda sec, met, sc=None, scope=None: ps[(ps.section == sec) & (ps.metric == met) & ((ps.scale == sc) if sc else True)
                                                      & ((ps.scope == scope) if scope else True)]
        chk("E12", "E12-6 Fleiss kappa (90 items, 4 raters) = 0.761", 0.7609, float(g6("agreement", "fleiss_kappa_theme_label", None, "all_90").v.iloc[0]), 0.0005)
        chk("E12", "E12-6 label majority 82/90, unanimous 54/90", True,
            bool(round(90 * g6("agreement", "majority_label_share_ge3of4", None, "all_90").v.iloc[0]) == 82
                 and round(90 * g6("agreement", "unanimous_label_share", None, "all_90").v.iloc[0]) == 54), kind="bool")
        chk("E12", "E12-6 ICC(2,k) coh/act/dis = .8615/.8111/.8518", True,
            bool(all(abs(float(g6("agreement", "ICC2k", s_, "all_90").v.iloc[0]) - e) < 0.0005 for s_, e in zip(SC, (0.8615, 0.8111, 0.8518)))), kind="bool")
        chk("E12", "E12-6 ICC(2,1) coh/act/dis = .6086/.5177/.5897", True,
            bool(all(abs(float(g6("agreement", "ICC21", s_, "all_90").v.iloc[0]) - e) < 0.0005 for s_, e in zip(SC, (0.6086, 0.5177, 0.5897)))), kind="bool")
        # independent recomputation of the item means and the main contrast from the response files (not via 50's outputs)
        it6 = pd.read_csv(os.path.join(E12, "E12_5_panel_items.csv"), encoding="utf-8-sig")[["item_id", "model_code", "set_type", "city", "cluster_id"]]
        im6 = rr.groupby("item_id")[SC].mean().reset_index().merge(it6, on="item_id")
        cell = im6.groupby(["model_code", "set_type"])[SC].mean().round(4)
        exp6 = {("A", "random"): (3.6917, 3.6833, 3.6333), ("B", "random"): (3.1417, 3.6167, 3.2), ("B", "boundary"): (3.925, 3.4583, 3.575)}
        chk("E12", "E12-6 item means A-rand / B-rand / B-bound (recomputed from responses)", True,
            bool(all(abs(cell.loc[k, s_] - e[j]) < 0.0005 for k, e in exp6.items() for j, s_ in enumerate(SC))), kind="bool")
        dAB = cell.loc[("A", "random")] - cell.loc[("B", "random")]
        chk("E12", "E12-6 A-B on random items = +0.550 / +0.067 / +0.433 (recomputed == 50)", True,
            bool(all(abs(dAB[s_] - e) < 0.0006 and abs(float(g6("main_random", "diff_A_minus_B", s_).v.iloc[0]) - e) < 0.0006
                     for s_, e in zip(SC, (0.55, 0.0667, 0.4333)))), kind="bool")
        chk("E12", "E12-6 bootstrap CI: coherence [0.09,1.02] excludes 0; distinctiveness includes 0", True,
            bool(float(g6("main_random", "diff_A_minus_B", "coherence").ci_lo.iloc[0]) > 0
                 and float(g6("main_random", "diff_A_minus_B", "distinctiveness").ci_lo.iloc[0]) < 0 < float(g6("main_random", "diff_A_minus_B", "distinctiveness").ci_hi.iloc[0])
                 and float(g6("main_random", "diff_A_minus_B", "actionability").ci_lo.iloc[0]) < 0 < float(g6("main_random", "diff_A_minus_B", "actionability").ci_hi.iloc[0])), kind="bool")
        chk("E12", "E12-6 Mann-Whitney p coh/act/dis = .0313/.6829/.0642", True,
            bool(all(abs(float(g6("main_random", "mannwhitney_U", s_).p.iloc[0]) - e) < 0.0005 for s_, e in zip(SC, (0.0313, 0.6829, 0.0642)))), kind="bool")
        chk("E12", "E12-6 M6PM random-boundary = -0.783 / +0.158 / -0.375; Wilcoxon p .0002/.268/.006", True,
            bool(all(abs(float(g6("exemplar_effect", "random_minus_boundary_mean", s_).v.iloc[0]) - e) < 0.0006 for s_, e in zip(SC, (-0.7833, 0.1583, -0.375)))
                 and all(abs(float(g6("exemplar_effect", "wilcoxon_W", s_).p.iloc[0]) - e) < 0.0005 for s_, e in zip(SC, (0.000205, 0.267553, 0.00608)))), kind="bool")
        dec = ps[ps.metric == "preregistered_decision"].value.astype(str)
        k6 = pd.read_csv(os.path.join(E12, "E12_5_key.csv"))
        chk("E12", "E12-6 unblinded: code_to_model == key file; decision = 'AF recommended default'", True,
            bool(len(dec) == 1 and dec.iloc[0].startswith("AF recommended default")
                 and ps[ps.metric == "code_to_model"].value.iloc[0] == ", ".join(f"{c}={m}" for c, m in sorted(zip(k6.model_code, k6.model)))), kind="bool")
        if have12("E12_6_panel_sensitivity.csv"):
            sv = pd.read_csv(os.path.join(E12, "E12_6_panel_sensitivity.csv"))
            rule = sv[sv.metric == "preregistered_rule_on_subset"]
            chk("E12", "E12-6 sensitivity (6 rater subsets, separate file): same decision in all", True,
                bool(len(rule) == 6 and rule.value.str.startswith("AF recommended default").all()
                     and (sv.analysis.str.startswith("SENSITIVITY")).all()), kind="bool")
    if have12("E12_runtime.csv"):
        r = pd.read_csv(os.path.join(E12, "E12_runtime.csv"))
        t = r[(r.city == "nyc") & (r.seed == 42) & r.stage.isin(["train_3000ep", "fit_kmeans+som"])].set_index("model").seconds
        chk("E12", "U3 nyc seed42 M6PM training = 2918.1 s", 2918.1, float(t["M6PM"]), 0.1)
        chk("E12", "U3 nyc seed42 AF training = 2240.0 s", 2240.0, float(t["AF"]), 0.1)
        chk("E12", "U3 nyc seed42 M10 fit = 11.5 s", 11.5, float(t["M10"]), 0.1)
        if (r.stage == "train_3000ep_raw").any():
            chk("E12", "E12 runtime: 30 raw-input + 30 natural-sample GPU training rows", True,
                bool((r.stage == "train_3000ep_raw").sum() == 30 and (r.stage == "train_3000ep_natural").sum() == 30), kind="bool")


def _sha256(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _max_run(seq):
    best = run = 0; prev = object()
    for v in seq:
        run = run + 1 if v == prev else 1
        best = max(best, run); prev = v
    return best


def verify_E12_7(data_dir=None, items_path=None):
    """E12-7 corrected boundary panel (round 3).
    Stage 1 (items, orders, blank workbooks, code checks) is verified as soon as the files exist; the receipt, extraction and
    aggregation checks appear only when those files exist. E12_7_key.csv is opened ONLY after the frozen blind table exists.
    data_dir: where receipts / returned workbooks / responses / stats live (default outputs/E12; a scratch dir in tests)."""
    X = "E12"
    D = data_dir or E12
    s1 = ["E12_7_selection_checks.csv", "E12_7_margin_audit.csv", "E12_7_exemplar_indices.csv", "E12_7_panel_items.csv"]
    if not have12(*s1):
        lp = os.path.join(E12, "E12_run_log.md")
        if any(have12(f) for f in s1) or (os.path.exists(lp) and "[E12-7]" in open(lp, encoding="utf-8").read()):
            chk(X, "E12-7 stage-1 files present (item table, exemplar indices, selection checks, margin audit)", True, False, kind="bool")
        return
    BASE = os.path.dirname(OUT)
    SC = ["coherence", "actionability", "distinctiveness"]
    RATERS = ["r1", "r2", "r3", "r4"]
    # ---- V1-V4 (as written by 58) ------------------------------------------------------------------------------------
    ck = pd.read_csv(os.path.join(E12, "E12_7_selection_checks.csv"))
    au = pd.read_csv(os.path.join(E12, "E12_7_margin_audit.csv"))
    r2cols = ["mean_abs_m_r2_random", "mean_abs_m_r2_centroid", "mean_abs_m_r2_most_separated"]
    chk(X, "E12-7 V1 independent recomputation: same 8 ids and order in 60/60 clusters", True,
        bool(len(ck) == 60 and ck.V1_same_ids.all() and ck.V1_same_order.all()), kind="bool")
    chk(X, "E12-7 V2 mean|m|: boundary < round-2 random, centroid, most-separated in 60/60", True,
        bool(ck.V2_smaller_than_all.all() and (ck.mean_abs_m_boundary < ck[r2cols].min(axis=1)).all()), kind="bool")
    mm = ck.groupby("model")[["mean_abs_m_boundary"] + r2cols].mean()
    chk(X, "E12-7 V2 mean|m| by model: M6PM .0023/.0977/.1519/.2730, AF .0157/.1437/.2508/.3748", True,
        bool(all(abs(mm.loc[m_, c_] - e) < 0.00015 for m_, es in (("M6PM", (0.0023, 0.0977, 0.1519, 0.2730)), ("AF", (0.0157, 0.1437, 0.2508, 0.3748)))
                 for c_, e in zip(["mean_abs_m_boundary"] + r2cols, es))), kind="bool")
    chk(X, "E12-7 V3 margin audit: 60 clusters; m>0 members in 55; 198/480 selected have m>0", True,
        bool(len(au) == 60 and int((au.share_m_gt_0 > 0).sum()) == 55 and int(au.n_selected_m_gt_0.sum()) == 198
             and au.groupby("model").n_selected_m_gt_0.sum().to_dict() == {"AF": 81, "M6PM": 117}), kind="bool")
    chk(X, "E12-7 V3 largest |m| among the selected reviews = 0.1003", 0.1003, float(au.selected_abs_m_max.max()), 0.00005)
    chk(X, "E12-7 V4 overlap with round-2 sets (reviews): random 16, most-separated 0, centroid 3", True,
        bool((int(ck.V4_overlap_r2_random.sum()), int(ck.V4_overlap_r2_most_separated.sum()), int(ck.V4_overlap_r2_centroid.sum())) == (16, 0, 3)), kind="bool")
    # ---- third implementation of the definition (float64 numpy, written here; does not import 36 / 58) ---------------
    ix = pd.read_csv(os.path.join(E12, "E12_7_exemplar_indices.csv"))
    stored = {(r.model, r.city, int(r.cluster_id)): [int(v) for v in str(r.row_indices).split(",")] for r in ix.itertuples() if r.set_type == "boundary"}
    r2ix = pd.read_csv(os.path.join(E12, "E12_5_exemplar_indices.csv"))
    r2sep = {(r.model, r.city, int(r.cluster_id)): [int(v) for v in str(r.row_indices).split(",")] for r in r2ix.itertuples() if r.set_type == "boundary"}
    n_same = n_sep = n_tie = n_pol = 0
    for city in CITIES:
        emb = np.load(os.path.join(BASE, "runs", "E0", city, "sbert_embeddings_processed.npy")).astype(np.float64)
        E = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        is_pos = (pd.read_csv(os.path.join(BASE, "runs", "E0", city, "hotel_preprocessed.csv"), encoding="utf-8", usecols=["polarity"]).polarity == "positive").values
        for model in ("M6PM", "AF"):
            lab = (pd.read_csv(os.path.join(BASE, "runs", "E0", city, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8")["cluster"].values
                   if model == "M6PM" else np.load(os.path.join(BASE, "runs", "E12", "U3", city, "seed42", "AF", "dasom_sbert_uniAlpha_merged_labels.npy")))
            cen = {}
            for c in range(1, 11):
                v = E[lab == c].mean(axis=0); cen[c] = v / np.linalg.norm(v)
            for c in range(1, 11):
                rows = np.flatnonzero(lab == c)
                n_pol += int((is_pos[rows].mean() >= 0.5) == (c <= 5))      # the id rule behind 'same polarity group': 1-5 positive, 6-10 negative
                grp = [o for o in range(1, 11) if o != c and (o <= 5) == (c <= 5)]
                m = (1 - E[rows] @ cen[c]) - np.min(np.stack([1 - E[rows] @ cen[o] for o in grp], axis=1), axis=1)
                sel = rows[np.lexsort((rows, np.abs(m)))[:8]].tolist()
                n_same += int(sel == stored.get((model, city, c)))
                # the round-2 set called "boundary" = the 8 smallest SIGNED m (most-separated) — the error that E12-7 corrects.
                # Tie-tolerant: scripts/36 sorted float32 margins without a tie rule; M6PM / chicago / cluster 5 has seven members with
                # identical embeddings tied for the 8th place, and the stored set holds one of them.
                in5 = np.isin(rows, r2sep[(model, city, c)]); t8 = np.sort(m)[7]
                n_sep += int(len(set(r2sep[(model, city, c)])) == 8 and int(in5.sum()) == 8 and bool(m[in5].max() <= t8 + 1e-9) and bool(in5[m < t8 - 1e-9].all()))
                n_tie += int((np.abs(m - t8) <= 1e-9).sum() > 1 and np.sort(m)[8] - t8 <= 1e-9)
    chk(X, "E12-7 polarity groups: merged ids 1-5 majority-positive, 6-10 majority-negative (60 clusters)", 60, n_pol, tol=0)
    chk(X, "E12-7 boundary = 8 smallest |m|: recomputed here == stored indices (60 clusters)", 60, n_same, tol=0)
    chk(X, "E12-5 'boundary' set = 8 smallest SIGNED m (most-separated) in 60 clusters, ties allowed", 60, n_sep, tol=0)
    chk(X, "E12-5 'boundary' sets: exactly 1 cluster has a tie at the 8th place (M6PM chicago 5)", 1, n_tie, tol=0)
    # ---- items -------------------------------------------------------------------------------------------------------
    it = pd.read_csv(os.path.join(E12, "E12_7_panel_items.csv"), encoding="utf-8-sig", dtype={"item_id": str, "r2_random_item_id": str})
    it.attrs["path"] = items_path or os.path.join(E12, "E12_7_panel_items.csv")     # stage 2 (tests may pass an item file with dummy codes)
    it5 = pd.read_csv(os.path.join(E12, "E12_5_panel_items.csv"), encoding="utf-8-sig", dtype={"item_id": str})
    cnt = it.groupby(["model_code", "set_type"]).size().to_dict()
    chk(X, "E12-7 items: 72 = 60 boundary + 12 anchor; per code 30 boundary + 6 anchor", True,
        bool(len(it) == 72 and set(it.model_code) == {"P", "Q"} and all(cnt.get((c, s)) == n for c in "PQ" for s, n in (("boundary", 30), ("anchor", 6)))), kind="bool")
    chk(X, "E12-7 items: per code x city 10 boundary clusters (ids 1-10) + 2 anchors", True,
        bool(all(sorted(g[g.set_type == "boundary"].cluster_id) == list(range(1, 11)) and (g.set_type == "anchor").sum() == 2
                 for _, g in it.groupby(["model_code", "city"])) and it.groupby(["model_code", "city"]).ngroups == 6), kind="bool")
    chk(X, "E12-7 item ids: 72 unique 8-digit ids, disjoint from the 90 round-2 ids", True,
        bool(it.item_id.is_unique and it.item_id.str.fullmatch(r"[1-9]\d{7}").all() and not set(it.item_id) & set(it5.item_id) and len(it5) == 90), kind="bool")
    r2 = it5.set_index("item_id")
    txt = ["top10_keywords", "top15_keywords"] + [f"review_{k}" for k in range(1, 9)]
    lk = it.assign(r2_set=it.r2_random_item_id.map(r2.set_type), r2_city=it.r2_random_item_id.map(r2.city),
                   r2_cluster=it.r2_random_item_id.map(r2.cluster_id), r2_code=it.r2_random_item_id.map(r2.model_code))
    chk(X, "E12-7 every item links to the round-2 RANDOM item of the same city/cluster/model", True,
        bool((lk.r2_set == "random").all() and (lk.r2_city == lk.city).all() and (lk.r2_cluster == lk.cluster_id).all()
             and (lk.groupby("model_code").r2_code.nunique() == 1).all() and lk.r2_code.nunique() == 2
             and lk[lk.set_type == "boundary"].r2_random_item_id.is_unique), kind="bool")
    anc = it[it.set_type == "anchor"]
    chk(X, "E12-7 anchors: keywords and 8 reviews identical to the linked round-2 item (12 items)", True,
        bool(len(anc) == 12 and all(str(getattr(a, c)) == str(r2.loc[a.r2_random_item_id, c]) for a in anc.itertuples() for c in txt)), kind="bool")
    bnd = it[it.set_type == "boundary"]
    chk(X, "E12-7 boundary items: keywords == round-2 item of the cluster; all 8 review cells filled", True,
        bool(all(str(b.top15_keywords) == str(r2.loc[b.r2_random_item_id, "top15_keywords"]) for b in bnd.itertuples())
             and it[[f"review_{k}" for k in range(1, 9)]].notna().all().all()), kind="bool")
    # ---- rater orders ------------------------------------------------------------------------------------------------
    info = it.set_index("item_id")
    need = ([f"E12_7_rater_order_{r}.csv" for r in RATERS] + ["E12_7_rater_order_draws.csv", "E12_7_workbook_build.json"]
            + [os.path.join("panel3_workbooks", f"E12_7_panel_workbook_{r}.xlsx") for r in RATERS])
    chk(X, "E12-7 design files present: 4 rater orders, draws file, build record, 4 master workbooks", True, bool(have12(*need)), kind="bool")
    mgt = au[["model", "city", "cluster_id", "selected_abs_m_max"]].merge(ck[["model", "city", "cluster_id", "mean_abs_m_boundary"]], on=["model", "city", "cluster_id"])
    chk(X, "E12-7 D2 preconditions: margin tables join to 60 clusters (30 per model), mean |m| > 0, max |m| <= 0.01 in AF 20 / M6PM 27", True,
        bool(len(mgt) == 60 and mgt.groupby("model").size().to_dict() == {"AF": 30, "M6PM": 30} and (mgt.mean_abs_m_boundary > 0).all()
             and mgt[mgt.selected_abs_m_max <= 0.01].groupby("model").size().to_dict() == {"AF": 20, "M6PM": 27}), kind="bool")
    if have12(*[f"E12_7_rater_order_{r}.csv" for r in RATERS]):
        seqs = []; ok = True; worst = 0; ok_anc = True; gaps = []; apos = []; runs_ = []
        # the 12 same-keyword pairs: same City and the same 15 keywords = an anchor and the boundary item of the same cluster
        pairs = [tuple(g.item_id) for _, g in it.groupby(["city", "top15_keywords"]) if len(g) > 1]
        ok_pairs = bool(len(pairs) == 12 and all(len(p_) == 2 and sorted(info.loc[list(p_), "set_type"]) == ["anchor", "boundary"]
                                                 and info.loc[p_[0], "r2_random_item_id"] == info.loc[p_[1], "r2_random_item_id"] for p_ in pairs))
        for r in RATERS:
            o = pd.read_csv(os.path.join(E12, f"E12_7_rater_order_{r}.csv"), dtype={"item_id": str})
            seq = o.item_id.tolist(); seqs.append(tuple(seq))
            ok &= o.order_index.tolist() == list(range(1, 73)) and sorted(seq) == sorted(it.item_id)
            worst = max(worst, _max_run(info.loc[seq, "city"].tolist()), _max_run(info.loc[seq, "model_code"].tolist()))
            st_ = info.loc[seq, "set_type"].tolist(); pos = {v: i for i, v in enumerate(seq)}
            ok_anc &= st_[:36].count("anchor") == 6 and st_[36:].count("anchor") == 6
            apos.append(" ".join(str(i_ + 1) for i_, v_ in enumerate(st_) if v_ == "anchor"))
            runs_.append((_max_run(info.loc[seq, "city"].tolist()), _max_run(info.loc[seq, "model_code"].tolist())))
            gaps.append(min(abs(pos[a_] - pos[b_]) for a_, b_ in pairs) if ok_pairs else -1)
        chk(X, "E12-7 rater orders: 4 distinct permutations of the 72 ids", True, bool(ok and len(set(seqs)) == 4), kind="bool")
        chk(X, "E12-7 rater orders: longest run of one city / one code <= 3", True, bool(worst <= 3), kind="bool")
        chk(X, "E12-7 rater orders (D3): 6 anchors in positions 1-36 and 6 in 37-72, every rater", True, bool(ok_anc), kind="bool")
        chk(X, "E12-7 rater orders (D3): 12 same-keyword pairs (anchor + boundary item), each >= 12 rows apart; minima 27/12/13/23", True,
            bool(ok_pairs and gaps == [27, 12, 13, 23]), kind="bool")
        if have12("E12_7_rater_order_draws.csv"):
            # replay, written here (no code of 58): the stored order must be the FIRST permutation of default_rng([43, r]) that meets all four constraints
            dr = pd.read_csv(os.path.join(E12, "E12_7_rater_order_draws.csv")).set_index("rater")
            ids = it.item_id.astype("int64").values
            cty, cde, stp_ = (dict(zip(ids.tolist(), it[c_].tolist())) for c_ in ("city", "model_code", "set_type"))
            ipairs = [(int(a_), int(b_)) for a_, b_ in pairs]

            def _valid(sq):
                if sum(stp_[v] == "anchor" for v in sq[:36]) != 6:
                    return False
                ps_ = {v: i for i, v in enumerate(sq)}
                if min(abs(ps_[a_] - ps_[b_]) for a_, b_ in ipairs) < 12:
                    return False
                return _max_run([cty[v] for v in sq]) <= 3 and _max_run([cde[v] for v in sq]) <= 3
            ok_first = ok_pairs; nd = []
            for k_, r in enumerate(RATERS, 1):
                g_ = np.random.default_rng([43, k_]); target = int(dr.loc[r, "draws"]); first = None
                for n_ in range(1, target + 1):
                    sq = g_.permutation(ids).tolist()
                    if _valid(sq):
                        first = (n_, sq); break
                ok_first &= bool(first and first[0] == target and [str(v) for v in first[1]] == list(seqs[k_ - 1]))
                nd.append(target)
            chk(X, f"E12-7 rater orders: stored order == FIRST permutation of default_rng([43, r]) meeting the 4 constraints (replayed, numpy {np.__version__})", True,
                bool(ok_first), kind="bool")
            chk(X, "E12-7 rater orders: number of draws r1-r4 = 15,879 / 46,975 / 18,772 / 57,734; every column of the draws file == recomputed", True,
                bool(nd == [15879, 46975, 18772, 57734] and dr.loc[RATERS, "min_pair_distance"].tolist() == gaps
                     and (dr.anchors_pos_1_36 == 6).all() and (dr.anchors_pos_37_72 == 6).all()
                     and dr.loc[RATERS, "anchor_positions"].tolist() == apos
                     and list(zip(dr.loc[RATERS, "max_run_city"], dr.loc[RATERS, "max_run_code"])) == runs_
                     and dr.loc[RATERS, "generator"].tolist() == [f"default_rng([43, {k_}])" for k_ in range(1, 5)] and len(dr) == 4), kind="bool")
    # ---- distributed (blank) workbooks -------------------------------------------------------------------------------
    wbd = os.path.join(E12, "panel3_workbooks")
    if all(os.path.exists(os.path.join(wbd, f"E12_7_panel_workbook_{r}.xlsx")) for r in RATERS):
        from openpyxl import load_workbook
        ok_order = ok_blank = ok_code = True
        for r in RATERS:
            ws = load_workbook(os.path.join(wbd, f"E12_7_panel_workbook_{r}.xlsx"))["평가표"]
            hdr = [str(ws.cell(row=3, column=c).value or "").split("\n")[0].strip() for c in range(1, 12)]
            ci = hdr.index("Item ID") + 1
            ok_code &= bool("Model" in hdr and all(str(ws.cell(row=4 + i, column=hdr.index("Model") + 1).value)
                                                   == info.loc[str(ws.cell(row=4 + i, column=ci).value), "model_code"] for i in range(72)))
            o = pd.read_csv(os.path.join(E12, f"E12_7_rater_order_{r}.csv"), dtype={"item_id": str}).item_id.tolist()
            ok_order &= [str(ws.cell(row=4 + i, column=ci).value) for i in range(72)] == o and ws.cell(row=76, column=ci).value is None
            for name in ("Theme Label", "Coherence", "Actionability", "Distinctiveness"):
                cj = hdr.index(name) + 1
                ok_blank &= all(ws.cell(row=4 + i, column=cj).value is None for i in range(72))
        chk(X, "E12-7 blank workbooks r1-r4: 72 rows in the rater's order", True, bool(ok_order), kind="bool")
        chk(X, "E12-7 blank workbooks: all 4 x 288 label/score cells empty (no pre-filled values)", True, bool(ok_blank), kind="bool")
        bj = os.path.join(E12, "E12_7_workbook_build.json")
        if os.path.exists(bj):
            import json
            cfg = json.load(open(bj, encoding="utf-8"))
            chk(X, "E12-7 workbooks (D1): partition-code build; column Model == blind code of the item table; file hashes == build record", True,
                bool(cfg.get("partition_code") is True and cfg.get("variant") == "partition_code" and ok_code
                     and cfg.get("items_sha256") == _sha256(os.path.join(E12, "E12_7_panel_items.csv"))
                     and all(_sha256(os.path.join(wbd, f"E12_7_panel_workbook_{r}.xlsx")) == cfg["workbook_sha256"].get(r) for r in RATERS)), kind="bool")
            # the builder's own verification (marker, note texts incl. the round-2 Distinctiveness wording and note 6, card headers, protection)
            import importlib.util as _iu
            _s59 = _iu.spec_from_file_location("m59", os.path.join(BASE, "scripts", "59_e12_7_build_workbooks.py"))
            m59 = _iu.module_from_spec(_s59); _s59.loader.exec_module(m59)
            _items59 = pd.read_csv(os.path.join(E12, "E12_7_panel_items.csv"), encoding="utf-8-sig"); _lab59 = m59.m51.load_labels()
            vw = [m59.verify_workbook(os.path.join(wbd, f"E12_7_panel_workbook_{r}.xlsx"), r, _items59,
                                      pd.read_csv(os.path.join(E12, f"E12_7_rater_order_{r}.csv")), _lab59) for r in RATERS]
            chk(X, f"E12-7 workbooks: builder self-verification of the 4 masters (marker '{m59.MARKER[-16:]}', notes, cards, protection): 0 issues", 0,
                int(sum(len(v_) for v_ in vw)), tol=0)
    # ---- code checks C2-C4 (57) --------------------------------------------------------------------------------------
    if have12("E12_7_final_K_by_run_family.csv", "E12_7_E12_2_final_K_distribution.csv"):
        fk = pd.read_csv(os.path.join(E12, "E12_7_final_K_by_run_family.csv"))
        v424 = fk.model.astype(str).str.endswith("/4+2+4")
        oth = fk[~v424]
        chk(X, "E12-7 C2: final K == target K in all 2,847 runs outside the 4+2+4 variant (34 rows)", True,
            bool(len(oth) == 34 and int(oth.n_runs.sum()) == 2847 and (oth.n_final_K_not_target == 0).all() and (oth.n_runs == oth.n_final_K_equal_target).all()), kind="bool")
        chk(X, "E12-7 C2: only E12-2 4+2+4 deviates — final K != 10 in 88 of 93 runs (AF 15/15, M10 62/63, M6PM 11/15)", True,
            bool(int(v424.sum()) == 3 and (fk[v424].run_family.str.startswith("E12-2")).all()
                 and dict(zip(fk[v424].model, fk[v424].n_final_K_not_target)) == {"AF/4+2+4": 15, "M10/4+2+4": 62, "M6PM/4+2+4": 11}), kind="bool")
        kd = pd.read_csv(os.path.join(E12, "E12_7_E12_2_final_K_distribution.csv"))
        d424 = {(r.model, int(r.n_clusters)): int(r.n_runs) for r in kd[kd.variant == "4+2+4"].itertuples()}
        chk(X, "E12-7 C3: 4+2+4 final K — AF 8:14 9:1; M10 8:54 9:8 10:1; M6PM 8:7 9:4 10:4", True,
            bool(d424 == {("AF", 8): 14, ("AF", 9): 1, ("M10", 8): 54, ("M10", 9): 8, ("M10", 10): 1, ("M6PM", 8): 7, ("M6PM", 9): 4, ("M6PM", 10): 4}), kind="bool")
        chk(X, "E12-7 C3: 5+0+5 final K = 10 in all 93 runs", True,
            bool((kd[kd.variant == "5+0+5"].n_clusters == 10).all() and int(kd[kd.variant == "5+0+5"].n_runs.sum()) == 93), kind="bool")
        if have12("E12_7_universal_themes_by_seed.csv", "E12_7_universal_themes_summary.csv"):
            ub = pd.read_csv(os.path.join(E12, "E12_7_universal_themes_by_seed.csv"))
            g = ub.groupby(["model", ub.seed_system.str.split(" ").str[0]]).n_universal.agg(["count", "mean", "std", "min", "max"])
            expc = {("M6PM", "resample"): (20, 7.10, 0.912, 6, 9), ("AF", "resample"): (20, 6.00, 1.257, 3, 8), ("M10", "resample"): (20, 4.45, 1.146, 3, 6),
                    ("M6PM", "init"): (5, 6.20, 1.483, 4, 8), ("AF", "init"): (5, 4.40, 1.140, 3, 6), ("M10", "init"): (21, 4.238, 1.261, 2, 6)}
            chk(X, "E12-7 C4: universal themes by seed — 6 model x seed-system rows (n, mean, sd, min, max)", True,
                bool(all(k in g.index and int(g.loc[k, "count"]) == e[0] and abs(g.loc[k, "mean"] - e[1]) < 0.0006 and abs(g.loc[k, "std"] - e[2]) < 0.0006
                         and int(g.loc[k, "min"]) == e[3] and int(g.loc[k, "max"]) == e[4] for k, e in expc.items())), kind="bool")
            sm = pd.read_csv(os.path.join(E12, "E12_7_universal_themes_summary.csv"))
            chk(X, "E12-7 C4: summary table == recomputation from the per-seed file", True,
                bool(len(sm) == 6 and all(abs(float(r_["mean"]) - g.loc[(r_["model"], r_["seed_system"].split(" ")[0]), "mean"]) < 0.0006 for _, r_ in sm.iterrows())), kind="bool")
    # ---- post-masking review overrides + design freeze -------------------------------------------------------------------
    if have12("E12_7_mask_review_overrides.csv"):
        ov = pd.read_csv(os.path.join(E12, "E12_7_mask_review_overrides.csv"), dtype=str)
        txt = " ".join(it[[f"review_{k}" for k in range(1, 9)]].astype(str).values.ravel())
        chk(X, "E12-7 mask review overrides: 8 reviews, 17 spans, positions + hash only; items hold [NAME] 82, [ROOM] 7", True,
            bool(len(ov) == 8 and int(ov.n_spans.astype(int).sum()) == 17 and list(ov.columns) == ["city", "row_index", "masked_sha256", "n_spans", "spans", "reason"]
                 and ov.spans.str.fullmatch(r"[0-9;\-]+").all() and txt.count("[NAME]") == 82 and txt.count("[ROOM]") == 7), kind="bool")
    import importlib.util
    _s = importlib.util.spec_from_file_location("m62", os.path.join(BASE, "scripts", "62_e12_7_design_freeze.py"))
    m62 = importlib.util.module_from_spec(_s); _s.loader.exec_module(m62)
    logt = open(os.path.join(E12, "E12_run_log.md"), encoding="utf-8").read()
    # checked as soon as a freeze OR any trace of a registration exists: a registration without a prior clean freeze fails
    if have12("E12_7_design_freeze.csv") or m62.RX_FREEZE.search(logt) or m62.registered(logt):
        dif = m62.status()
        chk(X, "E12-7 design freeze: table == last logged hash, logged before the 1st registration, no pinned file changed", True,
            bool(not dif), kind="bool")
        # 'specified before rating' (D2 rows) and 'analysis plan fixed before rating' rest on the scripts of the FIRST freeze
        ff = m62.first_freeze_table()
        an = ["scripts/50_panel_aggregate.py", "scripts/61_e12_7_panel_aggregate.py"]
        chk(X, "E12-7 analysis scripts 50 / 61 are byte-identical to the FIRST design freeze (no re-freeze of the analysis code)", True,
            bool(ff is not None and all((ff.file == f_).sum() == 1 and ff.loc[ff.file == f_, "sha256"].iloc[0] == _sha256(os.path.join(BASE, *f_.split("/"))) for f_ in an)),
            kind="bool")
    verify_E12_7_stage2(D, it)


def _load_m60():
    """scripts/60 (strict validation rules of the round-3 workbooks); a separate function so that tests can substitute it."""
    import importlib.util
    _s = importlib.util.spec_from_file_location("m60", os.path.join(os.path.dirname(OUT), "scripts", "60_e12_7_register_extract.py"))
    m60 = importlib.util.module_from_spec(_s); _s.loader.exec_module(m60)
    return m60


def verify_E12_2_neutral_nodes():
    """POST HOC breakdown of the nodes labelled neutral in E12-2 (65): node table against the metrics table, kinds, summary."""
    X = "E12"
    if not have12("E12_2_neutral_nodes.csv", "E12_2_neutral_node_summary.csv", "E12_2_metrics.csv"):
        return
    nd = pd.read_csv(os.path.join(E12, "E12_2_neutral_nodes.csv"))
    sm = pd.read_csv(os.path.join(E12, "E12_2_neutral_node_summary.csv")).set_index("model")
    m4 = pd.read_csv(os.path.join(E12, "E12_2_metrics.csv"))
    m4 = m4[m4.variant == "4+2+4"]
    mi = m4.set_index(["model", "city", "seed"])
    per = nd.groupby(["model", "city", "seed"]).size()
    ref = mi.n_neu_nodes
    chk(X, "E12-2 neutral nodes (post hoc): 24 nodes; per-map count == n_neu_nodes of E12_2_metrics in 93/93 maps; rows labelled POST_HOC", True,
        bool(len(nd) == 24 and len(ref) == 93 and int(ref.sum()) == 24 and (per.reindex(ref.index, fill_value=0) == ref).all()
             and nd.label.astype(str).str.startswith("POST_HOC").all() and (nd.n_reviews == nd.n_positive + nd.n_3star + nd.n_negative).all()
             and not nd.duplicated(["model", "city", "seed", "node"]).any() and (nd.node == nd.row * 10 + nd.col).all() and nd.node.between(0, 99).all()), kind="bool")

    def kind(r):
        p, n3, q = int(r.n_positive), int(r.n_3star), int(r.n_negative)
        top = max(p, n3, q)
        if top > 0 and n3 == top and p < top and q < top:
            return "strict_3star_plurality"
        if top > 0 and p == q == n3:
            return "tie_three_way"
        if top > 0 and p == q == top:
            return "tie_pos_neg"
        if top > 0 and n3 == top and (p == top) != (q == top):
            return "tie_with_3star"
        return "NOT_NEUTRAL"                                  # a unique positive or negative maximum: not a node of the neutral class
    kd = {m: tuple(int((g.kind == k).sum()) for k in ("strict_3star_plurality", "tie_pos_neg", "tie_with_3star", "tie_three_way")) for m, g in nd.groupby("model")}
    chk(X, "E12-2 neutral nodes: kind recomputed from the three counts; strict 3-star plurality / pos=neg tie / tie with 3-star / three-way = AF 0/1/0/0, M10 0/10/0/0, M6PM 2/7/4/0",
        True, bool((nd.apply(kind, axis=1) == nd.kind).all() and kd == {"AF": (0, 1, 0, 0), "M10": (0, 10, 0, 0), "M6PM": (2, 7, 4, 0)}), kind="bool")
    maps_any = {m: int(g.groupby(["city", "seed"]).ngroups) for m, g in nd.groupby("model")}
    maps_strict = {m: int(g[g.kind == "strict_3star_plurality"].groupby(["city", "seed"]).ngroups) for m, g in nd.groupby("model")}
    chk(X, "E12-2 neutral nodes: maps with a node labelled neutral AF 1/15, M10 9/63, M6PM 8/15; with a strict 3-star node 0 / 0 / 2; no node with 3-star above half", True,
        bool(maps_any == {"AF": 1, "M10": 9, "M6PM": 8} and maps_strict == {"AF": 0, "M10": 0, "M6PM": 2} and not (nd.n_3star * 2 > nd.n_reviews).any()), kind="bool")
    # the three counts of every node against the stored metrics of its map (3-star reviews of the sample: n x star_neutral_share)
    n3_city = {c: int(round(float(g.n.iloc[0]) * float(g.star_neutral_share.iloc[0]))) for c, g in m4.groupby("city")}
    tie, strict_share = len(per) == 18, {}
    for key, g in nd.groupby(["model", "city", "seed"]):
        r = mi.loc[key]
        tie &= (abs(g.n_3star.sum() / n3_city[key[1]] - float(r.neu_review_recall)) < 6e-5 and abs(g.n_reviews.sum() / int(r.n) - float(r.neu_node_review_share)) < 6e-5
                and abs(g.on_pos_neg_boundary.mean() - float(r.neu_boundary_share)) < 6e-5 and (abs(g.share_3star - g.n_3star / g.n_reviews) < 6e-5).all())
        strict_share[key] = float(g[g.kind == "strict_3star_plurality"].n_3star.sum()) / n3_city[key[1]]
    chk(X, "E12-2 neutral nodes: counts of the nodes == metrics of their map in 18/18 maps (3-star recall, review share, boundary share; share_3star)", True, bool(tie), kind="bool")
    ok = len(sm) == 4 and sm.label.astype(str).str.startswith("POST_HOC").all()
    for m in ("AF", "M10", "M6PM", "all"):
        g = nd if m == "all" else nd[nd.model == m]
        r = m4 if m == "all" else m4[m4.model == m]
        s_ = sm.loc[m]
        ss = [v for k_, v in strict_share.items() if m in ("all", k_[0])]
        ok &= (int(s_.n_maps) == len(r) and int(s_.n_active_nodes) == int(r.active_nodes.sum()) and int(s_.n_neutral_labelled_nodes) == len(g)
               and int(s_.n_strict_3star_plurality) == int((g.kind == "strict_3star_plurality").sum())
               and int(s_.n_tie_pos_neg) == int((g.kind == "tie_pos_neg").sum()) and int(s_.n_tie_with_3star) == int((g.kind == "tie_with_3star").sum())
               and int(s_.n_tie_three_way) == int((g.kind == "tie_three_way").sum()) and int(s_.n_nodes_3star_above_half) == int((g.n_3star * 2 > g.n_reviews).sum())
               and int(s_.maps_with_neutral_labelled_node) == int((r.n_neu_nodes > 0).sum()) == int(g.groupby(["model", "city", "seed"]).ngroups)
               and int(s_.maps_with_strict_node) == int(g[g.kind == "strict_3star_plurality"].groupby(["model", "city", "seed"]).ngroups)
               and int(s_.maps_without_neutral_labelled_node) == int((r.n_neu_nodes == 0).sum()) and int(s_.maps_with_1_node) == int((r.n_neu_nodes == 1).sum())
               and int(s_.maps_with_2_or_more_nodes) == int((r.n_neu_nodes >= 2).sum()) and int(s_.nodes_on_pos_neg_boundary) == int(g.on_pos_neg_boundary.sum())
               and float(s_.max_share_of_3star_reviews_in_neutral_labelled_nodes) == round(float(r.neu_review_recall.max()), 4)
               and float(s_.max_share_of_3star_reviews_in_strict_nodes) == round(max(ss) if ss else 0.0, 4))
    chk(X, "E12-2 neutral nodes: summary table == node table and E12_2_metrics, all columns (4 rows; maps with 0 / 1 / 2+ nodes 75 / 13 / 5; strict nodes hold at most 0.90 % of a map's 3-star reviews)", True,
        bool(ok and (int(sm.loc["all"].maps_without_neutral_labelled_node), int(sm.loc["all"].maps_with_1_node), int(sm.loc["all"].maps_with_2_or_more_nodes)) == (75, 13, 5)
             and float(sm.loc["all"].max_share_of_3star_reviews_in_strict_nodes) == 0.009), kind="bool")
    if have12("E12_7_final_K_by_run_family.csv"):
        fk = pd.read_csv(os.path.join(E12, "E12_7_final_K_by_run_family.csv"))
        nt = fk[fk.run_family.astype(str).str.startswith("E12-2")].note.astype(str)
        chk(X, "E12-7 C2 table: the note of the six E12-2 rows names the tie rule and does not call the nodes a majority", True,
            bool(len(nt) == 6 and nt.str.contains("tie for the largest count").all() and not fk.note.astype(str).str.lower().str.contains("majority").any()), kind="bool")


FIGR2 = os.path.normpath(os.path.join(OUT, "..", "figures", "E12", "manuscript_R2"))
FIGR2_FILES = {"Fig2_architecture": None, "Fig3_model_comparison": "Fig3_data.csv", "Fig4_som_maps": "Fig4_data.csv",
               "Fig5_nyc_ctfidf_keywords": "Fig5_data.csv", "Fig6_attention_stability": "Fig6_data.csv",
               "Fig7_cross_city_matching": "Fig7_data.csv"}
# typed text of Fig. 7 (row labels = theme names of manuscript Table 11, by New York cluster) and of Fig. 5 (panel titles);
# no result table holds these names, so the gate pins them here
FIG7_THEMES = {2: "Food & breakfast satisfaction (+)", 1: "Location–staff satisfaction (+)", 3: "Staff warmth & comfort (+)",
               4: "Affective boutique praise (+)", 5: "Rooftop & views (+)", 10: "Front-desk service interactions (−)",
               8: "Billing disputes (−)", 7: "Infrastructure & noise (−)", 9: "Pests & hygiene incidents (−)",
               6: "Value-for-money complaints (−)"}
FIG5_THEMES = {1: "Location–staff satisfaction", 2: "Food & breakfast", 3: "Staff warmth & comfort", 4: "Affective boutique praise",
               5: "Rooftop & views", 6: "Value-for-money complaints", 7: "Infrastructure & noise", 8: "Billing disputes",
               9: "Pests & hygiene", 10: "Front-desk service"}


def _png_chunks(path):
    """IHDR fields (width, height, bit depth, colour type), pHYs fields and the list of chunk types of a PNG file.
    None if the file is not a complete PNG: signature, chunk lengths, CRC of every chunk, no bytes after IEND, no
    interlace, and pixel data that decompress to exactly the size the header states (8-bit RGB is tested by the caller)."""
    import struct, zlib
    b = open(path, "rb").read()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, ihdr, phys, types, idat, tail = 8, None, None, [], [], None
    while pos < len(b):
        if pos + 12 > len(b):
            return None
        n, typ = struct.unpack(">I4s", b[pos:pos + 8])
        data, crc = b[pos + 8:pos + 8 + n], b[pos + 8 + n:pos + 12 + n]
        if len(data) != n or len(crc) != 4 or struct.unpack(">I", crc)[0] != (zlib.crc32(typ + data) & 0xFFFFFFFF):
            return None
        types.append(typ.decode("latin-1"))
        if typ == b"IHDR" and n == 13:
            ihdr, tail = struct.unpack(">IIBB", data[:10]), tuple(data[10:13])      # tail: compression, filter, interlace
        elif typ == b"pHYs" and n == 9:
            phys = struct.unpack(">IIB", data)
        elif typ == b"IDAT":
            idat.append(data)
        pos += 12 + n
    if not types or types[0] != "IHDR" or types[-1] != "IEND" or ihdr is None or tail != (0, 0, 0) or not idat:
        return None
    if types.count("IHDR") != 1 or types.count("IEND") != 1 or types.count("pHYs") > 1 or not b.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82"):
        return None                                          # one header, one end chunk without data, at most one resolution chunk
    if "pHYs" in types and types.index("pHYs") > types.index("IDAT"):
        return None                                          # the resolution chunk precedes the pixel data
    if ihdr[2:] == (8, 2):                                   # 8-bit RGB: height x (1 filter byte + 3 x width) bytes
        do = zlib.decompressobj()
        try:
            px = do.decompress(b"".join(idat))
        except zlib.error:
            return None
        if not do.eof or do.unused_data or len(px) != ihdr[1] * (1 + 3 * ihdr[0]):
            return None
    return ihdr, phys, types


def _figchk(name, fn):
    """One figure check: fn() returns True / False; an exception inside it (malformed file) is a FAIL, not a crash."""
    try:
        ok = bool(fn())
    except Exception as e:
        ok = False
        name = f"[error {type(e).__name__}] " + name
    chk("FIG", name, True, ok, kind="bool")


def verify_manuscript_figures_r2():
    """Manuscript Fig. 2-7 of the second revision (66): the image files, and the figure data files against the result tables.
    Skipped as a whole only if the figure folder does not exist; a missing file of the folder is a FAIL.
    The checks tie the DATA files to the result tables and test the format of the image files; that an image file is the
    drawing of these data is not tested here (the release builder draws the figures again and compares the files)."""
    import re as _re
    if not os.path.isdir(FIGR2):
        return
    fp = lambda f: os.path.join(FIGR2, f)
    need = [s + e for s in FIGR2_FILES for e in (".png", ".pdf")] + [d for d in FIGR2_FILES.values() if d]
    missing = [f for f in need if not os.path.exists(fp(f))]
    # the folder holds the 17 declared files and nothing else (the working tree also holds the .tiff / .svg of the six figures)
    extra = [f for f in os.listdir(FIGR2)
             if f not in need and not (os.path.splitext(f)[1] in (".tiff", ".svg") and os.path.splitext(f)[0] in FIGR2_FILES)
             and not f.startswith(".") and f.lower() not in ("thumbs.db", "desktop.ini")        # files a file manager leaves are ignored
             and f != "LICENSE_NOTE.md"]                                                         # licence note of the image files (release)
    what = (f"[missing {missing}, not expected {extra}] " if missing or extra else "")
    chk("FIG", what + "Fig. 2-7 folder: the 6 PNG, 6 PDF and 5 data files are present; no other file except the .tiff / .svg of these six figures and the licence note (one Fig. 7)",
        True, bool(not missing and not extra), kind="bool")
    if missing:
        return

    def files_ok():
        ok = True
        for s in FIGR2_FILES:
            c = _png_chunks(fp(s + ".png"))
            ok &= bool(c and c[0][2:] == (8, 2) and c[1] == (11811, 11811, 1) and set(c[2]) <= {"IHDR", "pHYs", "IDAT", "IEND"})
            b = open(fp(s + ".pdf"), "rb").read()
            info = _re.findall(rb"<< /Creator \(Matplotlib v[\d.]+, https://matplotlib\.org\)\s+/Producer \(Matplotlib pdf backend v[\d.]+\) >>", b)
            ok &= bool(b[:5] == b"%PDF-" and b.rstrip().endswith(b"%%EOF") and len(_re.findall(rb"/Type\s*/Page(?![A-Za-z])", b)) == 1
                       and not _re.search(rb"/(CreationDate|ModDate|Author|Title|Subject|Keywords|Metadata)(?![A-Za-z])", b)
                       and len(info) == 1 and b.count(b"/Creator") == 1 and b.count(b"/Producer") == 1)
        return ok
    _figchk("Fig. 2-7 image files: PNG complete (chunks, CRCs, pixel data of the stated size), 300 dpi, 8-bit RGB, no alpha, no text chunk; "
            "PDF ends with %%EOF, one page, document information = the two Matplotlib fields, no date / author / metadata entry", files_ok)

    # ---- Fig. 3: means and SDs over the three cities, recomputed from the three result tables ----
    def fig3_ok():
        f3 = pd.read_csv(fp("Fig3_data.csv")).set_index("model")
        raw, e2, m10 = (pd.read_csv(os.path.join(OUT, f)) for f in ("E0_main_metrics.csv", "E2_best_settings.csv", "E11_M10_primary_seed.csv"))
        ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)))
        nn = (float("nan"), float("nan"))
        som, exp = {"M2", "M3", "M4", "M5", "M6", "M10"}, {}
        for lab, key in (("M1", "M1_tfidf_kmeans"), ("M2", "M2_tfidf_som"), ("M3", "M3_tfidf_dasom"), ("M4", "M4_sbert_noDenoise"), ("M5", "M5_sbert_noAttn"),
                         ("M6", "M6_sbert_full"), ("M6-PM", "M6PM_polarity_merged"), ("M7", "M7_sbert_kmeans")):
            g = raw[raw.model == key]
            exp[lab] = (ms(g.Purity) + (ms(g.SI) if g.SI.notna().all() else nn) + ((ms(g.active_nodes) + ms(g.max_node_pct)) if lab in som else nn + nn)
                        if sorted(g.city) == sorted(CITIES) else None)
        for lab, meth in (("M8", "hdbscan"), ("M9", "bertopic")):
            g = e2[e2.method == meth]
            exp[lab] = ms(g.purity) + ms(g.SI) + nn + nn if sorted(g.city) == sorted(CITIES) else None
        pm, st = m10[m10.stage == "PM"], m10[m10.stage == "stage1"]
        exp["M10"] = ms(pm.purity) + ms(pm.SI) + ms(st.active_nodes) + ms(st.max_node_pct) if sorted(pm.city) == sorted(st.city) == sorted(CITIES) else None
        cols = ["purity_mean", "purity_sd", "si_mean", "si_sd", "active_mean", "active_sd", "maxnode_mean", "maxnode_sd"]
        order = ["M1", "M2", "M3", "M4", "M5", "M6", "M6-PM", "M7", "M8", "M9", "M10"]
        return (list(f3.index) == order and all(exp[m] is not None and np.allclose(f3.loc[m, cols].to_numpy(float), np.array(exp[m], float), rtol=0, atol=1e-12, equal_nan=True) for m in order)
                and np.isnan(f3.loc["M5", "si_mean"]) and f3.loc[[m for m in order if m not in som], "active_mean"].isna().all())
    if have("E0_main_metrics.csv", "E2_best_settings.csv", "E11_M10_primary_seed.csv"):
        _figchk("Fig. 3 data: 11 models, mean and SD over the 3 cities == E0_main_metrics (M1-M7, M6-PM), E2_best_settings (M8, M9), E11_M10_primary_seed (M10); M5 SI empty", fig3_ok)

    # ---- Fig. 4: node counts, share of positive reviews and merged cluster of the 300 nodes == heat-map data of script 21 ----
    p21 = os.path.normpath(os.path.join(OUT, "..", "figures", "fig_E0b_som_heatmaps_data.csv"))

    def fig4_ok():
        f4 = pd.read_csv(fp("Fig4_data.csv"), dtype={"printed": str}, keep_default_na=False, na_values=[""]).fillna({"printed": ""})
        ref = pd.read_csv(p21).set_index(["city", "node_id"]).sort_index()
        if f4.duplicated(["city", "node_id", "quantity"]).any():
            return False
        w = f4.pivot(index=["city", "node_id"], columns="quantity", values="value").sort_index()
        wx = f4.pivot(index=["city", "node_id"], columns="quantity", values="value_exact").sort_index()
        wp = f4.pivot(index=["city", "node_id"], columns="quantity", values="printed").sort_index()
        n = w.n_reviews.to_numpy(float)
        npos = wx.share_positive.to_numpy(float) * n                      # positive reviews of the node: must be whole numbers
        act = n > 0
        cnt_txt = np.where(act, pd.Series(n).astype(int).astype(str), "")
        mrg = w.merged_cluster.to_numpy(float)
        mrg_txt = np.array([str(int(v)) if v == v else "" for v in mrg])
        return (len(f4) == 900 and len(w) == len(ref) == 300 and w.index.equals(ref.index)
                and (n == ref.n_reviews.to_numpy(float)).all()
                and np.allclose(w.share_positive.to_numpy(float), ref.pos_ratio.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
                and np.allclose(mrg, ref.merged_cluster.to_numpy(float), rtol=0, atol=0, equal_nan=True)
                and np.allclose(wx.share_positive.to_numpy(float), w.share_positive.to_numpy(float), rtol=0, atol=5e-5 + 1e-12, equal_nan=True)   # value = exact share at 4 decimals
                and np.allclose(npos[act], np.round(npos[act]), rtol=0, atol=1e-9) and np.isnan(wx.share_positive.to_numpy(float)[~act]).all()
                and np.array_equal(wx.n_reviews.to_numpy(float), n) and np.allclose(wx.merged_cluster.to_numpy(float), mrg, rtol=0, atol=0, equal_nan=True)
                and (wp.n_reviews.to_numpy() == cnt_txt).all() and (wp.merged_cluster.to_numpy() == mrg_txt).all() and (wp.share_positive == "").all()
                and (np.isnan(mrg) == ~act).all()
                and (f4.node_id == f4.i * 10 + f4.j).all()
                and {c: int(g.n_reviews.sum()) for c, g in w.groupby(level=0)} == {"nyc": 18171, "chicago": 17853, "la": 17867}
                and {c: int((g.n_reviews > 0).sum()) for c, g in w.groupby(level=0)} == {"nyc": 99, "chicago": 100, "la": 100})
    if os.path.exists(p21):
        _figchk("Fig. 4 data: 300 nodes x 3 quantities == fig_E0b_som_heatmaps_data (reviews, share of positive reviews, merged cluster); printed numbers; totals and active nodes per city", fig4_ok)

    # ---- Fig. 5: the eight highest-scoring terms of the ten New York clusters == E7_nyc_ctfidf_scores ----
    def fig5_ok():
        kw = dict(encoding="utf-8", keep_default_na=False)
        f5 = pd.read_csv(fp("Fig5_data.csv"), **kw)
        src = pd.read_csv(os.path.join(OUT, "E7_nyc_ctfidf_scores.csv"), **kw)
        s8 = src[src["rank"].astype(int) <= 8].reset_index(drop=True)
        top_ok = all(float(g.score.astype(float).iloc[:8].min()) >= float(g.score.astype(float).iloc[8:].max()) and (g["rank"].astype(int).to_numpy() == np.arange(1, len(g) + 1)).all()
                     for _, g in src.groupby("cluster", sort=False))
        return (len(f5) == len(s8) == 80 and all((f5[c].astype(str) == s8[c].astype(str)).all() for c in ("cluster", "polarity", "size", "rank", "keyword"))
                and (f5.score.astype(float).to_numpy() == s8.score.astype(float).to_numpy()).all() and (f5.panel == "C" + f5.cluster.astype(str)).all()
                and (f5.theme == f5.cluster.astype(int).map(FIG5_THEMES)).all() and top_ok
                and all(FIG7_THEMES[c].startswith(FIG5_THEMES[c]) for c in FIG5_THEMES))
    if have("E7_nyc_ctfidf_scores.csv"):
        _figchk("Fig. 5 data: 80 rows == ranks 1-8 of E7_nyc_ctfidf_scores (keyword, score, size, polarity); the 10 panel names as typed (short forms of the Table 11 names)", fig5_ok)

    # ---- Fig. 6: plotted means and SDs == E6_attention_stability; uniform bound ln(384) ----
    def fig6_ok():
        f6 = pd.read_csv(fp("Fig6_data.csv"))
        e6 = pd.read_csv(os.path.join(OUT, "E6_attention_stability.csv"))
        wc = e6[(e6.analysis == "within_city") & (e6.threshold == "1.0x")].set_index("city")
        cc, en = e6[e6.analysis == "cluster_consistency"].set_index("city"), e6[e6.analysis == "entropy"].set_index("city")
        src6 = {("jaccard", "mean"): wc.jaccard_mean, ("jaccard", "sd"): wc.jaccard_std, ("pearson", "mean"): cc.pearson_mean, ("pearson", "sd"): cc.pearson_std,
                ("entropy", "mean"): en.entropy_mean, ("entropy", "sd"): en.entropy_std}
        body, bnd = f6[f6.quantity != "entropy_uniform_bound"], f6[f6.quantity == "entropy_uniform_bound"]
        return (len(f6) == 19 and len(body) == 18 and not body.duplicated(["quantity", "city", "stat"]).any() and sorted(body.city.unique()) == sorted(CITIES)
                and all(float(r.value) == float(src6[(r.quantity, r.stat)][r.city]) for r in body.itertuples())
                and (f6.value_recomputed_from_runs.round(4) - f6.value).abs().max() < 1e-9
                and set(f6.n_runs) == set(wc.n_runs.astype(int)) == set(cc.n_runs.astype(int)) == set(en.n_runs.astype(int)) == {20}
                and len(bnd) == 1 and float(bnd.value.iloc[0]) == float(en.entropy_uniform_bound.iloc[0]) == round(float(np.log(384)), 4) and en.entropy_uniform_bound.nunique() == 1
                and abs(float(bnd.value_recomputed_from_runs.iloc[0]) - float(np.log(384))) < 1e-12)
    if have("E6_attention_stability.csv"):
        _figchk("Fig. 6 data: 18 means and SDs == E6_attention_stability (Jaccard at the 1.0x threshold, Pearson r, entropy; 20 resamples per city); bound = ln(384) = 5.9506", fig6_ok)

    # ---- Fig. 7: matched clusters, overlaps and universal flags == E7_theme_matching; the criterion; 13/17 prints 0.76 ----
    jc = ["J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard"]

    def fig7_ok():
        f7 = pd.read_csv(fp("Fig7_data.csv"))
        e7 = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
        J = f7[jc[:3]].to_numpy(float)
        frac = np.array([i / (30 - i) for i in range(16)])               # two top-15 sets sharing i terms: i / (30 - i)
        return (len(f7) == len(e7) == 10 and all((f7[c].to_numpy() == e7[c].to_numpy()).all() for c in ("polarity", "nyc_cl", "chicago_cl", "la_cl", "universal"))
                and np.allclose(f7[jc].round(3).to_numpy(float), e7[jc].to_numpy(float), rtol=0, atol=1e-9)
                and bool((np.abs(J[:, :, None] - frac[None, None, :]).min(axis=2) < 1e-12).all())
                and np.allclose(f7.mean_jaccard, f7[jc[:3]].mean(axis=1), rtol=0, atol=1e-12)
                and (f7.universal == ((f7.J_nyc_chi >= 0.15) & (f7.J_nyc_la >= 0.15))).all() and int(f7.universal.sum()) == 7
                and dict(zip(f7.nyc_cl.astype(int), f7.theme)) == FIG7_THEMES
                and all(t.endswith("(+)") == (p == "positive") and t.endswith("(−)") == (p == "negative") for t, p in zip(f7.theme, f7.polarity)))

    def fig7_row1_ok():
        f7 = pd.read_csv(fp("Fig7_data.csv"))
        e7 = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
        r0 = f7.iloc[0]
        return (abs(float(r0.J_chi_la) - 13 / 17) < 1e-12 and f"{float(r0.J_chi_la):.2f}" == "0.76" and float(e7.J_chi_la.iloc[0]) == 0.765
                and f"{float(e7.J_chi_la.iloc[0]):.2f}" == "0.77" and int(r0.nyc_cl) == 2)
    if have("E7_theme_matching.csv"):
        _figchk("Fig. 7 data: clusters, overlaps (3 decimals; each a ratio i/(30-i)) and universal flags == E7_theme_matching; universal iff NY-Chi and NY-LA >= 0.15; 7 of 10; row labels as typed", fig7_ok)
        _figchk("Fig7_data.csv, first row, Chicago-LA: 13/17 = 0.7647 formats to 0.76 (the stored 0.765 formatted to 2 decimals gives 0.77)", fig7_row1_ok)


def _sha256_file(path, buf=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def verify_validator_fingerprints():
    """SHA-256 fingerprints of the two sentiment-validator snapshots (manuscript Section 4.2): the public fingerprint file
    against the snapshot files themselves.  Skipped where the snapshots (models/, about 2.8 GB) are absent."""
    import re as _re
    root = os.path.normpath(os.path.join(OUT, ".."))
    doc = next((p for p in (os.path.join(root, "configs", "validator_snapshots.md"), os.path.join(root, "release_validator_snapshots_v110.md"))
                if os.path.exists(p)), None)
    snaps = [os.path.join(root, "models", m, "model.safetensors") for m in ("siebert", "roberta3class")]
    if doc is None or not all(os.path.exists(p) for p in snaps):
        return
    txt = open(doc, encoding="utf-8").read()
    row = [ln for ln in txt.splitlines() if "SHA-256 of `model.safetensors`" in ln and ln.lstrip().startswith("|")]
    stated = _re.findall(r"`([0-9a-f]{64})`", row[0]) if len(row) == 1 else []
    commits = _re.findall(r"`([0-9a-f]{40})`", txt)
    chk("E1", "validator snapshots: the two SHA-256 values of the fingerprint file == SHA-256 of models/{siebert,roberta3class}/model.safetensors; two upstream commits stated",
        True, bool(len(stated) == 2 and stated == [_sha256_file(p) for p in snaps] and len(commits) == 2 and len(set(commits)) == 2), kind="bool")


def verify_E12_3_regression_agreement():
    """The three partition-agreement columns of E12_3_regression.csv recomputed from the label files of the two runs
    (67_e12_3_regression_ari.py).  Skipped where the run files are absent."""
    from sklearn.metrics import adjusted_rand_score
    p = os.path.join(E12, "E12_3_regression.csv")
    root = os.path.normpath(os.path.join(OUT, ".."))
    if not (os.path.exists(p) and os.path.isdir(os.path.join(root, "runs", "E12", "E12_3")) and os.path.isdir(os.path.join(root, "runs", "E0"))):
        return
    reg = pd.read_csv(p)
    ok = len(reg) == 6 and sorted(reg.model) == ["AF"] * 3 + ["M6PM"] * 3 and set(reg.grid) == {10} and set(reg.seed) == {42}
    try:
        for r in reg.itertuples():
            new = os.path.join(root, "runs", "E12", "E12_3", r.model, r.city, "G10", "seed42")
            if r.model == "M6PM":
                nn = np.load(os.path.join(new, "dasom_sbert_cluster_labels.npy"))
                old = os.path.join(root, "runs", "E0", r.city)
                on = np.load(os.path.join(old, "dasom_sbert_cluster_labels.npy"))
                om = pd.read_csv(os.path.join(old, "dasom_sbert_polarity_merged_result.csv"), usecols=["cluster"])["cluster"].to_numpy()
            else:
                nn = np.load(os.path.join(new, "dasom_sbert_uniAlpha_cluster_labels.npy"))
                old = os.path.join(root, "runs", "E12", "U3", r.city, "seed42", "AF")
                on = np.load(os.path.join(old, "dasom_sbert_uniAlpha_cluster_labels.npy"))
                om = np.load(os.path.join(old, "dasom_sbert_uniAlpha_merged_labels.npy"))
            nm = np.load(os.path.join(new, "merged_K5.npy"))
            ok &= (len(nn) == len(on) == len(nm) == len(om)
                   and abs(round(float(adjusted_rand_score(on, nn)), 4) - float(r.ari_node_vs_archived)) < 5e-5
                   and abs(round(float(adjusted_rand_score(om, nm)), 4) - float(r.ari_merged_vs_archived)) < 5e-5
                   and abs(round(float(np.mean(on != nn)), 4) - float(r.label_flip_share_node)) < 5e-5)
    except Exception:
        ok = False
    af, full = reg[reg.model == "AF"], reg[reg.model == "M6PM"]
    chk("E12", "E12-3 regression table: node ARI, merged ARI and node-label change share recomputed from the label files == stored (18 values); "
               "merged ARI 0.59-0.92 (same code) and 0.30-0.47 (primary run), |purity difference| <= 0.002 and <= 0.007", True,
        bool(ok and (round(af.ari_merged_vs_archived.min(), 2), round(af.ari_merged_vs_archived.max(), 2)) == (0.59, 0.92)
             and (round(full.ari_merged_vs_archived.min(), 2), round(full.ari_merged_vs_archived.max(), 2)) == (0.30, 0.47)
             and af.delta.abs().max() <= 0.002 + 1e-9 and full.delta.abs().max() <= 0.007 + 1e-9), kind="bool")


def verify_E12_7_stage2_posthoc():
    """POST HOC tables of 64 (computed after the round-3 key read; not part of the frozen analysis): consistency with the registered tables."""
    X = "E12"
    names = ("E12_7_stage2_agreement.csv", "E12_7_stage2_duplicate_reviews.csv", "E12_7_stage2_item_notes.csv",
             "E12_7_stage2_rater_sensitivity.csv", "E12_7_stage2_session_facts.csv")
    if not have12(*names) or not have12("E12_7_panel_stats.csv", "E12_7_workbook_receipts.csv"):
        return
    ag, du, no, se, fa = (pd.read_csv(os.path.join(E12, n)) for n in names)
    st = pd.read_csv(os.path.join(E12, "E12_7_panel_stats.csv"))
    chk(X, "E12-7 stage 2 (post hoc): five tables present (504 / 8 / 72 / 75 / 4 rows), every row labelled POST_HOC", True,
        bool([len(x) for x in (ag, du, no, se, fa)] == [504, 8, 72, 75, 4] and all(x.label.astype(str).str.startswith("POST_HOC").all() for x in (ag, du, no, se, fa))), kind="bool")
    v = lambda rnd, scope, met, sc: float(ag[(ag["round"] == rnd) & (ag.scope == scope) & (ag.metric == met) & (ag.scale == sc)].value.iloc[0])
    SC = ["coherence", "actionability", "distinctiveness"]
    ok = all(abs(v("round3", sc_, m_, s_) - float(st[(st.section == "agreement") & (st.metric == m_) & (st.scale == s_) & (st.scope == sc_)].value.iloc[0])) < 6e-5
             for sc_ in ("all_72", "boundary_60") for m_ in ("ICC21", "ICC2k") for s_ in SC)
    chk(X, "E12-7 stage 2 (post hoc): ICC of round 3 in the agreement table == registered table (2 scopes x 2 types x 3 scales)", True, bool(ok), kind="bool")
    chk(X, "E12-7 stage 2 (post hoc): same 12 items, same raters — ICC(2,k) round 2 .771 / .726 / .542, round 3 .922 / .827 / .842", True,
        bool(np.allclose([v("round2", "anchors_12", "ICC2k", s_) for s_ in SC], [0.7708, 0.7263, 0.5417], atol=6e-4)
             and np.allclose([v("round3", "anchors_12", "ICC2k", s_) for s_ in SC], [0.9216, 0.8271, 0.8420], atol=6e-4)), kind="bool")
    chk(X, "E12-7 stage 2 (post hoc): duplicate review texts — 8 pairs, each the same review row; 7 anchor + boundary, 1 boundary + boundary of the two models", True,
        bool(len(du) == 8 and du.same_review_row.astype(str).eq("True").all() and int(du.kind.str.contains("anchor").sum()) == 7
             and int(du.kind.str.contains("both models").sum()) == 1), kind="bool")
    full = se[se.subset == "all four raters"]
    ok = True
    for s_ in SC:
        ok &= abs(float(full[(full.metric == "s_anchor_item_mean_r3_minus_r2") & (full.scale == s_)].value.iloc[0])
                  - float(st[(st.section == "session_shift") & (st.scale == s_)].value.iloc[0])) < 6e-5
        for m_ in ("M6PM", "AF"):
            ok &= abs(float(full[(full.metric == "boundary_r3_minus_random_r2") & (full.scale == s_) & (full.model == m_)].value.iloc[0])
                      - float(st[(st.section == "unblinded") & (st.metric == f"{m_}:boundary_r3_minus_random_r2") & (st.scale == s_)].value.iloc[0])) < 6e-5
    chk(X, "E12-7 stage 2 (post hoc): leave-one-rater-out table — the full-panel rows == registered main contrast and session shift; 5 subsets", True,
        bool(ok and se.subset.nunique() == 5), kind="bool")
    rec = pd.read_csv(os.path.join(E12, "E12_7_workbook_receipts.csv"), dtype=str)
    rec = rec[rec.status == "active"].set_index("rater").sha256
    chk(X, "E12-7 stage 2 (post hoc): session facts — workbook hashes == active receipts; last save minus logged session end 10 / 282 / 14 / 6 min", True,
        bool(all(fa.set_index("rater").workbook_sha256[r_] == rec[r_] for r_ in ("r1", "r2", "r3", "r4"))
             and fa.set_index("rater").minutes_last_saved_after_session_end.reindex(["r1", "r2", "r3", "r4"]).tolist() == [10, 282, 14, 6]), kind="bool")


def verify_E12_7_C6():
    """Code check C6 (63): two keyword-set sizes (top-10 / top-15) and two matching rules behind the universal-theme counts.
    Reads the four C6 tables; the E0 seed-42 site is recomputed here from the saved keyword tables with separate code."""
    X = "E12"
    names = ("E12_7_C6_universal_by_run.csv", "E12_7_C6_universal_summary.csv", "E12_7_C6_regression.csv", "E12_7_C6_tie_resolutions.csv")
    if not have12(*names):
        return
    by, sm, rg, tie = (pd.read_csv(os.path.join(E12, n)) for n in names)
    key = ["site", "model", "sample", "seed", "grid", "K"]
    chk(X, "E12-7 C6: tables present — 11808 by-run rows = 738 runs x 16 definitions (2 top-N x 2 rules x 4 tau), summary 976, regression 19, ties 9", True,
        bool(len(by) == 11808 and len(sm) == 976 and len(rg) == 19 and len(tie) == 9 and (by.groupby(key).size() == 16).all()
             and by.groupby(key).ngroups == 738 and not by.duplicated(key + ["top_n", "rule", "tau"]).any()), kind="bool")
    chk(X, "E12-7 C6: every stored count is reproduced under its own definition (19 regression rows, 797 / 797 comparisons; M10 by CPU re-fit on all five grids)", True,
        bool(rg.all_equal.astype(str).eq("True").all() and len(rg) == 19 and int(rg.n_runs_compared.sum()) == 797 and int(rg.n_equal.sum()) == 797), kind="bool")
    st = by[by.stored_value.notna()]
    chk(X, "E12-7 C6: stored definitions — E7 (E0 seed 42) = top-15 + one-to-one rule; every other stored count = top-10 + reuse rule", True,
        bool(len(st) == 741 and (st.stored_value.astype(int) == st.n_universal).all()
             and set(zip(st.site == "E0_seed42", st.top_n, st.rule)) == {(True, 15, "A_one_to_one"), (False, 10, "B_reuse")}), kind="bool")
    # E0 seed 42 recomputed here (saved keyword tables of the primary run)
    base = os.path.dirname(OUT)
    kw = {c: pd.read_csv(os.path.join(base, "runs", "E0", c, "dasom_sbert_polarity_merged_keywords.csv")) for c in CITIES}
    jac = lambda a, b_: len(a & b_) / len(a | b_) if (a | b_) else 0.0
    sets = lambda c, n: {int(k): set(g[g["rank"] <= n].keyword.astype(str)) for k, g in kw[c].groupby("cluster")}
    meta = {c: {int(k): (str(g.polarity_majority.iloc[0]), int(g.cluster_size.iloc[0])) for k, g in kw[c].groupby("cluster")} for c in CITIES}

    def rule_a(n, tau):                                   # 12 lines 73-102: one-to-one, NYC by descending size, first maximum on ties
        S = {c: sets(c, n) for c in CITIES}; cnt = 0
        for pol in ("positive", "negative"):
            ids = {c: [k for k in sorted(S[c]) if meta[c][k][0] == pol] for c in CITIES}
            used = {"chicago": set(), "la": set()}
            for k in sorted(ids["nyc"], key=lambda k_: -meta["nyc"][k_][1]):
                js = []
                for c in ("chicago", "la"):
                    pool = [o for o in ids[c] if o not in used[c]]
                    if not pool:
                        js.append(0.0); continue
                    best = max(pool, key=lambda o: jac(S["nyc"][k], S[c][o]))
                    used[c].add(best); js.append(jac(S["nyc"][k], S[c][best]))
                cnt += int(js[0] >= tau and js[1] >= tau)
        return cnt

    def rule_b(n, tau):                                   # 57 lines 31-45: best partner per city, reuse allowed, polarity group from the id
        S = {c: sets(c, n) for c in CITIES}
        return sum(int(all(max((jac(a, b_) for o, b_ in S[c].items() if (o <= 5) == (k <= 5)), default=0.0) >= tau for c in ("chicago", "la")))
                   for k, a in S["nyc"].items())
    taus = [0.10, 0.15, 0.20, 0.25]
    mine = {(n, r): [f(n, t) for t in taus] for n in (10, 15) for r, f in (("A_one_to_one", rule_a), ("B_reuse", rule_b))}
    e0 = by[by.site == "E0_seed42"]
    theirs = {(n, r): [int(e0[(e0.top_n == n) & (e0.rule == r) & ((e0.tau - t).abs() < 1e-9)].n_universal.iloc[0]) for t in taus] for (n, r) in mine}
    chk(X, "E12-7 C6: E0 seed 42 recomputed (tau .10/.15/.20/.25) — one-to-one N15 7/7/7/6, N10 7/7/5/5; reuse N10 10/8/6/6, N15 10/9/9/8", True,
        bool(mine == theirs and mine == {(15, "A_one_to_one"): [7, 7, 7, 6], (10, "A_one_to_one"): [7, 7, 5, 5],
                                         (10, "B_reuse"): [10, 8, 6, 6], (15, "B_reuse"): [10, 9, 9, 8]}), kind="bool")
    g = by.groupby(["site", "model", "grid", "K", "top_n", "rule", "tau"]).n_universal.agg(["count", "mean", "std", "min", "max"])
    g.columns = ["g_n", "g_mean", "g_sd", "g_min", "g_max"]
    m = sm.set_index(["site", "model", "grid", "K", "top_n", "rule", "tau"]).join(g, how="outer")
    chk(X, "E12-7 C6: summary table == aggregation of the by-run table (976 rows: n, mean, sd, min, max)", True,
        bool(len(m) == 976 and m.g_n.notna().all() and m.n_runs.notna().all() and (m.n_runs == m.g_n).all()
             and np.allclose(m["mean"].astype(float), m.g_mean.round(4), atol=1e-9)
             and np.allclose(m["sd"].astype(float).fillna(-1), m.g_sd.round(4).fillna(-1), atol=1e-9)
             and (m["min"] == m.g_min).all() and (m["max"] == m.g_max).all()), kind="bool")
    r15 = by[(by.site == "E3_resample") & ((by.tau - 0.15).abs() < 1e-9)]
    d = r15.groupby(["model", "top_n", "rule"]).n_universal.agg(["count", "mean", "std", "min", "max"])
    exp = {("M6PM", 15, "A_one_to_one"): (4.95, 0.887, 3, 6), ("M6PM", 10, "A_one_to_one"): (4.50, 1.357, 2, 7), ("M6PM", 10, "B_reuse"): (7.10, 0.912, 6, 9),
           ("M6PM", 15, "B_reuse"): (7.95, 0.759, 7, 10), ("AF", 15, "A_one_to_one"): (4.10, 0.912, 3, 6), ("AF", 10, "A_one_to_one"): (3.80, 0.894, 3, 5),
           ("AF", 10, "B_reuse"): (6.00, 1.257, 3, 8), ("AF", 15, "B_reuse"): (6.75, 1.164, 5, 9), ("M10", 15, "A_one_to_one"): (3.20, 0.834, 2, 5),
           ("M10", 10, "A_one_to_one"): (2.70, 0.657, 2, 4), ("M10", 10, "B_reuse"): (4.45, 1.146, 3, 6), ("M10", 15, "B_reuse"): (5.40, 1.429, 2, 8)}
    chk(X, "E12-7 C6: 20 resample sets at tau .15, 3 models x 4 definitions (mean, sd, min, max); M6PM one-to-one N15 4.95 +/- 0.89, reuse N10 7.10 +/- 0.91", True,
        bool(all(k in d.index and int(d.loc[k, "count"]) == 20 and abs(d.loc[k, "mean"] - e[0]) < 0.0051 and abs(d.loc[k, "std"] - e[1]) < 0.0006
                 and int(d.loc[k, "min"]) == e[2] and int(d.loc[k, "max"]) == e[3] for k, e in exp.items())), kind="bool")
    a15 = r15[(r15.model == "M6PM") & (r15.top_n == 15) & (r15.rule == "A_one_to_one")].n_universal
    b10 = r15[(r15.model == "M6PM") & (r15.top_n == 10) & (r15.rule == "B_reuse")].n_universal
    chk(X, "E12-7 C6: position of seed 42 among the 20 M6PM resample sets — one-to-one N15: 7 vs max 6 (0 sets reach 7); reuse N10: 8 vs 15 below / 3 equal / 2 above", True,
        bool(int((a15 >= 7).sum()) == 0 and int(a15.max()) == 6 and int((b10 < 8).sum()) == 15 and int((b10 == 8).sum()) == 3 and int((b10 > 8).sum()) == 2), kind="bool")
    mm = by[by.polarity_group_mismatch > 0]
    dd = mm[(mm.rule == "A_one_to_one") & (mm.n_universal != mm.n_universal_id_grouping)]
    chk(X, "E12-7 C6: one-to-one rule uses script 12's polarity grouping — 33 runs hold a cluster whose majority differs from its id group, the count differs in 10; none among the M6PM resample sets or E0", True,
        bool(mm.groupby(key).ngroups == 33 and dd.groupby(key).ngroups == 10 and int(by.n_universal_id_grouping.notna().sum()) == 264
             and by[by.rule == "B_reuse"].n_universal_id_grouping.isna().all()
             and not ((mm.site == "E0_seed42") | ((mm.site == "E3_resample") & (mm.model == "M6PM"))).any()), kind="bool")
    us = rg[rg.stored_column.astype(str).str.contains("universal_summary")]
    chk(X, "E12-7 C6: E11 summary row — mean / sd / min / max reproduced (4 / 4); its seed-42 percentile is flagged as a mix of the two definitions", True,
        bool(len(us) == 1 and int(us.n_equal.iloc[0]) == 4 and "DEFINITION MIX" in str(us.note.iloc[0]) and "sets reaching 7: 0 of 20" in str(us.note.iloc[0])
             and "15 / 3 / 2" in str(us.note.iloc[0])), kind="bool")
    tc = [f"n_universal_tau_{t:.2f}" for t in taus]
    rs = tie[tie.record == "resolution"]
    ser = lambda n, coded: sorted(tuple(int(v) for v in r_[tc]) for _, r_ in rs[(rs.top_n == n) & (rs.is_code_resolution.astype(str) == str(coded))].iterrows())
    chk(X, "E12-7 C6: one-to-one rule depends on tie order (E0 seed 42) — N15 as coded 7/7/7/6, other resolutions 6/5/5/5 and 7/6/6/5; N10 7/7/5/5, 6/6/4/4, 7/7/5/5", True,
        bool(ser(15, True) == [(7, 7, 7, 6)] and ser(15, False) == [(6, 5, 5, 5), (7, 6, 6, 5)] and ser(10, True) == [(7, 7, 5, 5)]
             and ser(10, False) == [(6, 6, 4, 4), (7, 7, 5, 5)] and int((tie.record == "tie").sum()) == 3), kind="bool")


# run-log state markers of round 3 are whole lines written by scripts 58-62; a quotation inside a narrative entry is not a marker
E127_LOG_HEAD = r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] "


def verify_E12_7_stage2(D, it):
    """Round-3 receipts / extraction / aggregation — checked only once the files exist.
    The ratings are re-derived here from the stored workbooks (validation rules of scripts/60), the main differences are
    recomputed independently of scripts/61, and the frozen table is compared with its logged hash.
    Key files: E12_7_key.csv is opened ONLY when the data dir is outputs/E12, the frozen table exists AND the final table
    already carries 'unblinded' rows (i.e. after 61 has logged its key read). In a test dir the key is <D>/FAKE_key.csv."""
    import re as _re, importlib.util
    X = "E12"; RATERS = ["r1", "r2", "r3", "r4"]; SC = ["coherence", "actionability", "distinctiveness"]
    real = os.path.normcase(os.path.realpath(D)) == os.path.normcase(os.path.realpath(E12))
    rc = os.path.join(D, "E12_7_workbook_receipts.csv")
    logp = os.path.join(E12 if real else D, "E12_run_log.md")
    logt = open(logp, encoding="utf-8").read() if os.path.exists(logp) else ""
    resp = lambda r: os.path.join(D, f"panel3_responses_{r}.csv")
    stp = os.path.join(D, "E12_7_panel_stats.csv"); blp = os.path.join(D, "E12_7_panel_stats_blind.csv"); mnp = os.path.join(D, "E12_7_extraction_manifest.csv")
    n_reg = len(_re.findall(E127_LOG_HEAD + r"workbook registered: r\d sha256=", logt, _re.M))
    n_frz = len(_re.findall(E127_LOG_HEAD + r"blind aggregates saved \(\d+ rows\); frozen snapshot", logt, _re.M))
    n_key = len(_re.findall(E127_LOG_HEAD + r"KEY READ \(", logt, _re.M))
    ex_resp = [os.path.exists(resp(r)) for r in RATERS]
    # The stage that HAS BEEN REACHED is read from the run log and from later-stage files, so that a file which was removed
    # (rather than not yet produced) is a FAIL and not a silently skipped check.
    stage = (3 if (n_frz or n_key or os.path.exists(blp) or os.path.exists(stp)) else
             2 if (os.path.exists(mnp) or any(ex_resp)) else 1 if (n_reg or os.path.exists(rc) or os.path.isdir(os.path.join(D, "panel3_returned"))) else 0)
    if stage == 0:
        return
    chk(X, f"E12-7 files complete for the stage reached according to the run log / later files (stage {stage} of 3)", True,
        bool(os.path.exists(rc) and (stage < 2 or (os.path.exists(mnp) and all(ex_resp))) and (stage < 3 or (os.path.exists(blp) and os.path.exists(stp)))), kind="bool")
    if not os.path.exists(rc):
        return
    m60 = _load_m60()
    p = m60.paths(D)
    rec = m60.load_receipts(p)
    act = rec[rec.status == "active"]
    wb = lambda r: os.path.join(D, "panel3_returned", f"E12_7_panel_workbook_{r}.xlsx")
    chk(X, f"E12-7 receipts: stored workbook SHA-256 == receipt ({len(act)} registered)", True,
        bool(act.rater.is_unique and all(os.path.exists(wb(r)) and _sha256(wb(r)) == h for r, h in zip(act.rater, act.sha256))), kind="bool")
    reg = _re.findall(E127_LOG_HEAD + r"workbook registered: (r\d) sha256=([0-9a-f]{64})", logt, _re.M)
    chk(X, "E12-7 receipts: one run-log line per receipt row (same raters, same hashes, same count)", True,
        bool(sorted(reg) == sorted(zip(rec.rater, rec.sha256))), kind="bool")
    chk(X, "E12-7 receipts: per rater, registration order in the log == receipt rows; the last one is the active one", True,
        bool(all([h for q, h in reg if q == r] == rec[rec.rater == r].sha256.tolist()
                 and rec[rec.rater == r].status.tolist() == ["superseded"] * (int((rec.rater == r).sum()) - 1) + ["active"] for r in sorted(set(rec.rater)))), kind="bool")
    sup = rec[rec.status == "superseded"]
    supf = lambda r, h: os.path.join(D, "panel3_returned", "_superseded", f"E12_7_panel_workbook_{r}__{h[:8]}.xlsx")
    chk(X, f"E12-7 receipts: every superseded copy is kept and unchanged ({len(sup)} superseded)", True,
        bool(all(os.path.exists(supf(r, h)) and _sha256(supf(r, h)) == h for r, h in zip(sup.rater, sup.sha256))), kind="bool")
    if not (len(act) == 4 and os.path.exists(p["manifest"]) and all(ex_resp)):
        return
    items_df = pd.read_csv(it.attrs["path"], encoding="utf-8-sig")
    man = pd.read_csv(p["manifest"], dtype=str, keep_default_na=False).set_index("rater")
    ok_man = ok_csv = True; frames = []
    for r in RATERS:
        raw = open(wb(r), "rb").read()
        rows, issues = m60.check_workbook(wb(r), r, items_df, raw=raw)
        si, _ = m60.session_issues(p, r)
        csv = pd.read_csv(resp(r), dtype=str, keep_default_na=False, encoding="utf-8")
        w = pd.DataFrame(rows, columns=m60.RESPONSE_COLS)
        ok_man &= bool(r in man.index and man.loc[r, "workbook_sha256"] == _sha256(wb(r)) and man.loc[r, "responses_sha256"] == _sha256(resp(r))
                       and man.loc[r, "session_log_sha256"] == _sha256(p["session"]))
        ok_csv &= bool(not issues and not si and list(csv.columns) == m60.RESPONSE_COLS and len(csv) == len(w) == 72
                       and all((csv[c] == w[c].astype(str)).all() for c in m60.RESPONSE_COLS))
        frames.append(csv)
    chk(X, "E12-7 extraction manifest: hashes == stored workbook, response file and session log (4 raters)", True, ok_man, kind="bool")
    chk(X, "E12-7 responses re-derived from the registered workbooks == panel3_responses_r1..r4; session log complete", True, ok_csv, kind="bool")
    rr = pd.concat(frames, ignore_index=True)
    for s in SC + ["order_index"]:
        rr[s] = pd.to_numeric(rr[s], errors="coerce")
    ordok = all(rr[rr.rater == r].sort_values("order_index").item_id.tolist() ==
                pd.read_csv(os.path.join(E12, f"E12_7_rater_order_{r}.csv"), dtype={"item_id": str}).item_id.tolist() for r in RATERS)
    chk(X, "E12-7 responses: 4 raters x 72 items = 288 rows in each rater's order; scales 1..5; labels present", True,
        bool(len(rr) == 288 and (rr.groupby("item_id").size() == 4).all() and rr[SC].isin([1, 2, 3, 4, 5]).all().all()
             and (rr.theme_label.str.len() > 0).all() and ordok), kind="bool")
    if not os.path.exists(p["blind"]):
        return
    sha = _sha256(p["blind"]); pb = pd.read_csv(p["blind"])
    frz = _re.findall(E127_LOG_HEAD + r"blind aggregates saved \((\d+) rows\); frozen snapshot E12_7_panel_stats_blind\.csv sha256=([0-9a-f]{64}); workbook hashes ([^;]+);", logt, _re.M)
    wbh = dict(x.split("=") for x in frz[-1][2].split(", ")) if frz else {}
    chk(X, f"E12-7 frozen table SHA-256 == hash logged at the freeze ({len(pb)} rows); logged workbook hashes == receipts", True,
        bool(frz and frz[-1][1] == sha and int(frz[-1][0]) == len(pb) and wbh == dict(zip(act.rater, act.sha256))), kind="bool")
    stp = os.path.join(D, "E12_7_panel_stats.csv")
    if not os.path.exists(stp):
        return
    def _eq(a, b):   # cell by cell over ALL columns: numbers within 1e-9, everything else (empty cells included) identical as text
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            return False
        for c in a.columns:
            x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
            xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
            num = xn.notna() & yn.notna()
            if not (((xn[num] - yn[num]).abs() < 1e-9).all() and (x[~num] == y[~num]).all()):
                return False
        return True
    psS, pbS = (pd.read_csv(f, dtype=str, keep_default_na=False) for f in (stp, p["blind"]))
    ps = pd.read_csv(stp); ps["v"] = pd.to_numeric(ps.value, errors="coerce")
    same = bool(len(psS) >= len(pbS) and _eq(psS.iloc[:len(pbS)], pbS))
    chk(X, "E12-7 frozen rows unchanged in the final table; only 'unblinded' / 'sensitivity_margin' rows appended", True,
        bool(same and set(ps.iloc[len(pb):].section) <= {"unblinded", "sensitivity_margin"}), kind="bool")
    # independent recomputation (codes P/Q of the item file; no key): main difference, session shift, corrected value
    r2 = pd.concat([pd.read_csv(os.path.join(E12, f"panel_responses_{r}.csv"), dtype={"item_id": str}) for r in RATERS], ignore_index=True)
    r2m = r2.groupby("item_id")[SC].mean(); r3m = rr.groupby("item_id")[SC].mean()
    itx = pd.read_csv(it.attrs["path"], encoding="utf-8-sig", dtype={"item_id": str, "r2_random_item_id": str})
    dd = (r3m.loc[itx.item_id].values - r2m.loc[itx.r2_random_item_id].values)
    dd = pd.DataFrame(dd, columns=SC).assign(code=itx.model_code.values, set_type=itx.set_type.values)
    g7 = lambda sec, met, s, scope=None: ps[(ps.section == sec) & (ps.metric == met) & (ps.scale == s) & ((ps.scope == scope) if scope else True)].v.iloc[0]
    shift = dd[dd.set_type == "anchor"][SC].mean()
    main = dd[dd.set_type == "boundary"].groupby("code")[SC].mean()
    chk(X, "E12-7 main: boundary(r3) - random(r2) per code x scale, recomputed here == 61 (6 values)", True,
        bool(all(abs(main.loc[c, s] - g7("main", "boundary_r3_minus_random_r2", s, c)) < 6e-5 for c in "PQ" for s in SC)), kind="bool")
    chk(X, "E12-7 session shift s (12 anchors) recomputed here == 61; corrected == main - s", True,
        bool(all(abs(shift[s] - g7("session_shift", "s_anchor_item_mean_r3_minus_r2", s)) < 6e-5 for s in SC)
             and all(abs((main.loc[c, s] - shift[s]) - g7("corrected_exploratory", "boundary_minus_random_minus_s", s, c)) < 6e-5 for c in "PQ" for s in SC)), kind="bool")
    kr = [(m_.start(), m_.group(1)) for m_ in _re.finditer(E127_LOG_HEAD + r"KEY READ \([^)]+\) after saving \d+ blind rows; blind snapshot sha256=([0-9a-f]{64})", logt, _re.M)]
    fpos = [m_.start() for m_ in _re.finditer(E127_LOG_HEAD + r"blind aggregates saved \(\d+ rows\); frozen snapshot E12_7_panel_stats_blind\.csv sha256=" + sha, logt, _re.M)]
    un = ps[ps.section == "unblinded"]
    if un.empty:
        chk(X, "E12-7 no key read logged while the final table has no 'unblinded' rows", True, bool(not kr), kind="bool")
        return
    chk(X, "E12-7 key read logged only after the freeze line; every key-read line carries the frozen hash", True,
        bool(kr and fpos and min(k for k, _ in kr) > fpos[0] and all(h == sha for _, h in kr)), kind="bool")
    kp = os.path.join(E12, "E12_7_key.csv") if real else os.path.join(D, "FAKE_key.csv")
    if not os.path.exists(kp):
        if real:
            chk(X, "E12-7 key file present although the final table has 'unblinded' rows", True, False, kind="bool")
        return
    k7 = pd.read_csv(kp); code_of = dict(zip(k7.model, k7.model_code))
    okm = un[un.metric == "code_to_model"].value.iloc[0] == ", ".join(f"{c}={m_}" for c, m_ in sorted((c, m_) for m_, c in code_of.items()))
    okr = all(abs(float(un[(un.metric == f"{m_}:boundary_r3_minus_random_r2") & (un.scale == s)].v.iloc[0]) - g7("main", "boundary_r3_minus_random_r2", s, code_of[m_])) < 1e-9
              for m_ in ("M6PM", "AF") for s in SC)
    sgn = 1 if code_of["AF"] == "P" else -1
    okd = all(abs(float(un[(un.metric == "diff_AF_minus_M6PM_boundary") & (un.scale == s)].v.iloc[0])
                  - sgn * g7("model_comparison_descriptive", "diff_P_minus_Q_boundary", s)) < 1e-9 for s in SC)
    chk(X, "E12-7 unblinded rows: code_to_model == key; per-model rows == frozen by-code rows; AF-M6PM sign", True, bool(okm and okr and okd), kind="bool")
    # every unblinded row rebuilt here from the frozen rows and the key, all numeric cells compared (value, CI, p, n)
    num = lambda r_, c_: pd.to_numeric(pd.Series([r_[c_]]), errors="coerce").iloc[0]
    close = lambda a_, b_: (a_ != a_ and b_ != b_) or (a_ == a_ and b_ == b_ and abs(a_ - b_) < 1e-9)
    PM = [("main", "boundary_r3_minus_random_r2"), ("main", "wilcoxon_W"), ("main", "wilcoxon_W_pratt"), ("main", "wilcoxon_exact_conditional_p"),
          ("main", "d_z"), ("main", "mean_boundary_r3"), ("main", "mean_random_r2"), ("corrected_exploratory", "boundary_minus_random_minus_s")]
    fz = ps.iloc[:len(pb)]
    row = lambda sec, met, s, scope=None: fz[(fz.section == sec) & (fz.metric == met) & (fz.scale == s) & ((fz.scope == scope) if scope else True)].iloc[0]
    exp_n, ok_all = 0, True
    for m_ in ("M6PM", "AF"):
        for sec, met in PM:
            for s in SC:
                u_ = un[(un.metric == f"{m_}:{met}") & (un.scale == s) & (un.scope == m_)]; f_ = row(sec, met, s, code_of[m_]); exp_n += 1
                ok_all &= bool(len(u_) == 1 and all(close(num(u_.iloc[0], c_), num(f_, c_)) for c_ in ("value", "ci_lo", "ci_hi", "p", "n")))
    for s in SC:
        f_ = row("model_comparison_descriptive", "diff_P_minus_Q_boundary", s); u_ = un[(un.metric == "diff_AF_minus_M6PM_boundary") & (un.scale == s)]
        lo, hi = sorted([sgn * f_.ci_lo, sgn * f_.ci_hi]); exp_n += 1
        ok_all &= bool(len(u_) == 1 and close(float(u_.v.iloc[0]), sgn * float(f_.v)) and close(float(u_.ci_lo.iloc[0]), lo) and close(float(u_.ci_hi.iloc[0]), hi)
                       and close(float(u_.p.iloc[0]), float(f_.p)))
        f_ = row("model_comparison_descriptive", "cliffs_delta_P_vs_Q", s); u_ = un[(un.metric == "cliffs_delta_AF_vs_M6PM_boundary") & (un.scale == s)]; exp_n += 1
        ok_all &= bool(len(u_) == 1 and close(float(u_.v.iloc[0]), sgn * float(f_.v)))
        f_ = row("model_comparison_descriptive", "mannwhitney_U", s); u_ = un[(un.metric == "mannwhitney_U_AF") & (un.scale == s)]; exp_n += 1
        ok_all &= bool(len(u_) == 1 and close(float(u_.v.iloc[0]), float(f_.v) if sgn == 1 else 900 - float(f_.v)) and close(float(u_.p.iloc[0]), float(f_.p)))
    chk(X, f"E12-7 unblinded section complete: {exp_n} rows rebuilt from the frozen rows and the key + 2 bookkeeping rows, all cells equal", True,
        bool(ok_all and len(un) == exp_n + 2 and set(un.metric) >= {"code_to_model", "unblinded_at"}), kind="bool")
    # ---- D2 sensitivity rows (author decision of 2026-11-14): ALL 42 rows recomputed here from the responses, the margin tables and the key ----
    # (value, CI, p, n). The bootstrap intervals are reproduced from the documented streams: children 4, 5, 6 of SeedSequence(seed).spawn(7)
    # = M6PM subset pairs | AF subset pairs | model comparison (index matrix of M6PM first, then AF); rows in item-id order.
    from scipy import stats as _st
    nan = float("nan")
    sm = ps[ps.section == "sensitivity_margin"].copy(); sm["scale"] = sm.scale.fillna("")
    tr = _re.findall(E127_LOG_HEAD + r"blind aggregates saved [^\n]*?seed=(\d+); n_boot=(\d+);", logt, _re.M)
    seed_, B_ = (int(tr[-1][0]), int(tr[-1][1])) if tr else (42, 10000)
    mg = (pd.read_csv(os.path.join(E12, "E12_7_margin_audit.csv"))[["model", "city", "cluster_id", "selected_abs_m_max"]]
          .merge(pd.read_csv(os.path.join(E12, "E12_7_selection_checks.csv"))[["model", "city", "cluster_id", "mean_abs_m_boundary"]], on=["model", "city", "cluster_id"]))
    model_of = {c_: m_ for m_, c_ in code_of.items()}
    bx = pd.concat([itx[["item_id", "model_code", "city", "cluster_id", "set_type"]].reset_index(drop=True), dd[SC].add_prefix("d_")], axis=1)
    bx = bx[bx.set_type == "boundary"].assign(model=lambda d_: d_.model_code.map(model_of))
    bx = bx.merge(mg, on=["model", "city", "cluster_id"], how="left").join(r3m, on="item_id").sort_values("item_id").reset_index(drop=True)
    sub = bx[bx.selected_abs_m_max <= 0.01]
    nsub = sub.groupby("model").size().to_dict()
    _pc = lambda v_: (float(np.percentile(v_, 2.5)), float(np.percentile(v_, 97.5)))
    EXP = {}                                              # (metric, scale, scope) -> (value, ci_lo, ci_hi, p, n, tolerance of the value)
    for m_ in ("M6PM", "AF"):                             # (i)
        v_ = bx[bx.model == m_].mean_abs_m_boundary
        for st_, val_ in (("mean", v_.mean()), ("sd", v_.std(ddof=1)), ("median", v_.median()), ("min", v_.min()), ("max", v_.max())):
            EXP[(f"mean_abs_m_cluster_{st_}", "", m_)] = (float(val_), nan, nan, nan, 30, 1e-6)
        EXP[("n_clusters_max_abs_m_le_0.01", "", m_)] = (float(nsub.get(m_, 0)), nan, nan, nan, 30, 1e-9)
    ok_shape = bool(len(bx) == 60 and nsub == {"AF": 20, "M6PM": 27})
    if ok_shape:
        kids = np.random.SeedSequence(seed_).spawn(7)[4:]
        gsub = {}
        for m_, kid in (("M6PM", kids[0]), ("AF", kids[1])):   # (ii) main analysis on the subset
            g_ = sub[sub.model == m_].reset_index(drop=True); gsub[m_] = g_; n_ = len(g_)
            I_ = np.random.default_rng(kid).integers(0, n_, size=(B_, n_))
            for s in SC:
                d_ = g_[f"d_{s}"].values.astype(float)
                pw = float(_st.wilcoxon(d_, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d_ != 0) else nan
                lo_, hi_ = _pc(d_[I_].mean(axis=1)); sd_ = d_.std(ddof=1)
                EXP[("boundary_r3_minus_random_r2_subset", s, m_)] = (float(d_.mean()), lo_, hi_, pw, n_, 6e-5)
                EXP[("d_z_subset", s, m_)] = (float(d_.mean() / sd_) if sd_ > 0 else nan, nan, nan, nan, n_, 6e-5)
        gc_ = np.random.default_rng(kids[2]); nM_, nA_ = len(gsub["M6PM"]), len(gsub["AF"])
        IM_, IA_ = gc_.integers(0, nM_, size=(B_, nM_)), gc_.integers(0, nA_, size=(B_, nA_))
        for s in SC:                                      # (ii) model comparison on the subset
            a_, b_ = gsub["AF"][s].values.astype(float), gsub["M6PM"][s].values.astype(float)
            u_ = _st.mannwhitneyu(a_, b_, alternative="two-sided")
            lo_, hi_ = _pc(a_[IA_].mean(axis=1) - b_[IM_].mean(axis=1))
            cd_ = float(((a_[:, None] > b_[None, :]).sum() - (a_[:, None] < b_[None, :]).sum()) / (nA_ * nM_))
            EXP[("diff_AF_minus_M6PM_boundary_subset", s, "boundary")] = (float(a_.mean() - b_.mean()), lo_, hi_, float(u_.pvalue), nA_ + nM_, 6e-5)
            EXP[("cliffs_delta_AF_vs_M6PM_boundary_subset", s, "boundary")] = (cd_, nan, nan, nan, nA_ + nM_, 6e-5)
            EXP[("mannwhitney_U_AF_subset", s, "boundary")] = (float(u_.statistic), nan, nan, float(u_.pvalue), nA_ + nM_, 6e-5)
        for sc_, g_ in (("M6PM", bx[bx.model == "M6PM"]), ("AF", bx[bx.model == "AF"]), ("pooled_60", bx)):   # (iii)
            for s in SC:
                rho_, pr_ = (_st.spearmanr(np.log10(g_.mean_abs_m_boundary.values), g_[f"d_{s}"].values) if g_[f"d_{s}"].nunique() > 1 else (nan, nan))
                EXP[("spearman_diff_vs_log10_mean_abs_m", s, sc_)] = (float(rho_), nan, nan, float(pr_), len(g_), 6e-5)
    same_ = lambda got, e_, tol: bool((got != got and e_ != e_) or (got == got and e_ == e_ and abs(float(got) - e_) < tol))

    def _row_ok(key):
        r_ = sm[(sm.metric == key[0]) & (sm.scale == key[1]) & (sm.scope == key[2])]
        if len(r_) != 1:
            return False
        r_ = r_.iloc[0]; v_, lo_, hi_, p_, n_, tol = EXP[key]
        return (same_(r_.v, v_, tol) and same_(r_.ci_lo, lo_, 6e-5) and same_(r_.ci_hi, hi_, 6e-5) and same_(r_.p, p_, 2e-6) and same_(float(r_.n), float(n_), 1e-9))
    part = lambda pre: [k_ for k_ in EXP if k_[0].startswith(pre)]
    k_i = part("mean_abs_m_cluster_") + part("n_clusters_")
    k_iii = part("spearman_")
    k_ii = [k_ for k_ in EXP if k_ not in k_i and k_ not in k_iii]
    chk(X, "E12-7 D2 sensitivity: 42 rows, all labelled 'SENSITIVITY, specified before rating'; subsets AF 20 / M6PM 27", True,
        bool(len(sm) == 42 and len(EXP) == 42 and sm.note.astype(str).str.startswith("SENSITIVITY, specified before rating").all() and ok_shape), kind="bool")
    chk(X, "E12-7 D2 (i) margin descriptives: 12 rows recomputed here == 61 (value, n; no CI / p)", True,
        bool(len(k_i) == 12 and all(_row_ok(k_) for k_ in k_i)), kind="bool")
    chk(X, "E12-7 D2 (ii) subset analyses: 21 rows recomputed here == 61 (value, bootstrap CI, p, n; d_z, U, Cliff's delta)", True,
        bool(len(k_ii) == 21 and all(_row_ok(k_) for k_ in k_ii)), kind="bool")
    chk(X, "E12-7 D2 (iii) Spearman of the cluster difference with log10(mean |m|): 9 rows recomputed here == 61 (rho, p, n)", True,
        bool(len(k_iii) == 9 and all(_row_ok(k_) for k_ in k_iii)), kind="bool")
    # the 42 CSV lines as they stand in the file == the hash 61 logged when the key stage completed for the first time
    done = _re.findall(E127_LOG_HEAD + r"key stage complete: [^\n]*?sensitivity_margin rows (\d+) sha256=([0-9a-f]{64})", logt, _re.M)
    raw_lines = open(stp, "rb").read().decode("utf-8").split("\n")
    import hashlib as _hl
    tail_sha = _hl.sha256("\n".join(raw_lines[-43:-1]).encode("utf-8")).hexdigest() if len(raw_lines) > 43 and raw_lines[-1] == "" else ""
    chk(X, "E12-7 D2 rows in the final table == the 42 rows logged at the first completed key stage (SHA-256 of the CSV lines)", True,
        bool(done and int(done[0][0]) == 42 and done[0][1] == tail_sha and all(h_ == done[0][1] for _, h_ in done)), kind="bool")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--e12_7_data_dir", default=None, help="tests only: directory holding round-3 receipts/responses/stats")
    ap.add_argument("--e12_7_items", default=None, help="tests only: item file with dummy codes used by a test aggregation")
    args = ap.parse_args()
    for fn in [verify_D0, verify_E1, verify_E0, verify_E0b, verify_E2, verify_E3, verify_E5, verify_E6,
               verify_E7, verify_E7appendix, verify_E4, verify_E8, verify_E9, verify_E10,
               verify_E11, verify_E11_P1, verify_A1, verify_A2, verify_E12]:
        fn()
    verify_E12_7(args.e12_7_data_dir, args.e12_7_items)
    verify_E12_7_C6()
    verify_E12_7_stage2_posthoc()
    verify_E12_2_neutral_nodes()
    verify_manuscript_figures_r2()
    verify_validator_fingerprints()
    verify_E12_3_regression_agreement()
    print("\n" + "=" * 78)
    print(f"{'EXP':4} {'CHECK':52} {'EXPECT':>8} {'GOT':>8}  ")
    print("-" * 78)
    n_fail = 0
    for exp, name, e, g, st in RESULTS:
        flag = "✓" if st == "PASS" else "✗ FAIL"
        if st == "FAIL":
            n_fail += 1
        print(f"{exp:4} {name[:52]:52} {e:>8} {g:>8}  {flag}")
    print("=" * 78)
    for exp, name, e, g, st in RESULTS:                       # the table cuts a description at 52 characters
        if st == "FAIL":
            print(f"FAILED {exp}: {name} (expected {e}, got {g})")
    print(f"{len(RESULTS)} checks, {len(RESULTS)-n_fail} PASS, {n_fail} FAIL")
    if n_fail == 0:
        print("TRUTH-PROTOCOL: ✅ all reported headline numbers match raw CSV outputs.")
    else:
        print("TRUTH-PROTOCOL: ✗ mismatches above — reconcile key_numbers.md with raw CSV before integration.")
    if args.strict and n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
