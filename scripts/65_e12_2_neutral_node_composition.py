"""
65_e12_2_neutral_node_composition.py  —  E12-2: what the nodes labelled "neutral" are made of (post hoc, 2026-11-26)
=====================================================================================================================
Background: in the three-class analysis on the natural rating distribution (E12-2, scripts 46 / 47) a map node gets the
class with the most reviews among positive (4-5 stars), neutral (3 stars) and negative (1-2 stars); ANY tie for the largest
count is assigned to the neutral class (e12_common.node_polarity3).  Earlier working records called the nodes labelled
neutral "neutral-majority nodes"; that name is wrong for most of them: a node with 55 positive, 21 three-star and
55 negative reviews is labelled neutral by the tie rule.
This script lists every neutral-labelled node of the 93 stored runs with its three counts and classifies it:
    strict_3star_plurality   3-star reviews are the strictly largest class
    tie_pos_neg              positive = negative > 3-star (3-star is the smallest class)
    tie_with_3star           3-star ties with positive or negative for the largest count
    tie_three_way            all three counts equal
Labels: AF / M6PM = archived node labels (runs/E12/E12_2/<city>/<model>/seed<s>/); M10 = deterministic CPU re-fit with the
code of script 46 (e12_common.fit_m10; labels of seeds 0-19 were not archived), seed 42 compared with the archived labels.
Regression (must pass, otherwise exit code 2): for every run the number of neutral nodes, the number of active nodes,
neu_boundary_share, neu_review_recall, neu_node_review_share and the label-level values stage1_purity3, kappa and
max_node_pct equal outputs/E12/E12_2_metrics.csv (the last three also test the maps without a neutral node).
Nothing of E12-2 is changed: the metrics table, the merge and all purity values stay as they are; this is a descriptive
breakdown of the column n_neu_nodes.  POST HOC: made after the results were known, no test.
Outputs (outputs/E12/): E12_2_neutral_nodes.csv (one row per neutral-labelled node), E12_2_neutral_node_summary.csv
Usage: python 65_e12_2_neutral_node_composition.py
"""
import os, sys, glob
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e12_common as C
C.utf8_stdout()

OUT = C.OUT
R2 = os.path.join(C.RUNS, "E12_2")
CITIES = ["nyc", "chicago", "la"]
LABEL = "POST_HOC descriptive breakdown of n_neu_nodes (2026-11-26, after the results were known; no test)"
LABEL_FILE = {"AF": "dasom_sbert_uniAlpha_cluster_labels.npy", "M6PM": "dasom_sbert_cluster_labels.npy"}


def kind(p, n3, q):
    top = max(p, n3, q)
    if top > 0 and n3 == top and p < top and q < top:
        return "strict_3star_plurality"
    if top > 0 and p == q == n3:
        return "tie_three_way"
    if top > 0 and p == q == top:                        # 3-star below the two tied classes
        return "tie_pos_neg"
    if top > 0 and n3 == top and (p == top) != (q == top):
        return "tie_with_3star"
    raise ValueError("counts %r: not a node of the neutral class under the tie rule" % ((p, n3, q),))


def main():
    met = pd.read_csv(os.path.join(OUT, "E12_2_metrics.csv"))
    m4 = met[met.variant == "4+2+4"].set_index(["model", "city", "seed"])
    assert len(m4) == 93 and m4.index.is_unique
    nodes, runs, bad = [], [], []
    for city in CITIES:
        d = os.path.join(R2, city)
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        pol3 = meta["polarity"].values
        r = meta["rating"].values
        assert ((r >= 4) == (pol3 == "positive")).all() and ((r == 3) == (pol3 == "neutral")).all() and ((r <= 2) == (pol3 == "negative")).all()
        n3_total = int((pol3 == "neutral").sum())
        Xn = C.unit_rows(np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32))
        arch42 = np.load(os.path.join(d, "m10_seed42_labels.npy"))
        jobs = [("M10", s, None) for s in sorted(m4.loc["M10"].loc[city].index)]
        for model in ("AF", "M6PM"):
            for s in sorted(m4.loc[model].loc[city].index):
                f = os.path.join(d, model, f"seed{s}", LABEL_FILE[model])
                assert os.path.exists(f), f
                jobs.append((model, s, f))
        for model, seed, f in jobs:
            if f is None:
                lab = np.asarray(C.fit_m10(Xn, int(seed))[0])
                src = "re-fit (e12_common.fit_m10)"
                if int(seed) == 42:
                    assert (lab == arch42).all(), ("M10 seed 42 re-fit differs from the archived labels", city)
                    src = "re-fit, identical to the archived labels"
            else:
                lab = np.load(f); src = "archived labels"
            assert len(lab) == len(meta)
            node_pol, counts = C.node_polarity3(lab, pol3)
            n_neu, bshare, anyshare = C.neu_boundary(node_pol)
            neu = sorted(n for n, p in node_pol.items() if p == "neutral")
            recall = float(np.isin(lab[pol3 == "neutral"], neu).mean())
            share = float(np.isin(lab, neu).mean())
            ref = m4.loc[(model, city, seed)]
            eq = lambda a, b: (pd.isna(a) and pd.isna(b)) or abs(float(a) - float(b)) < 5.1e-5
            sd = C.stage1_diag(lab)
            ok = (n_neu == int(ref.n_neu_nodes) and len(node_pol) == int(ref.active_nodes) and eq(bshare, ref.neu_boundary_share)
                  and eq(round(recall, 4), ref.neu_review_recall) and eq(round(share, 4), ref.neu_node_review_share)
                  and eq(C.purity(lab, pol3), ref.stage1_purity3) and eq(sd["kappa"], ref.kappa)
                  and abs(float(sd["max_node_pct"]) - float(ref.max_node_pct)) < 0.0051)
            if not ok:
                bad.append((model, city, seed))
            strict_rev = 0
            for nd in neu:
                p, n3, q = (int(v) for v in counts[nd])            # POL3 order: positive, neutral, negative
                k = kind(p, n3, q)
                nb = {node_pol[x] for x in C.neighbours8(nd) if x in node_pol}
                strict_rev += n3 if k == "strict_3star_plurality" else 0
                nodes.append({"model": model, "city": city, "seed": int(seed), "node": int(nd), "row": int(nd) // C.G, "col": int(nd) % C.G,
                              "n_positive": p, "n_3star": n3, "n_negative": q, "n_reviews": p + n3 + q,
                              "share_3star": round(n3 / (p + n3 + q), 4), "kind": k,
                              "on_pos_neg_boundary": bool("positive" in nb and "negative" in nb), "labels": src, "label": LABEL})
            runs.append({"model": model, "city": city, "seed": int(seed), "n_neutral_nodes": n_neu,
                         "n_strict": sum(1 for x in nodes if (x["model"], x["city"], x["seed"]) == (model, city, int(seed)) and x["kind"] == "strict_3star_plurality"),
                         "recall_all": recall, "recall_strict": strict_rev / n3_total})
            print(f"  [{model} {city} seed {seed}] neutral-labelled nodes {n_neu} | regression {'ok' if ok else 'MISMATCH'}", flush=True)
    if bad:
        print("REGRESSION FAILED for", bad); sys.exit(2)
    nd = pd.DataFrame(nodes).sort_values(["model", "city", "seed", "node"]).reset_index(drop=True)
    rn = pd.DataFrame(runs)
    assert len(rn) == 93 and int(rn.n_neutral_nodes.sum()) == len(nd)
    nd.to_csv(os.path.join(OUT, "E12_2_neutral_nodes.csv"), index=False, encoding="utf-8")
    rows = []
    for model, g in list(rn.groupby("model")) + [("all", rn)]:
        k = nd if model == "all" else nd[nd.model == model]
        vc = k.kind.value_counts()
        rows.append({"model": model, "n_maps": len(g), "n_active_nodes": int(len(g) * 100) if (m4.active_nodes == 100).all() else np.nan,
                     "n_neutral_labelled_nodes": len(k),
                     "n_strict_3star_plurality": int(vc.get("strict_3star_plurality", 0)), "n_tie_pos_neg": int(vc.get("tie_pos_neg", 0)),
                     "n_tie_with_3star": int(vc.get("tie_with_3star", 0)), "n_tie_three_way": int(vc.get("tie_three_way", 0)),
                     "n_nodes_3star_above_half": int((k.n_3star * 2 > k.n_reviews).sum()),
                     "maps_with_neutral_labelled_node": int((g.n_neutral_nodes > 0).sum()), "maps_with_strict_node": int((g.n_strict > 0).sum()),
                     "maps_without_neutral_labelled_node": int((g.n_neutral_nodes == 0).sum()),
                     "maps_with_1_node": int((g.n_neutral_nodes == 1).sum()), "maps_with_2_or_more_nodes": int((g.n_neutral_nodes >= 2).sum()),
                     "nodes_on_pos_neg_boundary": int(k.on_pos_neg_boundary.sum()),
                     "max_share_of_3star_reviews_in_neutral_labelled_nodes": round(float(g.recall_all.max()), 4),
                     "max_share_of_3star_reviews_in_strict_nodes": round(float(g.recall_strict.max()), 4), "label": LABEL})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(OUT, "E12_2_neutral_node_summary.csv"), index=False, encoding="utf-8")
    print(nd.drop(columns=["label", "labels"]).to_string(index=False))
    print(sm.drop(columns=["label"]).T.to_string())
    print("[65] regression 93/93 ok; wrote E12_2_neutral_nodes.csv (%d rows), E12_2_neutral_node_summary.csv (%d rows)" % (len(nd), len(sm)))


if __name__ == "__main__":
    main()
