import os
"""
13_human_eval_prep.py  —  E8 (reviewer R3-M8 / spec B8)
=======================================================
Prepare materials for the 4-person expert evaluation (3 authors + 1 external hotel-management
professor) of cluster quality, and the analysis script for when ratings come back.
*Humans do the rating; this script only builds inputs and computes agreement.*

Reuses E0 primary seed-42 M6-PM clusters (zero compute):
  runs/E0/{city}/ : sbert_embeddings_processed.npy, dasom_sbert_polarity_merged_result.csv
                    (cluster col), hotel_preprocessed.csv (raw 'text' for readability), merged keywords.

PREP (default):
  - cluster_cards: per (city, cluster): polarity, size, top-15 c-TF-IDF keywords,
    8 representative reviews = nearest to the cluster centroid (cosine on SBERT emb).
  - rating sheet template + 4 pre-stamped per-rater copies. Each rater, per cluster, provides:
      theme_label (free text)  +  coherence / actionability / distinctiveness on 1-5.
  Outputs: outputs/E8_cluster_cards.csv, outputs/E8_rating_sheet_template.csv,
           outputs/E8_rating_sheet_{rater}.csv  (rater in author1..3, hotel_prof)

ANALYSIS (--analyze, run AFTER raters fill the sheets back into one combined CSV
          outputs/E8_ratings_filled.csv with columns
          [rater, city, cluster, theme_label, coherence, actionability, distinctiveness]):
  - Fleiss' kappa on theme_label (categorical agreement)
  - ICC(2,k) on each 1-5 scale (two-way random, absolute agreement) via pingouin
  - mean +/- consensus per dimension
  Output: outputs/E8_agreement_results.csv
"""
import argparse, os, sys, io
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E0RUNS = os.path.join(BASE, "runs", "E0")
OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]
RATERS = ["author1", "author2", "author3", "hotel_prof"]
N_REVIEWS = 8
DIMS = ["coherence", "actionability", "distinctiveness"]


def build_cards():
    card_rows, tmpl_rows = [], []
    for city in CITIES:
        d = os.path.join(E0RUNS, city)
        emb = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
        merged = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8")
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        kw = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
        text_col = "text" if "text" in meta.columns else ("text_clean" if "text_clean" in meta.columns else "text_processed")
        labels = merged["cluster"].values
        # emb is L2-normalized -> cosine == dot
        for cl in sorted(np.unique(labels)):
            idx = np.where(labels == cl)[0]
            centroid = emb[idx].mean(axis=0)
            centroid /= (np.linalg.norm(centroid) + 1e-12)
            sims = emb[idx] @ centroid
            top = idx[np.argsort(sims)[::-1][:N_REVIEWS]]
            g = kw[kw.cluster == cl].sort_values("rank")
            pol = g["polarity_majority"].iloc[0]
            keywords = ", ".join(g["keyword"].head(15).tolist())
            reviews = [str(meta.iloc[i][text_col])[:280] for i in top]
            card_rows.append({"city": city, "cluster": int(cl), "polarity": pol,
                              "size": int((labels == cl).sum()), "top15_keywords": keywords,
                              **{f"review_{j+1}": reviews[j] if j < len(reviews) else "" for j in range(N_REVIEWS)}})
            tmpl_rows.append({"city": city, "cluster": int(cl), "polarity": pol,
                              "top15_keywords": keywords, "theme_label": "",
                              "coherence_1to5": "", "actionability_1to5": "", "distinctiveness_1to5": ""})
    pd.DataFrame(card_rows).to_csv(os.path.join(OUT, "E8_cluster_cards.csv"), index=False, encoding="utf-8")
    tmpl = pd.DataFrame(tmpl_rows)
    tmpl.to_csv(os.path.join(OUT, "E8_rating_sheet_template.csv"), index=False, encoding="utf-8")
    for r in RATERS:
        t = tmpl.copy(); t.insert(0, "rater", r)
        t.to_csv(os.path.join(OUT, f"E8_rating_sheet_{r}.csv"), index=False, encoding="utf-8")
    print(f"[E8 prep] {len(card_rows)} cluster cards (3 cities x 10), {N_REVIEWS} reviews each.")
    print(f"  -> E8_cluster_cards.csv, E8_rating_sheet_template.csv, E8_rating_sheet_{{{','.join(RATERS)}}}.csv")
    print("  Raters fill theme_label + 3 scales, then combine into E8_ratings_filled.csv and run --analyze.")


def fleiss_kappa_from_labels(df):
    """Fleiss' kappa: items = (city,cluster), categories = distinct theme_label strings."""
    from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
    items = df.groupby(["city", "cluster"])
    cats = sorted(df["theme_label"].dropna().astype(str).str.strip().str.lower().unique())
    cat_idx = {c: i for i, c in enumerate(cats)}
    table = []
    for _, g in items:
        counts = np.zeros(len(cats), int)
        for lab in g["theme_label"].dropna().astype(str).str.strip().str.lower():
            counts[cat_idx[lab]] += 1
        table.append(counts)
    return float(fleiss_kappa(np.array(table)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if not args.analyze:
        build_cards()
        return

    filled = os.path.join(OUT, "E8_ratings_filled.csv")
    if not os.path.exists(filled):
        print(f"[--analyze] expected {filled} (combined rater sheets) — not found. "
              f"Have the 4 raters fill the per-rater sheets and concatenate them.")
        return
    import pingouin as pg
    df = pd.read_csv(filled, encoding="utf-8")
    res = []
    # Fleiss kappa on theme labels
    try:
        res.append({"metric": "fleiss_kappa_theme_label", "value": round(fleiss_kappa_from_labels(df), 4),
                    "n_items": int(df.groupby(['city', 'cluster']).ngroups), "n_raters": df["rater"].nunique()})
    except Exception as e:
        res.append({"metric": "fleiss_kappa_theme_label", "error": str(e)[:150]})
    # ICC(2,k) per 1-5 dimension
    for dim in DIMS:
        col = f"{dim}_1to5" if f"{dim}_1to5" in df.columns else dim
        try:
            dd = df.assign(target=df["city"].astype(str) + "_" + df["cluster"].astype(str))
            dd[col] = pd.to_numeric(dd[col], errors="coerce")
            icc = pg.intraclass_corr(data=dd, targets="target", raters="rater", ratings=col)
            # pingouin 0.6.x labels ICC(2,k) [two-way random, absolute agreement, k raters] as "ICC(A,k)"
            row = icc[icc["Type"] == "ICC(A,k)"].iloc[0]
            ci_col = next((c for c in icc.columns if c.lower().startswith("ci95")), None)
            res.append({"metric": f"ICC2k_{dim}", "value": round(float(row["ICC"]), 4),
                        "ci95": str(row[ci_col]) if ci_col else "", "pval": float(row["pval"]),
                        "mean": round(float(pd.to_numeric(df[col], errors='coerce').mean()), 3)})
        except Exception as e:
            res.append({"metric": f"ICC2k_{dim}", "error": str(e)[:150]})
    out = pd.DataFrame(res)
    out.to_csv(os.path.join(OUT, "E8_agreement_results.csv"), index=False, encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
