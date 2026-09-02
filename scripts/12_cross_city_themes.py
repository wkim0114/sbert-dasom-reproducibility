"""
12_cross_city_themes.py  —  E7 (reviewer R3-M2 / spec B2)
=========================================================
Does the 5-positive + 5-negative theme structure REPRODUCE across NYC / Chicago / LA
(= generalization evidence), and which themes are universal vs city-specific?

Reuses E0 primary seed-42 polarity-merged keywords (zero compute):
  runs/E0/{city}/dasom_sbert_polarity_merged_keywords.csv  (10 clusters x 15 c-TF-IDF keywords)

Method:
  1. Per city: 10 clusters, each with polarity (pos/neg) + top-15 keyword set + size.
  2. Cross-city theme matching WITHIN polarity: greedy best-Jaccard alignment of clusters
     across the 3 cities -> matched theme groups.
  3. Classify each aligned group: universal (present in all 3 cities, mean Jaccard >= tau)
     vs partial vs city-specific (a cluster with no good match elsewhere).
  4. Region-signal check: confirm expected city signatures from DATA (not assumed):
     LA = parking/pool/resort/valet ; Chicago = convention/business/airport/downtown ;
     NYC = small-room/location/subway/times(square). Report which appear in which city's keywords.

Outputs: outputs/E7_cross_city_themes.csv (city x cluster x polarity x size x top keywords)
         outputs/E7_theme_matching.csv   (aligned groups, per-pair Jaccard, universal flag)
         outputs/E7_region_signals.csv    (expected signal -> cities where present)
"""
import os, sys, io, itertools
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
E0RUNS = os.path.join(BASE, "runs", "E0")
OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]
TOP_K = 15
TAU = 0.15            # mean-Jaccard threshold for "universal" theme

REGION_SIGNALS = {
    "LA: parking/pool/resort":      ["parking", "valet", "pool", "resort", "car", "garage"],
    "Chicago: convention/business": ["convention", "business", "conference", "downtown", "airport", "ohare", "shuttle"],
    "NYC: small-room/location/subway": ["small", "tiny", "location", "subway", "times", "square", "walk"],
}


def load_clusters(city):
    df = pd.read_csv(os.path.join(E0RUNS, city, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
    clusters = []
    for cl, g in df.groupby("cluster"):
        g = g.sort_values("rank").head(TOP_K)
        clusters.append({"city": city, "cluster": int(cl),
                         "polarity": g["polarity_majority"].iloc[0],
                         "size": int(g["cluster_size"].iloc[0]),
                         "keywords": [str(k) for k in g["keyword"].tolist()],
                         "kwset": set(str(k) for k in g["keyword"].tolist())})
    return clusters


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main():
    os.makedirs(OUT, exist_ok=True)
    allc = {c: load_clusters(c) for c in CITIES}

    # flat themes table
    rows = []
    for c in CITIES:
        for cl in allc[c]:
            rows.append({"city": c, "cluster": cl["cluster"], "polarity": cl["polarity"],
                         "size": cl["size"], "top_keywords": ", ".join(cl["keywords"][:10])})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "E7_cross_city_themes.csv"), index=False, encoding="utf-8")

    # cross-city alignment within polarity, anchored on NYC clusters
    match_rows = []
    for pol in ["positive", "negative"]:
        nyc_cl = [x for x in allc["nyc"] if x["polarity"] == pol]
        chi_cl = [x for x in allc["chicago"] if x["polarity"] == pol]
        la_cl = [x for x in allc["la"] if x["polarity"] == pol]
        print(f"\n=== {pol.upper()} themes (NYC {len(nyc_cl)} | Chicago {len(chi_cl)} | LA {len(la_cl)}) ===")
        used_chi, used_la = set(), set()
        for a in sorted(nyc_cl, key=lambda x: -x["size"]):
            # best chicago + la match (greedy, no reuse)
            bc = max([x for x in chi_cl if x["cluster"] not in used_chi],
                     key=lambda x: jaccard(a["kwset"], x["kwset"]), default=None)
            bl = max([x for x in la_cl if x["cluster"] not in used_la],
                     key=lambda x: jaccard(a["kwset"], x["kwset"]), default=None)
            jc = jaccard(a["kwset"], bc["kwset"]) if bc else 0.0
            jl = jaccard(a["kwset"], bl["kwset"]) if bl else 0.0
            jcl = jaccard(bc["kwset"], bl["kwset"]) if (bc and bl) else 0.0
            if bc:
                used_chi.add(bc["cluster"])
            if bl:
                used_la.add(bl["cluster"])
            mean_j = np.mean([jc, jl, jcl])
            shared = a["kwset"] & (bc["kwset"] if bc else set()) & (bl["kwset"] if bl else set())
            universal = bool(jc >= TAU and jl >= TAU)
            match_rows.append({"polarity": pol, "nyc_cl": a["cluster"],
                               "chicago_cl": bc["cluster"] if bc else None,
                               "la_cl": bl["cluster"] if bl else None,
                               "J_nyc_chi": round(jc, 3), "J_nyc_la": round(jl, 3), "J_chi_la": round(jcl, 3),
                               "mean_jaccard": round(float(mean_j), 3), "universal": universal,
                               "shared_keywords": ", ".join(sorted(shared)),
                               "nyc_top": ", ".join(a["keywords"][:6])})
            tag = "UNIVERSAL" if universal else "city-specific/partial"
            print(f"  NYC#{a['cluster']} [{tag}] J(chi)={jc:.2f} J(la)={jl:.2f}  "
                  f"shared={{{', '.join(sorted(shared)[:5])}}}  | {', '.join(a['keywords'][:5])}")
    md = pd.DataFrame(match_rows)
    md.to_csv(os.path.join(OUT, "E7_theme_matching.csv"), index=False, encoding="utf-8")
    n_univ = int(md.universal.sum())
    print(f"\n  Universal themes (>= {TAU} Jaccard in both other cities): {n_univ}/10")
    print(f"  by polarity: pos {int(md[(md.polarity=='positive')].universal.sum())}/5, "
          f"neg {int(md[(md.polarity=='negative')].universal.sum())}/5")

    # region-signal check from data
    print("\n=== REGION SIGNALS (data-verified, not assumed) ===")
    sig_rows = []
    city_vocab = {c: set().union(*[cl["kwset"] for cl in allc[c]]) for c in CITIES}
    # also split each keyword bigram into tokens for matching
    city_tokens = {c: set(itertools.chain.from_iterable(k.replace("_", " ").split() for k in city_vocab[c])) for c in CITIES}
    for label, terms in REGION_SIGNALS.items():
        present = {c: sorted(t for t in terms if t in city_tokens[c]) for c in CITIES}
        sig_rows.append({"signal": label, **{f"{c}_hits": ", ".join(present[c]) for c in CITIES}})
        print(f"  {label}")
        for c in CITIES:
            print(f"      {c:8s}: {present[c] if present[c] else '-'}")
    pd.DataFrame(sig_rows).to_csv(os.path.join(OUT, "E7_region_signals.csv"), index=False, encoding="utf-8")
    print("\n[DONE] -> outputs/E7_cross_city_themes.csv, E7_theme_matching.csv, E7_region_signals.csv")


if __name__ == "__main__":
    main()
