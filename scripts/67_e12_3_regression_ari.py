"""
67_e12_3_regression_ari.py  —  the three partition-agreement columns of E12_3_regression.csv
=============================================================================================
E12_3_regression.csv compares, for the 10 x 10 map and seed 42, a re-training made for the grid sweep (E12-3) with the
archived run of the same model, seed and data.  Its first nine columns (merged purity of both runs, difference) are
written by 52_e12_3_dasom_grid.py (the M6PM rows were completed with the same formula).  The last three columns were
computed outside any script when the table was made (2026-11-02).  This script computes them and checks the stored
values:
    ari_node_vs_archived    adjusted Rand index between the stage-1 node labels (BMU, 0..99) of the two runs
    ari_merged_vs_archived  adjusted Rand index between the merged partitions (polarity-aware merge, K = 5 + 5)
    label_flip_share_node   share of reviews whose node label differs between the two runs (node numbers are grid
                            positions, so this share is not invariant to a relabelling of the map; the two ARI are)
Runs compared (rows of the table):
    M6PM  new       runs/E12/E12_3/M6PM/{city}/G10/seed42   (dasom_sbert_cluster_labels.npy, merged_K5.npy)
          archived  runs/E0/{city}                          (dasom_sbert_cluster_labels.npy; merged labels = column
                    `cluster` of dasom_sbert_polarity_merged_result.csv).  The archived run is the primary run of
                    10-11 June 2026, made before --seed and the deterministic settings entered the training script.
    AF    new       runs/E12/E12_3/AF/{city}/G10/seed42     (dasom_sbert_uniAlpha_cluster_labels.npy, merged_K5.npy)
          archived  runs/E12/U3/{city}/seed42/AF            (dasom_sbert_uniAlpha_cluster_labels.npy,
                    dasom_sbert_uniAlpha_merged_labels.npy); both runs were made with the present training script.
The run files are not part of the public release, so the script runs in the authors' working tree only.
Usage: python 67_e12_3_regression_ari.py            (compute, compare with the stored columns, exit 2 on a mismatch)
       python 67_e12_3_regression_ari.py --write    (write the three columns into the table)
"""
import os, sys, io, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
if hasattr(sys.stdout, "buffer") and (sys.stdout.encoding or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
CSV = os.path.join(BASE, "outputs", "E12", "E12_3_regression.csv")
COLS = ["ari_node_vs_archived", "ari_merged_vs_archived", "label_flip_share_node"]


def labels_of(model, city):
    """(new node labels, archived node labels, new merged labels, archived merged labels) of one row."""
    new = os.path.join(BASE, "runs", "E12", "E12_3", model, city, "G10", "seed42")
    if model == "M6PM":
        new_node = np.load(os.path.join(new, "dasom_sbert_cluster_labels.npy"))
        old = os.path.join(BASE, "runs", "E0", city)
        old_node = np.load(os.path.join(old, "dasom_sbert_cluster_labels.npy"))
        old_merged = pd.read_csv(os.path.join(old, "dasom_sbert_polarity_merged_result.csv"), usecols=["cluster"])["cluster"].to_numpy()
    elif model == "AF":
        new_node = np.load(os.path.join(new, "dasom_sbert_uniAlpha_cluster_labels.npy"))
        old = os.path.join(BASE, "runs", "E12", "U3", city, "seed42", "AF")
        old_node = np.load(os.path.join(old, "dasom_sbert_uniAlpha_cluster_labels.npy"))
        old_merged = np.load(os.path.join(old, "dasom_sbert_uniAlpha_merged_labels.npy"))
    else:
        raise ValueError(model)
    new_merged = np.load(os.path.join(new, "merged_K5.npy"))
    assert len(new_node) == len(old_node) == len(new_merged) == len(old_merged), (model, city)
    return new_node, old_node, new_merged, old_merged


def compute(model, city):
    new_node, old_node, new_merged, old_merged = labels_of(model, city)
    return {"ari_node_vs_archived": round(float(adjusted_rand_score(old_node, new_node)), 4),
            "ari_merged_vs_archived": round(float(adjusted_rand_score(old_merged, new_merged)), 4),
            "label_flip_share_node": round(float(np.mean(old_node != new_node)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the three columns into E12_3_regression.csv")
    args = ap.parse_args()
    reg = pd.read_csv(CSV)
    assert set(reg.grid) == {10} and set(reg.seed) == {42} and not reg.duplicated(["model", "city"]).any()
    new = pd.DataFrame([compute(r.model, r.city) for r in reg.itertuples()], index=reg.index)
    print(pd.concat([reg[["model", "city"]], new], axis=1).to_string(index=False))
    if args.write:
        for c in COLS:
            reg[c] = new[c]
        reg.to_csv(CSV, index=False, encoding="utf-8")
        print(f"[67] wrote {COLS} for {len(reg)} rows -> {CSV}")
        return
    if not all(c in reg.columns for c in COLS):
        print("[67] the table has no stored columns to compare with (use --write)"); sys.exit(2)
    diff = int((np.abs(reg[COLS].to_numpy(float) - new[COLS].to_numpy(float)) > 5e-5).sum())
    print(f"[67] stored values compared: {reg[COLS].size - diff} of {reg[COLS].size} equal at 4 decimals")
    sys.exit(2 if diff else 0)


if __name__ == "__main__":
    main()
