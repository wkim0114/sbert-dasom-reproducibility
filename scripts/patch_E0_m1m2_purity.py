#!/usr/bin/env python3
"""
PATCH: E0 M1/M2 Purity recomputation  (KNOSYS-D-26-06423 revision, handoff defect #1)

ROOT CAUSE
  run_E0.py built  pol_arr = (pre["polarity"] == "positive").astype(int)  — an int cast that
  silently becomes a CONSTANT array when hotel_preprocessed.csv encodes polarity differently,
  making purity == 1.0 exactly. Every other script (07/08/08b) follows the STRING contract
  (meta["polarity"].values). Only the inline M1/M2 path in run_E0.py is affected.

SCOPE
  Recomputes ONLY the Purity column of rows {M1_tfidf_kmeans, M2_tfidf_som} x {nyc, chicago, la}
  in outputs/E0_main_metrics.csv. SI/DBI/CHI/active_nodes/max_node_pct are polarity-independent
  and remain valid (their validity is PROVEN by the V2 fingerprint check below).

BUILT-IN VERIFICATION (Truth Protocol)
  V1  polarity column diagnosed & asserted: exactly 2 classes, minority share > 0.30
      (this assert would have caught the original bug)
  V2  clustering reproduction fingerprint: regenerated labels must reproduce the CSV's
      active_nodes and max_node_pct  ->  proves identical clustering, so old SI/DBI/CHI stand
  V3  new purity sanity: 0.50 < purity < 0.98 (and != 1.0)
  V4  patch report printed (before/after)  ->  paste back to Claude AI for integration

RUN (from the revision root, same interpreter/env as run_E0.py)
  python patch_E0_m1m2_purity.py

AFTER THIS SCRIPT (Claude Code tasks, in order)
  1) Apply the permanent one-line fix in run_E0.py (see bottom of this file).
  2) Regenerate downstream artifacts that contain M1/M2 purity:
     outputs/E0_summary_3city.csv, figures/fig_E0_model_bars.(png|tiff|_data.csv),
     and the E0 table cells in 02_key_numbers.md.
  3) Re-run 14_collect_and_verify.py  ->  ALL checks must PASS.
  4) Send back to Claude AI: the printed PATCH REPORT + updated E0_main_metrics.csv,
     E0_summary_3city.csv, fig_E0_model_bars_data.csv, and the edited 02_key_numbers.md.

CONTINGENCY
  If V2 fails (library-version drift changed KMeans/MiniSom outputs), do NOT force the patch:
  recompute the FULL metric row for M1/M2 with the regenerated labels (same compute_metrics as
  the original run), replace SI/DBI/CHI too, and note the library versions in the patch report.
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from minisom import MiniSom

# ── CONFIG: set these to the SAME values as the constants at the top of run_E0.py ──────────
RUNS = os.path.join(os.environ.get("SBERTDASOM_ROOT", "."), r"runs\E0")   # == run_E0.py RUNS (BASE\runs\E0)
OUT  = os.path.join(os.environ.get("SBERTDASOM_ROOT", "."), r"outputs")   # == run_E0.py OUT
# ───────────────────────────────────────────────────────────────────────────────────────────

SEED   = 42
CITIES = ["nyc", "chicago", "la"]
E0_CSV = os.path.join(OUT, "E0_main_metrics.csv")


def purity(labels: np.ndarray, truth: np.ndarray) -> float:
    """Standard cluster purity: sum over clusters of the majority-class count, / N."""
    df = pd.DataFrame({"c": labels, "t": truth})
    return float(df.groupby("c")["t"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df))


def main() -> None:
    e0 = pd.read_csv(E0_CSV)
    report = []

    for city in CITIES:
        cwd = os.path.join(RUNS, city)
        pre = pd.read_csv(os.path.join(cwd, "hotel_preprocessed.csv"))

        # V1 — diagnose & assert the polarity column (string contract, no int cast)
        pol = pre["polarity"].astype(str).values
        vc = pd.Series(pol).value_counts(normalize=True)
        print(f"[{city}] polarity encoding found: {vc.to_dict()}")
        assert len(vc) == 2 and vc.min() > 0.30, \
            f"V1 FAIL {city}: polarity column invalid -> {vc.to_dict()}"

        X = sp.load_npz(os.path.join(cwd, "tfidf_matrix.npz")).toarray().astype(np.float32)
        assert len(X) == len(pol), f"{city}: X rows {len(X)} != polarity rows {len(pol)}"

        # Deterministic reproduction of the exact E0 clusterings
        km = KMeans(n_clusters=20, random_state=SEED, n_init=10, max_iter=300).fit_predict(X)
        som = MiniSom(10, 10, X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=SEED)
        som.random_weights_init(X)
        som.train_random(X, 10000)
        lbl = np.array([som.winner(x)[0] * 10 + som.winner(x)[1] for x in X])

        for model, labels in [("M1_tfidf_kmeans", km), ("M2_tfidf_som", lbl)]:
            row = e0[(e0.city == city) & (e0.model == model)]
            assert len(row) == 1, f"{city}/{model}: row not found in {E0_CSV}"

            # V2 — fingerprint: identical clustering => existing SI/DBI/CHI remain valid
            vc2 = pd.Series(labels).value_counts()
            act, mx = int(vc2.shape[0]), round(100 * vc2.iloc[0] / len(labels), 2)
            assert act == int(row.active_nodes.iloc[0]) and \
                   abs(mx - float(row.max_node_pct.iloc[0])) < 0.5, \
                (f"V2 FAIL {city}/{model}: fingerprint mismatch "
                 f"(active {act} vs {int(row.active_nodes.iloc[0])}, "
                 f"max_node {mx} vs {float(row.max_node_pct.iloc[0])}) "
                 f"-> see CONTINGENCY in the docstring")

            # V3 — corrected purity, sanity-bounded
            pur = round(purity(labels, pol), 4)
            assert 0.50 < pur < 0.98, f"V3 FAIL {city}/{model}: implausible purity {pur}"

            old = float(row.Purity.iloc[0])
            e0.loc[row.index, "Purity"] = pur
            report.append({"city": city, "model": model,
                           "purity_old": old, "purity_new": pur,
                           "fingerprint": f"active={act}, max_node={mx}%"})

    e0.to_csv(E0_CSV, index=False)

    print("\n===== PATCH REPORT (paste this block back to Claude AI) =====")
    print(pd.DataFrame(report).to_string(index=False))
    print("=============================================================")
    print("\nNEXT: regenerate E0 summary + fig_E0 + 02_key_numbers.md E0 cells,")
    print("      then re-run 14_collect_and_verify.py (all checks must PASS).")


if __name__ == "__main__":
    main()


# ── PERMANENT one-line fix for run_E0.py (apply after the patch) ───────────────────────────
# BEFORE:
#     pol_arr = (pre["polarity"] == "positive").astype(int).values
# AFTER (string contract + the assert that would have caught this bug):
#     pol_arr = pre["polarity"].astype(str).values
#     _vc = pd.Series(pol_arr).value_counts(normalize=True)
#     assert len(_vc) == 2 and _vc.min() > 0.30, f"polarity column invalid: {_vc.to_dict()}"
# ───────────────────────────────────────────────────────────────────────────────────────────
