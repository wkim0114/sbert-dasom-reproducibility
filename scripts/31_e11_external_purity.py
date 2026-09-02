"""
31_e11_external_purity.py  —  E11 P1-l: purity against EXTERNAL text labels (circularity check)
==============================================================================================
Recomputes Purity of M6-PM(seed42), M7(seed42), ArmA-PM(seed0) against SiEBERT TEXT-sentiment
labels (never used in merging) instead of star polarity. NOTE (deviation from spec, verified):
E1 stored only aggregates, NOT per-review predictions -> SiEBERT inference is RE-RUN here with
the identical pipeline (10_rating_text_agreement.run_classifier: local safetensors, truncation
512, batch 64). Not model retraining. M7(seed42) labels are reproduced by the deterministic
KMeans(10, random_state=42, n_init=10) of 06 on the E0 embeddings (labels were not archived);
its star-purity is asserted against E0_main_metrics as a regression check.
Output: outputs/E11_external_label_purity.csv
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import importlib.util
import numpy as np
import pandas as pd

_ORIG = sys.stdout; _KEEP = []
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:
        _KEEP.append(sys.stdout); sys.stdout = _ORIG
    return m

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m10 = _load("m10", os.path.join(BASE, "scripts", "10_rating_text_agreement.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from sklearn.cluster import KMeans

OUT = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]


def purity(labels, truth):
    d = pd.DataFrame({"c": labels, "t": truth})
    return round(float(d.groupby("c")["t"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(d)), 4)


def main():
    e0 = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    rows = []
    for city in CITIES:
        # ── seed42 set (E0): M6-PM + M7 ──
        d0 = os.path.join(BASE, "runs", "E0", city)
        meta = pd.read_csv(os.path.join(d0, "hotel_preprocessed.csv"), encoding="utf-8")
        star = meta["polarity"].values
        print(f"[{city}] SiEBERT inference on seed42 set ({len(meta):,})...", flush=True)
        pred = [m10.to_binary(r) for r in m10.run_classifier(m10.SIEBERT, meta["text"].astype(str).tolist())]
        pred = np.array(pred)   # SiEBERT is binary -> no None
        agree = float((pred == star).mean())
        mpm = pd.read_csv(os.path.join(d0, "dasom_sbert_polarity_merged_result.csv"),
                          encoding="utf-8")["cluster"].values
        emb = np.load(os.path.join(d0, "sbert_embeddings_processed.npy")).astype(np.float32)
        m7 = KMeans(n_clusters=10, random_state=42, n_init=10, max_iter=300).fit_predict(emb)
        m7_star = purity(m7, star)
        ref = float(e0[(e0.city == city) & (e0.model == "M7_sbert_kmeans")].Purity.iloc[0])
        assert abs(m7_star - ref) <= 0.005, f"M7 regression FAIL {city}: {m7_star} vs E0 {ref}"
        for model, lab in (("M6PM_seed42", mpm), ("M7_seed42", m7)):
            rows.append({"city": city, "model": model, "n": len(lab),
                         "purity_star": purity(lab, star), "purity_siebert": purity(lab, pred),
                         "label_agreement_star_vs_siebert": round(agree, 4)})
            print(f"    {model}: star={rows[-1]['purity_star']}  siebert={rows[-1]['purity_siebert']}", flush=True)

        # ── seed0 set (E9/E3): ArmA-PM ──
        d3 = os.path.join(BASE, "runs", "E3", city, "seed0")
        meta0 = pd.read_csv(os.path.join(d3, "hotel_preprocessed.csv"), encoding="utf-8")
        star0 = meta0["polarity"].values
        print(f"[{city}] SiEBERT inference on seed0 set ({len(meta0):,})...", flush=True)
        pred0 = np.array([m10.to_binary(r) for r in
                          m10.run_classifier(m10.SIEBERT, meta0["text"].astype(str).tolist())])
        d9 = os.path.join(BASE, "runs", "E9", city, "seed0", "no_attention_uniform_l2")
        s1 = np.load(os.path.join(d9, "dasom_sbert_uniAlpha_cluster_labels.npy"))
        m05 = _load("m05", os.path.join(os.environ.get("SBERTDASOM_PIPELINE", "./scripts"), "05_evaluation_v2.py"))
        W = m05.load_som_weights(os.path.join(d9, "dasom_sbert_uniAlpha_model.pt"))
        pol_int0 = (meta0["polarity"] == "positive").astype(int).values
        apm, _, _ = m05.polarity_aware_merge(W, s1, pol_int0, k_pos=5, k_neg=5)
        rows.append({"city": city, "model": "ArmA_PM_seed0", "n": len(apm),
                     "purity_star": purity(apm, star0), "purity_siebert": purity(apm, pred0),
                     "label_agreement_star_vs_siebert": round(float((pred0 == star0).mean()), 4)})
        print(f"    ArmA_PM_seed0: star={rows[-1]['purity_star']}  siebert={rows[-1]['purity_siebert']}", flush=True)

    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "E11_external_label_purity.csv")
    df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
    print(f"[out] E11_external_label_purity.csv ({len(df)} rows)")
    for model in df.model.unique():
        g = df[df.model == model]
        print(f"  {model}: star {g.purity_star.mean():.4f} -> siebert {g.purity_siebert.mean():.4f} "
              f"(delta {g.purity_siebert.mean() - g.purity_star.mean():+.4f})")
    print("[DONE] P1-l")


if __name__ == "__main__":
    main()
