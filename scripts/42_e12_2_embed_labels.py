"""
42_e12_2_embed_labels.py  —  E12-2 steps 1b-2: SBERT embeddings + 3-class validator labels (R3-2)
=================================================================================================
For each city's natural-distribution analysis set (runs/E12/E12_2/{city}/hotel_preprocessed.csv, from 39):
  - SBERT all-MiniLM-L6-v2 on text_processed, exactly as 03 (batch 256, normalize_embeddings=True)
    -> sbert_embeddings_processed.npy (same dir)
  - 3-class RoBERTa (local safetensors; 10_rating_text_agreement.run_classifier, identical pipeline)
    on the raw 'text' -> labels_3class.csv (review_id, star_polarity, text_label)
  - agreement: 3-class Cohen kappa (pos/neu/neg) + 2-class kappa on non-neutral stars, confusion matrix
Output: outputs/E12/E12_2_validator_agreement.csv, outputs/E12/E12_2_confusion.json
GPU step.
"""
import os, sys, io, json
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
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import cohen_kappa_score, confusion_matrix

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
R2 = os.path.join(BASE, "runs", "E12", "E12_2")
CITIES = ["nyc", "chicago", "la"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
st = SentenceTransformer("all-MiniLM-L6-v2", device=DEV)

def to3(label):
    l = label.lower()
    return {"positive": "positive", "label_2": "positive", "negative": "negative", "label_0": "negative",
            "neutral": "neutral", "label_1": "neutral"}.get(l, "neutral")

rows, confs = [], {}
for city in CITIES:
    d = os.path.join(R2, city)
    meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
    p_emb = os.path.join(d, "sbert_embeddings_processed.npy")
    if not os.path.exists(p_emb):
        X = st.encode(meta["text_processed"].fillna("").astype(str).tolist(), batch_size=256,
                      convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
        np.save(p_emb, X)
    p_lab = os.path.join(d, "labels_3class.csv")
    if os.path.exists(p_lab):
        lab = pd.read_csv(p_lab, encoding="utf-8")
    else:
        raw = m10.run_classifier(m10.THREECLASS, meta["text"].astype(str).tolist())
        lab = pd.DataFrame({"review_id": range(len(meta)), "star_polarity": meta["polarity"].values,
                            "text_label": [to3(r) for r in raw]})
        lab.to_csv(p_lab, index=False, encoding="utf-8")
    y, yhat = lab.star_polarity.values, lab.text_label.values
    k3 = cohen_kappa_score(y, yhat, labels=["positive", "neutral", "negative"])
    m2 = (y != "neutral") & (yhat != "neutral")
    k2 = cohen_kappa_score(y[m2], yhat[m2], labels=["positive", "negative"])
    cm = confusion_matrix(y, yhat, labels=["positive", "neutral", "negative"]).tolist()
    confs[city] = {"labels": ["positive", "neutral", "negative"], "matrix": cm}
    rows.append({"city": city, "n": len(lab), "kappa_3class": round(float(k3), 4),
                 "agreement_3class": round(float((y == yhat).mean()), 4),
                 "kappa_2class_nonneutral": round(float(k2), 4), "n_2class": int(m2.sum()),
                 "star_neutral_share": round(float((y == "neutral").mean()), 4),
                 "text_neutral_share": round(float((yhat == "neutral").mean()), 4),
                 "recall_text_neutral_given_3star": round(float((yhat[y == "neutral"] == "neutral").mean()), 4)})
    print(f"  [{city}] n={len(lab):,} kappa3={k3:.3f} agree3={rows[-1]['agreement_3class']:.3f} "
          f"kappa2(non-neu)={k2:.3f} | 3★ share {rows[-1]['star_neutral_share']:.1%}, text-neutral {rows[-1]['text_neutral_share']:.1%}", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "E12_2_validator_agreement.csv"), index=False, encoding="utf-8")
json.dump(confs, open(os.path.join(OUT, "E12_2_confusion.json"), "w", encoding="utf-8"), indent=2)
print("[DONE] E12-2 embeddings + 3-class labels")
