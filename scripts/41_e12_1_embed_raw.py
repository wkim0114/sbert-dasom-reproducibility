"""
41_e12_1_embed_raw.py  —  E12-1 steps 2-3: raw-text SBERT embeddings + embedding-level agreement (R3-1)
=====================================================================================================
For every analysis set (E0 seed42 + E3 seeds 0..19, 3 cities):
  - embed runs/E12/E12_1/{city}/{seed}/text_raw.csv with all-MiniLM-L6-v2 exactly as 03 does
    (batch 256, normalize_embeddings=True) -> sbert_raw.npy in the same dir; report % reviews whose
    raw token count exceeds the model's max_seq_length (256)
  - agreement vs the lemmatized embeddings (sbert_embeddings_processed.npy of the same set):
    per-review cos(raw, lemma) mean/sd/p5/p50/p95; mean Jaccard overlap of 10-NN sets; split by polarity
Output: outputs/E12/E12_1_embedding_agreement.csv (city, seed, polarity[all/positive/negative], n, cos_*,
        knn10_jaccard_mean, pct_over_maxseq)
GPU step — run only when the GPU is free of timing-critical training.
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import torch
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
R1 = os.path.join(BASE, "runs", "E12", "E12_1")
CITIES = ["nyc", "chicago", "la"]
SETS = ["seed42"] + [f"seed{s}" for s in range(20)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("all-MiniLM-L6-v2", device=DEV)
MAXSEQ = int(model.max_seq_length)
tok = model.tokenizer


def lemma_paths(city, tag):
    if tag == "seed42":
        d = os.path.join(BASE, "runs", "E0", city)
    else:
        d = os.path.join(BASE, "runs", "E3", city, tag)
    return os.path.join(d, "sbert_embeddings_processed.npy"), os.path.join(d, "hotel_preprocessed.csv")


def knn_sets(X, k=10):
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=8).fit(X)
    _, ind = nn.kneighbors(X)
    return [set(r[1:]) for r in ind]      # drop self


rows = []
for city in CITIES:
    for tag in SETS:
        d = os.path.join(R1, city, tag)
        raw = pd.read_csv(os.path.join(d, "text_raw.csv"), encoding="utf-8")
        texts = raw["text_raw"].fillna("").astype(str).tolist()
        p_raw = os.path.join(d, "sbert_raw.npy")
        if os.path.exists(p_raw):
            Xr = np.load(p_raw)
        else:
            Xr = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False,
                              normalize_embeddings=True).astype(np.float32)
            np.save(p_raw, Xr)
        lens = np.array([len(tok(t, truncation=False)["input_ids"]) for t in texts])
        over = float((lens > MAXSEQ).mean() * 100)
        pl, pm = lemma_paths(city, tag)
        Xl = np.load(pl).astype(np.float32)
        meta = pd.read_csv(pm, encoding="utf-8")
        assert len(Xl) == len(Xr) == len(meta), f"{city}/{tag}: length mismatch"
        Xl = Xl / np.clip(np.linalg.norm(Xl, axis=1, keepdims=True), 1e-12, None)
        cos = (Xr * Xl).sum(axis=1)
        kr, kl = knn_sets(Xr), knn_sets(Xl)
        jac = np.array([len(a & b) / len(a | b) for a, b in zip(kr, kl)])
        pol = meta["polarity"].values
        for which, mask in (("all", np.ones(len(cos), bool)), ("positive", pol == "positive"), ("negative", pol == "negative")):
            c = cos[mask]
            rows.append({"city": city, "seed": tag.replace("seed", ""), "polarity": which, "n": int(mask.sum()),
                         "cos_mean": round(float(c.mean()), 4), "cos_sd": round(float(c.std(ddof=1)), 4),
                         "cos_p5": round(float(np.percentile(c, 5)), 4), "cos_p50": round(float(np.percentile(c, 50)), 4),
                         "cos_p95": round(float(np.percentile(c, 95)), 4),
                         "knn10_jaccard_mean": round(float(jac[mask].mean()), 4),
                         "pct_over_maxseq": round(over, 2), "max_seq_length": MAXSEQ})
        print(f"  [{city} {tag}] cos mean {cos.mean():.3f} (p5 {np.percentile(cos,5):.3f})  10-NN J {jac.mean():.3f}  "
              f">{MAXSEQ} tok {over:.2f}%", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "E12_1_embedding_agreement.csv"), index=False, encoding="utf-8")
print("[DONE] E12-1 embeddings + agreement -> E12_1_embedding_agreement.csv")
