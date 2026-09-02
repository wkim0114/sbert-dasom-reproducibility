import os
"""
10_rating_text_agreement.py  —  E1 (reviewer R3-B1)
===================================================
GO/NO-GO GATE: quantify how well STAR POLARITY (4-5*=pos, 1-2*=neg) agrees with the
TEXT sentiment, to defend using star polarity as the (weak) ground-truth label that
Purity is computed against. Sarcasm / mixed reviews would show up as low agreement.

Classifiers (spec §5 E1; VADER deliberately excluded):
  - PRIMARY : SiEBERT  siebert/sentiment-roberta-large-english          (binary, review-trained)
  - AUX     : 3-class  j-hartmann/sentiment-roberta-large-english-3-classes (neutral/ambiguous)

Outputs (revision_knosys/outputs/):
  E1_rating_text_agreement.csv   per (city, classifier): agreement%, Cohen's kappa, n, neutral%
  E1_confusion_matrices.json     per (city, classifier) confusion vs star polarity
  E1_mismatch_examples.csv       anonymized mismatch examples (star=pos/text=neg and vice versa)

Decision rule (spec): report honestly. If agreement/kappa is LOW and direction-consistent across
both classifiers -> star polarity is a WEAK label; reflect in §7 limitations and re-weight the
contribution narrative toward structural value. (kappa>=~0.6 strongly supports the weak-label use.)

Usage:  python 10_rating_text_agreement.py            # all 3 cities, full 20k each
        python 10_rating_text_agreement.py --sample 5000
"""
import argparse, json, os, sys, time, warnings, io
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from transformers import pipeline

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
PROC = os.path.join(BASE, "data_proc")
OUT  = os.path.join(BASE, "outputs")
CITIES = ["nyc", "chicago", "la"]
SEED = 42

# local safetensors copies (converted from the spec-mandated repos; weights identical).
# pinned torch 2.5.1 cannot torch.load the upstream .bin, so we load the converted safetensors.
SIEBERT = os.path.join(BASE, "models", "siebert")                 # siebert/sentiment-roberta-large-english
THREECLASS = os.path.join(BASE, "models", "roberta3class")        # j-hartmann/sentiment-roberta-large-english-3-classes


def run_classifier(model_id, texts, batch_size=64):
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("sentiment-analysis", model=model_id, tokenizer=model_id,
                   device=device, truncation=True, max_length=512, batch_size=batch_size)
    preds = clf([t if isinstance(t, str) and t.strip() else "." for t in texts])
    return [p["label"].lower() for p in preds]


def to_binary(label):
    """map classifier labels -> {'positive','negative', None(neutral)}"""
    l = label.lower()
    if l in ("positive", "label_2", "pos"):
        return "positive"
    if l in ("negative", "label_0", "neg"):
        return "negative"
    if l in ("neutral", "label_1"):
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="0 = use full set per city")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    rows, confs, mismatches = [], {}, []
    for city in CITIES:
        csv = os.path.join(PROC, f"{city}_sample_20000_seed{SEED}.csv")
        if not os.path.exists(csv):
            print(f"[skip] {city}: {csv} not found"); continue
        df = pd.read_csv(csv, encoding="utf-8")
        if args.sample and args.sample < len(df):
            df = df.groupby("polarity", group_keys=False).apply(
                lambda g: g.sample(n=args.sample // 2, random_state=SEED)).reset_index(drop=True)
        star = df["polarity"].tolist()                      # ground-truth weak label
        texts = df["text"].astype(str).tolist()
        print(f"\n=== {city}  n={len(df)} ===", flush=True)

        for name, model_id in [("SiEBERT", SIEBERT), ("RoBERTa-3class", THREECLASS)]:
            tt = time.time()
            raw = run_classifier(model_id, texts, batch_size=args.batch)
            pred = [to_binary(r) for r in raw]
            neutral_n = sum(1 for p in pred if p is None)
            # binary agreement excludes predicted-neutral
            idx = [i for i, p in enumerate(pred) if p is not None]
            y_true = [star[i] for i in idx]
            y_pred = [pred[i] for i in idx]
            agree = float(np.mean([a == b for a, b in zip(y_true, y_pred)])) if idx else float("nan")
            kappa = float(cohen_kappa_score(y_true, y_pred)) if idx else float("nan")
            cm = confusion_matrix(y_true, y_pred, labels=["positive", "negative"]).tolist()
            confs[f"{city}|{name}"] = {"labels": ["positive", "negative"], "matrix": cm}
            rows.append({"city": city, "classifier": name, "n": len(df),
                         "n_compared": len(idx), "neutral_n": neutral_n,
                         "neutral_pct": round(100 * neutral_n / len(df), 2),
                         "agreement_pct": round(100 * agree, 2),
                         "cohen_kappa": round(kappa, 4),
                         "sec": round(time.time() - tt, 1)})
            print(f"  {name:14s} agree={100*agree:5.2f}%  kappa={kappa:.3f}  neutral={neutral_n}  ({time.time()-tt:.0f}s)", flush=True)

            # collect mismatches from PRIMARY classifier only
            if name == "SiEBERT":
                for i in idx:
                    if star[i] != pred[i]:
                        mismatches.append({"city": city, "star_polarity": star[i],
                                           "text_pred": pred[i], "rating": int(df.iloc[i]["rating"]),
                                           "text": texts[i][:300]})

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "E1_rating_text_agreement.csv"), index=False, encoding="utf-8")
    with open(os.path.join(OUT, "E1_confusion_matrices.json"), "w", encoding="utf-8") as f:
        json.dump(confs, f, ensure_ascii=False, indent=2)
    mdf = pd.DataFrame(mismatches)
    # keep up to 10 examples per (city, direction) for the appendix
    if len(mdf):
        mdf["direction"] = mdf["star_polarity"] + "_star/" + mdf["text_pred"] + "_text"
        ex = mdf.groupby(["city", "direction"], group_keys=False).head(10)
        ex.to_csv(os.path.join(OUT, "E1_mismatch_examples.csv"), index=False, encoding="utf-8")
        print(f"\nmismatch rate (SiEBERT): {len(mdf)} total; examples saved per city/direction")

    print(f"\n[DONE] E1 in {time.time()-t0:.0f}s -> outputs/E1_*.{{csv,json}}")
    # headline for the gate decision
    g = pd.DataFrame(rows)
    if len(g):
        prim = g[g.classifier == "SiEBERT"]
        print("\n=== E1 GATE HEADLINE (SiEBERT, primary) ===")
        for _, r in prim.iterrows():
            print(f"  {r['city']:8s} agreement={r['agreement_pct']}%  kappa={r['cohen_kappa']}")
        print(f"  POOLED kappa(SiEBERT) = {prim['cohen_kappa'].mean():.3f}  agreement = {prim['agreement_pct'].mean():.2f}%")


if __name__ == "__main__":
    main()
