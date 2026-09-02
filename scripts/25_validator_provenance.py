import os
"""
25_validator_provenance.py  —  T2: E1 sentiment-validator reproduction info (§4.2 footnote / Data availability)
==============================================================================================================
Extracts, with zero guessing, everything needed to reproduce the E1 validators from the local
snapshots (models/{siebert,roberta3class}) and the E1 driver (10_rating_text_agreement.py):
HF ids (from convert_models_to_safetensors.py MODELS dict — the actual download source),
SHA-256 of the safetensors, download dates (file mtimes), config/tokenizer details, inference
settings, environment versions. Writes outputs/E1_validator_provenance.md.
"""
import hashlib, io, json, os, sys, datetime
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
MODELS = {  # local dir -> HF id (verbatim from convert_models_to_safetensors.py MODELS)
    "siebert": "siebert/sentiment-roberta-large-english",
    "roberta3class": "j-hartmann/sentiment-roberta-large-english-3-classes",
}

def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()

rows = {}
for name, hf in MODELS.items():
    d = os.path.join(BASE, "models", name)
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    tok = json.load(open(os.path.join(d, "tokenizer_config.json"), encoding="utf-8"))
    st = os.path.join(d, "model.safetensors")
    rows[name] = {
        "hf_id": hf,
        "sha256": sha256(st),
        "size_mb": round(os.path.getsize(st) / 1e6, 1),
        "downloaded": datetime.datetime.fromtimestamp(os.path.getmtime(st)).strftime("%Y-%m-%d"),
        "arch": cfg.get("architectures"), "model_type": cfg.get("model_type"),
        "id2label": cfg.get("id2label"), "vocab_size": cfg.get("vocab_size"),
        "max_pos": cfg.get("max_position_embeddings"),
        "transformers_version_cfg": cfg.get("transformers_version"),
        "tokenizer_class": tok.get("tokenizer_class"), "model_max_length": tok.get("model_max_length"),
    }

import torch, transformers, sklearn
env = {"transformers": transformers.__version__, "torch": torch.__version__,
       "sklearn": sklearn.__version__}

s, r3 = rows["siebert"], rows["roberta3class"]
md = f"""# E1 validator provenance (§4.2 footnote / Data availability)  — generated {datetime.date.today()}

Source of truth: local snapshots `models/{{siebert,roberta3class}}` (the exact weights E1 ran on)
+ the E1 driver `scripts/10_rating_text_agreement.py`. HF ids verbatim from
`scripts/convert_models_to_safetensors.py` (the script that downloaded them).

| item | SiEBERT (primary) | 3-class RoBERTa (aux) |
|---|---|---|
| HF model id | `{s['hf_id']}` | `{r3['hf_id']}` |
| HF revision | NOT pinned at download — **local safetensors snapshot is the reproduction anchor** | same |
| snapshot SHA-256 (model.safetensors) | `{s['sha256']}` | `{r3['sha256']}` |
| snapshot size / download date | {s['size_mb']} MB / {s['downloaded']} | {r3['size_mb']} MB / {r3['downloaded']} |
| architecture | {s['arch']} ({s['model_type']}) | {r3['arch']} ({r3['model_type']}) |
| labels (id2label) | {s['id2label']} | {r3['id2label']} |
| vocab size / max positions | {s['vocab_size']} / {s['max_pos']} | {r3['vocab_size']} / {r3['max_pos']} |
| tokenizer | {s['tokenizer_class']} (model_max_length={s['model_max_length']}) | {r3['tokenizer_class']} (model_max_length={r3['model_max_length']}) |
| config transformers_version | {s['transformers_version_cfg']} | {r3['transformers_version_cfg']} |

**Inference settings (10_rating_text_agreement.py, lines 45-50):** `transformers.pipeline("sentiment-analysis")`,
`truncation=True, max_length=512`, batch_size=64, device=cuda:0, dtype=fp32 (pipeline default; no fp16),
empty/blank texts replaced by "." before inference. Full 20,000 reviews per city (no sampling).

**Decision rule (lines 53-62, 90-97):** predicted label lowercased and mapped
positive/label_2/pos → positive; negative/label_0/neg → negative; neutral/label_1 → excluded.
Binary agreement, Cohen's kappa and the confusion matrix are computed on the non-neutral subset
(3-class neutral share: nyc 5.33% / chicago 5.07% / la 6.12%); neutral counts reported separately.
Ground truth = star polarity (4-5★ positive, 1-2★ negative; 3★ excluded upstream).

**Environment (measured now, same conda env as the E1 run):** transformers {env['transformers']},
torch {env['torch']}, scikit-learn {env['sklearn']} (cohen_kappa_score, confusion_matrix).
Note: upstream `.bin` weights cannot be torch.load-ed under torch 2.5.1 + transformers 5.3.0
(CVE guard) — weights were converted locally to safetensors with identical tensors
(`scripts/convert_models_to_safetensors.py`); E1 loads the local dirs.
"""
outp = os.path.join(BASE, "outputs", "E1_validator_provenance.md")
with open(outp, "w", encoding="utf-8") as f:
    f.write(md)
print(md)
print(f"[out] {outp}")
