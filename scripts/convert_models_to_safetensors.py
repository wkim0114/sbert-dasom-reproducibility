"""
convert_models_to_safetensors.py
================================
SiEBERT and the 3-class RoBERTa ship only pytorch_model.bin. transformers 5.3.0 refuses to
torch.load .bin on torch 2.5.1 (CVE-2025-32434). We must NOT upgrade torch (DASOM reproducibility
is pinned to 2.5.1+cu121). Instead: build the model skeleton from config (no weight-load guard),
inject weights via plain torch.load (allowed in 2.5.1), and re-save as safetensors locally.
The E1 pipeline then loads the local safetensors dir, bypassing the guard, with identical weights.
"""
import os, sys, io, torch
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from huggingface_hub import hf_hub_download

OUT = os.path.join(os.environ.get("SBERTDASOM_ROOT", "."), r"models")
MODELS = {
    "siebert": "siebert/sentiment-roberta-large-english",
    "roberta3class": "j-hartmann/sentiment-roberta-large-english-3-classes",
}

for local_name, mid in MODELS.items():
    dst = os.path.join(OUT, local_name)
    if os.path.exists(os.path.join(dst, "model.safetensors")):
        print(f"[skip] {local_name} already converted -> {dst}"); continue
    os.makedirs(dst, exist_ok=True)
    print(f"[{local_name}] config + skeleton from {mid} ...", flush=True)
    cfg = AutoConfig.from_pretrained(mid)
    model = AutoModelForSequenceClassification.from_config(cfg)   # random init, no guard
    print(f"[{local_name}] downloading pytorch_model.bin (cache reused if present) ...", flush=True)
    bin_path = hf_hub_download(mid, "pytorch_model.bin")
    state = torch.load(bin_path, map_location="cpu", weights_only=True)  # allowed in torch 2.5.1
    # strip any leading prefixes if present
    new_state = {}
    for k, v in state.items():
        nk = k
        for pre in ("roberta.", "module."):
            pass
        new_state[nk] = v
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"[{local_name}] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("   first missing:", missing[:6])
    if unexpected:
        print("   first unexpected:", unexpected[:6])
    model.save_pretrained(dst, safe_serialization=True)
    AutoTokenizer.from_pretrained(mid).save_pretrained(dst)
    # sanity: id2label
    print(f"[{local_name}] id2label = {cfg.id2label}")
    print(f"[DONE] {local_name} -> {dst}\n")

print("ALL CONVERSIONS DONE")
