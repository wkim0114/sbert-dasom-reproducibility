"""
22_e9_preflight_checks.py  —  E9 pre-flight verification (spec V1-V3) — run BEFORE the 30 runs
==============================================================================================
V1  config diff: full vs Arm A across every model-level setting + shared hyperparameters
    -> must differ in EXACTLY one place (uniform_alpha)
V2  Arm A: z_som == x / ||x||_2  (numeric, real SBERT batch, allclose)
V3  Arm A: encoder receives ZERO gradient from L_clu (attention was the only path)
    + positive control: FULL model encoder DOES receive nonzero L_clu gradient
All checks assert; exit 0 == all pass.
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import importlib.util
import numpy as np

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
sys.path.insert(0, SRC)
spec = importlib.util.spec_from_file_location("m04", os.path.join(SRC, "04_dasom_v2.py"))
m04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m04)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import torch
import torch.nn.functional as F

torch.manual_seed(0)
HP = dict(m04.HPARAMS); HP["device"] = "cuda" if torch.cuda.is_available() else "cpu"
DEV = HP["device"]

emb_path = os.path.join(BASE, "runs", "E3", "nyc", "seed0", "sbert_embeddings_processed.npy")
X = torch.tensor(np.load(emb_path)[:256].astype(np.float32)).to(DEV)
print(f"[setup] device={DEV}, real SBERT batch {tuple(X.shape)} from E3 nyc seed0")

full = m04.DASOM_v2(input_dim=X.shape[1], hparams=HP).to(DEV)
armA = m04.DASOM_v2(input_dim=X.shape[1], hparams=HP, uniform_alpha=True).to(DEV)

# ── V1: config diff ──────────────────────────────────────────────────────────
ATTRS = ["input_dim", "use_denoise", "use_attention", "use_l2norm", "use_kminit",
         "dynamic_gamma", "use_aepretrain", "uniform_alpha", "noise_std", "latent_dim"]
print("\n[V1] config diff (full vs Arm A):")
print(f"  {'attr':<16} {'full':<12} {'armA':<12}")
diffs = []
for a in ATTRS:
    v1, v2 = getattr(full, a), getattr(armA, a)
    mark = "  <-- DIFF" if v1 != v2 else ""
    print(f"  {a:<16} {str(v1):<12} {str(v2):<12}{mark}")
    if v1 != v2:
        diffs.append(a)
print(f"  shared HPARAMS (identical object for both arms): { {k: v for k, v in HP.items() if k != 'device'} }")
print("  optimizer/schedule (both arms, from 04 code): Adam ae_lr=1e-3 / joint_lr=1e-4, "
      "grad_clip max_norm=5.0, T exp-decay t/(E-1), per-batch dynamic gamma*1.0, batch 256")
assert diffs == ["uniform_alpha"], f"V1 FAIL: diffs={diffs}"
n_full = sum(p.numel() for p in full.parameters())
n_armA = sum(p.numel() for p in armA.parameters())
assert n_full == n_armA, f"V1 FAIL: param count differs {n_full} vs {n_armA}"
print(f"  param count identical: {n_full:,}  -> V1 PASS (single diff: uniform_alpha)")

# ── V2: Arm A z_som == x/||x|| ───────────────────────────────────────────────
armA.eval()
with torch.no_grad():
    _, z, z_som, alpha = armA.forward(X)
expected = F.normalize(X, p=2, dim=1)
assert torch.allclose(z_som, expected, atol=1e-6), \
    f"V2 FAIL: max abs diff {(z_som - expected).abs().max().item()}"
assert torch.allclose(alpha, torch.full_like(X, 1.0 / X.shape[1])), "V2 FAIL: alpha not uniform 1/d"
print(f"\n[V2] Arm A z_som ≡ x/||x||₂ (max|Δ|={(z_som - expected).abs().max().item():.2e}), "
      f"alpha ≡ 1/{X.shape[1]}  -> V2 PASS")

# ── V3: L_clu gradient reaches encoder? (Arm A: no; full: yes) ───────────────
def lclu_encoder_gradnorm(model):
    model.train()
    model.zero_grad(set_to_none=True)
    _, _, z_som, _ = model.forward(X)
    L_clu = model.som.clustering_loss(z_som, temperature=10.0)
    L_clu.backward()
    g = 0.0
    for p in model.encoder.parameters():
        if p.grad is not None:
            g += float(p.grad.abs().sum())
    som_g = float(model.som.weights.grad.abs().sum()) if model.som.weights.grad is not None else 0.0
    return g, som_g

gA, somA = lclu_encoder_gradnorm(armA)
gF, somF = lclu_encoder_gradnorm(full)
print(f"\n[V3] L_clu-only backward -> encoder |grad| sum: ArmA={gA:.3e} (SOM {somA:.3e}), "
      f"full={gF:.3e} (SOM {somF:.3e})")
assert gA == 0.0, f"V3 FAIL: Arm A encoder received L_clu gradient ({gA})"
assert somA > 0.0, "V3 FAIL: Arm A SOM weights received no gradient"
assert gF > 0.0, "V3 FAIL (positive control): full-model encoder received no L_clu gradient"
print("  Arm A: encoder grad = 0 (attention was the ONLY L_clu->encoder path), SOM still learns")
print("  Full : encoder grad > 0 (positive control)  -> V3 PASS")

print("\nE9 PREFLIGHT: V1/V2/V3 ALL PASS")
