"""
04_dasom_v2.py
===============
SBERT-DASOM — 수정된 DASOM 구현 (v2)
======================================
Kim et al. (2023) Algorithm 1을 정확히 재현하도록 전면 수정.

v1 대비 핵심 변경사항:
  [FIX-1] Joint Training: L_tot = L_clu + γ * L_rec 를 매 iteration 동시 최적화
          (v1은 AE → SOM 순차 학습이었음)
  [FIX-2] Attention 아키텍처: penultimate layer = input_dim,
          α = softmax(f_{θ\e}(x)), z = α ⊙ x (원본 입력과 element-wise product)
          (v1은 latent space에서 별도 네트워크, 배치 차원 softmax였음)
  [FIX-3] Differentiable SOM: SOM 노드를 nn.Parameter로 등록하여
          L_clu 역전파가 인코더까지 전달됨
  [FIX-4] Temperature schedule: T를 exponential decay로 변경 (10 → 0.01)
          (v1은 linear decay, SOM만 100 epochs)

아키텍처 (Algorithm 1 정확 재현):
  매 iteration:
    1) x̃ = x + N(0, σ²I)                          — 노이즈 추가
    2) x' = g_φ(f_θ(x̃))                           — 재구성
    3) L_rec = ||x - x'||²                          — 재구성 손실
    4) α = softmax(f_{θ\e}(x))                     — 어텐션 (원본 입력)
    5) z = α ⊙ x                                   — 컨텍스트 벡터
    6) χ(z) = argmin_{ij} ||z - m_{ij}||²          — BMU
    7) L_clu = Σ_ij N_T(d(χ(z),ij)) ||z - m_{ij}||² — 클러스터링 손실
    8) L_tot = L_clu + γ * L_rec                    — 총 손실
    9) 모든 파라미터 (θ, φ, {m_{ij}}) 동시 업데이트  — End-to-end

실행:
  # SBERT Full (제안 모델 M6)
  python 04_dasom_v2.py --mode sbert --input_emb sbert_embeddings_processed.npy

  # TF-IDF DASOM (M3, Paper 2 재현)
  python 04_dasom_v2.py --mode tfidf --input_matrix tfidf_matrix.npz

  # Ablation 1: Denoising 제거 (M4)
  python 04_dasom_v2.py --mode sbert --no_denoise

  # Ablation 2: Attention 제거 = DESOM (M5)
  python 04_dasom_v2.py --mode sbert --no_attention
"""

import argparse
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

# cuBLAS deterministic reductions — must be set BEFORE torch/CUDA init.
# cudnn.deterministic alone does NOT cover cuBLAS matmul (Linear layers);
# without this, identical seeds diverge over 3000 epochs (E3 reproducibility).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# ────────────────────────────────────────────────────────────
#  하이퍼파라미터 (Kim et al., 2023 기반 + 서비스 도메인 조정)
# ────────────────────────────────────────────────────────────
HPARAMS = {
    # Denoising Autoencoder
    "noise_std"       : 0.5,          # σ (Gaussian noise std) — Paper 2: 0.5
    "ae_pretrain_epochs": 30,         # AE 사전학습 epochs — Paper 2: 30
    "ae_lr"           : 1e-3,
    "ae_dropout"      : 0.2,
    # Joint Training
    "joint_epochs"    : 3000,         # 전체 joint 학습 epochs — Paper 2: 3000
    "joint_lr"        : 1e-4,         # joint 학습 LR (사전학습보다 낮게)
    "batch_size"      : 256,          # Paper 2: 256
    "gamma"           : 1.5,          # L_rec 가중치 — Paper 2: γ = 1.5
    # SOM
    "som_grid_size"   : (10, 10),     # 10×10 = 100 nodes (Paper 2: 8×8, 확대)
    "T_max"           : 10.0,         # Temperature 최대 — Paper 2 / Forest: 10
    "T_min"           : 0.01,         # Temperature 최소 — Paper 2 / Forest: 0.01
    # 환경
    "random_seed"     : 42,
    "device"          : "cuda" if torch.cuda.is_available() else "cpu",
}


# ════════════════════════════════════════════════════════════
#  [FIX-2] Encoder with Penultimate Layer = input_dim
# ════════════════════════════════════════════════════════════
class DASOMEncoder(nn.Module):
    """
    Kim et al. (2023) 인코더 구조:
      input_dim → hidden1 → hidden2 → input_dim (penultimate) → latent_dim
                                        ↑
                              이 층의 출력 = attention vector α의 원천
    
    f_θ(x)    : 전체 인코더 → latent representation (재구성용)
    f_{θ\e}(x): penultimate까지만 → softmax → attention α
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int,
                 dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        
        # ── 입력 → hidden layers ──
        layers_to_penult = []
        prev = input_dim
        for h in hidden_dims:
            layers_to_penult.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        
        # ── hidden → penultimate (= input_dim) ──
        layers_to_penult.extend([
            nn.Linear(prev, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.Tanh(),        # Tanh로 [-1,1] 범위 제한 → softmax 안정성
        ])
        self.to_penultimate = nn.Sequential(*layers_to_penult)
        
        # ── penultimate → latent (innermost) ──
        self.to_latent = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.Tanh(),
        )
    
    def forward(self, x: torch.Tensor):
        """전체 인코더: x → latent (재구성 경로에 사용)"""
        penult = self.to_penultimate(x)
        latent = self.to_latent(penult)
        return latent
    
    def get_penultimate(self, x: torch.Tensor):
        """penultimate layer 출력 (attention 계산용)"""
        return self.to_penultimate(x)


class DASOMDecoder(nn.Module):
    """디코더: latent_dim → hidden (역순) → input_dim"""
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int,
                 dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, input_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor):
        return self.net(z)


# ════════════════════════════════════════════════════════════
#  [FIX-3] Differentiable SOM
# ════════════════════════════════════════════════════════════
class DifferentiableSOM(nn.Module):
    """
    SOM 노드를 nn.Parameter로 등록하여 L_clu가 인코더까지 역전파.
    
    L_clu = Σ_{i,j} N_T(d(χ(z), ij)) ||z - m_{ij}||²
    
    N_T(d) = exp(-d² / T²)  — Gaussian neighborhood function
    T: temperature (훈련 중 exponential decay)
    """
    def __init__(self, grid_h: int, grid_w: int, input_dim: int,
                 device: str = "cpu", seed: int = 42):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_nodes = grid_h * grid_w
        self.input_dim = input_dim
        
        # SOM 노드 가중치 (learnable parameter)
        torch.manual_seed(seed)
        init_weights = torch.randn(self.n_nodes, input_dim) * 0.1
        self.weights = nn.Parameter(init_weights)
        
        # 노드 격자 좌표 (고정, 이웃 거리 계산용)
        rows = torch.arange(grid_h).float()
        cols = torch.arange(grid_w).float()
        grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
        # 모든 노드 쌍 간 격자 거리 (n_nodes × n_nodes)
        positions = torch.stack([grid_r.flatten(), grid_c.flatten()], dim=1)
        grid_dist = torch.cdist(positions, positions)  # (n_nodes, n_nodes)
        self.register_buffer("grid_dist", grid_dist)
    
    def find_bmu(self, z: torch.Tensor) -> torch.Tensor:
        """BMU 탐색 (non-differentiable, 인덱스 반환용)"""
        dist = torch.cdist(z, self.weights)  # (batch, n_nodes)
        return torch.argmin(dist, dim=1)     # (batch,)
    
    def clustering_loss(self, z: torch.Tensor, temperature: float) -> torch.Tensor:
        """
        L_clu = Σ_{i,j} N_T(d(χ(z), ij)) ||z - m_{ij}||²
        
        [FIX-1] 이 손실이 z에 대해 미분 가능 → 인코더까지 역전파
        """
        batch_size = z.shape[0]
        
        # BMU 찾기 (detach: argmin은 미분 불가이므로 인덱스만 사용)
        with torch.no_grad():
            bmu_idx = self.find_bmu(z)  # (batch,)
        
        # 각 BMU와 모든 노드 간 격자 거리 → neighborhood 가중치
        # grid_dist[bmu_idx]: (batch, n_nodes)
        bmu_grid_dist = self.grid_dist[bmu_idx]  # (batch, n_nodes)
        neighborhood = torch.exp(-(bmu_grid_dist ** 2) / (temperature ** 2))  # N_T
        
        # z와 모든 SOM 노드 간 거리: ||z - m_{ij}||²
        # z: (batch, dim), weights: (n_nodes, dim)
        diff = z.unsqueeze(1) - self.weights.unsqueeze(0)  # (batch, n_nodes, dim)
        sq_dist = (diff ** 2).sum(dim=2)  # (batch, n_nodes)
        
        # L_clu = mean over batch of Σ_j N_T * ||z - m_j||²
        weighted_dist = neighborhood * sq_dist  # (batch, n_nodes)
        loss = weighted_dist.sum(dim=1).mean()  # scalar
        
        return loss
    
    def quantization_error(self, z: torch.Tensor) -> float:
        """QE: BMU까지의 평균 거리"""
        with torch.no_grad():
            bmu_idx = self.find_bmu(z)
            bmu_w = self.weights[bmu_idx]
            return torch.mean(torch.norm(z - bmu_w, dim=1)).item()
    
    def predict(self, z: torch.Tensor) -> np.ndarray:
        """클러스터(BMU) 배정"""
        with torch.no_grad():
            return self.find_bmu(z).cpu().numpy()


# ════════════════════════════════════════════════════════════
#  DASOM v2 통합 클래스
# ════════════════════════════════════════════════════════════
class DASOM_v2(nn.Module):
    """
    DASOM = Denoising AE + Feedforward Attention + SOM (Joint Training)
    
    Kim et al. (2023) Algorithm 1 정확 재현.
    """
    def __init__(
        self,
        input_dim    : int,
        hparams      : dict,
        use_denoise  : bool = True,    # False → Ablation 1 (M4)
        use_attention: bool = True,    # False → Ablation 2 / DESOM (M5)
        use_l2norm   : bool = True,    # False → E4 ablation (−L2 normalization)
        use_kminit   : bool = True,    # False → E4 ablation (−K-means SOM init)
        dynamic_gamma: bool = True,    # False → E4 ablation (fixed γ)
        use_aepretrain: bool = True,   # False → E4 ablation (−AE pretraining)
        uniform_alpha: bool = False,   # True → E9 arm: α ≡ 1/d (same architecture, attention neutralized;
                                       #        constant α also cuts the ONLY L_clu→encoder gradient path)
    ):
        super().__init__()
        self.input_dim     = input_dim
        self.hparams       = hparams
        self.use_denoise   = use_denoise
        self.use_attention = use_attention
        self.use_l2norm    = use_l2norm
        self.use_kminit    = use_kminit
        self.dynamic_gamma = dynamic_gamma
        self.use_aepretrain = use_aepretrain
        self.uniform_alpha = uniform_alpha
        self.device        = hparams["device"]
        
        # ── Hidden layer 차원 결정 ──
        # SBERT(384d): 384 → 256 → 128 → 384(penult) → 128(latent)
        # TF-IDF(5000d): 5000 → 1024 → 512 → 5000(penult) → 128(latent)
        if input_dim <= 512:
            hidden_dims = [256, 128]
            latent_dim = 64
        else:
            hidden_dims = [1024, 512]
            latent_dim = 128
        
        self.latent_dim = latent_dim
        
        # ── Encoder (penultimate = input_dim) ──
        self.encoder = DASOMEncoder(
            input_dim=input_dim, hidden_dims=hidden_dims,
            latent_dim=latent_dim, dropout=hparams["ae_dropout"]
        )
        
        # ── Decoder ──
        self.decoder = DASOMDecoder(
            input_dim=input_dim, hidden_dims=hidden_dims,
            latent_dim=latent_dim, dropout=hparams["ae_dropout"]
        )
        
        # ── SOM (differentiable) ──
        # SOM 입력 차원 = input_dim (context vector z = α ⊙ x ∈ ℝ^{input_dim})
        g = hparams["som_grid_size"]
        self.som = DifferentiableSOM(
            grid_h=g[0], grid_w=g[1],
            input_dim=input_dim,   # ← 핵심: latent_dim이 아닌 input_dim
            device=hparams["device"],
            seed=hparams["random_seed"],
        )
        
        self.noise_std = hparams["noise_std"] if use_denoise else 0.0
    
    def add_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Gaussian noise 추가 (학습 시에만)"""
        if self.training and self.noise_std > 0:
            return x + torch.randn_like(x) * self.noise_std
        return x
    
    def forward(self, x: torch.Tensor):
        """
        Algorithm 1의 한 iteration:
        
        Returns:
            x_recon : 재구성 (L_rec 계산용)
            z       : context vector (L_clu 계산용, SOM 입력)
            alpha   : attention weights (XAI용)
        """
        # ── Step 1: 노이즈 추가 & 재구성 ──
        x_noisy = self.add_noise(x)
        latent = self.encoder(x_noisy)      # f_θ(x̃) → latent
        x_recon = self.decoder(latent)       # g_φ(f_θ(x̃)) → x'
        
        # ── Step 2: Attention (원본 x 사용, Algorithm 1 Line 5) ──
        if self.use_attention:
            if self.uniform_alpha:                     # E9: fixed uniform α = 1/d (no encoder dependence)
                alpha = torch.full_like(x, 1.0 / self.input_dim)
            else:
                penult = self.encoder.get_penultimate(x)  # f_{θ\e}(x) — 원본!
                alpha = torch.softmax(penult, dim=1)       # (batch, input_dim)
            z = alpha * x                              # z = α ⊙ x
        else:
            z = self.encoder(x)   # 노이즈 없는 clean forward
            alpha = torch.ones_like(x)  # dummy

        # ── [FIX-5] L2 정규화: SOM 입력 스케일 보정 ──
        # softmax(384d) → α≈1/384 → ||z||≈0.003 → SOM 노드 붕괴 방지
        z_som = F.normalize(z, p=2, dim=1) if self.use_l2norm else z

        return x_recon, z, z_som, alpha
    
    # ════════════════════════════════════════════════════════
    #  Phase 1: AE 사전학습 (Paper 2: 30 epochs)
    # ════════════════════════════════════════════════════════
    def pretrain_ae(self, X: torch.Tensor):
        """재구성 손실만으로 AE 파라미터 초기화"""
        print(f"\n  [Phase 1] AE 사전학습 ({self.hparams['ae_pretrain_epochs']} epochs)")
        print(f"    Denoising: {'ON (σ={})'.format(self.noise_std) if self.use_denoise else 'OFF'}")
        
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.hparams["batch_size"],
                           shuffle=True, drop_last=False,
                           generator=torch.Generator().manual_seed(self.hparams["random_seed"]))

        # AE 파라미터만 학습 (SOM 제외)
        ae_params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.Adam(ae_params, lr=self.hparams["ae_lr"])
        criterion = nn.MSELoss()
        
        self.train()
        for epoch in tqdm(range(self.hparams["ae_pretrain_epochs"]),
                         desc="  AE 사전학습", ncols=80):
            total_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                x_noisy = self.add_noise(batch)
                latent = self.encoder(x_noisy)
                x_recon = self.decoder(latent)
                loss = criterion(x_recon, batch)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)
            
            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(X)
                tqdm.write(f"    Epoch {epoch+1:3d} | L_rec = {avg:.6f}")
        
        self.eval()
    
    # ════════════════════════════════════════════════════════
    #  [FIX-1] Phase 2: Joint Training (Algorithm 1)
    # ════════════════════════════════════════════════════════
    def joint_train(self, X: torch.Tensor):
        """
        L_tot = L_clu + γ * L_rec 를 동시 최적화.
        모든 파라미터 (encoder, decoder, SOM nodes) 동시 업데이트.
        Temperature T는 exponential decay.
        """
        n_epochs = self.hparams["joint_epochs"]
        gamma = self.hparams["gamma"]
        T_max = self.hparams["T_max"]
        T_min = self.hparams["T_min"]
        
        print(f"\n  [Phase 2] Joint Training ({n_epochs} epochs)")
        print(f"    γ_target (rec weight) : {gamma}")
        print(f"    Loss balancing: Dynamic γ (L_clu/L_rec × γ_target)")
        print(f"    T: {T_max} → {T_min} (exponential decay)")
        print(f"    Attention: {'ON' if self.use_attention else 'OFF (DESOM mode)'}")
        
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.hparams["batch_size"],
                           shuffle=True, drop_last=False,
                           generator=torch.Generator().manual_seed(self.hparams["random_seed"]))

        # 모든 파라미터 동시 학습 (encoder + decoder + SOM nodes)
        optimizer = optim.Adam(self.parameters(), lr=self.hparams["joint_lr"])
        criterion_rec = nn.MSELoss()
        
        # [FIX-6] SOM 노드 초기화: K-means로 다양한 시작점 보장
        if self.use_kminit:
            self.eval()
            with torch.no_grad():
                # 전체 데이터의 z_som 계산
                z_all_list = []
                init_loader = DataLoader(TensorDataset(X), batch_size=self.hparams["batch_size"], shuffle=False)
                for (batch,) in init_loader:
                    batch = batch.to(self.device)
                    _, _, z_som_batch, _ = self.forward(batch)
                    z_all_list.append(z_som_batch.cpu())
                z_all_np = torch.cat(z_all_list, dim=0).numpy()

                # K-means로 n_nodes개 클러스터 중심 → SOM 초기 가중치
                print(f"    SOM 초기화: K-means ({self.som.n_nodes} clusters)...")
                km = KMeans(n_clusters=self.som.n_nodes, random_state=self.hparams["random_seed"],
                            n_init=10, max_iter=300)
                km.fit(z_all_np)
                centers = torch.tensor(km.cluster_centers_, dtype=torch.float32).to(self.device)
                self.som.weights.data = centers
        else:
            print("    SOM 초기화: random (ablation: no K-means init)")

        self.train()
        history = {"L_tot": [], "L_rec": [], "L_clu": [], "T": [], "QE": [],
                   "gamma_dynamic": []}

        for epoch in tqdm(range(n_epochs), desc="  Joint 학습", ncols=80):
            # ── Temperature schedule (exponential decay) ──
            # T(t) = T_max * (T_min / T_max) ^ (t / (n_epochs - 1))
            progress = epoch / max(n_epochs - 1, 1)
            T = T_max * ((T_min / T_max) ** progress)

            epoch_rec = 0.0
            epoch_clu = 0.0
            epoch_tot = 0.0
            epoch_gamma = 0.0
            n_samples = 0

            for (batch,) in loader:
                batch = batch.to(self.device)
                bs = len(batch)

                # ── Forward (Algorithm 1, Lines 3-5) ──
                x_recon, z, z_som, alpha = self.forward(batch)

                # ── Losses (Algorithm 1, Lines 4,7) ──
                L_rec = criterion_rec(x_recon, batch)
                L_clu = self.som.clustering_loss(z_som, temperature=T)

                # ── [FIX-7] Dynamic Gamma: Loss 스케일 균형 ──
                # L_clu >> L_rec (38,000:1) → AE 학습 불가 해결
                # gamma_dynamic = (L_clu / L_rec) × gamma_target
                # → L_rec 기여도를 gamma_target 비율로 보장
                with torch.no_grad():
                    if self.dynamic_gamma:
                        gamma_dynamic = (L_clu.detach() / (L_rec.detach() + 1e-8)) * gamma
                    else:                       # E4 ablation: fixed γ
                        gamma_dynamic = torch.tensor(float(gamma), device=L_clu.device)
                L_tot = L_clu + gamma_dynamic * L_rec

                # ── Backward (Algorithm 1, Line 8) ──
                optimizer.zero_grad()
                L_tot.backward()

                # Gradient clipping (안정성)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()

                epoch_rec += L_rec.item() * bs
                epoch_clu += L_clu.item() * bs
                epoch_tot += L_tot.item() * bs
                epoch_gamma += gamma_dynamic.item() * bs
                n_samples += bs

            # ── 로깅 ──
            avg_rec = epoch_rec / n_samples
            avg_clu = epoch_clu / n_samples
            avg_tot = epoch_tot / n_samples
            avg_gamma = epoch_gamma / n_samples
            history["L_tot"].append(avg_tot)
            history["L_rec"].append(avg_rec)
            history["L_clu"].append(avg_clu)
            history["T"].append(T)
            history["gamma_dynamic"].append(avg_gamma)

            # 주기적 QE 계산
            if (epoch + 1) % 100 == 0 or epoch == n_epochs - 1:
                self.eval()
                with torch.no_grad():
                    _, _, z_som_all, _ = self.forward(X.to(self.device))
                    qe = self.som.quantization_error(z_som_all)
                history["QE"].append(qe)
                n_active = len(np.unique(self.som.predict(z_som_all)))
                tqdm.write(
                    f"    Epoch {epoch+1:4d} | L_tot={avg_tot:.4f} "
                    f"L_rec={avg_rec:.6f} L_clu={avg_clu:.4f} "
                    f"T={T:.4f} QE={qe:.4f} Active={n_active} "
                    f"γ_dyn={avg_gamma:.1f}"
                )
                self.train()
        
        self.eval()
        return history
    
    # ════════════════════════════════════════════════════════
    #  전체 학습 파이프라인
    # ════════════════════════════════════════════════════════
    def fit(self, X: torch.Tensor):
        """Phase 1 (AE 사전학습) → Phase 2 (Joint Training)"""
        # Phase 1: AE 사전학습
        if self.use_aepretrain:
            self.pretrain_ae(X)
        else:
            print("\n  [Phase 1] SKIPPED (ablation: no AE pretraining)")
        
        # Phase 2: Joint Training (Algorithm 1)
        history = self.joint_train(X)
        
        # ── 최종 결과 추출 ──
        print("\n  [결과 추출]")
        self.eval()
        with torch.no_grad():
            X_dev = X.to(self.device)
            _, z_final, z_som_final, alpha_final = self.forward(X_dev)

            cluster_labels = self.som.predict(z_som_final)
            qe = self.som.quantization_error(z_som_final)
            n_active = len(np.unique(cluster_labels))

        self.cluster_labels = cluster_labels
        self.attention_weights = alpha_final.cpu().numpy()
        self.context_vectors = z_som_final.cpu().numpy()
        self.training_history = history
        
        print(f"    Quantization Error : {qe:.6f}")
        print(f"    활성 노드 수       : {n_active}/{self.som.n_nodes}")
        
        return self
    
    # ════════════════════════════════════════════════════════
    #  저장
    # ════════════════════════════════════════════════════════
    def save(self, prefix: str):
        np.save(f"{prefix}_cluster_labels.npy", self.cluster_labels)
        np.save(f"{prefix}_attention_weights.npy", self.attention_weights)
        np.save(f"{prefix}_context_vectors.npy", self.context_vectors)
        torch.save(self.state_dict(), f"{prefix}_model.pt")
        
        # Training history
        import json
        with open(f"{prefix}_history.json", "w") as f:
            json.dump({k: [float(v) for v in vs] 
                      for k, vs in self.training_history.items()}, f)
        
        print(f"  [OK] Saved: {prefix}_*.npy, {prefix}_model.pt, {prefix}_history.json")


# ════════════════════════════════════════════════════════════
#  DESOM 변형 (Ablation 2: Attention 제거)
# ════════════════════════════════════════════════════════════
class DESOM_v2(nn.Module):
    """
    Attention 없는 DASOM = DESOM (Forest et al., 2019).
    AE latent → 직접 SOM 입력.
    SOM input_dim = latent_dim (input_dim이 아님).
    """
    def __init__(self, input_dim: int, hparams: dict, use_denoise: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.hparams = hparams
        self.device = hparams["device"]
        self.use_denoise = use_denoise
        self.noise_std = hparams["noise_std"] if use_denoise else 0.0
        
        if input_dim <= 512:
            hidden_dims = [256, 128]
            latent_dim = 64
        else:
            hidden_dims = [1024, 512]
            latent_dim = 128
        self.latent_dim = latent_dim
        
        # 간단한 AE (penultimate 불필요)
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([
                nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                nn.Dropout(hparams["ae_dropout"]),
            ])
            prev = h
        enc_layers.extend([nn.Linear(prev, latent_dim), nn.Tanh()])
        self.encoder = nn.Sequential(*enc_layers)
        
        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.extend([
                nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                nn.Dropout(hparams["ae_dropout"]),
            ])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)
        
        g = hparams["som_grid_size"]
        self.som = DifferentiableSOM(
            grid_h=g[0], grid_w=g[1],
            input_dim=latent_dim,   # ← DESOM: latent space에서 SOM
            device=hparams["device"],
            seed=hparams["random_seed"],
        )
    
    def add_noise(self, x):
        if self.training and self.noise_std > 0:
            return x + torch.randn_like(x) * self.noise_std
        return x
    
    def forward(self, x):
        x_noisy = self.add_noise(x)
        z = self.encoder(x_noisy)
        x_recon = self.decoder(z)
        z_clean = self.encoder(x)  # SOM에는 clean latent 사용
        z_som = F.normalize(z_clean, p=2, dim=1)  # [FIX-5] L2 정규화
        return x_recon, z_clean, z_som, torch.ones(x.shape[0], self.latent_dim, device=x.device)
    
    def pretrain_ae(self, X):
        print(f"\n  [Phase 1] AE 사전학습 (DESOM mode)")
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.hparams["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(self.hparams["random_seed"]))
        optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.hparams["ae_lr"]
        )
        criterion = nn.MSELoss()
        self.train()
        for epoch in tqdm(range(self.hparams["ae_pretrain_epochs"]),
                         desc="  AE 사전학습", ncols=80):
            for (batch,) in loader:
                batch = batch.to(self.device)
                x_noisy = self.add_noise(batch)
                z = self.encoder(x_noisy)
                x_recon = self.decoder(z)
                loss = criterion(x_recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.eval()
    
    def joint_train(self, X):
        n_epochs = self.hparams["joint_epochs"]
        gamma = self.hparams["gamma"]
        T_max, T_min = self.hparams["T_max"], self.hparams["T_min"]
        print(f"\n  [Phase 2] Joint Training (DESOM, {n_epochs} epochs)")

        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.hparams["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(self.hparams["random_seed"]))
        optimizer = optim.Adam(self.parameters(), lr=self.hparams["joint_lr"])
        criterion_rec = nn.MSELoss()
        
        # [FIX-6] SOM 초기화: K-means
        self.eval()
        with torch.no_grad():
            z_all_list = []
            init_loader = DataLoader(TensorDataset(X), batch_size=self.hparams["batch_size"], shuffle=False)
            for (batch,) in init_loader:
                batch = batch.to(self.device)
                _, _, z_som_batch, _ = self.forward(batch)
                z_all_list.append(z_som_batch.cpu())
            z_all_np = torch.cat(z_all_list, dim=0).numpy()
            print(f"    SOM 초기화: K-means ({self.som.n_nodes} clusters)...")
            km = KMeans(n_clusters=self.som.n_nodes, random_state=self.hparams["random_seed"],
                        n_init=10, max_iter=300)
            km.fit(z_all_np)
            self.som.weights.data = torch.tensor(km.cluster_centers_, dtype=torch.float32).to(self.device)

        self.train()
        history = {"L_tot": [], "L_rec": [], "L_clu": [], "T": [],
                   "gamma_dynamic": []}
        for epoch in tqdm(range(n_epochs), desc="  Joint 학습", ncols=80):
            progress = epoch / max(n_epochs - 1, 1)
            T = T_max * ((T_min / T_max) ** progress)
            e_rec, e_clu, e_tot, e_gam, n = 0., 0., 0., 0., 0
            for (batch,) in loader:
                batch = batch.to(self.device)
                x_recon, z, z_som, _ = self.forward(batch)
                L_rec = criterion_rec(x_recon, batch)
                L_clu = self.som.clustering_loss(z_som, T)
                # [FIX-7] Dynamic Gamma
                with torch.no_grad():
                    gamma_dynamic = (L_clu.detach() / (L_rec.detach() + 1e-8)) * gamma
                L_tot = L_clu + gamma_dynamic * L_rec
                optimizer.zero_grad()
                L_tot.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
                optimizer.step()
                bs = len(batch)
                e_rec += L_rec.item()*bs; e_clu += L_clu.item()*bs
                e_tot += L_tot.item()*bs; e_gam += gamma_dynamic.item()*bs; n += bs
            history["L_tot"].append(e_tot/n)
            history["L_rec"].append(e_rec/n)
            history["L_clu"].append(e_clu/n)
            history["T"].append(T)
            history["gamma_dynamic"].append(e_gam/n)
            if (epoch+1) % 100 == 0:
                tqdm.write(f"    Epoch {epoch+1:4d} | L_rec={e_rec/n:.6f} L_clu={e_clu/n:.4f} T={T:.4f} γ_dyn={e_gam/n:.1f}")
        self.eval()
        return history
    
    def fit(self, X):
        self.pretrain_ae(X)
        history = self.joint_train(X)
        self.eval()
        with torch.no_grad():
            _, z, z_som, _ = self.forward(X.to(self.device))
            self.cluster_labels = self.som.predict(z_som)
            self.attention_weights = np.ones((len(X), self.latent_dim))
            self.context_vectors = z_som.cpu().numpy()
            self.training_history = history
            n_active = len(np.unique(self.cluster_labels))
            qe = self.som.quantization_error(z_som)
        print(f"    QE={qe:.6f}, Active={n_active}/{self.som.n_nodes}")
        return self
    
    def save(self, prefix):
        np.save(f"{prefix}_cluster_labels.npy", self.cluster_labels)
        np.save(f"{prefix}_attention_weights.npy", self.attention_weights)
        np.save(f"{prefix}_context_vectors.npy", self.context_vectors)
        torch.save(self.state_dict(), f"{prefix}_model.pt")
        print(f"  [OK] Saved: {prefix}_*")


# ════════════════════════════════════════════════════════════
#  입력 데이터 로드
# ════════════════════════════════════════════════════════════
def load_input(mode: str, args):
    if mode == "tfidf":
        mat = sp.load_npz(args.input_matrix)
        X_np = mat.toarray().astype(np.float32)
    else:
        X_np = np.load(args.input_emb).astype(np.float32)
    print(f"  입력 shape: {X_np.shape}")
    return torch.tensor(X_np), X_np.shape[1]


# ════════════════════════════════════════════════════════════
#  main
# ════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tfidf", "sbert"], default="sbert")
    parser.add_argument("--input_matrix", default="tfidf_matrix.npz")
    parser.add_argument("--input_emb", default="sbert_embeddings_processed.npy")
    parser.add_argument("--meta", default="hotel_preprocessed.csv")
    # Ablation
    parser.add_argument("--no_denoise", action="store_true")
    parser.add_argument("--no_attention", action="store_true")
    # E4 component ablations (one at a time; DASOM_v2 path only)
    parser.add_argument("--uniform_alpha", action="store_true",
                        help="E9: fix alpha to uniform 1/d (same architecture, attention neutralized)")
    parser.add_argument("--no_l2norm", action="store_true", help="E4: remove L2 norm of context vector")
    parser.add_argument("--no_kminit", action="store_true", help="E4: random SOM init instead of K-means")
    parser.add_argument("--fixed_gamma", action="store_true", help="E4: fixed gamma instead of dynamic")
    parser.add_argument("--no_aepretrain", action="store_true", help="E4: skip AE pretraining")
    # Hyperparameter overrides
    parser.add_argument("--joint_epochs", type=int, default=HPARAMS["joint_epochs"])
    parser.add_argument("--som_size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=HPARAMS["gamma"])
    parser.add_argument("--seed", type=int, default=HPARAMS["random_seed"],
                        help="random seed: encoder/decoder init, DataLoader shuffle, SOM init, K-means init")
    args = parser.parse_args()

    HPARAMS["joint_epochs"] = args.joint_epochs
    HPARAMS["som_grid_size"] = (args.som_size, args.som_size)
    HPARAMS["gamma"] = args.gamma
    HPARAMS["random_seed"] = args.seed

    # [E3 reproducibility] seed every RNG + lock cuDNN so identical seeds give identical runs
    import random as _random
    _random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    
    assert not (args.no_attention and args.uniform_alpha), \
        "--uniform_alpha is the same-architecture E9 arm; it cannot combine with --no_attention (DESOM)"

    # 출력 접두사
    parts = [args.mode]
    if args.no_denoise:   parts.append("noDenoise")
    if args.no_attention: parts.append("noAttn")
    if args.uniform_alpha: parts.append("uniAlpha")
    if args.no_l2norm:    parts.append("noL2")
    if args.no_kminit:    parts.append("noKMinit")
    if args.fixed_gamma:  parts.append("fixedG")
    if args.no_aepretrain: parts.append("noAEpre")
    prefix = "dasom_" + "_".join(parts)

    tag = []
    if args.no_denoise:   tag.append("Ablation1: Denoising OFF")
    if args.no_attention: tag.append("Ablation2: Attention OFF (DESOM)")
    if args.uniform_alpha: tag.append("E9: uniform alpha (attention neutralized, same arch)")
    if args.no_l2norm:    tag.append("E4: L2 norm OFF")
    if args.no_kminit:    tag.append("E4: K-means init OFF")
    if args.fixed_gamma:  tag.append("E4: fixed gamma")
    if args.no_aepretrain: tag.append("E4: AE pretrain OFF")
    tag_str = " | ".join(tag) if tag else "Full DASOM v2"
    
    t0 = time.time()
    print("=" * 65)
    print(f"DASOM v2  [{tag_str}]")
    print(f"  입력: {args.mode.upper()} | Joint Training: ON")
    print("=" * 65)
    
    device = HPARAMS["device"]
    print(f"\n[환경] Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # ── 입력 로드 ──
    print("\n[입력 로드]")
    X, input_dim = load_input(args.mode, args)
    
    # ── 메타데이터 ──
    df = pd.read_csv(args.meta, encoding="utf-8")
    print(f"  메타데이터: {len(df):,}건")
    
    # ── 모델 생성 & 학습 ──
    if args.no_attention:
        # DESOM (Attention 제거)
        model = DESOM_v2(
            input_dim=input_dim, hparams=HPARAMS,
            use_denoise=not args.no_denoise,
        ).to(device)
    else:
        # DASOM (Full 또는 Ablation 1)
        model = DASOM_v2(
            input_dim=input_dim, hparams=HPARAMS,
            use_denoise=not args.no_denoise,
            use_attention=True,
            use_l2norm=not args.no_l2norm,
            use_kminit=not args.no_kminit,
            dynamic_gamma=not args.fixed_gamma,
            use_aepretrain=not args.no_aepretrain,
            uniform_alpha=args.uniform_alpha,
        ).to(device)
    
    print(f"\n[모델 구조]")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터: {total_params:,}")
    
    model.fit(X)
    
    # ── 결과 저장 ──
    print(f"\n[결과 저장] prefix: {prefix}")
    model.save(prefix)
    
    df["cluster"] = model.cluster_labels
    df.to_csv(f"{prefix}_result.csv", index=False, encoding="utf-8")
    print(f"  [OK] Result: {prefix}_result.csv")
    
    config_out = {
        "version"       : "v2 (joint training)",
        "mode"          : args.mode,
        "ablation"      : tag_str,
        "input_dim"     : int(input_dim),
        "joint_epochs"  : HPARAMS["joint_epochs"],
        "gamma"         : HPARAMS["gamma"],
        "noise_std"     : HPARAMS["noise_std"] if not args.no_denoise else 0,
        "uniform_alpha" : bool(args.uniform_alpha),
        "som_grid"      : list(HPARAMS["som_grid_size"]),
        "T_range"       : [HPARAMS["T_max"], HPARAMS["T_min"]],
        "n_active_nodes": int(len(np.unique(model.cluster_labels))),
        "elapsed_sec"   : round(time.time() - t0, 1),
    }
    with open(f"{prefix}_config.json", "w") as f:
        json.dump(config_out, f, indent=2)
    
    print(f"\n[TIME] Total: {time.time()-t0:.1f}s")
    print("\n다음 단계:")
    print(f"  python 05_evaluation_v2.py --result {prefix}_result.csv \\")
    print(f"         --attn {prefix}_attention_weights.npy \\")
    print(f"         --input_emb sbert_embeddings_processed.npy")


if __name__ == "__main__":
    main()
