"""
Compact Neural Covariance Estimator for GMV portfolio construction.

Replicates the architecture described in the paper:
  - LagTransformLayer         : 5-parameter non-linear return transform
  - SpectrumCleanerBiGRU      : BiGRU eigenvalue cleaning (2145 params)
  - SharedInverseVolMLP       : shared per-asset inverse vol MLP (25 params)
  - CompactNeuralCovEstimator : assembles Σ^{-1}_{NN} from the above (2175 params)

Training target: global minimum-variance (GMV) portfolio realized variance.
"""

from __future__ import annotations

import math
import os
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. LagTransformLayer
# ---------------------------------------------------------------------------

class LagTransformLayer(nn.Module):
    """Non-linear lag transform with power-law amplitude and tanh saturation.

    For each time step τ = 1,...,T (T = Δt_in) and asset i:

        α_τ = θ1 · τ^{-θ2}                     (power-law amplitude decay)
        β_τ = θ3 − θ4 · exp(−θ5 · τ)           (saturation threshold)
        r̃_{τ,i} = (α_τ / β_τ) · tanh(β_τ · r_{τ,i})

    The ratio α/β · tanh(β · r) behaves like r for small |r| and saturates
    to ±α/β for large |r|, providing outlier-robust return compression.

    Trainable parameters: 5 (θ1..θ5).
    """

    def __init__(self) -> None:
        super().__init__()
        # Initialised as specified in the paper
        self.theta1 = nn.Parameter(torch.tensor(1.0))
        self.theta2 = nn.Parameter(torch.tensor(0.5))
        self.theta3 = nn.Parameter(torch.tensor(1.0))
        self.theta4 = nn.Parameter(torch.tensor(0.5))
        self.theta5 = nn.Parameter(torch.tensor(0.1))

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        """Apply lag transform to a return matrix.

        Args:
            R: (T, n) raw log-return matrix, T = Δt_in, n = number of assets.

        Returns:
            R_tilde: (T, n) transformed return matrix.
        """
        T, _n = R.shape
        tau = torch.arange(1, T + 1, dtype=R.dtype, device=R.device)  # (T,)

        # Power-law amplitude: α_τ = θ1 · τ^{-θ2}
        alpha = self.theta1 * tau.pow(-self.theta2)           # (T,)

        # Saturation threshold: β_τ = θ3 − θ4 · exp(−θ5 · τ)
        beta = self.theta3 - self.theta4 * torch.exp(-self.theta5 * tau)  # (T,)
        # Clamp β away from zero to prevent division by zero during training
        beta = beta.clamp(min=1e-6)

        # Broadcast over the asset dimension: (T,) → (T, 1)
        alpha = alpha.unsqueeze(1)
        beta = beta.unsqueeze(1)

        # Element-wise saturating transform
        R_tilde = (alpha / beta) * torch.tanh(beta * R)       # (T, n)
        return R_tilde


# ---------------------------------------------------------------------------
# 2. SpectrumCleanerBiGRU
# ---------------------------------------------------------------------------

class SpectrumCleanerBiGRU(nn.Module):
    """BiGRU-based eigenvalue cleaning for the sample correlation spectrum.

    Processes the sequence of eigenvalue-based features (one per eigenvalue rank,
    in ascending order) through a bidirectional GRU to incorporate both local and
    global spectral context before mapping to cleaned inverse eigenvalues.

    Architecture:
        BiGRU  : input_size=4, hidden_size=16, bidirectional=True → dim 32
        Head   : Linear(32, 1)  [bias serves as the scalar shift ω]
        Output : softplus(y_i)  — strictly positive inverse eigenvalues

    Parameter count:
        BiGRU  : 2 × 3 × (16·4 + 16·16 + 16 + 16) = 2 × 1056 = 2112
        Linear : 32 + 1 = 33
        Total  : 2145
    """

    def __init__(self) -> None:
        super().__init__()
        self.bigru = nn.GRU(
            input_size=4,
            hidden_size=16,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # Affine head; the bias acts as the scalar ω in softplus(Wh + ω)
        self.head = nn.Linear(32, 1)

    def forward(
        self,
        eigenvalues: torch.Tensor,
        n: int,
        delta_t_in: int,
    ) -> torch.Tensor:
        """Clean the eigenvalue spectrum and return inverse eigenvalues.

        Args:
            eigenvalues: (n,) ascending eigenvalues from torch.linalg.eigh.
            n:           Number of assets (sequence length for the GRU).
            delta_t_in:  Input window length Δt_in.

        Returns:
            inv_eigs: (n,) cleaned, strictly positive inverse eigenvalues.
        """
        q = n / delta_t_in  # concentration ratio

        # Feature vector for each eigenvalue rank i:
        # x_i = [λ_i, q, sqrt(n), sqrt(Δt_in)]
        feats = torch.stack(
            [
                eigenvalues,
                eigenvalues.new_full((n,), q),
                eigenvalues.new_full((n,), math.sqrt(n)),
                eigenvalues.new_full((n,), math.sqrt(delta_t_in)),
            ],
            dim=1,
        )  # (n, 4)

        # BiGRU expects (batch, seq_len, input_size) with batch_first=True
        h, _ = self.bigru(feats.unsqueeze(0))  # (1, n, 32)
        h = h.squeeze(0)                        # (n, 32)

        # Affine projection + shift ω (absorbed into Linear bias)
        y = self.head(h).squeeze(-1)            # (n,)

        # Softplus guarantees λ^{-1}_{i,NN} > 0
        return F.softplus(y)                    # (n,)


# ---------------------------------------------------------------------------
# 3. SharedInverseVolMLP
# ---------------------------------------------------------------------------

class SharedInverseVolMLP(nn.Module):
    """Shared MLP mapping per-asset sample std → positive inverse volatility.

    The same weights are applied to every asset (shared across assets), so
    the network learns a universal σ̃ → σ^{-1} mapping.

    Architecture:
        Linear(1, 8) → LeakyReLU(0.01) → Linear(8, 1) → Softplus

    Parameter count:
        Linear(1, 8) : 1·8 + 8 = 16
        Linear(8, 1) : 8·1 + 1 = 9
        Total         : 25
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 8),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(8, 1),
            nn.Softplus(),
        )

    def forward(self, sigma_tilde: torch.Tensor) -> torch.Tensor:
        """Estimate per-asset inverse volatility.

        Args:
            sigma_tilde: (n,) sample std of transformed returns per asset.

        Returns:
            inv_sigma: (n,) strictly positive inverse volatility estimates.
        """
        # Process all n assets in a single batched forward pass
        x = sigma_tilde.unsqueeze(1)   # (n, 1)
        return self.net(x).squeeze(1)  # (n,)


# ---------------------------------------------------------------------------
# 4. CompactNeuralCovEstimator
# ---------------------------------------------------------------------------

class CompactNeuralCovEstimator(nn.Module):
    """Full neural inverse covariance estimator.

    Combines LagTransformLayer, SpectrumCleanerBiGRU, and SharedInverseVolMLP
    to produce the estimated inverse covariance matrix:

        Σ^{-1}_{NN} = D^{-1}_{NN} @ C^{-1}_{NN} @ D^{-1}_{NN}

    where C^{-1}_{NN} = Q diag(λ^{-1}_{NN}) Q^T (eigenvalue-cleaned inverse
    correlation) and D^{-1}_{NN} = diag(σ^{-1}_{NN}) (MLP inverse vol).

    Total trainable parameters: 5 + 2112 + 33 + 25 = 2175.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lag_transform = LagTransformLayer()       # 5 params
        self.spectrum_cleaner = SpectrumCleanerBiGRU() # 2145 params
        self.inv_vol_mlp = SharedInverseVolMLP()       # 25 params

    def forward(
        self,
        R: torch.Tensor,
        delta_t_in: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Estimate the inverse covariance matrix for a single asset universe.

        Args:
            R:          (T, n) log-return matrix, T must equal delta_t_in.
            delta_t_in: Input window length Δt_in (controls GRU feature scaling).

        Returns:
            Sigma_inv_NN : (n, n) estimated inverse covariance matrix.
            C_inv_NN     : (n, n) cleaned inverse correlation matrix.
            D_inv_NN     : (n, n) diagonal inverse volatility matrix.
            eigenvalues  : (n,)   raw ascending eigenvalues of C.
            eigenvectors : (n, n) corresponding eigenvectors (columns).
            sigma_inv    : (n,)   per-asset inverse volatility from MLP.
        """
        T, n = R.shape

        # --- Step a: non-linear lag transform ---
        R_tilde = self.lag_transform(R)  # (T, n)

        # --- Step b: per-asset population std of transformed returns ---
        # unbiased=False → divide by T (paper uses 1/T convention)
        sigma_tilde = R_tilde.std(dim=0, unbiased=False)  # (n,)
        sigma_safe = sigma_tilde.clamp(min=1e-8)           # guard zero-vol assets

        # --- Step c: build sample correlation matrix ---
        R_centered = R_tilde - R_tilde.mean(dim=0, keepdim=True)  # (T, n)
        R_norm = R_centered / sigma_safe.unsqueeze(0)             # (T, n)
        C = (R_norm.T @ R_norm) / T                               # (n, n)

        # --- Step d: eigen-decompose C = Q Λ Q^T (ascending order) ---
        eigenvalues, eigenvectors = torch.linalg.eigh(C)  # (n,), (n, n)

        # --- Steps e–g: clean eigenvalues via BiGRU ---
        inv_eigs = self.spectrum_cleaner(eigenvalues, n, delta_t_in)  # (n,)

        # --- Step h: cleaned inverse correlation matrix ---
        # C^{-1}_{NN} = Q diag(λ^{-1}_{NN}) Q^T
        C_inv_NN = eigenvectors @ torch.diag(inv_eigs) @ eigenvectors.T  # (n, n)

        # --- Step i: per-asset inverse volatility from shared MLP ---
        sigma_inv = self.inv_vol_mlp(sigma_tilde)  # (n,)

        # --- Step j: diagonal inverse volatility matrix D^{-1}_{NN} ---
        D_inv_NN = torch.diag(sigma_inv)  # (n, n)

        # --- Step k: full inverse covariance ---
        # Σ^{-1}_{NN} = D^{-1}_{NN} C^{-1}_{NN} D^{-1}_{NN}
        Sigma_inv_NN = D_inv_NN @ C_inv_NN @ D_inv_NN  # (n, n)

        return Sigma_inv_NN, C_inv_NN, D_inv_NN, eigenvalues, eigenvectors, sigma_inv


# ---------------------------------------------------------------------------
# 5. Loss function
# ---------------------------------------------------------------------------

def gmv_loss(
    Sigma_inv_NN: torch.Tensor,
    R_out: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """GMV portfolio loss: L = n · w^T Σ_out w.

    The GMV weights are derived analytically from the estimated inverse
    covariance, and the loss measures their realized variance on out-of-sample
    returns — scaled by n so the loss is dimensionless across different n.

    Args:
        Sigma_inv_NN: (n, n) estimated inverse covariance (from model forward).
        R_out:        (delta_t_out, n) realized out-of-sample return matrix.
        n:            Number of assets (scale factor).

    Returns:
        Scalar loss tensor (differentiable through Sigma_inv_NN).
    """
    ones = torch.ones(n, dtype=Sigma_inv_NN.dtype, device=Sigma_inv_NN.device)

    # Analytical GMV weights: w = Σ^{-1} 1 / (1^T Σ^{-1} 1)
    Sigma_inv_ones = Sigma_inv_NN @ ones            # (n,)
    denom = ones @ Sigma_inv_ones                   # scalar
    # Guard against near-zero denominator (should not happen with PD matrix)
    denom = denom.clamp(min=1e-10)
    w = Sigma_inv_ones / denom                      # (n,)

    # Realized covariance Σ_out — uncentered outer product (standard for
    # short realized windows where mean estimation adds more noise than signal)
    T_out = R_out.shape[0]
    Sigma_out = (R_out.T @ R_out) / T_out           # (n, n)

    # Scaled realized portfolio variance
    return n * (w @ Sigma_out @ w)


# ---------------------------------------------------------------------------
# 6. Batch generator
# ---------------------------------------------------------------------------

def build_batch(
    returns_df: pd.DataFrame,
    n_assets: int,
    delta_t_in: int,
    eligible_assets: List[str],
    delta_t_out: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random (R, R_out) pair for one training instance.

    Selects a random reference date such that there are at least delta_t_in
    rows before it (in-sample window) and delta_t_out rows after it
    (out-of-sample evaluation window), then draws n_assets at random from
    the eligible asset list.

    Args:
        returns_df:      Full returns DataFrame, shape (num_days, num_assets).
        n_assets:        Number of assets to sample (n in the model).
        delta_t_in:      In-sample window length in trading days.
        eligible_assets: Tickers eligible for this training period.
        delta_t_out:     Out-of-sample window length (default 5 = one week).

    Returns:
        R:     (delta_t_in, n_assets) float32 tensor of in-sample returns.
        R_out: (delta_t_out, n_assets) float32 tensor of out-of-sample returns.

    Raises:
        ValueError: If there are insufficient rows or eligible assets.
    """
    total_rows = len(returns_df)
    min_ref = delta_t_in
    max_ref = total_rows - delta_t_out  # inclusive upper bound

    if min_ref > max_ref:
        raise ValueError(
            f"Insufficient rows ({total_rows}) for delta_t_in={delta_t_in}, "
            f"delta_t_out={delta_t_out}."
        )

    # Identify eligible assets that exist in the DataFrame columns
    available = [a for a in eligible_assets if a in returns_df.columns]
    if len(available) < n_assets:
        raise ValueError(
            f"Only {len(available)} eligible assets available; "
            f"requested n_assets={n_assets}."
        )

    # Random reference index and asset subset (without replacement)
    ref = int(np.random.randint(min_ref, max_ref + 1))
    chosen = np.random.choice(available, size=n_assets, replace=False)

    # Extract windows as float32 numpy arrays, then wrap in tensors
    R_np = (
        returns_df.iloc[ref - delta_t_in : ref][chosen]
        .values.astype(np.float32)
    )
    R_out_np = (
        returns_df.iloc[ref : ref + delta_t_out][chosen]
        .values.astype(np.float32)
    )

    return torch.tensor(R_np), torch.tensor(R_out_np)


# ---------------------------------------------------------------------------
# 7. Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: CompactNeuralCovEstimator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    returns_df: pd.DataFrame,
    eligible_assets: List[str],
    n_steps: int = 500,
    batch_size: int = 32,
) -> float:
    """Train the model for one epoch of n_steps gradient updates.

    Each step:
        1. Samples n ~ Uniform(50, 350) and Δt_in ~ Uniform(250, 1200).
        2. Draws batch_size independent (R, R_out) pairs with that (n, Δt_in).
        3. Averages the GMV loss over the batch and backpropagates.
        4. Clips gradient norm to 1.0, steps optimizer, steps scheduler.

    Args:
        model:           CompactNeuralCovEstimator to train.
        optimizer:       Adam optimizer instance.
        scheduler:       Per-step multiplicative LR scheduler.
        returns_df:      Returns DataFrame (dates × assets).
        eligible_assets: List of eligible asset tickers.
        n_steps:         Number of gradient steps per epoch (default 500).
        batch_size:      Samples averaged per gradient step (default 32).

    Returns:
        Mean step loss over the epoch.
    """
    model.train()
    epoch_loss = 0.0
    steps_with_loss = 0

    # Clamp sampling ranges to what the dataset can actually support so the
    # batch generator does not reject every sample when data is small (e.g.
    # during synthetic fast-mode tests).
    _delta_t_out = 5
    _n_avail = len([a for a in eligible_assets if a in returns_df.columns])
    _n_hi = max(50, min(350, _n_avail))          # cap at available assets
    _dt_hi = max(250, min(1200, len(returns_df) - _delta_t_out - 1))

    for _step in range(n_steps):
        # Sample problem dimensions for this gradient step (clamped to data)
        n = int(np.random.randint(50, _n_hi + 1))          # Uniform[50, n_hi]
        delta_t_in = int(np.random.randint(250, _dt_hi + 1))  # Uniform[250, dt_hi]

        # Collect losses from batch_size independent samples
        losses: List[torch.Tensor] = []
        for _ in range(batch_size):
            try:
                R, R_out = build_batch(
                    returns_df, n, delta_t_in, eligible_assets
                )
            except ValueError:
                continue

            Sigma_inv_NN, *_ = model(R, delta_t_in)
            loss = gmv_loss(Sigma_inv_NN, R_out, n)
            if torch.isfinite(loss):
                losses.append(loss)

        if not losses:
            continue  # skip step if no valid samples were obtained

        step_loss = torch.stack(losses).mean()

        optimizer.zero_grad()
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        epoch_loss += step_loss.item()
        steps_with_loss += 1

    return epoch_loss / steps_with_loss if steps_with_loss > 0 else float("nan")


def train_model(
    returns_df: pd.DataFrame,
    eligible_assets: List[str],
    n_epochs: int = 100,
    n_steps: int = 500,
    batch_size: int = 32,
    lr: float = 1e-4,
) -> CompactNeuralCovEstimator:
    """Train a CompactNeuralCovEstimator from random initialisation.

    Optimiser: Adam, initial lr=1e-4.
    LR schedule: multiplicative decay 0.99^(1/n_steps) per gradient step,
    so the lr is multiplied by 0.99 over each epoch of n_steps steps.
    Gradient clipping: max norm 1.0.

    Args:
        returns_df:      Returns DataFrame (dates × assets).
        eligible_assets: List of eligible asset tickers for sampling.
        n_epochs:        Number of training epochs (default 100).
        n_steps:         Gradient steps per epoch (default 500).
        batch_size:      Samples averaged per gradient step (default 32).
        lr:              Initial Adam learning rate (default 1e-4).

    Returns:
        Trained CompactNeuralCovEstimator in eval mode.
    """
    model = CompactNeuralCovEstimator()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Per-batch decay: after n_steps steps the lr is multiplied by 0.99
    decay_per_step = 0.99 ** (1.0 / n_steps)
    scheduler = torch.optim.lr_scheduler.MultiplicativeLR(
        optimizer, lr_lambda=lambda _epoch: decay_per_step
    )

    for epoch in range(n_epochs):
        avg_loss = train_one_epoch(
            model, optimizer, scheduler, returns_df, eligible_assets,
            n_steps=n_steps, batch_size=batch_size,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:>3}/{n_epochs} | "
            f"loss={avg_loss:.6f} | lr={current_lr:.3e}"
        )

    model.eval()
    return model


# ---------------------------------------------------------------------------
# 8. Yearly training pipeline
# ---------------------------------------------------------------------------

def train_yearly_models(
    returns_df: pd.DataFrame,
    eligible_assets_by_date: Dict[int, List[str]],
    eval_years: List[int],
    save_dir: str = "models/",
    **train_kwargs,
) -> Dict[int, CompactNeuralCovEstimator]:
    """Train one model per evaluation year, using data up to the prior year-end.

    For each eval_year Y the training set is returns_df restricted to dates
    before Y-01-01, and eligible assets are looked up from
    eligible_assets_by_date with key Y-1 (falling back to key Y if absent).

    Checkpoints are saved as {save_dir}/model_{Y}.pt.

    Args:
        returns_df:              Full returns DataFrame with a DatetimeIndex.
        eligible_assets_by_date: Dict mapping year (int) → eligible ticker list.
        eval_years:              Years to train models for, e.g. list(range(2000, 2025)).
        save_dir:                Directory for model checkpoint files.
        **train_kwargs:          Forwarded to train_model (n_epochs, lr, etc.).

    Returns:
        Dict mapping eval_year (int) → trained CompactNeuralCovEstimator.
    """
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)
    trained: Dict[int, CompactNeuralCovEstimator] = {}

    for year in eval_years:
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        train_df = returns_df[returns_df.index < cutoff]

        # Prefer assets eligible for Y-1; fall back to Y
        eligible = eligible_assets_by_date.get(
            year - 1, eligible_assets_by_date.get(year, [])
        )

        print(
            f"\n=== Training model for eval year {year} ==="
            f"\n    Training rows : {len(train_df)}"
            f"\n    Eligible assets: {len(eligible)}"
        )

        model = train_model(train_df, eligible, **train_kwargs)

        save_path = os.path.join(save_dir, f"model_{year}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"    Saved → {save_path}")

        trained[year] = model

    return trained


def load_model(path: str) -> CompactNeuralCovEstimator:
    """Load a CompactNeuralCovEstimator from a saved state-dict checkpoint.

    Args:
        path: Path to the .pt file written by torch.save(model.state_dict(), ...).

    Returns:
        CompactNeuralCovEstimator in eval mode with weights restored.
    """
    model = CompactNeuralCovEstimator()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 9. Inference utilities
# ---------------------------------------------------------------------------

def get_neural_cov(
    model: CompactNeuralCovEstimator,
    R,
    n: int,
    delta_t_in: int,
) -> np.ndarray:
    """Estimate the covariance matrix Σ_{NN} via numeric inversion.

    Adds a small diagonal jitter (1e-8 · I) before inversion to handle
    minor numerical non-positive-definiteness from floating-point arithmetic.

    Args:
        model:      Trained CompactNeuralCovEstimator (should be in eval mode).
        R:          (T, n) return matrix (numpy array or torch.Tensor), T = delta_t_in.
        n:          Number of assets.
        delta_t_in: Input window length used for GRU feature construction.

    Returns:
        Sigma_NN: (n, n) numpy covariance matrix estimate.
    """
    model.eval()
    # Accept numpy arrays; convert to float32 tensor
    if not isinstance(R, torch.Tensor):
        R = torch.tensor(R, dtype=torch.float32)
    elif R.dtype != torch.float32:
        R = R.float()
    with torch.no_grad():
        Sigma_inv_NN, *_ = model(R, delta_t_in)

    Sigma_inv_np = Sigma_inv_NN.detach().numpy()
    # Diagonal jitter for numerical stability
    Sigma_inv_jitter = Sigma_inv_np + 1e-8 * np.eye(n)
    return np.linalg.inv(Sigma_inv_jitter)


# ---------------------------------------------------------------------------
# 10. Parameter count verification
# ---------------------------------------------------------------------------

def verify_param_count(model: CompactNeuralCovEstimator) -> None:
    """Assert that the model has exactly 2175 trainable parameters.

    Expected breakdown:
        LagTransformLayer               :    5  (θ1..θ5)
        SpectrumCleanerBiGRU — BiGRU   : 2112  (2 × 3 × (16·4 + 16·16 + 16 + 16))
        SpectrumCleanerBiGRU — head    :   33  (Linear(32,1): 32 weights + 1 bias ω)
        SharedInverseVolMLP             :   25  (Linear(1,8)=16, Linear(8,1)=9)
        ─────────────────────────────────────
        Total                           : 2175

    Args:
        model: CompactNeuralCovEstimator to inspect.

    Raises:
        AssertionError: If the parameter count does not equal 2175.
    """
    total = sum(p.numel() for p in model.parameters())
    assert total == 2175, (
        f"Parameter count mismatch: expected 2175, got {total}.\n"
        f"Per-module counts:\n"
        + "\n".join(
            f"  {name}: {sum(p.numel() for p in mod.parameters())}"
            for name, mod in model.named_modules()
            if name  # skip root module
        )
    )


# ---------------------------------------------------------------------------
# 11. Fidelity checks
# ---------------------------------------------------------------------------

def check_symmetry(M: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if M is symmetric within absolute tolerance tol.

    Args:
        M:   Square numpy array.
        tol: Maximum allowed element-wise deviation from M^T (default 1e-6).

    Returns:
        True if ||M - M^T||_inf < tol.
    """
    return bool(np.allclose(M, M.T, atol=tol))


def check_weights_sum_to_one(w: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if portfolio weights sum to 1 within tolerance tol.

    Args:
        w:   1-D numpy array of portfolio weights.
        tol: Maximum allowed deviation from 1 (default 1e-6).

    Returns:
        True if |sum(w) − 1| < tol.
    """
    return bool(abs(float(w.sum()) - 1.0) < tol)


def check_positive_values(v: np.ndarray) -> bool:
    """Return True if every element of v is strictly positive.

    Args:
        v: 1-D numpy array (e.g., eigenvalues or inverse volatilities).

    Returns:
        True if all(v > 0).
    """
    return bool(np.all(v > 0))
