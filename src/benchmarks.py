"""Benchmark covariance estimators and portfolio-weight methods.

Implements eight benchmark strategies used in the neural covariance paper:

=====  =====  =================================================================
Tag    Type   Description
=====  =====  =================================================================
ew     wts    Equal weight
mcw    wts    Market-cap weight
erb    wts    Equal-risk-budget (inverse-vol)
erc    wts    Equal-risk-contribution  — skfolio RiskBudgeting
hrp    wts    Hierarchical Risk Parity — skfolio HierarchicalRiskParity
mle    cov    Sample (MLE) covariance + long-only GMV QP — cvxpy
qis    cov    Quadratic Inverse Shrinkage (≈ Ledoit-Wolf) + GMV — sklearn
ao     cov    Analytical Oracle (Marchenko-Pastur cleaning) + GMV — numpy
=====  =====  =================================================================

All functions consume dense NumPy arrays and return weight vectors or covariance
matrices as NumPy arrays.
"""

import logging
import warnings

import cvxpy as cp                                      # cvxpy 1.7.5 – confirmed
import numpy as np
from sklearn.covariance import LedoitWolf              # scikit-learn – confirmed
from skfolio.measures import RiskMeasure               # skfolio 0.6.0 – confirmed
from skfolio.optimization import (                     # skfolio 0.6.0 – confirmed
    HierarchicalRiskParity,
    RiskBudgeting,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Weight-only benchmarks (no covariance inversion required)
# ---------------------------------------------------------------------------


def ew_weights(n_assets: int) -> np.ndarray:
    """Return the equal-weight (1/N) portfolio.

    Parameters
    ----------
    n_assets:
        Number of assets.

    Returns
    -------
    np.ndarray, shape ``(n_assets,)``
    """
    return np.ones(n_assets) / n_assets


def mcw_weights(market_caps: np.ndarray) -> np.ndarray:
    """Return market-cap-weighted portfolio weights.

    Parameters
    ----------
    market_caps:
        Non-negative market capitalisation values, shape ``(n,)``.

    Returns
    -------
    np.ndarray, shape ``(n,)``
        Weights proportional to ``market_caps``; falls back to equal weight
        when the total is zero.
    """
    total = float(market_caps.sum())
    if total <= 0.0:
        return ew_weights(len(market_caps))
    return market_caps / total


def erb_weights(vols: np.ndarray) -> np.ndarray:
    """Return equal-risk-budget (inverse-volatility) weights.

    Each asset receives a weight proportional to ``1 / vol_i``.

    Parameters
    ----------
    vols:
        Per-asset volatilities (standard deviations), shape ``(n,)``.
        Non-positive entries are replaced by the cross-sectional mean before
        inversion to avoid division-by-zero.

    Returns
    -------
    np.ndarray, shape ``(n,)``
    """
    vols = np.asarray(vols, dtype=float).copy()
    mean_vol = float(vols[vols > 0].mean()) if (vols > 0).any() else 1.0
    vols[vols <= 0] = mean_vol

    inv_vol = 1.0 / vols
    return inv_vol / inv_vol.sum()


# ---------------------------------------------------------------------------
# Optimised benchmarks that take a return matrix R (T × n)
# ---------------------------------------------------------------------------


def erc_weights(R: np.ndarray) -> np.ndarray:
    """Compute equal-risk-contribution weights via skfolio RiskBudgeting.

    Each asset contributes equally to the total portfolio variance (ERC /
    risk-parity optimisation).  Uses ``CLARABEL`` solver (skfolio default).

    Library: **skfolio 0.6.0** ``RiskBudgeting(risk_measure=RiskMeasure.VARIANCE)``

    Parameters
    ----------
    R:
        Return matrix, shape ``(T, n)``.

    Returns
    -------
    np.ndarray, shape ``(n,)``
        Falls back to equal weight if the optimisation fails.
    """
    n = R.shape[1]
    try:
        model = RiskBudgeting(risk_measure=RiskMeasure.VARIANCE)
        model.fit(R)
        return np.asarray(model.weights_, dtype=float)
    except Exception as exc:
        logger.warning("erc_weights optimisation failed (%s); falling back to EW.", exc)
        return ew_weights(n)


def hrp_weights(R: np.ndarray) -> np.ndarray:
    """Compute hierarchical-risk-parity weights via skfolio HierarchicalRiskParity.

    Applies Ward linkage on the correlation-distance matrix, then bisects the
    dendrogram and allocates inverse-variance weights within each cluster.

    Library: **skfolio 0.6.0** ``HierarchicalRiskParity()``

    Parameters
    ----------
    R:
        Return matrix, shape ``(T, n)``.

    Returns
    -------
    np.ndarray, shape ``(n,)``
        Falls back to equal weight if the optimisation fails.
    """
    n = R.shape[1]
    try:
        model = HierarchicalRiskParity()
        model.fit(R)
        return np.asarray(model.weights_, dtype=float)
    except Exception as exc:
        logger.warning("hrp_weights optimisation failed (%s); falling back to EW.", exc)
        return ew_weights(n)


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------


def mle_covariance(R: np.ndarray) -> np.ndarray:
    """Compute the sample (MLE) covariance matrix with ``1/T`` normalisation.

    Parameters
    ----------
    R:
        Return matrix, shape ``(T, n)``.

    Returns
    -------
    np.ndarray, shape ``(n, n)``
    """
    return np.cov(R.T, ddof=0)


def qis_covariance(R: np.ndarray) -> np.ndarray:
    """Compute an analytical shrinkage covariance estimate (Ledoit-Wolf).

    The exact Quadratic Inverse Shrinkage (QIS) estimator from Ledoit & Wolf
    (2022) requires a custom QuEST-function implementation.  This function uses
    the sklearn ``LedoitWolf`` analytical oracle-approximating shrinkage as a
    close approximation; both belong to the family of non-linear shrinkage
    estimators that optimally shrink sample eigenvalues toward the bulk.

    Library: **scikit-learn** ``sklearn.covariance.LedoitWolf``

    Parameters
    ----------
    R:
        Return matrix, shape ``(T, n)``.

    Returns
    -------
    np.ndarray, shape ``(n, n)``
        Falls back to ``mle_covariance`` if the fit fails.
    """
    try:
        lw = LedoitWolf(store_precision=False, assume_centered=False)
        lw.fit(R)
        return lw.covariance_
    except Exception as exc:
        logger.warning("qis_covariance (LedoitWolf) failed (%s); using MLE.", exc)
        return mle_covariance(R)


def ao_covariance(
    R: np.ndarray,
    calibration_data: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the Analytical-Oracle covariance via Marchenko-Pastur eigenvalue cleaning.

    Bulk eigenvalues (those falling in the Marchenko-Pastur support
    ``[λ_min, λ_max]``) are replaced by their mean (pooled noise estimate).
    Signal eigenvalues above ``λ_max`` are preserved.  The noise-variance
    parameter ``σ²`` is estimated from ``calibration_data`` when provided,
    otherwise from ``R`` itself via the MP identity ``σ² = tr(S)/n``.

    Algorithm
    ---------
    1.  ``S = cov(R)``  (1/T normalisation)
    2.  ``q = n / T``
    3.  ``σ² = mean(Var_j)`` over calibration returns, or ``tr(S)/n``
    4.  ``λ_max = σ²(1 + √q)²``,  ``λ_min = σ²(1 − √q)²``
    5.  Bulk eigenvalues (``λ_min ≤ λᵢ ≤ λ_max``) → replaced by their mean
    6.  All cleaned eigenvalues clipped to ``≥ 1e-8`` for PSD safety
    7.  Reconstruct ``Σ = Q · diag(λ_cleaned) · Qᵀ``

    Library: **NumPy** ``np.linalg.eigh``

    Parameters
    ----------
    R:
        Return matrix, shape ``(T, n)``.
    calibration_data:
        Historical return matrix used to estimate the time-invariant noise
        floor ``σ²``; shape ``(T_cal, n_cal)``.  When ``None``, ``σ²`` is
        estimated from ``R``.

    Returns
    -------
    np.ndarray, shape ``(n, n)``
        Symmetric positive-definite cleaned covariance.
    """
    T, n = R.shape
    q = n / T  # concentration ratio

    S = np.cov(R.T, ddof=0)  # (n, n) sample covariance

    # Eigendecompose (ascending order guaranteed by eigh)
    eigvals, eigvecs = np.linalg.eigh(S)

    # --- Estimate noise variance σ² ---
    if calibration_data is not None:
        # Time-invariant σ²: average per-asset variance over calibration window
        sigma2 = float(np.var(calibration_data, axis=0).mean())
    else:
        # MP identity: E[tr(S)/n] = σ² when the random matrix is in the bulk
        sigma2 = float(np.trace(S)) / n

    # Guard against degenerate estimate
    sigma2 = max(sigma2, 1e-10)

    # Marchenko-Pastur support bounds
    lambda_max = sigma2 * (1.0 + np.sqrt(q)) ** 2
    lambda_min = sigma2 * (1.0 - np.sqrt(q)) ** 2   # (1-√q)² = (√q-1)² for q>1

    # Replace bulk eigenvalues with their mean
    bulk_mask = (eigvals >= lambda_min) & (eigvals <= lambda_max)
    cleaned = eigvals.copy()
    if bulk_mask.any():
        cleaned[bulk_mask] = float(eigvals[bulk_mask].mean())

    # Clip to PSD
    cleaned = np.maximum(cleaned, 1e-8)

    # Reconstruct and symmetrise
    Sigma = eigvecs @ np.diag(cleaned) @ eigvecs.T
    return (Sigma + Sigma.T) * 0.5


# ---------------------------------------------------------------------------
# Long-only GMV quadratic programme
# ---------------------------------------------------------------------------


def gmv_long_only_qp(
    Sigma: np.ndarray,
    max_weight: float = 1.0,
) -> np.ndarray:
    """Solve the long-only global-minimum-variance portfolio via QP.

    .. math::
        \\min_{w}\\; w^T \\Sigma w \\quad
        \\text{s.t.}\\; w \\geq 0,\\; \\mathbf{1}^T w = 1,\\; w_i \\leq w_{\\max}

    Library: **cvxpy 1.7.5** with OSQP solver (``warm_start=True``).

    Parameters
    ----------
    Sigma:
        Covariance matrix, shape ``(n, n)``.  A small diagonal jitter is
        added automatically when the minimum eigenvalue is below ``1e-8``.
    max_weight:
        Upper bound on individual asset weights (default ``1.0`` = unconstrained).

    Returns
    -------
    np.ndarray, shape ``(n,)``
        Normalised non-negative weights summing to 1.  Falls back to equal
        weight if the solver fails to find a feasible solution.
    """
    n = Sigma.shape[0]

    # Ensure positive definiteness before passing to solver
    min_eig = float(np.linalg.eigvalsh(Sigma).min())
    if min_eig < 1e-8:
        Sigma = Sigma + (1e-8 - min_eig) * np.eye(n)

    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma)))
    constraints = [w >= 0, cp.sum(w) == 1]
    if max_weight < 1.0:
        constraints.append(w <= max_weight)

    prob = cp.Problem(objective, constraints)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=cp.OSQP, warm_start=True)

    if w.value is None:
        logger.warning("gmv_long_only_qp: OSQP returned no solution; falling back to EW.")
        return ew_weights(n)

    raw = np.maximum(w.value, 0.0)
    total = raw.sum()
    if total <= 0.0:
        return ew_weights(n)
    return raw / total


# ---------------------------------------------------------------------------
# Central dispatcher
# ---------------------------------------------------------------------------


def compute_benchmark_weights(
    method: str,
    R: np.ndarray,
    market_caps: np.ndarray | None = None,
    calibration_data: np.ndarray | None = None,
) -> np.ndarray:
    """Compute portfolio weights for the requested benchmark method.

    Parameters
    ----------
    method:
        One of ``'ew'``, ``'mcw'``, ``'erb'``, ``'erc'``, ``'hrp'``,
        ``'mle_gmv'``, ``'qis_gmv'``, ``'ao_gmv'``.
    R:
        Return matrix, shape ``(T, n)``.  Required for all methods.
    market_caps:
        Per-asset market capitalisations, shape ``(n,)``.  Required only for
        ``'mcw'``; if ``None`` and ``method='mcw'`` the function falls back to
        equal weight.
    calibration_data:
        Historical return matrix for AO noise-floor calibration,
        shape ``(T_cal, n_cal)``.  Used only for ``'ao_gmv'``.

    Returns
    -------
    np.ndarray, shape ``(n,)``
        Non-negative portfolio weights summing to 1.

    Raises
    ------
    ValueError
        If ``method`` is not one of the recognised tags.
    """
    T, n = R.shape

    if method == "ew":
        return ew_weights(n)

    if method == "mcw":
        if market_caps is None:
            logger.warning("compute_benchmark_weights: 'mcw' requires market_caps; using EW.")
            return ew_weights(n)
        return mcw_weights(np.asarray(market_caps, dtype=float))

    if method == "erb":
        vols = R.std(axis=0)
        return erb_weights(vols)

    if method == "erc":
        return erc_weights(R)

    if method == "hrp":
        return hrp_weights(R)

    if method == "mle_gmv":
        Sigma = mle_covariance(R)
        return gmv_long_only_qp(Sigma)

    if method == "qis_gmv":
        Sigma = qis_covariance(R)
        return gmv_long_only_qp(Sigma)

    if method == "ao_gmv":
        Sigma = ao_covariance(R, calibration_data=calibration_data)
        return gmv_long_only_qp(Sigma)

    raise ValueError(
        f"Unknown benchmark method '{method}'. "
        "Choose from: 'ew', 'mcw', 'erb', 'erc', 'hrp', 'mle_gmv', 'qis_gmv', 'ao_gmv'."
    )
