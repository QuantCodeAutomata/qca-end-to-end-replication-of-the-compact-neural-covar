"""
Statistical testing utilities for the leverage-replication paper.

Implements:
  • EWMA volatility (λ = 0.94)
  • Sharpe-proxy loss: L_t = −r_t / σ_t
  • Stationary block bootstrap (arch.bootstrap)
  • Model Confidence Set (Hansen, Lunde, Nason 2011) — custom implementation
  • Summary metrics (Table-1 style)
  • Figure-2 style plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats as scipy_stats
from typing import Optional

try:
    from arch.bootstrap import StationaryBootstrap, optimal_block_length as _arch_obl
    _ARCH_AVAILABLE = True
except ImportError:
    _ARCH_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# EWMA volatility and Sharpe-proxy loss
# ─────────────────────────────────────────────────────────────────────────────

def compute_ewma_volatility(
    returns: np.ndarray,
    lam: float = 0.94
) -> np.ndarray:
    """
    EWMA (exponentially weighted moving average) volatility.

    Recursion:  σ²_t = λ × σ²_{t-1} + (1 − λ) × r²_{t-1}
    Initialisation: σ²_0 = sample variance of the first 20 observations.

    The returned array has the same length as `returns`; σ_t is the
    *pre-period* volatility estimate (known before r_t is observed), so it
    is valid to use σ_t as a denominator for standardising r_t.

    Parameters
    ----------
    returns : 1-D array of log returns.
    lam     : decay factor (default 0.94, RiskMetrics standard).

    Returns
    -------
    sigma : 1-D array of EWMA standard deviations (same length as returns).
    """
    T = len(returns)
    sigma2 = np.empty(T)

    # Initialise from the sample variance of the first 20 observations
    init_window = min(20, T)
    sigma2[0] = float(np.var(returns[:init_window]))

    # Forward recursion: σ²_t = λ σ²_{t-1} + (1−λ) r²_{t-1}
    for t in range(1, T):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * returns[t - 1] ** 2

    # Guard against zero variance (e.g. all-zero return prefix)
    sigma2 = np.maximum(sigma2, 1e-12)
    return np.sqrt(sigma2)


def compute_sharpe_proxy_loss(
    returns: np.ndarray,
    lam: float = 0.94
) -> np.ndarray:
    """
    Daily Sharpe-proxy loss series:  L_t = −r_t / σ_t

    where σ_t is the EWMA volatility (pre-period estimate).  A *lower* L_t
    means better risk-adjusted performance on day t; the MCS then eliminates
    strategies with systematically higher (worse) losses.

    Parameters
    ----------
    returns : 1-D array of daily log returns.
    lam     : EWMA decay factor.

    Returns
    -------
    loss : 1-D array of same length as returns.
    """
    sigma = compute_ewma_volatility(returns, lam=lam)
    return -returns / sigma


# ─────────────────────────────────────────────────────────────────────────────
# Stationary block bootstrap
# ─────────────────────────────────────────────────────────────────────────────

def _numpy_stationary_bootstrap(
    data: np.ndarray,
    n_bootstraps: int,
    block_length: int,
    seed: int
) -> np.ndarray:
    """
    Pure-numpy fallback stationary block bootstrap.

    Each bootstrap replicate draws starting positions uniformly at random;
    block lengths follow a Geometric(1/block_length) distribution, with
    circular wrap-around.  Matches the Politis & Romano (1994) definition.
    """
    T = len(data)
    p = 1.0 / block_length
    rng = np.random.default_rng(seed)
    out = np.empty((n_bootstraps, T), dtype=data.dtype)

    for b in range(n_bootstraps):
        idx = np.empty(T, dtype=np.intp)
        i = 0
        while i < T:
            start = int(rng.integers(0, T))
            geom_len = int(rng.geometric(p))
            end = min(i + geom_len, T)
            for k in range(end - i):
                idx[i + k] = (start + k) % T
            i = end
        out[b] = data[idx]

    return out


def stationary_block_bootstrap(
    data: np.ndarray,
    n_bootstraps: int = 100_000,
    block_length: int = None,
    seed: int = 42
) -> np.ndarray:
    """
    Stationary block bootstrap (Politis & Romano 1994).

    Block lengths are Geometric(1/block_length) so the average block length
    equals `block_length`.  Starting positions are drawn uniformly; circular
    wrap-around prevents boundary effects.

    Optimal block length selection
    ────────────────────────────────
    If `block_length` is None and the `arch` package is available,
    ``arch.bootstrap.optimal_block_length`` is used to choose the stationary
    block length automatically.  Otherwise the rule-of-thumb
    ⌊T^(1/3)⌋ is applied.

    Parameters
    ----------
    data        : 1-D array of observations (e.g. daily losses), length T.
    n_bootstraps: number of bootstrap replicates.
    block_length: mean block length; selected automatically when None.
    seed        : random seed for reproducibility.

    Returns
    -------
    out : (n_bootstraps × T) array of resampled data.
    """
    T = len(data)

    # ── Optimal block length selection ────────────────────────────────────────
    if block_length is None:
        if _ARCH_AVAILABLE:
            try:
                opt = _arch_obl(data)
                block_length = max(1, int(np.round(float(opt['stationary'].values[0]))))
            except Exception:
                block_length = max(1, int(round(T ** (1.0 / 3.0))))
        else:
            block_length = max(1, int(round(T ** (1.0 / 3.0))))

    # ── arch path (fast, Cython) ─────────────────────────────────────────────
    if _ARCH_AVAILABLE:
        bs = StationaryBootstrap(block_length, data, seed=seed)
        out = np.empty((n_bootstraps, T), dtype=np.float64)
        for b, (bdata, _) in enumerate(bs.bootstrap(n_bootstraps)):
            out[b] = bdata[0]
        return out

    # ── Pure-numpy fallback ───────────────────────────────────────────────────
    return _numpy_stationary_bootstrap(data, n_bootstraps, block_length, seed)


# ─────────────────────────────────────────────────────────────────────────────
# Model Confidence Set (Hansen, Lunde, Nason 2011)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_d_series(loss_matrix: np.ndarray, active: list) -> np.ndarray:
    """
    Compute the centred loss-differential series for the active model set.

    For each model i in active (indexed by position k in active list):
        d_{i·,t} = L_{i,t} − mean_{j≠i} L_{j,t}
                 = L_{i,t} × m/(m−1) − row_mean_t × m/(m−1)
                 (algebraically equivalent, avoids a loop over j)

    The returned array is T × |active|.
    """
    m = len(active)
    sub = loss_matrix[:, active]           # T × m
    row_sum = sub.sum(axis=1, keepdims=True)  # T × 1
    # d_{i·,t} = (m·L_{i,t} − row_sum_t) / (m − 1)
    return (m * sub - row_sum) / (m - 1)   # T × m


def _bootstrap_index_generator(
    T: int,
    n_bootstraps: int,
    block_length: int,
    seed: int
):
    """
    Generator that yields one bootstrap index array (length T) at a time.

    Uses arch.bootstrap when available; falls back to pure numpy.
    Bootstrapping np.arange(T) gives resampled indices directly.
    """
    if _ARCH_AVAILABLE:
        bs = StationaryBootstrap(block_length, np.arange(T, dtype=float), seed=seed)
        for bdata, _ in bs.bootstrap(n_bootstraps):
            yield bdata[0].astype(np.intp)
    else:
        p = 1.0 / block_length
        rng = np.random.default_rng(seed)
        for _ in range(n_bootstraps):
            idx = np.empty(T, dtype=np.intp)
            i = 0
            while i < T:
                start = int(rng.integers(0, T))
                geom_len = int(rng.geometric(p))
                end = min(i + geom_len, T)
                for k in range(end - i):
                    idx[i + k] = (start + k) % T
                i = end
            yield idx


def mcs_test(
    loss_matrix: np.ndarray,
    strategy_names: list,
    alpha: float = 0.05,
    n_bootstraps: int = 100_000,
    block_length: int = None,
    seed: int = 42
) -> dict:
    """
    Model Confidence Set procedure (Hansen, Lunde, Nason 2011).

    Sequential elimination: at each step the model with the worst relative
    performance is tested; if the p-value falls below α it is removed and the
    procedure repeats.  Remaining models form the MCS at level α.

    Algorithm details
    -----------------
    Loss differentials (active set M, m = |M|):
        d_{i·,t} = L_{i,t} − (1/(m−1)) Σ_{j≠i} L_{j,t}   ∀ i ∈ M

    Sample mean:
        d̄_{i·} = (1/T) Σ_t d_{i·,t}

    Bootstrap variance (stationary block bootstrap, B resamples):
        Var_B(d̄_{i·}) = (1/B) Σ_b (d̄^b_{i·} − d̄_{i·})²

    t-statistic:
        t_i = d̄_{i·} / √Var_B(d̄_{i·})

    Max statistic:
        T_max = max_{i∈M} t_i

    Bootstrap null distribution (centred at observed mean):
        T^b_max = max_{i∈M} (d̄^b_{i·} − d̄_{i·}) / √Var_B(d̄_{i·})

    p-value:
        p = P(T^b_max ≥ T_max) ≈ #{b : T^b_max ≥ T_max} / B

    Elimination: remove argmax_{i∈M} t_i.
    Stop when p ≥ α (remaining set = MCS) or only one model left.

    Memory strategy
    ---------------
    Bootstrap index arrays are generated one at a time (generator) to avoid
    materialising an (n_bootstraps × T) index matrix.  Per elimination round
    only an (n_bootstraps × m) float matrix is held in memory.

    Parameters
    ----------
    loss_matrix      : T × M array of per-model loss values.
    strategy_names   : list of M strategy labels (matches columns of loss_matrix).
    alpha            : significance level (default 0.05).
    n_bootstraps     : number of stationary block bootstrap resamples.
    block_length     : mean block length; auto-selected when None.
    seed             : random seed.

    Returns
    -------
    dict with keys:
        'superior_set'     : list of strategies surviving elimination (MCS).
        'p_values'         : dict strategy → p-value at elimination (1.0 for MCS members).
        'elimination_order': list of (strategy, p_value) tuples in elimination order.
    """
    T, M = loss_matrix.shape
    assert len(strategy_names) == M, "strategy_names length must match loss_matrix columns."

    # ── Optimal block length ──────────────────────────────────────────────────
    if block_length is None:
        if _ARCH_AVAILABLE:
            try:
                # Use the first strategy's loss series to choose block length
                opt = _arch_obl(loss_matrix[:, 0])
                block_length = max(1, int(np.round(float(opt['stationary'].values[0]))))
            except Exception:
                block_length = max(1, int(round(T ** (1.0 / 3.0))))
        else:
            block_length = max(1, int(round(T ** (1.0 / 3.0))))

    active: list[int] = list(range(M))        # indices into strategy_names
    p_values: dict[str, float] = {}
    elimination_order: list[tuple] = []

    while len(active) > 1:
        m = len(active)

        # ── Loss differential series for active set ───────────────────────────
        # d_series: T × m, where column k = d_{active[k]·,t}
        d_series = _compute_d_series(loss_matrix, active)   # T × m
        d_bar = d_series.mean(axis=0)                       # m

        # ── Collect bootstrap means from streaming generator ─────────────────
        # boot_d_bar[b, k] = mean of d_series[idx_b, k]
        boot_d_bar = np.empty((n_bootstraps, m), dtype=np.float64)
        gen = _bootstrap_index_generator(T, n_bootstraps, block_length, seed)
        for b, idx in enumerate(gen):
            boot_d_bar[b] = d_series[idx].mean(axis=0)

        # ── Bootstrap variance of the sample mean ─────────────────────────────
        # Var_B(d̄_{i·}) = E_B[(d̄^b_{i·} − d̄_{i·})²]
        var_B = ((boot_d_bar - d_bar) ** 2).mean(axis=0)   # m
        se = np.sqrt(np.maximum(var_B, 1e-15))

        # ── t-statistics ──────────────────────────────────────────────────────
        t_stats = d_bar / se                                # m

        # ── Bootstrap null distribution of the max statistic ─────────────────
        # Under H_0, d̄^b_{i·} − d̄_{i·} is a centred bootstrap mean
        # T^b_max = max_i (d̄^b_{i·} − d̄_{i·}) / se_i
        t_boot_centred = (boot_d_bar - d_bar) / se         # n_bootstraps × m
        T_boot_max = t_boot_centred.max(axis=1)            # n_bootstraps

        # ── p-value ───────────────────────────────────────────────────────────
        T_obs = float(t_stats.max())
        p_val = float((T_boot_max >= T_obs).mean())

        if p_val >= alpha:
            # Cannot reject equal predictive ability — all remaining in MCS
            break

        # ── Eliminate the worst model (highest t_i) ───────────────────────────
        worst_k = int(np.argmax(t_stats))
        worst_global_idx = active[worst_k]
        worst_name = strategy_names[worst_global_idx]

        p_values[worst_name] = p_val
        elimination_order.append((worst_name, p_val))
        active.pop(worst_k)

    # Surviving models receive p-value = 1.0 (unconditionally in MCS)
    superior_set = [strategy_names[i] for i in active]
    for name in superior_set:
        p_values.setdefault(name, 1.0)

    return {
        'superior_set': superior_set,
        'p_values': p_values,
        'elimination_order': elimination_order,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Summary metrics (Table-1 style)
# ─────────────────────────────────────────────────────────────────────────────

def compute_summary_metrics(
    nlv_paths: dict,
    leverage_grid: np.ndarray,
    target_leverage: float = 3.0,
    efficiency_band: tuple = (0.5, 2.5),
    trading_days_per_year: int = 252
) -> pd.DataFrame:
    """
    Compute Table-1 style metrics for each method across the leverage sweep.

    Metrics
    -------
    ell_liq  : First leverage at which a forced liquidation occurred (np.nan if none).
    b_over_a : Incremental efficiency ratio (slope mean_return / slope vol) in the
               leverage band [efficiency_band[0], efficiency_band[1]].
    sharpe_3 : Annualised Sharpe at target_leverage.
    vol_3    : Annualised volatility at target_leverage.
    mdd_3    : Maximum drawdown at target_leverage (negative number).

    Parameters
    ----------
    nlv_paths     : dict mapping method → (dict mapping leverage → pd.Series of NLV).
                    The NLV Series must be indexed by date.
    leverage_grid : array of leverage values that were simulated.
    target_leverage : leverage at which Sharpe, vol, mdd are computed (default 3.0).
    efficiency_band : (low, high) leverage range for efficiency OLS (default (0.5, 2.5)).
    trading_days_per_year : calendar convention for annualisation (default 252).

    Returns
    -------
    pd.DataFrame indexed by method with columns: ell_liq, b_over_a, sharpe_3,
    vol_3, mdd_3.
    """
    lev_low, lev_high = efficiency_band
    records = []

    for method, lev_dict in nlv_paths.items():
        # ── ell_liq: first liquidation leverage ───────────────────────────────
        ell_liq = np.nan
        for lev in sorted(leverage_grid):
            lev_key = round(float(lev), 2)
            if lev_key not in lev_dict:
                continue
            nlv_series = lev_dict[lev_key]
            # Detect liquidation events via sudden NLV drops (>5% single-day loss)
            if isinstance(nlv_series, pd.DataFrame):
                # If a full ledger DataFrame is passed, use the liquidation_flag
                liq_flag = nlv_series.get('liquidation_flag', pd.Series(False))
                if liq_flag.any():
                    ell_liq = lev_key
                    break
            else:
                # For plain NLV series, infer from log returns < -5% in a day
                log_ret = np.log(nlv_series / nlv_series.shift(1)).dropna()
                if (log_ret < -0.10).any():
                    ell_liq = lev_key
                    break

        # ── Efficiency ratio b/a in [lev_low, lev_high] ───────────────────────
        band_levs, band_vols, band_rets = [], [], []
        for lev in leverage_grid:
            lev_key = round(float(lev), 2)
            if lev_key < lev_low or lev_key > lev_high:
                continue
            if lev_key not in lev_dict:
                continue
            nlv_s = lev_dict[lev_key]
            if isinstance(nlv_s, pd.DataFrame):
                nlv_s = nlv_s['nlv']
            log_ret = np.log(nlv_s / nlv_s.shift(1)).dropna().values
            if len(log_ret) < 20:
                continue
            ann_vol = log_ret.std() * np.sqrt(trading_days_per_year)
            ann_ret = log_ret.mean() * trading_days_per_year
            band_levs.append(lev_key)
            band_vols.append(ann_vol)
            band_rets.append(ann_ret)

        b_over_a = np.nan
        if len(band_levs) >= 2:
            x = np.array(band_levs)
            slope_a, _, _, _, _ = scipy_stats.linregress(x, np.array(band_vols))
            slope_b, _, _, _, _ = scipy_stats.linregress(x, np.array(band_rets))
            if slope_a != 0:
                b_over_a = slope_b / slope_a

        # ── Metrics at target_leverage ─────────────────────────────────────────
        tgt_key = round(float(target_leverage), 2)
        sharpe_3 = vol_3 = mdd_3 = np.nan

        if tgt_key in lev_dict:
            nlv_s = lev_dict[tgt_key]
            if isinstance(nlv_s, pd.DataFrame):
                nlv_s = nlv_s['nlv']
            log_ret = np.log(nlv_s / nlv_s.shift(1)).dropna().values
            if len(log_ret) >= 20:
                ann_vol = log_ret.std() * np.sqrt(trading_days_per_year)
                ann_ret = log_ret.mean() * trading_days_per_year
                sharpe_3 = ann_ret / ann_vol if ann_vol > 0 else np.nan
                vol_3 = ann_vol

                # Max drawdown
                peak = nlv_s.cummax()
                dd = (nlv_s - peak) / peak
                mdd_3 = float(dd.min())

        records.append({
            'method': method,
            'ell_liq': ell_liq,
            'b_over_a': b_over_a,
            'sharpe_3': sharpe_3,
            'vol_3': vol_3,
            'mdd_3': mdd_3,
        })

    return pd.DataFrame(records).set_index('method')


# ─────────────────────────────────────────────────────────────────────────────
# Full MCS pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_mcs_analysis(
    nlv_paths: dict,
    methods: list,
    alpha: float = 0.05,
    n_bootstraps: int = 100_000,
    lam: float = 0.94,
    seed: int = 42
) -> dict:
    """
    End-to-end MCS pipeline on NLV paths.

    Steps
    -----
    1. Compute daily log returns from each NLV series.
    2. Align all series to a common date index (intersection).
    3. Compute EWMA-standardised Sharpe-proxy losses L_{i,t} = −r_{i,t} / σ_{i,t}.
    4. Run the MCS procedure on the T × M loss matrix.

    Parameters
    ----------
    nlv_paths   : dict mapping method name → pd.Series of daily NLV values.
                  Values may also be a DataFrame; 'nlv' column is extracted.
    methods     : list of method names to include (must be keys in nlv_paths).
    alpha       : MCS significance level.
    n_bootstraps: bootstrap resamples.
    lam         : EWMA decay factor.
    seed        : random seed.

    Returns
    -------
    MCS result dict (see mcs_test docstring).
    """
    # ── Step 1-2: build aligned log-return matrix ─────────────────────────────
    ret_dict: dict = {}
    for m in methods:
        nlv_s = nlv_paths[m]
        if isinstance(nlv_s, pd.DataFrame):
            nlv_s = nlv_s['nlv']
        log_ret = np.log(nlv_s / nlv_s.shift(1)).dropna()
        ret_dict[m] = log_ret

    # Intersect all date indices for a balanced panel
    common_idx = ret_dict[methods[0]].index
    for m in methods[1:]:
        common_idx = common_idx.intersection(ret_dict[m].index)

    # ── Step 3: Sharpe-proxy loss matrix (T × M) ──────────────────────────────
    T = len(common_idx)
    M = len(methods)
    loss_matrix = np.empty((T, M), dtype=np.float64)

    for k, m in enumerate(methods):
        ret_arr = ret_dict[m].reindex(common_idx).values.astype(np.float64)
        loss_matrix[:, k] = compute_sharpe_proxy_loss(ret_arr, lam=lam)

    # ── Step 4: Run MCS ───────────────────────────────────────────────────────
    return mcs_test(
        loss_matrix=loss_matrix,
        strategy_names=methods,
        alpha=alpha,
        n_bootstraps=n_bootstraps,
        seed=seed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plots and tables
# ─────────────────────────────────────────────────────────────────────────────

def plot_summary_figures(
    metrics_df: pd.DataFrame,
    nlv_paths: dict,
    leverage_grid: np.ndarray,
    save_dir: str = 'results/'
) -> None:
    """
    Figure-2-style two-panel plot:
      Upper : annualised log-growth rate vs leverage (one line per method).
      Lower : annualised Sharpe ratio vs leverage (one line per method).

    Both panels share the x-axis.  A vertical grey dashed line marks L = 1
    (no leverage).

    Parameters
    ----------
    metrics_df   : DataFrame with MultiIndex (method, leverage) as produced by
                   simulator.compute_leverage_metrics.
    nlv_paths    : dict method → leverage → NLV series (used for annotations).
    leverage_grid: array of leverage values.
    save_dir     : directory where 'leverage_summary.png' is written.
    """
    methods = metrics_df.index.get_level_values('method').unique()
    cmap = plt.cm.tab10
    colours = {m: cmap(i / max(len(methods) - 1, 1)) for i, m in enumerate(methods)}

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for method in methods:
        if method not in metrics_df.index.get_level_values('method'):
            continue
        sub = metrics_df.loc[method]
        x = sub.index.values.astype(float)
        col = colours[method]

        axes[0].plot(x, sub['log_growth_rate'].values, label=method, color=col, linewidth=1.4)
        axes[1].plot(x, sub['sharpe'].values, label=method, color=col, linewidth=1.4)

    for ax in axes:
        ax.axvline(1.0, color='grey', linestyle='--', linewidth=0.8)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel('Annualised log-growth rate', fontsize=11)
    axes[0].set_title('Log-Growth Rate vs Leverage', fontsize=12)
    axes[0].legend(fontsize=8, ncol=3, loc='upper left')

    axes[1].set_ylabel('Annualised Sharpe ratio', fontsize=11)
    axes[1].set_title('Sharpe Ratio vs Leverage', fontsize=12)
    axes[1].set_xlabel('Leverage', fontsize=11)

    fig.tight_layout()
    import os
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f'{save_dir}/leverage_summary.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def generate_results_table(
    metrics_df: pd.DataFrame,
    mcs_results: dict,
    save_path: str = 'results/table1.csv'
) -> pd.DataFrame:
    """
    Compile Table-1 style results: one row per strategy.

    Columns
    -------
    ell_liq   : first forced-liquidation leverage (blank if none).
    b_over_a  : incremental efficiency ratio in [0.5, 2.5].
    sharpe_3  : annualised Sharpe at leverage = 3.
    vol_3     : annualised volatility at leverage = 3.
    mdd_3     : maximum drawdown at leverage = 3.
    mcs_pval  : MCS p-value (1.0 for strategies in the superior set).
    in_mcs    : True if the strategy is in the MCS.

    Parameters
    ----------
    metrics_df  : DataFrame from compute_summary_metrics.
    mcs_results : dict from run_mcs_analysis / mcs_test.
    save_path   : where the CSV is written.

    Returns
    -------
    pd.DataFrame (also saved to save_path).
    """
    p_values = mcs_results.get('p_values', {})
    superior_set = set(mcs_results.get('superior_set', []))

    rows = []
    for method in metrics_df.index:
        row = metrics_df.loc[method].to_dict()
        row['method'] = method
        row['mcs_pval'] = p_values.get(method, np.nan)
        row['in_mcs'] = method in superior_set
        rows.append(row)

    table = pd.DataFrame(rows).set_index('method')

    # Reorder columns for readability
    col_order = ['ell_liq', 'b_over_a', 'sharpe_3', 'vol_3', 'mdd_3', 'mcs_pval', 'in_mcs']
    existing_cols = [c for c in col_order if c in table.columns]
    table = table[existing_cols]

    import os
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    table.to_csv(save_path)
    return table
