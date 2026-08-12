"""
Exp 3: Statistical Validation via Model Confidence Set

Consumes daily backtest outputs and applies MCS testing,
EWMA-standardized Sharpe-proxy losses, and summary metrics.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import json
from pathlib import Path

from src.stats import (
    compute_ewma_volatility, compute_sharpe_proxy_loss,
    mcs_test, compute_summary_metrics, run_mcs_analysis,
    plot_summary_figures, generate_results_table
)

def run_experiment_3(
    nlv_paths: dict = None,   # method → pd.Series of NLV; None = generate synthetic
    save_dir: str = 'results',
    n_bootstraps: int = 1000,  # reduced for fast mode
    seed: int = 42
):
    """
    Main experiment 3 runner.
    If nlv_paths is None, generates synthetic NLV paths for validation.
    n_bootstraps: use 1000 for fast mode, 100000 for full replication.
    """
    print('=== Experiment 3: Statistical Validation (MCS) ===')
    Path(save_dir).mkdir(exist_ok=True)

    if nlv_paths is None:
        # Generate synthetic NLV paths for validation
        print('Generating synthetic NLV paths...')
        np.random.seed(seed)
        n_days = 252 * 5
        dates = pd.date_range('2000-01-01', periods=n_days, freq='B')
        methods = ['nn', 'ew', 'hrp', 'erc', 'mle_gmv']
        nlv_paths = {}
        base_vol = {'nn': 0.08, 'ew': 0.15, 'hrp': 0.12, 'erc': 0.13, 'mle_gmv': 0.14}
        for method in methods:
            daily_vol = base_vol.get(method, 0.12) / np.sqrt(252)
            r = np.random.randn(n_days) * daily_vol + 0.0003
            nlv = 1_000_000 * np.exp(np.cumsum(r))
            nlv_paths[method] = pd.Series(nlv, index=dates, name=method)

    methods = list(nlv_paths.keys())
    print(f'Methods: {methods}')
    print(f'NLV path length: {len(next(iter(nlv_paths.values())))}')

    # Run MCS analysis
    print(f'Running MCS with {n_bootstraps} bootstraps...')
    mcs_results = run_mcs_analysis(
        nlv_paths=nlv_paths,
        methods=methods,
        alpha=0.05,
        n_bootstraps=n_bootstraps,
        seed=seed
    )

    print(f'MCS Superior Set: {mcs_results.get("superior_set", [])}')

    # Compute summary metrics (simplified from NLV at leverage=3)
    # In full pipeline, this comes from run_leverage_simulation output
    summary_metrics = {}
    for method, nlv_series in nlv_paths.items():
        log_returns = np.diff(np.log(nlv_series.values))
        ann_vol = np.std(log_returns) * np.sqrt(252)
        ann_ret = np.mean(log_returns) * 252
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        nlv_vals = nlv_series.values
        running_max = np.maximum.accumulate(nlv_vals)
        mdd = np.min((nlv_vals - running_max) / running_max)
        pval = mcs_results.get('p_values', {}).get(method, float('nan'))
        summary_metrics[method] = {
            'vol_3': round(ann_vol, 4),
            'sharpe_3': round(sharpe, 4),
            'mdd_3': round(mdd, 4),
            'mcs_pval': pval,
            'in_superior_set': method in mcs_results.get('superior_set', [])
        }

    # Build and save Table 1 style output
    results_df = pd.DataFrame(summary_metrics).T
    results_df.index.name = 'method'
    results_df.to_csv(f'{save_dir}/exp3_results_table.csv')
    print(f'Results table saved to {save_dir}/exp3_results_table.csv')
    print('\nResults Table:')
    print(results_df.to_string())

    # Save MCS details
    mcs_save = {
        'superior_set': mcs_results.get('superior_set', []),
        'p_values': {k: float(v) if not np.isnan(v) else None
                    for k, v in mcs_results.get('p_values', {}).items()},
        'n_bootstraps': n_bootstraps,
        'alpha': 0.05,
        'ewma_lambda': 0.94,
        'loss_type': 'negative_ewma_standardized_return'
    }
    with open(f'{save_dir}/exp3_mcs_results.json', 'w') as f:
        json.dump(mcs_save, f, indent=2)
    print(f'MCS results saved to {save_dir}/exp3_mcs_results.json')

    # Visualization
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        for method, nlv_series in nlv_paths.items():
            log_returns = np.diff(np.log(nlv_series.values))
            ann_vol = np.std(log_returns) * np.sqrt(252)
            ann_ret = np.mean(log_returns) * 252
            sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
            axes[0].plot(nlv_series.index, np.log(nlv_series / nlv_series.iloc[0]), label=method)
            axes[1].axhline(sharpe, label=f'{method} ({sharpe:.2f})', linestyle='--')
        axes[0].set_title('Log Growth of NLV (at Leverage 3)')
        axes[0].set_ylabel('Log Growth')
        axes[0].legend()
        axes[1].set_title('Annualized Sharpe Ratio')
        axes[1].set_ylabel('Sharpe')
        axes[1].legend()
        plt.tight_layout()
        plt.savefig(f'{save_dir}/exp3_mcs_summary.png', dpi=100, bbox_inches='tight')
        plt.close()
        print(f'Summary plot saved to {save_dir}/exp3_mcs_summary.png')
    except Exception as e:
        print(f'Plot warning: {e}')

    return summary_metrics, mcs_results

if __name__ == '__main__':
    summary, mcs = run_experiment_3()
    print('\nExp 3 complete.')
