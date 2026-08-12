"""
Exp 2: Leverage-Resilience Backtest with Trading Frictions

Simulates leveraged daily portfolios under broker-style frictions
for all methods across leverage sweep 0.01 to 3.99.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import json
from pathlib import Path

from src.simulator import (
    SimulatorConfig, run_leverage_simulation,
    compute_leverage_metrics, find_first_liquidation_leverage,
    compute_efficiency_ratio, plot_leverage_curves, plot_stress_illustration
)
from src.data_utils import generate_synthetic_universe, compute_returns
from src.benchmarks import compute_benchmark_weights

METHODS = ['nn', 'ew', 'mcw', 'erb', 'erc', 'hrp', 'mle_gmv', 'qis_gmv', 'ao_gmv']

def run_experiment_2(
    use_synthetic: bool = True,
    fast_mode: bool = True,
    save_dir: str = 'results'
):
    """
    Main experiment 2 runner.
    fast_mode: reduced leverage grid (3 levels) and shorter history for quick validation.
    """
    print('=== Experiment 2: Leverage Stress Simulation ===')
    Path(save_dir).mkdir(exist_ok=True)

    # Generate or load data
    if use_synthetic:
        prices_df, volumes_df = generate_synthetic_universe(
            n_assets=30, n_days=500, seed=42
        )
        returns_df = compute_returns(prices_df, log_returns=False)  # simple returns for simulator
        assets = list(prices_df.columns)

        # Synthetic open/low prices (simplified)
        open_prices_df = prices_df * (1 + np.random.randn(*prices_df.shape) * 0.005)
        low_prices_df = prices_df * (1 - np.abs(np.random.randn(*prices_df.shape) * 0.01))
        dividends_df = pd.DataFrame(0.0, index=prices_df.index, columns=prices_df.columns)

        # Synthetic Fed Funds
        fed_funds_series = pd.Series(
            0.05, index=prices_df.index, name='fed_funds'
        )

    # Compute benchmark weights for last window
    n = len(assets)
    R_window = returns_df[assets].iloc[-252:].values
    if R_window.shape[0] < 50:
        R_window = returns_df[assets].values

    weights_by_method = {}
    for method in ['ew', 'erb', 'hrp']:
        try:
            w = compute_benchmark_weights(method, R_window)
            # Build constant-weight DataFrame
            weights_by_method[method] = pd.DataFrame(
                np.tile(w, (len(prices_df), 1)),
                index=prices_df.index,
                columns=assets
            )
        except Exception as e:
            print(f'Warning: {method} failed: {e}, using EW')
            w = np.ones(n) / n
            weights_by_method[method] = pd.DataFrame(
                np.tile(w, (len(prices_df), 1)),
                index=prices_df.index,
                columns=assets
            )

    config = SimulatorConfig()
    leverage_grid = np.array([1.0, 2.0, 3.0]) if fast_mode else np.round(np.arange(0.01, 4.0, 0.01), 2)

    # Run simulations
    all_results = {}
    for method in list(weights_by_method.keys()):
        print(f'Simulating {method}...')
        all_results[method] = {}
        for lev in leverage_grid:
            try:
                ledger = run_leverage_simulation(
                    weights_df=weights_by_method[method],
                    prices_df=prices_df,
                    open_prices_df=open_prices_df,
                    low_prices_df=low_prices_df,
                    dividends_df=dividends_df,
                    fed_funds_series=fed_funds_series,
                    leverage=lev,
                    config=config
                )
                all_results[method][lev] = ledger
            except Exception as e:
                print(f'  {method} lev={lev}: {e}')

    # Compute metrics
    if all_results:
        metrics_df = compute_leverage_metrics(all_results, leverage_grid)
        liq_leverage = find_first_liquidation_leverage(all_results, leverage_grid)
        efficiency = compute_efficiency_ratio(metrics_df)

        # Save results
        if metrics_df is not None and not metrics_df.empty:
            metrics_df.to_csv(f'{save_dir}/exp2_leverage_metrics.csv')

        summary = {}
        for method in list(weights_by_method.keys()):
            # efficiency is a DataFrame indexed by method with column 'b_over_a'
            if hasattr(efficiency, 'loc') and method in efficiency.index:
                eff_val = float(efficiency.loc[method, 'b_over_a'])
            elif isinstance(efficiency, dict):
                eff_val = float(efficiency.get(method, float('nan')))
            else:
                eff_val = float('nan')

            summary[method] = {
                'first_liq_leverage': float(liq_leverage.get(method, float('nan'))),
                'efficiency_ratio': eff_val,
            }

        with open(f'{save_dir}/exp2_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        print(f'Exp 2 summary saved to {save_dir}/exp2_summary.json')

        # Plot leverage curves
        try:
            if metrics_df is not None and not metrics_df.empty:
                plot_leverage_curves(metrics_df, save_path=f'{save_dir}/leverage_curves.png')
                print(f'Leverage curves plot saved to {save_dir}/leverage_curves.png')
        except Exception as e:
            print(f'Leverage curves plot warning: {e}')

        # Plot stress illustration at highest available leverage
        try:
            stress_lev = float(sorted(leverage_grid)[-1])
            plot_stress_illustration(
                all_results,
                leverage=stress_lev,
                save_path=f'{save_dir}/stress_illustration.png'
            )
            print(f'Stress illustration saved to {save_dir}/stress_illustration.png')
        except Exception as e:
            print(f'Stress illustration warning: {e}')

        return summary, all_results
    return {}, {}

if __name__ == '__main__':
    summary, results = run_experiment_2(use_synthetic=True, fast_mode=True)
    print('\nExp 2 Summary:')
    for method, vals in summary.items():
        print(f'  {method}: {vals}')
