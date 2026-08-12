# Repository: Compact Neural Covariance Estimator Replication

## Overview
End-to-end replication of the compact neural covariance estimator for global minimum-variance (GMV) portfolio construction, leverage stress testing, and statistical validation.

## Key Architecture Decisions

### Neural Model (src/neural_model.py)
- **LagTransformLayer**: 5 trainable parameters (θ1..θ5)
- **SpectrumCleanerBiGRU**: BiGRU with hidden_size=16 per direction → affine + softplus head
- **SharedInverseVolMLP**: 1 hidden layer width=8, leaky ReLU (slope=0.01), softplus output
- **Total parameters**: exactly 2,175 (verified)
- **Training**: Adam lr=1e-4, decay 0.99^(1/500) per batch, clip=1.0, batch=32, 100 epochs, 500 steps/epoch

### Key Ambiguities (Frozen Defaults)
1. **Eigenvalue ordering**: ascending (smallest first) for BiGRU input
2. **Correlation normalization**: standard sample estimator (1/T, not 1/(T-1))
3. **Within-batch asset sampling**: random without replacement
4. **Leaky ReLU slope**: 0.01
5. **Yearly model count**: one model per evaluation year 2000-2024 (25 models total)
6. **Training delisting**: exclude assets with known delisting in next 5 days (look-ahead documented)

### Data Pipeline (src/data_utils.py)
- Massive API for daily OHLCV (adjusted close, open, high, low, volume)
- Universe: NYSE/NASDAQ common stocks + ADRs, top 1000 by market cap
- Lookback: 1200 trading days
- Returns: adjusted close-to-close log returns

### Benchmarks (src/benchmarks.py)
- EW, MCW, ERB, ERC (skfolio), HRP (skfolio), MLE+GMV, QIS+GMV, AO+GMV
- All use same daily top-1000 universe
- Long-only GMV QP via cvxpy
- skfolio enum: `RiskMeasure.VARIANCE` (all caps); `RiskBudgeting.fit(R)` and `HierarchicalRiskParity.fit(R)` take raw (T×n) return matrix directly; weights in `.weights_`
- QIS implemented as sklearn `LedoitWolf` (analytical oracle approximation); true QIS would need custom QuEST implementation
- AO: Marchenko-Pastur bulk eigenvalue replacement; σ² = tr(S)/n or mean per-asset var from calibration_data; bulk mask = [λ_min, λ_max] = σ²·(1±√q)²
- GMV jitter: adds `(1e-8 − min_eig)·I` when min eigenvalue < 1e-8; uses `cp.psd_wrap(Sigma)` for cvxpy
- Dispatcher method tags: 'ew','mcw','erb','erc','hrp','mle_gmv','qis_gmv','ao_gmv'

### Portfolio (src/portfolio.py)
- `compute_daily_weights`: extracts R via `get_return_matrix`, falls back to EW if < 60 obs
- Neural model interface: callable `model(R) → Sigma (n×n)`; year selected from `models_by_year[ref_date.year]`
- `run_daily_backtest`: iterates universe_by_date keys in [start_date, end_date]; outputs long-format DataFrame (date, asset, weight)
- MCW snapshot: uses most recent market_caps_df row on or before ref_date
- `_MIN_OBS = 60` global constant controls minimum observations guard

### Data Utils (src/data_utils.py)
- Massive Agg fields: open, high, low, close, volume, timestamp (Unix ms UTC)
- `get_return_matrix`: drops rows with any NaN after taking last `lookback` rows
- `build_eligible_universe`: 5 sequential filters (price, shares, history ≥ 90%, 30d ADV > 0, top-n market cap); uses most recent mc snapshot ≤ last_date
- `generate_synthetic_universe`: 1-factor model, betas ~ U(0.5, 1.5), market vol 10% ann, idio vol 20% ann, prices start at $100, volumes ~ LogNormal(13.8, 1.0)

### Leverage Simulator (src/simulator.py)
- Leverage sweep: 0.01 to 3.99 (step 0.01)
- Commission: $0.035/share (<300k/month), $0.020/share (>300k/month), min $0.35/ticket
- SEC fee: 1.157 bps on sells; Exchange/regulatory: 0.0845% of notional
- Interest: Fed Funds + 1.5% broker spread (360-day convention)
- Maintenance margin: 25% threshold, liquidate to 27%
- Stress price: max(low, 0.85 * min(open, close))
- Margin ratio: equity / gross long market value
- Simulation flow per day: (1) rebalance at open (integer shares, commission+fees),
  (2) intraday stress check → proportional liquidation if stressed margin < 25%,
  (3) mark-to-market at close, (4) dividends into cash, (5) overnight interest on borrowing
- `_liquidate_to_restore_margin`: sells proportionally at stress prices, targeting
  stressed_equity / new_stressed_lmv = 0.27 (sell V = lmv - equity/0.27)
- `compute_leverage_metrics`: MultiIndex (method, leverage) DataFrame
- `compute_efficiency_ratio`: OLS slope(mean_return)/slope(vol) in [0.5, 2.5] band
- `find_first_liquidation_leverage`: scans sorted leverage_grid for first liquidation_flag

### Statistical Testing (src/stats.py)
- MCS (Hansen-Lunde-Nason) at 5% significance
- EWMA volatility standardization: λ=0.94, initialized from var(first 20 obs)
- Sharpe-proxy loss: L_t = -r_t / σ_t (pre-period EWMA std)
- Stationary block bootstrap: 100,000 resamples via arch.bootstrap.StationaryBootstrap
  (falls back to pure-numpy Geometric-block implementation if arch unavailable)
- MCS implementation: streaming bootstrap generator (O(n_boot × m) memory per round),
  d_{i·,t} = (m·L_{i,t} - row_sum_t)/(m-1), max-statistic with bootstrap null centering
- Optimal block length: arch.bootstrap.optimal_block_length['stationary'], else ⌊T^(1/3)⌋
- `run_mcs_analysis`: aligns NLV series on intersection of dates, then runs full MCS pipeline
- `compute_summary_metrics`: accepts both NLV Series and full ledger DataFrames as lev_dict values

## Directory Structure
```
data/          - Data loading utilities (no raw data committed)
src/           - Core implementations
  neural_model.py     - Neural architecture + training
  data_utils.py       - Universe construction + return matrices
  benchmarks.py       - Covariance estimators + benchmark portfolios
  portfolio.py        - GMV QP construction
  simulator.py        - Leverage broker simulator
  stats.py            - MCS + statistical tests
exp/           - Experiment runners
  exp1_neural_cov.py  - Exp 1: neural cov training + backtest
  exp2_leverage.py    - Exp 2: leverage stress simulation
  exp3_stats.py       - Exp 3: MCS statistical validation
tests/         - pytest unit + integration tests
results/       - Output artifacts (tables, plots, RESULTS.md)
models/        - Yearly model checkpoints
```

## Environment
- Python 3.12, PyTorch 2.13 (CPU)
- cvxpy 1.7.5 for QP
- skfolio 0.6.0 for HRP/ERC
- arch 8.0.0 for bootstrap
- Massive API: set MASSIVE_API_KEY env var

## Running
```bash
# Full experiment pipeline
python exp/exp1_neural_cov.py
python exp/exp2_leverage.py
python exp/exp3_stats.py

# Tests only
pytest tests/ -v
```

## Experiment Scripts (exp/)

### exp1_neural_cov.py
- `run_experiment_1(use_synthetic, n_assets_synthetic, n_days_synthetic, fast_mode, save_dir)`
- fast_mode=True → 2 epochs, 50 steps/epoch; full → 100 epochs, 500 steps
- Outputs: `results/exp1_metrics.json`, `results/exp1_portfolio.png`, `models/model_synthetic.pt`
- Steps: verify param count → generate data → train → inference → GMV QP → benchmarks → metrics

### exp2_leverage.py
- `run_experiment_2(use_synthetic, fast_mode, save_dir)`
- fast_mode=True → leverage_grid=[1.0, 2.0, 3.0]; full → arange(0.01, 4.0, 0.01)
- Outputs: `results/exp2_leverage_metrics.csv`, `results/exp2_summary.json`, `results/leverage_curves.png`
- Uses SimulatorConfig defaults; wraps exceptions per (method, leverage) pair

### exp3_stats.py
- `run_experiment_3(nlv_paths, save_dir, n_bootstraps, seed)`
- `nlv_paths=None` → generates 5-method synthetic NLV paths (1260 days)
- fast_mode: n_bootstraps=1000; full replication: 100000
- Outputs: `results/exp3_results_table.csv`, `results/exp3_mcs_results.json`, `results/exp3_mcs_summary.png`

## Test Files (tests/)

### test_neural_model.py
- `TestParameterCount`: exact 2175 total; 5 Lag, 2145 BiGRU+head, 25 MLP
- `TestLagTransform`: shape (T,n), multiple sizes, no NaN output
- `TestSpectrumCleaner`: positive outputs, sizes [50,100,200,350]
- `TestSharedInverseVolMLP`: positive output, 25-param count
- `TestCompactNeuralCovEstimator`: forward shape, symmetry, GMV weights sum=1, get_neural_cov
- `TestFidelityChecks`: check_symmetry, check_weights_sum_to_one, check_positive_values

### test_benchmarks.py
- `TestBasicBenchmarks`: ew_weights sum/shape/values, mcw_weights sum/proportional
- `TestCovarianceEstimators`: mle/qis/ao symmetry and shape (500×20 R)
- `TestGMVQP`: sum=1, non-negative, single-asset edge case
- `TestBenchmarkDispatcher`: ew/erb/hrp/mle_gmv all sum to 1

### test_simulator.py
- `TestHelpers`: stress price (low vs floor), margin ratio, zero-GMV edge case
- `TestLeverageSimulator`: NLV positive, required columns, near-zero leverage

### test_stats.py
- `TestEWMAVolatility`: length, positivity, decay property, single value
- `TestSharpeProxyLoss`: length, sign of losses under negative returns
- `TestMCS`: required keys, non-empty superior set, p-values in [0,1], single strategy
- `TestMCSAnalysis`: end-to-end run_mcs_analysis with 2-strategy synthetic NLV

## Key Implementation Notes
- BiGRU input_size=4 (eigenvalue + q + sqrt_n + sqrt_T broadcast): 2×3×16×(4+16+2)=2112 params per BiGRU
- BiGRU affine head: 32→1 + bias = 33 params → total SpectrumCleanerBiGRU = 2145
- SharedInverseVolMLP: Linear(1,8)+bias=16, Linear(8,1)+bias=9 → 25 params total
- exp3 __main__ calls `run_experiment_3()` (no args) which defaults to synthetic NLV paths
