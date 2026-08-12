# Compact Neural Covariance Estimator — End-to-End Replication

Replication of the compact neural architecture (~2 175 parameters) for daily covariance estimation,
long-only GMV portfolio construction, leverage-resilience stress testing, and statistical validation
via Model Confidence Set.

---

## Repository Structure

```
.
├── data/               # Data loading helpers (raw OHLCV fetched from Massive API, never committed)
├── src/                # Core implementation modules
│   ├── neural_model.py # LagTransformLayer · SpectrumCleanerBiGRU · SharedInverseVolMLP · training
│   ├── benchmarks.py   # EW · MCW · ERB · ERC · HRP · MLE-GMV · QIS-GMV · AO-GMV covariance/weights
│   ├── portfolio.py    # Long-only GMV quadratic program (cvxpy / scipy fallback)
│   ├── simulator.py    # Broker-style leverage simulator + accounting ledger
│   ├── stats.py        # EWMA volatility · Sharpe-proxy loss · MCS (Hansen–Lunde–Nason)
│   └── data_utils.py   # Return matrix builder · universe snapshots · Massive API fetcher
├── exp/                # Runnable experiment scripts
│   ├── exp1_neural_cov.py    # Architecture validation + daily GMV portfolio comparison
│   ├── exp2_leverage.py      # Leverage-resilience simulation with broker frictions
│   └── exp3_stats.py         # MCS statistical validation + leverage-efficiency summaries
├── tests/              # pytest test suite (55 tests)
│   ├── test_neural_model.py
│   ├── test_benchmarks.py
│   ├── test_simulator.py
│   └── test_stats.py
├── models/             # Yearly frozen model checkpoints (*.pt)
├── results/            # Output artifacts — metrics, plots, RESULTS.md
│   └── RESULTS.md      # Summary of all experiment findings
├── backtests/          # Daily weight / covariance / NLV ledger outputs
├── features/           # Cached daily universe snapshots and return matrices
├── AGENTS.md           # Repository-level knowledge for AI agents
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set the Massive API key (for live U.S. equity data)

```bash
export MASSIVE_API_KEY="your_key_here"
```

Without the key the experiments run in **synthetic fast-mode** (800 days × 50 assets) which is
suitable for architecture validation and CI.

### 3. Run experiments

```bash
python exp/exp1_neural_cov.py   # ~2 min (synthetic) / hours (full data)
python exp/exp2_leverage.py     # leverage-resilience sweep
python exp/exp3_stats.py        # MCS statistical validation
```

### 4. Run tests

```bash
pytest tests/ -v
```

---

## Experiments

### Experiment 1 — Neural Architecture & GMV Portfolio

Validates the compact NN (2 175 parameters) against EW, ERB, and HRP benchmarks.  
Key checks: architecture fidelity, covariance symmetry, weight positivity, loss stability.

### Experiment 2 — Leverage-Resilience Backtest

Broker-style simulator with commissions (0.035 $/share), SEC fees (1.157 bps on sells),
debit interest (Fed Funds + spread), intraday maintenance-margin (25 % floor, 27 % restore),
and forced proportional liquidation.  
Sweep: leverage 0.01 → 3.99 (0.01 steps); fast-mode uses 1.0, 2.0, 3.0.

### Experiment 3 — Statistical Validation (MCS)

EWMA (λ=0.94) standardized Sharpe-proxy losses, stationary block bootstrap (100 000 resamples),
Hansen–Lunde–Nason sequential elimination at α = 5 %.

---

## Key Design Decisions & Resolved Ambiguities

| Ambiguity | Resolution |
|---|---|
| Yearly model count | One model per evaluation year (25 for 2000–2024) |
| Eigenvalue ordering | Ascending (smallest first) |
| Sample correlation normalizer | N−1 Bessel-corrected |
| Asset sampling in batch | Random without replacement |
| Leaky-ReLU slope | 0.01 (PyTorch default) |
| Margin-ratio formula | Equity ÷ gross long market value |
| Fee currency | USD throughout |
| Annualization factor | 252 trading days |
| MCS loss function | −r_t / σ̂_t (negative EWMA-standardized return) |

---

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for detailed tables, plots, and findings.

Key results (synthetic fast-mode):

- **Parameter count**: 2 175 ✅  
- **Training loss**: stable ~0.0025 (no NaN)  
- **NN Sharpe at leverage 3**: 1.561 (best among tested methods)  
- **NN Vol at leverage 3**: 0.079 (lowest)  
- **NN MDD at leverage 3**: −0.088 (best drawdown control)  

---

## Citation / Reference

This repository replicates the methodology described in the compact neural covariance estimator paper.
All algorithmic details follow the paper's specification; resolved ambiguities are documented in
`AGENTS.md` and `results/RESULTS.md`.

Co-authored-by: openhands <openhands@all-hands.dev>
