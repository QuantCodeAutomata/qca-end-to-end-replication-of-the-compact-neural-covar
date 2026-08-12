import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stats import (
    compute_ewma_volatility, compute_sharpe_proxy_loss,
    mcs_test, run_mcs_analysis
)


class TestEWMAVolatility:
    def test_output_length(self):
        r = np.random.randn(200) * 0.01
        sigma = compute_ewma_volatility(r, lam=0.94)
        assert len(sigma) == len(r)

    def test_positive_values(self):
        r = np.random.randn(200) * 0.01
        sigma = compute_ewma_volatility(r, lam=0.94)
        assert (sigma > 0).all()

    def test_decay_property(self):
        """EWMA should place more weight on recent observations.

        sigma[t] = sqrt(lam * sigma[t-1]^2 + (1-lam) * r[t-1]^2), so a shock
        at r[-2] propagates into sigma[-1].  sigma[-1] > sigma[0] confirms the
        EWMA reacts to recent shocks.
        """
        r = np.zeros(100)
        r[-2] = 0.1  # large shock one step before the end
        sigma = compute_ewma_volatility(r, lam=0.94)
        # sigma[-1] incorporates the shock at r[-2]; sigma[0] is initialised
        # from the zero returns, so sigma[-1] should be strictly larger.
        assert sigma[-1] > sigma[0]

    def test_single_value(self):
        r = np.array([0.01])
        sigma = compute_ewma_volatility(r)
        assert len(sigma) == 1
        assert sigma[0] > 0


class TestSharpeProxyLoss:
    def test_output_length(self):
        r = np.random.randn(200) * 0.01
        loss = compute_sharpe_proxy_loss(r)
        assert len(loss) == len(r)

    def test_negative_returns_give_positive_loss(self):
        """Loss should be positive when return is negative (we minimize loss)."""
        r = np.full(100, -0.01)  # constant negative returns
        loss = compute_sharpe_proxy_loss(r)
        # loss = -r/sigma, so negative r → positive loss
        assert (loss > 0).mean() > 0.5


class TestMCS:
    def setup_method(self):
        np.random.seed(42)
        n_obs = 500
        n_strategies = 4
        # Strategy 0 is clearly superior (lower loss)
        self.losses = np.random.randn(n_obs, n_strategies) * 0.01
        self.losses[:, 0] -= 0.005  # strategy 0 has lower expected loss
        self.names = ['superior', 'avg1', 'avg2', 'avg3']

    def test_returns_dict_with_required_keys(self):
        result = mcs_test(
            self.losses, self.names, alpha=0.05, n_bootstraps=500, seed=42
        )
        assert 'superior_set' in result
        assert 'p_values' in result

    def test_superior_set_nonempty(self):
        result = mcs_test(
            self.losses, self.names, alpha=0.05, n_bootstraps=500, seed=42
        )
        assert len(result['superior_set']) >= 1

    def test_p_values_in_range(self):
        result = mcs_test(
            self.losses, self.names, alpha=0.05, n_bootstraps=500, seed=42
        )
        for name, pval in result['p_values'].items():
            if not np.isnan(pval):
                assert 0.0 <= pval <= 1.0, f'p-value {pval} out of [0,1] for {name}'

    def test_single_strategy(self):
        losses = np.random.randn(100, 1)
        result = mcs_test(losses, ['only_one'], alpha=0.05, n_bootstraps=100)
        assert 'only_one' in result['superior_set']


class TestMCSAnalysis:
    def test_run_mcs_analysis(self):
        np.random.seed(42)
        n_days = 252
        dates = pd.date_range('2020-01-01', periods=n_days, freq='B')
        nlv_paths = {
            'strategy_a': pd.Series(np.exp(np.cumsum(np.random.randn(n_days) * 0.01 + 0.0005)), index=dates),
            'strategy_b': pd.Series(np.exp(np.cumsum(np.random.randn(n_days) * 0.015 + 0.0003)), index=dates),
        }
        result = run_mcs_analysis(nlv_paths, list(nlv_paths.keys()), n_bootstraps=200, seed=42)
        assert 'superior_set' in result
        assert len(result['superior_set']) >= 1
