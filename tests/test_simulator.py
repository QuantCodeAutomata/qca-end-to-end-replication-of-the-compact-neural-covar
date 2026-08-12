import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulator import (
    SimulatorConfig, compute_stress_price, compute_margin_ratio,
    run_leverage_simulation, compute_leverage_metrics, find_first_liquidation_leverage
)


class TestHelpers:
    def test_stress_price_uses_low(self):
        # low > 0.85 * min(open, close)
        p = compute_stress_price(open_price=100, close_price=100, low_price=90)
        assert p == 90

    def test_stress_price_uses_floor(self):
        # low < 0.85 * min(open, close)
        p = compute_stress_price(open_price=100, close_price=100, low_price=50)
        assert p == pytest.approx(85.0)

    def test_margin_ratio(self):
        r = compute_margin_ratio(equity=250, gross_long_mv=1000)
        assert r == pytest.approx(0.25)

    def test_margin_ratio_zero_gmv(self):
        r = compute_margin_ratio(equity=100, gross_long_mv=0)
        assert r == 1.0


class TestLeverageSimulator:
    def setup_method(self):
        n_assets = 5
        n_days = 60
        np.random.seed(42)
        dates = pd.date_range('2020-01-02', periods=n_days, freq='B')

        # Construct synthetic prices
        returns = np.random.randn(n_days, n_assets) * 0.01
        prices_arr = 100 * np.exp(np.cumsum(returns, axis=0))
        tickers = [f'A{i}' for i in range(n_assets)]

        self.prices_df = pd.DataFrame(prices_arr, index=dates, columns=tickers)
        self.open_df = self.prices_df * (1 + np.random.randn(n_days, n_assets) * 0.002)
        self.low_df = self.prices_df * (1 - np.abs(np.random.randn(n_days, n_assets) * 0.005))
        self.dividends_df = pd.DataFrame(0.0, index=dates, columns=tickers)
        self.fed_funds = pd.Series(0.05, index=dates)

        w = np.ones(n_assets) / n_assets
        self.weights_df = pd.DataFrame(
            np.tile(w, (n_days, 1)), index=dates, columns=tickers
        )

    def test_nlv_positive(self):
        ledger = run_leverage_simulation(
            self.weights_df, self.prices_df, self.open_df,
            self.low_df, self.dividends_df, self.fed_funds,
            leverage=1.0
        )
        assert (ledger['nlv'] > 0).all(), 'NLV should remain positive'

    def test_ledger_has_required_columns(self):
        ledger = run_leverage_simulation(
            self.weights_df, self.prices_df, self.open_df,
            self.low_df, self.dividends_df, self.fed_funds,
            leverage=1.0
        )
        for col in ['nlv', 'cash', 'margin_ratio', 'liquidation_flag', 'log_return']:
            assert col in ledger.columns, f'Missing column: {col}'

    def test_zero_leverage(self):
        ledger = run_leverage_simulation(
            self.weights_df, self.prices_df, self.open_df,
            self.low_df, self.dividends_df, self.fed_funds,
            leverage=0.01
        )
        assert ledger is not None
