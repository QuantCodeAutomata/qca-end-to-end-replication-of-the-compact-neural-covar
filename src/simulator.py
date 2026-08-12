"""
Leverage broker simulator for daily portfolio rebalancing with realistic margin
accounting: tiered commissions, SEC/exchange fees, Fed-Funds-linked interest,
intraday stress pricing, and maintenance-margin liquidation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dataclasses import dataclass, field
from typing import Optional
from scipy import stats as scipy_stats


@dataclass
class SimulatorConfig:
    """Configuration for leverage simulator."""
    initial_capital: float = 1_000_000.0
    commission_per_share_low: float = 0.035    # $/share below 300k shares/month
    commission_per_share_high: float = 0.020   # $/share above 300k shares/month
    commission_monthly_threshold: int = 300_000  # shares
    commission_min_per_ticket: float = 0.35
    exchange_fee_bps: float = 0.0845 / 100     # 0.0845% of notional (both sides)
    sec_fee_bps: float = 1.157 / 10_000        # 1.157 bps on sells only
    broker_spread: float = 0.015               # 1.5% above Fed Funds
    day_count: int = 360                       # interest day-count convention
    maintenance_margin: float = 0.25           # forced liquidation below 25%
    restore_margin: float = 0.27              # liquidate to restore 27% margin
    stress_floor_factor: float = 0.85         # intraday stress: 85% of min(open,close)


@dataclass
class SimulatorState:
    """Daily state of the simulator."""
    cash: float
    shares: dict                   # ticker → integer shares held
    nlv: float
    month_shares_traded: int       # running total for commission tiering
    liquidation_dates: list = field(default_factory=list)


def compute_stress_price(
    open_price: float,
    close_price: float,
    low_price: float,
    stress_factor: float = 0.85
) -> float:
    """
    Intraday stress price: max(low, 0.85 × min(open, close)).

    Models a conservative intraday low assuming prices can fall to 85% of the
    lower of open/close but no further than the observed daily low.
    """
    return max(low_price, stress_factor * min(open_price, close_price))


def compute_commission(
    shares_traded: int,
    month_shares_so_far: int,
    config: SimulatorConfig
) -> float:
    """
    Compute commission for a single ticket with monthly tiering.

    Below 300k cumulative shares this month → $0.035/share.
    Above 300k cumulative shares this month → $0.020/share.
    Minimum $0.35 per ticket.

    When a trade crosses the threshold, the shares are split: the portion
    that keeps the monthly total below 300k is charged at the low rate, and
    the remainder at the high rate.
    """
    threshold = config.commission_monthly_threshold
    low_rate = config.commission_per_share_low
    high_rate = config.commission_per_share_high

    if month_shares_so_far >= threshold:
        # Already past threshold — entire trade at high rate
        commission = shares_traded * high_rate
    elif month_shares_so_far + shares_traded <= threshold:
        # Entirely below threshold
        commission = shares_traded * low_rate
    else:
        # Trade straddles the threshold
        below = threshold - month_shares_so_far
        above = shares_traded - below
        commission = below * low_rate + above * high_rate

    return max(commission, config.commission_min_per_ticket)


def compute_margin_ratio(
    equity: float,
    gross_long_mv: float
) -> float:
    """
    Margin ratio = equity / gross_long_market_value.

    For an unlevered portfolio (equity = gross_lmv) this equals 1.0.
    For 2× leverage it equals 0.5; the maintenance threshold is 0.25 (4× leverage).
    Returns 1.0 when gross_long_mv is zero (no positions → fully liquid).
    """
    if gross_long_mv <= 0:
        return 1.0
    return equity / gross_long_mv


def _liquidate_to_restore_margin(
    shares: dict,
    cash: float,
    stress_prices: dict,
    stressed_lmv: float,
    stressed_equity: float,
    config: SimulatorConfig,
    month_shares_traded: int,
) -> tuple[dict, float, float, float, int]:
    """
    Forced proportional liquidation at stress prices until margin is restored.

    Sells each held asset proportionally by (sell_value / stressed_lmv), rounding
    down to integer shares. Returns updated (shares, cash, fees, liquidation_amount,
    month_shares_traded).

    Math:
        After selling assets worth V at stress prices with no fee impact on target:
            new_stressed_lmv = stressed_lmv − V
            target: stressed_equity / new_stressed_lmv = restore_margin
            → new_stressed_lmv = stressed_equity / restore_margin
            → V = stressed_lmv − stressed_equity / restore_margin
    """
    target_lmv = stressed_equity / config.restore_margin
    sell_value_needed = stressed_lmv - target_lmv

    if sell_value_needed <= 0 or stressed_lmv <= 0:
        return shares, cash, 0.0, 0.0, month_shares_traded

    frac_to_sell = min(sell_value_needed / stressed_lmv, 1.0)
    total_fees = 0.0
    total_proceeds = 0.0

    for ticker in list(shares.keys()):
        n_held = shares[ticker]
        sp = stress_prices.get(ticker, 0.0)
        if sp <= 0 or n_held <= 0:
            continue
        # Integer shares to sell (floor to avoid overshooting)
        n_sell = int(n_held * frac_to_sell)
        if n_sell <= 0:
            continue

        proceeds = n_sell * sp
        comm = compute_commission(n_sell, month_shares_traded, config)
        month_shares_traded += n_sell
        exch_fee = proceeds * config.exchange_fee_bps
        sec_fee = proceeds * config.sec_fee_bps
        fees = comm + exch_fee + sec_fee

        cash += proceeds - fees
        total_fees += fees
        total_proceeds += proceeds
        shares[ticker] -= n_sell
        if shares[ticker] == 0:
            del shares[ticker]

    return shares, cash, total_fees, total_proceeds, month_shares_traded


def run_leverage_simulation(
    weights_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    open_prices_df: pd.DataFrame,
    low_prices_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    fed_funds_series: pd.Series,
    leverage: float,
    config: SimulatorConfig = None,
    start_date: str = '2000-01-01',
    end_date: str = '2024-12-31'
) -> pd.DataFrame:
    """
    Run full daily leverage simulation for a single strategy at a given leverage.

    Simulation flow for each day t:
      1. Rebalance to target weights × leverage × NLV_{t-1} at open prices.
         Integer shares; commissions, exchange fees, and SEC fees are charged.
      2. Intraday stress check using stress_price = max(low, 0.85×min(open,close)).
         Forced proportional liquidation if stressed margin < 25%.
      3. Mark to market at close prices.
      4. Receive dividends on held shares (into cash).
      5. Pay overnight interest: max(0, -cash) × (fed_funds + spread) / 360.

    Parameters
    ----------
    weights_df : date × asset DataFrame of target portfolio weights (long-only, sum≤1).
    prices_df  : date × asset adjusted close prices.
    open_prices_df : date × asset raw open prices.
    low_prices_df  : date × asset daily low prices.
    dividends_df   : date × asset cash dividends per share.
    fed_funds_series : date → annualized Fed Funds rate (decimal, e.g. 0.05).
    leverage   : target gross long MV / NLV.
    config     : SimulatorConfig (defaults created if None).
    start_date, end_date : simulation window (inclusive).

    Returns
    -------
    pd.DataFrame indexed by date with columns:
        nlv, cash, gross_lmv, equity, margin_ratio, stressed_margin_ratio,
        fees, interest, dividends_received, liquidation_flag, liquidation_amount,
        log_return.
    """
    if config is None:
        config = SimulatorConfig()

    # Restrict to the requested date window
    dates = prices_df.loc[start_date:end_date].index

    cash = config.initial_capital
    shares: dict = {}       # ticker → integer shares
    month_shares_traded = 0
    prev_month: Optional[int] = None

    ledger: list[dict] = []
    prev_nlv = config.initial_capital

    for date in dates:
        # ── Monthly commission-tier reset ─────────────────────────────────────
        if date.month != prev_month:
            month_shares_traded = 0
            prev_month = date.month

        # ── Gather today's price data ─────────────────────────────────────────
        close_row = prices_df.loc[date]
        open_row = open_prices_df.loc[date]
        low_row = low_prices_df.loc[date]
        weights_row = weights_df.loc[date] if date in weights_df.index else pd.Series(dtype=float)
        div_row = dividends_df.loc[date] if date in dividends_df.index else pd.Series(dtype=float)
        fed_rate = float(fed_funds_series.get(date, 0.0))

        # Drop NaN prices to get today's tradeable universe
        open_valid = open_row.dropna()
        open_valid = open_valid[open_valid > 0]
        weights_valid = weights_row.dropna()

        # ── Step 1: Rebalance at open prices ─────────────────────────────────
        # NLV for sizing is computed using open prices for currently held shares
        current_open_lmv = sum(
            shares[t] * float(open_valid.get(t, 0.0)) for t in shares
        )
        nlv_for_sizing = cash + current_open_lmv  # equity at open

        # Target gross LMV = leverage × NLV
        target_gross_lmv = leverage * nlv_for_sizing

        # Compute integer target shares for each weighted asset
        target_shares: dict = {}
        for ticker, w in weights_valid.items():
            if ticker in open_valid.index and open_valid[ticker] > 0:
                dollar_alloc = float(w) * target_gross_lmv
                target_shares[ticker] = int(dollar_alloc / float(open_valid[ticker]))

        # Determine trades (all current + all target tickers)
        all_tickers = set(shares.keys()) | set(target_shares.keys())
        fees_today = 0.0

        for ticker in all_tickers:
            current_n = shares.get(ticker, 0)
            target_n = target_shares.get(ticker, 0)
            delta = target_n - current_n
            if delta == 0:
                continue

            price = float(open_valid.get(ticker, np.nan))
            if np.isnan(price) or price <= 0:
                continue

            n_abs = abs(delta)
            notional = price * n_abs

            # Per-ticket costs
            comm = compute_commission(n_abs, month_shares_traded, config)
            month_shares_traded += n_abs
            exch_fee = notional * config.exchange_fee_bps
            sec_fee = notional * config.sec_fee_bps if delta < 0 else 0.0
            ticket_cost = comm + exch_fee + sec_fee
            fees_today += ticket_cost

            if delta > 0:   # buy
                cash -= notional + ticket_cost
            else:           # sell
                cash += notional - ticket_cost

            shares[ticker] = current_n + delta
            if shares[ticker] == 0:
                del shares[ticker]

        # ── Step 2: Intraday stress check ─────────────────────────────────────
        # Compute stress price for every held position
        stress_prices: dict = {}
        stressed_lmv = 0.0
        for ticker, n in shares.items():
            op = float(open_valid.get(ticker, 0.0))
            cl = float(close_row.get(ticker, op))
            lo = float(low_row.get(ticker, op))
            sp = compute_stress_price(op, cl, lo, config.stress_floor_factor)
            stress_prices[ticker] = sp
            stressed_lmv += n * sp

        stressed_equity = cash + stressed_lmv
        stressed_margin = compute_margin_ratio(stressed_equity, stressed_lmv)

        liquidation_flag = False
        liquidation_amount = 0.0

        if stressed_margin < config.maintenance_margin and stressed_lmv > 0:
            liquidation_flag = True
            shares, cash, liq_fees, liquidation_amount, month_shares_traded = (
                _liquidate_to_restore_margin(
                    shares, cash, stress_prices,
                    stressed_lmv, stressed_equity,
                    config, month_shares_traded,
                )
            )
            fees_today += liq_fees
            # Recompute stressed quantities after liquidation
            stressed_lmv = sum(shares.get(t, 0) * stress_prices.get(t, 0.0) for t in shares)
            stressed_equity = cash + stressed_lmv
            stressed_margin = compute_margin_ratio(stressed_equity, stressed_lmv)

        # ── Step 3: Mark to market at close ──────────────────────────────────
        gross_lmv = 0.0
        for ticker, n in shares.items():
            cl = float(close_row.get(ticker, np.nan))
            if np.isnan(cl) or cl <= 0:
                # Fall back to open price if close is unavailable
                cl = float(open_valid.get(ticker, 0.0))
            gross_lmv += n * cl

        equity_close = cash + gross_lmv

        # ── Step 4: Dividends ─────────────────────────────────────────────────
        divs_received = 0.0
        for ticker, div_ps in div_row.items():
            if ticker in shares and not np.isnan(div_ps):
                divs_received += shares[ticker] * float(div_ps)
        cash += divs_received

        # ── Step 5: Overnight interest on borrowed amount ─────────────────────
        # Borrowed = max(0, gross_lmv - equity) = max(0, -cash_after_divs)
        borrowed = max(0.0, -(cash - gross_lmv))  # = max(0, -pre-div-cash)
        # Re-derive: after all trades, cash can be negative ↔ borrowing
        # More precisely: borrowed = max(0, gross_lmv - (cash + gross_lmv)) before divs
        # Easier: borrowed = max(0, -cash_before_dividends)
        cash_before_divs = cash - divs_received
        borrowed = max(0.0, -cash_before_divs)
        daily_rate = (fed_rate + config.broker_spread) / config.day_count
        interest = borrowed * daily_rate
        cash -= interest

        # ── Final NLV for day t ───────────────────────────────────────────────
        nlv = cash + gross_lmv          # NLV = equity after all adjustments
        margin_ratio = compute_margin_ratio(nlv, gross_lmv)

        log_ret = np.log(nlv / prev_nlv) if prev_nlv > 0 and nlv > 0 else np.nan
        prev_nlv = nlv

        ledger.append({
            'date': date,
            'nlv': nlv,
            'cash': cash,
            'gross_lmv': gross_lmv,
            'equity': nlv,
            'margin_ratio': margin_ratio,
            'stressed_margin_ratio': stressed_margin,
            'fees': fees_today,
            'interest': interest,
            'dividends_received': divs_received,
            'liquidation_flag': liquidation_flag,
            'liquidation_amount': liquidation_amount,
            'log_return': log_ret,
        })

    return pd.DataFrame(ledger).set_index('date')


def run_leverage_sweep(
    weights_by_method: dict,
    prices_df: pd.DataFrame,
    open_prices_df: pd.DataFrame,
    low_prices_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    fed_funds_series: pd.Series,
    leverage_grid: np.ndarray = None,
    config: SimulatorConfig = None,
    start_date: str = '2000-01-01',
    end_date: str = '2024-12-31'
) -> dict:
    """
    Run the full leverage sweep for all weighting methods.

    For each (method, leverage) pair, calls run_leverage_simulation and
    stores the resulting ledger DataFrame.

    Parameters
    ----------
    weights_by_method : dict mapping method name → date×asset weights DataFrame.
    leverage_grid     : array of leverage values; defaults to 0.01…3.99 step 0.01.

    Returns
    -------
    Nested dict: results[method][leverage] → ledger DataFrame.
    """
    if leverage_grid is None:
        leverage_grid = np.round(np.arange(0.01, 4.00, 0.01), 2)
    if config is None:
        config = SimulatorConfig()

    results: dict = {}
    for method, weights_df in weights_by_method.items():
        results[method] = {}
        for lev in leverage_grid:
            ledger = run_leverage_simulation(
                weights_df=weights_df,
                prices_df=prices_df,
                open_prices_df=open_prices_df,
                low_prices_df=low_prices_df,
                dividends_df=dividends_df,
                fed_funds_series=fed_funds_series,
                leverage=float(lev),
                config=config,
                start_date=start_date,
                end_date=end_date,
            )
            results[method][round(float(lev), 2)] = ledger

    return results


def compute_leverage_metrics(
    results: dict,
    leverage_grid: np.ndarray
) -> pd.DataFrame:
    """
    Compute annualized summary metrics for every (method, leverage) pair.

    Metrics
    -------
    log_growth_rate : annualized mean log return (252 × mean daily log return).
    sharpe          : annualized Sharpe on log returns (mean/std × √252).
    volatility      : annualized standard deviation of log returns (std × √252).
    max_drawdown    : peak-to-trough percentage drawdown (negative number).
    liquidation_count : number of days on which forced liquidation occurred.
    has_liquidation : True if any liquidation event occurred.

    Returns
    -------
    pd.DataFrame with MultiIndex (method, leverage).
    """
    records = []
    for method, lev_dict in results.items():
        for lev in leverage_grid:
            lev_key = round(float(lev), 2)
            if lev_key not in lev_dict:
                continue
            ledger = lev_dict[lev_key]
            log_ret = ledger['log_return'].dropna()

            if len(log_ret) == 0:
                continue

            ann_mean = log_ret.mean() * 252
            ann_vol = log_ret.std() * np.sqrt(252)
            sharpe = ann_mean / ann_vol if ann_vol > 0 else np.nan

            # Max drawdown from NLV series
            nlv = ledger['nlv']
            rolling_peak = nlv.cummax()
            drawdowns = (nlv - rolling_peak) / rolling_peak
            mdd = float(drawdowns.min())

            liq_count = int(ledger['liquidation_flag'].sum())

            records.append({
                'method': method,
                'leverage': lev_key,
                'log_growth_rate': ann_mean,
                'sharpe': sharpe,
                'volatility': ann_vol,
                'max_drawdown': mdd,
                'liquidation_count': liq_count,
                'has_liquidation': liq_count > 0,
            })

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.set_index(['method', 'leverage'])


def find_first_liquidation_leverage(
    results: dict,
    leverage_grid: np.ndarray
) -> dict:
    """
    Find the lowest leverage at which a forced liquidation occurs for each method.

    Returns
    -------
    dict mapping method → first liquidation leverage (or np.nan if never).
    """
    first_liq: dict = {}
    for method, lev_dict in results.items():
        found = np.nan
        for lev in sorted(leverage_grid):
            lev_key = round(float(lev), 2)
            if lev_key not in lev_dict:
                continue
            ledger = lev_dict[lev_key]
            if ledger['liquidation_flag'].any():
                found = lev_key
                break
        first_liq[method] = found
    return first_liq


def compute_efficiency_ratio(
    metrics_df: pd.DataFrame,
    leverage_low: float = 0.5,
    leverage_high: float = 2.5
) -> pd.DataFrame:
    """
    Compute incremental efficiency ratio b/a in the leverage band [low, high].

    For each method, OLS-fits two lines against leverage:
      volatility      = a × leverage + c₁   (slope a)
      log_growth_rate = b × leverage + c₂   (slope b)

    Returns b/a: how much additional expected return is obtained per unit of
    additional risk as leverage increases.

    Returns
    -------
    pd.DataFrame with index = method and column 'b_over_a'.
    """
    records = []
    for method in metrics_df.index.get_level_values('method').unique():
        sub = metrics_df.loc[method]
        mask = (sub.index >= leverage_low) & (sub.index <= leverage_high)
        sub = sub.loc[mask]

        if len(sub) < 2:
            records.append({'method': method, 'b_over_a': np.nan})
            continue

        x = sub.index.values.astype(float)

        # OLS slope for volatility (a) and mean return (b)
        slope_a, _, _, _, _ = scipy_stats.linregress(x, sub['volatility'].values)
        slope_b, _, _, _, _ = scipy_stats.linregress(x, sub['log_growth_rate'].values)

        b_over_a = slope_b / slope_a if slope_a != 0 else np.nan
        records.append({'method': method, 'b_over_a': b_over_a})

    return pd.DataFrame(records).set_index('method')


def plot_leverage_curves(
    metrics_df: pd.DataFrame,
    save_path: str = 'results/leverage_curves.png'
) -> None:
    """
    Two-panel figure: log-growth rate (top) and Sharpe ratio (bottom) vs leverage.

    One coloured line per method. Vertical dashed line at leverage=1 (unlevered).
    """
    methods = metrics_df.index.get_level_values('method').unique()
    cmap = plt.cm.tab10
    colours = {m: cmap(i / max(len(methods) - 1, 1)) for i, m in enumerate(methods)}

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for method in methods:
        sub = metrics_df.loc[method]
        lev = sub.index.values
        col = colours[method]
        axes[0].plot(lev, sub['log_growth_rate'], label=method, color=col)
        axes[1].plot(lev, sub['sharpe'], label=method, color=col)

    for ax in axes:
        ax.axvline(1.0, color='grey', linestyle='--', linewidth=0.8, label='L=1')
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('Annualised log-growth rate')
    axes[0].set_title('Log-Growth Rate vs Leverage')
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].set_ylabel('Annualised Sharpe ratio')
    axes[1].set_title('Sharpe Ratio vs Leverage')
    axes[1].set_xlabel('Leverage')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_stress_illustration(
    results: dict,
    leverage: float = 3.4,
    methods: list = None,
    save_path: str = 'results/stress_illustration.png'
) -> None:
    """
    Plot NLV time series at the given leverage for a subset of methods.

    Liquidation dates are overlaid as vertical red lines (dashed).
    Useful for comparing behaviour near the liquidation boundary.

    Parameters
    ----------
    leverage : which leverage level to plot (must exist in results).
    methods  : list of method names to include; defaults to all available.
    """
    lev_key = round(float(leverage), 2)
    if methods is None:
        methods = list(results.keys())

    fig, ax = plt.subplots(figsize=(12, 5))
    cmap = plt.cm.tab10

    for i, method in enumerate(methods):
        if method not in results or lev_key not in results[method]:
            continue
        ledger = results[method][lev_key]
        col = cmap(i / max(len(methods) - 1, 1))

        nlv = ledger['nlv']
        ax.plot(nlv.index, nlv.values / nlv.iloc[0], label=method, color=col)

        # Vertical lines at forced liquidation dates
        liq_dates = ledger.index[ledger['liquidation_flag']]
        for d in liq_dates:
            ax.axvline(d, color=col, linestyle='--', linewidth=0.6, alpha=0.7)

    ax.set_xlabel('Date')
    ax.set_ylabel('Normalised NLV (base = 1)')
    ax.set_title(f'NLV Paths at Leverage = {leverage:.1f}  (dashed = liquidation event)')
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
