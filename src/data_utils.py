"""Data fetching, universe construction, and return matrix utilities.

Provides:
- Massive API wrappers for daily OHLCV bars
- Universe eligibility filtering (price, shares, liquidity, market-cap rank)
- Return matrix extraction for model training / covariance estimation
- Synthetic data generator for offline testing
"""

import logging
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from massive import RESTClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


def get_massive_client() -> RESTClient:
    """Return a Massive RESTClient authenticated via MASSIVE_API_KEY env var."""
    return RESTClient(api_key=os.getenv("MASSIVE_API_KEY", ""))


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------


def fetch_daily_ohlcv(
    ticker: str,
    from_date: str,
    to_date: str,
    adjusted: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted daily bars from the Massive API with automatic pagination.

    Parameters
    ----------
    ticker:
        Equity ticker symbol (e.g. ``'AAPL'``).
    from_date:
        Start date in ``'YYYY-MM-DD'`` format (inclusive).
    to_date:
        End date in ``'YYYY-MM-DD'`` format (inclusive).
    adjusted:
        Whether to return split/dividend-adjusted prices.

    Returns
    -------
    pd.DataFrame
        Columns: ``date`` (pd.Timestamp), ``open``, ``high``, ``low``,
        ``close``, ``volume``. Sorted ascending by date.  Empty DataFrame if
        no data is available.
    """
    client = get_massive_client()
    rows: list[dict] = []

    try:
        for agg in client.list_aggs(
            ticker,
            multiplier=1,
            timespan="day",
            from_=from_date,
            to=to_date,
            adjusted=adjusted,
            limit=50_000,
        ):
            # Massive returns Unix milliseconds in UTC
            date = datetime.fromtimestamp(agg.timestamp / 1_000, tz=timezone.utc).date()
            rows.append(
                {
                    "date": pd.Timestamp(date),
                    "open": agg.open,
                    "high": agg.high,
                    "low": agg.low,
                    "close": agg.close,
                    "volume": agg.volume,
                }
            )
    except Exception as exc:
        logger.warning("fetch_daily_ohlcv(%s): %s", ticker, exc)

    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def fetch_universe_returns(
    tickers: list[str],
    from_date: str,
    to_date: str,
) -> pd.DataFrame:
    """Fetch adjusted close prices for all tickers and compute log returns.

    Failed tickers are silently skipped and logged at WARNING level.

    Parameters
    ----------
    tickers:
        List of equity ticker symbols.
    from_date:
        Start date in ``'YYYY-MM-DD'`` format.
    to_date:
        End date in ``'YYYY-MM-DD'`` format.

    Returns
    -------
    pd.DataFrame
        Indexed by ``pd.Timestamp`` date, one column per ticker.  Values are
        log returns; the first row for each ticker is NaN.
    """
    close_series: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            df = fetch_daily_ohlcv(ticker, from_date, to_date)
            if not df.empty:
                close_series[ticker] = df.set_index("date")["close"]
        except Exception as exc:
            logger.warning("fetch_universe_returns – skipping %s: %s", ticker, exc)

    if not close_series:
        return pd.DataFrame()

    prices_df = pd.DataFrame(close_series)
    prices_df.index.name = "date"
    return np.log(prices_df / prices_df.shift(1))


# ---------------------------------------------------------------------------
# Universe construction
# ---------------------------------------------------------------------------


def build_eligible_universe(
    prices_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    shares_outstanding: pd.Series,
    market_cap: pd.DataFrame,
    reference_date: pd.Timestamp,
    lookback_days: int = 1200,
    min_price: float = 10.0,
    max_price: float = 2000.0,
    min_shares: float = 5_000_000,
    top_n: int = 1000,
) -> list[str]:
    """Build the eligible universe using only information available at ``reference_date - 1``.

    Filters applied in order (all evaluated on the last available prior day):

    1. **Price range** ``[min_price, max_price]`` – removes penny stocks and
       very-high-price instruments whose returns are dominated by tick noise.
    2. **Shares outstanding** ``>= min_shares`` – excludes micro-caps.
    3. **Return history** – asset must have data for at least 90 % of the
       ``lookback_days`` window so the return matrix is well-populated.
    4. **Liquidity** – 30-day average daily volume must be strictly positive.
    5. **Market-cap rank** – keep the top ``top_n`` assets by market cap.

    Parameters
    ----------
    prices_df:
        Adjusted close prices, shape ``(dates × assets)``.
    volume_df:
        Daily share volumes, shape ``(dates × assets)``.
    shares_outstanding:
        Ticker → total shares outstanding (time-invariant snapshot).
    market_cap:
        Market capitalisation, shape ``(dates × assets)``.
    reference_date:
        Portfolio construction date; only data *strictly before* this date
        is used (point-in-time safety).
    lookback_days:
        Minimum required trading-day history.
    min_price, max_price:
        Inclusive price-range bounds in USD.
    min_shares:
        Minimum shares outstanding.
    top_n:
        Number of assets to retain after market-cap ranking.

    Returns
    -------
    list[str]
        Eligible ticker symbols, ordered by descending market cap.
    """
    # All data must be strictly prior to reference_date
    prior_dates = prices_df.index[prices_df.index < reference_date]
    if len(prior_dates) == 0:
        return []

    last_date = prior_dates[-1]

    # --- 1. Price range ---
    last_prices = prices_df.loc[last_date]
    price_mask = (last_prices >= min_price) & (last_prices <= max_price)
    eligible: list[str] = price_mask[price_mask].index.tolist()

    # --- 2. Shares outstanding ---
    if shares_outstanding is not None and len(shares_outstanding) > 0:
        eligible = [
            t for t in eligible
            if shares_outstanding.get(t, 0.0) >= min_shares
        ]

    # --- 3. Sufficient return history (≥ 90% of lookback_days) ---
    window_dates = prior_dates[-lookback_days:]
    min_obs = int(lookback_days * 0.9)
    eligible = [
        t for t in eligible
        if t in prices_df.columns
        and int(prices_df.loc[window_dates, t].notna().sum()) >= min_obs
    ]

    # --- 4. Liquidity: positive 30-day average daily volume ---
    if not volume_df.empty:
        vol_dates = prior_dates[-30:]
        vol_cols = [t for t in eligible if t in volume_df.columns]
        if vol_cols:
            avg_vol = volume_df.loc[
                volume_df.index.isin(vol_dates), vol_cols
            ].mean()
            eligible = [t for t in eligible if avg_vol.get(t, 0.0) > 0.0]

    # --- 5. Market-cap top-n rank ---
    if not market_cap.empty:
        # Use most recent market-cap snapshot on or before last_date
        mc_dates = market_cap.index[market_cap.index <= last_date]
        if len(mc_dates) > 0:
            mc_last_date = mc_dates[-1]
            mc_cols = [t for t in eligible if t in market_cap.columns]
            mc_snap = market_cap.loc[mc_last_date, mc_cols].dropna()
            top_assets = set(mc_snap.nlargest(top_n).index.tolist())
            eligible = [t for t in eligible if t in top_assets]

    return eligible


# ---------------------------------------------------------------------------
# Return computation helpers
# ---------------------------------------------------------------------------


def compute_returns(
    prices_df: pd.DataFrame,
    log_returns: bool = True,
) -> pd.DataFrame:
    """Compute close-to-close returns from an adjusted price DataFrame.

    Parameters
    ----------
    prices_df:
        Adjusted close prices, shape ``(dates × assets)``.
    log_returns:
        If ``True`` (default) compute log returns ``ln(p_t / p_{t-1})``;
        otherwise compute simple percentage returns.

    Returns
    -------
    pd.DataFrame
        Same shape as ``prices_df``; the first row is NaN.
    """
    if log_returns:
        return np.log(prices_df / prices_df.shift(1))
    return prices_df.pct_change()


def get_return_matrix(
    returns_df: pd.DataFrame,
    assets: list[str],
    end_date: pd.Timestamp,
    lookback: int = 1200,
) -> np.ndarray:
    """Extract a ``(T × n)`` return matrix ending at ``end_date`` (inclusive).

    Only assets present in ``returns_df.columns`` are included.  Rows where
    *any* selected asset has a NaN return are dropped so the output is always
    a dense numeric array.  The returned ``T`` may be less than ``lookback``
    when data is sparse.

    Parameters
    ----------
    returns_df:
        Log (or simple) returns, shape ``(all_dates × all_assets)``.
    assets:
        Ordered list of asset identifiers to extract.
    end_date:
        Last date to include (inclusive).
    lookback:
        Maximum number of trading-day rows to return.

    Returns
    -------
    np.ndarray
        Dense float array of shape ``(T, n)`` where ``T ≤ lookback`` and
        ``n = len([a for a in assets if a in returns_df.columns])``.
    """
    available_assets = [a for a in assets if a in returns_df.columns]
    sub = returns_df.loc[returns_df.index <= end_date, available_assets]
    # Take the last `lookback` rows then drop any row with a NaN
    sub = sub.iloc[-lookback:].dropna(how="any")
    return sub.to_numpy(dtype=float)


def remove_correlated_pairs(
    returns_df: pd.DataFrame,
    assets: list[str],
    corr_threshold: float = 0.95,
) -> list[str]:
    """Remove one asset from each pair whose Pearson correlation exceeds the threshold.

    Scans the upper triangle of the full-sample correlation matrix.  When a
    correlated pair ``(i, j)`` is found, asset ``j`` (higher column index) is
    marked for removal.  Assets already marked are not used as reference points
    in subsequent comparisons.

    Parameters
    ----------
    returns_df:
        Log returns, shape ``(dates × assets)``.
    assets:
        Candidate asset list; only those present in ``returns_df`` are used.
    corr_threshold:
        Absolute correlation threshold above which one asset is dropped.

    Returns
    -------
    list[str]
        Filtered asset list (subset of ``assets``), preserving original order.
    """
    available = [a for a in assets if a in returns_df.columns]
    if len(available) < 2:
        return available

    corr = returns_df[available].corr().to_numpy()
    n = len(available)
    drop: set[int] = set()

    for i in range(n):
        if i in drop:
            continue
        for j in range(i + 1, n):
            if j in drop:
                continue
            if abs(corr[i, j]) > corr_threshold:
                drop.add(j)

    return [a for idx, a in enumerate(available) if idx not in drop]


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------


def generate_synthetic_universe(
    n_assets: int = 100,
    n_days: int = 1500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic price and volume data for offline testing.

    Simulates a one-factor equity model:

    .. code-block:: text

        r_{i,t} = β_i · r_m,t + ε_{i,t}

    where ``r_m`` is a market return (10 % annualised vol) and ``ε_i`` are
    idiosyncratic shocks (20 % annualised vol).  Betas are drawn uniformly
    from ``[0.5, 1.5]``.  All assets start at USD 100.

    Parameters
    ----------
    n_assets:
        Number of synthetic tickers.
    n_days:
        Number of calendar business days to simulate (ending today).
    seed:
        NumPy random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(prices_df, volumes_df)`` both indexed by business-day
        ``pd.Timestamp``, columns named ``'SYN0000'`` … ``'SYN{n-1}'``.
    """
    rng = np.random.default_rng(seed)
    biz_dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    tickers = [f"SYN{i:04d}" for i in range(n_assets)]

    market_vol = 0.10 / np.sqrt(252)   # daily market vol
    idio_vol   = 0.20 / np.sqrt(252)   # daily idiosyncratic vol

    betas          = rng.uniform(0.5, 1.5, size=(1, n_assets))           # (1, n)
    market_returns = rng.normal(0.0, market_vol, size=(n_days, 1))       # (T, 1)
    idio_returns   = rng.normal(0.0, idio_vol,   size=(n_days, n_assets))# (T, n)

    log_rets = market_returns * betas + idio_returns
    log_rets[0] = 0.0  # anchor first day

    prices  = 100.0 * np.exp(np.cumsum(log_rets, axis=0))
    # Log-normal volumes centred around ~1 M shares/day (exp(13.8) ≈ 986k)
    volumes = rng.lognormal(mean=13.8, sigma=1.0, size=(n_days, n_assets))

    prices_df  = pd.DataFrame(prices,  index=biz_dates, columns=tickers)
    volumes_df = pd.DataFrame(volumes, index=biz_dates, columns=tickers)
    return prices_df, volumes_df
