"""Portfolio construction and daily backtest runner.

``compute_daily_weights`` is the single entry-point for computing asset weights
on a given reference date.  It delegates to ``src.benchmarks`` for all
non-neural methods and to a user-supplied callable ``model`` for the neural
covariance strategy.

``run_daily_backtest`` loops over rebalancing dates drawn from
``universe_by_date``, calls ``compute_daily_weights`` for each, and accumulates
the result into a tidy long-format DataFrame.

Neural model interface
----------------------
For ``method='nn'`` the caller passes a model object that is callable::

    Sigma = model(R)      # R: (T, n) ndarray → Sigma: (n, n) ndarray

The model should perform its own eigenvalue cleaning and return a positive-
semi-definite covariance matrix.  ``gmv_long_only_qp`` is then applied to
``Sigma`` to obtain portfolio weights.

Universe convention
-------------------
``universe_by_date`` maps each *rebalancing* date (``pd.Timestamp``) to the
ordered list of eligible assets for that date.  The backtest only computes
weights on dates present as keys in that dict; the caller controls rebalancing
frequency by how densely the dict is populated.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from .benchmarks import compute_benchmark_weights, ew_weights, gmv_long_only_qp
from .data_utils import get_return_matrix

logger = logging.getLogger(__name__)

# Minimum observations in the return matrix required before we attempt
# covariance estimation; below this threshold the function falls back to EW.
_MIN_OBS: int = 60


# ---------------------------------------------------------------------------
# Single-date weight computation
# ---------------------------------------------------------------------------


def compute_daily_weights(
    method: str,
    returns_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    assets: list[str],
    lookback: int = 1200,
    model: Any | None = None,
    market_caps: np.ndarray | None = None,
    calibration_data: np.ndarray | None = None,
) -> np.ndarray:
    """Compute portfolio weights for ``assets`` on ``reference_date``.

    The return matrix ``R`` is extracted from ``returns_df`` using all trading
    days on or before ``reference_date`` up to the last ``lookback`` rows (after
    NaN-row removal).  If fewer than ``_MIN_OBS`` rows survive the extraction,
    equal weights are returned.

    Parameters
    ----------
    method:
        Portfolio method tag.  One of the benchmark tags accepted by
        ``compute_benchmark_weights`` (``'ew'``, ``'mcw'``, ``'erb'``,
        ``'erc'``, ``'hrp'``, ``'mle_gmv'``, ``'qis_gmv'``, ``'ao_gmv'``)
        **or** ``'nn'`` for the neural covariance estimator.
    returns_df:
        Log returns, shape ``(all_dates × all_assets)``.
    reference_date:
        The date for which weights are computed.  Return data up to and
        including this date is used (in-sample for that day's close).
    assets:
        Ordered list of asset identifiers in the target universe.
    lookback:
        Maximum number of trading-day rows in the return matrix.
    model:
        Callable neural covariance model.  Required when ``method='nn'``;
        ignored otherwise.  Expected signature::

            Sigma = model(R)   # R: (T, n) → Sigma: (n, n)

    market_caps:
        Per-asset market capitalisations aligned with ``assets``, shape
        ``(n,)``.  Required only for ``method='mcw'``.
    calibration_data:
        Pre-computed calibration return matrix for AO noise-floor estimation,
        shape ``(T_cal, n_cal)``.  Used only for ``method='ao_gmv'``.

    Returns
    -------
    np.ndarray, shape ``(len(assets),)``
        Non-negative weights summing to 1.
    """
    n = len(assets)

    R = get_return_matrix(returns_df, assets, reference_date, lookback)

    if R.shape[0] < _MIN_OBS:
        logger.debug(
            "compute_daily_weights(%s, %s): only %d obs; returning EW.",
            method, reference_date.date(), R.shape[0],
        )
        return ew_weights(n)

    # --- Neural covariance path ---
    if method == "nn":
        if model is None:
            raise ValueError("method='nn' requires a non-None model.")
        try:
            Sigma = model(R)  # (n, n) cleaned covariance
            return gmv_long_only_qp(Sigma)
        except Exception as exc:
            logger.warning(
                "compute_daily_weights('nn', %s): model failed (%s); using EW.",
                reference_date.date(), exc,
            )
            return ew_weights(n)

    # --- Benchmark path ---
    try:
        return compute_benchmark_weights(
            method=method,
            R=R,
            market_caps=market_caps,
            calibration_data=calibration_data,
        )
    except Exception as exc:
        logger.warning(
            "compute_daily_weights('%s', %s): benchmark failed (%s); using EW.",
            method, reference_date.date(), exc,
        )
        return ew_weights(n)


# ---------------------------------------------------------------------------
# Full daily backtest
# ---------------------------------------------------------------------------


def run_daily_backtest(
    method: str,
    returns_df: pd.DataFrame,
    universe_by_date: dict[pd.Timestamp, list[str]],
    models_by_year: dict[int, Any],
    lookback: int = 1200,
    market_caps_df: pd.DataFrame | None = None,
    ao_calibration_data: np.ndarray | None = None,
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """Run a full daily backtest for the given method over all rebalancing dates.

    Iterates over every date present in ``universe_by_date`` that falls within
    ``[start_date, end_date]``, computes portfolio weights for the associated
    universe, and accumulates results into a tidy long-format DataFrame.

    Parameters
    ----------
    method:
        Portfolio method tag — see ``compute_daily_weights``.
    returns_df:
        Log returns for the full history, shape ``(all_dates × all_assets)``.
    universe_by_date:
        Mapping of rebalancing date → ordered list of eligible asset tickers.
        Dates not in this dict are skipped (the caller controls rebalancing
        frequency by dict density).
    models_by_year:
        Mapping of calendar year → neural model.  Used only when
        ``method='nn'``; the model for the year of each rebalancing date is
        selected automatically.  Pass an empty dict for non-neural methods.
    lookback:
        Passed through to ``compute_daily_weights``.
    market_caps_df:
        Market capitalisations, shape ``(dates × assets)``.  For each
        rebalancing date, the most recent available snapshot on or before
        that date is used.  Required only for ``method='mcw'``.
    ao_calibration_data:
        Pre-computed calibration return matrix (e.g. 1990-2000 returns) for
        Marchenko-Pastur noise-floor estimation.  Used only for
        ``method='ao_gmv'``.
    start_date:
        First rebalancing date to include (inclusive), ``'YYYY-MM-DD'``.
    end_date:
        Last rebalancing date to include (inclusive), ``'YYYY-MM-DD'``.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:

        * ``date`` — rebalancing date (``pd.Timestamp``)
        * ``asset`` — asset ticker (``str``)
        * ``weight`` — portfolio weight (``float``)

        Rows are sorted by ``(date, asset)``.
    """
    t_start = pd.Timestamp(start_date)
    t_end   = pd.Timestamp(end_date)

    # Filter and sort rebalancing dates
    rebal_dates = sorted(
        d for d in universe_by_date if t_start <= pd.Timestamp(d) <= t_end
    )

    if not rebal_dates:
        logger.warning("run_daily_backtest: no rebalancing dates in [%s, %s].", start_date, end_date)
        return pd.DataFrame(columns=["date", "asset", "weight"])

    records: list[dict] = []

    for ref_date in rebal_dates:
        ref_ts  = pd.Timestamp(ref_date)
        assets  = universe_by_date[ref_date]
        n       = len(assets)

        if n == 0:
            logger.debug("run_daily_backtest: empty universe on %s; skipping.", ref_ts.date())
            continue

        # --- Select neural model for this year (only used when method='nn') ---
        model: Any | None = None
        if method == "nn":
            year = ref_ts.year
            model = models_by_year.get(year)
            if model is None:
                logger.warning(
                    "run_daily_backtest('nn'): no model for year %d on %s; using EW.",
                    year, ref_ts.date(),
                )

        # --- Market caps snapshot for MCW ---
        market_caps: np.ndarray | None = None
        if method == "mcw" and market_caps_df is not None:
            mc_dates = market_caps_df.index[market_caps_df.index <= ref_ts]
            if len(mc_dates) > 0:
                mc_snap = market_caps_df.loc[mc_dates[-1]]
                market_caps = np.array(
                    [float(mc_snap.get(a, 0.0)) for a in assets], dtype=float
                )

        # --- Compute weights ---
        try:
            weights = compute_daily_weights(
                method=method,
                returns_df=returns_df,
                reference_date=ref_ts,
                assets=assets,
                lookback=lookback,
                model=model,
                market_caps=market_caps,
                calibration_data=ao_calibration_data,
            )
        except Exception as exc:
            logger.error(
                "run_daily_backtest: unexpected error on %s (%s); assigning EW.",
                ref_ts.date(), exc,
            )
            weights = ew_weights(n)

        # --- Store long-format records ---
        for asset, w in zip(assets, weights):
            records.append({"date": ref_ts, "asset": asset, "weight": float(w)})

    if not records:
        return pd.DataFrame(columns=["date", "asset", "weight"])

    df = pd.DataFrame(records)
    df.sort_values(["date", "asset"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
