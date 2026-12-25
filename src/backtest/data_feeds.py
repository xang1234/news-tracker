"""Price data feed with caching for backtest forward returns.

Provides OHLCV data via a cache-first strategy: check the price_cache
table first, then fetch missing data from yfinance. Rate limiting is
applied at the I/O boundary (before yfinance download) via asyncio.Semaphore.
"""

import asyncio
import bisect
import logging
from datetime import date, timedelta
from typing import Any

from src.backtest.config import BacktestConfig
from src.storage.database import Database

logger = logging.getLogger(__name__)


def _expected_weekdays(start: date, end: date) -> list[date]:
    """Return weekday dates (Mon-Fri) in [start, end] inclusive."""
    if start > end:
        return []
    days: list[date] = []
    current = start
    while current <= end:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _prev_weekday(day: date) -> date:
    """Return the immediately preceding weekday (Mon-Fri)."""
    return day - timedelta(days=3 if day.weekday() == 0 else 1)


def _next_weekday(day: date) -> date:
    """Return the immediately following weekday (Mon-Fri)."""
    return day + timedelta(days=3 if day.weekday() == 4 else 1)


def _find_missing_trading_dates(
    start: date,
    end: date,
    cached_dates: set[date],
    all_cached_dates: set[date] | None = None,
) -> list[date]:
    """Return missing weekday dates in [start, end], ignoring weekends and holidays.

    Markets are closed on weekends and single-weekday holidays. A single missing
    weekday whose immediately preceding and following weekdays are present in
    ``all_cached_dates`` (or ``cached_dates``) is treated as a market holiday
    rather than a cache miss.
    """
    weekdays = _expected_weekdays(start, end)
    if not weekdays:
        return []
    if not cached_dates:
        return weekdays

    lookup = all_cached_dates if all_cached_dates is not None else cached_dates
    missing: list[date] = []
    for i, day in enumerate(weekdays):
        if day in cached_dates:
            continue
        prev_wd = _prev_weekday(day)
        next_wd = _next_weekday(day)
        if prev_wd in lookup and next_wd in lookup:
            continue
        if i == 0 and len(weekdays) >= 3 and next_wd in lookup and weekdays[1] in cached_dates:
            continue
        missing.append(day)
    return missing


def _has_missing_trading_dates_sorted(
    pdates: list[date],
    start: date,
    end: date,
) -> bool:
    """Fast O(window) check for missing non-holiday weekdays in a sorted date list."""
    lo = bisect.bisect_left(pdates, start)
    hi = bisect.bisect_right(pdates, end)
    if lo >= hi:
        return bool(_expected_weekdays(start, end))

    # 1. Leading gap before pdates[lo]
    first_cached = pdates[lo]
    if first_cached > start:
        lead = _expected_weekdays(start, first_cached - timedelta(days=1))
        if len(lead) > 1:
            return True
        if len(lead) == 1:
            gap_day = lead[0]
            has_prev = lo > 0 and pdates[lo - 1] == _prev_weekday(gap_day)
            has_next_series = hi - lo >= 2 and first_cached == _next_weekday(gap_day)
            if not (has_prev or has_next_series):
                return True

    # 2. Interior gaps between adjacent cached trading days (weekend=3d, 3-day holiday=4d)
    for k in range(lo, hi - 1):
        if (pdates[k + 1] - pdates[k]).days > 4:
            return True

    # 3. Trailing gap after pdates[hi - 1]
    last_cached = pdates[hi - 1]
    if last_cached < end:
        trail = _expected_weekdays(last_cached + timedelta(days=1), end)
        if len(trail) > 1:
            return True
        if len(trail) == 1:
            gap_day = trail[0]
            if not (hi < len(pdates) and pdates[hi] == _next_weekday(gap_day)):
                return True

    return False


class PriceDataFeed:
    """OHLCV price data with DB caching and yfinance fallback."""

    def __init__(
        self,
        database: Database,
        config: BacktestConfig | None = None,
    ) -> None:
        self._db = database
        self._config = config or BacktestConfig()
        self._semaphore = asyncio.Semaphore(1)

    async def get_ohlcv(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Get OHLCV data for a ticker in a date range.

        Cache-first: returns cached rows where available, fetches
        missing dates from yfinance.

        Args:
            ticker: Ticker symbol (e.g., "NVDA").
            start: Start date (inclusive).
            end: End date (inclusive).

        Returns:
            List of dicts with keys: ticker, date, open, high, low,
            close, volume. Ordered by date ascending.
        """
        ticker = ticker.upper()

        # Fetch cached rows
        cached = await self._get_cached(ticker, start, end)
        cached_dates = {row["date"] for row in cached}

        # Determine missing trading dates (skip weekends and interior single-day holidays)
        missing_dates = _find_missing_trading_dates(start, end, cached_dates)

        if missing_dates and self._config.price_cache_enabled:
            # Fetch from yfinance and cache
            min_missing = min(missing_dates)
            max_missing = max(missing_dates)
            fetched = await self._fetch_and_cache(ticker, min_missing, max_missing)
            if fetched:
                by_date = {row["date"]: row for row in cached}
                for row in fetched:
                    by_date[row["date"]] = row
                cached = list(by_date.values())

        # Filter to requested range and sort
        result = [row for row in cached if start <= row["date"] <= end]
        result.sort(key=lambda r: r["date"])
        return result

    async def preload_prices_window(
        self,
        start: date,
        end: date,
    ) -> dict[str, tuple[list[date], list[float]]]:
        """Bulk-load cached closing prices for all tickers in [start, end].

        Returns:
            Dict mapping upper-cased ticker -> (sorted_dates, aligned_closes)
            for O(log D) bisect forward-return lookups during backtest replay.
        """
        sql = """
            SELECT ticker, date, close
            FROM price_cache
            WHERE date >= $1 AND date <= $2
            ORDER BY ticker, date ASC
        """
        rows = await self._db.fetch(sql, start, end)
        dates_by_ticker: dict[str, list[date]] = {}
        closes_by_ticker: dict[str, list[float]] = {}
        for row in rows:
            ticker = row["ticker"].upper()
            dates_by_ticker.setdefault(ticker, []).append(row["date"])
            closes_by_ticker.setdefault(ticker, []).append(float(row["close"]))

        return {
            ticker: (dates_by_ticker[ticker], closes_by_ticker[ticker])
            for ticker in dates_by_ticker
        }

    @staticmethod
    def merge_ohlcv_into_preloaded(
        preloaded: dict[str, tuple[list[date], list[float]]],
        ticker: str,
        rows: list[dict[str, Any]],
    ) -> None:
        """Merge newly fetched OHLCV rows into a preloaded price index."""
        if not rows:
            return
        key = ticker.upper()
        existing = preloaded.get(key)
        merged: dict[date, float] = {}
        if existing is not None:
            for d, c in zip(existing[0], existing[1], strict=True):
                merged[d] = c
        for row in rows:
            merged[row["date"]] = float(row["close"])
        sorted_dates = sorted(merged.keys())
        preloaded[key] = (sorted_dates, [merged[d] for d in sorted_dates])

    async def get_forward_returns_from_preloaded(
        self,
        preloaded: dict[str, tuple[list[date], list[float]]],
        tickers: list[str],
        as_of: date,
        horizons: list[int] | None = None,
    ) -> dict[str, dict[int, float | None]]:
        """Compute forward returns from a preloaded price index via bisect.

        Matches ``get_forward_returns()`` semantics exactly, including
        yfinance backfill when ``price_cache_enabled`` is True and a ticker
        has genuine missing weekday data in ``[as_of, as_of + 2 * max_horizon]``.
        """
        horizons = horizons or self._config.default_forward_horizons
        max_horizon = max(horizons) if horizons else 20
        end = as_of + timedelta(days=max_horizon * 2)

        results: dict[str, dict[int, float | None]] = {}
        for ticker in tickers:
            key = ticker.upper()
            series = preloaded.get(key)

            if self._config.price_cache_enabled:
                if series is None:
                    needs_fetch = bool(_expected_weekdays(as_of, end))
                else:
                    needs_fetch = _has_missing_trading_dates_sorted(series[0], as_of, end)
                if needs_fetch:
                    fetched = await self.get_ohlcv(ticker, as_of, end)
                    self.merge_ohlcv_into_preloaded(preloaded, ticker, fetched)
                    series = preloaded.get(key)

            if series is None:
                results[ticker] = dict.fromkeys(horizons)
                continue

            pdates, pcloses = series
            lo = bisect.bisect_left(pdates, as_of)
            hi = bisect.bisect_right(pdates, end)
            if lo >= hi:
                results[ticker] = dict.fromkeys(horizons)
                continue

            base_price = pcloses[lo]
            returns: dict[int, float | None] = {}
            for h in horizons:
                if lo + h < hi and base_price > 0:
                    returns[h] = (pcloses[lo + h] - base_price) / base_price
                else:
                    returns[h] = None
            results[ticker] = returns

        return results

    async def get_forward_returns(
        self,
        tickers: list[str],
        as_of: date,
        horizons: list[int] | None = None,
    ) -> dict[str, dict[int, float | None]]:
        """Compute forward returns for tickers from a given date.

        Args:
            tickers: List of ticker symbols.
            as_of: Starting date for return calculation.
            horizons: Forward horizons in trading days (default from config).

        Returns:
            Nested dict: {ticker: {horizon: return_pct or None}}.
            Returns are expressed as fractions (0.05 = 5%).
        """
        horizons = horizons or self._config.default_forward_horizons
        max_horizon = max(horizons) if horizons else 20

        # Fetch enough data to cover the max horizon (add buffer for weekends)
        end = as_of + timedelta(days=max_horizon * 2)

        results: dict[str, dict[int, float | None]] = {}
        for ticker in tickers:
            data = await self.get_ohlcv(ticker, as_of, end)
            trading_days = [row for row in data if row["date"] >= as_of]

            if not trading_days:
                results[ticker] = dict.fromkeys(horizons)
                continue

            base_price = trading_days[0]["close"]
            returns: dict[int, float | None] = {}
            for h in horizons:
                if h < len(trading_days) and base_price > 0:
                    future_price = trading_days[h]["close"]
                    returns[h] = (future_price - base_price) / base_price
                else:
                    returns[h] = None
            results[ticker] = returns

        return results

    async def _get_cached(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Fetch cached OHLCV rows from the database."""
        sql = """
            SELECT ticker, date, open, high, low, close, volume
            FROM price_cache
            WHERE ticker = $1 AND date >= $2 AND date <= $3
            ORDER BY date ASC
        """
        rows = await self._db.fetch(sql, ticker, start, end)
        return [
            {
                "ticker": row["ticker"],
                "date": row["date"],
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": row["volume"],
            }
            for row in rows
        ]

    async def _fetch_and_cache(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Fetch from yfinance and store in cache.

        Rate limiting is applied via semaphore before the I/O call.
        """
        async with self._semaphore:
            rows = await asyncio.to_thread(
                self._yfinance_download,
                ticker,
                start,
                end,
            )

        # Store in cache in a single bulk unnest upsert
        if rows:
            sql = """
                INSERT INTO price_cache (ticker, date, open, high, low, close, volume)
                SELECT ticker, dt, o, h, l, c, v
                FROM unnest(
                    $1::text[],
                    $2::date[],
                    $3::real[],
                    $4::real[],
                    $5::real[],
                    $6::real[],
                    $7::bigint[]
                ) AS t(ticker, dt, o, h, l, c, v)
                ON CONFLICT (ticker, date) DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume,
                    fetched_at = NOW()
            """
            await self._db.execute(
                sql,
                [row["ticker"] for row in rows],
                [row["date"] for row in rows],
                [row["open"] for row in rows],
                [row["high"] for row in rows],
                [row["low"] for row in rows],
                [row["close"] for row in rows],
                [row["volume"] for row in rows],
            )

        return rows

    @staticmethod
    def _yfinance_download(
        ticker: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Download OHLCV data from yfinance (blocking).

        Isolated as a static method for easy mocking in tests.

        Args:
            ticker: Ticker symbol.
            start: Start date.
            end: End date (inclusive, but yfinance uses exclusive end).

        Returns:
            List of OHLCV dicts.
        """
        import yfinance as yf

        # yfinance end is exclusive, add one day
        end_exclusive = end + timedelta(days=1)
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            progress=False,
        )

        if df.empty:
            return []

        results = []
        for idx, row in df.iterrows():
            results.append(
                {
                    "ticker": ticker,
                    "date": idx.date() if hasattr(idx, "date") else idx,
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                    "volume": int(row["Volume"]),
                }
            )

        return results
