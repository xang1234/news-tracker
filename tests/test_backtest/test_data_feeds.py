"""Tests for PriceDataFeed: caching, yfinance mocking, forward returns."""

from datetime import date, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from src.backtest.config import BacktestConfig
from src.backtest.data_feeds import PriceDataFeed


def _make_ohlcv(ticker: str, d: date, close: float = 100.0) -> dict:
    """Helper to create an OHLCV row."""
    return {
        "ticker": ticker,
        "date": d,
        "open": close - 1.0,
        "high": close + 2.0,
        "low": close - 2.0,
        "close": close,
        "volume": 1_000_000,
    }


class TestGetOhlcv:
    """Test PriceDataFeed.get_ohlcv()."""

    @pytest.mark.asyncio
    async def test_returns_cached_data(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Returns data from cache when available."""
        row = _make_ohlcv("NVDA", date(2025, 6, 15))
        mock_database.fetch.return_value = [row]

        feed = PriceDataFeed(mock_database)
        result = await feed.get_ohlcv("NVDA", date(2025, 6, 15), date(2025, 6, 15))

        assert len(result) == 1
        assert result[0]["ticker"] == "NVDA"
        assert result[0]["close"] == 100.0

    @pytest.mark.asyncio
    async def test_cache_query_sql(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Cache query uses correct SQL."""
        mock_database.fetch.return_value = []
        config = BacktestConfig(price_cache_enabled=False)  # Disable fetch
        feed = PriceDataFeed(mock_database, config=config)

        await feed.get_ohlcv("NVDA", date(2025, 6, 1), date(2025, 6, 30))

        sql = mock_database.fetch.call_args[0][0]
        assert "price_cache" in sql
        assert "ticker = $1" in sql
        assert "date >= $2" in sql
        assert "date <= $3" in sql

    @pytest.mark.asyncio
    async def test_fetches_missing_dates(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Fetches from yfinance when cache misses exist."""
        # Cache returns nothing
        mock_database.fetch.return_value = []

        feed = PriceDataFeed(mock_database)
        fetched_rows = [_make_ohlcv("NVDA", date(2025, 6, 16))]

        with patch.object(
            PriceDataFeed,
            "_yfinance_download",
            return_value=fetched_rows,
        ):
            result = await feed.get_ohlcv(
                "NVDA",
                date(2025, 6, 16),
                date(2025, 6, 16),
            )

        assert len(result) == 1
        # Verify cache write
        assert mock_database.execute.call_count >= 1
        cache_sql = mock_database.execute.call_args[0][0]
        assert "INSERT INTO price_cache" in cache_sql

    @pytest.mark.asyncio
    async def test_results_sorted_by_date(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Results are sorted by date ascending."""
        rows = [
            _make_ohlcv("NVDA", date(2025, 6, 17)),
            _make_ohlcv("NVDA", date(2025, 6, 15)),
            _make_ohlcv("NVDA", date(2025, 6, 16)),
        ]
        mock_database.fetch.return_value = rows
        config = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=config)

        result = await feed.get_ohlcv("NVDA", date(2025, 6, 15), date(2025, 6, 17))

        dates = [r["date"] for r in result]
        assert dates == sorted(dates)

    @pytest.mark.asyncio
    async def test_uppercases_ticker(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Ticker is normalized to uppercase."""
        mock_database.fetch.return_value = []
        config = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=config)

        await feed.get_ohlcv("nvda", date(2025, 6, 15), date(2025, 6, 15))

        args = mock_database.fetch.call_args[0]
        assert args[1] == "NVDA"


class TestGetForwardReturns:
    """Test PriceDataFeed.get_forward_returns()."""

    @pytest.mark.asyncio
    async def test_computes_returns(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Computes percentage returns correctly."""
        # Day 0: close=100, Day 1: close=105, Day 5: close=110
        rows = []
        for i in range(10):
            d = date(2025, 6, 15) + timedelta(days=i)
            close = 100.0 + (i * 5.0)
            rows.append(_make_ohlcv("NVDA", d, close))

        mock_database.fetch.return_value = rows
        config = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=config)

        result = await feed.get_forward_returns(
            tickers=["NVDA"],
            as_of=date(2025, 6, 15),
            horizons=[1, 5],
        )

        assert "NVDA" in result
        # Day 1: (105 - 100) / 100 = 0.05
        assert result["NVDA"][1] == pytest.approx(0.05)
        # Day 5: (125 - 100) / 100 = 0.25
        assert result["NVDA"][5] == pytest.approx(0.25)

    @pytest.mark.asyncio
    async def test_missing_data_returns_none(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Returns None when not enough trading days exist."""
        mock_database.fetch.return_value = []
        config = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=config)

        result = await feed.get_forward_returns(
            tickers=["XYZ"],
            as_of=date(2025, 6, 15),
            horizons=[1, 5],
        )

        assert result["XYZ"][1] is None
        assert result["XYZ"][5] is None

    @pytest.mark.asyncio
    async def test_uses_default_horizons(
        self,
        mock_database: AsyncMock,
        backtest_config: BacktestConfig,
    ) -> None:
        """Uses config default horizons when not specified."""
        mock_database.fetch.return_value = []
        config = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=config)

        result = await feed.get_forward_returns(
            tickers=["NVDA"],
            as_of=date(2025, 6, 15),
        )

        assert set(result["NVDA"].keys()) == {1, 5, 10, 20}


class TestYfinanceDownload:
    """Test the static yfinance download method."""

    def test_calls_yfinance(self) -> None:
        """Downloads data via yfinance."""
        import types

        import pandas as pd

        mock_df = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [105.0],
                "Low": [99.0],
                "Close": [103.0],
                "Volume": [1000000],
            },
            index=[pd.Timestamp("2025-06-15")],
        )

        mock_yf = types.ModuleType("yfinance")
        mock_yf.download = lambda *args, **kwargs: mock_df

        with patch.dict("sys.modules", {"yfinance": mock_yf}):
            result = PriceDataFeed._yfinance_download(
                "NVDA",
                date(2025, 6, 15),
                date(2025, 6, 15),
            )

        assert len(result) == 1
        assert result[0]["ticker"] == "NVDA"
        assert result[0]["close"] == 103.0

    def test_empty_response(self) -> None:
        """Returns empty list when yfinance returns no data."""
        import types

        import pandas as pd

        mock_yf = types.ModuleType("yfinance")
        mock_yf.download = lambda *args, **kwargs: pd.DataFrame()

        with patch.dict("sys.modules", {"yfinance": mock_yf}):
            result = PriceDataFeed._yfinance_download(
                "INVALID",
                date(2025, 6, 15),
                date(2025, 6, 15),
            )

        assert result == []


class TestWeekendHolidayCacheAndPreload:
    """Verify weekend/holiday cache-hit fix, bulk unnest upsert, and preload parity."""

    @pytest.mark.asyncio
    async def test_weekends_and_interior_holidays_do_not_trigger_yfinance(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Full weekday cache minus a 1-day holiday (July 4) hits cache 100%."""
        # Mon 2025-06-30 through Fri 2025-07-11 (2 weekends + July 4 Fri holiday)
        holiday = date(2025, 7, 4)
        rows = []
        cur = date(2025, 6, 30)
        while cur <= date(2025, 7, 11):
            if cur.weekday() < 5 and cur != holiday:
                rows.append(_make_ohlcv("NVDA", cur, close=120.0))
            cur += timedelta(days=1)

        mock_database.fetch.return_value = rows
        feed = PriceDataFeed(mock_database, config=BacktestConfig(price_cache_enabled=True))

        with patch.object(PriceDataFeed, "_yfinance_download") as mock_yf:
            result = await feed.get_ohlcv("NVDA", date(2025, 6, 30), date(2025, 7, 11))

        mock_yf.assert_not_called()
        assert len(result) == len(rows)

    @pytest.mark.asyncio
    async def test_consecutive_missing_weekdays_still_fetch_and_unnest_upsert(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Missing trailing weekdays still trigger yfinance and bulk unnest upsert."""
        # Mon-Tue cached, Wed-Fri missing
        cached = [
            _make_ohlcv("NVDA", date(2025, 6, 2), close=100.0),
            _make_ohlcv("NVDA", date(2025, 6, 3), close=101.0),
        ]
        fetched = [
            _make_ohlcv("NVDA", date(2025, 6, 4), close=102.0),
            _make_ohlcv("NVDA", date(2025, 6, 5), close=103.0),
            _make_ohlcv("NVDA", date(2025, 6, 6), close=104.0),
        ]
        mock_database.fetch.return_value = cached
        feed = PriceDataFeed(mock_database, config=BacktestConfig(price_cache_enabled=True))

        with patch.object(PriceDataFeed, "_yfinance_download", return_value=fetched) as mock_yf:
            result = await feed.get_ohlcv("NVDA", date(2025, 6, 2), date(2025, 6, 6))

        mock_yf.assert_called_once_with("NVDA", date(2025, 6, 4), date(2025, 6, 6))
        # Single bulk unnest upsert for all 3 fetched rows
        assert mock_database.execute.call_count == 1
        sql = mock_database.execute.call_args[0][0]
        assert "FROM unnest(" in sql
        assert len(result) == 5

    @pytest.mark.asyncio
    async def test_preloaded_forward_returns_exact_parity(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """get_forward_returns_from_preloaded matches get_forward_returns exactly."""
        rows = []
        cur = date(2025, 6, 2)
        price = 100.0
        for _ in range(30):
            if cur.weekday() < 5:
                rows.append(_make_ohlcv("NVDA", cur, close=price))
                price *= 1.01
            cur += timedelta(days=1)

        mock_database.fetch.return_value = rows
        cfg = BacktestConfig(price_cache_enabled=False)
        feed = PriceDataFeed(mock_database, config=cfg)

        direct = await feed.get_forward_returns(["NVDA"], date(2025, 6, 2), horizons=[1, 5, 10])
        preloaded = await feed.preload_prices_window(date(2025, 6, 2), date(2025, 7, 15))
        fast = await feed.get_forward_returns_from_preloaded(
            preloaded, ["NVDA"], date(2025, 6, 2), horizons=[1, 5, 10]
        )

        for h in (1, 5, 10):
            assert fast["NVDA"][h] == pytest.approx(direct["NVDA"][h], abs=1e-12)

    @pytest.mark.asyncio
    async def test_preloaded_forward_returns_zero_yfinance_on_boundary_holidays(
        self,
        mock_database: AsyncMock,
    ) -> None:
        """Querying as_of on a holiday (e.g. July 4) inside a preloaded window hits cache 100%."""
        holiday = date(2025, 7, 4)
        rows = []
        cur = date(2025, 6, 20)
        price = 100.0
        while cur <= date(2025, 8, 25):
            if cur.weekday() < 5 and cur != holiday:
                rows.append(_make_ohlcv("NVDA", cur, close=price))
                price += 1.0
            cur += timedelta(days=1)

        mock_database.fetch.return_value = rows
        feed = PriceDataFeed(mock_database, config=BacktestConfig(price_cache_enabled=True))
        preloaded = await feed.preload_prices_window(date(2025, 6, 20), date(2025, 8, 25))

        with patch.object(PriceDataFeed, "_yfinance_download") as mock_yf:
            rets = await feed.get_forward_returns_from_preloaded(
                preloaded, ["NVDA"], holiday, horizons=[1, 5, 10, 20]
            )

        mock_yf.assert_not_called()
        assert rets["NVDA"][5] is not None
