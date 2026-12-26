"""The backtest replay windows must not change a single number.

Without a window, ``PriceDataFeed`` and ``PointInTimeService`` run main's code
unchanged: one query per ticker or theme per day. Every test here replays the
same data through both paths and compares the results exactly, on price
calendars with holidays, missing weekday runs, a missing as-of day, leading
gaps, a lower-case ticker and a ticker with no rows at all.
"""

import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from src.backtest.config import BacktestConfig
from src.backtest.data_feeds import PriceDataFeed
from src.backtest.engine import BacktestEngine
from src.backtest.point_in_time import PointInTimeService
from src.themes.repository import ThemeRepository
from src.themes.schemas import Theme

START = date(2025, 6, 2)
END = date(2025, 9, 30)
TICKERS = ["NVDA", "AMD", "MU", "TSM", "INTC", "QCOM"]
HOLIDAYS = {date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1)}
RUN_ROW = {
    "version_id": "mv_test123",
    "embedding_model": "ProsusAI/finbert",
    "clustering_config": "{}",
    "config_snapshot": "{}",
    "created_at": datetime(2025, 6, 1, tzinfo=UTC),
    "description": "test",
    "run_id": "run_test",
    "model_version_id": "mv_test123",
    "date_range_start": START,
    "date_range_end": END,
    "parameters": "{}",
    "results": None,
    "status": "running",
    "completed_at": None,
    "error_message": None,
}


def _weekdays(start: date, end: date) -> list[date]:
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return [d for d in days if d.weekday() < 5]


def _f4(value: float) -> float:
    """Round-trip through float4, as the REAL price columns do."""
    return float(np.float32(value))


def _price(ticker: str, day: date, close: float) -> dict:
    return {
        "ticker": ticker,
        "date": day,
        "open": _f4(close * 0.99),
        "high": _f4(close * 1.01),
        "low": _f4(close * 0.98),
        "close": _f4(close),
        "volume": 1000,
    }


def _true_prices(seed: int) -> list[dict]:
    """Every trading day (weekdays minus holidays) for each ticker."""
    rng = random.Random(seed)
    rows = []
    for ticker in TICKERS:
        close = rng.uniform(20, 500)
        for day in _weekdays(START - timedelta(days=14), END + timedelta(days=70)):
            close *= 1 + rng.gauss(0, 0.02)
            if day not in HOLIDAYS:
                rows.append(_price(ticker, day, close))
    return rows


def _gappy_cache(true_rows: list[dict], seed: int) -> list[dict]:
    """A price_cache with the gaps the PR's holiday heuristic misread."""
    rng = random.Random(seed + 1000)
    days = _weekdays(START, END + timedelta(days=40))
    missing: dict[str, set[date]] = {t: set() for t in TICKERS}
    for ticker in TICKERS:
        for _ in range(4):  # random runs of 1-3 missing weekdays
            i = rng.randrange(len(days))
            missing[ticker].update(days[i : i + rng.choice([1, 2, 3])])
    missing["AMD"].update({date(2025, 6, 10), date(2025, 6, 11), date(2025, 6, 12)})  # Tue-Thu
    missing["NVDA"].add(date(2025, 6, 9))  # a Monday as-of day whose Friday and Tuesday exist
    missing["MU"].update(d for d in days if d < date(2025, 7, 15))  # history starts mid-window
    cache = []
    for row in true_rows:
        if row["date"] in missing[row["ticker"]] or row["ticker"] == "QCOM":
            continue
        if row["ticker"] == "INTC":  # stored lower-case: main's ticker = 'INTC' never matches
            row = {**row, "ticker": "intc"}
        cache.append(dict(row))
    return cache


def _theme_metrics(seed: int) -> list[dict]:
    rng = random.Random(seed + 2000)
    rows = []
    for theme_id in ("t_gpu", "t_mem", "t_fab", "t_eda"):
        for day in _weekdays(START - timedelta(days=30), END):
            if rng.random() < 0.3:  # metrics are sparse, like a real daily job
                continue
            rows.append(
                {
                    "theme_id": theme_id,
                    "date": day,
                    "document_count": rng.randint(1, 200),
                    "weighted_volume": rng.uniform(1, 500),
                    "sentiment_score": rng.uniform(-1, 1),
                    "volume_zscore": rng.uniform(-3, 4),
                    "velocity": rng.uniform(-1, 1),
                    "acceleration": rng.uniform(-1, 1),
                    "avg_authority": rng.uniform(0, 1),
                    "bullish_ratio": rng.uniform(0, 1),
                }
            )
    return rows


class FakeDB:
    """Answers the price_cache and theme_metrics queries as Postgres would."""

    def __init__(self, prices: list[dict], metrics: list[dict] = ()) -> None:
        self.prices = {(row["ticker"], row["date"]): dict(row) for row in prices}
        self.metrics = [dict(row) for row in metrics]
        self.fetches = 0

    async def fetch(self, sql: str, *args):
        self.fetches += 1
        if "FROM price_cache" in sql:
            table, key = self.prices.values(), "ticker"
        elif "FROM theme_metrics" in sql:
            table, key = self.metrics, "theme_id"
        else:
            raise AssertionError(f"unexpected query: {sql}")
        if len(args) == 3:  # one ticker or theme
            ident, start, end = args
            rows = [r for r in table if r[key] == ident and start <= r["date"] <= end]
        else:  # the window's bulk read
            start, end = args
            rows = [r for r in table if start <= r["date"] <= end]
        return sorted((dict(r) for r in rows), key=lambda r: (r[key], r["date"]))

    async def execute(self, sql: str, *args):
        if "INSERT INTO price_cache" in sql:
            ticker, day, open_, high, low, close, volume = args
            self.prices[(ticker, day)] = {
                "ticker": ticker,
                "date": day,
                "open": _f4(open_),
                "high": _f4(high),
                "low": _f4(low),
                "close": _f4(close),
                "volume": volume,
            }
        return "UPDATE 1"

    async def fetchrow(self, sql: str, *args):
        return RUN_ROW


def _yfinance_from(true_rows: list[dict], calls: list):
    def download(ticker: str, start: date, end: date) -> list[dict]:
        calls.append((ticker, start, end))
        return [dict(r) for r in true_rows if r["ticker"] == ticker and start <= r["date"] <= end]

    return staticmethod(download)


@asynccontextmanager
async def _no_windows(self, trading_days) -> AsyncIterator[None]:
    yield


class TestPriceWindow:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(4))
    async def test_cache_only_forward_returns_match_main(self, seed):
        db = FakeDB(_gappy_cache(_true_prices(seed), seed))
        feed = PriceDataFeed(db, BacktestConfig(price_cache_enabled=False))
        days = _weekdays(START, END)

        main = [await feed.get_forward_returns(TICKERS, day) for day in days]
        main_fetches = db.fetches
        async with feed.cache_window(START, END + timedelta(days=40)):
            windowed = [await feed.get_forward_returns(TICKERS, day) for day in days]

        assert windowed == main
        assert db.fetches == main_fetches + 1  # one bulk read served every day
        # The gaps really are there: AMD's 5-day return from Mon Jun 9 skips Tue-Thu.
        assert any(r["AMD"][5] is not None for r in main)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(3))
    async def test_backfilling_feed_matches_main(self, seed):
        """With yfinance backfill on, the window never skips a fetch main makes."""
        true_rows = _true_prices(seed)
        cache = _gappy_cache(true_rows, seed)
        days = _weekdays(START, END)

        main_calls: list = []
        main_db = FakeDB(cache)
        main_feed = PriceDataFeed(main_db, BacktestConfig(price_cache_enabled=True))
        with patch.object(
            PriceDataFeed, "_yfinance_download", _yfinance_from(true_rows, main_calls)
        ):
            main = [await main_feed.get_forward_returns(TICKERS, day) for day in days]

        win_calls: list = []
        win_db = FakeDB(cache)
        win_feed = PriceDataFeed(win_db, BacktestConfig(price_cache_enabled=True))
        with patch.object(
            PriceDataFeed, "_yfinance_download", _yfinance_from(true_rows, win_calls)
        ):
            async with win_feed.cache_window(START, END + timedelta(days=40)):
                windowed = [await win_feed.get_forward_returns(TICKERS, day) for day in days]

        assert windowed == main
        assert win_calls == main_calls
        assert win_db.prices == main_db.prices


class TestMetricsWindow:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(3))
    async def test_metrics_as_of_match_main(self, seed):
        db = FakeDB([], _theme_metrics(seed))
        pit = PointInTimeService(db, ThemeRepository(db))
        cases = [
            (theme_id, datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC), lookback)
            for theme_id in ("t_gpu", "t_mem", "t_fab", "t_eda", "t_absent")
            for day in _weekdays(START, END)
            for lookback in (0, 1, 7, 30)  # 30 reaches past the window: database fallback
        ]

        main = [await pit.get_metrics_as_of(t, as_of, lookback_days=lb) for t, as_of, lb in cases]
        async with pit.metrics_window(START - timedelta(days=7), END):
            windowed = [
                await pit.get_metrics_as_of(t, as_of, lookback_days=lb) for t, as_of, lb in cases
            ]

        assert windowed == main


class TestEngineReplay:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("price_cache_enabled", [False, True])
    async def test_run_backtest_matches_main(self, price_cache_enabled):
        true_rows = _true_prices(7)
        cache = _gappy_cache(true_rows, 7)
        metrics = _theme_metrics(7)
        themes = [
            Theme(
                theme_id=theme_id,
                name=theme_id,
                centroid=np.zeros(768, dtype=np.float32),
                top_tickers=tickers,
                top_keywords=["chip"],
                lifecycle_stage=stage,
                document_count=50,
                metadata={"compellingness": 5.0},
            )
            for theme_id, tickers, stage in (
                ("t_gpu", ["NVDA", "AMD", "TSM"], "accelerating"),
                ("t_mem", ["MU", "INTC"], "emerging"),
                ("t_fab", ["TSM", "INTC", "QCOM"], "mature"),
                ("t_eda", ["QCOM", "AMD"], "emerging"),
            )
        ]

        async def run(windows: bool):
            db = FakeDB(cache, metrics)
            engine = BacktestEngine(db, BacktestConfig(price_cache_enabled=price_cache_enabled))
            engine._pit.get_themes_as_of = AsyncMock(return_value=themes)
            engine._factor_regimes.build_ranked_context_map = AsyncMock(return_value={})
            with patch.object(PriceDataFeed, "_yfinance_download", _yfinance_from(true_rows, [])):
                if windows:
                    results = await engine.run_backtest(START, END, top_n=2, horizon=5)
                else:
                    with patch.object(BacktestEngine, "_replay_windows", _no_windows):
                        results = await engine.run_backtest(START, END, top_n=2, horizon=5)
            return results, db.fetches

        main, main_fetches = await run(windows=False)
        windowed, windowed_fetches = await run(windows=True)

        def comparable(results):
            payload = results.to_dict()
            payload.pop("run_id")
            days = [(d.ranked_themes, d.ticker_returns) for d in results.daily_results]
            return payload, days

        assert comparable(windowed) == comparable(main)
        assert main.mean_return is not None
        if not price_cache_enabled:
            assert windowed_fetches == 2  # the metrics and price windows, nothing per day
            assert main_fetches >= len(themes) * main.trading_days  # metrics alone, per day
