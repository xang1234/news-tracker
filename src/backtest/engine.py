"""Backtest simulation engine.

Iterates over historical trading days, ranks themes using point-in-time
data (no look-ahead bias), collects tickers from top themes, measures
forward returns via PriceDataFeed, and computes aggregate performance
metrics via BacktestMetrics.

In-memory results are returned to the caller; only the summary is
persisted to ``backtest_runs.results`` JSONB via BacktestRunRepository.
"""

from __future__ import annotations

import bisect
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from src.backtest.audit import BacktestRun, BacktestRunRepository
from src.backtest.config import BacktestConfig
from src.backtest.data_feeds import PriceDataFeed
from src.backtest.metrics import BacktestMetrics
from src.backtest.model_versions import (
    ModelVersionRepository,
    create_version_from_settings,
)
from src.backtest.point_in_time import PointInTimeService
from src.factors.regimes import (
    DEFAULT_LOOKBACK_DAYS as FACTOR_LOOKBACK_DAYS,
)
from src.factors.regimes import (
    FactorRegimeService,
    _context_from_observations,
    _matching_series,
)
from src.factors.relevance import extract_theme_factor_tags
from src.factors.repository import FactorRepository, _record_to_observation
from src.factors.schemas import FactorObservation, FactorSeries
from src.storage.database import Database
from src.themes.ranking import RankingStrategy, ThemeRankingService
from src.themes.repository import ThemeRepository
from src.themes.schemas import Theme
from src.themes.schemas import ThemeMetrics as ThemeMetricsSchema

logger = logging.getLogger(__name__)


@dataclass
class DailyBacktestResult:
    """Results for a single trading day in the backtest.

    Attributes:
        date: The trading date.
        ranked_themes: Serialised snapshots of ranked themes for this day.
        ticker_returns: Per-ticker forward returns at all horizons.
        top_n_tickers: Tickers selected from the top-N themes.
        top_n_avg_return: Average forward return of top-N tickers at the
            selected horizon. None if no price data available.
        direction_correct: Whether average return was positive. None if
            no return data.
        theme_count: Number of active themes on this day.
    """

    date: date
    ranked_themes: list[dict[str, Any]] = field(default_factory=list)
    ticker_returns: dict[str, dict[int, float | None]] = field(default_factory=dict)
    top_n_tickers: list[str] = field(default_factory=list)
    top_n_avg_return: float | None = None
    direction_correct: bool | None = None
    theme_count: int = 0


@dataclass
class BacktestResults:
    """Complete results for a backtest run.

    Contains run metadata, daily results, and aggregate metrics. The
    ``to_dict()`` method produces a JSON-serialisable representation
    for storage; ``summary_dict()`` produces a compact human-readable
    version for CLI output.
    """

    # Run metadata
    run_id: str = ""
    model_version_id: str = ""
    start_date: date | None = None
    end_date: date | None = None
    strategy: str = "swing"
    horizon: int = 5
    top_n: int = 10
    trading_days: int = 0

    # Daily results
    daily_results: list[DailyBacktestResult] = field(default_factory=list)

    # Aggregate metrics
    hit_rate: float | None = None
    mean_return: float | None = None
    total_return: float | None = None
    volatility: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    calibration: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-serialisable representation."""
        return {
            "run_id": self.run_id,
            "model_version_id": self.model_version_id,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "strategy": self.strategy,
            "horizon": self.horizon,
            "top_n": self.top_n,
            "trading_days": self.trading_days,
            "hit_rate": self.hit_rate,
            "mean_return": self.mean_return,
            "total_return": self.total_return,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "calibration": self.calibration,
            "daily_results": [
                {
                    "date": dr.date.isoformat(),
                    "theme_count": dr.theme_count,
                    "top_n_tickers": dr.top_n_tickers,
                    "top_n_avg_return": dr.top_n_avg_return,
                    "direction_correct": dr.direction_correct,
                }
                for dr in self.daily_results
            ],
        }

    def summary_dict(self) -> dict[str, Any]:
        """Compact summary for CLI output (no daily detail)."""
        return {
            "run_id": self.run_id,
            "strategy": self.strategy,
            "horizon": self.horizon,
            "top_n": self.top_n,
            "trading_days": self.trading_days,
            "hit_rate": self.hit_rate,
            "mean_return": self.mean_return,
            "total_return": self.total_return,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "calibration": self.calibration,
        }


class BacktestEngine:
    """Orchestrates backtest simulation over historical trading days.

    Ties together PointInTimeService (temporal theme queries),
    ThemeRankingService (scoring), PriceDataFeed (forward returns),
    and BacktestMetrics (aggregate performance).

    Args:
        database: Async database connection.
        config: Optional BacktestConfig (defaults created if omitted).
    """

    def __init__(
        self,
        database: Database,
        config: BacktestConfig | None = None,
    ) -> None:
        self._db = database
        self._config = config or BacktestConfig()
        self._theme_repo = ThemeRepository(database)
        self._pit = PointInTimeService(database, self._theme_repo)
        self._price_feed = PriceDataFeed(database, self._config)
        self._ranking = ThemeRankingService(theme_repo=self._theme_repo)
        self._factor_regimes = FactorRegimeService(FactorRepository(database))
        self._run_repo = BacktestRunRepository(database)
        self._version_repo = ModelVersionRepository(database)

    async def run_backtest(
        self,
        start_date: date,
        end_date: date,
        strategy: RankingStrategy = "swing",
        top_n: int = 10,
        horizon: int = 5,
    ) -> BacktestResults:
        """Execute a full backtest simulation.

        Algorithm:
        1. Snapshot model version and create audit record.
        2. For each trading day (Mon-Fri):
           a. Get themes as-of end-of-day UTC.
           b. Fetch metrics for each theme, build metrics map.
           c. Rank themes, take top N.
           d. Collect unique tickers from top themes.
           e. Get forward returns from PriceDataFeed.
           f. Compute average return and direction correctness.
        3. Compute aggregate metrics via BacktestMetrics.
        4. Persist summary to BacktestRunRepository.

        Args:
            start_date: First day of the backtest window (inclusive).
            end_date: Last day of the backtest window (inclusive).
            strategy: Ranking strategy ("swing" or "position").
            top_n: Number of top-ranked themes to select each day.
            horizon: Forward return horizon in trading days.

        Returns:
            BacktestResults with daily detail and aggregate metrics.
        """
        run_id = f"run_{uuid.uuid4().hex[:12]}"

        # Step 1: Snapshot model version
        model_version = create_version_from_settings(
            embedding_model=self._config.yfinance_rate_limit.__class__.__name__,
            clustering_config={},
            description=f"Backtest run {run_id}",
        )
        # Use a simpler approach — capture current config as the version
        model_version = create_version_from_settings(
            embedding_model="ProsusAI/finbert",
            clustering_config={
                "backtest_lookback_days": self._config.backtest_lookback_days,
                "forward_horizons": self._config.default_forward_horizons,
            },
            description=f"Backtest run {run_id}",
        )
        model_version = await self._version_repo.create(model_version)

        # Create audit record
        bt_run = BacktestRun(
            run_id=run_id,
            model_version_id=model_version.version_id,
            date_range_start=start_date,
            date_range_end=end_date,
            parameters={
                "strategy": strategy,
                "top_n": top_n,
                "horizon": horizon,
                "lookback_days": self._config.backtest_lookback_days,
            },
        )
        await self._run_repo.create(bt_run)

        try:
            # Step 2: Iterate trading days
            trading_days = self._trading_days(start_date, end_date)
            daily_results: list[DailyBacktestResult] = []

            if trading_days and self._can_use_bulk_preload():
                daily_results = await self._run_preloaded(
                    trading_days=trading_days,
                    strategy=strategy,
                    top_n=top_n,
                    horizon=horizon,
                )
            else:
                for i, day in enumerate(trading_days):
                    if i > 0 and i % 50 == 0:
                        logger.info(
                            "Backtest progress: day %d/%d (%s)",
                            i,
                            len(trading_days),
                            day,
                        )

                    result = await self._process_day(
                        day,
                        strategy,
                        top_n,
                        horizon,
                    )
                    daily_results.append(result)

            # Step 3: Compute metrics
            metrics = BacktestMetrics.compute(
                daily_results,
                horizon=horizon,
                n_calibration_buckets=self._config.backtest_calibration_buckets,
            )

            # Step 4: Build results
            results = BacktestResults(
                run_id=run_id,
                model_version_id=model_version.version_id,
                start_date=start_date,
                end_date=end_date,
                strategy=strategy,
                horizon=horizon,
                top_n=top_n,
                trading_days=len(trading_days),
                daily_results=daily_results,
                hit_rate=metrics.get("hit_rate"),
                mean_return=metrics.get("mean_return"),
                total_return=metrics.get("total_return"),
                volatility=metrics.get("volatility"),
                sharpe_ratio=metrics.get("sharpe_ratio"),
                sortino_ratio=metrics.get("sortino_ratio"),
                max_drawdown=metrics.get("max_drawdown"),
                win_rate=metrics.get("win_rate"),
                profit_factor=metrics.get("profit_factor"),
                calibration=metrics.get("calibration", []),
            )

            # Step 5: Persist summary
            await self._run_repo.mark_completed(run_id, results.summary_dict())

            logger.info(
                "Backtest complete: %d trading days, mean return %.4f",
                len(trading_days),
                results.mean_return or 0.0,
            )

            return results

        except Exception:
            # Mark run as failed on any error
            try:
                import traceback

                error_msg = traceback.format_exc()
                await self._run_repo.mark_failed(run_id, error_msg[:2000])
            except Exception:
                logger.exception("Failed to mark backtest run as failed")
            raise

    def _can_use_bulk_preload(self) -> bool:
        """Use bulk SQL preload unless PIT/price services were instance-mocked."""
        return (
            "get_themes_as_of" not in self._pit.__dict__
            and "get_metrics_as_of" not in self._pit.__dict__
            and "get_forward_returns" not in self._price_feed.__dict__
        )

    async def _preload_factor_data(
        self,
        first_day: date,
        last_day: date,
        max_as_of: datetime,
    ) -> tuple[list[FactorSeries], dict[str, list[FactorObservation]]] | None:
        """Preload active factor series and observations for the backtest window.

        Returns None if factor regime methods were instance-mocked (caller falls
        back to calling ``self._factor_regimes.build_ranked_context_map``).
        """
        if (
            "build_ranked_context_map" in self._factor_regimes.__dict__
            or "build_context_map" in self._factor_regimes.__dict__
        ):
            return None

        active_series = await self._factor_regimes._repository.list_series(active_only=True)
        if not active_series:
            return ([], {})

        factor_ids = [s.factor_id for s in active_series]
        obs_start = first_day - timedelta(days=FACTOR_LOOKBACK_DAYS)
        rows = await self._db.fetch(
            """
            SELECT *
            FROM factor_observations
            WHERE factor_id = ANY($1::text[])
              AND observation_date >= $2
              AND observation_date <= $3
              AND available_at <= $4
            ORDER BY factor_id, observation_date ASC, available_at DESC, fetched_at DESC
            """,
            factor_ids,
            obs_start,
            last_day,
            max_as_of,
        )
        obs_by_factor: dict[str, list[FactorObservation]] = {}
        for row in rows:
            obs = _record_to_observation(row)
            obs_by_factor.setdefault(obs.factor_id, []).append(obs)
        return (active_series, obs_by_factor)

    @staticmethod
    def _build_preloaded_factor_context_map(
        top_ranked: list[Any],
        as_of: datetime,
        active_series: list[FactorSeries],
        obs_by_factor: dict[str, list[FactorObservation]],
        theme_matching_cache: dict[str, list[FactorSeries]],
        max_factors_per_theme: int = 5,
    ) -> dict[str, list[dict[str, Any]]]:
        """Resolve point-in-time factor contexts from preloaded observations."""
        if not active_series or not top_ranked:
            return {}

        start = as_of.date() - timedelta(days=FACTOR_LOOKBACK_DAYS)
        end = as_of.date()

        # Gather unique matched factor IDs for today's top_ranked themes
        needed_factor_ids: set[str] = set()
        for rt in top_ranked:
            tid = rt.theme_id
            matched = theme_matching_cache.get(tid)
            if matched is None:
                matched = _matching_series(active_series, extract_theme_factor_tags(rt.theme))
                theme_matching_cache[tid] = matched
            for s in matched:
                needed_factor_ids.add(s.factor_id)

        # For each needed factor, take the latest visible observation per
        # observation_date in [start, end] with available_at <= as_of, then last 2 dates.
        latest_per_factor: dict[str, list[FactorObservation]] = {}
        for fid in needed_factor_ids:
            all_obs = obs_by_factor.get(fid)
            if not all_obs:
                continue
            latest_by_date: dict[date, FactorObservation] = {}
            for obs in all_obs:
                if obs.observation_date < start:
                    continue
                if obs.observation_date > end:
                    break
                if obs.available_at > as_of:
                    continue
                # Rows are ordered by available_at DESC, fetched_at DESC per date,
                # so the first visible entry for each observation_date is the latest.
                if obs.observation_date not in latest_by_date:
                    latest_by_date[obs.observation_date] = obs
            if latest_by_date:
                ordered_dates = sorted(latest_by_date.keys())[-2:]
                latest_per_factor[fid] = [latest_by_date[d] for d in ordered_dates]

        context_map: dict[str, list[dict[str, Any]]] = {}
        for rt in top_ranked:
            contexts = []
            for series in theme_matching_cache[rt.theme_id]:
                observations = latest_per_factor.get(series.factor_id, [])
                if observations:
                    contexts.append(_context_from_observations(series, observations).to_dict())
                if len(contexts) >= max_factors_per_theme:
                    break
            context_map[rt.theme_id] = contexts
        return context_map

    async def _run_preloaded(
        self,
        trading_days: list[date],
        strategy: RankingStrategy,
        top_n: int,
        horizon: int,
    ) -> list[DailyBacktestResult]:
        """Replay all trading days using 3 bulk SQL preloads + O(log D) bisect."""
        first_day = trading_days[0]
        last_day = trading_days[-1]
        lookback_days = self._config.backtest_lookback_days
        horizons = self._config.default_forward_horizons
        max_horizon = max(horizons) if horizons else 20

        max_as_of = datetime(last_day.year, last_day.month, last_day.day, 23, 59, 59, tzinfo=UTC)
        metrics_start = first_day - timedelta(days=lookback_days)
        prices_end = last_day + timedelta(days=max_horizon * 2)

        all_themes = await self._pit.preload_themes_window(max_as_of)
        metrics_index = await self._pit.preload_metrics_window(metrics_start, last_day)
        prices_index = await self._price_feed.preload_prices_window(first_day, prices_end)
        factor_data = await self._preload_factor_data(first_day, last_day, max_as_of)
        theme_matching_cache: dict[str, list[FactorSeries]] = {}

        daily_results: list[DailyBacktestResult] = []
        for i, day in enumerate(trading_days):
            if i > 0 and i % 50 == 0:
                logger.info(
                    "Backtest progress: day %d/%d (%s)",
                    i,
                    len(trading_days),
                    day,
                )

            as_of = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC)

            # Active themes as-of end-of-day UTC (same ordering & limit=100 as get_themes_as_of)
            active_themes = [
                t
                for t in all_themes
                if t.created_at <= as_of and (t.deleted_at is None or t.deleted_at > as_of)
            ][:100]

            if not active_themes:
                daily_results.append(DailyBacktestResult(date=day, theme_count=0))
                continue

            # Point-in-time latest metric per active theme via bisect_right
            min_metric_date = day - timedelta(days=lookback_days)
            metrics_map: dict[str, ThemeMetricsSchema] = {}
            for theme in active_themes:
                entry = metrics_index.get(theme.theme_id)
                if entry is None:
                    continue
                dlist, mlist = entry
                pos = bisect.bisect_right(dlist, day) - 1
                if pos >= 0 and dlist[pos] >= min_metric_date:
                    metrics_map[theme.theme_id] = mlist[pos]

            ranked = self._ranking.rank_themes(active_themes, metrics_map, strategy)
            top_ranked = ranked[:top_n]
            if not top_ranked:
                daily_results.append(DailyBacktestResult(date=day, theme_count=len(active_themes)))
                continue

            if factor_data is None:
                factor_context_map = await self._factor_regimes.build_ranked_context_map(
                    top_ranked,
                    as_of=as_of,
                )
            else:
                active_series, obs_by_factor = factor_data
                factor_context_map = self._build_preloaded_factor_context_map(
                    top_ranked,
                    as_of,
                    active_series,
                    obs_by_factor,
                    theme_matching_cache,
                )

            ranked_snapshots = [
                {
                    "theme_id": rt.theme_id,
                    "score": round(rt.score, 6),
                    "tier": rt.tier,
                    "name": rt.theme.name,
                    "lifecycle_stage": rt.theme.lifecycle_stage,
                    "top_tickers": rt.theme.top_tickers[:3],
                    "factor_context": factor_context_map.get(rt.theme_id, []),
                }
                for rt in top_ranked
            ]

            tickers: list[str] = []
            seen: set[str] = set()
            for rt in top_ranked:
                for ticker in rt.theme.top_tickers[:3]:
                    if ticker not in seen and len(tickers) < 20:
                        tickers.append(ticker)
                        seen.add(ticker)

            if not tickers:
                daily_results.append(
                    DailyBacktestResult(
                        date=day,
                        ranked_themes=ranked_snapshots,
                        theme_count=len(active_themes),
                    )
                )
                continue

            fwd_returns = await self._price_feed.get_forward_returns_from_preloaded(
                prices_index,
                tickers,
                day,
                horizons=horizons,
            )

            horizon_returns = []
            for ticker in tickers:
                ret = fwd_returns.get(ticker, {}).get(horizon)
                if ret is not None:
                    horizon_returns.append(ret)

            top_n_avg_return: float | None = None
            direction_correct: bool | None = None
            if horizon_returns:
                top_n_avg_return = sum(horizon_returns) / len(horizon_returns)
                direction_correct = top_n_avg_return > 0

            daily_results.append(
                DailyBacktestResult(
                    date=day,
                    ranked_themes=ranked_snapshots,
                    ticker_returns=fwd_returns,
                    top_n_tickers=tickers,
                    top_n_avg_return=top_n_avg_return,
                    direction_correct=direction_correct,
                    theme_count=len(active_themes),
                )
            )

        return daily_results

    async def _process_day(
        self,
        day: date,
        strategy: RankingStrategy,
        top_n: int,
        horizon: int,
    ) -> DailyBacktestResult:
        """Process a single trading day.

        Args:
            day: The trading date.
            strategy: Ranking strategy.
            top_n: Number of top themes to select.
            horizon: Forward return horizon.

        Returns:
            DailyBacktestResult for this day.
        """
        # End of day UTC as the "as-of" time
        as_of = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC)

        # Get themes active at this point in time
        themes = await self._pit.get_themes_as_of(as_of)

        if not themes:
            return DailyBacktestResult(date=day, theme_count=0)

        # Build metrics map for ranking
        metrics_map = await self._build_metrics_map(themes, as_of)

        # Rank themes
        ranked = self._ranking.rank_themes(
            themes,
            metrics_map,
            strategy,
        )
        top_ranked = ranked[:top_n]

        if not top_ranked:
            return DailyBacktestResult(
                date=day,
                theme_count=len(themes),
            )

        factor_context_map = await self._factor_regimes.build_ranked_context_map(
            top_ranked,
            as_of=as_of,
        )

        # Serialise ranked themes for storage
        ranked_snapshots = [
            {
                "theme_id": rt.theme_id,
                "score": round(rt.score, 6),
                "tier": rt.tier,
                "name": rt.theme.name,
                "lifecycle_stage": rt.theme.lifecycle_stage,
                "top_tickers": rt.theme.top_tickers[:3],
                "factor_context": factor_context_map.get(rt.theme_id, []),
            }
            for rt in top_ranked
        ]

        # Collect unique tickers from top themes (top 3 per theme, max 20)
        tickers: list[str] = []
        seen: set[str] = set()
        for rt in top_ranked:
            for ticker in rt.theme.top_tickers[:3]:
                if ticker not in seen and len(tickers) < 20:
                    tickers.append(ticker)
                    seen.add(ticker)

        if not tickers:
            return DailyBacktestResult(
                date=day,
                ranked_themes=ranked_snapshots,
                theme_count=len(themes),
            )

        # Get forward returns
        fwd_returns = await self._price_feed.get_forward_returns(
            tickers,
            day,
        )

        # Compute average return at selected horizon
        horizon_returns = []
        for ticker in tickers:
            ret = fwd_returns.get(ticker, {}).get(horizon)
            if ret is not None:
                horizon_returns.append(ret)

        top_n_avg_return: float | None = None
        direction_correct: bool | None = None

        if horizon_returns:
            top_n_avg_return = sum(horizon_returns) / len(horizon_returns)
            direction_correct = top_n_avg_return > 0

        return DailyBacktestResult(
            date=day,
            ranked_themes=ranked_snapshots,
            ticker_returns=fwd_returns,
            top_n_tickers=tickers,
            top_n_avg_return=top_n_avg_return,
            direction_correct=direction_correct,
            theme_count=len(themes),
        )

    async def _build_metrics_map(
        self,
        themes: list[Theme],
        as_of: datetime,
    ) -> dict[str, ThemeMetricsSchema]:
        """Build a theme_id → latest ThemeMetrics map.

        For each theme, fetches metrics within the lookback window and
        selects the most recent entry. This uses point-in-time data to
        prevent look-ahead bias.

        Args:
            themes: Themes active at as_of.
            as_of: Point in time for the query.

        Returns:
            Dict mapping theme_id to the latest ThemeMetrics.
        """
        metrics_map: dict[str, ThemeMetricsSchema] = {}

        for theme in themes:
            metrics_list = await self._pit.get_metrics_as_of(
                theme.theme_id,
                as_of,
                lookback_days=self._config.backtest_lookback_days,
            )
            if metrics_list:
                # Most recent entry (list is ordered by date ASC)
                metrics_map[theme.theme_id] = metrics_list[-1]

        return metrics_map

    @staticmethod
    def _trading_days(start: date, end: date) -> list[date]:
        """Generate weekday dates between start and end (inclusive).

        Skips weekends (Saturday=5, Sunday=6). Does not account for
        market holidays — this is sufficient for a backtest that
        gracefully handles missing price data.

        Args:
            start: Start date (inclusive).
            end: End date (inclusive).

        Returns:
            List of weekday dates in chronological order.
        """
        if start > end:
            return []
        days: list[date] = []
        current = start
        while current <= end:
            if current.weekday() < 5:  # Mon=0 ... Fri=4
                days.append(current)
            current += timedelta(days=1)
        return days
