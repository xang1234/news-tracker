"""Tests for the generic circuit breaker."""

import asyncio
import time

import pytest

from src.scoring.circuit_breaker import (
    CircuitOpenError,
    CircuitState,
    GenericCircuitBreaker,
)


async def _success() -> str:
    return "ok"


async def _failure() -> str:
    raise RuntimeError("boom")


class TestClosedState:
    """Circuit in CLOSED state passes calls through."""

    async def test_passthrough_success(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=3)
        result = await breaker.call(_success)
        assert result == "ok"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.consecutive_failures == 0

    async def test_single_failure_stays_closed(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=3)
        with pytest.raises(RuntimeError, match="boom"):
            await breaker.call(_failure)
        assert breaker.state == CircuitState.CLOSED
        assert breaker.consecutive_failures == 1

    async def test_success_resets_failure_count(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=3)
        # Two failures
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)
        assert breaker.consecutive_failures == 2

        # One success resets
        await breaker.call(_success)
        assert breaker.consecutive_failures == 0
        assert breaker.state == CircuitState.CLOSED


class TestOpenState:
    """Circuit opens after threshold failures and rejects calls."""

    async def test_opens_after_threshold(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=3)
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)
        assert breaker.state == CircuitState.OPEN

    async def test_rejects_when_open(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=2)
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)
        assert breaker.state == CircuitState.OPEN

        with pytest.raises(CircuitOpenError, match="OPEN"):
            await breaker.call(_success)


class TestHalfOpenRecovery:
    """Circuit transitions to HALF_OPEN after recovery timeout."""

    async def test_recovery_probe_success(self) -> None:
        breaker = GenericCircuitBreaker(
            failure_threshold=2,
            recovery_timeout=0.01,  # Very short for testing
        )
        # Open the circuit
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)
        assert breaker.state == CircuitState.OPEN

        # Wait for recovery timeout
        time.sleep(0.02)

        # Probe should succeed and close circuit
        result = await breaker.call(_success)
        assert result == "ok"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.consecutive_failures == 0

    async def test_recovery_probe_failure(self) -> None:
        breaker = GenericCircuitBreaker(
            failure_threshold=2,
            recovery_timeout=0.01,
        )
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)

        time.sleep(0.02)

        # Failed probe should re-open circuit
        with pytest.raises(RuntimeError, match="boom"):
            await breaker.call(_failure)
        assert breaker.state == CircuitState.OPEN


class TestCallWithArgs:
    """Circuit breaker passes args/kwargs to the wrapped function."""

    async def test_args_passthrough(self) -> None:
        async def _add(a: int, b: int) -> int:
            return a + b

        breaker = GenericCircuitBreaker()
        result = await breaker.call(_add, 3, 7)
        assert result == 10

    async def test_kwargs_passthrough(self) -> None:
        async def _greet(name: str, prefix: str = "Hello") -> str:
            return f"{prefix} {name}"

        breaker = GenericCircuitBreaker()
        result = await breaker.call(_greet, "world", prefix="Hi")
        assert result == "Hi world"


class TestHalfOpenSingleProbe:
    """HALF_OPEN admits one probe; concurrent calls are rejected until it settles."""

    async def _open(self, breaker: GenericCircuitBreaker) -> None:
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await breaker.call(_failure)
        time.sleep(0.02)  # past recovery_timeout

    async def test_concurrent_calls_rejected_while_probe_in_flight(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=2, recovery_timeout=0.01)
        await self._open(breaker)
        release = asyncio.Event()

        async def _slow_probe() -> str:
            await release.wait()
            return "ok"

        probe = asyncio.create_task(breaker.call(_slow_probe))
        await asyncio.sleep(0)  # probe enters fn
        assert breaker.state == CircuitState.HALF_OPEN
        with pytest.raises(CircuitOpenError, match="HALF_OPEN"):
            await breaker.call(_success)

        release.set()
        assert await probe == "ok"
        assert breaker.state == CircuitState.CLOSED
        assert await breaker.call(_success) == "ok"

    async def test_cancelled_probe_reopens_for_next_probe(self) -> None:
        breaker = GenericCircuitBreaker(failure_threshold=2, recovery_timeout=0.01)
        await self._open(breaker)
        probe = asyncio.create_task(breaker.call(asyncio.Event().wait))
        await asyncio.sleep(0)
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
        assert breaker.state == CircuitState.OPEN
        assert await breaker.call(_success) == "ok"  # next call is the new probe
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.parametrize("settle", ["cancel", "fail"])
    async def test_straggler_settling_in_half_open_leaves_the_probe_alone(self, settle) -> None:
        """A call admitted while CLOSED that settles during HALF_OPEN isn't the probe."""
        breaker = GenericCircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        straggler_release = asyncio.Event()

        async def _straggler() -> str:
            await straggler_release.wait()
            raise RuntimeError("late 500")

        straggler = asyncio.create_task(breaker.call(_straggler))  # admitted in CLOSED
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError):
            await breaker.call(_failure)  # → OPEN
        time.sleep(0.02)
        probe_release = asyncio.Event()

        async def _probe() -> str:
            await probe_release.wait()
            return "ok"

        probe = asyncio.create_task(breaker.call(_probe))
        await asyncio.sleep(0)
        assert breaker.state == CircuitState.HALF_OPEN

        if settle == "cancel":
            straggler.cancel()
        else:
            straggler_release.set()
        await asyncio.gather(straggler, return_exceptions=True)

        assert breaker.state == CircuitState.HALF_OPEN
        with pytest.raises(CircuitOpenError, match="HALF_OPEN"):
            await breaker.call(_success)  # still one probe in flight
        probe_release.set()
        assert await probe == "ok"
        assert breaker.state == CircuitState.CLOSED
