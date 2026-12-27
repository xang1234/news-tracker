"""scripts/native-ml-workers.sh exit codes and shutdown, with a fake `uv` on PATH."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash script")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "native-ml-workers.sh"

# Stands in for `uv run python -` (the preflight) and `uv run news-tracker <worker> ...`.
FAKE_UV = """#!/bin/bash
if [ "$*" = "run python -" ]; then cat >/dev/null; exit "${FAKE_PREFLIGHT:-0}"; fi
worker=$3
echo $$ >> "$FAKE_DIR/pids"
[ "$worker" = "${FAKE_CRASH:-}" ] && exit "$FAKE_STATUS"
trap 'echo "$worker" >> "$FAKE_DIR/stopped"; exit 0' TERM
while :; do sleep 0.1; done
"""


def run_script(tmp_path: Path, **env: str) -> subprocess.Popen:
    uv = tmp_path / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(0o755)
    path = f"{tmp_path}{os.pathsep}{os.environ['PATH']}"
    return subprocess.Popen(
        [str(SCRIPT)], env={**os.environ, "PATH": path, "FAKE_DIR": str(tmp_path), **env}
    )


def lines(path: Path) -> list[str]:
    return path.read_text().split() if path.exists() else []


def assert_no_orphans(tmp_path: Path) -> None:
    for pid in lines(tmp_path / "pids"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)


def test_failed_preflight_starts_no_workers(tmp_path):
    assert run_script(tmp_path, FAKE_PREFLIGHT="1").wait(timeout=15) == 1
    assert lines(tmp_path / "pids") == []


@pytest.mark.parametrize(("status", "expected"), [("3", 3), ("0", 1)])
def test_worker_exit_stops_the_other_and_fails(tmp_path, status, expected):
    proc = run_script(tmp_path, FAKE_CRASH="embedding-worker", FAKE_STATUS=status)
    assert proc.wait(timeout=15) == expected
    assert lines(tmp_path / "stopped") == ["sentiment-worker"]
    assert_no_orphans(tmp_path)


def test_sigterm_stops_both_workers_and_exits_zero(tmp_path):
    proc = run_script(tmp_path)
    deadline = time.monotonic() + 10
    while len(lines(tmp_path / "pids")) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=15) == 0
    assert sorted(lines(tmp_path / "stopped")) == ["embedding-worker", "sentiment-worker"]
    assert_no_orphans(tmp_path)
