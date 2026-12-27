#!/bin/bash
# Run the embedding and sentiment workers on the host against the compose Postgres/Redis.
# device=auto selects CUDA if present, MPS on Apple Silicon, CPU otherwise. Start the stack
# with the override first (it stops the Docker copies and publishes the ports used below):
#   docker compose -f docker-compose.yml -f docker-compose.native-ml.yml up -d
# Ctrl-C (or SIGTERM to this script) stops both workers and exits 0. If either worker
# exits by itself, the other is stopped and the script exits non-zero.
set -u
cd "$(dirname "$0")/.." || exit 1

# Exported values override .env.
export DATABASE_URL="${DATABASE_URL:-postgresql://postgres:postgres@127.0.0.1:15432/news_tracker}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:16379/0}"
# Compose restarts its workers; nothing restarts these. 100 (the max) rides out ~3 h of outage.
export WORKER_MAX_CONSECUTIVE_FAILURES="${WORKER_MAX_CONSECUTIVE_FAILURES:-100}"

# A host Redis/Postgres would accept the workers and serve them an empty queue, silently.
uv run python - <<'EOF' || exit 1
import asyncio, os, sys
from urllib.parse import urlsplit

import asyncpg
import redis


def check(var, probe):
    """Exit unless the server behind $var answers and runs Linux, as the compose ones do."""
    url = urlsplit(os.environ[var])
    where = f"native-ml-workers: {var} ({url.hostname}:{url.port})"
    try:
        reported = probe(os.environ[var])
    except Exception as e:
        sys.exit(f"{where} is unreachable; start it with docker-compose.native-ml.yml: {e}")
    if "linux" not in reported.lower():
        sys.exit(f"{where} is a host install, not the compose container ({reported!r})")


async def postgres_version(url):
    conn = await asyncpg.connect(url, timeout=5)
    try:
        return await conn.fetchval("SELECT version()")
    finally:
        await conn.close()


check("REDIS_URL", lambda url: redis.Redis.from_url(url, socket_timeout=5).info("server")["os"])
check("DATABASE_URL", lambda url: asyncio.run(postgres_version(url)))
EOF

# Metrics ports differ from the containers' because the API already publishes 8001 on the host.
uv run news-tracker embedding-worker --metrics-port 8003 &
embedding=$!
uv run news-tracker sentiment-worker --metrics-port 8004 &
sentiment=$!
stopping=
trap 'stopping=1; kill "$embedding" "$sentiment" 2>/dev/null' INT TERM

# macOS ships bash 3.2, which has no `wait -n`; poll until either worker exits.
while kill -0 "$embedding" 2>/dev/null && kill -0 "$sentiment" 2>/dev/null; do
    sleep 1
done
if kill -0 "$embedding" 2>/dev/null; then dead=$sentiment; else dead=$embedding; fi
wait "$dead"
status=$?
if [ -z "$stopping" ]; then
    echo "native-ml-workers: worker $dead exited with status $status; stopping the other" >&2
    kill "$embedding" "$sentiment" 2>/dev/null
fi
# A trapped signal cuts `wait` short; repeat until both workers have finished shutting down.
until wait; do :; done
[ -n "$stopping" ] && exit 0
[ "$status" -ne 0 ] && exit "$status"
exit 1
