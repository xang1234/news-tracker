#!/bin/sh
# Run the embedding and sentiment workers on the host against the compose Postgres/Redis.
# device=auto selects MPS on Apple Silicon and CPU elsewhere. Stop the Docker copies first:
#   docker compose -f docker-compose.yml -f docker-compose.native-ml.yml up -d
# Ctrl-C (or SIGTERM to this script) stops both workers.
set -u
cd "$(dirname "$0")/.." || exit 1

export DATABASE_URL="${DATABASE_URL:-postgresql://postgres:postgres@localhost:5432/news_tracker}"
export REDIS_URL="${REDIS_URL:-redis://localhost:6379/0}"

# Metrics ports differ from the containers' because the API already publishes 8001 on the host.
uv run news-tracker embedding-worker --metrics-port 8003 &
embedding=$!
uv run news-tracker sentiment-worker --metrics-port 8004 &
sentiment=$!
trap 'kill "$embedding" "$sentiment" 2>/dev/null' INT TERM
# A trapped signal ends the first wait early; the second lets the workers finish shutting down.
wait
wait
