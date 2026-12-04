#!/usr/bin/env bash
# Read-only checks before `make up`. Never installs, pulls, or stops anything.
set -euo pipefail

COMPOSE_FILE="$(dirname "$0")/../infrastructure/compose/docker-compose.yml"
COMPOSE_ENV="$(dirname "$0")/../infrastructure/compose/.env"
# Read tier settings from the environment, then from Compose's .env file.
setting() {
    local value="${!1:-}"
    if [ -z "$value" ] && [ -f "$COMPOSE_ENV" ]; then
        value=$(grep -E "^$1=" "$COMPOSE_ENV" | tail -1 | cut -d= -f2-)
    fi
    echo "${value:-$2}"
}
SMALL_MODEL=$(setting SMALL_MODEL llama3.2:3b)
LARGE_MODEL=$(setting LARGE_MODEL phi3:latest)
ROUTING_ENABLED=$(setting ROUTING_ENABLED true)
PORTS=(6333 8000 8001 8002 8003 8080)

fail() { echo "preflight: $*" >&2; exit 1; }

docker info >/dev/null 2>&1 || fail "Docker is not running. Start Docker Desktop (open -a Docker)."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is required."

tags=$(curl --fail --silent --max-time 5 http://127.0.0.1:11434/api/tags) \
    || fail "Ollama is not reachable on :11434. Run: ollama serve"
tiers=("$LARGE_MODEL")
[ "$ROUTING_ENABLED" = "false" ] || tiers+=("$SMALL_MODEL")
# Hosted tiers (claude-*, gpt-*, o*) need no local model.
models=()
for model in "${tiers[@]}"; do
    case "$model" in claude-*|gpt-*|o1*|o3*|o4*) ;; *) models+=("$model") ;; esac
done
for model in ${models[@]+"${models[@]}"}; do
    grep -q "\"name\":\"$model\"" <<<"$tags" || fail "Model $model is missing. Run: ollama pull $model"
done

# If this stack is already up, its own containers hold the ports.
if [ -z "$(docker compose -f "$COMPOSE_FILE" ps -q 2>/dev/null)" ]; then
    busy=()
    for port in "${PORTS[@]}"; do
        lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1 && busy+=("$port")
    done
    [ ${#busy[@]} -eq 0 ] || fail "Port(s) ${busy[*]} already in use. Find the owner with: lsof -nP -iTCP:<port> -sTCP:LISTEN"
fi

echo "preflight: Docker, Ollama (${models[*]:-no local models}), hosted tiers and ports OK."
