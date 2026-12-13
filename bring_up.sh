#!/usr/bin/env bash
# Wait for the Docker daemon, then build and start the LIMIT instance.
# Logs everything; intended to be run detached and read afterwards.
set -u
cd "$(dirname "$0")" || exit 1

echo "=== waiting for Docker daemon ==="
for i in $(seq 1 60); do
  if docker info --format '{{.ServerVersion}}' >/dev/null 2>&1; then
    echo "daemon up after ~$((i*5))s: $(docker info --format '{{.ServerVersion}}' 2>/dev/null)"
    break
  fi
  sleep 5
done
if ! docker info >/dev/null 2>&1; then
  echo "FAILED: Docker daemon never came up. Start Docker Desktop manually."
  exit 1
fi

echo
echo "=== checking the base image is pullable before building ==="
BASE="intersystems/iris-community:2026.1"
if docker pull "$BASE" 2>&1 | tail -4; then
  echo "base image OK: $BASE"
else
  echo "WARN: $BASE not pullable. Trying fallbacks."
  for alt in intersystems/iris-community:latest-em \
             intersystems/iris-community:latest-cd \
             intersystems/iris-community:2025.1; do
    echo "  trying $alt"
    if docker pull "$alt" 2>&1 | tail -2; then
      echo "USING FALLBACK: $alt"
      sed -i "s|IRIS_IMAGE: intersystems/iris-community:.*|IRIS_IMAGE: $alt|" docker-compose.yml
      break
    fi
  done
fi

echo
echo "=== docker compose up -d --build ==="
docker compose up -d --build 2>&1 | tail -40
rc=$?

echo
echo "=== status ==="
docker compose ps 2>&1

echo
echo "=== waiting for health ==="
for i in $(seq 1 40); do
  st=$(docker inspect -f '{{.State.Health.Status}}' iris-vector-limit 2>/dev/null)
  echo "  [$((i*10))s] health=$st"
  [ "$st" = "healthy" ] && break
  sleep 10
done

echo
echo "=== last 30 log lines ==="
docker compose logs --tail=30 iris-limit 2>&1

exit $rc
