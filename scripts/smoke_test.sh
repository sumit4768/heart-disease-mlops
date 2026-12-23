#!/usr/bin/env bash
# Smoke-test a running API instance.
#   ./scripts/smoke_test.sh                     # http://localhost:8000
#   ./scripts/smoke_test.sh http://127.0.0.1:30080
set -euo pipefail
BASE_URL="${1:-http://localhost:8000}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "== waiting for ${BASE_URL}/health"
for i in $(seq 1 30); do
  if curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; then break; fi
  sleep 1
  [ "$i" -eq 30 ] && { echo "API did not become healthy"; exit 1; }
done
curl -fsS "${BASE_URL}/health"; echo

echo "== POST /predict (sample patient)"
RESP=$(curl -fsS -X POST "${BASE_URL}/predict" -H "Content-Type: application/json" \
  -d @"${DIR}/sample_request.json")
echo "${RESP}"
echo "${RESP}" | grep -q '"confidence"' || { echo "missing confidence in response"; exit 1; }

echo "== POST /predict with invalid input (expect 422)"
CODE=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" -d '{"age": 500}')
[ "${CODE}" = "422" ] || { echo "expected 422, got ${CODE}"; exit 1; }
echo "got 422 as expected"

echo "== GET /metrics (excerpt)"
curl -fsS "${BASE_URL}/metrics" | grep -E "^heart_api_(predictions|requests)_total" | head -5
echo "SMOKE TEST PASSED"
