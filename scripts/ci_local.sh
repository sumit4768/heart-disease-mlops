#!/usr/bin/env bash
# Run the same stages as .github/workflows/ci.yml locally. Stops at the first failure.
set -euo pipefail
step() { printf "\n\033[1;34m==> %s\033[0m\n" "$1"; }
step "1/5 Lint (ruff check + format check)"
ruff check .
ruff format --check .
step "2/5 Data download + checksum"
python scripts/download_data.py
step "3/5 Unit tests (pytest + coverage)"
pytest -q --cov=heart --cov=api --cov-report=term-missing:skip-covered
step "4/5 Train (quick mode) + quality gate"
# keep the committed full model: back it up and restore on exit
BACKUP=$(mktemp -d); cp -r models reports "$BACKUP"/
trap 'cp -r "$BACKUP"/models "$BACKUP"/reports . ; rm -rf "$BACKUP"' EXIT
python -m heart.train --quick > /tmp/train.log 2>&1 || { tail -40 /tmp/train.log; exit 1; }
python -c "import json,sys; m=json.load(open('models/metadata.json'))['metrics']; print('cv_roc_auc_mean =', m['cv_roc_auc_mean']); sys.exit(0 if m['cv_roc_auc_mean']>=0.85 else 'quality gate failed')"
step "5/5 Docker build"
if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  docker build -q -t heart-disease-api:ci ${DOCKER_BUILD_ARGS:-} .
else
  echo "docker not available - skipped"
fi
printf "\n\033[1;32mCI PASSED\033[0m\n"
