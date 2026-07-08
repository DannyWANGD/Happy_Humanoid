#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OUTPUT_DIR="${1:-artifacts}"
mkdir -p "${OUTPUT_DIR}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARCHIVE="${OUTPUT_DIR}/happy_humanoid_source_${STAMP}.tar.gz"

root_markdown=()
while IFS= read -r file; do
  root_markdown+=("${file#./}")
done < <(find . -maxdepth 1 -type f -name '*.md' | sort)

tar \
  --exclude='.git' \
  --exclude='.agents' \
  --exclude='.codex' \
  --exclude='.vscode' \
  --exclude='.idea' \
  --exclude='.pytest_cache' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='logs' \
  --exclude='artifacts' \
  --exclude='videos' \
  --exclude='outputs' \
  --exclude='runs' \
  --exclude='wandb' \
  --exclude='.pretrained_checkpoints' \
  --exclude='checkpoints' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  --exclude='*.onnx' \
  --exclude='*.usd' \
  --exclude='*.usda' \
  --exclude='*.usdc' \
  -czf "${ARCHIVE}" \
  .gitignore \
  pyproject.toml \
  requirements.txt \
  "${root_markdown[@]}" \
  configs \
  docs \
  scripts \
  src \
  tests

echo "${ARCHIVE}"
