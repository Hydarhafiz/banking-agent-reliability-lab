#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="$REPO_ROOT/vendor/tau2-bench"
TAG="v1.0.1"
REPO_URL="https://github.com/sierra-research/tau2-bench.git"

mkdir -p "$REPO_ROOT/vendor"

if [ ! -d "$TARGET_DIR/.git" ]; then
  git clone --depth 1 --branch "$TAG" "$REPO_URL" "$TARGET_DIR"
else
  git -C "$TARGET_DIR" fetch --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG"
  git -C "$TARGET_DIR" checkout --detach "$TAG"
fi

echo "tau2-bench tag: $TAG"
echo "tau2-bench commit: $(git -C "$TARGET_DIR" rev-parse HEAD)"
echo "TAU2_DATA_DIR=$TARGET_DIR/data"
