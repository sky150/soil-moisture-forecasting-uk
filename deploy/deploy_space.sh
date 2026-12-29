#!/usr/bin/env bash
# Upload the dashboard to the Hugging Face Space. The Space builds deploy/space/Dockerfile.
# Usage: deploy/deploy_space.sh <user>/<space>      (needs `hf auth login` with a write token)
set -euo pipefail
SPACE="${1:?usage: deploy/deploy_space.sh <user>/<space>}"
cd "$(dirname "$0")/.."
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp deploy/space/Dockerfile deploy/space/README.md "$STAGE"/
cp pyproject.toml uv.lock "$STAGE"/
cp -R config .streamlit "$STAGE"/
mkdir -p "$STAGE/src"
for pkg in common features training inference dashboard; do      # wheel packages listed in pyproject.toml
  rsync -a --exclude '__pycache__' "src/$pkg" "$STAGE/src/"
done
uvx --from huggingface_hub hf upload "$SPACE" "$STAGE" . --repo-type space \
  --commit-message "Deploy $(git rev-parse --short HEAD)"
