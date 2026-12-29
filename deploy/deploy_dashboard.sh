#!/usr/bin/env bash
# Build and deploy the dashboard to Google Cloud Run (Cloud Build builds deploy/dashboard/Dockerfile).
# Needs: gcloud auth login, the project set (gcloud config set project ...), STORAGE_URI in .env.
# The service runs as the read-only service account soil-dashboard (Storage Object Viewer): no key file.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$(gcloud config get-value project 2>/dev/null)"
REGION="${REGION:-europe-west6}"            # same region as the bucket
SERVICE="${SERVICE:-soil-dashboard}"
STORAGE_URI="$(grep '^STORAGE_URI=' .env | cut -d= -f2-)"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp deploy/dashboard/Dockerfile pyproject.toml uv.lock README.md "$STAGE"/
cp -R config .streamlit "$STAGE"/
mkdir -p "$STAGE/src"
for pkg in common features training inference dashboard; do      # wheel packages listed in pyproject.toml
  rsync -a --exclude '__pycache__' "src/$pkg" "$STAGE/src/"
done

gcloud run deploy "$SERVICE" --quiet --source "$STAGE" --project "$PROJECT" --region "$REGION" \
  --service-account "soil-dashboard@${PROJECT}.iam.gserviceaccount.com" \
  --set-env-vars "STORAGE_URI=${STORAGE_URI}" \
  --port 7860 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 2 --session-affinity \
  --allow-unauthenticated --labels "git-sha=$(git rev-parse --short HEAD)"
