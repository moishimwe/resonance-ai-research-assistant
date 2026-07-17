#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="$(gcloud config get-value project)"
SERVICE="${SERVICE:-monk-research-assistant}"
REGION="${REGION:-asia-south1}"

echo "Deploying $SERVICE to Cloud Run in $REGION (project: $PROJECT_ID)..."

gcloud run deploy "$SERVICE" \
    --source . \
    --region "$REGION" \
    --allow-unauthenticated \
    --set-env-vars "MONK_MODEL=google_vertexai:gemini-2.5-pro,LANGSMITH_PROJECT=$SERVICE" \
    --set-secrets "POSTGRES_DSN=monk-postgres-dsn:latest,TAVILY_API_KEY=monk-tavily:latest,LANGSMITH_API_KEY=monk-langsmith:latest" \
    --memory 1Gi \
    --cpu 1 \
    --timeout 600 \
    --concurrency 4

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo "Deployed: $URL"
