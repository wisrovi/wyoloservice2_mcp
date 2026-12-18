#!/bin/bash
# Runs the full pytest suite inside an isolated python:3.10-slim Docker container.
set -e
echo "Running tests in Docker container..."
docker run --rm \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/app:/app/src \
  -v "$(pwd)":/app \
  -w /app \
  python:3.10-slim \
  bash -c "pip install --no-cache-dir -e . pytest pytest-asyncio celery && pytest -p no:cacheprovider -v tests/"
