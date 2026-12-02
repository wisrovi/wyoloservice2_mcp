#!/bin/bash
# Calculates unit test code coverage inside an isolated python:3.10-slim Docker container.
set -e
echo "Calculating test coverage in Docker container..."
docker run --rm \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/app:/app/src \
  -v "$(pwd)":/app \
  -w /app \
  python:3.10-slim \
  bash -c "pip install --no-cache-dir -e . pytest pytest-cov pytest-asyncio celery && COVERAGE_FILE=/tmp/.coverage pytest -p no:cacheprovider --cov=wyolo_mcp --cov=dto --cov=pipelines --cov=states --cov-report=term-missing tests/"
