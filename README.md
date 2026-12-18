<p align="center">
  <a href="https://linkedin.com/in/wisrovi-rodriguez"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
  <a href="https://wisrovi.dev"><img src="https://img.shields.io/badge/Author-wisrovi.dev-111827?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Portal" /></a>
  <a href="https://orcid.org/0009-0005-0710-1861"><img src="https://img.shields.io/badge/ORCID-0009--0005--0710--1861-A6CE39?style=for-the-badge&logo=orcid&logoColor=white" alt="ORCID" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm--Noncommercial-yellow.svg?style=for-the-badge" alt="License" /></a>
</p>

# NeuralForgeAI MCP Server (`wyoloservice-mcp`)

[![Version](https://img.shields.io/badge/version-0.5.4-blue.svg)](https://github.com/wisrovi/wyoloservice2_mcp)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/wyoloservice-mcp.svg)](https://pypi.org/project/wyoloservice-mcp/)

An enterprise **Model Context Protocol (MCP)** server that enables AI agents (Google Antigravity, Claude Desktop, OpenCode, Cursor) to orchestrate the NeuralForgeAI / Train Service 2 distributed YOLO training cluster, validate remote Samba/CIFS datasets, inspect Explainable AI (XAI) telemetry, and retrieve study artifacts.

---

## Key Technologies and Libraries

The `wyoloservice-mcp` service is engineered on an asynchronous, modular WPipe Python architecture utilizing the following core technologies and corporate libraries:

- **Python 3.10+:** Typed asynchronous runtime with strict Single Responsibility Principle (`<200` lines per module).
- **FastMCP / Model Context Protocol (`mcp>=1.0.0,<2.0.0`):** Standard stdio MCP server exposing 18 MLOps tools to LLM agents.
- **WPipe (`wpipe>=2.4.0`):** Corporate DAG orchestration engine managing initialization states (`mcp_server_pipeline`).
- **WRedis (`wredis>=0.9.6`):** Corporate Redis persistence client (`RedisKeyValueManager`) for invoker pause/resume state synchronization and Kubernetes Celery worker name resolution.
- **HTTPX:** Asynchronous HTTP client for parallel Control Server telemetry, Cluster Control API (`:8001` / `:30001`) queries, and HTTP-first MLflow (`:23435`) artifact streaming without requiring client-side S3 credentials.
- **Pydantic v2 & PyYAML:** Typed Data Transfer Objects (`TrainingConfig`) with Optuna sampler normalization (`TPESampler`, `CmaEsSampler`, `RandomSampler`) and Sweeper v2 YAML serialization.
- **Celery:** Distributed remote-control signaling (`cancel_consumer`, `add_consumer`, `broadcast`) hardened with a 7-day `visibility_timeout` (`604800`s) to protect long-running GPU trials.
- **Pytest, Pytest-Asyncio & Docker:** Isolated unit testing and code coverage execution inside `python:3.10-slim` containers.

---

## Core Features

1. **Flexible Credential & Environment Resolution:**
   Supports bare IPv4, custom `host:port`, or full URLs in `set_cluster_credentials` (preserving custom API ports while stripping `:port` for `control_host`) and automatically reads `NEURALFORGE_API_URL` when no local config file exists.
2. **Injection-Safe Remote Dataset Validation:**
   Executes ephemeral Docker checks against corporate Samba/CIFS shares passing paths strictly through environment variables (`TARGET_DATASET_PATH`, `TARGET_TASK`), validating Ultralytics `path` roots, `train` and `val` splits, and classification directories.
3. **HTTP-First MLflow Tracking & Artifact Streaming (`:23435`):**
   Resolves `mlflow_experiment_id`, `mlflow_run_id`, and `study_name` from `GET /study/{study_id}` to scope runs accurately, lists visual heatmaps via `/api/2.0/mlflow/artifacts/list`, and streams weights, DOCX/Markdown LLM reports, LaTeX tables, confusion matrices, and CSV metrics directly over HTTP `/get-artifact`.
4. **Canonical Sweeper v2 YAML Generation:**
   Normalizes Optuna samplers (`TPESampler`, `CmaEsSampler`, `RandomSampler`), sizes `n_trials` intelligently (`1` when single model and single resolution), and injects returned `study_id` values back into local YAML descriptors.
5. **Kubernetes-Aware Invoker Queue & Broadcast Control:**
   Uses `wredis` to resolve dynamic Kubernetes Celery worker names (`invoker:{ip}:celery_node_name`), manages all public GPU queues (`gpus_high`, `gpus_medium`, `gpus_low`, `wyolo_gpu_queue`), and excludes manager nodes (`NAS_Train_service`, `neuralforge-manager`) during Docker pull broadcasts.

---

## Installation Guide

### From Source (Development)
```bash
git clone https://github.com/wisrovi/wyoloservice2_mcp.git
cd wyoloservice2_mcp
pip install -e .
```

### Connecting to AI Assistants (`mcp.json`)
```json
{
  "mcpServers": {
    "neuralforge-mcp": {
      "command": "wyolo-mcp",
      "env": {
        "NEURALFORGE_API_URL": "http://<control_host_ip>:23442",
        "CIFS_USER": "<your_username>",
        "CIFS_PASS": "<your_password>"
      }
    }
  }
}
```

---

## Available MCP Tools (18 Tools)

1. `set_cluster_credentials(ip, cifs_user, cifs_pass)` — Persist cluster endpoint (`ip` or `host:port`) and CIFS credentials locally.
2. `get_cluster_status()` — Parallel `/health`, `/workers`, and `/tasks` telemetry with regex IPv4 extraction and SSH log commands.
3. `check_dataset_path(path)` — Injection-safe existence and directory preview check on CIFS storage.
4. `validate_dataset_advanced(dataset_path, task)` — Full YOLO YAML (`path`, `train`, `val`, `names`) and classification directory validator.
5. `generate_training_yaml(config, output_dir)` — Generate Sweeper v2 YAML descriptors for YOLO26 (`detect`, `segment`, `classify`, `obb`, `pose`).
6. `launch_training(yaml_path, mode, worker_name, priority, start_at)` — Dispatch YAML to `/train` (30s timeout) and persist `study_id`.
7. `launch_private_test_training(task_type, ip_address)` — Smoke-test an invoker node with built-in `/examples/` detection, segmentation, or classification datasets.
8. `get_study_details(study_id)` — Inspect live study state, active invoker, and trial metrics.
9. `cancel_study(study_id)` — Gracefully cancel a running study across manager and GPU invokers.
10. `manage_invoker_queues(worker_ip, action, mode, hours, until_time)` — Pause (`pause_temporal`, `pause_perpetual`) or `resume` public GPU queues via `wredis` and Celery.
11. `trigger_broadcast_docker_pull(image_name)` — Broadcast `force_docker_pull` exclusively to active GPU invoker workers.
12. `recommend_training_node(min_vram_gb, batch_size)` — Query Cluster Control API (`:8001` / `:30001`) or compute least-loaded invoker fallback.
13. `estimate_study_duration(dataset_path, epochs, model)` — Query Cluster Control ETA estimator or scale-aware local heuristic.
14. `preflight_check_node(worker_ip, dataset_yaml, task)` — Verify worker registration and YAML or classification folder path validity.
15. `get_study_xai_metrics(study_id)` — Fetch trial fitness, quantitative XAI Deletion AUC JSONs, and adversarial robustness results.
16. `get_study_heatmaps_summary(study_id, top_n)` — List Eigen-CAM/Grad-CAM heatmaps and evaluation plots via MLflow REST.
17. `download_study_artifact(study_id, artifact_type, trial_id, output_path)` — Download `best_weights`, `llm_report`, `xai_heatmaps`, `latex_tables`, `confusion_matrix`, or `results_csv`.
18. `download_mlflow_study_artifacts(study_id)` — Download and archive all study trial artifacts into a consolidated ZIP file.

---

## Running Unit Tests and Coverage (Dockerized)

All unit tests execute inside an isolated `python:3.10-slim` Docker container with `PYTHONDONTWRITEBYTECODE=1`:

```bash
# Execute unit test suite in Docker
./run_tests.sh

# Calculate code coverage report in Docker
./coverage.sh
```

---

## WPipe Architecture

- `dto/`: Pydantic v2 Data Transfer Objects (`TrainingConfig`, `normalize_sampler`).
- `states/`: Discrete WPipe pipeline steps (`mcp_startup_step`).
- `pipelines.py`: WPipe DAG definition (`mcp_server_pipeline`).
- `src/wyolo_mcp/utils/`: Single-responsibility tool and helper modules (`<200` lines each).
- `src/wyolo_mcp/server.py`: FastMCP tool registration and stdio entrypoint.
- `tests/`: Dockerized `pytest` unit test suite with extensive docstrings.

---

## Changelog

- **v0.5.4 (2026-12-02)**: Aligned executor tail log path in `get_cluster_status` to `executor_{executor_name}.log` matching Invoker log streaming, and forwarded `model` alongside `min_vram_gb` and `batch_size` to Cluster Control `/api/v1/cluster/recommend-node`.
- **v0.5.3 (2026-12-01)**: Fixed MLflow `:23435` port and `/study/{id}` run scoping, HTTP-first XAI/heatmap/artifact streaming, Optuna sampler normalization (`TPESampler`, `CmaEsSampler`, `RandomSampler`), `wredis` queue management with Kubernetes node resolution and 7-day Celery `visibility_timeout`, manager exclusion in Docker pull broadcasts, injection-safe CIFS dataset checks, IPv4 regex worker resolution, and `NEURALFORGE_API_URL` / `host:port` credential support.
- **v0.5.2 (2026-11-06)**: Refactored repository into modular WPipe architecture under 200 lines per file.
- **v0.5.1 (2026-11-03)**: Added vision `style` injection in `generate_training_yaml`.
- **v0.5.0 (2026-11-03)**: Added Cluster Admin inspection tools, XAI metrics tools, and targeted artifact downloads.

---

## Licensing and Citation

- **Community / Research:** PolyForm Noncommercial / AGPLv3 — see [LICENSE](LICENSE).
- **Commercial:** Requires a commercial license — see [COMMERCIAL.md](COMMERCIAL.md).
- **Academic Citation:** Please cite using [CITATION.cff](CITATION.cff) (`William Steve Rodriguez Villamizar`).
