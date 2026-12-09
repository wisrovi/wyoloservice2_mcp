# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.5.4] - 2026-12-02
### Fixed
- **Executor Log Path Alignment (`cluster_tools.py`):** Updated `get_cluster_status` SSH tail command from `logs_{executor_name}.txt` to `executor_{executor_name}.log` to match actual Invoker log file naming.
- **Model-Aware Node Recommendation (`cluster_tools.py`):** Added `model` parameter to `recommend_training_node` and passed `model` alongside `min_vram_gb` and `batch_size` to `/api/v1/cluster/recommend-node`.
- Bumped MCP package and pipeline version to `0.5.4`.

## [0.5.3] - 2026-12-01
### Fixed
- **MLflow Tracking Port, Experiment Resolution & Run Scoping:** Changed default MLflow port from `:5000` to `:23435` (overridable via `MLFLOW_PORT`, `MLFLOW_TRACKING_URI`, or `mlflow_url` from `GET /study/{study_id}`). Resolved `mlflow_experiment_id`, `mlflow_run_id`, and `study_name` via the Control Server API prior to querying MLflow so single-study queries never fail with `"Study <uuid> not found"` or mix unrelated runs in shared experiments.
- **Real XAI, Robustness & REST Heatmap Retrieval:** Updated `get_study_xai_metrics` to extract real Ultralytics fitness metrics (`metrics/accuracy_top1`, `metrics/mAP50-95(B)`, etc.) and fetch `extras/quantitative_xai/xai_validation_results.json` and `extras/adversarial/adversarial_results.json` via MLflow's `/get-artifact` HTTP endpoint. Updated `get_study_heatmaps_summary` to query `extras/model_focus`, `training_examples`, `validation_examples`, `evaluation_metrics`, and root artifacts via `/api/2.0/mlflow/artifacts/list` without requiring client-side S3 credentials.
- **HTTP-First Artifact Streaming & Worker Paths:** Configured default `MLFLOW_S3_ENDPOINT_URL` (`:23439`) and implemented direct HTTP streaming via `{mlflow_uri}/get-artifact` in `artifact_tools.py`. Updated `download_study_artifact` to support `best_weights`, `llm_report`, `xai_heatmaps`, `latex_tables`, `confusion_matrix`, and `results_csv` matching actual `wyoloservice2_worker` layout with legacy fallbacks, strict `trial_id` validation, and guaranteed temporary directory cleanup.
- **Optuna Sampler Normalization, Smart Trial Defaults & Test Launcher:** Normalized Optuna sampler aliases (`tpe` -> `TPESampler`, `cmaes` -> `CmaEsSampler`, `random` -> `RandomSampler`) to prevent `ValueError("Invalid sampler")` in `wyoloservice2_manager`. Sized default `n_trials` to `1` for single-model/single-resolution configs, set a 30s timeout in `launch_training`, and updated `launch_private_test_training` to use `/examples/Deteksi_komponen_elektronik.v1i/data.yaml` while supporting `segment`/`segmentation` and `classify`/`classification`.
- **Corporate `wredis` Integration, Celery 7-Day Visibility Timeout & Broadcast Filtering:** Replaced raw `redis` usage in `invoker_tools.py` with corporate `wredis.RedisKeyValueManager`, resolved Kubernetes Celery worker names from `invoker:{worker_ip}:celery_node_name`, added `wyolo_gpu_queue` to `public_queues`, enforced strict `action` validation (`pause_temporal`, `pause_perpetual`, `resume`), configured 7-day `visibility_timeout: 604800` on all Celery instances, and excluded `NAS_Train_service` and `neuralforge-manager` from `trigger_broadcast_docker_pull`.
- **Injection-Safe Dataset Validation, Cluster Admin Ports & Endpoint Parsing:** Eliminated shell/Python string interpolation in `dataset_tools.py` by passing paths via environment variables and validating `data.get("path")` and `val` splits. Updated `cluster_tools.py` and `estimator_tools.py` to extract IPv4 addresses via regex, accept classification directory paths in `preflight_check_node`, and target Cluster Control API ports `8001`/`30001` with local fallback. Enhanced `credentials.py` to preserve custom `:port` in `api_url` while stripping `:port` from `control_host`, and read `NEURALFORGE_API_URL` by default.

## [0.5.2] - 2026-11-06
### Added
- **WPipe Architectural Compliance:** Refactored `wyoloservice2_mcp` to 100% compliance with WPipe architecture and QA validation rules.
- **Dedicated DAG Pipeline:** Created `mcp_server_pipeline` in `pipelines.py` with `mcp_startup_step`.
- **Modular Layout:** Decomposed `server.py` into dedicated SRP utility modules under `src/wyolo_mcp/utils/`, strictly adhering to the 200-line SRP ceiling.
- **Typed DTOs:** Created Pydantic DTO models in `dto/training_config_dto.py` for structured study configuration.

## [0.5.1] - 2026-11-03
### Added
- **Vision Style Injection in Generated YAML:** `generate_training_yaml` now explicitly emits `style` parameter matching `config.task` (`detect`, `segment`, `classify`, etc.) to drive downstream Optuna objective fitness auto-mapping.

## [0.5.0] - 2026-11-03
### Added
- Integration with Kubernetes Cluster Admin API (`recommend_training_node`, `estimate_study_duration`, `preflight_check_node`).
- Explainable AI (XAI) and robustness metric inspection tools: `get_study_xai_metrics` and `get_study_heatmaps_summary`.
- Surgical artifact downloader `download_study_artifact` for targeted retrieval of weights (`best.pt`), reports (`LLM_Report.docx`), heatmaps, or LaTeX tables.
- Extended `TrainingConfig` and `generate_training_yaml` with full support for next-gen **YOLO26** architectures, multi-task settings (`obb`, `pose`), Optuna samplers (`TPESampler`, `CmaEsSampler`, `RandomSampler`), and post-training XAI toggles.
- Pinned `mcp>=1.0.0,<2.0.0` for rock-solid stability with the FastMCP protocol standard.

## [0.4.6] - 2026-10-28
### Added
- Optional `until_time` field in `manage_invoker_queues` MCP tool to allow pausing invoker nodes until a specific wall-clock time (`"HH:MM"`).
- Unit test for scheduled pause calculation in `tests/test_example.py`.

## [0.4.5] - 2026-10-26
### Added
- Optional `time` field in `TrainingConfig` and `generate_training_yaml` tool to support time-bounded training in Ultralytics YOLO with automatic infrastructure timeout scaling.
- Comprehensive unit tests in `tests/test_example.py` for optional `time` parameter handling.
- Documentation for test execution and Dockerized coverage.
