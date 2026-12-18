"""Training YAML generation and submission tools."""

import getpass
import os
import socket
import sys
from typing import Any, Dict, Optional
import httpx
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dto.training_config_dto import TrainingConfig, normalize_sampler
from wyolo_mcp.utils.credentials import get_credentials


def generate_training_yaml(config: TrainingConfig, output_dir: str = ".") -> Dict[str, Any]:
    """Generate a NeuralForgeAI training YAML configuration file and save it to disk.

    Normalizes Optuna sampler names (``TPESampler``, ``CmaEsSampler``, ``RandomSampler``)
    and ensures ``n_trials`` avoids redundant duplicates when no search space exists.

    Args:
        config: ``TrainingConfig`` instance defining study parameters.
        output_dir: Directory where the YAML configuration will be written.

    Returns:
        Dict[str, Any]: Generation status, saved file path, and summary message.
    """
    try:
        fitness_mapping = {
            "detect": "metrics/mAP50-95(B)",
            "segment": "metrics/mAP50-95(M)",
            "classify": "metrics/accuracy_top1",
            "obb": "metrics/mAP50-95(B)",
            "pose": "metrics/mAP50-95(P)",
        }
        fitness_metric = fitness_mapping.get(config.task, "metrics/mAP50-95(B)")
        canonical_sampler = normalize_sampler(config.sampler)

        models_list = list(config.models) if config.models else ["yolo26n.pt"]
        imgsz_list = list(config.imgsz) if config.imgsz else [640]
        resolved_trials = int(config.n_trials) if config.n_trials is not None else (
            1 if (len(models_list) <= 1 and len(imgsz_list) <= 1) else min(len(models_list) * len(imgsz_list), 10)
        )

        try:
            author = getpass.getuser()
        except Exception:
            author = socket.gethostname()

        yaml_config: Dict[str, Any] = {
            "model": models_list[0],
            "type": "yolo",
            "style": config.task,
            "metadata": {
                "content": config.metadata_content,
                "author": author,
                "documentation": config.metadata_documentation,
            },
            "train": {
                "task": config.task,
                "data": config.dataset,
                "epochs": config.epochs,
                **({"time": float(config.time)} if (config.time is not None and config.time > 0) else {}),
                "imgsz": imgsz_list[0],
            },
            "post_train": {
                "xai": config.enable_xai,
                "adversarial": config.enable_adversarial,
                "latex": config.enable_latex,
            },
            "sweeper": {
                "version": 2,
                "study_name": config.name,
                "direction": "maximize",
                "fitness": fitness_metric,
                "algorithm": "optuna",
                "sampler": canonical_sampler,
                "tune": False,
                "n_trials": resolved_trials,
                "search_space": {
                    "model": ["choice"] + models_list,
                    "train": {
                        "imgsz": ["choice"] + imgsz_list,
                    },
                },
            },
        }

        if config.target_worker:
            yaml_config["sweeper"]["debug"] = config.target_worker
            yaml_config["debug"] = config.target_worker
            yaml_config["sweeper"]["target_worker_queue"] = config.target_worker
        if config.start_at:
            yaml_config["start_at"] = config.start_at
            yaml_config["sweeper"]["start_at"] = config.start_at

        abs_dir = os.path.abspath(output_dir)
        os.makedirs(abs_dir, exist_ok=True)
        output_path = os.path.join(abs_dir, f"{config.name}.yaml")
        with open(output_path, "w", encoding="utf-8") as file_obj:
            yaml.dump(yaml_config, file_obj, default_flow_style=False, allow_unicode=True, sort_keys=False)

        return {"success": True, "yaml_path": output_path, "message": f"YAML configuration saved to {output_path}"}
    except Exception as exc:
        return {"error": str(exc)}


async def launch_training(
    yaml_path: str,
    mode: str = "public",
    worker_name: Optional[str] = None,
    priority: str = "medium",
    start_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit a locally saved YOLO training YAML configuration to the cluster API.

    Args:
        yaml_path: Absolute local file path to YAML file.
        mode: Execution mode (``'public'`` or ``'private'``).
        worker_name: Specific worker name or IP for private queue routing.
        priority: Priority in public queue (``'high'``, ``'medium'``, ``'low'``).
        start_at: Optional delayed start time string.

    Returns:
        Dict[str, Any]: Submission response with ``study_id`` or error detail.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": str(exc)}

    if not os.path.exists(yaml_path):
        return {"error": f"YAML file not found at {yaml_path}"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            with open(yaml_path, "r", encoding="utf-8") as file_obj:
                yaml_content = file_obj.read()

            filename = os.path.basename(yaml_path)
            try:
                parsed_yaml = yaml.safe_load(yaml_content)
                if isinstance(parsed_yaml, dict):
                    sweeper_cfg = parsed_yaml.get("sweeper") or {}
                    schedule_cfg = parsed_yaml.get("schedule") or {}
                    in_yaml_worker = (
                        sweeper_cfg.get("debug")
                        or parsed_yaml.get("debug")
                        or sweeper_cfg.get("target_worker_queue")
                    )
                    if in_yaml_worker and not worker_name:
                        worker_name = str(in_yaml_worker)
                        mode = "private"
                    if not start_at:
                        in_yaml_start = (
                            parsed_yaml.get("start_at")
                            or sweeper_cfg.get("start_at")
                            or schedule_cfg.get("start_after")
                            or schedule_cfg.get("start_at")
                        )
                        if in_yaml_start:
                            start_at = str(in_yaml_start)
            except Exception:
                pass

            files = {"config_file": (filename, yaml_content.encode("utf-8"), "application/x-yaml")}
            data = {"mode": mode, "priority": priority}
            if worker_name:
                data["worker_name"] = worker_name
            if start_at:
                data["start_at"] = start_at

            response = await client.post(f"{creds['api_url']}/train", files=files, data=data)
            if response.status_code == 200:
                resp_data = response.json()
                study_id = resp_data.get("study_id")
                if study_id:
                    try:
                        with open(yaml_path, "r", encoding="utf-8") as file_obj:
                            pyaml = yaml.safe_load(file_obj)
                        pyaml["study_id"] = study_id
                        with open(yaml_path, "w", encoding="utf-8") as file_obj:
                            yaml.dump(pyaml, file_obj, default_flow_style=False)
                        resp_data["message"] = f"Training launched. study_id '{study_id}' saved to {yaml_path}"
                    except Exception as exc:
                        resp_data["warning"] = f"Launched, but failed to save study_id: {exc}"
                return {"success": True, "details": resp_data}
            return {"success": False, "error": response.text}
        except Exception as exc:
            return {"error": str(exc)}
