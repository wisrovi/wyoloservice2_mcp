"""Private test training launcher for invoker verification."""

from typing import Any, Dict
import httpx
import yaml

from wyolo_mcp.utils.credentials import get_credentials

CONFIG_SEGMENTATION: str = """
model: "yolo26n-seg.pt"
type: "yolo"
style: "segment"
train:
  task: "segment"
  batch: -1
  data: "/examples/ArchitecturePlan/data.yaml"
  epochs: 2
  imgsz: 640
  plots: true
sweeper:
  version: 1
  algorithm: optuna
  direction: maximize
  study_name: "architecture_segmentation"
  fitness: "metrics/mAP50(M)"
  tune: false
  sampler: "TPESampler"
  n_trials: 1
  search_space:
    model: ["choice", "yolo26n-seg.pt"]
    train:
      imgsz: ["choice", 640]
"""

CONFIG_DETECTION: str = """
model: "yolo26n.pt"
type: "yolo"
style: "detect"
train:
  task: "detect"
  batch: -1
  data: "/examples/Deteksi_komponen_elektronik.v1i/data.yaml"
  epochs: 2
  imgsz: 640
  plots: true
sweeper:
  version: 1
  algorithm: optuna
  direction: maximize
  study_name: "component_detection"
  fitness: "metrics/mAP50-95(B)"
  tune: false
  sampler: "TPESampler"
  n_trials: 1
  search_space:
    model: ["choice", "yolo26n.pt"]
    train:
      imgsz: ["choice", 640]
"""

CONFIG_CLASSIFICATION: str = """
model: "yolo26n-cls.pt"
type: "yolo"
style: "classify"
train:
  task: "classify"
  batch: -1
  data: "/examples/colorball.v8i.multiclass/"
  epochs: 2
  imgsz: 640
  plots: true
sweeper:
  version: 1
  algorithm: optuna
  direction: maximize
  study_name: "color_ball_classification"
  fitness: "metrics/accuracy_top1"
  tune: false
  sampler: "TPESampler"
  n_trials: 1
  search_space:
    model: ["choice", "yolo26n-cls.pt"]
    train:
      imgsz: ["choice", 640]
"""

_TEMPLATE_BY_TASK: Dict[str, tuple[str, str]] = {
    "detect": ("detection", CONFIG_DETECTION),
    "detection": ("detection", CONFIG_DETECTION),
    "segment": ("segmentation", CONFIG_SEGMENTATION),
    "segmentation": ("segmentation", CONFIG_SEGMENTATION),
    "classify": ("classification", CONFIG_CLASSIFICATION),
    "classification": ("classification", CONFIG_CLASSIFICATION),
}


async def launch_private_test_training(task_type: str, ip_address: str) -> Dict[str, Any]:
    """Launch a private smoke-test training study routed directly to a worker IP.

    Supports ``'detect'``/``'detection'``, ``'segment'``/``'segmentation'``, and
    ``'classify'``/``'classification'`` using built-in container datasets under
    ``/examples/``.

    Args:
        task_type: Vision task to test (detection, segmentation, or classification).
        ip_address: Physical IPv4 address of the target invoker worker.

    Returns:
        Dict[str, Any]: Submission result from the Control Server API.
    """
    normalized_key = (task_type or "").strip().lower()
    if normalized_key not in _TEMPLATE_BY_TASK:
        return {
            "success": False,
            "error": (
                f"Unsupported task_type '{task_type}'. Expected one of: "
                "'detect', 'detection', 'segment', 'segmentation', 'classify', 'classification'."
            ),
        }

    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": str(exc)}

    canonical_label, raw_yaml = _TEMPLATE_BY_TASK[normalized_key]
    config_dict = yaml.safe_load(raw_yaml)
    config_dict["sweeper"]["debug"] = ip_address
    config_dict["debug"] = ip_address
    config_dict["sweeper"]["target_worker_queue"] = ip_address

    final_yaml = yaml.dump(config_dict, default_flow_style=False)
    filename = f"test_{canonical_label}_{ip_address.replace('.', '_')}.yaml"

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            files = {"config_file": (filename, final_yaml.encode("utf-8"), "application/x-yaml")}
            data = {"mode": "private", "worker_name": ip_address}
            res = await client.post(f"{creds['api_url']}/train", files=files, data=data)
            if res.status_code == 200:
                return {"success": True, "task_type": canonical_label, "details": res.json()}
            return {"success": False, "error": res.text}
        except Exception as exc:
            return {"error": str(exc)}
