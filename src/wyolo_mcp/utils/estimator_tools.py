"""Study duration estimation utilities for NeuralForge MCP."""

import os
import re
from typing import Any, Dict, List
import httpx

from wyolo_mcp.utils.credentials import get_credentials

_MODEL_SCALE_RE = re.compile(r"yolo[a-z0-9]*?([nsmlx])(?=[-.]|$)", re.IGNORECASE)
_SCALE_SECS_PER_EPOCH: Dict[str, float] = {
    "n": 25.0,
    "s": 35.0,
    "m": 55.0,
    "l": 85.0,
    "x": 110.0,
}


def _candidate_admin_urls(host: str) -> List[str]:
    """Build Cluster Control API base URLs (ports 8001 / 30001).

    Args:
        host: Cluster control host IP or hostname.

    Returns:
        List[str]: Ordered list of candidate Cluster Control API base URLs.
    """
    explicit = os.getenv("CLUSTER_ADMIN_API_URL", "").strip().rstrip("/")
    urls = [f"http://{host}:8001", f"http://{host}:30001"]
    return [explicit] + urls if explicit else urls


def _estimate_secs_per_epoch(model: str) -> float:
    """Estimate baseline seconds per epoch based on YOLO architecture scale (n/s/m/l/x).

    Args:
        model: Model checkpoint name (e.g. ``'yolo26s-seg.pt'``, ``'yolov8x-cls.pt'``).

    Returns:
        float: Heuristic seconds per epoch on an average cluster GPU.
    """
    basename = os.path.basename((model or "").strip()).lower()
    match = _MODEL_SCALE_RE.search(basename)
    if match:
        return _SCALE_SECS_PER_EPOCH.get(match.group(1).lower(), 25.0)
    return 25.0


async def estimate_study_duration(
    dataset_path: str,
    epochs: int = 100,
    model: str = "yolo26n.pt",
) -> Dict[str, Any]:
    """Estimate expected training duration via Cluster Control API (:8001/:30001) or local heuristic.

    Args:
        dataset_path: Dataset YAML or classification folder path string.
        epochs: Number of training epochs.
        model: Target YOLO model checkpoint name.

    Returns:
        Dict[str, Any]: Duration estimation in minutes and hours with source metadata.
    """
    host = None
    try:
        creds = get_credentials()
        host = creds.get("control_host", "localhost")
    except Exception:
        host = None

    if host:
        token = os.getenv("CLUSTER_ADMIN_TOKEN", "").strip()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with httpx.AsyncClient(timeout=6.0) as client:
            for base_url in _candidate_admin_urls(host):
                try:
                    res = await client.get(
                        f"{base_url}/api/v1/cluster/estimate-duration",
                        params={"dataset": dataset_path, "epochs": epochs, "model": model},
                        headers=headers,
                    )
                    if res.status_code == 200:
                        payload = res.json()
                        return {"status": "success", "source": "cluster_admin_api", "estimate": payload}
                except Exception:
                    continue

    secs_per_epoch = _estimate_secs_per_epoch(model)
    total_secs = secs_per_epoch * max(1, int(epochs))
    mins = round(total_secs / 60.0, 1)
    hours = round(mins / 60.0, 2)

    return {
        "status": "success",
        "source": "heuristic_model",
        "estimated_minutes": mins,
        "estimated_hours": hours,
        "parameters": {"model": model, "epochs": epochs, "dataset_path": dataset_path},
    }
