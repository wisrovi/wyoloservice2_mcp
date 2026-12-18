"""Worker IPv4 extraction, dataset path format, and Cluster Control URL helpers."""

import os
import re
from typing import Any, Dict, List, Optional

_IPV4_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_NON_DATASET_EXTS: tuple[str, ...] = (
    ".txt", ".json", ".csv", ".pt", ".pth", ".onnx", ".py", ".md", ".zip", ".tar", ".gz",
)


def extract_worker_ip(worker_name: str, queues: Any) -> str:
    """Extract an IPv4 private queue or node address from worker queues or worker name.

    Args:
        worker_name: Celery worker node identifier string.
        queues: List of queue names subscribed by the worker.

    Returns:
        str: Extracted IPv4 address string, or ``'Unknown'`` if no IPv4 is present.
    """
    if isinstance(queues, list):
        for item in queues:
            q_str = str(item.get("name", item)) if isinstance(item, dict) else str(item)
            match = _IPV4_REGEX.search(q_str)
            if match:
                return match.group(0)
    match = _IPV4_REGEX.search(str(worker_name or ""))
    if match:
        return match.group(0)
    return "Unknown"


def is_manager_entry(worker_name: str, queues: Any) -> bool:
    """Return True if a worker entry represents a manager orchestrator node.

    Args:
        worker_name: Celery worker name.
        queues: Subscribed queue list.

    Returns:
        bool: ``True`` when the worker is a manager node rather than a GPU invoker.
    """
    lowered = str(worker_name or "").lower()
    if lowered == "managers" or "nas_train_service" in lowered or "neuralforge-manager" in lowered or "manager" in lowered:
        return True
    if isinstance(queues, list) and queues and {str(q) for q in queues} == {"managers"}:
        return True
    return False


def cluster_admin_base_urls(host: str) -> List[str]:
    """Return ordered candidate Cluster Control Admin API base URLs (ports 8001 / 30001).

    Args:
        host: Cluster control host IP or hostname.

    Returns:
        List[str]: Candidate base URLs without trailing slashes.
    """
    explicit = os.getenv("CLUSTER_ADMIN_API_URL", "").strip().rstrip("/")
    candidates = [f"http://{host}:8001", f"http://{host}:30001"]
    return [explicit] + candidates if explicit else candidates


def cluster_admin_headers() -> Dict[str, str]:
    """Build optional bearer authorization header for Cluster Control Admin API.

    Returns:
        Dict[str, str]: Authorization header dictionary if ``CLUSTER_ADMIN_TOKEN`` is set.
    """
    token = os.getenv("CLUSTER_ADMIN_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def is_valid_dataset_spec(dataset_path: str, task: Optional[str] = None) -> bool:
    """Validate whether ``dataset_path`` is a valid YOLO YAML file or classification directory.

    Args:
        dataset_path: Dataset YAML file path or classification root folder path.
        task: Optional task hint (e.g. ``'classify'``, ``'detect'``).

    Returns:
        bool: ``True`` if path format is valid for YOLO training.
    """
    cleaned = (dataset_path or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered.endswith((".yaml", ".yml")):
        return True
    if lowered.endswith(_NON_DATASET_EXTS):
        return False
    if task and task.strip().lower() in ("classify", "classification"):
        return True
    return cleaned.startswith("/") or cleaned.endswith("/")
