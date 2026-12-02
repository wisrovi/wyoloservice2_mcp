"""MLflow S3 environment setup, URI resolution, and fitness metric extraction."""

import os
import re
from typing import Any, Dict, Optional
from urllib.parse import urlparse
import httpx

DEFAULT_MLFLOW_PORT: str = "23435"
DEFAULT_MINIO_PORT: str = "23439"
_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

_FITNESS_KEYS: tuple[str, ...] = (
    "fitness",
    "metrics/accuracy_top1",
    "metrics-accuracy-top1",
    "metrics/mAP50-95(B)",
    "metrics/mAP50-95B",
    "metrics-map50-95-b",
    "metrics/mAP50-95(M)",
    "metrics/mAP50-95M",
    "metrics-map50-95-m",
    "metrics/mAP50-95(P)",
    "metrics-map50-95-p",
    "metrics/mAP50(B)",
    "metrics/mAP50B",
    "metrics-map50-b",
    "metrics/mAP50(M)",
    "metrics-map50-m",
    "metrics/mAP50",
)


def configure_mlflow_s3_env(control_host: str) -> None:
    """Populate default MinIO/S3 environment variables for MLflow artifact clients.

    Args:
        control_host: Hostname or IPv4 address of the cluster control server.
    """
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"http://{control_host}:{DEFAULT_MINIO_PORT}")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "minioadmin")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minioadmin")


def fetch_study_api_metadata(api_url: str, study_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Query the Control Server ``/study/{study_id}`` endpoint for MLflow linkage.

    Args:
        api_url: Base URL of the NeuralForge Control Server API.
        study_id: Study UUID string.
        timeout: HTTP timeout in seconds.

    Returns:
        Dict[str, Any]: Parsed study metadata dictionary, or empty dict if unavailable.
    """
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/study/{study_id}", timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, dict):
                return payload
    except Exception:
        pass
    return {}


def resolve_mlflow_uri(creds: Dict[str, str], study_meta: Dict[str, Any]) -> str:
    """Resolve the MLflow tracking server base URL using port 23435 by default.

    Args:
        creds: Cluster credentials dictionary containing ``control_host``.
        study_meta: Metadata payload returned by ``GET /study/{study_id}``.

    Returns:
        str: Normalized MLflow tracking server base URL without trailing slash.
    """
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip().rstrip("/")
    if env_uri:
        return env_uri

    control_host = creds["control_host"]
    explicit_port = os.getenv("MLFLOW_PORT", "").strip()
    if explicit_port:
        return f"http://{control_host}:{explicit_port}"

    raw_mlflow_url = study_meta.get("mlflow_url") or (study_meta.get("results_data") or {}).get("mlflow_url")
    if isinstance(raw_mlflow_url, str) and "://" in raw_mlflow_url:
        parsed = urlparse(raw_mlflow_url)
        host = parsed.hostname or ""
        if parsed.scheme and parsed.netloc and (host in ("localhost", control_host) or _IPV4_RE.match(host)):
            return f"{parsed.scheme}://{parsed.netloc}"

    return f"http://{control_host}:{DEFAULT_MLFLOW_PORT}"


def extract_run_fitness(metrics: Dict[str, float]) -> Optional[float]:
    """Extract primary model fitness score from Ultralytics/MLflow run metrics.

    Args:
        metrics: Dictionary of metric names to float values.

    Returns:
        Optional[float]: Resolved fitness value, or ``None`` if no known metric is present.
    """
    if not metrics:
        return None
    for key in _FITNESS_KEYS:
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    lower_map = {k.lower(): float(v) for k, v in metrics.items() if v is not None}
    for key in _FITNESS_KEYS:
        if key.lower() in lower_map:
            return lower_map[key.lower()]
    return None
