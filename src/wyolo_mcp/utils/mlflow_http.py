"""HTTP-first MLflow artifact listing and streaming download utilities."""

import os
import shutil
from typing import Any, Dict, List, Optional
import httpx


def fetch_artifact_bytes(
    mlflow_uri: str,
    run_id: str,
    artifact_path: str,
    timeout: float = 20.0,
) -> Optional[bytes]:
    """Fetch raw artifact bytes from MLflow server ``/get-artifact`` HTTP endpoint.

    Args:
        mlflow_uri: Base URL of the MLflow tracking server.
        run_id: Target MLflow run UUID.
        artifact_path: Relative artifact path inside the run.
        timeout: HTTP request timeout in seconds.

    Returns:
        Optional[bytes]: Raw file bytes when HTTP 200 is returned, otherwise ``None``.
    """
    base = mlflow_uri.rstrip("/")
    for run_param in ("run_uuid", "run_id"):
        try:
            resp = httpx.get(
                f"{base}/get-artifact",
                params={"path": artifact_path, run_param: run_id},
                timeout=timeout,
                follow_redirects=True,
            )
            if resp.status_code == 200:
                return resp.content
        except Exception:
            continue
    return None


def list_run_artifacts(
    mlflow_uri: str,
    run_id: str,
    path: str = "",
    client: Any = None,
    timeout: float = 10.0,
) -> List[Dict[str, Any]]:
    """List artifacts inside an MLflow run directory via REST ``/artifacts/list``.

    Args:
        mlflow_uri: Base URL of the MLflow tracking server.
        run_id: Target MLflow run UUID.
        path: Optional relative subdirectory path within the run's artifact root.
        client: Optional ``MlflowClient`` instance used as fallback.
        timeout: HTTP timeout in seconds.

    Returns:
        List[Dict[str, Any]]: Normalized artifact entries with ``path`` and ``is_dir``.
    """
    params: Dict[str, str] = {"run_id": run_id}
    if path:
        params["path"] = path
    try:
        resp = httpx.get(
            f"{mlflow_uri.rstrip('/')}/api/2.0/mlflow/artifacts/list",
            params=params,
            timeout=timeout,
        )
        if resp.status_code == 200:
            return [
                {
                    "path": str(item.get("path", "")),
                    "is_dir": bool(item.get("is_dir", False)),
                    "file_size": int(item.get("file_size", 0) or 0),
                }
                for item in resp.json().get("files", [])
                if item.get("path")
            ]
    except Exception:
        pass

    if client is not None:
        try:
            return [
                {"path": str(i.path), "is_dir": bool(i.is_dir), "file_size": int(i.file_size or 0)}
                for i in client.list_artifacts(run_id, path or None)
            ]
        except Exception:
            return []
    return []


def download_artifact_to_file(
    mlflow_uri: str,
    run_id: str,
    artifact_path: str,
    dest_file: str,
    temp_dir: str,
    client: Any = None,
) -> bool:
    """Download a single MLflow run artifact to ``dest_file`` via HTTP or SDK fallback.

    Args:
        mlflow_uri: Base URL of the MLflow tracking server.
        run_id: Target MLflow run UUID.
        artifact_path: Relative artifact path inside the run.
        dest_file: Destination local file path.
        temp_dir: Scratch directory for optional SDK fallback downloads.
        client: Optional ``MlflowClient`` fallback instance.

    Returns:
        bool: ``True`` if the artifact was downloaded to ``dest_file``, ``False`` otherwise.
    """
    base = mlflow_uri.rstrip("/")
    for run_param in ("run_uuid", "run_id"):
        try:
            with httpx.stream(
                "GET",
                f"{base}/get-artifact",
                params={"path": artifact_path, run_param: run_id},
                timeout=60.0,
                follow_redirects=True,
            ) as resp:
                if resp.status_code == 200:
                    os.makedirs(os.path.dirname(os.path.abspath(dest_file)), exist_ok=True)
                    with open(dest_file, "wb") as out_f:
                        for chunk in resp.iter_bytes():
                            out_f.write(chunk)
                    return True
        except Exception:
            continue

    if client is not None:
        try:
            local_path = client.download_artifacts(run_id, artifact_path, dst_path=temp_dir)
            if local_path and os.path.isfile(local_path):
                os.makedirs(os.path.dirname(os.path.abspath(dest_file)), exist_ok=True)
                shutil.copy2(local_path, dest_file)
                return True
        except Exception:
            return False
    return False


def download_artifact_directory(
    mlflow_uri: str,
    run_id: str,
    artifact_dir: str,
    dest_dir: str,
    temp_dir: str,
    client: Any = None,
) -> int:
    """Recursively download an artifact folder from MLflow via HTTP listing + streaming.

    Args:
        mlflow_uri: Base URL of the MLflow tracking server.
        run_id: Target MLflow run UUID.
        artifact_dir: Relative folder path inside the run (``""`` for root).
        dest_dir: Destination local directory.
        temp_dir: Scratch directory for optional SDK fallback.
        client: Optional ``MlflowClient`` fallback instance.

    Returns:
        int: Total number of files downloaded into ``dest_dir``.
    """
    downloaded_count = 0
    stack = [artifact_dir]
    prefix = artifact_dir.strip("/")

    while stack:
        current = stack.pop()
        for entry in list_run_artifacts(mlflow_uri, run_id, current, client=None):
            entry_path = entry["path"]
            if entry["is_dir"]:
                stack.append(entry_path)
            else:
                rel = entry_path[len(prefix):].lstrip("/") if prefix and entry_path.startswith(prefix) else entry_path
                if download_artifact_to_file(mlflow_uri, run_id, entry_path, os.path.join(dest_dir, rel), temp_dir):
                    downloaded_count += 1

    if downloaded_count > 0:
        return downloaded_count

    if client is not None:
        try:
            sdk_path = client.download_artifacts(run_id, artifact_dir, dst_path=temp_dir)
            if sdk_path and os.path.isdir(sdk_path):
                shutil.copytree(sdk_path, dest_dir, dirs_exist_ok=True)
                return sum(len(files) for _, _, files in os.walk(dest_dir))
        except Exception:
            return 0
    return 0
