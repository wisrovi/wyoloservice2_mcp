"""Explainable AI (XAI) and visual heatmap retrieval tools."""

import json
import os
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from wyolo_mcp.utils.credentials import get_credentials
from wyolo_mcp.utils.mlflow_helper import extract_run_fitness, resolve_study_runs
from wyolo_mcp.utils.mlflow_http import fetch_artifact_bytes, list_run_artifacts

_XAI_JSON_PATHS: tuple[str, ...] = (
    "extras/quantitative_xai/xai_validation_results.json",
    "extras/xai/xai_validation_results.json",
)
_ADVERSARIAL_JSON_PATHS: tuple[str, ...] = (
    "extras/adversarial/adversarial_results.json",
    "extras/adversarial_attacks/adversarial_results.json",
)
_HEATMAP_DIRS: tuple[str, ...] = (
    "extras/model_focus",
    "training_examples",
    "validation_examples",
    "evaluation_metrics",
    "",
)
_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


def _load_first_json_artifact(
    mlflow_uri: str,
    run_id: str,
    candidate_paths: tuple[str, ...],
) -> Optional[Dict[str, Any]]:
    """Fetch and parse the first available JSON artifact from candidate paths.

    Args:
        mlflow_uri: Base MLflow tracking server URL.
        run_id: Target MLflow run UUID.
        candidate_paths: Ordered candidate artifact paths to inspect.

    Returns:
        Optional[Dict[str, Any]]: Parsed JSON dictionary if found and valid, else ``None``.
    """
    for rel_path in candidate_paths:
        raw_bytes = fetch_artifact_bytes(mlflow_uri, run_id, rel_path)
        if raw_bytes:
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return None


def _extract_deletion_auc(
    xai_payload: Optional[Dict[str, Any]],
    metrics: Dict[str, float],
) -> Optional[float]:
    """Resolve Deletion AUC score from quantitative XAI JSON or run metrics.

    Args:
        xai_payload: Parsed ``xai_validation_results.json`` dictionary if present.
        metrics: Run metrics dictionary from MLflow.

    Returns:
        Optional[float]: Deletion AUC float score or ``None`` if unavailable.
    """
    if isinstance(xai_payload, dict):
        for key in ("deletion_auc", "mean_deletion_auc", "xai_deletion_auc", "auc"):
            val = xai_payload.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    for m_key in ("deletion_auc", "xai_deletion_auc", "metrics/deletion_auc"):
        if m_key in metrics and metrics[m_key] is not None:
            return float(metrics[m_key])
    return None


def get_study_xai_metrics(study_id: str) -> Dict[str, Any]:
    """Retrieve Explainable AI (XAI) and adversarial robustness metrics from MLflow.

    Resolves the study experiment and run scope via the Control Server API first,
    reads real Ultralytics fitness metrics, and fetches quantitative XAI and
    adversarial JSON artifacts via MLflow's ``/get-artifact`` HTTP endpoint.

    Args:
        study_id: Study UUID or experiment identifier string.

    Returns:
        Dict[str, Any]: Summary of trials with fitness, XAI AUC, and adversarial scores.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": f"Failed to retrieve cluster credentials: {exc}"}

    resolved = resolve_study_runs(creds, study_id)
    if "error" in resolved:
        return {"error": resolved["error"]}

    mlflow_uri: str = resolved["mlflow_uri"]
    trials_summary: List[Dict[str, Any]] = []
    for run in resolved["runs"]:
        run_id = run["run_id"]
        metrics = run["metrics"]
        xai_json = _load_first_json_artifact(mlflow_uri, run_id, _XAI_JSON_PATHS)
        adv_json = _load_first_json_artifact(mlflow_uri, run_id, _ADVERSARIAL_JSON_PATHS)

        entry: Dict[str, Any] = {
            "run_id": run_id,
            "status": run["status"],
            "fitness": extract_run_fitness(metrics),
            "xai_deletion_auc": _extract_deletion_auc(xai_json, metrics),
        }
        if xai_json is not None:
            entry["quantitative_xai"] = xai_json
        if adv_json is not None:
            entry["adversarial_robustness"] = adv_json
        trials_summary.append(entry)

    return {
        "status": "success",
        "study_id": study_id,
        "mlflow_uri": mlflow_uri,
        "trials_xai_summary": trials_summary,
    }


def get_study_heatmaps_summary(study_id: str, top_n: int = 10) -> Dict[str, Any]:
    """Retrieve generated visual heatmaps and diagnostic plots for a study from MLflow.

    Inspects ``extras/model_focus``, ``training_examples``, ``validation_examples``,
    ``evaluation_metrics``, and root artifacts via MLflow REST ``/api/2.0/mlflow/artifacts/list``
    so no local S3 credentials are required.

    Args:
        study_id: Study UUID or experiment identifier string.
        top_n: Maximum number of visual artifacts to return.

    Returns:
        Dict[str, Any]: Discovered heatmap/plot metadata and direct HTTP download URLs.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": f"Failed to retrieve cluster credentials: {exc}"}

    resolved = resolve_study_runs(creds, study_id)
    if "error" in resolved:
        return {"error": resolved["error"]}

    mlflow_uri: str = resolved["mlflow_uri"]
    mlflow_client = resolved.get("client")
    max_items = max(1, int(top_n))
    heatmaps: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for run in resolved["runs"]:
        run_id = run["run_id"]
        for folder in _HEATMAP_DIRS:
            entries = list_run_artifacts(mlflow_uri, run_id, folder, client=mlflow_client)
            for item in entries:
                art_path = item["path"]
                if item["is_dir"] or not art_path.lower().endswith(_IMAGE_EXTENSIONS):
                    continue
                dedup_key = (run_id, art_path)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                heatmaps.append(
                    {
                        "run_id": run_id,
                        "category": folder or "root",
                        "filename": os.path.basename(art_path),
                        "path": art_path,
                        "download_url": f"{mlflow_uri}/get-artifact?path={quote(art_path)}&run_uuid={run_id}",
                    }
                )
                if len(heatmaps) >= max_items:
                    break
            if len(heatmaps) >= max_items:
                break
        if len(heatmaps) >= max_items:
            break

    return {"status": "success", "study_id": study_id, "mlflow_uri": mlflow_uri, "heatmaps": heatmaps}
