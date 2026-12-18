"""Study artifact download tools using HTTP-first MLflow streaming."""

import os
import shutil
import tempfile
from typing import Any, Dict, Optional

from wyolo_mcp.utils.credentials import get_credentials
from wyolo_mcp.utils.mlflow_helper import extract_run_fitness, resolve_study_runs
from wyolo_mcp.utils.mlflow_http import download_artifact_directory, download_artifact_to_file

_FILE_ARTIFACT_CANDIDATES: Dict[str, tuple[str, ...]] = {
    "best_weights": ("model_weights/best.pt", "weights/best.pt", "pytorch_model.pth", "best.pt"),
    "llm_report": (
        "extras/llm/LLM_Report.docx",
        "extras/llm/LLM_Report.md",
        "extras/GLOBAL_RESEARCH_EXPLANATION.md",
        "llm.md",
        "report/LLM_Report.docx",
        "report/GLOBAL_RESEARCH_EXPLANATION.md",
    ),
    "latex_tables": ("extras/paper_table_results/comparative_metrics.tex", "latex/table_results.tex", "table_results.tex"),
    "confusion_matrix": (
        "evaluation_metrics/confusion_matrix.png",
        "confusion_matrix.png",
        "evaluation_metrics/confusion_matrix_normalized.png",
    ),
    "results_csv": ("evaluation_metrics/results.csv", "results.csv"),
}

_DEFAULT_FILE_PREFIX: Dict[str, str] = {
    "best_weights": "best",
    "llm_report": "report",
    "latex_tables": "comparative_metrics",
    "confusion_matrix": "confusion_matrix",
    "results_csv": "results",
}


def download_mlflow_study_artifacts(study_id: str) -> Dict[str, Any]:
    """Download all artifacts for a NeuralForge Study from MLflow into a ZIP archive.

    Args:
        study_id: Target study UUID or experiment name.

    Returns:
        Dict[str, Any]: Destination zip path and execution summary, or error details.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": f"Failed to retrieve cluster credentials: {exc}"}

    resolved = resolve_study_runs(creds, study_id)
    if "error" in resolved:
        return {"error": resolved["error"]}

    runs = resolved["runs"]
    if not runs:
        return {"error": f"No trials found for study {study_id}"}

    mlflow_uri: str = resolved["mlflow_uri"]
    mlflow_client = resolved.get("client")
    temp_dir = tempfile.mkdtemp(prefix=f"study_{study_id}_")
    sdk_scratch = tempfile.mkdtemp(prefix=f"study_sdk_{study_id}_")
    try:
        total_files = 0
        for run in runs:
            run_dir = os.path.join(temp_dir, f"trial_{run['run_id']}")
            os.makedirs(run_dir, exist_ok=True)
            total_files += download_artifact_directory(
                mlflow_uri, run["run_id"], "", run_dir, sdk_scratch, client=mlflow_client
            )

        zip_base = os.path.join(tempfile.gettempdir(), f"study_artifacts_{study_id}")
        shutil.make_archive(zip_base, "zip", temp_dir)
        return {
            "success": True,
            "zip_path": f"{zip_base}.zip",
            "trials_count": len(runs),
            "files_count": total_files,
            "message": f"Artifacts for {len(runs)} trials ({total_files} files) downloaded and zipped successfully.",
        }
    except Exception as exc:
        return {"error": f"Failed to download study artifacts from MLflow: {exc}"}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(sdk_scratch, ignore_errors=True)


def download_study_artifact(
    study_id: str,
    artifact_type: str = "best_weights",
    trial_id: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Download a specific study artifact via MLflow HTTP ``/get-artifact``.

    Supports ``best_weights``, ``llm_report``, ``xai_heatmaps``, ``latex_tables``,
    ``confusion_matrix``, and ``results_csv``, checking primary + legacy paths.

    Args:
        study_id: Target study UUID or experiment identifier.
        artifact_type: Target artifact category name.
        trial_id: Optional specific MLflow run ID to download from.
        output_path: Optional destination file or directory path on local disk.

    Returns:
        Dict[str, Any]: Download status, resolved run ID, and local destination path.
    """
    supported = set(_FILE_ARTIFACT_CANDIDATES.keys()) | {"xai_heatmaps"}
    if artifact_type not in supported:
        return {"success": False, "error": f"Unknown artifact_type '{artifact_type}'. Supported: {sorted(supported)}"}

    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": f"Failed to retrieve cluster credentials: {exc}"}

    resolved = resolve_study_runs(creds, study_id)
    if "error" in resolved:
        return {"error": resolved["error"]}

    runs = list(resolved["runs"])
    if not runs:
        return {"error": f"No trials found for study {study_id}"}

    if trial_id:
        matched = [r for r in runs if r["run_id"] == trial_id]
        if not matched:
            return {"success": False, "error": f"Trial '{trial_id}' not found in study '{study_id}'."}
        target_run = matched[0]
    else:
        runs.sort(
            key=lambda r: extract_run_fitness(r["metrics"]) if extract_run_fitness(r["metrics"]) is not None else -1.0,
            reverse=True,
        )
        target_run = runs[0]

    run_id: str = target_run["run_id"]
    mlflow_uri: str = resolved["mlflow_uri"]
    mlflow_client = resolved.get("client")
    temp_dir = tempfile.mkdtemp(prefix=f"artifact_{study_id}_")

    try:
        if artifact_type == "xai_heatmaps":
            final_dir = os.path.abspath(output_path) if output_path else os.path.abspath(f"heatmaps_{study_id}")
            count = download_artifact_directory(
                mlflow_uri, run_id, "extras/model_focus", final_dir, temp_dir, client=mlflow_client
            )
            if count > 0:
                return {"success": True, "artifact_type": artifact_type, "directory_path": final_dir, "files_count": count, "run_id": run_id}
            return {"success": False, "error": f"extras/model_focus heatmaps not found in run {run_id}"}

        candidates = _FILE_ARTIFACT_CANDIDATES[artifact_type]
        for rel_path in candidates:
            ext = os.path.splitext(rel_path)[1]
            prefix = _DEFAULT_FILE_PREFIX[artifact_type]
            staged_file = os.path.join(temp_dir, os.path.basename(rel_path))
            if download_artifact_to_file(mlflow_uri, run_id, rel_path, staged_file, temp_dir, client=mlflow_client):
                final_dest = os.path.abspath(output_path) if output_path else os.path.abspath(f"{prefix}_{study_id}{ext}")
                os.makedirs(os.path.dirname(final_dest) or ".", exist_ok=True)
                shutil.copy2(staged_file, final_dest)
                return {
                    "success": True,
                    "artifact_type": artifact_type,
                    "artifact_source_path": rel_path,
                    "file_path": final_dest,
                    "run_id": run_id,
                }
        return {"success": False, "error": f"Artifact '{artifact_type}' not found in run {run_id} (checked: {list(candidates)})."}
    except Exception as exc:
        return {"error": f"Failed to download study artifact: {exc}"}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
