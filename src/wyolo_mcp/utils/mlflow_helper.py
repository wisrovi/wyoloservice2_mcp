"""Shared MLflow experiment and study-scoped run resolution utilities."""

from typing import Any, Dict, List, Optional
from urllib.parse import quote
import httpx

from wyolo_mcp.utils.mlflow_uri_utils import (
    configure_mlflow_s3_env,
    extract_run_fitness,
    fetch_study_api_metadata,
    resolve_mlflow_uri,
)

__all__ = [
    "configure_mlflow_s3_env",
    "extract_run_fitness",
    "fetch_study_api_metadata",
    "resolve_mlflow_uri",
    "resolve_study_runs",
]


def _normalize_rest_run(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an MLflow REST API run JSON object into normalized dict format.

    Args:
        raw: Run object from MLflow REST ``/runs/search`` or ``/runs/get``.

    Returns:
        Dict[str, Any]: Normalized run dictionary with ``run_id``, ``status``, ``metrics``, ``tags``.
    """
    info = raw.get("info", {})
    data = raw.get("data", {})
    metrics = {m["key"]: float(m["value"]) for m in data.get("metrics", []) if "key" in m and "value" in m}
    tags = {t["key"]: str(t.get("value", "")) for t in data.get("tags", []) if "key" in t}
    return {"run_id": str(info.get("run_id", "")), "status": str(info.get("status", "")), "metrics": metrics, "tags": tags}


def _search_runs_via_rest(
    mlflow_uri: str,
    exp_id: Optional[str],
    exp_names: List[str],
    run_id: Optional[str],
) -> List[Dict[str, Any]]:
    """Query MLflow 2.0 REST API for experiment runs or a specific run ID.

    Args:
        mlflow_uri: Base MLflow tracking URL.
        exp_id: Resolved experiment ID if known.
        exp_names: Candidate experiment names to query.
        run_id: Specific ``mlflow_run_id`` if known.

    Returns:
        List[Dict[str, Any]]: List of normalized run dictionaries.
    """
    resolved_exp_id = str(exp_id) if exp_id else None
    if not resolved_exp_id:
        for name in exp_names:
            try:
                url = f"{mlflow_uri}/api/2.0/mlflow/experiments/get-by-name?experiment_name={quote(name)}"
                r = httpx.get(url, timeout=5.0)
                if r.status_code == 200:
                    resolved_exp_id = r.json().get("experiment", {}).get("experiment_id")
                    if resolved_exp_id:
                        break
            except Exception:
                continue

    runs: List[Dict[str, Any]] = []
    if resolved_exp_id:
        try:
            r = httpx.post(
                f"{mlflow_uri}/api/2.0/mlflow/runs/search",
                json={"experiment_ids": [str(resolved_exp_id)], "max_results": 100},
                timeout=8.0,
            )
            if r.status_code == 200:
                runs = [_normalize_rest_run(item) for item in r.json().get("runs", [])]
        except Exception:
            runs = []

    if run_id and not any(item["run_id"] == run_id for item in runs):
        try:
            r = httpx.get(f"{mlflow_uri}/api/2.0/mlflow/runs/get?run_id={quote(run_id)}", timeout=5.0)
            if r.status_code == 200 and "run" in r.json():
                runs.insert(0, _normalize_rest_run(r.json()["run"]))
        except Exception:
            pass
    return runs


def resolve_study_runs(creds: Dict[str, str], study_id: str) -> Dict[str, Any]:
    """Resolve MLflow URI and scoped trial runs for ``study_id``.

    Queries ``GET {api_url}/study/{study_id}`` first to resolve ``mlflow_experiment_id``,
    ``mlflow_run_id``, and ``study_name``, then scopes returned runs so unrelated runs
    sharing an experiment name are never mixed together.

    Args:
        creds: Cluster credentials dictionary.
        study_id: Study UUID or experiment identifier.

    Returns:
        Dict[str, Any]: Dictionary with ``mlflow_uri``, ``runs``, ``client``, or ``error``.
    """
    configure_mlflow_s3_env(creds["control_host"])
    study_meta = fetch_study_api_metadata(creds["api_url"], study_id)
    mlflow_uri = resolve_mlflow_uri(creds, study_meta)

    results_block = study_meta.get("results_data") if isinstance(study_meta.get("results_data"), dict) else {}
    sweeper_block = ((study_meta.get("config") or {}).get("sweeper") or {}) if isinstance(study_meta.get("config"), dict) else {}

    exp_id = study_meta.get("mlflow_experiment_id") or results_block.get("mlflow_experiment_id")
    target_run_id = study_meta.get("mlflow_run_id") or results_block.get("mlflow_run_id")
    study_name = study_meta.get("study_name") or sweeper_block.get("study_name")
    candidate_names = [n for n in dict.fromkeys([study_name, study_id]) if isinstance(n, str) and n]

    mlflow_client: Any = None
    all_runs: List[Dict[str, Any]] = []
    try:
        from mlflow.client import MlflowClient

        mlflow_client = MlflowClient(tracking_uri=mlflow_uri)
        exp_obj = None
        if exp_id:
            try:
                exp_obj = mlflow_client.get_experiment(str(exp_id))
            except Exception:
                exp_obj = None
        if not exp_obj:
            for name in candidate_names:
                exp_obj = mlflow_client.get_experiment_by_name(name)
                if exp_obj:
                    break
        if not exp_obj:
            try:
                exp_obj = mlflow_client.get_experiment(study_id)
            except Exception:
                exp_obj = None

        if exp_obj:
            sdk_runs = mlflow_client.search_runs(experiment_ids=[exp_obj.experiment_id])
            all_runs = [
                {
                    "run_id": str(r.info.run_id),
                    "status": str(r.info.status),
                    "metrics": dict(r.data.metrics or {}),
                    "tags": dict(r.data.tags or {}),
                }
                for r in sdk_runs
            ]
        if target_run_id and not any(r["run_id"] == target_run_id for r in all_runs):
            r_single = mlflow_client.get_run(str(target_run_id))
            all_runs.insert(
                0,
                {
                    "run_id": str(r_single.info.run_id),
                    "status": str(r_single.info.status),
                    "metrics": dict(r_single.data.metrics or {}),
                    "tags": dict(r_single.data.tags or {}),
                },
            )
    except Exception:
        all_runs = _search_runs_via_rest(
            mlflow_uri,
            str(exp_id) if exp_id else None,
            candidate_names,
            str(target_run_id) if target_run_id else None,
        )

    if not all_runs:
        return {"error": f"Study {study_id} not found in MLflow.", "mlflow_uri": mlflow_uri}

    tagged = [
        r for r in all_runs
        if study_id in (r["tags"].get("study_id"), r["tags"].get("wyolo.study_id"), r["tags"].get("mlflow.runName"))
    ]
    if tagged:
        scoped_runs = tagged
    elif target_run_id:
        scoped = [r for r in all_runs if r["run_id"] == str(target_run_id)]
        scoped_runs = scoped if scoped else all_runs
    else:
        scoped_runs = all_runs

    return {"mlflow_uri": mlflow_uri, "study_meta": study_meta, "runs": scoped_runs, "client": mlflow_client}
