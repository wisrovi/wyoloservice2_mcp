"""Cluster telemetry, node inspection, and recommendation tools."""

import asyncio
from typing import Any, Dict, List, Optional
import httpx

from wyolo_mcp.utils.cluster_ip_utils import (
    cluster_admin_base_urls,
    cluster_admin_headers,
    extract_worker_ip,
    is_manager_entry,
    is_valid_dataset_spec,
)
from wyolo_mcp.utils.credentials import get_credentials


async def get_cluster_status() -> Dict[str, Any]:
    """Get consolidated health, worker, and active GPU task telemetry of the cluster.

    Returns:
        Dict[str, Any]: Consolidated health, worker, and task telemetry with resolved worker IPs.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            health_res, workers_res, tasks_res = await asyncio.gather(
                client.get(f"{creds['api_url']}/health"),
                client.get(f"{creds['api_url']}/workers"),
                client.get(f"{creds['api_url']}/tasks"),
                return_exceptions=True,
            )

            status_data: Dict[str, Any] = {"status": "online"}
            status_data["health"] = (
                health_res.json()
                if not isinstance(health_res, Exception) and health_res.status_code == 200
                else {"error": "Failed to fetch health"}
            )
            status_data["workers"] = (
                workers_res.json()
                if not isinstance(workers_res, Exception) and workers_res.status_code == 200
                else {"error": "Failed to fetch workers"}
            )

            if not isinstance(tasks_res, Exception) and tasks_res.status_code == 200:
                tasks_data = tasks_res.json()
                workers_dict = status_data["workers"].get("workers", {}) if isinstance(status_data["workers"], dict) else {}
                for task in tasks_data.get("running", []):
                    wname = task.get("worker", "")
                    tname = task.get("name", "")
                    invoker_ip = extract_worker_ip(wname, workers_dict.get(wname, []))
                    task["worker_ip"] = invoker_ip
                    if "train_on_gpu" in tname and invoker_ip != "Unknown":
                        ename = f"wyolo_executor_{invoker_ip}"
                        task["log_commands"] = {
                            "docker_logs": f'ssh -t wyolo@{invoker_ip} "docker logs -f {ename}"',
                            "tail_log_file": f'ssh -t wyolo@{invoker_ip} "tail -f /home/wyolo/train_service_results/executor_{ename}.log"',
                        }
                    else:
                        task["log_commands"] = None
                status_data["tasks"] = tasks_data
            else:
                status_data["tasks"] = {"error": "Failed to fetch tasks queue"}

            return status_data
        except Exception as exc:
            return {"status": "offline", "error": str(exc)}


async def recommend_training_node(
    min_vram_gb: float = 8.0,
    batch_size: int = 16,
    model: str = "yolo11m.pt",
) -> Dict[str, Any]:
    """Recommend optimal compute node using Cluster Control API (:8001/:30001) or local load fallback.

    Args:
        min_vram_gb: Minimum required GPU VRAM in gigabytes.
        batch_size: Target training batch size.
        model: Target YOLO model weights identifier for VRAM profiling.

    Returns:
        Dict[str, Any]: Recommended node details and telemetry source metadata.
    """
    try:
        creds = get_credentials()
        host = creds.get("control_host", "localhost")
    except Exception as exc:
        return {"status": "error", "message": f"Cluster credentials error: {exc}"}

    headers = cluster_admin_headers()
    async with httpx.AsyncClient(timeout=8.0) as client:
        for base_url in cluster_admin_base_urls(host):
            try:
                res = await client.get(
                    f"{base_url}/api/v1/cluster/recommend-node",
                    params={"model": model, "min_vram_gb": min_vram_gb, "batch_size": batch_size},
                    headers=headers,
                )
                if res.status_code == 200:
                    return {"status": "success", "source": "cluster_admin_api", "recommendation": res.json()}
            except Exception:
                continue

        try:
            workers_res, tasks_res = await asyncio.gather(
                client.get(f"{creds['api_url']}/workers"),
                client.get(f"{creds['api_url']}/tasks"),
                return_exceptions=True,
            )
            if not isinstance(workers_res, Exception) and workers_res.status_code == 200:
                workers_data = workers_res.json().get("workers", {})
                running = (
                    tasks_res.json().get("running", [])
                    if not isinstance(tasks_res, Exception) and tasks_res.status_code == 200
                    else []
                )
                busy: Dict[str, int] = {}
                for item in running:
                    w_key = item.get("worker", "")
                    w_ip = extract_worker_ip(w_key, workers_data.get(w_key, []))
                    resolved_key = w_ip if w_ip != "Unknown" else w_key
                    busy[resolved_key] = busy.get(resolved_key, 0) + 1

                available: List[str] = []
                for name, info in workers_data.items():
                    if is_manager_entry(name, info):
                        continue
                    ip_val = extract_worker_ip(name, info)
                    candidate = ip_val if ip_val != "Unknown" else name
                    if candidate not in available:
                        available.append(candidate)

                if available:
                    available.sort(key=lambda node: busy.get(node, 0))
                    best = available[0]
                    return {
                        "status": "success",
                        "source": "control_server_fallback",
                        "recommended_node": best,
                        "active_jobs_on_node": busy.get(best, 0),
                        "available_invokers": available,
                        "requested_constraints": {"model": model, "min_vram_gb": min_vram_gb, "batch_size": batch_size},
                    }
            return {"status": "warning", "message": "No active invoker nodes available in cluster."}
        except Exception as exc:
            return {"status": "error", "message": f"Failed to retrieve node recommendation: {exc}"}


async def preflight_check_node(
    worker_ip: str,
    dataset_yaml: str,
    task: Optional[str] = None,
) -> Dict[str, Any]:
    """Run pre-flight registration and dataset path checks for a target invoker node.

    Accepts both ``.yaml``/``.yml`` descriptors and classification directory paths.

    Args:
        worker_ip: IPv4 address or node name of the target worker.
        dataset_yaml: Dataset YAML file path or classification directory path.
        task: Optional task type (``'detect'``, ``'segment'``, ``'classify'``, etc.).

    Returns:
        Dict[str, Any]: Node registration status and dataset format check results.
    """
    try:
        creds = get_credentials()
    except Exception as exc:
        return {"status": "error", "message": f"Cluster credentials error: {exc}"}

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            workers_res = await client.get(f"{creds['api_url']}/workers")
            workers_dict = workers_res.json().get("workers", {}) if workers_res.status_code == 200 else {}
            node_registered = any(
                worker_ip == extract_worker_ip(wname, info)
                or worker_ip == wname
                or (isinstance(info, list) and worker_ip in info)
                for wname, info in workers_dict.items()
                if not is_manager_entry(wname, info)
            )
            dataset_valid = is_valid_dataset_spec(dataset_yaml, task=task)

            return {
                "status": "success",
                "worker_ip": worker_ip,
                "node_registered_in_cluster": node_registered,
                "dataset_yaml_valid_format": dataset_valid,
                "dataset_yaml_path": dataset_yaml,
                "ready_to_launch": node_registered and dataset_valid,
                "recommendation": (
                    "Ready to launch" if (node_registered and dataset_valid) else "Check worker connectivity or dataset path."
                ),
            }
        except Exception as exc:
            return {"status": "error", "message": f"Preflight check failed: {exc}"}
