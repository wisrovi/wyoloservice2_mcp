"""Invoker queue management and broadcast Docker pull tools."""

from typing import Any, Dict, Optional

from wyolo_mcp.utils.celery_helper import (
    PUBLIC_GPU_QUEUES,
    build_celery_app,
    compute_temporal_expiry,
    is_manager_node,
    resolve_pause_intent,
)
from wyolo_mcp.utils.credentials import get_credentials


async def manage_invoker_queues(
    worker_ip: str,
    action: str,
    mode: str = "temporal",
    hours: float = 4.0,
    until_time: Optional[str] = None,
) -> Dict[str, Any]:
    """Control public queue consumption of a specific invoker node via wredis and Celery.

    Args:
        worker_ip: IPv4 address of the target invoker worker.
        action: Action to execute (``'pause_temporal'``, ``'pause_perpetual'``, ``'pause'``, or ``'resume'``).
        mode: Pause sub-mode when ``action='pause'`` (``'temporal'`` or ``'perpetual'``).
        hours: Duration in hours for temporal pause when ``until_time`` is omitted.
        until_time: Optional wake-up wall-clock time in ``'HH:MM'`` 24h format.

    Returns:
        Dict[str, Any]: Result of Redis state persistence and Celery consumer signaling.
    """
    target_state = resolve_pause_intent(action, mode)
    if target_state is None:
        return {
            "success": False,
            "error": (
                f"Invalid action='{action}' / mode='{mode}'. Allowed actions: "
                "'pause_temporal', 'pause_perpetual', 'resume' (or action='pause' with mode='temporal'|'perpetual')."
            ),
        }

    try:
        creds = get_credentials()
    except Exception as exc:
        return {"error": f"Failed to retrieve cluster credentials: {exc}"}

    redis_host = str(creds.get("control_host", "localhost"))
    redis_port, redis_db = 23437, 0
    state_key = f"invoker:{worker_ip}:pause_state"
    until_key = f"invoker:{worker_ip}:pause_until"
    node_key = f"invoker:{worker_ip}:celery_node_name"
    node_name = f"celery@wyolo_invoker_{worker_ip}"

    try:
        from wredis import RedisKeyValueManager

        kv = RedisKeyValueManager(host=redis_host, port=redis_port, db=redis_db, verbose=False)
        try:
            stored_node = kv.get(node_key)
            if isinstance(stored_node, bytes):
                stored_node = stored_node.decode("utf-8", errors="ignore")
            if isinstance(stored_node, str) and stored_node.strip():
                node_name = stored_node.strip()

            if target_state == "paused_temporal":
                pause_until, eff_hours = compute_temporal_expiry(hours, until_time)
                if not kv.set(state_key, "paused_temporal") or not kv.set(until_key, str(pause_until)):
                    return {"error": "Failed to persist temporal pause state in Redis."}
                redis_msg = f"Set state to 'paused_temporal' until {until_time or ''} ({eff_hours} hours)"
            elif target_state == "paused_perpetual":
                if not kv.set(state_key, "paused_perpetual"):
                    return {"error": "Failed to persist perpetual pause state in Redis."}
                kv.delete(until_key)
                redis_msg = "Set state to 'paused_perpetual'"
            else:
                if not kv.set(state_key, "active"):
                    return {"error": "Failed to persist active state in Redis."}
                kv.delete(until_key)
                redis_msg = "Set state to 'active' (resumed)"
        finally:
            kv.close()
    except ImportError:
        return {"error": "Required corporate library 'wredis' is not installed in the MCP environment."}
    except Exception as exc:
        return {"error": f"Failed to update state in Redis: {exc}"}

    is_pause = target_state != "active"
    try:
        redis_url = f"redis://{redis_host}:{redis_port}/{redis_db}"
        app = build_celery_app("ml_cluster", redis_url, with_backend=True)
        results = [
            (
                q,
                app.control.cancel_consumer(q, destination=[node_name], reply=True, timeout=2.0)
                if is_pause
                else app.control.add_consumer(q, destination=[node_name], reply=True, timeout=2.0),
            )
            for q in PUBLIC_GPU_QUEUES
        ]
        success = any(bool(r) for _, r in results)
        return {
            "success": True,
            "redis_update": redis_msg,
            "celery_signals": {
                "sent_to": node_name,
                "queues": PUBLIC_GPU_QUEUES,
                "status": "responsive" if success else "offline",
            },
        }
    except Exception as exc:
        return {"success": True, "redis_update": redis_msg, "celery_signals": {"sent_to": node_name, "warning": str(exc)}}


def trigger_broadcast_docker_pull(image_name: str) -> Dict[str, Any]:
    """Broadcast ``force_docker_pull`` to active GPU invoker nodes, excluding managers.

    Args:
        image_name: Docker image name with tag to pull on invoker hosts.

    Returns:
        Dict[str, Any]: Broadcast responses keyed by worker node name.
    """
    try:
        creds = get_credentials()
        redis_url = f"redis://{creds.get('control_host')}:23437/0"
    except Exception as exc:
        return {"success": False, "error": f"Failed to retrieve cluster credentials: {exc}"}

    try:
        app = build_celery_app("tasks", redis_url, with_backend=False)
        inspector = app.control.inspect(timeout=3.0)
        active_queues = inspector.active_queues() or {}
        if active_queues:
            target_nodes = [n for n, q_list in active_queues.items() if not is_manager_node(n, q_list)]
        else:
            ping_nodes = inspector.ping() or {}
            target_nodes = [n for n in ping_nodes.keys() if not is_manager_node(n, [])]

        if not target_nodes:
            return {"success": False, "message": "No active invoker workers responded (managers excluded)."}

        responses = app.control.broadcast(
            "force_docker_pull",
            arguments={"image_name": image_name},
            destination=target_nodes,
            reply=True,
            timeout=15.0,
        )
        if not responses:
            return {"success": False, "message": "No active workers responded to docker pull broadcast."}

        formatted = {node: details for resp in responses for node, details in resp.items()}
        return {"success": True, "image": image_name, "targeted_nodes": target_nodes, "responses": formatted}
    except ImportError:
        return {"success": False, "error": "Required library 'celery' is not installed."}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
