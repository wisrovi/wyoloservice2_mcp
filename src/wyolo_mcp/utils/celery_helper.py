"""Shared Celery broker client, worker classification, and pause helpers."""

import time
from datetime import datetime as dt_pause, timedelta as td_pause
from typing import Any, List, Optional

CELERY_VISIBILITY_TIMEOUT: int = 604800
PUBLIC_GPU_QUEUES: List[str] = ["gpus_high", "gpus_medium", "gpus_low", "wyolo_gpu_queue"]


def build_celery_app(app_name: str, redis_url: str, with_backend: bool = False) -> Any:
    """Create a Celery client configured with 7-day Redis visibility timeout.

    Args:
        app_name: Logical Celery application name.
        redis_url: Redis broker connection URL.
        with_backend: Whether to configure ``backend=redis_url``.

    Returns:
        Any: Configured ``Celery`` application instance.
    """
    from celery import Celery

    app = Celery(app_name, broker=redis_url, backend=redis_url if with_backend else None)
    app.conf.broker_transport_options = {"visibility_timeout": CELERY_VISIBILITY_TIMEOUT}
    return app


def is_manager_node(node_name: str, queues: List[Any]) -> bool:
    """Return True if a Celery worker node is a manager orchestrator rather than an invoker.

    Args:
        node_name: Full Celery worker identifier (e.g. ``celery@NAS_Train_service``).
        queues: Queue descriptors reported by ``inspect().active_queues()``.

    Returns:
        bool: ``True`` when the worker is a manager node that must be excluded.
    """
    lowered = str(node_name or "").lower()
    if "nas_train_service" in lowered or "neuralforge-manager" in lowered or "manager" in lowered:
        return True
    q_names = {str(q.get("name", q)) if isinstance(q, dict) else str(q) for q in (queues or [])}
    return bool(q_names) and q_names == {"managers"}


def resolve_pause_intent(action: str, mode: str) -> Optional[str]:
    """Validate and resolve queue management action into canonical target state.

    Args:
        action: Requested action (``'pause_temporal'``, ``'pause_perpetual'``, ``'pause'``, ``'resume'``).
        mode: Optional pause mode (``'temporal'`` or ``'perpetual'``) when ``action == 'pause'``.

    Returns:
        Optional[str]: Canonical state (``'paused_temporal'``, ``'paused_perpetual'``, ``'active'``), or ``None``.
    """
    act = (action or "").strip().lower()
    mod = (mode or "").strip().lower()
    if act == "pause_temporal":
        return "paused_temporal"
    if act == "pause_perpetual":
        return "paused_perpetual"
    if act == "resume":
        return "active"
    if act == "pause" and mod in ("temporal", "perpetual"):
        return f"paused_{mod}"
    return None


def compute_temporal_expiry(hours: float, until_time: Optional[str]) -> tuple[float, float]:
    """Compute epoch expiration timestamp and effective hours for temporal pause.

    Args:
        hours: Fallback duration in hours.
        until_time: Optional ``'HH:MM'`` 24h target time string.

    Returns:
        tuple[float, float]: ``(pause_until_timestamp, effective_hours)``.
    """
    if until_time:
        try:
            parts = until_time.strip().split(":")
            th, tm = int(parts[0]), int(parts[1])
            now_dt = dt_pause.now()
            target_dt = now_dt.replace(hour=th, minute=tm, second=0, microsecond=0)
            if target_dt <= now_dt:
                target_dt += td_pause(days=1)
            pause_until = target_dt.timestamp()
            return pause_until, round((pause_until - time.time()) / 3600, 2)
        except Exception:
            pass
    return time.time() + (hours * 3600), hours
