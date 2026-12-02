"""Cluster credentials storage and retrieval utilities."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

CONFIG_FILE: Path = Path.home() / ".wyolo_mcp_config.json"
DEFAULT_API_PORT: int = 23442


def parse_cluster_endpoint(endpoint: str) -> Tuple[str, str]:
    """Parse a raw IP, host:port, or URL string into (api_url, control_host).

    Preserves custom ports in ``api_url`` while stripping ``:port`` and scheme
    from ``control_host`` so downstream services (Redis, MLflow, MinIO, CIFS)
    always receive a clean hostname or IPv4 address.

    Args:
        endpoint: Raw IP address, ``host:port``, or full HTTP(S) URL.

    Returns:
        Tuple[str, str]: Normalized ``(api_url, control_host)`` pair.

    Raises:
        ValueError: If ``endpoint`` is empty or cannot be parsed into a host.
    """
    raw = endpoint.strip().rstrip("/")
    if not raw:
        raise ValueError("Cluster endpoint or IP address cannot be empty.")

    if "://" in raw:
        parsed = urlparse(raw)
        host = parsed.hostname or ""
        if not host:
            raise ValueError(f"Invalid cluster endpoint URL: {endpoint}")
        scheme = parsed.scheme or "http"
        port = parsed.port or DEFAULT_API_PORT
        base_path = parsed.path.rstrip("/")
        return f"{scheme}://{host}:{port}{base_path}", host

    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        host = host_part.strip()
        port_str = port_part.strip()
        if not host or not port_str.isdigit():
            raise ValueError(f"Invalid host:port specification: {endpoint}")
        return f"http://{host}:{port_str}", host

    return f"http://{raw}:{DEFAULT_API_PORT}", raw


def get_credentials() -> Dict[str, str]:
    """Retrieve cluster credentials from config file or environment variables.

    Checks ``CONFIG_FILE`` first when present (normalizing legacy ``control_host``
    entries containing ``:port``), and falls back to ``NEURALFORGE_API_URL``
    (plus optional ``CIFS_USER`` / ``CIFS_PASS``) environment variables by default.

    Returns:
        Dict[str, str]: Dictionary containing ``api_url``, ``control_host``,
            ``cifs_user``, and ``cifs_pass``.

    Raises:
        ValueError: If neither configuration file nor ``NEURALFORGE_API_URL`` is set.
    """
    env_url = os.getenv("NEURALFORGE_API_URL", "").strip()

    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as file_obj:
            stored: Dict[str, str] = json.load(file_obj)

        raw_api = stored.get("api_url") or env_url
        raw_host = stored.get("control_host", "")
        if raw_api:
            api_url, parsed_host = parse_cluster_endpoint(raw_api)
            stored["api_url"] = api_url
            if not raw_host or ":" in raw_host or "://" in raw_host:
                stored["control_host"] = parsed_host
        elif raw_host:
            api_url, parsed_host = parse_cluster_endpoint(raw_host)
            stored["api_url"] = api_url
            stored["control_host"] = parsed_host

        stored.setdefault("cifs_user", os.getenv("CIFS_USER", ""))
        stored.setdefault("cifs_pass", os.getenv("CIFS_PASS", ""))
        return stored

    if env_url:
        api_url, control_host = parse_cluster_endpoint(env_url)
        return {
            "api_url": api_url,
            "control_host": control_host,
            "cifs_user": os.getenv("CIFS_USER", ""),
            "cifs_pass": os.getenv("CIFS_PASS", ""),
        }

    raise ValueError(
        "Cluster credentials not configured. Set NEURALFORGE_API_URL or use the 'set_cluster_credentials' tool first."
    )


def set_cluster_credentials(ip: str, cifs_user: str, cifs_pass: str) -> Dict[str, Any]:
    """Save the cluster endpoint/IP and Samba CIFS credentials to local config.

    Args:
        ip: Physical IP, ``host:port``, or HTTP URL of the control host.
        cifs_user: CIFS Samba username.
        cifs_pass: CIFS Samba password.

    Returns:
        Dict[str, Any]: Success status, resolved endpoints, or error message.
    """
    try:
        api_url, control_host = parse_cluster_endpoint(ip)
        config_data = {
            "api_url": api_url,
            "control_host": control_host,
            "cifs_user": cifs_user,
            "cifs_pass": cifs_pass,
        }
        with open(CONFIG_FILE, "w", encoding="utf-8") as file_obj:
            json.dump(config_data, file_obj, indent=4)
        return {
            "success": True,
            "api_url": api_url,
            "control_host": control_host,
            "message": f"Credentials saved successfully to {CONFIG_FILE}",
        }
    except Exception as exc:
        return {"error": f"Failed to save credentials: {exc}"}
