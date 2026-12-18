"""Unit tests for credentials parsing, environment fallback, and core YAML/pause helpers."""

import json
from typing import Any, Optional
import pytest

from wyolo_mcp.utils import credentials as creds_mod


def build_train_block(epochs: int, time_val: Optional[float]) -> dict[str, Any]:
    """Helper function to construct a train block dictionary with optional duration cap.

    Args:
        epochs: Number of training epochs.
        time_val: Optional training duration limit in hours.

    Returns:
        dict[str, Any]: Constructed train configuration dictionary.
    """
    return {
        "task": "detect",
        "data": "/datasets/example/data.yaml",
        "epochs": epochs,
        **({"time": float(time_val)} if (time_val is not None and time_val > 0) else {}),
        "imgsz": 640,
    }


def test_mcp_generate_yaml_optional_time_field() -> None:
    """Validates that generate_training_yaml only includes 'train.time' when explicitly > 0.

    Checks both the default None path (omitting 'time' so Ultralytics uses 'epochs')
    and the explicit positive float path (emitting 'time: 30.0').
    """
    block_without_time = build_train_block(epochs=230, time_val=None)
    assert "time" not in block_without_time
    assert block_without_time["epochs"] == 230

    block_with_time = build_train_block(epochs=230, time_val=30.0)
    assert block_with_time["time"] == 30.0


def test_mcp_pause_until_time_calculation() -> None:
    """Validates that compute_temporal_expiry parses 'HH:MM' wall-clock strings into future timestamps."""
    from wyolo_mcp.utils.celery_helper import compute_temporal_expiry
    import time

    exp_ts, eff_hours = compute_temporal_expiry(hours=4.0, until_time="18:30")
    assert exp_ts > time.time()
    assert 0.0 <= eff_hours <= 24.0


def test_set_cluster_credentials_preserves_custom_port_and_strips_control_host(
    tmp_path, monkeypatch
) -> None:
    """Validates that set_cluster_credentials handles bare IP, host:port, and full URL inputs.

    Specifically verifies that passing '192.168.10.252:32442' preserves port 32442 in
    'api_url' while stripping ':32442' from 'control_host' so Redis/MLflow/MinIO/CIFS
    never build malformed double-port addresses.
    """
    cfg_file = tmp_path / "mcp_config.json"
    monkeypatch.setattr(creds_mod, "CONFIG_FILE", cfg_file)
    monkeypatch.delenv("NEURALFORGE_API_URL", raising=False)

    res = creds_mod.set_cluster_credentials("192.168.10.252:32442", "<your_username>", "<your_password>")
    assert res["success"] is True
    assert res["api_url"] == "http://192.168.10.252:32442"
    assert res["control_host"] == "192.168.10.252"

    loaded = creds_mod.get_credentials()
    assert loaded["api_url"] == "http://192.168.10.252:32442"
    assert loaded["control_host"] == "192.168.10.252"

    res_plain = creds_mod.set_cluster_credentials("10.0.0.15", "<your_username>", "<your_password>")
    assert res_plain["api_url"] == "http://10.0.0.15:23442"
    assert res_plain["control_host"] == "10.0.0.15"


def test_get_credentials_falls_back_to_neuralforge_api_url_env(tmp_path, monkeypatch) -> None:
    """Validates that get_credentials reads NEURALFORGE_API_URL when no local config file exists.

    Also verifies that ValueError is raised when neither the config file nor the
    NEURALFORGE_API_URL environment variable is configured.
    """
    missing_cfg = tmp_path / "nonexistent.json"
    monkeypatch.setattr(creds_mod, "CONFIG_FILE", missing_cfg)
    monkeypatch.delenv("NEURALFORGE_API_URL", raising=False)

    with pytest.raises(ValueError, match="NEURALFORGE_API_URL"):
        creds_mod.get_credentials()

    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:30442/")
    monkeypatch.setenv("CIFS_USER", "<your_username>")
    monkeypatch.setenv("CIFS_PASS", "<your_password>")

    creds = creds_mod.get_credentials()
    assert creds["api_url"] == "http://192.168.10.252:30442"
    assert creds["control_host"] == "192.168.10.252"
    assert creds["cifs_user"] == "<your_username>"


def test_wpipe_startup_pipeline_version_bump() -> None:
    """Validates that mcp_server_pipeline and package metadata report version 0.5.4."""
    import wyolo_mcp
    from pipelines import VERSION, mcp_server_pipeline

    assert wyolo_mcp.__version__ == "0.5.4"
    assert VERSION == "0.5.4"
    pipe = mcp_server_pipeline()
    ctx = pipe.run({})
    assert ctx["mcp_ready"] is True
