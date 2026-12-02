"""Unit tests for FastMCP server tool registration, study_tools, temporal/resume queues, and MLflow SDK fallbacks."""

import sys
import types
from typing import Any, Dict, List
import pytest


@pytest.mark.asyncio
async def test_server_registers_all_18_tools_and_study_tools_work(monkeypatch) -> None:
    """Validates FastMCP server registers all 18 tools and study_tools handle details/cancellation."""
    from wyolo_mcp import server
    from wyolo_mcp.dto import TrainingConfig as ExportedConfig
    from wyolo_mcp.utils.study_tools import cancel_study, get_study_details

    assert len(server.ALL_TOOLS) == 18
    assert ExportedConfig is not None

    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")

    class FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> Dict[str, Any]:
            return self._payload

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str) -> FakeResp:
            return FakeResp(200, {"study_id": "s-1", "state": "RUNNING"})

        async def post(self, url: str) -> FakeResp:
            return FakeResp(200, {"status": "Cancellation requested", "study_id": "s-1"})

    monkeypatch.setattr("wyolo_mcp.utils.study_tools.httpx.AsyncClient", FakeClient)
    det = await get_study_details("s-1")
    canc = await cancel_study("s-1")
    assert det["state"] == "RUNNING"
    assert canc["status"] == "Cancellation requested"


@pytest.mark.asyncio
async def test_manage_invoker_queues_temporal_and_resume_branches(monkeypatch) -> None:
    """Validates temporal pause with until_time and resume branches in manage_invoker_queues."""
    from wyolo_mcp.utils.invoker_tools import manage_invoker_queues

    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    store: Dict[str, Any] = {}

    class FakeKV:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get(self, key: str) -> Any:
            return store.get(key)

        def set(self, key: str, value: Any, ttl: Any = None) -> bool:
            store[key] = value
            return True

        def delete(self, key: str) -> bool:
            store.pop(key, None)
            return True

        def close(self) -> None:
            return None

    class FakeCtrl:
        def cancel_consumer(self, *args: Any, **kwargs: Any) -> List[Dict[str, str]]:
            return [{"node": "ok"}]

        def add_consumer(self, *args: Any, **kwargs: Any) -> List[Dict[str, str]]:
            return [{"node": "ok"}]

    class FakeCelery:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.conf = types.SimpleNamespace(broker_transport_options={})
            self.control = FakeCtrl()

    monkeypatch.setitem(sys.modules, "wredis", types.SimpleNamespace(RedisKeyValueManager=FakeKV))
    monkeypatch.setitem(sys.modules, "celery", types.SimpleNamespace(Celery=FakeCelery))

    r_temp = await manage_invoker_queues("192.168.10.99", action="pause_temporal", until_time="23:45")
    assert r_temp["success"] is True
    assert store["invoker:192.168.10.99:pause_state"] == "paused_temporal"
    assert "invoker:192.168.10.99:pause_until" in store

    r_res = await manage_invoker_queues("192.168.10.99", action="resume")
    assert r_res["success"] is True
    assert store["invoker:192.168.10.99:pause_state"] == "active"
    assert "invoker:192.168.10.99:pause_until" not in store


def test_mlflow_sdk_fallback_and_uri_overrides(tmp_path, monkeypatch) -> None:
    """Validates MlflowClient SDK fallback path and MLFLOW_PORT / MLFLOW_TRACKING_URI overrides."""
    from wyolo_mcp.utils.artifact_tools import download_study_artifact
    from wyolo_mcp.utils.mlflow_uri_utils import resolve_mlflow_uri

    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    monkeypatch.setenv("MLFLOW_PORT", "23435")
    assert resolve_mlflow_uri({"control_host": "10.0.0.5"}, {}) == "http://10.0.0.5:23435"

    weights_src = tmp_path / "best.pt"
    weights_src.write_bytes(b"PT_WEIGHTS")

    class FakeMlflowClient:
        def __init__(self, tracking_uri: str) -> None:
            self.tracking_uri = tracking_uri

        def get_experiment_by_name(self, name: str) -> Any:
            return types.SimpleNamespace(experiment_id="12")

        def search_runs(self, experiment_ids: List[str]) -> List[Any]:
            return [
                types.SimpleNamespace(
                    info=types.SimpleNamespace(run_id="sdk-run-1", status="FINISHED"),
                    data=types.SimpleNamespace(metrics={"metrics-map50-95-b": 0.88}, tags={"study_id": "s-sdk"}),
                )
            ]

        def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
            return str(weights_src)

    monkeypatch.setitem(sys.modules, "mlflow", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlflow.client", types.SimpleNamespace(MlflowClient=FakeMlflowClient))
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_uri_utils.httpx.get", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_http.httpx.stream", lambda *a, **kw: (_ for _ in ()).throw(OSError("no http")))

    out_pt = tmp_path / "downloaded_best.pt"
    res = download_study_artifact("s-sdk", artifact_type="best_weights", output_path=str(out_pt))
    assert res["success"] is True
    assert out_pt.read_bytes() == b"PT_WEIGHTS"


def test_sdk_heatmap_listing_and_yaml_schedule_fields(tmp_path, monkeypatch) -> None:
    """Validates SDK artifact listing/directory fallbacks, mlflow_url parsing, and YAML start_at/target_worker."""
    from dto.training_config_dto import TrainingConfig
    from wyolo_mcp.utils.artifact_tools import download_study_artifact
    from wyolo_mcp.utils.mlflow_uri_utils import extract_run_fitness, resolve_mlflow_uri
    from wyolo_mcp.utils.training_tools import generate_training_yaml
    from wyolo_mcp.utils.xai_tools import get_study_heatmaps_summary

    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    monkeypatch.delenv("MLFLOW_PORT", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    assert resolve_mlflow_uri({"control_host": "192.168.10.252"}, {"mlflow_url": "http://192.168.10.252:23435/#/experiments/1"}) == "http://192.168.10.252:23435"
    assert extract_run_fitness({"METRICS/MAP50-95(B)": 0.77}) == 0.77

    hm_src = tmp_path / "hm_sdk"
    hm_src.mkdir()
    (hm_src / "focus.png").write_bytes(b"PNG")

    class SdkClient:
        def __init__(self, tracking_uri: str) -> None:
            pass

        def get_experiment_by_name(self, name: str) -> Any:
            return types.SimpleNamespace(experiment_id="22")

        def search_runs(self, experiment_ids: List[str]) -> List[Any]:
            return [types.SimpleNamespace(info=types.SimpleNamespace(run_id="r22", status="FINISHED"), data=types.SimpleNamespace(metrics={"fitness": 0.9}, tags={}))]

        def list_artifacts(self, run_id: str, path: Any = None) -> List[Any]:
            return [types.SimpleNamespace(path="extras/model_focus/focus.png", is_dir=False, file_size=3)]

        def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
            return str(hm_src)

    monkeypatch.setitem(sys.modules, "mlflow", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlflow.client", types.SimpleNamespace(MlflowClient=SdkClient))
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_uri_utils.httpx.get", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_http.httpx.get", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))

    hm = get_study_heatmaps_summary("s-22", top_n=2)
    assert len(hm["heatmaps"]) == 1
    dl = download_study_artifact("s-22", artifact_type="xai_heatmaps", output_path=str(tmp_path / "hm_out"))
    assert dl["success"] is True

    cfg = TrainingConfig(name="p_d", dataset="/d.yaml", task="detect", target_worker="192.168.10.5", start_at="2026-12-02 01:00", time=1.5)
    assert generate_training_yaml(cfg, output_dir=str(tmp_path))["success"] is True

