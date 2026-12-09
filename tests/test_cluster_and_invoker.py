"""Unit tests for wredis invoker management, Celery 7-day timeout, dataset env safety, and cluster tools."""

import shlex
import subprocess as real_sp
import sys
import types
from typing import Any, Dict, List
import pytest

from wyolo_mcp.utils.celery_helper import CELERY_VISIBILITY_TIMEOUT, PUBLIC_GPU_QUEUES
from wyolo_mcp.utils.cluster_tools import get_cluster_status, preflight_check_node, recommend_training_node
from wyolo_mcp.utils.dataset_tools import check_dataset_path, validate_dataset_advanced
from wyolo_mcp.utils.invoker_tools import manage_invoker_queues, trigger_broadcast_docker_pull


@pytest.mark.asyncio
async def test_manage_invoker_queues_uses_wredis_k8s_node_and_strict_actions(monkeypatch) -> None:
    """Validates manage_invoker_queues uses wredis, resolves K8s celery_node_name, and rejects unknown actions."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    assert (await manage_invoker_queues("192.168.10.55", action="invalid_action"))["success"] is False

    redis_store: Dict[str, Any] = {"invoker:192.168.10.55:celery_node_name": "celery@k8s-gpu-invoker-01"}
    celery_calls: Dict[str, Any] = {"cancelled": []}

    class FakeKVManager:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def get(self, key: str) -> Any:
            return redis_store.get(key)

        def set(self, key: str, value: Any, ttl: Any = None) -> bool:
            redis_store[key] = value
            return True

        def delete(self, key: str) -> bool:
            redis_store.pop(key, None)
            return True

        def close(self) -> None:
            return None

    class FakeControl:
        def cancel_consumer(self, queue: str, destination: List[str], **kwargs: Any) -> List[Dict[str, str]]:
            celery_calls["cancelled"].append((queue, destination))
            return [{destination[0]: "ok"}]

        def add_consumer(self, queue: str, destination: List[str], **kwargs: Any) -> List[Dict[str, str]]:
            return [{destination[0]: "ok"}]

    class FakeCelery:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.conf = types.SimpleNamespace(broker_transport_options={})
            self.control = FakeControl()
            celery_calls["instance"] = self

    monkeypatch.setitem(sys.modules, "wredis", types.SimpleNamespace(RedisKeyValueManager=FakeKVManager))
    monkeypatch.setitem(sys.modules, "celery", types.SimpleNamespace(Celery=FakeCelery))

    res = await manage_invoker_queues("192.168.10.55", action="pause_perpetual")
    assert res["success"] is True
    assert redis_store["invoker:192.168.10.55:pause_state"] == "paused_perpetual"
    assert res["celery_signals"]["sent_to"] == "celery@k8s-gpu-invoker-01"
    assert "wyolo_gpu_queue" in PUBLIC_GPU_QUEUES
    assert len(celery_calls["cancelled"]) == 4
    assert celery_calls["instance"].conf.broker_transport_options == {"visibility_timeout": CELERY_VISIBILITY_TIMEOUT}


def test_broadcast_docker_pull_excludes_managers_and_nas(monkeypatch) -> None:
    """Validates trigger_broadcast_docker_pull excludes NAS_Train_service and neuralforge-manager nodes."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    broadcast_record: Dict[str, Any] = {}

    class FakeInspector:
        def active_queues(self) -> Dict[str, List[Dict[str, str]]]:
            return {
                "celery@NAS_Train_service": [{"name": "managers"}],
                "celery@neuralforge-manager-7f8d": [{"name": "managers"}],
                "celery@wyolo_invoker_192.168.10.60": [{"name": "gpus_high"}, {"name": "192.168.10.60"}],
            }

    class FakeControl:
        def inspect(self, timeout: float = 3.0) -> FakeInspector:
            return FakeInspector()

        def broadcast(self, command: str, arguments: Dict[str, Any], destination: List[str], **kwargs: Any) -> Any:
            broadcast_record["destination"] = destination
            return [{n: {"status": "success"}} for n in destination]

    class FakeCelery:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.conf = types.SimpleNamespace(broker_transport_options={})
            self.control = FakeControl()
            broadcast_record["app"] = self

    monkeypatch.setitem(sys.modules, "celery", types.SimpleNamespace(Celery=FakeCelery))
    res = trigger_broadcast_docker_pull("wisrovi/train_service:worker_executor_v1.0.0")
    assert res["success"] is True
    assert broadcast_record["destination"] == ["celery@wyolo_invoker_192.168.10.60"]
    assert broadcast_record["app"].conf.broker_transport_options["visibility_timeout"] == 604800


def test_dataset_tools_pass_paths_via_env_and_validate_path_and_val_split(tmp_path, monkeypatch) -> None:
    """Validates dataset_tools prevents shell injection via env vars and resolves YAML 'path' + 'val' splits."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    recorded_cmds: List[List[str]] = []

    ds_root = tmp_path / "robo_ds"
    (ds_root / "images" / "train").mkdir(parents=True)
    (ds_root / "images" / "val").mkdir(parents=True)
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(f"path: {ds_root}\ntrain: images/train\nval: images/val\nnames:\n  0: resistor\n", encoding="utf-8")

    orig_run = real_sp.run

    def fake_run(docker_cmd: List[str], **kwargs: Any) -> Any:
        recorded_cmds.append(docker_cmd)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
        for idx, token in enumerate(docker_cmd):
            if token == "-e" and idx + 1 < len(docker_cmd):
                k, v = docker_cmd[idx + 1].split("=", 1)
                env[k] = v
        script_body = shlex.split(docker_cmd[-1].split("python3 -c ", 1)[1])[0]
        proc = orig_run([sys.executable, "-c", script_body], env=env, capture_output=True, text=True, check=True)
        return types.SimpleNamespace(stdout=proc.stdout)

    monkeypatch.setattr("wyolo_mcp.utils.dataset_tools.subprocess.run", fake_run)

    unsafe_path = '/datasets/bad"; echo INJECTED; #'
    assert check_dataset_path(unsafe_path)["exists"] is False
    assert f"TARGET_DATASET_PATH={unsafe_path}" in recorded_cmds[0]
    assert unsafe_path not in recorded_cmds[0][-1]

    res_val = validate_dataset_advanced(str(yaml_path), task="detection")
    assert res_val["valid"] is True and res_val["classes"] == 1
    assert res_val["val_path"].endswith("images/val")


@pytest.mark.asyncio
async def test_cluster_tools_ipv4_regex_and_classification_preflight(monkeypatch) -> None:
    """Validates IPv4 regex extraction when queue[0] is not an IP and classification dir support in preflight."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")

    class FakeResp:
        def __init__(self, code: int, body: Any) -> None:
            self.status_code, self._body = code, body

        def json(self) -> Any:
            return self._body

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str, **kwargs: Any) -> FakeResp:
            if ":8001" in url or ":30001" in url:
                return FakeResp(401, {"detail": "Not authenticated"})
            if url.endswith("/health"):
                return FakeResp(200, {"status": "ok"})
            if url.endswith("/workers"):
                return FakeResp(200, {"workers": {"celery@NAS_Train_service": ["managers"], "celery@k8s-invoker-a": ["gpus_high", "wyolo_gpu_queue", "192.168.10.77"]}})
            if url.endswith("/tasks"):
                return FakeResp(200, {"running": [{"worker": "celery@k8s-invoker-a", "name": "worker_gpu.train_on_gpu"}]})
            return FakeResp(404, {})

    monkeypatch.setattr("wyolo_mcp.utils.cluster_tools.httpx.AsyncClient", FakeAsyncClient)

    status = await get_cluster_status()
    assert status["tasks"]["running"][0]["worker_ip"] == "192.168.10.77"
    assert "executor_wyolo_executor_192.168.10.77.log" in status["tasks"]["running"][0]["log_commands"]["tail_log_file"]
    rec_fallback = await recommend_training_node(min_vram_gb=12.0, batch_size=32, model="yolo11x.pt")
    assert rec_fallback["recommended_node"] == "192.168.10.77"
    assert rec_fallback["requested_constraints"]["model"] == "yolo11x.pt"
    assert (await preflight_check_node("192.168.10.77", "/datasets/medical/ages_classification"))["ready_to_launch"] is True


@pytest.mark.asyncio
async def test_recommend_training_node_forwards_model_param_to_cluster_admin(monkeypatch) -> None:
    """Validates recommend_training_node forwards model, min_vram_gb, and batch_size to /api/v1/cluster/recommend-node."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    captured_params: Dict[str, Any] = {}

    class FakeResp:
        def __init__(self, code: int, body: Any) -> None:
            self.status_code, self._body = code, body

        def json(self) -> Any:
            return self._body

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str, **kwargs: Any) -> FakeResp:
            if "recommend-node" in url:
                captured_params.update(kwargs.get("params", {}))
                return FakeResp(200, {"node": "192.168.10.68"})
            return FakeResp(404, {})

    monkeypatch.setattr("wyolo_mcp.utils.cluster_tools.httpx.AsyncClient", FakeAsyncClient)
    res = await recommend_training_node(min_vram_gb=16.0, batch_size=24, model="yolo11l-seg.pt")
    assert res["status"] == "success"
    assert captured_params == {"model": "yolo11l-seg.pt", "min_vram_gb": 16.0, "batch_size": 24}
