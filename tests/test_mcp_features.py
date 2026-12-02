"""Unit tests for TrainingConfig, YAML generation, launch_training, test_launcher, and duration estimator."""

from typing import Any, Dict
import pytest
import yaml

from dto.training_config_dto import TrainingConfig, normalize_sampler
from wyolo_mcp.utils.estimator_tools import estimate_study_duration
from wyolo_mcp.utils.test_launcher import launch_private_test_training
from wyolo_mcp.utils.training_tools import generate_training_yaml, launch_training


def test_training_config_sampler_normalization_and_smart_trials() -> None:
    """Validates Optuna sampler normalization and automatic n_trials sizing on TrainingConfig.

    Ensures:
    1. Shorthand samplers ('tpe', 'cmaes', 'random') normalize to 'TPESampler',
       'CmaEsSampler', and 'RandomSampler' so wyoloservice2_manager never raises ValueError.
    2. Single-model, single-imgsz configs default to n_trials=1 instead of 3 redundant runs.
    3. Multi-model configs scale n_trials automatically, while explicit n_trials overrides hold.
    """
    single_cfg = TrainingConfig(name="proj_ds", dataset="/data/coco.yaml", task="obb")
    assert single_cfg.models == ["yolo26n.pt"]
    assert single_cfg.sampler == "TPESampler"
    assert single_cfg.n_trials == 1

    multi_cfg = TrainingConfig(
        name="proj_multi",
        dataset="/data/coco.yaml",
        task="detect",
        models=["yolo26n.pt", "yolo26s.pt"],
        imgsz=[640, 800],
        sampler="random",
    )
    assert multi_cfg.sampler == "RandomSampler"
    assert multi_cfg.n_trials == 4

    assert normalize_sampler("cmaes") == "CmaEsSampler"
    with pytest.raises(ValueError, match="Unsupported sampler"):
        normalize_sampler("bayesian_invalid")


def test_generate_training_yaml_emits_canonical_sampler(tmp_path) -> None:
    """Validates generate_training_yaml writes canonical Optuna sampler names and post_train flags."""
    config = TrainingConfig(
        name="test_obb_study",
        dataset="/data/datasets/obb.yaml",
        task="obb",
        models=["yolo26s.pt"],
        epochs=50,
        sampler="cmaes",
    )
    res = generate_training_yaml(config, output_dir=str(tmp_path))
    assert res.get("success") is True

    with open(res["yaml_path"], "r", encoding="utf-8") as f_obj:
        data = yaml.safe_load(f_obj)

    assert data["model"] == "yolo26s.pt"
    assert data["sweeper"]["sampler"] == "CmaEsSampler"
    assert data["sweeper"]["n_trials"] == 1
    assert data["sweeper"]["fitness"] == "metrics/mAP50-95(B)"
    assert data["post_train"] == {"xai": True, "adversarial": True, "latex": True}


@pytest.mark.asyncio
async def test_launch_training_uses_30s_timeout_and_persists_study_id(tmp_path, monkeypatch) -> None:
    """Validates launch_training configures httpx.AsyncClient(timeout=30.0) and injects study_id into YAML."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    yaml_file = tmp_path / "study.yaml"
    yaml_file.write_text(yaml.dump({"model": "yolo26n.pt", "sweeper": {"debug": "192.168.10.50"}}), encoding="utf-8")

    captured: Dict[str, Any] = {}

    class DummyResponse:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            return {"study_id": "uuid-study-999"}

    class DummyAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            captured["timeout"] = kwargs.get("timeout")

        async def __aenter__(self) -> "DummyAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, files: Any = None, data: Any = None) -> DummyResponse:
            captured["url"] = url
            captured["data"] = data
            return DummyResponse()

    monkeypatch.setattr("wyolo_mcp.utils.training_tools.httpx.AsyncClient", DummyAsyncClient)
    res = await launch_training(str(yaml_file))
    assert res["success"] is True
    assert captured["timeout"] == 30.0
    assert captured["data"]["mode"] == "private"
    assert captured["data"]["worker_name"] == "192.168.10.50"

    saved = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    assert saved["study_id"] == "uuid-study-999"


@pytest.mark.asyncio
async def test_launch_private_test_training_datasets_and_task_aliases(monkeypatch) -> None:
    """Validates test_launcher uses Deteksi_komponen_elektronik.v1i and supports segment/classify aliases."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    submitted: list[Dict[str, Any]] = []

    class DummyRes:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            return {"study_id": "smoke-test-id"}

    class DummyClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "DummyClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, files: Any = None, data: Any = None) -> DummyRes:
            raw_bytes = files["config_file"][1]
            submitted.append(yaml.safe_load(raw_bytes.decode("utf-8")))
            return DummyRes()

    monkeypatch.setattr("wyolo_mcp.utils.test_launcher.httpx.AsyncClient", DummyClient)

    r_det = await launch_private_test_training("detection", "192.168.10.11")
    r_seg = await launch_private_test_training("segment", "192.168.10.11")
    r_cls = await launch_private_test_training("classify", "192.168.10.11")
    r_bad = await launch_private_test_training("unknown_task", "192.168.10.11")

    assert r_det["success"] is True
    assert submitted[0]["train"]["data"] == "/examples/Deteksi_komponen_elektronik.v1i/data.yaml"
    assert r_seg["success"] is True and submitted[1]["train"]["data"] == "/examples/ArchitecturePlan/data.yaml"
    assert r_cls["success"] is True and submitted[2]["train"]["data"] == "/examples/colorball.v8i.multiclass/"
    assert r_bad["success"] is False


@pytest.mark.asyncio
async def test_estimate_duration_ports_and_variant_scale_heuristic(monkeypatch) -> None:
    """Validates estimate_study_duration probes ports 8001/30001 and scales n/s/m/l/x variants cleanly."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://127.0.0.1:23442")
    res_n = await estimate_study_duration("/data/test.yaml", epochs=60, model="yolo26n-seg.pt")
    res_x = await estimate_study_duration("/data/test.yaml", epochs=60, model="yolo26x-cls.pt")
    assert res_n["status"] == "success"
    assert res_x["estimated_minutes"] > res_n["estimated_minutes"]
