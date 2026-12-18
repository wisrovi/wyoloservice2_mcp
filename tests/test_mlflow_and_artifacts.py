"""Unit tests for MLflow port 23435 resolution, study run scoping, XAI metrics, and HTTP artifact downloads."""

import json
import os
from typing import Any, Dict
import pytest

from wyolo_mcp.utils.artifact_tools import download_mlflow_study_artifacts, download_study_artifact
from wyolo_mcp.utils.xai_tools import get_study_heatmaps_summary, get_study_xai_metrics


class FakeHTTPResponse:
    """Minimal synchronous HTTPX response stub for MLflow & Control Server REST endpoints."""

    def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self) -> Any:
        return self._payload

    def iter_bytes(self):
        yield self.content

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _install_fake_mlflow_cluster(monkeypatch, study_uuid: str = "study-uuid-1") -> list[str]:
    """Configure fake Control Server /study/{id} and MLflow :23435 REST endpoints for tests."""
    monkeypatch.setenv("NEURALFORGE_API_URL", "http://192.168.10.252:23442")
    monkeypatch.delenv("MLFLOW_PORT", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    called_urls: list[str] = []

    runs_payload = {
        "runs": [
            {
                "info": {"run_id": "run-target-01", "status": "FINISHED"},
                "data": {
                    "metrics": [{"key": "metrics/accuracy_top1", "value": 0.945}],
                    "tags": [],
                },
            },
            {
                "info": {"run_id": "run-unrelated-99", "status": "FINISHED"},
                "data": {
                    "metrics": [{"key": "metrics/accuracy_top1", "value": 0.999}],
                    "tags": [],
                },
            },
        ]
    }

    def fake_get(url: str, params: Dict[str, Any] | None = None, **kwargs: Any) -> FakeHTTPResponse:
        called_urls.append(url)
        if url.endswith(f"/study/{study_uuid}"):
            return FakeHTTPResponse(
                200,
                {
                    "study_id": study_uuid,
                    "mlflow_experiment_id": "7",
                    "mlflow_run_id": "run-target-01",
                    "config": {"sweeper": {"study_name": "shared_experiment"}},
                },
            )
        if "/api/2.0/mlflow/artifacts/list" in url:
            folder = (params or {}).get("path", "")
            if folder == "extras/model_focus":
                return FakeHTTPResponse(200, {"files": [{"path": "extras/model_focus/cam_01.jpg", "is_dir": False}]})
            if folder == "evaluation_metrics":
                return FakeHTTPResponse(200, {"files": [{"path": "evaluation_metrics/confusion_matrix.png", "is_dir": False}]})
            if folder == "":
                return FakeHTTPResponse(200, {"files": [{"path": "evaluation_metrics/results.csv", "is_dir": False}]})
            return FakeHTTPResponse(200, {"files": []})
        if url.endswith("/get-artifact"):
            art_path = (params or {}).get("path", "")
            if art_path == "extras/quantitative_xai/xai_validation_results.json":
                return FakeHTTPResponse(200, content=json.dumps({"mean_deletion_auc": 0.312}).encode("utf-8"))
            if art_path == "extras/adversarial/adversarial_results.json":
                return FakeHTTPResponse(200, content=json.dumps({"fgsm_drop": 0.08}).encode("utf-8"))
            if art_path in (
                "model_weights/best.pt",
                "extras/llm/LLM_Report.docx",
                "extras/paper_table_results/comparative_metrics.tex",
                "evaluation_metrics/confusion_matrix.png",
                "evaluation_metrics/results.csv",
                "extras/model_focus/cam_01.jpg",
            ):
                return FakeHTTPResponse(200, content=f"BYTES:{art_path}".encode("utf-8"))
            return FakeHTTPResponse(404)
        return FakeHTTPResponse(404)

    def fake_post(url: str, json: Dict[str, Any] | None = None, **kwargs: Any) -> FakeHTTPResponse:
        called_urls.append(url)
        if "/api/2.0/mlflow/runs/search" in url:
            return FakeHTTPResponse(200, runs_payload)
        return FakeHTTPResponse(404)

    def fake_stream(method: str, url: str, params: Dict[str, Any] | None = None, **kwargs: Any) -> FakeHTTPResponse:
        return fake_get(url, params=params)

    monkeypatch.setattr("wyolo_mcp.utils.mlflow_uri_utils.httpx.get", fake_get)
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_helper.httpx.get", fake_get)
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_helper.httpx.post", fake_post)
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_http.httpx.get", fake_get)
    monkeypatch.setattr("wyolo_mcp.utils.mlflow_http.httpx.stream", fake_stream)
    return called_urls


def test_xai_metrics_and_heatmaps_use_port_23435_and_scope_to_mlflow_run_id(monkeypatch) -> None:
    """Validates MLflow port 23435, single-study run_id scoping, real fitness, XAI JSONs, and REST heatmaps.

    Ensures:
    1. Port 23435 is targeted instead of Synology port 5000.
    2. Unrelated runs ('run-unrelated-99') in a shared experiment are excluded when mlflow_run_id is resolved.
    3. Real Ultralytics fitness ('metrics/accuracy_top1') and '/get-artifact' JSON payloads are returned.
    4. Heatmaps list across extras/model_focus and evaluation_metrics via MLflow REST without S3 credentials.
    """
    called = _install_fake_mlflow_cluster(monkeypatch)

    xai_res = get_study_xai_metrics("study-uuid-1")
    assert xai_res["status"] == "success"
    assert xai_res["mlflow_uri"] == "http://192.168.10.252:23435"
    assert not any(":5000" in u for u in called)
    assert len(xai_res["trials_xai_summary"]) == 1

    trial = xai_res["trials_xai_summary"][0]
    assert trial["run_id"] == "run-target-01"
    assert trial["fitness"] == 0.945
    assert trial["xai_deletion_auc"] == 0.312
    assert trial["adversarial_robustness"]["fgsm_drop"] == 0.08

    hm_res = get_study_heatmaps_summary("study-uuid-1", top_n=10)
    assert hm_res["status"] == "success"
    paths = [h["path"] for h in hm_res["heatmaps"]]
    assert "extras/model_focus/cam_01.jpg" in paths
    assert "evaluation_metrics/confusion_matrix.png" in paths


def test_download_study_artifact_worker_paths_and_invalid_trial_error(tmp_path, monkeypatch) -> None:
    """Validates HTTP artifact downloads for wyoloservice2_worker paths and strict trial_id error handling."""
    _install_fake_mlflow_cluster(monkeypatch)
    assert os.environ.get("MLFLOW_S3_ENDPOINT_URL") is None or "23439" in os.environ.get("MLFLOW_S3_ENDPOINT_URL", "")

    bad_trial = download_study_artifact("study-uuid-1", artifact_type="best_weights", trial_id="nonexistent-trial")
    assert bad_trial["success"] is False
    assert "not found" in bad_trial["error"]

    for art_type, expected_src in [
        ("best_weights", "model_weights/best.pt"),
        ("llm_report", "extras/llm/LLM_Report.docx"),
        ("latex_tables", "extras/paper_table_results/comparative_metrics.tex"),
        ("confusion_matrix", "evaluation_metrics/confusion_matrix.png"),
        ("results_csv", "evaluation_metrics/results.csv"),
    ]:
        dest = tmp_path / f"out_{art_type}"
        res = download_study_artifact("study-uuid-1", artifact_type=art_type, output_path=str(dest))
        assert res["success"] is True
        assert res["artifact_source_path"] == expected_src
        assert dest.read_bytes() == f"BYTES:{expected_src}".encode("utf-8")

    hm_dir = tmp_path / "heatmaps_out"
    res_hm = download_study_artifact("study-uuid-1", artifact_type="xai_heatmaps", output_path=str(hm_dir))
    assert res_hm["success"] is True
    assert (hm_dir / "cam_01.jpg").exists()

    zip_res = download_mlflow_study_artifacts("study-uuid-1")
    assert zip_res["success"] is True
    assert os.path.exists(zip_res["zip_path"])
    os.remove(zip_res["zip_path"])
