"""API tests for LEBCA Desktop FastAPI backend."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from lebca.benchmark import BatchMetric, BenchmarkResult, save_benchmark_run
from lebca.hardware import detect_hardware
from lebca.server import create_app


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")

    for cid in ("cand_text_a", "cand_text_b", "cand_vis_a"):
        d = ws / "models_cache" / cid
        d.mkdir(parents=True)
        (d / "model.onnx").write_bytes(b"1234" * 1024)

    hw = detect_hardware(workspace_path=ws, probe=False)
    r1 = BenchmarkResult(
        "cand_text_a", "Laya Multi", "INT8", "onnx", "cpu", False, "onnx_laya", "ok",
        seq_p50_ms=150.0, seq_p95_ms=180.0, max_decisions_per_sec=10.0,
        batches=[BatchMetric(1, 3, 150.0, 180.0, 190.0, 155.0, 150.0, 6.67, 1.0)],
    )
    r2 = BenchmarkResult(
        "cand_vis_a", "Laya Vision", "FP32", "onnx", "cpu", True, "onnx_laya_vision", "ok",
        seq_p50_ms=900.0, seq_p95_ms=950.0, max_decisions_per_sec=1.1,
        batches=[BatchMetric(1, 3, 900.0, 950.0, 960.0, 905.0, 900.0, 1.11, 1.0)],
    )
    save_benchmark_run([r1, r2], hw, ws / "reports" / "20270101_000001")
    return ws


def test_ui_static_and_status(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "LEBCA" in r_html.text
    for expected in ("planGraphHost", "planMemWindow", 'min="5"', 'max="100"', "saveResultTxtBtn", "debugModeToggle", "info-popover"):
        assert expected in r_html.text
    for removed in ("planSelector", "agentTextModel"):
        assert removed not in r_html.text

    for asset in ("/static/styles.css", "/static/charts.js", "/static/graph.js", "/static/app.js"):
        assert client.get(asset).status_code == 200

    st = client.get("/api/status").json()
    assert st["cache_count"] == 3
    assert st["ram_total_mb"] > 0


def test_scan_sorting_and_simulation(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))

    real = client.get("/api/scan?sort_by=bits").json()
    assert len(real["viable"]) > 0
    bits = [c["precision_bits"] for c in real["viable"]]
    assert bits == sorted(bits, reverse=True)

    sim = client.get("/api/scan?simulate_ram=24&simulate_vram=4&simulate_gpu=AMD%20RX%20580&simulate_avx2=true").json()
    assert sim["simulated"] is True
    assert any(c["device"] == "gpu" for c in sim["viable"])


def test_reports_and_path_traversal_guard(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))

    runs = client.get("/api/reports").json()["runs"]
    assert len(runs) == 1
    rid = runs[0]["run_id"]

    det = client.get(f"/api/reports/{rid}").json()
    assert det["run_id"] == rid
    assert len(det["data"]["results"]) == 2

    assert client.get("/api/reports/..%2Fetc/files/passwd").status_code in (400, 404)


def test_select_preserve_and_cleanup_cache(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))

    # 1. Save active selection WITHOUT deleting extra cached models
    res1 = client.post(
        "/api/models/select",
        json={
            "text_candidate_id": "cand_text_a",
            "vision_candidate_id": "cand_vis_a",
            "cleanup_unselected": False,
        },
    )
    assert res1.status_code == 200
    assert (ws / "models_cache" / "cand_text_b").exists()
    assert (ws / "config" / "active_models.json").exists()

    # 2. Save WITH cleanup_unselected=True -> deletes cand_text_b
    res2 = client.post(
        "/api/models/select",
        json={
            "text_candidate_id": "cand_text_a",
            "vision_candidate_id": "cand_vis_a",
            "cleanup_unselected": True,
        },
    )
    assert res2.status_code == 200
    assert not (ws / "models_cache" / "cand_text_b").exists()

    # 3. Delete single cache item
    del_res = client.delete("/api/cache/cand_vis_a")
    assert del_res.status_code == 200
    assert not (ws / "models_cache" / "cand_vis_a").exists()
