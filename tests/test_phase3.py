"""Tests for LEBCA Phase 3: 3-level SQLite plan store, System 1 engine, loop, and API."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from lebca.agent_loop import AgentRunner
from lebca.perception import SimulatedBrowserAdapter
from lebca.plan_store import PlanStore, build_nutrients_demo_plan
from lebca.server import create_app
from lebca.system1 import DeterministicSimEngine, LayaONNXEngine


def test_plan_store_nn_and_sliding_memory(tmp_path: Path) -> None:
    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(build_nutrients_demo_plan())
    snap = store.get_plan_snapshot(obj_id)

    assert snap["status"] == "pending"
    assert len(snap["steps"]) == 3
    # All 3 steps share the same N:N micro_id
    assert all(s["micro_links"][0]["micro_id"] == "pesquisar_wikipedia" for s in snap["steps"])

    # Verify sliding window caps at limit=20 when 35 decisions exist
    for i in range(1, 36):
        store.record_decision(obj_id, i, None, None, None, "goto_google", 0.9, 0.02, 1.0, f"ok_{i}")
    recent = store.get_recent_decisions(obj_id, limit=20)
    assert len(recent) == 20
    assert recent[0]["iteration"] == 16
    assert recent[-1]["iteration"] == 35


def test_agent_runner_end_to_end_nutrients_demo(tmp_path: Path) -> None:
    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(build_nutrients_demo_plan())
    engine = DeterministicSimEngine()
    adapter = SimulatedBrowserAdapter()
    runner = AgentRunner(store=store, engine=engine, adapter=adapter, memory_window=20)

    res = runner.run(obj_id)
    assert res["status"] == "done"
    assert res["iterations"] == 18

    snap = res["snapshot"]
    assert snap["status"] == "done"
    assert all(s["status"] == "done" for s in snap["steps"])
    assert "Carboidratos" in snap["final_answer"]
    assert "Proteínas" in snap["final_answer"]
    assert "Vitaminas" in snap["final_answer"]
    assert len(adapter.tabs) == 4  # 1 initial + 3 opened tabs


def test_agent_runner_escalation_guard(tmp_path: Path) -> None:
    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(build_nutrients_demo_plan())
    engine = DeterministicSimEngine(forced_escalate=True)
    adapter = SimulatedBrowserAdapter()
    runner = AgentRunner(store=store, engine=engine, adapter=adapter)

    res = runner.run(obj_id)
    assert res["status"] == "escalated"
    assert res["snapshot"]["status"] == "escalated"


def test_real_laya_onnx_engine_if_cached() -> None:
    model_dir = Path("models_cache/laya-multilingual__int8__onnx__cpu__vis0")
    if not model_dir.exists():
        return
    engine = LayaONNXEngine(model_dir)
    out = engine.decide_choice(
        "Current URL: about:blank. Visible: [1] Google, [2] Settings",
        "Choose the next action to open Google",
        {"goto_google": "Open Google", "open_new_tab": "Open new tab"},
    )
    assert out.chosen in ("goto_google", "open_new_tab")
    assert abs(sum(out.probabilities.values()) - 1.0) < 0.02
    assert 0.0 <= out.escalate_prob <= 1.0
    assert out.latency_ms > 0

    noul = engine.decide_noul(
        "action=goto_google action_ok=true summary='Navegou para Google'",
        "Did opening Google succeed?",
    )
    assert noul.chosen in ("false", "true")
    assert abs(sum(noul.probabilities.values()) - 1.0) < 0.02


def test_api_plans_endpoints(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))

    created = client.post("/api/plans", json={"preset": "nutrients"})
    assert created.status_code == 200
    obj_id = created.json()["objective_id"]

    listed = client.get("/api/plans").json()["plans"]
    assert any(p["id"] == obj_id for p in listed)

    run_res = client.post(f"/api/plans/{obj_id}/run", json={"engine": "simulated", "memory_window": 25})
    assert run_res.status_code == 200

    for _ in range(30):
        snap = client.get(f"/api/plans/{obj_id}?memory_window=25").json()
        if snap["status"] == "done":
            break
        time.sleep(0.05)
    assert snap["status"] == "done"

    del_res = client.delete(f"/api/plans/{obj_id}")
    assert del_res.status_code == 200
