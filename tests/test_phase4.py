"""Tests for LEBCA Phase 4: Cloud LLM protocol, Vision Set-of-Mark, and MCP server."""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from lebca.agent_loop import AgentRunner
from lebca.llm_protocol import (
    build_replan_prompt,
    extract_plan_json,
    generate_offline_plan,
    generate_plan_with_llm,
)
from lebca.mcp_server import LEBCAMCPServer
from lebca.perception import SimulatedBrowserAdapter
from lebca.plan_store import PlanStore
from lebca.server import create_app
from lebca.system1 import DeterministicSimEngine
from lebca.vision_adapter import DesktopVisionAdapter


def test_offline_llm_plan_and_runner(tmp_path: Path) -> None:
    res = generate_plan_with_llm("Pesquise sobre Python, Rust e Go em várias abas", provider="local_template")
    plan = res["plan"]
    assert len(plan["steps"]) == 3
    assert [s["topic"] for s in plan["steps"]] == ["Python", "Rust", "Go"]

    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(plan)
    runner = AgentRunner(store, DeterministicSimEngine(), SimulatedBrowserAdapter(), memory_window=20)
    out = runner.run(obj_id)
    assert out["status"] == "done"
    assert "Python" in out["snapshot"]["final_answer"]
    assert "Rust" in out["snapshot"]["final_answer"]
    assert "Go" in out["snapshot"]["final_answer"]


def test_extract_plan_json_and_replan_prompt() -> None:
    fenced = "Aqui está o plano:\n```json\n{\"title\":\"Teste\",\"steps\":[{\"title\":\"S1\",\"topic\":\"A\"}]}\n```"
    parsed = extract_plan_json(fenced)
    assert parsed["title"] == "Teste"
    assert len(parsed["steps"]) == 1

    replan = build_replan_prompt({"objective_id": "obj_1", "recent_decisions": []}, "Stall detectado")
    assert "Stall detectado" in replan
    assert "obj_1" in replan


def test_vision_set_of_mark_capture() -> None:
    adapter = DesktopVisionAdapter()
    obs = adapter.capture(prefer_real=False)
    png = base64.b64decode(obs.image_png_b64)
    assert png.startswith(b"\x89PNG")
    assert len(obs.elements) == 5
    for el in obs.elements:
        cx, cy = el.center
        assert 0 < cx < obs.width
        assert 0 < cy < obs.height


def test_mcp_server_jsonrpc_and_tools(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    srv = LEBCAMCPServer(ws)

    init_r = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_r["result"]["serverInfo"]["name"] == "lebca-mcp"

    tools_r = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(tools_r["result"]["tools"]) == 7

    res_r = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "lebca://protocol/prompt"}})
    assert "System 2" in res_r["result"]["contents"][0]["text"]

    c_r = srv.handle_request({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "lebca_create_plan", "arguments": {"prompt": "Pesquise sobre Solar e Eólica"}},
    })
    created = json.loads(c_r["result"]["content"][0]["text"])
    obj_id = created["objective_id"]

    run_r = srv.handle_request({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "lebca_run_plan", "arguments": {"objective_id": obj_id}},
    })
    ran = json.loads(run_r["result"]["content"][0]["text"])
    assert ran["status"] == "done"


def test_fastapi_phase4_endpoints(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))

    assert client.get("/api/llm/protocol").status_code == 200
    gen = client.post("/api/llm/plan", json={"prompt": "Pesquise sobre Cafeína e Creatina", "provider": "local_template"})
    assert gen.status_code == 200
    assert len(gen.json()["plan"]["steps"]) == 2

    cfg = client.get("/api/mcp/config").json()
    assert len(cfg["tools"]) == 7

    rpc = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"}).json()
    assert len(rpc["result"]["tools"]) == 7

    snap = client.get("/api/vision/snapshot").json()
    assert len(snap["elements"]) == 5

    dec = client.post("/api/vision/decide", json={"engine": "simulated"}).json()
    assert "Wikipedia" in dec["chosen"]
