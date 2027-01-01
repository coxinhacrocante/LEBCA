"""Bidirectional Model Context Protocol (MCP) JSON-RPC 2.0 server (stdio + HTTP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .agent_loop import AgentRunner
from .hardware import detect_hardware
from .llm_protocol import LEBCA_SYSTEM2_PROMPT, generate_offline_plan
from .perception import create_browser_adapter
from .plan_store import PlanStore
from .system1 import DeterministicSimEngine, load_text_engine
from .vision_adapter import DesktopVisionAdapter

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "lebca_get_system_info",
        "description": "Retorna hardware detectado e modelos System 1 ativos no LEBCA.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "lebca_create_plan",
        "description": "Cria um plano relacional em 3 níveis a partir de um JSON ou de uma tarefa em texto.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "plan": {"type": "object"},
            },
        },
    },
    {
        "name": "lebca_list_plans",
        "description": "Lista objetivos/planos salvos no banco relacional do LEBCA.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "lebca_get_plan_status",
        "description": "Obtém a árvore 3 níveis e memória deslizante de um plano.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "objective_id": {"type": "string"},
                "memory_window": {"type": "integer", "default": 30},
                "engine": {"type": "string", "enum": ["simulated", "laya_onnx"], "default": "simulated"},
                "nav_tech": {"type": "string", "enum": ["simulated", "http_dom", "marionette", "playwright"]},
                "browser": {"type": "string", "enum": ["firefox", "chromium", "webkit"], "default": "firefox"},
                "headless": {"type": "boolean", "default": False},
                "keep_browser_open": {"type": "boolean", "default": False},
                "adapter": {"type": "string", "enum": ["simulated", "live_http", "firefox_visible"]},
            },
            "required": ["objective_id"],
        },
    },
    {
        "name": "lebca_run_plan",
        "description": "Executa um plano no loop recursivo System 1 e retorna o resultado consolidado.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "objective_id": {"type": "string"},
                "memory_window": {"type": "integer", "default": 30},
                "engine": {"type": "string", "enum": ["simulated", "laya_onnx"], "default": "simulated"},
                "nav_tech": {"type": "string", "enum": ["simulated", "http_dom", "marionette", "playwright"]},
                "browser": {"type": "string", "enum": ["firefox", "chromium", "webkit"], "default": "firefox"},
                "headless": {"type": "boolean", "default": False},
                "keep_browser_open": {"type": "boolean", "default": False},
                "adapter": {"type": "string", "enum": ["simulated", "live_http", "firefox_visible"]},
            },
            "required": ["objective_id"],
        },
    },
    {
        "name": "lebca_decide_once",
        "description": "Executa uma única decisão tipada System 1 (choice).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {"type": "string"},
                "instructions": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["state", "instructions", "options"],
        },
    },
    {
        "name": "lebca_observe_screen",
        "description": "Captura uma observação Set-of-Mark com caixas numeradas clicáveis.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
]


def generate_mcp_client_configs(
    workspace_root: Path | str = ".",
    http_url: str = "http://192.168.1.116:8765/mcp",
) -> dict[str, Any]:
    """Generate ready-to-copy MCP configuration snippets for Claude and Gemini CLI."""
    root = Path(workspace_root).resolve()
    py_exe = str(root / ".venv" / "bin" / "python")
    return {
        "claude_desktop_stdio": {
            "mcpServers": {
                "lebca": {
                    "command": py_exe,
                    "args": ["-m", "lebca", "mcp"],
                    "cwd": str(root),
                }
            }
        },
        "gemini_cli_stdio": {
            "mcpServers": {
                "lebca": {
                    "command": py_exe,
                    "args": ["-m", "lebca", "mcp"],
                }
            }
        },
        "http_jsonrpc_endpoint": http_url,
    }


class LEBCAMCPServer:
    """JSON-RPC 2.0 MCP Server exposing LEBCA tools and System 2 protocol resource."""

    def __init__(self, workspace_root: Path | str = ".") -> None:
        self.root = Path(workspace_root).resolve()
        self.store = PlanStore(self.root / "data" / "lebca_plans.db")
        self.vision = DesktopVisionAdapter()

    def _active_models(self) -> dict[str, Any]:
        cfg = self.root / "config" / "active_models.json"
        if cfg.exists():
            return json.loads(cfg.read_text(encoding="utf-8"))
        return {"text_model": None, "vision_model": None}

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "lebca_get_system_info":
            hw = detect_hardware(self.root, probe=False)
            return {"hardware": hw.to_dict(), "active_models": self._active_models()}

        if name == "lebca_create_plan":
            plan_dict = args.get("plan")
            if plan_dict is None:
                prompt = str(args.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("Informe 'plan' ou 'prompt'")
                plan_dict = generate_offline_plan(prompt)
            obj_id = self.store.create_plan_from_dict(plan_dict)
            return {"objective_id": obj_id, "snapshot": self.store.get_plan_snapshot(obj_id)}

        if name == "lebca_list_plans":
            return {"plans": self.store.list_objectives()}

        if name == "lebca_get_plan_status":
            obj_id = str(args["objective_id"])
            win = int(args.get("memory_window", 30))
            return self.store.get_plan_snapshot(obj_id, memory_window=win)

        if name == "lebca_run_plan":
            obj_id = str(args["objective_id"])
            win = int(args.get("memory_window", 30))
            eng_name = str(args.get("engine", "simulated"))
            eng = load_text_engine(self.root) if eng_name == "laya_onnx" else DeterministicSimEngine()
            adp = create_browser_adapter(
                nav_tech=args.get("nav_tech"),
                browser=str(args.get("browser", "firefox")),
                headless=bool(args.get("headless", False)),
                keep_open=bool(args.get("keep_browser_open", False)),
                legacy_adapter=args.get("adapter"),
            )
            try:
                runner = AgentRunner(self.store, eng, adp, memory_window=win)
                return runner.run(obj_id)
            finally:
                adp.close()

        if name == "lebca_decide_once":
            out = DeterministicSimEngine().decide_choice(
                str(args["state"]),
                str(args["instructions"]),
                list(args["options"]),
            )
            return {
                "chosen": out.chosen,
                "confidence": out.confidence,
                "probabilities": out.probabilities,
                "latency_ms": out.latency_ms,
            }

        if name == "lebca_observe_screen":
            obs = self.vision.capture(prefer_real=False)
            return {
                "source": obs.source,
                "width": obs.width,
                "height": obs.height,
                "elements": [e.to_dict() for e in obs.elements],
            }

        raise KeyError(f"Tool MCP desconhecida: {name}")

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request and return response dict (or None for notifications)."""
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "lebca-mcp", "version": "0.5.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = dict(params.get("arguments") or {})
                payload = self._call_tool(tool_name, tool_args)
                result = {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}
            elif method == "resources/list":
                result = {
                    "resources": [
                        {
                            "uri": "lebca://protocol/prompt",
                            "name": "LEBCA System 2 Protocol Prompt",
                            "mimeType": "text/plain",
                        }
                    ]
                }
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                if uri != "lebca://protocol/prompt":
                    raise KeyError(f"Resource não encontrado: {uri}")
                result = {
                    "contents": [{"uri": uri, "mimeType": "text/plain", "text": LEBCA_SYSTEM2_PROMPT}]
                }
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    def serve_stdio(self) -> int:
        """Run line-delimited JSON-RPC 2.0 loop on stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

            resp = self.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        return 0
