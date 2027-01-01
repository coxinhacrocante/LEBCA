"""FastAPI backend for the LEBCA Desktop UI."""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import socket
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent_loop import AgentRunner
from .benchmark import BatchMetric, BenchmarkResult, run_candidate_benchmark, save_benchmark_run
from .catalog import Candidate, expand_and_filter_candidates, load_catalog
from .charts import generate_charts_and_report
from .downloader import delete_candidate_cache, download_candidate, list_cached_candidates
from .hardware import HardwareProfile, detect_hardware, simulate_hardware
from .llm_protocol import LEBCA_SYSTEM2_PROMPT, generate_plan_with_llm
from .mcp_server import LEBCAMCPServer, MCP_TOOLS, generate_mcp_client_configs
from .perception import create_browser_adapter, detect_browser_capabilities, validate_browser_config
from .plan_store import PlanStore, build_live_wikipedia_mission_plan, build_nutrients_demo_plan
from .pptx_export import build_frames_pptx
from .selector import apply_selection_and_cleanup
from .system1 import DeterministicSimEngine, load_active_vision_engine, load_text_engine
from .vision_adapter import DesktopVisionAdapter

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_segment(value: str, label: str) -> str:
    if not value or not _SAFE_SEGMENT_RE.match(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"{label} inválido")
    return value


class BenchmarkStartRequest(BaseModel):
    candidate_ids: list[str] = Field(min_length=1)
    batches: list[int] = Field(default_factory=lambda: [1, 2, 4])
    warmup: int = Field(default=1, ge=0, le=10)
    runs: int = Field(default=4, ge=1, le=100)


class SelectModelsRequest(BaseModel):
    text_candidate_id: str | None = None
    vision_candidate_id: str | None = None
    run_id: str | None = None
    cleanup_unselected: bool = False


class PlanCreateRequest(BaseModel):
    preset: str | None = None
    plan: dict[str, Any] | None = None


class PlanRunRequest(BaseModel):
    engine: str = "simulated"  # "simulated" | "laya_onnx"
    nav_tech: str | None = None  # "marionette" | "http_dom" | "playwright" | "simulated"
    browser: str = "firefox"  # "firefox" | "chromium" | "webkit" | "none"
    headless: bool = False
    adapter: str | None = None  # legacy backwards-compatible alias
    candidate_id: str | None = None
    keep_browser_open: bool = False
    memory_window: int = Field(default=30, ge=5, le=100)
    max_iterations: int = Field(default=40, ge=1, le=200)


class LLMPlanRequest(BaseModel):
    prompt: str = Field(min_length=1)
    provider: str = "local_template"
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None
    auto_save: bool = True


class VisionDecideRequest(BaseModel):
    instructions: str = "Select the Wikipedia link to read about the topic"
    engine: str = "simulated"  # "simulated" | "laya_vision_onnx"


class CapturedFrame(BaseModel):
    image_png_b64: str
    caption: str = ""
    subtitle: str = ""
    timestamp: str = ""


class ExportPptxRequest(BaseModel):
    title: str = "LEBCA — Captura de Frames"
    frames: list[CapturedFrame] = Field(min_length=1)


@dataclass
class _BenchmarkJob:
    job_id: str
    status: str = "running"  # "running" | "done" | "error"
    total: int = 0
    completed: int = 0
    current_candidate: str | None = None
    stage: str = "initializing"
    run_id: str | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)


def _load_results_from_json(results_file: Path) -> tuple[dict[str, Any], list[BenchmarkResult]]:
    raw = json.loads(results_file.read_text(encoding="utf-8"))
    results: list[BenchmarkResult] = []
    for item in raw.get("results", []):
        item_copy = dict(item)
        batches = [BatchMetric(**b) for b in item_copy.pop("batches", [])]
        results.append(BenchmarkResult(**item_copy, batches=batches))
    return raw.get("hardware", {}), results


def _read_cpu_temp_c() -> float | None:
    try:
        if hasattr(psutil, "sensors_temperatures"):
            temps = psutil.sensors_temperatures() or {}
            for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "dell_smm", "acpitz"):
                entries = temps.get(key)
                if entries:
                    vals = [float(e.current) for e in entries if e.current is not None and 0.0 < float(e.current) < 130.0]
                    if vals:
                        return round(max(vals), 1)
            for entries in temps.values():
                vals = [float(e.current) for e in entries if e.current is not None and 0.0 < float(e.current) < 130.0]
                if vals:
                    return round(max(vals), 1)
    except Exception:
        pass
    for path in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
        try:
            raw = int(Path(path).read_text(encoding="utf-8").strip())
            deg = raw / 1000.0 if raw > 200 else float(raw)
            if 0.0 < deg < 130.0:
                return round(deg, 1)
        except Exception:
            continue
    return None


def _read_vram_metrics(hw: HardwareProfile) -> tuple[float | None, float]:
    total_mb = round(float(hw.best_gpu_vram_mb or 0.0), 1)
    if total_mb <= 0.0 or hw.best_gpu_backend == "none":
        return None, total_mb
    if hw.best_gpu_backend == "cuda":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=1.5,
            )
            first = out.strip().splitlines()[0].strip()
            return round(float(first), 1), total_mb
        except Exception:
            return None, total_mb
    if os.name != "nt":
        for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
            try:
                used_bytes = int(Path(p).read_text(encoding="utf-8").strip())
                return round(used_bytes / (1024 * 1024), 1), total_mb
            except Exception:
                continue
    return None, total_mb


def create_app(workspace_root: Path | str = ".") -> FastAPI:
    """Create the FastAPI application wired to workspace_root."""
    root = Path(workspace_root).resolve()
    web_dir = Path(__file__).resolve().parent / "web"
    catalog_path = root / "data" / "models_catalog.json"
    cache_dir = root / "models_cache"
    reports_dir = root / "reports"
    config_path = root / "config" / "active_models.json"

    app = FastAPI(title="LEBCA Desktop", version="0.3.0")
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    job_lock = threading.Lock()
    jobs: dict[str, _BenchmarkJob] = {}
    cached_hw_lock = threading.Lock()
    cached_hw: dict[str, HardwareProfile] = {}
    psutil.cpu_percent(interval=None)

    def _get_host_hw() -> HardwareProfile:
        with cached_hw_lock:
            if "host" not in cached_hw:
                cached_hw["host"] = detect_hardware(workspace_path=root, probe=True)
            return cached_hw["host"]

    def _active_models_payload() -> dict[str, Any]:
        if config_path.exists():
            try:
                return json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"selected_at": None, "text_model": None, "vision_model": None}

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        idx = web_dir / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="UI web/index.html não encontrado")
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(root))
        cached = list_cached_candidates(cache_dir)
        active_job = next((j for j in jobs.values() if j.status == "running"), None)
        hw = _get_host_hw()
        vram_used_mb, vram_total_mb = _read_vram_metrics(hw)
        return {
            "hostname": socket.gethostname(),
            "ram_total_mb": round(mem.total / (1024 * 1024), 1),
            "ram_used_mb": round((mem.total - mem.available) / (1024 * 1024), 1),
            "ram_percent": mem.percent,
            "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
            "vram_used_mb": vram_used_mb,
            "vram_total_mb": vram_total_mb,
            "cpu_temp_c": _read_cpu_temp_c(),
            "disk_free_gb": round(disk.free / (1024 * 1024 * 1024), 2),
            "cache_count": len(cached),
            "cache_total_mb": round(sum(e["size_mb"] for e in cached), 2),
            "active_models": _active_models_payload(),
            "active_job": {
                "job_id": active_job.job_id,
                "status": active_job.status,
                "completed": active_job.completed,
                "total": active_job.total,
                "current_candidate": active_job.current_candidate,
                "stage": active_job.stage,
            }
            if active_job
            else None,
        }

    @app.get("/api/scan")
    def api_scan(
        commercial_only: bool = False,
        sort_by: str = Query(default="recommended", pattern="^(recommended|bits|size)$"),
        simulate_ram: float | None = None,
        simulate_vram: float | None = None,
        simulate_gpu: str | None = None,
        simulate_avx2: bool = False,
        simulate_apple: bool = False,
    ) -> dict[str, Any]:
        hw = _get_host_hw()
        simulated = False
        if any(v is not None for v in (simulate_ram, simulate_vram, simulate_gpu)) or simulate_avx2 or simulate_apple:
            simulated = True
            hw = simulate_hardware(
                hw,
                ram_gb=simulate_ram,
                vram_gb=simulate_vram,
                gpu_name=simulate_gpu,
                avx2=True if simulate_avx2 else None,
                apple_silicon=True if simulate_apple else None,
            )

        catalog = load_catalog(catalog_path)
        viable, rejected = expand_and_filter_candidates(
            catalog,
            hw,
            commercial_only=commercial_only,
            sort_by=sort_by,
        )
        cached_map = {e["candidate_id"]: e["size_mb"] for e in list_cached_candidates(cache_dir)}

        def _enrich(c: Candidate) -> dict[str, Any]:
            d = c.to_dict()
            d["cached"] = c.candidate_id in cached_map
            d["cached_size_mb"] = cached_map.get(c.candidate_id, 0.0)
            return d

        return {
            "simulated": simulated,
            "hardware": hw.to_dict(),
            "viable": [_enrich(c) for c in viable],
            "rejected": [_enrich(c) for c in rejected],
        }

    @app.post("/api/benchmark/start")
    def api_benchmark_start(body: BenchmarkStartRequest) -> dict[str, Any]:
        with job_lock:
            running = next((j for j in jobs.values() if j.status == "running"), None)
            if running:
                raise HTTPException(status_code=409, detail=f"Benchmark já em execução ({running.job_id})")

            hw = _get_host_hw()
            catalog = load_catalog(catalog_path)
            viable, _ = expand_and_filter_candidates(catalog, hw)
            by_id = {c.candidate_id: c for c in viable}
            selected = [by_id[cid] for cid in body.candidate_ids if cid in by_id]
            if not selected:
                raise HTTPException(status_code=400, detail="Nenhum candidate_id viável encontrado")

            job_id = uuid.uuid4().hex[:10]
            job = _BenchmarkJob(job_id=job_id, total=len(selected))
            jobs[job_id] = job

        def _worker() -> None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = reports_dir / run_id
            results: list[BenchmarkResult] = []
            try:
                for idx, cand in enumerate(selected, start=1):
                    job.current_candidate = cand.candidate_id
                    if not cand.runnable_now:
                        job.stage = "skipped"
                        res = run_candidate_benchmark(cand, hw, cache_dir / cand.candidate_id, 0.0, body.batches, body.warmup, body.runs)
                    else:
                        job.stage = "downloading"
                        job.events.append({
                            "type": "progress",
                            "index": idx,
                            "total": len(selected),
                            "candidate_id": cand.candidate_id,
                            "stage": "downloading",
                            "message": f"Baixando {cand.quant_repo} (~{cand.size_mb:.1f} MB)...",
                        })
                        model_dir, real_mb = download_candidate(cand, cache_dir)
                        job.stage = "benchmarking"
                        job.events.append({
                            "type": "progress",
                            "index": idx,
                            "total": len(selected),
                            "candidate_id": cand.candidate_id,
                            "stage": "benchmarking",
                            "message": f"Executando benchmark ({real_mb:.1f} MB, batches={body.batches})...",
                        })
                        res = run_candidate_benchmark(cand, hw, model_dir, real_mb, body.batches, body.warmup, body.runs)

                    results.append(res)
                    job.results.append(res.to_dict())
                    job.completed = idx
                    job.events.append({
                        "type": "candidate_done",
                        "index": idx,
                        "total": len(selected),
                        "candidate_id": cand.candidate_id,
                        "status": res.status,
                        "seq_p50_ms": res.seq_p50_ms,
                        "max_decisions_per_sec": res.max_decisions_per_sec,
                        "error": res.error,
                    })

                job.stage = "generating_charts"
                save_benchmark_run(results, hw, out_dir)
                generate_charts_and_report(results, out_dir)
                job.run_id = run_id
                job.status = "done"
                job.stage = "done"
                job.events.append({
                    "type": "complete",
                    "run_id": run_id,
                    "total": len(selected),
                })
            except Exception as exc:
                job.status = "error"
                job.stage = "error"
                job.error = str(exc)
                job.events.append({"type": "error", "message": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "total": len(selected)}

    @app.get("/api/benchmark/jobs/{job_id}")
    def api_benchmark_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job não encontrado")
        return {
            "job_id": job.job_id,
            "status": job.status,
            "total": job.total,
            "completed": job.completed,
            "current_candidate": job.current_candidate,
            "stage": job.stage,
            "run_id": job.run_id,
            "error": job.error,
            "results": job.results,
        }

    @app.get("/api/benchmark/events/{job_id}")
    async def api_benchmark_events(job_id: str) -> StreamingResponse:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job não encontrado")

        async def _stream():
            cursor = 0
            while True:
                while cursor < len(job.events):
                    ev = job.events[cursor]
                    cursor += 1
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if job.status in ("done", "error") and cursor >= len(job.events):
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.get("/api/reports")
    def api_reports() -> dict[str, Any]:
        if not reports_dir.exists():
            return {"runs": []}
        runs: list[dict[str, Any]] = []
        for d in sorted(reports_dir.iterdir(), reverse=True):
            res_file = d / "benchmark_results.json"
            if d.is_dir() and res_file.exists():
                try:
                    raw = json.loads(res_file.read_text(encoding="utf-8"))
                    items = raw.get("results", [])
                    runs.append({
                        "run_id": d.name,
                        "total_count": len(items),
                        "ok_count": sum(1 for r in items if r.get("status") == "ok"),
                    })
                except Exception:
                    continue
        return {"runs": runs}

    @app.get("/api/reports/{run_id}")
    def api_report_detail(run_id: str) -> dict[str, Any]:
        safe_run = _validate_segment(run_id, "run_id")
        run_dir = reports_dir / safe_run
        res_file = run_dir / "benchmark_results.json"
        if not res_file.exists():
            raise HTTPException(status_code=404, detail="Relatório não encontrado")
        data = json.loads(res_file.read_text(encoding="utf-8"))
        files = sorted(f.name for f in run_dir.iterdir() if f.is_file() and f.suffix in (".png", ".md"))
        return {"run_id": safe_run, "data": data, "files": files}

    @app.get("/api/reports/{run_id}/files/{filename}")
    def api_report_file(run_id: str, filename: str) -> FileResponse:
        safe_run = _validate_segment(run_id, "run_id")
        safe_file = _validate_segment(filename, "filename")
        target = reports_dir / safe_run / safe_file
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Arquivo não encontrado")
        return FileResponse(str(target))

    @app.get("/api/models/active")
    def api_models_active() -> dict[str, Any]:
        return _active_models_payload()

    @app.post("/api/models/select")
    def api_models_select(body: SelectModelsRequest) -> dict[str, Any]:
        results: list[BenchmarkResult] = []
        hw_dict: dict[str, Any] = {}

        if body.run_id:
            safe_run = _validate_segment(body.run_id, "run_id")
            res_file = reports_dir / safe_run / "benchmark_results.json"
            if not res_file.exists():
                raise HTTPException(status_code=404, detail="run_id não encontrado")
            hw_dict, results = _load_results_from_json(res_file)
        elif reports_dir.exists():
            for d in sorted(reports_dir.iterdir(), reverse=True):
                res_file = d / "benchmark_results.json"
                if d.is_dir() and res_file.exists():
                    hw_dict, results = _load_results_from_json(res_file)
                    break

        if not hw_dict:
            hw_dict = _get_host_hw().to_dict()

        summary = apply_selection_and_cleanup(
            text_candidate_id=body.text_candidate_id,
            vision_candidate_id=body.vision_candidate_id,
            results=results,
            hardware_dict=hw_dict,
            cache_root=cache_dir,
            config_path=config_path,
            cleanup_unselected=body.cleanup_unselected,
        )
        return {"summary": summary, "active_models": _active_models_payload()}

    @app.get("/api/cache")
    def api_cache() -> dict[str, Any]:
        entries = list_cached_candidates(cache_dir)
        return {
            "entries": entries,
            "total_mb": round(sum(e["size_mb"] for e in entries), 2),
        }

    @app.delete("/api/cache/{candidate_id}")
    def api_cache_delete(candidate_id: str) -> dict[str, Any]:
        safe_cid = _validate_segment(candidate_id, "candidate_id")
        freed = delete_candidate_cache(safe_cid, cache_dir)
        return {"candidate_id": safe_cid, "freed_mb": freed}

    # --- Phase 3: 3-Level Plans & Recursive Loop ---
    plan_store = PlanStore(root / "data" / "lebca_plans.db")
    plan_jobs: dict[str, dict[str, Any]] = {}

    @app.get("/api/plans")
    def api_plans_list() -> dict[str, Any]:
        return {"plans": plan_store.list_objectives()}

    @app.post("/api/plans")
    def api_plans_create(body: PlanCreateRequest) -> dict[str, Any]:
        if body.preset == "nutrients" or (body.plan is None and body.preset is None):
            plan_dict = build_nutrients_demo_plan()
        elif body.preset == "live_wikipedia":
            plan_dict = build_live_wikipedia_mission_plan()
        elif body.plan is not None:
            plan_dict = body.plan
        else:
            raise HTTPException(status_code=400, detail="Preset desconhecido ou plano ausente")
        obj_id = plan_store.create_plan_from_dict(plan_dict)
        return {"objective_id": obj_id, "snapshot": plan_store.get_plan_snapshot(obj_id)}

    @app.get("/api/plans/{objective_id}")
    def api_plan_get(objective_id: str, memory_window: int = 30) -> dict[str, Any]:
        safe_id = _validate_segment(objective_id, "objective_id")
        try:
            return plan_store.get_plan_snapshot(safe_id, memory_window=memory_window)
        except KeyError:
            raise HTTPException(status_code=404, detail="Plano não encontrado")

    @app.delete("/api/plans/{objective_id}")
    def api_plan_delete(objective_id: str) -> dict[str, Any]:
        safe_id = _validate_segment(objective_id, "objective_id")
        deleted = plan_store.delete_objective(safe_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Plano não encontrado")
        return {"deleted": True, "objective_id": safe_id}

    @app.get("/api/browser/capabilities")
    def api_browser_capabilities() -> dict[str, Any]:
        return detect_browser_capabilities()

    @app.post("/api/plans/{objective_id}/run")
    def api_plan_run(objective_id: str, body: PlanRunRequest) -> dict[str, Any]:
        safe_id = _validate_segment(objective_id, "objective_id")
        try:
            plan_store.get_plan_snapshot(safe_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Plano não encontrado")

        try:
            validate_browser_config(
                nav_tech=body.nav_tech,
                browser=body.browser,
                headless=body.headless,
                legacy_adapter=body.adapter,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        active = next((j for j in plan_jobs.values() if j["objective_id"] == safe_id and j["status"] == "running"), None)
        if active:
            raise HTTPException(status_code=409, detail=f"Plano já em execução ({active['job_id']})")

        job_id = uuid.uuid4().hex[:10]
        stop_ev = threading.Event()
        job_state: dict[str, Any] = {
            "job_id": job_id,
            "objective_id": safe_id,
            "status": "running",
            "stop_event": stop_ev,
            "events": [],
        }
        plan_jobs[job_id] = job_state

        def _worker() -> None:
            adapter = create_browser_adapter(
                nav_tech=body.nav_tech,
                browser=body.browser,
                headless=body.headless,
                keep_open=body.keep_browser_open,
                legacy_adapter=body.adapter,
            )
            try:
                engine = load_text_engine(root, candidate_id=body.candidate_id) if body.engine == "laya_onnx" else DeterministicSimEngine()
                runner = AgentRunner(
                    store=plan_store,
                    engine=engine,
                    adapter=adapter,
                    memory_window=body.memory_window,
                    max_iterations=body.max_iterations,
                )
                res = runner.run(
                    safe_id,
                    stop_event=stop_ev,
                    on_event=lambda ev: job_state["events"].append(ev),
                )
                job_state["status"] = res["status"]
            except Exception as exc:
                job_state["status"] = "error"
                job_state["events"].append({"type": "error", "message": str(exc)})
            finally:
                adapter.close()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "objective_id": safe_id}

    @app.post("/api/plans/{objective_id}/stop")
    def api_plan_stop(objective_id: str) -> dict[str, Any]:
        safe_id = _validate_segment(objective_id, "objective_id")
        stopped = False
        for j in plan_jobs.values():
            if j["objective_id"] == safe_id and j["status"] == "running":
                j["stop_event"].set()
                stopped = True
        return {"stopped": stopped, "objective_id": safe_id}

    @app.get("/api/plans/events/{job_id}")
    async def api_plan_events(job_id: str) -> StreamingResponse:
        job = plan_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job de plano não encontrado")

        async def _stream():
            cursor = 0
            while True:
                while cursor < len(job["events"]):
                    ev = job["events"][cursor]
                    cursor += 1
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if job["status"] != "running" and cursor >= len(job["events"]):
                    break
                await asyncio.sleep(0.2)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    # --- Phase 4: Cloud LLM Protocol, MCP Server & Vision Set-of-Mark ---
    mcp_srv = LEBCAMCPServer(root)
    vision_adapter = DesktopVisionAdapter()

    @app.get("/api/llm/protocol")
    def api_llm_protocol() -> dict[str, Any]:
        return {
            "system2_prompt": LEBCA_SYSTEM2_PROMPT,
            "providers": ["openai", "anthropic", "gemini", "ollama", "lmstudio"],
            "debug_providers": ["local_template"],
        }

    @app.post("/api/llm/plan")
    def api_llm_plan(body: LLMPlanRequest) -> dict[str, Any]:
        try:
            gen = generate_plan_with_llm(
                user_prompt=body.prompt,
                provider=body.provider,
                api_key=body.api_key,
                model=body.model,
                base_url=body.base_url,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        obj_id: str | None = None
        snapshot: dict[str, Any] | None = None
        if body.auto_save:
            obj_id = plan_store.create_plan_from_dict(gen["plan"])
            snapshot = plan_store.get_plan_snapshot(obj_id)
        return {
            "provider": gen["provider"],
            "model": gen["model"],
            "plan": gen["plan"],
            "objective_id": obj_id,
            "snapshot": snapshot,
        }

    @app.post("/mcp")
    def api_mcp_rpc(payload: dict[str, Any]) -> dict[str, Any]:
        resp = mcp_srv.handle_request(payload)
        return resp if resp is not None else {"jsonrpc": "2.0", "ok": True}

    @app.get("/api/mcp/config")
    def api_mcp_config() -> dict[str, Any]:
        return {
            "tools": MCP_TOOLS,
            "configs": generate_mcp_client_configs(root),
        }

    @app.get("/api/vision/snapshot")
    def api_vision_snapshot(real: bool = False) -> dict[str, Any]:
        obs = vision_adapter.capture(prefer_real=real)
        return obs.to_dict()

    @app.post("/api/vision/decide")
    def api_vision_decide(body: VisionDecideRequest) -> dict[str, Any]:
        import base64
        import io
        from PIL import Image

        obs = vision_adapter.capture(prefer_real=False)
        criteria = {f"[{el.id}] {el.label}": f"{el.role} at ({el.center[0]},{el.center[1]})" for el in obs.elements}

        if body.engine == "laya_vision_onnx":
            try:
                eng = load_active_vision_engine(root)
                img = Image.open(io.BytesIO(base64.b64decode(obs.image_png_b64)))
                out = eng.decide_choice_image(img, f"Set-of-Mark UI with {len(obs.elements)} elements", body.instructions, criteria)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        else:
            out = DeterministicSimEngine().decide_choice(
                f"substep_label='acessar wikipedia' elements={list(criteria.keys())}",
                body.instructions,
                criteria,
            )
            # Map simulated choice cleanly to matching SoM box
            match = next((k for k in criteria if "wikipedia" in k.lower()), list(criteria.keys())[0])
            out.chosen = match

        chosen_el = next((e for e in obs.elements if f"[{e.id}]" in out.chosen), obs.elements[0])
        return {
            "chosen": out.chosen,
            "element": chosen_el.to_dict(),
            "confidence": out.confidence,
            "latency_ms": out.latency_ms,
            "engine": out.engine_name,
            "observation": obs.to_dict(),
        }

    @app.post("/api/vision/export-pptx")
    def api_vision_export_pptx(body: ExportPptxRequest) -> Response:
        try:
            pptx_bytes = build_frames_pptx([f.model_dump() for f in body.frames], deck_title=body.title)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return Response(
            content=pptx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            headers={"Content-Disposition": 'attachment; filename="lebca_captura.pptx"'},
        )

    return app
