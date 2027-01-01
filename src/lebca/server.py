"""FastAPI backend for the LEBCA Desktop UI."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .benchmark import BatchMetric, BenchmarkResult, run_candidate_benchmark, save_benchmark_run
from .catalog import Candidate, expand_and_filter_candidates, load_catalog
from .charts import generate_charts_and_report
from .downloader import delete_candidate_cache, download_candidate, list_cached_candidates
from .hardware import HardwareProfile, detect_hardware, simulate_hardware
from .selector import apply_selection_and_cleanup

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
        return {
            "hostname": socket.gethostname(),
            "ram_total_mb": round(mem.total / (1024 * 1024), 1),
            "ram_used_mb": round((mem.total - mem.available) / (1024 * 1024), 1),
            "ram_percent": mem.percent,
            "cpu_percent": psutil.cpu_percent(interval=None),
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

    return app
