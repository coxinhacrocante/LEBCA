"""Local System 1 benchmark runner: sequential latency, batch parallelism, memory, and human baselines."""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw

from .catalog import Candidate
from .hardware import HardwareProfile

HUMAN_BASELINES_MS: dict[str, tuple[float, str]] = {
    "realtime_target_ms": (50.0, "Meta Tempo Real (<50 ms)"),
    "human_visual_reaction_ms": (250.0, "Reflexo Visual Humano (~250 ms)"),
    "cloud_system1_api_ms": (250.0, "API Nuvem System 1 (~250 ms)"),
    "human_ui_click_ms": (650.0, "Clique Guiado Humano UI (~650 ms)"),
    "human_sustained_browsing_ms": (1000.0, "Navegacao Humana Sustentada (~1000 ms)"),
}

DEFAULT_TEXT_STATE = (
    "[LEBCA_PLAN] objective='Pesquisar macronutrientes em abas' step='Carboidratos' "
    "micro='pesquisar_wikipedia' history=['OPEN_TAB','GOTO google.com','TYPE Carboidratos'] "
    "[DOM] [1] Input#search [2] Button#Buscar [3] Link:Carboidratos_Wikipedia "
    "[4] Link:Nutricao_Portal [5] Button#Proxima_Aba [6] Button#Salvar_Texto"
)


@dataclass
class BatchMetric:
    """Latency and throughput statistics for a given batch size."""

    batch_size: int
    runs: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    ms_per_decision: float
    decisions_per_sec: float
    speedup_vs_b1: float
    raw_output_sample: list[float] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """Complete benchmark record for one candidate."""

    candidate_id: str
    model_name: str
    precision: str
    format: str
    device: str
    vision: bool
    engine: str
    status: str  # "ok" | "skipped_missing_runtime" | "failed"
    error: str | None = None
    download_size_mb: float = 0.0
    load_time_s: float = 0.0
    peak_ram_mb: float = 0.0
    peak_vram_mb: float = 0.0
    seq_p50_ms: float = 0.0
    seq_p95_ms: float = 0.0
    seq_decisions_per_sec: float = 0.0
    max_decisions_per_sec: float = 0.0
    best_batch_size: int = 1
    vs_human_click_ratio: float = 0.0
    batches: list[BatchMetric] = field(default_factory=list)
    raw_sanity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _current_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _make_mock_ui_image(size: int = 224) -> Image.Image:
    img = Image.new("RGB", (size, size), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 16, size - 12, 48], fill=(255, 255, 255), outline=(40, 90, 200), width=2)
    draw.text((20, 26), "Search: Carboidratos", fill=(20, 20, 20))
    draw.rectangle([12, 64, 108, 104], fill=(35, 110, 220))
    draw.text((24, 78), "Wikipedia", fill=(255, 255, 255))
    draw.rectangle([116, 64, size - 12, 104], fill=(40, 160, 90))
    draw.text((130, 78), "Save Text", fill=(255, 255, 255))
    return img


def _build_text_tokens(model_dir: Path, batch_size: int, seq_len: int = 96) -> tuple[np.ndarray, np.ndarray, str]:
    tok_candidates = [model_dir / "tokenizer.json", model_dir / "tokenizer" / "tokenizer.json"]
    tok_path = next((p for p in tok_candidates if p.exists()), None)
    if tok_path is not None:
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_path))
            if hasattr(tok, "compile"):
                tok = tok.compile()
            enc = tok.encode(DEFAULT_TEXT_STATE)
            ids = enc.ids[:seq_len]
            if len(ids) < seq_len:
                ids = ids + [0] * (seq_len - len(ids))
            mask = [1 if i < len(enc.ids[:seq_len]) else 0 for i in range(seq_len)]
            arr_ids = np.tile(np.array([ids], dtype=np.int64), (batch_size, 1))
            arr_mask = np.tile(np.array([mask], dtype=np.int64), (batch_size, 1))
            return arr_ids, arr_mask, f"tokenizers:{tok_path.name}"
        except Exception:
            pass

    arr_ids = np.tile(np.arange(101, 101 + seq_len, dtype=np.int64), (batch_size, 1))
    arr_mask = np.ones((batch_size, seq_len), dtype=np.int64)
    return arr_ids, arr_mask, "synthetic_token_ids"


def _compute_batch_stats(batch_size: int, latencies_ms: list[float], b1_throughput: float | None, sample_out: list[float]) -> BatchMetric:
    arr = np.array(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))
    ms_per_dec = p50 / batch_size
    dec_per_sec = (batch_size / (p50 / 1000.0)) if p50 > 0 else 0.0
    speedup = (dec_per_sec / b1_throughput) if (b1_throughput and b1_throughput > 0) else 1.0
    return BatchMetric(
        batch_size=batch_size,
        runs=len(latencies_ms),
        p50_ms=round(p50, 3),
        p95_ms=round(p95, 3),
        p99_ms=round(p99, 3),
        mean_ms=round(mean, 3),
        ms_per_decision=round(ms_per_dec, 3),
        decisions_per_sec=round(dec_per_sec, 2),
        speedup_vs_b1=round(speedup, 2),
        raw_output_sample=sample_out[:6],
    )


def _resolve_onnx_shape(
    inp_shape: list[Any],
    batch_size: int,
    seq_len: int,
    image_size: int,
) -> list[int]:
    resolved: list[int] = []
    for idx, d in enumerate(inp_shape):
        if isinstance(d, int) and d > 0:
            resolved.append(d)
            continue
        ds = str(d).lower() if d is not None else ""
        if idx == 0 or "batch" in ds:
            resolved.append(batch_size)
        elif "seq" in ds or "len" in ds or "token" in ds:
            resolved.append(seq_len)
        elif any(k in ds for k in ("opt", "choice", "marker", "cand", "prefix", "num", "act")):
            resolved.append(4)
        elif "height" in ds or ds == "h":
            resolved.append(image_size)
        elif "width" in ds or ds == "w":
            resolved.append(image_size)
        elif "channel" in ds or ds == "c":
            resolved.append(3)
        else:
            resolved.append(4)
    return resolved


def _cast_for_onnx(arr: np.ndarray, onnx_type: str) -> np.ndarray:
    t = onnx_type.lower()
    if "bool" in t:
        return arr.astype(bool)
    if "int32" in t:
        return arr.astype(np.int32)
    if "int64" in t:
        return arr.astype(np.int64)
    if "float16" in t:
        return arr.astype(np.float16)
    return arr.astype(np.float32)


def _onnx_schema(session: Any) -> dict[str, list[dict[str, Any]]]:
    return {
        "inputs": [{"name": i.name, "shape": list(i.shape), "type": str(i.type)} for i in session.get_inputs()],
        "outputs": [{"name": o.name, "shape": list(o.shape), "type": str(o.type)} for o in session.get_outputs()],
    }


def _prepare_onnx_feed(
    session: Any,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    extra_tensors: dict[str, np.ndarray] | None = None,
    image_size: int = 224,
) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    batch_size, seq_len = input_ids.shape
    extra = extra_tensors or {}
    vis_embed = extra.get("__vision_embed__")

    for inp in session.get_inputs():
        name = inp.name
        lname = name.lower()
        otype = str(inp.type)

        if name in extra:
            feed[name] = _cast_for_onnx(extra[name], otype)
            continue

        if vis_embed is not None and any(k in lname for k in ("vision", "image_embed", "image_hidden", "img_feat", "visual", "pixel_feat")):
            if vis_embed.shape[0] != batch_size and len(vis_embed.shape) >= 1 and vis_embed.shape[0] == 1:
                vis_embed = np.repeat(vis_embed, batch_size, axis=0)
            feed[name] = _cast_for_onnx(vis_embed, otype)
            continue

        shape = _resolve_onnx_shape(list(inp.shape), batch_size, seq_len, image_size)

        if "input_ids" in lname or lname == "ids":
            feed[name] = _cast_for_onnx(input_ids, otype)
        elif "attention_mask" in lname or "mask" in lname:
            if len(shape) == 2 and shape[1] == seq_len and "opt" not in lname and "marker" not in lname and "pixel" not in lname:
                feed[name] = _cast_for_onnx(attention_mask, otype)
            else:
                feed[name] = _cast_for_onnx(np.ones(shape, dtype=np.int64), otype)
        elif "token_type" in lname:
            feed[name] = _cast_for_onnx(np.zeros_like(input_ids, dtype=np.int64), otype)
        elif "option_span" in lname:
            span = np.array([1, min(9, max(2, seq_len - 1))], dtype=np.int64)
            feed[name] = _cast_for_onnx(np.broadcast_to(span, shape).copy(), otype)
        elif any(k in lname for k in ("marker", "option_pos", "pos_idx", "indices")):
            base = np.array([min(1 + i * 2, max(1, seq_len - 1)) for i in range(shape[-1])], dtype=np.int64)
            arr = np.broadcast_to(base, shape).copy()
            feed[name] = _cast_for_onnx(arr, otype)
        elif "pixel" in lname or "image" in lname:
            if len(shape) == 5:
                b_d, t_d, c, h, w = shape[0], shape[1], shape[2], shape[3], shape[4]
                img = _make_mock_ui_image(max(h, w))
                arr = np.asarray(img.resize((w, h)), dtype=np.float32).transpose(2, 0, 1) / 255.0
                feed[name] = _cast_for_onnx(np.tile(arr[None, None, ...], (b_d, t_d, 1, 1, 1)), otype)
            else:
                c, h, w = (3, image_size, image_size)
                if len(shape) == 4 and shape[1] in (1, 3):
                    c, h, w = shape[1], shape[2], shape[3]
                elif len(shape) == 4 and shape[3] in (1, 3):
                    h, w, c = shape[1], shape[2], shape[3]
                img = _make_mock_ui_image(max(h, w))
                if len(shape) == 4 and shape[3] in (1, 3):
                    arr = np.asarray(img.resize((w, h)), dtype=np.float32) / 255.0
                else:
                    arr = np.asarray(img.resize((w, h)), dtype=np.float32).transpose(2, 0, 1) / 255.0
                feed[name] = _cast_for_onnx(np.tile(arr[None, ...], (batch_size, 1, 1, 1)), otype)
        elif "float" in otype.lower():
            feed[name] = _cast_for_onnx(np.zeros(shape, dtype=np.float32), otype)
        else:
            feed[name] = _cast_for_onnx(np.zeros(shape, dtype=np.int64), otype)
    return feed


def _extract_sample_floats(outputs: Any) -> list[float]:
    try:
        first = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        arr = np.asarray(first, dtype=np.float32).ravel()
        return [round(float(x), 4) for x in arr[:6]]
    except Exception:
        return []


def _select_ort_providers(ort: Any, device: str) -> list[str]:
    avail = ort.get_available_providers()
    if device == "gpu":
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "ROCMExecutionProvider") if p in avail]
        if providers:
            return providers
    return ["CPUExecutionProvider"]


def _benchmark_onnx_laya(
    candidate: Candidate,
    model_dir: Path,
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    download_size_mb: float,
) -> BenchmarkResult:
    import onnxruntime as ort

    onnx_path = model_dir / candidate.onnx_file if candidate.onnx_file else None
    if onnx_path is None or not onnx_path.exists():
        found = list(model_dir.rglob("*.onnx"))
        if not found:
            return BenchmarkResult(
                candidate_id=candidate.candidate_id,
                model_name=candidate.model_name,
                precision=candidate.precision,
                format=candidate.format,
                device=candidate.device,
                vision=candidate.vision,
                engine=candidate.engine,
                status="failed",
                error="Arquivo .onnx nao encontrado apos download",
                download_size_mb=download_size_mb,
            )
        onnx_path = found[0]

    providers = _select_ort_providers(ort, candidate.device)
    rss_before = _current_rss_mb()
    t0 = time.perf_counter()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    load_s = round(time.perf_counter() - t0, 3)
    schema = _onnx_schema(session)

    peak_ram = max(_current_rss_mb(), rss_before)
    batch_metrics: list[BatchMetric] = []
    b1_tps: float | None = None
    tokenizer_source = "unknown"
    last_error: str | None = None

    for b in batch_sizes:
        try:
            ids, mask, tokenizer_source = _build_text_tokens(model_dir, b)
            feed = _prepare_onnx_feed(session, ids, mask)

            for _ in range(warmup):
                session.run(None, feed)

            latencies: list[float] = []
            sample: list[float] = []
            for _ in range(runs):
                t_start = time.perf_counter()
                out = session.run(None, feed)
                latencies.append((time.perf_counter() - t_start) * 1000.0)
                if not sample:
                    sample = _extract_sample_floats(out)
                peak_ram = max(peak_ram, _current_rss_mb())

            bm = _compute_batch_stats(b, latencies, b1_tps, sample)
            if b == 1:
                b1_tps = bm.decisions_per_sec
            batch_metrics.append(bm)
        except Exception as exc:
            last_error = f"Batch {b} falhou: {exc} | schema={schema['inputs']}"
            break

    del session
    gc.collect()

    if not batch_metrics:
        return BenchmarkResult(
            candidate_id=candidate.candidate_id,
            model_name=candidate.model_name,
            precision=candidate.precision,
            format=candidate.format,
            device=candidate.device,
            vision=candidate.vision,
            engine=candidate.engine,
            status="failed",
            error=last_error or "Nenhum batch completado",
            download_size_mb=download_size_mb,
            load_time_s=load_s,
            peak_ram_mb=peak_ram,
            raw_sanity={"schema": schema},
        )

    seq = batch_metrics[0]
    best_b = max(batch_metrics, key=lambda x: x.decisions_per_sec)
    human_click = HUMAN_BASELINES_MS["human_ui_click_ms"][0]
    ratio = round(human_click / seq.p50_ms, 2) if seq.p50_ms > 0 else 0.0

    return BenchmarkResult(
        candidate_id=candidate.candidate_id,
        model_name=candidate.model_name,
        precision=candidate.precision,
        format=candidate.format,
        device=candidate.device,
        vision=candidate.vision,
        engine=candidate.engine,
        status="ok",
        error=last_error,
        download_size_mb=download_size_mb,
        load_time_s=load_s,
        peak_ram_mb=round(peak_ram, 2),
        peak_vram_mb=0.0,
        seq_p50_ms=seq.p50_ms,
        seq_p95_ms=seq.p95_ms,
        seq_decisions_per_sec=seq.decisions_per_sec,
        max_decisions_per_sec=best_b.decisions_per_sec,
        best_batch_size=best_b.batch_size,
        vs_human_click_ratio=ratio,
        batches=batch_metrics,
        raw_sanity={
            "providers": providers,
            "tokenizer": tokenizer_source,
            "schema": schema,
            "sample_logits": seq.raw_output_sample,
        },
    )


def _benchmark_onnx_laya_vision(
    candidate: Candidate,
    model_dir: Path,
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    download_size_mb: float,
) -> BenchmarkResult:
    import onnxruntime as ort

    vision_path = next(iter(model_dir.rglob("vision.onnx")), None)
    head_path = next(iter(model_dir.rglob("text_head.onnx")), None)
    if vision_path is None or head_path is None:
        return _benchmark_onnx_laya(candidate, model_dir, batch_sizes, warmup, runs, download_size_mb)

    image_size = 512
    cfg_path = next(iter(model_dir.rglob("vlm_agent_config.json")), None)
    if cfg_path and cfg_path.exists():
        try:
            image_size = int(json.loads(cfg_path.read_text(encoding="utf-8")).get("image_size", 512))
        except Exception:
            pass

    providers = _select_ort_providers(ort, candidate.device)
    rss_before = _current_rss_mb()
    t0 = time.perf_counter()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    vision_sess = ort.InferenceSession(str(vision_path), sess_options=sess_opts, providers=providers)
    head_sess = ort.InferenceSession(str(head_path), sess_options=sess_opts, providers=providers)
    load_s = round(time.perf_counter() - t0, 3)

    v_schema = _onnx_schema(vision_sess)
    h_schema = _onnx_schema(head_sess)
    peak_ram = max(_current_rss_mb(), rss_before)
    batch_metrics: list[BatchMetric] = []
    b1_tps: float | None = None
    last_error: str | None = None
    vision_ms_sample = 0.0
    head_ms_sample = 0.0

    for b in batch_sizes:
        try:
            ids, mask, _ = _build_text_tokens(model_dir, b)
            v_feed = _prepare_onnx_feed(vision_sess, ids, mask, image_size=image_size)

            for _ in range(warmup):
                v_out = vision_sess.run(None, v_feed)
                h_feed = _prepare_onnx_feed(head_sess, ids, mask, extra_tensors={"__vision_embed__": v_out[0]}, image_size=image_size)
                head_sess.run(None, h_feed)

            latencies: list[float] = []
            sample: list[float] = []
            for _ in range(runs):
                t_v = time.perf_counter()
                v_out = vision_sess.run(None, v_feed)
                t_h = time.perf_counter()
                h_feed = _prepare_onnx_feed(head_sess, ids, mask, extra_tensors={"__vision_embed__": v_out[0]}, image_size=image_size)
                h_out = head_sess.run(None, h_feed)
                t_end = time.perf_counter()
                latencies.append((t_end - t_v) * 1000.0)
                if vision_ms_sample == 0.0:
                    vision_ms_sample = round((t_h - t_v) * 1000.0, 2)
                    head_ms_sample = round((t_end - t_h) * 1000.0, 2)
                if not sample:
                    sample = _extract_sample_floats(h_out)
                peak_ram = max(peak_ram, _current_rss_mb())

            bm = _compute_batch_stats(b, latencies, b1_tps, sample)
            if b == 1:
                b1_tps = bm.decisions_per_sec
            batch_metrics.append(bm)
        except Exception as exc:
            last_error = f"Batch {b} falhou: {exc} | v_in={v_schema['inputs']} | h_in={h_schema['inputs']}"
            break

    del vision_sess
    del head_sess
    gc.collect()

    if not batch_metrics:
        return BenchmarkResult(
            candidate_id=candidate.candidate_id,
            model_name=candidate.model_name,
            precision=candidate.precision,
            format=candidate.format,
            device=candidate.device,
            vision=candidate.vision,
            engine=candidate.engine,
            status="failed",
            error=last_error or "Nenhum batch completado",
            download_size_mb=download_size_mb,
            load_time_s=load_s,
            peak_ram_mb=peak_ram,
            raw_sanity={"vision_schema": v_schema, "head_schema": h_schema},
        )

    seq = batch_metrics[0]
    best_b = max(batch_metrics, key=lambda x: x.decisions_per_sec)
    human_click = HUMAN_BASELINES_MS["human_ui_click_ms"][0]
    ratio = round(human_click / seq.p50_ms, 2) if seq.p50_ms > 0 else 0.0

    return BenchmarkResult(
        candidate_id=candidate.candidate_id,
        model_name=candidate.model_name,
        precision=candidate.precision,
        format=candidate.format,
        device=candidate.device,
        vision=candidate.vision,
        engine=candidate.engine,
        status="ok",
        error=last_error,
        download_size_mb=download_size_mb,
        load_time_s=load_s,
        peak_ram_mb=round(peak_ram, 2),
        peak_vram_mb=0.0,
        seq_p50_ms=seq.p50_ms,
        seq_p95_ms=seq.p95_ms,
        seq_decisions_per_sec=seq.decisions_per_sec,
        max_decisions_per_sec=best_b.decisions_per_sec,
        best_batch_size=best_b.batch_size,
        vs_human_click_ratio=ratio,
        batches=batch_metrics,
        raw_sanity={
            "providers": providers,
            "image_size": image_size,
            "vision_ms_sample": vision_ms_sample,
            "head_ms_sample": head_ms_sample,
            "vision_schema": v_schema,
            "head_schema": h_schema,
            "sample_logits": seq.raw_output_sample,
        },
    )


def _benchmark_pytorch_laya(
    candidate: Candidate,
    model_dir: Path,
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    download_size_mb: float,
) -> BenchmarkResult:
    import laya
    import torch

    rss_before = _current_rss_mb()
    t0 = time.perf_counter()
    if candidate.vision:
        agent = laya.load_vlm(str(model_dir))
        state: dict[str, Any] = {"image": _make_mock_ui_image(224), "note": DEFAULT_TEXT_STATE}
    else:
        agent = laya.load(str(model_dir))
        state = {"text": DEFAULT_TEXT_STATE}
    load_s = round(time.perf_counter() - t0, 3)

    questions = {
        "action": {
            "type": "choice",
            "instructions": "Select the next UI action for the current step",
            "criteria": ["click_wikipedia", "type_search", "scroll_down", "save_text", "open_tab"],
        },
        "step_done": {
            "type": "noul",
            "instructions": "Is the current micro-instruction complete?",
        },
    }

    peak_ram = max(_current_rss_mb(), rss_before)
    peak_vram = 0.0
    if candidate.device == "gpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    batch_metrics: list[BatchMetric] = []
    b1_tps: float | None = None
    sample_out: list[float] = []
    raw_answers: dict[str, Any] = {}

    for b in batch_sizes:
        # Laya evaluates typed questions on a state; batching simulates B repeated/parallel checks
        for _ in range(warmup):
            agent.predict(state, questions)

        latencies: list[float] = []
        for _ in range(runs):
            t_start = time.perf_counter()
            res = None
            for _i in range(b):
                res = agent.predict(state, questions)
            latencies.append((time.perf_counter() - t_start) * 1000.0)
            if not raw_answers and isinstance(res, dict):
                raw_answers = res.get("answers", res)
            peak_ram = max(peak_ram, _current_rss_mb())
            if candidate.device == "gpu" and torch.cuda.is_available():
                peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2))

        bm = _compute_batch_stats(b, latencies, b1_tps, sample_out)
        if b == 1:
            b1_tps = bm.decisions_per_sec
        batch_metrics.append(bm)

    del agent
    gc.collect()

    seq = batch_metrics[0]
    best_b = max(batch_metrics, key=lambda x: x.decisions_per_sec)
    human_click = HUMAN_BASELINES_MS["human_ui_click_ms"][0]
    ratio = round(human_click / seq.p50_ms, 2) if seq.p50_ms > 0 else 0.0

    return BenchmarkResult(
        candidate_id=candidate.candidate_id,
        model_name=candidate.model_name,
        precision=candidate.precision,
        format=candidate.format,
        device=candidate.device,
        vision=candidate.vision,
        engine=candidate.engine,
        status="ok",
        download_size_mb=download_size_mb,
        load_time_s=load_s,
        peak_ram_mb=peak_ram,
        peak_vram_mb=peak_vram,
        seq_p50_ms=seq.p50_ms,
        seq_p95_ms=seq.p95_ms,
        seq_decisions_per_sec=seq.decisions_per_sec,
        max_decisions_per_sec=best_b.decisions_per_sec,
        best_batch_size=best_b.batch_size,
        vs_human_click_ratio=ratio,
        batches=batch_metrics,
        raw_sanity={"answers": raw_answers},
    )


def run_candidate_benchmark(
    candidate: Candidate,
    hw: HardwareProfile,
    model_dir: Path,
    download_size_mb: float,
    batch_sizes: list[int] | None = None,
    warmup: int = 2,
    runs: int = 10,
) -> BenchmarkResult:
    """Run benchmark for one downloaded candidate with safe runtime & error handling."""
    batches = batch_sizes or [1, 2, 4, 8]
    if 1 not in batches:
        batches = [1] + batches

    if not candidate.runnable_now:
        missing = [w for w in candidate.warnings if w.startswith("Runtime pendente:")]
        return BenchmarkResult(
            candidate_id=candidate.candidate_id,
            model_name=candidate.model_name,
            precision=candidate.precision,
            format=candidate.format,
            device=candidate.device,
            vision=candidate.vision,
            engine=candidate.engine,
            status="skipped_missing_runtime",
            error=missing[0] if missing else "Runtime necessário indisponível neste ambiente",
            download_size_mb=download_size_mb,
        )

    try:
        if candidate.engine == "onnx_laya":
            return _benchmark_onnx_laya(candidate, model_dir, batches, warmup, runs, download_size_mb)
        if candidate.engine == "onnx_laya_vision":
            return _benchmark_onnx_laya_vision(candidate, model_dir, batches, warmup, runs, download_size_mb)
        if candidate.engine in ("pytorch_laya", "pytorch_laya_vision"):
            return _benchmark_pytorch_laya(candidate, model_dir, batches, warmup, runs, download_size_mb)
        return BenchmarkResult(
            candidate_id=candidate.candidate_id,
            model_name=candidate.model_name,
            precision=candidate.precision,
            format=candidate.format,
            device=candidate.device,
            vision=candidate.vision,
            engine=candidate.engine,
            status="skipped_missing_runtime",
            error=f"Engine '{candidate.engine}' requer runtime externo dedicado",
            download_size_mb=download_size_mb,
        )
    except Exception as exc:
        return BenchmarkResult(
            candidate_id=candidate.candidate_id,
            model_name=candidate.model_name,
            precision=candidate.precision,
            format=candidate.format,
            device=candidate.device,
            vision=candidate.vision,
            engine=candidate.engine,
            status="failed",
            error=str(exc),
            download_size_mb=download_size_mb,
        )


def save_benchmark_run(
    results: list[BenchmarkResult],
    hw: HardwareProfile,
    output_dir: Path,
) -> Path:
    """Persist benchmark results and hardware snapshot to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": hw.to_dict(),
        "human_baselines_ms": {k: {"ms": v[0], "label": v[1]} for k, v in HUMAN_BASELINES_MS.items()},
        "results": [r.to_dict() for r in results],
    }
    out_file = output_dir / "benchmark_results.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_file
