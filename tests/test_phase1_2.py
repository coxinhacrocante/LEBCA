"""Automated tests for LEBCA Phase 1 + Phase 2 (hardware, catalog, charts, selector)."""

from __future__ import annotations

import json
from pathlib import Path

from lebca.benchmark import BatchMetric, BenchmarkResult, save_benchmark_run
from lebca.catalog import expand_and_filter_candidates, load_catalog
from lebca.charts import generate_charts_and_report
from lebca.downloader import delete_candidate_cache, get_dir_size_mb
from lebca.hardware import detect_hardware, simulate_hardware
from lebca.selector import apply_selection_and_cleanup, rank_results


def test_real_hardware_detection_and_safe_probe() -> None:
    hw = detect_hardware(probe=True)
    assert hw.ram_total_mb > 0
    assert hw.cpu_threads_logical >= 1
    assert "onnxruntime" in hw.runtimes
    assert "torch" in hw.runtimes


def test_cartesian_expansion_and_pruning_across_tiers() -> None:
    catalog = load_catalog("data/models_catalog.json")
    base_hw = detect_hardware(probe=False)

    # 1. Legacy 3 GB RAM, no GPU, no AVX2 (antix1-like)
    legacy_hw = simulate_hardware(base_hw, ram_gb=2.9, vram_gb=0.0, avx2=False)
    viable_leg, rejected_leg = expand_and_filter_candidates(catalog, legacy_hw, commercial_only=False)
    viable_leg_ids = {c.candidate_id for c in viable_leg}
    rejected_leg_ids = {c.candidate_id for c in rejected_leg}

    assert "laya-multilingual__int8__onnx__cpu__vis0" in viable_leg_ids
    assert "browser-laya-onnx__int8__onnx__cpu__vis0" in viable_leg_ids
    assert "cloudflare-clef-flash__q4_k_m__gguf__cpu__vis1" in rejected_leg_ids
    assert "laya-en-large__fp16__onnx__gpu__vis0" in rejected_leg_ids

    # 2. Mid-range Windows PC (24 GB RAM, 4 GB VRAM RX 580, AVX2)
    win_hw = simulate_hardware(base_hw, ram_gb=24.0, vram_gb=4.0, gpu_name="AMD Radeon RX 580", avx2=True)
    viable_win, rejected_win = expand_and_filter_candidates(catalog, win_hw, commercial_only=False)
    viable_win_ids = {c.candidate_id for c in viable_win}
    rejected_win_ids = {c.candidate_id for c in rejected_win}

    assert "laya-en-large__fp16__onnx__gpu__vis0" in viable_win_ids
    assert "laya-vision-modernvbert-250m__bf16__safetensors__gpu__vis1" in viable_win_ids
    assert "cloudflare-clef__bf16__safetensors__gpu__vis1" in rejected_win_ids

    # 3. Commercial filter excludes CC-BY-NC-SA-4.0 vision models
    viable_comm, _ = expand_and_filter_candidates(catalog, win_hw, commercial_only=True)
    assert all(c.commercial_ok for c in viable_comm)


def test_charts_and_report_generation(tmp_path: Path) -> None:
    hw = detect_hardware(probe=False)
    res_text = BenchmarkResult(
        candidate_id="laya-multilingual__int8__onnx__cpu__vis0",
        model_name="Laya Multilingual",
        precision="INT8",
        format="onnx",
        device="cpu",
        vision=False,
        engine="onnx_laya",
        status="ok",
        download_size_mb=343.4,
        load_time_s=1.2,
        peak_ram_mb=512.0,
        seq_p50_ms=210.0,
        seq_p95_ms=245.0,
        seq_decisions_per_sec=4.76,
        max_decisions_per_sec=11.4,
        best_batch_size=4,
        vs_human_click_ratio=3.1,
        batches=[
            BatchMetric(1, 5, 210.0, 245.0, 250.0, 212.0, 210.0, 4.76, 1.0),
            BatchMetric(2, 5, 260.0, 290.0, 295.0, 262.0, 130.0, 7.69, 1.62),
            BatchMetric(4, 5, 350.0, 390.0, 395.0, 355.0, 87.5, 11.43, 2.40),
        ],
    )
    res_vis = BenchmarkResult(
        candidate_id="laya-vision-201m__bf16__safetensors__gpu__vis1",
        model_name="Laya Vision 201M",
        precision="BF16",
        format="safetensors",
        device="gpu",
        vision=True,
        engine="pytorch_laya_vision",
        status="ok",
        download_size_mb=767.4,
        load_time_s=2.4,
        peak_ram_mb=950.0,
        peak_vram_mb=920.0,
        seq_p50_ms=42.0,
        seq_p95_ms=55.0,
        seq_decisions_per_sec=23.81,
        max_decisions_per_sec=52.0,
        best_batch_size=4,
        vs_human_click_ratio=15.48,
        batches=[
            BatchMetric(1, 5, 42.0, 55.0, 58.0, 43.0, 42.0, 23.81, 1.0),
            BatchMetric(2, 5, 58.0, 70.0, 72.0, 59.0, 29.0, 34.48, 1.45),
            BatchMetric(4, 5, 76.9, 90.0, 95.0, 78.0, 19.2, 52.0, 2.18),
        ],
    )

    out_dir = tmp_path / "reports" / "test_run"
    json_path = save_benchmark_run([res_text, res_vis], hw, out_dir)
    assert json_path.exists()

    artifacts = generate_charts_and_report([res_text, res_vis], out_dir)
    for key in ("chart_latency", "chart_batching", "chart_memory", "summary_md"):
        assert artifacts[key].exists()
        assert artifacts[key].stat().st_size > 0


def test_selector_and_cache_cleanup(tmp_path: Path) -> None:
    cache_dir = tmp_path / "models_cache"
    for cid, kb in [
        ("win_text", 200),
        ("lose_text", 500),
        ("win_vis", 300),
        ("lose_vis", 400),
    ]:
        d = cache_dir / cid
        d.mkdir(parents=True)
        (d / "weights.bin").write_bytes(b"x" * (kb * 1024))

    results = [
        BenchmarkResult("win_text", "WinText", "INT8", "onnx", "cpu", False, "onnx_laya", "ok", seq_p50_ms=120.0, max_decisions_per_sec=10.0),
        BenchmarkResult("lose_text", "LoseText", "FP32", "onnx", "cpu", False, "onnx_laya", "ok", seq_p50_ms=400.0, max_decisions_per_sec=3.0),
        BenchmarkResult("win_vis", "WinVis", "BF16", "safetensors", "gpu", True, "pytorch_laya_vision", "ok", seq_p50_ms=35.0, max_decisions_per_sec=30.0),
        BenchmarkResult("lose_vis", "LoseVis", "FP32", "onnx", "cpu", True, "onnx_laya_vision", "ok", seq_p50_ms=800.0, max_decisions_per_sec=1.5),
    ]

    t_ranked, v_ranked = rank_results(results)
    assert [r.candidate_id for r in t_ranked] == ["win_text", "lose_text"]
    assert [r.candidate_id for r in v_ranked] == ["win_vis", "lose_vis"]

    cfg_path = tmp_path / "config" / "active_models.json"
    summary = apply_selection_and_cleanup("win_text", "win_vis", results, {"cpu": "test"}, cache_dir, cfg_path)

    assert (cache_dir / "win_text").exists()
    assert (cache_dir / "win_vis").exists()
    assert not (cache_dir / "lose_text").exists()
    assert not (cache_dir / "lose_vis").exists()
    assert summary["freed_total_mb"] > 0.8
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["text_model"]["candidate_id"] == "win_text"
    assert saved["vision_model"]["candidate_id"] == "win_vis"

    # Also test standalone delete helper
    assert get_dir_size_mb(cache_dir / "win_text") > 0
    assert delete_candidate_cache("win_text", cache_dir) > 0
    assert not (cache_dir / "win_text").exists()
