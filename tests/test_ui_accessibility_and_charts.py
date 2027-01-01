"""Automated WCAG 2.1 AA contrast, chart text-collision, and UI simplification tests."""

from __future__ import annotations

import io
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import matplotlib.pyplot as plt

from lebca.benchmark import BatchMetric, BenchmarkResult
from lebca.charts import build_matplotlib_figures
from lebca.llm_protocol import generate_plan_with_llm
from lebca.pptx_export import build_frames_pptx
from lebca.server import create_app
from lebca.vision_adapter import DesktopVisionAdapter


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _rel_luminance(hex_color: str) -> float:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(v) for v in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_theme_vars(css_text: str, selector: str) -> dict[str, str]:
    m = re.search(rf"{re.escape(selector)}\s*\{{(.*?)\}}", css_text, flags=re.DOTALL)
    assert m is not None, f"Bloco {selector} não encontrado no CSS"
    return {k: v for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", m.group(1))}


def test_wcag_aa_contrast_dark_and_light_themes() -> None:
    css = Path("src/lebca/web/styles.css").read_text(encoding="utf-8")
    dark = _parse_theme_vars(css, '[data-theme="dark"]')
    light = _parse_theme_vars(css, '[data-theme="light"]')

    for name, theme in (("dark", dark), ("light", light)):
        for bg_key in ("--bg", "--bg-sidebar", "--bg-card", "--bg-elevated"):
            assert _contrast_ratio(theme["--text"], theme[bg_key]) >= 4.5, f"{name} --text on {bg_key}"
            assert _contrast_ratio(theme["--text-muted"], theme[bg_key]) >= 4.5, f"{name} --text-muted on {bg_key}"

        for btn_bg in ("--accent", "--accent-hover"):
            assert _contrast_ratio("#ffffff", theme[btn_bg]) >= 4.5, f"{name} #fff on {btn_bg}"

        for fg_key in ("--sky", "--violet", "--emerald", "--amber", "--red", "--accent-text"):
            for card_bg in ("--bg-card", "--bg-elevated"):
                ratio = _contrast_ratio(theme[fg_key], theme[card_bg])
                assert ratio >= 4.5, f"{name} {fg_key} ({theme[fg_key]}) on {card_bg} ({theme[card_bg]}) = {ratio:.2f}"


def test_matplotlib_charts_zero_text_collisions() -> None:
    results = [
        BenchmarkResult(
            "browser-laya-onnx__int8__onnx__cpu__vis0", "browser-laya-onnx", "INT8", "onnx", "cpu", False, "onnx_laya", "ok",
            seq_p50_ms=1400.24, seq_p95_ms=1510.0, peak_ram_mb=640.7, max_decisions_per_sec=0.71, best_batch_size=1,
            vs_human_click_ratio=0.46,
            batches=[
                BatchMetric(1, 3, 1400.24, 1510.0, 1520.0, 1410.0, 1400.24, 0.71, 1.0),
                BatchMetric(2, 3, 2750.0, 2900.0, 2950.0, 2760.0, 1375.0, 0.73, 1.02),
                BatchMetric(4, 3, 5400.0, 5600.0, 5650.0, 5420.0, 1350.0, 0.74, 1.04),
            ],
        ),
        BenchmarkResult(
            "laya-multilingual__int8__onnx__cpu__vis0", "laya-multilingual", "INT8", "onnx", "cpu", False, "onnx_laya", "ok",
            seq_p50_ms=1405.73, seq_p95_ms=1490.0, peak_ram_mb=619.5, max_decisions_per_sec=0.71, best_batch_size=1,
            vs_human_click_ratio=0.46,
            batches=[
                BatchMetric(1, 3, 1405.73, 1490.0, 1500.0, 1415.0, 1405.73, 0.71, 1.0),
                BatchMetric(2, 3, 2780.0, 2920.0, 2960.0, 2790.0, 1390.0, 0.72, 1.01),
                BatchMetric(4, 3, 5450.0, 5650.0, 5700.0, 5470.0, 1362.5, 0.73, 1.03),
            ],
        ),
        BenchmarkResult(
            "laya-vision-onnx__fp32__onnx__cpu__vis1", "laya-vision-onnx", "FP32", "onnx", "cpu", True, "onnx_laya_vision", "ok",
            seq_p50_ms=19458.99, seq_p95_ms=20200.0, peak_ram_mb=1376.9, max_decisions_per_sec=0.05, best_batch_size=1,
            vs_human_click_ratio=0.03,
            batches=[
                BatchMetric(1, 3, 19458.99, 20200.0, 20300.0, 19500.0, 19458.99, 0.05, 1.0),
                BatchMetric(2, 3, 38900.0, 39800.0, 40100.0, 39000.0, 19450.0, 0.05, 1.0),
                BatchMetric(4, 3, 77500.0, 79000.0, 79500.0, 77600.0, 19375.0, 0.05, 1.0),
            ],
        ),
    ]

    for log_scale in (True, False):
        figs = build_matplotlib_figures(results, log_scale=log_scale)
        assert set(figs.keys()) == {"chart_latency", "chart_batching", "chart_memory"}
        try:
            for name, fig in figs.items():
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                for ax in fig.axes:
                    boxes: list[tuple[str, Any]] = []
                    for txt in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.title]:
                        if txt.get_visible() and txt.get_text().strip():
                            boxes.append((txt.get_text().strip(), txt.get_window_extent(renderer)))
                    for i in range(len(boxes)):
                        for j in range(i + 1, len(boxes)):
                            lbl_a, box_a = boxes[i]
                            lbl_b, box_b = boxes[j]
                            assert not box_a.overlaps(box_b), (
                                f"Text collision in {name} (log_scale={log_scale}): '{lbl_a}' vs '{lbl_b}'"
                            )
                # Verify legends exist outside the main plot area (in figure or below axes)
                has_legend = bool(fig.legends) or any(ax.get_legend() is not None for ax in fig.axes)
                assert has_legend, f"Missing external legend in {name}"
        finally:
            for fig in figs.values():
                plt.close(fig)


def test_ui_labels_debug_hiding_and_vendor_chartjs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))

    html_txt = client.get("/").text
    for expected in (
        "Fluxo em grafos ao vivo",
        "benchLogScaleToggle",
        "ollama",
        "lmstudio",
        "Headless",
        "Gerador de plano hierárquico",
        "visionFeedModeSlider",
        "visionPauseBtn",
        "pillCpu",
        "pillVram",
        "pillTemp",
        "llmProviderLink",
        "planNavTechLink",
        "planBrowserLink",
        "Simulador sem Modelo de Decisões (Debug)",
        "recordVisionBtn",
        "MCP Local (stdio)",
        "MCP Remoto / Geral (HTTP JSON-RPC 2.0)",
        "mcpStdioConfig",
        "mcpHttpConfig",
    ):
        assert expected in html_txt
    for removed in (
        "planEngineSelect",
        "Offline Inteligente",
        "Exibição (Headless)",
        "Visível na Tela",
        "planHeadlessLabel",
        "APIs de LLM na nuvem",
        "Gerador System 2 (Linguagem Natural",
        "Simulador sem IA (Debug)",
        "Claude Desktop",
        "Gemini CLI",
    ):
        assert removed not in html_txt

    mcp_cfg = client.get("/api/mcp/config").json()["configs"]
    assert "mcp_stdio" in mcp_cfg
    assert "mcp_http" in mcp_cfg

    st = client.get("/api/status").json()
    for k in ("cpu_percent", "ram_used_mb", "ram_total_mb", "vram_total_mb", "vram_used_mb", "cpu_temp_c"):
        assert k in st
    assert st["cpu_temp_c"] is None or isinstance(st["cpu_temp_c"], (int, float))

    caps = client.get("/api/browser/capabilities").json()
    for tech in ("marionette", "playwright"):
        assert caps["technologies"][tech]["download_url"].startswith("https://")
    for br in ("firefox", "chromium", "webkit"):
        assert caps["browsers"][br]["download_url"].startswith("https://")

    vendor_res = client.get("/static/vendor/chart.umd.min.js")
    assert vendor_res.status_code == 200
    assert len(vendor_res.content) > 100_000
    assert "Chart" in vendor_res.text


def test_llm_protocol_ollama_and_lmstudio_mock(monkeypatch: Any) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "title": "Pesquisa Local",
                                    "micro_instructions": [],
                                    "steps": [{"title": "Passo 1", "topic": "T1", "micro_instruction_ids": []}],
                                }
                            )
                        }
                    }
                ]
            }

    def _fake_post(url: str, **kwargs: Any) -> _FakeResp:
        calls.append({"url": url, "json": kwargs.get("json")})
        return _FakeResp()

    monkeypatch.setattr("lebca.llm_protocol.httpx.post", _fake_post)

    r_ol = generate_plan_with_llm("Pesquise sobre antiX", provider="ollama")
    assert r_ol["provider"] == "ollama"
    assert calls[-1]["url"] == "http://127.0.0.1:11434/v1/chat/completions"

    r_lm = generate_plan_with_llm("Pesquise sobre Merom", provider="lmstudio")
    assert r_lm["provider"] == "lmstudio"
    assert calls[-1]["url"] == "http://127.0.0.1:1234/v1/chat/completions"


def test_pptx_frame_export_and_endpoint(tmp_path: Path) -> None:
    obs = DesktopVisionAdapter().capture(prefer_real=False)
    frames = [
        {"image_png_b64": obs.image_png_b64, "caption": "Frame 1 & Teste", "subtitle": "https://example.com?a=1&b=2", "timestamp": "15:10:00"},
        {"image_png_b64": obs.image_png_b64, "caption": "Frame 2", "subtitle": "Concluído", "timestamp": "15:10:02"},
    ]
    pptx_bytes = build_frames_pptx(frames, deck_title="Teste PPTX")
    assert pptx_bytes.startswith(b"PK\x03\x04")
    with zipfile.ZipFile(io.BytesIO(pptx_bytes), "r") as zf:
        names = set(zf.namelist())
        for expected in ("[Content_Types].xml", "ppt/presentation.xml", "ppt/slides/slide1.xml", "ppt/slides/slide2.xml", "ppt/media/image1.png", "ppt/media/image2.png"):
            assert expected in names

    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))
    resp = client.post("/api/vision/export-pptx", json={"title": "Deck Teste", "frames": frames})
    assert resp.status_code == 200
    assert "presentationml" in resp.headers["content-type"]
    assert resp.content.startswith(b"PK\x03\x04")
