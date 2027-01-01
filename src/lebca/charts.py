"""Matplotlib chart and Markdown comparison report generator (headless Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark import HUMAN_BASELINES_MS, BenchmarkResult


def _short_label(r: BenchmarkResult) -> str:
    vis = "Visão" if r.vision else "Texto"
    return f"{r.model_name}\n({r.precision} {r.format.upper()} {r.device.upper()} | {vis})"


def generate_charts_and_report(results: list[BenchmarkResult], output_dir: Path) -> dict[str, Path]:
    """Generate 3 comparative PNG charts and a Markdown summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ok_results = [r for r in results if r.status == "ok" and r.batches]

    artifacts: dict[str, Path] = {}
    if ok_results:
        artifacts["chart_latency"] = _plot_latency_vs_human(ok_results, output_dir / "01_latencia_vs_humano.png")
        artifacts["chart_batching"] = _plot_batching_curves(ok_results, output_dir / "02_batching_paralelismo.png")
        artifacts["chart_memory"] = _plot_memory_vs_speed(ok_results, output_dir / "03_memoria_vs_velocidade.png")

    artifacts["summary_md"] = _write_summary_markdown(results, ok_results, output_dir / "summary_report.md", artifacts)
    return artifacts


def _plot_latency_vs_human(results: list[BenchmarkResult], out_path: Path) -> Path:
    sorted_res = sorted(results, key=lambda r: r.seq_p50_ms)
    labels = [_short_label(r) for r in sorted_res]
    p50s = [r.seq_p50_ms for r in sorted_res]
    p95s = [r.seq_p95_ms for r in sorted_res]

    y = np.arange(len(sorted_res))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11, max(4.5, 1.15 * len(sorted_res))))

    ax.barh(y - h / 2, p50s, height=h, label="P50 (mediana)", color="#2563eb")
    ax.barh(y + h / 2, p95s, height=h, label="P95", color="#93c5fd")

    ref_lines = [
        (HUMAN_BASELINES_MS["realtime_target_ms"][0], "Meta Tempo Real (50 ms)", "#16a34a"),
        (HUMAN_BASELINES_MS["human_visual_reaction_ms"][0], "Reflexo Humano / API (250 ms)", "#d97706"),
        (HUMAN_BASELINES_MS["human_ui_click_ms"][0], "Clique Humano UI (650 ms)", "#dc2626"),
        (HUMAN_BASELINES_MS["human_sustained_browsing_ms"][0], "Navegacao Humana (1000 ms)", "#7f1d1d"),
    ]
    for x_val, title, color in ref_lines:
        ax.axvline(x=x_val, color=color, linestyle="--", linewidth=1.3, label=title)

    for idx, r in enumerate(sorted_res):
        badge = f"  {r.seq_p50_ms:.1f} ms ({r.vs_human_click_ratio:.1f}x vs clique humano)"
        ax.text(max(r.seq_p95_ms, r.seq_p50_ms), idx, badge, va="center", fontsize=8.5)

    max_bar = max([max(r.seq_p95_ms, r.seq_p50_ms) for r in sorted_res] + [1000.0])
    ax.set_xlim(0, max_bar * 1.45)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Latência Sequencial B=1 (ms) — menor é melhor")
    ax.set_title("LEBCA Benchmark: Latência System 1 vs Referenciais Humanos")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_batching_curves(results: list[BenchmarkResult], out_path: Path) -> Path:
    fig, (ax_tps, ax_lat) = plt.subplots(1, 2, figsize=(13, 5.2))

    for r in results:
        xs = [b.batch_size for b in r.batches]
        tps = [b.decisions_per_sec for b in r.batches]
        lats = [b.p50_ms for b in r.batches]
        short = f"{r.model_name} ({r.precision} {r.device.upper()})"
        ax_tps.plot(xs, tps, marker="o", linewidth=2, label=short)
        ax_lat.plot(xs, lats, marker="s", linewidth=2, label=short)
        for b in r.batches:
            if b.batch_size > 1:
                ax_tps.annotate(f"{b.speedup_vs_b1:.1f}x", (b.batch_size, b.decisions_per_sec), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)

    human_tps = 1000.0 / HUMAN_BASELINES_MS["human_ui_click_ms"][0]
    ax_tps.axhline(y=human_tps, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Clique Humano (~{human_tps:.2f} dec/s)")
    ax_tps.set_title("Throughput vs Batch Size (Paralelismo)")
    ax_tps.set_xlabel("Batch Size (B)")
    ax_tps.set_ylabel("Decisões / segundo — maior é melhor")
    ax_tps.grid(True, linestyle=":", alpha=0.5)
    ax_tps.legend(fontsize=7.5)

    ax_lat.axhline(y=HUMAN_BASELINES_MS["human_ui_click_ms"][0], color="#dc2626", linestyle="--", linewidth=1.2, label="Clique Humano (650 ms)")
    ax_lat.set_title("Latência Total do Batch (P50 ms)")
    ax_lat.set_xlabel("Batch Size (B)")
    ax_lat.set_ylabel("Latência P50 do Batch (ms)")
    ax_lat.grid(True, linestyle=":", alpha=0.5)
    ax_lat.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_memory_vs_speed(results: list[BenchmarkResult], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    mems: list[float] = []
    speeds: list[float] = []
    for idx, r in enumerate(results):
        mem = r.peak_vram_mb if (r.device == "gpu" and r.peak_vram_mb > 0) else r.peak_ram_mb
        mems.append(mem)
        speeds.append(r.max_decisions_per_sec)
        color = "#9333ea" if r.vision else "#0284c7"
        marker = "^" if r.device == "gpu" else "o"
        ax.scatter(mem, r.max_decisions_per_sec, c=color, marker=marker, s=110, edgecolors="black", alpha=0.85)
        y_off = 8 if idx % 2 == 0 else -14
        x_off = -10 if mem > (max(mems) * 0.85 if mems else 0) else 8
        ha = "right" if x_off < 0 else "left"
        ax.annotate(
            f"{r.model_name} ({r.precision} {r.device.upper()})",
            (mem, r.max_decisions_per_sec),
            textcoords="offset points",
            xytext=(x_off, y_off),
            ha=ha,
            fontsize=8,
        )

    if mems:
        ax.set_xlim(min(mems) * 0.85, max(mems) * 1.18)
    if speeds:
        ax.set_ylim(min(0.0, min(speeds)), max(speeds) * 1.18 + 0.05)

    ax.set_xlabel("Pico de Memória RAM/VRAM (MB) — menor é mais leve")
    ax.set_ylabel("Velocidade Máxima (decisões/s) — maior é melhor")
    ax.set_title("LEBCA: Trade-off Memória vs Velocidade Máxima (Azul=Texto, Roxo=Visão | ○=CPU, △=GPU)")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _write_summary_markdown(
    all_results: list[BenchmarkResult],
    ok_results: list[BenchmarkResult],
    out_path: Path,
    artifacts: dict[str, Path],
) -> Path:
    lines: list[str] = [
        "# Relatório de Benchmark — LEBCA System 1",
        "",
        "## Referenciais Humanos de Velocidade",
        "",
        "| Referencial | Latência | Taxa Equivalente |",
        "| :--- | :--- | :--- |",
    ]
    for _, (ms, label) in HUMAN_BASELINES_MS.items():
        lines.append(f"| {label} | {ms:.0f} ms | {1000.0 / ms:.2f} dec/s |")

    lines.extend([
        "",
        "## Resultados por Candidato",
        "",
        "| Candidato | Visão | Device | Status | Load (s) | Pico RAM (MB) | Seq P50 (ms) | Seq P95 (ms) | Max dec/s (Batch) | vs Clique Humano |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in all_results:
        vis = "Sim" if r.vision else "Não"
        if r.status == "ok":
            lines.append(
                f"| `{r.candidate_id}` | {vis} | {r.device.upper()} | OK | {r.load_time_s:.2f} | "
                f"{r.peak_ram_mb:.1f} | {r.seq_p50_ms:.2f} | {r.seq_p95_ms:.2f} | "
                f"{r.max_decisions_per_sec:.2f} (B={r.best_batch_size}) | {r.vs_human_click_ratio:.2f}x |"
            )
        else:
            lines.append(
                f"| `{r.candidate_id}` | {vis} | {r.device.upper()} | {r.status} | — | — | — | — | — | {r.error or ''} |"
            )

    if ok_results:
        lines.extend(["", "## Detalhes de Paralelismo / Batching", ""])
        for r in ok_results:
            lines.append(f"### `{r.candidate_id}`")
            lines.append("| Batch (B) | P50 (ms) | P95 (ms) | ms / decisão | Decisões / s | Speedup vs B=1 |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for b in r.batches:
                lines.append(
                    f"| {b.batch_size} | {b.p50_ms:.2f} | {b.p95_ms:.2f} | {b.ms_per_decision:.2f} | {b.decisions_per_sec:.2f} | {b.speedup_vs_b1:.2f}x |"
                )
            lines.append("")

        lines.extend([
            "## Gráficos Gerados",
            "",
            "- ![Latência vs Humano](01_latencia_vs_humano.png)",
            "- ![Batching e Paralelismo](02_batching_paralelismo.png)",
            "- ![Memória vs Velocidade](03_memoria_vs_velocidade.png)",
            "",
        ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
