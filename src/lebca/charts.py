"""Matplotlib chart and Markdown comparison report generator (headless Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .benchmark import HUMAN_BASELINES_MS, BenchmarkResult


def _short_label(r: BenchmarkResult) -> str:
    vis = "Visão" if r.vision else "Texto"
    return f"{r.model_name}\n({r.precision} {r.format.upper()} {r.device.upper()} | {vis})"


def _fmt_num(val: float, _pos: int = 0) -> str:
    if val >= 1000:
        return f"{val:,.0f}".replace(",", " ")
    if val >= 10:
        return f"{val:.0f}"
    if val >= 1:
        return f"{val:.1f}"
    return f"{val:.2f}"


def build_matplotlib_figures(
    results: list[BenchmarkResult],
    log_scale: bool = True,
) -> dict[str, plt.Figure]:
    """Build the 3 comparative Matplotlib Figure objects with external legends and zero overlaps."""
    ok_results = [r for r in results if r.status == "ok" and r.batches]
    if not ok_results:
        return {}
    return {
        "chart_latency": _build_latency_figure(ok_results, log_scale=log_scale),
        "chart_batching": _build_batching_figure(ok_results, log_scale=log_scale),
        "chart_memory": _build_memory_figure(ok_results, log_scale=log_scale),
    }


def generate_charts_and_report(
    results: list[BenchmarkResult],
    output_dir: Path,
    log_scale: bool = True,
) -> dict[str, Path]:
    """Generate 3 comparative PNG charts and a Markdown summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ok_results = [r for r in results if r.status == "ok" and r.batches]

    artifacts: dict[str, Path] = {}
    if ok_results:
        figs = build_matplotlib_figures(ok_results, log_scale=log_scale)
        file_map = {
            "chart_latency": output_dir / "01_latencia_vs_humano.png",
            "chart_batching": output_dir / "02_batching_paralelismo.png",
            "chart_memory": output_dir / "03_memoria_vs_velocidade.png",
        }
        for key, fig in figs.items():
            out_path = file_map[key]
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            artifacts[key] = out_path

    artifacts["summary_md"] = _write_summary_markdown(results, ok_results, output_dir / "summary_report.md", artifacts)
    return artifacts


def _build_latency_figure(results: list[BenchmarkResult], log_scale: bool = True) -> plt.Figure:
    sorted_res = sorted(results, key=lambda r: r.seq_p50_ms)
    labels = [_short_label(r) for r in sorted_res]
    p50s = [max(r.seq_p50_ms, 0.1) for r in sorted_res]
    p95s = [max(r.seq_p95_ms or r.seq_p50_ms, 0.1) for r in sorted_res]

    y = np.arange(len(sorted_res))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, max(4.8, 1.25 * len(sorted_res))))

    ax.barh(y - h / 2, p50s, height=h, label="P50 (mediana)", color="#1d4ed8")
    ax.barh(y + h / 2, p95s, height=h, label="P95", color="#0369a1", alpha=0.55)

    ref_lines = [
        (HUMAN_BASELINES_MS["realtime_target_ms"][0], "Meta Tempo Real (50 ms)", "#047857"),
        (HUMAN_BASELINES_MS["human_visual_reaction_ms"][0], "Reflexo Humano / API (250 ms)", "#92400e"),
        (HUMAN_BASELINES_MS["human_ui_click_ms"][0], "Clique Humano UI (650 ms)", "#b91c1c"),
        (HUMAN_BASELINES_MS["human_sustained_browsing_ms"][0], "Navegação Humana (1000 ms)", "#7f1d1d"),
    ]
    for x_val, title, color in ref_lines:
        ax.axvline(x=x_val, color=color, linestyle="--", linewidth=1.4, label=title)

    for idx, r in enumerate(sorted_res):
        anchor = max(r.seq_p95_ms or r.seq_p50_ms, r.seq_p50_ms)
        x_pos = anchor * 1.12 if log_scale else anchor + max(1000.0, anchor) * 0.02
        badge = f"{r.seq_p50_ms:.1f} ms ({r.vs_human_click_ratio:.1f}x vs clique)"
        ax.text(x_pos, idx, badge, va="center", ha="left", fontsize=8.5, color="#141413")

    max_bar = max([max(r.seq_p95_ms or r.seq_p50_ms, r.seq_p50_ms) for r in sorted_res] + [1000.0])
    if log_scale:
        ax.set_xscale("log")
        ax.set_xlim(25, max_bar * 3.2)
        ticks = [t for t in (50, 250, 650, 1000, 5000, 20000, 50000) if t <= max_bar * 2.5]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_num))
    else:
        ax.set_xlim(0, max_bar * 1.48)
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_num))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color="#141413")
    ax.invert_yaxis()
    scale_tag = "Escala Logarítmica" if log_scale else "Escala Linear"
    ax.set_xlabel(f"Latência Sequencial B=1 (ms) — {scale_tag} — menor é melhor", color="#141413")
    ax.set_title("LEBCA Benchmark: Latência System 1 vs Referenciais Humanos", pad=12, color="#141413")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def _build_batching_figure(results: list[BenchmarkResult], log_scale: bool = True) -> plt.Figure:
    fig, (ax_tps, ax_lat) = plt.subplots(1, 2, figsize=(13, 5.4))
    palette = ["#1d4ed8", "#b84a2e", "#6d28d9", "#047857", "#92400e"]

    unique_batches: set[int] = set()
    for idx, r in enumerate(results):
        col = palette[idx % len(palette)]
        xs = [b.batch_size for b in r.batches]
        unique_batches.update(xs)
        tps = [max(b.decisions_per_sec, 0.01) for b in r.batches]
        lats = [max(b.p50_ms, 0.1) for b in r.batches]
        short = f"{r.model_name} ({r.precision} {r.device.upper()})"
        ax_tps.plot(xs, tps, marker="o", linewidth=2.1, color=col, label=short)
        ax_lat.plot(xs, lats, marker="s", linewidth=2.1, color=col, label=short)

    sorted_batches = sorted(unique_batches)
    human_tps = 1000.0 / HUMAN_BASELINES_MS["human_ui_click_ms"][0]
    ax_tps.axhline(y=human_tps, color="#b91c1c", linestyle="--", linewidth=1.3, label=f"Clique Humano (~{human_tps:.2f} dec/s)")
    ax_tps.set_title("Throughput vs Batch Size (Paralelismo)", color="#141413")
    ax_tps.set_xlabel("Batch Size (B)", color="#141413")
    ax_tps.set_ylabel("Decisões / segundo — maior é melhor", color="#141413")
    ax_tps.set_xticks(sorted_batches)
    ax_tps.set_xticklabels([f"B={b}" for b in sorted_batches], fontsize=8.5)
    if log_scale:
        ax_tps.set_yscale("log")
    ax_tps.yaxis.set_major_formatter(FuncFormatter(_fmt_num))
    ax_tps.grid(True, linestyle=":", alpha=0.5)

    ax_lat.axhline(y=HUMAN_BASELINES_MS["human_ui_click_ms"][0], color="#b91c1c", linestyle="--", linewidth=1.3, label="Clique Humano (650 ms)")
    ax_lat.set_title("Latência Total do Batch (P50 ms)", color="#141413")
    ax_lat.set_xlabel("Batch Size (B)", color="#141413")
    ax_lat.set_ylabel("Latência P50 do Batch (ms)", color="#141413")
    ax_lat.set_xticks(sorted_batches)
    ax_lat.set_xticklabels([f"B={b}" for b in sorted_batches], fontsize=8.5)
    if log_scale:
        ax_lat.set_yscale("log")
    ax_lat.yaxis.set_major_formatter(FuncFormatter(_fmt_num))
    ax_lat.grid(True, linestyle=":", alpha=0.5)

    handles, labels = ax_tps.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def _build_memory_figure(results: list[BenchmarkResult], log_scale: bool = True) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    palette = ["#1d4ed8", "#b84a2e", "#6d28d9", "#047857", "#92400e"]

    mems: list[float] = []
    speeds: list[float] = []
    for idx, r in enumerate(results):
        mem = r.peak_vram_mb if (r.device == "gpu" and r.peak_vram_mb > 0) else r.peak_ram_mb
        spd = max(r.max_decisions_per_sec, 0.01)
        mems.append(mem)
        speeds.append(spd)
        col = palette[idx % len(palette)]
        marker = "^" if r.device == "gpu" else "o"
        label = f"[{idx + 1}] {r.model_name} ({r.precision} {r.device.upper()}) — {mem:.0f} MB, {r.max_decisions_per_sec:.2f} dec/s"
        ax.scatter(mem, spd, c=col, marker=marker, s=130, edgecolors="#141413", linewidths=1.1, label=label)

    if mems:
        if log_scale:
            ax.set_xscale("log")
            ax.set_xlim(max(10.0, min(mems) * 0.75), max(mems) * 1.35)
        else:
            ax.set_xlim(min(mems) * 0.85, max(mems) * 1.18)
    if speeds:
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(max(0.01, min(speeds) * 0.6), max(speeds) * 1.7)
        else:
            ax.set_ylim(0.0, max(speeds) * 1.2 + 0.05)

    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_num))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_num))
    ax.set_xlabel("Pico de Memória RAM/VRAM (MB) — menor é mais leve", color="#141413")
    ax.set_ylabel("Velocidade Máxima (decisões/s) — maior é melhor", color="#141413")
    ax.set_title("LEBCA: Memória vs Velocidade Máxima (○=CPU, △=GPU)", pad=12, color="#141413")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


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
