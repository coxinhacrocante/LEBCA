"""Rich CLI and interactive wizard for LEBCA Phase 1 + Phase 2."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .benchmark import BenchmarkResult, run_candidate_benchmark, save_benchmark_run
from .catalog import Candidate, expand_and_filter_candidates, load_catalog
from .charts import generate_charts_and_report
from .downloader import delete_candidate_cache, download_candidate, list_cached_candidates
from .hardware import HardwareProfile, detect_hardware, simulate_hardware
from .selector import apply_selection_and_cleanup, rank_results

console = Console()


def _render_hardware(hw: HardwareProfile) -> None:
    isa = ", ".join(
        flag
        for flag, present in [
            ("SSE4.1", hw.has_sse4_1),
            ("SSE4.2", hw.has_sse4_2),
            ("AVX", hw.has_avx),
            ("AVX2", hw.has_avx2),
            ("AVX512", hw.has_avx512),
            ("F16C", hw.has_native_fp16),
        ]
        if present
    ) or "Básica (até SSSE3)"
    gpu_desc = ", ".join(f"{g.name} [{g.backend}, {g.vram_mb:.0f} MB]" for g in hw.gpus) or "Nenhuma GPU computável"
    rt_parts = [
        f"{k}: {'OK ' + (v.version or '') if v.usable else ('CRASH/ERR: ' + (v.error or '') if v.installed else 'não instalado')}"
        for k, v in hw.runtimes.items()
    ]

    info = (
        f"[bold]OS:[/bold] {hw.os_name} {hw.os_release} ({hw.arch})\n"
        f"[bold]CPU:[/bold] {hw.cpu_model} ({hw.cpu_cores_physical}C/{hw.cpu_threads_logical}T) | ISA: {isa}\n"
        f"[bold]RAM / Swap / Disco Livre:[/bold] {hw.ram_total_mb / 1024:.2f} GB ({hw.ram_available_mb / 1024:.2f} GB livre) | "
        f"Swap {hw.swap_total_mb / 1024:.2f} GB | Disco livre {hw.disk_free_mb / 1024:.1f} GB\n"
        f"[bold]GPU(s):[/bold] {gpu_desc}\n"
        f"[bold]Runtimes:[/bold] " + (" | ".join(rt_parts) if rt_parts else "não sondados")
    )
    console.print(Panel(info, title="LEBCA Hardware Profiler", border_style="cyan"))


def _render_candidates(viable: list[Candidate], rejected: list[Candidate], show_rejected: bool = True) -> None:
    t = Table(title=f"Candidatos Viáveis ({len(viable)})", show_lines=False)
    t.add_column("#", justify="right", style="bold cyan")
    t.add_column("Candidate ID", style="white")
    t.add_column("Visão", justify="center")
    t.add_column("Dev", justify="center")
    t.add_column("Prec/Fmt")
    t.add_column("Tam (MB)", justify="right")
    t.add_column("Licença")
    t.add_column("Exec Agora?", justify="center")
    t.add_column("Notas / Avisos")

    for idx, c in enumerate(viable, start=1):
        vis = "[magenta]Sim[/magenta]" if c.vision else "Não"
        dev = "[green]GPU[/green]" if c.device == "gpu" else "CPU"
        run_now = "[green]SIM[/green]" if c.runnable_now else "[yellow]Falta Runtime[/yellow]"
        warn_txt = "; ".join(c.warnings) if c.warnings else c.notes
        t.add_row(
            str(idx),
            c.candidate_id,
            vis,
            dev,
            f"{c.precision}/{c.format}",
            f"{c.size_mb:.1f}",
            c.license,
            run_now,
            warn_txt[:70],
        )
    console.print(t)

    if show_rejected and rejected:
        rt = Table(title=f"Candidatos Podados pelo Hardware ({len(rejected)})", show_lines=False)
        rt.add_column("Candidate ID", style="dim")
        rt.add_column("Tam (MB)", justify="right", style="dim")
        rt.add_column("Motivo(s) da Poda", style="red")
        for c in rejected[:20]:
            rt.add_row(c.candidate_id, f"{c.size_mb:.1f}", "; ".join(c.rejection_reasons))
        if len(rejected) > 20:
            rt.add_row(f"... +{len(rejected) - 20} outros podados", "", "")
        console.print(rt)


def _apply_hw_overrides(args: argparse.Namespace, hw: HardwareProfile) -> HardwareProfile:
    if any(
        getattr(args, attr, None) is not None
        for attr in ("simulate_ram", "simulate_vram", "simulate_gpu", "simulate_avx2", "simulate_apple")
    ) or getattr(args, "simulate_avx2", False) or getattr(args, "simulate_apple", False):
        return simulate_hardware(
            hw,
            ram_gb=getattr(args, "simulate_ram", None),
            vram_gb=getattr(args, "simulate_vram", None),
            gpu_name=getattr(args, "simulate_gpu", None),
            avx2=True if getattr(args, "simulate_avx2", False) else None,
            apple_silicon=True if getattr(args, "simulate_apple", False) else None,
        )
    return hw


def _parse_selection(raw: str, viable: list[Candidate]) -> list[Candidate]:
    text = raw.strip().lower()
    if text == "all":
        return list(viable)
    if text == "runnable":
        return [c for c in viable if c.runnable_now]
    selected: list[Candidate] = []
    by_id = {c.candidate_id: c for c in viable}
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(viable):
                selected.append(viable[idx])
        elif tok in by_id:
            selected.append(by_id[tok])
    return selected


def _cmd_scan(args: argparse.Namespace) -> int:
    hw = _apply_hw_overrides(args, detect_hardware(probe=not args.no_probe))
    catalog = load_catalog(args.catalog)
    viable, rejected = expand_and_filter_candidates(
        catalog,
        hw,
        commercial_only=args.commercial_only,
        include_vision=not args.text_only,
        include_text=not args.vision_only,
    )
    _render_hardware(hw)
    _render_candidates(viable, rejected, show_rejected=not args.hide_rejected)
    return 0


def _run_benchmark_flow(
    selected: list[Candidate],
    hw: HardwareProfile,
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    cache_dir: Path,
    reports_root: Path,
) -> tuple[Path, list[BenchmarkResult]]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = reports_root / run_id
    results: list[BenchmarkResult] = []

    for i, cand in enumerate(selected, start=1):
        console.print(f"\n[bold cyan][{i}/{len(selected)}][/bold cyan] Processando [bold]{cand.candidate_id}[/bold]...")
        if not cand.runnable_now:
            console.print(f"  [yellow]Pulando download/execução:[/yellow] {'; '.join(cand.warnings)}")
            results.append(run_candidate_benchmark(cand, hw, cache_dir / cand.candidate_id, 0.0, batch_sizes, warmup, runs))
            continue

        console.print(f"  Baixando de [bold]{cand.quant_repo}[/bold] (~{cand.size_mb:.1f} MB)...")
        model_dir, real_mb = download_candidate(cand, cache_dir)
        console.print(f"  Download concluído ({real_mb:.1f} MB). Rodando benchmark (batches={batch_sizes})...")
        res = run_candidate_benchmark(cand, hw, model_dir, real_mb, batch_sizes, warmup, runs)
        results.append(res)
        if res.status == "ok":
            console.print(
                f"  [green]OK[/green] | P50={res.seq_p50_ms:.2f} ms | "
                f"Max={res.max_decisions_per_sec:.1f} dec/s (B={res.best_batch_size}) | "
                f"RAM={res.peak_ram_mb:.1f} MB | {res.vs_human_click_ratio:.1f}x vs clique humano"
            )
        else:
            console.print(f"  [red]{res.status}[/red]: {res.error}")

    json_path = save_benchmark_run(results, hw, out_dir)
    artifacts = generate_charts_and_report(results, out_dir)
    console.print(f"\n[bold green]Resultados salvos em:[/bold green] {json_path}")
    for k, p in artifacts.items():
        console.print(f"  - {k}: {p}")
    return out_dir, results


def _cmd_benchmark(args: argparse.Namespace) -> int:
    hw = detect_hardware(probe=True)
    catalog = load_catalog(args.catalog)
    viable, rejected = expand_and_filter_candidates(catalog, hw, commercial_only=args.commercial_only)
    _render_hardware(hw)
    _render_candidates(viable, rejected, show_rejected=False)

    selected = _parse_selection(args.candidates, viable)
    if not selected:
        console.print("[red]Nenhum candidato válido selecionado.[/red]")
        return 1

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip().isdigit()]
    _run_benchmark_flow(selected, hw, batches, args.warmup, args.runs, Path(args.cache_dir), Path(args.reports_dir))
    return 0


def _load_results_file(results_json: Path) -> tuple[dict[str, Any], list[BenchmarkResult]]:
    raw = json.loads(results_json.read_text(encoding="utf-8"))
    results: list[BenchmarkResult] = []
    for item in raw.get("results", []):
        from .benchmark import BatchMetric

        batches = [BatchMetric(**b) for b in item.pop("batches", [])]
        results.append(BenchmarkResult(**item, batches=batches))
    return raw.get("hardware", {}), results


def _cmd_report(args: argparse.Namespace) -> int:
    res_path = Path(args.results_json)
    _, results = _load_results_file(res_path)
    artifacts = generate_charts_and_report(results, res_path.parent)
    for k, p in artifacts.items():
        console.print(f"  - {k}: {p}")
    return 0


def _interactive_select(results: list[BenchmarkResult], hw_dict: dict[str, Any], cache_dir: Path, config_path: Path) -> None:
    text_ranked, vision_ranked = rank_results(results)

    def _pick(title: str, items: list[BenchmarkResult]) -> str | None:
        if not items:
            console.print(f"[yellow]Nenhum candidato de {title} completou com sucesso.[/yellow]")
            return None
        tbl = Table(title=f"Ranking {title}")
        tbl.add_column("#", justify="right", style="cyan")
        tbl.add_column("Candidate ID")
        tbl.add_column("Seq P50 (ms)", justify="right")
        tbl.add_column("Max dec/s", justify="right")
        tbl.add_column("RAM (MB)", justify="right")
        for idx, r in enumerate(items, start=1):
            tbl.add_row(str(idx), r.candidate_id, f"{r.seq_p50_ms:.2f}", f"{r.max_decisions_per_sec:.1f}", f"{r.peak_ram_mb:.1f}")
        console.print(tbl)
        ans = input(f"Escolha o modelo final de {title} (número, ID, ou 'none' para nenhum) [1]: ").strip()
        if not ans:
            return items[0].candidate_id
        if ans.lower() == "none":
            return None
        if ans.isdigit() and 1 <= int(ans) <= len(items):
            return items[int(ans) - 1].candidate_id
        return ans

    t_id = _pick("Texto/DOM", text_ranked)
    v_id = _pick("Visão", vision_ranked)
    summary = apply_selection_and_cleanup(t_id, v_id, results, hw_dict, cache_dir, config_path)
    console.print(
        f"\n[bold green]Seleção salva em {summary['config_path']}[/bold green] | "
        f"Mantidos: {summary['kept_ids']} | Espaço liberado: {summary['freed_total_mb']:.2f} MB"
    )


def _cmd_select(args: argparse.Namespace) -> int:
    res_path = Path(args.results_json)
    hw_dict, results = _load_results_file(res_path)
    if args.text or args.vision:
        summary = apply_selection_and_cleanup(
            args.text,
            args.vision,
            results,
            hw_dict,
            Path(args.cache_dir),
            Path(args.config_path),
        )
        console.print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    _interactive_select(results, hw_dict, Path(args.cache_dir), Path(args.config_path))
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    if args.delete:
        freed = delete_candidate_cache(args.delete, cache_dir)
        console.print(f"Removido `{args.delete}` ({freed:.2f} MB liberados).")
        return 0
    entries = list_cached_candidates(cache_dir)
    tbl = Table(title="Cache Local de Modelos")
    tbl.add_column("Candidate ID")
    tbl.add_column("Tamanho (MB)", justify="right")
    tbl.add_column("Caminho")
    for e in entries:
        tbl.add_row(e["candidate_id"], f"{e['size_mb']:.2f}", e["path"])
    console.print(tbl)
    return 0


def _cmd_wizard(args: argparse.Namespace) -> int:
    hw = detect_hardware(probe=True)
    catalog = load_catalog(args.catalog)
    viable, rejected = expand_and_filter_candidates(catalog, hw, commercial_only=args.commercial_only)
    _render_hardware(hw)
    _render_candidates(viable, rejected, show_rejected=True)
    if not viable:
        console.print("[red]Nenhum candidato viável encontrado para este hardware.[/red]")
        return 1
    raw = input("\nQuais candidatos deseja baixar e testar? (ex: 1,2 ou 'runnable' ou 'all'): ").strip()
    selected = _parse_selection(raw, viable)
    if not selected:
        console.print("[yellow]Operação cancelada pelo usuário.[/yellow]")
        return 0
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip().isdigit()]
    _, results = _run_benchmark_flow(selected, hw, batches, args.warmup, args.runs, Path(args.cache_dir), Path(args.reports_dir))
    _interactive_select(results, hw.to_dict(), Path(args.cache_dir), Path(args.config_path))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import uvicorn
    from .server import create_app

    app = create_app(".")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from .desktop import launch_desktop_app

    return launch_desktop_app(
        workspace_root=".",
        host=args.host,
        port=args.port,
        remote_url=args.remote,
        width=args.width,
        height=args.height,
    )


def _cmd_plan(args: argparse.Namespace) -> int:
    from .agent_loop import AgentRunner
    from .perception import create_browser_adapter
    from .plan_store import PlanStore, build_live_wikipedia_mission_plan, build_nutrients_demo_plan
    from .system1 import DeterministicSimEngine, load_text_engine

    store = PlanStore("data/lebca_plans.db")
    plan_dict = build_live_wikipedia_mission_plan() if args.preset == "live_wiki" else build_nutrients_demo_plan()
    obj_id = store.create_plan_from_dict(plan_dict)
    engine = load_text_engine(".", candidate_id=args.model_id) if args.engine == "laya_onnx" else DeterministicSimEngine()
    adapter = create_browser_adapter(
        nav_tech=args.nav_tech,
        browser=args.browser,
        headless=args.headless,
        keep_open=args.keep_open,
        legacy_adapter=args.adapter,
    )
    try:
        runner = AgentRunner(store=store, engine=engine, adapter=adapter, memory_window=args.memory_window)
        console.print(
            f"[bold cyan]Executando plano {obj_id}[/bold cyan] (engine={engine.engine_name}, "
            f"nav={args.nav_tech or args.adapter or 'simulated'}, browser={args.browser}, headless={args.headless})..."
        )
        res = runner.run(
            obj_id,
            on_event=lambda ev: console.print(
                f"  [dim]#{ev.get('iteration')}[/dim] {ev.get('action')} "
                f"(conf={ev.get('confidence')}, {ev.get('latency_ms')}ms) -> {ev.get('env_result')}"
            )
            if ev.get("type") == "step_tick"
            else None,
        )
        console.print(f"\n[bold green]Status final:[/bold green] {res['status']} em {res['iterations']} iterações")
        if res["snapshot"].get("final_answer"):
            console.print(Panel(res["snapshot"]["final_answer"], title="Resposta Consolidada", border_style="green"))
    finally:
        adapter.close()
    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from .mcp_server import LEBCAMCPServer

    return LEBCAMCPServer(".").serve_stdio()


def _cmd_ask(args: argparse.Namespace) -> int:
    from .agent_loop import AgentRunner
    from .llm_protocol import generate_plan_with_llm
    from .perception import create_browser_adapter
    from .plan_store import PlanStore
    from .system1 import DeterministicSimEngine, load_text_engine

    gen = generate_plan_with_llm(
        args.task,
        provider=args.provider,
        api_key=args.api_key,
        model=args.model,
        base_url=args.base_url,
    )
    store = PlanStore("data/lebca_plans.db")
    obj_id = store.create_plan_from_dict(gen["plan"])
    engine = load_text_engine(".", candidate_id=args.model_id) if args.engine == "laya_onnx" else DeterministicSimEngine()
    adapter = create_browser_adapter(
        nav_tech=args.nav_tech,
        browser=args.browser,
        headless=args.headless,
        keep_open=args.keep_open,
        legacy_adapter=args.adapter,
    )
    try:
        runner = AgentRunner(store=store, engine=engine, adapter=adapter, memory_window=args.memory_window)
        console.print(f"[bold cyan]Plano {obj_id}[/bold cyan] ({gen['provider']} / {gen['model']}) -> {len(gen['plan']['steps'])} passos")
        res = runner.run(obj_id)
        console.print(f"[bold green]Status:[/bold green] {res['status']} em {res['iterations']} iterações")
        if res["snapshot"].get("final_answer"):
            console.print(Panel(res["snapshot"]["final_answer"], title="Resposta Consolidada", border_style="green"))
    finally:
        adapter.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lebca", description="LEBCA Phase 1+2: Profiler, Downloader, Benchmark e Seleção")
    p.add_argument("--catalog", default="data/models_catalog.json")
    p.add_argument("--cache-dir", default="models_cache")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--config-path", default="config/active_models.json")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("scan", help="Detecta hardware e lista candidatos viáveis/podados")
    ps.add_argument("--no-probe", action="store_true")
    ps.add_argument("--commercial-only", action="store_true")
    ps.add_argument("--text-only", action="store_true")
    ps.add_argument("--vision-only", action="store_true")
    ps.add_argument("--hide-rejected", action="store_true")
    ps.add_argument("--simulate-ram", type=float, default=None)
    ps.add_argument("--simulate-vram", type=float, default=None)
    ps.add_argument("--simulate-gpu", type=str, default=None)
    ps.add_argument("--simulate-avx2", action="store_true")
    ps.add_argument("--simulate-apple", action="store_true")
    ps.set_defaults(func=_cmd_scan)

    pb = sub.add_parser("benchmark", help="Baixa e roda benchmark dos candidatos selecionados")
    pb.add_argument("--candidates", required=True, help="Índices (1,2), IDs, 'runnable' ou 'all'")
    pb.add_argument("--batches", default="1,2,4,8")
    pb.add_argument("--warmup", type=int, default=2)
    pb.add_argument("--runs", type=int, default=10)
    pb.add_argument("--commercial-only", action="store_true")
    pb.set_defaults(func=_cmd_benchmark)

    pr = sub.add_parser("report", help="Regera gráficos PNG e summary_report.md de um benchmark_results.json")
    pr.add_argument("results_json")
    pr.set_defaults(func=_cmd_report)

    psel = sub.add_parser("select", help="Escolhe vencedores finais (Texto/Visão) e limpa cache")
    psel.add_argument("results_json")
    psel.add_argument("--text", default=None)
    psel.add_argument("--vision", default=None)
    psel.set_defaults(func=_cmd_select)

    pc = sub.add_parser("cache", help="Lista ou remove modelos em models_cache/")
    pc.add_argument("--delete", default=None)
    pc.set_defaults(func=_cmd_cache)

    pw = sub.add_parser("wizard", help="Fluxo completo interativo: scan -> benchmark -> gráficos -> seleção")
    pw.add_argument("--batches", default="1,2,4,8")
    pw.add_argument("--warmup", type=int, default=2)
    pw.add_argument("--runs", type=int, default=10)
    pw.add_argument("--commercial-only", action="store_true")
    pw.set_defaults(func=_cmd_wizard)

    pui = sub.add_parser("ui", help="Inicia o servidor FastAPI da UI desktop")
    pui.add_argument("--host", default="0.0.0.0")
    pui.add_argument("--port", type=int, default=8765)
    pui.set_defaults(func=_cmd_ui)

    papp = sub.add_parser("app", help="Abre a janela nativa do App Desktop LEBCA")
    papp.add_argument("--host", default="127.0.0.1")
    papp.add_argument("--port", type=int, default=8765)
    papp.add_argument("--remote", default=None, help="URL remota (ex: http://192.168.1.116:8765)")
    papp.add_argument("--width", type=int, default=1280)
    papp.add_argument("--height", type=int, default=820)
    papp.set_defaults(func=_cmd_app)

    pplan = sub.add_parser("plan", help="Executa o motor hierárquico em 3 níveis (Fase 3)")
    pplan.add_argument("preset", choices=["demo", "live_wiki"], help="Plano a executar")
    pplan.add_argument("--engine", choices=["simulated", "laya_onnx"], default="simulated")
    pplan.add_argument("--nav-tech", choices=["simulated", "http_dom", "marionette", "playwright"], default=None)
    pplan.add_argument("--browser", choices=["firefox", "chromium", "webkit"], default="firefox")
    pplan.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False)
    pplan.add_argument("--adapter", choices=["simulated", "live_http", "firefox_visible"], default=None)
    pplan.add_argument("--keep-open", action="store_true", help="Manter navegador visível aberto após concluir")
    pplan.add_argument("--model-id", default=None, help="Candidate ID específico em models_cache/")
    pplan.add_argument("--memory-window", type=int, default=30)
    pplan.set_defaults(func=_cmd_plan)

    pmcp = sub.add_parser("mcp", help="Inicia o servidor MCP bidirecional (JSON-RPC 2.0 via stdio)")
    pmcp.set_defaults(func=_cmd_mcp)

    pask = sub.add_parser("ask", help="Gera plano (System 2) e executa (System 1) em 1 comando")
    pask.add_argument("task", help="Tarefa em linguagem natural")
    pask.add_argument(
        "--provider",
        default="local_template",
        choices=["local_template", "openai", "anthropic", "gemini", "ollama", "lmstudio"],
    )
    pask.add_argument("--model", default=None)
    pask.add_argument("--api-key", default=None)
    pask.add_argument("--base-url", default=None)
    pask.add_argument("--engine", choices=["simulated", "laya_onnx"], default="simulated")
    pask.add_argument("--nav-tech", choices=["simulated", "http_dom", "marionette", "playwright"], default=None)
    pask.add_argument("--browser", choices=["firefox", "chromium", "webkit"], default="firefox")
    pask.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False)
    pask.add_argument("--adapter", choices=["simulated", "live_http", "firefox_visible"], default=None)
    pask.add_argument("--keep-open", action="store_true", help="Manter navegador visível aberto após concluir")
    pask.add_argument("--model-id", default=None, help="Candidate ID específico em models_cache/")
    pask.add_argument("--memory-window", type=int, default=30)
    pask.set_defaults(func=_cmd_ask)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
