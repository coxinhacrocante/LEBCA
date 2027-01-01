# LEBCA — Local Execution & Browser/Computer Agent (MVP v0.5.0)

Agente de computador e navegador em arquitetura **Dual-System**:
- **System 2 (Planejador):** LLM na nuvem (OpenAI, Claude, Gemini) ou parser offline que gera um plano relacional em **3 níveis** (`Objetivo → Passos → Micro-instruções N:N`).
- **System 1 (Executor Local):** modelos não-autoregressivos de passada única (ex.: **Laya** / **Laya-Vision** / **Clef-Flash**) rodando localmente em loop recursivo com janela deslizante de memória (20–100 etapas).

---

## Como Abrir o App Desktop (Windows 11 ↔ Servidor antiX)

1. Certifique-se de que o backend está rodando no servidor (`lebca ui --host 0.0.0.0 --port 8765`).
2. Dê duplo clique em **[LEBCA_Desktop.bat](LEBCA_Desktop.bat)** no Windows para abrir a janela desktop dedicada (estilo Claude Desktop / Wispr Flow).
3. Ou execute localmente em qualquer máquina com `pywebview` / Edge / Chrome:
   ```bash
   python -m lebca app
   ```

---

## Comandos Principais (CLI)

- **Fase 1 — Hardware Profiler + Árvore de Decisão:**
  ```bash
  python -m lebca scan
  python -m lebca scan --simulate-ram 24 --simulate-vram 4 --simulate-gpu "AMD RX 580" --simulate-avx2
  ```
- **Fase 2 — Download Seletivo (HF) + Benchmark + Gráficos PNG:**
  ```bash
  python -m lebca benchmark --candidates 1,3,7 --batches 1,2,4
  python -m lebca select reports/<run_id>/benchmark_results.json
  ```
- **Fase 3 & 4 — Plano 3 Níveis, Linguagem Natural e Servidor MCP:**
  ```bash
  python -m lebca plan demo --engine simulated
  python -m lebca ask "Pesquise sobre Python, Rust e Go em várias abas"
  python -m lebca mcp   # Servidor JSON-RPC 2.0 via stdio (Claude Code / Gemini CLI)
  ```

---

## Documentação Técnica
- [Arquitetura Completa (4 Pilares)](docs/ARQUITETURA_LEBCA.md)
- [Catálogo de Modelos System 1 & Quantizações](docs/CATALOGO_MODELOS_SYSTEM1.md)
- [Ambiente e Hardware do Servidor](AMBIENTE_E_HARDWARE.md)
