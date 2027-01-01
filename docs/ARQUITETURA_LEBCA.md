# Arquitetura do Sistema — LEBCA (Local Execution & Browser/Computer Agent)

Arquitetura **Dual-System** (*System 2* planejador + *System 1* executor local de baixa latência) desenhada para operar de forma confiável, mensurável e adaptativa em diferentes hardwares.

---

## 1. Visão Geral e Fluxo Dual-System

```mermaid
flowchart TD
    U["Usuário / Tarefa"] --> S2["System 2: LLM Planejadora (Nuvem ou Local)"]
    S2 <-->|"Protocolo JSON / Servidor MCP"| HIER["Motor Hierárquico 3 Níveis (SQLite + JSON)"]
    HIER -->|"Objetivo + Passo + Micro-instrução + Log últimas N ações"| S1["System 1: Motor de Decisão Local (Laya / Clef)"]
    ENV["Ambiente (Navegador Playwright DOM / Desktop Screenshot + SoM)"] -->|"Estado Atual"| S1
    S1 -->|"Ação Tipada (choice/score/noul + confiança)"| EXEC["Executor Local (Playwright / Mouse / Teclado)"]
    EXEC -->|"Novo Estado + Resultado"| HIER
    S1 -.->|"Confiança baixa ou erro repetido: Escalar"| S2

    PROF["Hardware Profiler + Árvore de Decisão"] -->|"Seleciona modelo + quantização"| DL["Hugging Face Downloader"]
    DL --> BENCH["Benchmark Local (Sequencial vs Batch + Gráficos)"]
    BENCH -->|"Elege melhor modelo/config"| S1
```

---

## 2. Os 4 Pilares da Arquitetura

### Pilar 1 — Hardware Profiler, Árvore de Decisão e Hugging Face Downloader
- **Hardware Profiler:** detecta automaticamente arquitetura da CPU, flags de instrução (`SSE3`, `SSSE3`, `AVX`, `AVX2`, `VNNI`), núcleos, RAM total/disponível, GPU/VRAM (`CUDA`, `Metal`, `ROCm`/Vulkan ou `CPU-only`) e sistema operacional.
- **Árvore de Decisão:** cruza o perfil coletado com `data/models_catalog.json` (respeitando filtro de licença `commercial_ok`) e gera um ranking de modelos e quantizações compatíveis.
- **HF Downloader:** baixa sob demanda do Hugging Face (`huggingface_hub` com `allow_patterns`) somente os artefatos necessários da quantização selecionada (ex.: `.onnx` INT8 ou `.gguf` Q4), mantendo cache local e verificação de integridade.

### Pilar 2 — Motor de Benchmark Local e Curva de Desempenho
Modelos System 1 não-autoregressivos permitem tanto chamadas **sequenciais** ($B=1$, uma decisão por estado novo da tela) quanto **em lote / batch paralelo** ($B=2, 4, 8, 16, \dots$, avaliando múltiplos candidatos ou micro-perguntas simultaneamente sobre o mesmo estado).

- **Por que o benchmark importa mesmo quando o loop real espera a tela atualizar:**
  1. **Escolhe o melhor modelo/quantização para aquele PC:** compara empiricamente `INT8 ONNX` vs `Q4 GGUF` vs `FP16 GPU` na máquina real do usuário (evitando armadilhas como emulação FP16 em CPU).
  2. **Define a estratégia ótima de inferência:** mede até onde o *batching* de candidatos (ex.: pontuar 8 elementos do DOM de uma vez vs 1 por vez) melhora o throughput sem estourar a latência-alvo.
- **Saídas do benchmark:**
  - Relatório estruturado em JSON (`P50`, `P95`, `decisões/s`, pico de RAM/VRAM, taxa de erro).
  - Gráficos salvos automaticamente (`batch_size` vs `latência (ms)` e `batch_size` vs `decisões/segundo`) para inspeção e decisão automática.

### Pilar 3 — Protocolo e Interface Bidirecional (LLM ↔ System 1 + MCP)
A comunicação entre a LLM (System 2) e o executor local (System 1) funciona em **via de mão dupla**:

1. **Modo A — App Local chamando API da LLM (OpenAI / Anthropic / Gemini):**
   - O aplicativo local injeta o *system prompt* de protocolo (explicando os 3 níveis hierárquicos e o catálogo de micro-instruções disponíveis).
   - A LLM devolve o plano estruturado em JSON; o servidor local executa o loop com System 1 e só chama a API da LLM novamente quando conclui um macro-bloco ou precisa de replanejamento.
2. **Modo B — Servidor MCP Local (para Claude Code, Gemini CLI, etc.):**
   - O LEBCA expõe ferramentas via **Model Context Protocol (MCP)** (`create_plan`, `get_plan_status`, `run_step`, `get_execution_log`, `pause_or_abort`), permitindo que agentes externos controlem o computador/navegador através do motor System 1 local.

### Pilar 4 — Motor de Plano Hierárquico em 3 Níveis + Loop Recursivo
Para evitar que o modelo System 1 (stateless) se perca em tarefas longas, o estado do plano é persistido em **banco relacional (SQLite)** e serializado em **JSON** a cada iteração do loop:

1. **Nível 1 — `Objective` (Objetivo Macro):**
   - Ex.: *"Pesquisar sobre todos os macronutrientes e micronutrientes em várias abas e consolidar a resposta."*
2. **Nível 2 — `Step` (Passos / Subtópicos — relação `1:N` com Objective):**
   - Ex.: `Step 1: Carboidratos`, `Step 2: Proteínas`, `Step 3: Vitaminas`, etc., cada um com status (`pending`, `in_progress`, `done`, `failed`), *checkmarks* e artefato/texto coletado.
3. **Nível 3 — `MicroInstruction` (Instruções Granulares Reutilizáveis — relação `N:N` com Step via tabela `step_micro_instructions`):**
   - Permite que uma mesma micro-receita (ex.: *`pesquisar_wikipedia`: abrir Google → buscar termo → abrir Wikipedia → ler/extrair texto → salvar resultado → abrir nova aba*) seja reutilizada em **todos os passos** de pesquisa sem precisar reescrever cliques para cada tópico.
   - Um passo pode apontar para 1 ou $N$ micro-instruções, e cada vínculo guarda seu próprio progresso (`pending` / `done`) e *checkmarks*.

#### Loop Recursivo com Memória Deslizante e Escalonamento
A cada ciclo do loop, o System 1 recebe dois blocos de entrada junto com o estado da tela:
1. **Estado do Plano (JSON):** objetivo atual, passo atual, micro-instrução ativa e quais itens já têm checkmark.
2. **Memória Deslizante (Log das últimas $N$ decisões, configurável de 20 a 100 etapas):** registro compacto do que o próprio System 1 acabou de executar dentro da micro-instrução atual (ex.: `[#12 CLICK "Pesquisar", #13 TYPE "Carboidratos", #14 CLICK "Wikipedia", #15 SCROLL_DOWN]`). Assim, um modelo sem memória interna sabe exatamente se já abriu a página, se precisa rolar ou se já salvou o texto.

- **Adaptadores de Percepção:**
  - **Modo Rápido (Navegador):** Playwright / CDP extrai uma lista compacta e numerada dos elementos interativos do DOM/Accessibility Tree → System 1 escolhe `choice` do elemento/ação em milissegundos.
  - **Modo Universal (Desktop + Navegador):** captura de tela + *Set-of-Mark* (caixas numeradas via Accessibility Tree ou detector leve) para System 1 `choice`, ou VLM multimodal nativo (`clef-flash`) quando o hardware permitir.
- **Escalonamento para System 2:** se a confiança calibrada cair abaixo do limiar configurado ou o System 1 repetir a mesma ação sem progresso, o loop pausa e envia o JSON do plano + últimas $N$ etapas para a LLM System 2 corrigir a rota.

---

## 3. Roadmap de Implementação (Milestones)

| Fase | Escopo | Entregável Principal |
| :--- | :--- | :--- |
| **Fase 1** | Hardware Profiler + Catálogo JSON + Árvore de Decisão + HF Downloader | CLI capaz de inspecionar qualquer PC, recomendar o modelo/quantização ideal e baixar do Hugging Face |
| **Fase 2** | Motor de Benchmark Local (Sequencial vs Batch) + Gráficos | Runner empírico que mede latência P50/P95, decisões/s, RAM e salva gráficos comparativos |
| **Fase 3** | Engine Relacional 3 Níveis (SQLite/JSON) + Loop Recursivo + Playwright DOM | Execução ponta-a-ponta de planos hierárquicos com memória deslizante e simulador/browser real |
| **Fase 4** | Protocolo LLM (API) + Servidor MCP Bidirecional + Adaptador Visão/Desktop | Integração completa com LLMs externas, MCP e captura universal de tela |
