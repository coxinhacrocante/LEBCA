# Catálogo de Modelos System 1 e Árvore de Decisão por Hardware

Pesquisa técnica consolidada para o projeto **LEBCA** (Local Execution & Browser/Computer Agent), cobrindo modelos abertos **non-autoregressive System 1** (e complementos de GUI grounding), tamanhos por quantização, licenças e regras de seleção por hardware.

---

## 1. O que são Modelos "System 1" (Typed Decision Models)

Diferente de LLMs generativas (System 2), que geram texto token a token de forma autoregressiva, os modelos **System 1** são motores de decisão **não-autoregressivos**:

- **Passada única (*single forward pass*):** recebem um **estado** (DOM, texto estruturado, JSON, imagem ou histórico recente) + **perguntas tipadas** (`choice`, `score`, `noul`/booleano) e retornam probabilidades matematicamente calibradas na hora, sem gerar prosa.
- **Avaliação em lote (*batching*):** como não mantêm geração sequencial de tokens nem dependem de KV-cache longo, um mesmo estado pode ser avaliado contra múltiplas perguntas/candidatos em paralelo num único forward pass (ex.: $B=1, 4, 8, 16$), permitindo medir curvas reais de **latência vs throughput (decisões/s)** em cada hardware.
- **Referências de mercado:**
  - **GPT Skydive** (OpenAI, GPT-6.1 Terra): referência comercial de UX em tempo real usando stream contínuo de vídeo/áudio (fechado, proprietário).
  - **Jev** (TypeSafe AI): popularizou a categoria de decisões tipadas System 1 via API fechada (~230–270 ms P50 na nuvem).

---

## 2. Tabela Comparativa de Modelos Abertos (Hugging Face)

### Categoria A — System 1 Texto / DOM / JSON (Uso Comercial Liberado — Apache 2.0)

| Modelo / Repositório HF | Parâmetros / Arquitetura | Idiomas / Foco | FP32 | FP16 / BF16 | INT8 / Q8 | Q4 (GGUF) | Latência de Referência | Licença |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`knpatil/laya-browser-agent-base`** | **~164M** (ModernBERT-base destilado) | Ações de browser (`CLICK`, `TYPE_TEXT`, `SELECT`, `SCROLL`) | ~656 MB | ~328 MB | ~170–200 MB | ~100–130 MB *(est.)* | Alvo **< 30 ms** (ONNX/WebGPU) | **Apache 2.0** |
| **`convaiinnovations/laya-multilingual`** (+ `Emerald7664/laya-multilingual-onnx`) | **~322M** (mmBERT-base) | **100+ idiomas** (inclui Português) | ~1,29 GB | ~617–650 MB | ~325–350 MB (ONNX) | ~200–250 MB *(est.)* | ~250–300 ms CPU INT8 moderno | **Apache 2.0** |
| **`convaiinnovations/laya`** & **`laya-typed-decisions`** (+ `onnx-community/laya-ONNX`, `inferenceprince/laya-onnx-int8`, `mys/laya-GGUF`) | **~421M** (ModernBERT-large) | Inglês / agent-trace / classificação geral | ~1,69 GB | ~842–850 MB | ~400–606 MB (ONNX) / ~431 MB (`Q8_0` GGUF) | ~401 MB (`UD_Q4_K_M` GGUF) | **~25 ms** GPU FP16 ($B=1$), **~143 ms** GPU ($B=7$), ~250–300 ms CPU INT8, ~550–650 ms CPU FP32 | **Apache 2.0** |
| **`knpatil/laya-browser-agent`** | **~421M** (ModernBERT-large) | Browser / Mind2Web | ~1,69 GB | ~850 MB | ~420 MB *(est.)* | ~260–400 MB *(est.)* | ~30–50 ms GPU | **Apache 2.0** |
| **`ameerhmz5/laya-modernbert-decision-90pct`** | **~404M** (ModernBERT-large fine-tune) | Decisões gerais (~90,6% val acc) | ~1,6 GB | ~842 MB | ~400 MB (FP8) / MLX 8-bit | MLX 4-bit | **~8 ms** em Apple Silicon (MLX) | **Apache 2.0** |

> **Armadilha crítica de CPU (FP16):** nunca rodar `FP16` ONNX em CPU sem instruções nativas de meia precisão — a emulação em software faz a latência do `laya` disparar de ~300 ms para **~3.900 ms**. Em CPU, use sempre **INT8 ONNX** (ou **Q4/Q8 GGUF**, ou **FP32** em CPUs muito antigas).

### Categoria B — System 1 Multimodal (Imagem + Texto)

| Modelo / Repositório HF | Parâmetros / Arquitetura | Modalidades / Contexto | FP32 | FP16 / BF16 | 8-bit / INT8 | 4-bit (GGUF / MLX) | Latência / Requisitos | Licença |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`thaitea/laya-vision`** (`laya-vision-201m`) | **~201–237M** (SmolVLM-256M reduzido) | Imagem + Texto | ~800–950 MB | ~400–500 MB (Safetensors) | Conversão local ONNX/MLX | Conversão local | Leve (GPU entrada / Apple Silicon) | **⚠️ CC BY-NC-SA 4.0** |
| **`thaitea/laya-vision-modernvbert-250m`** | **~250M** (ModernVBERT-150M + SigLIP2) | Imagem + Texto | ~1,0 GB | ~500 MB (Safetensors) | Conversão local ONNX/MLX | Conversão local | Alvo **< 32 ms** GPU | **⚠️ CC BY-NC-SA 4.0** |
| **`cloudflare/clef-flash`** (+ `mlx-community/clef-flash-4bit`) | **9B** (Transformer multimodal) | **Imagem + Vídeo + Texto** (64K ctx) | ~36 GB | ~18 GB | **~10,7 GB** (exige ~24 GB RAM/VRAM) | **~6,2 GB** (exige ~16 GB RAM/VRAM) | Hot-path multimodal em produção | **Apache 2.0** |
| **`cloudflare/clef`** | **27B** (Transformer multimodal) | Imagem + Vídeo + Texto (64K ctx) | ~108 GB | ~54 GB | ~30 GB | ~16–18 GB | Alta precisão (workstation/servidor) | **Apache 2.0** |
| **`cloudflare/clef-2`** | **~57B MoE** | Imagem + Texto | — | ~114 GB | ~60 GB | ~32–36 GB | Classe servidor | **Apache 2.0** |

### Categoria C — Modelos Complementares de GUI Grounding Puro (Coordenadas $(x, y)$)

Quando não houver DOM nem *Accessibility Tree* (ex.: apps fechados, canvas, jogos ou telas remotas), estes modelos podem atuar como módulo auxiliar de localização de pixel $(x, y)$:

| Modelo / Repositório HF | Parâmetros | Foco | FP16 (aprox.) | Q4 (aprox.) | Observação |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ShowUI-2B`** | ~2B | Grounding GUI leve em pixels | ~4 GB | ~1,5 GB | Bom equilíbrio para GPUs de 4–8 GB VRAM |
| **`OS-Atlas-4B`** | ~4B | Grounding multiplataforma (Win/Linux/Mac/Web) | ~8 GB | ~2,8 GB | Treinado em 13M+ elementos GUI |
| **`ByteDance-Seed/UI-TARS-7B-DPO`** | ~7B (Qwen2/2.5-VL) | Agente GUI completo (percepção + grounding + RL) | ~14–15 GB | ~4,5–5 GB | Alta precisão em OSWorld/ScreenSpot |

---

## 3. Alerta Comercial e Jurídico (Licenças)

Como o projeto pode evoluir para um produto comercial/rentável:

1. **Permitido para uso comercial (`commercial_ok: true`):** toda a linha oficial **`convaiinnovations/laya*`**, **`knpatil/laya-browser-agent*`**, **`cloudflare/clef*`** e suas conversões ONNX/GGUF estão sob **Apache 2.0**.
2. **Proibido para distribuição comercial (`commercial_ok: false`):** os pesos **`thaitea/laya-vision*`** usam **CC BY-NC-SA 4.0** (Não-Comercial) por incluírem datasets como *ScienceQA* e *CrisisMMD* no treino.
   - *Nota importante:* o código de treino do `laya-vision-modernvbert-250m` é Apache 2.0 e o backbone `ModernVBERT` é MIT — portanto, se quisermos um Laya Vision de ~250M comercial no futuro, podemos **retreinar** sobre `ModernVBERT` usando apenas datasets com licença comercial limpa.

---

## 4. Árvore de Decisão por Hardware do Usuário

O profiler de hardware do cliente segue esta árvore para selecionar automaticamente o par **(Modo de Percepção + Modelo + Quantização/Backend)**:

| Tier | Perfil de Hardware | Modo de Percepção Principal | Modelo & Quantização Recomendados | Observações |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | CPU antiga / sem AVX2 / 2–4 GB RAM (ex.: `antix1` Core 2 Duo) | DOM / Playwright / Accessibility Tree | `laya-browser-agent-base` (164M) ou `laya-multilingual` INT8 ONNX | Verificar suporte a instruções da CPU; evitar modelos > 400 MB em RAM |
| **Tier 1** | CPU moderna (AVX2/VNNI) ou iGPU, 8 GB RAM | DOM / Accessibility Tree + Set-of-Mark | `laya-multilingual` ou `laya` **INT8 ONNX** / `Q4_K_M` GGUF | **Nunca** usar FP16 em CPU |
| **Tier 2** | GPU dedicada 4–8 GB VRAM ou Apple Silicon 8–16 GB | DOM + Set-of-Mark (+ Visão opcional) | `laya` **FP16/INT8** (~25 ms GPU); uso pessoal/P&D: `laya-vision-modernvbert-250m`; grounding pixel: `ShowUI-2B` Q4 | Ideal para testar híbrido DOM + Visão |
| **Tier 3** | GPU 12–16 GB VRAM ou Apple Silicon 16–24 GB | **Multimodal Universal (Imagem + DOM)** | `cloudflare/clef-flash` **4-bit** (~6,2 GB) + `laya` para hot-path DOM | Primeiro tier **100% comercial + multimodal nativo** |
| **Tier 4** | GPU 24+ GB VRAM / Workstation | Multimodal Universal de Alta Precisão | `cloudflare/clef-flash` **8-bit / FP16** ou `cloudflare/clef` (27B) 4-bit | Máxima calibração e contexto até 64K |

---

## 5. Estratégia de Download Direto do Hugging Face no Cliente

Quando o usuário inicializar o aplicativo pela primeira vez:

1. O **Hardware Profiler** detecta OS, CPU (cores + flags `AVX`/`AVX2`/`VNNI`), RAM livre, GPU/VRAM (CUDA / Metal / Vulkan / CPU-only) e perfil comercial (`commercial_only = true/false`).
2. A **Árvore de Decisão** consulta `data/models_catalog.json` e escolhe os candidatos (ex.: `laya-multilingual` INT8 ONNX + `laya-browser-agent-base`).
3. O **HF Downloader** usa `huggingface_hub` (`hf_hub_download` / `snapshot_download`) com `allow_patterns` seletivo para baixar **apenas** os arquivos da quantização escolhida (evitando baixar gigabytes de checkpoints FP32 desnecessários), salvando no cache local com retomada automática e validação de hash.
4. O **Motor de Benchmark** testa os candidatos baixados na máquina real e fixa o vencedor no perfil local.

---

## 6. Repositórios Adicionais Verificados via API do Hugging Face (`data/models_catalog.json` v2.0.0)

Além dos modelos base listados acima, o catálogo JSON em `data/models_catalog.json` inclui todos os checkpoints verificados diretamente via API do Hugging Face com tamanhos exatos e `allow_patterns` seletivos:
- **Texto / Browser ONNX & GGUF:** `AdhyanshVerma/browser-laya-onnx` (INT8/FP32 ~310 MB, MIT), `ggml-org/Laya-GGUF` (`Q8_0` ~429 MB / `BF16` ~805 MB), `mys/laya-multilingual-GGUF` (`Q8_0` ~345 MB / `UD_Q4_K_M` ~500 MB), `mys/laya-typed-decisions-GGUF`, `sahilchachra/Laya-TypedDecisions-MXFP8` (~392 MB) e `MXFP4` (~204 MB), `cklxx/laya-browser` (~614 MB).
- **Visão ONNX & GGUF:** `itcast666/laya-vision-onnx` (`vision.onnx` + `text_head.onnx`, ~910 MB), `NikhilKanta/vision_laya` (`vision_laya_f16.gguf` ~984 MB), `bartowski/Cloudflare_clef-flash-GGUF` (`Q2_K` ~4,88 GB / `Q4_K_M` ~6,64 GB com `mmproj`), `ggml-org/Clef-Flash-GGUF` (`Q8_0` ~9,81 GB com `mmproj`).
