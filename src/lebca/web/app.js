/* LEBCA Desktop App Controller */
(() => {
  const state = {
    scanData: null,
    filter: "all",
    sortBy: "bits",
    selectedIds: new Set(),
    activeModels: { text_model: null, vision_model: null },
    currentRunId: null,
    currentReportData: null,
    cacheEntries: [],
    currentObjectiveId: null,
    currentSnapshot: null,
    browserCaps: null,
    debugMode: false,
    visionFeedMode: 1,
    visionPaused: false,
    visionRecording: false,
    recordedFrames: [],
    liveState: { phase: "idle", activeCursor: null, lastTick: null, selectedStepId: null },
  };

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        msg = j.detail || msg;
      } catch {}
      throw new Error(msg);
    }
    return res.json();
  }

  function switchTab(tabName) {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
    if (tabName === "models") loadModelsAndCache();
    if (tabName === "benchmark" && !state.currentReportData) loadReports();
    if (tabName === "agent") {
      renderCurrentWorkspace();
      syncVisionControls();
      if (state.visionFeedMode >= 1 && !state.visionPaused) loadVisionSnapshot();
      loadBrowserCapabilities();
    }
    if (tabName === "mcp") loadMcpTab();
  }

  function toggleTheme() {
    const root = document.documentElement;
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    renderCurrentCharts();
  }

  async function refreshStatus() {
    try {
      const s = await api("/api/status");
      state.activeModels = s.active_models || {};
      document.getElementById("sidebarHost").textContent = s.hostname;
      document.getElementById("sidebarCacheMeta").textContent = `Cache: ${s.cache_count} modelos (${s.cache_total_mb} MB)`;
      const tName = state.activeModels.text_model ? state.activeModels.text_model.candidate_id.split("__")[0] : "Nenhum";
      const vName = state.activeModels.vision_model ? state.activeModels.vision_model.candidate_id.split("__")[0] : "Nenhum";
      document.getElementById("pillTextModel").textContent = tName;
      document.getElementById("pillVisionModel").textContent = vName;
      document.getElementById("pillCpu").textContent = `${Number(s.cpu_percent || 0).toFixed(0)}%`;
      document.getElementById("pillRam").textContent = `${(s.ram_used_mb / 1024).toFixed(1)}/${(s.ram_total_mb / 1024).toFixed(1)} GB`;
      const vramTxt = s.vram_total_mb > 0
        ? (s.vram_used_mb != null
            ? `${(s.vram_used_mb / 1024).toFixed(1)}/${(s.vram_total_mb / 1024).toFixed(1)} GB`
            : `${(s.vram_total_mb / 1024).toFixed(1)} GB`)
        : "N/A";
      document.getElementById("pillVram").textContent = vramTxt;
      document.getElementById("pillTemp").textContent = s.cpu_temp_c != null ? `${Number(s.cpu_temp_c).toFixed(0)}°C` : "N/A";
    } catch {}
  }

  function buildScanUrl() {
    const params = new URLSearchParams({ sort_by: state.sortBy });
    if (state.filter === "commercial") params.set("commercial_only", "true");
    const sRam = document.getElementById("simRam").value;
    const sVram = document.getElementById("simVram").value;
    const sGpu = document.getElementById("simGpu").value.trim();
    const sAvx2 = document.getElementById("simAvx2").checked;
    const sApple = document.getElementById("simApple").checked;
    if (sRam) params.set("simulate_ram", sRam);
    if (sVram) params.set("simulate_vram", sVram);
    if (sGpu) params.set("simulate_gpu", sGpu);
    if (sAvx2) params.set("simulate_avx2", "true");
    if (sApple) params.set("simulate_apple", "true");
    return `/api/scan?${params.toString()}`;
  }

  async function loadScan() {
    const data = await api(buildScanUrl());
    state.scanData = data;
    renderHardware(data.hardware, data.simulated);
    renderCandidates();
  }

  const RUNTIME_URLS = {
    onnxruntime: "https://onnxruntime.ai/getting-started",
    torch: "https://pytorch.org/get-started/locally/",
    llama_cpp: "https://github.com/abetlen/llama-cpp-python#installation",
    mlx: "https://ml-explore.github.io/mlx/build/html/install.html",
  };

  function renderHardware(hw, simulated) {
    const isa = [
      hw.has_sse4_1 && "SSE4.1",
      hw.has_sse4_2 && "SSE4.2",
      hw.has_avx && "AVX",
      hw.has_avx2 && "AVX2",
      hw.has_native_fp16 && "F16C",
    ].filter(Boolean).join(", ") || "Básica (até SSSE3)";
    const gpuStr = hw.gpus?.length ? hw.gpus.map((g) => `${g.name} (${g.vram_mb} MB)`).join(", ") : "Sem GPU computável";
    const rtLinks = Object.entries(hw.runtimes || {})
      .map(([k, v]) => {
        const url = RUNTIME_URLS[k] || "https://pypi.org/";
        const st = v.usable ? "OK" : "Baixar";
        return `<a class="runtime-chip-link" href="${url}" target="_blank" rel="noopener noreferrer" title="Abrir página de download/instalação de ${k}">${k}: ${st} ↗</a>`;
      })
      .join("");

    document.getElementById("hwSummaryGrid").innerHTML = `
      <div class="hw-stat"><div class="label">CPU ${simulated ? "(Simulado)" : ""}</div><div class="val">${hw.cpu_model}</div><div class="sub">${hw.cpu_cores_physical}C/${hw.cpu_threads_logical}T • ISA: ${isa}</div></div>
      <div class="hw-stat"><div class="label">Memória RAM &amp; Disco</div><div class="val">${(hw.ram_total_mb / 1024).toFixed(2)} GB RAM</div><div class="sub">${(hw.ram_available_mb / 1024).toFixed(2)} GB livre • Disco ${(hw.disk_free_mb / 1024).toFixed(1)} GB</div></div>
      <div class="hw-stat"><div class="label">GPU / Aceleração</div><div class="val">${hw.best_gpu_backend.toUpperCase()} (${hw.best_gpu_vram_mb} MB)</div><div class="sub">${gpuStr}</div></div>
      <div class="hw-stat"><div class="label">Runtimes Locais</div><div class="val">ONNX / Torch / GGUF</div><div class="runtime-links">${rtLinks || '<span class="sub">Sondagem desativada</span>'}</div></div>
    `;
  }

  function filteredViable() {
    if (!state.scanData) return [];
    return state.scanData.viable.filter((c) => {
      if (state.filter === "text") return !c.vision;
      if (state.filter === "vision") return c.vision;
      if (state.filter === "runnable") return c.runnable_now;
      if (state.filter === "cached") return c.cached;
      return true;
    });
  }

  function renderCandidates() {
    const list = filteredViable();
    const tbody = document.getElementById("candidatesBody");
    tbody.innerHTML = list.map((c) => {
      const checked = state.selectedIds.has(c.candidate_id) ? "checked" : "";
      const modBadge = c.vision ? '<span class="badge badge-vision">Visão</span>' : '<span class="badge badge-text">Texto/DOM</span>';
      const statusBadge = c.cached
        ? '<span class="badge badge-ok">Em Cache</span>'
        : c.runnable_now
          ? '<span class="badge badge-ok">Pronto</span>'
          : `<span class="badge badge-warn" title="${(c.warnings || []).join("; ")}">Falta Runtime</span>`;
      return `
        <tr>
          <td><input type="checkbox" class="cand-chk" data-id="${c.candidate_id}" ${checked}></td>
          <td><strong>${c.model_name}</strong> <a class="runtime-chip-link" href="https://huggingface.co/${c.quant_repo}" target="_blank" rel="noopener noreferrer" title="Abrir repositório no Hugging Face">HF ↗</a><div class="small muted mono">${c.candidate_id}</div></td>
          <td>${modBadge}</td>
          <td class="mono">${c.device.toUpperCase()}</td>
          <td><span class="badge badge-bits">${c.precision_bits}-bit</span> <span class="small">${c.precision} / ${c.format.toUpperCase()}</span></td>
          <td class="num mono">${c.size_mb.toFixed(1)}</td>
          <td class="small">${c.license}</td>
          <td>${statusBadge}</td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll(".cand-chk").forEach((el) => {
      el.addEventListener("change", () => {
        if (el.checked) state.selectedIds.add(el.dataset.id);
        else state.selectedIds.delete(el.dataset.id);
        updateFloatingBar();
      });
    });

    const rej = state.scanData?.rejected || [];
    document.getElementById("rejectedSummary").textContent = `Podados pelo Hardware (${rej.length})`;
    document.getElementById("rejectedBody").innerHTML = rej.map((c) => `
      <tr>
        <td class="mono small">${c.candidate_id}</td>
        <td class="num mono">${c.size_mb.toFixed(1)}</td>
        <td class="small">${(c.rejection_reasons || []).join("; ")}</td>
      </tr>
    `).join("");
    updateFloatingBar();
  }

  function updateFloatingBar() {
    const bar = document.getElementById("floatingQueueBar");
    const n = state.selectedIds.size;
    bar.classList.toggle("hidden", n === 0);
    document.getElementById("selectedCountLabel").textContent = `${n} selecionado(s)`;
    document.getElementById("benchQueueHint").textContent = n
      ? `${n} candidato(s) na fila para download/benchmark.`
      : "Selecione candidatos na aba Hardware & Modelos.";
  }

  async function loadReports(preferRunId = null) {
    const { runs } = await api("/api/reports");
    const sel = document.getElementById("runSelector");
    sel.innerHTML = runs.map((r) => `<option value="${r.run_id}">${r.run_id} (${r.ok_count}/${r.total_count} OK)</option>`).join("");
    const target = preferRunId || runs[0]?.run_id;
    if (target) {
      sel.value = target;
      await loadReportDetail(target);
    }
  }

  function renderCurrentCharts() {
    const results = state.currentReportData?.results || [];
    const logToggle = document.getElementById("benchLogScaleToggle");
    const logScale = logToggle ? Boolean(logToggle.checked) : true;
    LEBCACharts.renderLatencyVsHuman("chartLatency", "latencyExtLegend", results, { logScale });
    LEBCACharts.renderBatchingCurves("chartBatching", results, { logScale });
    LEBCACharts.renderMemoryVsSpeed("chartMemory", results, { logScale });
  }

  async function loadReportDetail(runId) {
    const detail = await api(`/api/reports/${runId}`);
    state.currentRunId = runId;
    state.currentReportData = detail.data;
    const results = detail.data.results || [];

    const okText = results.filter((r) => r.status === "ok" && !r.vision).sort((a, b) => a.seq_p50_ms - b.seq_p50_ms);
    const okVis = results.filter((r) => r.status === "ok" && r.vision).sort((a, b) => a.seq_p50_ms - b.seq_p50_ms);
    const bestT = okText[0];
    const bestV = okVis[0];
    const maxRam = Math.max(0, ...results.map((r) => r.peak_ram_mb || 0));

    document.getElementById("benchKpis").innerHTML = `
      <div class="kpi-card"><div class="k-label">Melhor Texto / DOM</div><div class="k-val">${bestT ? `${bestT.seq_p50_ms.toFixed(1)} ms` : "—"}</div><div class="k-sub">${bestT ? `${bestT.model_name} (${bestT.vs_human_click_ratio}x vs humano)` : "Sem execução"}</div></div>
      <div class="kpi-card"><div class="k-label">Melhor Visão</div><div class="k-val">${bestV ? `${bestV.seq_p50_ms.toFixed(1)} ms` : "—"}</div><div class="k-sub">${bestV ? bestV.model_name : "Sem execução"}</div></div>
      <div class="kpi-card"><div class="k-label">Pico de Memória</div><div class="k-val">${maxRam ? `${maxRam.toFixed(0)} MB` : "—"}</div><div class="k-sub">RSS máximo medido</div></div>
      <div class="kpi-card"><div class="k-label">Referencial Humano UI</div><div class="k-val">650 ms</div><div class="k-sub">Meta tempo real local: &lt;50 ms</div></div>
    `;

    renderCurrentCharts();

    document.getElementById("benchDetailsBody").innerHTML = results.map((r) => {
      const batchesTxt = (r.batches || []).map((b) => `B=${b.batch_size}: ${b.decisions_per_sec} dec/s (${b.p50_ms}ms)`).join(" | ");
      return `
        <tr>
          <td class="mono small">${r.candidate_id}</td>
          <td>${r.vision ? "Sim" : "Não"}</td>
          <td class="num mono">${r.status === "ok" ? r.load_time_s.toFixed(2) : "—"}</td>
          <td class="num mono">${r.status === "ok" ? `${r.peak_ram_mb.toFixed(1)} MB` : "—"}</td>
          <td class="num mono">${r.status === "ok" ? `${r.seq_p50_ms.toFixed(2)} ms` : r.status}</td>
          <td class="num mono">${r.status === "ok" ? `${r.seq_p95_ms.toFixed(2)} ms` : "—"}</td>
          <td class="num mono">${r.status === "ok" ? r.max_decisions_per_sec.toFixed(2) : "—"}</td>
          <td class="num mono">${r.status === "ok" ? `${r.vs_human_click_ratio}x` : "—"}</td>
          <td class="small muted">${r.status === "ok" ? batchesTxt : (r.error || "")}</td>
        </tr>
      `;
    }).join("");

    const pngs = (detail.files || []).filter((f) => f.endsWith(".png"));
    document.getElementById("pngGallery").innerHTML = pngs.map((f) => `<img src="/api/reports/${runId}/files/${f}" alt="${f}">`).join("");
  }

  async function startBenchmark() {
    const ids = [...state.selectedIds];
    if (!ids.length) {
      alert("Selecione pelo menos 1 candidato na aba Hardware & Modelos.");
      switchTab("hardware");
      return;
    }
    const batches = document.getElementById("benchBatches").value.split(",").map((x) => parseInt(x.trim(), 10)).filter((n) => n > 0);
    const warmup = parseInt(document.getElementById("benchWarmup").value, 10) || 1;
    const runs = parseInt(document.getElementById("benchRuns").value, 10) || 4;

    const card = document.getElementById("liveProgressCard");
    const logEl = document.getElementById("liveLog");
    card.classList.remove("hidden");
    logEl.innerHTML = "";

    const { job_id, total } = await api("/api/benchmark/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ candidate_ids: ids, batches, warmup, runs }),
    });

    const es = new EventSource(`/api/benchmark/events/${job_id}`);
    es.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "progress") {
        document.getElementById("liveStageTitle").textContent = `[${msg.index}/${msg.total}] ${msg.candidate_id}`;
        logEl.innerHTML += `<div>${msg.message}</div>`;
      } else if (msg.type === "candidate_done") {
        const pct = Math.round((msg.index / total) * 100);
        document.getElementById("liveProgressFill").style.width = `${pct}%`;
        document.getElementById("liveProgressPct").textContent = `${pct}%`;
        logEl.innerHTML += `<div>✓ ${msg.candidate_id} -> ${msg.status} (${msg.seq_p50_ms || 0} ms)</div>`;
      } else if (msg.type === "complete") {
        es.close();
        document.getElementById("liveStageTitle").textContent = "Benchmark concluído!";
        await loadReports(msg.run_id);
        await refreshStatus();
      } else if (msg.type === "error") {
        es.close();
        logEl.innerHTML += `<div style="color:var(--red)">Erro: ${msg.message}</div>`;
      }
      logEl.scrollTop = logEl.scrollHeight;
    };
  }

  async function loadModelsAndCache() {
    const [active, cache, reports] = await Promise.all([
      api("/api/models/active"),
      api("/api/cache"),
      api("/api/reports"),
    ]);
    state.activeModels = active;
    state.cacheEntries = cache.entries || [];

    let reportResults = [];
    if (reports.runs?.length) {
      const det = await api(`/api/reports/${reports.runs[0].run_id}`);
      reportResults = det.data.results || [];
    }
    const byId = Object.fromEntries(reportResults.map((r) => [r.candidate_id, r]));

    const textOpts = state.cacheEntries.filter((e) => !e.candidate_id.endsWith("vis1"));
    const visOpts = state.cacheEntries.filter((e) => e.candidate_id.endsWith("vis1"));

    const renderRadio = (containerId, groupName, items, currentId) => {
      const host = document.getElementById(containerId);
      const cards = items.map((e) => {
        const r = byId[e.candidate_id];
        const sel = e.candidate_id === currentId ? "checked" : "";
        const meta = r && r.status === "ok" ? `P50: ${r.seq_p50_ms.toFixed(1)} ms • RAM: ${r.peak_ram_mb.toFixed(0)} MB` : `${e.size_mb} MB em disco`;
        return `
          <label class="radio-card ${sel ? "selected" : ""}">
            <input type="radio" name="${groupName}" value="${e.candidate_id}" ${sel}>
            <div><div class="mono small"><strong>${e.candidate_id}</strong></div><div class="small muted">${meta}</div></div>
          </label>
        `;
      });
      cards.push(`
        <label class="radio-card ${!currentId ? "selected" : ""}">
          <input type="radio" name="${groupName}" value="" ${!currentId ? "checked" : ""}>
          <div><strong>Nenhum</strong><div class="small muted">Desativar esta modalidade</div></div>
        </label>
      `);
      host.innerHTML = cards.join("");
    };

    renderRadio("textSelectorList", "activeText", textOpts, active.text_model?.candidate_id);
    renderRadio("visionSelectorList", "activeVision", visOpts, active.vision_model?.candidate_id);

    document.getElementById("cacheTotalLabel").textContent = `${cache.total_mb} MB total`;
    document.getElementById("cacheBody").innerHTML = state.cacheEntries.map((e) => `
      <tr>
        <td class="mono small">${e.candidate_id}</td>
        <td class="num mono">${e.size_mb.toFixed(2)}</td>
        <td class="small muted mono">${e.path}</td>
        <td class="num"><button class="btn btn-ghost danger-text del-cache" data-id="${e.candidate_id}">Remover</button></td>
      </tr>
    `).join("");

    document.querySelectorAll(".del-cache").forEach((b) => {
      b.addEventListener("click", async () => {
        await api(`/api/cache/${b.dataset.id}`, { method: "DELETE" });
        await loadModelsAndCache();
        await refreshStatus();
      });
    });
  }

  async function saveActiveSelection(cleanupUnselected = false) {
    const tVal = document.querySelector('input[name="activeText"]:checked')?.value || null;
    const vVal = document.querySelector('input[name="activeVision"]:checked')?.value || null;
    await api("/api/models/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text_candidate_id: tVal,
        vision_candidate_id: vVal,
        cleanup_unselected: cleanupUnselected,
      }),
    });
    await refreshStatus();
    await loadModelsAndCache();
  }

  function wireEvents() {
    document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.getElementById("themeToggle").addEventListener("click", toggleTheme);
    document.getElementById("toggleSimBtn").addEventListener("click", () => document.getElementById("simDrawer").classList.toggle("hidden"));
    document.getElementById("refreshScanBtn").addEventListener("click", loadScan);
    document.getElementById("applySimBtn").addEventListener("click", loadScan);
    document.getElementById("sortSelect").addEventListener("change", (e) => {
      state.sortBy = e.target.value;
      loadScan();
    });

    document.querySelectorAll("#filterPills .chip").forEach((c) => {
      c.addEventListener("click", () => {
        document.querySelectorAll("#filterPills .chip").forEach((x) => x.classList.remove("active"));
        c.classList.add("active");
        state.filter = c.dataset.filter;
        if (state.filter === "commercial") loadScan();
        else renderCandidates();
      });
    });

    document.querySelectorAll(".sim-preset").forEach((b) => {
      b.addEventListener("click", () => {
        const p = b.dataset.preset;
        document.getElementById("simRam").value = p === "real" ? "" : p === "win_rx580" ? "24" : p === "mac_m3" ? "16" : "32";
        document.getElementById("simVram").value = p === "real" ? "" : p === "win_rx580" ? "4" : p === "mac_m3" ? "12" : "24";
        document.getElementById("simGpu").value = p === "win_rx580" ? "AMD Radeon RX 580" : p === "rtx_4090" ? "NVIDIA RTX 4090" : "";
        document.getElementById("simAvx2").checked = p === "win_rx580" || p === "rtx_4090";
        document.getElementById("simApple").checked = p === "mac_m3";
        loadScan();
      });
    });

    document.getElementById("selectAllCandidates").addEventListener("change", (e) => {
      filteredViable().forEach((c) => {
        if (e.target.checked) state.selectedIds.add(c.candidate_id);
        else state.selectedIds.delete(c.candidate_id);
      });
      renderCandidates();
    });

    document.getElementById("sendToBenchmarkBtn").addEventListener("click", () => switchTab("benchmark"));
    document.getElementById("startBenchmarkBtn").addEventListener("click", startBenchmark);
    document.getElementById("runSelector").addEventListener("change", (e) => loadReportDetail(e.target.value));
    document.getElementById("benchLogScaleToggle").addEventListener("change", renderCurrentCharts);
    document.getElementById("saveSelectionBtn").addEventListener("click", () => saveActiveSelection(false));
    document.getElementById("cleanupUnselectedBtn").addEventListener("click", () => {
      if (confirm("Remover do disco todos os modelos em cache que NÃO estão selecionados acima?")) {
        saveActiveSelection(true);
      }
    });

    // Phase 3 Agent Tab (current research + debug toggle + memory slider + .txt export)
    document.getElementById("debugModeToggle").addEventListener("change", (e) => {
      state.debugMode = Boolean(e.target.checked);
      syncDebugControls();
    });
    document.getElementById("createDemoPlanBtn").addEventListener("click", async () => {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "nutrients" }),
      });
      await setCurrentPlan(created.objective_id);
    });
    document.getElementById("createLivePlanBtn").addEventListener("click", async () => {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "live_wikipedia" }),
      });
      await setCurrentPlan(created.objective_id);
    });
    document.getElementById("toggleJsonPlanBtn").addEventListener("click", () => {
      document.getElementById("jsonPlanDrawer").classList.toggle("hidden");
    });
    document.getElementById("submitJsonPlanBtn").addEventListener("click", async () => {
      const plan = JSON.parse(document.getElementById("jsonPlanInput").value);
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan }),
      });
      document.getElementById("jsonPlanDrawer").classList.add("hidden");
      await setCurrentPlan(created.objective_id);
    });
    document.getElementById("clearPlanViewBtn").addEventListener("click", () => {
      state.currentObjectiveId = null;
      state.currentSnapshot = null;
      state.liveState = { phase: "idle", activeCursor: null, lastTick: null, selectedStepId: null };
      renderCurrentWorkspace();
    });
    document.getElementById("saveResultTxtBtn").addEventListener("click", exportCurrentResultTxt);
    document.getElementById("planMemWindow").addEventListener("input", async (e) => {
      const val = parseInt(e.target.value, 10) || 30;
      document.getElementById("planMemValue").textContent = `${val} entradas`;
      if (state.currentObjectiveId && state.liveState.phase !== "thinking" && state.liveState.phase !== "running") {
        await setCurrentPlan(state.currentObjectiveId);
      }
    });
    document.getElementById("planNavTechSelect").addEventListener("change", () => { syncNavControls(); syncDownloadLinks(); });
    document.getElementById("planBrowserSelect").addEventListener("change", syncDownloadLinks);
    document.getElementById("planHeadlessToggle").addEventListener("change", syncNavControls);
    document.getElementById("runPlanBtn").addEventListener("click", runCurrentPlan);
    document.getElementById("stopPlanBtn").addEventListener("click", async () => {
      if (state.currentObjectiveId) {
        await api(`/api/plans/${state.currentObjectiveId}/stop`, { method: "POST" });
      }
    });

    // Phase 4: System 2 LLM Composer, Vision SoM & MCP Tab
    document.getElementById("llmProviderSelect").addEventListener("change", (e) => {
      const urlInput = document.getElementById("llmBaseUrlInput");
      if (e.target.value === "ollama") urlInput.placeholder = "http://127.0.0.1:11434/v1";
      else if (e.target.value === "lmstudio") urlInput.placeholder = "http://127.0.0.1:1234/v1";
      else urlInput.placeholder = "URL customizada (opcional)";
      syncDownloadLinks();
    });
    document.getElementById("generateLlmPlanBtn").addEventListener("click", async () => {
      const prompt = document.getElementById("llmPromptInput").value.trim();
      if (!prompt) return;
      const provider = document.getElementById("llmProviderSelect").value;
      const apiKey = document.getElementById("llmApiKeyInput").value.trim() || null;
      const model = document.getElementById("llmModelInput").value.trim() || null;
      const baseUrl = document.getElementById("llmBaseUrlInput").value.trim() || null;
      try {
        const res = await api("/api/llm/plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, provider, api_key: apiKey, model, base_url: baseUrl, auto_save: true }),
        });
        await setCurrentPlan(res.objective_id);
      } catch (err) {
        alert(`Erro ao gerar plano (${provider}): ${err.message}`);
      }
    });
    document.getElementById("recordVisionBtn").addEventListener("click", toggleVisionRecording);
    document.getElementById("decideVisionBtn").addEventListener("click", decideVision);
    document.getElementById("visionFeedModeSlider").addEventListener("input", (e) => {
      state.visionFeedMode = parseInt(e.target.value, 10);
      syncVisionControls();
      if (state.visionFeedMode === 2 && !state.visionPaused) loadVisionSnapshot();
    });
    document.querySelectorAll(".vision-slider-labels span[data-vmode]").forEach((lbl) => {
      lbl.addEventListener("click", () => {
        state.visionFeedMode = parseInt(lbl.dataset.vmode, 10);
        document.getElementById("visionFeedModeSlider").value = String(state.visionFeedMode);
        syncVisionControls();
        if (state.visionFeedMode === 2 && !state.visionPaused) loadVisionSnapshot();
      });
    });
    document.getElementById("visionPauseBtn").addEventListener("click", () => {
      state.visionPaused = !state.visionPaused;
      syncVisionControls();
    });
    document.getElementById("runMcpToolBtn").addEventListener("click", runMcpToolTest);

    window.addEventListener("resize", () => {
      LEBCAGraph.redrawEdges(document.getElementById("planGraphHost"));
    });

    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.key >= "1" && e.key <= "5") {
        e.preventDefault();
        switchTab(["hardware", "benchmark", "models", "agent", "mcp"][parseInt(e.key, 10) - 1]);
      } else if (e.ctrlKey && e.key.toLowerCase() === "t") {
        e.preventDefault();
        toggleTheme();
      }
    });
  }

  async function setCurrentPlan(objId) {
    const w = parseInt(document.getElementById("planMemWindow").value, 10) || 30;
    const snap = await api(`/api/plans/${objId}?memory_window=${w}`);
    state.currentObjectiveId = objId;
    state.currentSnapshot = snap;
    state.liveState = { phase: "idle", activeCursor: null, lastTick: null, selectedStepId: snap.steps?.[0]?.step_id || null };
    renderCurrentWorkspace();
  }

  function renderCurrentWorkspace(dom = null) {
    const snap = state.currentSnapshot;
    const graphHost = document.getElementById("planGraphHost");
    LEBCAGraph.render(graphHost, snap, state.liveState, (stepId) => {
      state.liveState.selectedStepId = stepId;
      LEBCAGraph.render(graphHost, state.currentSnapshot, state.liveState, null);
    });

    const saveBtn = document.getElementById("saveResultTxtBtn");
    const finEl = document.getElementById("planFinalAnswer");
    const badgeEl = document.getElementById("planStatusBadge");

    if (!snap) {
      badgeEl.textContent = "AGUARDANDO";
      document.getElementById("agentLogCount").textContent = "0 entradas";
      document.getElementById("agentAvgLatency").textContent = "— ms médio";
      document.getElementById("agentDecisionLog").innerHTML = "";
      finEl.textContent = "Crie ou execute uma pesquisa para visualizar o texto capturado e o resultado consolidado aqui.";
      saveBtn.disabled = true;
      return;
    }

    badgeEl.textContent = snap.status.toUpperCase();
    const decs = snap.recent_decisions || [];
    document.getElementById("agentLogCount").textContent = `${decs.length} entradas`;
    if (decs.length) {
      const avgMs = decs.reduce((acc, d) => acc + (Number(d.latency_ms) || 0), 0) / decs.length;
      document.getElementById("agentAvgLatency").textContent = `${avgMs.toFixed(0)} ms médio`;
    } else {
      document.getElementById("agentAvgLatency").textContent = "— ms médio";
    }

    const logEl = document.getElementById("agentDecisionLog");
    logEl.innerHTML = decs
      .map((d) => `<div>#${d.iteration} <strong>${d.chosen_action}</strong> (${(d.confidence * 100).toFixed(0)}% | ${d.latency_ms}ms) → ${d.env_result}</div>`)
      .join("");
    logEl.scrollTop = logEl.scrollHeight;

    if (dom) {
      document.getElementById("agentDomUrl").textContent = dom.url || "about:blank";
      document.getElementById("agentDomTabs").innerHTML = (dom.tabs || []).map((t, i) => `<span class="chip ${i === dom.active_tab_index ? "active" : ""}">${t}</span>`).join("");
      document.getElementById("agentDomElements").innerHTML = (dom.elements || []).map((e) => `<span class="badge badge-bits">[${e.id}] ${e.text}</span>`).join("");
    }

    const stepOutputs = (snap.steps || [])
      .filter((s) => s.collected_output)
      .map((s) => `[${s.topic}]\n${s.collected_output}`)
      .join("\n\n");
    const outputText = snap.final_answer || stepOutputs;
    if (outputText) {
      finEl.textContent = outputText;
      saveBtn.disabled = false;
    } else {
      finEl.textContent = snap.status === "pending"
        ? "Pesquisa pronta. Clique em 'Executar Loop' para iniciar."
        : "Executando passos e aguardando captura de texto...";
      saveBtn.disabled = true;
    }
  }

  function exportCurrentResultTxt() {
    const snap = state.currentSnapshot;
    if (!snap) return;
    const activeTxt = state.activeModels?.text_model?.candidate_id || "ativo (Meus Modelos)";
    const navLabel = document.getElementById("planNavTechSelect").selectedOptions?.[0]?.textContent || "";
    const memVal = document.getElementById("planMemWindow").value;

    const lines = [
      "=== LEBCA — Resultado da Pesquisa ===",
      `Objetivo: ${snap.title}`,
      `Status: ${snap.status.toUpperCase()}`,
      `Modelo System 1: ${activeTxt}`,
      `Navegação: ${navLabel} | Memória: ${memVal} entradas`,
      `Exportado em: ${new Date().toLocaleString()}`,
      "",
      "--- Textos Capturados por Passo ---",
    ];
    (snap.steps || []).forEach((s, i) => {
      lines.push(`\n[${i + 1}] ${s.title} (${s.topic}) — ${s.status}`);
      lines.push(s.collected_output || "(nenhum texto capturado)");
    });
    if (snap.final_answer) {
      lines.push("\n--- Resumo Consolidado ---");
      lines.push(snap.final_answer);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    a.href = url;
    a.download = `lebca_pesquisa_${stamp}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  const LLM_PROVIDER_URLS = {
    openai: "https://platform.openai.com/api-keys",
    anthropic: "https://console.anthropic.com/settings/keys",
    gemini: "https://aistudio.google.com/apikey",
    ollama: "https://ollama.com/download",
    lmstudio: "https://lmstudio.ai/download",
  };

  function syncDownloadLinks() {
    const llmVal = document.getElementById("llmProviderSelect")?.value;
    const llmLink = document.getElementById("llmProviderLink");
    if (llmLink) {
      const url = LLM_PROVIDER_URLS[llmVal];
      llmLink.classList.toggle("hidden", !url);
      if (url) llmLink.href = url;
    }

    const techVal = document.getElementById("planNavTechSelect")?.value;
    const techLink = document.getElementById("planNavTechLink");
    if (techLink) {
      const fallbackTech = {
        marionette: "https://www.mozilla.org/firefox/all/",
        http_dom: "https://www.python-httpx.org/",
        playwright: "https://playwright.dev/python/docs/intro",
      };
      const url = state.browserCaps?.technologies?.[techVal]?.download_url || fallbackTech[techVal];
      techLink.classList.toggle("hidden", !url);
      if (url) techLink.href = url;
    }

    const brVal = document.getElementById("planBrowserSelect")?.value;
    const brLink = document.getElementById("planBrowserLink");
    if (brLink) {
      const fallbackBr = {
        firefox: "https://www.mozilla.org/firefox/all/",
        chromium: "https://www.chromium.org/getting-involved/download-chromium/",
        webkit: "https://playwright.dev/python/docs/browsers",
      };
      const brDisabled = document.getElementById("planBrowserSelect")?.disabled;
      const url = state.browserCaps?.browsers?.[brVal]?.download_url || fallbackBr[brVal];
      brLink.classList.toggle("hidden", Boolean(brDisabled) || !url);
      if (url) brLink.href = url;
    }
  }

  function syncVisionControls() {
    const wrap = document.getElementById("visionPreviewWrap");
    const slider = document.getElementById("visionFeedModeSlider");
    const pauseBtn = document.getElementById("visionPauseBtn");
    if (!wrap || !slider || !pauseBtn) return;

    slider.value = String(state.visionFeedMode);
    wrap.classList.toggle("hidden", state.visionFeedMode === 0);
    document.querySelectorAll(".vision-slider-labels span[data-vmode]").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.vmode) === state.visionFeedMode);
    });
    pauseBtn.textContent = state.visionPaused ? "Retomar" : "Pausar";
    pauseBtn.classList.toggle("btn-paused", state.visionPaused);
  }

  function syncDebugControls() {
    const simWrap = document.getElementById("debugSimEngineWrap");
    const simChk = document.getElementById("debugSimEngineToggle");
    if (simWrap && simChk) {
      simWrap.classList.toggle("hidden", !state.debugMode);
      if (!state.debugMode) simChk.checked = false;
    }
    const decBtn = document.getElementById("decideVisionBtn");
    if (decBtn) decBtn.classList.toggle("hidden", !state.debugMode);

    const llmSel = document.getElementById("llmProviderSelect");
    const hasDebugLlm = Array.from(llmSel.options).some((o) => o.value === "local_template");
    if (state.debugMode && !hasDebugLlm) {
      const opt = document.createElement("option");
      opt.value = "local_template";
      opt.textContent = "Simulador sem LLM — Parser Heurístico (Debug)";
      llmSel.appendChild(opt);
    } else if (!state.debugMode && hasDebugLlm) {
      if (llmSel.value === "local_template") llmSel.value = "openai";
      Array.from(llmSel.options).forEach((o) => {
        if (o.value === "local_template") o.remove();
      });
    }

    const techSel = document.getElementById("planNavTechSelect");
    const hasSimOpt = Array.from(techSel.options).some((o) => o.value === "simulated");
    if (state.debugMode && !hasSimOpt) {
      const opt = document.createElement("option");
      opt.value = "simulated";
      opt.textContent = "Simulador de Navegador Offline (Debug)";
      techSel.appendChild(opt);
    } else if (!state.debugMode && hasSimOpt) {
      if (techSel.value === "simulated") {
        techSel.value = state.browserCaps?.defaults?.nav_tech || "marionette";
      }
      Array.from(techSel.options).forEach((o) => {
        if (o.value === "simulated") o.remove();
      });
    }
    syncNavControls();
    syncDownloadLinks();
  }

  async function loadBrowserCapabilities() {
    if (state.browserCaps) {
      syncNavControls();
      return;
    }
    try {
      const caps = await api("/api/browser/capabilities");
      state.browserCaps = caps;
      const techSel = document.getElementById("planNavTechSelect");
      const brSel = document.getElementById("planBrowserSelect");

      Array.from(techSel.options).forEach((opt) => {
        const info = caps.technologies?.[opt.value];
        if (info) {
          opt.textContent = info.available ? info.label : `${info.label} (não instalado)`;
        }
      });
      Array.from(brSel.options).forEach((opt) => {
        const info = caps.browsers?.[opt.value];
        if (info) {
          opt.textContent = info.available ? info.label : `${info.label} (não instalado)`;
        }
      });

      if (caps.defaults?.nav_tech) techSel.value = caps.defaults.nav_tech;
      if (caps.defaults?.browser) brSel.value = caps.defaults.browser;
      document.getElementById("planHeadlessToggle").checked = Boolean(caps.defaults?.headless);
      syncNavControls();
      syncDownloadLinks();
    } catch {}
  }

  function syncNavControls() {
    const tech = document.getElementById("planNavTechSelect").value;
    const brSel = document.getElementById("planBrowserSelect");
    const hdToggle = document.getElementById("planHeadlessToggle");

    if (tech === "http_dom" || tech === "simulated") {
      brSel.disabled = true;
      hdToggle.checked = true;
      hdToggle.disabled = true;
    } else if (tech === "marionette") {
      brSel.disabled = false;
      brSel.value = "firefox";
      Array.from(brSel.options).forEach((opt) => {
        opt.disabled = opt.value !== "firefox";
      });
      hdToggle.disabled = false;
    } else {
      brSel.disabled = false;
      Array.from(brSel.options).forEach((opt) => {
        opt.disabled = false;
      });
      hdToggle.disabled = false;
    }
  }

  async function runCurrentPlan() {
    if (!state.currentObjectiveId) {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "live_wikipedia" }),
      });
      await setCurrentPlan(created.objective_id);
    }
    const useSim = state.debugMode && Boolean(document.getElementById("debugSimEngineToggle")?.checked);
    const engine = useSim ? "simulated" : "laya_onnx";
    const navTech = document.getElementById("planNavTechSelect").value;
    const browser = document.getElementById("planBrowserSelect").value;
    const headless = document.getElementById("planHeadlessToggle").checked;
    const mem = parseInt(document.getElementById("planMemWindow").value, 10) || 30;
    let jobRes;
    try {
      jobRes = await api(`/api/plans/${state.currentObjectiveId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine,
          candidate_id: null,
          nav_tech: navTech,
          browser,
          headless,
          keep_browser_open: !headless,
          memory_window: mem,
        }),
      });
    } catch (err) {
      alert(`Configuração inválida: ${err.message}`);
      return;
    }
    const es = new EventSource(`/api/plans/events/${jobRes.job_id}`);
    es.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.snapshot) state.currentSnapshot = msg.snapshot;
      if (msg.type === "thinking") {
        state.liveState = {
          ...state.liveState,
          phase: "thinking",
          activeCursor: msg.cursor || null,
          selectedStepId: msg.cursor?.step_id || state.liveState.selectedStepId,
        };
        renderCurrentWorkspace(msg.dom || null);
      } else if (msg.type === "step_tick") {
        const nextCur = msg.next_cursor || msg.cursor || null;
        state.liveState = {
          phase: "running",
          activeCursor: nextCur,
          lastTick: msg,
          selectedStepId: nextCur?.step_id || state.liveState.selectedStepId,
        };
        renderCurrentWorkspace(msg.dom || null);
        if ((state.visionFeedMode === 2 || state.visionRecording) && !state.visionPaused) {
          const cap = `Passo #${msg.iteration} — ${msg.action} (${(msg.confidence * 100).toFixed(0)}%)`;
          const sub = msg.dom?.url || msg.env_result || "";
          loadVisionSnapshot(cap, sub);
        }
      } else if (msg.type === "complete" || msg.type === "escalated" || msg.type === "stopped" || msg.type === "error") {
        es.close();
        state.liveState = {
          ...state.liveState,
          phase: msg.type,
          activeCursor: msg.cursor || state.liveState.activeCursor,
        };
        if (msg.type === "error" && msg.message) {
          document.getElementById("planFinalAnswer").textContent = `Erro na execução: ${msg.message}`;
        }
        renderCurrentWorkspace();
      }
    };
  }

  async function loadVisionSnapshot(caption = "Captura da tela", subtitle = "") {
    const obs = await api("/api/vision/snapshot");
    document.getElementById("visionSomImg").src = `data:image/png;base64,${obs.image_png_b64}`;
    document.getElementById("visionDecisionMeta").textContent = `${obs.source} (${obs.width}x${obs.height}) • ${obs.elements.length} caixas Set-of-Mark`;
    if (state.visionRecording && !state.visionPaused) {
      state.recordedFrames.push({
        image_png_b64: obs.image_png_b64,
        caption,
        subtitle,
        timestamp: new Date().toLocaleTimeString(),
      });
      const btn = document.getElementById("recordVisionBtn");
      if (btn) btn.textContent = `Parar Captura (${state.recordedFrames.length})`;
    }
  }

  async function toggleVisionRecording() {
    const btn = document.getElementById("recordVisionBtn");
    const metaEl = document.getElementById("visionDecisionMeta");
    if (!state.visionRecording) {
      state.visionRecording = true;
      state.recordedFrames = [];
      btn.classList.remove("btn-primary");
      btn.classList.add("btn-ghost", "btn-recording");
      btn.textContent = "Parar Captura (0)";
      await loadVisionSnapshot("Início da captura", state.currentSnapshot?.title || "Sessão LEBCA");
      return;
    }

    state.visionRecording = false;
    btn.classList.remove("btn-ghost", "btn-recording");
    btn.classList.add("btn-primary");
    btn.textContent = "Capturar (.pptx)";

    if (!state.recordedFrames.length) {
      metaEl.textContent = "Nenhum frame capturado.";
      return;
    }
    const count = state.recordedFrames.length;
    metaEl.textContent = `Gerando PowerPoint (.pptx) com ${count} frame(s)...`;
    try {
      const resp = await fetch("/api/vision/export-pptx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: state.currentSnapshot?.title || "LEBCA — Captura de Frames",
          frames: state.recordedFrames,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      a.href = url;
      a.download = `lebca_captura_${stamp}.pptx`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      metaEl.textContent = `✓ PowerPoint salvo com ${count} frame(s) (.pptx)!`;
    } catch (err) {
      metaEl.textContent = `Erro ao gerar .pptx: ${err.message}`;
    }
  }

  async function decideVision() {
    const engine = state.debugMode ? "simulated" : "laya_vision_onnx";
    const metaEl = document.getElementById("visionDecisionMeta");
    if (!state.debugMode) {
      metaEl.textContent = "Inferindo modelo de visão real (aguarde)...";
    }
    try {
      const res = await api("/api/vision/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine }),
      });
      document.getElementById("visionSomImg").src = `data:image/png;base64,${res.observation.image_png_b64}`;
      metaEl.textContent =
        `Escolhido: ${res.chosen} -> clique (${res.element.cx}, ${res.element.cy}) | conf=${(res.confidence * 100).toFixed(0)}% | ${res.latency_ms}ms (${res.engine})`;
    } catch (err) {
      metaEl.textContent = `Erro na visão: ${err.message}`;
    }
  }

  async function loadMcpTab() {
    const [cfg, proto] = await Promise.all([api("/api/mcp/config"), api("/api/llm/protocol")]);
    document.getElementById("mcpStdioConfig").textContent = JSON.stringify(cfg.configs.mcp_stdio, null, 2);
    document.getElementById("mcpHttpConfig").textContent = JSON.stringify(cfg.configs.mcp_http, null, 2);
    document.getElementById("mcpProtocolPrompt").textContent = proto.system2_prompt;
    const sel = document.getElementById("mcpToolSelect");
    if (!sel.options.length) {
      sel.innerHTML = (cfg.tools || []).map((t) => `<option value="${t.name}">${t.name}</option>`).join("");
    }
  }

  async function runMcpToolTest() {
    const name = document.getElementById("mcpToolSelect").value;
    const args = JSON.parse(document.getElementById("mcpToolArgs").value || "{}");
    const resp = await api("/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }),
    });
    document.getElementById("mcpToolOutput").textContent = JSON.stringify(resp, null, 2);
  }

  async function init() {
    wireEvents();
    await refreshStatus();
    await loadScan();
    await loadReports();
    await loadBrowserCapabilities();
    syncDebugControls();
    syncVisionControls();
    renderCurrentWorkspace();
    setInterval(refreshStatus, 10000);
  }

  init();
})();
