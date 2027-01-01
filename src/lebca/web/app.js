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
    browserCaps: null,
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
    if (tabName === "agent") { loadPlans(); loadVisionSnapshot(); loadBrowserCapabilities(); }
    if (tabName === "mcp") loadMcpTab();
  }

  function toggleTheme() {
    const root = document.documentElement;
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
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
      document.getElementById("pillRam").textContent = `${(s.ram_used_mb / 1024).toFixed(1)}/${(s.ram_total_mb / 1024).toFixed(1)} GB`;
      document.getElementById("agentTextModel").textContent = state.activeModels.text_model?.candidate_id || "—";
      document.getElementById("agentVisionModel").textContent = state.activeModels.vision_model?.candidate_id || "—";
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

  function renderHardware(hw, simulated) {
    const isa = [
      hw.has_sse4_1 && "SSE4.1",
      hw.has_sse4_2 && "SSE4.2",
      hw.has_avx && "AVX",
      hw.has_avx2 && "AVX2",
      hw.has_native_fp16 && "F16C",
    ].filter(Boolean).join(", ") || "Básica (até SSSE3)";
    const gpuStr = hw.gpus?.length ? hw.gpus.map((g) => `${g.name} (${g.vram_mb} MB)`).join(", ") : "Sem GPU computável";
    const rtStr = Object.entries(hw.runtimes || {})
      .map(([k, v]) => `${k}: ${v.usable ? "OK" : "—"}`)
      .join(" • ");

    document.getElementById("hwSummaryGrid").innerHTML = `
      <div class="hw-stat"><div class="label">CPU ${simulated ? "(Simulado)" : ""}</div><div class="val">${hw.cpu_model}</div><div class="sub">${hw.cpu_cores_physical}C/${hw.cpu_threads_logical}T • ISA: ${isa}</div></div>
      <div class="hw-stat"><div class="label">Memória RAM &amp; Disco</div><div class="val">${(hw.ram_total_mb / 1024).toFixed(2)} GB RAM</div><div class="sub">${(hw.ram_available_mb / 1024).toFixed(2)} GB livre • Disco ${(hw.disk_free_mb / 1024).toFixed(1)} GB</div></div>
      <div class="hw-stat"><div class="label">GPU / Aceleração</div><div class="val">${hw.best_gpu_backend.toUpperCase()} (${hw.best_gpu_vram_mb} MB)</div><div class="sub">${gpuStr}</div></div>
      <div class="hw-stat"><div class="label">Runtimes Locais</div><div class="val">ONNX / Torch</div><div class="sub">${rtStr || "Sondagem desativada"}</div></div>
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
          <td><strong>${c.model_name}</strong><div class="small muted mono">${c.candidate_id}</div></td>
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

    LEBCACharts.renderLatencyVsHuman(document.getElementById("svgChartLatency"), results);
    LEBCACharts.renderBatchingCurves(document.getElementById("svgChartBatching"), results);
    LEBCACharts.renderMemoryVsSpeed(document.getElementById("svgChartMemory"), results);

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
    document.getElementById("saveSelectionBtn").addEventListener("click", () => saveActiveSelection(false));
    document.getElementById("cleanupUnselectedBtn").addEventListener("click", () => {
      if (confirm("Remover do disco todos os modelos em cache que NÃO estão selecionados acima?")) {
        saveActiveSelection(true);
      }
    });

    // Phase 3 Agent Tab
    document.getElementById("createDemoPlanBtn").addEventListener("click", async () => {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "nutrients" }),
      });
      await loadPlans(created.objective_id);
    });
    document.getElementById("createLivePlanBtn").addEventListener("click", async () => {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "live_wikipedia" }),
      });
      await loadPlans(created.objective_id);
    });
    document.getElementById("planNavTechSelect").addEventListener("change", syncNavControls);
    document.getElementById("planHeadlessToggle").addEventListener("change", syncNavControls);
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
      await loadPlans(created.objective_id);
    });
    document.getElementById("planSelector").addEventListener("change", (e) => loadPlanDetail(e.target.value));
    document.getElementById("runPlanBtn").addEventListener("click", runCurrentPlan);
    document.getElementById("stopPlanBtn").addEventListener("click", async () => {
      if (state.currentObjectiveId) {
        await api(`/api/plans/${state.currentObjectiveId}/stop`, { method: "POST" });
      }
    });

    // Phase 4: System 2 LLM Composer, Vision SoM & MCP Tab
    document.getElementById("generateLlmPlanBtn").addEventListener("click", async () => {
      const prompt = document.getElementById("llmPromptInput").value.trim();
      if (!prompt) return;
      const provider = document.getElementById("llmProviderSelect").value;
      const apiKey = document.getElementById("llmApiKeyInput").value.trim() || null;
      const res = await api("/api/llm/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, provider, api_key: apiKey, auto_save: true }),
      });
      await loadPlans(res.objective_id);
    });
    document.getElementById("refreshVisionBtn").addEventListener("click", loadVisionSnapshot);
    document.getElementById("decideVisionBtn").addEventListener("click", decideVision);
    document.getElementById("runMcpToolBtn").addEventListener("click", runMcpToolTest);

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

  async function loadPlans(preferId = null) {
    const { plans } = await api("/api/plans");
    const sel = document.getElementById("planSelector");
    sel.innerHTML = plans.map((p) => `<option value="${p.id}">${p.title.slice(0, 44)} (${p.steps_done}/${p.steps_total})</option>`).join("");
    const target = preferId || plans[0]?.id || null;
    if (target) {
      sel.value = target;
      await loadPlanDetail(target);
    } else {
      document.getElementById("planTreeHost").innerHTML = '<div class="muted small">Clique em "+ Demo Nutrientes (N:N)" para criar o primeiro plano.</div>';
    }
  }

  async function loadPlanDetail(objId) {
    const w = parseInt(document.getElementById("planMemWindow").value, 10) || 30;
    const snap = await api(`/api/plans/${objId}?memory_window=${w}`);
    state.currentObjectiveId = objId;
    renderPlanSnapshot(snap);
  }

  function renderPlanSnapshot(snap, dom = null) {
    document.getElementById("planStatusBadge").textContent = snap.status.toUpperCase();
    document.getElementById("planTreeHost").innerHTML = (snap.steps || []).map((s) => {
      const linksHtml = (s.micro_links || []).map((l) => `
        <div class="small muted" style="margin-top:4px">Playbook N:N: <span class="mono">${l.micro_id}</span> (${l.status})</div>
        <div class="substep-list">
          ${l.substeps.map((sub) => `<div class="substep-item ${sub.done ? "done" : ""}">${sub.done ? "✓" : "○"} ${sub.label}</div>`).join("")}
        </div>
      `).join("");
      const outHtml = s.collected_output ? `<div class="small muted" style="margin-top:6px">Coletado: ${s.collected_output.slice(0, 120)}...</div>` : "";
      return `
        <div class="step-box ${s.status === "done" ? "done" : ""}">
          <div class="step-head"><strong>${s.status === "done" ? "✓" : "○"} ${s.title}</strong><span class="badge badge-bits">${s.status}</span></div>
          ${linksHtml}
          ${outHtml}
        </div>
      `;
    }).join("");

    const decs = snap.recent_decisions || [];
    document.getElementById("agentLogCount").textContent = `${decs.length} entradas`;
    const logEl = document.getElementById("agentDecisionLog");
    logEl.innerHTML = decs.map((d) => `<div>#${d.iteration} <strong>${d.chosen_action}</strong> (${(d.confidence * 100).toFixed(0)}% | ${d.latency_ms}ms) → ${d.env_result}</div>`).join("");
    logEl.scrollTop = logEl.scrollHeight;

    if (dom) {
      document.getElementById("agentDomUrl").textContent = dom.url || "about:blank";
      document.getElementById("agentDomTabs").innerHTML = (dom.tabs || []).map((t, i) => `<span class="chip ${i === dom.active_tab_index ? "active" : ""}">${t}</span>`).join("");
      document.getElementById("agentDomElements").innerHTML = (dom.elements || []).map((e) => `<span class="badge badge-bits">[${e.id}] ${e.text}</span>`).join("");
    }

    const finCard = document.getElementById("planFinalCard");
    if (snap.final_answer) {
      finCard.classList.remove("hidden");
      document.getElementById("planFinalAnswer").textContent = snap.final_answer;
    } else {
      finCard.classList.add("hidden");
    }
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
    } catch {}
  }

  function syncNavControls() {
    const tech = document.getElementById("planNavTechSelect").value;
    const brSel = document.getElementById("planBrowserSelect");
    const hdToggle = document.getElementById("planHeadlessToggle");
    const hdLabel = document.getElementById("planHeadlessLabel");

    if (tech === "http_dom" || tech === "simulated") {
      brSel.disabled = true;
      hdToggle.checked = true;
      hdToggle.disabled = true;
      hdLabel.textContent = "Headless (fixo)";
    } else if (tech === "marionette") {
      brSel.disabled = false;
      brSel.value = "firefox";
      Array.from(brSel.options).forEach((opt) => {
        opt.disabled = opt.value !== "firefox";
      });
      hdToggle.disabled = false;
      hdLabel.textContent = hdToggle.checked ? "Headless (Oculto)" : "Visível na Tela";
    } else {
      brSel.disabled = false;
      Array.from(brSel.options).forEach((opt) => {
        opt.disabled = false;
      });
      hdToggle.disabled = false;
      hdLabel.textContent = hdToggle.checked ? "Headless (Oculto)" : "Visível na Tela";
    }
  }

  async function runCurrentPlan() {
    if (!state.currentObjectiveId) {
      const created = await api("/api/plans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: "nutrients" }),
      });
      await loadPlans(created.objective_id);
    }
    const engine = document.getElementById("planEngineSelect").value;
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
          nav_tech: navTech,
          browser,
          headless,
          keep_browser_open: !headless,
          memory_window: mem,
        }),
      });
    } catch (err) {
      alert(`Configuração de navegador inválida: ${err.message}`);
      return;
    }
    const es = new EventSource(`/api/plans/events/${jobRes.job_id}`);
    es.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.snapshot) renderPlanSnapshot(msg.snapshot, msg.dom || null);
      if (msg.type === "complete" || msg.type === "escalated" || msg.type === "stopped" || msg.type === "error") {
        es.close();
        await loadPlans(state.currentObjectiveId);
      }
    };
  }

  async function loadVisionSnapshot() {
    const obs = await api("/api/vision/snapshot");
    document.getElementById("visionSomImg").src = `data:image/png;base64,${obs.image_png_b64}`;
    document.getElementById("visionDecisionMeta").textContent = `${obs.source} (${obs.width}x${obs.height}) • ${obs.elements.length} caixas Set-of-Mark`;
  }

  async function decideVision() {
    const res = await api("/api/vision/decide", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ engine: "simulated" }),
    });
    document.getElementById("visionSomImg").src = `data:image/png;base64,${res.observation.image_png_b64}`;
    document.getElementById("visionDecisionMeta").textContent =
      `Escolhido: ${res.chosen} -> clique (${res.element.cx}, ${res.element.cy}) | conf=${(res.confidence * 100).toFixed(0)}% | ${res.latency_ms}ms`;
  }

  async function loadMcpTab() {
    const [cfg, proto] = await Promise.all([api("/api/mcp/config"), api("/api/llm/protocol")]);
    document.getElementById("mcpClaudeConfig").textContent = JSON.stringify(cfg.configs.claude_desktop_stdio, null, 2);
    document.getElementById("mcpGeminiConfig").textContent = JSON.stringify(
      { gemini_cli_stdio: cfg.configs.gemini_cli_stdio, http_endpoint: cfg.configs.http_jsonrpc_endpoint },
      null,
      2
    );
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
    setInterval(refreshStatus, 10000);
  }

  init();
})();
