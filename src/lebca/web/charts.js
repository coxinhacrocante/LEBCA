/* Interactive Chart.js v4 Renderers for LEBCA Desktop */
window.LEBCACharts = (() => {
  const instances = {};

  function destroyChart(id) {
    if (instances[id]) {
      instances[id].destroy();
      delete instances[id];
    }
  }

  function themePalette() {
    const cs = getComputedStyle(document.documentElement);
    const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    return {
      text: get("--text", "#eceef4"),
      muted: get("--text-muted", "#9ca3b8"),
      border: get("--border-strong", "rgba(255,255,255,0.16)"),
      grid: get("--border", "rgba(255,255,255,0.08)"),
      card: get("--bg-card", "#171921"),
      sky: get("--sky", "#38bdf8"),
      violet: get("--violet", "#b79eff"),
      emerald: get("--emerald", "#34d399"),
      amber: get("--amber", "#fbbf24"),
      red: get("--red", "#f87171"),
      accent: get("--accent-text", "#f08c72"),
    };
  }

  function fmtNum(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "";
    if (n >= 1000) return n.toLocaleString("pt-BR", { maximumFractionDigits: 0 });
    if (n >= 10) return n.toFixed(0);
    if (n >= 1) return n.toFixed(1);
    return n.toFixed(2);
  }

  function renderLatencyVsHuman(canvasId, legendId, results, options = {}) {
    destroyChart(canvasId);
    const canvas = document.getElementById(canvasId);
    const legendEl = document.getElementById(legendId);
    if (!canvas || typeof Chart === "undefined") return;

    const ok = (results || []).filter((r) => r.status === "ok" && r.seq_p50_ms > 0);
    if (!ok.length) {
      if (legendEl) legendEl.innerHTML = '<span class="muted small">Nenhum resultado OK neste relatório.</span>';
      return;
    }

    const logScale = options.logScale !== false;
    const pal = themePalette();
    const sorted = [...ok].sort((a, b) => a.seq_p50_ms - b.seq_p50_ms);
    const labels = sorted.map((r) => `${r.model_name} (${r.precision} ${r.device.toUpperCase()})`);

    const refs = [
      { ms: 50, short: "50ms", title: "50 ms Meta Tempo Real", color: pal.emerald },
      { ms: 250, short: "250ms", title: "250 ms Reflexo", color: pal.amber },
      { ms: 650, short: "650ms", title: "650 ms Clique UI", color: pal.red },
      { ms: 1000, short: "1s", title: "1000 ms Navegação", color: pal.accent },
    ];

    if (legendEl) {
      legendEl.innerHTML = refs
        .map((r) => `<span class="ext-leg-item"><span class="ext-leg-swatch" style="background:${r.color}"></span>${r.title}</span>`)
        .join("");
    }

    const humanRefsPlugin = {
      id: "humanRefsPlugin",
      afterDatasetsDraw(chart) {
        const { ctx, chartArea, scales } = chart;
        if (!chartArea || !scales.x) return;
        ctx.save();
        let lastBadgeX = -999;
        refs.forEach((ref) => {
          const x = scales.x.getPixelForValue(ref.ms);
          if (x < chartArea.left || x > chartArea.right) return;
          ctx.beginPath();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = ref.color;
          ctx.lineWidth = 1.4;
          ctx.moveTo(x, chartArea.top);
          ctx.lineTo(x, chartArea.bottom);
          ctx.stroke();

          if (x - lastBadgeX >= 46) {
            ctx.setLineDash([]);
            ctx.fillStyle = ref.color;
            ctx.font = "600 10.5px Inter, system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(ref.short, x, chartArea.top - 6);
            lastBadgeX = x;
          }
        });
        ctx.restore();
      },
    };

    const p50Vals = sorted.map((r) => Math.max(r.seq_p50_ms, 0.1));
    const p95Vals = sorted.map((r) => Math.max(r.seq_p95_ms || r.seq_p50_ms, 0.1));

    instances[canvasId] = new Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "P50 (mediana)",
            data: p50Vals,
            backgroundColor: sorted.map((r) => (r.vision ? pal.violet : pal.sky)),
            borderRadius: 4,
            barPercentage: 0.72,
          },
          {
            label: "P95",
            data: p95Vals,
            backgroundColor: sorted.map((r) => (r.vision ? `${pal.violet}66` : `${pal.sky}66`)),
            borderRadius: 4,
            barPercentage: 0.72,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        layout: { padding: { top: 20, right: 14 } },
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            labels: { color: pal.text, boxWidth: 12, padding: 14 },
          },
          tooltip: {
            callbacks: {
              afterBody(items) {
                const r = sorted[items[0].dataIndex];
                return [`vs Clique Humano: ${r.vs_human_click_ratio}x`, `ID: ${r.candidate_id}`];
              },
            },
          },
        },
        scales: {
          x: {
            type: logScale ? "logarithmic" : "linear",
            min: logScale ? 25 : 0,
            title: {
              display: true,
              text: `Latência Sequencial B=1 (ms) — ${logScale ? "Escala Logarítmica" : "Escala Linear"}`,
              color: pal.muted,
            },
            ticks: {
              color: pal.text,
              autoSkip: true,
              autoSkipPadding: 14,
              callback: (v) => `${fmtNum(v)} ms`,
            },
            grid: { color: pal.grid },
          },
          y: {
            ticks: { color: pal.text },
            grid: { display: false },
          },
        },
      },
      plugins: [humanRefsPlugin],
    });
  }

  function renderBatchingCurves(canvasId, results, options = {}) {
    destroyChart(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;

    const ok = (results || []).filter((r) => r.status === "ok" && r.batches && r.batches.length);
    if (!ok.length) return;

    const logScale = options.logScale !== false;
    const pal = themePalette();
    const seriesColors = [pal.sky, pal.accent, pal.violet, pal.emerald, pal.amber];
    const batchNums = [...new Set(ok.flatMap((r) => r.batches.map((b) => b.batch_size)))].sort((a, b) => a - b);

    const datasets = ok.map((r, idx) => {
      const col = seriesColors[idx % seriesColors.length];
      const byB = Object.fromEntries(r.batches.map((b) => [b.batch_size, b]));
      return {
        label: `${r.model_name} (${r.precision} ${r.device.toUpperCase()})`,
        data: batchNums.map((b) => (byB[b] ? Math.max(byB[b].decisions_per_sec, 0.01) : null)),
        borderColor: col,
        backgroundColor: col,
        borderWidth: 2.2,
        pointRadius: 4.5,
        tension: 0.15,
        _batchMeta: batchNums.map((b) => byB[b] || null),
      };
    });

    datasets.push({
      label: "Clique Humano (1.54 dec/s)",
      data: batchNums.map(() => 1.54),
      borderColor: pal.red,
      borderDash: [6, 4],
      borderWidth: 1.6,
      pointRadius: 0,
      fill: false,
    });

    instances[canvasId] = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels: batchNums.map((b) => `B=${b}`),
        datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            labels: { color: pal.text, boxWidth: 12, padding: 12 },
          },
          tooltip: {
            callbacks: {
              afterLabel(ctx) {
                const meta = ctx.dataset._batchMeta?.[ctx.dataIndex];
                if (!meta) return "";
                return `P50: ${meta.p50_ms} ms | Speedup: ${meta.speedup_vs_b1}x`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "Batch Size (B)", color: pal.muted },
            ticks: { color: pal.text },
            grid: { color: pal.grid },
          },
          y: {
            type: logScale ? "logarithmic" : "linear",
            min: logScale ? 0.03 : 0,
            title: {
              display: true,
              text: `Decisões / segundo (${logScale ? "Log" : "Linear"})`,
              color: pal.muted,
            },
            ticks: {
              color: pal.text,
              autoSkip: true,
              autoSkipPadding: 10,
              callback: (v) => fmtNum(v),
            },
            grid: { color: pal.grid },
          },
        },
      },
    });
  }

  function renderMemoryVsSpeed(canvasId, results, options = {}) {
    destroyChart(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;

    const ok = (results || []).filter((r) => r.status === "ok");
    if (!ok.length) return;

    const logScale = options.logScale !== false;
    const pal = themePalette();
    const seriesColors = [pal.sky, pal.accent, pal.violet, pal.emerald, pal.amber];

    const datasets = ok.map((r, idx) => {
      const mem = r.device === "gpu" && r.peak_vram_mb > 0 ? r.peak_vram_mb : r.peak_ram_mb;
      const spd = Math.max(r.max_decisions_per_sec, 0.01);
      const col = seriesColors[idx % seriesColors.length];
      return {
        label: `${r.model_name} (${r.precision} ${r.device.toUpperCase()})`,
        data: [{ x: Math.max(mem, 1), y: spd, _r: r }],
        backgroundColor: col,
        borderColor: pal.text,
        borderWidth: 1.2,
        pointStyle: r.device === "gpu" ? "triangle" : "circle",
        pointRadius: 7,
        pointHoverRadius: 9,
      };
    });

    instances[canvasId] = new Chart(canvas.getContext("2d"), {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            labels: { color: pal.text, usePointStyle: true, padding: 12 },
          },
          tooltip: {
            callbacks: {
              label(ctx) {
                const raw = ctx.raw;
                return `${ctx.dataset.label}: ${fmtNum(raw.x)} MB | ${fmtNum(raw.y)} dec/s (P50 ${raw._r.seq_p50_ms} ms)`;
              },
            },
          },
        },
        scales: {
          x: {
            type: logScale ? "logarithmic" : "linear",
            title: {
              display: true,
              text: `Pico RAM / VRAM (MB) — ${logScale ? "Log" : "Linear"}`,
              color: pal.muted,
            },
            ticks: {
              color: pal.text,
              autoSkip: true,
              autoSkipPadding: 14,
              callback: (v) => `${fmtNum(v)} MB`,
            },
            grid: { color: pal.grid },
          },
          y: {
            type: logScale ? "logarithmic" : "linear",
            min: logScale ? 0.03 : 0,
            title: {
              display: true,
              text: `Max dec/s — ${logScale ? "Log" : "Linear"}`,
              color: pal.muted,
            },
            ticks: {
              color: pal.text,
              autoSkip: true,
              autoSkipPadding: 10,
              callback: (v) => fmtNum(v),
            },
            grid: { color: pal.grid },
          },
        },
      },
    });
  }

  return { renderLatencyVsHuman, renderBatchingCurves, renderMemoryVsSpeed };
})();
