/* Interactive SVG Chart Renderers for LEBCA Desktop */
window.LEBCACharts = (() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function bindTooltip(node, html) {
    const tip = document.getElementById("chartTooltip");
    if (!tip) return;
    node.addEventListener("mouseenter", () => {
      tip.innerHTML = html;
      tip.classList.remove("hidden");
    });
    node.addEventListener("mousemove", (e) => {
      tip.style.left = `${e.clientX + 12}px`;
      tip.style.top = `${e.clientY + 12}px`;
    });
    node.addEventListener("mouseleave", () => {
      tip.classList.add("hidden");
    });
  }

  function renderLatencyVsHuman(container, results) {
    container.innerHTML = "";
    const ok = (results || []).filter((r) => r.status === "ok" && r.seq_p50_ms > 0);
    if (!ok.length) {
      container.innerHTML = '<div class="muted small">Nenhum resultado OK neste relatório.</div>';
      return;
    }

    const sorted = [...ok].sort((a, b) => a.seq_p50_ms - b.seq_p50_ms);
    const W = 940;
    const rowH = 54;
    const pad = { top: 26, right: 160, bottom: 38, left: 260 };
    const H = pad.top + pad.bottom + sorted.length * rowH;
    const innerW = W - pad.left - pad.right;

    const maxVal = Math.max(1050, ...sorted.map((r) => Math.max(r.seq_p95_ms || r.seq_p50_ms, r.seq_p50_ms)));
    const scaleX = (v) => pad.left + (v / maxVal) * innerW;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });

    // Human reference lines
    const refs = [
      { ms: 50, label: "50ms", color: "#34d399" },
      { ms: 250, label: "250ms", color: "#fbbf24" },
      { ms: 650, label: "650ms (Clique)", color: "#f87171" },
      { ms: 1000, label: "1000ms", color: "#ef4444" },
    ];
    for (const ref of refs) {
      const x = scaleX(ref.ms);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: H - pad.bottom, stroke: ref.color, "stroke-dasharray": "4 4", "stroke-width": 1.3 }));
      svg.appendChild(el("text", { x: x, y: pad.top - 8, fill: ref.color, "font-size": 10.5, "text-anchor": "middle" }, ref.label));
    }

    sorted.forEach((r, idx) => {
      const y = pad.top + idx * rowH + 10;
      const label = `${r.model_name} (${r.precision} ${r.device.toUpperCase()})`;
      svg.appendChild(el("text", { x: pad.left - 10, y: y + 14, fill: "var(--text)", "font-size": 11.5, "text-anchor": "end" }, label.slice(0, 36)));

      const w50 = Math.max(4, scaleX(r.seq_p50_ms) - pad.left);
      const w95 = Math.max(4, scaleX(r.seq_p95_ms || r.seq_p50_ms) - pad.left);
      const barColor = r.vision ? "#a78bfa" : "#38bdf8";

      const bar95 = el("rect", { x: pad.left, y: y + 16, width: w95, height: 11, rx: 3, fill: barColor, opacity: 0.35 });
      const bar50 = el("rect", { x: pad.left, y: y + 2, width: w50, height: 12, rx: 3, fill: barColor });
      bindTooltip(bar50, `<strong>${r.candidate_id}</strong><br>P50: ${r.seq_p50_ms} ms<br>P95: ${r.seq_p95_ms} ms<br>vs Clique Humano: ${r.vs_human_click_ratio}x`);

      svg.appendChild(bar95);
      svg.appendChild(bar50);
      svg.appendChild(el("text", { x: pad.left + Math.max(w50, w95) + 8, y: y + 14, fill: "var(--text-muted)", "font-size": 11 }, `${r.seq_p50_ms.toFixed(1)} ms (${r.vs_human_click_ratio}x)`));
    });

    svg.appendChild(el("line", { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, stroke: "var(--border-strong)" }));
    container.appendChild(svg);
  }

  function renderBatchingCurves(container, results) {
    container.innerHTML = "";
    const ok = (results || []).filter((r) => r.status === "ok" && r.batches && r.batches.length);
    if (!ok.length) {
      container.innerHTML = '<div class="muted small">Sem dados de batching.</div>';
      return;
    }

    const W = 520, H = 260;
    const pad = { top: 24, right: 24, bottom: 38, left: 52 };
    const innerW = W - pad.left - pad.right;
    const innerH = H - pad.top - pad.bottom;

    const allBatches = ok.flatMap((r) => r.batches);
    const maxB = Math.max(2, ...allBatches.map((b) => b.batch_size));
    const maxTps = Math.max(1.8, ...allBatches.map((b) => b.decisions_per_sec)) * 1.15;

    const sx = (b) => pad.left + ((b - 1) / Math.max(1, maxB - 1)) * innerW;
    const sy = (tps) => pad.top + innerH - (tps / maxTps) * innerH;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    svg.appendChild(el("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: H - pad.bottom, stroke: "var(--border-strong)" }));
    svg.appendChild(el("line", { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, stroke: "var(--border-strong)" }));

    // Human baseline 1.54 dec/s
    const hy = sy(1.54);
    svg.appendChild(el("line", { x1: pad.left, y1: hy, x2: W - pad.right, y2: hy, stroke: "#f87171", "stroke-dasharray": "4 4" }));
    svg.appendChild(el("text", { x: W - pad.right - 4, y: hy - 5, fill: "#f87171", "font-size": 10, "text-anchor": "end" }, "Clique Humano (1.54 dec/s)"));

    const palette = ["#38bdf8", "#e07a5f", "#a78bfa", "#34d399", "#fbbf24"];
    ok.forEach((r, idx) => {
      const col = palette[idx % palette.length];
      const pts = r.batches.map((b) => `${sx(b.batch_size)},${sy(b.decisions_per_sec)}`).join(" ");
      svg.appendChild(el("polyline", { points: pts, fill: "none", stroke: col, "stroke-width": 2.2 }));
      for (const b of r.batches) {
        const cx = sx(b.batch_size), cy = sy(b.decisions_per_sec);
        const dot = el("circle", { cx, cy, r: 4.5, fill: col, stroke: "var(--bg-card)", "stroke-width": 1.5 });
        bindTooltip(dot, `<strong>${r.model_name}</strong><br>Batch B=${b.batch_size}<br>${b.decisions_per_sec} dec/s<br>P50: ${b.p50_ms} ms (${b.speedup_vs_b1}x)`);
        svg.appendChild(dot);
      }
    });

    svg.appendChild(el("text", { x: W / 2, y: H - 8, fill: "var(--text-muted)", "font-size": 11, "text-anchor": "middle" }, "Batch Size (B)"));
    svg.appendChild(el("text", { x: 14, y: H / 2, fill: "var(--text-muted)", "font-size": 11, transform: `rotate(-90 14 ${H / 2})`, "text-anchor": "middle" }, "dec/s"));
    container.appendChild(svg);
  }

  function renderMemoryVsSpeed(container, results) {
    container.innerHTML = "";
    const ok = (results || []).filter((r) => r.status === "ok");
    if (!ok.length) {
      container.innerHTML = '<div class="muted small">Sem dados de memória.</div>';
      return;
    }

    const W = 520, H = 260;
    const pad = { top: 24, right: 28, bottom: 38, left: 52 };
    const innerW = W - pad.left - pad.right;
    const innerH = H - pad.top - pad.bottom;

    const mems = ok.map((r) => (r.device === "gpu" && r.peak_vram_mb > 0 ? r.peak_vram_mb : r.peak_ram_mb));
    const minM = Math.min(...mems) * 0.85;
    const maxM = Math.max(...mems) * 1.15;
    const maxS = Math.max(1.0, ...ok.map((r) => r.max_decisions_per_sec)) * 1.2;

    const sx = (m) => pad.left + ((m - minM) / Math.max(1, maxM - minM)) * innerW;
    const sy = (s) => pad.top + innerH - (s / maxS) * innerH;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    svg.appendChild(el("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: H - pad.bottom, stroke: "var(--border-strong)" }));
    svg.appendChild(el("line", { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, stroke: "var(--border-strong)" }));

    ok.forEach((r, idx) => {
      const m = mems[idx];
      const cx = sx(m), cy = sy(r.max_decisions_per_sec);
      const col = r.vision ? "#a78bfa" : "#38bdf8";
      const dot = el("circle", { cx, cy, r: 7, fill: col, stroke: "#fff", "stroke-width": 1.3 });
      bindTooltip(dot, `<strong>${r.candidate_id}</strong><br>Pico Memória: ${m.toFixed(1)} MB<br>Velocidade Máx: ${r.max_decisions_per_sec} dec/s`);
      svg.appendChild(dot);
      const lbl = el("text", { x: cx, y: idx % 2 === 0 ? cy - 11 : cy + 16, fill: "var(--text-muted)", "font-size": 10, "text-anchor": "middle" }, r.model_name.slice(0, 18));
      svg.appendChild(lbl);
    });

    svg.appendChild(el("text", { x: W / 2, y: H - 8, fill: "var(--text-muted)", "font-size": 11, "text-anchor": "middle" }, "Pico RAM / VRAM (MB)"));
    svg.appendChild(el("text", { x: 14, y: H / 2, fill: "var(--text-muted)", "font-size": 11, transform: `rotate(-90 14 ${H / 2})`, "text-anchor": "middle" }, "Max dec/s"));
    container.appendChild(svg);
  }

  return { renderLatencyVsHuman, renderBatchingCurves, renderMemoryVsSpeed };
})();
