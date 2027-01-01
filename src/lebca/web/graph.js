/* LEBCA n8n-style Real-Time Hierarchical Node Graph */
(() => {
  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function statusIcon(status) {
    if (status === "done") return "✓";
    if (status === "escalated" || status === "error") return "!";
    if (status === "in_progress" || status === "running") return "●";
    return "○";
  }

  function render(containerEl, snapshot, liveState = {}, onSelectStep = null) {
    if (!containerEl) return;
    if (!snapshot) {
      containerEl.innerHTML = `
        <div class="graph-empty">
          <div class="graph-empty-title">Nenhuma pesquisa ativa no momento</div>
          <div class="muted small">
            Crie ou gere uma pesquisa acima para visualizar o grafo hierárquico
            (<strong>Objetivo</strong> → <strong>Passos 1:N</strong> → <strong>Micro-Instruções N:N</strong>) em tempo real.
          </div>
        </div>
      `;
      containerEl._graphEdges = [];
      return;
    }

    const steps = snapshot.steps || [];
    const cursor = liveState.activeCursor || null;
    const phase = liveState.phase || "idle";
    const lastTick = liveState.lastTick || null;
    const isLive = phase === "thinking" || phase === "running";

    const activeStepId = cursor?.step_id || null;
    const focusedStep =
      steps.find((s) => s.step_id === liveState.selectedStepId) ||
      steps.find((s) => s.step_id === activeStepId) ||
      steps.find((s) => s.status !== "done") ||
      steps[0] ||
      null;

    const doneSteps = steps.filter((s) => s.status === "done").length;
    const objStateClass =
      snapshot.status === "done"
        ? "node-done"
        : snapshot.status === "escalated" || snapshot.status === "error"
          ? "node-escalated"
          : isLive
            ? "node-active"
            : "";

    const objHtml = `
      <div class="g-node g-node-obj ${objStateClass}" data-node-id="obj">
        <div class="g-node-head">
          <span class="g-node-type">OBJETIVO</span>
          <span class="g-node-pill">${escHtml(snapshot.status.toUpperCase())}</span>
        </div>
        <div class="g-node-title">${escHtml(snapshot.title)}</div>
        <div class="g-node-meta">${doneSteps}/${steps.length} passos concluídos</div>
        <span class="g-port port-out" data-port="out"></span>
      </div>
    `;

    const edges = [];
    const stepsHtml = steps
      .map((step, idx) => {
        const isCurrent = isLive && activeStepId === step.step_id;
        const isSelected = focusedStep && focusedStep.step_id === step.step_id;
        const isEsc = snapshot.status === "escalated" && (activeStepId === step.step_id || step.status === "in_progress");
        const stClass = isEsc
          ? "node-escalated"
          : isCurrent
            ? "node-active"
            : step.status === "done"
              ? "node-done"
              : "";
        const selClass = isSelected ? "node-selected" : "";

        let edgeState = "idle";
        if (isEsc) edgeState = "escalated";
        else if (isCurrent) edgeState = "active";
        else if (step.status === "done") edgeState = "done";
        edges.push({ from: "obj", to: `step_${step.step_id}`, state: edgeState });

        const preview = step.collected_output
          ? `<div class="g-node-preview">${escHtml(step.collected_output.slice(0, 90))}...</div>`
          : "";

        return `
          <div class="g-node g-node-step ${stClass} ${selClass}" data-node-id="step_${escHtml(step.step_id)}" data-step-id="${escHtml(step.step_id)}">
            <span class="g-port port-in" data-port="in"></span>
            <div class="g-node-head">
              <span class="g-node-type">PASSO ${idx + 1}</span>
              <span class="g-node-status">${statusIcon(step.status)} ${escHtml(step.topic)}</span>
            </div>
            <div class="g-node-title">${escHtml(step.title)}</div>
            ${preview}
            <span class="g-port port-out" data-port="out"></span>
          </div>
        `;
      })
      .join("");

    // Deduplicate shared N:N micro-instructions across all steps
    const microMap = new Map();
    steps.forEach((step) => {
      (step.micro_links || []).forEach((lnk) => {
        if (!microMap.has(lnk.micro_id)) {
          microMap.set(lnk.micro_id, {
            micro_id: lnk.micro_id,
            micro_name: lnk.micro_name || lnk.micro_id,
            links: [],
          });
        }
        microMap.get(lnk.micro_id).links.push({ step, link: lnk });

        let lState = "idle";
        if (isLive && cursor && cursor.link_id === lnk.link_id) lState = "active";
        else if (lnk.status === "done") lState = "done";
        else if (snapshot.status === "escalated" && cursor && cursor.link_id === lnk.link_id) lState = "escalated";

        edges.push({
          from: `step_${step.step_id}`,
          to: `micro_${lnk.micro_id}`,
          state: lState,
        });
      });
    });

    const microsHtml = Array.from(microMap.values())
      .map((entry) => {
        const focusedPair =
          entry.links.find((x) => cursor && x.link.link_id === cursor.link_id) ||
          entry.links.find((x) => focusedStep && x.step.step_id === focusedStep.step_id) ||
          entry.links[0];

        const activeLink = focusedPair.link;
        const activeStep = focusedPair.step;
        const isMicroActive = isLive && cursor && cursor.micro_id === entry.micro_id;
        const allDone = entry.links.every((x) => x.link.status === "done");
        const mClass = isMicroActive ? "node-active" : allDone ? "node-done" : "";

        const subsHtml = (activeLink.substeps || [])
          .map((sub) => {
            const isCurrSub =
              isLive &&
              cursor &&
              cursor.link_id === activeLink.link_id &&
              Number(cursor.substep_index) === Number(sub.index);

            let badge = "";
            if (isCurrSub && phase === "thinking") {
              badge = `<span class="g-sub-pill thinking">Pensando (System 1)...</span>`;
            } else if (isCurrSub && lastTick) {
              badge = `<span class="g-sub-pill">${escHtml(lastTick.action)} (${(lastTick.confidence * 100).toFixed(0)}%)</span>`;
            }

            const cls = isCurrSub ? "active" : sub.done ? "done" : "";
            const ico = sub.done ? "✓" : isCurrSub ? "▶" : "○";
            return `
              <div class="g-substep ${cls}">
                <span class="g-sub-ico">${ico}</span>
                <span class="g-sub-label">${escHtml(sub.label)}</span>
                ${badge}
              </div>
            `;
          })
          .join("");

        return `
          <div class="g-node g-node-micro ${mClass}" data-node-id="micro_${escHtml(entry.micro_id)}">
            <span class="g-port port-in" data-port="in"></span>
            <div class="g-node-head">
              <span class="g-node-type">PLAYBOOK N:N</span>
              <span class="g-node-pill">${escHtml(activeStep.topic)}</span>
            </div>
            <div class="g-node-title">${escHtml(entry.micro_name)}</div>
            <div class="g-substeps">${subsHtml}</div>
          </div>
        `;
      })
      .join("");

    containerEl.innerHTML = `
      <div class="graph-stage">
        <svg class="graph-edges-svg" xmlns="http://www.w3.org/2000/svg"></svg>
        <div class="graph-columns">
          <div class="graph-col">${objHtml}</div>
          <div class="graph-col">${stepsHtml}</div>
          <div class="graph-col">${microsHtml}</div>
        </div>
      </div>
    `;
    containerEl._graphEdges = edges;

    if (onSelectStep) {
      containerEl.querySelectorAll(".g-node-step").forEach((el) => {
        el.addEventListener("click", () => onSelectStep(el.dataset.stepId));
      });
    }

    requestAnimationFrame(() => redrawEdges(containerEl));
  }

  function redrawEdges(containerEl) {
    if (!containerEl) return;
    const stage = containerEl.querySelector(".graph-stage");
    const svg = containerEl.querySelector(".graph-edges-svg");
    const edges = containerEl._graphEdges || [];
    if (!stage || !svg || !edges.length) return;

    const sRect = stage.getBoundingClientRect();
    const w = Math.max(stage.scrollWidth, Math.round(sRect.width));
    const h = Math.max(stage.scrollHeight, Math.round(sRect.height));
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));

    const paths = [];
    edges.forEach((e) => {
      const fromNode = stage.querySelector(`[data-node-id="${CSS.escape(e.from)}"]`);
      const toNode = stage.querySelector(`[data-node-id="${CSS.escape(e.to)}"]`);
      if (!fromNode || !toNode) return;
      const pOut = fromNode.querySelector('[data-port="out"]') || fromNode;
      const pIn = toNode.querySelector('[data-port="in"]') || toNode;
      const r1 = pOut.getBoundingClientRect();
      const r2 = pIn.getBoundingClientRect();

      const x1 = r1.left - sRect.left + r1.width / 2;
      const y1 = r1.top - sRect.top + r1.height / 2;
      const x2 = r2.left - sRect.left + r2.width / 2;
      const y2 = r2.top - sRect.top + r2.height / 2;
      const dx = Math.max(40, Math.abs(x2 - x1) * 0.5);

      const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
      paths.push(`<path d="${d}" class="graph-edge edge-${e.state}" />`);
      paths.push(`<circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="3.5" class="graph-dot dot-${e.state}" />`);
      paths.push(`<circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="3.5" class="graph-dot dot-${e.state}" />`);
    });

    svg.innerHTML = paths.join("");
  }

  window.LEBCAGraph = { render, redrawEdges };
})();
