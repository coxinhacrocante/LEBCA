"""Recursive System 1 agent loop with 3-level checkmarks and sliding memory window."""

from __future__ import annotations

import threading
from typing import Any, Callable

from .perception import BrowserAdapter
from .plan_store import PlanStore
from .system1 import BaseSystem1Engine

ACTION_CRITERIA: dict[str, str] = {
    "goto_google": "Abrir a página inicial do Google para iniciar a busca",
    "type_search": "Digitar o tópico atual na barra de busca do Google",
    "click_wikipedia": "Clicar no link da Wikipedia nos resultados da busca",
    "scroll_page": "Rolar a página para baixo para ler o restante do texto",
    "extract_and_save": "Coletar e salvar o texto do artigo atual",
    "open_new_tab": "Abrir uma nova aba em branco para o próximo passo",
}


class AgentRunner:
    """Executes a 3-level hierarchical plan in a recursive System 1 loop."""

    def __init__(
        self,
        store: PlanStore,
        engine: BaseSystem1Engine,
        adapter: BrowserAdapter,
        memory_window: int = 30,
        max_iterations: int = 40,
        confidence_threshold: float = 0.15,
        stall_limit: int = 3,
    ) -> None:
        self.store = store
        self.engine = engine
        self.adapter = adapter
        self.memory_window = max(1, min(int(memory_window), 100))
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold
        self.stall_limit = stall_limit

    @staticmethod
    def _format_sliding_memory(recent: list[dict[str, Any]]) -> str:
        if not recent:
            return "(nenhuma decisão anterior)"
        return " | ".join(
            f"#{d['iteration']} {d['chosen_action']}({d['confidence']:.2f})->{d['env_result']}"
            for d in recent
        )

    @staticmethod
    def _build_final_answer(snapshot: dict[str, Any]) -> str:
        parts = [f"Resumo consolidado — {snapshot['title']}:"]
        for s in snapshot["steps"]:
            out = s.get("collected_output") or "(sem texto coletado)"
            parts.append(f"- {s['topic']}: {out}")
        return "\n".join(parts)

    def run(
        self,
        objective_id: str,
        stop_event: threading.Event | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run the recursive loop until done, escalated, stopped, or max_iterations."""
        last_action: str | None = None
        same_streak = 0
        iterations_run = 0

        for iteration in range(1, self.max_iterations + 1):
            if stop_event is not None and stop_event.is_set():
                self.store.set_objective_status(objective_id, "stopped")
                snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
                if on_event:
                    on_event({"type": "stopped", "snapshot": snap})
                return {"status": "stopped", "iterations": iterations_run, "snapshot": snap}

            cursor = self.store.get_active_cursor(objective_id)
            if cursor is None:
                snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
                final_ans = self._build_final_answer(snap)
                self.store.set_objective_status(objective_id, "done", final_answer=final_ans)
                snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
                if on_event:
                    on_event({"type": "complete", "snapshot": snap})
                return {"status": "done", "iterations": iterations_run, "snapshot": snap}

            iterations_run = iteration
            snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
            obs = self.adapter.observe()
            mem_text = self._format_sliding_memory(snap["recent_decisions"])

            has_prompt_builder = hasattr(self.adapter, "build_decision_prompt")
            if has_prompt_builder:
                state_text, instructions, criteria = self.adapter.build_decision_prompt(cursor, obs, mem_text)
            else:
                state_text = (
                    f"objective='{cursor['objective_title']}' "
                    f"step='{cursor['step_title']}' topic='{cursor['topic']}' "
                    f"micro='{cursor['micro_name']}' substep_index={cursor['substep_index']} "
                    f"substep_label='{cursor['substep_label']}' | "
                    f"DOM: {obs.to_compact_text()} | "
                    f"RECENT_MEMORY({len(snap['recent_decisions'])}): {mem_text}"
                )
                instructions = (
                    f"Choose the single best next browser action to complete substep "
                    f"'{cursor['substep_label']}' for topic '{cursor['topic']}'."
                )
                criteria = ACTION_CRITERIA

            if on_event:
                on_event(
                    {
                        "type": "thinking",
                        "iteration": iteration,
                        "cursor": cursor,
                        "dom": obs.to_dict(),
                        "snapshot": snap,
                    }
                )

            decision = self.engine.decide_choice(state_text, instructions, criteria)
            same_streak = (same_streak + 1) if decision.chosen == last_action else 1
            last_action = decision.chosen

            if hasattr(self.adapter, "show_decision_hud"):
                self.adapter.show_decision_hud(
                    iteration,
                    decision.chosen,
                    decision.confidence,
                    cursor["step_title"],
                    decision.engine_name,
                )

            productive_scroll = (
                has_prompt_builder
                and decision.chosen == "scroll_page"
                and not obs.scrolled_to_bottom
                and same_streak <= 6
            )
            stalled = (not productive_scroll) and (same_streak >= self.stall_limit)

            if decision.should_escalate or decision.confidence < self.confidence_threshold or stalled:
                reason = (
                    f"Escalonado para System 2: conf={decision.confidence:.2f}, "
                    f"escalate_prob={decision.escalate_prob:.2f}, streak={same_streak}"
                )
                self.store.record_decision(
                    objective_id,
                    iteration,
                    cursor["step_id"],
                    cursor["link_id"],
                    cursor["substep_index"],
                    decision.chosen,
                    decision.confidence,
                    decision.escalate_prob,
                    decision.latency_ms,
                    reason,
                )
                self.store.set_objective_status(objective_id, "escalated")
                snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
                if on_event:
                    on_event({"type": "escalated", "reason": reason, "cursor": cursor, "snapshot": snap})
                return {"status": "escalated", "reason": reason, "iterations": iterations_run, "snapshot": snap}

            res = self.adapter.execute(decision.chosen, text=cursor["topic"])
            if has_prompt_builder:
                should_check = res.ok and res.completes_substep
            else:
                noul_state = f"action={decision.chosen} action_ok={str(res.ok).lower()} summary='{res.summary}'"
                noul = self.engine.decide_noul(noul_state, f"Did '{cursor['substep_label']}' succeed?")
                should_check = res.ok and res.completes_substep and (
                    noul.chosen == "true" or decision.engine_name.startswith("laya_onnx")
                )

            if should_check:
                self.store.mark_substep_checked(
                    cursor["link_id"],
                    cursor["substep_index"],
                    collected_text=res.extracted_text,
                )
                for extra_i in range(1, res.extra_substeps_to_check + 1):
                    self.store.mark_substep_checked(
                        cursor["link_id"],
                        cursor["substep_index"] + extra_i,
                    )

            self.store.record_decision(
                objective_id,
                iteration,
                cursor["step_id"],
                cursor["link_id"],
                cursor["substep_index"],
                decision.chosen,
                decision.confidence,
                decision.escalate_prob,
                decision.latency_ms,
                res.summary,
            )

            next_cursor = self.store.get_active_cursor(objective_id)
            if next_cursor is None:
                snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
                final_ans = self._build_final_answer(snap)
                self.store.set_objective_status(objective_id, "done", final_answer=final_ans)

            updated_snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
            if on_event:
                on_event(
                    {
                        "type": "step_tick",
                        "iteration": iteration,
                        "action": decision.chosen,
                        "confidence": decision.confidence,
                        "escalate_prob": decision.escalate_prob,
                        "latency_ms": decision.latency_ms,
                        "env_result": res.summary,
                        "cursor": cursor,
                        "next_cursor": next_cursor,
                        "dom": obs.to_dict(),
                        "snapshot": updated_snap,
                    }
                )
            if next_cursor is None:
                if hasattr(self.adapter, "show_mission_complete_hud"):
                    self.adapter.show_mission_complete_hud(f"Missão concluída em {iterations_run} iterações!")
                if on_event:
                    on_event({"type": "complete", "snapshot": updated_snap})
                return {"status": "done", "iterations": iterations_run, "snapshot": updated_snap}

        self.store.set_objective_status(objective_id, "max_iterations")
        snap = self.store.get_plan_snapshot(objective_id, self.memory_window)
        return {"status": "max_iterations", "iterations": iterations_run, "snapshot": snap}
