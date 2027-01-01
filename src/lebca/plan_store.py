"""Relational 3-level hierarchical plan store (SQLite) + sliding decision memory."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_nutrients_demo_plan() -> dict[str, Any]:
    """Build the canonical 3-level N:N demo plan (3 topics sharing 1 reusable playbook)."""
    return {
        "title": "Pesquisar sobre macronutrientes e micronutrientes em várias abas e consolidar a resposta",
        "micro_instructions": [
            {
                "id": "pesquisar_wikipedia",
                "name": "Pesquisar tópico no Google/Wikipedia e salvar",
                "description": "Fluxo granular reutilizável para pesquisar qualquer tópico em uma nova aba.",
                "substeps": [
                    "Abrir Google",
                    "Digitar tópico na busca",
                    "Acessar Wikipedia",
                    "Rolar para ler restante do texto",
                    "Coletar e salvar texto",
                    "Abrir nova aba",
                ],
            }
        ],
        "steps": [
            {
                "title": "Pesquisar sobre Carboidratos",
                "topic": "Carboidratos",
                "micro_instruction_ids": ["pesquisar_wikipedia"],
            },
            {
                "title": "Pesquisar sobre Proteínas",
                "topic": "Proteínas",
                "micro_instruction_ids": ["pesquisar_wikipedia"],
            },
            {
                "title": "Pesquisar sobre Vitaminas",
                "topic": "Vitaminas",
                "micro_instruction_ids": ["pesquisar_wikipedia"],
            },
        ],
    }


def build_live_wikipedia_mission_plan() -> dict[str, Any]:
    """Build a real System 2 -> System 1 live Wikipedia capture mission (no answers embedded)."""
    return {
        "title": "Pesquisar ao vivo na Wikipedia quem criou o antiX (criador, cidade e lema) e a origem do nome/equipe de design do processador Intel Core 2 Merom",
        "micro_instructions": [
            {
                "id": "pesquisar_wikipedia_ao_vivo",
                "name": "Pesquisar tópico ao vivo na Wikipedia e extrair informação alvo",
                "description": "Playbook granular N:N compartilhado para navegar, escolher link real, rolar parágrafos e capturar texto da Wikipedia.",
                "substeps": [
                    "Abrir Wikipedia",
                    "Pesquisar tópico na Wikipedia",
                    "Selecionar link relevante nos resultados",
                    "Rolar artigo para inspecionar os parágrafos",
                    "Identificar e extrair o parágrafo com a informação alvo",
                    "Abrir nova aba",
                ],
            }
        ],
        "steps": [
            {
                "title": "Find who created antiX Linux, their city of origin, and the motto of antiX",
                "topic": "antiX Linux",
                "micro_instruction_ids": ["pesquisar_wikipedia_ao_vivo"],
            },
            {
                "title": "Find the Hebrew meaning of the codename Merom and which city and Intel team designed the Merom microprocessor",
                "topic": "Intel Core 2 Merom",
                "micro_instruction_ids": ["pesquisar_wikipedia_ao_vivo"],
            },
        ],
    }


class PlanStore:
    """SQLite-backed 3-level plan store (Objective -> Steps -> N:N MicroInstructions + Decision Log)."""

    def __init__(self, db_path: Path | str = "data/lebca_plans.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS objectives (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    final_answer TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS steps (
                    id TEXT PRIMARY KEY,
                    objective_id TEXT NOT NULL REFERENCES objectives(id) ON DELETE CASCADE,
                    ord INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    collected_output TEXT
                );

                CREATE TABLE IF NOT EXISTS micro_instructions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    substeps_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS step_micro_links (
                    id TEXT PRIMARY KEY,
                    step_id TEXT NOT NULL REFERENCES steps(id) ON DELETE CASCADE,
                    micro_id TEXT NOT NULL REFERENCES micro_instructions(id) ON DELETE CASCADE,
                    ord INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    substep_checkmarks_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    objective_id TEXT NOT NULL REFERENCES objectives(id) ON DELETE CASCADE,
                    iteration INTEGER NOT NULL,
                    step_id TEXT,
                    link_id TEXT,
                    substep_index INTEGER,
                    chosen_action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    escalate_prob REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    env_result TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_plan_from_dict(self, plan: dict[str, Any]) -> str:
        """Persist a 3-level plan with N:N Step<->MicroInstruction links and return objective_id."""
        obj_id = f"obj_{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        title = str(plan["title"])
        micros = plan.get("micro_instructions", [])
        steps = plan.get("steps", [])

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO objectives (id, title, status, created_at, updated_at) VALUES (?, ?, 'pending', ?, ?)",
                (obj_id, title, now, now),
            )
            micro_substep_counts: dict[str, int] = {}
            for m in micros:
                mid = str(m["id"])
                subs = list(m.get("substeps", []))
                micro_substep_counts[mid] = len(subs)
                conn.execute(
                    """
                    INSERT INTO micro_instructions (id, name, description, substeps_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name = excluded.name,
                        description = excluded.description,
                        substeps_json = excluded.substeps_json
                    """,
                    (mid, str(m.get("name", mid)), str(m.get("description", "")), json.dumps(subs, ensure_ascii=False)),
                )

            for s_idx, s in enumerate(steps):
                step_id = f"step_{uuid.uuid4().hex[:8]}"
                conn.execute(
                    "INSERT INTO steps (id, objective_id, ord, title, topic, status) VALUES (?, ?, ?, ?, ?, 'pending')",
                    (step_id, obj_id, s_idx, str(s["title"]), str(s.get("topic", s["title"]))),
                )
                for l_idx, mid in enumerate(s.get("micro_instruction_ids", [])):
                    n_subs = micro_substep_counts.get(mid)
                    if n_subs is None:
                        row = conn.execute("SELECT substeps_json FROM micro_instructions WHERE id = ?", (mid,)).fetchone()
                        if row is None:
                            raise ValueError(f"MicroInstruction '{mid}' não encontrada")
                        n_subs = len(json.loads(row["substeps_json"]))
                    checks = [False] * n_subs
                    link_id = f"lnk_{uuid.uuid4().hex[:8]}"
                    conn.execute(
                        "INSERT INTO step_micro_links (id, step_id, micro_id, ord, status, substep_checkmarks_json) VALUES (?, ?, ?, ?, 'pending', ?)",
                        (link_id, step_id, mid, l_idx, json.dumps(checks)),
                    )
        return obj_id

    def list_objectives(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM objectives ORDER BY created_at DESC").fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                steps = conn.execute("SELECT status FROM steps WHERE objective_id = ?", (r["id"],)).fetchall()
                out.append(
                    {
                        "id": r["id"],
                        "title": r["title"],
                        "status": r["status"],
                        "steps_total": len(steps),
                        "steps_done": sum(1 for s in steps if s["status"] == "done"),
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                )
            return out

    def delete_objective(self, objective_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM objectives WHERE id = ?", (objective_id,))
            return cur.rowcount > 0

    def get_recent_decisions(self, objective_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT iteration, step_id, link_id, substep_index, chosen_action,
                       confidence, escalate_prob, latency_ms, env_result, created_at
                FROM decision_log
                WHERE objective_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (objective_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def record_decision(
        self,
        objective_id: str,
        iteration: int,
        step_id: str | None,
        link_id: str | None,
        substep_index: int | None,
        chosen_action: str,
        confidence: float,
        escalate_prob: float,
        latency_ms: float,
        env_result: str,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_log (
                    objective_id, iteration, step_id, link_id, substep_index,
                    chosen_action, confidence, escalate_prob, latency_ms, env_result, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    objective_id,
                    iteration,
                    step_id,
                    link_id,
                    substep_index,
                    chosen_action,
                    round(float(confidence), 4),
                    round(float(escalate_prob), 4),
                    round(float(latency_ms), 2),
                    env_result,
                    now,
                ),
            )
            conn.execute("UPDATE objectives SET updated_at = ? WHERE id = ?", (now, objective_id))

    def get_plan_snapshot(self, objective_id: str, memory_window: int = 30) -> dict[str, Any]:
        """Export the complete 3-level hierarchy + sliding memory log as JSON-serializable dict."""
        with self._connect() as conn:
            obj = conn.execute("SELECT * FROM objectives WHERE id = ?", (objective_id,)).fetchone()
            if obj is None:
                raise KeyError(f"Objective '{objective_id}' não encontrado")

            step_rows = conn.execute(
                "SELECT * FROM steps WHERE objective_id = ? ORDER BY ord ASC",
                (objective_id,),
            ).fetchall()

            steps_out: list[dict[str, Any]] = []
            for sr in step_rows:
                link_rows = conn.execute(
                    """
                    SELECT l.*, m.name AS micro_name, m.description AS micro_desc, m.substeps_json
                    FROM step_micro_links l
                    JOIN micro_instructions m ON m.id = l.micro_id
                    WHERE l.step_id = ?
                    ORDER BY l.ord ASC
                    """,
                    (sr["id"],),
                ).fetchall()

                links_out: list[dict[str, Any]] = []
                for lr in link_rows:
                    substeps = json.loads(lr["substeps_json"])
                    checks = json.loads(lr["substep_checkmarks_json"])
                    links_out.append(
                        {
                            "link_id": lr["id"],
                            "micro_id": lr["micro_id"],
                            "micro_name": lr["micro_name"],
                            "status": lr["status"],
                            "substeps": [
                                {"index": i, "label": substeps[i], "done": bool(checks[i]) if i < len(checks) else False}
                                for i in range(len(substeps))
                            ],
                        }
                    )

                steps_out.append(
                    {
                        "step_id": sr["id"],
                        "ord": sr["ord"],
                        "title": sr["title"],
                        "topic": sr["topic"],
                        "status": sr["status"],
                        "collected_output": sr["collected_output"],
                        "micro_links": links_out,
                    }
                )

        recent = self.get_recent_decisions(objective_id, limit=memory_window)
        return {
            "objective_id": obj["id"],
            "title": obj["title"],
            "status": obj["status"],
            "final_answer": obj["final_answer"],
            "created_at": obj["created_at"],
            "updated_at": obj["updated_at"],
            "steps": steps_out,
            "recent_decisions": recent,
        }

    def get_active_cursor(self, objective_id: str) -> dict[str, Any] | None:
        """Return the next unchecked (step, link, substep) cursor, or None if everything is done."""
        snap = self.get_plan_snapshot(objective_id, memory_window=0)
        for step in snap["steps"]:
            if step["status"] == "done":
                continue
            for link in step["micro_links"]:
                if link["status"] == "done":
                    continue
                for sub in link["substeps"]:
                    if not sub["done"]:
                        return {
                            "objective_id": objective_id,
                            "objective_title": snap["title"],
                            "step_id": step["step_id"],
                            "step_title": step["title"],
                            "topic": step["topic"],
                            "link_id": link["link_id"],
                            "micro_id": link["micro_id"],
                            "micro_name": link["micro_name"],
                            "substep_index": sub["index"],
                            "substep_label": sub["label"],
                        }
        return None

    def mark_substep_checked(
        self,
        link_id: str,
        substep_idx: int,
        collected_text: str | None = None,
    ) -> dict[str, Any]:
        """Check off a granular substep and roll up status to link -> step -> objective."""
        now = _utc_now()
        with self._connect() as conn:
            lr = conn.execute("SELECT * FROM step_micro_links WHERE id = ?", (link_id,)).fetchone()
            if lr is None:
                raise KeyError(f"Link '{link_id}' não encontrado")

            checks = json.loads(lr["substep_checkmarks_json"])
            if 0 <= substep_idx < len(checks):
                checks[substep_idx] = True

            link_done = all(checks)
            link_status = "done" if link_done else "in_progress"
            conn.execute(
                "UPDATE step_micro_links SET status = ?, substep_checkmarks_json = ? WHERE id = ?",
                (link_status, json.dumps(checks), link_id),
            )

            step_id = lr["step_id"]
            if collected_text:
                conn.execute("UPDATE steps SET collected_output = ? WHERE id = ?", (collected_text, step_id))

            all_links = conn.execute("SELECT status FROM step_micro_links WHERE step_id = ?", (step_id,)).fetchall()
            step_done = all(row["status"] == "done" for row in all_links)
            step_status = "done" if step_done else "in_progress"
            conn.execute("UPDATE steps SET status = ? WHERE id = ?", (step_status, step_id))

            step_row = conn.execute("SELECT objective_id FROM steps WHERE id = ?", (step_id,)).fetchone()
            obj_id = step_row["objective_id"]
            all_steps = conn.execute("SELECT status FROM steps WHERE objective_id = ?", (obj_id,)).fetchall()
            obj_done = all(row["status"] == "done" for row in all_steps)
            obj_status = "done" if obj_done else "in_progress"
            conn.execute("UPDATE objectives SET status = ?, updated_at = ? WHERE id = ?", (obj_status, now, obj_id))

            return {
                "link_done": link_done,
                "step_done": step_done,
                "objective_done": obj_done,
            }

    def set_objective_status(self, objective_id: str, status: str, final_answer: str | None = None) -> None:
        now = _utc_now()
        with self._connect() as conn:
            if final_answer is not None:
                conn.execute(
                    "UPDATE objectives SET status = ?, final_answer = ?, updated_at = ? WHERE id = ?",
                    (status, final_answer, now, objective_id),
                )
            else:
                conn.execute(
                    "UPDATE objectives SET status = ?, updated_at = ? WHERE id = ?",
                    (status, now, objective_id),
                )
