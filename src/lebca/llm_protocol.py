"""Cloud & local System 2 LLM planning protocol (OpenAI, Anthropic, Gemini, Offline)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

LEBCA_SYSTEM2_PROMPT = """Você é o planejador System 2 do LEBCA (Local Execution & Browser/Computer Agent).
Sua função é decompor o objetivo do usuário em um plano relacional em 3 níveis (JSON puro, sem markdown):

1. title: Objetivo macro em 1 frase.
2. micro_instructions: Lista de playbooks granulares reutilizáveis (N:N):
   - id: identificador curto (ex: "pesquisar_wikipedia")
   - name: nome legível
   - description: o que a micro-receita faz
   - substeps: lista ordenada de subpassos granulares usando ações do System 1:
     ["Abrir Google", "Digitar tópico na busca", "Acessar Wikipedia", "Rolar para ler restante do texto", "Coletar e salvar texto", "Abrir nova aba"]
3. steps: Lista ordenada de passos (1:N), cada um com:
   - title: título do passo (ex: "Pesquisar sobre Python")
   - topic: termo principal a pesquisar/executar
   - micro_instruction_ids: lista de IDs de micro_instructions associadas

Retorne APENAS um objeto JSON válido com as chaves "title", "micro_instructions" e "steps"."""


def extract_plan_json(raw_text: str) -> dict[str, Any]:
    """Extract and validate a 3-level LEBCA plan JSON from raw or markdown-fenced LLM output."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    plan = json.loads(text)
    if not isinstance(plan, dict) or "title" not in plan or not isinstance(plan.get("steps"), list):
        raise ValueError("JSON do plano inválido: requer 'title' e lista 'steps'")
    if "micro_instructions" not in plan:
        plan["micro_instructions"] = []
    return plan


def _extract_topics_from_prompt(prompt: str) -> list[str]:
    cleaned = re.sub(
        r"\b(em várias abas|em varias abas|in multiple tabs|e consolide.*|e me d[eê].*|and summarize.*)\b",
        "",
        prompt,
        flags=re.IGNORECASE,
    ).strip(" .,:;!?")

    m = re.search(r"(?:sobre|about)\s+(.+)$", cleaned, flags=re.IGNORECASE)
    body = m.group(1).strip() if m else cleaned

    parts = [p.strip(" .,:;!?\"'") for p in re.split(r"\s*,\s*|\s+e\s+|\s+and\s+|\s*;\s*", body) if p.strip()]
    deduped: list[str] = []
    for p in parts:
        if p and p.lower() not in {x.lower() for x in deduped}:
            deduped.append(p)
    return deduped[:8] if deduped else [prompt.strip() or "Pesquisa Geral"]


def generate_offline_plan(user_prompt: str) -> dict[str, Any]:
    """Parse a natural-language request into a 3-level N:N LEBCA plan without any API key."""
    topics = _extract_topics_from_prompt(user_prompt)
    return {
        "title": user_prompt.strip(),
        "micro_instructions": [
            {
                "id": "pesquisar_wikipedia",
                "name": "Pesquisar tópico no Google/Wikipedia e salvar",
                "description": "Playbook granular reutilizável em múltiplas abas.",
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
                "title": f"Pesquisar sobre {topic}",
                "topic": topic,
                "micro_instruction_ids": ["pesquisar_wikipedia"],
            }
            for topic in topics
        ],
    }


def build_replan_prompt(snapshot: dict[str, Any], reason: str) -> str:
    """Build a System 2 recovery prompt when System 1 escalates."""
    return (
        f"O executor System 1 escalou a execução.\n"
        f"Motivo: {reason}\n\n"
        f"Estado atual do plano (JSON):\n{json.dumps(snapshot, indent=2, ensure_ascii=False)}\n\n"
        f"Gere um plano JSON atualizado ou ajuste os próximos passos para concluir o objetivo."
    )


def generate_plan_with_llm(
    user_prompt: str,
    provider: str = "local_template",
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Generate a validated 3-level plan using offline parser or OpenAI/Anthropic/Gemini HTTP API."""
    prov = provider.lower().strip()
    if prov in ("local_template", "offline", "template"):
        return {
            "provider": "local_template",
            "model": "offline_parser_v1",
            "plan": generate_offline_plan(user_prompt),
        }

    if prov in ("openai", "ollama", "lmstudio"):
        if prov == "ollama":
            key = api_key or os.getenv("OLLAMA_API_KEY")
            resolved_base = base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
            chosen_model = model or "llama3.2"
        elif prov == "lmstudio":
            key = api_key or os.getenv("LMSTUDIO_API_KEY")
            resolved_base = base_url or os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
            chosen_model = model or "local-model"
        else:
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key and not base_url:
                raise ValueError("Informe api_key ou defina OPENAI_API_KEY")
            resolved_base = base_url or "https://api.openai.com/v1"
            chosen_model = model or "gpt-4o-mini"

        url = f"{resolved_base.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        resp = httpx.post(
            url,
            headers=headers,
            json={
                "model": chosen_model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": LEBCA_SYSTEM2_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return {"provider": prov, "model": chosen_model, "plan": extract_plan_json(content)}

    if prov == "anthropic":
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("Informe api_key ou defina ANTHROPIC_API_KEY")
        chosen_model = model or "claude-3-5-sonnet-latest"
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": chosen_model,
                "max_tokens": 1500,
                "system": LEBCA_SYSTEM2_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        content = resp.json()["content"][0]["text"]
        return {"provider": "anthropic", "model": chosen_model, "plan": extract_plan_json(content)}

    if prov == "gemini":
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Informe api_key ou defina GEMINI_API_KEY")
        chosen_model = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent?key={key}"
        resp = httpx.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "systemInstruction": {"parts": [{"text": LEBCA_SYSTEM2_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return {"provider": "gemini", "model": chosen_model, "plan": extract_plan_json(content)}

    raise ValueError(f"Provider LLM não suportado: {provider}")
