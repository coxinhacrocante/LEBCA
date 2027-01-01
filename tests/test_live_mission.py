"""Offline unit tests for LiveHTTPBrowserAdapter and live Wikipedia mission flow."""

from __future__ import annotations

import shutil
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from lebca.agent_loop import AgentRunner
from lebca.perception import LiveHTTPBrowserAdapter
from lebca.plan_store import PlanStore, build_live_wikipedia_mission_plan
from lebca.server import create_app
from lebca.system1 import DecisionOutput


_HTML_MAIN = """<html><head><title>Wikipedia, the free encyclopedia</title></head><body><p>Welcome</p></body></html>"""

_HTML_SEARCH = """
<html><head><title>Search results - Wikipedia</title></head><body>
<ul class="mw-search-results">
  <li class="mw-search-result">
    <div class="mw-search-result-heading"><a href="/wiki/Other_Page">Other Page</a></div>
    <div class="searchresult">Unrelated summary</div>
  </li>
  <li class="mw-search-result">
    <div class="mw-search-result-heading"><a href="/wiki/Second_Page">Second Page</a></div>
    <div class="searchresult">Also unrelated</div>
  </li>
  <li class="mw-search-result">
    <div class="mw-search-result-heading"><a href="/wiki/Target_Article">Target Article</a></div>
    <div class="searchresult">Dedicated article with the target facts</div>
  </li>
</ul>
</body></html>
"""

_HTML_ARTICLE = """
<html><head><title>Target Article - Wikipedia</title></head><body>
<div id="mw-content-text"><div class="mw-parser-output">
  <table><tr><td><p>Infobox paragraph that must be ignored by the parser because it is inside a table.</p></td></tr></table>
  <p>Paragraph zero provides general historical background and introductory notes for the reader.</p>
  <p>Paragraph one discusses early versions and general hardware compatibility without the target answer.</p>
  <p>Paragraph two covers intermediate revisions and bus speeds across several mobile platforms.</p>
  <p>Paragraph three describes voltage variants and packaging updates released in the second wave.</p>
  <p>Paragraph four reveals the exact target fact: designed by the Haifa, Israel team and named from Hebrew.</p>
  <p>Paragraph five summarizes later extreme editions and clock frequencies.</p>
</div></div>
</body></html>
"""

_HTML_DIRECT = """
<html><head><title>Direct Redirect - Wikipedia</title></head><body>
<div id="mw-content-text"><div class="mw-parser-output">
  <p>Direct redirect article paragraph zero with enough length to pass the fifty character filter easily.</p>
  <p>Direct redirect article paragraph one containing the target fact: created by Paul Banham in Thessaloniki.</p>
</div></div>
</body></html>
"""


def _mock_http_client() -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/wiki/Main_Page" in url:
            return httpx.Response(200, text=_HTML_MAIN, request=request)
        if "search=DirectTopic" in url:
            return httpx.Response(
                302,
                headers={"Location": "https://en.wikipedia.org/wiki/Direct_Redirect"},
                request=request,
            )
        if "/wiki/Direct_Redirect" in url:
            return httpx.Response(200, text=_HTML_DIRECT, request=request)
        if "w/index.php?search=" in url:
            return httpx.Response(200, text=_HTML_SEARCH, request=request)
        if "/wiki/Target_Article" in url:
            return httpx.Response(200, text=_HTML_ARTICLE, request=request)
        return httpx.Response(404, text="Not found", request=request)

    return httpx.Client(transport=httpx.MockTransport(_handler), follow_redirects=True)


class _ScriptedComprehensionEngine:
    """Mock System 1 engine that picks link_3, scrolls until Haifa appears, and extracts."""

    engine_name = "mock_comprehension_system1"

    def decide_choice(self, state: str, instructions: str, criteria: dict[str, str] | list[str]) -> DecisionOutput:
        labels = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
        chosen = labels[0]
        if "blank tab" in state.lower() and "goto_wikipedia" in labels:
            chosen = "goto_wikipedia"
        elif "main page" in state.lower() and "search_wikipedia" in labels:
            chosen = "search_wikipedia"
        elif "search results" in state.lower() and "click_link_3" in labels:
            chosen = "click_link_3"
        elif "already extracted and saved" in state.lower() and "open_new_tab" in labels:
            chosen = "open_new_tab"
        elif "currently visible text on screen" in state.lower():
            visible_part = state.split("Currently visible text on screen", 1)[-1]
            if ("Haifa" in visible_part or "Paul Banham" in visible_part) and "extract_and_save" in labels:
                chosen = "extract_and_save"
            elif "scroll_page" in labels:
                chosen = "scroll_page"
        return DecisionOutput(
            decision_type="choice",
            chosen=chosen,
            probabilities={k: (0.95 if k == chosen else 0.05 / max(1, len(labels) - 1)) for k in labels},
            confidence=0.95,
            escalate_prob=0.01,
            should_escalate=False,
            latency_ms=1.0,
            raw_logits=[2.0],
            engine_name=self.engine_name,
        )

    def decide_noul(self, state: str, instructions: str, criteria: dict[str, str] | None = None) -> DecisionOutput:
        raise AssertionError("decide_noul should not be called when adapter provides build_decision_prompt")

    def decide_score(self, state: str, instructions: str, criteria: list[str]) -> DecisionOutput:
        return self.decide_choice(state, instructions, criteria)


def test_live_http_adapter_link_choice_multi_scroll_and_extract(tmp_path: Path) -> None:
    plan = {
        "title": "Test multi-scroll live HTTP capture",
        "micro_instructions": build_live_wikipedia_mission_plan()["micro_instructions"],
        "steps": [
            {
                "title": "Find the Haifa Israel team and Hebrew meaning",
                "topic": "MeromTest",
                "micro_instruction_ids": ["pesquisar_wikipedia_ao_vivo"],
            }
        ],
    }
    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(plan)
    adapter = LiveHTTPBrowserAdapter(paragraphs_per_view=2, http_client=_mock_http_client())
    runner = AgentRunner(store=store, engine=_ScriptedComprehensionEngine(), adapter=adapter, stall_limit=3)

    res = runner.run(obj_id)
    assert res["status"] == "done"
    # goto -> search -> click_link_3 -> scroll(P2-3) -> scroll(P4-5) -> extract(P4-5) -> open_new_tab = 7
    assert res["iterations"] == 7

    snap = res["snapshot"]
    collected = snap["steps"][0]["collected_output"]
    assert "Haifa, Israel" in collected
    assert "Hebrew" in collected
    assert "Infobox paragraph" not in collected
    actions = [d["chosen_action"] for d in snap["recent_decisions"]]
    assert actions == [
        "goto_wikipedia",
        "search_wikipedia",
        "click_link_3",
        "scroll_page",
        "scroll_page",
        "extract_and_save",
        "open_new_tab",
    ]


def test_live_http_adapter_direct_redirect_skips_link_click(tmp_path: Path) -> None:
    plan = {
        "title": "Test direct Wikipedia redirect",
        "micro_instructions": build_live_wikipedia_mission_plan()["micro_instructions"],
        "steps": [
            {
                "title": "Find who created DirectTopic",
                "topic": "DirectTopic",
                "micro_instruction_ids": ["pesquisar_wikipedia_ao_vivo"],
            }
        ],
    }
    store = PlanStore(tmp_path / "plans.db")
    obj_id = store.create_plan_from_dict(plan)
    adapter = LiveHTTPBrowserAdapter(paragraphs_per_view=2, http_client=_mock_http_client())
    runner = AgentRunner(store=store, engine=_ScriptedComprehensionEngine(), adapter=adapter)

    res = runner.run(obj_id)
    assert res["status"] == "done"
    assert res["iterations"] == 4
    assert "Paul Banham" in res["snapshot"]["steps"][0]["collected_output"]


def test_api_live_wikipedia_preset_endpoint(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))

    created = client.post("/api/plans", json={"preset": "live_wikipedia"})
    assert created.status_code == 200
    snap = created.json()["snapshot"]
    assert len(snap["steps"]) == 2
    assert snap["steps"][0]["topic"] == "antiX Linux"
    assert snap["steps"][1]["topic"] == "Intel Core 2 Merom"
