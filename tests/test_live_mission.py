"""Offline unit tests for LiveHTTPBrowserAdapter, VisibleFirefoxAdapter, and live Wikipedia mission flow."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from lebca.agent_loop import AgentRunner
from lebca.firefox_adapter import VisibleFirefoxAdapter
from lebca.perception import (
    LiveHTTPBrowserAdapter,
    SimulatedBrowserAdapter,
    create_browser_adapter,
    detect_browser_capabilities,
)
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
    """Mock System 1 engine that picks link_3, scrolls, selects the exact paragraph, and opens new tab."""

    engine_name = "mock_comprehension_system1"

    def decide_choice(self, state: str, instructions: str, criteria: dict[str, str] | list[str]) -> DecisionOutput:
        labels = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
        chosen = labels[0]
        if "blank tab (about:blank)" in state.lower() and "goto_wikipedia" in labels:
            chosen = "goto_wikipedia"
        elif "main page" in state.lower() and "search_wikipedia" in labels:
            chosen = "search_wikipedia"
        elif "search results" in state.lower() and "click_link_3" in labels:
            chosen = "click_link_3"
        elif "we need to scroll down first" in state.lower() and "scroll_page" in labels:
            chosen = "scroll_page"
        elif "paragraphs on page:" in state.lower():
            for lbl in labels:
                opt_text = criteria[lbl] if isinstance(criteria, dict) else ""
                # Match against full paragraph in state_text via label index
                idx_str = lbl.replace("extract_p", "")
                marker = f"[P{idx_str}]"
                for line in state.splitlines():
                    if line.startswith(marker) and ("Haifa" in line or "Paul Banham" in line):
                        chosen = lbl
                        break
                if chosen != labels[0] or ("Haifa" in opt_text or "Paul Banham" in opt_text):
                    break
        elif "extraction finished and saved" in state.lower() and "open_new_tab" in labels:
            chosen = "open_new_tab"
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


class _MockMarionetteClient:
    """In-memory mock of _MarionetteClient for testing VisibleFirefoxAdapter offline."""

    def __init__(self) -> None:
        self.url = "about:blank"
        self.page_title = "Nova Aba"
        self.navigated: list[str] = []
        self.scripts: list[str] = []
        self.tabs_opened = 0
        self.closed_keep_open: bool | None = None

    def navigate(self, url: str) -> None:
        self.navigated.append(url)
        self.url = url
        if "Main_Page" in url:
            self.page_title = "Wikipedia, the free encyclopedia"
        elif "search=" in url:
            self.page_title = "Search results - Wikipedia"
        elif "Target_Article" in url:
            self.page_title = "Target Article - Wikipedia"

    def current_url(self) -> str:
        return self.url

    def title(self) -> str:
        return self.page_title

    def execute_script(self, script: str, args: list[Any] | None = None) -> Any:
        self.scripts.append(script.strip()[:60])
        if "mw-search-results" in script and "map(li =>" in script:
            return [
                {"title": "Other Page", "href_path": "/wiki/Other_Page", "href": "https://en.wikipedia.org/wiki/Other_Page", "snippet": "x"},
                {"title": "Second Page", "href_path": "/wiki/Second_Page", "href": "https://en.wikipedia.org/wiki/Second_Page", "snippet": "y"},
                {"title": "Target Article", "href_path": "/wiki/Target_Article", "href": "https://en.wikipedia.org/wiki/Target_Article", "snippet": "z"},
            ]
        if ".mw-parser-output p" in script and "slice(0, 15)" in script:
            return [
                "Paragraph zero provides general historical background and introductory notes for the reader.",
                "Paragraph one discusses early versions and general hardware compatibility without the target answer.",
                "Paragraph two covers intermediate revisions and bus speeds across several mobile platforms.",
                "Paragraph three describes voltage variants and packaging updates released in the second wave.",
                "Paragraph four reveals the exact target fact: designed by the Haifa, Israel team and named from Hebrew.",
            ]
        return None

    def new_tab(self) -> str:
        self.tabs_opened += 1
        self.url = "about:blank"
        self.page_title = "Nova Aba"
        return f"tab_{self.tabs_opened}"

    def close(self, keep_open: bool = False) -> None:
        self.closed_keep_open = keep_open


def test_live_http_adapter_link_choice_scroll_and_extract_paragraph(tmp_path: Path) -> None:
    plan = {
        "title": "Test live HTTP paragraph selection",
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

    events: list[dict[str, Any]] = []
    res = runner.run(obj_id, on_event=events.append)
    assert res["status"] == "done"
    assert res["iterations"] == 6
    thinking_events = [e for e in events if e.get("type") == "thinking"]
    tick_events = [e for e in events if e.get("type") == "step_tick"]
    assert len(thinking_events) == 6
    assert all("cursor" in e and e["cursor"] is not None for e in thinking_events)
    assert len(tick_events) == 6
    assert all("cursor" in e and "next_cursor" in e for e in tick_events)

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
        "extract_p4",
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
    assert res["iterations"] == 5
    assert "Paul Banham" in res["snapshot"]["steps"][0]["collected_output"]


def test_visible_firefox_adapter_mock_marionette(tmp_path: Path) -> None:
    plan = {
        "title": "Test visible Firefox Marionette adapter",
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
    mock_client = _MockMarionetteClient()
    adapter = VisibleFirefoxAdapter(step_delay_s=0.0, keep_open=True, client=mock_client)
    try:
        runner = AgentRunner(store=store, engine=_ScriptedComprehensionEngine(), adapter=adapter)
        res = runner.run(obj_id)
    finally:
        adapter.close()

    assert res["status"] == "done"
    assert res["iterations"] == 6
    assert mock_client.tabs_opened == 1
    assert mock_client.closed_keep_open is True
    assert "Haifa, Israel" in res["snapshot"]["steps"][0]["collected_output"]
    assert any("lebca-hud-banner" in s or "Mission" in s or "Missão" in s or len(mock_client.scripts) >= 5 for s in mock_client.scripts)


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


def test_browser_capabilities_and_factory(monkeypatch: Any) -> None:
    import pytest

    caps = detect_browser_capabilities()
    assert set(caps["technologies"].keys()) == {"marionette", "http_dom", "playwright", "simulated"}
    assert set(caps["browsers"].keys()) == {"firefox", "chromium", "webkit"}

    assert isinstance(create_browser_adapter(nav_tech="simulated", browser="firefox", headless=True), SimulatedBrowserAdapter)
    adp_http = create_browser_adapter(nav_tech="http_dom", browser="chromium", headless=False)
    assert isinstance(adp_http, LiveHTTPBrowserAdapter)
    adp_http.close()

    # Legacy alias compatibility
    assert isinstance(create_browser_adapter(legacy_adapter="simulated"), SimulatedBrowserAdapter)
    adp_leg = create_browser_adapter(legacy_adapter="live_http")
    assert isinstance(adp_leg, LiveHTTPBrowserAdapter)
    adp_leg.close()

    with pytest.raises(ValueError, match="Firefox"):
        create_browser_adapter(nav_tech="marionette", browser="chromium", headless=False)

    monkeypatch.setattr("lebca.perception.is_playwright_available", lambda: False)
    with pytest.raises(RuntimeError, match="Playwright"):
        create_browser_adapter(nav_tech="playwright", browser="firefox", headless=True)


def test_visible_firefox_adapter_headless_forces_no_delay_and_no_keep_open() -> None:
    mock_client = _MockMarionetteClient()
    adapter = VisibleFirefoxAdapter(step_delay_s=2.5, keep_open=True, headless=True, client=mock_client)
    assert adapter.headless is True
    assert adapter.step_delay_s == 0.0
    assert adapter.keep_open is False
    adapter.show_decision_hud(1, "goto_wikipedia", 0.9, "Test")
    assert mock_client.scripts == []
    adapter.close()
    assert mock_client.closed_keep_open is False


def test_api_browser_capabilities_and_plan_run_config(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    shutil.copy("data/models_catalog.json", ws / "data" / "models_catalog.json")
    client = TestClient(create_app(ws))

    caps_res = client.get("/api/browser/capabilities")
    assert caps_res.status_code == 200
    assert "technologies" in caps_res.json()

    created = client.post("/api/plans", json={"preset": "nutrients"})
    obj_id = created.json()["objective_id"]

    bad_run = client.post(
        f"/api/plans/{obj_id}/run",
        json={"engine": "simulated", "nav_tech": "marionette", "browser": "chromium", "headless": False},
    )
    assert bad_run.status_code == 400

    ok_run = client.post(
        f"/api/plans/{obj_id}/run",
        json={"engine": "simulated", "nav_tech": "simulated", "browser": "firefox", "headless": True},
    )
    assert ok_run.status_code == 200
