"""Browser perception and execution adapters (Simulated multi-tab DOM + Playwright)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
import shutil
from typing import Any, Protocol
from urllib.parse import quote_plus, urljoin

import httpx
from lxml import html

_WIKI_CIT_RE = re.compile(r"\[\d+\]")

_CURATED_KNOWLEDGE: dict[str, str] = {
    "carboidratos": (
        "Carboidratos (glicídios) são macronutrientes formados por carbono, hidrogênio e oxigênio; "
        "constituem a principal fonte rápida de energia celular (glicose) e incluem monossacarídeos, "
        "dissacarídeos e polissacarídeos como amido e fibras."
    ),
    "proteínas": (
        "Proteínas são macronutrientes formados por cadeias de aminoácidos ligados por ligações peptídicas; "
        "atuam na construção e reparo de tecidos, enzimas, anticorpos, hormônios e transporte celular."
    ),
    "vitaminas": (
        "Vitaminas são micronutrientes orgânicos essenciais em pequenas quantidades para o metabolismo; "
        "dividem-se em lipossolúveis (A, D, E, K) e hidrossolúveis (complexo B e vitamina C)."
    ),
}


@dataclass
class DOMElement:
    id: int
    tag: str
    role: str
    text: str
    clickable: bool = True


@dataclass
class DOMObservation:
    url: str
    title: str
    tabs: list[str]
    active_tab_index: int
    elements: list[DOMElement]
    visible_text: str
    scrolled_to_bottom: bool
    saved_notes: dict[str, str] = field(default_factory=dict)

    def to_compact_text(self) -> str:
        els = " ".join(f"[{e.id}] {e.tag}:{e.text}" for e in self.elements[:10])
        return (
            f"url={self.url} title='{self.title}' tabs={len(self.tabs)} "
            f"active_tab={self.active_tab_index} scrolled_to_bottom={str(self.scrolled_to_bottom).lower()} "
            f"elements=({els})"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActionResult:
    ok: bool
    action: str
    summary: str
    extracted_text: str | None = None
    completes_substep: bool = True
    extra_substeps_to_check: int = 0


class BrowserAdapter(Protocol):
    def observe(self) -> DOMObservation: ...
    def execute(self, action: str, text: str | None = None) -> ActionResult: ...
    def close(self) -> None: ...


class SimulatedBrowserAdapter:
    """Multi-tab simulated browser with realistic Google -> Wikipedia -> Scroll -> Save flow."""

    def __init__(self) -> None:
        self.tabs: list[dict[str, Any]] = [
            {"url": "about:blank", "title": "Nova Aba", "topic": None, "scrolled": False, "extracted": False}
        ]
        self.active_idx = 0
        self.saved_notes: dict[str, str] = {}

    @property
    def _tab(self) -> dict[str, Any]:
        return self.tabs[self.active_idx]

    def _knowledge_for(self, topic: str) -> str:
        key = topic.strip().lower()
        return _CURATED_KNOWLEDGE.get(
            key,
            f"{topic}: resumo enciclopédico coletado via Wikipedia com definição, funções principais e referências.",
        )

    def observe(self) -> DOMObservation:
        t = self._tab
        url = t["url"]
        elements: list[DOMElement] = []
        visible = ""

        if url == "about:blank":
            elements = [DOMElement(1, "input", "addressbar", "Barra de Endereço"), DOMElement(2, "button", "link", "Google")]
            visible = "Nova aba em branco."
        elif url == "https://www.google.com":
            elements = [DOMElement(1, "input", "searchbox", "Pesquisar no Google"), DOMElement(2, "button", "submit", "Pesquisa Google")]
            visible = "Google Página Inicial"
        elif url.startswith("https://www.google.com/search"):
            topic = t["topic"] or "Tópico"
            elements = [
                DOMElement(1, "a", "link", f"{topic} – Wikipédia, a enciclopédia livre"),
                DOMElement(2, "a", "link", f"Guia completo sobre {topic}"),
            ]
            visible = f"Resultados da busca para: {topic}"
        elif "wikipedia.org" in url:
            topic = t["topic"] or "Tópico"
            if not t["scrolled"]:
                elements = [
                    DOMElement(1, "button", "scroll", "Rolar página para baixo"),
                    DOMElement(2, "button", "save", "Extrair texto parcial"),
                ]
                visible = f"{topic} (Parte 1/2): Introdução geral..."
            else:
                elements = [
                    DOMElement(1, "button", "save", "Coletar e salvar texto completo"),
                    DOMElement(2, "button", "tab", "Abrir nova aba (+)"),
                ]
                visible = self._knowledge_for(topic)

        return DOMObservation(
            url=url,
            title=t["title"],
            tabs=[tab["title"] for tab in self.tabs],
            active_tab_index=self.active_idx,
            elements=elements,
            visible_text=visible,
            scrolled_to_bottom=bool(t["scrolled"]),
            saved_notes=dict(self.saved_notes),
        )

    def execute(self, action: str, text: str | None = None) -> ActionResult:
        t = self._tab
        if action == "goto_google":
            t["url"] = "https://www.google.com"
            t["title"] = "Google"
            t["scrolled"] = False
            return ActionResult(True, action, "Navegou para Google")

        if action == "type_search":
            topic = text or "Pesquisa"
            t["topic"] = topic
            t["url"] = f"https://www.google.com/search?q={topic.replace(' ', '+')}"
            t["title"] = f"{topic} - Pesquisa Google"
            return ActionResult(True, action, f"Pesquisou '{topic}' no Google")

        if action == "click_wikipedia":
            topic = t["topic"] or text or "Tópico"
            t["topic"] = topic
            t["url"] = f"https://pt.wikipedia.org/wiki/{topic.replace(' ', '_')}"
            t["title"] = f"{topic} – Wikipédia"
            t["scrolled"] = False
            return ActionResult(True, action, f"Abriu Wikipedia para '{topic}'")

        if action == "scroll_page":
            t["scrolled"] = True
            return ActionResult(True, action, "Rolou página até o final para ler o texto completo")

        if action == "extract_and_save":
            topic = t["topic"] or text or "Tópico"
            content = self._knowledge_for(topic)
            self.saved_notes[topic] = content
            t["extracted"] = True
            return ActionResult(True, action, f"Texto de '{topic}' coletado e salvo", extracted_text=content)

        if action == "open_new_tab":
            self.tabs.append({"url": "about:blank", "title": "Nova Aba", "topic": None, "scrolled": False, "extracted": False})
            self.active_idx = len(self.tabs) - 1
            return ActionResult(True, action, f"Abriu nova aba (#{self.active_idx + 1})")

        return ActionResult(False, action, f"Ação desconhecida: {action}")

    def close(self) -> None:
        return None


def is_playwright_available() -> bool:
    try:
        import playwright.sync_api  # noqa: F401
        return True
    except ImportError:
        return False


class PlaywrightBrowserAdapter:
    """Optional real browser adapter using Playwright when installed."""

    def __init__(self, browser: str = "firefox", headless: bool = True) -> None:
        from playwright.sync_api import sync_playwright

        chosen_browser = browser.strip().lower()
        if chosen_browser not in ("firefox", "chromium", "webkit"):
            raise ValueError(f"Navegador Playwright não suportado: {browser}")

        if not headless and os.name != "nt":
            os.environ.setdefault("DISPLAY", ":0")
            xauth = Path.home() / ".Xauthority"
            if "XAUTHORITY" not in os.environ and xauth.exists():
                os.environ["XAUTHORITY"] = str(xauth)

        self.browser_name = chosen_browser
        self.headless = bool(headless)
        self._pw = sync_playwright().start()
        launcher = getattr(self._pw, chosen_browser)
        self._browser = launcher.launch(headless=self.headless)
        self._context = self._browser.new_context()
        self._pages = [self._context.new_page()]
        self._active_idx = 0
        self.saved_notes: dict[str, str] = {}

    @property
    def _page(self) -> Any:
        return self._pages[self._active_idx]

    def observe(self) -> DOMObservation:
        p = self._page
        raw_els = p.evaluate(
            """() => Array.from(document.querySelectorAll('a,button,input,textarea'))
            .slice(0, 15).map((el, i) => ({
                id: i + 1,
                tag: el.tagName.toLowerCase(),
                role: el.getAttribute('role') || el.type || 'interactive',
                text: (el.innerText || el.placeholder || el.value || el.getAttribute('aria-label') || '').trim().slice(0, 40)
            }))"""
        )
        elements = [DOMElement(e["id"], e["tag"], e["role"], e["text"] or e["tag"]) for e in raw_els]
        visible = (p.inner_text("body") or "")[:400]
        return DOMObservation(
            url=p.url,
            title=p.title(),
            tabs=[pg.title() or pg.url for pg in self._pages],
            active_tab_index=self._active_idx,
            elements=elements,
            visible_text=visible,
            scrolled_to_bottom=False,
            saved_notes=dict(self.saved_notes),
        )

    def execute(self, action: str, text: str | None = None) -> ActionResult:
        p = self._page
        if action in ("goto_wikipedia", "goto_google"):
            url = "https://en.wikipedia.org/wiki/Main_Page" if action == "goto_wikipedia" else "https://www.google.com"
            p.goto(url, timeout=15000)
            return ActionResult(True, action, f"Navegou para {url}")
        if action in ("type_search", "search_wikipedia"):
            q = text or ""
            if action == "search_wikipedia":
                p.goto(f"https://en.wikipedia.org/w/index.php?search={quote_plus(q)}", timeout=15000)
            else:
                p.locator("textarea[name='q'], input[name='q']").first.fill(q)
                p.keyboard.press("Enter")
                p.wait_for_load_state("domcontentloaded", timeout=15000)
            return ActionResult(True, action, f"Pesquisou '{q}'")
        if action == "click_wikipedia" or action.startswith("click_link_"):
            if action.startswith("click_link_"):
                idx = max(0, int(action.split("_")[-1]) - 1) if action.split("_")[-1].isdigit() else 0
                loc = p.locator("ul.mw-search-results li.mw-search-result .mw-search-result-heading a").nth(idx)
            else:
                loc = p.locator("a[href*='wikipedia.org']").first
            loc.click(timeout=10000)
            p.wait_for_load_state("domcontentloaded", timeout=15000)
            return ActionResult(True, action, "Abriu artigo")
        if action == "scroll_page":
            p.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            return ActionResult(True, action, "Rolou página")
        if action == "extract_and_save" or action.startswith("extract_p"):
            txt = (p.inner_text("body") or "")[:800]
            self.saved_notes[text or p.title()] = txt
            return ActionResult(True, action, "Texto extraído", extracted_text=txt)
        if action == "open_new_tab":
            self._pages.append(self._context.new_page())
            self._active_idx = len(self._pages) - 1
            return ActionResult(True, action, "Abriu nova aba")
        return ActionResult(False, action, f"Ação não suportada: {action}")

    def close(self) -> None:
        self._browser.close()
        self._pw.stop()


class LiveHTTPBrowserAdapter:
    """Lightweight live-web browser adapter using httpx + lxml.html over real Wikipedia."""

    def __init__(
        self,
        wiki_lang: str = "en",
        paragraphs_per_view: int = 2,
        http_client: Any = None,
        timeout: float = 20.0,
        max_paragraphs: int = 6,
    ) -> None:
        self.wiki_lang = wiki_lang
        self.paragraphs_per_view = max(1, int(paragraphs_per_view))
        self.max_paragraphs = max(2, int(max_paragraphs))
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            headers={"User-Agent": "LEBCA-Agent/0.5 (https://github.com/coxinhacrocante/LEBCA)"},
            follow_redirects=True,
            timeout=timeout,
        )
        self.tabs: list[dict[str, Any]] = [self._new_blank_tab()]
        self.active_idx = 0
        self.saved_notes: dict[str, str] = {}

    @staticmethod
    def _new_blank_tab() -> dict[str, Any]:
        return {
            "url": "about:blank",
            "title": "Nova Aba",
            "page_type": "blank",
            "topic": None,
            "search_results": [],
            "paragraphs": [],
            "scroll_offset": 0,
            "scrolled": False,
            "extracted": False,
        }

    @property
    def _tab(self) -> dict[str, Any]:
        return self.tabs[self.active_idx]

    @staticmethod
    def _parse_search_results(html_text: str, base_url: str) -> list[dict[str, str]]:
        doc = html.fromstring(html_text)
        items = doc.xpath("//ul[contains(@class,'mw-search-results')]//li[contains(@class,'mw-search-result')]")
        results: list[dict[str, str]] = []
        for item in items[:5]:
            anchors = item.xpath(".//div[contains(@class,'mw-search-result-heading')]//a[1]")
            if not anchors:
                continue
            a = anchors[0]
            title = " ".join("".join(a.itertext()).split())
            href_path = a.get("href") or ""
            if not href_path:
                continue
            snippets = item.xpath(".//div[contains(@class,'searchresult')]")
            snippet = " ".join("".join(snippets[0].itertext()).split())[:100] if snippets else ""
            results.append(
                {
                    "title": title,
                    "href_path": href_path,
                    "href": urljoin(base_url, href_path),
                    "snippet": snippet,
                }
            )
        return results

    @staticmethod
    def _parse_article_paragraphs(html_text: str) -> tuple[str, list[str]]:
        doc = html.fromstring(html_text)
        title = " ".join(doc.xpath("string(//title)").split())
        paragraphs: list[str] = []
        for p in doc.xpath("//div[@id='mw-content-text']//div[contains(@class,'mw-parser-output')]//p"):
            if p.xpath("ancestor::table"):
                continue
            txt = " ".join("".join(p.itertext()).split())
            if len(txt) > 50:
                paragraphs.append(txt)
        return title, paragraphs

    def _viewport_slice(self, tab: dict[str, Any]) -> tuple[list[str], int, int, bool]:
        paras: list[str] = tab["paragraphs"]
        total = len(paras)
        start = min(tab["scroll_offset"], max(0, total - 1)) if total else 0
        viewport = paras[start : start + self.paragraphs_per_view]
        end_idx = min(start + self.paragraphs_per_view - 1, max(0, total - 1))
        at_bottom = (start + self.paragraphs_per_view) >= total
        return viewport, start, end_idx, at_bottom

    def observe(self) -> DOMObservation:
        t = self._tab
        ptype = t["page_type"]
        elements: list[DOMElement] = []
        visible = ""
        at_bottom = False

        if ptype == "blank":
            elements = [DOMElement(1, "input", "addressbar", "Address bar"), DOMElement(2, "a", "link", "Wikipedia Home")]
            visible = "Blank tab (about:blank). No webpage loaded yet."
        elif ptype == "home":
            elements = [DOMElement(1, "input", "searchbox", "Search Wikipedia"), DOMElement(2, "button", "submit", "Submit Search")]
            visible = f"Wikipedia ({self.wiki_lang}.wikipedia.org) Main Page. Search input ready."
        elif ptype == "search_results":
            for i, r in enumerate(t["search_results"][:5], start=1):
                elements.append(DOMElement(i, "a", "link", f"{r['title']} ({r['href_path']})"))
            lines = [f"{i}. {r['title']} ({r['href_path']}): {r['snippet']}" for i, r in enumerate(t["search_results"][:5], start=1)]
            visible = "\n".join(lines) if lines else "No search results found."
        elif ptype == "article":
            viewport, start, end_idx, at_bottom = self._viewport_slice(t)
            if not at_bottom:
                elements.append(DOMElement(1, "button", "scroll", "Scroll Down"))
            elements.append(DOMElement(2, "button", "save", "Extract and Save Visible Text"))
            elements.append(DOMElement(3, "button", "tab", "Open New Tab"))
            visible = f"Paragraphs {start}-{end_idx} of {len(t['paragraphs'])}:\n" + "\n".join(viewport)

        return DOMObservation(
            url=t["url"],
            title=t["title"],
            tabs=[tab["title"] for tab in self.tabs],
            active_tab_index=self.active_idx,
            elements=elements,
            visible_text=visible,
            scrolled_to_bottom=at_bottom,
            saved_notes=dict(self.saved_notes),
        )

    def build_decision_prompt(
        self,
        cursor: dict[str, Any],
        obs: DOMObservation,
        mem_text: str,
    ) -> tuple[str, str, dict[str, str]]:
        t = self._tab
        ptype = t["page_type"]
        topic = cursor["topic"]
        step_title = cursor["step_title"]

        if ptype == "blank":
            return (
                f"Browser is on a blank tab (about:blank). Objective: {step_title}. Open Wikipedia first.",
                "Choose the browser action to open Wikipedia.",
                {
                    "goto_wikipedia": "Open Wikipedia homepage to start searching",
                    "open_new_tab": "Open another blank tab",
                },
            )

        if ptype == "home":
            return (
                f"Browser is on Wikipedia Main Page ({obs.url}). Search box is ready for '{topic}'. Step goal: {step_title}.",
                f"Choose the action to search Wikipedia for '{topic}'.",
                {
                    "search_wikipedia": f"Type '{topic}' in Wikipedia search box and submit",
                    "goto_wikipedia": "Reload Wikipedia homepage",
                    "open_new_tab": "Open a new blank tab",
                },
            )

        if ptype == "search_results":
            results = t["search_results"][:5]
            if not results:
                return (
                    f"Wikipedia search for '{topic}' returned no results.",
                    "Choose the next action to recover.",
                    {"search_wikipedia": "Retry search", "open_new_tab": "Open new tab"},
                )
            state_text = f"Page: Wikipedia Search Results for '{topic}'. Step goal: {step_title}."
            instructions = f"Which search result link should be clicked to read the dedicated article for '{step_title}'?"
            criteria = {f"click_link_{i}": f"{r['title']} ({r['href_path']})" for i, r in enumerate(results, start=1)}
            return state_text, instructions, criteria

        if not t.get("scrolled"):
            return (
                f"Opened article '{obs.title}' ({obs.url}) with {len(t['paragraphs'])} paragraphs. We need to scroll down first to inspect paragraphs for: {step_title}.",
                "Choose the action to scroll down and inspect the article paragraphs.",
                {
                    "scroll_page": "Scroll down the Wikipedia article to read its paragraphs",
                    "open_new_tab": "Abandon article and open a blank tab",
                },
            )

        if not t["extracted"]:
            clean_paras = [_WIKI_CIT_RE.sub("", p).strip() for p in t["paragraphs"][: self.max_paragraphs]]
            if not clean_paras:
                return (
                    f"Article '{obs.title}' has no body paragraphs available.",
                    "Choose the next action.",
                    {"open_new_tab": "Open a new blank tab"},
                )
            para_block = "\n".join(f"[P{i}] {p}" for i, p in enumerate(clean_paras))
            return (
                f"Article: {obs.title}. Target info to find: {step_title}.\nParagraphs on page:\n{para_block}",
                f"Which paragraph (P0 to P{len(clean_paras) - 1}) directly answers: {step_title}?",
                {f"extract_p{i}": f"Paragraph {i}: {p[:85]}" for i, p in enumerate(clean_paras)},
            )

        return (
            f"Extraction finished and saved for '{topic}' from '{obs.title}'. Ready to open a new blank tab for the next step.",
            "Choose the action to open a new blank browser tab for the next step.",
            {
                "open_new_tab": "Open a new blank browser tab for the next research topic",
                "goto_wikipedia": "Stay in this tab and reload Wikipedia homepage",
            },
        )

    def execute(self, action: str, text: str | None = None) -> ActionResult:
        t = self._tab
        if action in ("goto_wikipedia", "goto_google"):
            url = f"https://{self.wiki_lang}.wikipedia.org/wiki/Main_Page"
            resp = self._client.get(url)
            resp.raise_for_status()
            doc = html.fromstring(resp.text)
            title = " ".join(doc.xpath("string(//title)").split()) or f"Wikipedia ({self.wiki_lang})"
            t.update(
                {
                    "url": str(resp.url),
                    "title": title,
                    "page_type": "home",
                    "search_results": [],
                    "paragraphs": [],
                    "scroll_offset": 0,
                    "extracted": False,
                }
            )
            return ActionResult(True, action, f"Abriu {str(resp.url)}")

        if action in ("search_wikipedia", "type_search"):
            was_blank = t["page_type"] == "blank"
            topic = (text or t["topic"] or "Wikipedia").strip()
            t["topic"] = topic
            search_url = f"https://{self.wiki_lang}.wikipedia.org/w/index.php?search={quote_plus(topic)}"
            resp = self._client.get(search_url)
            resp.raise_for_status()
            final_url = str(resp.url)
            if "search=" not in final_url:
                title, paragraphs = self._parse_article_paragraphs(resp.text)
                if paragraphs:
                    t.update(
                        {
                            "url": final_url,
                            "title": title or topic,
                            "page_type": "article",
                            "search_results": [],
                            "paragraphs": paragraphs,
                            "scroll_offset": 0,
                            "scrolled": False,
                            "extracted": False,
                        }
                    )
                    return ActionResult(
                        True,
                        action,
                        f"Pesquisou '{topic}' (redirecionado direto para '{t['title']}', {len(paragraphs)} parágrafos)",
                        extra_substeps_to_check=(2 if was_blank else 1),
                    )

            results = self._parse_search_results(resp.text, final_url)
            doc = html.fromstring(resp.text)
            title = " ".join(doc.xpath("string(//title)").split()) or f"Busca: {topic}"
            t.update(
                {
                    "url": final_url,
                    "title": title,
                    "page_type": "search_results",
                    "search_results": results,
                    "paragraphs": [],
                    "scroll_offset": 0,
                    "scrolled": False,
                    "extracted": False,
                }
            )
            return ActionResult(
                True,
                action,
                f"Pesquisou '{topic}' na Wikipedia ({len(results)} resultados)",
                extra_substeps_to_check=(1 if was_blank else 0),
            )

        if action.startswith("click_link_") or action == "click_wikipedia":
            results = t["search_results"]
            if not results:
                return ActionResult(False, action, "Nenhum resultado disponível para clicar", completes_substep=False)
            idx = 0
            if action.startswith("click_link_"):
                try:
                    idx = max(0, int(action.split("_")[-1]) - 1)
                except ValueError:
                    idx = 0
            if idx >= len(results):
                idx = 0
            chosen_res = results[idx]
            resp = self._client.get(chosen_res["href"])
            resp.raise_for_status()
            title, paragraphs = self._parse_article_paragraphs(resp.text)
            t.update(
                {
                    "url": str(resp.url),
                    "title": title or chosen_res["title"],
                    "page_type": "article",
                    "paragraphs": paragraphs,
                    "scroll_offset": 0,
                    "scrolled": False,
                    "extracted": False,
                }
            )
            return ActionResult(True, action, f"Abriu '{t['title']}' ({t['url']}) — {len(paragraphs)} parágrafos")

        if action == "scroll_page":
            if t["page_type"] != "article" or not t["paragraphs"]:
                return ActionResult(False, action, "Página atual não é um artigo rolável", completes_substep=False)
            total = len(t["paragraphs"])
            t["scrolled"] = True
            if t["scroll_offset"] + self.paragraphs_per_view < total:
                t["scroll_offset"] += self.paragraphs_per_view
            return ActionResult(
                True,
                action,
                f"Rolou artigo '{t['title']}' ({total} parágrafos carregados)",
                completes_substep=True,
            )

        if action.startswith("extract_p") or action == "extract_and_save":
            if t["page_type"] != "article" or not t["paragraphs"]:
                return ActionResult(False, action, "Nenhum artigo carregado para extrair", completes_substep=False)
            idx = 0
            if action.startswith("extract_p"):
                try:
                    idx = max(0, int(action.replace("extract_p", "")))
                except ValueError:
                    idx = 0
            idx = min(idx, len(t["paragraphs"]) - 1)
            topic = t["topic"] or text or t["title"]
            content = f"[{t['title']} | {t['url']} | P{idx}]\n{t['paragraphs'][idx]}"
            self.saved_notes[topic] = content
            t["extracted"] = True
            return ActionResult(
                True,
                action,
                f"Capturou P{idx} real de '{t['title']}'",
                extracted_text=content,
                completes_substep=True,
            )

        if action == "open_new_tab":
            self.tabs.append(self._new_blank_tab())
            self.active_idx = len(self.tabs) - 1
            return ActionResult(True, action, f"Abriu nova aba (#{self.active_idx + 1})", completes_substep=True)

        return ActionResult(False, action, f"Ação desconhecida: {action}", completes_substep=False)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def detect_browser_capabilities() -> dict[str, Any]:
    """Inspect available navigation technologies and browser binaries on the host."""
    ff_bin = shutil.which("firefox-esr") or shutil.which("firefox")
    ch_bin = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    pw_ok = is_playwright_available()
    return {
        "technologies": {
            "marionette": {
                "label": "Marionette Nativo (Firefox)",
                "available": bool(ff_bin),
                "browsers": ["firefox"],
                "supports_headless_toggle": True,
                "download_url": "https://www.mozilla.org/firefox/all/",
            },
            "http_dom": {
                "label": "HTTP + DOM (Leve, sem browser)",
                "available": True,
                "browsers": [],
                "supports_headless_toggle": False,
                "fixed_headless": True,
                "download_url": "https://www.python-httpx.org/",
            },
            "playwright": {
                "label": "Playwright",
                "available": pw_ok,
                "browsers": ["firefox", "chromium", "webkit"],
                "supports_headless_toggle": True,
                "download_url": "https://playwright.dev/python/docs/intro",
            },
            "simulated": {
                "label": "Simulador Offline (~1 ms)",
                "available": True,
                "browsers": [],
                "supports_headless_toggle": False,
                "fixed_headless": True,
            },
        },
        "browsers": {
            "firefox": {
                "label": "Firefox (ESR)",
                "available": bool(ff_bin),
                "binary": ff_bin,
                "download_url": "https://www.mozilla.org/firefox/all/",
            },
            "chromium": {
                "label": "Chromium / Chrome",
                "available": bool(ch_bin),
                "binary": ch_bin,
                "download_url": "https://www.chromium.org/getting-involved/download-chromium/",
            },
            "webkit": {
                "label": "WebKit (Playwright)",
                "available": pw_ok,
                "binary": None,
                "download_url": "https://playwright.dev/python/docs/browsers",
            },
        },
        "defaults": {
            "nav_tech": "marionette" if ff_bin else "http_dom",
            "browser": "firefox",
            "headless": False if ff_bin else True,
        },
    }


def validate_browser_config(
    nav_tech: str | None = None,
    browser: str = "firefox",
    headless: bool = False,
    legacy_adapter: str | None = None,
) -> tuple[str, str, bool]:
    """Resolve and validate (nav_tech, browser, headless), raising ValueError/RuntimeError if invalid."""
    if nav_tech is None:
        legacy_map: dict[str | None, tuple[str, str, bool]] = {
            None: ("simulated", "none", True),
            "simulated": ("simulated", "none", True),
            "live_http": ("http_dom", "none", True),
            "firefox_visible": ("marionette", "firefox", False),
            "playwright": ("playwright", "firefox", True),
        }
        if legacy_adapter not in legacy_map:
            raise ValueError(f"Adaptador legado desconhecido: {legacy_adapter}")
        return legacy_map[legacy_adapter]

    tech = nav_tech.strip().lower()
    br = (browser or "firefox").strip().lower()

    if tech in ("simulated", "http_dom"):
        return tech, "none", True

    if tech == "marionette":
        if br != "firefox":
            raise ValueError("A tecnologia Marionette suporta apenas o navegador Firefox.")
        if not (shutil.which("firefox-esr") or shutil.which("firefox")):
            raise RuntimeError("Firefox (firefox-esr/firefox) não encontrado no sistema.")
        return tech, br, bool(headless)

    if tech == "playwright":
        if br not in ("firefox", "chromium", "webkit"):
            raise ValueError(f"Navegador Playwright inválido: {browser}")
        if not is_playwright_available():
            raise RuntimeError("Playwright não está instalado neste ambiente (.venv).")
        return tech, br, bool(headless)

    raise ValueError(f"Tecnologia de navegação desconhecida: {nav_tech}")


def create_browser_adapter(
    nav_tech: str | None = None,
    browser: str = "firefox",
    headless: bool = False,
    keep_open: bool = False,
    legacy_adapter: str | None = None,
    wiki_lang: str = "en",
) -> BrowserAdapter:
    """Instantiate the configured browser adapter from (nav_tech, browser, headless)."""
    tech, br, resolved_headless = validate_browser_config(
        nav_tech=nav_tech,
        browser=browser,
        headless=headless,
        legacy_adapter=legacy_adapter,
    )
    if tech == "simulated":
        return SimulatedBrowserAdapter()
    if tech == "http_dom":
        return LiveHTTPBrowserAdapter(wiki_lang=wiki_lang)
    if tech == "marionette":
        from .firefox_adapter import VisibleFirefoxAdapter

        return VisibleFirefoxAdapter(
            wiki_lang=wiki_lang,
            headless=resolved_headless,
            keep_open=(keep_open and not resolved_headless),
        )
    if tech == "playwright":
        return PlaywrightBrowserAdapter(browser=br, headless=resolved_headless)
    raise ValueError(f"Tecnologia não suportada: {tech}")
