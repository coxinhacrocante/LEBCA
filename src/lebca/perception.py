"""Browser perception and execution adapters (Simulated multi-tab DOM + Playwright)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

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
    """Optional real headless browser adapter using Playwright when installed."""

    def __init__(self, headless: bool = True) -> None:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.firefox.launch(headless=headless)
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
        if action == "goto_google":
            p.goto("https://www.google.com", timeout=15000)
            return ActionResult(True, action, "Navegou para Google")
        if action == "type_search":
            q = text or ""
            p.locator("textarea[name='q'], input[name='q']").first.fill(q)
            p.keyboard.press("Enter")
            p.wait_for_load_state("domcontentloaded", timeout=15000)
            return ActionResult(True, action, f"Pesquisou '{q}'")
        if action == "click_wikipedia":
            p.locator("a[href*='wikipedia.org']").first.click(timeout=10000)
            p.wait_for_load_state("domcontentloaded", timeout=15000)
            return ActionResult(True, action, "Abriu Wikipedia")
        if action == "scroll_page":
            p.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            return ActionResult(True, action, "Rolou página")
        if action == "extract_and_save":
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
