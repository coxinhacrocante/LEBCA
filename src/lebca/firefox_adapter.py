"""Visible Firefox ESR browser adapter using Marionette v3 TCP protocol (zero extra dependencies)."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from .perception import ActionResult, DOMElement, DOMObservation

_CITATION_RE = re.compile(r"\[\d+\]")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_display_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    xauth = Path.home() / ".Xauthority"
    if "XAUTHORITY" not in env and xauth.exists():
        env["XAUTHORITY"] = str(xauth)
    return env


class _MarionetteClient:
    """Minimal pure-stdlib Marionette v3 TCP client for Firefox ESR."""

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or shutil.which("firefox-esr") or shutil.which("firefox") or "firefox-esr"
        self.port: int = 0
        self.profile_dir: Path | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.sock: socket.socket | None = None
        self._msg_id = 0

    def start(self, startup_timeout: float = 45.0, headless: bool = False) -> None:
        self.port = _pick_free_port()
        self.profile_dir = Path(tempfile.mkdtemp(prefix="lebca_ff_"))
        user_js = (
            f'user_pref("marionette.port", {self.port});\n'
            'user_pref("browser.shell.checkDefaultBrowser", false);\n'
            'user_pref("browser.startup.homepage_override.mstone", "ignore");\n'
            'user_pref("datareporting.policy.dataSubmissionEnabled", false);\n'
            'user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);\n'
            'user_pref("browser.sessionstore.resume_from_crash", false);\n'
            'user_pref("browser.tabs.warnOnClose", false);\n'
            'user_pref("browser.tabs.warnOnCloseOtherTabs", false);\n'
        )
        (self.profile_dir / "user.js").write_text(user_js, encoding="utf-8")

        cmd = [self.binary]
        if headless:
            cmd.append("--headless")
        cmd.extend([
            "--no-remote",
            "--profile",
            str(self.profile_dir),
            "--marionette",
            "about:blank",
        ])

        self.proc = subprocess.Popen(
            cmd,
            env=_build_display_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        deadline = time.monotonic() + startup_timeout
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Firefox encerrou inesperadamente (exit={self.proc.returncode})")
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                s.settimeout(30.0)
                self.sock = s
                break
            except OSError as exc:
                last_err = exc
                time.sleep(0.4)

        if self.sock is None:
            self.close(keep_open=False)
            raise TimeoutError(f"Firefox Marionette não respondeu na porta {self.port}: {last_err}")

        # Consume Marionette handshake greeting packet
        self._recv_packet()
        self.command("WebDriver:NewSession", {"capabilities": {}})
        if not headless:
            try:
                self.command("WebDriver:SetWindowRect", {"x": 40, "y": 40, "width": 1360, "height": 900})
            except Exception:
                pass

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Conexão Marionette encerrada pelo Firefox")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_packet(self) -> Any:
        assert self.sock is not None
        len_bytes = bytearray()
        while True:
            ch = self.sock.recv(1)
            if not ch:
                raise ConnectionError("Conexão Marionette encerrada antes do cabeçalho")
            if ch == b":":
                break
            len_bytes.extend(ch)
        byte_len = int(len_bytes.decode("ascii"))
        payload = self._recv_exact(byte_len).decode("utf-8")
        return json.loads(payload)

    def command(self, name: str, params: dict[str, Any] | None = None) -> Any:
        if self.sock is None:
            raise RuntimeError("Sessão Marionette não iniciada")
        self._msg_id += 1
        req_id = self._msg_id
        raw = json.dumps([0, req_id, name, params or {}], ensure_ascii=False).encode("utf-8")
        header = f"{len(raw)}:".encode("ascii")
        self.sock.sendall(header + raw)

        while True:
            pkt = self._recv_packet()
            if isinstance(pkt, list) and len(pkt) >= 4 and pkt[0] == 1 and pkt[1] == req_id:
                err = pkt[2]
                if err:
                    raise RuntimeError(f"Marionette error em {name}: {err}")
                return pkt[3]

    def navigate(self, url: str) -> None:
        self.command("WebDriver:Navigate", {"url": url})

    def current_url(self) -> str:
        res = self.command("WebDriver:GetCurrentURL")
        return str((res or {}).get("value", ""))

    def title(self) -> str:
        res = self.command("WebDriver:GetTitle")
        return str((res or {}).get("value", ""))

    def execute_script(self, script: str, args: list[Any] | None = None) -> Any:
        res = self.command("WebDriver:ExecuteScript", {"script": script, "args": args or []})
        return (res or {}).get("value")

    def new_tab(self) -> str:
        res = self.command("WebDriver:NewWindow", {"type": "tab", "focus": True})
        handle = str((res or {}).get("handle", ""))
        if handle:
            self.command("WebDriver:SwitchToWindow", {"handle": handle, "focus": True})
        return handle

    def close(self, keep_open: bool = False) -> None:
        if self.sock is not None:
            try:
                if not keep_open:
                    self.command("WebDriver:DeleteSession")
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        if not keep_open:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=5.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            self.proc = None
            if self.profile_dir is not None:
                shutil.rmtree(self.profile_dir, ignore_errors=True)
                self.profile_dir = None


class VisibleFirefoxAdapter:
    """Real visible Firefox browser adapter on antiX X11 with live HUD and highlights."""

    def __init__(
        self,
        wiki_lang: str = "en",
        step_delay_s: float = 0.9,
        keep_open: bool = False,
        headless: bool = False,
        client: Any = None,
        max_paragraphs: int = 6,
    ) -> None:
        self.wiki_lang = wiki_lang
        self.headless = bool(headless)
        self.step_delay_s = 0.0 if self.headless else max(0.0, float(step_delay_s))
        self.keep_open = False if self.headless else bool(keep_open)
        self.max_paragraphs = max(2, int(max_paragraphs))
        self._client = client or _MarionetteClient()
        if client is None:
            self._client.start(headless=self.headless)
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
            "scrolled": False,
            "extracted": False,
        }

    @property
    def _tab(self) -> dict[str, Any]:
        return self.tabs[self.active_idx]

    def _pause(self, factor: float = 1.0) -> None:
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s * factor)

    def show_decision_hud(
        self,
        iteration: int,
        action: str,
        confidence: float,
        step_title: str,
        model_name: str = "",
    ) -> None:
        """Render or update a floating top-right LEBCA HUD overlay in the live Firefox page."""
        if self.headless:
            return
        try:
            self._client.execute_script(
                """
                const [iterNum, act, confPct, goal, model] = arguments;
                const root = document.body || document.documentElement;
                if (!root) return;
                let hud = document.getElementById('lebca-hud-banner');
                if (!hud) {
                  hud = document.createElement('div');
                  hud.id = 'lebca-hud-banner';
                  hud.style.cssText = [
                    'position:fixed', 'top:14px', 'right:14px', 'z-index:2147483647',
                    'max-width:390px', 'padding:12px 14px', 'border-radius:12px',
                    'background:rgba(15,17,24,0.92)', 'color:#f1f5f9',
                    'border:2px solid #e07a5f', 'box-shadow:0 12px 30px rgba(0,0,0,0.45)',
                    'font-family:system-ui,-apple-system,sans-serif', 'font-size:13px',
                    'line-height:1.4', 'pointer-events:none'
                  ].join(';');
                  root.appendChild(hud);
                }
                hud.innerHTML =
                  '<div style="font-weight:700;color:#e07a5f;margin-bottom:4px">LEBCA System 1 • Ao Vivo</div>' +
                  '<div><strong>Passo #' + iterNum + ':</strong> <code>' + act + '</code> (' + confPct + '%)</div>' +
                  '<div style="color:#94a3b8;font-size:11.5px;margin-top:3px">' + goal + '</div>' +
                  (model ? '<div style="color:#64748b;font-size:10.5px;margin-top:2px">' + model + '</div>' : '');
                """,
                [iteration, action, f"{confidence * 100:.1f}", step_title[:120], model_name],
            )
        except Exception:
            pass

    def show_mission_complete_hud(self, summary: str) -> None:
        """Update the HUD overlay to emerald when the mission finishes."""
        if self.headless:
            return
        try:
            self._client.execute_script(
                """
                const [msg] = arguments;
                const root = document.body || document.documentElement;
                if (!root) return;
                let hud = document.getElementById('lebca-hud-banner');
                if (!hud) {
                  hud = document.createElement('div');
                  hud.id = 'lebca-hud-banner';
                  hud.style.cssText = [
                    'position:fixed', 'top:14px', 'right:14px', 'z-index:2147483647',
                    'max-width:390px', 'padding:12px 14px', 'border-radius:12px',
                    'background:rgba(15,17,24,0.94)', 'color:#ecfdf5',
                    'border:2px solid #34d399', 'box-shadow:0 12px 30px rgba(0,0,0,0.45)',
                    'font-family:system-ui,-apple-system,sans-serif', 'font-size:13px',
                    'pointer-events:none'
                  ].join(';');
                  root.appendChild(hud);
                } else {
                  hud.style.borderColor = '#34d399';
                }
                hud.innerHTML =
                  '<div style="font-weight:700;color:#34d399;margin-bottom:4px">✓ Missão LEBCA concluída!</div>' +
                  '<div>' + msg + '</div>';
                """,
                [summary[:180]],
            )
        except Exception:
            pass

    def _highlight_search_link(self, index: int) -> None:
        if self.headless:
            return
        try:
            self._client.execute_script(
                """
                const idx = arguments[0];
                const items = Array.from(document.querySelectorAll('ul.mw-search-results li.mw-search-result .mw-search-result-heading a'));
                const el = items[idx];
                if (!el) return;
                el.scrollIntoView({behavior:'smooth', block:'center'});
                el.style.outline = '3px solid #e07a5f';
                el.style.background = 'rgba(224,122,95,0.22)';
                el.style.borderRadius = '4px';
                el.style.padding = '2px 5px';
                """,
                [index],
            )
            self._pause(0.8)
        except Exception:
            pass

    def _highlight_paragraph(self, index: int, badge_text: str) -> None:
        if self.headless:
            return
        try:
            self._client.execute_script(
                """
                const [idx, badge] = arguments;
                const ps = Array.from(document.querySelectorAll('#mw-content-text .mw-parser-output p'))
                  .filter(p => !p.closest('table') && (p.innerText || '').trim().length > 50);
                const el = ps[idx];
                if (el) {
                  el.scrollIntoView({behavior:'smooth', block:'center'});
                  el.style.outline = '3px solid #34d399';
                  el.style.background = 'rgba(52,211,153,0.18)';
                  el.style.borderRadius = '6px';
                  el.style.padding = '6px';
                }
                const hud = document.getElementById('lebca-hud-banner');
                if (hud) {
                  hud.style.borderColor = '#34d399';
                  const tag = document.createElement('div');
                  tag.style.cssText = 'color:#34d399;font-weight:600;margin-top:4px';
                  tag.textContent = badge;
                  hud.appendChild(tag);
                }
                """,
                [index, badge_text],
            )
            self._pause(1.1)
        except Exception:
            pass

    def _extract_search_results_js(self) -> list[dict[str, str]]:
        raw = self._client.execute_script(
            """
            return Array.from(document.querySelectorAll('ul.mw-search-results li.mw-search-result'))
              .slice(0, 5)
              .map(li => {
                const a = li.querySelector('.mw-search-result-heading a');
                const sn = li.querySelector('.searchresult');
                if (!a) return null;
                return {
                  title: (a.innerText || '').trim(),
                  href_path: a.getAttribute('href') || '',
                  href: a.href || '',
                  snippet: ((sn && sn.innerText) || '').trim().slice(0, 100)
                };
              })
              .filter(Boolean);
            """
        )
        return list(raw or [])

    def _extract_paragraphs_js(self) -> list[str]:
        raw = self._client.execute_script(
            """
            return Array.from(document.querySelectorAll('#mw-content-text .mw-parser-output p'))
              .filter(p => !p.closest('table'))
              .map(p => (p.innerText || '').replace(/\\s+/g, ' ').trim())
              .filter(t => t.length > 50)
              .slice(0, 15);
            """
        )
        return list(raw or [])

    def observe(self) -> DOMObservation:
        t = self._tab
        ptype = t["page_type"]
        elements: list[DOMElement] = []
        visible = ""

        if ptype == "blank":
            elements = [DOMElement(1, "input", "addressbar", "Address bar"), DOMElement(2, "a", "link", "Wikipedia Home")]
            visible = "Blank tab (about:blank). No webpage loaded yet."
        elif ptype == "home":
            elements = [DOMElement(1, "input", "searchbox", "Search Wikipedia"), DOMElement(2, "button", "submit", "Submit Search")]
            visible = f"Wikipedia ({self.wiki_lang}.wikipedia.org) Main Page. Search input ready."
        elif ptype == "search_results":
            for i, r in enumerate(t["search_results"][:5], start=1):
                elements.append(DOMElement(i, "a", "link", f"{r['title']} ({r['href_path']})"))
            visible = "\n".join(f"{i}. {r['title']} ({r['href_path']})" for i, r in enumerate(t["search_results"][:5], start=1))
        elif ptype == "article":
            if not t["scrolled"]:
                elements = [
                    DOMElement(1, "button", "scroll", "Scroll Down Article"),
                    DOMElement(2, "button", "tab", "Open New Tab"),
                ]
            else:
                for i, p in enumerate(t["paragraphs"][: self.max_paragraphs]):
                    elements.append(DOMElement(i + 1, "p", "paragraph", f"[P{i}] {p[:45]}..."))
            visible = "\n".join(f"[P{i}] {p}" for i, p in enumerate(t["paragraphs"][: self.max_paragraphs]))

        return DOMObservation(
            url=t["url"],
            title=t["title"],
            tabs=[tab["title"] for tab in self.tabs],
            active_tab_index=self.active_idx,
            elements=elements,
            visible_text=visible,
            scrolled_to_bottom=bool(t["scrolled"]),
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
            return (
                f"Page: Wikipedia Search Results for '{topic}'. Step goal: {step_title}.",
                f"Which search result link should be clicked to read the dedicated article for '{step_title}'?",
                {f"click_link_{i}": f"{r['title']} ({r['href_path']})" for i, r in enumerate(results, start=1)},
            )

        if not t["scrolled"]:
            return (
                f"Opened article '{obs.title}' ({obs.url}) with {len(t['paragraphs'])} paragraphs. We need to scroll down first to inspect paragraphs for: {step_title}.",
                "Choose the action to scroll down and inspect the article paragraphs.",
                {
                    "scroll_page": "Scroll down the Wikipedia article to read its paragraphs",
                    "open_new_tab": "Abandon article and open a blank tab",
                },
            )

        if not t["extracted"]:
            clean_paras = [_CITATION_RE.sub("", p).strip() for p in t["paragraphs"][: self.max_paragraphs]]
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
            self._client.navigate(url)
            self._pause(0.8)
            t.update(
                {
                    "url": self._client.current_url() or url,
                    "title": self._client.title() or f"Wikipedia ({self.wiki_lang})",
                    "page_type": "home",
                    "search_results": [],
                    "paragraphs": [],
                    "scrolled": False,
                    "extracted": False,
                }
            )
            return ActionResult(True, action, f"Abriu {t['url']} no Firefox")

        if action in ("search_wikipedia", "type_search"):
            was_blank = t["page_type"] == "blank"
            topic = (text or t["topic"] or "Wikipedia").strip()
            t["topic"] = topic
            try:
                self._client.execute_script(
                    """
                    const q = arguments[0];
                    const inp = document.querySelector('#searchInput, input[name="search"]');
                    if (inp) {
                      inp.focus();
                      inp.value = q;
                      inp.style.outline = '3px solid #38bdf8';
                    }
                    """,
                    [topic],
                )
                self._pause(0.5)
            except Exception:
                pass

            search_url = f"https://{self.wiki_lang}.wikipedia.org/w/index.php?search={quote_plus(topic)}"
            self._client.navigate(search_url)
            self._pause(0.9)
            final_url = self._client.current_url() or search_url
            title = self._client.title() or f"Busca: {topic}"

            if "search=" not in final_url:
                paragraphs = self._extract_paragraphs_js()
                if paragraphs:
                    t.update(
                        {
                            "url": final_url,
                            "title": title,
                            "page_type": "article",
                            "search_results": [],
                            "paragraphs": paragraphs,
                            "scrolled": False,
                            "extracted": False,
                        }
                    )
                    return ActionResult(
                        True,
                        action,
                        f"Pesquisou '{topic}' (redirecionado direto para '{title}', {len(paragraphs)} parágrafos)",
                        extra_substeps_to_check=(2 if was_blank else 1),
                    )

            results = self._extract_search_results_js()
            t.update(
                {
                    "url": final_url,
                    "title": title,
                    "page_type": "search_results",
                    "search_results": results,
                    "paragraphs": [],
                    "scrolled": False,
                    "extracted": False,
                }
            )
            return ActionResult(
                True,
                action,
                f"Pesquisou '{topic}' no Firefox ({len(results)} resultados)",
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
            self._highlight_search_link(idx)
            self._client.navigate(chosen_res["href"])
            self._pause(0.9)
            paragraphs = self._extract_paragraphs_js()
            t.update(
                {
                    "url": self._client.current_url() or chosen_res["href"],
                    "title": self._client.title() or chosen_res["title"],
                    "page_type": "article",
                    "paragraphs": paragraphs,
                    "scrolled": False,
                    "extracted": False,
                }
            )
            return ActionResult(True, action, f"Abriu '{t['title']}' ({t['url']}) — {len(paragraphs)} parágrafos")

        if action == "scroll_page":
            if t["page_type"] != "article":
                return ActionResult(False, action, "Página atual não é um artigo", completes_substep=False)
            try:
                self._client.execute_script("window.scrollBy({top: 480, behavior: 'smooth'});")
            except Exception:
                pass
            self._pause(0.9)
            t["scrolled"] = True
            return ActionResult(True, action, f"Rolou artigo '{t['title']}' visivelmente no Firefox", completes_substep=True)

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
            self._highlight_paragraph(idx, f"✓ Capturado P{idx} — {t['title']}")
            return ActionResult(
                True,
                action,
                f"Capturou P{idx} real de '{t['title']}'",
                extracted_text=content,
                completes_substep=True,
            )

        if action == "open_new_tab":
            self._client.new_tab()
            self._pause(0.5)
            self.tabs.append(self._new_blank_tab())
            self.active_idx = len(self.tabs) - 1
            return ActionResult(True, action, f"Abriu nova aba real no Firefox (#{self.active_idx + 1})", completes_substep=True)

        return ActionResult(False, action, f"Ação desconhecida: {action}", completes_substep=False)

    def close(self) -> None:
        if self.keep_open:
            self.show_mission_complete_hud(f"{len(self.saved_notes)} tópico(s) capturado(s) na Wikipedia!")
        self._client.close(keep_open=self.keep_open)


FirefoxMarionetteAdapter = VisibleFirefoxAdapter
