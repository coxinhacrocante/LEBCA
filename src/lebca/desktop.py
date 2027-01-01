"""Standalone Desktop Application launcher (pywebview or Edge/Chrome --app mode)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


def _wait_for_server(url: str, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/api/status", timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _find_app_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "microsoft-edge",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ]
    for cand in candidates:
        if os.path.isabs(cand):
            if Path(cand).exists():
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def launch_desktop_app(
    workspace_root: Path | str = ".",
    host: str = "127.0.0.1",
    port: int = 8765,
    remote_url: str | None = None,
    width: int = 1280,
    height: int = 820,
) -> int:
    """Launch LEBCA as a standalone native desktop window."""
    if remote_url:
        target_url = remote_url.rstrip("/")
    else:
        import uvicorn
        from .server import create_app

        app = create_app(workspace_root)
        target_url = f"http://{host}:{port}"
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        threading.Thread(target=server.run, daemon=True).start()
        _wait_for_server(target_url, timeout_s=8.0)

    # 1. Prefer native OS WebView via pywebview
    try:
        import webview  # type: ignore

        webview.create_window(
            "LEBCA — System 1 Desktop",
            target_url,
            width=width,
            height=height,
            min_size=(960, 640),
        )
        webview.start()
        return 0
    except ImportError:
        pass

    # 2. Fallback: frameless standalone Chromium/Edge --app window
    browser = _find_app_browser()
    if browser:
        profile_dir = Path(tempfile.gettempdir()) / "lebca_desktop_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                browser,
                f"--app={target_url}",
                f"--window-size={width},{height}",
                f"--user-data-dir={profile_dir}",
                "--class=LEBCA",
            ]
        )
        proc.wait()
        return 0

    print(f"LEBCA Desktop backend ativo em: {target_url}")
    if not remote_url:
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
    return 0
