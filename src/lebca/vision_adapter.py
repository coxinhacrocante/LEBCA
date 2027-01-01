"""Universal Desktop Vision capture and Set-of-Mark (SoM) overlay adapter."""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


@dataclass
class UIElementBox:
    """Clickable UI region annotated with a Set-of-Mark numeric badge."""

    id: int
    label: str
    role: str
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        cx, cy = self.center
        d["cx"] = cx
        d["cy"] = cy
        return d


@dataclass
class VisionObservation:
    """Annotated screen observation ready for System 1 or UI preview."""

    source: str  # "desktop_real" | "simulated_desktop"
    width: int
    height: int
    elements: list[UIElementBox]
    image_png_b64: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "width": self.width,
            "height": self.height,
            "elements": [e.to_dict() for e in self.elements],
            "image_png_b64": self.image_png_b64,
        }


class SetOfMarkOverlay:
    """Draws high-contrast numbered bounding boxes onto any PIL Image."""

    @staticmethod
    def annotate(img: Image.Image, elements: list[UIElementBox]) -> bytes:
        canvas = img.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        palette = [(224, 122, 95), (56, 189, 248), (167, 139, 250), (52, 211, 153), (251, 191, 36)]

        for idx, el in enumerate(elements):
            col = palette[idx % len(palette)]
            x1, y1 = el.x, el.y
            x2, y2 = el.x + el.width, el.y + el.height
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            badge_w = 24 if el.id < 10 else 30
            bx1, by1 = max(0, x1), max(0, y1 - 18)
            draw.rectangle([bx1, by1, bx1 + badge_w, by1 + 18], fill=col)
            draw.text((bx1 + 5, by1 + 3), f"[{el.id}]", fill=(12, 13, 16))

        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue()


class DesktopVisionAdapter:
    """Captures desktop screen (when available) or renders a realistic Set-of-Mark UI scene."""

    @staticmethod
    def _try_real_capture() -> Image.Image | None:
        if os.name == "posix" and not os.environ.get("DISPLAY"):
            return None
        try:
            from PIL import ImageGrab

            return ImageGrab.grab()
        except Exception:
            pass
        if shutil.which("scrot"):
            try:
                tmp = Path(tempfile.gettempdir()) / "lebca_cap.png"
                subprocess.run(["scrot", "-o", str(tmp)], check=True, timeout=4)
                img = Image.open(tmp).convert("RGB")
                tmp.unlink(missing_ok=True)
                return img
            except Exception:
                pass
        return None

    @staticmethod
    def _render_simulated_scene(width: int = 640, height: int = 400) -> tuple[Image.Image, list[UIElementBox]]:
        img = Image.new("RGB", (width, height), color=(18, 20, 26))
        draw = ImageDraw.Draw(img)

        # Browser chrome bar
        draw.rectangle([0, 0, width, 44], fill=(28, 31, 40))
        draw.text((16, 15), "LEBCA Browser — https://www.google.com/search?q=Carboidratos", fill=(220, 224, 234))

        elements = [
            UIElementBox(1, "Barra de Busca", "input", 24, 64, 420, 38),
            UIElementBox(2, "Link Wikipedia: Carboidratos", "link", 24, 128, 360, 44),
            UIElementBox(3, "Rolar Página", "button", 470, 64, 145, 38),
            UIElementBox(4, "Salvar Texto", "button", 470, 128, 145, 44),
            UIElementBox(5, "Nova Aba (+)", "tab", 24, 200, 160, 36),
        ]

        fills = {
            1: (30, 33, 43),
            2: (24, 42, 68),
            3: (42, 36, 62),
            4: (22, 56, 44),
            5: (48, 34, 30),
        }
        for el in elements:
            draw.rectangle([el.x, el.y, el.x + el.width, el.y + el.height], fill=fills[el.id], outline=(90, 96, 115), width=1)
            draw.text((el.x + 12, el.y + 12), el.label, fill=(236, 238, 244))

        draw.rectangle([24, 260, width - 24, height - 20], fill=(23, 25, 33), outline=(45, 49, 62), width=1)
        draw.text((38, 276), "Carboidratos (glicídios) — Wikipédia, a enciclopédia livre", fill=(160, 185, 220))
        draw.text((38, 302), "Principal fonte rápida de energia celular (glicose)...", fill=(175, 180, 195))
        return img, elements

    def capture(self, prefer_real: bool = False) -> VisionObservation:
        if prefer_real:
            real_img = self._try_real_capture()
            if real_img is not None:
                w, h = real_img.size
                elements = [
                    UIElementBox(1, "Topo Esquerdo", "region", 20, 20, max(60, w // 4), max(40, h // 6)),
                    UIElementBox(2, "Centro da Tela", "region", max(40, w // 3), max(40, h // 3), max(80, w // 3), max(60, h // 4)),
                ]
                png_bytes = SetOfMarkOverlay.annotate(real_img, elements)
                return VisionObservation("desktop_real", w, h, elements, base64.b64encode(png_bytes).decode("ascii"))

        sim_img, elements = self._render_simulated_scene()
        png_bytes = SetOfMarkOverlay.annotate(sim_img, elements)
        return VisionObservation(
            source="simulated_desktop",
            width=sim_img.width,
            height=sim_img.height,
            elements=elements,
            image_png_b64=base64.b64encode(png_bytes).decode("ascii"),
        )
