"""Dibujado de la interfaz con OpenCV + Pillow.

Las formas se dibujan con OpenCV; el texto con Pillow, porque cv2.putText no
tiene tildes ni eñes (en la práctica 3 hubo que quitarlas). Para no convertir
la imagen a Pillow una vez por cada texto, los textos se acumulan durante el
frame y se pintan todos juntos al final con flush().
"""
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Theme:
    bg: tuple
    panel: tuple
    panel_alpha: float
    text: tuple
    muted: tuple
    accent: tuple
    ok: tuple
    bad: tuple
    warn: tuple
    target: tuple


# Colores en BGR. Contraste texto/panel >= 4,5:1 en los dos temas (WCAG AA), calculado en el
# peor caso: panel semitransparente sobre una imagen blanca.
NORMAL = Theme(bg=(30, 30, 30), panel=(32, 28, 24), panel_alpha=0.88, text=(245, 245, 245),
               muted=(190, 190, 190), accent=(255, 170, 60), ok=(90, 200, 90), bad=(120, 120, 255),
               warn=(40, 190, 250), target=(0, 215, 255))
HIGH_CONTRAST = Theme(bg=(0, 0, 0), panel=(0, 0, 0), panel_alpha=0.92, text=(255, 255, 255),
                      muted=(255, 255, 255), accent=(0, 255, 255), ok=(0, 255, 0), bad=(0, 0, 255),
                      warn=(0, 255, 255), target=(255, 255, 0))

FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
]
FONT_BOLD_CANDIDATES = [
    "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def _find_font(candidates):
    windir = os.environ.get("WINDIR")
    if windir:
        candidates = [c.replace("C:/Windows", windir.replace("\\", "/")) for c in candidates]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


class Painter:
    def __init__(self, scale=1.0, high_contrast=False):
        self.scale = scale
        self.theme = HIGH_CONTRAST if high_contrast else NORMAL
        self._regular = _find_font(FONT_CANDIDATES)
        self._bold = _find_font(FONT_BOLD_CANDIDATES) or self._regular
        self._cache = {}
        self._texts = []

    def set_contrast(self, high):
        self.theme = HIGH_CONTRAST if high else NORMAL

    def font(self, size, bold=False):
        size = max(8, int(round(size * self.scale)))
        key = (size, bold)
        if key not in self._cache:
            path = self._bold if bold else self._regular
            try:
                self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size)
            except (OSError, TypeError):
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]

    def text_size(self, text, size, bold=False):
        box = self.font(size, bold).getbbox(text)
        return box[2] - box[0], box[3] - box[1]

    # --- texto (diferido) ---------------------------------------------------------------
    def text(self, pos, text, size=26, color=None, bold=False, anchor="la"):
        """anchor de Pillow: 'la' arriba-izquierda, 'ma' arriba-centro, 'mm' centro..."""
        self._texts.append((pos, text, size, color or self.theme.text, bold, anchor))

    def wrap(self, text, size, max_width, bold=False):
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if self.text_size(trial, size, bold)[0] <= max_width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def paragraph(self, pos, text, size, max_width, color=None, bold=False, center=False, spacing=1.3):
        """Texto en varias líneas. Devuelve la y donde acaba."""
        x, y = pos
        line_h = int(size * self.scale * spacing)
        for line in self.wrap(text, size, max_width, bold):
            self.text((x, y), line, size, color, bold, "ma" if center else "la")
            y += line_h
        return y

    def flush(self, img):
        if not self._texts:
            return img
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for (x, y), text, size, color, bold, anchor in self._texts:
            rgb = (color[2], color[1], color[0])
            draw.text((int(x), int(y)), text, font=self.font(size, bold), fill=rgb, anchor=anchor)
        self._texts.clear()
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    # --- formas -----------------------------------------------------------------------------
    def panel(self, img, x, y, w, h, alpha=None, color=None):
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(img.shape[1], int(x + w)), min(img.shape[0], int(y + h))
        if x1 <= x0 or y1 <= y0:
            return
        a = self.theme.panel_alpha if alpha is None else alpha
        roi = img[y0:y1, x0:x1]
        overlay = np.empty_like(roi)
        overlay[:] = color or self.theme.panel
        cv2.addWeighted(overlay, a, roi, 1 - a, 0, dst=roi)

    def bar(self, img, x, y, w, h, frac, color=None):
        frac = float(np.clip(frac, 0, 1))
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), self.theme.muted, 2)
        if frac > 0:
            cv2.rectangle(img, (int(x + 3), int(y + 3)), (int(x + 3 + (w - 6) * frac), int(y + h - 3)),
                          color or self.theme.accent, -1)

    def level_meter(self, img, x, y, w, h, db, floor=-60.0):
        frac = (db - floor) / -floor
        color = self.theme.ok if db > -35 else (self.theme.warn if db > -50 else self.theme.muted)
        self.bar(img, x, y, w, h, frac, color)

    def target(self, img, center, radius=22, progress=None):
        c = (int(center[0]), int(center[1]))
        cv2.circle(img, c, radius + 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, c, radius, self.theme.target, -1, cv2.LINE_AA)
        cv2.circle(img, c, 5, (0, 0, 0), -1, cv2.LINE_AA)
        if progress is not None:
            cv2.ellipse(img, c, (radius + 14, radius + 14), -90, 0, 360 * progress, self.theme.accent, 4, cv2.LINE_AA)

    def pointer(self, img, center, radius=12):
        c = (int(center[0]), int(center[1]))
        cv2.circle(img, c, radius, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(img, c, radius - 5, self.theme.accent, -1, cv2.LINE_AA)

    def face_guide(self, img, ok):
        h, w = img.shape[:2]
        color = self.theme.ok if ok else self.theme.muted
        cv2.ellipse(img, (w // 2, int(h * 0.45)), (int(h * 0.20), int(h * 0.28)), 0, 0, 360, color, 3, cv2.LINE_AA)

    def spinner(self, img, center, t, radius=26):
        start = int((t * 360) % 360)
        cv2.ellipse(img, (int(center[0]), int(center[1])), (radius, radius), 0, start, start + 270,
                    self.theme.accent, 5, cv2.LINE_AA)

    def icon(self, img, center, state, size=14):
        """Marca que no depende solo del color: ✓ (ok), ✗ (fallo), ? (duda), – (no aplica)."""
        x, y = int(center[0]), int(center[1])
        t = self.theme
        if state == "ok":
            cv2.circle(img, (x, y), size, t.ok, -1, cv2.LINE_AA)
            cv2.polylines(img, [np.array([[x - 7, y], [x - 2, y + 6], [x + 8, y - 6]])], False, (0, 0, 0), 3, cv2.LINE_AA)
        elif state == "fallo":
            cv2.circle(img, (x, y), size, t.bad, -1, cv2.LINE_AA)
            cv2.line(img, (x - 6, y - 6), (x + 6, y + 6), (255, 255, 255), 3, cv2.LINE_AA)
            cv2.line(img, (x - 6, y + 6), (x + 6, y - 6), (255, 255, 255), 3, cv2.LINE_AA)
        elif state == "duda":
            cv2.circle(img, (x, y), size, t.warn, -1, cv2.LINE_AA)
            self.text((x, y), "?", 20, (0, 0, 0), True, "mm")
        else:
            cv2.circle(img, (x, y), size, t.muted, 2, cv2.LINE_AA)
            cv2.line(img, (x - 6, y), (x + 6, y), t.muted, 2, cv2.LINE_AA)


def fit_frame(frame, width, height):
    """Recorta al centro para la proporción de la ventana y redimensiona."""
    h, w = frame.shape[:2]
    target = width / height
    if w / h > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        frame = frame[:, x0:x0 + nw]
    elif w / h < target:
        nh = int(w / target)
        y0 = (h - nh) // 2
        frame = frame[y0:y0 + nh]
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def blank(width, height, theme):
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = theme.bg
    return img


def pulse(t, period=1.2):
    return 0.5 + 0.5 * math.sin(2 * math.pi * t / period)
