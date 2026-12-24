"""Matrices del test. Las filas son clases reales y las columnas predichas."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(None)
def _font(size, bold=False):
    names = (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf",
              "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf")
             if bold else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf",
                           "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"))
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _numero(n):
    return f"{int(n):,}".replace(",", " ")


def guarda(folder, cms, subtitulo="PRUEBA TEMPORAL"):
    """Guarda las dos clasificaciones de cada horizonte en una misma lámina."""
    folder = Path(folder)
    ink, muted = "#15344E", "#405E73"
    for h in (10, 15, 30):
        image = Image.new("RGB", (1120, 548), "#F0F5F8")
        g = ImageDraw.Draw(image)

        def text(x, y, s, size, color=ink, bold=False, anchor="lm"):
            g.text((x, y), s, font=_font(size, bold), fill=color, anchor=anchor)

        text(28, 37, f"Dirección de BTC a {h} minutos", 32, bold=True)
        text(1092, 38, subtitulo, 17, muted, True, "rm")
        text(28, 80, "Las filas muestran la dirección observada y las columnas la predicción.", 20, muted)
        for nc, start, end in [(2, 28, 486), (3, 506, 1092)]:
            m = np.asarray(cms[f"{h}_{nc}"])
            assert m.shape == (nc, nc) and np.all(m >= 0)
            names = ["Baja", "Sube"] if nc == 2 else ["Baja", "Neutral", "Sube"]
            g.rounded_rectangle((start, 111, end, 486), 16, fill="white")
            title = "Dos clases" if nc == 2 else "Tres clases"
            text(start+20, 141, title, 23, bold=True)
            text(end-20, 141, f"n = {_numero(m.sum())}", 18, muted, anchor="rm")
            left = start+105
            width = (end-20-left) // nc
            height = 252 // nc
            for i, label in enumerate(names):
                text(left+(i+.5)*width, 190, label, 17, muted, True, "mm")
                text(left-13, 211+(i+.5)*height, label, 17, muted, True, "rm")
            for row in range(nc):
                total = m[row].sum()
                for col in range(nc):
                    n = m[row, col]
                    frac = float(n / total) if total else 0
                    # Las celdas oscuras tienen más masa dentro de su fila.
                    bg = tuple(round(a+(b-a)*frac) for a, b in
                               ((231, 20), (241, 64), (247, 94)))
                    fg = "white" if frac > 0.64 else "#0B2337"
                    x, y = left+width*col, 211+height*row
                    g.rounded_rectangle((x+2, y+2, x+width-2, y+height-2), 6, fill=bg)
                    cx, cy = x+width/2, y+height/2
                    text(cx, cy-12, _numero(n), 25, fg, True, "mm")
                    pct = f"{100*frac:.1f} %".replace(".", ",") if total else "Sin casos"
                    text(cx, cy+16, pct, 17, fg, anchor="mm")
        text(28, 516, "Cada celda indica el conteo y el porcentaje de su fila. El tono más oscuro indica mayor proporción.", 17, muted)
        image.save(folder / f"matriz_confusion_h{h}.png", compress_level=2)
