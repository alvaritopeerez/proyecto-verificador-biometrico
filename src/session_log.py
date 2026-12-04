"""Registro de intentos de verificación (logs/intentos.csv).

Una fila por intento con las puntuaciones, la decisión y los tiempos. No se
guarda ninguna imagen ni audio. Lo lee src/evaluar.py. Para
medir cuántos ataques se cuelan se arranca la app con --etiqueta (genuino,
impostor, foto, video, audio_grabado, clon_voz...) y se hacen intentos reales.
"""
import csv
import time
from pathlib import Path

import config

FIELDS = [
    "fecha", "etiqueta", "usuario", "reto", "modo_voz", "decision", "motivo", "confianza",
    "cara_puntuacion", "cara_min", "cara_muestras", "cara_calidad",
    "mov_superado", "mov_correlacion", "mov_retardo_s", "mov_segmentos", "mov_cobertura", "mov_motivo",
    "voz_puntuacion", "wer", "snr_db", "voz_s", "transcripcion", "frase",
    "sincronia", "sincronia_estado", "fusion",
    "t_reto_s", "t_frase_s", "t_analisis_s", "fps_medio",
]


class AttemptLog:
    def __init__(self, path=None):
        self.path = Path(path or config.LOGS_DIR / "intentos.csv")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row):
        row = {k: row.get(k, "") for k in FIELDS}
        row["fecha"] = row["fecha"] or time.strftime("%Y-%m-%d %H:%M:%S")
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = "" if v != v else f"{v:.4f}"
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def read(path=None):
    path = Path(path or config.LOGS_DIR / "intentos.csv")
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
