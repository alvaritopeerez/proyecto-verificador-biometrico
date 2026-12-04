"""Rutas del proyecto y carga de config.toml.

Los valores por defecto están aquí; config.toml solo sobrescribe lo que
contenga. Así el programa arranca aunque falte alguna clave, y si se escribe
mal una sección o un nombre se avisa en vez de ignorarlo en silencio.
"""
import copy
import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

# En Windows, si la salida se redirige, la consola usa cp1252; así no falla con tildes
# (igual que en la práctica 5).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# MediaPipe escribe avisos internos (W0000 ..., INFO: Created TensorFlow Lite...) que no le
# dicen nada al usuario. Tiene que fijarse antes de importar mediapipe, y config se importa
# siempre primero.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "config.toml"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
USERS_DIR = DATA_DIR / "usuarios"
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "resultados"
MODELS_CACHE = Path.home() / ".cache"

YUNET_FILE = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_FILE = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
LANDMARKER_FILE = MODELS_DIR / "face_landmarker.task"
ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

DEFAULTS = {
    "general": {"idioma": "es", "dispositivo": "auto", "max_intentos": 3, "bloqueo_segundos": 60},
    "camara": {"indice": 0, "ancho": 1280, "alto": 720},
    "ventana": {"ancho": 1280, "alto": 720, "escala_texto": 1.0, "alto_contraste": False,
                "voz_instrucciones": False, "sonidos": True},
    "cara": {"umbral_identidad": 0.363, "muestras_registro": 5, "intervalo_muestra_s": 0.30,
             "ancho_minimo": 0.12, "brillo_minimo": 60, "brillo_maximo": 210,
             "nitidez_minima": 40.0, "caida_maxima": 0.10},
    "voz": {"umbral_identidad": 0.45, "frases_registro": 3, "whisper_modelo": "small", "whisper_beam": 1,
            "wer_maximo": 0.25, "wer_maximo_registro": 0.35, "snr_minima": 12.0,
            "voz_minima_s": 1.2, "grabacion_maxima_s": 8.0, "silencio_final_s": 1.2,
            "frecuencia": 16000},
    "vivacidad": {"puntos_trayectoria": 5, "duracion_segmento_s": 1.0, "espera_inicial_s": 1.0,
                  "correlacion_minima": 0.65, "correlacion_eje_minima": 0.50,
                  "segmentos_minimos": 0.8, "movimiento_minimo": 0.03,
                  "retardo_maximo_s": 0.6, "cobertura_minima": 0.7, "ganancia_x": 1.6,
                  "ganancia_y": 2.4, "parpadeo_ventana_s": 7.0, "parpadeo_cerrado": 0.5,
                  "parpadeo_abierto": 0.3, "sincronia_minima": 0.70, "sincronia_fallo": 0.35,
                  "sincronia_desfase_s": 0.05,
                  "sincronia_movimiento_minimo": 0.03},
    "fusion": {"peso_cara": 0.6, "peso_voz": 0.4, "snr_baja": 15.0, "margen_solo_cara": 0.10},
}


def _merge(base, extra, where=""):
    for key, value in extra.items():
        if key not in base:
            raise KeyError(f"config.toml: clave desconocida '{where}{key}'")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"config.toml: '{where}{key}' debería ser una sección")
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = type(base[key])(value) if isinstance(base[key], (int, float)) and not isinstance(base[key], bool) else value
    return base


def load(path=CONFIG_FILE, overrides=None):
    """Devuelve la configuración como objeto: cfg.voz.umbral_identidad, etc."""
    data = copy.deepcopy(DEFAULTS)
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            _merge(data, tomllib.load(f))
    if overrides:
        _merge(data, overrides)
    return SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in data.items()})
