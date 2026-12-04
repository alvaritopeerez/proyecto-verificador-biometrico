"""Piezas de análisis que usa la aplicación, separadas de la interfaz.

- VoiceEngine: carga Whisper y ECAPA en segundo plano al arrancar (tardan
  varios segundos y la primera vez se descargan), para que la ventana se abra
  enseguida.
- IdentitySampler: saca embeddings de cara cada cierto tiempo durante el reto.
- analyze_enroll_audio / analyze_verify_audio: lo que se ejecuta en el hilo de
  análisis después de grabar.
"""
import threading
import time
from collections import Counter

import cv2
import numpy as np

import liveness
from audio_utils import snr_estimate, trim_silence, voiced_seconds
from face_identity import quality_issue
from metrics import cosine, wer


class VoiceEngine:
    def __init__(self, cfg, loader=None):
        self.cfg = cfg
        self.status = "cargando"
        self.error = ""
        self.speaker = None
        self.transcriber = None
        self.device = "cpu"
        self.load_s = float("nan")
        self._loader = loader or self._load_models

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def ready(self):
        return self.status == "listo"

    def _run(self):
        t0 = time.perf_counter()
        try:
            self._loader()
            self.status = "listo"
        except Exception as exc:          # sin internet la primera vez, falta torch...
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
        self.load_s = time.perf_counter() - t0

    def _load_models(self):
        from voice import SpeakerVerifier, Transcriber, pick_device
        self.device = pick_device(self.cfg.general.dispositivo)
        self.speaker = SpeakerVerifier(self.device)
        self.transcriber = Transcriber(self.cfg.voz.whisper_modelo, self.device, self.cfg.general.idioma,
                                       self.cfg.voz.whisper_beam)


class IdentitySampler:
    """Embeddings de cara durante un reto, como mucho uno cada `interval` s.
    YuNet se ejecuta sobre una copia reducida (640 px de ancho) y los puntos se
    reescalan a la imagen original para que SFace recorte con toda la resolución."""

    def __init__(self, face_id, cfg_face, model=None, detect_width=640):
        self.face_id, self.cfg = face_id, cfg_face
        self.model = model
        self.detect_width = detect_width
        self.interval = cfg_face.intervalo_muestra_s
        self.reset()

    def reset(self):
        self.embeddings, self.scores, self.issues = [], [], []
        self._last = -1e9

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = w / self.detect_width if w > self.detect_width else 1.0
        small = cv2.resize(frame, (int(w / scale), int(h / scale))) if scale != 1.0 else frame
        faces = self.face_id.detect(small)
        if len(faces) and scale != 1.0:
            faces = faces.copy()
            faces[:, :14] *= scale
        return faces

    def sample(self, frame, now, force=False):
        """Devuelve (embedding, problema de calidad) o None si no toca o no hay cara."""
        if not force and now - self._last < self.interval:
            return None
        self._last = now
        faces = self.detect(frame)
        if len(faces) == 0:
            self.issues.append("No se ve ninguna cara")
            return None
        emb, aligned = self.face_id.embed(frame, faces[0])
        issue = quality_issue(frame, faces[0], aligned, self.cfg)
        self.embeddings.append(emb)
        self.issues.append(issue)
        if self.model is not None:
            self.scores.append(cosine(emb, self.model))
        return emb, issue

    def summary(self):
        """(mediana, mínimo, nº de muestras, problema de calidad dominante)."""
        scores = np.asarray(self.scores, dtype=float)
        issues = [i for i in self.issues if i]
        dominant = ""
        if issues and len(issues) >= 0.5 * max(1, len(self.issues)):
            dominant = Counter(issues).most_common(1)[0][0]
        if not len(scores):
            return float("nan"), float("nan"), 0, dominant
        # El mínimo se toma sin el peor 10 %: una muestra movida no es un cambio de cara.
        low = float(np.percentile(scores, 10)) if len(scores) >= 5 else float(scores.min())
        return float(np.median(scores)), low, int(len(scores)), dominant


def analyze_enroll_audio(audio, sr, phrase, engine, cfg):
    """Comprueba que la muestra de registro es buena y saca su embedding."""
    out = {"ok": False, "reason": "", "embedding": None, "wer": float("nan"),
           "snr": float("nan"), "voiced_s": 0.0, "transcript": ""}
    if len(audio) < sr * 0.5:
        out["reason"] = "No se ha grabado nada"
        return out
    out["voiced_s"] = voiced_seconds(audio, sr)
    out["snr"] = snr_estimate(audio, sr)
    if out["voiced_s"] < cfg.voz.voz_minima_s:
        out["reason"] = "Casi no se ha oído voz: habla un poco más alto"
        return out
    if out["snr"] < cfg.voz.snr_minima:
        out["reason"] = "Hay mucho ruido de fondo: busca un sitio más tranquilo"
        return out
    speech, _ = trim_silence(audio, sr)
    out["transcript"] = engine.transcriber.transcribe(speech)
    out["wer"] = wer(phrase, out["transcript"])
    if out["wer"] > cfg.voz.wer_maximo_registro:
        out["reason"] = f"Se ha entendido otra cosa: «{out['transcript']}»"
        return out
    out["embedding"] = engine.speaker.embed(speech)
    out["ok"] = True
    return out


def analyze_verify_audio(audio, sr, audio_t0, phrase, mouth_series, engine, voice_model, cfg):
    """mouth_series: lista de (instante, apertura). Devuelve un dict con todo lo
    que necesita la fusión."""
    t0 = time.perf_counter()
    out = {"voice_score": float("nan"), "wer": float("nan"), "snr": float("nan"),
           "voiced_s": 0.0, "transcript": "", "lipsync": None}
    if len(audio) >= sr * 0.5:
        out["voiced_s"] = voiced_seconds(audio, sr)
        out["snr"] = snr_estimate(audio, sr)
    if out["voiced_s"] >= cfg.voz.voz_minima_s:
        speech, _ = trim_silence(audio, sr)
        out["transcript"] = engine.transcriber.transcribe(speech)
        out["wer"] = wer(phrase, out["transcript"])
        out["voice_score"] = cosine(engine.speaker.embed(speech), voice_model)
    if mouth_series:
        times, mouth = zip(*mouth_series)
        out["lipsync"] = liveness.lip_sync_score(np.array(times), np.array(mouth), audio, sr, audio_t0,
                                                 cfg.vivacidad)
    out["t_analysis"] = time.perf_counter() - t0
    return out
