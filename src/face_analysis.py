"""Análisis de la cara frame a frame con MediaPipe Face Landmarker.

De los 478 puntos de la malla y de los blendshapes se sacan solo las señales
que usa la prueba de vida:

- giro horizontal y vertical de la cabeza (para seguir el punto),
- apertura de la mandíbula (para la sincronía con la voz),
- cierre de los ojos (para el reto de parpadeos),
- caja de la cara y número de caras.

Se usa la API de Tasks (y no mp.solutions, como en la práctica 3) porque es la
que da los blendshapes ("jawOpen", "eyeBlinkLeft"...), que son más estables que
medir distancias entre puntos de los labios.
"""
import os
from dataclasses import dataclass

import numpy as np

# MediaPipe escribe avisos internos (W0000 ..., INFO: Created TensorFlow Lite...) que no
# dicen nada útil al usuario. Tiene que estar antes de importar mediapipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Índices de la malla de MediaPipe
NOSE_TIP = 1
EYE_OUTER_R = 33       # ojo derecho de la persona (izquierda de la imagen sin espejo)
EYE_OUTER_L = 263
LIP_UPPER = 13
LIP_LOWER = 14


@dataclass
class FaceObs:
    n_faces: int
    yaw: float            # >0: la nariz se desplaza hacia la derecha de la imagen (en espejo)
    pitch: float          # >0: la nariz baja respecto a los ojos
    jaw_open: float
    blink: float
    mouth_ratio: float    # apertura de labios / distancia entre ojos (respaldo de jaw_open)
    bbox: tuple           # x, y, w, h en píxeles
    iod: float            # distancia entre ojos en píxeles


def head_proxies(nose, eye_r, eye_l):
    """Giro de la cabeza a partir de tres puntos en píxeles.

    Al girar la cabeza la nariz, que sobresale, se desplaza respecto a la línea
    de los ojos bastante más que los ojos. Dividir por la distancia entre ojos
    hace que no importe lo cerca que esté la persona, y restar el punto medio de
    los ojos quita el desplazamiento de toda la cabeza (moverse de lado sin
    girar apenas cambia el valor). No es un ángulo, pero no hace falta: el reto
    se puntúa con correlaciones, que no dependen de la escala."""
    nose, eye_r, eye_l = (np.asarray(p, dtype=np.float64) for p in (nose, eye_r, eye_l))
    mid = (eye_r + eye_l) / 2
    iod = float(np.linalg.norm(eye_l - eye_r))
    if iod < 1e-6:
        return float("nan"), float("nan"), 0.0
    return float((nose[0] - mid[0]) / iod), float((nose[1] - mid[1]) / iod), iod


class FaceAnalyzer:
    def __init__(self, model_file, max_faces=2):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        # Se pasa el modelo en memoria y no la ruta: en Windows MediaPipe falla con rutas
        # que tienen caracteres no ASCII (problema encontrado en la práctica 3).
        with open(model_file, "rb") as f:
            base = mp_python.BaseOptions(model_asset_buffer=f.read())
        options = vision.FaceLandmarkerOptions(
            base_options=base, running_mode=vision.RunningMode.VIDEO, num_faces=max_faces,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5, output_face_blendshapes=True)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr, stamp_s):
        """frame_bgr: imagen ya en espejo. stamp_s: instante de captura (s)."""
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = int(stamp_s * 1000)
        if ts <= self._last_ts:     # el modo VIDEO exige marcas de tiempo crecientes
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not result.face_landmarks:
            return None

        # Si hay varias caras se analiza la más grande (la más cercana)
        boxes = []
        for lms in result.face_landmarks:
            xs = np.array([p.x for p in lms]) * w
            ys = np.array([p.y for p in lms]) * h
            boxes.append((xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()))
        i = int(np.argmax([b[2] * b[3] for b in boxes]))
        lms = result.face_landmarks[i]

        def px(k):
            return lms[k].x * w, lms[k].y * h

        yaw, pitch, iod = head_proxies(px(NOSE_TIP), px(EYE_OUTER_R), px(EYE_OUTER_L))
        mouth = float(np.hypot(*(np.subtract(px(LIP_LOWER), px(LIP_UPPER))))) / iod if iod else float("nan")
        jaw, blink = float("nan"), float("nan")
        if result.face_blendshapes and len(result.face_blendshapes) > i:
            shapes = {c.category_name: c.score for c in result.face_blendshapes[i]}
            jaw = float(shapes.get("jawOpen", float("nan")))
            blink = float(max(shapes.get("eyeBlinkLeft", 0.0), shapes.get("eyeBlinkRight", 0.0)))
        x, y, bw, bh = boxes[i]
        return FaceObs(len(result.face_landmarks), yaw, pitch, jaw, blink, mouth,
                       (int(x), int(y), int(bw), int(bh)), iod)

    def close(self):
        self._landmarker.close()
