"""Identidad facial con OpenCV: detector YuNet + reconocedor SFace (OpenCV Zoo).

Por qué estos modelos (más detalle en la memoria):
- Las clases para usarlos (FaceDetectorYN y FaceRecognizerSF) vienen en
  opencv-contrib-python, que ya se usaba en la práctica 3: no hace falta dlib
  (que en Windows hay que compilar) ni insightface.
- Son pequeños (0,2 MB y 37 MB) y corren en CPU en unas decenas de milisegundos.
- SFace alinea la cara con los 5 puntos que da YuNet antes de sacar el
  embedding.
"""
import cv2
import numpy as np

from metrics import l2_normalize


class FaceIdentity:
    def __init__(self, yunet_file, sface_file, score_threshold=0.85):
        self._detector = cv2.FaceDetectorYN.create(str(yunet_file), "", (320, 320),
                                                   score_threshold, 0.3, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(sface_file), "")
        self._size = None

    def detect(self, frame):
        """Caras ordenadas de mayor a menor. Cada fila: x, y, w, h, 5 puntos
        (ojo dcho., ojo izdo., nariz, comisuras) y confianza."""
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self._detector.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._detector.detect(frame)
        if faces is None or len(faces) == 0:
            return np.zeros((0, 15), dtype=np.float32)
        return faces[np.argsort(-faces[:, 2] * faces[:, 3])]

    def embed(self, frame, face_row):
        aligned = self._recognizer.alignCrop(frame, face_row)
        feat = self._recognizer.feature(aligned)
        return l2_normalize(np.asarray(feat, dtype=np.float64).ravel()), aligned


def quality_issue(frame, face_row, aligned, cfg):
    """Devuelve "" si la muestra es buena o un consejo concreto si no.
    cfg: sección [cara]."""
    h, w = frame.shape[:2]
    x, y, fw, fh = (int(v) for v in face_row[:4])
    if fw < cfg.ancho_minimo * w:
        return "Acércate un poco a la cámara"
    if x < 0 or y < 0 or x + fw > w or y + fh > h:
        return "Centra la cara en la imagen"
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < cfg.brillo_minimo:
        return "Hay poca luz: ponte de cara a una ventana o una lámpara"
    if brightness > cfg.brillo_maximo:
        return "Hay demasiada luz directa en la cara"
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < cfg.nitidez_minima:
        return "La imagen sale borrosa: quédate quieto un momento"
    return ""
