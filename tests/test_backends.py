"""Envoltorios de los modelos con los modelos sustituidos por objetos falsos:
comprueban que se leen bien los resultados de MediaPipe y de OpenCV (índices,
nombres de blendshapes, escalado de coordenadas)."""
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import default_cfg
import face_analysis


def fake_landmarks(nose_dx=0.0, w=640, h=480):
    pts = [types.SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    pts[face_analysis.EYE_OUTER_R] = types.SimpleNamespace(x=0.40, y=0.40, z=0)
    pts[face_analysis.EYE_OUTER_L] = types.SimpleNamespace(x=0.60, y=0.40, z=0)
    pts[face_analysis.NOSE_TIP] = types.SimpleNamespace(x=0.50 + nose_dx, y=0.52, z=0)
    pts[0] = types.SimpleNamespace(x=0.30, y=0.20, z=0)    # para que la caja tenga tamaño
    pts[2] = types.SimpleNamespace(x=0.70, y=0.80, z=0)
    return pts


class TestHeadProxies(unittest.TestCase):
    def test_values(self):
        yaw, pitch, iod = face_analysis.head_proxies((110, 60), (50, 50), (150, 50))
        self.assertAlmostEqual(yaw, 0.1)
        self.assertAlmostEqual(pitch, 0.1)
        self.assertAlmostEqual(iod, 100)

    def test_scale_invariant(self):
        a = face_analysis.head_proxies((110, 60), (50, 50), (150, 50))[:2]
        b = face_analysis.head_proxies((220, 120), (100, 100), (300, 100))[:2]
        self.assertTrue(np.allclose(a, b))


class TestFaceAnalyzer(unittest.TestCase):
    def test_process_reads_mediapipe_result(self):
        try:
            from mediapipe.tasks.python import vision
        except ImportError:
            self.skipTest("mediapipe no instalado")
        shapes = [types.SimpleNamespace(category_name=n, score=s)
                  for n, s in (("jawOpen", 0.4), ("eyeBlinkLeft", 0.1), ("eyeBlinkRight", 0.7))]
        result = types.SimpleNamespace(face_landmarks=[fake_landmarks(0.02)], face_blendshapes=[shapes])
        fake = mock.Mock()
        fake.detect_for_video.return_value = result
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vision.FaceLandmarker, "create_from_options", return_value=fake):
            model = Path(tmp) / "m.task"
            model.write_bytes(b"x")
            fa = face_analysis.FaceAnalyzer(model)
            obs = fa.process(np.zeros((480, 640, 3), np.uint8), 1.0)
            obs2 = fa.process(np.zeros((480, 640, 3), np.uint8), 1.0)   # misma marca de tiempo
        self.assertEqual(obs.n_faces, 1)
        self.assertAlmostEqual(obs.yaw, 0.02 * 640 / (0.2 * 640))
        self.assertAlmostEqual(obs.jaw_open, 0.4)
        self.assertAlmostEqual(obs.blink, 0.7)
        stamps = [c.args[1] for c in fake.detect_for_video.call_args_list]
        self.assertLess(stamps[0], stamps[1])
        self.assertIsNotNone(obs2)

    def test_no_face(self):
        try:
            from mediapipe.tasks.python import vision
        except ImportError:
            self.skipTest("mediapipe no instalado")
        fake = mock.Mock()
        fake.detect_for_video.return_value = types.SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vision.FaceLandmarker, "create_from_options", return_value=fake):
            model = Path(tmp) / "m.task"
            model.write_bytes(b"x")
            self.assertIsNone(face_analysis.FaceAnalyzer(model).process(np.zeros((48, 64, 3), np.uint8), 0.0))


class TestIdentitySampler(unittest.TestCase):
    def test_detection_scaled_back(self):
        import pipeline
        face_id = mock.Mock()
        face_id.detect.return_value = np.array([[100, 50, 100, 120] + [110, 80] * 5 + [0.9]], np.float32)
        aligned = np.random.default_rng(0).integers(40, 220, (112, 112, 3), dtype=np.uint8)
        face_id.embed.return_value = (np.ones(128) / np.sqrt(128), aligned)
        s = pipeline.IdentitySampler(face_id, default_cfg().cara, model=np.ones(128))
        frame = np.zeros((720, 1280, 3), np.uint8)
        got = s.sample(frame, 0.0)
        self.assertIsNotNone(got)
        row = face_id.embed.call_args.args[1]
        self.assertAlmostEqual(row[0], 200)          # 1280/640 = 2
        self.assertAlmostEqual(row[14], 0.9, places=5)  # la confianza no se escala
        self.assertIsNone(s.sample(frame, 0.1))      # antes del intervalo
        med, low, n, issue = s.summary()
        self.assertEqual(n, 1)
        self.assertAlmostEqual(med, 1.0)


if __name__ == "__main__":
    unittest.main()
