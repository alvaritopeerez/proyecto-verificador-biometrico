"""Métricas, frases, perfiles en disco, configuración y registro de intentos."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import default_cfg
import config
import metrics
import phrases
import session_log
import storage


class TestMetrics(unittest.TestCase):
    def test_wer(self):
        self.assertEqual(metrics.wer("El gato come.", "el gato come"), 0.0)
        self.assertAlmostEqual(metrics.wer("uno dos tres cuatro", "uno tres cuatro"), 0.25)
        self.assertEqual(metrics.wer("está", "esta"), 0.0)

    def test_cosine_and_centroid(self):
        a = np.array([1.0, 0.0])
        self.assertAlmostEqual(metrics.cosine(a, a * 5), 1.0)
        c = metrics.centroid([[2.0, 0.0], [0.0, 3.0]])
        self.assertTrue(np.allclose(c, [0.5, 0.5]))

    def test_pairwise_min(self):
        self.assertAlmostEqual(metrics.pairwise_min_cosine([[1, 0], [1, 0.01], [0, 1]]), 0.0, places=2)

    def test_error_rates_and_eer(self):
        g, i = [0.8, 0.9, 0.7], [0.1, 0.2, 0.75]
        self.assertEqual(metrics.error_rates(g, i, 0.5), (0.0, 1 / 3))
        e, t = metrics.eer(g, i)
        self.assertLessEqual(e, 1 / 3)

    def test_pearson_constant(self):
        self.assertEqual(metrics.pearson([1, 1, 1, 1], [1, 2, 3, 4]), 0.0)


class TestPhrases(unittest.TestCase):
    def test_random_phrase(self):
        rng = random.Random(1)
        ps = {phrases.random_phrase(rng) for _ in range(200)}
        self.assertGreater(len(ps), 190)
        for p in ps:
            self.assertTrue(p[0].isupper() and p.endswith("."))
            self.assertFalse(any(ch.isdigit() for ch in p))

    def test_distinct_phrases(self):
        ps = phrases.distinct_phrases(3, random.Random(2))
        self.assertEqual(len(set(ps)), 3)

    def test_lists_have_no_duplicates(self):
        for lst in (phrases.SUJETOS, phrases.VERBOS, phrases.OBJETOS, phrases.LUGARES):
            self.assertEqual(len(lst), len(set(lst)))


class TestStorage(unittest.TestCase):
    def test_roundtrip_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            face = np.random.default_rng(0).normal(size=(5, 128))
            voice = np.random.default_rng(1).normal(size=(3, 192))
            slug = storage.save_profile("Álvaro Pérez", face, voice, {"x": 1}, base=tmp)
            self.assertEqual(slug, "alvaro_perez")
            self.assertTrue(storage.exists("alvaro perez", base=tmp))
            self.assertEqual(storage.list_profiles(base=tmp), [("alvaro_perez", "Álvaro Pérez")])
            p = storage.load_profile(slug, base=tmp)
            self.assertEqual(p.face_embeddings.shape, (5, 128))
            self.assertTrue(p.has_voice)
            self.assertEqual(p.meta["x"], 1)
            self.assertTrue(storage.delete_profile(slug, base=tmp))
            self.assertEqual(storage.list_profiles(base=tmp), [])

    def test_profile_without_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            slug = storage.save_profile("Ana", np.ones((3, 128)), [], base=tmp)
            p = storage.load_profile(slug, base=tmp)
            self.assertFalse(p.has_voice)
            self.assertIsNone(p.voice_model)

    def test_delete_when_folder_is_locked(self):
        """OneDrive en Windows a veces no deja quitar la carpeta vacía (WinError 5).
        Los archivos sí se borran y el usuario deja de existir."""
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            slug = storage.save_profile("Daniel", np.ones((3, 128)), [], base=tmp)
            with mock.patch.object(Path, "rmdir", side_effect=PermissionError("WinError 5")):
                self.assertTrue(storage.delete_profile(slug, base=tmp))
            self.assertEqual(storage.list_profiles(base=tmp), [])
            self.assertFalse(storage.exists("Daniel", base=tmp))

    def test_empty_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                storage.save_profile("¿?", np.ones((3, 128)), [], base=tmp)


class TestConfig(unittest.TestCase):
    def test_project_config_loads(self):
        cfg = config.load()
        self.assertGreater(cfg.cara.umbral_identidad, 0)
        self.assertEqual(cfg.voz.frecuencia, 16000)

    def test_unknown_key_is_reported(self):
        with self.assertRaises(KeyError):
            config.load(overrides={"voz": {"umbral_identida": 0.3}})

    def test_override(self):
        self.assertEqual(default_cfg(voz={"umbral_identidad": 0.5}).voz.umbral_identidad, 0.5)


class TestAttemptLog(unittest.TestCase):
    def test_write_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            log = session_log.AttemptLog(path)
            log.write({"usuario": "ana", "cara_puntuacion": 0.5, "wer": float("nan")})
            log.write({"usuario": "ana", "decision": "concedido"})
            rows = session_log.read(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["cara_puntuacion"], "0.5000")
            self.assertEqual(rows[0]["wer"], "")


if __name__ == "__main__":
    unittest.main()
