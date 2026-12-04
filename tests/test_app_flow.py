"""Recorrido completo de la aplicación sin cámara, sin micrófono y sin modelos.

Se sustituyen los componentes de hardware y los modelos por versiones falsas
que simulan a una persona (que sigue el punto, lee la frase y mueve la boca al
hablar) o a un ataque (una foto, otra persona, un audio que no dice la frase).
Lo que se prueba es la máquina de estados, el reparto entre hilos y la
decisión final: que el escenario de demostración llega de principio a fin.
"""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import default_cfg
import app as app_mod
import config
import fusion
from face_analysis import FaceObs
from test_liveness import speech_like

FPS = 25.0
ENTER, SPACE = 13, 32


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeCamera:
    error = ""

    def __init__(self, clock):
        self.clock, self.seq = clock, 0
        rng = np.random.default_rng(0)
        self.frame = rng.integers(60, 200, (360, 640, 3), dtype=np.uint8)

    def read(self):
        self.seq += 1
        return self.frame, self.clock(), self.seq


class Person:
    """Lo que 'hace' la persona simulada según la pantalla en la que está la app."""

    def __init__(self, follows=True, identity=0, speaks_phrase=True, mouth_moves=True):
        self.follows, self.identity = follows, identity
        self.speaks_phrase, self.mouth_moves = speaks_phrase, mouth_moves
        self.app = None
        self.rng = np.random.default_rng(1)

    def observe(self, stamp):
        a, st = self.app, self.app.state
        yaw, pitch, jaw = 0.0, 0.55, 0.05
        if st == app_mod.ENR_FACE:
            pose = a.d["poses"][min(a.d["i"], len(a.d["poses"]) - 1)][0]
            yaw = {"centro": 0.0, "izquierda": -0.2, "derecha": 0.2, "arriba": 0.0}[pose]
            pitch = 0.45 if pose == "arriba" else 0.55
        elif st == app_mod.V_MOTION and "traj" in a.d and self.follows:
            p = a.d["traj"].position(stamp - a.d["t_start"] - 0.3)[0]
            yaw, pitch = 0.4 * (p[0] - 0.5), 0.55 + 0.2 * (p[1] - 0.5)
        elif st == app_mod.V_PHRASE and a.d.get("rec") is not None and self.mouth_moves:
            rec = a.d["rec"]
            jaw = 0.05 + 0.6 * float(np.interp(stamp - rec.t0, rec.env_t, rec.env))
        noise = self.rng.normal(0, 0.003, 3)
        return FaceObs(1, yaw + noise[0], pitch + noise[1], jaw + abs(noise[2]), 0.0, jaw,
                       (200, 100, 240, 300), 120.0)


class FakeAnalyzer:
    def __init__(self, person):
        self.person = person

    def process(self, frame, stamp):
        return self.person.observe(stamp)


class FakeFaceId:
    def __init__(self, person):
        self.person = person
        base = np.random.default_rng(10).normal(size=128)
        other = np.random.default_rng(11).normal(size=128)
        self.vectors = [base / np.linalg.norm(base), other / np.linalg.norm(other)]
        self.rng = np.random.default_rng(2)
        self.aligned = np.random.default_rng(3).integers(40, 220, (112, 112, 3), dtype=np.uint8)

    def detect(self, frame):
        return np.array([[200, 30, 240, 300] + [0] * 10 + [0.99]], dtype=np.float32)

    def embed(self, frame, row):
        v = self.vectors[self.person.identity] + self.rng.normal(0, 0.02, 128)
        return v / np.linalg.norm(v), self.aligned


class FakeRecorder:
    """Simula 0,6 s de silencio, la frase y 1,2 s de silencio final."""

    def __init__(self, clock, sr, seed):
        self.clock, self.sr = clock, sr
        audio, self.env_t, env = speech_like(np.random.default_rng(seed), seconds=3.6)
        self._audio, self.env = audio, env / env.max()
        self.t0, self.done, self.level_db, self.error = None, False, -60.0, ""

    def start(self):
        self.t0 = self.clock()
        return True

    def stop(self, reason=""):
        self.done = True

    @property
    def elapsed(self):
        return self.clock() - self.t0

    def poll(self):
        if self.t0 is not None and self.clock() - self.t0 >= len(self._audio) / self.sr:
            self.done = True

    def audio(self):
        return self._audio


class FakeVoice:
    status, error = "listo", ""
    ready = True

    def __init__(self, person):
        self.person, self.app = person, None
        v = np.random.default_rng(20).normal(size=192)
        o = np.random.default_rng(21).normal(size=192)
        self.vectors = [v, o]
        self.speaker = self
        self.transcriber = self

    def embed(self, audio):
        return self.vectors[self.person.identity] + np.random.default_rng().normal(0, 0.05, 192)

    def transcribe(self, audio):
        d = self.app.d
        phrase = d["phrases"][d["i"]] if "phrases" in d else d.get("phrase", "")
        return phrase if self.person.speaks_phrase else "hola buenos días esto es una grabación"


def build(person, tmp):
    clock = Clock()
    cfg = default_cfg(ventana={"ancho": 640, "alto": 360, "sonidos": False})
    voice = FakeVoice(person)
    recorders = []

    def make_recorder(sr, max_s, end_s):
        r = FakeRecorder(clock, sr, seed=len(recorders))
        recorders.append(r)
        return r

    a = app_mod.App(cfg, FakeCamera(clock), FakeAnalyzer(person), FakeFaceId(person), voice, make_recorder,
                    mic_ok=True, clock=clock)
    person.app = voice.app = a
    return a, clock, recorders


def run_until(a, clock, recorders, state_pred, max_steps=3000, key=-1):
    for i in range(max_steps):
        a.step(key if i == 0 else -1)
        for r in recorders:
            r.poll()
        clock.t += 1.0 / FPS
        if state_pred(a.state):
            return True
        if a.state in (app_mod.V_ANALYZE,) or (a.state == app_mod.ENR_VOICE and a.d.get("phase") == "analizando"):
            time.sleep(0.002)        # deja trabajar al hilo de análisis
    return False


class TestAppFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(config, "USERS_DIR", Path(self.tmp.name) / "usuarios")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def enroll(self, a, clock, recs, name="Ana"):
        a.step(ord("1"))
        self.assertEqual(a.state, app_mod.NAME)
        for ch in name:
            a.step(ord(ch))
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.CONSENT)
        a.step(ord("s"))
        self.assertEqual(a.state, app_mod.ENR_FACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.ENR_VOICE))
        for _ in range(3):
            self.assertTrue(run_until(a, clock, recs, lambda s: a.d.get("phase") == "grabando", key=SPACE))
            run_until(a, clock, recs, lambda s: a.d.get("phase") == "listo" or s == app_mod.ENR_DONE)
        self.assertEqual(a.state, app_mod.ENR_DONE)
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.MENU)

    def verify(self, a, clock, recs):
        a.step(ord("2"))
        self.assertEqual(a.state, app_mod.SELECT)
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.V_PREP)
        a.step(SPACE)
        self.assertEqual(a.state, app_mod.V_COUNT)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.V_RESULT))
        return a.d["decision"]

    def test_enroll_then_verify_genuine(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        dec = self.verify(a, clock, recs)
        self.assertEqual(dec.outcome, fusion.CONCEDIDO, [(c.name, c.state, c.detail) for c in dec.checks])
        a.close()

    def test_photo_attack(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.follows = False          # una foto: la cabeza no sigue el punto
        dec = self.verify(a, clock, recs)
        self.assertEqual(dec.outcome, fusion.DENEGADO)
        self.assertIn("vida", dec.reason)
        a.close()

    def test_other_person(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.identity = 1             # otra persona, viva y que hace bien el reto
        dec = self.verify(a, clock, recs)
        self.assertEqual(dec.outcome, fusion.DENEGADO)
        a.close()

    def test_replayed_audio(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.speaks_phrase = False    # el audio no dice la frase pedida
        dec = self.verify(a, clock, recs)
        self.assertEqual(dec.outcome, fusion.DENEGADO)
        a.close()

    def test_voice_from_speaker_with_still_mouth(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.mouth_moves = False      # la persona está, pero la voz sale de un altavoz
        dec = self.verify(a, clock, recs)
        self.assertEqual(dec.outcome, fusion.DENEGADO)
        a.close()

    def test_lockout_after_three_failures(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.follows = False
        for _ in range(3):
            self.verify(a, clock, recs)
            a.step(ENTER)
        a.step(ord("2"))
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.LOCKED)
        a.close()

    def test_accessibility_keys_and_delete(self):
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        scale = a.painter.scale
        a.step(ord("+"))
        self.assertGreater(a.painter.scale, scale)
        a.step(ord("c"))
        self.assertTrue(a.cfg.ventana.alto_contraste)
        # Borrar exige verificarse antes como ese usuario
        a.step(ord("3"))
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.V_PREP)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.DEL_CONFIRM))
        a.step(ord("s"))
        self.assertEqual(a.state, app_mod.MENU)
        import storage
        self.assertEqual(storage.list_profiles(), [])
        a.close()

    def test_delete_needs_voice_if_registered_with_voice(self):
        import storage
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        a.step(ord("3"))
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.V_PREP)
        a.step(ord("x"))                    # intenta borrar solo con la cara
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s in (app_mod.V_RESULT, app_mod.DEL_CONFIRM)))
        self.assertEqual(a.state, app_mod.V_RESULT)
        self.assertEqual(a.d["decision"].outcome, fusion.CONCEDIDO_LIMITADO)
        self.assertIn("voz", a.d["decision"].advice)
        self.assertEqual(len(storage.list_profiles()), 1)
        a.step(SPACE)                       # lo repite con la voz
        self.assertEqual(a.state, app_mod.V_PREP)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.DEL_CONFIRM))
        a.step(ord("s"))
        self.assertEqual(storage.list_profiles(), [])
        a.close()

    def test_delete_with_face_only_if_registered_without_voice(self):
        import storage
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        a.step(ord("1"))
        for ch in "Ana":
            a.step(ord(ch))
        a.step(ENTER)
        a.step(ord("x"))                    # registro sin voz
        a.step(ord("s"))
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.ENR_DONE))
        a.step(ENTER)
        a.step(ord("3"))
        a.step(ENTER)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.DEL_CONFIRM))
        a.step(ord("s"))
        self.assertEqual(storage.list_profiles(), [])
        a.close()

    def test_other_person_cannot_delete(self):
        import storage
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs)
        person.identity = 1
        a.step(ord("3"))
        a.step(ENTER)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.V_RESULT))
        self.assertEqual(a.d["decision"].outcome, fusion.DENEGADO)
        self.assertEqual(len(storage.list_profiles()), 1)
        a.close()

    def test_same_face_cannot_register_twice(self):
        import storage
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs, name="Ana")
        a.step(ord("1"))
        for ch in "Otra":
            a.step(ord(ch))
        a.step(ENTER)
        a.step(ord("s"))
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.MENU))
        self.assertIn("ya está registrada", a.message)
        self.assertEqual(len(storage.list_profiles()), 1)
        person.identity = 1                 # otra persona sí puede registrarse
        self.enroll(a, clock, recs, name="Bea")
        self.assertEqual(len(storage.list_profiles()), 2)
        a.close()

    def test_replacing_a_user_needs_verification(self):
        import storage
        person = Person()
        a, clock, recs = build(person, self.tmp.name)
        self.enroll(a, clock, recs, name="Ana")
        person.identity = 1                 # otra persona intenta quedarse con «Ana»
        a.step(ord("1"))
        for ch in "Ana":
            a.step(ord(ch))
        a.step(ENTER)
        a.step(ENTER)
        self.assertEqual(a.state, app_mod.V_PREP)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.V_RESULT))
        self.assertEqual(a.d["decision"].outcome, fusion.DENEGADO)
        a.step(ENTER)
        person.identity = 0                 # la dueña sí puede volver a registrarse
        a.step(ord("1"))
        for ch in "Ana":
            a.step(ord(ch))
        a.step(ENTER)
        a.step(ENTER)
        a.step(SPACE)
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.CONSENT))
        a.step(ord("s"))
        self.assertTrue(run_until(a, clock, recs, lambda s: s == app_mod.ENR_VOICE))
        self.assertEqual(len(storage.list_profiles()), 1)
        a.close()


if __name__ == "__main__":
    unittest.main()
