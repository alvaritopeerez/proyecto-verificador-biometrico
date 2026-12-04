"""Pruebas de vida con señales sintéticas: un usuario que sigue el punto, una
foto, un vídeo que sigue otra trayectoria, parpadeos y sincronía labios-voz."""
import unittest

import numpy as np

from helpers import default_cfg
import liveness as lv

CFG = default_cfg().vivacidad
FPS = 25


def realistic(traj, rng):
    """Seguidor más humano: retardo que varía, saturación (no se gira la cabeza
    tanto como se mueve el punto), mezcla entre ejes y movimiento suavizado."""
    t = np.arange(0, traj.duration, 1 / FPS)
    lag = 0.35 + 0.1 * np.sin(2 * np.pi * t / rng.uniform(2, 4))
    tg = traj.position(t - lag)
    hx = 0.35 * np.tanh(2.2 * (tg[:, 0] - 0.5))
    hy = 0.15 * np.tanh(2.5 * (tg[:, 1] - 0.5)) + 0.3 * hx * rng.uniform(-0.3, 0.3)
    k = np.ones(5) / 5
    hx = np.convolve(hx, k, "same") + rng.normal(0, 0.012, len(t))
    hy = np.convolve(hy, k, "same") + rng.normal(0, 0.012, len(t))
    lost = rng.random(len(t)) < 0.08
    hx[lost] = np.nan
    hy[lost] = np.nan
    return t, hx, hy


def follower(traj, rng, lag=0.3, gain=(0.4, 0.25), noise=0.01, missing=0.05):
    """Cabeza que sigue el punto con retardo, ganancia distinta en cada eje,
    ruido y algún frame perdido."""
    t = np.arange(0, traj.duration, 1 / FPS)
    target = traj.position(t - lag)
    hx = gain[0] * (target[:, 0] - 0.5) + rng.normal(0, noise, len(t))
    hy = gain[1] * (target[:, 1] - 0.5) + rng.normal(0, noise, len(t))
    lost = rng.random(len(t)) < missing
    hx[lost] = np.nan
    hy[lost] = np.nan
    return t, hx, hy


class TestTrajectory(unittest.TestCase):
    def test_generated_points_are_valid(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
            self.assertEqual(len(tr.points), 6)
            self.assertTrue(np.allclose(tr.points[0], [0.5, 0.5]))
            steps = np.linalg.norm(np.diff(tr.points, axis=0), axis=1)
            self.assertTrue((steps >= 0.28 - 1e-9).all())
            self.assertTrue((tr.points[1:, 0] >= lv.X_RANGE[0]).all() and (tr.points[1:, 0] <= lv.X_RANGE[1]).all())

    def test_position_hits_waypoints(self):
        tr = lv.generate_trajectory(4, 1.0, 0.5, np.random.default_rng(1))
        for i, p in enumerate(tr.points[1:], 1):
            self.assertTrue(np.allclose(tr.position(0.5 + i * 1.0)[0], p))
        self.assertTrue(np.allclose(tr.position(0.2)[0], [0.5, 0.5]))

    def test_follower_passes(self):
        rng = np.random.default_rng(2)
        passed = 0
        for _ in range(40):
            tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
            res = lv.score_trajectory(*follower(tr, rng), tr, CFG)
            passed += res.passed
        self.assertGreaterEqual(passed, 38)

    def test_realistic_follower_passes(self):
        rng = np.random.default_rng(12)
        passed = sum(lv.score_trajectory(*realistic(tr, rng), tr, CFG).passed
                     for tr in (lv.generate_trajectory(5, 1.0, 1.0, rng) for _ in range(100)))
        self.assertGreaterEqual(passed, 95)

    def test_lag_is_recovered(self):
        rng = np.random.default_rng(3)
        tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
        res = lv.score_trajectory(*follower(tr, rng, lag=0.35, noise=0.002, missing=0), tr, CFG)
        self.assertAlmostEqual(res.lag_s, 0.35, delta=0.06)

    def test_photo_fails(self):
        rng = np.random.default_rng(4)
        tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
        t = np.arange(0, tr.duration, 1 / FPS)
        res = lv.score_trajectory(t, rng.normal(0, 0.004, len(t)), rng.normal(0, 0.004, len(t)), tr, CFG)
        self.assertFalse(res.passed)
        self.assertIn("no se ha movido", res.reason)

    def test_replayed_video_of_other_challenge_fails(self):
        """Ataque más fuerte: un vídeo de la persona siguiendo OTRA trayectoria
        (por ejemplo, un intento anterior grabado)."""
        rng = np.random.default_rng(5)
        accepted = 0
        for _ in range(200):
            tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
            other = lv.generate_trajectory(5, 1.0, 1.0, rng)
            accepted += lv.score_trajectory(*realistic(other, rng), tr, CFG).passed
        self.assertLessEqual(accepted / 200, 0.03)

    def test_low_coverage_fails(self):
        rng = np.random.default_rng(6)
        tr = lv.generate_trajectory(5, 1.0, 1.0, rng)
        res = lv.score_trajectory(*follower(tr, rng, missing=0.6), tr, CFG)
        self.assertFalse(res.passed)
        self.assertIn("cara", res.reason)


class TestBlinks(unittest.TestCase):
    def test_hysteresis_counts_once(self):
        t = np.arange(0, 3, 0.04)
        s = np.zeros_like(t)
        # Un parpadeo con ruido alrededor del umbral: debe contar uno
        s[10:16] = [0.52, 0.48, 0.55, 0.49, 0.6, 0.45]
        s[40:44] = 0.8
        self.assertEqual(lv.count_blinks(t, s), 2)

    def test_score_blinks(self):
        t = np.arange(0, 7, 0.04)
        s = np.zeros_like(t)
        for start in (20, 60, 100):
            s[start:start + 4] = 0.9
        self.assertTrue(lv.score_blinks(t, s, 3, CFG).passed)
        self.assertFalse(lv.score_blinks(t, s, 2, CFG).passed)


def speech_like(rng, seconds=3.0, sr=16000):
    """Ruido modulado por sílabas (~4 por segundo) con silencio al principio y
    al final. Devuelve el audio y la envolvente 'verdadera' a 100 Hz."""
    n = int(seconds * sr)
    env_t = np.arange(0, seconds, 0.01)
    env = np.zeros_like(env_t)
    t = 0.4
    while t < seconds - 0.5:
        d = rng.uniform(0.12, 0.25)
        sel = (env_t >= t) & (env_t < t + d)
        env[sel] = np.sin(np.pi * (env_t[sel] - t) / d) * rng.uniform(0.5, 1.0)
        t += d + rng.uniform(0.05, 0.15)
    audio = rng.normal(0, 1, n) * np.interp(np.arange(n) / sr, env_t, env) * 0.3
    audio += rng.normal(0, 0.002, n)
    return audio.astype(np.float32), env_t, env


class TestLipSync(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.audio, self.env_t, self.env = speech_like(self.rng)
        self.frames = np.arange(0, 3.0, 1 / FPS)

    def test_synchronised_mouth_is_ok(self):
        mouth = np.interp(self.frames - 0.08, self.env_t, self.env) + self.rng.normal(0, 0.05, len(self.frames))
        res = lv.lip_sync_score(self.frames + 100.0, mouth, self.audio, 16000, 100.0, CFG)
        self.assertEqual(res.status, "ok", res)

    def test_still_mouth_fails(self):
        res = lv.lip_sync_score(self.frames, np.full(len(self.frames), 0.1), self.audio, 16000, 0.0, CFG)
        self.assertEqual(res.status, "fallo")

    def test_mouth_moving_out_of_turn_is_not_ok(self):
        """La boca se mueve, pero en los huecos de la voz y no a la vez."""
        silent_mouth = np.interp(self.frames, self.env_t, 1.0 - self.env / self.env.max())
        res = lv.lip_sync_score(self.frames, silent_mouth, self.audio, 16000, 0.0, CFG)
        self.assertNotEqual(res.status, "ok")


if __name__ == "__main__":
    unittest.main()
