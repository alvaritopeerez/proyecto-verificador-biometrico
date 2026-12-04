"""Política de fusión: una tabla de casos con la decisión esperada."""
import unittest

from helpers import default_cfg
import fusion as fu

CFG = default_cfg()


def ev(**kw):
    base = dict(face_score=0.65, face_min=0.55, face_samples=10, motion_passed=True,
                voice_available=True, voice_score=0.70, wer=0.0, snr=40.0, voiced_s=2.5,
                lipsync="ok")
    base.update(kw)
    return fu.Evidence(**base)


class TestDecide(unittest.TestCase):
    def check(self, evidence, outcome):
        d = fu.decide(evidence, CFG)
        self.assertEqual(d.outcome, outcome, f"{d.reason} | {evidence}")
        return d

    def test_everything_ok(self):
        d = self.check(ev(), fu.CONCEDIDO)
        self.assertEqual(d.confidence, "alta")

    def test_no_face(self):
        self.check(ev(face_samples=1), fu.REPETIR)

    def test_motion_fails_even_with_perfect_identity(self):
        self.check(ev(motion_passed=False, motion_reason="La cabeza casi no se ha movido",
                      face_score=0.95), fu.DENEGADO)

    def test_face_swapped_during_challenge(self):
        self.check(ev(face_min=0.10), fu.DENEGADO)

    def test_wrong_phrase_quiet_room_is_replay(self):
        self.check(ev(wer=0.8, snr=40.0), fu.DENEGADO)

    def test_wrong_phrase_noisy_room_asks_to_repeat(self):
        self.check(ev(wer=0.8, snr=8.0), fu.REPETIR)

    def test_silence(self):
        self.check(ev(voiced_s=0.3), fu.REPETIR)

    def test_lipsync_fail(self):
        self.check(ev(lipsync="fallo"), fu.DENEGADO)

    def test_lipsync_doubtful_lowers_confidence(self):
        d = self.check(ev(lipsync="no_concluyente"), fu.CONCEDIDO)
        self.assertNotEqual(d.confidence, "alta")

    def test_lipsync_doubtful_and_borderline_repeats(self):
        self.check(ev(lipsync="no_concluyente", voice_score=0.46), fu.REPETIR)

    def test_conflict_face_ok_voice_bad(self):
        self.check(ev(voice_score=0.2), fu.DENEGADO)

    def test_conflict_face_ok_voice_bad_but_noisy(self):
        self.check(ev(voice_score=0.2, snr=10.0), fu.REPETIR)

    def test_voice_clone_like_score_is_not_compensated_by_face(self):
        """Regla AND: una cara perfecta no compensa una voz por debajo del umbral."""
        self.check(ev(face_score=0.99, voice_score=0.40), fu.DENEGADO)

    def test_conflict_face_bad_voice_ok(self):
        self.check(ev(face_score=0.2, face_min=0.1), fu.DENEGADO)

    def test_conflict_face_bad_with_bad_light(self):
        self.check(ev(face_score=0.2, face_min=0.1, face_quality_issue="Poca luz"), fu.REPETIR)

    def test_face_only_mode(self):
        self.check(ev(voice_available=False, face_score=0.70), fu.CONCEDIDO_LIMITADO)
        self.check(ev(voice_available=False, face_score=0.40), fu.DENEGADO)

    def test_margin(self):
        self.assertEqual(fu.margin(0.363, 0.363), 0.0)
        self.assertEqual(fu.margin(1.0, 0.363), 1.0)
        self.assertLess(fu.margin(0.1, 0.363), 0)
        self.assertEqual(fu.margin(float("nan"), 0.3), -1.0)

    def test_checks_listed(self):
        d = fu.decide(ev(), CFG)
        names = [c.name for c in d.checks]
        self.assertIn("Cara", names)
        self.assertIn("Voz", names)


if __name__ == "__main__":
    unittest.main()
