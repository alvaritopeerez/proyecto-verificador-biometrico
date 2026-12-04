"""El informe de evaluación funciona con un registro de prueba (temporal, se borra)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import helpers  # noqa: F401
import config
import evaluar
import session_log


class TestEvaluar(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = session_log.AttemptLog(Path(tmp) / "i.csv")
            for i in range(4):
                log.write({"etiqueta": "genuino", "decision": "concedido", "cara_puntuacion": 0.7 + i / 100,
                           "voz_puntuacion": 0.7, "t_reto_s": 6.0, "t_frase_s": 4.0, "t_analisis_s": 1.5,
                           "fps_medio": 25.0})
                log.write({"etiqueta": "impostor", "decision": "denegado", "motivo": "La cara no coincide",
                           "cara_puntuacion": 0.1, "voz_puntuacion": 0.2, "t_reto_s": 6.0, "t_frase_s": 4.0,
                           "t_analisis_s": 1.4, "fps_medio": 25.0})
            log.write({"etiqueta": "foto", "decision": "denegado", "motivo": "No se ha superado la prueba de vida",
                       "cara_puntuacion": 0.7, "t_reto_s": 6.0, "t_analisis_s": 0.1, "fps_medio": 25.0})
            with mock.patch.object(config, "RESULTS_DIR", Path(tmp) / "res"):
                self.assertEqual(self._run(tmp), 0)
                text = (Path(tmp) / "res" / "evaluacion.md").read_text(encoding="utf-8")
        self.assertIn("| genuino | 4 | 4 | 100 %", text)
        self.assertIn("| foto | 1 | 0 | 0 %", text)
        self.assertIn("No hay intentos de: video", text)
        self.assertIn("FAR 0 %", text)

    def _run(self, tmp):
        with mock.patch("sys.argv", ["evaluar.py", "--log", str(Path(tmp) / "i.csv")]), \
                contextlib.redirect_stdout(io.StringIO()):
            return evaluar.main()


if __name__ == "__main__":
    unittest.main()
