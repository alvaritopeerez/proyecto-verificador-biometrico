"""Voz: verificación de locutor (ECAPA-TDNN) y transcripción (faster-whisper).

Las dos clases vienen de la práctica 5 (models.py). Cambios:
- Reciben el audio como array de numpy a 16 kHz (sale del micrófono, no de un
  archivo), así no se escribe ninguna grabación en disco.
- Pueden ir en GPU si torch la encuentra ("dispositivo" en config.toml). En
  CPU, Whisper usa int8 como en la práctica; en GPU, float16.
Las librerías pesadas se importan dentro de cada clase para que el resto del
programa y los tests funcionen sin cargarlas.
"""
import numpy as np

import config


def pick_device(setting):
    if setting == "cpu":
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class SpeakerVerifier:
    """ECAPA-TDNN de SpeechBrain entrenado en VoxCeleb: audio -> embedding de
    192 dimensiones."""

    def __init__(self, device="cpu"):
        import torch
        from speechbrain.inference.speaker import SpeakerRecognition
        self._torch = torch
        self.device = device
        kwargs = dict(source=config.ECAPA_MODEL, savedir=str(config.MODELS_CACHE / "speechbrain" / "ecapa"),
                      run_opts={"device": device})
        try:
            # En Windows los enlaces simbólicos suelen fallar: se copian los archivos (práctica 5).
            from speechbrain.utils.fetching import LocalStrategy
            self._model = SpeakerRecognition.from_hparams(local_strategy=LocalStrategy.COPY, **kwargs)
        except (ImportError, TypeError):
            self._model = SpeakerRecognition.from_hparams(**kwargs)
        self._model.eval()

    def embed(self, audio16k):
        x = self._torch.from_numpy(np.ascontiguousarray(audio16k, dtype=np.float32))[None, :].to(self.device)
        with self._torch.inference_mode():
            emb = self._model.encode_batch(x, normalize=False)
        return emb.squeeze().cpu().numpy().astype(np.float64)


class Transcriber:
    """faster-whisper en castellano."""

    def __init__(self, model_size="small", device="cpu", language="es", beam_size=1):
        from faster_whisper import WhisperModel
        compute = "float16" if device == "cuda" else "int8"
        self._model = WhisperModel(model_size, device=device, compute_type=compute)
        self.language = language
        self.beam_size = beam_size

    def transcribe(self, audio16k):
        """No se le pasa la frase esperada como contexto (initial_prompt) a
        propósito: Whisper tiende a "completar" lo que espera oír, y entonces
        un audio grabado que no dice la frase podría transcribirse como si la
        dijera. La transcripción tiene que salir solo del audio."""
        segments, _ = self._model.transcribe(np.asarray(audio16k, dtype=np.float32), language=self.language,
                                             beam_size=self.beam_size,
                                             condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()
