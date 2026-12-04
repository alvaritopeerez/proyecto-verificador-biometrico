"""Grabación del micrófono con sounddevice, sin bloquear la interfaz.

La grabación corre en el hilo de audio de sounddevice. La interfaz pregunta en
cada frame por el nivel (para el medidor) y por si ya ha terminado. Se para
sola cuando, tras haber hablado, hay un silencio de silencio_final_s, o al
llegar al máximo. Así el usuario no tiene que pulsar nada para terminar.
"""
import threading
import time

import numpy as np

from audio_utils import resample, rms_level_db


def microphone_available():
    """(True, nombre) o (False, motivo)."""
    try:
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        return True, dev.get("name", "micrófono")
    except Exception as exc:   # sin dispositivo, sin PortAudio...
        return False, str(exc)


class Recorder:
    def __init__(self, sr=16000, max_s=8.0, end_silence_s=1.2, min_speech_s=0.5):
        self.sr, self.max_s = sr, max_s
        self.end_silence_s, self.min_speech_s = end_silence_s, min_speech_s
        self._chunks = []
        self._lock = threading.Lock()
        self._stream = None
        self._device_sr = sr
        self.t0 = None            # instante (perf_counter) del primer sample
        self.level_db = -100.0
        self.speech_s = 0.0
        self._floor_db = None
        self._floor_blocks = []
        self._last_voice = None
        self.done = False
        self.stop_reason = ""
        self.error = ""

    # --- control ----------------------------------------------------------------
    def start(self):
        import sounddevice as sd
        self.done, self.error = False, ""
        for rate in (self.sr, None):
            try:
                if rate is None:   # el dispositivo no acepta 16 kHz: se graba a su frecuencia y se remuestrea
                    rate = int(sd.query_devices(kind="input")["default_samplerate"])
                self._device_sr = rate
                self._stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                              blocksize=int(rate * 0.05), callback=self._callback)
                self._stream.start()
                self._started = time.perf_counter()
                return True
            except Exception as exc:
                self.error = f"No se puede abrir el micrófono: {exc}"
                self._stream = None
        return False

    def stop(self, reason="parado"):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if not self.done:
            self.done, self.stop_reason = True, reason

    # --- hilo de audio --------------------------------------------------------------
    def _callback(self, indata, frames, time_info, status):
        now = time.perf_counter()
        block = indata[:, 0].copy()
        with self._lock:
            if self.t0 is None:
                latency = self._stream.latency if self._stream is not None else 0.0
                self.t0 = now - frames / self._device_sr - float(latency or 0.0)
            self._chunks.append(block)
        db = rms_level_db(block)
        self.level_db = db
        elapsed = now - self.t0
        # Suelo de ruido: los primeros 0,3 s (antes de que el usuario reaccione)
        if elapsed < 0.3:
            self._floor_blocks.append(db)
            return
        if self._floor_db is None:
            self._floor_db = float(np.median(self._floor_blocks)) if self._floor_blocks else -60.0
        if db > max(self._floor_db + 12.0, -50.0):
            self.speech_s += frames / self._device_sr
            self._last_voice = now
        if self.speech_s >= self.min_speech_s and self._last_voice and now - self._last_voice >= self.end_silence_s:
            self.done, self.stop_reason = True, "silencio"
        elif elapsed >= self.max_s:
            self.done, self.stop_reason = True, "tiempo"

    # --- resultado --------------------------------------------------------------------
    @property
    def elapsed(self):
        return 0.0 if self.t0 is None else time.perf_counter() - self.t0

    def audio(self):
        """Audio grabado a self.sr (float32 mono)."""
        with self._lock:
            data = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        return resample(data, self._device_sr, self.sr)
