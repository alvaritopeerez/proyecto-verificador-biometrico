"""Salida no visual: instrucciones habladas y pitidos.

Pensado para accesibilidad (personas con baja visión o que no pueden leer la
pantalla mientras giran la cabeza). Las dos cosas son opcionales: si pyttsx3 o
winsound no están disponibles, el programa sigue igual sin ellas.
Todo corre en un hilo propio para no congelar la imagen mientras se habla.
"""
import queue
import threading


class Speaker:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.available = True
        self._queue = queue.Queue()
        self._last = ""
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text, force=False):
        """No repite la misma frase seguida salvo con force=True."""
        if not self.enabled or not self.available or (text == self._last and not force):
            return
        self._last = text
        while not self._queue.empty():      # lo viejo ya no importa: se dice lo último
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def _worker(self):
        try:
            import pyttsx3
        except ImportError:
            self.available = False
            return
        try:
            # En Windows, SAPI5 usa COM y cada hilo tiene que inicializarlo.
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        while True:
            text = self._queue.get()
            try:
                # Un motor por frase: pyttsx3 en Windows se queda colgado si se
                # reutiliza el motor desde un hilo que no es el principal.
                engine = pyttsx3.init()
                engine.setProperty("rate", 175)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception:
                self.available = False
                return


def beep(kind, enabled=True):
    """kind: 'ok', 'error' o 'tick'. Solo en Windows (winsound)."""
    if not enabled:
        return
    try:
        import winsound
    except ImportError:
        return
    tones = {"ok": [(880, 120), (1320, 160)], "error": [(330, 300)], "tick": [(1000, 60)]}

    def play():
        for freq, ms in tones.get(kind, []):
            winsound.Beep(freq, ms)

    threading.Thread(target=play, daemon=True).start()
