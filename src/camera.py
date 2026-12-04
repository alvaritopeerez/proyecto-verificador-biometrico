"""Cámara en un hilo aparte que se queda siempre con el último frame.

Si el bucle principal se retrasa (por ejemplo, mientras se calcula un
embedding), no se acumulan frames viejos: se procesa siempre lo más reciente.
Cada frame lleva el instante en que se capturó, que hace falta para alinear la
cara con el audio en la prueba de sincronía.
"""
import os
import threading
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720):
        self.index, self.width, self.height = index, width, height
        self._cap = None
        self._lock = threading.Lock()
        self._frame, self._stamp, self._seq = None, 0.0, 0
        self._running = False
        self._thread = None
        self.error = ""

    def open(self):
        # En Windows DirectShow abre la webcam mucho más rápido que el backend por defecto.
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                # Sin MJPG muchas webcams solo dan ~10 fps a 1280x720 por USB (en el portátil con el que probamos, 9,3 fps
                # según comprobar_entorno.py). Se pide antes que la resolución, porque si no se ignora.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._cap = cap
                    break
            cap.release()
        if self._cap is None:
            self.error = f"No se puede abrir la cámara {self.index}"
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self):
        fails = 0
        while self._running:
            ok, frame = self._cap.read()
            stamp = time.perf_counter()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    self.error = "La cámara ha dejado de enviar imagen"
                time.sleep(0.01)
                continue
            fails = 0
            self.error = ""
            with self._lock:
                self._frame, self._stamp = frame, stamp
                self._seq += 1

    @property
    def fps(self):
        return float(self._cap.get(cv2.CAP_PROP_FPS)) if self._cap is not None else 0.0

    def read(self):
        """(frame, instante de captura, número de frame). Frame None si aún no hay."""
        with self._lock:
            return self._frame, self._stamp, self._seq

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
