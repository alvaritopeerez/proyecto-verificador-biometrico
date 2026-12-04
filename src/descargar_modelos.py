"""Descarga los tres modelos de visión a la carpeta models/.

    python src/descargar_modelos.py

- YuNet (detector de caras, ~0,2 MB) y SFace (reconocimiento, ~37 MB), de
  OpenCV Zoo. Se prueba primero la copia oficial en Hugging Face y, si falla,
  GitHub.
- MediaPipe Face Landmarker (~3,6 MB), de Google.

Whisper y ECAPA no se descargan aquí: se descargan solos la primera vez que
arranca la aplicación (igual que en la práctica 5) y quedan en la caché del
usuario (~/.cache).
"""
import sys
import urllib.request

import config

MODELS = [
    (config.YUNET_FILE, 200_000, [
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ]),
    (config.SFACE_FILE, 30_000_000, [
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ]),
    (config.LANDMARKER_FILE, 2_000_000, [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    ]),
]


def download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "verificador-biometrico"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return tmp


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for dest, min_size, urls in MODELS:
        if dest.exists() and dest.stat().st_size >= min_size:
            print(f"[ya está] {dest.name}")
            continue
        print(f"[descargando] {dest.name}")
        for url in urls:
            try:
                tmp = download(url, dest)
                if tmp.stat().st_size < min_size:
                    raise OSError(f"archivo demasiado pequeño ({tmp.stat().st_size} bytes): ¿página de error?")
                tmp.replace(dest)
                print(f"  OK desde {url.split('/')[2]}")
                break
            except Exception as exc:
                print(f"  falló {url.split('/')[2]}: {exc}")
        else:
            ok = False
            print(f"  No se ha podido descargar {dest.name}. Descárgalo a mano y ponlo en {config.MODELS_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
