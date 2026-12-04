"""Punto de entrada: python src/main.py [opciones]

Opciones:
  --camara N          índice de la cámara (por defecto, el de config.toml)
  --sin-voz           no usar el micrófono (modo solo cara)
  --etiqueta NOMBRE   marca los intentos en logs/intentos.csv para la evaluación
                      (genuino, impostor, foto, video, audio_grabado, clon_voz...)
  --config RUTA       otro archivo de configuración
"""
import argparse
import sys

import config


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Verificador de identidad: cara + voz + prueba de vida")
    ap.add_argument("--camara", type=int, default=None)
    ap.add_argument("--sin-voz", action="store_true")
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--config", default=str(config.CONFIG_FILE))
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = config.load(args.config)
    if args.camara is not None:
        cfg.camara.indice = args.camara

    if not str(config.ROOT).isascii():
        print("Aviso: la ruta del proyecto tiene caracteres no ASCII (tildes, ñ, º...).")
        print("En Windows OpenCV y MediaPipe pueden no encontrar los modelos (práctica 3). Si falla, mueve la carpeta.")

    missing = [p for p in (config.YUNET_FILE, config.SFACE_FILE, config.LANDMARKER_FILE) if not p.exists()]
    if missing:
        print("Faltan modelos:", ", ".join(p.name for p in missing))
        print("Descárgalos con:  python src/descargar_modelos.py")
        return 1

    # Imports aquí para que --help funcione aunque falte alguna dependencia
    from app import App
    from camera import Camera
    from face_analysis import FaceAnalyzer
    from face_identity import FaceIdentity
    from microphone import Recorder, microphone_available
    from pipeline import VoiceEngine
    from session_log import AttemptLog

    camera = Camera(cfg.camara.indice, cfg.camara.ancho, cfg.camara.alto)
    if not camera.open():
        print(camera.error, "- prueba con otro índice: --camara 1")
        return 1

    mic_ok, mic_info = (False, "desactivado con --sin-voz") if args.sin_voz else microphone_available()
    print("Micrófono:", mic_info)
    voice = VoiceEngine(cfg)
    if mic_ok:
        voice.start()           # carga Whisper y ECAPA en segundo plano
    else:
        voice.status, voice.error = "error", "sin micrófono"

    def make_recorder(sr, max_s, end_silence_s):
        return Recorder(sr, max_s, end_silence_s)

    app = App(cfg, camera, FaceAnalyzer(config.LANDMARKER_FILE),
              FaceIdentity(config.YUNET_FILE, config.SFACE_FILE), voice, make_recorder,
              mic_ok=mic_ok, label=args.etiqueta, log=AttemptLog())
    try:
        app.run()
    finally:
        camera.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
