"""Comprueba, paso a paso, que todo lo necesario funciona en este ordenador y
mide cuánto tarda cada modelo. Conviene ejecutarlo antes que la aplicación.

    python src/comprobar_entorno.py            # todo (pide hablar 4 s)
    python src/comprobar_entorno.py --sin-audio

Guarda las medidas en resultados/entorno.json (sirven para la sección de
latencia de la memoria).
"""
import argparse
import importlib
import json
import platform
import sys
import time

import numpy as np

import config

RESULTS = {}


def step(name, fn):
    print(f"\n== {name}")
    t0 = time.perf_counter()
    try:
        info = fn()
        dt = time.perf_counter() - t0
        RESULTS[name] = {"ok": True, "s": round(dt, 3), "info": info}
        print(f"   OK ({dt:.2f} s) {info if info else ''}")
        return True
    except Exception as exc:
        RESULTS[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"   FALLO: {type(exc).__name__}: {exc}")
        return False


def check_packages():
    out = {}
    for mod in ("cv2", "mediapipe", "numpy", "PIL", "sounddevice", "torch", "torchaudio", "speechbrain",
                "faster_whisper"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception as exc:
            out[mod] = f"NO ({exc})"
    for k, v in out.items():
        print(f"   {k:15s} {v}")
    if any(str(v).startswith("NO") for v in out.values()):
        raise RuntimeError("faltan paquetes: uv pip install -r requirements.txt")
    import torch
    out["cuda"] = bool(torch.cuda.is_available())
    return out


def check_models():
    missing = [p.name for p in (config.YUNET_FILE, config.SFACE_FILE, config.LANDMARKER_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"faltan {missing}: python src/descargar_modelos.py")
    return "modelos de visión presentes"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-audio", action="store_true")
    ap.add_argument("--camara", type=int, default=None)
    args = ap.parse_args()
    cfg = config.load()
    RESULTS["sistema"] = {"python": sys.version.split()[0], "so": platform.platform(),
                          "cpu": platform.processor()}
    print("Python", sys.version.split()[0], "·", platform.platform())

    if not step("Paquetes", check_packages) or not step("Modelos de visión", check_models):
        return finish(1)

    from camera import Camera
    cam = Camera(cfg.camara.indice if args.camara is None else args.camara, cfg.camara.ancho, cfg.camara.alto)
    frames = []

    def camera_test():
        if not cam.open():
            raise RuntimeError(cam.error)
        input("   Ponte delante de la cámara, de frente y con luz, y pulsa Enter…")
        time.sleep(0.5)
        t0, last = time.perf_counter(), -1
        while time.perf_counter() - t0 < 3.0:
            f, _, seq = cam.read()
            if f is not None and seq != last:
                frames.append(f.copy())
                last = seq
            time.sleep(0.005)
        h, w = frames[-1].shape[:2]
        fps = round(len(frames) / 3.0, 1)
        if fps < 15:
            print(f"   Aviso: solo {fps} fps. Con poca luz muchas webcams bajan los fps; prueba con más luz "
                  "o con [camara] ancho = 640 y alto = 480 en config.toml.")
        return {"resolucion": f"{w}x{h}", "fps": fps, "fps_pedidos": cam.fps}

    if not step("Cámara", camera_test):
        return finish(1)
    cam.close()
    frame = frames[-1][:, ::-1].copy()

    def landmarker_test():
        from face_analysis import FaceAnalyzer
        fa = FaceAnalyzer(config.LANDMARKER_FILE)
        times, found = [], []
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            obs = fa.process(f[:, ::-1].copy(), i * 0.04)
            times.append(time.perf_counter() - t0)
            if obs is not None:
                found.append(obs)
        fa.close()
        if not found:
            raise RuntimeError("no se ha detectado ninguna cara en ningún frame (¿estabas delante de la cámara?)")
        obs = found[-1]
        return {"ms_por_frame": round(1000 * float(np.median(times)), 1),
                "frames_con_cara": f"{len(found)}/{len(frames)}", "giro": round(obs.yaw, 3),
                "inclinacion": round(obs.pitch, 3), "boca": round(obs.jaw_open, 3)}

    def identity_test():
        from face_identity import FaceIdentity, quality_issue
        from pipeline import IdentitySampler
        fi = FaceIdentity(config.YUNET_FILE, config.SFACE_FILE)
        sampler = IdentitySampler(fi, cfg.cara)
        faces, t_det = [], 0.0
        for f in reversed(frames):           # el frame más reciente que tenga cara
            frame = f[:, ::-1].copy()
            t0 = time.perf_counter()
            faces = sampler.detect(frame)
            t_det = time.perf_counter() - t0
            if len(faces):
                break
        if not len(faces):
            raise RuntimeError("YuNet no ha encontrado ninguna cara en ningún frame")
        t0 = time.perf_counter()
        emb, aligned = fi.embed(frame, faces[0])
        t_emb = time.perf_counter() - t0
        return {"ms_deteccion": round(1000 * t_det, 1), "ms_embedding": round(1000 * t_emb, 1),
                "dimension": int(emb.shape[0]), "calidad": quality_issue(frame, faces[0], aligned, cfg.cara) or "buena"}

    step("MediaPipe Face Landmarker", landmarker_test)
    step("YuNet + SFace", identity_test)

    if not args.sin_audio:
        audio = {}

        def mic_test():
            from audio_utils import snr_estimate, voiced_seconds
            from microphone import Recorder, microphone_available
            ok, info = microphone_available()
            if not ok:
                raise RuntimeError(info)
            rec = Recorder(cfg.voz.frecuencia, 4.0, 10.0)
            input("   Cuando pulses Enter, di en voz alta: «El gato esconde la llave grande en la cocina»")
            if not rec.start():
                raise RuntimeError(rec.error)
            print("   ¡Habla ahora!")
            while not rec.done:
                time.sleep(0.05)
            rec.stop()
            audio["x"] = rec.audio()
            if voiced_seconds(audio["x"], cfg.voz.frecuencia) >= 3.9 and snr_estimate(audio["x"], cfg.voz.frecuencia) < 6:
                print("   Aviso: no se distingue la voz del fondo (SNR muy baja). ¿Has hablado? ¿Es el micrófono correcto?")
            return {"dispositivo": info, "s": round(len(audio["x"]) / cfg.voz.frecuencia, 2),
                    "snr_db": round(snr_estimate(audio["x"], cfg.voz.frecuencia), 1),
                    "voz_s": round(voiced_seconds(audio["x"], cfg.voz.frecuencia), 2)}

        def voice_models_test():
            from metrics import wer
            from pipeline import VoiceEngine
            eng = VoiceEngine(cfg)
            eng._run()
            if not eng.ready:
                raise RuntimeError(eng.error)
            out = {"dispositivo": eng.device, "s_carga": round(eng.load_s, 1)}
            if "x" in audio:
                t0 = time.perf_counter()
                text = eng.transcriber.transcribe(audio["x"])
                out["s_whisper"] = round(time.perf_counter() - t0, 2)
                t0 = time.perf_counter()
                eng.speaker.embed(audio["x"])
                out["s_ecapa"] = round(time.perf_counter() - t0, 2)
                out["transcripcion"] = text
                out["wer"] = round(wer("El gato esconde la llave grande en la cocina", text), 2)
            return out

        step("Micrófono", mic_test)
        print("   (la primera vez se descargan Whisper y ECAPA: puede tardar unos minutos)")
        step("Whisper + ECAPA", voice_models_test)
    return finish(0)


def finish(code):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / "entorno.json"
    path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
    fails = [k for k, v in RESULTS.items() if isinstance(v, dict) and v.get("ok") is False]
    print("\nResumen:", "todo correcto" if not fails else "fallos en " + ", ".join(fails))
    print("Medidas guardadas en", path)
    return code if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
