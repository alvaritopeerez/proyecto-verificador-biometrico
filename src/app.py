"""Aplicación interactiva: máquina de estados + dibujado.

Cada vuelta del bucle (step) hace: leer el último frame -> analizar la cara ->
avanzar el estado actual según lo que ve, lo que oye y la tecla pulsada ->
dibujar. Ningún paso pesado se hace aquí: Whisper y ECAPA corren en un hilo
de análisis y la cámara en el suyo, así la imagen no se congela.

Los estados y su orden están en docs/diagramas/estados.md.
"""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import fusion
import liveness
import phrases
import storage
import ui
from feedback import Speaker, beep
from metrics import centroid, cosine, pairwise_min_cosine
from pipeline import IdentitySampler, analyze_enroll_audio, analyze_verify_audio

# Estados
MENU, NAME, SELECT, CONSENT = "menu", "nombre", "seleccion", "consentimiento"
ENR_FACE, ENR_VOICE, ENR_DONE = "registro_cara", "registro_voz", "registro_fin"
V_PREP, V_COUNT, V_MOTION, V_PHRASE, V_ANALYZE, V_RESULT, LOCKED = (
    "preparacion", "cuenta_atras", "reto_movimiento", "reto_frase", "analizando", "resultado", "bloqueo")
DEL_CONFIRM = "borrar_confirmar"

# Teclas (waitKeyEx da códigos distintos en Windows y en Linux para las flechas)
K_ENTER, K_ESC, K_SPACE, K_BACK = (13, 10), 27, 32, (8, 127)
K_UP, K_DOWN = (2490368, 65362), (2621440, 65364)

ENROLL_POSES = [("centro", "Mira de frente a la cámara"),
                ("izquierda", "Gira un poco la cabeza hacia la flecha"),
                ("derecha", "Gira un poco la cabeza hacia la flecha"),
                ("arriba", "Levanta un poco la barbilla"),
                ("centro", "Otra vez de frente, sin moverte")]
FACE_STATES = {ENR_FACE, V_PREP, V_COUNT, V_MOTION, V_PHRASE}
PHRASE_BEEP_S = 0.6         # pitido para empezar a leer...
PHRASE_REC_S = 0.7          # ...y la grabación arranca justo después, para que el pitido no se grabe
HOLD_S = 0.6                 # tiempo que hay que mantener la postura en el registro
COUNTDOWN_S = 3.0


class App:
    def __init__(self, cfg, camera, face_analyzer, face_id, voice_engine, recorder_factory,
                 mic_ok=True, label="", log=None, clock=time.perf_counter, rng=None):
        self.cfg = cfg
        self.camera, self.face_analyzer, self.face_id = camera, face_analyzer, face_id
        self.voice, self.make_recorder = voice_engine, recorder_factory
        self.mic_ok, self.label, self.log = mic_ok, label, log
        self.clock = clock
        self.rng = rng or random.SystemRandom()
        self.np_rng = np.random.default_rng(self.rng.randrange(2 ** 32))
        self.W, self.H = cfg.ventana.ancho, cfg.ventana.alto
        self.painter = ui.Painter(cfg.ventana.escala_texto, cfg.ventana.alto_contraste)
        self.speaker = Speaker(cfg.ventana.voz_instrucciones)
        self.sounds = cfg.ventana.sonidos
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.running = True
        self.attempts, self.locked_until = {}, {}
        # Borrar o sustituir un usuario exige verificarse antes como él. Aquí se guarda
        # qué se quería hacer: {"accion": "borrar" | "sustituir", "slug": ..., "nombre": ...}
        self.intent = None
        self.obs, self._last_seq, self._frame, self._stamp = None, -1, None, 0.0
        self.message, self._msg_t = "", 0.0
        self._fps_t, self._fps = [], 0.0
        self.go(MENU)

    # ======================================================================================
    # Utilidades
    # ======================================================================================
    def now(self):
        return self.clock()

    @staticmethod
    def char(key):
        """Letra pulsada en minúscula, o "" si es una tecla especial (flechas...)."""
        return chr(key).lower() if 0 <= key < 256 else ""

    def notify(self, text):
        """Mensaje temporal en la parte de arriba (desaparece a los 5 s)."""
        self.message, self._msg_t = text, self.now()

    def go(self, state, **data):
        self.state = state
        self.t_enter = self.now()
        self.d = dict(data)               # datos del estado actual
        if state == MENU:
            self.intent = None            # se cancela cualquier borrado o sustitución pendiente
        self.notify("")
        self.speaker._last = ""           # cada pantalla nueva vuelve a dar su instrucción

    def say(self, text, force=False):
        self.speaker.say(text, force)

    def _fps_tick(self):
        t = self.now()
        self._fps_t.append(t)
        self._fps_t = [x for x in self._fps_t if t - x < 1.0]
        self._fps = len(self._fps_t)

    # ======================================================================================
    # Bucle
    # ======================================================================================
    def step(self, key=-1):
        frame, stamp, seq = self.camera.read()
        new_frame = frame is not None and seq != self._last_seq
        if new_frame:
            self._last_seq = seq
            self._frame = cv2.flip(frame, 1)
            self._stamp = stamp
            # MediaPipe solo donde hace falta. Mientras Whisper y ECAPA analizan la frase
            # compiten por la CPU con él: con MediaPipe corriendo, el análisis tardaba ~5,5 s.
            self.obs = (self.face_analyzer.process(self._frame, stamp)
                        if self.state in FACE_STATES else None)
            self._fps_tick()

        if key != -1 and self._global_key(key):
            key = -1
        handler = getattr(self, "_st_" + self.state)
        handler(key, new_frame)
        return self.draw()

    def _global_key(self, key):
        """Teclas de accesibilidad que funcionan en cualquier pantalla (salvo
        donde se está escribiendo un nombre)."""
        if self.state == NAME:
            return False
        ch = self.char(key)
        if ch in ("+", "="):
            self.painter.scale = min(2.0, self.painter.scale + 0.1)
            self.painter._cache.clear()
            return True
        if ch == "-":
            self.painter.scale = max(0.7, self.painter.scale - 0.1)
            self.painter._cache.clear()
            return True
        if ch == "c" and self.state not in (CONSENT, DEL_CONFIRM):
            self.cfg.ventana.alto_contraste = not self.cfg.ventana.alto_contraste
            self.painter.set_contrast(self.cfg.ventana.alto_contraste)
            return True
        if ch == "h":
            self.speaker.enabled = not self.speaker.enabled
            self.notify("Instrucciones habladas " + ("activadas" if self.speaker.enabled else "desactivadas"))
            if self.speaker.enabled and not self.speaker.available:
                self.notify("No se pueden activar las instrucciones habladas (falta pyttsx3)")
            return True
        return False

    def run(self, window="Verificador biometrico"):
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, self.W, self.H)
        key = -1
        while self.running:
            canvas = self.step(key)
            cv2.imshow(window, canvas)
            key = cv2.waitKeyEx(1)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        self.close()
        cv2.destroyAllWindows()

    def close(self):
        rec = self.d.get("rec") if hasattr(self, "d") else None
        if rec is not None:
            rec.stop()
        self.worker.shutdown(wait=False, cancel_futures=True)

    # ======================================================================================
    # Menú, nombre, selección, consentimiento, borrado
    # ======================================================================================
    def _st_menu(self, key, new_frame):
        self.say("Menú principal. Pulsa 1 para registrarte, 2 para verificar tu identidad.")
        ch = self.char(key)
        if ch in ("1", "r"):
            self.go(NAME, text="", confirm=False)
        elif ch in ("2", "v"):
            users = storage.list_profiles()
            if not users:
                self.notify("Todavía no hay usuarios registrados: pulsa 1 para registrar uno")
            else:
                self.go(SELECT, users=users, idx=0, purpose="verificar")
        elif ch in ("3", "b"):
            users = storage.list_profiles()
            if not users:
                self.notify("No hay usuarios que borrar")
            else:
                self.go(SELECT, users=users, idx=0, purpose="borrar")
        elif ch == "q" or key == K_ESC:
            self.running = False

    def _st_nombre(self, key, new_frame):
        self.say("Escribe tu nombre y pulsa Enter.")
        if key == -1:
            return
        if key == K_ESC:
            self.go(MENU)
        elif key in K_ENTER:
            name = self.d["text"].strip()
            if not storage.slugify(name):
                self.notify("Escribe un nombre (letras o números)")
            elif storage.exists(name) and not self.d["confirm"]:
                self.d["confirm"] = True
                self.notify("Ya existe ese usuario. Para sustituirlo tendrás que verificarte como él: Enter para seguir, Esc para volver")
            elif storage.exists(name):
                profile = storage.load_profile(storage.slugify(name))
                self._start_verification(profile, {"accion": "sustituir", "slug": profile.slug, "nombre": name})
            else:
                self.go(CONSENT, name=name, with_voice=self.mic_ok)
        elif key in K_BACK:
            self.d["text"], self.d["confirm"] = self.d["text"][:-1], False
        else:
            ch = chr(key) if 0 <= key < 256 else ""
            if ch.isprintable() and ch and len(self.d["text"]) < 30 and (ch.isalnum() or ch in " -'."):
                self.d["text"] += ch
                self.d["confirm"] = False

    def _st_seleccion(self, key, new_frame):
        users, purpose = self.d["users"], self.d["purpose"]
        self.say("Elige el usuario con las flechas y pulsa Enter.")
        if key == -1:
            return
        ch = self.char(key)
        if key == K_ESC:
            self.go(MENU)
        elif key in K_UP or ch == "w":
            self.d["idx"] = (self.d["idx"] - 1) % len(users)
        elif key in K_DOWN or ch == "s":
            self.d["idx"] = (self.d["idx"] + 1) % len(users)
        elif ch.isdigit() and 1 <= int(ch) <= len(users):
            self.d["idx"] = int(ch) - 1
            self._select_done()
        elif key in K_ENTER:
            self._select_done()

    def _select_done(self):
        slug, name = self.d["users"][self.d["idx"]]
        profile = storage.load_profile(slug)
        if self.d["purpose"] == "borrar":
            self._start_verification(profile, {"accion": "borrar", "slug": slug, "nombre": name})
            return
        self._start_verification(profile)

    def _st_borrar_confirmar(self, key, new_frame):
        ch = self.char(key)
        if ch == "s":
            name = self.d.get("name", "")
            try:
                storage.delete_profile(self.d["slug"])
                msg = f"Se han borrado todos los datos de {name}"
            except OSError as exc:
                msg = f"No se han podido borrar todos los archivos de {name}: {exc}"
            self.go(MENU)
            self.notify(msg)
        elif ch == "n" or key == K_ESC:
            self.go(MENU)

    def _st_consentimiento(self, key, new_frame):
        self.say("Lee las condiciones. Pulsa S para aceptar o N para cancelar.")
        ch = self.char(key)
        if ch == "s":
            self._start_enroll_face()
        elif ch == "x" and self.mic_ok:
            self.d["with_voice"] = not self.d["with_voice"]
        elif ch == "n" or key == K_ESC:
            self.go(MENU)

    # ======================================================================================
    # Registro
    # ======================================================================================
    def _start_enroll_face(self):
        sampler = IdentitySampler(self.face_id, self.cfg.cara)
        n = self.cfg.cara.muestras_registro
        poses = [ENROLL_POSES[i % len(ENROLL_POSES)] for i in range(n)]
        self.go(ENR_FACE, name=self.d["name"], with_voice=self.d["with_voice"], sampler=sampler,
                poses=poses, i=0, hold_since=None, base=None, embs=[], tip="")

    def _pose_ok(self, pose, obs, base):
        """base: (giro, inclinación) de la primera foto de frente. Las demás
        posturas se miden respecto a ella, porque la cámara no siempre está
        justo delante de la cara (en un portátil suele estar más arriba)."""
        yaw0, pitch0 = base or (0.0, None)
        yaw = obs.yaw - yaw0
        if pose == "centro":
            return abs(yaw) < 0.10
        if pose == "izquierda":
            return -0.30 < yaw < -0.10
        if pose == "derecha":
            return 0.10 < yaw < 0.30
        if pose == "arriba":
            return pitch0 is not None and obs.pitch < pitch0 - 0.05 and abs(yaw) < 0.12
        return False

    def _st_registro_cara(self, key, new_frame):
        d = self.d
        if key == K_ESC:
            self.go(MENU)
            return
        pose, text = d["poses"][d["i"]]
        self.say(text)
        if not new_frame:
            return
        obs, now = self.obs, self.now()
        d["tip"] = ""
        if obs is None:
            d["hold_since"], d["tip"] = None, "No se ve ninguna cara"
            return
        if obs.n_faces > 1:
            d["hold_since"], d["tip"] = None, "Solo debe haber una persona delante de la cámara"
            return
        if not self._pose_ok(pose, obs, d["base"]):
            d["hold_since"] = None
            return
        if d["hold_since"] is None:
            d["hold_since"] = now
        if now - d["hold_since"] < HOLD_S:
            return
        got = d["sampler"].sample(self._frame, now, force=True)
        if got is None:
            d["hold_since"], d["tip"] = None, "No se ha podido recortar la cara"
            return
        emb, issue = got
        if issue:
            d["hold_since"], d["tip"] = None, issue
            return
        d["embs"].append(emb)
        if pose == "centro" and d["base"] is None:
            d["base"] = (obs.yaw, obs.pitch)
        beep("tick", self.sounds)
        d["i"] += 1
        d["hold_since"] = None
        if d["i"] >= len(d["poses"]):
            if pairwise_min_cosine(d["embs"]) < 0.30:
                d.update(i=0, embs=[], base=None)
                d["sampler"].reset()
                self.notify("Las fotos no se parecen entre sí (¿ha entrado otra persona?). Empezamos de nuevo.")
                return
            dup = self._already_registered(d["embs"], skip=storage.slugify(d["name"]) if self.intent else None)
            if dup:
                self.go(MENU)
                self.notify(f"Esta cara ya está registrada como «{dup}». Si eres tú, usa ese usuario.")
                return
            if d["with_voice"]:
                self._start_enroll_voice(d["name"], d["embs"])
            else:
                self._save_profile(d["name"], d["embs"], [])

    def _already_registered(self, embs, skip=None):
        """Nombre del usuario cuya cara se parece a la del registro nuevo, o None.
        Se compara el centroide nuevo con el de cada usuario (búsqueda 1:N) con el
        mismo umbral que la verificación. skip: el usuario que se está sustituyendo."""
        new = centroid(embs)
        for slug, name in storage.list_profiles():
            if slug == skip:
                continue
            try:
                other = storage.load_profile(slug).face_model
            except (OSError, KeyError, ValueError):
                continue
            if cosine(new, other) > self.cfg.cara.umbral_identidad:
                return name
        return None

    def _start_enroll_voice(self, name, face_embs):
        n = self.cfg.voz.frases_registro
        self.go(ENR_VOICE, name=name, face_embs=face_embs, phrases=phrases.distinct_phrases(n, self.rng),
                i=0, phase="listo", rec=None, future=None, voice_embs=[], last="")

    def _new_recorder(self):
        v = self.cfg.voz
        return self.make_recorder(v.frecuencia, v.grabacion_maxima_s, v.silencio_final_s)

    def _st_registro_voz(self, key, new_frame):
        d = self.d
        if key == K_ESC:
            if d["rec"]:
                d["rec"].stop()
            self.go(MENU)
            return
        phrase = d["phrases"][d["i"]]
        if d["phase"] == "listo":
            self.say("Pulsa espacio y lee la frase en voz alta.")
            if not self.voice.ready:
                if self.voice.status == "error" and self.char(key) == "x":
                    self._save_profile(d["name"], d["face_embs"], [])
                return
            if key == K_SPACE:
                rec = self._new_recorder()
                if not rec.start():
                    d["last"] = rec.error
                    return
                d.update(rec=rec, phase="grabando")
        elif d["phase"] == "grabando":
            rec = d["rec"]
            if rec.done or key == K_SPACE:
                rec.stop("tecla")
                audio = rec.audio()
                d["future"] = self.worker.submit(analyze_enroll_audio, audio, self.cfg.voz.frecuencia,
                                                 phrase, self.voice, self.cfg)
                d["phase"] = "analizando"
        elif d["phase"] == "analizando":
            fut = d["future"]
            if fut.done():
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"ok": False, "reason": f"Error al analizar el audio: {exc}"}
                if res["ok"]:
                    d["voice_embs"].append(res["embedding"])
                    beep("ok", self.sounds)
                    d["i"] += 1
                    d["last"] = "Frase correcta"
                    if d["i"] >= len(d["phrases"]):
                        self._save_profile(d["name"], d["face_embs"], d["voice_embs"])
                        return
                else:
                    beep("error", self.sounds)
                    d["last"] = res["reason"]
                    self.say(res["reason"], force=True)
                d.update(phase="listo", rec=None, future=None)

    def _save_profile(self, name, face_embs, voice_embs):
        meta = {"consentimiento": time.strftime("%Y-%m-%d %H:%M:%S"),
                "modelo_cara": "SFace 2021dec", "modelo_voz": "ECAPA-TDNN VoxCeleb" if voice_embs else ""}
        storage.save_profile(name, face_embs, voice_embs, meta)
        self.intent = None
        beep("ok", self.sounds)
        self.go(ENR_DONE, name=name, with_voice=bool(voice_embs))

    def _st_registro_fin(self, key, new_frame):
        self.say("Registro completado. Pulsa Enter para volver al menú.")
        if key in K_ENTER or key == K_ESC or key == K_SPACE:
            self.go(MENU)

    # ======================================================================================
    # Verificación
    # ======================================================================================
    def _start_verification(self, profile, intent=None):
        if intent is not None:
            self.intent = intent
        until = self.locked_until.get(profile.slug, 0)
        if self.now() < until:
            self.go(LOCKED, profile=profile)
            return
        voice_possible = self.mic_ok and profile.has_voice
        self.go(V_PREP, profile=profile, challenge="trayectoria", use_voice=voice_possible,
                voice_possible=voice_possible)

    def _st_preparacion(self, key, new_frame):
        d = self.d
        self.say("Pulsa espacio cuando estés listo. Tendrás que seguir un punto con la cabeza.")
        ch = self.char(key)
        if key == K_ESC:
            self.go(MENU)
        elif ch == "a":
            d["challenge"] = "parpadeos" if d["challenge"] == "trayectoria" else "trayectoria"
        elif ch == "x" and d["voice_possible"]:
            d["use_voice"] = not d["use_voice"]
        elif key == K_SPACE:
            if d["use_voice"] and not self.voice.ready:
                self.notify("Los modelos de voz aún se están cargando" if self.voice.status == "cargando"
                            else "La voz no está disponible: pulsa X para seguir solo con la cara")
                return
            if self.obs is None:
                self.notify("Colócate delante de la cámara antes de empezar")
                return
            self.go(V_COUNT, profile=d["profile"], challenge=d["challenge"], use_voice=d["use_voice"],
                    yaws=[], pitches=[])

    def _st_cuenta_atras(self, key, new_frame):
        d = self.d
        if key == K_ESC:
            self.go(MENU)
            return
        elapsed = self.now() - self.t_enter
        if new_frame and self.obs is not None and elapsed > 1.5:
            d["yaws"].append(self.obs.yaw)
            d["pitches"].append(self.obs.pitch)
        if elapsed < COUNTDOWN_S:
            return
        base = (float(np.median(d["yaws"])) if d["yaws"] else 0.0,
                float(np.median(d["pitches"])) if d["pitches"] else 0.0)
        profile = d["profile"]
        sampler = IdentitySampler(self.face_id, self.cfg.cara, model=profile.face_model)
        common = dict(profile=profile, use_voice=d["use_voice"], sampler=sampler, base=base,
                      challenge=d["challenge"], t_start=self.now(), multi_face=0)
        viv = self.cfg.vivacidad
        if d["challenge"] == "trayectoria":
            traj = liveness.generate_trajectory(viv.puntos_trayectoria, viv.duracion_segmento_s,
                                                viv.espera_inicial_s, self.np_rng)
            self.go(V_MOTION, traj=traj, times=[], hx=[], hy=[], pointer=None, **common)
        else:
            self.go(V_MOTION, blinks_target=self.rng.choice([2, 3, 4]), times=[], blink=[], **common)

    def _st_reto_movimiento(self, key, new_frame):
        d = self.d
        if key == K_ESC:
            self.go(MENU)
            return
        now = self.now()
        t = now - d["t_start"]
        if new_frame:
            obs = self.obs
            valid = obs is not None and obs.n_faces == 1
            if obs is not None and obs.n_faces > 1:
                d["multi_face"] += 1
            if valid:
                d["sampler"].sample(self._frame, now)
            d["times"].append(self._stamp - d["t_start"])
            if "traj" in d:
                d["hx"].append(obs.yaw - d["base"][0] if valid else np.nan)
                d["hy"].append(obs.pitch - d["base"][1] if valid else np.nan)
            else:
                d["blink"].append(obs.blink if valid else np.nan)
        if "traj" in d:
            self.say("Sigue el punto con la cabeza.")
            done = t >= d["traj"].duration + 0.3
        else:
            self.say(f"Parpadea {d['blinks_target']} veces.")
            done = t >= self.cfg.vivacidad.parpadeo_ventana_s
        if not done:
            return
        viv = self.cfg.vivacidad
        if "traj" in d:
            res = liveness.score_trajectory(d["times"], d["hx"], d["hy"], d["traj"], viv)
            motion = dict(name="trayectoria", passed=res.passed, reason=res.reason, corr=res.correlation,
                          lag=res.lag_s, segments=f"{res.segments_ok}/{res.segments_total}", coverage=res.coverage)
        else:
            res = liveness.score_blinks(d["times"], d["blink"], d["blinks_target"], viv)
            motion = dict(name="parpadeos", passed=res.passed, reason=res.reason, corr=float("nan"),
                          lag=float("nan"), segments=f"{res.count}/{res.target}", coverage=res.coverage)
        if d["multi_face"] > 3:
            motion.update(passed=False, reason="Había más de una cara delante de la cámara")
        fps = len(d["times"]) / max(t, 1e-6)
        carry = dict(profile=d["profile"], sampler=d["sampler"], motion=motion, t_motion=t, fps=fps,
                     use_voice=d["use_voice"])
        if d["use_voice"] and motion["passed"]:
            self.go(V_PHRASE, phrase=phrases.random_phrase(self.rng), rec=None, mouth=[], **carry)
        else:
            # Si la prueba de movimiento falla no se pide la frase: no hace falta
            # y así no se le da al atacante una muestra de qué se le pediría.
            self._launch_analysis(dict(carry, phrase="", audio=None))

    def _st_reto_frase(self, key, new_frame):
        d = self.d
        if key == K_ESC:
            if d["rec"]:
                d["rec"].stop()
            self.go(MENU)
            return
        now = self.now()
        self.say("Lee la frase en voz alta.")
        if not d.get("beeped") and now - self.t_enter >= PHRASE_BEEP_S:
            beep("tick", self.sounds)
            d["beeped"] = True
        if d["rec"] is None and now - self.t_enter >= PHRASE_REC_S:
            rec = self._new_recorder()
            if not rec.start():
                self.notify(rec.error)
                d["use_voice"] = False
                self._launch_analysis(dict(d, audio=None))
                return
            d["rec"] = rec
        if new_frame and d["rec"] is not None:
            obs = self.obs
            if obs is not None and obs.n_faces == 1:
                d["sampler"].sample(self._frame, now)
                mouth = obs.jaw_open if obs.jaw_open == obs.jaw_open else obs.mouth_ratio
                d["mouth"].append((self._stamp, mouth))
            else:
                d["mouth"].append((self._stamp, np.nan))
        rec = d["rec"]
        if rec is not None and (rec.done or key == K_SPACE):
            rec.stop()
            d["t_phrase"] = now - self.t_enter
            self._launch_analysis(dict(d, audio=rec.audio(), audio_t0=rec.t0 or now))

    def _launch_analysis(self, d):
        future = None
        if d.get("audio") is not None and d.get("use_voice"):
            future = self.worker.submit(analyze_verify_audio, d["audio"], self.cfg.voz.frecuencia,
                                        d.get("audio_t0", 0.0), d["phrase"], d.get("mouth", []), self.voice,
                                        d["profile"].voice_model, self.cfg)
        self.go(V_ANALYZE, future=future, t0=self.now(), **{k: v for k, v in d.items() if k != "future"})

    def _st_analizando(self, key, new_frame):
        d = self.d
        fut = d["future"]
        if fut is not None and not fut.done():
            return
        voice = {}
        if fut is not None:
            try:
                voice = fut.result()
            except Exception as exc:
                self.notify(f"Error al analizar la voz: {exc}")
                voice = {}
        f_med, f_min, f_n, f_issue = d["sampler"].summary()
        motion = d["motion"]
        lip = voice.get("lipsync")
        ev = fusion.Evidence(
            face_score=f_med, face_min=f_min, face_samples=f_n, face_quality_issue=f_issue,
            motion_passed=motion["passed"], motion_reason=motion["reason"], motion_name=motion["name"],
            voice_available=bool(d.get("use_voice")) and fut is not None,
            voice_score=voice.get("voice_score", float("nan")), wer=voice.get("wer", float("nan")),
            snr=voice.get("snr", float("nan")), voiced_s=voice.get("voiced_s", 0.0),
            lipsync=lip.status if lip else fusion.NO_APLICA, lipsync_reason=lip.reason if lip else "")
        decision = fusion.decide(ev, self.cfg)
        t_analysis = self.now() - d["t0"]
        profile = d["profile"]
        self._register_attempt(profile, decision)
        if self.log is not None:
            self.log.write({
                "etiqueta": self.label, "usuario": profile.slug, "reto": motion["name"],
                "modo_voz": "si" if d.get("use_voice") else "no", "decision": decision.outcome,
                "motivo": decision.reason, "confianza": decision.confidence,
                "cara_puntuacion": f_med, "cara_min": f_min, "cara_muestras": f_n, "cara_calidad": f_issue,
                "mov_superado": int(motion["passed"]), "mov_correlacion": motion["corr"],
                "mov_retardo_s": motion["lag"], "mov_segmentos": motion["segments"],
                "mov_cobertura": motion["coverage"], "mov_motivo": motion["reason"],
                "voz_puntuacion": voice.get("voice_score", float("nan")), "wer": voice.get("wer", float("nan")),
                "snr_db": voice.get("snr", float("nan")), "voz_s": voice.get("voiced_s", float("nan")),
                "transcripcion": voice.get("transcript", ""), "frase": d.get("phrase", ""),
                "sincronia": lip.score if lip else float("nan"), "sincronia_estado": lip.status if lip else "",
                "fusion": decision.fused, "t_reto_s": d.get("t_motion", float("nan")),
                "t_frase_s": d.get("t_phrase", float("nan")), "t_analisis_s": t_analysis,
                "fps_medio": d.get("fps", float("nan")),
            })
        granted = decision.outcome in (fusion.CONCEDIDO, fusion.CONCEDIDO_LIMITADO)
        beep("ok" if granted else "error", self.sounds)
        # Borrar o sustituir un usuario que tiene voz registrada pide la verificación completa:
        # el acceso limitado (solo cara) no basta. Quien se registró sin voz lo hace con la cara.
        needs_voice = (self.intent is not None and decision.outcome == fusion.CONCEDIDO_LIMITADO
                       and profile.has_voice)
        if needs_voice:
            decision.advice = ("Para borrar o sustituir tus datos tienes que verificarte también con la voz: "
                               "repítelo sin pulsar X")
        if granted and not needs_voice and self.intent and self.intent["slug"] == profile.slug:
            intent = self.intent
            if intent["accion"] == "borrar":
                self.go(DEL_CONFIRM, slug=profile.slug, name=profile.name)
            else:
                self.go(CONSENT, name=intent["nombre"], with_voice=self.mic_ok, replacing=profile.slug)
            self.intent = intent if intent["accion"] == "sustituir" else None
            self.notify("Identidad comprobada")
            return
        self.go(V_RESULT, profile=profile, decision=decision, voice=voice, motion=motion, t_analysis=t_analysis,
                needs_voice=needs_voice)
        self.say(decision.reason + ". " + decision.advice, force=True)

    def _register_attempt(self, profile, decision):
        if decision.outcome in (fusion.CONCEDIDO, fusion.CONCEDIDO_LIMITADO):
            self.attempts[profile.slug] = 0
            return
        n = self.attempts.get(profile.slug, 0) + 1
        self.attempts[profile.slug] = n
        if n >= self.cfg.general.max_intentos:
            self.locked_until[profile.slug] = self.now() + self.cfg.general.bloqueo_segundos
            self.attempts[profile.slug] = 0

    def _st_resultado(self, key, new_frame):
        d = self.d
        if key in K_ENTER or key == K_ESC:
            self.go(MENU)
        elif key == K_SPACE and (d["decision"].outcome in (fusion.REPETIR, fusion.DENEGADO) or d.get("needs_voice")):
            self._start_verification(d["profile"])

    def _st_bloqueo(self, key, new_frame):
        left = self.locked_until.get(self.d["profile"].slug, 0) - self.now()
        if left <= 0 or key in K_ENTER or key == K_ESC:
            self.go(MENU)

    # ======================================================================================
    # Dibujado
    # ======================================================================================
    def draw(self):
        p = self.painter
        th = p.theme
        if self._frame is not None:
            canvas = ui.fit_frame(self._frame, self.W, self.H)
        else:
            canvas = ui.blank(self.W, self.H, th)
            p.text((self.W // 2, self.H // 2), self.camera.error or "Esperando a la cámara…", 30, th.text, True, "mm")
        getattr(self, "_draw_" + self.state)(canvas)
        self._draw_status(canvas)
        return p.flush(canvas)

    # --- piezas comunes ---------------------------------------------------------------------
    def _bottom_panel(self, canvas, title, body="", hint="", title_color=None, height=None):
        """Panel inferior con título, texto y una pista al pie. Devuelve la y
        donde acaba el texto, para colocar debajo medidores o barras."""
        p, W, H = self.painter, self.W, self.H
        lines = p.wrap(body, 24, W - 120) if body else []
        s = p.scale
        h = height or int((80 + 34 * len(lines) + (40 if hint else 0)) * s)
        y = H - h - 40
        p.panel(canvas, 30, y, W - 60, h)
        p.text((60, y + 18), title, 32, title_color, True)
        yy = y + 18 + int(50 * s)
        for line in lines:
            p.text((60, yy), line, 24)
            yy += int(34 * s)
        if hint:
            p.text((60, y + h - int(34 * s)), hint, 20, p.theme.muted)
        return yy

    def _draw_status(self, canvas):
        p, th = self.painter, self.painter.theme
        p.panel(canvas, 0, 0, self.W, int(34 * p.scale), 0.6)
        voice = {"listo": "voz lista", "cargando": "cargando modelos de voz…",
                 "error": "voz no disponible"}[self.voice.status]
        mic = "micrófono OK" if self.mic_ok else "sin micrófono"
        p.text((12, 6), f"{self._fps:.0f} fps · {voice} · {mic}", 18, th.muted)
        p.text((self.W - 12, 6), "Esc volver", 18, th.muted, anchor="ra")
        self._draw_access_keys(canvas)
        if self.label:
            p.text((self.W // 2, 6), f"[evaluación: {self.label}]", 18, th.warn, anchor="ma")
        if self.message and self.now() - self._msg_t < 5.0:
            w = min(self.W - 80, p.text_size(self.message, 22)[0] + 40)
            p.panel(canvas, (self.W - w) // 2, int(44 * p.scale), w, int(40 * p.scale), 0.85)
            p.text((self.W // 2, int(52 * p.scale)), self.message, 22, th.warn, anchor="ma")

    def _key_chip(self, canvas, x, y, key, label, size=22):
        """Tecla dibujada como un botón con su explicación al lado. Devuelve la x final."""
        p, th = self.painter, self.painter.theme
        kw = max(p.text_size(key, size, True)[0] + 18, int(34 * p.scale))
        h = int(36 * p.scale)
        lw = p.text_size(label, size)[0]
        p.panel(canvas, x - 6, y - 4, kw + lw + 26, h + 8, 0.85)
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + kw), int(y + h)), th.accent, 2)
        p.text((x + kw / 2, y + h / 2), key, size, th.accent, True, "mm")
        p.text((x + kw + 10, y + h / 2), label, size, th.text, anchor="lm")
        return x + kw + lw + 34

    def _draw_access_keys(self, canvas):
        """Las teclas de accesibilidad, siempre a la vista en la esquina inferior derecha.
        En la prueba con usuarios nadie veía el «+/- texto» pequeño y gris de arriba."""
        if self.state in (V_MOTION, V_PHRASE, V_COUNT):
            return                    # durante el reto no se tapa nada
        p = self.painter
        y = self.H - int(34 * p.scale) - 2
        items = [("+  -", "Tamaño del texto"), ("C", "Contraste"), ("H", "Leer en voz alta")]
        widths = [max(p.text_size(k, 18, True)[0] + 18, int(34 * p.scale)) + p.text_size(l, 18)[0] + 34
                  for k, l in items]
        x = self.W - sum(widths) - 10
        for k, l in items:
            x = self._key_chip(canvas, x, y, k, l, 18)

    def _face_warning(self, canvas):
        obs, p = self.obs, self.painter
        text = ""
        if obs is None:
            text = "No te veo: colócate delante de la cámara"
        elif obs.n_faces > 1:
            text = "Hay más de una cara: solo debe verse una persona"
        if text:
            w = p.text_size(text, 26, True)[0] + 40
            p.panel(canvas, (self.W - w) // 2, 90, w, int(50 * p.scale), 0.9, color=p.theme.bad)
            p.text((self.W // 2, 98), text, 26, (255, 255, 255), True, "ma")

    # --- pantallas ------------------------------------------------------------------------------
    def _draw_menu(self, canvas):
        p, th, W = self.painter, self.painter.theme, self.W
        p.panel(canvas, W // 2 - 330, 110, 660, int(420 * p.scale))
        p.text((W // 2, 135), "Verificador de identidad", 40, th.text, True, "ma")
        p.text((W // 2, 135 + int(52 * p.scale)), "cara + voz + prueba de vida", 24, th.muted, anchor="ma")
        n = len(storage.list_profiles())
        items = [("1", "Registrar un usuario nuevo"), ("2", f"Verificar identidad ({n} registrados)"),
                 ("3", "Borrar mis datos"), ("Q", "Salir")]
        y = 135 + int(120 * p.scale)
        for k, label in items:
            cv2.rectangle(canvas, (W // 2 - 270, y - 4), (W // 2 - 225, y + int(36 * p.scale)), th.accent, 2)
            p.text((W // 2 - 248, y + int(16 * p.scale)), k, 26, th.accent, True, "mm")
            p.text((W // 2 - 200, y), label, 28)
            y += int(62 * p.scale)
        if self.voice.status == "error":
            p.paragraph((W // 2, y + 10), "Voz no disponible: " + self.voice.error[:120], 18, 600, th.warn, center=True)

    def _draw_nombre(self, canvas):
        p, th = self.painter, self.painter.theme
        y = self._bottom_panel(canvas, "Registro: ¿cómo te llamas?", "", "Enter para seguir · Esc para volver",
                               height=int(190 * p.scale))
        cursor = "|" if int(self.now() * 2) % 2 == 0 else " "
        p.text((60, y), self.d["text"] + cursor, 40, th.accent, True)

    def _draw_seleccion(self, canvas):
        p, th, W = self.painter, self.painter.theme, self.W
        users = self.d["users"]
        title = "¿Quién eres?" if self.d["purpose"] == "verificar" else "¿Qué usuario quieres borrar?"
        rows = min(len(users), 8)
        h = int((110 + 46 * rows) * p.scale)
        p.panel(canvas, W // 2 - 320, 110, 640, h)
        p.text((W // 2, 130), title, 32, th.text, True, "ma")
        start = max(0, self.d["idx"] - rows + 1)
        y = 130 + int(60 * p.scale)
        for i, (slug, name) in enumerate(users[start:start + rows], start):
            sel = i == self.d["idx"]
            if sel:
                cv2.rectangle(canvas, (W // 2 - 300, y - 6), (W // 2 + 300, y + int(36 * p.scale)), th.accent, 2)
            p.text((W // 2 - 280, y), f"{i + 1}. {name}", 28, th.accent if sel else th.text, sel)
            y += int(46 * p.scale)
        p.text((W // 2, 110 + h + 10), "Flechas o número para elegir · Enter para seguir", 20, th.muted, anchor="ma")

    def _draw_borrar_confirmar(self, canvas):
        y = self._bottom_panel(canvas, f"Paso 2 de 2: ¿borrar los datos de {self.d['name']}?",
                               "Identidad comprobada. Se eliminarán sus muestras de cara y de voz de este ordenador. "
                               "No se puede deshacer.", "", self.painter.theme.bad,
                               height=int(190 * self.painter.scale))
        x = self._key_chip(canvas, 60, y + 4, "S", "Sí, borrar", 24)
        self._key_chip(canvas, x, y + 4, "N", "No, cancelar", 24)

    def _draw_consentimiento(self, canvas):
        p, th, W = self.painter, self.painter.theme, self.W
        p.panel(canvas, 60, 60, W - 120, self.H - 120)
        p.text((90, 80), f"Antes de empezar, {self.d['name']}", 34, th.text, True)
        body = [
            "Para registrarte se tomarán 5 imágenes de tu cara" +
            (" y 3 grabaciones cortas de tu voz." if self.d["with_voice"] else "."),
            "No se guardan las imágenes ni el audio: solo una representación numérica (embedding) "
            "de cada muestra, en la carpeta data/ de este ordenador. Nada se envía a internet.",
            "Puedes borrar tus datos cuando quieras desde el menú (opción 3).",
            "El sistema puede equivocarse: no es una prueba de identidad con validez legal.",
        ]
        y = 80 + int(70 * p.scale)
        for line in body:
            y = p.paragraph((90, y), "• " + line, 24, W - 220) + int(14 * p.scale)
        if self.mic_ok:
            state = "SÍ" if self.d["with_voice"] else "NO"
            y = p.paragraph((90, y + 10), f"Registrar también la voz: {state}  (X para cambiar; si no puedes "
                            "hablar, el acceso será solo con la cara y limitado)", 22, W - 220, th.accent)
        else:
            y = p.paragraph((90, y + 10), "No se ha encontrado micrófono: el registro será solo con la cara.",
                            22, W - 220, th.warn)
        p.text((90, self.H - 110), "S para aceptar y empezar · N para cancelar", 26, th.accent, True)

    def _draw_registro_cara(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        pose, text = d["poses"][min(d["i"], len(d["poses"]) - 1)]
        holding = d["hold_since"] is not None
        p.face_guide(canvas, holding)
        cx, cy = self.W // 2, int(self.H * 0.45)
        if pose in ("izquierda", "derecha", "arriba"):
            dx, dy = {"izquierda": (-1, 0), "derecha": (1, 0), "arriba": (0, -1)}[pose]
            a = (cx + dx * int(self.H * 0.25), cy + dy * int(self.H * 0.33))
            b = (a[0] + dx * 80, a[1] + dy * 80)
            cv2.arrowedLine(canvas, a, b, th.target, 8, cv2.LINE_AA, tipLength=0.4)
        if holding:
            frac = min(1.0, (self.now() - d["hold_since"]) / HOLD_S)
            cv2.ellipse(canvas, (cx, cy), (int(self.H * 0.20) + 12, int(self.H * 0.28) + 12), 0, -90,
                        -90 + 360 * frac, th.ok, 6, cv2.LINE_AA)
        self._face_warning(canvas)
        hint = d["tip"] or ("Mantén la postura un momento" if holding else "")
        self._bottom_panel(canvas, f"Foto {d['i'] + 1} de {len(d['poses'])}: {text}", "", hint,
                           height=int(130 * p.scale))
        p.bar(canvas, self.W - 330, self.H - 40 - int(130 * p.scale) + 22, 260, 22, d["i"] / len(d["poses"]), th.ok)

    def _draw_registro_voz(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        phrase = d["phrases"][min(d["i"], len(d["phrases"]) - 1)]
        p.panel(canvas, 30, 60, self.W - 60, int(230 * p.scale))
        p.text((60, 80), f"Voz: frase {d['i'] + 1} de {len(d['phrases'])}", 26, th.muted)
        p.paragraph((self.W // 2, 80 + int(50 * p.scale)), f"«{phrase}»", 38, self.W - 160, th.text, True, center=True)
        if not self.voice.ready:
            p.spinner(canvas, (90, self.H - 120), self.now())
            loading = self.voice.status == "cargando"
            msg = ("Cargando los modelos de voz (la primera vez se descargan)…" if loading
                   else "La voz no está disponible: " + self.voice.error[:90])
            self._bottom_panel(canvas, "Un momento", msg,
                               "Esc para volver" if loading else "X para registrarte solo con la cara · Esc para volver")
            return
        phase = d["phase"]
        if phase == "listo":
            col = th.ok if d["last"] == "Frase correcta" else (th.warn if d["last"] else None)
            self._bottom_panel(canvas, "Pulsa ESPACIO y lee la frase en voz alta",
                               d["last"] if d["last"] != "Frase correcta" or d["i"] else "",
                               "Se para solo al terminar de hablar", col)
        elif phase == "grabando":
            y = self._bottom_panel(canvas, "Grabando… lee la frase", "", "Espacio para terminar antes",
                                   th.bad, height=int(160 * p.scale))
            rec = d["rec"]
            p.level_meter(canvas, 60, y, self.W - 520, 26, rec.level_db)
            p.bar(canvas, self.W - 430, y, 360, 26, rec.elapsed / self.cfg.voz.grabacion_maxima_s, th.muted)
        else:
            p.spinner(canvas, (self.W - 100, self.H - 110), self.now())
            self._bottom_panel(canvas, "Comprobando la grabación…")

    def _draw_registro_fin(self, canvas):
        extra = "" if self.d["with_voice"] else " Solo con la cara: el acceso será limitado."
        self._bottom_panel(canvas, f"Registro completado: {self.d['name']}",
                           "Ya puedes verificar tu identidad desde el menú (opción 2)." + extra,
                           "Enter para volver al menú", self.painter.theme.ok)

    def _draw_preparacion(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        p.face_guide(canvas, self.obs is not None and self.obs.n_faces == 1)
        if d["challenge"] == "trayectoria":
            body = ("Aparecerá un punto amarillo que se moverá por la pantalla. Síguelo girando la cabeza, "
                    "como si lo señalaras con la nariz. Verás un círculo naranja donde apunta tu cabeza.")
        else:
            body = "Se te pedirá un número de parpadeos. Parpadea despacio, con los dos ojos."
        if d["use_voice"]:
            body += " Después tendrás que leer una frase en voz alta."
        alt = "A: reto de parpadeos (si te cuesta girar el cuello)" if d["challenge"] == "trayectoria" \
            else "A: volver al reto de seguir el punto"
        voice_hint = ""
        if d["voice_possible"]:
            voice_hint = " · X: " + ("hacerlo sin voz (acceso limitado)" if d["use_voice"] else "volver a usar la voz")
        self._face_warning(canvas)
        left = self.attempts.get(d["profile"].slug, 0)
        title = f"Hola, {d['profile'].name}. Pulsa ESPACIO para empezar"
        if self.intent:
            if self.intent["accion"] == "borrar":
                body = (f"Borrar tus datos tiene dos pasos: 1) comprobar que eres {d['profile'].name} y "
                        "2) confirmar el borrado con la tecla S. " + body)
            else:
                body = f"Para sustituir su registro, primero comprueba que eres {d['profile'].name}. " + body
        if left:
            title += f"  (intento {left + 1} de {self.cfg.general.max_intentos})"
        y = self._bottom_panel(canvas, title, body, "", height=int((140 + 34 * len(p.wrap(body, 24, self.W - 120))) * p.scale))
        # En la prueba con usuarios costaba encontrar la «A»: ahora las alternativas se ven como botones
        x = 60
        x = self._key_chip(canvas, x, y + 6, "A", alt.split(": ", 1)[1].capitalize(), 24)
        if d["voice_possible"]:
            self._key_chip(canvas, x, y + 6, "X", voice_hint.split(": ", 1)[1].capitalize(), 24)

    def _draw_cuenta_atras(self, canvas):
        p, th = self.painter, self.painter.theme
        left = max(0.0, COUNTDOWN_S - (self.now() - self.t_enter))
        p.face_guide(canvas, self.obs is not None)
        cv2.circle(canvas, (self.W // 2, self.H // 2), 70, (0, 0, 0), -1, cv2.LINE_AA)
        p.text((self.W // 2, self.H // 2), str(int(np.ceil(left)) or 1), 80, th.target, True, "mm")
        self._bottom_panel(canvas, "Mira al centro y quédate quieto",
                           "Se está midiendo la postura de tu cabeza en reposo.", height=int(140 * p.scale))
        self._face_warning(canvas)

    def _draw_reto_movimiento(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        t = self.now() - d["t_start"]
        if "traj" in d:
            canvas[:] = (canvas * 0.55).astype(np.uint8)     # se oscurece la imagen para que destaque el punto
            pos = d["traj"].position(t)[0]
            center = (pos[0] * self.W, pos[1] * self.H)
            p.target(canvas, center, 24, min(1.0, t / d["traj"].duration))
            if self.obs is not None:
                viv = self.cfg.vivacidad
                px = self.W * (0.5 + viv.ganancia_x * (self.obs.yaw - d["base"][0]))
                py = self.H * (0.5 + viv.ganancia_y * (self.obs.pitch - d["base"][1]))
                prev = d["pointer"] or (px, py)
                d["pointer"] = (0.6 * prev[0] + 0.4 * px, 0.6 * prev[1] + 0.4 * py)   # suavizado
                p.pointer(canvas, d["pointer"])
            p.text((self.W // 2, self.H - 60), "Sigue el punto amarillo con la cabeza", 28, th.text, True, "ma")
        else:
            total = self.cfg.vivacidad.parpadeo_ventana_s
            p.panel(canvas, self.W // 2 - 260, 120, 520, int(200 * p.scale))
            p.text((self.W // 2, 140), f"Parpadea {d['blinks_target']} veces", 44, th.target, True, "ma")
            n = liveness.count_blinks(d["times"], d["blink"], self.cfg.vivacidad.parpadeo_cerrado,
                                      self.cfg.vivacidad.parpadeo_abierto)
            p.text((self.W // 2, 140 + int(70 * p.scale)), f"Llevas {n}", 30, th.text, anchor="ma")
            p.bar(canvas, self.W // 2 - 220, self.H - 90, 440, 24, t / total, th.muted)
        self._face_warning(canvas)

    def _draw_reto_frase(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        p.panel(canvas, 30, 60, self.W - 60, int(240 * p.scale))
        p.text((60, 80), "Lee en voz alta, mirando a la cámara:", 26, th.muted)
        p.paragraph((self.W // 2, 80 + int(50 * p.scale)), f"«{d['phrase']}»", 40, self.W - 160, th.text, True,
                    center=True)
        rec = d["rec"]
        if rec is None:
            self._bottom_panel(canvas, "Movimiento correcto ✓  Lee la frase cuando suene el pitido", "",
                               title_color=th.ok, height=int(120 * p.scale))
        else:
            title = "¡Ahora! Lee la frase" if self.now() - self.t_enter < PHRASE_REC_S + 1.5 else "Grabando…"
            y = self._bottom_panel(canvas, title, "", "Se para solo al terminar · Espacio para terminar antes",
                                   th.ok if title.startswith("¡") else th.bad, height=int(160 * p.scale))
            p.level_meter(canvas, 60, y, self.W - 120, 26, rec.level_db)
        self._face_warning(canvas)

    def _draw_analizando(self, canvas):
        p = self.painter
        canvas[:] = (canvas * 0.5).astype(np.uint8)
        p.spinner(canvas, (self.W // 2, self.H // 2 - 40), self.now(), 40)
        p.text((self.W // 2, self.H // 2 + 30), "Comprobando…", 34, p.theme.text, True, "ma")
        p.text((self.W // 2, self.H // 2 + 30 + int(46 * p.scale)), "cara · movimiento · frase · voz", 22,
               p.theme.muted, anchor="ma")

    def _draw_resultado(self, canvas):
        d, p, th = self.d, self.painter, self.painter.theme
        dec = d["decision"]
        canvas[:] = (canvas * 0.35).astype(np.uint8)
        colors = {fusion.CONCEDIDO: th.ok, fusion.CONCEDIDO_LIMITADO: th.ok, fusion.REPETIR: th.warn,
                  fusion.DENEGADO: th.bad}
        titles = {fusion.CONCEDIDO: f"Acceso concedido. Hola, {d['profile'].name}",
                  fusion.CONCEDIDO_LIMITADO: f"Acceso limitado. Hola, {d['profile'].name}",
                  fusion.REPETIR: "Hay que repetir la comprobación", fusion.DENEGADO: "Acceso denegado"}
        col = colors[dec.outcome]
        cv2.rectangle(canvas, (40, 60), (self.W - 40, self.H - 40), col, 4)
        p.icon(canvas, (90, 110), "ok" if dec.outcome.startswith("concedido") else
               ("duda" if dec.outcome == fusion.REPETIR else "fallo"), 22)
        p.text((130, 88), titles[dec.outcome], 38, col, True)
        y = 88 + int(56 * p.scale)
        y = p.paragraph((130, y), dec.reason + ("." if dec.reason and not dec.reason.endswith(".") else ""),
                        26, self.W - 260)
        if dec.advice:
            y = p.paragraph((130, y), "→ " + dec.advice, 24, self.W - 260, th.accent)
        if dec.confidence:
            y = p.paragraph((130, y), f"Seguridad del resultado: {dec.confidence}. Es una estimación: el sistema "
                            "puede equivocarse.", 22, self.W - 260, th.muted)
        y += int(16 * p.scale)
        col2 = 180 + max((p.text_size(c.name, 24, True)[0] for c in dec.checks), default=0) + 30
        for c in dec.checks:
            p.icon(canvas, (150, y + int(14 * p.scale)), c.state, 13)
            p.text((180, y), c.name, 24, th.text, True)
            p.text((col2, y + 2), c.detail, 22, th.muted)
            y += int(40 * p.scale)
        voice = d.get("voice") or {}
        if voice.get("transcript"):
            p.paragraph((130, y + 6), f"Se ha entendido: «{voice['transcript']}»", 20, self.W - 260, th.muted)
        if d.get("needs_voice"):
            hint = "Espacio para repetirlo con la voz · Enter para volver al menú"
        elif dec.outcome in (fusion.REPETIR, fusion.DENEGADO):
            used = self.attempts.get(d["profile"].slug, 0)
            hint = (f"Espacio para intentarlo otra vez (llevas {used} de {self.cfg.general.max_intentos}) · "
                    "Enter para volver al menú") if used else "Demasiados intentos: espera un minuto · Enter para volver"
        else:
            hint = f"Comprobado en {d['t_analysis']:.1f} s · Enter para volver al menú"
        p.text((130, self.H - 90), hint, 22, th.text)

    def _draw_bloqueo(self, canvas):
        left = self.locked_until.get(self.d["profile"].slug, 0) - self.now()
        self._bottom_panel(canvas, "Demasiados intentos fallidos",
                           f"Por seguridad hay que esperar {max(0, int(left)) + 1} s antes de volver a intentarlo "
                           "con este usuario.", "Enter para volver al menú", self.painter.theme.bad)
