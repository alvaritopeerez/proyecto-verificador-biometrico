"""Fusión de modalidades y política de decisión.

Está separada del resto para poder leerla de una vez y probarla con tablas de
casos (tests/test_fusion.py). La idea general:

- La vivacidad no se fusiona: es una puerta. Si la cabeza no siguió el punto,
  da igual lo parecida que sea la cara.
- La identidad sí: cara y voz se pasan a un margen respecto a su umbral
  (0 = justo en el umbral, 1 = coincidencia perfecta) y se combinan con pesos.
  Aun así se exige que las dos superen su umbral (regla AND): si una cara muy
  buena pudiera compensar una voz mala, una voz clonada lo tendría más fácil.
- Cuando una modalidad falla se mira por qué. Si el audio tiene mucho ruido o
  la imagen poca luz, el fallo puede ser de calidad y se pide repetir con un
  consejo concreto. Si la calidad es buena y aun así no coincide, se deniega.
- Sin micrófono (o si el usuario elige no hablar) se pasa a modo degradado:
  solo cara + reto de movimiento, con un umbral de cara más alto y acceso
  limitado.
"""
from dataclasses import dataclass, field

CONCEDIDO = "concedido"
CONCEDIDO_LIMITADO = "concedido_limitado"
REPETIR = "repetir"
DENEGADO = "denegado"

OK, FALLO, DUDA, NO_APLICA = "ok", "fallo", "duda", "no_aplica"


@dataclass
class Evidence:
    # Cara
    face_score: float = float("nan")       # mediana del coseno con el modelo del usuario
    face_min: float = float("nan")         # peor muestra del reto
    face_samples: int = 0
    face_quality_issue: str = ""          # "", o el problema de imagen más frecuente
    # Movimiento (trayectoria o parpadeos)
    motion_passed: bool = False
    motion_reason: str = ""
    motion_name: str = "trayectoria"
    # Voz
    voice_available: bool = True
    voice_score: float = float("nan")
    wer: float = float("nan")
    snr: float = float("nan")
    voiced_s: float = 0.0
    lipsync: str = NO_APLICA               # ok / fallo / no_concluyente / no_aplica
    lipsync_reason: str = ""


@dataclass
class Check:
    name: str
    state: str           # OK / FALLO / DUDA / NO_APLICA
    detail: str


@dataclass
class Decision:
    outcome: str
    reason: str
    advice: str = ""
    confidence: str = ""                   # alta / media / baja (solo si se concede)
    fused: float = float("nan")
    checks: list = field(default_factory=list)


def margin(score, threshold):
    """0 en el umbral, 1 en coincidencia perfecta, negativo por debajo."""
    if score != score:   # NaN
        return -1.0
    return max(-1.0, min(1.0, (score - threshold) / max(1e-6, 1.0 - threshold)))


def _confidence(value):
    if value >= 0.35:
        return "alta"
    if value >= 0.15:
        return "media"
    return "baja"


def decide(ev, cfg):
    """ev: Evidence. cfg: configuración completa (usa cara, voz y fusion)."""
    t_face, t_voice = cfg.cara.umbral_identidad, cfg.voz.umbral_identidad
    checks = []

    # --- Cara presente y estable --------------------------------------------------------
    if ev.face_samples < 3:
        checks.append(Check("Cara", FALLO, "No se ha visto bien la cara"))
        return Decision(REPETIR, "No se ha podido ver bien tu cara",
                        ev.face_quality_issue or "Colócate de frente, cerca y con luz delante", checks=checks)

    m_face = margin(ev.face_score, t_face)
    checks.append(Check("Cara", OK if m_face > 0 else FALLO,
                        f"similitud {ev.face_score:.2f} (umbral {t_face:.2f})"))

    # --- Prueba de vida por movimiento ------------------------------------------------------
    checks.append(Check(f"Prueba de vida ({ev.motion_name})", OK if ev.motion_passed else FALLO,
                        ev.motion_reason or "superada"))
    if not ev.motion_passed:
        return Decision(DENEGADO, "No se ha superado la prueba de vida", ev.motion_reason, checks=checks)

    if m_face > 0 and ev.face_min == ev.face_min and ev.face_min < t_face - cfg.cara.caida_maxima:
        checks[0] = Check("Cara", FALLO, "la cara ha cambiado durante el reto")
        return Decision(DENEGADO, "La cara no ha sido la misma durante todo el reto", checks=checks)

    # --- Modo degradado: solo cara ------------------------------------------------------------
    if not ev.voice_available:
        checks.append(Check("Voz", NO_APLICA, "sin micrófono o desactivada"))
        needed = margin(t_face + cfg.fusion.margen_solo_cara, t_face)
        if m_face >= needed:
            return Decision(CONCEDIDO_LIMITADO, "Identidad comprobada solo con la cara",
                            "Acceso limitado: para el acceso completo verifica también la voz",
                            _confidence(m_face), m_face, checks)
        if ev.face_quality_issue:
            return Decision(REPETIR, "La cara no basta por sí sola", ev.face_quality_issue, checks=checks)
        return Decision(DENEGADO, "La cara no coincide lo suficiente para entrar sin voz", checks=checks)

    # --- Frase ---------------------------------------------------------------------------------
    noisy = ev.snr == ev.snr and ev.snr < cfg.fusion.snr_baja
    if ev.voiced_s < cfg.voz.voz_minima_s:
        checks.append(Check("Frase", FALLO, "no se ha oído la frase"))
        return Decision(REPETIR, "No se ha oído la frase",
                        "Lee la frase en voz alta, cerca del micrófono", checks=checks)
    said_ok = ev.wer == ev.wer and ev.wer <= cfg.voz.wer_maximo
    checks.append(Check("Frase", OK if said_ok else FALLO,
                        f"{100 * ev.wer:.0f} % de palabras distintas" if ev.wer == ev.wer else "sin transcripción"))
    if not said_ok:
        if noisy:
            return Decision(REPETIR, "No se ha entendido la frase por el ruido",
                            "Busca un sitio más tranquilo o acércate al micrófono", checks=checks)
        return Decision(DENEGADO, "La frase dicha no es la que se pedía", checks=checks)

    # --- Sincronía labios-voz ----------------------------------------------------------------------
    lip_state = {"ok": OK, "fallo": FALLO, "no_concluyente": DUDA}.get(ev.lipsync, NO_APLICA)
    checks.append(Check("Boca y voz a la vez", lip_state, ev.lipsync_reason or
                        ("coinciden" if lip_state == OK else "")))
    if ev.lipsync == "fallo":
        return Decision(DENEGADO, "La voz no parece salir de la persona que está delante", checks=checks)

    # --- Identidad por voz y fusión ---------------------------------------------------------------
    m_voice = margin(ev.voice_score, t_voice)
    checks.append(Check("Voz", OK if m_voice > 0 else FALLO,
                        f"similitud {ev.voice_score:.2f} (umbral {t_voice:.2f})"))
    fused = cfg.fusion.peso_cara * m_face + cfg.fusion.peso_voz * m_voice

    if m_face > 0 and m_voice > 0:
        if ev.lipsync == "no_concluyente" and min(m_face, m_voice) < 0.05:
            return Decision(REPETIR, "Resultado al límite y sin poder comprobar la boca",
                            "Repite mirando a la cámara mientras lees", fused=fused, checks=checks)
        conf = _confidence(fused)
        if ev.lipsync == "no_concluyente" and conf == "alta":
            conf = "media"
        return Decision(CONCEDIDO, "Identidad y prueba de vida comprobadas", "", conf, fused, checks)

    if m_face > 0 and m_voice <= 0:
        if noisy:
            return Decision(REPETIR, "La voz no se ha podido comprobar por el ruido",
                            "Busca un sitio más tranquilo o acércate al micrófono", fused=fused, checks=checks)
        return Decision(DENEGADO, "La cara coincide pero la voz no", fused=fused, checks=checks)

    if m_face <= 0 and m_voice > 0:
        if ev.face_quality_issue:
            return Decision(REPETIR, "La cara no se ha podido comprobar bien", ev.face_quality_issue,
                            fused=fused, checks=checks)
        return Decision(DENEGADO, "La voz coincide pero la cara no", fused=fused, checks=checks)

    return Decision(DENEGADO, "Ni la cara ni la voz coinciden con el usuario", fused=fused, checks=checks)
