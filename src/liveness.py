"""Pruebas de vida (liveness). Solo numpy: se prueban con señales sintéticas.

Tres comprobaciones, cada una contra un ataque concreto:

1. Trayectoria. Un punto recorre posiciones aleatorias y el usuario lo sigue
   girando la cabeza. Una foto no se mueve y un vídeo grabado de antes no
   puede saber hacia dónde irá el punto. Se mide la correlación entre el giro
   de la cabeza y la posición del punto, tolerando el retardo de reacción, y si
   en cada tramo la cabeza fue hacia el lado correcto.
2. Parpadeos (reto alternativo, pensado para quien no puede girar el cuello).
   Se pide un número aleatorio de parpadeos.
3. Sincronía labios-voz. Mientras suena la voz, la boca tiene que estar más
   abierta que en los silencios. Si la voz sale de un altavoz y la cara no
   habla, no se cumple.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from audio_utils import envelope
from metrics import pearson

# Zona de la pantalla por la que se mueve el punto (coordenadas normalizadas)
X_RANGE = (0.12, 0.88)
Y_RANGE = (0.18, 0.82)


# --- 1. Trayectoria -----------------------------------------------------------------
@dataclass
class Trajectory:
    points: np.ndarray            # (n+1, 2): centro + n puntos aleatorios
    segment_s: float
    hold_s: float

    @property
    def duration(self):
        return self.hold_s + self.segment_s * (len(self.points) - 1)

    def position(self, t):
        """Posición del punto en el instante t (segundos desde el inicio).
        Entre puntos se usa smoothstep: arranca y frena suave, que es más fácil
        de seguir que un movimiento a velocidad constante."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.repeat(self.points[:1], len(t), axis=0).astype(np.float64)
        moving = t > self.hold_s
        u = (t[moving] - self.hold_s) / self.segment_s
        k = np.clip(np.floor(u).astype(int), 0, len(self.points) - 2)
        frac = np.clip(u - k, 0.0, 1.0)
        frac = frac * frac * (3 - 2 * frac)
        out[moving] = self.points[k] + (self.points[k + 1] - self.points[k]) * frac[:, None]
        return out

    def segments(self):
        """Lista de (t_inicio, t_fin, desplazamiento) de cada tramo."""
        return [(self.hold_s + i * self.segment_s, self.hold_s + (i + 1) * self.segment_s,
                 self.points[i + 1] - self.points[i]) for i in range(len(self.points) - 1)]


def generate_trajectory(n_points, segment_s, hold_s, rng=None, min_step=0.28, max_tries=200):
    """Centro y n puntos aleatorios. Cada salto mide al menos min_step y, en
    conjunto, el recorrido varía en los dos ejes (si no, la correlación en el
    eje quieto no significaría nada)."""
    rng = rng or np.random.default_rng()
    for _ in range(max_tries):
        pts = [np.array([0.5, 0.5])]
        while len(pts) < n_points + 1:
            cand = np.array([rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)])
            if np.linalg.norm(cand - pts[-1]) >= min_step:
                pts.append(cand)
        pts = np.array(pts)
        if pts[:, 0].std() > 0.12 and pts[:, 1].std() > 0.10:
            return Trajectory(pts, segment_s, hold_s)
    return Trajectory(pts, segment_s, hold_s)


@dataclass
class TrajectoryResult:
    passed: bool
    correlation: float
    corr_x: float
    corr_y: float
    lag_s: float
    segments_ok: int
    segments_total: int
    movement: float
    coverage: float
    reason: str = ""


def _clean(times, hx, hy):
    times, hx, hy = (np.asarray(a, dtype=np.float64) for a in (times, hx, hy))
    ok = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(times)
    return times[ok], hx[ok], hy[ok], float(ok.mean()) if len(ok) else 0.0


def _value_near(times, values, t, half_window=0.15):
    sel = np.abs(times - t) <= half_window
    return float(np.median(values[sel])) if sel.any() else np.nan


def score_trajectory(times, head_x, head_y, traj, cfg):
    """times: segundos desde el inicio del reto (uno por frame).
    head_x, head_y: giro de la cabeza (NaN en los frames sin cara).
    cfg: sección [vivacidad] de la configuración."""
    t, hx, hy, coverage = _clean(times, head_x, head_y)
    moving = t >= traj.hold_s * 0.5
    t, hx, hy = t[moving], hx[moving], hy[moving]
    empty = TrajectoryResult(False, 0.0, 0.0, 0.0, 0.0, 0, len(traj.points) - 1, 0.0, coverage)
    if coverage < cfg.cobertura_minima or len(t) < 10:
        empty.reason = "No se ha visto bien la cara durante el reto"
        return empty

    movement = float(np.hypot(hx.std(), hy.std()))
    best = (-2.0, 0.0, 0.0, 0.0)
    for lag in np.arange(0.0, cfg.retardo_maximo_s + 1e-9, 0.05):
        target = traj.position(t - lag)
        rx, ry = pearson(hx, target[:, 0]), pearson(hy, target[:, 1])
        r = (rx + ry) / 2
        if r > best[0]:
            best = (r, rx, ry, float(lag))
    r, rx, ry, lag = best

    # ¿En cada tramo la cabeza fue hacia donde fue el punto? Se compara la
    # dirección con cada eje escalado por su desviación típica, porque el giro
    # horizontal y el vertical tienen amplitudes muy distintas.
    sx, sy = max(hx.std(), 1e-6), max(hy.std(), 1e-6)
    tgt_all = traj.position(np.linspace(0, traj.duration, 200))
    tsx, tsy = max(tgt_all[:, 0].std(), 1e-6), max(tgt_all[:, 1].std(), 1e-6)
    seg_ok = 0
    segs = traj.segments()
    for t0, t1, disp in segs:
        a = np.array([_value_near(t, hx, t0 + lag), _value_near(t, hy, t0 + lag)])
        b = np.array([_value_near(t, hx, t1 + lag), _value_near(t, hy, t1 + lag)])
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        head_d = np.array([(b[0] - a[0]) / sx, (b[1] - a[1]) / sy])
        tgt_d = np.array([disp[0] / tsx, disp[1] / tsy])
        denom = np.linalg.norm(head_d) * np.linalg.norm(tgt_d)
        if denom > 1e-9 and head_d @ tgt_d / denom > 0.5:
            seg_ok += 1

    res = TrajectoryResult(False, float(r), float(rx), float(ry), lag, seg_ok, len(segs),
                           movement, coverage)
    if movement < cfg.movimiento_minimo:
        res.reason = "La cabeza casi no se ha movido"
    elif r < cfg.correlacion_minima or min(rx, ry) < cfg.correlacion_eje_minima:
        res.reason = "El giro de la cabeza no ha seguido al punto"
    elif seg_ok < math.ceil(cfg.segmentos_minimos * len(segs) - 1e-9):
        res.reason = "En varios tramos la cabeza fue en otra dirección"
    else:
        res.passed = True
    return res


# --- 2. Parpadeos ------------------------------------------------------------------
def count_blinks(times, scores, closed=0.5, opened=0.3, min_gap_s=0.12):
    """Cuenta parpadeos con histéresis: cuenta al cerrar (score > closed) y
    solo vuelve a contar tras abrir (score < opened). Igual que la pinza de la
    práctica 3, así el ruido alrededor de un único umbral no da dobles."""
    count, is_closed, last = 0, False, -1e9
    for t, s in zip(times, scores):
        if not np.isfinite(s):
            continue
        if not is_closed and s > closed and t - last >= min_gap_s:
            is_closed, last = True, t
            count += 1
        elif is_closed and s < opened:
            is_closed = False
    return count


@dataclass
class BlinkResult:
    passed: bool
    target: int
    count: int
    coverage: float
    reason: str = ""


def score_blinks(times, scores, target, cfg):
    scores = np.asarray(scores, dtype=np.float64)
    coverage = float(np.isfinite(scores).mean()) if len(scores) else 0.0
    count = count_blinks(times, scores, cfg.parpadeo_cerrado, cfg.parpadeo_abierto)
    res = BlinkResult(False, target, count, coverage)
    if coverage < cfg.cobertura_minima:
        res.reason = "No se ha visto bien la cara durante el reto"
    elif count != target:
        res.reason = f"Se han contado {count} parpadeos y se pedían {target}"
    else:
        res.passed = True
    return res


# --- 3. Sincronía labios-voz ------------------------------------------------------------
@dataclass
class LipSyncResult:
    status: str                  # "ok", "fallo" o "no_concluyente"
    score: float                 # AUC: probabilidad de que la boca esté más abierta con voz que sin ella
    corr: float                  # correlación boca-energía (solo informativa)
    frames: int
    reason: str = ""
    extra: dict = field(default_factory=dict)


def _smooth(x, n):
    if n <= 1 or len(x) < n:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


def auc(positive, negative):
    """Área bajo la curva ROC (Mann-Whitney): probabilidad de que un valor de
    'positive' supere a uno de 'negative'. Los empates cuentan medio."""
    p, n = np.asarray(positive, dtype=float), np.asarray(negative, dtype=float)
    if not len(p) or not len(n):
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def lip_sync_score(frame_times, mouth, audio, sr, audio_t0, cfg):
    """frame_times: instante de cada frame (mismo reloj que audio_t0).
    mouth: apertura de la mandíbula por frame (NaN sin cara).
    audio_t0: instante del reloj en que empieza el audio.

    Primero se intentó correlacionar la apertura de la boca con la energía del
    audio buscando el mejor retardo, pero el habla tiene un ritmo casi regular
    de sílabas y, con una búsqueda de ±0,2 s, hasta una boca que se abre justo
    en las pausas salía correlacionada (tests/test_liveness.py). Por eso se usa
    una medida más gruesa pero más difícil de engañar con el ritmo: con voz, la
    boca debe estar más abierta que sin voz. Los silencios del principio y del
    final de la grabación son los frames "sin voz"."""
    frame_times = np.asarray(frame_times, dtype=np.float64)
    mouth = np.asarray(mouth, dtype=np.float64)
    ok = np.isfinite(mouth) & np.isfinite(frame_times)
    ft, mo = frame_times[ok] - cfg.sincronia_desfase_s, mouth[ok]

    env, env_t = envelope(audio, sr)
    env = _smooth(env, 5)
    env_t = env_t + audio_t0
    inside = (ft >= env_t[0]) & (ft <= env_t[-1])
    ft, mo = ft[inside], mo[inside]
    if len(ft) < 15:
        return LipSyncResult("no_concluyente", 0.5, 0.0, len(ft), "Pocos frames con la cara durante la frase")

    env_db = 20 * np.log10(np.interp(ft, env_t, env) + 1e-9)
    voiced = env_db > env_db.max() - 25.0
    n_v, n_u = int(voiced.sum()), int((~voiced).sum())
    corr = pearson(mo, np.interp(ft, env_t, env))
    if n_v < 8 or n_u < 6:
        return LipSyncResult("no_concluyente", 0.5, corr, len(ft),
                             "Faltan tramos con y sin voz para comparar la boca", {"con_voz": n_v, "sin_voz": n_u})
    # Boca quieta: se mira la amplitud (percentil 90 menos 10) y no la desviación típica,
    # porque el ruido de MediaPipe hace que una boca cerrada nunca dé exactamente 0.
    spread = float(np.percentile(mo, 90) - np.percentile(mo, 10))
    if spread < cfg.sincronia_movimiento_minimo:
        return LipSyncResult("fallo", 0.5, corr, len(ft), "La boca no se mueve mientras suena la voz",
                             {"amplitud": spread})

    score = auc(mo[voiced], mo[~voiced])
    extra = {"con_voz": n_v, "sin_voz": n_u}
    if score >= cfg.sincronia_minima:
        return LipSyncResult("ok", score, corr, len(ft), "", extra)
    if score < cfg.sincronia_fallo:
        return LipSyncResult("fallo", score, corr, len(ft), "El movimiento de la boca no coincide con la voz", extra)
    return LipSyncResult("no_concluyente", score, corr, len(ft), "Sincronía dudosa entre boca y voz", extra)
