"""Métricas: WER, coseno, centroides y tasas de error.

Reutilizado de la práctica 5 (metrics.py), con dos añadidos: percentiles de
latencia y la tasa de aceptación de ataques por tipo, que es lo que pide la
evaluación de un sistema antisuplantación. Solo numpy y biblioteca estándar.
"""
import re
import unicodedata

import numpy as np


# --- Texto ------------------------------------------------------------------------
def normalize_text(text):
    """Minúsculas, sin tildes ni signos de puntuación. Así no cuenta como error
    "está" frente a "esta" ni una coma de más: solo las palabras."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]|_", " ", text)
    return text.split()


def wer(reference, hypothesis):
    """Tasa de error de palabras con distancia de Levenshtein entre palabras.
    Puede ser mayor que 1 si el audio dice muchas palabras de más."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


# --- Embeddings ---------------------------------------------------------------------
def l2_normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def centroid(embeddings):
    """Modelo del usuario: media de los embeddings de alta, normalizados."""
    return l2_normalize(np.asarray(embeddings, dtype=np.float64)).mean(axis=0)


def pairwise_min_cosine(embeddings):
    """Similitud mínima entre cualquier par de muestras. Si es baja, en el
    registro se ha colado otra cara o una muestra mala."""
    e = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    if len(e) < 2:
        return 1.0
    sims = e @ e.T
    return float(sims[np.triu_indices(len(e), k=1)].min())


# --- Tasas de error --------------------------------------------------------------------
def error_rates(genuine, impostor, threshold):
    """Se acepta si puntuación > umbral.
    FRR: fracción de intentos legítimos rechazados. FAR: impostores aceptados."""
    genuine, impostor = np.asarray(genuine, dtype=float), np.asarray(impostor, dtype=float)
    frr = float(np.mean(genuine <= threshold)) if len(genuine) else float("nan")
    far = float(np.mean(impostor > threshold)) if len(impostor) else float("nan")
    return frr, far


def eer(genuine, impostor):
    """Tasa de error igual (FAR = FRR). Devuelve (eer, umbral)."""
    genuine, impostor = np.asarray(genuine, dtype=float), np.asarray(impostor, dtype=float)
    if not len(genuine) or not len(impostor):
        return float("nan"), float("nan")
    best = None
    for t in np.unique(np.concatenate([genuine, impostor])):
        frr, far = error_rates(genuine, impostor, t)
        gap = abs(frr - far)
        if best is None or gap < best[0]:
            best = (gap, (frr + far) / 2, float(t))
    return best[1], best[2]


def rate(flags):
    flags = np.asarray(flags, dtype=bool)
    return float(flags.mean()) if len(flags) else float("nan")


def percentiles(values, qs=(50, 90, 99)):
    values = np.asarray([v for v in values if v == v], dtype=float)   # fuera NaN
    if not len(values):
        return {q: float("nan") for q in qs}
    return {q: float(np.percentile(values, q)) for q in qs}


def pearson(a, b):
    """Correlación de Pearson; 0 si alguna serie es constante."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])
