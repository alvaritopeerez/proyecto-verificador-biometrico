"""Utilidades de audio sobre arrays de numpy (float32 mono en [-1, 1]).

trim_silence, snr_estimate y la energía por tramas vienen de la práctica 5
(audio.py). Aquí no se lee ni se escribe ningún archivo: el audio llega del
micrófono y no se guarda en disco (ver memoria, datos y ética).
"""
import numpy as np


def frame_energy(data, sr, frame_ms=20, hop_ms=None):
    """Energía media de cada trama. Con hop_ms se solapan las tramas."""
    n = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * (hop_ms or frame_ms) / 1000))
    data = np.asarray(data, dtype=np.float32)
    if len(data) < n:
        return np.array([float(np.mean(data ** 2)) + 1e-12 if len(data) else 1e-12]), hop
    starts = np.arange(0, len(data) - n + 1, hop)
    idx = starts[:, None] + np.arange(n)[None, :]
    return (data[idx] ** 2).mean(axis=1) + 1e-12, hop


def trim_silence(data, sr, top_db=35.0, margin_s=0.15):
    """Recorta el silencio del principio y del final (no el de en medio).
    Devuelve (audio recortado, índice de inicio)."""
    energy, n = frame_energy(data, sr)
    db = 10 * np.log10(energy / energy.max())
    voiced = np.where(db > -top_db)[0]
    if len(voiced) == 0:
        return data, 0
    margin = int(margin_s * sr)
    start = max(0, voiced[0] * n - margin)
    end = min(len(data), (voiced[-1] + 1) * n + margin)
    return data[start:end], start


def snr_estimate(data, sr):
    """SNR aproximada en dB: tramas fuertes (percentil 90, voz) frente a
    débiles (percentil 10, fondo). Distingue bien una grabación limpia de una
    ruidosa, aunque no es una medida exacta."""
    energy, _ = frame_energy(data, sr)
    return float(10 * np.log10(np.percentile(energy, 90) / np.percentile(energy, 10)))


def voiced_seconds(data, sr, top_db=30.0):
    """Segundos de tramas con voz (a menos de top_db de la trama más fuerte)."""
    energy, hop = frame_energy(data, sr)
    db = 10 * np.log10(energy / energy.max())
    return float(np.sum(db > -top_db) * hop / sr)


def rms_level_db(data):
    """Nivel RMS en dBFS, para el medidor de la interfaz."""
    if len(data) == 0:
        return -100.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(data, dtype=np.float64))) + 1e-9))


def envelope(data, sr, frame_ms=25, hop_ms=10):
    """Envolvente de energía (RMS por tramas) y el instante central de cada
    trama en segundos. Es lo que se compara con la apertura de la boca."""
    energy, hop = frame_energy(data, sr, frame_ms, hop_ms)
    times = (np.arange(len(energy)) * hop + int(sr * frame_ms / 1000) / 2) / sr
    return np.sqrt(energy), times


def resample(data, sr_in, sr_out):
    """Interpolación lineal. Para pasar 48 kHz o 44,1 kHz a 16 kHz en voz es
    suficiente y no obliga a cargar torchaudio solo para esto."""
    if sr_in == sr_out:
        return np.asarray(data, dtype=np.float32)
    n_out = int(round(len(data) * sr_out / sr_in))
    x_old = np.arange(len(data)) / sr_in
    x_new = np.arange(n_out) / sr_out
    return np.interp(x_new, x_old, data).astype(np.float32)

