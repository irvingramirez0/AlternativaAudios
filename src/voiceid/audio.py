"""Lectura y preproceso de audio. Toda salida es float32 mono 16 kHz."""

import wave
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
MIN_UTIL_SECONDS = 0.5


class AudioError(Exception):
    """Error genérico de audio."""


class NoSpeechError(AudioError):
    """El audio no contiene voz detectable."""


class AudioTooShortError(AudioError):
    """El audio útil es demasiado corto para extraer un embedding."""


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            canales = w.getnchannels()
            ancho = w.getsampwidth()
            crudo = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioError(f"No se pudo leer el WAV {path}: {exc}") from exc

    if ancho != 2:
        raise AudioError(
            f"Se esperaba PCM de 16 bits y se encontró {ancho * 8} bits en {path}. "
            "Convierta el archivo a 16 bits mono."
        )

    datos = np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0
    if canales > 1:
        datos = datos.reshape(-1, canales).mean(axis=1)
    return datos, sr


def to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return wav.astype(np.float32, copy=False)
    g = gcd(int(sr), TARGET_SR)
    return resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)


def trim_silence(wav, sr=TARGET_SR, rel_threshold=0.05, margin_ms=100, frame_ms=25):
    cuadro = max(1, int(sr * frame_ms / 1000))
    n = len(wav) // cuadro
    if n < 1:
        raise AudioTooShortError("El audio es más corto que una ventana de análisis.")
    energia = np.sqrt((wav[: n * cuadro].reshape(n, cuadro) ** 2).mean(axis=1))
    pico = float(energia.max())
    if pico <= 1e-6:
        raise NoSpeechError("El audio no tiene voz detectable (energía nula).")
    activos = np.flatnonzero(energia > pico * rel_threshold)
    if len(activos) == 0:
        raise NoSpeechError("No se detectó voz por encima del umbral.")
    margen = max(1, int(margin_ms / frame_ms))
    inicio = max(0, activos[0] - margen) * cuadro
    fin = min(n, activos[-1] + 1 + margen) * cuadro
    return wav[inicio:fin]


def normalize_peak(wav, target_dbfs=-1.0):
    pico = float(np.abs(wav).max()) if len(wav) else 0.0
    if pico <= 1e-6:
        raise NoSpeechError("El audio no tiene señal para normalizar.")
    return (wav * (10 ** (target_dbfs / 20.0) / pico)).astype(np.float32)


def _validate_length(wav: np.ndarray, sr: int) -> None:
    if len(wav) / sr < MIN_UTIL_SECONDS:
        raise AudioTooShortError(
            f"El audio útil dura {len(wav) / sr:.2f} s; se requieren al menos "
            f"{MIN_UTIL_SECONDS} s."
        )


def preprocess_file(path: str | Path) -> np.ndarray:
    """Lee, remuestrea, recorta silencios y normaliza. Salida lista para un embedder."""
    wav, sr = read_wav(path)
    wav = to_mono_16k(wav, sr)
    _validate_length(wav, TARGET_SR)
    wav = trim_silence(wav)
    _validate_length(wav, TARGET_SR)
    return normalize_peak(wav)
