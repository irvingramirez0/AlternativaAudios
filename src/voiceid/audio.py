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


def _diagnosticar_formato(path: Path, crudo: bytes) -> str:
    """Explica al usuario qué formato llegó y qué hacer, en vez de un error opaco."""
    firma = crudo[:12]
    if firma[:4] == b"RIFF":
        return ""
    if firma[:4] == b"\x1aE\xdf\xa3":
        formato = "WebM/Matroska (lo que produce MediaRecorder en el navegador)"
    elif firma[:3] == b"ID3" or firma[:2] in (b"\xff\xfb", b"\xff\xf3"):
        formato = "MP3"
    elif firma[:4] == b"OggS":
        formato = "Ogg/Opus"
    elif firma[:4] == b"fLaC":
        formato = "FLAC"
    elif firma[:4] == b"\x00\x00\x00" and len(crudo) > 8:
        formato = "MP4/M4A"
    elif not crudo:
        formato = "archivo vacío"
    else:
        formato = "formato desconocido"
    return (
        f"El archivo {Path(path).name} no es WAV PCM ({formato}). "
        "Conviértalo a WAV de 16 bits o grabe desde la página, que ya genera WAV."
    )


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            canales = w.getnchannels()
            ancho = w.getsampwidth()
            crudo = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        try:
            with open(path, "rb") as f:
                cabecera = f.read(12)
            detalle = _diagnosticar_formato(path, cabecera)
        except OSError:
            detalle = ""
        raise AudioError(detalle or f"No se pudo leer el WAV {path}: {exc}") from exc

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
