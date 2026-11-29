"""Transcripción de audio con faster-whisper."""

from pathlib import Path

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.textnorm import normalize_text


class AsrNotAvailableError(Exception):
    """El modelo de ASR no está disponible."""


class Transcriber:
    def __init__(self, model_size: str = "small", device: str = "cpu",
                 compute_type: str = "int8", beam_size: int = 5):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AsrNotAvailableError(
                "Falta faster-whisper. Instale con: uv pip install -e '.[models]'"
            ) from exc
        try:
            self.model = WhisperModel(model_size, device=device,
                                      compute_type=compute_type)
        except Exception as exc:
            raise AsrNotAvailableError(
                f"No se pudo cargar Whisper '{model_size}': {exc}"
            ) from exc
        self.beam_size = beam_size

    def transcribe(self, audio: str | Path | np.ndarray) -> str:
        if self.model is None:
            raise AsrNotAvailableError("Transcriber sin modelo cargado.")

        if isinstance(audio, np.ndarray):
            wav = np.asarray(audio, dtype=np.float32)
            if len(wav) == 0:
                raise AsrNotAvailableError("Audio vacío para transcribir.")
        else:
            try:
                wav = preprocess_file(audio)
            except Exception as exc:
                raise AsrNotAvailableError(f"No se pudo leer el audio: {exc}") from exc

        segmentos, _ = self.model.transcribe(
            wav, language="es", beam_size=self.beam_size, vad_filter=False,
        )
        texto = " ".join(seg.text for seg in segmentos)
        return normalize_text(texto)


_CACHE: dict[tuple[str, str], Transcriber] = {}


def get_transcriber(model_size: str = "small", device: str = "cpu",
                    beam_size: int = 5) -> Transcriber:
    llave = (model_size, device)
    if llave not in _CACHE:
        _CACHE[llave] = Transcriber(model_size=model_size, device=device,
                                    beam_size=beam_size)
    return _CACHE[llave]
