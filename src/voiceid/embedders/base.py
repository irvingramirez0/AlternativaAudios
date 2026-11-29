"""Contrato único que cumplen todos los modelos de voz intercambiables."""

from typing import Protocol

import numpy as np


class EmbedderNotAvailableError(Exception):
    """El modelo pedido no existe o sus pesos no se pudieron cargar."""


class SpeakerEmbedder(Protocol):
    """Un modelo que convierte audio en un vector de identidad de voz."""

    name: str  # "xvector" | "ecapa"
    dim: int   # 512 | 192

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Recibe audio mono float32 en [-1, 1] a 16 kHz. Devuelve vector L2-normalizado."""
        ...
