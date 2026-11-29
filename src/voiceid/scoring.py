"""Comparación de embeddings por similitud coseno y ranking 1:N."""

from dataclasses import dataclass

import numpy as np

from voiceid.catalog import UnknownSpeakerError


@dataclass
class MatchResult:
    best_folder: str
    best_name: str
    similarity: float
    ranking: list[tuple[str, float]]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rank(
    embedding: np.ndarray,
    enrollment: dict[str, np.ndarray],
    names: dict[str, str],
) -> MatchResult:
    if not enrollment:
        raise UnknownSpeakerError(
            "No hay hablantes enrolados para este modelo. "
            "Ejecute scripts/enroll.py antes de verificar."
        )
    puntajes = [(folder, cosine(embedding, emb)) for folder, emb in enrollment.items()]
    puntajes.sort(key=lambda t: (-t[1], t[0]))
    mejor, score = puntajes[0]
    return MatchResult(
        best_folder=mejor,
        best_name=names.get(mejor, mejor),
        similarity=round(score, 6),
        ranking=[(f, round(s, 6)) for f, s in puntajes],
    )
