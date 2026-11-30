"""Comparación de embeddings: similitud coseno, ranking 1:N y escalas de puntuación.

Dos escalas para reportar lo mismo:

- `coseno`: el valor crudo. Umbral calibrado ~0.96. Es preciso pero ilegible:
  dos personas distintas ya se parecen 0.92 solo por ser voz humana.
- `sigmoide`: cuánto destaca el ganador sobre los otros 16 candidatos, llevado a
  [0, 1]. Umbral calibrado ~0.35. Misma decisión, número presentable.

Ambas eligen siempre el mismo ganador; solo cambia cómo se reporta.
"""

import math
from dataclasses import dataclass

import numpy as np

from voiceid.catalog import UnknownSpeakerError

ESCALA_COSENO = "coseno"
ESCALA_SIGMOIDE = "sigmoide"

# Centro de la sigmoide en unidades de desviación estándar sobre el cohorte.
# 2.0 significa: "destaca dos desviaciones sobre el resto de candidatos" -> 0.5.
CENTRO_SIGMOIDE = 2.0


@dataclass
class MatchResult:
    best_folder: str
    best_name: str
    similarity: float      # coseno crudo del ganador
    ranking: list[tuple[str, float]]


@dataclass
class Puntuacion:
    best_folder: str
    best_name: str
    score_raw: float       # coseno crudo del ganador
    score: float           # puntuación del ganador en la escala pedida
    escala: str
    z: float               # desviaciones del ganador sobre el cohorte
    ranking: list[tuple[str, float]]            # siempre en coseno crudo
    ranking_escala: list[tuple[str, float]]     # en la escala pedida


def escalas_disponibles() -> list[str]:
    return [ESCALA_COSENO, ESCALA_SIGMOIDE]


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


def puntaje_sigmoide(z: float) -> float:
    """Lleva una z a [0, 1] con 0.5 en el centro configurado."""
    if z < -50:
        return 0.0
    if z > 50:
        return 1.0
    return 1.0 / (1.0 + math.exp(-(z - CENTRO_SIGMOIDE)))


def puntuar(
    embedding: np.ndarray,
    enrollment: dict[str, np.ndarray],
    names: dict[str, str],
    escala: str = ESCALA_COSENO,
) -> Puntuacion:
    """Calcula el ranking y lo reporta en la escala pedida.

    La z se mide contra el *cohorte*: la media y desviación de los otros
    candidatos. Así el puntaje responde "cuánto destaca este frente al resto",
    que es lo que de verdad decide, en vez de un valor absoluto que depende de
    la escala interna del modelo.
    """
    if escala not in escalas_disponibles():
        raise ValueError(
            f"Escala '{escala}' no existe. Disponibles: "
            + ", ".join(escalas_disponibles())
        )

    resultado = rank(embedding, enrollment, names)
    mejor = resultado.best_folder
    crudo = resultado.ranking[0][1]
    resto = np.array([s for f, s in resultado.ranking if f != mejor], dtype=np.float64)

    if resto.size >= 1:
        mu = float(resto.mean())
        sd = float(resto.std())
        z = (crudo - mu) / sd if sd > 1e-9 else 0.0
    else:
        # Con un solo candidato no hay cohorte contra el que comparar.
        mu, sd, z = 0.0, 0.0, 0.0

    score = crudo if escala == ESCALA_COSENO else puntaje_sigmoide(z)

    # Cada candidato llevado a la escala pedida con la misma media y desviación
    # del cohorte. El ranking en coseno se conserva para trazabilidad.
    if escala == ESCALA_COSENO:
        ranking_escala = list(resultado.ranking)
    else:
        if sd > 1e-9:
            ranking_escala = [
                (f, round(puntaje_sigmoide((s - mu) / sd), 6))
                for f, s in resultado.ranking
            ]
        else:
            ranking_escala = [(f, 0.5) for f, _ in resultado.ranking]

    return Puntuacion(
        best_folder=mejor,
        best_name=resultado.best_name,
        score_raw=crudo,
        score=round(float(score), 6),
        escala=escala,
        z=round(float(z), 4),
        ranking=resultado.ranking,
        ranking_escala=ranking_escala,
    )
