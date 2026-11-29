"""Coincidencia entre la frase declarada y la transcrita por el ASR."""

from dataclasses import dataclass
from difflib import SequenceMatcher

from voiceid.catalog import Participant, phrase_text
from voiceid.textnorm import digits_to_words, normalize_text

PHRASE_SIMILARITY_THRESHOLD = 0.80
NAME_PRESENCE_THRESHOLD = 0.65


@dataclass
class PhraseResult:
    ok: bool
    similarity: float
    name_present: bool
    expected: str
    actual: str


def _normalizar(s: str) -> str:
    return digits_to_words(normalize_text(s))


def _nombre_presente(transcripcion: str, declared: Participant) -> bool:
    """Busca el nombre o cualquiera de sus alias dentro de la transcripción."""
    candidatos = {_normalizar(declared.name), _normalizar(declared.folder)}
    candidatos |= {_normalizar(a) for a in declared.aliases}
    palabras = transcripcion.split()
    for cand in candidatos:
        if not cand:
            continue
        if cand in transcripcion:
            return True
        # Tolerancia a errores de transcripción en nombres cortos.
        n_pal = len(cand.split())
        for i in range(len(palabras) - n_pal + 1):
            trozo = " ".join(palabras[i : i + n_pal])
            if SequenceMatcher(None, cand, trozo).ratio() >= NAME_PRESENCE_THRESHOLD:
                return True
    return False


def match_phrase(
    transcript: str,
    declared: Participant,
    phrase_id: int = 1,
    name_threshold: float = NAME_PRESENCE_THRESHOLD,
    similarity_threshold: float = PHRASE_SIMILARITY_THRESHOLD,
) -> PhraseResult:
    esperado = _normalizar(phrase_text(phrase_id, declared))
    real = _normalizar(transcript)

    if not real:
        return PhraseResult(False, 0.0, False, esperado, "")

    similitud = SequenceMatcher(None, esperado, real).ratio()
    presente = _nombre_presente(real, declared)
    return PhraseResult(
        ok=(similitud >= similarity_threshold and presente),
        similarity=round(similitud, 4),
        name_present=presente,
        expected=esperado,
        actual=real,
    )
