"""Coincidencia entre la frase declarada y la transcrita por el ASR.

Dos modos:
- `match_phrase(transcript, quien, phrase_id)`: contra UNA frase concreta.
- `match_any_phrase(transcript, quien)`: contra las 15 frases del dataset más la
  versión mínima "Yo soy <nombre>", eligiendo la de mayor similitud.
"""

from dataclasses import dataclass
from difflib import SequenceMatcher

from voiceid.catalog import PHRASES, Participant, phrase_text
from voiceid.textnorm import digits_to_words, normalize_text

PHRASE_SIMILARITY_THRESHOLD = 0.80
NAME_PRESENCE_THRESHOLD = 0.65

# Identificador de la frase mínima. Se guarda como texto porque se mezcla con
# los ids numéricos 1..15 del catálogo del dataset.
PHRASE_MINIMA = "minima"

# Solo las frases 1-5 llevan el nombre del hablante en la plantilla. Para las
# demás, exigir el nombre en la transcripción sería imposible.
_IDS_CON_NOMBRE = frozenset(range(1, 6))


@dataclass
class PhraseResult:
    ok: bool
    similarity: float
    name_present: bool
    expected: str
    actual: str
    phrase_id: object = None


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


def _texto_esperado(declared: Participant, phrase_id) -> tuple[list[str], bool]:
    """Devuelve (textos canónicos aceptables, si la frase exige el nombre presente)."""
    if phrase_id == PHRASE_MINIMA:
        # Para la frase corta se acepta tanto el nombre completo como el alias
        # corto: quien dice "Yo soy Ana" no dice "Yo soy Ana Paulina", y comparar
        # contra el nombre completo da 0.71 de similitud y la rechazaría.
        formas = {_normalizar(f"yo soy {declared.name}")}
        formas |= {_normalizar(f"yo soy {a}") for a in declared.aliases}
        return sorted(formas), True
    return [_normalizar(phrase_text(phrase_id, declared))], phrase_id in _IDS_CON_NOMBRE


def match_phrase(
    transcript: str,
    declared: Participant,
    phrase_id=1,
    name_threshold: float = NAME_PRESENCE_THRESHOLD,
    similarity_threshold: float = PHRASE_SIMILARITY_THRESHOLD,
) -> PhraseResult:
    esperados, exige_nombre = _texto_esperado(declared, phrase_id)
    real = _normalizar(transcript)

    if not real:
        return PhraseResult(False, 0.0, False, esperados[0], "", phrase_id)

    similitud = max(SequenceMatcher(None, e, real).ratio() for e in esperados)
    esperado_ganador = max(
        esperados, key=lambda e: SequenceMatcher(None, e, real).ratio())
    presente = _nombre_presente(real, declared)
    # Si la frase no lleva el nombre en su plantilla, la condición del nombre
    # se cumple por construcción; exigirla sería imposible de satisfacer.
    nombre_ok = presente if exige_nombre else True
    return PhraseResult(
        ok=(similitud >= similarity_threshold and nombre_ok),
        similarity=round(similitud, 4),
        name_present=presente,
        expected=esperado_ganador,
        actual=real,
        phrase_id=phrase_id,
    )


def texto_minimo(declared: Participant) -> str:
    """La frase mínima con el nombre más corto disponible, sin acentos."""
    formas = sorted(declared.aliases, key=len) if declared.aliases else []
    nombre = formas[0] if formas else normalize_text(declared.name)
    return f"Yo soy {nombre.capitalize()}"


def match_any_phrase(
    transcript: str,
    declared: Participant,
    extra: tuple = (PHRASE_MINIMA,),
    similarity_threshold: float = PHRASE_SIMILARITY_THRESHOLD,
) -> PhraseResult:
    """Elige, entre la frase mínima y las 15 del dataset, la de mayor similitud.

    No basta con devolver la primera que pase el umbral: si la persona dijo el
    pangrama 10, hay que reportar el 10 y no el 6. La rama de contenido se usa
    para el registro y la explicación, así que la frase elegida importa.
    """
    real = _normalizar(transcript)
    if not real:
        return PhraseResult(False, 0.0, False, "", "", None)

    candidatos = list(extra) + [p.id for p in PHRASES]
    mejor = None
    for pid in candidatos:
        r = match_phrase(transcript, declared, phrase_id=pid,
                         similarity_threshold=similarity_threshold)
        if mejor is None or r.similarity > mejor.similarity:
            mejor = r

    if mejor is None:
        return PhraseResult(False, 0.0, False, "", real, None)
    return mejor
