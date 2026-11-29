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
# Para aceptar un nombre como variante se exige más que para detectarlo: si 0.65
# bastara, "joseluis" pasaría por "joel" y "lanna" por "ana".
NAME_VARIANT_THRESHOLD = 0.70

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


def _es_variante_del_nombre(candidato: str, declared: Participant) -> bool:
    """¿`candidato` es el mismo nombre, un alias suyo, o un error de ASR razonable?

    Distinguir un error de transcripción de una persona distinta es el punto
    delicado. Medido sobre el dataset: "irmin" (así transcribió Whisper "Irving")
    se parece a "irving" menos de lo que "ana" se parece a "lanna", que son dos
    personas distintas. Por eso la similitud sola no sirve como criterio.

    Regla:
      1. Coincidencia con el nombre, la carpeta o un alias declarado → sí.
      2. Una forma contenida en la otra ("ana" dentro de "ana paulina") → sí.
      3. Con la misma letra inicial y similitud >= 0.70 → sí (error de ASR).
      4. Cualquier otra cosa → no.
    """
    if not candidato:
        return False

    conocidos = {_normalizar(declared.name), _normalizar(declared.folder)}
    conocidos |= {_normalizar(a) for a in declared.aliases}
    if candidato in conocidos:
        return True

    palabras = candidato.split()
    for conocido in conocidos:
        if not conocido:
            continue
        if conocido in palabras or candidato in conocido.split():
            return True

    # Contención: "ana" frente a "ana paulina". Exige que empiecen igual, o
    # "ana" quedaría contenida en "lanna", que es una persona distinta.
    for conocido in conocidos:
        if not conocido or conocido[0] != candidato[0]:
            continue
        if conocido in candidato or candidato in conocido:
            if SequenceMatcher(None, conocido, candidato).ratio() >= NAME_VARIANT_THRESHOLD:
                return True

    # Posible error de Whisper: misma inicial y parecido suficiente.
    if candidato[0] == _normalizar(declared.name)[:1]:
        for conocido in conocidos:
            if not conocido:
                continue
            if (conocido[0] == candidato[0]
                    and SequenceMatcher(None, conocido, candidato).ratio()
                    >= NAME_VARIANT_THRESHOLD):
                return True
    return False


def _nombre_presente(transcripcion: str, declared: Participant) -> bool:
    """Busca el nombre, sus alias, o un error de ASR aceptable dentro del texto."""
    if not transcripcion:
        return False
    palabras = transcripcion.split()

    # Ventanas de 1 a 3 palabras: los nombres tienen como mucho tres.
    for tam in (1, 2, 3):
        for i in range(len(palabras) - tam + 1):
            trozo = " ".join(palabras[i:i + tam])
            if _es_variante_del_nombre(trozo, declared):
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
