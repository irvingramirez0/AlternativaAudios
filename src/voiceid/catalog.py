"""Fuente única de verdad de participantes y frases del dataset."""

from dataclasses import dataclass

from voiceid.textnorm import normalize_text


class UnknownSpeakerError(Exception):
    """El hablante declarado no existe o no está enrolado."""


@dataclass(frozen=True)
class Participant:
    folder: str
    name: str
    group: str  # "principal" | "otro" | "externo"
    enrolled: bool
    aliases: tuple[str, ...] = ()


_INTERNOS = [
    ("ana", "Ana Paulina", "principal", ("ana", "paulina", "ana paulina")),
    ("andrea", "Andrea", "principal", ("andrea",)),
    ("bernardo", "Bernardo", "principal", ("bernardo",)),
    ("carlos", "Carlos", "principal", ("carlos",)),
    ("diego", "Diego", "principal", ("diego",)),
    ("francisco", "Francisco", "principal", ("francisco", "paco")),
    ("irving", "Irving", "principal", ("irving",)),
    ("armando", "José Gastelum", "principal", ("jose", "gastelum", "jose gastelum", "armando")),
    ("marco", "Marco", "principal", ("marco",)),
    ("alejandro", "Alejandro", "otro", ("alejandro",)),
    ("bruno", "Bruno", "otro", ("bruno",)),
    ("daniel", "Daniel", "otro", ("daniel",)),
    ("gabriel", "Gabriel", "otro", ("gabriel",)),
    ("joel", "Joel", "otro", ("joel",)),
    ("joseluis", "José Luis", "otro", ("jose luis", "joseluis")),
    ("juan", "Juan Pablo", "otro", ("juan", "pablo", "juan pablo")),
    ("lanna", "Lanna", "otro", ("lanna",)),
]

_EXTERNOS = [
    ("angel", "Ángel"), ("bambi", "Bambi"), ("dadinirth", "Jesús Dadinirth"),
    ("edgarabraham", "Edgar"), ("emir", "Emir"), ("javier", "Javier"),
    ("jeylen", "Jeylen"), ("josecarlos", "José Carlos"),
    ("julioalejandro", "Julio"), ("kareli", "Kareli"), ("kitzia", "Kitzia"),
    ("oscar", "Óscar"), ("said", "Said"),
]

PARTICIPANTS: dict[str, Participant] = {}
for _f, _n, _g, _a in _INTERNOS:
    PARTICIPANTS[_f] = Participant(_f, _n, _g, True, tuple(_a))
for _f, _n in _EXTERNOS:
    PARTICIPANTS[_f] = Participant(_f, _n, "externo", False, (normalize_text(_n),))


def enrolled_participants() -> list[Participant]:
    return [p for p in PARTICIPANTS.values() if p.enrolled]


def resolve_participant(name: str) -> Participant | None:
    """Resuelve por carpeta, nombre visible o alias, sin acentos ni mayúsculas."""
    key = normalize_text(name)
    if key in PARTICIPANTS:
        return PARTICIPANTS[key]
    for p in PARTICIPANTS.values():
        if normalize_text(p.name) == key:
            return p
        if any(normalize_text(a) == key for a in p.aliases):
            return p
    return None


@dataclass(frozen=True)
class Phrase:
    id: int
    template: str
    instruction: str


PHRASES: list[Phrase] = [
    Phrase(1, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "velocidad normal"),
    Phrase(2, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "un poco mas rapido"),
    Phrase(3, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "un poco mas lento"),
    Phrase(4, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "tono firme y seguro"),
    Phrase(5, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "tono relajado y natural"),
    Phrase(6, "el veloz murcielago hindu comia feliz cardillo y kiwi en el parque", "velocidad normal"),
    Phrase(7, "el pinguino wenceslao hizo varios kilometros bajo la lluvia intensa de la tarde", "velocidad normal"),
    Phrase(8, "jovenes zapateros mezclaban whisky con agua en el almacen de la fabrica", "velocidad normal"),
    Phrase(9, "la arquitectura de redes neuronales optimiza el procesamiento de senales de audio", "velocidad normal"),
    Phrase(10, "la convergencia de la inteligencia artificial transforma la comunicacion digital", "velocidad normal"),
    Phrase(11, "¿que hiciste durante el fin de semana pasado?", "respuesta espontanea"),
    Phrase(12, "¿que actividades te gusta hacer en tus tiempos libres?", "respuesta espontanea"),
    Phrase(13, "¿puedes contarme brevemente a que te dedicas o que estas estudiando?", "respuesta espontanea"),
    Phrase(14, "conte del uno al diez de forma clara y pausada", "velocidad lenta"),
    Phrase(15, "menciona tres ciudades del mundo que te gustaria visitar y por que", "habla espontanea"),
]


def phrase_text(phrase_id: int, participant: Participant) -> str:
    """Devuelve el texto canónico normalizado de una frase para un participante."""
    for p in PHRASES:
        if p.id == phrase_id:
            return p.template.replace("[nombre]", normalize_text(participant.name))
    raise ValueError(f"Frase {phrase_id} no existe")
