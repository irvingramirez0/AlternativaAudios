import pytest
from voiceid.catalog import (
    PARTICIPANTS, PHRASES, enrolled_participants, resolve_participant, phrase_text,
)


def test_hay_17_internos_enrolados():
    assert len(enrolled_participants()) == 17


def test_hay_13_externos_no_enrolados():
    externos = [p for p in PARTICIPANTS.values() if p.group == "externo"]
    assert len(externos) == 13
    assert all(not p.enrolled for p in externos)


def test_hay_15_frases():
    assert len(PHRASES) == 15
    assert [p.id for p in PHRASES] == list(range(1, 16))


def test_armando_es_jose_gastelum():
    p = PARTICIPANTS["armando"]
    assert p.name == "José Gastelum"
    assert p.enrolled
    assert "gastelum" in p.aliases


def test_resolver_por_carpeta_nombre_y_alias():
    assert resolve_participant("ana").folder == "ana"
    assert resolve_participant("Ana Paulina").folder == "ana"
    assert resolve_participant("paulina").folder == "ana"
    assert resolve_participant("José Gastelum").folder == "armando"
    assert resolve_participant("gastelum").folder == "armando"


def test_resolver_ignora_acentos_y_mayusculas():
    assert resolve_participant("ÓSCAR").folder == "oscar"
    assert resolve_participant("angel").folder == "angel"


def test_resolver_nombre_desconocido_devuelve_none():
    assert resolve_participant("Pepito") is None


def test_frase_1_resuelve_el_nombre():
    ana = PARTICIPANTS["ana"]
    assert phrase_text(1, ana) == (
        "yo soy ana paulina y mi voz es mi clave de acceso al sistema"
    )


def test_frase_6_no_tiene_plantilla_de_nombre():
    ana = PARTICIPANTS["ana"]
    assert "[nombre]" not in phrase_text(6, ana)
    assert phrase_text(6, ana).startswith("el veloz murcielago")
