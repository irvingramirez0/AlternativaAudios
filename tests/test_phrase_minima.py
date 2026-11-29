import pytest

from voiceid.catalog import PARTICIPANTS, PHRASES, phrase_text
from voiceid.phrase import match_phrase, match_any_phrase


ANA = PARTICIPANTS["ana"]
ARMANDO = PARTICIPANTS["armando"]


def test_acepta_la_frase_minima():
    """La frase principal es solo 'Yo soy <nombre>'."""
    r = match_phrase("Yo soy Ana", ANA, phrase_id="minima")
    assert r.ok


def test_acepta_la_frase_larga_del_dataset():
    r = match_phrase(
        "Yo soy Ana y mi voz es mi clave de acceso al sistema.", ANA, phrase_id=1)
    assert r.ok


def test_acepta_un_pangrama_del_bloque_2():
    r = match_phrase("El veloz murciélago hindú comía feliz cardillo y kiwi en el parque.",
                     ANA, phrase_id=6)
    assert r.ok


def test_rechaza_un_pangrama_distinto():
    r = match_phrase("El veloz murciélago hindú comía feliz cardillo y kiwi en el parque.",
                     ANA, phrase_id=7)
    assert not r.ok


def test_match_any_acepta_la_minima_sin_saber_cual_dijo():
    r = match_any_phrase("Yo soy Ana", ANA, extra=["minima"])
    assert r.ok
    assert r.phrase_id in ("minima", 1, 2, 3, 4, 5)


def test_match_any_identifica_cual_frase_se_dijo():
    r = match_any_phrase(
        "El pingüino Wenceslao hizo varios kilómetros bajo la lluvia intensa de la tarde.",
        ANA)
    assert r.ok
    assert r.phrase_id == 7


def test_match_any_rechaza_texto_ajeno():
    r = match_any_phrase("Hola, buenos días, qué tal todo", ANA)
    assert not r.ok


def test_match_any_vacio_rechaza():
    r = match_any_phrase("", ANA)
    assert not r.ok


def test_match_any_devuelve_la_mejor_coincidencia():
    """Entre las 15, debe elegir la de mayor similitud, no la primera que pase."""
    r = match_any_phrase(
        "La convergencia de la inteligencia artificial transforma la comunicación digital.",
        ANA)
    assert r.ok
    assert r.phrase_id == 10


def test_el_nombre_debe_aparecer_en_las_frases_que_lo_llevan():
    """En frases sin plantilla de nombre, basta con la similitud."""
    r = match_any_phrase("El veloz murciélago hindú comía feliz cardillo y kiwi en el parque.",
                         ANA)
    assert r.ok


def test_frase_larga_con_otro_nombre_rechaza():
    r = match_any_phrase(
        "Yo soy Irving y mi voz es mi clave de acceso al sistema.", ANA)
    assert not r.ok
