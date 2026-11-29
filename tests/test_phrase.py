import pytest
from voiceid.catalog import PARTICIPANTS
from voiceid.phrase import match_phrase, PhraseResult

ANA = PARTICIPANTS["ana"]
ARMANDO = PARTICIPANTS["armando"]


def test_frase_correcta_acepta():
    r = match_phrase("Yo soy Ana y mi voz es mi clave de acceso al sistema.", ANA)
    assert r.ok and r.name_present


def test_frase_dicha_por_otra_persona_declara_bien():
    r = match_phrase("Yo soy Irving y mi voz es mi clave de acceso al sistema.", ANA)
    assert not r.ok
    assert not r.name_present


def test_transcripcion_vacia_rechaza():
    r = match_phrase("", ANA)
    assert not r.ok
    assert r.similarity == 0.0
    assert not r.name_present


def test_solo_puntuacion_rechaza():
    r = match_phrase("...", ANA)
    assert not r.ok


def test_frase_distinta_rechaza():
    r = match_phrase("El pingüino Wenceslao hizo varios kilómetros bajo la lluvia.", ANA)
    assert not r.ok


def test_nombre_con_alias_gastelum_acepta():
    r = match_phrase("Yo soy Gastelum y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present


def test_nombre_armando_para_jose_gastelum_acepta():
    r = match_phrase("Yo soy Armando y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present


def test_nombre_completo_jose_gastelum_acepta():
    r = match_phrase("Yo soy José Gastelum y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present


def test_acentos_y_mayusculas_no_importan():
    r = match_phrase("YO SOY ANA PAULINA Y MI VOZ ES MI CLAVE DE ACCESO AL SISTEMA", ANA)
    assert r.ok


def test_whisper_sin_puntuacion_acepta():
    r = match_phrase("yo soy ana y mi voz es mi clave de acceso al sistema", ANA)
    assert r.ok


def test_resultado_guarda_textos():
    r = match_phrase("yo soy ana", ANA)
    assert isinstance(r, PhraseResult)
    assert "ana paulina" in r.expected
    assert r.actual == "yo soy ana"
