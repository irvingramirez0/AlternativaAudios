"""El nombre debe distinguir un error de ASR de una persona distinta."""
import pytest

from voiceid.catalog import PARTICIPANTS
from voiceid.phrase import match_phrase

IRVING = PARTICIPANTS["irving"]
ANA = PARTICIPANTS["ana"]


def test_acepta_error_de_asr_del_nombre():
    """'irmin' es como Whisper transcribió 'Irving'. Es la misma persona."""
    r = match_phrase("yo soy irmin", IRVING, phrase_id="minima")
    assert r.ok, "un error de ASR en el nombre no debe invalidar la frase"
    assert r.name_present


def test_acepta_nombre_truncado():
    r = match_phrase("yo soy andr", PARTICIPANTS["andrea"], phrase_id="minima")
    assert r.ok


def test_rechaza_otra_persona_con_nombre_parecido():
    """Ana y Lanna son personas distintas aunque sus nombres se parezcan."""
    r = match_phrase("yo soy lanna", ANA, phrase_id="minima")
    assert not r.ok, "Lanna no puede pasar como Ana"
    assert not r.name_present


def test_rechaza_otra_persona_compartiendo_inicial():
    r = match_phrase("yo soy andrea", ANA, phrase_id="minima")
    assert not r.ok


def test_rechaza_nombre_sin_relacion():
    r = match_phrase("yo soy marco", ANA, phrase_id="minima")
    assert not r.ok


def test_acepta_alias_confirmado_aunque_la_inicial_difiera():
    """'armando' es alias documentado de José Gastelum."""
    r = match_phrase("yo soy armando", PARTICIPANTS["armando"], phrase_id="minima")
    assert r.ok


def test_acepta_nombre_completo_cuando_se_dijo_el_corto():
    r = match_phrase("yo soy ana", PARTICIPANTS["ana"], phrase_id="minima")
    assert r.ok


def test_acepta_nombre_corto_cuando_se_declara_el_completo():
    r = match_phrase("yo soy juan", PARTICIPANTS["juan"], phrase_id="minima")
    assert r.ok


@pytest.mark.parametrize("declarado,dicho", [
    ("irving", "irmin"), ("andrea", "andre"), ("carlos", "carl"),
    ("francisco", "fransisco"), ("irving", "irvin"),
])
def test_errores_reales_de_whisper_siguen_pasando(declarado, dicho):
    from voiceid.catalog import resolve_participant
    p = resolve_participant(declarado)
    r = match_phrase(f"yo soy {dicho}", p, phrase_id="minima")
    assert r.ok, f"'{dicho}' debe aceptarse como error de ASR de '{declarado}'"


@pytest.mark.parametrize("declarado,dicho", [
    ("ana", "lanna"), ("joel", "joseluis"), ("bernardo", "bruno"),
    ("daniel", "gabriel"), ("armando", "alejandro"),
])
def test_pares_peligrosos_del_dataset_se_rechazan(declarado, dicho):
    from voiceid.catalog import resolve_participant
    p = resolve_participant(declarado)
    r = match_phrase(f"yo soy {dicho}", p, phrase_id="minima")
    assert not r.ok, f"'{dicho}' NO debe pasar como '{declarado}'"
