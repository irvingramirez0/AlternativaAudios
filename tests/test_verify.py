import pytest

from voiceid.catalog import resolve_participant
from voiceid.verify import decide, VerifyResult


def test_ambas_ok_acepta():
    d, r = decide(True, True, "Ana Paulina", "Ana Paulina")
    assert d == "accept"
    assert "Verificado" in r


def test_frase_ok_voz_mal_rechaza_con_motivo_exacto():
    d, r = decide(True, False, "Ana Paulina", "Irving")
    assert d == "reject"
    assert r == "La frase es correcta, pero la voz no corresponde a Ana Paulina."


def test_voz_ok_frase_mal_rechaza_con_motivo():
    d, r = decide(False, True, "Ana Paulina", "Ana Paulina")
    assert d == "reject"
    assert r == "La voz corresponde a Ana Paulina, pero la frase no coincide."


def test_ambas_mal_rechaza():
    d, r = decide(False, False, "Ana Paulina", "Irving")
    assert d == "reject"
    assert r == "Ni la frase ni la voz coinciden."


def test_nombre_desconocido_resuelve_none():
    assert resolve_participant("Nadie Inexistente") is None


def test_verify_result_tiene_campos_esperados():
    campos = VerifyResult.__dataclass_fields__.keys()
    for c in ("decision", "phrase_ok", "speaker_ok", "reason", "declared",
              "transcript", "best_match", "similarity", "threshold", "model",
              "timings_ms"):
        assert c in campos


def test_verify_result_exponera_la_escala():
    campos = VerifyResult.__dataclass_fields__.keys()
    for c in ("escala", "z", "score_raw"):
        assert c in campos


def test_escalas_disponibles_son_dos():
    from voiceid.scoring import escalas_disponibles
    assert sorted(escalas_disponibles()) == ["coseno", "sigmoide"]
