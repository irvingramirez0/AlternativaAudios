"""Las dos escalas de puntuación: coseno crudo y sigmoide legible."""
import pytest

from voiceid.scoring import (
    cosine, puntuar, puntaje_sigmoide, ESCALA_COSENO, ESCALA_SIGMOIDE,
    escalas_disponibles,
)

v = lambda *x: __import__("numpy").array(x, dtype="float32")


def test_coseno_identico_es_uno():
    assert abs(cosine(v(1, 2, 3), v(1, 2, 3)) - 1.0) < 1e-6


def test_escalas_disponibles():
    assert set(escalas_disponibles()) == {ESCALA_COSENO, ESCALA_SIGMOIDE}


def test_puntuar_coseno_devuelve_el_valor_crudo():
    enroll = {"a": v(1, 0), "b": v(0, 1), "c": v(0.5, 0.5)}
    r = puntuar(v(1, 0), enroll, {"a": "Ana", "b": "Bruno", "c": "Carlos"},
                escala=ESCALA_COSENO)
    assert r.score_raw > 0.99
    assert r.score == pytest.approx(r.score_raw, abs=1e-6)
    assert r.escala == ESCALA_COSENO


def test_z_de_una_persona_aislada_es_alto():
    """Con un cohorte realista, un ganador claramente separado da z alto."""
    enroll = {"a": v(1, 0)}
    nombres = {"a": "Ana"}
    # Cohorte de 16 candidatos ortogonales, como en el sistema real.
    for i in range(16):
        clave = f"c{i}"
        enroll[clave] = v(0, 1) if i == 0 else v(0.01 * i, 1)
        nombres[clave] = clave
    r = puntuar(v(1, 0), enroll, nombres, escala=ESCALA_SIGMOIDE)
    assert r.z > 2.0


def test_z_bajo_cuando_hay_un_rival_cercano():
    enroll = {"a": v(1, 0), "b": v(1, 0.01), "c": v(0, 1)}
    r = puntuar(v(1, 0), enroll, {"a": "Ana", "b": "Bruno", "c": "Carlos"},
                escala=ESCALA_SIGMOIDE)
    assert r.z < 2.0, "con un rival casi idéntico, el margen no es concluyente"


def test_sigmoide_esta_en_cero_uno_y_es_monotona():
    anteriores = -10
    for z in (-5, -2, 0, 1, 2, 3, 5):
        s = puntaje_sigmoide(z)
        assert 0.0 <= s <= 1.0
    assert puntaje_sigmoide(3) > puntaje_sigmoide(2) > puntaje_sigmoide(1)
    assert puntaje_sigmoide(2.0) == pytest.approx(0.5, abs=1e-6)


def test_sigmoide_crece_con_el_margen():
    assert puntaje_sigmoide(4.0) > puntaje_sigmoide(0.0)


def test_puntuar_sigmoide_da_valores_legibles():
    """El umbral calibrado debe caer en un rango presentable, no en 0.96."""
    enroll = {"a": v(1, 0), "b": v(0, 1), "c": v(0.2, 0.98)}
    r = puntuar(v(1, 0), enroll, {"a": "Ana", "b": "Bruno", "c": "Carlos"},
                escala=ESCALA_SIGMOIDE)
    assert 0.0 <= r.score <= 1.0
    assert r.score != r.score_raw


def test_ambas_escalas_eligen_el_mismo_ganador():
    enroll = {"a": v(1, 0), "b": v(0, 1), "c": v(0.5, 0.5)}
    nombres = {"a": "Ana", "b": "Bruno", "c": "Carlos"}
    r1 = puntuar(v(1, 0), enroll, nombres, escala=ESCALA_COSENO)
    r2 = puntuar(v(1, 0), enroll, nombres, escala=ESCALA_SIGMOIDE)
    assert r1.best_folder == r2.best_folder == "a"


def test_escala_desconocida_lanza_error():
    enroll = {"a": v(1, 0)}
    with pytest.raises(ValueError):
        puntuar(v(1, 0), enroll, {"a": "Ana"}, escala="inventada")


def test_cohorte_de_un_solo_candidato_no_divide_entre_cero():
    """Sin cohorte no hay z posible: se usa 0, y la sigmoide da su valor base."""
    enroll = {"a": v(1, 0)}
    r = puntuar(v(1, 0), enroll, {"a": "Ana"}, escala=ESCALA_SIGMOIDE)
    assert r.z == 0.0
    assert r.score == pytest.approx(puntaje_sigmoide(0.0), abs=1e-6)
