import numpy as np
import pytest

from voiceid.catalog import UnknownSpeakerError
from voiceid.scoring import cosine, rank


def v(*x):
    return np.array(x, dtype=np.float32)


def test_coseno_identico_es_uno():
    assert abs(cosine(v(1, 2, 3), v(1, 2, 3)) - 1.0) < 1e-6


def test_coseno_ortogonal_es_cero():
    assert abs(cosine(v(1, 0), v(0, 1))) < 1e-6


def test_coseno_opuesto_es_menos_uno():
    assert abs(cosine(v(1, 0), v(-1, 0)) + 1.0) < 1e-6


def test_coseno_vector_cero_no_divide_entre_cero():
    assert cosine(v(0, 0), v(1, 0)) == 0.0


def test_rank_elige_el_mas_cercano():
    emb = v(1, 0)
    enroll = {"a": v(1, 0.1), "b": v(0, 1), "c": v(0.5, 0.5)}
    r = rank(emb, enroll, {"a": "Ana", "b": "Bruno", "c": "Carlos"})
    assert r.best_folder == "a"
    assert r.best_name == "Ana"
    assert r.similarity > 0.9
    assert len(r.ranking) == 3
    assert r.ranking[0][0] == "a"
    assert r.ranking[-1][0] == "b"


def test_rank_con_diccionario_vacio_lanza_error():
    with pytest.raises(UnknownSpeakerError):
        rank(v(1, 0), {}, {})


def test_rank_es_determinista_en_empates():
    emb = v(1, 0)
    enroll = {"b": v(1, 0), "a": v(1, 0)}
    r1 = rank(emb, enroll, {"a": "Ana", "b": "Bruno"})
    r2 = rank(emb, enroll, {"a": "Ana", "b": "Bruno"})
    assert r1.best_folder == r2.best_folder
