"""Los umbrales dependen de dos cosas: la escala y la duración del audio."""
import json

import pytest

from voiceid.enroll import save_threshold, threshold_for_duration


def test_umbral_de_cada_escala(tmp_path):
    save_threshold(
        "xvector", 0.96, out_dir=tmp_path,
        extra={
            "escalas": {
                "coseno": {"threshold": 0.96, "eer": 0.0331},
                "sigmoide": {"threshold": 0.35, "eer": 0.0165},
            },
            "limite_corto_s": 2.5,
        },
    )
    assert threshold_for_duration("xvector", 4.0, tmp_path, escala="coseno") == 0.96
    assert threshold_for_duration("xvector", 4.0, tmp_path, escala="sigmoide") == 0.35


def test_umbral_corto_por_escala(tmp_path):
    save_threshold(
        "xvector", 0.96, out_dir=tmp_path,
        extra={
            "escalas": {
                "coseno": {"threshold": 0.96, "threshold_corto": 0.90},
                "sigmoide": {"threshold": 0.35, "threshold_corto": 0.20},
            },
            "limite_corto_s": 2.5,
        },
    )
    assert threshold_for_duration("xvector", 1.1, tmp_path, escala="coseno") == 0.90
    assert threshold_for_duration("xvector", 1.1, tmp_path, escala="sigmoide") == 0.20


def test_escala_desconocida_en_umbral_cae_al_valor_por_defecto(tmp_path):
    save_threshold("xvector", 0.96, out_dir=tmp_path,
                   extra={"escalas": {"coseno": {"threshold": 0.96}}})
    assert threshold_for_duration("xvector", 4.0, tmp_path, escala="inventada") == 0.96


def test_sin_bloque_escalas_se_usa_el_umbral_plano(tmp_path):
    """Formato antiguo de threshold.json debe seguir funcionando."""
    save_threshold("xvector", 0.96, out_dir=tmp_path)
    assert threshold_for_duration("xvector", 4.0, tmp_path, escala="sigmoide") == 0.96


def test_formato_antiguo_con_corto(tmp_path):
    save_threshold("xvector", 0.96, out_dir=tmp_path,
                   extra={"threshold_corto": 0.90, "limite_corto_s": 2.5})
    assert threshold_for_duration("xvector", 1.1, tmp_path) == 0.90
    assert threshold_for_duration("xvector", 4.0, tmp_path) == 0.96
