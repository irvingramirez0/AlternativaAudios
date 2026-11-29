import json

import numpy as np
import pytest

from voiceid.enroll import (
    save_threshold, load_threshold, threshold_for_duration,
    LIMITE_CORTO_S, MissingDataError,
)


def test_save_y_cargar_umbrales_dual(tmp_path):
    save_threshold(
        "xvector", 0.96, eer=0.0385, auc=0.9957, out_dir=tmp_path,
        extra={"threshold_corto": 0.90, "eer_corto": 0.1673},
    )
    assert load_threshold("xvector", tmp_path) == 0.96

    d = json.loads((tmp_path / "xvector" / "threshold.json").read_text(encoding="utf-8"))
    assert d["threshold_corto"] == 0.90
    assert d["eer_corto"] == 0.1673


def test_threshold_por_duracion_usa_el_corto_si_es_breve(tmp_path):
    save_threshold("xvector", 0.96, out_dir=tmp_path,
                   extra={"threshold_corto": 0.90, "limite_corto_s": 2.5})
    assert threshold_for_duration("xvector", 1.1, tmp_path) == 0.90
    assert threshold_for_duration("xvector", 4.0, tmp_path) == 0.96


def test_threshold_por_duracion_en_el_limite_usa_el_corto(tmp_path):
    save_threshold("xvector", 0.96, out_dir=tmp_path,
                   extra={"threshold_corto": 0.90, "limite_corto_s": 2.5})
    assert threshold_for_duration("xvector", 2.5, tmp_path) == 0.90


def test_sin_umbral_corto_cae_al_largo(tmp_path):
    """Si no se calibró el corto, no debe inventar un valor más permisivo."""
    save_threshold("xvector", 0.96, out_dir=tmp_path)
    assert threshold_for_duration("xvector", 0.8, tmp_path) == 0.96


def test_limite_corto_por_defecto_es_razonable():
    assert 1.5 <= LIMITE_CORTO_S <= 3.0
