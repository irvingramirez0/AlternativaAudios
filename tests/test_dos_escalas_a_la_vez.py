"""Un mismo audio procesado una vez, reportado en las dos escalas."""
import pytest

from voiceid.scoring import ESCALA_COSENO, ESCALA_SIGMOIDE
from voiceid.verify import verify


BASE = "data/raw/Dataset voz"


def _hay_dataset():
    """Se necesita audio Y huellas enroladas; sin ambas no se puede verificar."""
    from pathlib import Path
    return ((Path(BASE) / "irving" / "irving-Frase1-Dia2-MicB.wav").exists()
            and Path("artifacts/voices/xvector").is_dir())


pytestmark = pytest.mark.models


def test_verify_devuelve_las_dos_escalas():
    if not _hay_dataset():
        pytest.skip("Dataset no disponible")
    r = verify(f"{BASE}/irving/irving-Frase1-Dia2-MicB.wav", "Irving",
               model="xvector", escalas=[ESCALA_COSENO, ESCALA_SIGMOIDE])
    assert isinstance(r, list), "con varias escalas debe devolver una lista"
    assert len(r) == 2
    assert {x.escala for x in r} == {ESCALA_COSENO, ESCALA_SIGMOIDE}


def test_las_dos_escalas_eligen_el_mismo_ganador():
    if not _hay_dataset():
        pytest.skip("Dataset no disponible")
    r = verify(f"{BASE}/irving/irving-Frase1-Dia2-MicB.wav", "Irving",
               model="xvector", escalas=[ESCALA_COSENO, ESCALA_SIGMOIDE])
    assert r[0].best_match == r[1].best_match
    assert r[0].decision == r[1].decision


def test_el_ranking_es_identico_en_ambas_escalas():
    """La escala cambia el número reportado, no el orden de candidatos."""
    if not _hay_dataset():
        pytest.skip("Dataset no disponible")
    r = verify(f"{BASE}/irving/irving-Frase1-Dia2-MicB.wav", "Irving",
               model="xvector", escalas=[ESCALA_COSENO, ESCALA_SIGMOIDE])
    assert r[0].ranking == r[1].ranking


def test_una_sola_escala_devuelve_un_objeto():
    if not _hay_dataset():
        pytest.skip("Dataset no disponible")
    r = verify(f"{BASE}/irving/irving-Frase1-Dia2-MicB.wav", "Irving",
               model="xvector", escala=ESCALA_SIGMOIDE)
    assert not isinstance(r, list)
    assert r.escala == ESCALA_SIGMOIDE


def test_menos_de_dos_escalas_devuelve_objeto():
    if not _hay_dataset():
        pytest.skip("Dataset no disponible")
    r = verify(f"{BASE}/irving/irving-Frase1-Dia2-MicB.wav", "Irving",
               model="xvector", escalas=[ESCALA_SIGMOIDE])
    assert not isinstance(r, list)
