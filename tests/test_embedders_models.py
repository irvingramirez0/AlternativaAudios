import numpy as np
import pytest

pytestmark = pytest.mark.models

SR = 16000


def tono(seg=2.0, freq=200.0):
    t = np.arange(int(seg * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_xvector_dim_y_norma():
    from voiceid.embedders.registry import get_embedder
    try:
        xvector = get_embedder("xvector")
    except Exception as exc:
        pytest.skip(f"Pesos de x-vector no disponibles: {exc}")
    e = xvector.embed(tono(), SR)
    assert e.shape == (512,)
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-4


def test_ecapa_dim_y_norma():
    from voiceid.embedders.registry import get_embedder
    try:
        ecapa = get_embedder("ecapa")
    except Exception as exc:
        pytest.skip(f"Pesos de ECAPA no disponibles: {exc}")
    e = ecapa.embed(tono(), SR)
    assert e.shape == (192,)
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-4


def test_mismo_audio_mismo_vector():
    from voiceid.embedders.registry import get_embedder
    try:
        xvector = get_embedder("xvector")
    except Exception as exc:
        pytest.skip(str(exc))
    a = xvector.embed(tono(), SR)
    b = xvector.embed(tono(), SR)
    assert np.allclose(a, b, atol=1e-5)


def test_layer_map_explica_las_capas():
    from voiceid.embedders.registry import get_embedder
    try:
        xvector = get_embedder("xvector")
    except Exception as exc:
        pytest.skip(str(exc))
    assert len(xvector.layer_map) >= 6
    for item in xvector.layer_map:
        assert set(item) >= {"nombre", "descripcion", "salida"}


def test_registry_cachea_la_misma_instancia():
    from voiceid.embedders.registry import get_embedder
    try:
        a = get_embedder("xvector")
        b = get_embedder("xvector")
    except Exception as exc:
        pytest.skip(str(exc))
    assert a is b


def test_available_models():
    from voiceid.embedders.registry import available_models
    assert set(available_models()) == {"xvector", "ecapa"}


def test_dos_hablantes_distintos_no_se_confunden():
    """La prueba que de verdad importa: dos personas reales del dataset."""
    from pathlib import Path
    from voiceid.audio import preprocess_file
    from voiceid.embedders.registry import get_embedder
    from voiceid.scoring import cosine

    base = Path("data/raw/Dataset voz")
    if not base.is_dir():
        pytest.skip("Dataset no disponible")
    try:
        xvector = get_embedder("xvector")
    except Exception as exc:
        pytest.skip(str(exc))

    ana = xvector.embed(preprocess_file(base / "ana" / "ana-Frase1-Dia2-MicB.wav"), SR)
    ana2 = xvector.embed(preprocess_file(base / "ana" / "ana-Frase2-Dia2-MicB.wav"), SR)
    irving = xvector.embed(preprocess_file(base / "irving" / "irving-Frase1-Dia2-MicB.wav"), SR)

    misma = cosine(ana, ana2)
    distinta = cosine(ana, irving)
    assert misma > distinta, f"misma persona {misma:.3f} debería superar a distinta {distinta:.3f}"
