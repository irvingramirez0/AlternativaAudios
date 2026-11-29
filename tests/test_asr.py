import numpy as np
import pytest

from voiceid.asr import Transcriber, AsrNotAvailableError
from voiceid.textnorm import normalize_text


def test_transcribe_audio_vacio_no_revienta():
    t = Transcriber.__new__(Transcriber)  # sin cargar modelo
    t.model = None
    t.beam_size = 5
    with pytest.raises(AsrNotAvailableError):
        t.transcribe(np.zeros(0, dtype=np.float32))


@pytest.mark.models
def test_transcribe_devuelve_texto_en_minusculas_sin_puntuacion():
    from voiceid.enroll import paths_for
    try:
        t = Transcriber(device="cpu", compute_type="int8")
    except Exception as exc:
        pytest.skip(f"Modelo Whisper no disponible: {exc}")

    ruta = paths_for("ana", 2, [1], "MicB")[0]
    texto = t.transcribe(ruta)
    assert isinstance(texto, str)
    assert texto == normalize_text(texto)
    assert "soy" in texto or "ana" in texto
