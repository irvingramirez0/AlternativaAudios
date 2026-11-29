import numpy as np
import pytest

import voiceid.enroll as enroll_mod
from voiceid.enroll import (
    enroll_all, load_enrollment, load_threshold,
    MissingDataError, paths_for, Splits,
)


class EmbedderFalso:
    """Devuelve un vector distinto y estable por carpeta, sin tocar torch."""
    name = "fake"
    dim = 8

    def __init__(self, tabla):
        self.tabla = tabla

    def embed(self, wav, sr):
        clave = str(getattr(wav, "folder_hint", "x"))
        v = self.tabla.get(clave, np.ones(self.dim, dtype=np.float32))
        return (v / np.linalg.norm(v)).astype(np.float32)


def test_paths_for_devuelve_frases_y_mic_correctos():
    try:
        ps = paths_for("ana", 1, range(6, 9), "MicA")
    except MissingDataError:
        pytest.skip("Dataset no extraído en data/raw")
    assert len(ps) == 3
    assert all("Dia1" in p.name and "MicA" in p.name for p in ps)
    assert ps[0].name == "ana-Frase6-Dia1-MicA.wav"


def test_audio_faltante_lanza_missing_data():
    with pytest.raises(MissingDataError):
        paths_for("bambi", 1, range(1, 3), "MicA")  # bambi solo grabó el día 2


def test_participante_desconocido_lanza_error():
    with pytest.raises(ValueError):
        paths_for("nadie", 1, range(1, 2), "MicA")


def test_participante_externo_no_se_enrola():
    from voiceid.catalog import PARTICIPANTS
    assert not PARTICIPANTS["bambi"].enrolled


def test_peso_por_duracion_no_domina_uno_solo():
    """Un audio corto y uno largo deben pesar distinto pero ambos contar."""
    assert enroll_mod._duration_weight(1.0) < enroll_mod._duration_weight(4.0)
    assert enroll_mod._duration_weight(1.0) > 0


def _wav(path, seg):
    import wave
    sr = 16000
    t = np.arange(int(seg * sr)) / sr
    data = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((data * 32767).astype(np.int16).tobytes())


class EmbedderPorCarpeta:
    """Embedder falso que se identifica por el nombre de la carpeta en la ruta."""

    name = "fake"
    dim = 8

    def __init__(self, tabla):
        self.tabla = tabla

    def embed(self, wav, sr):
        v = self.tabla.get(self._actual)
        return (v / np.linalg.norm(v)).astype(np.float32)


def test_enroll_all_escribe_npz_y_umbral(tmp_path, monkeypatch):
    """Enrola dos participantes con un embedder falso y verifica huellas y umbral."""
    datos = tmp_path / "data"
    datos.mkdir()
    for folder in ["ana", "andrea"]:
        d = datos / folder
        d.mkdir()
        for dia in (1, 2):
            for fr in range(1, 16):
                for mic in ("MicA", "MicB"):
                    _wav(d / f"{folder}-Frase{fr}-Dia{dia}-{mic}.wav", 0.5)

    monkeypatch.setattr(enroll_mod, "DATA_ROOT", datos)
    monkeypatch.setattr(enroll_mod, "PARTICIPANTS", {
        "ana": enroll_mod.PARTICIPANTS["ana"],
        "andrea": enroll_mod.PARTICIPANTS["andrea"],
    })
    monkeypatch.setattr(enroll_mod, "enrolled_participants", lambda: [
        enroll_mod.PARTICIPANTS["ana"], enroll_mod.PARTICIPANTS["andrea"],
    ])

    class EmbedderConstante:
        name = "fake"
        dim = 8
        def embed(self, wav, sr):
            v = np.zeros(8, dtype=np.float32)
            v[0] = 1.0
            return v

    out = tmp_path / "artifacts"
    resumen = enroll_all(EmbedderConstante(), out)
    assert set(resumen) == {"ana", "andrea"}

    embs, names = load_enrollment("fake", out)
    assert set(embs) == {"ana", "andrea"}
    assert embs["ana"].shape == (8,)
    assert abs(float(np.linalg.norm(embs["ana"])) - 1.0) < 1e-5
    assert names["ana"] == "Ana Paulina"
    assert load_threshold("fake", out) == 0.0


def test_load_enrollment_sin_directorio_lanza_missing_data(tmp_path):
    with pytest.raises(MissingDataError):
        load_enrollment("inexistente", tmp_path)


def test_load_threshold_sin_archivo_devuelve_cero(tmp_path):
    assert load_threshold("inexistente", tmp_path) == 0.0
