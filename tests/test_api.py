import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceid.api import app

client = TestClient(app)


def wav_bytes(seg=1.0, freq=200.0, sr=16000):
    t = np.arange(int(seg * sr)) / sr
    data = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((data * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "status" in r.json()


def test_models_lista_xvector():
    r = client.get("/api/models")
    assert r.status_code == 200
    nombres = {m["name"] for m in r.json()}
    assert nombres == {"xvector"}


def test_speakers_devuelve_17():
    r = client.get("/api/speakers?model=xvector")
    if r.status_code != 200:
        pytest.skip("Sin huellas enroladas")
    assert len(r.json()) == 17


def test_verify_nombre_desconocido_da_400():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
        data={"declared_name": "Pepito", "model": "xvector"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "UNKNOWN_SPEAKER"


def test_verify_modelo_desconocido_da_400():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "inexistente"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MODEL_NOT_AVAILABLE"


def test_verify_audio_invalido_da_400():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"


def test_index_sirve_la_pagina():
    r = client.get("/")
    assert r.status_code == 200
    assert "voiceid" in r.text.lower()


def test_layers_devuelve_9_capas():
    r = client.get("/api/layers?model=xvector")
    assert r.status_code == 200
    d = r.json()
    assert d["dim"] == 512
    assert len(d["layers"]) == 9


def test_prompt_devuelve_la_frase_con_el_nombre():
    r = client.get("/api/prompt?declared_name=Ana Paulina")
    assert r.status_code == 200
    d = r.json()
    assert d["declared"] == "Ana Paulina"
    assert d["minima"].lower().startswith("yo soy ana")
    assert "y mi voz es mi clave de acceso al sistema" in d["larga"]
    assert d["recomendada"] == "larga"
    assert d["duracion_minima_recomendada_s"] > 0


def test_prompt_con_nombre_desconocido_da_400():
    r = client.get("/api/prompt?declared_name=Pepito")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "UNKNOWN_SPEAKER"


def test_prompt_usa_alias_corto_para_la_minima():
    r = client.get("/api/prompt?declared_name=José Gastelum")
    assert r.status_code == 200
    assert r.json()["minima"].lower() == "yo soy jose"


def test_phrases_las_15_siempre_disponibles():
    """Las frases existen aunque falten los audios de referencia."""
    r = client.get("/api/phrases")
    assert r.status_code == 200
    d = r.json()
    assert d["minima"] == "Yo soy <nombre>"
    assert len(d["dataset"]) == 15
    assert isinstance(d["hay_audio_referencia"], bool)


def test_verify_acepta_phrase_id_vacio_como_auto():
    """Sin frase declarada, debe pasar la validación y fallar por otra razón."""
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector", "phrase_id": ""},
    )
    # Falla por audio inválido, no por el phrase_id.
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"


def test_verify_acepta_phrase_id_numerico():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector", "phrase_id": "6"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"


def test_verify_escala_invalida_da_400():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector",
              "escala": "inventada"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_SCALE"


def test_verify_acepta_escala_sigmoide():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector",
              "escala": "sigmoide"},
    )
    # Pasa la validación de escala y falla por el audio.
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"


def test_verify_por_defecto_devuelve_ambas_escalas():
    """El parámetro por defecto es 'ambas': la UI no debe pedir una escala."""
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector"},
    )
    # Falla por el audio, no por falta de escala: el valor por defecto es válido.
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"


def test_verify_acepta_escala_ambas_explicita():
    r = client.post(
        "/api/verify",
        files={"audio": ("a.wav", b"no soy audio", "audio/wav")},
        data={"declared_name": "Ana Paulina", "model": "xvector",
              "escala": "ambas"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "AUDIO_INVALID"
