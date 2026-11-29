# Alternativa a ECAPA-TDNN — Plan de Implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir un sistema de verificación de frase + identidad de voz que funcione como alternativa explicable a una solución Whisper + ECAPA-TDNN, con x-vector (TDNN) como modelo alternativo principal y ECAPA como referencia.

**Architecture:** Una tubería única con dos ramas en paralelo (contenido vía ASR, identidad vía embedding) y una decisión conjunta. La pieza del modelo queda aislada detrás de un `Protocol` de tres miembros (`name`, `dim`, `embed`), de modo que x-vector y ECAPA son intercambiables por parámetro. Nada fuera de `embedders/` conoce qué red hay dentro.

**Tech Stack:** Python 3.12.15 (gestionado con `uv`), numpy, scipy, SpeechBrain (`spkrec-xvect-voxceleb` / `spkrec-ecapa-voxceleb`), faster-whisper (`small`, int8), FastAPI + uvicorn, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-alternativa-ecapa-design.md`

## Global Constraints

- Python **3.12.15** vía `uv`; nunca Python 3.13 (fricción con torch).
- Audio de entrada normalizado a **16 kHz, mono, float32 en [-1, 1]** en toda frontera interna.
- Embeddings **siempre L2-normalizados** antes de salir de un embedder; comparación siempre coseno.
- Umbral **nunca** escrito en el código: se lee de `artifacts/voices/{model}/threshold.json`.
- x-vector dim = **512**; ECAPA dim = **192**.
- El catálogo de participantes vive **solo** en `catalog.py`; nadie más duplica la lista.
- Los 13 externos nunca se enrolan; solo aparecen como impostores en evaluación.
- Runtime de decisión: `speaker_ok = (mejor_candidato == declarado) and (similitud >= umbral)`.
- **Restricción de RAM:** el equipo tiene 15.6 GB y habitualmente <2 GB libres. Las tareas 1–4 y 6 (parte sin modelos) se ejecutan sin torch. Las tareas 5 y 7 requieren RAM libre y **deben avisarse al usuario antes de instalarse**.
- Todo texto de cara al usuario va en **español con acentos correctos** (Óscar, Ángel, José, Jesús).

## Review Focus

1. **Audio sin voz detectable** (grabación en silencio, micrófono apagado): debe fallar con `NoSpeechError`, nunca devolver un array vacío ni dividir entre cero al normalizar.
2. **Audio muy corto o truncado** (<0.5 s útiles): debe fallar con `AudioTooShortError`, no reventar dentro del modelo.
3. **Nombre declarado no enrolado** (o mal escrito): debe fallar con `UnknownSpeakerError` y listar los nombres válidos, nunca hacer `argmax` sobre un diccionario vacío.
4. **WAV con otro formato** (44.1 kHz, estéreo, o 8/24 bits): debe remuestrear y mezclar canales, o fallar con un mensaje claro — jamás producir un embedding silenciosamente basura.
5. **Transcripción vacía** (Whisper devuelve cadena vacía o solo puntuación): `phrase_ok` debe ser `False`. Y `"yo soy Armando…"` declarado como **José Gastelum** debe **aceptar**, porque `armando` es alias confirmado de esa persona.
6. **Nombres con acentos y alias** (`Óscar` vs `oscar`, `José Gastelum` vs `armando` vs `gastelum`): la resolución debe funcionar sin acentos y por alias.
7. **Participante con un solo día de grabación** (bambi, emir, kitzia): enrolarlo debe producir un error explícito de datos faltantes, no un `FileNotFoundError` críptico.

---

## File Structure

| Archivo | Responsabilidad |
|---|---|
| `pyproject.toml` | Metadatos, dependencias base y extras `models`/`dev` |
| `src/voiceid/audio.py` | Lectura de WAV, remuestreo, recorte de silencios, normalización de volumen |
| `src/voiceid/catalog.py` | Fuente única de verdad: 30 participantes, 15 frases, alias |
| `src/voiceid/textnorm.py` | Normalización de texto (acentos, puntuación, dígitos) |
| `src/voiceid/phrase.py` | Coincidencia de frase declarada vs transcrita |
| `src/voiceid/scoring.py` | Coseno y ranking 1:N sobre huellas |
| `src/voiceid/embedders/base.py` | `Protocol SpeakerEmbedder` y errores |
| `src/voiceid/embedders/xvector.py` | SpeechBrain TDNN 512-d |
| `src/voiceid/embedders/ecapa.py` | SpeechBrain ECAPA 192-d |
| `src/voiceid/embedders/registry.py` | Carga perezosa por nombre |
| `src/voiceid/enroll.py` | Construcción, guardado y carga de huellas y umbrales |
| `src/voiceid/asr.py` | Transcripción con faster-whisper |
| `src/voiceid/verify.py` | Decisión conjunta |
| `src/voiceid/evaluate.py` | Particiones, calibración de umbral, métricas |
| `src/voiceid/api.py` | FastAPI |
| `web/index.html`, `web/app.js` | Página de prueba |
| `scripts/enroll.py`, `scripts/evaluate.py`, `scripts/serve.py` | CLI |
| `tests/test_*.py` | Pruebas |
| `docs/CAPAS.md` | Explicación capa por capa de ambos modelos |

---

### Task 0: Inicializar el proyecto

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/voiceid/__init__.py`
- Create: `src/voiceid/embedders/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Consumes: nada
- Produces: entorno con `uv`, paquete instalable con `pip install -e .`, `pytest` ejecutable.

- [ ] **Step 1: Inicializar git**

```bash
cd /d/REPOS/AlternativaAudios
git init
```

- [ ] **Step 2: Escribir `pyproject.toml`**

```toml
[project]
name = "voiceid"
version = "0.1.0"
description = "Verificación de frase e identidad de voz: alternativa a ECAPA-TDNN"
requires-python = ">=3.12,<3.13"
dependencies = [
  "numpy>=1.26,<2",
  "scipy>=1.11",
  "fastapi>=0.110",
  "uvicorn[standard]>=0.29",
  "python-multipart>=0.0.9",
]

[project.optional-dependencies]
models = [
  "torch>=2.2",
  "torchaudio>=2.2",
  "speechbrain>=1.0",
  "faster-whisper>=1.0",
]
dev = ["pytest>=8.0", "httpx>=0.27"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "models: requiere pesos descargados; se omite si no están en caché",
]
```

- [ ] **Step 3: Escribir `.gitignore`**

```
.venv/
__pycache__/
*.egg-info/
.pytest_cache/
data/
artifacts/
.inspect/
*.zip
*.jpeg
```

- [ ] **Step 4: Crear archivos vacíos del paquete**

```bash
mkdir -p src/voiceid/embedders tests web scripts
touch src/voiceid/__init__.py src/voiceid/embedders/__init__.py tests/__init__.py
```

- [ ] **Step 5: Crear el entorno con uv y verificar Python**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
.venv/Scripts/python -c "import sys, numpy, scipy; print(sys.version); print(numpy.__version__)"
```

Expected: imprime `3.12.15` y la versión de numpy. **No instala torch** — eso es la tarea 5.

- [ ] **Step 6: Verificar que pytest arranca**

```bash
.venv/Scripts/python -m pytest -q
```

Expected: `no tests ran` (exit code 5) — es correcto, aún no hay pruebas.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .gitignore src tests web scripts
git commit -m "chore: inicializar proyecto voiceid con uv y Python 3.12"
```

---

### Task 1: Catálogo de participantes y frases

**Files:**
- Create: `src/voiceid/catalog.py`
- Test: `tests/test_catalog.py`

**Interfaces:**
- Consumes: nada
- Produces:
  - `Participant` (frozen dataclass): `folder: str`, `name: str`, `group: str`, `enrolled: bool`, `aliases: tuple[str, ...]`
  - `PARTICIPANTS: dict[str, Participant]` indexado por `folder`
  - `enrolled_participants() -> list[Participant]`
  - `resolve_participant(name: str) -> Participant | None`
  - `Phrase` (dataclass): `id: int`, `template: str`, `instruction: str`
  - `PHRASES: list[Phrase]`
  - `phrase_text(phrase_id: int, participant: Participant) -> str`
  - `UnknownSpeakerError(Exception)`

- [ ] **Step 1: Escribir la prueba que falla**

```python
# tests/test_catalog.py
import pytest
from voiceid.catalog import (
    PARTICIPANTS, PHRASES, enrolled_participants, resolve_participant, phrase_text,
)

def test_hay_17_internos_enrolados():
    assert len(enrolled_participants()) == 17

def test_hay_13_externos_no_enrolados():
    externos = [p for p in PARTICIPANTS.values() if p.group == "externo"]
    assert len(externos) == 13
    assert all(not p.enrolled for p in externos)

def test_hay_15_frases():
    assert len(PHRASES) == 15
    assert [p.id for p in PHRASES] == list(range(1, 16))

def test_armando_es_jose_gastelum():
    p = PARTICIPANTS["armando"]
    assert p.name == "José Gastelum"
    assert p.enrolled
    assert "gastelum" in p.aliases

def test_resolver_por_carpeta_nombre_y_alias():
    assert resolve_participant("ana").folder == "ana"
    assert resolve_participant("Ana Paulina").folder == "ana"
    assert resolve_participant("paulina").folder == "ana"
    assert resolve_participant("José Gastelum").folder == "armando"
    assert resolve_participant("gastelum").folder == "armando"

def test_resolver_ignora_acentos_y_mayusculas():
    assert resolve_participant("ÓSCAR").folder == "oscar"
    assert resolve_participant("angel").folder == "angel"

def test_resolver_nombre_desconocido_devuelve_none():
    assert resolve_participant("Pepito") is None

def test_frase_1_resuelve_el_nombre():
    ana = PARTICIPANTS["ana"]
    assert phrase_text(1, ana) == (
        "yo soy ana paulina y mi voz es mi clave de acceso al sistema"
    )

def test_frase_6_no_tiene_plantilla_de_nombre():
    ana = PARTICIPANTS["ana"]
    assert "[nombre]" not in phrase_text(6, ana)
    assert phrase_text(6, ana).startswith("el veloz murcielago")
```

- [ ] **Step 2: Ejecutar la prueba y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_catalog.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.catalog'`

- [ ] **Step 3: Implementar `catalog.py`**

```python
"""Fuente única de verdad de participantes y frases del dataset."""

from dataclasses import dataclass

from voiceid.textnorm import normalize_text


class UnknownSpeakerError(Exception):
    """El hablante declarado no existe o no está enrolado."""


@dataclass(frozen=True)
class Participant:
    folder: str
    name: str
    group: str  # "principal" | "otro" | "externo"
    enrolled: bool
    aliases: tuple[str, ...] = ()


_INTERNOS = [
    ("ana", "Ana Paulina", "principal", ("ana", "paulina", "ana paulina")),
    ("andrea", "Andrea", "principal", ("andrea",)),
    ("bernardo", "Bernardo", "principal", ("bernardo",)),
    ("carlos", "Carlos", "principal", ("carlos",)),
    ("diego", "Diego", "principal", ("diego",)),
    ("francisco", "Francisco", "principal", ("francisco", "paco")),
    ("irving", "Irving", "principal", ("irving",)),
    ("armando", "José Gastelum", "principal", ("jose", "gastelum", "jose gastelum", "armando")),
    ("marco", "Marco", "principal", ("marco",)),
    ("alejandro", "Alejandro", "otro", ("alejandro",)),
    ("bruno", "Bruno", "otro", ("bruno",)),
    ("daniel", "Daniel", "otro", ("daniel",)),
    ("gabriel", "Gabriel", "otro", ("gabriel",)),
    ("joel", "Joel", "otro", ("joel",)),
    ("joseluis", "José Luis", "otro", ("jose luis", "joseluis")),
    ("juan", "Juan Pablo", "otro", ("juan", "pablo", "juan pablo")),
    ("lanna", "Lanna", "otro", ("lanna",)),
]

_EXTERNOS = [
    ("angel", "Ángel"), ("bambi", "Bambi"), ("dadinirth", "Jesús Dadinirth"),
    ("edgarabraham", "Edgar"), ("emir", "Emir"), ("javier", "Javier"),
    ("jeylen", "Jeylen"), ("josecarlos", "José Carlos"),
    ("julioalejandro", "Julio"), ("kareli", "Kareli"), ("kitzia", "Kitzia"),
    ("oscar", "Óscar"), ("said", "Said"),
]

PARTICIPANTS: dict[str, Participant] = {}
for _f, _n, _g, _a in _INTERNOS:
    PARTICIPANTS[_f] = Participant(_f, _n, _g, True, tuple(_a))
for _f, _n in _EXTERNOS:
    PARTICIPANTS[_f] = Participant(_f, _n, "externo", False, (normalize_text(_n),))


def enrolled_participants() -> list[Participant]:
    return [p for p in PARTICIPANTS.values() if p.enrolled]


def resolve_participant(name: str) -> Participant | None:
    """Resuelve por carpeta, nombre visible o alias, sin acentos ni mayúsculas."""
    key = normalize_text(name)
    if key in PARTICIPANTS:
        return PARTICIPANTS[key]
    for p in PARTICIPANTS.values():
        if normalize_text(p.name) == key:
            return p
        if any(normalize_text(a) == key for a in p.aliases):
            return p
    return None


@dataclass(frozen=True)
class Phrase:
    id: int
    template: str
    instruction: str


PHRASES: list[Phrase] = [
    Phrase(1, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "velocidad normal"),
    Phrase(2, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "un poco mas rapido"),
    Phrase(3, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "un poco mas lento"),
    Phrase(4, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "tono firme y seguro"),
    Phrase(5, "yo soy [nombre] y mi voz es mi clave de acceso al sistema", "tono relajado y natural"),
    Phrase(6, "el veloz murcielago hindu comia feliz cardillo y kiwi en el parque", "velocidad normal"),
    Phrase(7, "el pinguino wenceslao hizo varios kilometros bajo la lluvia intensa de la tarde", "velocidad normal"),
    Phrase(8, "jovenes zapateros mezclaban whisky con agua en el almacen de la fabrica", "velocidad normal"),
    Phrase(9, "la arquitectura de redes neuronales optimiza el procesamiento de senales de audio", "velocidad normal"),
    Phrase(10, "la convergencia de la inteligencia artificial transforma la comunicacion digital", "velocidad normal"),
    Phrase(11, "¿que hiciste durante el fin de semana pasado?", "respuesta espontanea"),
    Phrase(12, "¿que actividades te gusta hacer en tus tiempos libres?", "respuesta espontanea"),
    Phrase(13, "¿puedes contarme brevemente a que te dedicas o que estas estudiando?", "respuesta espontanea"),
    Phrase(14, "conte del uno al diez de forma clara y pausada", "velocidad lenta"),
    Phrase(15, "menciona tres ciudades del mundo que te gustaria visitar y por que", "habla espontanea"),
]


def phrase_text(phrase_id: int, participant: Participant) -> str:
    """Devuelve el texto canónico normalizado de una frase para un participante."""
    for p in PHRASES:
        if p.id == phrase_id:
            return p.template.replace("[nombre]", normalize_text(participant.name))
    raise ValueError(f"Frase {phrase_id} no existe")
```

- [ ] **Step 4: Implementar `textnorm.py`** (lo necesita el catálogo)

```python
"""Normalización de texto para comparación de frases."""

import re
import unicodedata

_DIGITS = {
    "0": "cero", "1": "uno", "2": "dos", "3": "tres", "4": "cuatro",
    "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve", "10": "diez",
}


def normalize_text(s: str) -> str:
    """Minúsculas, sin acentos, sin puntuación, espacios colapsados."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def digits_to_words(s: str) -> str:
    """Convierte dígitos sueltos a palabra ('1 al 10' -> 'uno al diez')."""
    def rep(m):
        return _DIGITS.get(m.group(0), m.group(0))
    return re.sub(r"\b\d+\b", rep, s)
```

- [ ] **Step 5: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_catalog.py -q`
Expected: PASS (9 pruebas)

- [ ] **Step 6: Prueba adicional de normalización de texto**

```python
# tests/test_textnorm.py
from voiceid.textnorm import normalize_text, digits_to_words

def test_normaliza_acentos_y_puntuacion():
    assert normalize_text("¿Qué hiciste, José?") == "que hiciste jose"

def test_colapsa_espacios():
    assert normalize_text("  yo   soy \n ana  ") == "yo soy ana"

def test_vacio():
    assert normalize_text("") == ""

def test_digitos_a_palabras():
    assert digits_to_words("conte del 1 al 10") == "conte del uno al diez"

def test_numeros_fuera_de_rango_intactos():
    assert digits_to_words("el 42 de la calle") == "el 42 de la calle"
```

- [ ] **Step 7: Ejecutar y commit**

```bash
.venv/Scripts/python -m pytest tests/test_catalog.py tests/test_textnorm.py -q
git add src/voiceid/catalog.py src/voiceid/textnorm.py tests/
git commit -m "feat: catálogo de 30 participantes y 15 frases con alias y normalización"
```

---

### Task 2: Preproceso de audio

**Files:**
- Create: `src/voiceid/audio.py`
- Test: `tests/test_audio.py`

**Interfaces:**
- Consumes: nada
- Produces:
  - `TARGET_SR = 16000`
  - `AudioError`, `NoSpeechError`, `AudioTooShortError` (todas heredan de `AudioError`)
  - `read_wav(path) -> tuple[np.ndarray, int]`
  - `to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray`
  - `trim_silence(wav, sr=TARGET_SR) -> np.ndarray`
  - `normalize_peak(wav, target_dbfs=-1.0) -> np.ndarray`
  - `preprocess_file(path) -> np.ndarray` — devuelve float32 mono 16 kHz listo para el embedder

- [ ] **Step 1: Escribir la prueba que falla**

```python
# tests/test_audio.py
import wave
import numpy as np
import pytest

from voiceid.audio import (
    AudioError, NoSpeechError, AudioTooShortError,
    read_wav, to_mono_16k, trim_silence, normalize_peak, preprocess_file,
)

SR = 16000


def escribir_wav(path, data, sr=SR, canales=1, bits=2):
    data = np.asarray(data, dtype=np.float32)
    pcm = np.clip(data, -1, 1)
    if canales == 2:
        pcm = np.stack([pcm, pcm], axis=1).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(canales)
        w.setsampwidth(bits)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def tono(seg, sr=SR, freq=220.0, amp=0.3):
    t = np.arange(int(seg * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_lee_wav_mono(tmp_path):
    p = tmp_path / "a.wav"
    escribir_wav(p, tono(1.0))
    data, sr = read_wav(p)
    assert sr == SR
    assert data.ndim == 1
    assert abs(data.max()) <= 1.0


def test_mezcla_estereo(tmp_path):
    p = tmp_path / "s.wav"
    escribir_wav(p, tono(1.0), canales=2)
    data, _ = read_wav(p)
    assert data.ndim == 1


def test_remuestrea_44k(tmp_path):
    p = tmp_path / "high.wav"
    escribir_wav(p, tono(1.0, sr=44100), sr=44100)
    data, sr = read_wav(p)
    out = to_mono_16k(data, sr)
    assert abs(len(out) - SR) < 100


def test_recorta_silencios():
    silencio = np.zeros(int(0.5 * SR), dtype=np.float32)
    voz = tono(1.0)
    data = np.concatenate([silencio, voz, silencio])
    out = trim_silence(data)
    assert len(out) < len(data)
    assert len(out) >= int(1.0 * SR)


def test_audio_sin_voz_lanza_error():
    with pytest.raises(NoSpeechError):
        trim_silence(np.zeros(SR, dtype=np.float32))


def test_audio_muy_corto_lanza_error():
    with pytest.raises(AudioTooShortError):
        preprocess_file_short()


def preprocess_file_short():
    from voiceid.audio import _validate_length
    _validate_length(np.zeros(100, dtype=np.float32), SR)


def test_normaliza_pico():
    data = tono(1.0, amp=0.05)
    out = normalize_peak(data)
    assert abs(np.abs(out).max() - 10 ** (-1.0 / 20)) < 1e-3


def test_normaliza_silencio_no_divide_entre_cero():
    with pytest.raises(NoSpeechError):
        normalize_peak(np.zeros(1000, dtype=np.float32))


def test_preprocess_file_completo(tmp_path):
    p = tmp_path / "ok.wav"
    silencio = np.zeros(int(0.3 * SR), dtype=np.float32)
    escribir_wav(p, np.concatenate([silencio, tono(2.0), silencio]))
    out = preprocess_file(p)
    assert out.dtype == np.float32
    assert 1.5 < len(out) / SR < 2.6


def test_wav_ajeno_lanza_audio_error(tmp_path):
    p = tmp_path / "basura.wav"
    p.write_bytes(b"no soy un wav")
    with pytest.raises(AudioError):
        read_wav(p)


def test_wav_de_24_bits_lanza_audio_error_explicito(tmp_path):
    """PCM de 24 bits no se puede interpretar como int16: debe fallar claro."""
    p = tmp_path / "24bits.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(b"\x00\x00\x00" * 100)
    with pytest.raises(AudioError) as exc:
        read_wav(p)
    assert "16 bits" in str(exc.value)


def test_wav_8_bits_lanza_audio_error(tmp_path):
    p = tmp_path / "8bits.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(SR)
        w.writeframes(b"\x80" * 100)
    with pytest.raises(AudioError):
        read_wav(p)
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_audio.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.audio'`

- [ ] **Step 3: Implementar `audio.py`**

```python
"""Lectura y preproceso de audio. Toda salida es float32 mono 16 kHz."""

import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
MIN_UTIL_SECONDS = 0.5


class AudioError(Exception):
    """Error genérico de audio."""


class NoSpeechError(AudioError):
    """El audio no contiene voz detectable."""


class AudioTooShortError(AudioError):
    """El audio útil es demasiado corto para extraer un embedding."""


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            canales = w.getnchannels()
            ancho = w.getsampwidth()
            crudo = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioError(f"No se pudo leer el WAV {path}: {exc}") from exc

    if ancho != 2:
        raise AudioError(
            f"Se esperaba PCM de 16 bits y se encontró {ancho * 8} bits en {path}. "
            "Convierta el archivo a 16 bits mono."
        )

    datos = np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0
    if canales > 1:
        datos = datos.reshape(-1, canales).mean(axis=1)
    return datos, sr


def to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return wav.astype(np.float32, copy=False)
    from math import gcd
    g = gcd(int(sr), TARGET_SR)
    return resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)


def trim_silence(wav, sr=TARGET_SR, rel_threshold=0.05, margin_ms=100, frame_ms=25):
    cuadro = max(1, int(sr * frame_ms / 1000))
    n = len(wav) // cuadro
    if n < 1:
        raise AudioTooShortError("El audio es más corto que una ventana de análisis.")
    energia = np.sqrt((wav[: n * cuadro].reshape(n, cuadro) ** 2).mean(axis=1))
    pico = float(energia.max())
    if pico <= 1e-6:
        raise NoSpeechError("El audio no tiene voz detectable (energía nula).")
    activos = np.flatnonzero(energia > pico * rel_threshold)
    if len(activos) == 0:
        raise NoSpeechError("No se detectó voz por encima del umbral.")
    margen = max(1, int(margin_ms / frame_ms))
    inicio = max(0, activos[0] - margen) * cuadro
    fin = min(n, activos[-1] + 1 + margen) * cuadro
    return wav[inicio:fin]


def normalize_peak(wav, target_dbfs=-1.0):
    pico = float(np.abs(wav).max()) if len(wav) else 0.0
    if pico <= 1e-6:
        raise NoSpeechError("El audio no tiene señal para normalizar.")
    return (wav * (10 ** (target_dbfs / 20.0) / pico)).astype(np.float32)


def _validate_length(wav: np.ndarray, sr: int) -> None:
    if len(wav) / sr < MIN_UTIL_SECONDS:
        raise AudioTooShortError(
            f"El audio útil dura {len(wav) / sr:.2f} s; se requieren al menos "
            f"{MIN_UTIL_SECONDS} s."
        )


def preprocess_file(path: str | Path) -> np.ndarray:
    """Lee, remuestrea, recorta silencios y normaliza. Salida lista para un embedder."""
    wav, sr = read_wav(path)
    wav = to_mono_16k(wav, sr)
    _validate_length(wav, TARGET_SR)
    wav = trim_silence(wav)
    _validate_length(wav, TARGET_SR)
    return normalize_peak(wav)
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_audio.py -q`
Expected: PASS (12 pruebas)

- [ ] **Step 5: Commit**

```bash
git add src/voiceid/audio.py tests/test_audio.py
git commit -m "feat: preproceso de audio con recorte de silencios y errores explícitos"
```

---

### Task 3: Coincidencia de frase

**Files:**
- Create: `src/voiceid/phrase.py`
- Test: `tests/test_phrase.py`

**Interfaces:**
- Consumes: `catalog.Participant`, `catalog.phrase_text`, `textnorm.normalize_text`, `textnorm.digits_to_words`
- Produces:
  - `PhraseResult` (dataclass): `ok: bool`, `similarity: float`, `name_present: bool`, `expected: str`, `actual: str`
  - `match_phrase(transcript: str, declared: Participant, phrase_id: int = 1, name_threshold: float = 0.65, similarity_threshold: float = 0.80) -> PhraseResult`
  - `PHRASE_SIMILARITY_THRESHOLD = 0.80` y `NAME_PRESENCE_THRESHOLD = 0.65`

- [ ] **Step 1: Escribir la prueba que falla**

```python
# tests/test_phrase.py
import pytest
from voiceid.catalog import PARTICIPANTS
from voiceid.phrase import match_phrase, PhraseResult

ANA = PARTICIPANTS["ana"]
ARMANDO = PARTICIPANTS["armando"]

def test_frase_correcta_acepta():
    r = match_phrase("Yo soy Ana y mi voz es mi clave de acceso al sistema.", ANA)
    assert r.ok and r.name_present

def test_frase_dicha_por_otra_persona_declara_bien():
    r = match_phrase("Yo soy Irving y mi voz es mi clave de acceso al sistema.", ANA)
    assert not r.ok
    assert not r.name_present

def test_transcripcion_vacia_rechaza():
    r = match_phrase("", ANA)
    assert not r.ok
    assert r.similarity == 0.0
    assert not r.name_present

def test_solo_puntuacion_rechaza():
    r = match_phrase("...", ANA)
    assert not r.ok

def test_frase_distinta_rechaza():
    r = match_phrase("El pingüino Wenceslao hizo varios kilómetros bajo la lluvia.", ANA)
    assert not r.ok

def test_nombre_con_alias_gastelum_acepta():
    r = match_phrase("Yo soy Gastelum y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present

def test_nombre_armando_para_jose_gastelum_acepta():
    r = match_phrase("Yo soy Armando y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present

def test_nombre_completo_jose_gastelum_acepta():
    r = match_phrase("Yo soy José Gastelum y mi voz es mi clave de acceso al sistema.", ARMANDO)
    assert r.ok and r.name_present

def test_acentos_y_mayusculas_no_importan():
    r = match_phrase("YO SOY ANA PAULINA Y MI VOZ ES MI CLAVE DE ACCESO AL SISTEMA", ANA)
    assert r.ok

def test_whisper_sin_puntuacion_acepta():
    r = match_phrase("yo soy ana y mi voz es mi clave de acceso al sistema", ANA)
    assert r.ok

def test_resultado_guarda_textos():
    r = match_phrase("yo soy ana", ANA)
    assert isinstance(r, PhraseResult)
    assert "ana paulina" in r.expected
    assert r.actual == "yo soy ana"
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_phrase.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.phrase'`

- [ ] **Step 3: Implementar `phrase.py`**

```python
"""Coincidencia entre la frase declarada y la transcrita por el ASR."""

from dataclasses import dataclass
from difflib import SequenceMatcher

from voiceid.catalog import Participant, phrase_text
from voiceid.textnorm import digits_to_words, normalize_text

PHRASE_SIMILARITY_THRESHOLD = 0.80
NAME_PRESENCE_THRESHOLD = 0.65


@dataclass
class PhraseResult:
    ok: bool
    similarity: float
    name_present: bool
    expected: str
    actual: str


def _normalizar(s: str) -> str:
    return digits_to_words(normalize_text(s))


def _nombre_presente(transcripcion: str, declared: Participant) -> bool:
    """Busca el nombre o cualquiera de sus alias dentro de la transcripción."""
    candidatos = {_normalizar(declared.name), _normalizar(declared.folder)}
    candidatos |= {_normalizar(a) for a in declared.aliases}
    palabras = transcripcion.split()
    for cand in candidatos:
        if not cand:
            continue
        if cand in transcripcion:
            return True
        # Tolerancia a errores de transcripción en nombres cortos.
        n_pal = len(cand.split())
        for i in range(len(palabras) - n_pal + 1):
            trozo = " ".join(palabras[i : i + n_pal])
            if SequenceMatcher(None, cand, trozo).ratio() >= NAME_PRESENCE_THRESHOLD:
                return True
    return False


def match_phrase(
    transcript: str,
    declared: Participant,
    phrase_id: int = 1,
    name_threshold: float = NAME_PRESENCE_THRESHOLD,
    similarity_threshold: float = PHRASE_SIMILARITY_THRESHOLD,
) -> PhraseResult:
    esperado = _normalizar(phrase_text(phrase_id, declared))
    real = _normalizar(transcript)

    if not real:
        return PhraseResult(False, 0.0, False, esperado, "")

    similitud = SequenceMatcher(None, esperado, real).ratio()
    presente = _nombre_presente(real, declared)
    return PhraseResult(
        ok=(similitud >= similarity_threshold and presente),
        similarity=round(similitud, 4),
        name_present=presente,
        expected=esperado,
        actual=real,
    )
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_phrase.py -q`
Expected: PASS (11 pruebas)

- [ ] **Step 5: Commit**

```bash
git add src/voiceid/phrase.py tests/test_phrase.py
git commit -m "feat: coincidencia de frase con alias y tolerancia a errores de ASR"
```

---

### Task 4: Puntuación y protocolo de embedder

**Files:**
- Create: `src/voiceid/scoring.py`
- Create: `src/voiceid/embedders/base.py`
- Test: `tests/test_scoring.py`
- Test: `tests/test_embedder_contract.py`

**Interfaces:**
- Consumes: nada
- Produces:
  - `cosine(a: np.ndarray, b: np.ndarray) -> float`
  - `MatchResult` (dataclass): `best_folder: str`, `best_name: str`, `similarity: float`, `ranking: list[tuple[str, float]]`
  - `rank(embedding: np.ndarray, enrollment: dict[str, np.ndarray], names: dict[str, str]) -> MatchResult`
  - `empty_enrollment_error()` → lanza `UnknownSpeakerError` si el diccionario está vacío
  - `SpeakerEmbedder` (Protocol con `name`, `dim`, `embed`)
  - `EmbedderNotAvailableError(Exception)`

- [ ] **Step 1: Escribir las pruebas que fallan**

```python
# tests/test_scoring.py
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
```

```python
# tests/test_embedder_contract.py
import numpy as np
import pytest

from voiceid.embedders.base import SpeakerEmbedder, EmbedderNotAvailableError

def test_xvector_cumple_el_protocolo():
    xv = pytest.importorskip("voiceid.embedders.xvector")
    cls = xv.XVectorTDNN
    assert hasattr(cls, "name") and hasattr(cls, "dim") and callable(cls.embed)

def test_ecapa_cumple_el_protocolo():
    ec = pytest.importorskip("voiceid.embedders.ecapa")
    cls = ec.ECAPATDNN
    assert hasattr(cls, "name") and hasattr(cls, "dim") and callable(cls.embed)

def test_registro_desconocido_lanza_error():
    from voiceid.embedders.registry import get_embedder
    with pytest.raises(EmbedderNotAvailableError):
        get_embedder("modelo_inventado")
```

- [ ] **Step 2: Ejecutar y verificar que fallan**

Run: `.venv/Scripts/python -m pytest tests/test_scoring.py tests/test_embedder_contract.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.scoring'`

- [ ] **Step 3: Implementar `scoring.py`**

```python
"""Comparación de embeddings por similitud coseno y ranking 1:N."""

from dataclasses import dataclass

import numpy as np

from voiceid.catalog import UnknownSpeakerError


@dataclass
class MatchResult:
    best_folder: str
    best_name: str
    similarity: float
    ranking: list[tuple[str, float]]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rank(
    embedding: np.ndarray,
    enrollment: dict[str, np.ndarray],
    names: dict[str, str],
) -> MatchResult:
    if not enrollment:
        raise UnknownSpeakerError(
            "No hay hablantes enrolados para este modelo. "
            "Ejecute scripts/enroll.py antes de verificar."
        )
    puntajes = [(folder, cosine(embedding, emb)) for folder, emb in enrollment.items()]
    puntajes.sort(key=lambda t: (-t[1], t[0]))
    mejor, score = puntajes[0]
    return MatchResult(
        best_folder=mejor,
        best_name=names.get(mejor, mejor),
        similarity=round(score, 6),
        ranking=[(f, round(s, 6)) for f, s in puntajes],
    )
```

- [ ] **Step 4: Implementar `embedders/base.py`**

```python
"""Contrato único que cumplen todos los modelos de voz intercambiables."""

from typing import Protocol

import numpy as np


class EmbedderNotAvailableError(Exception):
    """El modelo pedido no existe o sus pesos no se pudieron cargar."""


class SpeakerEmbedder(Protocol):
    """Un modelo que convierte audio en un vector de identidad de voz."""

    name: str  # "xvector" | "ecapa"
    dim: int   # 512 | 192

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Recibe audio mono float32 en [-1, 1] a 16 kHz. Devuelve vector L2-normalizado."""
        ...
```

- [ ] **Step 5: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_scoring.py -q`
Expected: PASS (7 pruebas). `tests/test_embedder_contract.py` se omite por `importorskip` hasta la tarea 5.

- [ ] **Step 6: Commit**

```bash
git add src/voiceid/scoring.py src/voiceid/embedders/base.py tests/test_scoring.py tests/test_embedder_contract.py
git commit -m "feat: similitud coseno, ranking 1:N y protocolo de embedder"
```

---

> **⛔ PUNTO DE GUARDA DE RAM.** Las tareas 0–4 no usan torch. Las tareas 5 y 7 sí: instalan PyTorch y modelos. **Antes de empezar la tarea 5, avisar al usuario y esperar confirmación** de que liberó memoria (se necesitan al menos 4 GB libres).

### Task 5: Embedders x-vector y ECAPA

**Files:**
- Create: `src/voiceid/embedders/xvector.py`
- Create: `src/voiceid/embedders/ecapa.py`
- Create: `src/voiceid/embedders/registry.py`
- Test: `tests/test_embedders_models.py`

**Interfaces:**
- Consumes: `embedders.base.SpeakerEmbedder`, `EmbedderNotAvailableError`, `audio.TARGET_SR`
- Produces:
  - `XVectorTDNN(name="xvector", dim=512, layer_map)` con `.embed(wav, sr)`
  - `ECAPATDNN(name="ecapa", dim=192, layer_map)` con `.embed(wav, sr)`
  - `get_embedder(model: str, device: str = "cpu") -> SpeakerEmbedder` (cachea por `(model, device)`)
  - `available_models() -> list[str]`

- [ ] **Step 1: Avisar al usuario y confirmar RAM**

Detener aquí. Pedir al usuario cerrar qemu/Discord si es necesario. Continuar solo con confirmación.

- [ ] **Step 2: Instalar las dependencias de modelos**

```bash
cd /d/REPOS/AlternativaAudios
uv pip install --python .venv -e ".[models]"
.venv/Scripts/python -c "import torch, speechbrain; print(torch.__version__, speechbrain.__version__)"
```

Expected: imprime las versiones sin error.

- [ ] **Step 3: Escribir la prueba que falla**

```python
# tests/test_embedders_models.py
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
```

- [ ] **Step 4: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_embedders_models.py -q -m models`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.embedders.xvector'`

- [ ] **Step 5: Implementar `xvector.py`**

```python
"""Alternativa principal: x-vector TDNN de SpeechBrain (512 dimensiones)."""

from typing import Any

import numpy as np

from voiceid.audio import TARGET_SR
from voiceid.embedders.base import EmbedderNotAvailableError

LAYER_MAP = [
    {"nombre": "Fbank (24 mels)", "descripcion": "Convierte el audio en 24 bandas de frecuencia perceptuales por cada 25 ms.", "salida": "T x 24"},
    {"nombre": "Normalización media-var", "descripcion": "Resta la media y divide por la desviación de todo el enunciado, para que no importe el volumen.", "salida": "T x 24"},
    {"nombre": "Bloque TDNN 1", "descripcion": "Convolución 1D sobre el tiempo (kernel 5) con 512 filtros; captura cambios de espectro cercanos.", "salida": "T x 512"},
    {"nombre": "Bloque TDNN 2", "descripcion": "Convolución dilatada (dilación 2) con 512 filtros; ensancha el contexto sin más parámetros.", "salida": "T x 512"},
    {"nombre": "Bloque TDNN 3", "descripcion": "Convolución dilatada (dilación 3) con 512 filtros; sigue ampliando el contexto temporal.", "salida": "T x 512"},
    {"nombre": "Bloque TDNN 4", "descripcion": "Convolución 1D (kernel 1) con 512 filtros que mezcla los 1500 canales previos.", "salida": "T x 512"},
    {"nombre": "Bloque TDNN 5", "descripcion": "Convolución 1D (kernel 1) con 1500 filtros; expande la representación antes del resumen.", "salida": "T x 1500"},
    {"nombre": "Pooling estadístico", "descripcion": "Resume la secuencia temporal en dos vectores: media y desviación estándar. Aquí se pierde el orden y queda la 'voz promedio'.", "salida": "3000"},
    {"nombre": "Capa densa de 512", "descripcion": "Proyección final que comprime el resumen a 512 números: la huella de voz.", "salida": "512"},
]

_PARAMS = {
    "tdnn_channels": [512, 512, 512, 512, 1500],
    "tdnn_kernel_sizes": [5, 3, 3, 1, 1],
    "tdnn_dilations": [1, 2, 3, 1, 1],
    "lin_neurons": 512,
}


class XVectorTDNN:
    name = "xvector"
    dim = 512
    layer_map = LAYER_MAP

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise EmbedderNotAvailableError(
                "Faltan torch o speechbrain. Instale con: uv pip install -e '.[models]'"
            ) from exc

        self._torch = torch
        self.device = device
        try:
            self._clf = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-xvect-voxceleb",
                savedir="pretrained_models/spkrec-xvect-voxceleb",
                run_opts={"device": device},
            )
        except Exception as exc:
            raise EmbedderNotAvailableError(
                f"No se pudo cargar spkrec-xvect-voxceleb: {exc}"
            ) from exc

    def embed(self, wav: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        from voiceid.audio import to_mono_16k

        wav = to_mono_16k(np.asarray(wav, dtype=np.float32), sr)
        tensor = self._torch.from_numpy(wav).unsqueeze(0)
        with self._torch.no_grad():
            emb = self._clf.encode_batch(tensor).squeeze()
        vec = emb.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norma = float(np.linalg.norm(vec))
        if norma <= 1e-12:
            raise EmbedderNotAvailableError("El modelo devolvió un embedding nulo.")
        return (vec / norma).astype(np.float32)
```

- [ ] **Step 6: Implementar `ecapa.py`**

```python
"""Referencia: ECAPA-TDNN de SpeechBrain (192 dimensiones)."""

import numpy as np

from voiceid.audio import TARGET_SR
from voiceid.embedders.base import EmbedderNotAvailableError

LAYER_MAP = [
    {"nombre": "Fbank (80 mels)", "descripcion": "Convierte el audio en 80 bandas de frecuencia, con más resolución que el x-vector.", "salida": "T x 80"},
    {"nombre": "Normalización media-var", "descripcion": "Iguala la estadística del enunciado para independizarse del volumen.", "salida": "T x 80"},
    {"nombre": "Bloque Res2Net 1 (dil. 1)", "descripcion": "Convolución 1D de 1024 canales con conexiones internas jerárquicas; cada bloque mira el espectro a varias escalas a la vez.", "salida": "T x 1024"},
    {"nombre": "Bloque Res2Net 2 (dil. 2)", "descripcion": "Igual que el anterior con dilatación 2; amplía el contexto temporal.", "salida": "T x 1024"},
    {"nombre": "Bloque Res2Net 3 (dil. 3)", "descripcion": "Igual que el anterior con dilatación 3; contexto aún más amplio.", "salida": "T x 1024"},
    {"nombre": "Concat + convolución 1x1", "descripcion": "Une las salidas de los tres bloques y las mezcla en un solo mapa de 1024 canales.", "salida": "T x 1024"},
    {"nombre": "SE-Res2Block", "descripcion": "Squeeze-Excitation: aprende qué canales son más informativos y los reescala. Aquí está la parte de 'atención' que el x-vector no tiene.", "salida": "T x 3072"},
    {"nombre": "Pooling con atención", "descripcion": "En vez de una media plana, aprende a ponderar los instantes: los tramos más característicos pesan más.", "salida": "3072"},
    {"nombre": "Capa densa de 192", "descripcion": "Proyección final a 192 números: la huella de voz, más compacta que la del x-vector.", "salida": "192"},
]


class ECAPATDNN:
    name = "ecapa"
    dim = 192
    layer_map = LAYER_MAP

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise EmbedderNotAvailableError(
                "Faltan torch o speechbrain. Instale con: uv pip install -e '.[models]'"
            ) from exc

        self._torch = torch
        self.device = device
        try:
            self._clf = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": device},
            )
        except Exception as exc:
            raise EmbedderNotAvailableError(
                f"No se pudo cargar spkrec-ecapa-voxceleb: {exc}"
            ) from exc

    def embed(self, wav: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        from voiceid.audio import to_mono_16k

        wav = to_mono_16k(np.asarray(wav, dtype=np.float32), sr)
        tensor = self._torch.from_numpy(wav).unsqueeze(0)
        with self._torch.no_grad():
            emb = self._clf.encode_batch(tensor).squeeze()
        vec = emb.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norma = float(np.linalg.norm(vec))
        if norma <= 1e-12:
            raise EmbedderNotAvailableError("El modelo devolvió un embedding nulo.")
        return (vec / norma).astype(np.float32)
```

- [ ] **Step 7: Implementar `registry.py`**

```python
"""Carga perezosa y cacheada de embedders por nombre."""

from voiceid.embedders.base import EmbedderNotAvailableError, SpeakerEmbedder

_REGISTRY: dict[str, str] = {
    "xvector": "voiceid.embedders.xvector:XVectorTDNN",
    "ecapa": "voiceid.embedders.ecapa:ECAPATDNN",
}

_CACHE: dict[tuple[str, str], SpeakerEmbedder] = {}


def available_models() -> list[str]:
    return list(_REGISTRY)


def get_embedder(model: str, device: str = "cpu") -> SpeakerEmbedder:
    if model not in _REGISTRY:
        raise EmbedderNotAvailableError(
            f"Modelo '{model}' no existe. Disponibles: {', '.join(available_models())}"
        )
    llave = (model, device)
    if llave not in _CACHE:
        ruta, clase = _REGISTRY[model].split(":")
        modulo = __import__(ruta, fromlist=[clase])
        _CACHE[llave] = getattr(modulo, clase)(device=device)
    return _CACHE[llave]
```

- [ ] **Step 8: Ejecutar las pruebas de modelos**

Run: `.venv/Scripts/python -m pytest tests/test_embedders_models.py tests/test_embedder_contract.py -q -m models`
Expected: PASS (o SKIP si no hay red para descargar los pesos la primera vez)

- [ ] **Step 9: Ejecutar toda la suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: PASS en todo, con los de modelos ejecutados o saltados.

- [ ] **Step 10: Commit**

```bash
git add src/voiceid/embedders/ tests/test_embedders_models.py
git commit -m "feat: embedders x-vector (512-d) y ECAPA (192-d) intercambiables"
```

---

### Task 6: Enrolamiento de huellas

**Files:**
- Create: `src/voiceid/enroll.py`
- Create: `scripts/enroll.py`
- Test: `tests/test_enroll.py`

**Interfaces:**
- Consumes: `catalog`, `audio.preprocess_file`, `embedders.registry.get_embedder`, `scoring.cosine`
- Produces:
  - `Splits` (dataclass de constantes de partición): `ENROLL_DAY=1`, `ENROLL_PHRASES=range(6,16)`, `CALIB_DAY=1`, `CALIB_PHRASES=range(6,11)`, `TEST_DAY=2`, `TEST_PHRASES=range(1,6)`, `ENROLL_MIC="MicA"`, `CALIB_MIC="MicB"`, `TEST_MIC="MicB"`
  - `paths_for(folder, day, phrases, mic, root) -> list[Path]`
  - `enroll_participant(embedder, folder, root=DATA_ROOT) -> tuple[np.ndarray, list[str]]`
  - `enroll_all(embedder, out_dir) -> dict` (escribe `.npz` por persona y `threshold.json` inicial con `0.0`)
  - `load_enrollment(model, out_dir) -> tuple[dict[str, np.ndarray], dict[str, str]]`
  - `load_threshold(model, out_dir) -> float`
  - `MissingDataError(Exception)`
  - `DATA_ROOT = Path("data/raw/Dataset voz")`

- [ ] **Step 1: Escribir la prueba que falla (sin modelos, con embedder falso)**

```python
# tests/test_enroll.py
import numpy as np
import pytest

import voiceid.enroll as enroll_mod
from voiceid.enroll import (
    enroll_participant, enroll_all, load_enrollment, load_threshold,
    load_threshold_for, MissingDataError, paths_for, Splits,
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


def test_enroll_all_escribe_npz_y_umbral(tmp_path, monkeypatch):
    monkeypatch.setattr(enroll_mod, "DATA_ROOT", tmp_path / "data")
    (tmp_path / "data").mkdir()
    for folder in ["ana", "andrea"]:
        d = tmp_path / "data" / folder
        d.mkdir()
        for dia in (1, 2):
            for fr in range(1, 16):
                for mic in ("MicA", "MicB"):
                    _wav(d / f"{folder}-Frase{fr}-Dia{dia}-{mic}.wav", 0.5)

    tabla = {
        "ana": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "andrea": np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    }
    from voiceid.catalog import enrolled_participants
    monkeypatch.setattr(
        enroll_mod, "enrolled_participants",
        lambda: [p for p in enrolled_participants() if p.folder in tabla],
    )
    out = tmp_path / "artifacts"
    enroll_all(EmbedderFalso(tabla), out)

    embs, names = load_enrollment("fake", out)
    assert set(embs) == {"ana", "andrea"}
    assert embs["ana"].shape == (8,)
    assert abs(float(np.linalg.norm(embs["ana"])) - 1.0) < 1e-5
    assert names["ana"] == "Ana Paulina"
    assert load_threshold("fake", out) == 0.0


def _wav(path, seg):
    import wave
    import numpy as np
    sr = 16000
    t = np.arange(int(seg * sr)) / sr
    data = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((data * 32767).astype(np.int16).tobytes())
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_enroll.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.enroll'`

- [ ] **Step 3: Implementar `enroll.py`**

```python
"""Construcción y carga de huellas de voz y umbrales."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.catalog import PARTICIPANTS, enrolled_participants
from voiceid.embedders.registry import get_embedder

DATA_ROOT = Path("data/raw/Dataset voz")
ARTIFACTS_ROOT = Path("artifacts/voices")


class MissingDataError(Exception):
    """Faltan archivos del dataset para la operación pedida."""


@dataclass(frozen=True)
class Splits:
    ENROLL_DAY = 1
    ENROLL_PHRASES = tuple(range(6, 16))
    ENROLL_MIC = "MicA"
    CALIB_DAY = 1
    CALIB_PHRASES = tuple(range(6, 11))
    CALIB_MIC = "MicB"
    TEST_DAY = 2
    TEST_PHRASES = tuple(range(1, 6))
    TEST_MIC = "MicB"


def paths_for(folder, day, phrases, mic, root=None):
    root = DATA_ROOT if root is None else root
    if folder not in PARTICIPANTS:
        raise ValueError(f"Participante '{folder}' no existe en el catálogo.")
    base = Path(root) / folder
    rutas = [base / f"{folder}-Frase{fr}-Dia{day}-{mic}.wav" for fr in phrases]
    faltan = [r.name for r in rutas if not r.exists()]
    if faltan:
        raise MissingDataError(
            f"Faltan {len(faltan)} archivos para '{folder}' "
            f"(día {day}, {mic}): {', '.join(faltan[:3])}..."
        )
    return rutas


def _duration_weight(seconds: float) -> float:
    """Raíz de la duración: un audio largo pesa más, sin dominar por completo."""
    return float(np.sqrt(max(seconds, 0.25)))


def enroll_participant(embedder, folder, root=None):
    rutas = paths_for(folder, Splits.ENROLL_DAY, Splits.ENROLL_PHRASES,
                      Splits.ENROLL_MIC, root)
    acumulado = np.zeros(embedder.dim, dtype=np.float64)
    total_peso = 0.0
    usados = []
    for ruta in rutas:
        wav = preprocess_file(ruta)
        vec = embedder.embed(wav, 16000).astype(np.float64)
        peso = _duration_weight(len(wav) / 16000)
        acumulado += peso * vec
        total_peso += peso
        usados.append(str(ruta))
    if total_peso <= 0:
        raise MissingDataError(f"No se pudo enrolar a '{folder}': sin audio útil.")
    huella = acumulado / total_peso
    huella /= np.linalg.norm(huella)
    return huella.astype(np.float32), usados


def enroll_all(embedder, out_dir=ARTIFACTS_ROOT, root=None):
    destino = Path(out_dir) / embedder.name
    destino.mkdir(parents=True, exist_ok=True)
    resumen = {}
    for p in enrolled_participants():
        huella, usados = enroll_participant(embedder, p.folder, root)
        np.savez(
            destino / f"{p.folder}.npz",
            embedding=huella, name=p.name, group=p.group,
            dim=huella.shape[0], sources=np.array(usados),
        )
        resumen[p.folder] = {"name": p.name, "dim": int(huella.shape[0]),
                             "n_audios": len(usados)}
    umbral = destino / "threshold.json"
    if not umbral.exists():
        umbral.write_text(json.dumps(
            {"model": embedder.name, "threshold": 0.0, "eer": None,
             "note": "sin calibrar; ejecute scripts/evaluate.py"}, ensure_ascii=False, indent=2
        ), encoding="utf-8")
    return resumen


def load_enrollment(model, out_dir=ARTIFACTS_ROOT):
    base = Path(out_dir) / model
    if not base.is_dir():
        raise MissingDataError(
            f"No hay huellas para el modelo '{model}' en {base}. "
            "Ejecute scripts/enroll.py."
        )
    embs, names = {}, {}
    for f in sorted(base.glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        embs[f.stem] = d["embedding"].astype(np.float32)
        names[f.stem] = str(d["name"])
    if not embs:
        raise MissingDataError(f"El directorio {base} no contiene huellas.")
    return embs, names


def load_threshold(model, out_dir=ARTIFACTS_ROOT):
    ruta = Path(out_dir) / model / "threshold.json"
    if not ruta.exists():
        return 0.0
    return float(json.loads(ruta.read_text(encoding="utf-8"))["threshold"])


def load_threshold_for(model, out_dir=ARTIFACTS_ROOT):
    """Alias explícito para uso desde la API."""
    return load_threshold(model, out_dir)


def save_threshold(model, threshold, eer=None, auc=None, out_dir=ARTIFACTS_ROOT):
    ruta = Path(out_dir) / model / "threshold.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(
        {"model": model, "threshold": round(float(threshold), 4),
         "eer": None if eer is None else round(float(eer), 4),
         "auc": None if auc is None else round(float(auc), 4)},
        ensure_ascii=False, indent=2,
    ), encoding="utf-8")
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_enroll.py -q`
Expected: PASS (7 pruebas). Sin torch.

- [ ] **Step 5: Escribir `scripts/enroll.py`**

```python
"""Enrola a los 17 participantes internos con el modelo indicado."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceid.embedders.registry import available_models, get_embedder
from voiceid.enroll import enroll_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=available_models() + ["all"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    modelos = available_models() if args.model == "all" else [args.model]
    for m in modelos:
        print(f"[{m}] cargando modelo...", flush=True)
        emb = get_embedder(m, device=args.device)
        print(f"[{m}] enrolado {len(enroll_all(emb))} participantes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Enrolar de verdad y verificar**

```bash
.venv/Scripts/python scripts/enroll.py --model all
ls artifacts/voices/xvector | head -5
.venv/Scripts/python -m pytest -q
```

Expected: 17 `.npz` por modelo, más `threshold.json`. Suite en verde.

- [ ] **Step 7: Commit**

```bash
git add src/voiceid/enroll.py scripts/enroll.py tests/test_enroll.py
git commit -m "feat: enrolamiento de huellas por participante con particiones sin fuga"
```

---

### Task 7: Transcripción con faster-whisper

**Files:**
- Create: `src/voiceid/asr.py`
- Test: `tests/test_asr.py`

**Interfaces:**
- Consumes: `audio.preprocess_file`
- Produces:
  - `Transcriber(model_size="small", device="cpu", compute_type="int8")`
  - `.transcribe(audio: str | Path | np.ndarray) -> str` (texto normalizado en minúsculas sin puntuación)
  - `get_transcriber(model_size="small", device="cpu") -> Transcriber` (cacheado)
  - `AsrNotAvailableError(Exception)`

- [ ] **Step 1: Avisar de RAM (faster-whisper small ≈ 500 MB–1 GB en int8)**

Confirmar con el usuario antes de descargar el modelo.

- [ ] **Step 2: Escribir la prueba que falla**

```python
# tests/test_asr.py
import numpy as np
import pytest

from voiceid.asr import Transcriber, AsrNotAvailableError
from voiceid.textnorm import normalize_text


def test_transcribe_audio_vacio_no_revienta():
    t = Transcriber.__new__(Transcriber)  # sin cargar modelo
    t.model = None
    with pytest.raises(AsrNotAvailableError):
        t.transcribe(np.zeros(0, dtype=np.float32))

@pytest.mark.models
def test_transcribe_devuelve_texto_en_minusculas_sin_puntuacion():
    from voiceid.catalog import PARTICIPANTS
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
```

- [ ] **Step 3: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_asr.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.asr'`

- [ ] **Step 4: Implementar `asr.py`**

```python
"""Transcripción de audio con faster-whisper."""

from pathlib import Path

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.textnorm import normalize_text


class AsrNotAvailableError(Exception):
    """El modelo de ASR no está disponible."""


class Transcriber:
    def __init__(self, model_size: str = "small", device: str = "cpu",
                 compute_type: str = "int8"):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AsrNotAvailableError(
                "Falta faster-whisper. Instale con: uv pip install -e '.[models]'"
            ) from exc
        try:
            self.model = WhisperModel(model_size, device=device,
                                      compute_type=compute_type)
        except Exception as exc:
            raise AsrNotAvailableError(
                f"No se pudo cargar Whisper '{model_size}': {exc}"
            ) from exc

    def transcribe(self, audio: str | Path | np.ndarray) -> str:
        if self.model is None:
            raise AsrNotAvailableError("Transcriber sin modelo cargado.")

        if isinstance(audio, np.ndarray):
            wav = np.asarray(audio, dtype=np.float32)
            if len(wav) == 0:
                raise AsrNotAvailableError("Audio vacío para transcribir.")
        else:
            try:
                wav = preprocess_file(audio)
            except Exception as exc:
                raise AsrNotAvailableError(f"No se pudo leer el audio: {exc}") from exc

        segmentos, _ = self.model.transcribe(
            wav, language="es", beam_size=5, vad_filter=False,
        )
        texto = " ".join(seg.text for seg in segmentos)
        return normalize_text(texto)


_CACHE: dict[tuple[str, str], Transcriber] = {}


def get_transcriber(model_size: str = "small", device: str = "cpu") -> Transcriber:
    llave = (model_size, device)
    if llave not in _CACHE:
        _CACHE[llave] = Transcriber(model_size=model_size, device=device)
    return _CACHE[llave]
```

- [ ] **Step 5: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_asr.py -q -m "models or not models"`
Expected: PASS (el de audio vacío siempre; el de Whisper si el modelo ya está descargado)

- [ ] **Step 6: Verificar transcripción real**

```bash
.venv/Scripts/python -c "
import sys; sys.path.insert(0,'src')
from voiceid.asr import Transcriber
t=Transcriber()
print(t.transcribe('data/raw/Dataset voz/ana/ana-Frase1-Dia2-MicB.wav'))
"
```

Expected: algo como `yo soy ana paulina y mi voz es mi clave de acceso al sistema`

- [ ] **Step 7: Commit**

```bash
git add src/voiceid/asr.py tests/test_asr.py
git commit -m "feat: transcripción con faster-whisper small en int8"
```

---

### Task 8: Decisión conjunta

**Files:**
- Create: `src/voiceid/verify.py`
- Test: `tests/test_verify.py`

**Interfaces:**
- Consumes: `catalog.resolve_participant`, `catalog.UnknownSpeakerError`, `phrase.match_phrase`, `scoring.rank`, `enroll.load_enrollment`, `enroll.load_threshold`, `asr.get_transcriber`, `audio.preprocess_file`, `embedders.registry.get_embedder`
- Produces:
  - `VerifyResult` (dataclass): `decision`, `phrase_ok`, `speaker_ok`, `reason`, `declared`, `declared_folder`, `transcript`, `best_match`, `similarity`, `threshold`, `model`, `timings_ms`, `phrase_similarity`
  - `decide(phrase_ok, speaker_ok, declared_name, best_match) -> tuple[str, str]` (función pura, testeable)
  - `verify(audio_path, declared_name, model="xvector", phrase_id=1, device="cpu", ...) -> VerifyResult`

- [ ] **Step 1: Escribir la prueba que falla (solo la función pura)**

```python
# tests/test_verify.py
import pytest

from voiceid.catalog import UnknownSpeakerError, resolve_participant
from voiceid.verify import decide, VerifyResult

def test_ambas_ok_acepta():
    d, r = decide(True, True, "Ana Paulina", "Ana Paulina")
    assert d == "accept"
    assert "verificad" in r.lower() or "correct" in r.lower()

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
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_verify.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.verify'`

- [ ] **Step 3: Implementar `verify.py`**

```python
"""Decisión conjunta: frase + identidad de voz."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.catalog import UnknownSpeakerError, resolve_participant
from voiceid.embedders.registry import get_embedder
from voiceid.enroll import load_enrollment, load_threshold
from voiceid.phrase import match_phrase


@dataclass
class VerifyResult:
    decision: str          # "accept" | "reject"
    phrase_ok: bool
    speaker_ok: bool
    reason: str
    declared: str
    declared_folder: str
    transcript: str
    best_match: str
    similarity: float
    threshold: float
    model: str
    phrase_similarity: float = 0.0
    ranking: list[tuple[str, float]] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


def decide(phrase_ok: bool, speaker_ok: bool, declared_name: str,
           best_match: str) -> tuple[str, str]:
    """Función pura: los cuatro resultados posibles y su motivo."""
    if phrase_ok and speaker_ok:
        return "accept", (
            f"Verificado: la frase es correcta y la voz corresponde a {declared_name}."
        )
    if phrase_ok and not speaker_ok:
        return "reject", (
            f"La frase es correcta, pero la voz no corresponde a {declared_name}."
        )
    if not phrase_ok and speaker_ok:
        return "reject", (
            f"La voz corresponde a {declared_name}, pero la frase no coincide."
        )
    return "reject", "Ni la frase ni la voz coinciden."


def verify(
    audio_path: str | Path,
    declared_name: str,
    model: str = "xvector",
    phrase_id: int = 1,
    device: str = "cpu",
    transcriber=None,
    embedder=None,
) -> VerifyResult:
    t0 = time.perf_counter()

    participante = resolve_participant(declared_name)
    if participante is None:
        from voiceid.catalog import enrolled_participants
        raise UnknownSpeakerError(
            f"'{declared_name}' no está en el catálogo. Nombres válidos: "
            + ", ".join(p.name for p in enrolled_participants())
        )
    if not participante.enrolled:
        raise UnknownSpeakerError(
            f"'{participante.name}' es participante externo y no tiene huella enrolada."
        )

    enrollments, names = load_enrollment(model)
    umbral = load_threshold(model)

    wav = preprocess_file(audio_path)
    t_pre = time.perf_counter()

    if transcriber is None:
        from voiceid.asr import get_transcriber
        transcriber = get_transcriber(device=device)
    transcript = transcriber.transcribe(wav)
    t_asr = time.perf_counter()

    frase = match_phrase(transcript, participante, phrase_id=phrase_id)

    if embedder is None:
        embedder = get_embedder(model, device=device)
    vector = embedder.embed(wav, 16000)
    t_emb = time.perf_counter()

    from voiceid.scoring import rank
    match = rank(vector, enrollments, names)
    speaker_ok = (match.best_folder == participante.folder
                  and match.similarity >= umbral)
    decision, reason = decide(frase.ok, speaker_ok, participante.name, match.best_name)
    t_fin = time.perf_counter()

    return VerifyResult(
        decision=decision,
        phrase_ok=frase.ok,
        speaker_ok=speaker_ok,
        reason=reason,
        declared=participante.name,
        declared_folder=participante.folder,
        transcript=transcript,
        best_match=match.best_name,
        similarity=match.similarity,
        threshold=umbral,
        model=model,
        phrase_similarity=frase.similarity,
        ranking=match.ranking,
        timings_ms={
            "preprocess": round((t_pre - t0) * 1000, 1),
            "asr": round((t_asr - t_pre) * 1000, 1),
            "embed": round((t_emb - t_asr) * 1000, 1),
            "total": round((t_fin - t0) * 1000, 1),
        },
    )
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_verify.py -q`
Expected: PASS (6 pruebas)

- [ ] **Step 5: Prueba de humo real con un audio positivo y uno impostor**

```bash
.venv/Scripts/python -c "
import sys; sys.path.insert(0,'src')
from voiceid.verify import verify
r = verify('data/raw/Dataset voz/ana/ana-Frase1-Dia2-MicB.wav','Ana Paulina','xvector')
print(r.decision, r.phrase_ok, r.speaker_ok, r.best_match, r.similarity, r.threshold)
print(r.reason)
"
```

Expected: `accept True True Ana Paulina <sim> 0.0` — con umbral 0.0 todo pasa la identidad; la frase debe pasar igual. Anotar la similitud para la calibración.

- [ ] **Step 6: Commit**

```bash
git add src/voiceid/verify.py tests/test_verify.py
git commit -m "feat: decisión conjunta frase + identidad con motivos explícitos"
```

---

### Task 9: Evaluación y calibración del umbral

**Files:**
- Create: `src/voiceid/evaluate.py`
- Create: `scripts/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `enroll.paths_for`, `enroll.enroll_participant`, `enroll.save_threshold`, `enroll.load_enrollment`, `audio.preprocess_file`, `scoring.cosine`, `catalog`
- Produces:
  - `eer_threshold(genuine: list[float], impostor: list[float]) -> tuple[float, float]` (umbral, EER)
  - `auc(genuine, impostor) -> float`
  - `far_frr(genuine, impostor, threshold) -> tuple[float, float]`
  - `evaluate_model(model, device="cpu", limit=None, embedder=None) -> dict` con claves `model`, `threshold`, `eer`, `auc`, `far`, `frr`, `confusion`, `identity_1n_accuracy`, `phrase`, `n_genuine`, `n_impostor`
  - `ParticipantMissingError` reutiliza `MissingDataError`

- [ ] **Step 1: Escribir la prueba de las métricas puras**

```python
# tests/test_evaluate.py
import pytest

from voiceid.evaluate import eer_threshold, auc, far_frr

def test_eer_perfecto_separado():
    genuino = [0.9, 0.85, 0.88]
    impostor = [0.2, 0.15, 0.25]
    thr, eer = eer_threshold(genuino, impostor)
    assert 0.25 < thr < 0.85
    assert eer == 0.0

def test_eer_solapado_es_positivo():
    genuino = [0.7, 0.5, 0.6]
    impostor = [0.55, 0.65, 0.4]
    thr, eer = eer_threshold(genuino, impostor)
    assert 0.0 < eer <= 0.5

def test_auc_perfecto_es_uno():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0

def test_auc_invertido_es_cero():
    assert auc([0.1, 0.2], [0.9, 0.8]) == 0.0

def test_auc_solapado_entre_cero_y_uno():
    a = auc([0.5, 0.6], [0.55, 0.45])
    assert 0.0 < a < 1.0

def test_far_frr():
    far, frr = far_frr([0.9, 0.9], [0.1, 0.1], 0.5)
    assert far == 0.0 and frr == 0.0
    far, frr = far_frr([0.9, 0.9], [0.1, 0.1], 0.95)
    assert far == 0.0 and frr == 1.0

def test_eer_con_lista_vacia_no_revienta():
    thr, eer = eer_threshold([], [])
    assert thr == 0.0
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_evaluate.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.evaluate'`

- [ ] **Step 3: Implementar `evaluate.py`**

```python
"""Evaluación por ramas y calibración del umbral por EER."""

from collections import defaultdict

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.catalog import PARTICIPANTS, enrolled_participants
from voiceid.embedders.registry import get_embedder
from voiceid.enroll import (Splits, MissingDataError, enroll_participant,
                            load_enrollment, paths_for, save_threshold)
from voiceid.scoring import cosine


def _grid(paso=0.01):
    return np.round(np.arange(0.0, 1.0 + paso, paso), 4)


def eer_threshold(genuine, impostor):
    """Barre umbrales y devuelve el que minimiza |FAR - FRR|."""
    if not genuine or not impostor:
        return 0.0, 0.0
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    mejor_thr, mejor_eer = 0.0, 1.0
    for thr in _grid():
        frr = float((g < thr).mean())
        far = float((i >= thr).mean())
        eer = (frr + far) / 2.0
        if eer < mejor_eer:
            mejor_eer, mejor_thr = eer, float(thr)
    return round(mejor_thr, 4), round(mejor_eer, 6)


def auc(genuine, impostor):
    if not genuine or not impostor:
        return 0.0
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    comparaciones = (g[:, None] > i[None, :]).mean()
    empates = (g[:, None] == i[None, :]).mean()
    return round(float(comparaciones + 0.5 * empates), 6)


def far_frr(genuine, impostor, threshold):
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    frr = float((g < threshold).mean()) if len(g) else 0.0
    far = float((i >= threshold).mean()) if len(i) else 0.0
    return round(far, 6), round(frr, 6)


def _embeddings_para(folder, day, frases, mic, embedder, limite=None):
    rutas = paths_for(folder, day, frases, mic)
    if limite:
        rutas = rutas[:limite]
    salida = []
    for r in rutas:
        wav = preprocess_file(r)
        salida.append((r.name, embedder.embed(wav, 16000)))
    return salida


def evaluate_model(model, device="cpu", limit=None, embedder=None):
    if embedder is None:
        embedder = get_embedder(model, device=device)

    internos = [p for p in enrolled_participants()]
    externos = [p for p in PARTICIPANTS.values() if not p.enrolled]

    huellas = {}
    for p in internos:
        try:
            h, _ = enroll_participant(embedder, p.folder)
            huellas[p.folder] = h
        except MissingDataError:
            continue

    # --- Calibración: Día 1, frases 6-10, MicB (canal distinto al de enrolamiento)
    genuinos_cal, impostores_cal = [], []
    for p in internos:
        if p.folder not in huellas:
            continue
        try:
            audios = _embeddings_para(p.folder, Splits.CALIB_DAY,
                                      Splits.CALIB_PHRASES, Splits.CALIB_MIC,
                                      embedder, limite=limit)
        except MissingDataError:
            continue
        for _, vec in audios:
            genuinos_cal.append(cosine(vec, huellas[p.folder]))
            for otra, h in huellas.items():
                if otra != p.folder:
                    impostores_cal.append(cosine(vec, h))

    umbral, eer = eer_threshold(genuinos_cal, impostores_cal)
    metrica_auc = auc(genuinos_cal, impostores_cal)
    far, frr = far_frr(genuinos_cal, impostores_cal, umbral)

    # --- Prueba: Día 2, frases 1-5, MicB (flujo real, otro día)
    aciertos_1n = 0
    total_1n = 0
    confusion = defaultdict(lambda: defaultdict(int))
    for p in internos:
        if p.folder not in huellas:
            continue
        try:
            audios = _embeddings_para(p.folder, Splits.TEST_DAY,
                                      Splits.TEST_PHRASES, Splits.TEST_MIC,
                                      embedder, limite=limit)
        except MissingDataError:
            continue
        for _, vec in audios:
            puntajes = {f: cosine(vec, h) for f, h in huellas.items()}
            ganador = max(puntajes, key=lambda k: (puntajes[k], k))
            confusion[p.folder][ganador] += 1
            total_1n += 1
            if ganador == p.folder and puntajes[ganador] >= umbral:
                aciertos_1n += 1

    # --- Impostores externos: se declaran como un interno y deben ser rechazados
    rechazos_correctos, total_ext = 0, 0
    for e in externos:
        try:
            audios = _embeddings_para(e.folder, 1, (1, 2, 3), "MicA",
                                      embedder, limite=limit)
        except MissingDataError:
            try:
                audios = _embeddings_para(e.folder, 2, (1, 2, 3), "MicA",
                                          embedder, limite=limit)
            except MissingDataError:
                continue
        for _, vec in audios:
            puntajes = {f: cosine(vec, h) for f, h in huellas.items()}
            ganador = max(puntajes, key=lambda k: (puntajes[k], k))
            total_ext += 1
            if puntajes[ganador] < umbral:
                rechazos_correctos += 1

    save_threshold(model, umbral, eer=eer, auc=metrica_auc)

    return {
        "model": model,
        "dim": embedder.dim,
        "threshold": umbral,
        "eer": eer,
        "auc": metrica_auc,
        "far": far,
        "frr": frr,
        "n_genuine": len(genuinos_cal),
        "n_impostor": len(impostores_cal),
        "identity_1n_accuracy": round(aciertos_1n / total_1n, 4) if total_1n else 0.0,
        "n_test_1n": total_1n,
        "external_rejection_rate": (round(rechazos_correctos / total_ext, 4)
                                    if total_ext else None),
        "n_external": total_ext,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "note": (
            "El caso 'frase correcta con voz de otra persona' no está grabado: "
            "cada participante grabó su propio nombre. Las ramas se evalúan por separado."
        ),
    }
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_evaluate.py -q`
Expected: PASS (7 pruebas)

- [ ] **Step 5: Escribir `scripts/evaluate.py`**

```python
"""Calibra el umbral y evalúa un modelo sobre el dataset."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceid.embedders.registry import available_models, get_embedder
from voiceid.evaluate import evaluate_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=available_models() + ["all"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=None,
                    help="Limita audios por persona (para pruebas rápidas)")
    ap.add_argument("--out", default="artifacts/reports")
    args = ap.parse_args()

    modelos = available_models() if args.model == "all" else [args.model]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for m in modelos:
        print(f"[{m}] evaluando...", flush=True)
        rep = evaluate_model(m, device=args.device, limit=args.limit,
                             embedder=get_embedder(m, device=args.device))
        ruta = Path(args.out) / f"{m}.json"
        ruta.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: rep[k] for k in
                          ("model", "threshold", "eer", "auc", "far", "frr",
                           "identity_1n_accuracy", "external_rejection_rate")},
                         ensure_ascii=False, indent=2))
        print(f"[{m}] reporte en {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Ejecutar con un límite pequeño primero**

```bash
.venv/Scripts/python scripts/evaluate.py --model xvector --limit 2
```

Expected: JSON con `threshold` distinto de 0.0 y `eer` calculado.

- [ ] **Step 7: Ejecución completa**

```bash
.venv/Scripts/python scripts/evaluate.py --model all
```

Expected: dos reportes en `artifacts/reports/`, umbrales guardados.

- [ ] **Step 8: Commit**

```bash
git add src/voiceid/evaluate.py scripts/evaluate.py tests/test_evaluate.py
git commit -m "feat: evaluación por ramas con calibración de umbral por EER"
```

---

### Task 10: API HTTP

**Files:**
- Create: `src/voiceid/api.py`
- Create: `scripts/serve.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `verify.verify`, `enroll.load_enrollment`, `enroll.load_threshold`, `embedders.registry`, `catalog`
- Produces:
  - `app` (FastAPI)
  - `GET /api/health` → `{"status": "ok", "models": {...}, "asr": bool}`
  - `GET /api/models` → `[{"name","dim","threshold"}]`
  - `GET /api/speakers?model=` → `[{"folder","name","group"}]`
  - `POST /api/verify` (multipart `audio`, form `declared_name`, `model`) → `VerifyResult` serializado
  - `POST /api/identify` (multipart `audio`, form `model`) → ranking 1:N sin nombre declarado
  - `GET /api/eval?model=` → reporte guardado
  - Errores en formato `{"error": {"code","message"}}`

- [ ] **Step 1: Escribir la prueba que falla (sin modelos)**

```python
# tests/test_api.py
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
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((data * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "status" in r.json()


def test_models_lista_xvector_y_ecapa():
    r = client.get("/api/models")
    assert r.status_code == 200
    nombres = {m["name"] for m in r.json()}
    assert nombres == {"xvector", "ecapa"}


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
    assert "<title>" in r.text.lower() or "voiceid" in r.text.lower()
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python -m pytest tests/test_api.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'voiceid.api'`

- [ ] **Step 3: Implementar `api.py`**

```python
"""API HTTP del sistema de verificación."""

import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voiceid.audio import (AudioError, AudioTooShortError, NoSpeechError)
from voiceid.catalog import PARTICIPANTS, UnknownSpeakerError, enrolled_participants
from voiceid.embedders.base import EmbedderNotAvailableError
from voiceid.embedders.registry import available_models, get_embedder

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
ARTIFACTS = Path("artifacts")

app = FastAPI(title="voiceid", version="0.1.0")


def _error(code: str, message: str, status: int = 400):
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


@app.get("/")
def index():
    pagina = WEB_DIR / "index.html"
    if not pagina.exists():
        return _error("NOT_FOUND", "Falta web/index.html", 404)
    return FileResponse(pagina)


@app.get("/api/health")
def health():
    from voiceid.embedders.registry import _CACHE
    return {
        "status": "ok",
        "models": sorted({m for m, _ in _CACHE}),
        "asr": _asr_loaded(),
        "enrolled": {m: _count(m) for m in available_models()},
    }


def _asr_loaded() -> bool:
    from voiceid.asr import _CACHE
    return bool(_CACHE)


def _count(model: str) -> int:
    base = ARTIFACTS / "voices" / model
    return len(list(base.glob("*.npz"))) if base.is_dir() else 0


@app.get("/api/models")
def models():
    from voiceid.enroll import load_threshold
    salida = []
    for m in available_models():
        try:
            dim = get_embedder(m).dim
        except Exception:
            dim = {"xvector": 512, "ecapa": 192}[m]
        salida.append({"name": m, "dim": dim, "threshold": load_threshold(m)})
    return salida


@app.get("/api/speakers")
def speakers(model: str = "xvector"):
    from voiceid.enroll import load_enrollment
    try:
        embs, names = load_enrollment(model)
    except Exception as exc:
        return _error("NOT_ENROLLED", str(exc))
    return [
        {"folder": f, "name": names[f], "group": PARTICIPANTS[f].group}
        for f in sorted(embs)
    ]


@app.post("/api/verify")
async def verify_endpoint(
    audio: UploadFile = File(...),
    declared_name: str = Form(...),
    model: str = Form("xvector"),
    phrase_id: int = Form(1),
    device: str = Form("cpu"),
):
    if model not in available_models():
        return _error("MODEL_NOT_AVAILABLE",
                      f"Modelo '{model}'. Disponibles: {', '.join(available_models())}")
    from voiceid.verify import verify as _verify

    ruta = await _guardar_temporal(audio)
    try:
        res = _verify(ruta, declared_name, model=model,
                      phrase_id=phrase_id, device=device)
        return _serializar(res)
    except UnknownSpeakerError as exc:
        return _error("UNKNOWN_SPEAKER", str(exc))
    except (AudioTooShortError,) as exc:
        return _error("AUDIO_TOO_SHORT", str(exc))
    except NoSpeechError as exc:
        return _error("NO_SPEECH", str(exc))
    except AudioError as exc:
        return _error("AUDIO_INVALID", str(exc))
    except EmbedderNotAvailableError as exc:
        return _error("MODEL_DOWNLOAD_FAILED", str(exc))
    finally:
        Path(ruta).unlink(missing_ok=True)


@app.post("/api/identify")
async def identify_endpoint(
    audio: UploadFile = File(...),
    model: str = Form("xvector"),
    device: str = Form("cpu"),
):
    if model not in available_models():
        return _error("MODEL_NOT_AVAILABLE", f"Modelo '{model}' no existe.")
    from voiceid.audio import preprocess_file
    from voiceid.enroll import load_enrollment, load_threshold
    from voiceid.scoring import rank

    ruta = await _guardar_temporal(audio)
    try:
        wav = preprocess_file(ruta)
        emb = get_embedder(model, device=device)
        vec = emb.embed(wav, 16000)
        embs, names = load_enrollment(model)
        m = rank(vec, embs, names)
        return {"best_folder": m.best_folder, "best_name": m.best_name,
                "similarity": m.similarity, "threshold": load_threshold(model),
                "ranking": m.ranking, "model": model}
    except (AudioError,) as exc:
        return _error("AUDIO_INVALID", str(exc))
    except Exception as exc:
        return _error("IDENTIFY_FAILED", str(exc))
    finally:
        Path(ruta).unlink(missing_ok=True)


@app.get("/api/eval")
def eval_report(model: str = "xvector"):
    ruta = ARTIFACTS / "reports" / f"{model}.json"
    if not ruta.exists():
        return _error("NO_REPORT",
                      f"No hay reporte para '{model}'. Ejecute scripts/evaluate.py.", 404)
    return json.loads(ruta.read_text(encoding="utf-8"))


@app.get("/api/layers")
def layers(model: str = "xvector"):
    if model not in available_models():
        return _error("MODEL_NOT_AVAILABLE", f"Modelo '{model}' no existe.")
    mod = __import__(f"voiceid.embedders.{model}", fromlist=["LAYER_MAP"])
    return {"model": model, "dim": get_embedder(model).dim, "layers": mod.LAYER_MAP}


async def _guardar_temporal(audio: UploadFile) -> str:
    contenido = await audio.read()
    if not contenido:
        raise AudioError("El archivo de audio está vacío.")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(contenido)
    tmp.close()
    return tmp.name


def _serializar(res) -> dict:
    return {
        "decision": res.decision,
        "phrase_ok": res.phrase_ok,
        "speaker_ok": res.speaker_ok,
        "reason": res.reason,
        "declared": res.declared,
        "declared_folder": res.declared_folder,
        "transcript": res.transcript,
        "scores": {
            "best_match": res.best_match,
            "similarity": res.similarity,
            "threshold": res.threshold,
            "ranking": res.ranking,
        },
        "phrase_similarity": res.phrase_similarity,
        "model": res.model,
        "timings_ms": res.timings_ms,
    }


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
```

- [ ] **Step 4: Ejecutar las pruebas**

Run: `.venv/Scripts/python -m pytest tests/test_api.py -q`
Expected: PASS (7 pruebas, con la de hablantes ejecutada o saltada)

- [ ] **Step 5: Escribir `scripts/serve.py`**

```python
"""Levanta la API y la página de prueba."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()
    uvicorn.run("voiceid.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Prueba de humo del servidor**

```bash
.venv/Scripts/python scripts/serve.py --port 8000 &
sleep 3
curl -s http://127.0.0.1:8000/api/health
curl -s http://127.0.0.1:8000/api/models
```

Expected: JSON válido de ambos endpoints.

- [ ] **Step 7: Commit**

```bash
git add src/voiceid/api.py scripts/serve.py tests/test_api.py
git commit -m "feat: API FastAPI con verificación, identificación y errores tipados"
```

---

### Task 11: Página web de prueba

**Files:**
- Create: `web/index.html`
- Create: `web/app.js`
- Create: `web/style.css`

**Interfaces:**
- Consumes: `GET /api/health`, `GET /api/models`, `GET /api/speakers`, `POST /api/verify`, `GET /api/layers`, `GET /api/eval`
- Produces: página en `http://127.0.0.1:8000/`

- [ ] **Step 1: Escribir `web/style.css`**

```css
:root {
  --bg: #0f1115; --panel: #171a21; --panel-2: #1e222b;
  --text: #e8eaed; --muted: #9aa3b2;
  --ok: #3ddc84; --bad: #ff6b6b; --accent: #7aa2f7; --line: #2a2f3a;
}
@media (prefers-color-scheme: light) {
  :root {
    --bg: #f7f8fa; --panel: #ffffff; --panel-2: #f0f2f6;
    --text: #14161a; --muted: #5d6675;
    --ok: #0f9d58; --bad: #d93025; --accent: #2d5cd7; --line: #dfe3ea;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
header { padding: 20px 24px; border-bottom: 1px solid var(--line); }
h1 { font-size: 19px; margin: 0 0 4px; }
.sub { color: var(--muted); font-size: 13px; }
main { max-width: 1000px; margin: 0 auto; padding: 24px; display: grid; gap: 20px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px; }
.row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 4px; letter-spacing: .03em; text-transform: uppercase; }
select, input[type=text] {
  background: var(--panel-2); color: var(--text); border: 1px solid var(--line);
  border-radius: 7px; padding: 9px 11px; font: inherit; min-width: 200px;
}
button {
  background: var(--accent); color: #fff; border: 0; border-radius: 7px;
  padding: 10px 18px; font: inherit; font-weight: 600; cursor: pointer;
}
button:disabled { opacity: .5; cursor: not-allowed; }
button.ghost { background: transparent; border: 1px solid var(--line); color: var(--text); font-weight: 500; }
.cards { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 700px) { .cards { grid-template-columns: 1fr; } }
.card { background: var(--panel-2); border: 1px solid var(--line); border-radius: 9px; padding: 14px; }
.card h3 { margin: 0 0 8px; font-size: 13px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); }
.verdict { font-size: 21px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
.verdict.ok { color: var(--ok); }
.verdict.bad { color: var(--bad); }
.final { padding: 16px; border-radius: 9px; border: 1px solid var(--line); background: var(--panel-2); }
.final.accept { border-color: var(--ok); }
.final.reject { border-color: var(--bad); }
.mono { font-family: ui-monospace, "Cascadia Code", monospace; font-size: 12.5px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-weight: 500; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
.bar { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; min-width: 80px; }
.bar > i { display: block; height: 100%; background: var(--accent); }
.tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--line); margin-bottom: 16px; }
.tabs button {
  background: transparent; color: var(--muted); border: 0; border-bottom: 2px solid transparent;
  border-radius: 0; padding: 9px 14px; font-weight: 500;
}
.tabs button[aria-selected="true"] { color: var(--text); border-bottom-color: var(--accent); }
.hidden { display: none !important; }
.err { color: var(--bad); font-size: 13px; margin-top: 10px; }
audio { width: 100%; margin-top: 10px; }
```

- [ ] **Step 2: Escribir `web/index.html`**

```html
<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>voiceid · verificación de voz</title>
<link rel="stylesheet" href="/static/style.css">
</head>
<body>
<header>
  <h1>Verificación de frase e identidad de voz</h1>
  <div class="sub">Alternativa a ECAPA-TDNN · x-vector (TDNN) vs ECAPA-TDNN</div>
</header>

<main>
  <div class="tabs" role="tablist">
    <button role="tab" aria-selected="true" data-tab="probar">Probar</button>
    <button role="tab" aria-selected="false" data-tab="capas">Cómo decide</button>
    <button role="tab" aria-selected="false" data-tab="eval">Evaluación</button>
  </div>

  <section id="tab-probar">
    <div class="panel">
      <div class="row">
        <div>
          <label for="modelo">Modelo</label>
          <select id="modelo">
            <option value="xvector">x-vector (TDNN) — alternativa</option>
            <option value="ecapa">ECAPA-TDNN — referencia</option>
          </select>
        </div>
        <div>
          <label for="nombre">Persona declarada</label>
          <input type="text" id="nombre" list="lista-nombres" placeholder="Ana Paulina">
          <datalist id="lista-nombres"></datalist>
        </div>
      </div>

      <div class="row" style="margin-top:16px">
        <button id="btn-grabar" class="ghost">● Grabar</button>
        <button id="btn-detener" class="ghost" disabled>■ Detener</button>
        <input type="file" id="archivo" accept="audio/wav,audio/*">
        <button id="btn-verificar" disabled>Verificar</button>
      </div>
      <audio id="reproductor" controls class="hidden"></audio>
      <div id="error" class="err"></div>
    </div>

    <div class="panel hidden" id="resultado">
      <div class="cards">
        <div class="card">
          <h3>Rama de contenido</h3>
          <div id="v-frase" class="verdict"></div>
          <p id="t-transcript" class="mono" style="color:var(--muted); margin:10px 0 0"></p>
        </div>
        <div class="card">
          <h3>Rama de identidad</h3>
          <div id="v-voz" class="verdict"></div>
          <p id="t-voz" class="mono" style="color:var(--muted); margin:10px 0 0"></p>
        </div>
      </div>
      <div id="decision" class="final" style="margin-top:12px"></div>
      <table style="margin-top:16px" id="tabla-ranking">
        <thead><tr><th>Candidato</th><th>Similitud</th><th></th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section id="tab-capas" class="hidden">
    <div class="panel">
      <div class="row">
        <div>
          <label for="modelo-capas">Modelo</label>
          <select id="modelo-capas">
            <option value="xvector">x-vector (TDNN)</option>
            <option value="ecapa">ECAPA-TDNN</option>
          </select>
        </div>
      </div>
      <ol id="lista-capas" class="mono" style="margin-top:16px; line-height:1.9"></ol>
    </div>
  </section>

  <section id="tab-eval" class="hidden">
    <div class="panel">
      <div class="row">
        <div>
          <label for="modelo-eval">Modelo</label>
          <select id="modelo-eval">
            <option value="xvector">x-vector (TDNN)</option>
            <option value="ecapa">ECAPA-TDNN</option>
          </select>
        </div>
        <button id="btn-eval">Cargar reporte</button>
      </div>
      <div id="eval-salida" style="margin-top:16px"></div>
    </div>
  </section>
</main>

<script src="/static/app.js"></script>
</body>
</html>
```

- [ ] **Step 3: Escribir `web/app.js`**

```js
const estado = { blob: null, grabando: false, recorder: null, trozos: [] };

document.querySelectorAll('.tabs button').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach(x => x.setAttribute('aria-selected', 'false'));
    b.setAttribute('aria-selected', 'true');
    ['probar', 'capas', 'eval'].forEach(t =>
      document.getElementById('tab-' + t).classList.toggle('hidden', t !== b.dataset.tab));
    if (b.dataset.tab === 'capas') cargarCapas();
  });
});

async function cargarHablantes() {
  try {
    const r = await fetch('/api/speakers?model=xvector');
    if (!r.ok) return;
    const lista = await r.json();
    const dl = document.getElementById('lista-nombres');
    dl.innerHTML = '';
    lista.forEach(p => {
      const o = document.createElement('option');
      o.value = p.name;
      dl.appendChild(o);
    });
  } catch (_) {}
}

async function cargarCapas() {
  const modelo = document.getElementById('modelo-capas').value;
  const ol = document.getElementById('lista-capas');
  ol.innerHTML = '<li>Cargando…</li>';
  try {
    const r = await fetch('/api/layers?model=' + modelo);
    const d = await r.json();
    ol.innerHTML = '';
    d.layers.forEach((c, i) => {
      const li = document.createElement('li');
      li.innerHTML = `<strong>${c.nombre}</strong>
        <span style="color:var(--muted)"> → ${c.salida}</span><br>
        <span style="font-family:system-ui; font-size:13px">${c.descripcion}</span>`;
      ol.appendChild(li);
    });
  } catch (e) {
    ol.innerHTML = '<li>Error al cargar las capas.</li>';
  }
}

document.getElementById('modelo-capas').addEventListener('change', cargarCapas);
document.getElementById('archivo').addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  estado.blob = f;
  const p = document.getElementById('reproductor');
  p.src = URL.createObjectURL(f);
  p.classList.remove('hidden');
  document.getElementById('btn-verificar').disabled = false;
});

document.getElementById('btn-grabar').addEventListener('click', async () => {
  const err = document.getElementById('error');
  err.textContent = '';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    estado.trozos = [];
    estado.recorder = new MediaRecorder(stream);
    estado.recorder.ondataavailable = e => estado.trozos.push(e.data);
    estado.recorder.onstop = () => {
      estado.blob = new Blob(estado.trozos, { type: 'audio/webm' });
      const p = document.getElementById('reproductor');
      p.src = URL.createObjectURL(estado.blob);
      p.classList.remove('hidden');
      document.getElementById('btn-verificar').disabled = false;
      stream.getTracks().forEach(t => t.stop());
    };
    estado.recorder.start();
    document.getElementById('btn-grabar').disabled = true;
    document.getElementById('btn-detener').disabled = false;
  } catch (e) {
    err.textContent = 'No se pudo acceder al micrófono: ' + e.message;
  }
});

document.getElementById('btn-detener').addEventListener('click', () => {
  if (estado.recorder && estado.recorder.state !== 'inactive') estado.recorder.stop();
  document.getElementById('btn-grabar').disabled = false;
  document.getElementById('btn-detener').disabled = true;
});

document.getElementById('btn-verificar').addEventListener('click', async () => {
  const err = document.getElementById('error');
  err.textContent = '';
  const nombre = document.getElementById('nombre').value.trim();
  if (!nombre) { err.textContent = 'Escribe el nombre de la persona declarada.'; return; }
  if (!estado.blob) { err.textContent = 'Graba o sube un audio primero.'; return; }

  const fd = new FormData();
  fd.append('audio', estado.blob, 'audio.wav');
  fd.append('declared_name', nombre);
  fd.append('model', document.getElementById('modelo').value);

  const btn = document.getElementById('btn-verificar');
  btn.disabled = true; btn.textContent = 'Procesando…';
  try {
    const r = await fetch('/api/verify', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) { err.textContent = d.error?.message || 'Error desconocido'; return; }
    pintarResultado(d);
  } catch (e) {
    err.textContent = 'Error de red: ' + e.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Verificar';
  }
});

function pintarResultado(d) {
  document.getElementById('resultado').classList.remove('hidden');

  const f = document.getElementById('v-frase');
  f.className = 'verdict ' + (d.phrase_ok ? 'ok' : 'bad');
  f.textContent = d.phrase_ok ? '✔ Frase correcta' : '✘ Frase incorrecta';
  document.getElementById('t-transcript').textContent = '«' + (d.transcript || '(sin transcripción)') + '»';

  const v = document.getElementById('v-voz');
  v.className = 'verdict ' + (d.speaker_ok ? 'ok' : 'bad');
  v.textContent = d.speaker_ok ? '✔ Voz coincide' : '✘ Voz no coincide';
  document.getElementById('t-voz').textContent =
    `Mejor candidato: ${d.scores.best_match} · ${d.scores.similarity.toFixed(3)} ` +
    `(umbral ${d.scores.threshold.toFixed(3)}) · modelo ${d.model}`;

  const dec = document.getElementById('decision');
  dec.className = 'final ' + d.decision;
  dec.innerHTML = `<div class="verdict ${d.decision === 'accept' ? 'ok' : 'bad'}">
      ${d.decision === 'accept' ? '✔ ACEPTAR' : '✘ RECHAZAR'}</div>
    <p style="margin:6px 0 0">${d.reason}</p>
    <p class="mono" style="color:var(--muted); margin:8px 0 0">
      ${Object.entries(d.timings_ms).map(([k, v]) => `${k} ${v} ms`).join(' · ')}
    </p>`;

  const tb = document.querySelector('#tabla-ranking tbody');
  tb.innerHTML = '';
  const maxS = Math.max(...d.scores.ranking.map(r => r[1]), 0.0001);
  d.scores.ranking.slice(0, 17).forEach(([folder, s]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${folder}</td>
      <td class="mono">${s.toFixed(3)}</td>
      <td><div class="bar"><i style="width:${(s / maxS) * 100}%"></i></div></td>`;
    tb.appendChild(tr);
  });
}

document.getElementById('btn-eval').addEventListener('click', async () => {
  const modelo = document.getElementById('modelo-eval').value;
  const out = document.getElementById('eval-salida');
  out.innerHTML = 'Cargando…';
  const r = await fetch('/api/eval?model=' + modelo);
  if (!r.ok) { out.innerHTML = '<p class="err">Aún no hay reporte. Ejecuta scripts/evaluate.py</p>'; return; }
  const d = await r.json();
  out.innerHTML = `
    <table>
      <tr><th>Umbral calibrado</th><td class="mono">${d.threshold}</td></tr>
      <tr><th>EER</th><td class="mono">${(d.eer * 100).toFixed(2)}%</td></tr>
      <tr><th>AUC</th><td class="mono">${d.auc}</td></tr>
      <tr><th>FAR / FRR</th><td class="mono">${(d.far*100).toFixed(2)}% / ${(d.frr*100).toFixed(2)}%</td></tr>
      <tr><th>Accuracy 1:N</th><td class="mono">${(d.identity_1n_accuracy*100).toFixed(2)}%</td></tr>
      <tr><th>Rechazo de externos</th><td class="mono">${d.external_rejection_rate === null ? 'n/d' : (d.external_rejection_rate*100).toFixed(2)+'%'}</td></tr>
      <tr><th>Dimensión</th><td class="mono">${d.dim}</td></tr>
    </table>
    <p style="color:var(--muted); font-size:13px; margin-top:12px">${d.note}</p>`;
});

cargarHablantes();
```

- [ ] **Step 4: Verificar que la página carga y funciona**

```bash
.venv/Scripts/python scripts/serve.py --port 8000 &
sleep 3
curl -s http://127.0.0.1:8000/ | head -20
curl -s http://127.0.0.1:8000/api/layers?model=xvector | head -c 400
```

Expected: HTML con `<title>` y JSON con 9 capas.

- [ ] **Step 5: Prueba manual en navegador**

Abrir `http://127.0.0.1:8000`, subir un WAV de Ana del día 2, declarar "Ana Paulina", verificar. Debe mostrar dos tarjetas y la decisión. Revisar la pestaña "Cómo decide".

- [ ] **Step 6: Commit**

```bash
git add web/
git commit -m "feat: página de prueba con dos ramas, ranking y explicación por capas"
```

---

### Task 12: Documentación de capas y cierre

**Files:**
- Create: `docs/CAPAS.md`
- Create: `README.md`

**Interfaces:**
- Consumes: `LAYER_MAP` de ambos embedders
- Produces: documentación para la presentación

- [ ] **Step 1: Escribir `docs/CAPAS.md`**

Contenido obligatorio, con estas secciones:

1. **Qué recibe y qué devuelve** el sistema completo, en una frase.
2. **x-vector capa por capa**: las 9 entradas de `LAYER_MAP` con forma de salida, más una nota
   comparativa: *"ECAPA es este mismo esquema, pero con bloques Res2Net y pooling con atención en
   lugar de pooling estadístico"*.
3. **ECAPA capa por capa**: las 9 entradas de `LAYER_MAP`.
4. **Tabla comparativa**: dimensiones (512 vs 192), tamaño del vector, pooling, atención sí/no.
5. **Por qué la decisión es conjunta**: los 4 resultados posibles y por qué no basta con uno.

- [ ] **Step 2: Escribir `README.md`**

Debe incluir, en español:

```
# voiceid

Verificación de frase + identidad de voz. Alternativa a ECAPA-TDNN con x-vector.

## Instalación
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv pip install --python .venv -e ".[models]"

## Uso
python scripts/enroll.py --model all       # construir huellas
python scripts/evaluate.py --model all     # calibrar umbral y métricas
python scripts/serve.py                    # página en http://127.0.0.1:8000

## Estructura del dataset
data/raw/Dataset voz/<carpeta>/<carpeta>-Frase<N>-Dia<D>-Mic<A|B>.wav

## Integración
El contrato es `voiceid.embedders.base.SpeakerEmbedder`:
name, dim, embed(wav, sr) -> vector L2-normalizado.
El resto del sistema no conoce el modelo concreto.
```

- [ ] **Step 3: Ejecutar la suite completa una última vez**

```bash
.venv/Scripts/python -m pytest -q
```

Expected: todo en verde (los de `-m models` incluidos si hay pesos).

- [ ] **Step 4: Commit**

```bash
git add docs/CAPAS.md README.md
git commit -m "docs: explicación capa por capa de x-vector y ECAPA, y README"
```

---

## Resumen de dependencias entre tareas

```
Task 0 ─┬─ Task 1 ─┬─ Task 3 ────────┐
        ├─ Task 2 ─┘                 │
        ├─ Task 4 ───────────────────┤
        │                             │
        └─ ⛔ Task 5 (torch) ─┬─ Task 6 ─┼─ Task 8 ─┬─ Task 10 ─ Task 11
                              └─ Task 7 ─┘          │
                              Task 9 ───────────────┘
                                                    └─ Task 12
```

**Puntos de guarda de RAM:** antes de la tarea 5 y antes de la tarea 7. Ambas requieren confirmación explícita del usuario.
