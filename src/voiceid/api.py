"""API HTTP del sistema de verificación."""

import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voiceid.audio import AudioError, AudioTooShortError, NoSpeechError
from voiceid.catalog import PARTICIPANTS, UnknownSpeakerError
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
            dim = {"xvector": 512}[m]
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
    phrase_id: str = Form(""),
    escala: str = Form("ambas"),
    device: str = Form("cpu"),
):
    if model not in available_models():
        return _error("MODEL_NOT_AVAILABLE",
                      f"Modelo '{model}'. Disponibles: {', '.join(available_models())}")
    from voiceid.scoring import ESCALA_COSENO, ESCALA_SIGMOIDE, escalas_disponibles

    # "ambas" (o vacío) procesa el audio una vez y devuelve las dos escalas.
    if escala in ("ambas", "both", ""):
        pedidas = [ESCALA_SIGMOIDE, ESCALA_COSENO]
    elif escala in escalas_disponibles():
        pedidas = [escala]
    else:
        return _error("INVALID_SCALE",
                      f"Escala '{escala}'. Use 'ambas', "
                      + " o ".join(escalas_disponibles()))

    from voiceid.verify import verify as _verify

    # Vacío o "auto" significa: acepta cualquiera de las 15 frases + la mínima.
    pid = None
    if phrase_id.strip() and phrase_id.strip() != "auto":
        pid = int(phrase_id) if phrase_id.strip().isdigit() else phrase_id.strip()

    ruta = await _guardar_temporal(audio)
    try:
        res = _verify(ruta, declared_name, model=model, phrase_id=pid,
                      device=device, escalas=pedidas)
        if isinstance(res, list):
            items = [_serializar(r) for r in res]
            # La decisión no cambia entre escalas; se expone una vez arriba.
            principal = items[0]
            return {
                "decision": principal["decision"],
                "phrase_ok": principal["phrase_ok"],
                "speaker_ok": principal["speaker_ok"],
                "reason": principal["reason"],
                "declared": principal["declared"],
                "declared_folder": principal["declared_folder"],
                "transcript": principal["transcript"],
                "phrase_id": principal["phrase_id"],
                "phrase_similarity": principal["phrase_similarity"],
                "model": principal["model"],
                "timings_ms": principal["timings_ms"],
                "escalas": items,
            }
        return _serializar(res)
    except UnknownSpeakerError as exc:
        return _error("UNKNOWN_SPEAKER", str(exc))
    except AudioTooShortError as exc:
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
        vec = get_embedder(model, device=device).embed(wav, 16000)
        embs, names = load_enrollment(model)
        m = rank(vec, embs, names)
        return {"best_folder": m.best_folder, "best_name": m.best_name,
                "similarity": m.similarity, "threshold": load_threshold(model),
                "ranking": m.ranking, "model": model}
    except AudioError as exc:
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
    try:
        dim = get_embedder(model).dim
    except Exception:
        dim = {"xvector": 512}[model]
    return {"model": model, "dim": dim, "layers": mod.LAYER_MAP}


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
            "ranking_escala": res.ranking_escala,
        },
        "phrase_similarity": res.phrase_similarity,
        "phrase_id": res.phrase_id,
        "escala": res.escala,
        "z": res.z,
        "score_raw": res.score_raw,
        "model": res.model,
        "timings_ms": res.timings_ms,
    }


RUTA_FRASES = ARTIFACTS / "frases"


@app.get("/api/prompt")
def prompt(declared_name: str):
    """Frase exacta que la persona debe decir, con su nombre rellenado."""
    from voiceid.catalog import resolve_participant
    from voiceid.phrase import texto_minimo

    p = resolve_participant(declared_name)
    if p is None:
        return _error("UNKNOWN_SPEAKER",
                      f"'{declared_name}' no está en el catálogo.")
    if not p.enrolled:
        return _error("UNKNOWN_SPEAKER",
                      f"'{p.name}' es participante externo, sin huella enrolada.")

    limite = 2.5
    try:
        from voiceid.enroll import _leer_threshold_json
        limite = float(_leer_threshold_json("xvector").get("limite_corto_s", limite))
    except Exception:
        pass

    return {
        "declared": p.name,
        "minima": texto_minimo(p),
        "larga": f"Yo soy {p.name} y mi voz es mi clave de acceso al sistema",
        "recomendada": "larga",
        "duracion_minima_recomendada_s": limite,
        "nota": (
            "La frase larga da una huella más fiable: medido, la similitud baja de "
            "0.971 a 0.933 con 'Yo soy <nombre>' y la EER sube de 3.9% a 16.7%."
        ),
    }


@app.get("/api/phrases")
def phrases():
    """Las 15 frases del dataset y la versión mínima."""
    from voiceid.catalog import PHRASES

    return {
        "minima": "Yo soy <nombre>",
        "larga": "Yo soy <nombre> y mi voz es mi clave de acceso al sistema",
        "dataset": [{"id": p.id, "template": p.template, "instruccion": p.instruction}
                    for p in PHRASES],
        "hay_audio_referencia": RUTA_FRASES.is_dir(),
    }


@app.get("/api/prompt-audio")
def prompt_audio(declared_name: str, frase: str = "larga"):
    """Audio de referencia de la propia persona para imitar el tono y el ritmo.

    No se usa para verificar: es solo guía para quien graba.
    """
    from voiceid.catalog import resolve_participant

    p = resolve_participant(declared_name)
    if p is None or not p.enrolled:
        return _error("UNKNOWN_SPEAKER", f"'{declared_name}' no está enrolado.")

    if frase == "minima":
        # Frase 1 completa: contiene "Yo soy <nombre>" en el mismo tono.
        ruta = RUTA_FRASES / f"{p.folder}-frase1.wav"
        nota = "Fragmento de la frase 1 completa; di solo la parte inicial."
    elif frase.isdigit() and 1 <= int(frase) <= 15:
        ruta = RUTA_FRASES / f"{p.folder}-frase{frase}.wav"
        nota = f"Frase {frase} de {p.name}."
    else:
        return _error("INVALID_PHRASE", "Use frase=larga, minima o un número 1-15.")

    if not ruta.exists():
        return _error("NO_AUDIO", f"Falta la referencia {ruta.name}.", 404)
    return FileResponse(ruta, media_type="audio/wav",
                        headers={"X-Nota": nota})


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
