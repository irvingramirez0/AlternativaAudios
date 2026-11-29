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
        dim = {"xvector": 512, "ecapa": 192}[model]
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
        },
        "phrase_similarity": res.phrase_similarity,
        "model": res.model,
        "timings_ms": res.timings_ms,
    }


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
