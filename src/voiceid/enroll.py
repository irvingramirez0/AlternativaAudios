"""Construcción y carga de huellas de voz y umbrales."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.catalog import PARTICIPANTS, enrolled_participants

DATA_ROOT = Path("data/raw/Dataset voz")
ARTIFACTS_ROOT = Path("artifacts/voices")

# Por debajo de esta duración se usa el umbral del régimen corto. Medido: en
# grabaciones de ~1.1 s ("Yo soy Nombre") la EER sube de 3.9% a 16.7%, así que
# el umbral debe ser más permisivo o se rechazaría a todos los genuinos.
LIMITE_CORTO_S = 2.5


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
             "note": "sin calibrar; ejecute scripts/evaluate.py"},
            ensure_ascii=False, indent=2,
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


def _leer_threshold_json(model, out_dir=ARTIFACTS_ROOT) -> dict:
    ruta = Path(out_dir) / model / "threshold.json"
    if not ruta.exists():
        return {}
    return json.loads(ruta.read_text(encoding="utf-8"))


def threshold_for_duration(model, duracion_s: float, out_dir=ARTIFACTS_ROOT,
                           escala: str = None) -> float:
    """Umbral según la escala pedida y la duración del audio.

    Prioridad:
      1. `escalas[escala]` si existe (formato nuevo, por escala y duración).
      2. `threshold_corto` / `threshold` planos (formato antiguo).
      3. `threshold` general.

    Si la escala pedida no está calibrada, se devuelve el umbral plano: es más
    estricto, y equivocarse hacia el rechazo es preferible a inventar un valor
    más permisivo sin datos que lo respalden.
    """
    datos = _leer_threshold_json(model, out_dir)
    if not datos:
        return 0.0
    limite = float(datos.get("limite_corto_s", LIMITE_CORTO_S))
    es_corto = duracion_s <= limite

    escalas = datos.get("escalas")
    if escala and isinstance(escalas, dict) and escala in escalas:
        bloque = escalas[escala]
        if es_corto and "threshold_corto" in bloque:
            return float(bloque["threshold_corto"])
        if "threshold" in bloque:
            return float(bloque["threshold"])

    if es_corto and "threshold_corto" in datos:
        return float(datos["threshold_corto"])
    return float(datos.get("threshold", 0.0))


def save_threshold(model, threshold, eer=None, auc=None, out_dir=ARTIFACTS_ROOT,
                   extra=None):
    ruta = Path(out_dir) / model / "threshold.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    contenido = {
        "model": model,
        "threshold": round(float(threshold), 4),
        "eer": None if eer is None else round(float(eer), 4),
        "auc": None if auc is None else round(float(auc), 4),
    }
    if extra:
        contenido.update(extra)
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2),
                    encoding="utf-8")
