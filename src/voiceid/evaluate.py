"""Evaluación por ramas y calibración del umbral por EER."""

from collections import defaultdict

import numpy as np

from voiceid.audio import preprocess_file
from voiceid.catalog import PARTICIPANTS, enrolled_participants
from voiceid.embedders.registry import get_embedder
from voiceid.enroll import (Splits, MissingDataError, enroll_participant,
                            paths_for, save_threshold)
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


def _embeddings_para(folder, dia, frases, mic, embedder, limite=None):
    rutas = paths_for(folder, dia, frases, mic)
    if limite:
        rutas = rutas[:limite]
    return [(r.name, embedder.embed(preprocess_file(r), 16000)) for r in rutas]


def evaluate_model(model, device="cpu", limit=None, embedder=None):
    if embedder is None:
        embedder = get_embedder(model, device=device)

    internos = list(enrolled_participants())
    externos = [p for p in PARTICIPANTS.values() if not p.enrolled]

    huellas = {}
    for p in internos:
        try:
            h, _ = enroll_participant(embedder, p.folder)
            huellas[p.folder] = h
        except MissingDataError:
            continue

    # Calibración: Día 1, frases 6-10, MicB (canal distinto al de enrolamiento)
    genuinos_cal, impostores_cal = [], []
    for p in internos:
        if p.folder not in huellas:
            continue
        try:
            audios = _embeddings_para(p.folder, Splits.CALIB_DAY,
                                      Splits.CALIB_PHRASES, Splits.CALIB_MIC,
                                      embedder, limit)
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

    # Prueba 1:N: Día 2, frases 1-5, MicB (flujo real, otro día)
    aciertos_1n = total_1n = 0
    confusion = defaultdict(lambda: defaultdict(int))
    for p in internos:
        if p.folder not in huellas:
            continue
        try:
            audios = _embeddings_para(p.folder, Splits.TEST_DAY,
                                      Splits.TEST_PHRASES, Splits.TEST_MIC,
                                      embedder, limit)
        except MissingDataError:
            continue
        for _, vec in audios:
            puntajes = {f: cosine(vec, h) for f, h in huellas.items()}
            ganador = max(puntajes, key=lambda k: (puntajes[k], k))
            confusion[p.folder][ganador] += 1
            total_1n += 1
            if ganador == p.folder and puntajes[ganador] >= umbral:
                aciertos_1n += 1

    # Externos: se declaran como un interno y deben ser rechazados
    rechazos, total_ext = 0, 0
    for e in externos:
        audios = None
        for dia in (1, 2):
            try:
                audios = _embeddings_para(e.folder, dia, (1, 2, 3), "MicA",
                                          embedder, limit)
                break
            except MissingDataError:
                continue
        if not audios:
            continue
        for _, vec in audios:
            puntajes = {f: cosine(vec, h) for f, h in huellas.items()}
            ganador = max(puntajes, key=lambda k: (puntajes[k], k))
            total_ext += 1
            if puntajes[ganador] < umbral:
                rechazos += 1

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
        "external_rejection_rate": (round(rechazos / total_ext, 4)
                                    if total_ext else None),
        "n_external": total_ext,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "note": (
            "El caso 'frase correcta con voz de otra persona' no está grabado: "
            "cada participante grabó su propio nombre. Las ramas se evalúan por separado."
        ),
    }
