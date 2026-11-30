"""Decisión conjunta: frase + identidad de voz."""

import time
from dataclasses import dataclass, field
from pathlib import Path

from voiceid.audio import preprocess_file
from voiceid.catalog import UnknownSpeakerError, resolve_participant
from voiceid.embedders.registry import get_embedder
from voiceid.enroll import LIMITE_CORTO_S, load_enrollment, threshold_for_duration
from voiceid.phrase import match_any_phrase, match_phrase
from voiceid.scoring import ESCALA_COSENO, escalas_disponibles, puntuar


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
    escala: str = ESCALA_COSENO
    phrase_similarity: float = 0.0
    phrase_id: object = None          # id de la frase reconocida (1..15 o "minima")
    z: float = 0.0                    # desviaciones sobre el cohorte
    score_raw: float = 0.0            # coseno crudo, siempre disponible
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
    phrase_id: object = None,
    device: str = "cpu",
    escala: str = ESCALA_COSENO,
    transcriber=None,
    embedder=None,
) -> VerifyResult:
    """`phrase_id=None` acepta cualquiera de las 15 frases del dataset más la
    versión mínima 'Yo soy <nombre>'. Un id concreto exige esa frase.

    `escala` elige cómo se reporta la puntuación ('coseno' o 'sigmoide'). No
    cambia quién gana, solo el número y su umbral.
    """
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

    # Validar el audio ANTES de cargar huellas: un WAV corrupto debe responder
    # AUDIO_INVALID, no NOT_ENROLLED, aunque falte el enrolamiento.
    wav = preprocess_file(audio_path)
    t_pre = time.perf_counter()

    enrollments, names = load_enrollment(model)
    duracion = len(wav) / 16000
    umbral = threshold_for_duration(model, duracion, escala=escala)

    if transcriber is None:
        from voiceid.asr import get_transcriber
        transcriber = get_transcriber(device=device)
    transcript = transcriber.transcribe(wav)
    t_asr = time.perf_counter()

    if phrase_id is None:
        frase = match_any_phrase(transcript, participante)
    else:
        frase = match_phrase(transcript, participante, phrase_id=phrase_id)

    if embedder is None:
        embedder = get_embedder(model, device=device)
    vector = embedder.embed(wav, 16000)
    t_emb = time.perf_counter()

    punt = puntuar(vector, enrollments, names, escala=escala)

    speaker_ok = (punt.best_folder == participante.folder
                  and punt.score >= umbral)
    decision, reason = decide(frase.ok, speaker_ok, participante.name, punt.best_name)
    t_fin = time.perf_counter()

    return VerifyResult(
        decision=decision,
        phrase_ok=frase.ok,
        speaker_ok=speaker_ok,
        reason=reason,
        declared=participante.name,
        declared_folder=participante.folder,
        transcript=transcript,
        best_match=punt.best_name,
        similarity=punt.score,
        threshold=umbral,
        model=model,
        escala=escala,
        phrase_similarity=frase.similarity,
        phrase_id=frase.phrase_id,
        z=punt.z,
        score_raw=punt.score_raw,
        ranking=punt.ranking,
        timings_ms={
            "preprocess": round((t_pre - t0) * 1000, 1),
            "asr": round((t_asr - t_pre) * 1000, 1),
            "embed": round((t_emb - t_asr) * 1000, 1),
            "total": round((t_fin - t0) * 1000, 1),
        },
    )
