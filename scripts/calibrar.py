"""Calibra los umbrales de las dos escalas, en los dos regímenes de duración.

Mide genuinos e impostores sobre las particiones del dataset y guarda, en
`artifacts/voices/<modelo>/threshold.json`:

    escalas:
      coseno:   { threshold, threshold_corto, eer, eer_corto }
      sigmoide: { threshold, threshold_corto, eer, eer_corto }

Uso:
    .venv/bin/python scripts/calibrar.py --model xvector
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceid.audio import normalize_peak, read_wav, to_mono_16k, trim_silence
from voiceid.catalog import PARTICIPANTS, enrolled_participants
from voiceid.embedders.registry import available_models, get_embedder
from voiceid.enroll import LIMITE_CORTO_S, enroll_participant, save_threshold
from voiceid.evaluate import eer_threshold, far_frr
from voiceid.scoring import (ESCALA_COSENO, ESCALA_SIGMOIDE, cosine,
                             puntaje_sigmoide)

SR = 16000
BASE = Path("data/raw/Dataset voz")


def preparar(ruta):
    wav, sr = read_wav(ruta)
    return normalize_peak(trim_silence(to_mono_16k(wav, sr)))


def recortar_en_nombre(wav):
    """Recorta hasta terminar 'yo soy <nombre>', para el régimen corto."""
    from faster_whisper import WhisperModel
    from voiceid.textnorm import normalize_text

    wm = WhisperModel("base", device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(wav, language="es", beam_size=1, vad_filter=False,
                            word_timestamps=True)
    palabras = [w for s in segs for w in (s.words or [])]
    i_soy = None
    for i, w in enumerate(palabras[:6]):
        if "soy" in normalize_text(w.word):
            i_soy = i
            break
    if i_soy is None:
        return wav
    for j in range(i_soy + 1, len(palabras)):
        if normalize_text(palabras[j].word).strip() == "y":
            corte = int(float(palabras[j - 1].end) * SR)
            return wav[:corte] if corte > SR // 2 else wav
    return wav


def puntajes_de(vec, huellas):
    """Devuelve [(coseno, sigmoide)] de todos los candidatos, y el ganador."""
    valores = {f: cosine(vec, h) for f, h in huellas.items()}
    ordenado = sorted(valores.items(), key=lambda kv: (-kv[1], kv[0]))
    mejor = ordenado[0][0]
    resto = np.array([s for f, s in ordenado if f != mejor], dtype=np.float64)
    mu, sd = (float(resto.mean()), float(resto.std())) if resto.size else (0.0, 0.0)
    return valores, mejor, mu, sd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=available_models())
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    emb = get_embedder(args.model, device=args.device)
    huellas = {}
    for p in enrolled_participants():
        try:
            huellas[p.folder], _ = enroll_participant(emb, p.folder)
        except Exception as exc:
            print(f"  omitido {p.folder}: {exc}")
    print(f"[{args.model}] {len(huellas)} huellas")

    # (coseno, sigmoide) de los genuinos e impostores, por régimen
    datos = {"largo": {"gen": [], "imp": []}, "corto": {"gen": [], "imp": []}}

    for p in enrolled_participants():
        ruta = BASE / p.folder / f"{p.folder}-Frase1-Dia2-MicB.wav"
        if not ruta.exists() or p.folder not in huellas:
            continue
        wav = preparar(ruta)
        for regimen, audio in (("largo", wav), ("corto", recortar_en_nombre(wav))):
            if len(audio) / SR < 0.5:
                continue
            vec = emb.embed(audio, SR)
            valores, _, mu, sd = puntajes_de(vec, huellas)
            propio = valores[p.folder]
            z_propio = (propio - mu) / sd if sd > 1e-9 else 0.0
            datos[regimen]["gen"].append((propio, puntaje_sigmoide(z_propio)))
            for otra, s in valores.items():
                if otra == p.folder:
                    continue
                z = (s - mu) / sd if sd > 1e-9 else 0.0
                datos[regimen]["imp"].append((s, puntaje_sigmoide(z)))

    # Externos como impostores adicionales
    for e in [x for x in PARTICIPANTS.values() if not x.enrolled]:
        for dia in (1, 2):
            ruta = BASE / e.folder / f"{e.folder}-Frase1-Dia{dia}-MicA.wav"
            if not ruta.exists():
                continue
            wav = preparar(ruta)
            for regimen, audio in (("largo", wav), ("corto", recortar_en_nombre(wav))):
                if len(audio) / SR < 0.5:
                    continue
                vec = emb.embed(audio, SR)
                valores, _, mu, sd = puntajes_de(vec, huellas)
                for s in valores.values():
                    z = (s - mu) / sd if sd > 1e-9 else 0.0
                    datos[regimen]["imp"].append((s, puntaje_sigmoide(z)))
            break

    salida = {"escalas": {}, "limite_corto_s": LIMITE_CORTO_S}
    for k, escala in ((0, ESCALA_COSENO), (1, ESCALA_SIGMOIDE)):
        bloque = {}
        for regimen in ("largo", "corto"):
            g = [t[k] for t in datos[regimen]["gen"]]
            i = [t[k] for t in datos[regimen]["imp"]]
            thr, eer = eer_threshold(g, i)
            far, frr = far_frr(g, i, thr)
            clave = "threshold" if regimen == "largo" else "threshold_corto"
            bloque[clave] = thr
            bloque["eer" if regimen == "largo" else "eer_corto"] = eer
            bloque.setdefault("far", {})[regimen] = far
            bloque.setdefault("frr", {})[regimen] = frr
            print(f"  {escala:9} {regimen:5} umbral={thr:7.4f} eer={eer*100:6.2f}% "
                  f"n_gen={len(g)} n_imp={len(i)}")
        salida["escalas"][escala] = bloque

    save_threshold(args.model, salida["escalas"][ESCALA_COSENO]["threshold"],
                   eer=salida["escalas"][ESCALA_COSENO]["eer"],
                   extra=salida)
    print(f"\nGuardado en artifacts/voices/{args.model}/threshold.json")
    print(json.dumps(salida, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
