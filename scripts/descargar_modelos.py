"""Descarga los pesos de los modelos en una instalación nueva.

Se ejecuta desde instalar.bat. No necesita el dataset: solo red.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def main() -> int:
    print("  torch / speechbrain...")
    try:
        import torch
        import speechbrain
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        print(f"  ERROR: faltan dependencias: {exc}")
        return 1

    print(f"  torch {torch.__version__} | speechbrain {speechbrain.__version__}")

    destino = RAIZ / "pretrained_models" / "spkrec-xvect-voxceleb"
    try:
        EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir=str(destino),
            run_opts={"device": "cpu"},
        )
        print("  x-vector listo.")
    except Exception as exc:
        print(f"  ERROR al descargar x-vector: {exc}")
        return 1

    try:
        from faster_whisper import WhisperModel
        WhisperModel("base", device="cpu", compute_type="int8")
        print("  Whisper base listo.")
    except Exception as exc:
        print(f"  ERROR al descargar Whisper: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
