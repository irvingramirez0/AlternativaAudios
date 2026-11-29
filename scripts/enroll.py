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
        resumen = enroll_all(emb)
        print(f"[{m}] enrolado {len(resumen)} participantes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
