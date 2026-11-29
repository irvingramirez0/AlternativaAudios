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
                          ("model", "dim", "threshold", "eer", "auc", "far", "frr",
                           "identity_1n_accuracy", "external_rejection_rate")},
                         ensure_ascii=False, indent=2))
        print(f"[{m}] reporte en {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
