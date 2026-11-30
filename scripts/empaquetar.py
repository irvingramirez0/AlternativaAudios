"""Empaqueta todo lo necesario para correr voiceid en otra PC.

Produce un ZIP con:
  - el código fuente (sin .venv, sin dataset, sin .git)
  - los artefactos ya calculados (huellas y umbrales, ~2 MB)
  - los audios de referencia para el botón "Escuchar" (~2 MB)
  - un instalador .bat que crea el entorno con Python del sistema

NO incluye el dataset de 204 MB: el sistema funciona con las huellas ya
calculadas. Para re-enrolar en la PC destino habría que llevar el audio.

Se ejecuta con CUALQUIER Python 3.10+ (no importa voiceid ni torch), así que
sirve tanto desde la VM como desde tu PC con el Python del sistema:

    python scripts/empaquetar.py
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "dist"

# Rutas que entran en el paquete, relativa a la raíz del proyecto.
CODIGO = ["src", "web", "scripts", "tests", "docs"]
ARCHIVOS = ["pyproject.toml", "README.md", ".gitignore",
            "instalar.bat", "requirements-cpu.txt"]
ARTEFACTOS = ["artifacts/voices", "artifacts/frases", "artifacts/reports"]

# Rutas que nunca deben entrar aunque estén presentes.
EXCLUIR = {"__pycache__", ".pytest_cache", ".venv", ".git", ".superpowers",
           ".inspect", "data", "dist", "pretrained_models", "*.egg-info"}


def _ignorar(directorio, nombres):
    fuera = set()
    for n in nombres:
        if n in EXCLUIR or n.endswith(".pyc") or n.endswith(".egg-info"):
            fuera.add(n)
        elif n.endswith(".zip") or n.endswith(".jpeg"):
            fuera.add(n)
    return fuera


def recopilar():
    """Lista de (origen_absoluto, ruta_dentro_del_zip)."""
    entradas = []

    for carpeta in CODIGO:
        base = RAIZ / carpeta
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            if f.is_file() and not any(p in f.parts for p in EXCLUIR) \
                    and "__pycache__" not in f.parts and f.suffix != ".pyc":
                entradas.append((f, f.relative_to(RAIZ)))

    for nombre in ARCHIVOS:
        f = RAIZ / nombre
        if f.is_file():
            entradas.append((f, Path(nombre)))

    for carpeta in ARTEFACTOS:
        base = RAIZ / carpeta
        if not base.is_dir():
            print(f"  AVISO: falta {carpeta}, se omite")
            continue
        for f in base.rglob("*"):
            if f.is_file():
                entradas.append((f, f.relative_to(RAIZ)))

    return entradas


def escribir_zip(destino: Path, entradas):
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for origen, ruta in entradas:
            z.write(origen, Path("AlternativaAudios") / ruta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()

    SALIDA.mkdir(exist_ok=True)
    destino = Path(args.salida) if args.salida else SALIDA / "AlternativaAudios.zip"

    print("Recopilando archivos...")
    entradas = recopilar()

    obligatorios = [
        "src/voiceid/api.py", "web/index.html", "web/app.js", "web/wav16.js",
        "instalar.bat", "requirements-cpu.txt",
        "scripts/descargar_modelos.py", "scripts/serve.py",
        "scripts/verificar_requisitos.py",
        "artifacts/voices/xvector/threshold.json",
    ]
    rutas = {str(r).replace("\\", "/") for _, r in entradas}
    faltan = [o for o in obligatorios if o not in rutas]
    if faltan:
        print("ERROR: faltan archivos obligatorios:", ", ".join(faltan))
        return 1

    n_npz = sum(1 for _, r in entradas if str(r).endswith(".npz"))
    n_wav = sum(1 for _, r in entradas if str(r).endswith(".wav"))
    if n_npz < 17:
        print(f"ERROR: solo {n_npz} huellas (se esperan 17). Ejecute scripts/enroll.py")
        return 1

    escribir_zip(destino, entradas)

    tam = destino.stat().st_size / 1e6
    print(f"\nPaquete: {destino}")
    print(f"  archivos : {len(entradas)}")
    print(f"  huellas  : {n_npz}")
    print(f"  audios   : {n_wav} (referencia, para 'Escuchar')")
    print(f"  tamaño   : {tam:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
