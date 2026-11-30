"""Verifica que la PC cumple los requisitos antes de instalar.

Se ejecuta desde instalar.bat e informa en español de qué falta y cómo
conseguirlo, en vez de fallar a medio camino con un error críptico de pip.
"""
import shutil
import subprocess
import sys
from pathlib import Path

MIN = (3, 12)
MAX = (3, 13)   # exclusivo: torch no publica ruedas para 3.13 en Windows


def _version(comando):
    try:
        salida = subprocess.run(comando, capture_output=True, text=True, timeout=15)
        texto = (salida.stdout or salida.stderr or "").strip()
        return texto.split()[1] if texto else ""
    except Exception:
        return ""


def main() -> int:
    print("  Comprobando requisitos...")
    problemas = []

    v = sys.version_info
    hoy = f"{v.major}.{v.minor}.{v.micro}"
    if not (MIN <= (v.major, v.minor) < MAX):
        problemas.append(
            f"Python {hoy} no es compatible. Se necesita 3.12.x.\n"
            "    Descarga: https://www.python.org/downloads/release/python-3129/"
        )
    else:
        print(f"    Python {hoy}: correcto")

    import venv  # noqa: F401  (existe en Windows; en Debian puede faltar)
    print("    venv: disponible")

    libre_mb = shutil.disk_usage(Path.cwd()).free / (1024 * 1024)
    if libre_mb < 6000:
        problemas.append(
            f"Quedan {libre_mb:.0f} MB libres; se necesitan al menos 6000 MB "
            "(torch de CPU ocupa ~1.5 GB, más los modelos)."
        )
    else:
        print(f"    Disco: {libre_mb:.0f} MB libres")

    try:
        import urllib.request
        urllib.request.urlopen("https://pypi.org", timeout=10)
        print("    Internet: correcto")
    except Exception:
        problemas.append(
            "Sin conexion a internet. La primera instalacion necesita "
            "descargar dependencias y modelos."
        )

    if problemas:
        print()
        for p in problemas:
            print(f"  ERROR: {p}")
        print()
        return 1

    print("  Todo listo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
