"""Valida el paquete generado por scripts/empaquetar.py.

No basta con que el ZIP exista: debe contener todo lo que la instalación
necesita y nada que la rompa (sin .venv, sin dataset, sin rutas absolutas).
"""
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PAQUETE = RAIZ / "dist" / "AlternativaAudios.zip"


def _nombres():
    with zipfile.ZipFile(PAQUETE) as z:
        return z.namelist()


def test_el_paquete_existe():
    assert PAQUETE.exists(), "ejecuta scripts/empaquetar.py primero"


def test_incluye_el_instalador_y_su_manifiesto():
    nombres = _nombres()
    for req in ("instalar.bat", "requirements-cpu.txt", "pyproject.toml"):
        assert any(n.endswith(req) for n in nombres), f"falta {req}"


def test_incluye_el_codigo_y_la_web():
    nombres = _nombres()
    for req in ("src/voiceid/api.py", "src/voiceid/verify.py",
                "web/index.html", "web/app.js", "web/wav16.js",
                "web/style.css"):
        assert any(n.endswith(req) for n in nombres), f"falta {req}"


def test_incluye_las_17_huellas_y_los_umbrales():
    nombres = _nombres()
    npz = [n for n in nombres if n.endswith(".npz")]
    assert len(npz) == 17, f"se esperaban 17 huellas, hay {len(npz)}"
    assert any(n.endswith("threshold.json") for n in nombres)


def test_incluye_los_audios_de_referencia():
    nombres = _nombres()
    wav = [n for n in nombres if n.endswith(".wav")]
    assert len(wav) >= 17, f"solo {len(wav)} audios de referencia"


def test_no_incluye_el_dataset_ni_el_entorno():
    nombres = _nombres()
    prohibidos = [n for n in nombres
                  if "/data/" in n or n.startswith("data/")
                  or ".venv" in n or "__pycache__" in n
                  or n.endswith(".pyc") or ".git/" in n]
    assert not prohibidos, f"entraron rutas que no deben: {prohibidos[:5]}"


def test_no_incluye_el_zip_del_dataset():
    nombres = _nombres()
    assert not any(n.lower().endswith(".zip") for n in nombres)


def test_pesa_menos_de_20_mb():
    """Sin dataset ni entorno, debe caber sobrado en un correo."""
    tam_mb = PAQUETE.stat().st_size / 1e6
    assert tam_mb < 20, f"el paquete pesa {tam_mb:.1f} MB"


def test_el_servidor_de_arranque_esta_dentro():
    nombres = _nombres()
    assert any(n.endswith("scripts/serve.py") for n in nombres)
    assert any(n.endswith("scripts/descargar_modelos.py") for n in nombres)
