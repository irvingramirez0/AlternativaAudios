#!/usr/bin/env bash
# Prepara la VM de GCP para correr voiceid: dependencias, dataset, pesos y pruebas.
# Uso:  bash scripts/setup_vm.sh
set -euo pipefail

cd "$(dirname "$0")/.."
echo "== voiceid · preparación de la VM =="

# --- 1. Dependencias del sistema -------------------------------------------------
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/6] Paquetes del sistema"
  sudo apt-get update -qq
  sudo apt-get install -y -qq curl git unzip libsndfile1
fi

# --- 2. uv ----------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  echo "[2/6] Instalando uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv $(uv --version)"

# --- 3. Entorno Python 3.12 -----------------------------------------------------
echo "[3/6] Entorno virtual con Python 3.12"
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev,models]"

# --- 4. Dataset -----------------------------------------------------------------
echo "[4/6] Dataset"
if [ ! -d "data/raw/Dataset voz" ]; then
  ZIP="Dataset voz.zip"
  if [ ! -f "$ZIP" ]; then
    echo "    Descargando desde el release de GitHub..."
    # Descarga anónima: el repo es público, no hace falta gh ni token.
    # GitHub renombra los espacios de los assets a puntos.
    curl -fL --retry 3 -o "$ZIP" \
      "https://github.com/irvingramirez0/AlternativaAudios/releases/download/dataset/Dataset.voz.zip" \
      || { echo "ERROR: no se pudo descargar el dataset"; exit 1; }
  fi
  mkdir -p data/raw
  unzip -q -o "$ZIP" -d data/raw
fi
N=$(find "data/raw/Dataset voz" -name '*.wav' | wc -l)
echo "    $N audios encontrados"
[ "$N" -ge 1410 ] || { echo "ERROR: se esperaban 1410 audios"; exit 1; }

# --- 5. Pesos de los modelos ----------------------------------------------------
echo "[5/6] Descargando pesos (x-vector ~90 MB, ECAPA ~80 MB, Whisper ~500 MB)"
.venv/bin/python - <<'PY'
import torch, speechbrain
print("    torch", torch.__version__, "| speechbrain", speechbrain.__version__)
from speechbrain.inference.speaker import EncoderClassifier
EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb",
    savedir="pretrained_models/spkrec-xvect-voxceleb", run_opts={"device": "cpu"})
EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"})
print("    x-vector y ECAPA listos")
from faster_whisper import WhisperModel
WhisperModel("small", device="cpu", compute_type="int8")
print("    Whisper listo")
PY

# --- 6. Verificación ------------------------------------------------------------
echo "[6/6] Pruebas"
.venv/bin/python -m pytest -q

cat <<'FIN'

== Listo ==
Siguientes pasos:
  .venv/bin/python scripts/enroll.py   --model all      # ~2 min
  .venv/bin/python scripts/evaluate.py --model all      # ~3 min
  .venv/bin/python scripts/serve.py --host 0.0.0.0      # web en :8000
FIN
