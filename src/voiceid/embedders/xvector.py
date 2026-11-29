"""Alternativa principal: x-vector TDNN de SpeechBrain (512 dimensiones)."""

import numpy as np

from voiceid.audio import TARGET_SR
from voiceid.embedders.base import EmbedderNotAvailableError

LAYER_MAP = [
    {"nombre": "Fbank (24 mels)",
     "descripcion": "Convierte el audio en 24 bandas de frecuencia perceptuales por cada 25 ms.",
     "salida": "T x 24"},
    {"nombre": "Normalización media-var",
     "descripcion": "Resta la media y divide por la desviación de todo el enunciado, para que no importe el volumen.",
     "salida": "T x 24"},
    {"nombre": "Bloque TDNN 1",
     "descripcion": "Convolución 1D sobre el tiempo (kernel 5) con 512 filtros; captura cambios de espectro cercanos.",
     "salida": "T x 512"},
    {"nombre": "Bloque TDNN 2",
     "descripcion": "Convolución dilatada (dilación 2) con 512 filtros; ensancha el contexto sin más parámetros.",
     "salida": "T x 512"},
    {"nombre": "Bloque TDNN 3",
     "descripcion": "Convolución dilatada (dilación 3) con 512 filtros; sigue ampliando el contexto temporal.",
     "salida": "T x 512"},
    {"nombre": "Bloque TDNN 4",
     "descripcion": "Convolución 1D (kernel 1) con 512 filtros que mezcla los canales previos.",
     "salida": "T x 512"},
    {"nombre": "Bloque TDNN 5",
     "descripcion": "Convolución 1D (kernel 1) con 1500 filtros; expande la representación antes del resumen.",
     "salida": "T x 1500"},
    {"nombre": "Pooling estadístico",
     "descripcion": "Resume la secuencia temporal en dos vectores: media y desviación estándar. Aquí se pierde el orden y queda la 'voz promedio'.",
     "salida": "3000"},
    {"nombre": "Capa densa de 512",
     "descripcion": "Proyección final que comprime el resumen a 512 números: la huella de voz.",
     "salida": "512"},
]


class XVectorTDNN:
    name = "xvector"
    dim = 512
    layer_map = LAYER_MAP

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise EmbedderNotAvailableError(
                "Faltan torch o speechbrain. Instale con: uv pip install -e '.[models]'"
            ) from exc

        self._torch = torch
        self.device = device
        try:
            self._clf = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-xvect-voxceleb",
                savedir="pretrained_models/spkrec-xvect-voxceleb",
                run_opts={"device": device},
            )
        except Exception as exc:
            raise EmbedderNotAvailableError(
                f"No se pudo cargar spkrec-xvect-voxceleb: {exc}"
            ) from exc

    def embed(self, wav: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        from voiceid.audio import to_mono_16k

        wav = to_mono_16k(np.asarray(wav, dtype=np.float32), sr)
        tensor = self._torch.from_numpy(wav).unsqueeze(0)
        with self._torch.no_grad():
            emb = self._clf.encode_batch(tensor).squeeze()
        vec = emb.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norma = float(np.linalg.norm(vec))
        if norma <= 1e-12:
            raise EmbedderNotAvailableError("El modelo devolvió un embedding nulo.")
        return (vec / norma).astype(np.float32)
