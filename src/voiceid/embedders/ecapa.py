"""Referencia: ECAPA-TDNN de SpeechBrain (192 dimensiones)."""

import os

import numpy as np

from voiceid.audio import TARGET_SR
from voiceid.embedders.base import EmbedderNotAvailableError

LAYER_MAP = [
    {"nombre": "Fbank (80 mels)",
     "descripcion": "Convierte el audio en 80 bandas de frecuencia, con más resolución que el x-vector.",
     "salida": "T x 80"},
    {"nombre": "Normalización media-var",
     "descripcion": "Iguala la estadística del enunciado para independizarse del volumen.",
     "salida": "T x 80"},
    {"nombre": "Bloque Res2Net 1 (dil. 1)",
     "descripcion": "Convolución 1D de 1024 canales con conexiones internas jerárquicas; cada bloque mira el espectro a varias escalas a la vez.",
     "salida": "T x 1024"},
    {"nombre": "Bloque Res2Net 2 (dil. 2)",
     "descripcion": "Igual que el anterior con dilatación 2; amplía el contexto temporal.",
     "salida": "T x 1024"},
    {"nombre": "Bloque Res2Net 3 (dil. 3)",
     "descripcion": "Igual que el anterior con dilatación 3; contexto aún más amplio.",
     "salida": "T x 1024"},
    {"nombre": "Concat + convolución 1x1",
     "descripcion": "Une las salidas de los tres bloques y las mezcla en un solo mapa de canales.",
     "salida": "T x 1024"},
    {"nombre": "SE-Res2Block",
     "descripcion": "Squeeze-Excitation: aprende qué canales son más informativos y los reescala. Aquí está la parte de 'atención' que el x-vector no tiene.",
     "salida": "T x 3072"},
    {"nombre": "Pooling con atención",
     "descripcion": "En vez de una media plana, aprende a ponderar los instantes: los tramos más característicos pesan más.",
     "salida": "3072"},
    {"nombre": "Capa densa de 192",
     "descripcion": "Proyección final a 192 números: la huella de voz, más compacta que la del x-vector.",
     "salida": "192"},
]


class ECAPATDNN:
    name = "ecapa"
    dim = 192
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
        # Torch se autolimita a 2 hilos por defecto. Medido en la VM: ECAPA pasa
        # de 695 ms a 497 ms con 4 hilos sobre una grabación de 4 s.
        torch.set_num_threads(min(4, os.cpu_count() or 2))
        try:
            self._clf = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": device},
            )
        except Exception as exc:
            raise EmbedderNotAvailableError(
                f"No se pudo cargar spkrec-ecapa-voxceleb: {exc}"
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
