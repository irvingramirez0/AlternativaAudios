"""Carga perezosa y cacheada de embedders por nombre."""

from voiceid.embedders.base import EmbedderNotAvailableError, SpeakerEmbedder

_REGISTRY: dict[str, str] = {
    "xvector": "voiceid.embedders.xvector:XVectorTDNN",
    "ecapa": "voiceid.embedders.ecapa:ECAPATDNN",
}

_CACHE: dict[tuple[str, str], SpeakerEmbedder] = {}


def available_models() -> list[str]:
    return list(_REGISTRY)


def get_embedder(model: str, device: str = "cpu") -> SpeakerEmbedder:
    if model not in _REGISTRY:
        raise EmbedderNotAvailableError(
            f"Modelo '{model}' no existe. Disponibles: {', '.join(available_models())}"
        )
    llave = (model, device)
    if llave not in _CACHE:
        ruta, clase = _REGISTRY[model].split(":")
        try:
            modulo = __import__(ruta, fromlist=[clase])
        except ImportError as exc:
            raise EmbedderNotAvailableError(
                f"Faltan torch o speechbrain para '{model}'. "
                "Instale con: uv pip install -e '.[models]'"
            ) from exc
        if not hasattr(modulo, clase):
            raise EmbedderNotAvailableError(
                f"El módulo {ruta} no expone la clase {clase}."
            )
        _CACHE[llave] = getattr(modulo, clase)(device=device)
    return _CACHE[llave]
