import numpy as np
import pytest

from voiceid.embedders.base import SpeakerEmbedder, EmbedderNotAvailableError


def test_xvector_cumple_el_protocolo():
    xv = pytest.importorskip("voiceid.embedders.xvector")
    cls = xv.XVectorTDNN
    assert hasattr(cls, "name") and hasattr(cls, "dim") and callable(cls.embed)


def test_ecapa_cumple_el_protocolo():
    ec = pytest.importorskip("voiceid.embedders.ecapa")
    cls = ec.ECAPATDNN
    assert hasattr(cls, "name") and hasattr(cls, "dim") and callable(cls.embed)


def test_registro_desconocido_lanza_error():
    from voiceid.embedders.registry import get_embedder
    with pytest.raises(EmbedderNotAvailableError):
        get_embedder("modelo_inventado")
