"""Copia audios de referencia de cada persona para que la página los reproduzca.

Son solo guía: quien graba escucha a la propia persona y la imita en tono y ritmo.
"""
import shutil
import wave
from pathlib import Path

BASE = Path("data/raw/Dataset voz")
DESTINO = Path("artifacts/frases")
DESTINO.mkdir(parents=True, exist_ok=True)


def catalogo():
    from voiceid.catalog import enrolled_participants
    return enrolled_participants()


def copiar(persona, frase, dia, mic):
    origen = BASE / persona / f"{persona}-Frase{frase}-Dia{dia}-{mic}.wav"
    if not origen.exists():
        for d in (1, 2):
            for m in ("MicA", "MicB"):
                alt = BASE / persona / f"{persona}-Frase{frase}-Dia{d}-{m}.wav"
                if alt.exists():
                    origen = alt
                    break
            if origen.exists():
                break
    if not origen.exists():
        return False
    destino = DESTINO / f"{persona}-frase{frase}.wav"
    shutil.copyfile(origen, destino)
    return True


n = 0
for p in catalogo():
    # Frase 1: sirve de guía para "Yo soy <nombre>" y para la frase larga.
    if copiar(p.folder, 1, 2, "MicB"):
        n += 1
print(f"{n} audios de referencia copiados en {DESTINO}")
