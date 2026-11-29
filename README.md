# voiceid

Verificación de frase + identidad de voz. Alternativa explicable a ECAPA-TDNN usando
**x-vector (TDNN)** como modelo principal y **ECAPA-TDNN** como referencia.

El usuario dice *"Yo soy \<nombre\> y mi voz es mi clave de acceso al sistema"*. El sistema
confirma dos cosas en paralelo: que la frase es correcta y que la voz pertenece a esa persona.

## Cómo decide

```
audio ─┬─ Rama de contenido  → Whisper → ¿coincide la frase?
       └─ Rama de identidad  → x-vector / ECAPA → coseno vs huellas enroladas
                                        ↓
                        frase ✔ + voz ✔ → ACEPTAR
                        frase ✔ + voz ✘ → "la frase es correcta, pero la voz no"
                        frase ✘ + voz ✔ → "la voz es correcta, pero la frase no"
                        frase ✘ + voz ✘ → RECHAZAR
```

## Instalación

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev,models]"
```

O en una VM Linux, todo de una vez:

```bash
bash scripts/setup_vm.sh
```

## Uso

```bash
.venv/bin/python scripts/enroll.py   --model all    # huellas de los 17 internos
.venv/bin/python scripts/evaluate.py --model all    # umbral por EER y métricas
.venv/bin/python scripts/serve.py --host 0.0.0.0    # web en :8000
```

## Estructura del dataset

```
data/raw/Dataset voz/<carpeta>/<carpeta>-Frase<N>-Dia<D>-Mic<A|B>.wav
```

1410 WAV de 16 kHz mono. 17 participantes internos (se enrolan) y 13 externos
(impostores en la evaluación, nunca se enrolan).

| Uso | Audio |
|---|---|
| Enrolar | Día 1, frases 6–15, MicA (10 audios) |
| Calibrar umbral | Día 1, frases 6–10, MicB (5 audios) |
| Probar | Día 2, frases 1–5, MicB (5 audios) |

Las tres particiones usan días o micrófonos distintos, así que no hay fuga de datos.

## Integración

El contrato es `voiceid.embedders.base.SpeakerEmbedder`:

```python
class SpeakerEmbedder(Protocol):
    name: str   # "xvector" | "ecapa"
    dim: int    # 512 | 192
    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray: ...
```

Todo el resto del sistema (enrolamiento, verificación, evaluación, API) consume ese
protocolo y no conoce el modelo concreto. Cambiar de modelo es un parámetro.

## Modelos

| Modelo | Origen | Dim | Licencia |
|---|---|---|---|
| x-vector (TDNN) | SpeechBrain `spkrec-xvect-voxceleb` | 512 | Apache-2.0 |
| ECAPA-TDNN | SpeechBrain `spkrec-ecapa-voxceleb` | 192 | Apache-2.0 |
| Whisper `small` int8 | faster-whisper | — | MIT |

No se entrena nada: se usan pesos preentrenados y se calculan huellas por promedio.

## Documentación

- `docs/superpowers/specs/2026-11-29-alternativa-ecapa-design.md` — diseño completo
- `docs/superpowers/plans/2026-11-29-alternativa-ecapa.md` — plan de implementación
- `docs/CAPAS.md` — explicación capa por capa de ambos modelos

## Aviso sobre los datos

El dataset contiene **voces reales de personas identificadas por nombre**. Es dato
biométrico. Se publica aquí con autorización de quien lo recopiló; si reutilizas este
proyecto, no uses grabaciones de terceros sin su consentimiento.

## Limitaciones conocidas

- **Sin anti-spoofing.** No distingue voz real de una grabación reproducida o sintética.
- El caso "frase correcta dicha con la voz de otra persona" no está grabado en el
  dataset, así que la evaluación se reporta por ramas separadas y no como un único número.
