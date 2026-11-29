# Alternativa a ECAPA-TDNN para verificación de hablante

**Fecha:** 2026-11-29
**Estado:** Diseño aprobado
**Objetivo:** Construir un sistema de verificación de frase + identidad de voz que sirva como
alternativa explicable a una solución existente basada en Whisper + ECAPA-TDNN, con la variante
x-vector (TDNN) como modelo alternativo principal.

---

## 1. Contexto y motivación

Existe una solución previa (Whisper + ECAPA-TDNN) que ya funciona. El objetivo **no** es superarla,
sino ofrecer una segunda opción **sencilla de explicar capa por capa**. La explicación principal del
trabajo seguirá centrada en ECAPA-TDNN; la alternativa existe para contrastar.

No hay un sistema formal previo al cual integrarse todavía. Por eso este proyecto se diseña
autocontenido, pero con **la pieza del modelo intercambiable aislada desde el primer día**, de modo
que el código pueda adoptarse sin reescritura.

### Decisión: modelo alternativo = x-vector (TDNN)

Se descartan por ahora:

| Opción | Motivo del descarte |
|---|---|
| GE2E / Resemblyzer (LSTM, 256-d) | Paquete sin mantenimiento (~3 años), dependencias frágiles (`webrtcvad` requiere compilación C) en Python 3.12 |
| TitaNet-Small (NVIDIA NeMo) | Excelente, pero exige NeMo (~2 GB de dependencias) y su explicación es más compleja |

Se elige **SpeechBrain `spkrec-xvect-voxceleb`**:

- Arquitectura TDNN de 5 bloques + pooling estadístico + capa densa → embedding de **512 dimensiones**.
- Es el **antepasado directo de ECAPA** (ECAPA = x-vector con atención), lo que da un contraste
  pedagógico limpio: *misma familia, ECAPA añade atención*.
- Licencia **Apache-2.0**, pesos entrenados en VoxCeleb 1+2.
- Misma API y mismos formatos de carga que el modelo ECAPA de SpeechBrain → cero fricción.

ECAPA-TDNN se implementará también como segundo embedder (`spkrec-ecapa-voxceleb`, 192-d) para poder
comparar ambos en la misma página.

---

## 2. Datos disponibles

Verificado sobre el archivo `Dataset voz.zip` extraído en `data/raw/Dataset voz/`.

| Atributo | Valor |
|---|---|
| Archivos WAV | 1410 (705 grabaciones × 2 micrófonos) |
| Participantes | 30 carpetas |
| Frases por participante | 15 |
| Formato | 16 kHz, mono, 16 bits, PCM |
| Duración | p05 2.52 s · p50 4.35 s · p95 10.32 s · máx 15.30 s |
| Silencio inicial | 0 – 0.68 s (requiere recorte) |
| Clipping | 0 de 150 muestras revisadas |
| Duración total | ~12.2 min en la muestra; ~2 h en todo el dataset |

### 2.1 Micrófonos

`MicA` y `MicB` **no son copias**: son dos capturas simultáneas y distintas de la misma frase
(correlación ≈ -0.02, niveles RMS distintos). Esto aporta una variación de canal real y gratuita.

### 2.2 Frases

- **Frases 1–5:** `Yo soy [Nombre] y mi voz es mi clave de acceso al sistema`, con variaciones de
  velocidad y tono. **Este es el flujo real de operación y ya está grabado.**
- **Frases 6–10:** pangramas y frases ricas en fonética.
- **Frases 11–15:** preguntas abiertas y habla espontánea.

### 2.3 Participantes

**Internos (17) — se enrolan y se evalúan como genuinos:**

| Carpeta | Nombre a mostrar | Grupo |
|---|---|---|
| ana | Ana Paulina | Equipo principal |
| andrea | Andrea | Equipo principal |
| bernardo | Bernardo | Equipo principal |
| carlos | Carlos | Equipo principal |
| diego | Diego | Equipo principal |
| francisco | Francisco | Equipo principal |
| irving | Irving | Equipo principal |
| armando | José Gastelum | Equipo principal |
| marco | Marco | Equipo principal |
| alejandro | Alejandro | Otro equipo |
| bruno | Bruno | Otro equipo |
| daniel | Daniel | Otro equipo |
| gabriel | Gabriel | Otro grupo |
| joel | Joel | Otro equipo |
| joseluis | José Luis | Otro equipo |
| juan | Juan Pablo | Otro equipo |
| lanna | Lanna | Otro equipo |

**Externos (13) — nunca se enrolan; se usan como impostores en la evaluación:**

angel (Ángel), bambi (Bambi), dadinirth (Jesús Dadinirth), edgarabraham (Edgar), emir (Emir),
javier (Javier), jeylen (Jeylen), josecarlos (José Carlos), julioalejandro (Julio), kareli (Kareli),
kitzia (Kitzia), oscar (Óscar), said (Said).

Nota: algunos externos tienen solo un día de grabación (bambi, emir, kitzia grabaron el Día 2). No
afecta, porque no se enrolan.

---

## 3. Arquitectura

```
audio (WAV, 16 kHz)
   │
   ├─ Preproceso: recorte de silencios + normalización de volumen
   │
   ├─ RAMA CONTENIDO  ─── ASR (faster-whisper) ──► texto ──► ¿coincide con "Yo soy <declarado>"?
   │
   ├─ RAMA IDENTIDAD  ─── SpeakerEmbedder ──► embedding L2-normalizado
   │                                              └─► coseno contra huellas enroladas
   │
   └─ Decisión conjunta (4 resultados posibles)
```

### 3.1 El contrato central

Toda la pieza intercambiable se reduce a este protocolo:

```python
class SpeakerEmbedder(Protocol):
    name: str                                # "xvector" | "ecapa"
    dim: int                                 # 512 | 192
    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray: ...
```

`embed` recibe audio mono float32 en [-1, 1] a 16 kHz y devuelve un vector **L2-normalizado** de
dimensión `dim`. Nada más. El resto del sistema (`enroll`, `verify`, `eval`, API, web) consume este
protocolo y no conoce qué red hay dentro.

Cambiar de modelo es un parámetro, no un refactor.

### 3.2 Registro de embedders

```python
REGISTRY = {
    "xvector": XVectorTDNN,   # alternativa principal
    "ecapa":   ECAPATDNN,     # referencia
}
```

Los pesos se cargan de forma perezosa (lazy) y se mantienen en memoria una sola vez por proceso.

### 3.3 Estructura de carpetas

```
AlternativaAudios/
├─ data/raw/Dataset voz/          ← dataset extraído (solo lectura)
├─ artifacts/voices/              ← huellas .npz por persona y por modelo
├─ src/voiceid/
│   ├─ audio.py                   ← carga, recorte de silencios, normalización
│   ├─ catalog.py                 ← catálogo de participantes y frases
│   ├─ embedders/
│   │   ├─ base.py                ← Protocol SpeakerEmbedder
│   │   ├─ xvector.py             ← SpeechBrain spkrec-xvect-voxceleb
│   │   ├─ ecapa.py               ← SpeechBrain spkrec-ecapa-voxceleb
│   │   └─ registry.py            ← carga perezosa por nombre
│   ├─ asr.py                     ← transcripción con faster-whisper
│   ├─ phrase.py                  ← normalización de texto, alias, coincidencia
│   ├─ verify.py                  ← decisión conjunta
│   ├─ enroll.py                  ← construcción de huellas
│   ├─ evaluate.py                ← EER, AUC, FAR/FRR, matrices
│   └─ api.py                     ← FastAPI
├─ web/                           ← página de prueba (HTML plano + JS)
├─ scripts/                       ← CLI: enroll, evaluate, serve
├─ tests/
└─ docs/superpowers/specs/
```

---

## 4. Componentes

### 4.1 `audio.py` — preproceso

1. Leer WAV (16 kHz mono; si difiere, remuestrear).
2. **Recorte de silencios** por energía en ventanas de 25 ms: descartar las ventanas por debajo del
   5 % de la energía máxima de la grabación, con un margen de 100 ms a cada lado.
3. **Normalización de volumen**: escalar por pico a -1 dBFS, con guarda contra división por cero.
4. Devolver `np.float32` en [-1, 1].

Requisito de calidad: una grabación sin voz detectable (todo por debajo del umbral) debe producir un
error explícito, no un recorte vacío.

### 4.2 `catalog.py` — fuente única de verdad

Un único archivo con los 30 participantes: carpeta, nombre visible, grupo (`principal`, `otro`,
`externo`), y si se enrola (`True` para los 17 internos). También el catálogo de las 15 frases y sus
textos canónicos, con la plantilla `[Nombre]` de las frases 1–5 resuelta por participante.

Todo el sistema lee de aquí. No se duplica la lista en ningún otro lugar.

### 4.3 `embedders/` — los dos modelos

**xvector.py:** `EncoderClassifier.from_hparams("speechbrain/spkrec-xvect-voxceleb")`. Fbank de
24 mels, normalización media-var por enunciado, TDNN de 5 bloques (canales 512→512→512→512→1500),
kernel sizes [5,3,3,1,1], dilations [1,2,3,1,1], pooling estadístico, capa densa a 512.

**ecapa.py:** `EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")`. Fbank de 80
mels, bloques Res2Net de 1024 canales, SE-Res2Block con atención, attentive statistical pooling
(128 canales de atención), capa densa a 192.

**Ambos** aplican L2-normalización antes de devolver el vector, para que la comparación sea siempre
coseno y los umbrales sean comparables entre modelos.

Ambos exponen además un atributo `layer_map` (lista ordenada de `(nombre, descripción, salida)`) que
alimenta la página de explicación capa por capa.

### 4.4 `asr.py` — transcripción

- **faster-whisper**, modelo `small`, `compute_type="int8"`.
- `language="es"`, `beam_size=5`, `vad_filter=False` (el preproceso ya recorta).
- Devuelve el texto en minúsculas, sin puntuación, y la lista de palabras si está disponible.
- El modelo se carga una vez y se reutiliza.

### 4.5 `phrase.py` — coincidencia de frase

La comparación **no** puede ser de texto exacto: la lectura del nombre cambia según el hablante y
Whisper escribe con variantes.

1. **Normalización** de ambos textos: minúsculas, sin acentos, sin puntuación, espacios colapsados.
2. **Números** (`1`–`10`) normalizados a palabra (`uno`…`diez`) y viceversa.
3. **Alias de nombres**: cada participante tiene una lista de formas aceptables (`Andrés`… no
   aplica; sí `ana`/`paulina`/`ana paulina`, `jose`/`gastelum`/`jose gastelum`, `juan`/`juan pablo`,
   `jesus`/`dadinirth`, `julio`/`julio alejandro`). La lista vive en `catalog.py`.
4. **Puntuación de similitud** con dos medidas combinadas:
   - similitud de tokens con `difflib.SequenceMatcher` sobre el texto completo;
   - coincidencia del token del nombre declarado dentro de la transcripción.
5. `phrase_ok = (similitud >= 0.80) and (nombre_declarado_presente)`.

El umbral 0.80 se calibrará con los datos y se dejará en configuración, no escrito en el código.

### 4.6 `enroll.py` — huellas de voz

Para cada uno de los 17 internos y cada modelo:

- Tomar los audios de `Día 1, frases 6–15, MicA` (10 audios).
- Calcular el embedding de cada uno, **pesado por duración** (un audio de 10 s pesa más que uno de
  1.4 s; se usa la raíz de la duración como peso para no dejar que uno solo domine).
- Promediar y L2-normalizar el resultado → **una huella de 512-d (xvector) o 192-d (ecapa)**.
- Guardar en `artifacts/voices/{modelo}/{carpeta}.npz` junto con `name`, `group`, `dim` y la lista
  de audios usados.

Determinista: el mismo dataset produce siempre la misma huella. El script debe ser idempotente.

### 4.7 `verify.py` — decisión conjunta

```
entrada: audio, nombre_declarado, modelo
1. preprocesar audio
2. phrase_ok = asr + coincidencia contra la frase canónica del nombre declarado
3. emb = embedder.embed(audio)
   similitudes = coseno(emb, huellas de los 17)     ← 1:N
   mejor, score = argmax
   speaker_ok = (mejor == nombre_declarado) and (score >= umbral)
4. decisión:
   phrase_ok and speaker_ok → accept
   phrase_ok and not speaker_ok → reject, "La frase es correcta, pero la voz no corresponde a <X>."
   not phrase_ok and speaker_ok → reject, "La voz corresponde a <X>, pero la frase no coincide."
   not phrase_ok and not speaker_ok → reject, "Ni la frase ni la voz coinciden."
```

Detalle importante: `speaker_ok` exige **las dos cosas**, que el mejor candidato sea el declarado y
que supere el umbral. Es lo que hace que impostores internos se rechacen correctamente.

El umbral es **por modelo** y sale de la calibración (sección 5.2), guardado en
`artifacts/voices/{modelo}/threshold.json`.

### 4.8 `evaluate.py` — evaluación honesta

**Particiones (sin fuga de datos):**

| Uso | Audio |
|---|---|
| Enrolar | Día 1, frases 6–15, MicA |
| Calibrar umbral | Día 1, frases 6–10, MicB |
| Probar | Día 2, frases 1–5, MicB (flujo real, otro día y otro canal) |

Participantes que solo tienen un día (bambi, emir, kitzia) no participan como genuinos, solo como
impostores.

**Advertencia que se declara en el reporte:** el caso "alguien dice *Yo soy Ana* con la voz de Óscar"
**no está grabado**, porque cada quien grabó su propio nombre. Por eso la evaluación se hace por
ramas y no se presenta un único número global que parezca más de lo que es.

**Métricas por rama:**

- *Identidad (1:1):* pares genuinos Día1↔Día2 contra pares impostores (17 internos + 13 externos).
  EER, AUC, FAR y FRR a umbral calibrado.
- *Identidad (1:N):* matriz de confusión 17×17 sobre los audios de prueba, con accuracy top-1.
- *Frase:* positivos (frases 1–5 con el nombre correcto) contra negativos (frases 6–15, y frases de
  otro hablante declaradas como propias). Accuracy, y precision/recall.
- *Extremo a extremo:* sobre las combinaciones que sí existen en los datos (positivo real, frase
  correcta con hablante equivocado **simulada por sustitución de audio** — esto se reporta como
  simulación, no como medición real).

**Calibración del umbral:** barrer 0.10–0.95 en pasos de 0.01 sobre el conjunto de calibración y
elegir el umbral que minimiza EER. Se reporta la curva completa, no solo el punto elegido.

### 4.9 `api.py` — contrato HTTP

`POST /api/verify` (multipart: `audio`; form: `declared_name`, `model`):

```json
{
  "decision": "accept | reject",
  "phrase_ok": true,
  "speaker_ok": false,
  "reason": "La frase es correcta, pero la voz no corresponde a Ana.",
  "declared": "Ana Paulina",
  "transcript": "yo soy ana y mi voz es mi clave de acceso al sistema",
  "scores": { "best_match": "Irving", "similarity": 0.61, "threshold": 0.72 },
  "model": "xvector",
  "timings_ms": { "preprocess": 41, "asr": 1240, "embed": 88, "total": 1369 }
}
```

Auxiliares:

| Endpoint | Para qué |
|---|---|
| `GET /api/health` | Estado; si ASR y cada embedder cargaron bien |
| `GET /api/models` | Modelos disponibles, su `dim` y umbral |
| `GET /api/speakers?model=` | Personas enroladas y su grupo |
| `POST /api/enroll` | Re-enrolar una persona con N audios |
| `POST /api/identify` | 1:N libre, sin nombre declarado |
| `GET /api/eval?model=` | Reporte de evaluación del modelo |

Con `model="both"`, la respuesta incluye una clave `results` con la decisión de cada modelo lado a
lado, más un campo `disagreement: true|false`.

Errores siempre con el mismo formato: `{"error": {"code": "...", "message": "..."}}`.

### 4.10 `web/` — página de prueba

Una sola pantalla, HTML plano + JS, servida por FastAPI. Sin build step.

- Selector de modelo: xvector / ecapa / ambos.
- Nombre declarado, con autocompletado de los 17 internos.
- Grabar con `MediaRecorder` o subir WAV.
- Dos tarjetas de resultado, una por rama, con ✔/✘ y el motivo en texto claro.
- Tabla de similitudes de los 17 candidatos.
- Pestaña **"Cómo decide"**: muestra el vector intermedio de cada capa de ambos modelos, para la
  explicación técnica.
- Pestaña **"Evaluación"**: corre `evaluate.py` y muestra EER/AUC/confusión por modelo.

---

## 5. Decisiones de configuración

| Decisión | Valor | Motivo |
|---|---|---|
| Runtime | `uv` + **Python 3.12.15** | Python 3.13 da fricción con torch |
| Whisper | faster-whisper `small`, int8 | Cabe en 4 GB de VRAM; no requiere `ffmpeg` en el sistema |
| Embedding ECAPA | 192-d | Salida nativa del modelo |
| Embedding x-vector | 512-d | Salida nativa del modelo |
| Comparación | coseno sobre vectores L2-normalizados | Independiente de la norma; comparable entre modelos |
| Umbral | Por modelo, calibrado por EER | No se escribe en el código |

---

## 6. Manejo de errores

| Caso | Comportamiento |
|---|---|
| WAV ilegible o no WAV | Error `AUDIO_INVALID`, mensaje claro |
| Audio sin voz detectable | Error `NO_SPEECH` |
| Persona declarada no enrolada | Error `UNKNOWN_SPEAKER`, con la lista válida |
| Modelo no disponible | Error `MODEL_NOT_AVAILABLE` |
| Pesos no descargados y sin red | Error `MODEL_DOWNLOAD_FAILED` con instrucción |
| Audio muy corto (< 0.5 s útiles) | Error `AUDIO_TOO_SHORT` |

---

## 7. Pruebas

- **Unitarias** (sin modelos): recorte de silencios, normalización, normalización de texto, alias,
  coincidencia de frase, coseno, decisión conjunta con puntuaciones sintéticas. Todo con datos
  falsos y rápidos.
- **De integración** (con modelos): cargar cada embedder y verificar `dim` y que el vector esté
  L2-normalizado.
- **De contrato**: ambos embedders pasan el mismo test parametrizado, demostrando que son
  intercambiables.
- **De evaluación**: correr con un participante y partición reducida, comprobando que el reporte
  tiene la estructura esperada.

Ninguna prueba debe descargar modelos de red en CI. Las de integración se marcan y se omiten si los
pesos no están en caché.

---

## 8. Alcance

**Entra:** preproceso, dos embedders intercambiables, ASR, enrolamiento, calibración de umbral,
evaluación por ramas, API y página de prueba.

**No entra:** autenticación, base de datos, despliegue en servidor, anti-spoofing (detección de voz
sintética o reproducción). El anti-spoofing se declara como limitación conocida: es el hueco real de
todo sistema de voz biométrica y debe mencionarse antes de que alguien lo pregunte.

---

## 9. Restricción de hardware

El equipo tiene 15.6 GB de RAM, de los cuales habitualmente hay **menos de 2 GB libres** por otros
procesos del usuario. La instalación de torch y la primera ejecución de Whisper deben hacerse con
RAM disponible; el usuario pidió que se le avise antes de cualquier paso que consuma memoria de forma
significativa. Todo lo que sea escribir código y archivos de texto va primero.
