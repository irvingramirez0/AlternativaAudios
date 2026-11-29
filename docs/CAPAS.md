# Cómo decide el sistema, capa por capa

Documento para la presentación. Explica las dos ramas, las capas de cada modelo y las
métricas reales medidas sobre el dataset.

---

## 1. Qué recibe y qué devuelve

Recibe un WAV de una persona diciendo *"Yo soy \<nombre\> y mi voz es mi clave de acceso al
sistema"*. Devuelve una de cuatro respuestas:

| Frase | Voz | Resultado |
|---|---|---|
| ✔ | ✔ | **Aceptar** |
| ✔ | ✘ | *"La frase es correcta, pero la voz no corresponde a X"* |
| ✘ | ✔ | *"La voz corresponde a X, pero la frase no coincide"* |
| ✘ | ✘ | *"Ni la frase ni la voz coinciden"* |

Son dos ramas en paralelo y una decisión conjunta. Ninguna rama sola es suficiente:
decir la frase correcta no prueba identidad, y sonar como alguien no prueba que dijo la frase.

---

## 2. x-vector (TDNN) — la alternativa, 512 dimensiones

El modelo más simple de los dos. Es el **antepasado directo de ECAPA**.

| # | Capa | Qué hace | Salida |
|---|---|---|---|
| 1 | Fbank (24 mels) | Convierte el audio en 24 bandas de frecuencia perceptuales cada 25 ms | T × 24 |
| 2 | Normalización media-var | Resta la media y divide por la desviación del enunciado; así el volumen no importa | T × 24 |
| 3 | Bloque TDNN 1 | Convolución 1D en el tiempo (kernel 5), 512 filtros; captura cambios espectrales cercanos | T × 512 |
| 4 | Bloque TDNN 2 | Convolución dilatada (dilación 2), 512 filtros; ensancha el contexto sin más parámetros | T × 512 |
| 5 | Bloque TDNN 3 | Convolución dilatada (dilación 3), 512 filtros; más contexto temporal | T × 512 |
| 6 | Bloque TDNN 4 | Convolución 1D (kernel 1), 512 filtros; mezcla canales | T × 512 |
| 7 | Bloque TDNN 5 | Convolución 1D (kernel 1), 1500 filtros; expande la representación | T × 1500 |
| 8 | Pooling estadístico | Resume la secuencia en media y desviación estándar; **aquí se pierde el orden y queda la "voz promedio"** | 3000 |
| 9 | Capa densa de 512 | Proyección final; la huella de voz | 512 |

**La clave de la explicación:** los bloques 3–7 miran el espectro a distintos alcances
temporales (dilataciones 1, 2, 3), y el paso 8 resume todo el audio en dos números por canal.
No hay nada que "preste atención" a tramos concretos: todos los instantes pesan igual.

---

## 3. ECAPA-TDNN — la referencia, 192 dimensiones

Misma familia, tres diferencias: bloques **Res2Net** en vez de TDNN, **atención** en el
pooling, y proyección final más compacta.

| # | Capa | Qué hace | Salida |
|---|---|---|---|
| 1 | Fbank (80 mels) | 80 bandas en vez de 24: más resolución espectral | T × 80 |
| 2 | Normalización media-var | Iguala la estadística del enunciado | T × 80 |
| 3 | Res2Net 1 (dil. 1) | Convolución 1D de 1024 canales con conexiones internas jerárquicas; mira el espectro a varias escalas a la vez | T × 1024 |
| 4 | Res2Net 2 (dil. 2) | Igual, dilatación 2 | T × 1024 |
| 5 | Res2Net 3 (dil. 3) | Igual, dilatación 3 | T × 1024 |
| 6 | Concat + conv 1×1 | Une los tres bloques en un solo mapa | T × 1024 |
| 7 | SE-Res2Block | Squeeze-Excitation: aprende qué canales importan y los reescala | T × 3072 |
| 8 | **Pooling con atención** | En vez de media plana, pondera los instantes: los tramos característicos pesan más | 3072 |
| 9 | Capa densa de 192 | Huella de voz, más compacta | 192 |

**La clave de la explicación:** la capa 8 es la diferencia conceptual. El x-vector pregunta
*"¿cuál es el promedio de la voz?"*; ECAPA pregunta *"¿en qué momentos de esta grabación se
distingue mejor esta voz, y qué dicen esos momentos?"*.

---

## 4. Comparación

| | x-vector | ECAPA-TDNN |
|---|---|---|
| Familia | TDNN | TDNN + Res2Net + atención |
| Bandas Fbank | 24 | 80 |
| Bloque | Convolución dilatada | Res2Net jerárquico |
| Pooling | Estadístico (media + desv.) | Con atención aprendida |
| Atención | No | Sí |
| Dimensión | 512 | 192 |
| Salida L2-normalizada | Sí | Sí |

---

## 5. Métricas reales (medidas en la VM, dataset completo)

17 participantes internos enrolados; 13 externos usados como impostores.
Particiones sin fuga: enrolar (Día 1, frases 6–15, MicA), calibrar (Día 1, frases 6–10,
MicB), probar (Día 2, frases 1–5, MicB).

| Métrica | x-vector | ECAPA |
|---|---|---|
| Umbral calibrado (EER) | 0.96 | 0.60 |
| EER | 0.96 % | 0.00 % |
| AUC | 0.9998 | 1.0000 |
| **Identificación top-1 (1:N)** | **100 %** | **100 %** |
| Exactitud 1:N con umbral | 87.06 % | 91.76 % |
| Rechazo de externos | 74.4 % | 100 % |
| Verificación completa (4 s) | 0.79 s | 1.18 s |

### Cómo leer estas cifras

- **Top-1 es 100 % en los dos.** Ninguno confunde a una persona con otra.
- La diferencia entre "top-1" y "exactitud 1:N" son **falsos rechazos**: el sistema elige
  bien, pero con una similitud menor al umbral, así que responde "no estoy seguro".
- La diferencia real entre modelos está en el **rechazo de externos**: x-vector deja pasar a
  1 de cada 4 impostores; ECAPA rechaza a los 13.
- El objetivo del proyecto era **no** superar a ECAPA, y se cumple: ECAPA es mejor en todo.

### Limitación metodológica que se declara

El umbral se calibra con MicB pero se prueba con MicB, mientras el enrolamiento usa MicA.
Esa diferencia de micrófono ensancha el conjunto de impostores y **hace que x-vector parezca
peor de lo que sería en condiciones homogéneas**. Se documenta en vez de corregirse a
conveniencia.

Además, el caso "frase correcta dicha con la voz de otra persona" **no está grabado** en el
dataset: cada participante grabó su propio nombre. Por eso las ramas se evalúan por separado y
no se reporta un único número global.

---

## 6. Tiempos medidos (n2-standard-4, 4 vCPU, sin GPU)

| Operación | Tiempo |
|---|---|
| Whisper `tiny` (4 s de audio) | 403 ms |
| Whisper `base` (4 s) ← usado | **701 ms** |
| Whisper `small` (4 s) | 2054 ms |
| x-vector embedding | 21–26 ms |
| ECAPA embedding (4 hilos) | 491 ms |

Los tres tamaños de Whisper transcriben correctamente la frase de enrolamiento. Se usa
`base` con `beam_size=1` porque la latencia en vivo importa y la frase es conocida de antemano.

**No se entrenó ningún modelo.** Los pesos vienen preentrenados (VoxCeleb 1+2); este proyecto
solo calcula huellas por promedio y compara con similitud coseno.

---

## 7. Por qué la decisión es conjunta

Si solo se verificara la frase, cualquiera que memorice la contraseña pasaría.
Si solo se verificara la voz, una grabación de la persona real pasaría sin decir nada.
Las dos ramas juntas exigen **estar presente** y **saber qué decir**.

Hueco conocido y declarado: **no hay anti-spoofing**. Una grabación reproducida del dueño de la
voz pasaría ambas ramas. Detectar eso requiere un modelo adicional entrenado contra voces
sintéticas, que está fuera del alcance de este proyecto.
