# Cómo decide el sistema, capa por capa

Documento para la presentación. Explica las dos ramas, las capas del modelo x-vector y las
métricas reales medidas sobre el dataset.

---

## 1. Qué recibe y qué devuelve

Recibe un WAV con una de estas frases:

- **Larga (recomendada):** *"Yo soy \<nombre\> y mi voz es mi clave de acceso al sistema"*
- **Corta:** *"Yo soy \<nombre\>"*
- **Cualquiera de las 15 del dataset** (pangramas, preguntas, etc.)

Devuelve una de estas respuestas:

| Frase | Voz | Resultado |
|---|---|---|
| ✔ | ✔ | **Aceptar** |
| ✔ | ✘ | *"La frase es correcta, pero la voz no corresponde a X"* |
| ✘ | ✔ | *"La voz corresponde a X, pero la frase no coincide"* |
| ✘ | ✘ | *"Ni la frase ni la voz coinciden"* |

Son dos ramas en paralelo y una decisión conjunta. Ninguna rama sola es suficiente:
decir la frase correcta no prueba identidad, y sonar como alguien no prueba que dijo la frase.

### La frase corta funciona, pero está medida como frágil

Los datos no son mi opinión, son mediciones sobre los 17 internos:

| | Frase larga (4.0 s) | "Yo soy \<nombre\>" (1.1 s) |
|---|---|---|
| Similitud media del genuino | 0.971 | 0.933 |
| Umbral calibrado | 0.96 | **0.90** |
| EER | 3.9 % | **16.7 %** |
| AUC | 0.9957 | 0.8933 |
| Top-1 | 17/17 | 15/17 |

El sistema **acepta la frase corta** con su propio umbral, pero la página recomienda la larga.
Con 1.1 s de audio la información no alcanza: la varianza del embedding se dispara y Whisper
confunde nombres parecidos ("André" por Andrea, "Carl" por Carlos, "gracias" por nada).

Se probó mejorar el ASR para la frase corta. Resultados sobre 6 recortes reales:

| Configuración | Nombres correctos |
|---|---|
| `base` beam=1 (actual) | 3/6 |
| `base` beam=5 | 3/6 |
| `small` beam=1 | 4/6 |
| `base` + contexto previo | 4/6 |

Ninguna resuelve el caso: Ana y Andrea —los nombres más parecidos del dataset— fallan en
todas. La conclusión es que el problema es la falta de información en 1.1 s, no la
configuración del ASR.

---

## 2. x-vector (TDNN) — el modelo, 512 dimensiones

Una red convolucional temporal de 5 bloques con resumen estadístico. Nueve pasos
explicables de principio a fin.

| # | Capa | Qué hace | Salida |
|---|---|---|---|
| 1 | **Fbank (24 mels)** | Convierte el audio en 24 bandas de frecuencia perceptuales cada 25 ms. Es la representación que "ve" la red: una matriz de tiempo × banda | T × 24 |
| 2 | **Normalización media-var** | Resta la media y divide por la desviación de todo el enunciado. Así el volumen del micrófono deja de importar: dos grabaciones de la misma voz a distinto nivel quedan equivalentes | T × 24 |
| 3 | **Bloque TDNN 1** | Convolución 1D sobre el tiempo (kernel 5) con 512 filtros. Captura cómo cambia el espectro entre instantes cercanos — los formantes de cada fonema | T × 512 |
| 4 | **Bloque TDNN 2** | Convolución dilatada (dilación 2), 512 filtros. Mira dos pasos a cada lado: ensancha el contexto **sin añadir parámetros** | T × 512 |
| 5 | **Bloque TDNN 3** | Convolución dilatada (dilación 3), 512 filtros. Sigue ampliando el contexto temporal | T × 512 |
| 6 | **Bloque TDNN 4** | Convolución 1D (kernel 1), 512 filtros. Mezcla los canales ya calculados sin mirar el tiempo | T × 512 |
| 7 | **Bloque TDNN 5** | Convolución 1D (kernel 1), 1500 filtros. Expande la representación antes del resumen | T × 1500 |
| 8 | **Pooling estadístico** | **El paso clave.** Resume toda la secuencia temporal en dos vectores: media y desviación estándar de cada canal. Aquí se pierde el orden y queda la "voz promedio" | 3000 |
| 9 | **Capa densa de 512** | Proyección final que comprime el resumen a 512 números: la huella de voz. Se normaliza a longitud 1 para comparar por coseno | 512 |

### La idea en una frase

Las capas 3–7 miran el espectro a distintos alcances temporales (dilataciones 1, 2 y 3)
y la capa 8 resume todo el audio en **dos números por canal**. No hay nada que "preste
atención" a tramos concretos: todos los instantes pesan igual.

### Por qué la dilatación importa

Una convolución normal solo ve sus vecinos inmediatos. La dilatación inserta huecos entre
las conexiones: con dilatación 2, cada filtro "ve" el instante actual y los que están a dos
y cuatro posiciones. Así la red cubre segundos de audio con la misma cantidad de
parámetros, y los fonemas quedan conectados con el ritmo de la frase.

### Cómo se convierte en identidad

1. Se pasan los 10 audios de enrolamiento de una persona y se obtiene un vector de 512 por
   cada uno.
2. Se promedian, pesando por la raíz de la duración (un audio de 10 s cuenta más que uno de
   1.4 s, pero sin dominar).
3. El promedio se normaliza a longitud 1 → **esa es la huella de voz**.
4. Al verificar, se calcula la similitud coseno entre el vector nuevo y las 17 huellas.
   El candidato con mayor valor gana.

---

## 3. Métricas reales (medidas en la VM, dataset completo)

17 participantes internos enrolados; 13 externos usados como impostores.
Particiones sin fuga: enrolar (Día 1, frases 6–15, MicA), calibrar (Día 1, frases 6–10,
MicB), probar (Día 2, frases 1–5, MicB).

| Métrica | x-vector |
|---|---|
| Umbral calibrado (EER) | 0.96 |
| EER | 0.96 % |
| AUC | 0.9998 |
| **Identificación top-1 (1:N)** | **100 %** |
| Exactitud 1:N con umbral | 87.06 % |
| Rechazo de externos | 74.4 % |
| Verificación completa (4 s) | 0.79 s |

### Cómo leer estas cifras

- **Top-1 es 100 %.** El sistema nunca confunde a una persona con otra: siempre elige al
  hablante correcto entre los 17.
- La diferencia entre "top-1" y "exactitud 1:N" son **falsos rechazos**: elige bien, pero
  con una similitud menor al umbral, así que responde "no estoy seguro". Son 11 de 85
  audios de prueba.
- **El rechazo de externos es 74.4 %**: deja pasar a 1 de cada 4 impostores. Es la
  debilidad real del modelo y hay que decirla si alguien pregunta por seguridad.

### Limitaciones que se declaran

**Umbral y micrófonos.** El umbral se calibra con MicB y se prueba con MicB, mientras el
enrolamiento usa MicA. Esa diferencia de micrófono ensancha el conjunto de impostores y
hace que el rechazo de externos parezca peor de lo que sería con un solo micrófono.

**Caso no grabado.** El escenario "frase correcta dicha con la voz de otra persona" no está
en el dataset: cada participante grabó su propio nombre. Por eso las ramas se evalúan por
separado y no se reporta un único número global.

**Sin anti-spoofing.** Una grabación reproducida del dueño de la voz pasaría ambas ramas.
Detectar eso requiere un modelo adicional entrenado contra voces sintéticas, fuera del
alcance de este proyecto.

---

## 4. Tiempos medidos (n2-standard-4, 4 vCPU, sin GPU)

| Operación | Tiempo |
|---|---|
| Whisper `tiny` (4 s de audio) | 403 ms |
| **Whisper `base` (4 s) ← usado** | **701 ms** |
| Whisper `small` (4 s) | 2054 ms |
| x-vector embedding | 21–26 ms |
| **Verificación completa** | **0.79 s** |

Los tres tamaños de Whisper transcriben correctamente la frase de enrolamiento. Se usa
`base` con `beam_size=1` porque la latencia en vivo importa y la frase es conocida de
antemano: no hace falta que el modelo explore cinco hipótesis.

**No se entrenó ningún modelo.** Los pesos de x-vector vienen preentrenados en VoxCeleb 1+2
por los autores de SpeechBrain; este proyecto solo calcula huellas por promedio y compara
con similitud coseno.

---

## 5. Por qué la decisión es conjunta

Si solo se verificara la frase, cualquiera que memorice la contraseña pasaría.
Si solo se verificara la voz, una grabación de la persona real pasaría sin decir nada.
Las dos ramas juntas exigen **estar presente** y **saber qué decir**.

El texto transcrito se compara contra las frases aceptables usando dos condiciones:

1. **Similitud del texto completo** ≥ 0.80 (`difflib.SequenceMatcher` sobre textos
   normalizados: sin acentos, sin puntuación, dígitos convertidos a palabra).
2. **El nombre declarado aparece** en la transcripción, aceptando alias
   (`gastelum`, `armando`, `jose gastelum` → José Gastelum).

La segunda condición **solo se aplica a las frases que llevan el nombre en su plantilla**
(las 1–5 y la mínima). Exigirla en un pangrama sería imposible de cumplir.

Ambas condiciones se exigen juntas en las frases con nombre. Lo comprobé con datos reales:
*"yo soy Irving y mi voz es mi clave de acceso al sistema"* declarado como Ana da
**0.887 de similitud**, por encima del umbral. Sin la segunda condición, el sistema
aceptaría a cualquiera que memorice la frase.

Cuando no se declara una frase concreta, el sistema prueba las 16 opciones (15 del dataset
más la mínima) y se queda con la de mayor similitud. No basta con devolver la primera que
pase: si la persona dijo el pangrama 10, se reporta el 10 y no el 6.
