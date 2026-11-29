# Guía: ejecutar voiceid en una VM de GCP

**Resumen:** no se entrena nada. Todo es inferencia con pesos preentrenados. 3 horas de
una VM con 4 vCPU y 8–16 GB de RAM son suficientes, sin GPU.

---

## 1. Crear la VM

En la consola de GCP → Compute Engine → Crear instancia:

| Campo | Valor |
|---|---|
| Nombre | `voiceid` |
| Región | la más cercana (`us-central1` suele ser la más barata) |
| Tipo de máquina | **`n2-standard-4`** (4 vCPU, 16 GB) |
| GPU | **ninguna** |
| Disco de arranque | Ubuntu **24.04 LTS**, **30 GB** SSD |
| Firewall | marcar **"Permitir tráfico HTTP"** |
| Acceso | usa la clave SSH de GCP (se descarga sola con `gcloud`) |

### Por qué `n2-standard-4`

- 4 vCPU: `torch` usa todos los hilos al extraer embeddings.
- 16 GB: sobra. Pico real medido en el diseño ~3 GB.
- Sin GPU: ahorra $0.35–0.56/hora y solo cuesta ~1.5 s extra por verificación.

Si quieres gastar menos: `n2-standard-2` (2 vCPU, 8 GB, ~$0.097/h) también funciona;
todo tarda aproximadamente el doble.

### Si eliges GPU para la demo en vivo

Añade **una NVIDIA T4** (preferible) o **L4**. Convierte la máquina en `n1-standard-4` +
T4 o `g2-standard-4` + L4. Enciéndela solo para la demo y apágala después.

---

## 2. Conectarse

```bash
gcloud compute ssh voiceid --zone=us-central1-a
```

O desde la consola: botón **SSH** en la fila de la instancia.

---

## 3. Preparar todo (un comando)

```bash
# Instalar git, gh y clonar
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/irvingramirez0/AlternativaAudios.git
cd AlternativaAudios

# El dataset viene del release (necesita gh autenticado o descarga manual)
sudo apt-get install -y gh
gh auth login          # una vez; elige HTTPS y un token

bash scripts/setup_vm.sh
```

`setup_vm.sh` hace, en orden: paquetes del sistema, `uv`, Python 3.12, dependencias
(incluido torch), descarga y extrae el dataset, descarga los pesos de los tres modelos,
y corre las pruebas.

**Tiempo esperado: 8–15 minutos** (casi todo es descargar).

Si no quieres usar `gh`, descarga el zip desde
`https://github.com/irvingramirez0/AlternativaAudios/releases/tag/dataset` y ponlo como
`Dataset voz.zip` en la raíz del proyecto **antes** de correr el script.

---

## 4. Enrolar y evaluar

```bash
.venv/bin/python scripts/enroll.py   --model all   # ~2 min → artifacts/voices/
.venv/bin/python scripts/evaluate.py --model all   # ~3 min → artifacts/reports/
```

Al terminar tendrás, por cada modelo:

- `artifacts/voices/{xvector,ecapa}/` — 17 huellas `.npz` y `threshold.json`
- `artifacts/reports/{xvector,ecapa}.json` — EER, AUC, FAR/FRR, matriz 17×17

---

## 5. Abrir la web

```bash
.venv/bin/python scripts/serve.py --host 0.0.0.0 --port 8000
```

Abre el puerto en GCP: **VPC network → Firewall → Crear regla**

| Campo | Valor |
|---|---|
| Nombre | `allow-voiceid` |
| Dirección | Entrada |
| Rangos IPv4 de origen | `0.0.0.0/0` |
| Protocolos y puertos | `tcp:8000` |
| Destinos | Todas las instancias |

Luego entra a `http://IP-EXTERNA:8000`.

> **Aviso importante sobre el micrófono.** Los navegadores solo permiten grabar en
> `localhost` o en `https://`. En `http://IP-pública:8000` el botón de grabar **no
> funcionará**; sí funciona subir un archivo WAV.
>
> Para que el micrófono funcione desde fuera, usa un túnel HTTPS temporal:
>
> ```bash
> # instalar una vez
> curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o cloudflared
> chmod +x cloudflared && sudo mv cloudflared /usr/local/bin/
>
> # mientras el servidor corre en otra terminal
> cloudflared tunnel --url http://localhost:8000
> ```
>
> Te dará una URL `https://algo.trycloudflare.com` que puedes compartir. Los
> archivos no se quedan en GCP más que el tiempo del proceso.

---

## 6. Apagar

```bash
sudo shutdown -h now
```

O desde la consola: instancia → **Detener**. Detenida no cobra cómputo; el disco de 30 GB
sí cuesta unos **$1.20 al mes**. Si planeas hacer otra sesión pronto, déjala detenida.
Si ya terminaste del todo, **elimina la instancia** para no pagar el disco.

---

## Costes estimados

| Concepto | Precio |
|---|---|
| `n2-standard-4` on-demand | $0.194 / hora |
| Disco 30 GB SSD | ~$1.20 / mes |
| T4 (opcional) | +$0.35 / hora |
| L4 (opcional) | +$0.56 / hora |

**Sesión completa de 3 horas sin GPU: ~$0.60.** Una demo de 1 hora con T4: ~$0.55.

Fuentes: [precios de VM](https://cloud.google.com/products/compute/pricing/general-purpose),
[precios de GPU](https://cloud.google.com/products/compute/gpus-pricing).

---

## Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `No module named 'torch'` | Falta correr `uv pip install --python .venv -e ".[models]"` |
| `OSError: libsndfile` | `sudo apt-get install -y libsndfile1` |
| Descarga de pesos falla | Sin salida a `huggingface.co`. Verifica el firewall de salida |
| `Killed` al evaluar | RAM insuficiente. Usa `--limit 3` o sube a 4 vCPU |
| El botón de grabar no responde | Estás en `http://`. Usa el túnel de `cloudflared` |
| `Permission denied` en `:8000` | Falta la regla de firewall de la sección 5 |
