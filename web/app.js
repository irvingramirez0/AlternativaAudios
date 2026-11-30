const estado = {
  blob: null,
  ctx: null,
  fuente: null,
  procesador: null,
  muestras: null,
  stream: null,
};

document.querySelectorAll('.tabs button').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach(x => x.setAttribute('aria-selected', 'false'));
    b.setAttribute('aria-selected', 'true');
    ['probar', 'capas', 'eval'].forEach(t =>
      document.getElementById('tab-' + t).classList.toggle('hidden', t !== b.dataset.tab));
    if (b.dataset.tab === 'capas') cargarCapas();
  });
});

async function cargarHablantes() {
  try {
    const r = await fetch('/api/speakers?model=xvector');
    if (!r.ok) return;
    const lista = await r.json();
    const dl = document.getElementById('lista-nombres');
    dl.innerHTML = '';
    lista.forEach(p => {
      const o = document.createElement('option');
      o.value = p.name;
      dl.appendChild(o);
    });
  } catch (_) {}
}

const MODELO = 'xvector';
let guion = null;          // { minima, larga, recomendada, duracion_minima_recomendada_s }
let variante = 'larga';    // 'larga' | 'minima'

async function cargarGuion() {
  const nombre = document.getElementById('nombre').value.trim();
  const caja = document.getElementById('guion');
  if (!nombre) { caja.classList.add('hidden'); guion = null; return; }

  try {
    const r = await fetch('/api/prompt?declared_name=' + encodeURIComponent(nombre));
    if (!r.ok) { caja.classList.add('hidden'); guion = null; return; }
    guion = await r.json();
    await cargarFrases();
    caja.classList.remove('hidden');
    pintarGuion();
  } catch (_) {
    caja.classList.add('hidden');
  }
}

function pintarGuion() {
  const el = document.getElementById('frase-a-decir');
  const aviso = document.getElementById('aviso-guion');
  const avisoDs = document.getElementById('aviso-dataset');
  if (!guion) return;

  const pid = document.getElementById('selector-dataset').value;
  if (pid) {
    // Frase del dataset elegida explícitamente.
    const p = guion.dataset.find(x => String(x.id) === pid);
    el.textContent = '«' + p.template + '»';
    el.classList.remove('corta');
    aviso.textContent = '';
    avisoDs.textContent = 'Frase ' + p.id + ' del dataset: ' + p.instruccion
      + '. No lleva tu nombre, así que la rama de contenido solo comprueba la similitud.';
  } else if (variante === 'minima') {
    el.textContent = '«' + guion.minima + '»';
    el.classList.add('corta');
    avisoDs.textContent = '';
    aviso.textContent = 'La frase corta identifica con menos confianza. Medido: la '
      + 'similitud baja de 0.971 a 0.933, la tasa de error sube de 3.9% a 16.7%, y '
      + 'Whisper confunde nombres parecidos ("André", "Carl"). Funciona, pero la larga es más segura.';
  } else {
    el.textContent = '«' + guion.larga + '»';
    el.classList.remove('corta');
    avisoDs.textContent = '';
    aviso.textContent = 'Recomendada. Necesita unos '
      + guion.duracion_minima_recomendada_s.toFixed(1) + ' s de habla para '
      + 'identificar con confianza.';
  }
  document.getElementById('referencia').classList.add('hidden');
}

document.getElementById('nombre').addEventListener('input', cargarGuion);
document.getElementById('nombre').addEventListener('change', cargarGuion);

document.getElementById('selector-frase').addEventListener('change', e => {
  variante = e.target.value;
  document.getElementById('selector-dataset').value = '';
  pintarGuion();
});

document.getElementById('selector-dataset').addEventListener('change', pintarGuion);

async function cargarFrases() {
  try {
    const r = await fetch('/api/phrases');
    if (!r.ok) return;
    const d = await r.json();
    const sel = document.getElementById('selector-dataset');
    sel.innerHTML = '<option value="">— ninguna —</option>';
    d.dataset.forEach(p => {
      const o = document.createElement('option');
      o.value = p.id;
      o.textContent = p.id + '. ' + p.template.slice(0, 58) + '…';
      sel.appendChild(o);
    });
    if (guion) guion.dataset = d.dataset;
  } catch (_) {}
}

document.getElementById('btn-escuchar').addEventListener('click', () => {
  const nombre = document.getElementById('nombre').value.trim();
  if (!nombre) return;
  const pid = document.getElementById('selector-dataset').value;
  const frase = pid || (variante === 'minima' ? 'minima' : '1');
  const audio = document.getElementById('referencia');
  audio.src = '/api/prompt-audio?declared_name=' + encodeURIComponent(nombre)
    + '&frase=' + frase;
  audio.classList.remove('hidden');
  audio.play().catch(() => {
    document.getElementById('aviso-guion').textContent =
      'No hay audio de referencia para esta frase, o el navegador lo bloqueó.';
  });
});

async function cargarCapas() {
  const ol = document.getElementById('lista-capas');
  ol.innerHTML = '<li>Cargando…</li>';
  try {
    const r = await fetch('/api/layers?model=' + MODELO);
    const d = await r.json();
    ol.innerHTML = '';
    d.layers.forEach(c => {
      const li = document.createElement('li');
      li.innerHTML = `<strong>${c.nombre}</strong>
        <span style="color:var(--muted)"> → ${c.salida}</span><br>
        <span style="font-family:system-ui; font-size:var(--fs-small)">${c.descripcion}</span>`;
      ol.appendChild(li);
    });
  } catch (e) {
    ol.innerHTML = '<li>Error al cargar las capas.</li>';
  }
}

document.getElementById('archivo').addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  estado.blob = f;
  const p = document.getElementById('reproductor');
  p.src = URL.createObjectURL(f);
  p.classList.remove('hidden');
  document.getElementById('btn-verificar').disabled = false;
});

document.getElementById('btn-grabar').addEventListener('click', async () => {
  const err = document.getElementById('error');
  err.textContent = '';
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    err.textContent = 'Este navegador no permite grabar aquí. Se necesita https:// o localhost. Sube un archivo WAV.';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    // Guardamos las muestras crudas en vez de dejar que MediaRecorder elija
    // formato: así el resultado es WAV PCM 16 bits, que es lo que lee el backend.
    estado.ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    estado.fuente = estado.ctx.createMediaStreamSource(stream);
    estado.procesador = estado.ctx.createScriptProcessor(4096, 1, 1);
    estado.muestras = [];

    estado.procesador.onaudioprocess = e => {
      estado.muestras.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    estado.fuente.connect(estado.procesador);
    estado.procesador.connect(estado.ctx.destination);

    estado.stream = stream;
    document.getElementById('btn-grabar').disabled = true;
    document.getElementById('btn-detener').disabled = false;
    err.textContent = '';
  } catch (e) {
    err.textContent = 'No se pudo acceder al micrófono: ' + e.message;
  }
});

// Une los trozos en un solo Float32Array.
function unirMuestras(trozos) {
  let total = 0;
  trozos.forEach(t => { total += t.length; });
  const salida = new Float32Array(total);
  let pos = 0;
  trozos.forEach(t => { salida.set(t, pos); pos += t.length; });
  return salida;
}

document.getElementById('btn-detener').addEventListener('click', () => {
  const err = document.getElementById('error');
  document.getElementById('btn-grabar').disabled = false;
  document.getElementById('btn-detener').disabled = true;

  if (!estado.procesador || !estado.muestras) return;
  try {
    estado.procesador.disconnect();
    estado.fuente.disconnect();
    const sr = estado.ctx.sampleRate;
    estado.ctx.close();
    estado.stream.getTracks().forEach(t => t.stop());

    const muestras = unirMuestras(estado.muestras);
    if (muestras.length === 0) {
      err.textContent = 'La grabación quedó vacía. Inténtalo otra vez.';
      return;
    }
    const buffer = encodeWav16k(muestras, sr);
    estado.blob = new Blob([buffer], { type: 'audio/wav' });

    const p = document.getElementById('reproductor');
    p.src = URL.createObjectURL(estado.blob);
    p.classList.remove('hidden');
    document.getElementById('btn-verificar').disabled = false;
    document.getElementById('aviso-grabacion').textContent =
      `Grabado: ${(muestras.length / sr).toFixed(1)} s en WAV a ${sr} Hz.`;
  } catch (e) {
    err.textContent = 'Error al procesar la grabación: ' + e.message;
  } finally {
    estado.procesador = null;
    estado.fuente = null;
    estado.ctx = null;
    estado.muestras = null;
  }
});

document.getElementById('btn-verificar').addEventListener('click', async () => {
  const err = document.getElementById('error');
  err.textContent = '';
  const nombre = document.getElementById('nombre').value.trim();
  if (!nombre) { err.textContent = 'Escribe el nombre de la persona declarada.'; return; }
  if (!estado.blob) { err.textContent = 'Graba o sube un audio primero.'; return; }

  const fd = new FormData();
  fd.append('audio', estado.blob, 'audio.wav');
  fd.append('declared_name', nombre);
  fd.append('model', MODELO);
  // Si se eligió una frase concreta del dataset, se exige esa; si no, se acepta
  // cualquiera de las 15 más la mínima.
  const pid = document.getElementById('selector-dataset').value;
  if (pid) fd.append('phrase_id', pid);
  // Sin 'escala': el servidor procesa el audio una vez y devuelve las dos.

  const btn = document.getElementById('btn-verificar');
  btn.disabled = true;
  btn.textContent = 'Procesando…';
  try {
    const r = await fetch('/api/verify', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) { err.textContent = d.error?.message || 'Error desconocido'; return; }
    pintarResultado(d);
  } catch (e) {
    err.textContent = 'Error de red: ' + e.message;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Verificar';
  }
});

function pintarResultado(d) {
  document.getElementById('resultado').classList.remove('hidden');

  const f = document.getElementById('v-frase');
  f.className = 'verdict ' + (d.phrase_ok ? 'ok' : 'bad');
  f.textContent = d.phrase_ok ? '✔ Frase correcta' : '✘ Frase incorrecta';
  const cual = d.phrase_id === 'minima' ? '«Yo soy <nombre>»'
    : d.phrase_id ? `frase ${d.phrase_id} del dataset` : '';
  document.getElementById('t-transcript').textContent =
    '«' + (d.transcript || '(sin transcripción)') + '»' + (cual ? ' · reconocida como ' + cual : '');

  const v = document.getElementById('v-voz');
  v.className = 'verdict ' + (d.speaker_ok ? 'ok' : 'bad');
  v.textContent = d.speaker_ok ? '✔ Voz coincide' : '✘ Voz no coincide';

  // Con 'ambas', el servidor manda una lista; se toma la sigmoide para el titular.
  const escalas = d.escalas || [d];
  const principal = escalas.find(e => e.escala === 'sigmoide') || escalas[0];
  document.getElementById('t-voz').textContent =
    `Mejor candidato: ${principal.scores.best_match} · `
    + `z=${principal.z.toFixed(2)} frente al resto de candidatos`;

  const dec = document.getElementById('decision');
  dec.className = 'final ' + d.decision;
  dec.innerHTML = `<div class="verdict ${d.decision === 'accept' ? 'ok' : 'bad'}">
      ${d.decision === 'accept' ? '✔ ACEPTAR' : '✘ RECHAZAR'}</div>
    <p style="margin:6px 0 0">${d.reason}</p>
    <p class="mono" style="color:var(--muted); margin:8px 0 0">
      ${Object.entries(d.timings_ms).map(([k, v]) => `${k} ${v} ms`).join(' · ')}
    </p>`;

  pintarEscalas(escalas);
}

/**
 * Pinta una tabla por escala. El ranking es el mismo en las dos: lo que cambia
 * es el número y dónde cae el umbral.
 */
function pintarEscalas(escalas) {
  escalas.forEach(e => {
    const tabla = document.getElementById('tabla-' + e.escala);
    const umbralEl = document.getElementById('u-' + e.escala);
    if (!tabla) return;
    if (umbralEl) umbralEl.textContent = e.scores.threshold.toFixed(3);

    const tb = tabla.querySelector('tbody');
    tb.innerHTML = '';
    const filas = e.scores.ranking_escala || e.scores.ranking;
    const maxS = Math.max(...filas.map(r => r[1]), 0.0001);

    filas.forEach(([folder, valor]) => {
      const pasa = valor >= e.scores.threshold;
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${folder}</td>
        <td class="mono"${pasa ? ' style="color:var(--ok)"' : ''}>${valor.toFixed(3)}</td>
        <td><div class="bar"><i style="width:${(valor / maxS) * 100}%${
          pasa ? ';background:var(--ok)' : ''}"></i></div></td>`;
      tb.appendChild(tr);
    });
  });

  const aviso = document.getElementById('aviso-escalas');
  if (escalas.length > 1) {
    const sig = escalas.find(e => e.escala === 'sigmoide');
    const cos = escalas.find(e => e.escala === 'coseno');
    if (sig && cos) {
      aviso.textContent = `Misma decisión, dos lecturas. La sigmoide mide cuánto destaca `
        + `el ganador sobre el resto (umbral ${sig.scores.threshold.toFixed(2)}); `
        + `el coseno es el valor crudo (umbral ${cos.scores.threshold.toFixed(2)}). `
        + `Dos personas distintas ya se parecen ~0.92 en coseno, por eso su umbral parece alto.`;
    }
  } else {
    aviso.textContent = '';
  }
}

document.getElementById('btn-eval').addEventListener('click', async () => {
  const out = document.getElementById('eval-salida');
  out.innerHTML = 'Cargando…';
  const r = await fetch('/api/eval?model=' + MODELO);
  if (!r.ok) {
    out.innerHTML = '<p class="err">Aún no hay reporte. Ejecuta scripts/evaluate.py</p>';
    return;
  }
  const d = await r.json();
  const pct = x => (x * 100).toFixed(2) + '%';
  out.innerHTML = `
    <table>
      <tr><th>Umbral calibrado</th><td class="mono">${d.threshold}</td></tr>
      <tr><th>EER</th><td class="mono">${pct(d.eer)}</td></tr>
      <tr><th>AUC</th><td class="mono">${d.auc}</td></tr>
      <tr><th>FAR / FRR</th><td class="mono">${pct(d.far)} / ${pct(d.frr)}</td></tr>
      <tr><th>Accuracy 1:N</th><td class="mono">${pct(d.identity_1n_accuracy)}</td></tr>
      <tr><th>Rechazo de externos</th><td class="mono">${d.external_rejection_rate === null ? 'n/d' : pct(d.external_rejection_rate)}</td></tr>
      <tr><th>Dimensión</th><td class="mono">${d.dim}</td></tr>
    </table>
    <p style="color:var(--muted); font-size:13px; margin-top:12px">${d.note}</p>`;
});

if (location.protocol === 'http:' && !['localhost', '127.0.0.1'].includes(location.hostname)) {
  const a = document.getElementById('aviso-http');
  a.classList.remove('hidden');
  a.textContent = 'Aviso: estás en http:// sobre una IP. Los navegadores bloquean el micrófono '
    + 'fuera de localhost o https://. Usa un túnel https (cloudflared) o sube un archivo WAV.';
}

cargarHablantes();
