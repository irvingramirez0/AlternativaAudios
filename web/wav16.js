/* Codificador WAV 16-bit PCM mono en JavaScript puro.
 *
 * El navegador graba con MediaRecorder en WebM/Opus, que el backend no sabe leer.
 * Aquí decodificamos ese audio con la Web Audio API y lo reescribimos como WAV
 * PCM de 16 bits, que es lo que espera el servidor. Sin dependencias externas.
 *
 * Se expone como `window.encodeWav16k` y como global para poder probarlo en node.
 */
(function (raiz) {
  'use strict';

  var BITS = 16;
  var BYTES_POR_MUESTRA = BITS / 8;

  function escribirCadena(vista, desplazamiento, texto) {
    for (var i = 0; i < texto.length; i++) {
      vista.setUint8(desplazamiento + i, texto.charCodeAt(i));
    }
  }

  /**
   * Convierte un buffer de muestras float32 (mono, en [-1, 1]) a un ArrayBuffer
   * WAV PCM de 16 bits.
   */
  function encodeWav16k(muestras, frecuencia) {
    var n = muestras.length;
    var bytesDatos = n * BYTES_POR_MUESTRA;
    var buffer = new ArrayBuffer(44 + bytesDatos);
    var vista = new DataView(buffer);

    escribirCadena(vista, 0, 'RIFF');
    vista.setUint32(4, 36 + bytesDatos, true);
    escribirCadena(vista, 8, 'WAVE');
    escribirCadena(vista, 12, 'fmt ');
    vista.setUint32(16, 16, true);       // tamaño del bloque fmt
    vista.setUint16(20, 1, true);        // PCM
    vista.setUint16(22, 1, true);        // mono
    vista.setUint32(24, frecuencia, true);
    vista.setUint32(28, frecuencia * BYTES_POR_MUESTRA, true); // bytes por segundo
    vista.setUint16(32, BYTES_POR_MUESTRA, true);             // alineación de bloque
    vista.setUint16(34, BITS, true);
    escribirCadena(vista, 36, 'data');
    vista.setUint32(40, bytesDatos, true);

    for (var i = 0; i < n; i++) {
      // Recorta a [-1, 1] antes de escalar; sin esto, un pico >1 desborda int16.
      var s = muestras[i];
      if (s > 1) s = 1;
      else if (s < -1) s = -1;
      // Escala a int16 con redondeo simétrico.
      vista.setInt16(44 + i * BYTES_POR_MUESTRA, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return buffer;
  }

  raiz.encodeWav16k = encodeWav16k;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { encodeWav16k: encodeWav16k };
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
