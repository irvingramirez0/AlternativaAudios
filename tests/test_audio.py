import wave

import numpy as np
import pytest

from voiceid.audio import (
    AudioError, NoSpeechError, AudioTooShortError,
    read_wav, to_mono_16k, trim_silence, normalize_peak, preprocess_file,
)

SR = 16000


def escribir_wav(path, data, sr=SR, canales=1, bits=2):
    data = np.asarray(data, dtype=np.float32)
    pcm = np.clip(data, -1, 1)
    if canales == 2:
        pcm = np.stack([pcm, pcm], axis=1).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(canales)
        w.setsampwidth(bits)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def tono(seg, sr=SR, freq=220.0, amp=0.3):
    t = np.arange(int(seg * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_lee_wav_mono(tmp_path):
    p = tmp_path / "a.wav"
    escribir_wav(p, tono(1.0))
    data, sr = read_wav(p)
    assert sr == SR
    assert data.ndim == 1
    assert abs(data.max()) <= 1.0


def test_mezcla_estereo(tmp_path):
    p = tmp_path / "s.wav"
    escribir_wav(p, tono(1.0), canales=2)
    data, _ = read_wav(p)
    assert data.ndim == 1


def test_remuestrea_44k(tmp_path):
    p = tmp_path / "high.wav"
    escribir_wav(p, tono(1.0, sr=44100), sr=44100)
    data, sr = read_wav(p)
    out = to_mono_16k(data, sr)
    assert abs(len(out) - SR) < 1000


def test_recorta_silencios():
    silencio = np.zeros(int(0.5 * SR), dtype=np.float32)
    voz = tono(1.0)
    data = np.concatenate([silencio, voz, silencio])
    out = trim_silence(data)
    assert len(out) < len(data)
    assert len(out) >= int(1.0 * SR)


def test_audio_sin_voz_lanza_error():
    with pytest.raises(NoSpeechError):
        trim_silence(np.zeros(SR, dtype=np.float32))


def test_audio_muy_corto_lanza_error():
    from voiceid.audio import _validate_length
    with pytest.raises(AudioTooShortError):
        _validate_length(np.zeros(100, dtype=np.float32), SR)


def test_normaliza_pico():
    data = tono(1.0, amp=0.05)
    out = normalize_peak(data)
    assert abs(np.abs(out).max() - 10 ** (-1.0 / 20)) < 1e-3


def test_normaliza_silencio_no_divide_entre_cero():
    with pytest.raises(NoSpeechError):
        normalize_peak(np.zeros(1000, dtype=np.float32))


def test_preprocess_file_completo(tmp_path):
    p = tmp_path / "ok.wav"
    silencio = np.zeros(int(0.3 * SR), dtype=np.float32)
    escribir_wav(p, np.concatenate([silencio, tono(2.0), silencio]))
    out = preprocess_file(p)
    assert out.dtype == np.float32
    assert 1.5 < len(out) / SR < 2.6


def test_wav_ajeno_lanza_audio_error(tmp_path):
    p = tmp_path / "basura.wav"
    p.write_bytes(b"no soy un wav")
    with pytest.raises(AudioError):
        read_wav(p)


def test_wav_de_24_bits_lanza_audio_error_explicito(tmp_path):
    """PCM de 24 bits no se puede interpretar como int16: debe fallar claro."""
    p = tmp_path / "24bits.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(b"\x00\x00\x00" * 100)
    with pytest.raises(AudioError) as exc:
        read_wav(p)
    assert "16 bits" in str(exc.value)


def test_wav_8_bits_lanza_audio_error(tmp_path):
    p = tmp_path / "8bits.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(SR)
        w.writeframes(b"\x80" * 100)
    with pytest.raises(AudioError):
        read_wav(p)


def test_webm_se_detecta_y_explica(tmp_path):
    """El navegador graba WebM; el mensaje debe decir qué pasó y cómo arreglarlo."""
    p = tmp_path / "grabacion.wav"
    p.write_bytes(b"\x1aE\xdf\xa3" + b"\x00" * 200)
    with pytest.raises(AudioError) as exc:
        read_wav(p)
    texto = str(exc.value)
    assert "WebM" in texto
    assert "no es WAV" in texto
    assert "RIFF" not in texto  # el mensaje no debe ser el error crudo de wave


def test_mp3_se_detecta(tmp_path):
    p = tmp_path / "audio.wav"
    p.write_bytes(b"ID3\x03\x00\x00\x00" + b"\x00" * 200)
    with pytest.raises(AudioError) as exc:
        read_wav(p)
    assert "MP3" in str(exc.value)


def test_archivo_vacio_da_mensaje_claro(tmp_path):
    p = tmp_path / "vacio.wav"
    p.write_bytes(b"")
    with pytest.raises(AudioError) as exc:
        read_wav(p)
    assert "vac" in str(exc.value).lower()
