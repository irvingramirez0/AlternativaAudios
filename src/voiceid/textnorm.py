"""Normalización de texto para comparación de frases."""

import re
import unicodedata

_DIGITS = {
    "0": "cero", "1": "uno", "2": "dos", "3": "tres", "4": "cuatro",
    "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve", "10": "diez",
}


def normalize_text(s: str) -> str:
    """Minúsculas, sin acentos, sin puntuación, espacios colapsados."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def digits_to_words(s: str) -> str:
    """Convierte dígitos sueltos a palabra ('1 al 10' -> 'uno al diez')."""
    def rep(m):
        return _DIGITS.get(m.group(0), m.group(0))
    return re.sub(r"\b\d+\b", rep, s)
