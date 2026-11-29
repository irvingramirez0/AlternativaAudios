from voiceid.textnorm import normalize_text, digits_to_words


def test_normaliza_acentos_y_puntuacion():
    assert normalize_text("¿Qué hiciste, José?") == "que hiciste jose"


def test_colapsa_espacios():
    assert normalize_text("  yo   soy \n ana  ") == "yo soy ana"


def test_vacio():
    assert normalize_text("") == ""


def test_digitos_a_palabras():
    assert digits_to_words("conte del 1 al 10") == "conte del uno al diez"


def test_numeros_fuera_de_rango_intactos():
    assert digits_to_words("el 42 de la calle") == "el 42 de la calle"
