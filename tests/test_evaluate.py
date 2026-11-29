from voiceid.evaluate import eer_threshold, auc, far_frr


def test_eer_perfecto_separado():
    genuino = [0.9, 0.85, 0.88]
    impostor = [0.2, 0.15, 0.25]
    thr, eer = eer_threshold(genuino, impostor)
    assert 0.25 < thr < 0.85
    assert eer == 0.0


def test_eer_solapado_es_positivo():
    genuino = [0.7, 0.5, 0.6]
    impostor = [0.55, 0.65, 0.4]
    thr, eer = eer_threshold(genuino, impostor)
    assert 0.0 < eer <= 0.5


def test_auc_perfecto_es_uno():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0


def test_auc_invertido_es_cero():
    assert auc([0.1, 0.2], [0.9, 0.8]) == 0.0


def test_auc_solapado_entre_cero_y_uno():
    a = auc([0.5, 0.6], [0.55, 0.45])
    assert 0.0 < a < 1.0


def test_far_frr():
    far, frr = far_frr([0.9, 0.9], [0.1, 0.1], 0.5)
    assert far == 0.0 and frr == 0.0
    far, frr = far_frr([0.9, 0.9], [0.1, 0.1], 0.95)
    assert far == 0.0 and frr == 1.0


def test_eer_con_lista_vacia_no_revienta():
    thr, eer = eer_threshold([], [])
    assert thr == 0.0
