"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text."""

import vjs_constants as C
import vjs_evaluation as ev


def test_kern_abstand_unter_der_schwelle_ist_praktisch_gleich():
    art, text = ev.verdict_kern(0.5, -9.10, -9.06, False)
    assert art == "info" and text.startswith("**Praktisch gleich** bei α = 0,5")
    assert "je Schritt −9,10, insgesamt −9,06, Abstand 0,040" in text and "unter 0,05" in text
    assert "jede Fahrt" not in text


def test_kern_bei_alpha_eins_nennt_den_schnitt():
    art, text = ev.verdict_kern(1.0, -8.53, -8.53, False)
    assert art == "info" and "Abstand 0,000" in text and "Das ist der Schnitt." in text


def test_kern_knapp_unter_der_schwelle_zeigt_drei_stellen():
    assert "Abstand 0,045" in ev.verdict_kern(0.5, -9.1017, -9.0564, False)[1]


def test_kern_schwelle_ist_nicht_inklusive():
    gleich = ev.verdict_kern(0.25, -10.0 - C.GLEICH_SCHWELLE + 1e-6, -10.0, False)[1]
    ungleich = ev.verdict_kern(0.25, -10.0 - C.GLEICH_SCHWELLE - 1e-6, -10.0, False)[1]
    assert gleich.startswith("**Praktisch gleich**") and ungleich.startswith("**Nicht ganz.**")


def test_kern_kleiner_abstand_ohne_sprung():
    art, text = ev.verdict_kern(0.25, -10.44, -10.11, False)
    assert art == "info" and text.startswith("**Nicht ganz.** Bei α = 0,25") and "Abstand 0,33" in text


def test_kern_sprung_ist_eine_warnung():
    art, text = ev.verdict_kern(0.05, -22.05, -11.95, True)
    assert art == "warning" and text.startswith("**Nicht unbedingt.**") and "Abgrund" in text and "Abstand 10,10" in text


def test_kern_ohne_ruhe_gibt_es_keine_zahl():
    art, text = ev.verdict_kern(0.05, -22.05, -11.95, True, ruhig=False)
    assert art == "error" and "−22" not in text


def test_lerner_sprung():
    art, text = ev.verdict_lerner(10000, True, 0.0, -22.05, -22.05)
    assert art == "warning" and "Nach 10 000 Fahrten **springt auch der lernende Roboter**" in text and "−22,05; gerechnet „je Schritt“: −22,05" in text


def test_lerner_ohne_sprung():
    art, text = ev.verdict_lerner(1000, False, 0.0, -26.5, -22.05)
    assert art == "info" and "Nach 1 000 Fahrten springt der lernende Roboter **nicht**" in text and "−26,50" in text


def test_lerner_der_nicht_ankommt_nennt_keine_zahl():
    art, text = ev.verdict_lerner(3000, False, 0.5, -250.0, -22.05)
    assert art == "warning" and "kommt die gelernte Politik nicht an" in text and "50 %" in text and "−250" not in text and "−22" not in text


def test_lerner_die_schwelle_des_ankommens():
    assert ev.verdict_lerner(1000, False, C.NIE_AN_SCHWELLE, -10.0, -10.0)[0] == "info"
    assert ev.verdict_lerner(1000, False, C.NIE_AN_SCHWELLE + 1e-4, -10.0, -10.0)[0] == "warning"


def test_zahlenformat():
    assert ev.komma(-22.0526) == "−22,05" and ev.komma(-0.001) == "0,00" and ev.komma(0.5, 0) == "0"
    assert ev.alpha_text(0.05) == "0,05" and ev.alpha_text(0.5) == "0,5" and ev.alpha_text(1.0) == "1"
    assert ev.prozent(0.97) == "97 %" and ev.ganz(10000) == "10 000"
