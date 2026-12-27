"""Die Einheiten des Kerns an von Hand nachrechenbaren Eingaben (DEMO-PLAYBOOK §1b)."""

import numpy as np
import pytest

import vjs_constants as C
import vjs_evaluation as ev
import vjs_learner as L
import vjs_optimal as O
from vjs_distribution import cvar, mittel
from vjs_world import HOCH, LINKS, RECHTS, RUNTER


def test_handbeispiel_des_plans():
    """Start mit 1/2 am Ziel, mit 1/2 Feld X (wagen: 0 oder 10; sicher: 9), α = 1/2: je Schritt −9 < −10, insgesamt −5 > −9."""
    h = ev.handbeispiel()
    assert h["x_wagen"][0] == pytest.approx(-10) and h["x_sicher"][0] == pytest.approx(-9)
    # ganze Fahrt, wagen: Kosten 0 (3/4), 10 (1/4); schlechteste Hälfte = 10 mit 1/4 und 0 mit 1/4 -> -(10 * 0,25) / 0,5 = -5
    assert h["ganz_wagen"][0] == pytest.approx(-(10 * 0.25) / 0.5)
    assert h["ganz_sicher"][0] == pytest.approx(-9)
    assert h["ganz_wagen"][1] == pytest.approx(-10 * 0.25) and h["ganz_sicher"][1] == pytest.approx(-9 * 0.5)
    assert (h["ganz_wagen"][0] > h["ganz_sicher"][0]) and (h["x_sicher"][0] > h["x_wagen"][0])


def test_beste_aktion_nimmt_das_beste_schlechteste_alpha_dann_den_schnitt_dann_die_nummer():
    wert = np.array([[-5.0, -3.0, -3.0, -4.0], [-2.0, -2.0, -2.0, -2.0], [-1.0, -2.0, -3.0, -4.0]])
    schnitt = np.array([[-1.0, -9.0, -4.0, -1.0], [-3.0, -1.0, -1.0, -2.0], [-9.0, 0.0, 0.0, 0.0]])
    # Zeile 0: Gleichstand 1 und 2, besserer Schnitt: 2. Zeile 1: alle gleich, bester Schnitt 1 und 2 -> kleinste Nummer 1. Zeile 2: Wert entscheidet: 0.
    assert O.beste_aktion(wert, schnitt).tolist() == [2, 1, 0]


def test_startverteilung_hat_keine_kosten(welt):
    D = O.startverteilung(welt)
    assert D.shape == (welt.n, welt.K + 1) and np.all(D[:, 0] == 1) and np.all(D[:, 1:] == 0)


def test_feld_text_und_aktion_mit_und_ohne_gedaechtnis():
    ohne = O.Feld(((0, RECHTS),))
    assert ohne.erreicht and not ohne.gedaechtnis and ohne.text() == "→" and ohne.aktion(100) == RECHTS
    mit = O.Feld(((2, HOCH), (3, RECHTS)))
    assert mit.gedaechtnis and mit.text() == "↑ bis 2<br>→ ab 3"
    assert [mit.aktion(k) for k in (0, 2, 3, 50)] == [HOCH, HOCH, RECHTS, RECHTS]
    drei = O.Feld(((1, LINKS), (4, RUNTER), (9, HOCH)))
    assert drei.text() == "← bis 3<br>↓ bis 8<br>↑ ab 9"
    assert not O.Feld(()).erreicht


def test_besuche_zaehlen_die_erwarteten_besuche(welt):
    """Von der Startaktion „rechts“: nur das Abrutschen (0,05) lässt am Start bleiben. Erwartete Besuche = 1 + 0,05 + 0,05² + ... = 1/0,95."""
    pi = np.full(welt.n, RECHTS)
    masse = O.besuche(welt, pi)
    assert masse[:, welt.start].sum() == pytest.approx(1 / 0.95, rel=1e-12)
    assert masse.sum() == pytest.approx(1 / 0.95, rel=1e-12)
    assert [f.erreicht for f in O.felder(welt, pi)] == [True] + [False] * (welt.n - 1)


def test_angezeigte_politik_folgt_den_phasen(welt):
    liste = [O.Feld(()) for _ in range(welt.n)]
    liste[welt.start] = O.Feld(((0, HOCH), (3, RECHTS)))
    pol = O.angezeigte_politik(welt, tuple(liste))
    assert pol[0, welt.start] == HOCH and pol[2, welt.start] == HOCH and pol[3, welt.start] == RECHTS and pol[welt.K, welt.start] == RECHTS
    assert np.all(pol[:, 1:] == HOCH)


def test_verschiebe_sammelt_unten():
    q = np.zeros(5)
    q[[1, 3, 4]] = 0.25, 0.25, 0.5
    # Werte (aufsteigend) -4..0; um 1 schieben: Index 1 -> 0, 3 -> 2, 4 -> 3
    assert np.allclose(L.verschiebe(q, 1), [0.25, 0, 0.25, 0.5, 0])
    assert np.allclose(L.verschiebe(q, 4), [1.0, 0, 0, 0, 0])
    assert L.verschiebe(q, 1).sum() == pytest.approx(1.0)


def test_bewertung_ist_das_schlechteste_alpha():
    z = np.arange(-4.0, 1.0)
    p = np.array([0.1, 0.0, 0.3, 0.0, 0.6])
    # schlechtestes 0,25: 0,1 mal -4 und 0,15 mal -2 -> -0,7 / 0,25 = -2,8; Schnitt -1,0
    assert L.bewertung(p, z, 0.25) == pytest.approx(-2.8 - 1e-6 * 1.0, abs=1e-8)
    assert L.bewertung(p, z, 1.0) == pytest.approx(-1.0 - 1e-6, abs=1e-8)
    assert L.stuetzstellen()[0] == C.V_MIN and L.stuetzstellen()[-1] == 0.0 and len(L.stuetzstellen()) == C.KLASSEN


def test_ein_lauf_haengt_nur_von_seed_und_lauf_ab(welt):
    a = L.lerne(welt, 0.05, 7, (50,))[50]
    b = L.lerne(welt, 0.05, 7, (50,))[50]
    assert np.array_equal(a, b)
    assert not all(np.array_equal(a, L.lerne(welt, 0.05, 7, (50,), lauf=i)[50]) for i in range(1, 6))


def test_staende_sind_zwischenstaende_desselben_laufs(welt):
    lang = L.lerne(welt, 0.25, 3, (100, 600))
    assert np.array_equal(lang[100], L.lerne(welt, 0.25, 3, (100,))[100])
    assert set(lang) == {100, 600}


def test_springt_und_kommt_nicht_an():
    assert ev.springt([RECHTS, 0, 0]) and not ev.springt([HOCH, 3, 3])
    assert ev.kommt_nicht_an(0.5) and not ev.kommt_nicht_an(C.NIE_AN_SCHWELLE) and ev.kommt_nicht_an(C.NIE_AN_SCHWELLE + 1e-6)


def test_bewerte_stimmt_mit_den_kennzahlen_der_verteilung(welt):
    pi = np.full(welt.n, RECHTS)
    wert, schnitt, sturz, D = O.bewerte(welt, pi, 0.05)
    assert wert == pytest.approx(float(cvar(D, 0.05))) and schnitt == pytest.approx(float(mittel(D)))
    assert sturz == pytest.approx(1.0) and D.sum() == pytest.approx(1.0)
