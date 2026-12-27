"""Randfälle der Kernroutinen: ohne Abrutschen, ohne Sturzkosten, kleines α, wenige Fahrten, Politik, die nie ankommt."""

import numpy as np
import pytest

import vjs_constants as C
import vjs_evaluation as ev
import vjs_learner as L
import vjs_optimal as O
from vjs_distribution import cvar
from vjs_world import HOCH, RECHTS, RUNTER, Welt


def test_ohne_abrutschen_gehen_beide_den_kurzen_weg():
    """p = 0: keine Zufälle, also ist jede Kennzahl der Weg selbst: hoch, dreimal rechts ... also 6 Schritte über Zeile 1 (Ertrag −6)."""
    w = Welt(p=0.0)
    for alpha in (0.05, 1.0):
        js, ins = O.je_schritt(w, alpha), O.insgesamt(w, alpha)
        assert js.ruhig
        assert ins.wert == pytest.approx(-6.0, abs=1e-9)
        assert O.bewerte(w, js.politik, alpha)[0] == pytest.approx(-6.0, abs=1e-9)


def test_ohne_sturzkosten_ist_die_vorsicht_nie_besser_als_das_optimum():
    w = Welt(sturz=0)
    for alpha in C.ALPHAS:
        js, ins = O.je_schritt(w, alpha), O.insgesamt(w, alpha)
        assert O.bewerte(w, js.politik, alpha)[0] <= ins.wert + 1e-9


def test_sehr_kleines_alpha_ist_definiert(welt):
    ins = O.insgesamt(welt, 0.001)
    assert np.isfinite(ins.wert) and ins.wert <= O.insgesamt(welt, 0.05).wert + 1e-9


def test_ungueltiges_alpha_wird_abgelehnt(welt):
    D = O.startverteilung(welt)[0]
    for alpha in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            cvar(D, alpha)


def test_politik_die_nie_ankommt(welt):
    """„Runter“ am Start: der Roboter bleibt stehen (auch beim Abrutschen). An der Kostengrenze ist nichts zu Ende."""
    pi = np.full(welt.n, RUNTER)
    wert, schnitt, sturz, D = O.bewerte(welt, pi, 0.05)
    assert ev.offen(welt, D) == pytest.approx(1.0) and ev.kommt_nicht_an(ev.offen(welt, D))
    assert sturz == 0.0 and wert == pytest.approx(-welt.K) and schnitt == pytest.approx(-welt.K)
    felder = O.felder(welt, pi)
    assert felder[welt.start].erreicht and sum(f.erreicht for f in felder) == 1 and not felder[welt.start].gedaechtnis


def test_eine_fahrt_reicht_fuer_eine_politik(welt):
    pol = L.lerne(welt, 0.05, 1, (1,))[1]
    assert pol.shape == (welt.n,) and set(pol.tolist()) <= {0, 1, 2, 3}
    wert, *_ = O.bewerte(welt, pol, 0.05)
    assert -welt.K <= wert <= 0


def test_fahrten_ueber_die_blockgrenze_sind_derselbe_lauf(welt):
    """Die Zufallszahlen kommen in Blöcken von 500 Fahrten; die Stände an und hinter der Grenze gehören zu einem Lauf."""
    beide = L.lerne(welt, 0.25, 5, (L.BLOCK, L.BLOCK + 1))
    assert np.array_equal(beide[L.BLOCK], L.lerne(welt, 0.25, 5, (L.BLOCK,))[L.BLOCK])
    assert np.array_equal(beide[L.BLOCK + 1], L.lerne(welt, 0.25, 5, (L.BLOCK + 1,))[L.BLOCK + 1])


def test_verschiebung_um_die_groessten_kosten_landet_unten():
    q = np.zeros(C.KLASSEN)
    q[-1] = 1.0
    assert L.verschiebe(q, 79)[1] == 1.0 and L.verschiebe(q, 80)[0] == 1.0


def test_zwei_aktionen_mit_gleichem_wert_und_schnitt_nimmt_die_kleinste_nummer():
    assert O.beste_aktion(np.zeros((1, 4)), np.zeros((1, 4))).tolist() == [0]
    assert O.beste_aktion(np.array([[1.0, 1.0 + 1e-13, 0.0, 0.0]]), np.zeros((1, 4))).tolist() == [0]


def test_rand_der_raster_bilder(welt):
    liste = O.felder(welt, np.full(welt.n, HOCH))
    assert liste[welt.start].erreicht and liste[welt.start].text() == "↑"
    assert O.felder(welt, np.full(welt.n, RECHTS))[welt.start].text() == "→"
