"""Orakel: jede Kernroutine auf einem zweiten Rechenweg, der den Code der Demo (Verschiebe-Schleifen, Rückwärtsrechnung) nicht benutzt.

* Verteilungen: reines Python (Wörterbücher), Schritt für Schritt vorwärts.
* „Insgesamt“: dieselbe Größe als Rekursion mit Zwischenspeicher je Schwelle m; α = 1 als Wertiteration; Vollsuche über alle Politiken ohne Gedächtnis auf 3 x 2.
* „Je Schritt“: gierig bezüglich der eigenen Politik, gerechnet ohne die Bellman-Funktion der Demo; Unabhängigkeit vom Startwert.
* Lerner: gegen eine geradlinige Fassung mit Projektionsmatrix (lineare Aufteilung auf die Nachbarwerte)."""

import itertools
from functools import lru_cache

import numpy as np
import pytest

import vjs_constants as C
import vjs_learner as L
import vjs_optimal as O
from vjs_distribution import verteilung_bellman
from vjs_rng import STROM_ERKUNDEN, STROM_RUTSCHEN, STROM_ZUFALLSAKTION, ganzzahl, uniform
from vjs_world import Welt, pfad_politik


def schlecht_alpha(vert: dict, alpha: float) -> float:
    """Mittlerer Ertrag der schlechtesten alpha-Masse (vert: Kosten -> Wahrscheinlichkeit)."""
    rest, summe = alpha, 0.0
    for kosten in sorted(vert, reverse=True):
        nimm = min(rest, vert[kosten])
        summe += nimm * -kosten
        rest -= nimm
        if rest <= 1e-15:
            break
    return summe / alpha


def vorwaerts_python(w, pol, start, erste_aktion=None):
    """Verteilung der Kosten ab Feld `start` unter Politik (n,) oder (K+1, n), optional mit erzwungener erster Aktion."""
    masse = {(start, 0): 1.0}
    fertig = {}
    erster = True
    while masse:
        neu = {}
        for (s, k), p in masse.items():
            if p < 1e-16 or k >= w.K:
                fertig[min(k, w.K)] = fertig.get(min(k, w.K), 0.0) + p
                continue
            a = erste_aktion if (erster and erste_aktion is not None) else int(pol[s] if np.ndim(pol) == 1 else pol[k][s])
            for o in range(2):
                q = p * w.prob[s, a, o]
                if q == 0:
                    continue
                kn = min(k + int(w.kosten[s, a, o]), w.K)
                f = int(w.folge[s, a, o])
                if f < 0:
                    fertig[kn] = fertig.get(kn, 0.0) + q
                else:
                    neu[(f, kn)] = neu.get((f, kn), 0.0) + q
        masse, erster = neu, False
    return fertig


def wertiteration(w):
    """Bester Schnitt je Feld (Ertrag), eigene Wertiteration."""
    V = [0.0] * w.n
    for _ in range(3000):
        neu = []
        for s in range(w.n):
            neu.append(max(sum(w.prob[s, a, o] * (-int(w.kosten[s, a, o]) + (0.0 if w.folge[s, a, o] < 0 else V[w.folge[s, a, o]])) for o in range(2))
                           for a in range(4)))
        if max(abs(x - y) for x, y in zip(neu, V)) < 1e-13:
            return neu
        V = neu
    raise RuntimeError("nicht konvergiert")


def optimum_rekursiv(w, alpha):
    """Bestes schlechtestes α über alle Politiken: je Schwelle m eine Rekursion über (Feld, Kosten) mit Zwischenspeicher (reines Python)."""
    best = None
    for m in range(w.K + 1):
        @lru_cache(maxsize=None)
        def W(s, k, m=m):
            if k >= w.K:
                return -max(0, w.K - m)
            werte = []
            for a in range(4):
                summe = 0.0
                for o in range(2):
                    kn = min(k + int(w.kosten[s, a, o]), w.K)
                    f = int(w.folge[s, a, o])
                    summe += w.prob[s, a, o] * (-max(0, kn - m) if f < 0 else W(f, kn))
                werte.append(summe)
            return max(werte)

        wert = -m + W(w.start, 0) / alpha
        best = wert if best is None else max(best, wert)
    return best


KLEINE_WELTEN = [Welt(p=0.05, sturz=20, breite=3, hoehe=2, K=60), Welt(p=0.2, sturz=5, breite=3, hoehe=3, K=40), Welt(p=0.0, sturz=8, breite=4, hoehe=2, K=30),
                 Welt(p=0.1, sturz=0, breite=4, hoehe=3, K=40)]


@pytest.mark.parametrize("w", KLEINE_WELTEN, ids=["3x2", "3x3", "4x2", "4x3"])
@pytest.mark.parametrize("alpha", [0.05, 0.3, 1.0])
def test_insgesamt_ist_das_optimum_der_rekursion_und_der_wert_seiner_politik(w, alpha):
    ins = O.insgesamt(w, alpha)
    assert ins.wert == pytest.approx(optimum_rekursiv(w, alpha), abs=1e-9)
    assert ins.wert == pytest.approx(schlecht_alpha(vorwaerts_python(w, ins.politik, w.start), alpha), abs=1e-9)


@pytest.mark.parametrize("alpha", C.ALPHAS)
def test_insgesamt_in_der_demowelt_ist_der_wert_seiner_politik(welt, alpha):
    ins = O.insgesamt(welt, alpha)
    assert ins.wert == pytest.approx(schlecht_alpha(vorwaerts_python(welt, ins.politik, welt.start), alpha), abs=1e-6)


def test_alpha_eins_ist_wertiteration(welt):
    V = wertiteration(welt)
    assert O.insgesamt(welt, 1.0).wert == pytest.approx(V[welt.start], abs=1e-9)
    assert O.bewerte(welt, O.je_schritt(welt, 1.0).politik, 1.0)[1] == pytest.approx(V[welt.start], abs=1e-9)


@pytest.mark.parametrize("alpha", [0.05, 0.25, 0.5, 1.0])
def test_auf_3x2_nie_schlechter_als_die_vollsuche_ohne_gedaechtnis(alpha):
    """Alle 4^4 = 256 Politiken ohne Gedächtnis; „insgesamt“ (mit Gedächtnis) darf nicht schlechter sein."""
    w = Welt(p=0.05, sturz=20, breite=3, hoehe=2, K=120)
    bester = max(schlecht_alpha(vorwaerts_python(w, np.array(pi), w.start), alpha) for pi in itertools.product(range(4), repeat=w.n))
    assert O.insgesamt(w, alpha).wert >= bester - 1e-9


@pytest.mark.parametrize("alpha", C.ALPHAS)
def test_je_schritt_ist_gierig_bezueglich_der_eigenen_politik(welt, alpha):
    """Für jedes Feld und jede Aktion: erst diese Aktion, dann die Politik selbst (vorwärts in reinem Python). Keine Aktion darf besser sein."""
    js = O.je_schritt(welt, alpha)
    assert js.ruhig
    for s in range(welt.n):
        werte = [vorwaerts_python(welt, js.politik, s, erste_aktion=a) for a in range(4)]
        alpha_werte = [schlecht_alpha(v, alpha) for v in werte]
        gewaehlt = int(js.politik[s])
        assert alpha_werte[gewaehlt] >= max(alpha_werte) - 1e-6, (s, alpha_werte)
        schnitte = [-sum(k * p for k, p in v.items()) for v in werte]
        gleiche = [a for a in range(4) if alpha_werte[a] >= max(alpha_werte) - 1e-6]
        assert schnitte[gewaehlt] >= max(schnitte[a] for a in gleiche) - 1e-6, (s, schnitte)


@pytest.mark.parametrize("alpha", C.ALPHAS)
def test_je_schritt_haengt_nicht_am_startwert(welt, alpha):
    basis = O.je_schritt(welt, alpha)
    ziel = O.bewerte(welt, basis.politik, alpha)[0]
    mittel_optimal = O.je_schritt(welt, 1.0).politik
    for pi in (pfad_politik(welt, 1), pfad_politik(welt, 2), pfad_politik(welt, 3), mittel_optimal):
        r = O.je_schritt(welt, alpha, start=verteilung_bellman(welt, pi)[0])
        assert r.ruhig and np.array_equal(r.politik, basis.politik)
        assert O.bewerte(welt, r.politik, alpha)[0] == pytest.approx(ziel, abs=1e-9)


def test_angezeigte_bilder_treffen_den_fahrer(welt):
    """Die Politik, die das Raster zeigt (Gedächtnis nur, wo ein Paar mindestens 10^-6 Besuche hat), hat denselben Wert wie die exakte."""
    for alpha in C.ALPHAS:
        ins = O.insgesamt(welt, alpha)
        bild = O.angezeigte_politik(welt, O.felder(welt, ins.politik))
        assert schlecht_alpha(vorwaerts_python(welt, bild, welt.start), alpha) == pytest.approx(ins.wert, abs=1e-6), alpha


# --- Lerner ---------------------------------------------------------------------------------------------------------------------------------

def projektion_matrix(z, verschiebung):
    """M[i, j]: Anteil der Masse auf z[i] - verschiebung, der auf z[j] fällt (lineare Aufteilung, außerhalb auf den Rand)."""
    M = np.zeros((len(z), len(z)))
    for i, x in enumerate(z - verschiebung):
        x = min(max(x, z[0]), z[-1])
        pos = (x - z[0]) / (z[1] - z[0])
        u = min(int(np.floor(pos)), len(z) - 2)
        M[i, u] += 1 - (pos - u)
        M[i, u + 1] += pos - u
    return M


def gerade_bewertung(p, z, alpha):
    ordnung = np.argsort(z, kind="stable")
    davor = np.cumsum(p[ordnung]) - p[ordnung]
    nimm = np.clip(alpha - davor, 0.0, p[ordnung])
    return (nimm * z[ordnung]).sum() / alpha + 1e-6 * (p @ z)


def gerader_lerner(w, alpha, seed, staende, lauf=0, schritt=C.SCHRITT, eps=C.EPS):
    z = np.linspace(C.V_MIN, 0.0, C.KLASSEN)
    matrix = {int(c): projektion_matrix(z, c) for c in np.unique(w.kosten)}
    P = np.zeros((w.n, 4, C.KLASSEN))
    P[..., -1] = 1.0
    wert = np.zeros((w.n, 4))
    aus = {}
    for ep in range(1, max(staende) + 1):
        s = w.start
        for t in range(C.T_MAX):
            zaehler = ep * C.T_MAX + t
            a = int(np.argmax(np.round(wert[s], 8)))
            if uniform(seed, STROM_ERKUNDEN, lauf, zaehler) < eps:
                a = int(ganzzahl(seed, STROM_ZUFALLSAKTION, lauf, zaehler, 4))
            o = int(uniform(seed, STROM_RUTSCHEN, lauf, zaehler) >= w.prob[s, a, 0])
            c, f = int(w.kosten[s, a, o]), int(w.folge[s, a, o])
            if f >= 0:
                b = int(np.argmax(np.round(wert[f], 8)))
                ziel = P[f, b] @ matrix[c]
            else:
                ziel = np.zeros(C.KLASSEN)
                ziel[C.KLASSEN - 1 - c] = 1.0
            P[s, a] = P[s, a] + schritt * (ziel - P[s, a])
            wert[s, a] = gerade_bewertung(P[s, a], z, alpha)
            if f < 0:
                break
            s = f
        if ep in staende:
            aus[ep] = np.argmax(np.round(wert, 8), axis=1)
    return aus


@pytest.mark.parametrize("alpha,seed,schritt", [(0.05, 1, 0.02), (0.25, 2, 0.02), (1.0, 3, 0.02), (0.05, 1, 0.1)])
def test_lerner_gegen_die_gerade_fassung(welt, alpha, seed, schritt):
    ref = gerader_lerner(welt, alpha, seed, (100, 400), schritt=schritt)
    neu = L.lerne(welt, alpha, seed, (100, 400), schritt=schritt)
    for n in (100, 400):
        assert np.array_equal(neu[n], ref[n]), (n, neu[n], ref[n])


def test_projektion_matrix_ist_die_verschiebung():
    z = L.stuetzstellen()
    q = np.zeros(C.KLASSEN)
    q[[0, 3, 40, 80]] = 0.25
    for c in (1, 21):
        assert np.allclose(q @ projektion_matrix(z, c), L.verschiebe(q, c))
