"""Der lernende Fahrer: je Schritt vorsichtig, aus Fahrten (schlanker Ein-Lauf-Lerner).

Regel: Je (Feld, Aktion) eine Verteilung über `C.KLASSEN` Werte auf [V_MIN, 0] (Abstand 1, Start: alles auf Ertrag 0). Nach jedem Schritt wird die Verteilung
des gewählten Paars mit Schrittweite SCHRITT zur um die Kosten verschobenen Verteilung der besten Aktion im nächsten Feld gemischt (was unter V_MIN fällt,
landet auf V_MIN; endet die Fahrt, liegt alles auf −Kosten). „Beste Aktion“: größtes schlechtestes α, Gleichstand über 10^-6 mal Schnitt; Werte auf
8 Stellen gerundet, dann gewinnt die kleinste Nummer. Mit Wahrscheinlichkeit EPS wird statt dessen eine Zufallsaktion gefahren.
Weil Kosten ganze Zahlen sind und die Werte Abstand 1 haben, ist das Verschieben exakt. Zufall: SplitMix64 je (Zufalls-Seed, Strom, Lauf, Fahrt, Schritt)."""

import numpy as np

import vjs_constants as C
from vjs_rng import STROM_ERKUNDEN, STROM_RUTSCHEN, STROM_ZUFALLSAKTION, ganzzahl, uniform
from vjs_world import Welt

BLOCK = 500          # so viele Fahrten bekommen ihre Zufallszahlen auf einmal


def stuetzstellen() -> np.ndarray:
    return np.arange(C.V_MIN, C.V_MIN + C.KLASSEN, dtype=np.float64)


def verschiebe(q: np.ndarray, kosten: int) -> np.ndarray:
    """Verteilung um `kosten` nach unten (schlechter) schieben; was unter den kleinsten Wert fällt, sammelt sich dort."""
    ziel = np.zeros_like(q)
    ziel[1:len(q) - kosten] = q[kosten + 1:]
    ziel[0] = q[:kosten + 1].sum()
    return ziel


def bewertung(p: np.ndarray, z: np.ndarray, alpha: float) -> float:
    """Schlechtestes α der Verteilung p auf den Werten z (aufsteigend) plus 10^-6 mal Schnitt, auf 8 Stellen gerundet."""
    kum = np.add.accumulate(p)
    i = int(kum.searchsorted(alpha))
    if i >= len(z):
        i = len(z) - 1
    davor = kum[i - 1] if i else 0.0
    wert = (p[:i].dot(z[:i]) + (alpha - davor) * z[i]) / alpha + 1e-6 * p.dot(z)
    return round(float(wert) * 1e8) / 1e8


def lerne(w: Welt, alpha: float, seed: int, staende=C.FAHRTEN, lauf: int = 0, schritt: float = C.SCHRITT, eps: float = C.EPS) -> dict:
    """Lernt aus max(staende) Fahrten. Rückgabe {Zahl der Fahrten: gierige Politik (Aktion je Feld)}."""
    z = stuetzstellen()
    start = np.zeros(C.KLASSEN)
    start[-1] = 1.0
    n = w.n
    P = [[start.copy() for _ in range(4)] for _ in range(n)]
    werte = [[0.0] * 4 for _ in range(n)]
    ende = {}
    for c in np.unique(w.kosten):
        e = np.zeros(C.KLASSEN)
        e[max(C.KLASSEN - 1 - int(c), 0)] = 1.0
        ende[int(c)] = e
    pwahl = w.prob[:, :, 0].tolist()
    folge = w.folge.tolist()
    kosten = w.kosten.tolist()
    T = C.T_MAX
    staende = sorted(set(staende))
    aus = {}
    fahrt = 1
    while fahrt <= staende[-1]:
        bis = min(fahrt + BLOCK, staende[-1] + 1)
        idx = (np.arange(fahrt, bis)[:, None] * T + np.arange(T)).ravel()
        u_eps = uniform(seed, STROM_ERKUNDEN, lauf, idx).tolist()
        zufall = ganzzahl(seed, STROM_ZUFALLSAKTION, lauf, idx, 4).tolist()
        u_rutsch = uniform(seed, STROM_RUTSCHEN, lauf, idx).tolist()
        for nr in range(fahrt, bis):
            s = w.start
            j = (nr - fahrt) * T
            for t in range(j, j + T):
                zeile = werte[s]
                a = zufall[t] if u_eps[t] < eps else zeile.index(max(zeile))
                o = 1 if u_rutsch[t] >= pwahl[s][a] else 0
                c, f = kosten[s][a][o], folge[s][a][o]
                if f >= 0:
                    nach = werte[f]
                    ziel = verschiebe(P[f][nach.index(max(nach))], c)
                else:
                    ziel = ende[c]
                p = P[s][a]
                neu = p + schritt * (ziel - p)
                P[s][a] = neu
                zeile[a] = bewertung(neu, z, alpha)
                if f < 0:
                    break
                s = f
            if nr in staende:
                aus[nr] = np.array([zeile_.index(max(zeile_)) for zeile_ in werte], dtype=np.int64)
        fahrt = bis
    return aus
