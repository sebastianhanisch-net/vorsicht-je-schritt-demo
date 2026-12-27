"""Fahrten aus Stichproben (SplitMix64, zählerbasiert): jede Fahrt hängt nur von Zufalls-Seed, Strom und Nummer ab.
Diese Datei ist in den Demos der Linie wortgleich (bis auf den Dateinamen und die Importe)."""

import numpy as np

from vjs_rng import STROM_RUTSCHEN, uniform
from vjs_world import Welt

T_MAX = 200          # längste gerechnete Fahrt


def fahrten(w: Welt, pi: np.ndarray, n: int, seed: int, lauf: int = 0):
    """n Fahrten unter der festen Politik pi. `lauf` trennt die Zufallsströme zweier Wege bei gleichem Zufalls-Seed.
    Rückgabe (Kosten je Fahrt, Sturz je Fahrt)."""
    nr = np.arange(n)
    s = np.full(n, w.start)
    k = np.zeros(n, dtype=np.int64)
    sturz = np.zeros(n, dtype=bool)
    lebt = np.ones(n, dtype=bool)
    for t in range(T_MAX):
        if not lebt.any():
            break
        a = pi[s]
        o = (uniform(seed, STROM_RUTSCHEN, lauf, nr * T_MAX + t) >= w.prob[s, a, 0]).astype(int)
        c, f = w.kosten[s, a, o], w.folge[s, a, o]
        k += np.where(lebt, c, 0)
        sturz |= lebt & w.absturz[s, a, o]
        s = np.where(lebt & (f >= 0), np.maximum(f, 0), s)
        lebt &= f >= 0
    return k, sturz


def cvar_stichprobe(kosten: np.ndarray, alpha: float) -> float:
    """Mittlerer Ertrag des schlechtesten alpha-Anteils der Fahrten (der Randwert zählt anteilig)."""
    v = -np.sort(np.asarray(kosten))[::-1].astype(float)
    n = len(v)
    gewicht = np.clip(alpha * n - np.arange(n), 0.0, 1.0)
    return float(v @ gewicht / (alpha * n))
