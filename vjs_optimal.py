"""Die zwei exakt gerechneten Fahrer und was von ihren Entscheidungen zu sehen ist.

* **Je Schritt vorsichtig:** wählt in jedem Feld die Aktion, deren Verteilung der restlichen Kosten das beste schlechteste α hat (Gleichstand: besserer Schnitt,
  dann kleinste Aktionsnummer). Gerechnet durch Wiederholen der Bellman-Gleichung auf ganzen Verteilungen, Start „noch keine Kosten“.
* **Insgesamt vorsichtig:** bestes schlechtestes α der ganzen Fahrt. Der Zustand wird um die bisherigen Kosten erweitert (wie bei Bäuerle/Ott) und zusätzlich
  über eine Schwelle m gesucht: CVaR_α(Ertrag) = max über m von ( −m − E[(Kosten − m)⁺] / α ).
Kosten über der Grenze w.K werden auf w.K gesammelt."""

from dataclasses import dataclass

import numpy as np

import vjs_constants as C
from vjs_distribution import bellman_schritt, cvar, mittel, vorwaerts
from vjs_world import PFEILE, Welt

GLEICH = 1e-10


# --- je Schritt vorsichtig ------------------------------------------------------------------------------------------------------------------

def beste_aktion(wert: np.ndarray, schnitt: np.ndarray) -> np.ndarray:
    """Aktion je Feld: größtes schlechtestes α (wert[Feld, Aktion]), bei Gleichstand der bessere Schnitt, dann die kleinste Nummer."""
    bester = wert >= wert.max(axis=1, keepdims=True) - GLEICH
    s = np.where(bester, schnitt, -np.inf)
    return np.argmax(s >= s.max(axis=1, keepdims=True) - GLEICH, axis=1)


def startverteilung(w: Welt) -> np.ndarray:
    """„Noch keine Kosten“: in jedem Feld die ganze Masse auf Kosten 0."""
    D = np.zeros((w.n, w.K + 1))
    D[:, 0] = 1.0
    return D


@dataclass(frozen=True)
class JeSchritt:
    politik: np.ndarray        # Aktion je Feld
    Q: np.ndarray              # Verteilung je (Feld, Aktion) aus Sicht des Fahrers (nach seinem eigenen weiteren Verhalten)
    durchlaeufe: int
    ruhig: bool                # Verteilung und Wahl ändern sich nicht mehr


def je_schritt(w: Welt, alpha: float, start: np.ndarray | None = None, max_iter: int = 2000, tol: float = 1e-12) -> JeSchritt:
    """Verteilte Wertiteration mit gieriger Wahl nach dem schlechtesten α, bis sich nichts mehr ändert."""
    D = startverteilung(w) if start is None else start.copy()
    zeilen = np.arange(w.n)
    pi = None
    for it in range(1, max_iter + 1):
        Q = bellman_schritt(w, D)
        neu_pi = beste_aktion(cvar(Q, alpha), mittel(Q))
        neu = Q[zeilen, neu_pi]
        if pi is not None and np.array_equal(neu_pi, pi) and np.abs(neu - D).max() < tol:
            return JeSchritt(neu_pi, Q, it, True)
        D, pi = neu, neu_pi
    return JeSchritt(pi, bellman_schritt(w, D), max_iter, False)


# --- insgesamt vorsichtig -------------------------------------------------------------------------------------------------------------------

def q_werte(w: Welt, W: np.ndarray, k: int, m: np.ndarray) -> np.ndarray:
    """Wert je (Feld, Aktion, m) nach k bisherigen Kosten: Erwartung von −(Gesamtkosten − m)⁺ unter bester Fortsetzung W[k', Feld, m']."""
    Q = np.zeros((w.n, 4, len(m)))
    for o in range(2):
        kn = np.minimum(k + w.kosten[:, :, o], w.K)
        f = w.folge[:, :, o]
        ende = -np.maximum(0, kn[:, :, None] - m)
        weiter = W[kn[:, :, None], np.maximum(f, 0)[:, :, None], m]
        Q += w.prob[:, :, o, None] * np.where((f < 0)[:, :, None], ende, weiter)
    return Q


@dataclass(frozen=True)
class Insgesamt:
    wert: float                # bestes schlechtestes α des Ertrags der ganzen Fahrt
    schwelle: int              # das m, bei dem das Maximum liegt
    politik: np.ndarray        # Aktion je (bisherige Kosten, Feld)


def insgesamt(w: Welt, alpha: float) -> Insgesamt:
    """Rückwärts über die bisherigen Kosten (jeder Schritt kostet mindestens 1, ein Durchlauf genügt), für alle Schwellen m zugleich."""
    K = w.K
    m = np.arange(K + 1)
    W = np.empty((K + 1, w.n, K + 1))
    W[K] = -np.maximum(0, K - m)
    for k in range(K - 1, -1, -1):
        W[k] = q_werte(w, W, k, m).max(axis=1)
    werte = -m + W[0, w.start] / alpha
    best = int(np.argmax(werte))
    politik = np.zeros((K + 1, w.n), dtype=np.int64)
    for k in range(K - 1, -1, -1):
        Q = q_werte(w, W, k, np.array([best]))[:, :, 0]
        politik[k] = np.argmax(Q >= Q.max(axis=1, keepdims=True) - 1e-12, axis=1)
    return Insgesamt(float(werte[best]), best, politik)


# --- was von den Entscheidungen zu sehen ist ------------------------------------------------------------------------------------------------

def besuche(w: Welt, politik: np.ndarray) -> np.ndarray:
    """Erwartete Besuche je (bisherige Kosten, Feld) einer Fahrt ab dem Start; `politik` (n,) oder (K + 1, n)."""
    politik = np.asarray(politik)
    masse = np.zeros((w.K + 1, w.n))
    masse[0, w.start] = 1.0
    s = np.arange(w.n)
    for k in range(w.K):
        m = masse[k]
        if not m.any():
            continue
        a = politik if politik.ndim == 1 else politik[k]
        for o in range(2):
            f = w.folge[s, a, o]
            weiter = f >= 0
            kn = np.minimum(k + w.kosten[s, a, o], w.K)
            np.add.at(masse, (kn[weiter], f[weiter]), (m * w.prob[s, a, o])[weiter])
    return masse


@dataclass(frozen=True)
class Feld:
    """Entscheidung in einem Feld: Phasen (erste bisherige Kosten, Aktion) in aufsteigender Reihenfolge; leer = nie erreicht."""
    phasen: tuple

    @property
    def erreicht(self) -> bool:
        return bool(self.phasen)

    @property
    def gedaechtnis(self) -> bool:
        return len(self.phasen) > 1

    def aktion(self, k: int) -> int:
        """Aktion nach k bisherigen Kosten (vor der ersten Phase gilt die erste)."""
        a = self.phasen[0][1]
        for ab, aktion in self.phasen:
            if k >= ab:
                a = aktion
        return a

    def text(self) -> str:
        """Kurzform für das Bild: bei Gedächtnis „↑ bis 2“ / „→ ab 3“."""
        if not self.gedaechtnis:
            return PFEILE[self.phasen[0][1]]
        teile = [f"{PFEILE[a]} bis {self.phasen[i + 1][0] - 1}" for i, (_, a) in enumerate(self.phasen[:-1])]
        teile.append(f"{PFEILE[self.phasen[-1][1]]} ab {self.phasen[-1][0]}")
        return "<br>".join(teile)


def felder(w: Welt, politik: np.ndarray, besuch_min: float = C.BESUCH_MIN) -> tuple:
    """Je Feld die Entscheidung nach bisherigen Kosten, nur an Paaren (Kosten, Feld) mit mindestens `besuch_min` erwarteten Besuchen."""
    politik = np.asarray(politik)
    masse = besuche(w, politik)
    aus = []
    for s in range(w.n):
        phasen = []
        for k in np.nonzero(masse[:w.K, s] >= besuch_min)[0]:
            a = int(politik[s] if politik.ndim == 1 else politik[k, s])
            if not phasen or phasen[-1][1] != a:
                phasen.append((int(k), a))
        aus.append(Feld(tuple(phasen)))
    return tuple(aus)


def angezeigte_politik(w: Welt, liste: tuple) -> np.ndarray:
    """Die Politik, die das Bild beschreibt (K + 1, n); nie erreichte Felder bekommen „hoch“. Dient zur Probe, ob das Bild den Fahrer trifft."""
    pol = np.zeros((w.K + 1, w.n), dtype=np.int64)
    for s, feld in enumerate(liste):
        if feld.erreicht:
            pol[:, s] = [feld.aktion(k) for k in range(w.K + 1)]
    return pol


def bewerte(w: Welt, politik: np.ndarray, alpha: float):
    """Schlechtestes α, Schnitt, Sturzwahrscheinlichkeit und Verteilung der Gesamtkosten einer Politik (Vorwärtsrechnung)."""
    D, sturz = vorwaerts(w, politik)
    return float(cvar(D, alpha)), float(mittel(D)), sturz, D
