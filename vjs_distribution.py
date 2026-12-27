"""Exakte Ertragsverteilungen. Erträge sind ganze Zahlen <= 0; gespeichert wird über die Kosten k = -Ertrag: D[..., k] = P(Kosten = k).

Zwei unabhängige Wege: `vorwaerts` (über die bisher angefallenen Kosten, für jede Politik, auch eine mit Gedächtnis oder eine, die nie ankommt)
und `bellman_schritt` / `verteilung_bellman` (die Bellman-Gleichung auf ganzen Verteilungen).
Diese Datei ist in allen drei Demos der Linie wortgleich (bis auf den Dateinamen und den Import der Welt)."""

import numpy as np

from vjs_world import Welt


def vorwaerts(w: Welt, politik: np.ndarray):
    """Verteilung der Gesamtkosten ab dem Start und Sturzwahrscheinlichkeit.

    `politik` ist ein Feld der Länge n (Aktion je Feld) oder (K + 1, n) (Aktion je bisherige Kosten und Feld).
    Rückgabe (D, sturz): D der Länge K + 1 (Kosten ab K werden auf K gesammelt), sturz = Wahrscheinlichkeit eines Absturzes."""
    politik = np.asarray(politik)
    K = w.K
    masse = np.zeros((K + 1, w.n))
    masse[0, w.start] = 1.0
    D = np.zeros(K + 1)
    sturz = 0.0
    s = np.arange(w.n)
    for k in range(K):
        m = masse[k]
        if not m.any():
            continue
        a = politik if politik.ndim == 1 else politik[k]
        for o in range(2):
            q = m * w.prob[s, a, o]
            kn = np.minimum(k + w.kosten[s, a, o], K)
            f = w.folge[s, a, o]
            ende = f < 0
            np.add.at(D, kn[ende], q[ende])
            sturz += float(q[w.absturz[s, a, o]].sum())
            np.add.at(masse, (kn[~ende], f[~ende]), q[~ende])
    D[K] += masse[K].sum()
    return D, sturz


def bellman_schritt(w: Welt, D: np.ndarray) -> np.ndarray:
    """Ein Durchlauf der Bellman-Gleichung auf Verteilungen: aus D[Feld, k] (Kosten ab dem Feld) wird Q[Feld, Aktion, k]."""
    K = w.K
    Q = np.zeros((w.n, 4, K + 1))
    for o in range(2):
        for c in np.unique(w.kosten[:, :, o]):
            s, a = np.nonzero(w.kosten[:, :, o] == c)
            q = w.prob[s, a, o]
            f = w.folge[s, a, o]
            ende = f < 0
            np.add.at(Q, (s[ende], a[ende], min(int(c), K)), q[ende])
            s, a, q, f = s[~ende], a[~ende], q[~ende], f[~ende]
            versch = np.zeros((len(s), K + 1))
            versch[:, c:] = D[f, :K + 1 - c]
            versch[:, K] += D[f, K + 1 - c:].sum(axis=1)
            np.add.at(Q, (s, a), q[:, None] * versch)
    return Q


def verteilung_bellman(w: Welt, pi: np.ndarray, tol: float = 1e-9, max_iter: int = 2000):
    """Bellman-Gleichung unter der Politik pi wiederholen, bis sich nichts mehr ändert. Rückgabe (D[Feld, k], Zahl der Durchläufe)."""
    D = np.zeros((w.n, w.K + 1))
    D[:, 0] = 1.0
    zeilen = np.arange(w.n)
    for it in range(1, max_iter + 1):
        neu = bellman_schritt(w, D)[zeilen, pi]
        if np.abs(neu - D).max() < tol:
            return neu, it
        D = neu
    raise RuntimeError("nicht konvergiert (kommt die Politik an?)")


def mittel(D: np.ndarray):
    """Erwarteter Ertrag (negativ) entlang der letzten Achse."""
    return -(D @ np.arange(D.shape[-1]))


def cvar(D: np.ndarray, alpha: float):
    """Mittlerer Ertrag der schlechtesten alpha-Anteile (negativ; alpha = 1 ist der Schnitt). Schlechteste = größte Kosten."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha in (0, 1]")
    K = D.shape[-1] - 1
    rueckwaerts = D[..., ::-1]
    davor = np.cumsum(rueckwaerts, axis=-1) - rueckwaerts
    nimm = np.clip(alpha - davor, 0.0, rueckwaerts)
    return -(nimm @ np.arange(K, -1, -1)) / alpha
