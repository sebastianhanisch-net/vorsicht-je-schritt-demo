"""Die Welt der Linie „Nicht nur der Mittelwert“: ein Raster mit Abgrund, auf dem der Roboter abrutschen kann.

Raster BREITE x HOEHE, Zeile 0 unten: links der Start, rechts das Ziel, dazwischen der Abgrund. Aktionen: 0 hoch, 1 runter, 2 links, 3 rechts.
Mit Wahrscheinlichkeit p ersetzt das Abrutschen die gewählte Richtung durch „runter“; am Rand bleibt der Roboter stehen.
Jeder Schritt kostet 1, ein Sturz zusätzlich `sturz` und beendet die Fahrt; das Ziel beendet sie auch. Ohne Abzinsung.
Diese Datei ist in allen drei Demos der Linie wortgleich (bis auf den Dateinamen)."""

from dataclasses import dataclass

import numpy as np

HOCH, RUNTER, LINKS, RECHTS = range(4)
PFEILE = ("↑", "↓", "←", "→")
_DELTA = ((0, 1), (0, -1), (-1, 0), (1, 0))
BREITE, HOEHE = 5, 4
K_MAX = 250          # Kostengrenze: was darüber liegt, wird auf K_MAX gesammelt


@dataclass(frozen=True)
class Welt:
    p: float = 0.05
    sturz: int = 20
    breite: int = BREITE
    hoehe: int = HOEHE
    K: int = K_MAX

    def __post_init__(self):
        if not 0.0 <= self.p < 1.0 or self.sturz < 0 or self.breite < 3 or self.hoehe < 2:
            raise ValueError("p in [0, 1), sturz >= 0, breite >= 3, Höhe >= 2")
        zellen = [(0, 0)] + [(x, y) for y in range(1, self.hoehe) for x in range(self.breite)]
        nr = {z: i for i, z in enumerate(zellen)}
        n = len(zellen)
        prob = np.zeros((n, 4, 2))                        # [Feld, Aktion, 0 = wie gewählt / 1 = abgerutscht]
        folge = np.full((n, 4, 2), -1, dtype=np.int64)    # nächstes Feld, -1: die Fahrt endet
        kosten = np.ones((n, 4, 2), dtype=np.int64)
        absturz = np.zeros((n, 4, 2), dtype=bool)
        for i, (x, y) in enumerate(zellen):
            for a in range(4):
                for o, (richtung, q) in enumerate(((a, 1.0 - self.p), (RUNTER, self.p))):
                    dx, dy = _DELTA[richtung]
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < self.breite and 0 <= ny < self.hoehe):
                        nx, ny = x, y
                    prob[i, a, o] = q
                    if (nx, ny) in nr:
                        folge[i, a, o] = nr[(nx, ny)]
                    elif (nx, ny) != (self.breite - 1, 0):
                        kosten[i, a, o] = 1 + self.sturz
                        absturz[i, a, o] = True
        for name, wert in (("zellen", zellen), ("nr", nr), ("n", n), ("prob", prob), ("folge", folge), ("kosten", kosten), ("absturz", absturz)):
            object.__setattr__(self, name, wert)

    @property
    def start(self) -> int:
        return 0


def pfad_politik(w: Welt, zeile: int) -> np.ndarray:
    """Feste Politik „Weg über Zeile z“: hoch bis z (auch nach einem Abrutschen wieder), nach rechts, in der Zielspalte hinunter."""
    if not 1 <= zeile < w.hoehe:
        raise ValueError("Zeile zwischen 1 und Höhe - 1")
    pi = np.zeros(w.n, dtype=np.int64)
    for i, (x, y) in enumerate(w.zellen):
        if x == w.breite - 1:
            pi[i] = RUNTER
        elif y < zeile:
            pi[i] = HOCH
        elif y > zeile:
            pi[i] = RUNTER
        else:
            pi[i] = RECHTS
    return pi


def pfad_zellen(w: Welt, zeile: int):
    """Die Felder des Weges ohne Abrutschen, vom Start bis zum Ziel (für das Bild)."""
    return ([(0, y) for y in range(zeile + 1)] + [(x, zeile) for x in range(1, w.breite)]
            + [(w.breite - 1, y) for y in range(zeile - 1, -1, -1)])
