"""Auswertung beider Fahrer, Verdikte (reine Funktionen), Zahlenformat, Handbeispiel und die vorgerechnete Messreihe (vjs_daten.json)."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import vjs_constants as C
import vjs_optimal as O
from vjs_distribution import cvar, mittel
from vjs_world import RECHTS, Welt

DATEI = Path(__file__).resolve().parent / "vjs_daten.json"


# --- Zahlenformat ---------------------------------------------------------------------------------------------------------------------------

def komma(x: float, stellen: int = 2) -> str:
    text = f"{x:.{stellen}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    return text.replace(".", ",").replace("-", "−")


def alpha_text(alpha: float) -> str:
    return komma(alpha, 2).rstrip("0").rstrip(",")


def prozent(x: float, stellen: int = 0) -> str:
    return komma(100.0 * x, stellen) + " %"


def ganz(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


# --- die zwei Fahrer ------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Fahrer:
    wert: float              # schlechtestes α des Ertrags der ganzen Fahrt
    schnitt: float
    sturz: float
    D: np.ndarray            # Verteilung der Gesamtkosten
    felder: tuple            # vjs_optimal.Feld je Feld
    politik: np.ndarray


@dataclass(frozen=True)
class Analyse:
    alpha: float
    welt: Welt
    je: Fahrer
    ins: Fahrer
    start_sicht: tuple       # schlechtestes α je Aktion am Start aus Sicht des Fahrers „je Schritt“
    start_aktion: int        # seine Wahl am Start
    ruhig: bool
    bester_schnitt: float    # größter erreichbarer Schnitt (α = 1)


def fahrer(w: Welt, politik: np.ndarray, alpha: float) -> Fahrer:
    wert, schnitt, sturz, D = O.bewerte(w, politik, alpha)
    return Fahrer(wert, schnitt, sturz, D, O.felder(w, politik), politik)


@lru_cache(maxsize=1)
def bester_schnitt() -> float:
    w = Welt()
    return O.bewerte(w, O.je_schritt(w, 1.0).politik, 1.0)[1]


def analyse(alpha: float) -> Analyse:
    w = Welt()
    je = O.je_schritt(w, alpha)
    ins = O.insgesamt(w, alpha)
    sicht = tuple(float(x) for x in cvar(je.Q, alpha)[w.start])
    return Analyse(alpha, w, fahrer(w, je.politik, alpha), fahrer(w, ins.politik, alpha), sicht, int(je.politik[w.start]), je.ruhig,
                   bester_schnitt())


def springt(politik: np.ndarray, start: int = 0) -> bool:
    """Wählt die Politik am Start „rechts“, also den Schritt in den Abgrund?"""
    return int(np.asarray(politik)[start]) == RECHTS


def offen(w: Welt, D: np.ndarray) -> float:
    """Anteil der Fahrten, bei denen an der Kostengrenze noch nichts zu Ende ist (dort sammelt sich auch eine Fahrt, die nie ankommt)."""
    return float(D[w.K])


def kommt_nicht_an(anteil_offen: float) -> bool:
    return anteil_offen > C.NIE_AN_SCHWELLE


# --- Verdikte -------------------------------------------------------------------------------------------------------------------------------

def verdict_kern(alpha: float, wert_je: float, wert_ins: float, springt_je: bool, ruhig: bool = True) -> tuple[str, str]:
    """Antwort auf die Kernfrage. Abstand = insgesamt − je Schritt (nie negativ, weil „insgesamt“ das Beste ist)."""
    a = alpha_text(alpha)
    if not ruhig:
        return "error", "Die Rechnung für „je Schritt vorsichtig“ kommt nicht zur Ruhe; hier gibt es keine Zahl."
    abstand = wert_ins - wert_je
    zahlen = f"je Schritt {komma(wert_je)}, insgesamt {komma(wert_ins)}, Abstand {komma(abstand)}"
    if abstand < C.GLEICH_SCHWELLE:
        zusatz = " Bei α = 1 zählt jede Fahrt: Das ist der Schnitt." if alpha == 1.0 else ""
        # drei Nachkommastellen: 0,045 darf nicht als „0,05“ neben der Schwelle 0,05 stehen
        zahlen = f"je Schritt {komma(wert_je)}, insgesamt {komma(wert_ins)}, Abstand {komma(abstand, 3)}"
        return "info", (f"**Praktisch gleich** bei α = {a}: Das schlechteste α ist fast dasselbe ({zahlen}; "
                        f"Unterschiede unter {komma(C.GLEICH_SCHWELLE)} zählen als gleich).{zusatz}")
    if springt_je:
        return "warning", (f"**Nicht unbedingt.** Wer bei α = {a} in jedem Feld am vorsichtigsten wählt, springt vom Start absichtlich in den Abgrund. "
                           f"Für die ganze Fahrt ist das viel schlechter ({zahlen}).")
    return "info", (f"**Nicht ganz.** Bei α = {a} ist der Fahrer, der je Schritt vorsichtig ist, für die ganze Fahrt etwas schlechter ({zahlen}).")


def verdict_lerner(fahrten: int, springt_gelernt: bool, anteil_offen: float, wert: float, wert_je: float) -> tuple[str, str]:
    """Verdikt des Reiters „Aus Fahrten“ für einen gelernten Lauf; `wert_je` = gerechneter Fahrer „je Schritt“."""
    n = ganz(fahrten)
    if kommt_nicht_an(anteil_offen):
        return "warning", (f"Nach {n} Fahrten kommt die gelernte Politik nicht an: In {prozent(anteil_offen)} der Fahrten ist an der Kostengrenze noch nichts zu Ende. "
                           "Deshalb nennt die Demo hier keine Zahl.")
    vergleich = f"Schlechtestes α der gelernten Politik: {komma(wert)}; gerechnet „je Schritt“: {komma(wert_je)} (näher an null ist besser)."
    if springt_gelernt:
        return "warning", f"Nach {n} Fahrten **springt auch der lernende Roboter** vom Start in den Abgrund. {vergleich}"
    return "info", f"Nach {n} Fahrten springt der lernende Roboter **nicht** vom Start in den Abgrund. {vergleich}"


# --- Handbeispiel ---------------------------------------------------------------------------------------------------------------------------

HAND_ALPHA = 0.5
_HAND_K = 10


def _verteilung(paare) -> np.ndarray:
    D = np.zeros(_HAND_K + 1)
    for kosten, p in paare:
        D[kosten] += p
    return D


def handbeispiel() -> dict:
    """Start: mit 1/2 gleich am Ziel, mit 1/2 Feld X. In X: „wagen“ (Kosten 0 oder 10, je 1/2) oder „sicher“ (Kosten 9). α = 1/2."""
    wagen_x, sicher_x = _verteilung([(0, 0.5), (10, 0.5)]), _verteilung([(9, 1.0)])
    ganz_wagen = _verteilung([(0, 0.5), (0, 0.25), (10, 0.25)])
    ganz_sicher = _verteilung([(0, 0.5), (9, 0.5)])
    return {name: (float(cvar(D, HAND_ALPHA)), float(mittel(D)))
            for name, D in (("x_wagen", wagen_x), ("x_sicher", sicher_x), ("ganz_wagen", ganz_wagen), ("ganz_sicher", ganz_sicher))}


# --- Messreihe (vorgerechnet mit tools/vjs_erzeugen.py) ------------------------------------------------------------------------------------

def schluessel(alpha: float, schritt: float) -> str:
    return f"{alpha_text(alpha)}|{komma(schritt, 2)}"


def lade_daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def messung(daten: dict, alpha: float, fahrten: int, schritt: float = C.SCHRITT) -> dict:
    """Anteile und Verteilung des schlechtesten α über die gemessenen Läufe (Sprung: Aktion am Start ist „rechts“)."""
    z = daten["laeufe"][schluessel(alpha, schritt)][str(int(fahrten))]
    wert = np.array(z["wert"], dtype=float)
    offen_ = np.array(z["offen"], dtype=float)
    return {"laeufe": len(wert),
            "sprung": float(np.mean(np.array(z["start"]) == RECHTS)),
            "nie_an": float(np.mean(offen_ > C.NIE_AN_SCHWELLE)),
            "median": float(np.median(wert)),
            "q10": float(np.quantile(wert, 0.1)),
            "q90": float(np.quantile(wert, 0.9))}
