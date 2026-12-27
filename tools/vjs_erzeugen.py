"""Erzeugt `vjs_daten.json` (Messreihe des lernenden Fahrers) bzw. prüft sie.

    python tools/vjs_erzeugen.py                       # alle Einstellungen, je C.LAEUFE Läufe (lange: ein Lauf dauert einige Sekunden)
    python tools/vjs_erzeugen.py --check               # alles neu rechnen und mit der Datei vergleichen
    python tools/vjs_erzeugen.py --check --laeufe 3    # nur die ersten 3 Läufe je Einstellung prüfen

Je Lauf wird bis 10 000 Fahrten gelernt; die Stände nach 1000, 3000 und 10 000 Fahrten werden festgehalten. Ein Rechenprozess, ein BLAS-Thread."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import vjs_constants as C  # noqa: E402
import vjs_evaluation as ev  # noqa: E402
import vjs_learner as L  # noqa: E402
import vjs_optimal as O  # noqa: E402
from vjs_world import Welt  # noqa: E402

EINSTELLUNGEN = [(a, C.SCHRITT) for a in C.ALPHAS] + [(0.05, C.ZWEITE_SCHRITTWEITE)]


def messe(alpha: float, schritt: float, laeufe: int) -> dict:
    """Stände aller Läufe einer Einstellung: Aktion am Start, Anteil offener Fahrten, schlechtestes α (Vorwärtsrechnung der Politik)."""
    w = Welt()
    aus = {str(n): {"start": [], "offen": [], "wert": []} for n in C.FAHRTEN}
    for lauf in range(laeufe):
        staende = L.lerne(w, alpha, C.SEED_MESSUNG, C.FAHRTEN, lauf=lauf, schritt=schritt)
        for n, politik in staende.items():
            wert, _, _, D = O.bewerte(w, politik, alpha)
            z = aus[str(n)]
            z["start"].append(int(politik[w.start]))
            z["offen"].append(round(ev.offen(w, D), 6))
            z["wert"].append(round(wert, 4))
    return aus


def vergleiche(neu: dict, alt: dict, name: str, laeufe: int, fehler: list):
    """Aktionen exakt, Zahlen mit kleiner Toleranz (nur die ersten `laeufe` Läufe)."""
    for n, z in neu.items():
        for feld, werte in z.items():
            alte = alt[n][feld][:laeufe]
            if len(alte) != len(werte) or any(abs(a - b) > 1e-3 for a, b in zip(alte, werte)):
                fehler.append(f"{name} nach {n}: {feld} weicht ab")


def main(argv):
    pruefen = "--check" in argv
    laeufe = int(argv[argv.index("--laeufe") + 1]) if "--laeufe" in argv else C.LAEUFE
    daten = json.loads(ev.DATEI.read_text(encoding="utf-8")) if ev.DATEI.exists() else {}
    daten.setdefault("laeufe", {})
    daten["meta"] = {"zufalls_seed": C.SEED_MESSUNG, "laeufe": C.LAEUFE, "klassen": C.KLASSEN, "eps": C.EPS}
    fehler = []
    for alpha, schritt in EINSTELLUNGEN:
        name = ev.schluessel(alpha, schritt)
        t = time.perf_counter()
        neu = messe(alpha, schritt, laeufe)
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        if pruefen:
            vergleiche(neu, daten["laeufe"][name], name, laeufe, fehler)
        else:
            daten["laeufe"][name] = neu
            ev.DATEI.write_text(json.dumps(daten, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    for f in fehler:
        print("FEHLER", f)
    print(f"GESAMT: {len(fehler)} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
