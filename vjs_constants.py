"""Konstanten: Reglerstufen, feste Annahmen der Demo, Farben und Presets."""

# Regler (nur diese drei; die Welt ist fest: p = 0,05 und Sturzkosten 20, siehe vjs_world.Welt)
ALPHAS = (0.05, 0.25, 0.5, 1.0)          # Anteil der schlechtesten Fahrten, der zählt; 1 = Schnitt
FAHRTEN = (1000, 3000, 10000)            # Reiter „Aus Fahrten“
SEED_MAX = 999999
DEFAULT_ALPHA, DEFAULT_FAHRTEN, DEFAULT_SEED = 0.05, 10000, 1

# Urteil: Unterschied der schlechtesten α unter dieser Schwelle heißt „praktisch gleich“
GLEICH_SCHWELLE = 0.05
# Ein Feld bzw. ein Paar (Feld, bisherige Kosten) wird gezeigt, wenn es so oft besucht wird (erwartete Besuche je Fahrt)
BESUCH_MIN = 1e-6

# Lerner (je Schritt vorsichtig): Klassen auf [V_MIN, 0], Schrittweite, Ausprobieren
KLASSEN, V_MIN = 81, -80
SCHRITT, EPS = 0.02, 0.1
T_MAX = 200                              # längste gerechnete Fahrt
LAEUFE, SEED_MESSUNG = 100, 1            # Messreihe in vjs_daten.json (tools/vjs_erzeugen.py): Läufe 0 bis 99
ZWEITE_SCHRITTWEITE = 0.1                # nur in der Messreihe, nur α = 0,05
NIE_AN_SCHWELLE = 0.01                   # „kommt nicht an“: in mehr als diesem Anteil der Fahrten ist bei der Kostengrenze noch nichts zu Ende

FARBE_JE_SCHRITT = "#c2410c"
FARBE_INSGESAMT = "#1d4ed8"

FAHRER = ("Je Schritt vorsichtig", "Insgesamt vorsichtig")

PRESETS = {
    "Sprung in den Abgrund": {"alpha": 0.05, "fahrten": 10000, "seed": 1},
    "Kleiner Unterschied": {"alpha": 0.25, "fahrten": 10000, "seed": 1},
    "Nur der Schnitt": {"alpha": 1.0, "fahrten": 10000, "seed": 1},
}
PRESET_HELP = {
    "Sprung in den Abgrund": "α = 0,05: Es zählt das schlechteste Zwanzigstel. Der Fahrer, der je Schritt vorsichtig ist, springt.",
    "Kleiner Unterschied": "α = 0,25: Es zählt das schlechteste Viertel. Die beiden Fahrer liegen nah beieinander.",
    "Nur der Schnitt": "α = 1: Es zählen alle Fahrten. Dann kommen beide Fahrer auf dasselbe Ergebnis.",
}
