"""Plotly-Abbildungen: die Raster mit den Pfeilen und die Verteilungen des Ertrags. Alle Achsen sind gesperrt (fixedrange)."""

import numpy as np
import plotly.graph_objects as go

import vjs_constants as C
from vjs_grid import gitterbild
from vjs_world import Welt

ANZEIGE_MIN = 5e-4     # Erträge mit kleinerer Wahrscheinlichkeit am unteren Ende werden nicht mehr gezeichnet


def figur_raster(w: Welt, felder: tuple, titel: str, hoehe_px: int = 320):
    """Raster eines Fahrers: Pfeile, „bis … Kosten“ in Feldern mit Gedächtnis (gelb), nie erreichte Felder grau."""
    texte = {w.zellen[i]: f.text() for i, f in enumerate(felder) if f.erreicht}
    grau = tuple(w.zellen[i] for i, f in enumerate(felder) if not f.erreicht)
    marken = tuple(w.zellen[i] for i, f in enumerate(felder) if f.gedaechtnis)
    return gitterbild(w, texte=texte, grau=grau, marken=marken, titel=titel, hoehe_px=hoehe_px)


def ertragsbereich(verteilungen) -> tuple[int, int]:
    """(schlechtester, bester) gezeichneter Ertrag: alle mit Wahrscheinlichkeit ab ANZEIGE_MIN in mindestens einer Verteilung."""
    kosten = np.nonzero(np.max(np.stack(verteilungen), axis=0) >= ANZEIGE_MIN)[0]
    return -int(kosten.max()), -int(kosten.min())


def rest_unterhalb(D: np.ndarray, unten: int) -> float:
    """Wahrscheinlichkeit eines Ertrags, der schlechter als `unten` ist (außerhalb des Bildes)."""
    return float(D[-unten + 1:].sum())


def figur_verteilungen(D_je, D_ins, wert_je: float, wert_ins: float):
    unten, oben = ertragsbereich([D_je, D_ins])
    x = np.arange(unten, oben + 1)
    fig = go.Figure()
    for name, D, farbe, wert in ((C.FAHRER[0], D_je, C.FARBE_JE_SCHRITT, wert_je), (C.FAHRER[1], D_ins, C.FARBE_INSGESAMT, wert_ins)):
        y = D[-x]
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=farbe, opacity=0.75,
                             hovertemplate="Ertrag %{x}: %{y:.2%}<extra>" + name + "</extra>"))
        fig.add_vline(x=wert, line={"color": farbe, "width": 2, "dash": "dash"})
    fig.update_xaxes(title_text="Ertrag der ganzen Fahrt (näher an null ist besser)", fixedrange=True)
    fig.update_yaxes(title_text="Anteil der Fahrten", tickformat=".0%", fixedrange=True)
    fig.update_layout(barmode="group", height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend={"orientation": "h", "y": -0.25},
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig
