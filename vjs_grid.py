"""Das Rasterbild der Linie (Plotly): Start, Ziel, Abgrund; wahlweise Wege, Pfeile, Feldtexte und graue Felder.
Diese Datei ist in allen drei Demos der Linie wortgleich (bis auf den Dateinamen und den Import der Welt)."""

import plotly.graph_objects as go

from vjs_world import PFEILE, Welt, pfad_zellen

FARBE_FELD = "#f4f4f5"
FARBE_ABGRUND = "#3f3f46"
FARBE_START = "#dbeafe"
FARBE_ZIEL = "#dcfce7"
FARBE_GRAU = "#d4d4d8"
FARBE_MARKE = "#fef3c7"


def gitterbild(w: Welt, wege=(), pfeile=None, texte=None, grau=(), marken=(), titel=None, hoehe_px=300):
    """wege: Liste (Zeile, Farbe, Name); pfeile: Aktion je Feldindex; texte: {(x, y): Text} ersetzt den Pfeil im Feld;
    grau: Felder (x, y), die vom Start nicht erreicht werden; marken: Felder (x, y), die hervorgehoben werden."""
    fig = go.Figure()
    for x in range(w.breite):
        for y in range(w.hoehe):
            if y == 0 and 0 < x < w.breite - 1:
                farbe = FARBE_ABGRUND
            elif (x, y) == (0, 0):
                farbe = FARBE_START
            elif (x, y) == (w.breite - 1, 0):
                farbe = FARBE_ZIEL
            elif (x, y) in grau:
                farbe = FARBE_GRAU
            elif (x, y) in marken:
                farbe = FARBE_MARKE
            else:
                farbe = FARBE_FELD
            fig.add_shape(type="rect", x0=x - 0.48, x1=x + 0.48, y0=y - 0.48, y1=y + 0.48, fillcolor=farbe, line={"width": 0}, layer="below")
    fig.add_annotation(x=(w.breite - 1) / 2, y=0, text="Abgrund", showarrow=False, font={"color": "white", "size": 13})
    fig.add_annotation(x=0, y=-0.33, text="Start", showarrow=False, font={"size": 11, "color": "#1e3a8a"})
    fig.add_annotation(x=w.breite - 1, y=-0.33, text="Ziel", showarrow=False, font={"size": 11, "color": "#14532d"})
    for i, (zeile, farbe, name) in enumerate(wege):
        zellen = pfad_zellen(w, zeile)
        versatz = (i - (len(wege) - 1) / 2) * 0.12
        fig.add_trace(go.Scatter(x=[x + versatz for x, _ in zellen], y=[y + versatz for _, y in zellen], mode="lines", name=name,
                                 line={"color": farbe, "width": 4}, hoverinfo="skip"))
    if pfeile is not None or texte:
        for idx, (x, y) in enumerate(w.zellen):
            if (x, y) in grau:
                continue
            text = (texte or {}).get((x, y))
            if text is None and pfeile is not None:
                text = PFEILE[int(pfeile[idx])]
            if text:
                fig.add_annotation(x=x, y=y, text=text, showarrow=False, font={"size": 22 if len(text) == 1 else 12, "color": "#18181b"})
    if not fig.data:       # Plotly braucht eine Spur, damit die Achsen gezeichnet werden
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker={"opacity": 0}, hoverinfo="skip", showlegend=False))
    fig.update_xaxes(range=[-0.55, w.breite - 0.45], visible=False, fixedrange=True, constrain="domain")
    fig.update_yaxes(range=[-0.55, w.hoehe - 0.45], visible=False, fixedrange=True, scaleanchor="x")
    fig.update_layout(height=hoehe_px, margin={"l": 0, "r": 0, "t": 30 if titel else 4, "b": 4}, plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=bool(wege), legend={"orientation": "h", "y": -0.05}, title={"text": titel, "font": {"size": 14}} if titel else None)
    return fig
