"""Je Schritt vorsichtig, insgesamt auch? – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Roboter fährt über ein Raster mit Abgrund und soll vorsichtig sein: Es zählt der mittlere Ertrag der schlechtesten α aller Fahrten. Verglichen werden
„in jedem Feld die vorsichtigste Aktion“ und „das beste schlechteste α der ganzen Fahrt“. Beide Fahrer werden exakt gerechnet; ein dritter lernt aus Fahrten.
Die Messreihe des lernenden Fahrers liegt vorgerechnet in `vjs_daten.json` (Neuberechnung: `tools/vjs_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import vjs_constants as C
import vjs_evaluation as ev
import vjs_learner as L
import vjs_optimal as O
from vjs_evaluation import alpha_text, ganz, komma, prozent
from vjs_layout import dunkles_design, kopf_css
from vjs_pdf_export import bericht
from vjs_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from vjs_visualization import ertragsbereich, figur_raster, figur_verteilungen, rest_unterhalb
from vjs_world import PFEILE, Welt

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Vorsicht je Schritt – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analyse(alpha):
    return ev.analyse(alpha)


@st.cache_data(show_spinner=False)
def _lernen(alpha, seed):
    return L.lerne(Welt(), alpha, seed)


@st.cache_data(show_spinner=False)
def _daten():
    return ev.lade_daten()


RICHTUNG = ("hoch", "runter", "nach links", "nach rechts")


def _ort(w, x, y):
    zeile = ("oberste Zeile", "zweite Zeile von oben", "dritte Zeile von oben", "unterste Zeile")[w.hoehe - 1 - y]
    spalte = ("linkes Feld", "zweites Feld von links", "mittleres Feld", "viertes Feld von links", "rechtes Feld")[x]
    return f"{zeile}, {spalte}"


def _gedaechtnis_text(w, felder):
    teile = []
    for i, f in enumerate(felder):
        if f.gedaechtnis:
            stuecke = [f"bis {f.phasen[j + 1][0] - 1} bisherige Kosten {RICHTUNG[a]}" for j, (_, a) in enumerate(f.phasen[:-1])]
            stuecke.append(f"ab {f.phasen[-1][0]} {RICHTUNG[f.phasen[-1][1]]}")
            teile.append(f"{_ort(w, *w.zellen[i])}: {', '.join(stuecke)}")
    return teile


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in vjs_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧗 Je Schritt vorsichtig, insgesamt auch?")

st.markdown(
    """
Ein Roboter fährt über ein Raster mit **Abgrund** und kann dabei **abrutschen**. Er soll **vorsichtig** sein: Für ihn zählt der mittlere Ertrag der **schlechtesten α** aller Fahrten. Verglichen werden
zwei Arten, das umzusetzen: **je Schritt vorsichtig** (in jedem Feld die vorsichtigste Aktion) und **insgesamt vorsichtig** (das beste schlechteste α der ganzen Fahrt).

Weiter unten: die **Raster** beider Fahrer, die **Kernfrage**, der Reiter **Aus Fahrten**, **Wo die Annahmen enden** und die **Mathematische Formulierung**.
"""
)

hand = ev.handbeispiel()
with st.expander("So funktioniert Vorsicht je Schritt", expanded=True):
    st.markdown(
        f"""
1. **Welt:** 5 × 4 Felder, Start unten links, Ziel unten rechts, dazwischen der Abgrund. Jeder Schritt kostet 1. Ein Sturz kostet zusätzlich 20 und beendet die Fahrt. Mit Wahrscheinlichkeit 0,05 rutscht der
Roboter nach unten, statt in die gewählte Richtung zu gehen. Der **Ertrag** ist die Summe der Kosten mit Minuszeichen: **näher an null ist besser**.
2. **Schlechtestes α:** Man ordnet alle Fahrten nach Ertrag und mittelt den schlechtesten Anteil α. α = 0,05 ist das schlechteste Zwanzigstel, α = 1 ist der gewöhnliche Schnitt. (Fachbegriff: CVaR.)
3. **Je Schritt vorsichtig:** In jedem Feld nimmt der Fahrer die Aktion, bei der das schlechteste α für den **Rest** der Fahrt am besten ist. Bei Gleichstand gewinnt der bessere Schnitt. Dafür rechnet er mit seinem
eigenen späteren Verhalten, bis sich nichts mehr ändert.
4. **Insgesamt vorsichtig:** Er sucht das beste schlechteste α der **ganzen** Fahrt. Dazu darf er sich merken, wie viele Kosten schon angefallen sind.
5. **Mini-Beispiel (α = 0,5):** Vom Start ist man mit 1/2 gleich am Ziel, mit 1/2 in Feld X. Dort heißt es *wagen* (Kosten 0 oder 10, je 1/2) oder *sicher* (Kosten 9). In X allein ist *sicher* vorsichtiger
({komma(hand["x_sicher"][0], 0)} gegen {komma(hand["x_wagen"][0], 0)}). Für die ganze Fahrt ist *wagen* vorsichtiger ({komma(hand["ganz_wagen"][0], 0)} gegen {komma(hand["ganz_sicher"][0], 0)}) und auch im
Schnitt besser ({komma(hand["ganz_wagen"][1], 1)} gegen {komma(hand["ganz_sicher"][1], 1)}).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    alpha = st.select_slider("Anteil der schlechtesten Fahrten α", options=C.ALPHAS, key="alpha_wahl", format_func=alpha_text,
                             help="Wie viele der schlechtesten Fahrten zählen. 0,05 ist sehr vorsichtig, 1 ist der gewöhnliche Schnitt.")
    st.header("⚙️ Zufall")
    seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1,
                           help="Gilt nur für den Lernlauf im Reiter „Aus Fahrten“. Die Raster darüber sind gerechnet, ohne Zufall.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

alpha, seed = float(alpha), int(seed)
sync_query_params({"alpha_wahl": alpha, "seed_input": seed})

a = _analyse(alpha)
w, je, ins = a.welt, a.je, a.ins
springt_je = ev.springt(je.politik, w.start)
if not a.ruhig:
    st.error("Die Rechnung für „je Schritt vorsichtig“ kommt nicht zur Ruhe; die Zahlen dieses Fahrers sind nicht belastbar.")

def _spanne(x):
    """Wert für die Spanne der 100 Läufe; an der Kostengrenze ist es keine Messung, sondern „nie angekommen“."""
    return "nie am Ziel" if x <= -(a.welt.K - 1) else komma(x)


# --- Ergebnis -------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
abstand = ins.wert - je.wert
praktisch_gleich = abstand < C.GLEICH_SCHWELLE
m1, m2 = st.columns(2)
m3, m4 = st.columns(2)
# Delta immer „mein Wert minus Referenz“; Erträge: größer (näher an null) ist besser, deshalb delta_color="normal".
m1.metric(f"Schlechtestes α = {alpha_text(alpha)}: je Schritt", komma(je.wert),
          delta=None if praktisch_gleich else f"{je.wert - ins.wert:.2f} gegen insgesamt".replace(".", ","), delta_color="normal")
m2.metric(f"Schlechtestes α = {alpha_text(alpha)}: insgesamt", komma(ins.wert), help="Das beste schlechteste α, das für die ganze Fahrt möglich ist.")
for spalte, name, f in ((m3, "Schnitt: je Schritt", je), (m4, "Schnitt: insgesamt", ins)):
    verlust = f.schnitt - a.bester_schnitt
    spalte.metric(name, komma(f.schnitt), delta=None if abs(verlust) < 0.005 else f"{verlust:.2f} gegen den besten Schnitt".replace(".", ","),
                  delta_color="normal")
st.caption(f"Erträge sind Kosten mit Minuszeichen: näher an null ist besser. „Schlechtestes α = {alpha_text(alpha)}“ ist der mittlere Ertrag der schlechtesten "
           f"{prozent(alpha)} der Fahrten. Der beste mögliche Schnitt ist {komma(a.bester_schnitt)}.")

links, rechts = st.columns(2)
with links:
    st.plotly_chart(figur_raster(w, je.felder, "Je Schritt vorsichtig"), width="stretch", key="raster_je")
with rechts:
    st.plotly_chart(figur_raster(w, ins.felder, "Insgesamt vorsichtig"), width="stretch", key="raster_ins")
st.caption("Pfeil = gewählte Aktion. Grau: Felder, die dieser Fahrer vom Start aus (praktisch) nie erreicht. Gelb: Die Wahl hängt von den bisherigen Kosten ab. Blau Start, grün Ziel.")
gedaechtnis = _gedaechtnis_text(w, ins.felder)
if gedaechtnis:
    aufzaehlung = "; ".join(gedaechtnis)
    st.markdown(f"**Hier richtet sich „insgesamt vorsichtig“ nach den bisherigen Kosten.** {aufzaehlung[0].upper()}{aufzaehlung[1:]}.")
else:
    st.markdown("**Insgesamt vorsichtig** kommt hier ohne Gedächtnis aus: In jedem erreichten Feld reicht eine Aktion, unabhängig von den bisherigen Kosten.")
if springt_je:
    st.markdown("Der Fahrer **je Schritt** kommt nicht über den Start hinaus: Er wählt dort den Schritt nach rechts, also in den Abgrund. Nur wenn er nach unten rutscht, bleibt er am Start und versucht es wieder.")

pdf_bereich = st.container()

# --- Kernfrage ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Ist je Schritt vorsichtig auch insgesamt vorsichtig?")
art, kern_text = ev.verdict_kern(alpha, je.wert, ins.wert, springt_je, a.ruhig)
getattr(st, art)(kern_text)

st.markdown("**So sieht der Fahrer „je Schritt“ den Start.** Für jede Aktion zählt das schlechteste α der Fahrt, wenn er danach so weiterfährt, wie er selbst wählt:")
st.table([{"Aktion am Start": f"{PFEILE[i]} {RICHTUNG[i]}" + (" (Sprung in den Abgrund)" if i == 3 else ""),
           f"Schlechtestes α = {alpha_text(alpha)}": komma(v), "Wahl": "gewählt" if i == a.start_aktion else ""}
          for i, v in enumerate(a.start_sicht)])
if springt_je:
    andere = max(v for i, v in enumerate(a.start_sicht) if i != a.start_aktion)
    st.markdown(f"Jede andere Aktion erscheint ihm noch schlechter als der Sprung ({komma(andere)} gegen {komma(a.start_sicht[a.start_aktion])}), "
                "weil er sein eigenes späteres Verhalten einrechnet. Das ist eine Folge dieser Regel, kein Rechenfehler.")

st.markdown("**Verteilung des Ertrags der ganzen Fahrt.**")
st.plotly_chart(figur_verteilungen(je.D, ins.D, je.wert, ins.wert), width="stretch", key="verteilungen")
unten, _ = ertragsbereich([je.D, ins.D])
st.caption(f"Gestrichelt: das schlechteste α = {alpha_text(alpha)} jedes Fahrers. Erträge unter {komma(unten, 0)} liegen außerhalb des Bildes (je Schritt "
           f"{prozent(rest_unterhalb(je.D, unten), 2)}, insgesamt {prozent(rest_unterhalb(ins.D, unten), 2)} der Fahrten). "
           f"Sturz: je Schritt {prozent(je.sturz, 1)} der Fahrten, insgesamt {prozent(ins.sturz, 1)}.")

st.markdown("---")

# --- Aus Fahrten ----------------------------------------------------------------------------------------------------------------------------

(reiter,) = st.tabs(["🎲 Aus Fahrten"])
with reiter:
    st.markdown(
        f"Derselbe Fahrer **je Schritt vorsichtig**, aber er kennt das Raster nicht: Er fährt, rutscht, stürzt und lernt je Feld und Aktion eine Verteilung ({C.KLASSEN} Werte von {komma(C.V_MIN, 0)} bis 0, "
        f"Schrittweite {komma(C.SCHRITT)}, in {prozent(C.EPS)} der Schritte eine Zufallsaktion, Start mit „Ertrag 0“). Lernt er dasselbe?"
    )
    fahrten = st.select_slider("Fahrten", options=C.FAHRTEN, key="fahrten_wahl", format_func=ganz)
    fahrten = int(fahrten)
    if st.button("Lernlauf rechnen (einige Sekunden)", key="lern_knopf"):
        st.session_state["gelernt_fuer"] = (alpha, seed)
    if st.session_state.get("gelernt_fuer") == (alpha, seed):
        with st.spinner("Der Roboter fährt …"):
            politik = _lernen(alpha, seed)[fahrten]
        wert, _, _, D = O.bewerte(w, politik, alpha)
        art_l, text_l = ev.verdict_lerner(fahrten, ev.springt(politik, w.start), ev.offen(w, D), wert, je.wert)
        getattr(st, art_l)(text_l)
        links, _ = st.columns(2)
        with links:
            st.plotly_chart(figur_raster(w, O.felder(w, politik), f"Gelernt nach {ganz(fahrten)} Fahrten"), width="stretch", key="raster_gelernt")
        st.caption(f"Ein Lauf mit Zufalls-Seed {seed}. Grau: Felder, die die gelernte Politik ohne Zufallsaktionen (praktisch) nie erreicht.")
    else:
        st.info("Der Lernlauf rechnet erst auf Knopfdruck (für das eingestellte α und den Zufalls-Seed).")

    st.markdown(f"**{C.LAEUFE} Läufe** bei α = {alpha_text(alpha)} (vorgerechnet, Zufalls-Seed {C.SEED_MESSUNG}):")
    zeilen = []
    for n in C.FAHRTEN:
        m = ev.messung(_daten(), alpha, n)
        zeilen.append({"Fahrten": ganz(n), "springt am Start": prozent(m["sprung"]), "kommt nicht an": prozent(m["nie_an"]),
                       f"Schlechtestes α = {alpha_text(alpha)} (Median)": komma(m["median"]), "80 % der Läufe zwischen": f"{_spanne(m['q10'])} und {_spanne(m['q90'])}"})
    st.table(zeilen)
    st.caption(f"„Kommt nicht an“: In mehr als {prozent(C.NIE_AN_SCHWELLE)} der Fahrten der gelernten Politik ist an der Kostengrenze noch nichts zu Ende. "
               "Solche Läufe zählen in Median und Spanne mit ihrem Wert an der Grenze; liegt er bei −250, steht dort „nie am Ziel“.")
    if alpha == 0.05:
        s1, s3, s10 = (ev.messung(_daten(), alpha, n, C.ZWEITE_SCHRITTWEITE) for n in C.FAHRTEN)
        st.markdown(f"Mit Schrittweite {komma(C.ZWEITE_SCHRITTWEITE, 1)} statt {komma(C.SCHRITT)} springen nach {ganz(C.FAHRTEN[0])} Fahrten {prozent(s1['sprung'])} der Läufe, nach {ganz(C.FAHRTEN[1])} "
                    f"{prozent(s3['sprung'])}, nach {ganz(C.FAHRTEN[2])} {prozent(s10['sprung'])}. Wie früh er springt, hängt an der Schrittweite.")

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was daran hängt |
|---|---|
| **Auswahlregel** „in jedem Feld die vorsichtigste Aktion“ | Das Ergebnis gilt für diese Regel, nicht für Verteilungs-Lernen überhaupt. Andere Regeln misst die Demo nicht. Es ist auch nicht das verschachtelte CVaR der [Zeitkonsistenz-Demo](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/), das wäre zeitkonsistent. |
| **Feste Welt** (Abrutschen 0,05, Sturzkosten 20) und **vier Stufen** von α | Über andere Welten sagt die Demo nichts. |
| **Kostengrenze 250** | Längere Fahrten werden dort gesammelt. Das Rechnen mit den bisherigen Kosten ist bei Bäuerle und Ott für endlich viele Schritte oder Abzinsung bewiesen; hier ist es numerisch gerechnet. |
| **Gedächtnis** für die beste vorsichtige Fahrt | Von den vier einstellbaren α richtet sie sich nur bei 0,05 nach den bisherigen Kosten; dazwischen, etwa bei 0,1 bis 0,2, ist das Gedächtnis ebenfalls nötig. |
| **Lerner** | Die Zahlen gelten für diese Einstellungen (Klassen, Schrittweite, Ausprobieren). Wenige Fahrten können eine Politik liefern, die nie ankommt. |

**Verwandt:** [Risiko als Ziel: CVaR](https://sebastianhanisch-cvar-demo.streamlit.app/) (dort bezeichnet α das Niveau, hier den Anteil der Fahrten),
[Zeitkonsistenz](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/) (verwandte Frage beim Neuplanen, an einem Bestandsbeispiel),
[SARSA gegen Q-Learning](https://sebastianhanisch-sarsa-demo.streamlit.app/) (Vorsicht aus dem Ausprobieren beim Lernen) und
[Strafe oder Grenze?](https://sebastianhanisch-strafe-oder-grenze-demo.streamlit.app/) (Vorsicht über eine Strafe).
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: das Raster mit Abrutschen, Sturzkosten und dem Anteil $\alpha$. Gesucht: je Fahrer eine Wahl der Aktion, und dann das schlechteste $\alpha$ des Ertrags der ganzen Fahrt ab dem Start $s_0$.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$, $s'$ | Feld, Aktion, nächstes Feld |
| $c$ | Kosten eines Schritts (1, bei einem Sturz 21) |
| $C$ | Kosten der ganzen Fahrt; Ertrag $G = -C$ |
| $\alpha$ | Anteil der schlechtesten Fahrten |
| $Z(s,a)$ | Verteilung des Ertrags ab $(s,a)$ |
| $k$ | bisher angefallene Kosten |
| $m$ | Schwelle für die Kosten |
| $\beta$ | Schrittweite des Lerners |

**Schlechtestes $\alpha$** (CVaR am unteren Ende, mit dem Quantil $F_G^{-1}$; $(x)^+ = \max(x, 0)$):
$$\mathrm{CVaR}_\alpha(G) = \frac1\alpha\int_0^\alpha F_G^{-1}(u)\,du = \max_{m}\Big\{-m - \frac1\alpha\,\mathbb E\big[(C-m)^+\big]\Big\}.$$

**Je Schritt vorsichtig.** $Z(s,a) \overset{D}{=} -c + Z\big(s', a^*(s')\big)$ mit $a^*(s) = \arg\max_a \mathrm{CVaR}_\alpha\big(Z(s,a)\big)$ (Gleichstand: größter Erwartungswert, dann kleinste Nummer). Start: $Z = 0$,
wiederholen, bis sich nichts mehr ändert. Nach dem Ziel oder Sturz ist $Z = -c$.

**Insgesamt vorsichtig.** Für jede Schwelle $m$ ein gewöhnliches Problem auf dem erweiterten Zustand $(s, k)$:
$$W_k(s,m) = \max_a \mathbb E\big[W_{k+c}(s',m)\big], \qquad W_{\text{Ende}} = -(k+c-m)^+,$$
und der Wert am Start ist $\max_m \{-m + W_0(s_0,m)/\alpha\}$. Weil jeder Schritt mindestens 1 kostet, rechnet man $k$ von der Kostengrenze 250 abwärts.

**Lerner.** Für jede Fahrt: $\eta(s,a) \leftarrow \eta(s,a) + \beta\,\big(\Pi[-c + \eta(s', a^*(s'))] - \eta(s,a)\big)$. $\eta$ ist eine Verteilung über $-80, \dots, 0$; $\Pi$ legt, was tiefer als $-80$ fiele, auf $-80$.
Mit $\varepsilon = 0{,}1$ wird eine Zufallsaktion gefahren.

**Literatur.** N. Bäuerle, J. Ott: *Markov Decision Processes with Average-Value-at-Risk Criteria*, 2011 (Autorenfassung; erweiterter Zustand, Sätze für endlichen Horizont und für Abzinsung unter 1).
S. H. Lim, I. Malik: *Distributional Reinforcement Learning for Risk-Sensitive Policies*, NeurIPS 2022 (Proposition 1: die Wahl je Schritt läuft im Allgemeinen weder auf das CVaR der ganzen Fahrt noch auf das verschachtelte CVaR hinaus; in Teilen gelesen).
J. L. Hau u. a.: *On Dynamic Programming Decompositions of Static Risk Measures in Markov Decision Processes*, NeurIPS 2023 (die CVaR-Zerlegung über Risikoniveaus ist für die Politiksuche nicht exakt; in Teilen gelesen).
        """
    )

with pdf_bereich:
    zeilen_pdf = [("Anteil der schlechtesten Fahrten alpha", alpha_text(alpha)),
                  ("Schlechtestes alpha, je Schritt vorsichtig", komma(je.wert)), ("Schlechtestes alpha, insgesamt vorsichtig", komma(ins.wert)),
                  ("Schnitt, je Schritt vorsichtig", komma(je.schnitt)), ("Schnitt, insgesamt vorsichtig", komma(ins.schnitt)),
                  ("Sprung in den Abgrund, je Schritt vorsichtig", "ja" if springt_je else "nein")]
    stand = alpha
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("Je Schritt vorsichtig, insgesamt auch?", zeilen_pdf, [kern_text]), stand)
    if st.session_state.get("pdf", (None, None))[1] == stand:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="vorsicht-je-schritt.pdf", mime="application/pdf", key="pdf_laden")

sync_query_params({"fahrten_wahl": fahrten})

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
