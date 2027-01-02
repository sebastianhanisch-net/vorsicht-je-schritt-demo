# Je Schritt vorsichtig, insgesamt auch? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-vorsicht-je-schritt-demo.streamlit.app/)**

Drittes Stück der Reihe „Nicht nur der Mittelwert“ (Verteilungs-Reinforcement-Learning), eine „Konzepte“-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die ersten beiden Stücke der Reihe zeigen, was in der Verteilung des Ertrags steckt und wie man sie speichert; dieses fragt, was passiert, wenn man aus ihr in jedem Feld die vorsichtigste Aktion wählt. Das vierte fragt, ob sich die vorsichtige Fahrt lernen lässt.

Das Vehikel ist ein Lagerroboter auf einem Raster mit 5 × 4 Feldern: unten links der Start, unten rechts das Ziel, dazwischen der Abgrund. Jeder Schritt kostet 1, ein Sturz zusätzlich 20 und beendet die Fahrt.
Mit Wahrscheinlichkeit 0,05 rutscht der Roboter nach unten. Der Ertrag ist die Summe der Kosten mit Minuszeichen: näher an null ist besser.

## Warum dieses Problem

Wer eine Verteilung des Ertrags lernt, kann vorsichtig wählen: In jedem Feld die Aktion, deren schlechtester Anteil am wenigsten schlecht ist. Macht das den Roboter für die ganze Fahrt vorsichtig?

## Kernfrage

**Ist je Schritt vorsichtig auch insgesamt vorsichtig?** Nicht unbedingt. Beim strengsten α springt der Fahrer, der in jedem Feld am vorsichtigsten wählt, absichtlich in den Abgrund.

α ist hier der **Anteil** der schlechtesten Fahrten, die zählen (0,05 = das schlechteste Zwanzigstel, 1 = der Schnitt). In der [CVaR-Demo](https://sebastianhanisch-cvar-demo.streamlit.app/) und der
[Zeitkonsistenz-Demo](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/) bezeichnet α dagegen das Niveau.

## Modell

Zwei Fahrer werden exakt gerechnet (die Verteilung des Ertrags, mit Kostengrenze 250):

* **Je Schritt vorsichtig:** wählt in jedem Feld die Aktion, deren Verteilung der restlichen Kosten das beste schlechteste α hat (Gleichstand: der bessere Schnitt, dann die kleinste Aktionsnummer: hoch, runter, links, rechts).
  Gerechnet durch Wiederholen der Bellman-Gleichung auf ganzen Verteilungen, Start „noch keine Kosten“.
* **Insgesamt vorsichtig:** bestes schlechtestes α der ganzen Fahrt. Der Zustand wird um die bisherigen Kosten erweitert (wie bei Bäuerle und Ott) und über eine Schwelle m gesucht.

Ein dritter Fahrer lernt aus Fahrten: je (Feld, Aktion) eine Verteilung über 81 Werte auf [−80, 0], Schrittweite 0,02, in 10 % der Schritte eine Zufallsaktion, Start mit „Ertrag 0“. Die Formeln stehen im 📐-Expander der App.

**Mini-Beispiel (α = 0,5).** Start: mit 1/2 gleich am Ziel, mit 1/2 Feld X. In X *wagen* (Kosten 0 oder 10, je 1/2) oder *sicher* (Kosten 9). In X allein ist *sicher* vorsichtiger (−9 gegen −10). Für die ganze Fahrt ist *wagen*
vorsichtiger: −5 gegen −9, und auch im Schnitt besser (−2,5 gegen −4,5).

## Befunde (gemessen, keine Behauptungen)

### Die zwei gerechneten Fahrer (`tests/test_claims.py`)

| α | je Schritt: schlechtestes α | insgesamt: schlechtestes α | je Schritt: Schnitt | insgesamt: Schnitt | Sturz je Schritt / insgesamt |
|---|---|---|---|---|---|
| 0,05 | −22,05 | −11,95 | −21,05 | −10,06 | 100,0 % / 0,3 % |
| 0,25 | −10,44 | −10,11 | −8,61 | −8,53 | 0,8 % / 1,4 % |
| 0,5 | −9,10 | −9,06 | −8,55 | −8,53 | 1,0 % / 1,4 % |
| 1 | −8,53 | −8,53 | −8,53 | −8,53 | 1,4 % / 1,4 % |

* Bei α = 0,05 wählt der Fahrer „je Schritt“ am Start den Sprung. Jede andere Aktion am Start erscheint ihm, mit seinem eigenen späteren Verhalten, noch schlechter: −23,05 für hoch, runter und links, −22,05 für den Sprung.
  Das Ergebnis ist von fünf Startwerten der Rechnung dasselbe (auch dieselbe Politik in allen Feldern).
* **Gedächtnis:** Von den vier einstellbaren α richtet sich die beste Fahrt nur bei 0,05 nach den bisherigen Kosten (dazwischen, etwa bei 0,1 bis 0,2, ist das Gedächtnis ebenfalls nötig), und zwar in zwei Feldern: in der zweiten Zeile von oben, linkes Feld (bis 2 Kosten hoch, ab 3 nach rechts), und in der Zeile darunter, zweites Feld von links
  (bis 5 Kosten hoch, ab 6 nach rechts). Gezählt sind nur Paare (Feld, Kosten), die mindestens einmal in einer Million Fahrten vorkommen. Ohne diese Grenze entstehen weitere Wechsel der Aktion erst ab 229 bisherigen Kosten,
  also kurz vor der Kostengrenze 250; am Wert ändern sie nichts, was sich messen lässt. Bei α = 0,25 und höher braucht die Fahrt in dieser Welt kein Gedächtnis.
* Bei α = 0,5 sind beide Fahrer praktisch gleich (Abstand 0,045, unter der Schwelle 0,05 der App), bei α = 1 gleich.
* Die Vorsicht kostet im Schnitt: bei α = 0,05 fährt „insgesamt“ im Schnitt −10,06 statt −8,53.

### Der lernende Fahrer (100 Läufe, Zufalls-Seed 1, `vjs_daten.json`)

| α | Fahrten | springt am Start | kommt nicht an | Schlechtestes α (Median) | 80 % der Läufe zwischen |
|---|---|---|---|---|---|
| 0,05 | 1 000 | 0 % | 12 % | −15,00 | −250,00 bis −13,90 |
| 0,05 | 3 000 | 4 % | 6 % | −15,64 | −22,05 bis −14,21 |
| 0,05 | 10 000 | 97 % | 1 % | −22,05 | −22,05 bis −22,05 |
| 0,25 | 1 000 | 0 % | 1 % | −10,56 | −11,24 bis −10,20 |
| 0,25 | 3 000 | 0 % | 0 % | −10,56 | −11,68 bis −10,20 |
| 0,25 | 10 000 | 0 % | 0 % | −10,44 | −11,70 bis −10,20 |
| 0,5 | 1 000 | 0 % | 0 % | −9,22 | −9,49 bis −9,06 |
| 0,5 | 3 000 | 0 % | 0 % | −9,22 | −9,42 bis −9,06 |
| 0,5 | 10 000 | 0 % | 0 % | −9,22 | −9,28 bis −9,10 |
| 1 | 1 000 | 0 % | 10 % | −8,66 | −70,74 bis −8,53 |
| 1 | 3 000 | 0 % | 0 % | −8,53 | −8,64 bis −8,53 |
| 1 | 10 000 | 0 % | 0 % | −8,53 | −8,55 bis −8,53 |

„Kommt nicht an“ heißt: In mehr als 1 % der Fahrten der gelernten Politik ist an der Kostengrenze noch nichts zu Ende. Solche Läufe zählen in Median und Spanne mit ihrem Wert an der Grenze (bis −250).

* Bei α = 0,05 springt auch der lernende Fahrer: nach 1 000 Fahrten in 0 % der Läufe, nach 10 000 in 97 %. Mehr Fahrten machen ihn hier meist schlechter (in 82 von 100 Läufen): Median −15,00 nach 1 000 Fahrten, −22,05 nach 10 000.
* Wie früh er springt, hängt an der Schrittweite: Mit 0,1 statt 0,02 springen nach 1 000 Fahrten 77 %, nach 3 000 100 %, nach 10 000 100 % der Läufe.
* Bei α = 0,25 und höher springt in diesen 100 Läufen keiner. Bei α = 0,5 bleibt der Median bei −9,22, der gerechnete Fahrer „je Schritt“ kommt auf −9,10. Den Grund hat die Demo nicht untersucht.
* Wenige Fahrten reichen nicht immer: Nach 1 000 Fahrten kommt die Politik bei α = 0,05 in 12 % der Läufe nicht an, bei α = 1 in 10 %.

## Ehrliche Grenzen

* Das Ergebnis gilt für **diese Auswahlregel**, nicht für Verteilungs-Reinforcement-Learning allgemein. Andere Regeln (etwa eine mitgeführte Schwelle oder ein verschachteltes Maß) sind nicht gemessen.
  Die Regel ist auch **nicht** das verschachtelte CVaR der [Zeitkonsistenz-Demo](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/); jenes wäre zeitkonsistent.
* Welt fest (Abrutschen 0,05, Sturzkosten 20), vier Stufen von α. Über andere Welten sagt die Demo nichts.
* Die Kostengrenze 250 sammelt längere Fahrten. Die Sätze von Bäuerle und Ott gelten für endlich viele Schritte bzw. Abzinsung unter 1; hier wird numerisch gerechnet (Orakel: Rekursion mit Zwischenspeicher und Vollsuche auf kleinen Rastern).
* Die Lernzahlen gelten für diese Klassen, Schrittweite und Zufallsrate. Der lernende Roboter läuft höchstens 200 Schritte je Fahrt.
* Der gelernte Roboter kann nach wenigen Fahrten eine Politik haben, die nie ankommt; die App sagt das dann statt einer Zahl.

## Befunde und Korrekturen gegenüber dem Plan

Die Zahlen des Plans (beide gerechneten Fahrer, Median und Sprung-Anteile des Lerners) wurden mit dem Code der Demo nachgemessen und stimmen mit ihm überein. Ergänzungen und Unterschiede in der Umsetzung:

* Ein Feld gilt als erreicht, wenn es mit mindestens 10⁻⁶ erwarteten Besuchen vorkommt. Ohne diese Grenze entstehen kurz vor der Kostengrenze 250 weitere Wechsel der Aktion (siehe oben).
* Der Lerner rechnet im Reiter erst auf Knopfdruck und für das gewählte α; die Zahlen der 100 Läufe liegen vorgerechnet in `vjs_daten.json`.
* Nicht nur bei α = 0,05 kommen nach wenigen Fahrten manche Läufe nicht an, sondern auch bei α = 1 (10 % nach 1 000 Fahrten) und vereinzelt bei α = 0,25.

## Verifikation

* **Kern:** die Regeln und Kennzahlen an Handfällen (`tests/test_algorithm.py`, `tests/test_edge_cases.py`).
* **Orakel** (`tests/test_oracle_vorsicht_je_schritt.py`): „insgesamt“ gleich dem Wert seiner eigenen Politik (reines Python) und gleich einer Rekursion je Schwelle auf kleinen Rastern, α = 1 gleich Wertiteration,
  auf 3 × 2 nie schlechter als die Vollsuche über alle 256 Politiken ohne Gedächtnis; „je Schritt“ gierig bezüglich der eigenen Politik bei allen vier α und von fünf Startwerten aus gleich; der Lerner gegen eine geradlinige Fassung mit
  Projektionsmatrix. Die angezeigten Raster haben denselben Wert wie die exakte Politik.
* **Verdikte, Presets, Oberfläche:** jede Schwelle an gesetzten Werten; je Preset das erwartete Verdikt; AppTest (Regler an den Enden, Permalink, Lernlauf und PDF erst auf Klick), Layout, Footer, Laufzeit-Importe, `modul_frisch.py`.
* **Zahlen:** `tests/test_claims.py`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `vjs_world.py`, `vjs_distribution.py`, `vjs_grid.py`, `vjs_rng.py`, `vjs_sampling.py` | gemeinsamer Kern der Reihe (Welt, exakte Verteilungen, Rasterbild, SplitMix64, Fahrten), unverändert |
| `vjs_optimal.py` | die zwei gerechneten Fahrer und was von ihren Entscheidungen zu sehen ist |
| `vjs_learner.py` | der lernende Fahrer (schlanker Ein-Lauf-Lerner) |
| `vjs_evaluation.py` | Analyse, Verdikte, Zahlenformat, Mini-Beispiel, Zugriff auf die Messreihe |
| `vjs_visualization.py`, `vjs_layout.py`, `vjs_pdf_export.py` | Abbildungen, fester Kopf, PDF-Bericht |
| `vjs_constants.py`, `vjs_presets.py` | Regler und feste Annahmen; Permalink und Schnellstart |
| `vjs_daten.json`, `tools/vjs_erzeugen.py` | Messreihe des Lerners und ihr Erzeuger (`--check`) |
| `modul_frisch.py` | lädt geänderte Module nach einem Update neu |
| `tests/` | Handfälle, Orakel, Verdikte, Presets, Oberfläche, Zahlen dieser README |

## Bewusst nicht umgesetzt

* Die Zerlegung über Risikoniveaus als Rechenweg: Hau u. a. 2023 zeigen, dass die Zerlegung von Chow u. a. 2015 für die Politiksuche nicht exakt ist.
* Ein „bester fester Weg“ als dritter Fahrer, Regler für Abrutschen und Sturzkosten, Netze und andere Lernverfahren.
* Neuplanen nach dem verschachtelten CVaR: siehe [Zeitkonsistenz](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/).
* Andere Wege zur Vorsicht: [SARSA gegen Q-Learning](https://sebastianhanisch-sarsa-demo.streamlit.app/) (aus dem Ausprobieren beim Lernen), [Strafe oder Grenze?](https://sebastianhanisch-strafe-oder-grenze-demo.streamlit.app/) (über eine Strafe).

## Quellen

* N. Bäuerle, J. Ott: *Markov Decision Processes with Average-Value-at-Risk Criteria*, 2011 (Autorenfassung). Erweiterter Zustand; Sätze für endlichen Horizont und für Abzinsung unter 1.
* S. H. Lim, I. Malik: *Distributional Reinforcement Learning for Risk-Sensitive Policies*, NeurIPS 2022. Proposition 1: Die Wahl je Schritt läuft im Allgemeinen weder auf das CVaR der ganzen Fahrt noch auf das verschachtelte CVaR hinaus, auch wenn die beste Politik stationär ist (in Teilen gelesen).
* J. L. Hau, E. Delage, M. Ghavamzadeh, M. Petrik: *On Dynamic Programming Decompositions of Static Risk Measures in Markov Decision Processes*, NeurIPS 2023 (in Teilen gelesen).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

146 Tests:

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
