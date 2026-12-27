"""Jede Zahl der README gegen den Code der Demo; die Lernzahlen gegen `vjs_daten.json` und Stichproben davon gegen eine Neurechnung.

Die Zeilen werden aus den Ergebnissen neu gebaut und in der README gesucht: ändert sich eine Zahl, fällt es hier auf."""

from pathlib import Path

import pytest

import vjs_constants as C
import vjs_evaluation as ev
import vjs_learner as L
import vjs_optimal as O
from vjs_world import HOCH, RECHTS

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def steht(*teile):
    for t in teile:
        assert t in README, f"nicht in der README: {t!r}"


@pytest.fixture(scope="module")
def analysen():
    return {a: ev.analyse(a) for a in C.ALPHAS}


@pytest.fixture(scope="module")
def daten():
    return ev.lade_daten()


def test_tabelle_der_gerechneten_fahrer(analysen):
    for alpha, a in analysen.items():
        steht(f"| {ev.alpha_text(alpha)} | {ev.komma(a.je.wert)} | {ev.komma(a.ins.wert)} | {ev.komma(a.je.schnitt)} | {ev.komma(a.ins.schnitt)} | "
              f"{ev.prozent(a.je.sturz, 1)} / {ev.prozent(a.ins.sturz, 1)} |")


def test_sprung_und_startsicht(analysen):
    a = analysen[0.05]
    assert a.start_aktion == RECHTS and ev.springt(a.je.politik)
    assert len({round(a.start_sicht[i], 2) for i in (0, 1, 2)}) == 1
    steht(f"{ev.komma(a.start_sicht[0])} für hoch, runter und links, {ev.komma(a.start_sicht[3])} für den Sprung")
    assert all(not ev.springt(analysen[x].je.politik) for x in (0.25, 0.5, 1.0))
    assert all(analysen[x].start_aktion == HOCH for x in (0.25, 0.5, 1.0))


def test_gedaechtnis_nur_bei_005_in_zwei_feldern(analysen):
    a = analysen[0.05]
    w = a.welt
    mit = {w.zellen[i]: f.phasen for i, f in enumerate(a.ins.felder) if f.gedaechtnis}
    assert mit == {(0, 2): ((2, HOCH), (3, RECHTS)), (1, 1): ((5, HOCH), (6, RECHTS))}
    steht("bis 2 Kosten hoch, ab 3 nach rechts", "bis 5 Kosten hoch, ab 6 nach rechts")
    for alpha in (0.25, 0.5, 1.0):
        assert not [f for f in analysen[alpha].ins.felder if f.gedaechtnis]
    assert not [f for x in analysen.values() for f in x.je.felder if f.gedaechtnis]


def test_ohne_besuchsgrenze_wechselt_erst_kurz_vor_der_kostengrenze(analysen):
    """Weitere Wechsel ohne die Grenze 10^-6 beginnen erst bei 229 bisherigen Kosten (README)."""
    kleinster = None
    for alpha, a in analysen.items():
        for voll, gezeigt in zip(O.felder(a.welt, a.ins.politik, besuch_min=1e-300), a.ins.felder):
            bekannt = {k for k, _ in gezeigt.phasen}
            for k, _ in voll.phasen[1:]:
                if k not in bekannt:
                    kleinster = k if kleinster is None else min(kleinster, k)
    assert kleinster == 229
    steht("erst ab 229 bisherigen Kosten")


def test_vorsicht_kostet_im_schnitt_und_alpha_eins_ist_gleich(analysen):
    a = analysen[0.05]
    steht(f"im Schnitt {ev.komma(a.ins.schnitt)} statt {ev.komma(a.bester_schnitt)}")
    b = analysen[0.5]
    assert 0 < b.ins.wert - b.je.wert < C.GLEICH_SCHWELLE
    steht(f"Abstand {ev.komma(b.ins.wert - b.je.wert, 3)}, unter der Schwelle {ev.komma(C.GLEICH_SCHWELLE)}")
    assert analysen[1.0].ins.wert == pytest.approx(analysen[1.0].je.wert, abs=1e-9)


def test_mini_beispiel_der_readme():
    h = ev.handbeispiel()
    k = ev.komma
    steht(f"({k(h['x_sicher'][0], 0)} gegen {k(h['x_wagen'][0], 0)})", f"{k(h['ganz_wagen'][0], 0)} gegen {k(h['ganz_sicher'][0], 0)}",
          f"({k(h['ganz_wagen'][1], 1)} gegen {k(h['ganz_sicher'][1], 1)})")


# ------------------------------------------------------------------ der lernende Fahrer

def test_messreihe_ist_vollstaendig(daten):
    assert daten["meta"] == {"zufalls_seed": C.SEED_MESSUNG, "laeufe": C.LAEUFE, "klassen": C.KLASSEN, "eps": C.EPS}
    schluessel = {ev.schluessel(a, C.SCHRITT) for a in C.ALPHAS} | {ev.schluessel(0.05, C.ZWEITE_SCHRITTWEITE)}
    assert set(daten["laeufe"]) == schluessel
    for z in daten["laeufe"].values():
        for n in C.FAHRTEN:
            assert {len(z[str(n)][f]) for f in ("start", "offen", "wert")} == {C.LAEUFE}


def test_tabelle_des_lernenden_fahrers(daten):
    for alpha in C.ALPHAS:
        for n in C.FAHRTEN:
            m = ev.messung(daten, alpha, n)
            steht(f"| {ev.alpha_text(alpha)} | {ev.ganz(n)} | {ev.prozent(m['sprung'])} | {ev.prozent(m['nie_an'])} | {ev.komma(m['median'])} | "
                  f"{ev.komma(m['q10'])} bis {ev.komma(m['q90'])} |")


def test_zweite_schrittweite(daten):
    s = [ev.messung(daten, 0.05, n, C.ZWEITE_SCHRITTWEITE)["sprung"] for n in C.FAHRTEN]
    steht(f"nach 1 000 Fahrten {ev.prozent(s[0])}, nach 3 000 {ev.prozent(s[1])}, nach 10 000 {ev.prozent(s[2])}")


def test_sprung_nach_zehntausend_fahrten(daten):
    """Die Kernaussage: Bei α = 0,05 springt der lernende Fahrer nach 10 000 Fahrten in fast allen Läufen, bei beiden Schrittweiten; bei höheren α nie."""
    assert ev.messung(daten, 0.05, 10000)["sprung"] >= 0.9
    assert ev.messung(daten, 0.05, 10000, C.ZWEITE_SCHRITTWEITE)["sprung"] >= 0.9
    for alpha in (0.25, 0.5, 1.0):
        assert ev.messung(daten, alpha, 10000)["sprung"] == 0.0


def test_nicht_ankommen_und_mehr_fahrten(daten):
    a1000, a10000 = ev.messung(daten, 0.05, 1000), ev.messung(daten, 0.05, 10000)
    eins = ev.messung(daten, 1.0, 1000)
    steht(f"nach 1 000 Fahrten in {ev.prozent(a1000['sprung'])} der Läufe, nach 10 000 in {ev.prozent(a10000['sprung'])}")
    steht(f"Median {ev.komma(a1000['median'])} nach 1 000 Fahrten, {ev.komma(a10000['median'])} nach 10 000")
    steht(f"bei α = 0,05 in {ev.prozent(a1000['nie_an'])} der Läufe nicht an, bei α = 1 in {ev.prozent(eins['nie_an'])}")
    assert a10000["median"] < a1000["median"]
    assert 0 < ev.messung(daten, 0.25, 1000)["nie_an"] <= 0.05


def test_median_bei_halb_bleibt_unter_dem_gerechneten_fahrer(daten, analysen):
    for n in C.FAHRTEN:
        m = ev.messung(daten, 0.5, n)
        assert m["median"] < analysen[0.5].je.wert - 0.05
        steht(f"bleibt der Median bei {ev.komma(m['median'])}, der gerechnete Fahrer „je Schritt“ kommt auf {ev.komma(analysen[0.5].je.wert)}")


@pytest.mark.parametrize("alpha,schritt", [(0.05, C.SCHRITT), (0.25, C.SCHRITT), (0.5, C.SCHRITT), (1.0, C.SCHRITT), (0.05, C.ZWEITE_SCHRITTWEITE)])
def test_messreihe_neu_gerechnet(daten, alpha, schritt):
    """Stichprobe: Lauf 0 und 1 neu lernen (das ganze Nachrechnen ist `tools/vjs_erzeugen.py --check`): Aktion am Start exakt, Werte bis auf Rundung."""
    w = ev.Welt()
    for lauf in (0, 1):
        staende = L.lerne(w, alpha, C.SEED_MESSUNG, C.FAHRTEN, lauf=lauf, schritt=schritt)
        for n, politik in staende.items():
            z = daten["laeufe"][ev.schluessel(alpha, schritt)][str(n)]
            wert, _, _, D = O.bewerte(w, politik, alpha)
            assert int(politik[w.start]) == z["start"][lauf]
            assert wert == pytest.approx(z["wert"][lauf], abs=1e-3)
            assert ev.offen(w, D) == pytest.approx(z["offen"][lauf], abs=1e-5)


def test_readme_hat_keine_offenen_platzhalter():
    assert "PLATZHALTER" not in README and "TODO" not in README
