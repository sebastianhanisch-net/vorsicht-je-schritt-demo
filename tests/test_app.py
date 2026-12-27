"""End-to-end mit Streamlits AppTest: Start, jedes Preset, jeder Button, Regler an den Enden, Permalink, Lernlauf und PDF erst auf Klick."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import vjs_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(query=None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    if query:
        for k, v in query.items():
            at.query_params[k] = v
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _kern(at) -> tuple[str, str]:
    """Art und Text des Verdikts der Kernfrage (das erste Verdikt nach der Kernfragen-Überschrift)."""
    for art, elemente in (("warning", at.warning), ("info", at.info), ("success", at.success), ("error", at.error)):
        for e in elemente:
            if e.value.startswith(("**Nicht unbedingt.**", "**Nicht ganz.**", "**Praktisch gleich**")):
                return art, e.value
    raise AssertionError("kein Verdikt der Kernfrage")


def test_app_loads_with_the_default_verdict():
    at = _fresh_app()
    art, text = _kern(at)
    assert art == "warning" and text.startswith("**Nicht unbedingt.**") and "−22,05" in text and "−11,95" in text
    assert not at.error
    werte = [m.value for m in at.metric]
    assert werte[:2] == ["−22,05", "−11,95"]


@pytest.mark.parametrize("name,art,anfang", [
    ("Sprung in den Abgrund", "warning", "**Nicht unbedingt.**"),
    ("Kleiner Unterschied", "info", "**Nicht ganz.**"),
    ("Nur der Schnitt", "info", "**Praktisch gleich**"),
])
def test_each_preset_gives_its_expected_verdict(name, art, anfang):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    gefunden, text = _kern(at)
    assert gefunden == art and text.startswith(anfang), text


def test_alpha_half_is_practically_equal():
    at = _fresh_app()
    at.select_slider(key="alpha_wahl").set_value(0.5).run()
    assert _kern(at)[1].startswith("**Praktisch gleich** bei α = 0,5")


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert len(labels) >= 6
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("alpha", C.ALPHAS)
def test_every_alpha_step_runs(alpha):
    at = _fresh_app()
    at.select_slider(key="alpha_wahl").set_value(alpha).run()
    assert not at.exception and not at.error


@pytest.mark.parametrize("fahrten", C.FAHRTEN)
@pytest.mark.parametrize("seed", [0, C.SEED_MAX])
def test_sliders_at_their_ends_with_learning(fahrten, seed):
    at = _fresh_app()
    at.number_input(key="seed_input").set_value(seed).run()
    at.select_slider(key="fahrten_wahl").set_value(fahrten).run()
    at.button(key="lern_knopf").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    texte = [e.value for e in list(at.warning) + list(at.info)]
    assert any("lernende Roboter" in t or "gelernte Politik" in t for t in texte), texte


def test_learning_runs_only_on_click_and_shows_the_jump_at_the_default():
    at = _fresh_app()
    assert any("erst auf Knopfdruck" in i.value for i in at.info)
    at.button(key="lern_knopf").click().run()
    assert any("springt auch der lernende Roboter" in w.value for w in at.warning), [w.value for w in at.warning]
    at.select_slider(key="alpha_wahl").set_value(0.25).run()
    assert any("erst auf Knopfdruck" in i.value for i in at.info)       # anderes α: der alte Lauf wird nicht weiter gezeigt


def test_permalink_sets_the_sliders():
    at = _fresh_app({"a": "0.25", "n": "3000", "seed": "9"})
    assert at.select_slider(key="alpha_wahl").value == 0.25
    assert at.select_slider(key="fahrten_wahl").value == 3000
    assert at.number_input(key="seed_input").value == 9
    assert _kern(at)[1].startswith("**Nicht ganz.**")


def test_permalink_with_unusable_values_falls_back_to_the_defaults():
    at = _fresh_app({"a": "abc", "n": "-4", "seed": "1e99"})
    assert at.select_slider(key="alpha_wahl").value == C.DEFAULT_ALPHA
    assert at.select_slider(key="fahrten_wahl").value == C.FAHRTEN[0]
    assert at.number_input(key="seed_input").value == C.DEFAULT_SEED


def test_pdf_is_built_only_on_click():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert at.get("download_button")


def test_pdf_bytes_are_a_pdf():
    from vjs_pdf_export import bericht

    daten = bericht("Titel", [("alpha", "0,05"), ("Weg", "↑ → −1")], ["**Fett** bis α"])
    assert daten.startswith(b"%PDF") and len(daten) > 500
