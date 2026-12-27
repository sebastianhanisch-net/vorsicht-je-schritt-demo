"""Presets: Vollständigkeit, gültige Werte, Standard-Preset gleich Standardeinstellung; Werte aus der Adresszeile werden begrenzt."""

import vjs_constants as C
import vjs_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed_steps():
    for preset in C.PRESETS.values():
        assert preset["alpha"] in C.ALPHAS and preset["fahrten"] in C.FAHRTEN and 0 <= preset["seed"] <= C.SEED_MAX


def test_the_first_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS.values()))
    assert erstes == {"alpha": C.DEFAULT_ALPHA, "fahrten": C.DEFAULT_FAHRTEN, "seed": C.DEFAULT_SEED}


def test_presets_of_the_plan():
    assert list(C.PRESETS) == ["Sprung in den Abgrund", "Kleiner Unterschied", "Nur der Schnitt"]
    assert [p["alpha"] for p in C.PRESETS.values()] == [0.05, 0.25, 1.0]


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_values_are_snapped_or_bounded():
    spec = P.SETTING_SPECS["alpha_wahl"]
    assert P.begrenze(spec, "0.3") == 0.25 and P.begrenze(spec, "7") == 1.0 and P.begrenze(spec, "-1") == 0.05
    for unbrauchbar in ("x", "nan", "inf", ""):
        assert P.begrenze(spec, unbrauchbar) is None
    fahrten = P.SETTING_SPECS["fahrten_wahl"]
    assert P.begrenze(fahrten, "2500") == 3000 and P.begrenze(fahrten, "0") == 1000 and P.begrenze(fahrten, "abc") is None
    seed = P.SETTING_SPECS["seed_input"]
    assert P.begrenze(seed, "-5") == 0 and P.begrenze(seed, str(10**9)) == C.SEED_MAX and P.begrenze(seed, "17") == 17
