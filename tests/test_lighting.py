"""Regression tests for prompt-aware subject and environment lighting controls."""
import itertools
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lib_lewd_anatomy import concepts as K  # noqa: E402

TABLE = K.load_table()
BY = K.slider_by_key(TABLE)
LIGHTING_KEYS = [s["key"] for s in TABLE["sliders"] if s.get("phase") == "lighting"]


def test_lighting_tab_has_nine_controls_and_two_separate_domains():
    assert len(LIGHTING_KEYS) == 9
    subject = {"lighting-direction", "lighting-softness", "shadow-depth", "rim-light", "subject-light-temperature"}
    environment = {"ambient-illumination", "environment-contrast", "color-temperature", "background-shadow"}
    assert subject | environment == set(LIGHTING_KEYS)
    assert not subject & environment
    assert all(BY[k].get("phase") == "lighting" for k in LIGHTING_KEYS)


def test_lighting_concepts_have_domain_specific_attention_anchors():
    for key in LIGHTING_KEYS:
        slider = BY[key]
        words = slider.get("mask_words") or []
        assert words, key
        profile_tables = K.profile_concepts(TABLE, slider, "realistic")
        for level, raw in profile_tables.items():
            for entry in K.entries(raw):
                text = entry["text"]
                assert not re.search(r"\b(window|lamp|lantern|candle|spotlight fixture)\b", text, re.I), (key, level, text)
                assert any(re.search(r"\b" + re.escape(w) + r"\b", text, re.I) for w in words), (key, level, text, words)


def test_lighting_controls_plan_in_all_profiles_without_global_scope():
    for key in LIGHTING_KEYS:
        assert BY[key].get("scope") != "global", key
        lo, hi = K.slider_range(BY[key])
        edge_values = (hi,) if lo == 0 else (lo, hi)
        for value in edge_values:
            for profile in ("realistic", "anime", "stylized"):
                settings = {**K.DEFAULTS, "enabled": True, "sliders": {key: value}, "max_concepts": 0, "_no_lock": True}
                plan = K.plan(settings, TABLE, profile, "adult character, indoor portrait, visible background")
                assert any(c.slider == key and c.scale > 0 for c in plan.concepts), (key, value, profile)


def test_direct_lighting_dropdowns_do_not_add_opposite_category_pushes():
    for key, value in (("lighting-direction", 2), ("subject-light-temperature", 1), ("color-temperature", -1), ("camera-angle", 2), ("posture", 4)):
        settings = {**K.DEFAULTS, "enabled": True, "sliders": {key: value}, "max_concepts": 0, "_no_lock": True}
        plan = K.plan(settings, TABLE, "realistic", "adult character, indoor portrait")
        selected = [c for c in plan.concepts if c.slider == key]
        assert len(selected) == 1 and selected[0].sign > 0
        assert selected[0].role == "toward"


def test_lighting_runs_over_the_whole_range_even_without_staggering():
    """A late-only window (0.55-1.0 of the range) had no visible effect on a GPU test: light and
    shade over large areas are settled by mid-schedule. Lighting now spans the range."""
    settings = {**K.DEFAULTS, "start": 0.1, "end": 0.7, "staggered": False,
                "sliders": {"pose-energy": 1, "lighting-direction": 1}, "max_concepts": 0, "_no_lock": True}
    plan = K.plan(settings, TABLE, "realistic", "adult character")
    windows = {c.slider: w for c, w in zip(plan.concepts, K.windows(plan.concepts, settings, TABLE))}
    assert windows["pose-energy"] == tuple(TABLE["phases"]["pose"])
    assert windows["lighting-direction"][0] == settings["start"]
    assert abs(windows["lighting-direction"][1] - settings["end"]) < 1e-9


def test_lighting_edits_are_dense():
    for key in LIGHTING_KEYS:
        assert BY[key]["locality"] == 0.5, key
    settings = {**K.DEFAULTS, "sliders": {"ambient-illumination": 2}, "max_concepts": 0, "_no_lock": True}
    plan = K.plan(settings, TABLE, "realistic", "adult character")
    assert set(K.localities(plan.concepts, TABLE, 0.9)) == {0.5}


def test_lighting_presets_are_focused_valid_and_distinct():
    data = json.loads((ROOT / "data" / "lighting_presets.json").read_text(encoding="utf-8"))
    assert data["scope"] == LIGHTING_KEYS
    variants = []
    names = []
    for group in data["presets"]:
        assert len(group["variants"]) == 3
        for variant in group["variants"]:
            names.append(variant["name"])
            values = variant["sliders"]
            assert 4 <= sum(value != 0 for value in values.values()) <= 8, (group["name"], variant["name"], values)
            assert set(values) == set(LIGHTING_KEYS)
            for key, value in values.items():
                lo, hi = K.slider_range(BY[key])
                assert lo <= value <= hi, (variant["name"], key, value)
            for profile in ("realistic", "anime", "stylized"):
                settings = {**K.DEFAULTS, "enabled": True, "sliders": values, "max_concepts": 0, "_no_lock": True}
                plan = K.plan(settings, TABLE, profile, "adult character, indoor portrait, visible background")
                assert not [n for n in plan.notes if n.startswith("⚠")], (variant["name"], profile, plan.notes)
                assert len(plan.concepts) == 2, (variant["name"], profile, [c.slider for c in plan.concepts])
                assert K.peak_active(plan.concepts, settings, TABLE) == 2
            variants.append(tuple(values.get(k, 0) for k in data["scope"]))
    assert len(names) == len(set(names))
    assert len(variants) == 15
    assert len(variants) == len(set(variants))
    for a, b in itertools.combinations(variants, 2):
        assert sum(x != y for x, y in zip(a, b)) >= 2


def test_pose_presets_are_curated_for_compositional_difference():
    data = json.loads((ROOT / "data" / "pose_presets.json").read_text(encoding="utf-8"))
    assert sum(len(p["variants"]) for p in data["presets"]) == 30
    values = [v["sliders"] for p in data["presets"] for v in p["variants"]]
    scope = data["scope"]
    # Every pair differs across at least three pose/camera controls, not a one-slider relabel.
    for a, b in itertools.combinations(values, 2):
        assert sum(a.get(k, 0) != b.get(k, 0) for k in scope) >= 3


def test_lighting_ui_tab_and_preset_file_are_registered():
    import ast
    src = (ROOT / "scripts" / "lewd_anatomy.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "TABS" for t in n.targets))
    tabs = ast.literal_eval(node.value)
    all_keys = [k for _, sections in tabs for _, keys in sections for k in keys]
    assert len(all_keys) == len(set(all_keys))
    assert sorted(all_keys) == sorted(s["key"] for s in TABLE["sliders"])
    lighting_tab = next(sections for title, sections in tabs if title == "Lighting & Atmosphere")
    assert {k for _, keys in lighting_tab for k in keys} == set(LIGHTING_KEYS)
    assert 'LIGHTING_PRESETS = _load_presets("lighting_presets.json")' in src
