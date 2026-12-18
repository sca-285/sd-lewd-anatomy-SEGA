"""Lewd Anatomy · SEGA Semantic Guidance: body proportion sliders for Forge,
reForge and Forge Classic (Neo). The prompt is never edited."""

import html
import os
import re
import sys

import gradio as gr

from modules import script_callbacks, scripts, shared

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

from lib_lewd_anatomy import concepts as K  # noqa: E402
from lib_lewd_anatomy import engine  # noqa: E402

try:
    from modules.ui_components import InputAccordion
except Exception:
    InputAccordion = None

try:
    GRADIO4 = int(str(gr.__version__).split(".")[0]) >= 4
except Exception:
    GRADIO4 = False

INFOTEXT_KEY = "Lewd Anatomy"
LEGACY_INFOTEXT_KEYS = ("Physique", "Body Sliders")     # earlier names; still pasted back
LABEL = "Lewd Anatomy · SEGA Semantic Guidance"
TOP_KEYS = ("enabled", "profile", "control", "options", "strength", "start", "end",
            "baseline", "attn_area", "max_concepts", "rescale", "isolate")

# on / off settings, shown as one row of toggles: (label, settings key)
OPTIONS = (("Protect face", "protect_face"), ("Concept mask", "attn_mask"), ("Allow exaggerated", "allow"),
           ("Hires fix", "hires"))
OPTION_KEYS = {label: key for label, key in OPTIONS}


def options_value(settings: dict) -> list:
    return [label for label, key in OPTIONS if settings.get(key, K.DEFAULTS.get(key))]

# slider tabs; a slider added to data/concepts.json and not listed here goes to the last tab
# Tabs in the order the layers run (see the Guide): the composition first, then shapes, then
# details; inside a tab, shape sliders before detail sliders.
TABS = (
    ("Pose", (
        ("Pose direction", ("pose-energy", "pose-style", "posture")),
        ("Camera", ("camera-shot", "camera-height", "camera-angle", "camera-roll", "head-turn")),
    )),
    ("Lighting & Atmosphere", (
        ("Subject lighting", ("lighting-direction", "lighting-softness", "shadow-depth", "rim-light", "subject-light-temperature")),
        ("Environment lighting", ("ambient-illumination", "environment-contrast", "color-temperature", "background-shadow")),
    )),
    ("Body", (
        ("Body frame", ("masc-fem", "shoulders", "waist", "hips", "thighs", "butt")),
        ("Correction", ("anatomy-fix",)),
        ("Anatomical details", ("nipples", "anus")),
    )),
    ("Muscle", (
        ("Overall build", ("muscle", "body-fat", "belly")),
        ("Upper body", ("pectorals", "lats", "biceps")),
        ("Core & back", ("abs", "v-line", "back")),
    )),
    ("Female", (
        ("Breasts", ("breasts", "breast-shape")),
        ("Vulva", ("vulva", "vulva-puffy", "vulva-texture")),
    )),
    ("Male", (
        ("Anatomy", ("penis", "penis-girth", "testicles")),
        ("Surface details", ("penis-veins", "scrotum", "foreskin")),
    )),
    ("Skin", (
        ("Skin tone & texture", ("skin-tone", "skin-realism")),
        ("Pigmentation", ("nipple-color",)),
        ("Surface details", ("flush", "sweat", "cellulite")),
    )),
    ("Arousal", (
        ("Arousal response", ("erection", "nipple-state")),
        ("Wetness & fluids", ("vulva-wetness", "penis-wetness", "anus-wetness", "cum")),
    )),
    ("Hair & marks", (
        ("Hair", ("facial-hair", "body-hair", "armpit-hair", "pubic-hair", "limb-hair")),
        ("Skin marks", ("scars", "stretch-marks", "moles", "birthmarks", "freckles", "wrinkles")),
    )),
)

GUIDE = """
**Body preset** · fills its body/anatomy scope for the chosen Profile and adjusts *Mask area* and *Anti-burn* to match. It does not change *Max concepts*; the status line shows the estimated cost so you can choose the speed / freshness trade-off yourself. It leaves Pose, Arousal, Anus, Skin tone, Nipple & areola tone, Flush, Sweat and Anatomy fix alone. Hair and skin-mark variants are included where named.

**Sliders** · 0 = off · − smaller than the prompt would give · + larger. Don't also write that size in the prompt.

**Pose** · *Pose energy*: how much the body moves · *Pose style*: − powerful or confident · + graceful or sensual, expressed through body position and hand placement rather than costume or character styling. Variants follow the detected scene gender; mixed-gender scenes use the neutral set. A different variant is selected per image seed. Both controls use body-part attention masks to keep their edits closer to the torso and limbs. *Posture*: standing, leaning, sitting, kneeling, lying, side-lying, supine, prone, reclining, all-fours or one-knee · *Camera shot*: close-up to wide shot · *Camera height*: elevation · *Viewpoint*: front, three-quarter, side, over-shoulder or from-behind · *Camera roll*: optional Dutch tilt · *Head turn*: gaze and head direction. Exact poses: prompt or ControlNet OpenPose.

**Lighting & Atmosphere** · subject controls (direction, softness, shadow depth, rim light and subject-light temperature) use face/body/hair attention; environment controls (ambient illumination, contrast, color temperature and background shadows) use background/surroundings attention. This is prompt-aware steering, not physical relighting or segmentation. Background edits work best when the prompt describes a setting; no exact subject/background boundary or new light source is guaranteed.

**Tabs run left to right** · Pose → Lighting & Atmosphere → Body → Muscle → Female → Male → Skin → Arousal → Hair & marks. Sections keep related controls together; shape controls come before details where applicable.

**Start with the defaults.** Too weak → raise *Strength*. Size still exaggerated → lower CFG (4 – 6 on SDXL).

**Profile** must match the checkpoint: Realistic (photo), Stylized (2.5D / 3D / cartoon in sentences), Anime (Pony, Illustrious, NoobAI and their merges: tags). Auto reads the checkpoint name.

**Control mode** · *Balanced* (× 1.0) keeps aligned edits working together · *Prompt* (× 0.7) uses Perp-Neg to remove the part of each edit already pushed by the prompt · *Sliders* (× 1.3) gives slider edits more weight without Perp-Neg.

**Who filters** · each slider starts with its own target (Everyone, Women or Men). Per-slider overrides are grouped in a collapsed *Who filters* section at the bottom of each tab, so they stay out of the way until needed.

**Protect face** · body sliders leave the whole face alone. Subject-lighting controls allow lighting changes across facial planes while keeping core facial features protected. Pose energy, Pose style, Posture, Camera shot, Camera height and Camera roll do too. Viewpoint and Head turn are not protected because they need to redraw the face from a new view or gaze. This reduces face changes, not all of them. Facial hair, Skin realism, Cum, the marks and Wrinkles keep off only eyes, eyebrows, nose and lips; Skin tone keeps off the face core. Same face in every image: IP-Adapter FaceID / PuLID.

**Other options** · *Concept mask*: each edit on its own body part · *Allow exaggerated*: no size cap on + steps · *Hires fix*: sliders in the hires pass too (never Pose).

**Range** · where in the steps the sliders act. Face drifts → start later (0.15 – 0.20).

**Overlap & synergy** · related controls are fused into shared descriptions (Pose: body mechanics / framing / viewpoint; Lighting: subject / environment; anatomy: matching body parts). Their texts cooperate in one prediction, with a small bounded synergy boost. Opposing edits balance naturally; aligned edits reinforce within a per-pixel safety budget. The warning appears only when measured overlap is actually being cut, not just because many sliders are on.

**Nudity lock** · automatic: *nude* / *naked* with no partial nudity, garment or clothed person pushes clothes away.

**Anatomy fix** · only pushes away from extra fingers, limbs, nipples, genitals. **Wetness & fluids** · Realistic uses restrained surface moisture, localized droplets or lubrication instead of defaulting to a glossy or dripping look. **Cum** follows the location described in the prompt (face and hair too when named); it cannot infer a precise location that the prompt does not give. Sweat stays in Skin.

**Advanced** · *Baseline*: Prompt keeps scene and clothes, Negative is classic SEGA (CFG > 1) · *Mask area*: how much one edit may touch · *Max concepts*: above it they take turns (softer) · *Anti-burn*: 0.5 – 0.7 for CFG 8 – 12 · *Keep apart*: words of one person in a couple, so hair colour or size does not leak.

Full guide: `docs/DETAILS.md`.
"""

def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)


def guide_html() -> str:
    """GUIDE (a little Markdown: paragraphs, **bold**, *italic*, `code`) as a <details> pop-over."""
    paras = [p.strip() for p in GUIDE.strip().split("\n\n") if p.strip()]
    body = "".join(f"<p>{_inline(' '.join(p.split()))}</p>" for p in paras)
    return f'<details class="bs-guide-pop"><summary>Guide</summary><div class="bs-guide-body">{body}</div></details>'


TABLE = K.load_table()
SLIDERS = K.sliders(TABLE)          # the UI is built from the table as it is at startup
BY_KEY = K.slider_by_key(TABLE)


def _load_presets(filename="presets.json"):
    import json
    try:
        with open(os.path.join(EXT_ROOT, "data", filename), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return [], {}
    scope = [k for k in data.get("scope", []) if k in BY_KEY]
    return scope, {p["name"]: p for p in data.get("presets", [])}


PRESET_SCOPE, PRESETS = _load_presets("presets.json")
POSE_PRESET_SCOPE, POSE_PRESETS = _load_presets("pose_presets.json")
LIGHTING_PRESET_SCOPE, LIGHTING_PRESETS = _load_presets("lighting_presets.json")
NO_PRESET = "None"


def _ui_default(key):
    return "Prompt default" if BY_KEY[key].get("ui") == "dropdown" else 0


def _ui_value(key, value):
    """Present a numeric internal value in the component chosen by the slider metadata."""
    slider = BY_KEY[key]
    if slider.get("ui") == "dropdown":
        return K.level_name(slider, value) or "Prompt default"
    return value


def _ui_values(scope, values):
    return [_ui_value(key, value) for key, value in zip(scope, values)]


def preset_values(name, variant=None, profile="realistic", presets=None, scope=None) -> list:
    """Slider values (in scope order) for a preset, variant and profile, or None to leave
    them. The preset's per-profile overrides apply; a slider off on that profile stays 0."""
    presets = PRESETS if presets is None else presets
    scope = PRESET_SCOPE if scope is None else scope
    p = presets.get(name)
    if not p:
        return None
    v = next((v for v in p["variants"] if v["name"] == variant), p["variants"][0])
    values = {**v["sliders"], **((p.get("profiles") or {}).get(profile) or {})}
    out = []
    for key in scope:
        s = BY_KEY[key]
        lo, hi = K.slider_range(s)
        value = max(lo, min(hi, int(values.get(key, 0) or 0)))
        out.append(value if value and K.profile_concepts(TABLE, s, profile) else 0)
    return out


BIG_PARTS = ("shoulders", "waist", "hips", "thighs", "butt", "lats", "back", "belly")


def preset_settings(values: list, profile: str, prompt: str = "", cfg=None) -> tuple:
    """(Mask area, Anti-burn) a body preset may tune without hiding compute changes.

    Max concepts remains the user's choice: silently raising it to every concept in a preset
    made complex presets unexpectedly expensive. The status line reports estimated passes so
    users can raise the limit deliberately when they prefer fresher edits over speed.
    """
    sliders = {k: v for k, v in zip(PRESET_SCOPE, values) if v}
    big = sum(1 for k in BIG_PARTS if sliders.get(k))
    area = round(min(0.35, 0.2 + 0.03 * big), 2)
    rescale = None
    if cfg is not None:
        cfg = float(cfg)
        rescale = 0.0 if cfg <= 7.5 else 0.3 if cfg <= 8.5 else 0.5 if cfg <= 10.5 else 0.7
        if rescale and len(sliders) >= 7:
            rescale = min(0.7, rescale + 0.1)
    return area, rescale


def _panel_profile(choice) -> str:
    return K.resolve_profile(choice or "Auto", _checkpoint_name(), TABLE)

script_callbacks.on_cfg_denoiser(engine.on_cfg_denoiser)

PROMPTS = {}                        # elem_id -> prompt textbox, for the status line


def _remember_prompt(component, **kwargs):
    eid = kwargs.get("elem_id")
    if eid in ("txt2img_prompt", "img2img_prompt", "txt2img_cfg_scale", "img2img_cfg_scale"):
        PROMPTS[eid] = component


script_callbacks.on_after_component(_remember_prompt)


def _make(cls, *args, **kwargs):
    """Gradio 3.41 to 6: drop layout keywords an older component does not take."""
    try:
        return cls(*args, **kwargs)
    except TypeError:
        for k in ("scale", "min_width", "info", "show_label", "overflow_behavior"):
            kwargs.pop(k, None)
        return cls(*args, **kwargs)


def _no_ui_config(*components):
    """Keep these out of the WebUI's ui-config.json.

    The WebUI saves every slider's minimum / maximum / value there on the first
    start and forces them back on every later start. The first versions of
    these sliders went 0..N; ui-config kept minimum = 0, which is why the new
    -2..+2 sliders could not be moved below 0. Not saving them fixes that for
    good, whatever the table says later.
    """
    for c in components:
        try:
            c.do_not_save_to_config = True
        except Exception:
            pass


# --------------------------------------------------------------------- args <-> settings

def arg_layout():
    """(kind, key) for every UI argument, in the order process() receives them."""
    layout = [("top", k) for k in TOP_KEYS]
    for s in SLIDERS:
        layout.append(("slider", s["key"]))
        if s.get("who"):
            layout.append(("who", s["key"]))
    return layout


LAYOUT = arg_layout()


def from_args(args) -> dict:
    out = {**K.DEFAULTS, "sliders": {}, "who": {}}
    for (kind, key), value in zip(LAYOUT, args):
        if kind == "top" and key == "options":
            if isinstance(value, (list, tuple, set)):
                chosen = set(value)
            elif isinstance(value, str):                     # an API caller sending one label
                chosen = {value}
            else:                                            # anything else: keep the defaults
                chosen = set(options_value(K.DEFAULTS))
            for label, opt in OPTIONS:
                out[opt] = label in chosen
        elif kind == "top":
            out[key] = value
        elif kind == "slider":
            if BY_KEY[key].get("ui") == "dropdown":
                resolved = K.level_value(BY_KEY[key], value)
                out["sliders"][key] = 0 if resolved is None else resolved
            else:
                out["sliders"][key] = value
        else:
            out["who"][key] = value
    return out


def _checkpoint_name():
    try:
        return str(shared.opts.sd_model_checkpoint or "")
    except Exception:
        return ""


def status(prompt, *args):
    s = from_args(args)
    table = K.load_table()
    profile = K.resolve_profile(s["profile"], _checkpoint_name(), table)
    detected = f"{profile}" + (" (auto)" if (s["profile"] or "Auto") == "Auto" else "")
    if not s["enabled"]:
        return f"Off · {detected}"
    plan = K.plan(s, table, profile, prompt or "")
    bits = []
    for slider in table["sliders"]:
        value = K.slider_step(slider, (s["sliders"] or {}).get(slider["key"], 0))
        name = K.level_name(slider, value)
        if name:
            bits.append(f"{slider['label']} {value:+d} {name}")
    lines = []
    if not plan.concepts:
        lines.append(f"Neutral · {detected}")
    else:
        passes = K.passes_per_step(plan.concepts, s, table)
        extra = K.expected_extra(plan.concepts, s, table)
        if bits:
            lines.append(" · ".join(bits))
        lines.append(f"{len(plan.concepts)} edits · {passes:.1f} passes/step · +{extra * 100:.0f} % time · "
                     f"{detected} · {K.baseline(s)}"
                     + ("" if K.control_mode(s) == "balanced" else f" · {s['control']}"))
        warn = K.time_warning(plan.concepts, s, table)
        if warn:
            lines.append(warn)
    # warnings first, then the rest; one per line
    notes = sorted(plan.notes, key=lambda n: not n.startswith("⚠"))
    return "  \n".join(lines + notes)



# --------------------------------------------------------------------- script

class LewdAnatomy(scripts.Script):
    sorting_priority = 15           # after Steer (14); the order does not matter for SEGA itself

    def title(self):
        return "Lewd Anatomy"       # also the API name (alwayson_scripts "Lewd Anatomy")

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"
        comps = {}

        def eid(key):
            return f"{tab}_lewdanatomy_{key.replace('-', '_')}"

        container = (InputAccordion(False, label=LABEL, elem_id=eid("accordion")) if InputAccordion
                     else gr.Accordion(LABEL, open=False))
        with container as acc:
            with gr.Column(elem_classes=["lewdanatomy"]):
                if InputAccordion:
                    comps[("top", "enabled")] = acc
                else:
                    comps[("top", "enabled")] = gr.Checkbox(False, label="Enable", elem_id=eid("enabled"))

                # compact grid, every control in its own column (Gradio packs neighbouring inputs
                # into one form block otherwise and leaves holes beside it):
                #   Profile | Guide | Reset all
                #   Control mode (one line)
                #   Options (one line)
                #   Strength | Range start | Range end
                #   Advanced: Baseline | Keep apart, then Mask area | Max concepts | Anti-burn
                def cell(min_width=120, scale=1, classes=None):
                    return gr.Column(min_width=min_width, scale=scale, elem_classes=["bs-cell"] + (classes or []))

                def slider(key, lo, hi, step, label):
                    comps[("top", key)] = gr.Slider(lo, hi, value=K.DEFAULTS[key], step=step, label=label,
                                                    elem_id=eid(key))

                with gr.Column(elem_classes=["bs-head"]):
                    with gr.Row(elem_classes=["bs-row"]):
                        with cell(150, 2):
                            comps[("top", "profile")] = gr.Dropdown(list(K.PROFILE_CHOICES), value="Auto",
                                                                    label="Profile", elem_id=eid("profile"))
                        with cell(110, 1, ["bs-guide-col"]):
                            # Guide over Reset, the height of the Profile box. The Guide is a plain
                            # HTML <details>: it opens and closes in the browser, no Gradio event
                            gr.HTML(guide_html(), elem_id=eid("guide"), elem_classes=["bs-guide-cell"])
                            reset_all = _make(gr.Button, "Reset sliders", elem_id=eid("reset_all"),
                                              elem_classes=["lewdanatomy-reset-all"], size="sm")
                    comps[("top", "control")] = gr.Radio(list(K.CONTROL_CHOICES), value=K.DEFAULTS["control"],
                                                         label="Control mode", elem_id=eid("control"),
                                                         elem_classes=["bs-control", "bs-line"])
                    comps[("top", "options")] = gr.CheckboxGroup(
                        [label for label, _ in OPTIONS], value=options_value(K.DEFAULTS), label="Options",
                        elem_id=eid("options"), elem_classes=["bs-options", "bs-line"])
                with gr.Row(elem_classes=["bs-row"]):
                    with cell():
                        slider("strength", 0.0, 2.0, 0.05, "Strength")
                    with cell():
                        slider("start", 0.0, 1.0, 0.01, "Range start")
                    with cell():
                        slider("end", 0.0, 1.0, 0.01, "Range end")
                gr.HTML('<div class="bs-section-title">Advanced</div>')
                with gr.Row(elem_classes=["bs-row"]):
                    with cell(140):
                        comps[("top", "baseline")] = gr.Radio(list(K.BASELINE_CHOICES), value=K.DEFAULTS["baseline"],
                                                              label="Baseline", elem_id=eid("baseline"),
                                                              elem_classes=["bs-inline"])
                    with cell(140):
                        comps[("top", "isolate")] = _make(
                            gr.Textbox, "", label="Keep apart (couples)", lines=1, max_lines=1,
                            placeholder="blonde, black hair", elem_id=eid("isolate"))
                # Locality is fixed (0.90; X/Y/Z can still sweep it): the concept mask already
                # places every edit, Mask area is the one placement knob
                with gr.Row(elem_classes=["bs-row"]):
                    with cell(120):
                        slider("attn_area", 0.05, 0.6, 0.01, "Mask area")
                    with cell(120):
                        slider("max_concepts", 1, 40, 1, "Max concepts")
                    with cell(120):
                        slider("rescale", 0.0, 1.0, 0.05, "Anti-burn")
                _no_ui_config(*(comps[("top", k)] for k in TOP_KEYS if k != "enabled"))

                resets, all_sliders, all_slider_defaults = [], [], []

                def add_slider(key):
                    s = BY_KEY.get(key)
                    if s is None:
                        return
                    lo, hi = K.slider_range(s)
                    names = K.step_names(s)
                    default_ui = _ui_default(key)
                    is_dropdown = s.get("ui") == "dropdown"
                    info = " · ".join(f"{v:+d} {names[v]}" if v else "0 off" for v in range(lo, hi + 1))
                    with gr.Group(elem_classes=["bs-card"]):
                        with gr.Row(elem_classes=["bs-card-head"]):
                            if is_dropdown:
                                options = ["Prompt default"] + [names[v] for v in range(lo, 0)] + [names[v] for v in range(1, hi + 1)]
                                choices = [(name if name == "Prompt default" else name.capitalize(), name)
                                           for name in options]
                                slider = _make(gr.Dropdown, choices=choices, value=default_ui, label=s["label"],
                                               elem_id=eid(s["key"]), scale=5, elem_classes=["bs-slider"])
                            else:
                                slider = _make(gr.Slider, lo, hi, value=0, step=1, label=s["label"],
                                               elem_id=eid(s["key"]), scale=5, elem_classes=["bs-slider"])
                            comps[("slider", s["key"])] = slider
                            all_sliders.append(slider)
                            all_slider_defaults.append(default_ui)
                            _no_ui_config(slider)
                            if not GRADIO4 or is_dropdown:  # dropdowns have no built-in reset control
                                reset = _make(gr.Button, "↺", elem_id=eid(f"{s['key']}_reset"),
                                              elem_classes=["lewdanatomy-reset"], scale=0, min_width=32)
                                resets.append((reset, slider, default_ui))
                        if not is_dropdown:
                            gr.Markdown(info, elem_classes=["bs-legend"])
                        else:
                            gr.Markdown("Prompt default, or choose one discrete value.", elem_classes=["bs-legend"])
                        if s.get("note"):
                            gr.Markdown(s["note"], elem_classes=["bs-legend", "bs-note"])

                # Body presets fill their explicit data/presets.json scope. Pectorals and Foreskin remain
                # included even though they are displayed in different tabs / control types.
                preset_dd = preset_var = None
                if PRESETS:
                    with gr.Row(elem_classes=["bs-row"]):
                        with cell(150, 2):
                            preset_dd = gr.Dropdown([NO_PRESET] + list(PRESETS), value=NO_PRESET,
                                                    label="Body preset", elem_id=eid("preset"))
                        with cell(150, 2):
                            # a dropdown, not a radio: variant names are of any length
                            preset_var = gr.Dropdown([], value=None, label="Variant", elem_id=eid("preset_variant"))
                    _no_ui_config(preset_dd, preset_var)

                # sliders: one tab per body area
                listed = {k for _, sections in TABS for _, keys in sections for k in keys}
                tabs = [(title, [(heading, list(keys)) for heading, keys in sections])
                        for title, sections in TABS]
                extras = [s["key"] for s in SLIDERS if s["key"] not in listed]
                if extras:
                    tabs[-1][1].append(("Other", extras))
                tab_resets = []
                pose_preset_dd = pose_preset_var = None
                lighting_preset_dd = lighting_preset_var = None
                # Gradio 5+/6 hide tabs that do not fit behind a "..." menu; wrap keeps them visible.
                with _make(gr.Tabs, elem_id=eid("tabs"), elem_classes=["bs-tabs"], overflow_behavior="wrap"):
                    for title, sections in tabs:
                        tab_slug = title.split()[0].lower()
                        with gr.Tab(title, elem_id=eid("tab_" + tab_slug)):
                            if tab_slug == "pose" and POSE_PRESETS:
                                with gr.Row(elem_classes=["bs-row"]):
                                    with cell(150, 2):
                                        pose_preset_dd = gr.Dropdown(
                                            [NO_PRESET] + list(POSE_PRESETS), value=NO_PRESET,
                                            label="Pose preset", elem_id=eid("pose_preset"))
                                    with cell(150, 2):
                                        pose_preset_var = gr.Dropdown(
                                            [], value=None, label="Variant",
                                            elem_id=eid("pose_preset_variant"))
                                _no_ui_config(pose_preset_dd, pose_preset_var)
                            if tab_slug == "lighting" and LIGHTING_PRESETS:
                                with gr.Row(elem_classes=["bs-row"]):
                                    with cell(150, 2):
                                        lighting_preset_dd = gr.Dropdown(
                                            [NO_PRESET] + list(LIGHTING_PRESETS), value=NO_PRESET,
                                            label="Lighting preset", elem_id=eid("lighting_preset"))
                                    with cell(150, 2):
                                        lighting_preset_var = gr.Dropdown(
                                            [], value=None, label="Variant",
                                            elem_id=eid("lighting_preset_variant"))
                                _no_ui_config(lighting_preset_dd, lighting_preset_var)
                            with gr.Row(elem_classes=["bs-row"]):
                                reset_tab = _make(gr.Button, f"Reset {title}",
                                                  elem_id=eid(f"reset_tab_{tab_slug}"),
                                                  elem_classes=["lewdanatomy-reset-all"], size="sm")
                            tab_keys = []
                            for heading, keys in sections:
                                if heading:
                                    gr.HTML(f'<div class="bs-section-title">{html.escape(heading)}</div>')
                                for key in keys:
                                    add_slider(key)
                                    tab_keys.append(key)
                            tab_sliders = [comps[("slider", k)] for k in tab_keys if ("slider", k) in comps]
                            if tab_sliders:
                                tab_defaults = [_ui_default(k) for k in tab_keys if ("slider", k) in comps]
                                tab_resets.append((reset_tab, tab_sliders, tab_defaults))
                            who_keys = [k for k in tab_keys if BY_KEY.get(k, {}).get("who")]
                            if who_keys:
                                with gr.Accordion("Who filters · per slider", open=False,
                                                  elem_classes=["bs-who-overrides"]):
                                    gr.Markdown("Defaults follow each slider. Change a target here only when you need an exception.")
                                    for key in who_keys:
                                        slider_info = BY_KEY[key]
                                        comps[("who", key)] = _make(
                                            gr.Radio, list(K.WHO_CHOICES), value=slider_info["who"],
                                            label=slider_info["label"], show_label=True,
                                            elem_id=eid(f"{key}_who"), elem_classes=["bs-who"])
                                        _no_ui_config(comps[("who", key)])

                status_md = gr.Markdown(status("", False), elem_id=eid("status"), elem_classes=["bs-status"])

        ordered = [comps[k] for k in LAYOUT]
        for reset, slider, default_value in resets:
            reset.click(fn=lambda value=default_value: value, inputs=[], outputs=[slider], show_progress=False)
        for reset_tab, tab_sliders, tab_defaults in tab_resets:
            reset_tab.click(fn=lambda values=tuple(tab_defaults): list(values), inputs=[], outputs=tab_sliders,
                            show_progress=False)
        reset_all.click(fn=lambda values=tuple(all_slider_defaults): list(values), inputs=[],
                        outputs=all_sliders, show_progress=False)
        if pose_preset_dd is not None:
            pose_targets = [comps[("slider", k)] for k in POSE_PRESET_SCOPE if ("slider", k) in comps]

            def apply_pose(name, variant, profile):
                prof = _panel_profile(profile)
                values = preset_values(name, variant, prof, POSE_PRESETS, POSE_PRESET_SCOPE)
                if values is None:
                    return [gr.update() for _ in pose_targets]
                return _ui_values(POSE_PRESET_SCOPE, values)

            def pick_pose_preset(name, profile):
                p = POSE_PRESETS.get(name)
                if not p:
                    return [gr.update(choices=[], value=None)] + [gr.update() for _ in pose_targets]
                names = [v["name"] for v in p["variants"]]
                return [gr.update(choices=names, value=names[0])] + apply_pose(name, names[0], profile)

            profile_dd = comps[("top", "profile")]
            pose_preset_dd.change(pick_pose_preset, inputs=[pose_preset_dd, profile_dd],
                                  outputs=[pose_preset_var] + pose_targets, show_progress=False)
            pose_preset_var.change(apply_pose, inputs=[pose_preset_dd, pose_preset_var, profile_dd],
                                   outputs=pose_targets, show_progress=False)
            profile_dd.change(apply_pose, inputs=[pose_preset_dd, pose_preset_var, profile_dd],
                              outputs=pose_targets, show_progress=False)
        if lighting_preset_dd is not None:
            lighting_targets = [comps[("slider", k)] for k in LIGHTING_PRESET_SCOPE if ("slider", k) in comps]
            def apply_lighting(name, variant, profile):
                prof = _panel_profile(profile)
                values = preset_values(name, variant, prof, LIGHTING_PRESETS, LIGHTING_PRESET_SCOPE)
                if values is None:
                    return [gr.update() for _ in lighting_targets]
                # Lighting domains are fused into one subject and one environment description.
                # Do not silently raise Max concepts: keep compute cost under the user's control.
                return _ui_values(LIGHTING_PRESET_SCOPE, values)

            def pick_lighting_preset(name, profile):
                p = LIGHTING_PRESETS.get(name)
                if not p:
                    return [gr.update(choices=[], value=None)] + [gr.update() for _ in lighting_targets]
                names = [v["name"] for v in p["variants"]]
                return [gr.update(choices=names, value=names[0])] + apply_lighting(name, names[0], profile)

            profile_dd = comps[("top", "profile")]
            lighting_preset_dd.change(pick_lighting_preset,
                                      inputs=[lighting_preset_dd, profile_dd],
                                      outputs=[lighting_preset_var] + lighting_targets,
                                      show_progress=False)
            lighting_preset_var.change(apply_lighting,
                                       inputs=[lighting_preset_dd, lighting_preset_var, profile_dd],
                                       outputs=lighting_targets, show_progress=False)
            profile_dd.change(apply_lighting,
                              inputs=[lighting_preset_dd, lighting_preset_var, profile_dd],
                              outputs=lighting_targets, show_progress=False)
        if preset_dd is not None:
            targets = [comps[("slider", k)] for k in PRESET_SCOPE if ("slider", k) in comps]

            tuned = [comps[("top", k)] for k in ("attn_area", "rescale")]
            prompt_box = PROMPTS.get(f"{tab}_prompt")
            cfg_box = PROMPTS.get(f"{tab}_cfg_scale")
            extra_in = [c if c is not None else gr.State(None) for c in (prompt_box, cfg_box)]

            def apply(name, variant, profile, prompt, cfg):
                prof = _panel_profile(profile)
                values = preset_values(name, variant, prof)
                if values is None:
                    return [gr.update() for _ in targets + tuned]
                area, rescale = preset_settings(values, prof, prompt, cfg)
                return _ui_values(PRESET_SCOPE, values) + [area, gr.update() if rescale is None else rescale]

            def pick_preset(name, profile, prompt, cfg):
                p = PRESETS.get(name)
                if not p:
                    return [gr.update(choices=[], value=None)] + [gr.update() for _ in targets + tuned]
                names = [v["name"] for v in p["variants"]]
                return [gr.update(choices=names, value=names[0])] + apply(name, names[0], profile, prompt, cfg)

            def pick_variant(name, variant, profile, prompt, cfg):
                return apply(name, variant, profile, prompt, cfg)

            profile_dd = comps[("top", "profile")]
            preset_dd.change(pick_preset, inputs=[preset_dd, profile_dd] + extra_in,
                             outputs=[preset_var] + targets + tuned, show_progress=False)
            preset_var.change(pick_variant, inputs=[preset_dd, preset_var, profile_dd] + extra_in,
                              outputs=targets + tuned, show_progress=False)
            profile_dd.change(pick_variant, inputs=[preset_dd, preset_var, profile_dd] + extra_in,
                              outputs=targets + tuned, show_progress=False)

        prompt = PROMPTS.get(f"{tab}_prompt")
        inputs = ([prompt] if prompt is not None else [gr.State("")]) + ordered
        for c in ordered + ([prompt] if prompt is not None else []):
            c.change(status, inputs=inputs, outputs=[status_md], show_progress=False)

        def paste(kind, key):
            def read(d):
                text = next((d[k] for k in (INFOTEXT_KEY, *LEGACY_INFOTEXT_KEYS) if k in d), None)
                if text is None:
                    return False if (kind, key) == ("top", "enabled") else None
                try:
                    s = K.from_infotext(text, K.load_table())
                except Exception:
                    return None
                if (kind, key) == ("top", "options"):
                    return options_value(s)
                if kind == "top":
                    return s[key]
                if kind == "slider":
                    return _ui_value(key, s["sliders"].get(key, 0))
                return s["who"].get(key, BY_KEY[key].get("who"))
            return read

        self.infotext_fields = [(comps[k], paste(*k)) for k in LAYOUT]
        self.paste_field_names = [INFOTEXT_KEY, *LEGACY_INFOTEXT_KEYS]
        return ordered

    def process_before_every_sampling(self, p, *args, **kwargs):
        s = from_args(args)
        _apply_xyz(p, s)
        hr = bool(getattr(p, "is_hr_pass", False))
        table = K.load_table()
        typed = s
        if hr:
            s = {**s, "_no_lock": True}   # the first pass has decided the clothes
        if hr and not s["hires"]:
            s = {**s, "sliders": {}}      # "Apply in Hires fix" is about the sliders only
        elif hr:
            # the composition is set by the first pass: no Pose-phase sliders in the hires pass
            s = {**s, "sliders": {k: v for k, v in (s["sliders"] or {}).items()
                                  if (BY_KEY.get(k) or {}).get("phase") != "pose"}}
        tiler = tiled_script(p)
        if tiler:
            # SD upscale / Ultimate SD upscale run img2img on every tile with these
            # settings: a tile with half a body would still be pushed toward the concept,
            # and the nudity lock would push on every tile
            if K.active(s, table):
                print(f"[Lewd Anatomy] {tiler}: sliders are off on tiles (anti-burn and keep apart still run)")
            s = {**s, "_no_lock": True, "sliders": {}}
        # Forge calls this twice in a hires pass (the first install is dropped with its UNet);
        # both installs are the same, only the console lines repeat
        if not (K.active(s, table, "" if s.get("_no_lock") else engine._scene_prompt(p)) or K.extras_active(s)):
            engine._release()   # a previous pass's keep-apart must not carry over
            return              # nothing touched: output identical to no extension
        installed = engine.install(p, s, table)
        if installed is not None:
            profile = installed.plan.profile
            p.extra_generation_params[INFOTEXT_KEY] = K.to_infotext(typed, table, profile)
            moved = [f"{slider['key']} {int((s['sliders'] or {}).get(slider['key'], 0)):+d}"
                     for slider in table["sliders"]
                     if K.level_name(slider, (s["sliders"] or {}).get(slider["key"], 0))]
            extras = [x for x, on in (("keep apart", installed.isolated),
                                      ("anti-burn", installed.rescale > 0)) if on]
            print(f"[Lewd Anatomy] {'hires pass' if hr else 'pass'}: {', '.join(moved + extras) or 'nothing'}")

    def postprocess(self, p, processed, *args):
        done = engine.finish()
        if done is not None and done.calls:
            print(f"[Lewd Anatomy] {done.summary()}")


TILED_WORDS = ("upscale", "tile", "tiled")


def tiled_script(p) -> str | None:
    """Title of the selected script when it samples the image in tiles (SD upscale,
    Ultimate SD upscale...), else None. The WebUI keeps the selected script's index in
    p.script_args[0] (0 = none) and the scripts in p.scripts.selectable_scripts."""
    try:
        idx = int((getattr(p, "script_args", None) or [0])[0] or 0)
        if idx <= 0:
            return None
        title = str(p.scripts.selectable_scripts[idx - 1].title())
        return title if any(w in title.lower() for w in TILED_WORDS) else None
    except Exception:
        return None


# --------------------------------------------------------------------- X/Y/Z plot

XYZ_SLIDERS = tuple((s["label"].replace(" ↔ ", "/"), s["key"]) for s in SLIDERS)   # one axis per slider


def _apply_xyz(p, s):
    overrides = getattr(p, "_lewd_anatomy_xyz", None)
    if not overrides:
        return
    for key, value in overrides.items():
        if key in ("strength", "locality"):
            s[key] = float(value)
        elif key == "max_concepts":
            s[key] = int(float(value))
        elif key in ("attn_area", "rescale"):
            s[key] = float(value)
        else:
            v = K.level_value(BY_KEY[key], value)
            s["sliders"][key] = 0 if v is None else v
        s["enabled"] = True


def _setter(key):
    def apply(p, x, xs):
        overrides = dict(getattr(p, "_lewd_anatomy_xyz", {}) or {})
        overrides[key] = x
        p._lewd_anatomy_xyz = overrides
    return apply


def _choices(key):
    s = BY_KEY[key]
    lo, hi = K.slider_range(s)
    names = K.step_names(s)
    return lambda: [names[v] for v in range(lo, 0)] + ["off"] + [names[v] for v in range(1, hi + 1)]


def _register_xyz():
    xyz = None
    for data in scripts.scripts_data:
        if data.script_class.__module__ in ("xyz_grid.py", "scripts.xyz_grid") or data.path.endswith("xyz_grid.py"):
            xyz = data.module
            break
    if xyz is None or any(getattr(o, "label", "").startswith("Lewd Anatomy:") for o in xyz.axis_options):
        return
    options = [xyz.AxisOption(f"Lewd Anatomy: {label}", str, _setter(key), choices=_choices(key))
               for label, key in XYZ_SLIDERS if key in BY_KEY]
    options.append(xyz.AxisOption("Lewd Anatomy: Strength", float, _setter("strength")))
    options.append(xyz.AxisOption("Lewd Anatomy: Locality", float, _setter("locality")))
    options.append(xyz.AxisOption("Lewd Anatomy: Max concepts", int, _setter("max_concepts")))
    options.append(xyz.AxisOption("Lewd Anatomy: Mask area", float, _setter("attn_area")))
    options.append(xyz.AxisOption("Lewd Anatomy: Anti-burn", float, _setter("rescale")))
    xyz.axis_options.extend(options)


try:
    script_callbacks.on_before_ui(_register_xyz)
except Exception:
    pass
