# Lewd Anatomy · technical details

The short guide is the [README](../README.md). This page keeps the full reference: how each part works, every
setting, the concept tables and the tests.

*(formerly Body Sliders, briefly Physique)*

Sliders for body proportions of clearly adult characters (breasts, penis, vulva, masculine ↔ feminine,
muscle, V-line, body fat, body hair) for **Forge**, **reForge** and **Forge Classic (Neo)**.

Lewd Anatomy corrects the exaggerated anatomy many SDXL checkpoints produce (anime models learned
from hentai, realistic merges inherit some of it, high CFG amplifies it) **without touching your
prompt and without LoRAs**. Your prompt and negative prompt are never edited. Nothing is patched
into the model weights. The only mechanism is Semantic Guidance inside the denoising loop.

All bodies are adult. No slider, preset or internal concept addresses age.

## How SEGA works

At every sampling step the model already predicts the noise twice: once for your prompt and once
for the negative prompt (unconditional). SEGA ([Brack et al., NeurIPS 2023](https://arxiv.org/abs/2301.12247))
adds one more prediction per *concept*, for example "huge breasts". The difference between that
prediction and the unconditional one tells, latent value by latent value, where and how the image
would change if the concept were in the prompt. SEGA keeps only the strongest few percent of that
difference (the **Locality** λ, 0.90 = the top 10 %) and adds it with a scale: positive to move
**toward** the concept, negative to push **away** from it. A momentum term carries the edit
smoothly across steps.

Because the mask keeps only what the concept would really change, pushing away from "huge breasts"
on an image that would not have them changes almost nothing. That is what makes it safe to leave on:
it only acts where the checkpoint is drifting toward the thing you do not want. Lewd Anatomy computes
the concepts only between the **Step range** start and end, because body shape is decided early, and
by default one concept per extra model call, so no call is bigger than half a normal CFG step.

The concept is not encoded as a bare phrase and it is not compared to the empty prompt. A phrase like
"medium natural breasts" on its own is a stock photo, and for these checkpoints that photo is usually
clothed — steering toward it (or away from "pubic hair" / "penis" from the unconditional prediction)
is what was painting shirts and underwear onto the character. Each concept is encoded **after your
prompt**, and the edit is the difference between that prediction and your prompt's own prediction.
Clothes, pose and background are in both, so they cancel. Only the anatomy moves. Phrases that named
a whole person ("flat-chested woman", "masculine man", "feminine woman") were rewritten to the body
trait alone, because the person-name drags a default outfit with it.

## Install

Extensions → Install from URL, or copy the `sd-webui-lewd-anatomy-sega` folder into `extensions/`, then
restart the WebUI. The **Lewd Anatomy · SEGA Semantic Guidance** accordion appears in txt2img and img2img.

Updating from **Body Sliders** or **Physique**: delete the old `sd-webui-body-sliders` /
`sd-webui-physique-sega` folder first, otherwise both run. Old images still paste back.

## Use

1. Open **Lewd Anatomy · SEGA Semantic Guidance** and tick it. The settings are always visible at the
   top; the 69 controls are in nine tabs below them, in the order the layers run (see *Layer
   order*). Related controls are grouped into sections: **Pose**, **Lighting & Atmosphere**, **Body**
   (body frame, anatomical details, correction), **Muscle** (overall build, upper body, core and back),
   **Female** (breasts, vulva), **Male** (penis, testicles and scrotum), **Skin** (skin tone, pigmentation,
   surface details), **Arousal** (response, wetness and fluids), and **Hair & marks** (hair, skin marks). Shape
   controls come before details where applicable. The **Guide** button next to *Profile* opens a short
   how-to; **Reset sliders** sits under it.
2. Most sliders use **−2 · −1 · 0 · +1 · +2**; Anatomy fix and Wrinkles are one-sided. 0 is off
   and computes nothing. A few controls are dropdowns instead of numeric sliders because their
   choices are distinct states, not a continuous scale: Posture, Camera shot, Viewpoint, Camera roll,
   Foreskin state, Subject light direction and Environment color temperature. Their **Prompt default** option is the same neutral value (0). For numeric
   sliders, negative values steer a trait lower than the prompt would give and positive values steer
   it higher; where −1 names a small amount (sparse hair, lightly toned, half-erect) it is only the
   point the push is measured from, so the minus side only takes away. Don't also write that size
   into the prompt: the prompt sets the scene, the control refines it.
3. The status line lists the moved sliders, the number of edits, the extra UNet calls per step and
   the expected slowdown.

| Control | Meaning |
|---|---|
| Profile | **Realistic** (natural language, photo checkpoints), **Anime** (Danbooru tags: Pony, Illustrious, NoobAI, Animagine), **Stylized** (plain anatomy words without photo terms, for 2.5D / 3D / semi-real / cartoon checkpoints). **Auto** picks from the checkpoint name: `realis`, `photo`, `real` → Realistic; then `2.5d`, `semi`, `stylized`, `3d`, `toon`, `cartoon`, `pixar`, `render` → Stylized; `pony`, `illustrious`, `noob`, `animagine` → Anime (checked before the Stylized words); `anime`, `hentai` → Anime; otherwise Realistic. Old infotexts with `profile=pony` paste as Anime. A cartoon checkpoint built on Pony, Illustrious or NoobAI is prompted with tags, so the base-model names are checked before `toon` / `cartoon`. |
| Control mode | Who wins when prompt and slider disagree. **Balanced** (default): Strength as set; aligned edits can cooperate and reinforce within the overlap budget, with no Perp-Neg. **Prompt**: every edit × 0.7 and Perp-Neg removes the component already pushed by the prompt (CFG > 1). **Sliders**: every edit × 1.3 and no Perp-Neg; a slider may overrule the prompt (prompt *large breasts*, Breasts −2). |
| **Options** | |
| · Protect face | On by default. Covers Pose energy and Pose style as well. Subject-lighting controls protect the core facial features while allowing the face planes to be relit. Posture, Camera shot, Camera height, Camera roll, Viewpoint and Head turn are not protected: a new posture, framing, camera height, view or gaze has to redraw the face. One probe pass ("<prompt>, face, eyes, eyebrows, nose, lips", refreshed every 4 steps) marks the face from where those words attend; edits covered by Protect face are zeroed there (soft edge, grown to take in jaw, hairline and ears, capped at 40 % of the image). Costs about a quarter of a concept pass per step. |
| · Concept mask | On by default. Each edit only where its own concept words attend in the UNet (keeps face, background, the other person). |
| · Allow exaggerated | Off: on the + side a slider also pushes away from its cap ("gigantic", "oversized"). |
| · Hires fix | Off: sliders do not run in the hires pass (the shape is set). Anti-burn and Keep apart run in it anyway. |
| Strength | Scales every edit. |
| Locality (λ) | Fixed at 0.90, not on the panel (the concept mask places every edit; Mask area is the knob). X/Y/Z can still sweep it; an infotext's `locality=` is not pasted back. |
| Range start / end | Where the slider edits run, in noise level (log-sigma: 0 = the schedule's noisiest, 1 = its cleanest; the same on every sampler and scheduler). Default 0.10 – 0.60, about where 15 % – 70 % of Karras steps were; each edit fades out over the last 30 % of its window. Shape sliders keep to the first 80 % of the range; detail sliders (hair, abs, V-line, back muscles, vulva, nipples, foreskin, anus, textures) start at 30 % and run on to 1.15 × the range: strands and texture form late. Small parts of the frame (vulva, anus, nipples, genital textures) also have their own small mask (0.1 of the image): early in the steps their words attend over the whole picture, and an edit there re-coloured hair and moved hands. |
| **Advanced** (always shown, below the main settings) | |
| · Baseline | **Prompt** (default): each concept is appended to your prompt and the edit is measured against your prompt's own prediction, so clothes, pose and background cancel; works at CFG 1. **Negative**: classic SEGA from the paper, the bare concept phrase against the negative / unconditional prediction; a stronger push, but a bare phrase can drag in a default outfit, and it does nothing at CFG 1. |
| · Mask area | 0.05 – 0.6, default 0.2: the share of the image one concept may touch, before a soft edge. |
| · Max concepts | 1 – 40, default 6. It limits concurrent concept predictions, not the number of sliders. Related Pose and Lighting controls are fused before this limit is applied. If genuinely separate concepts exceed it at the same step, they take turns and a reused edit fades (× 0.6 per step). Presets never raise this setting automatically; the status line estimates the extra concept-pass cost. |
| · Anti-burn | CFG rescale φ. 0 = off; 0.5 – 0.7 lets CFG 8 – 12 run without burnt colours. Works with every slider at 0. |
| · Keep apart (couples) | Words that belong to one person, kept inside their own phrase (see *Keep apart* below). Empty = off. |
| Who | Each applicable slider has its own default target (Everyone / Women / Men). Per-slider overrides are grouped in a collapsed **Who filters · per slider** section at the bottom of each tab; the default targets remain unchanged unless overridden. |
| ↺ / Reset sliders | Resets one control / every control to 0 (Prompt default for dropdowns). |

### What a step computes

Each moved slider computes **at most three concepts**, the same way for every slider:

| | Concept | Scale |
|---|---|---|
| toward | the entry of the step you chose (for example −2 `flat chest`), measured from your prompt | `toward` × gain |
| away | the first step on the other side (−1 for a + step, +1 for a − step), where the checkpoint tends to drift, measured **from the toward concept** (contrastive) | `opposite` × gain |
| away (only + steps, Allow exaggerated off) | the slider's cap, also measured from the toward concept | `cap` × gain |

When **Who** blocks the toward push (a scene with both women and men), the toward concept is still
computed at scale 0, as the reference the away pushes are measured from.

`gain` is 0.6 for ±1 and 1.2 for ±2 (`step_gain` in `data/concepts.json`): ±2 is a clear step up from
±1, not a jump. A table entry written as `"direction": "away"` (for example Body hair −2 = away from
"body hair") is pushed away instead of toward.

| Slider | −2 · −1 · +1 · +2 |
|---|---|
| Breasts | flat · small · full · large |
| Penis size | tiny · small · large · very large |
| Penis girth | thin · slim · thick · very thick |
| Testicles | tiny · small · large · huge |
| Labia prominence | closed · small · prominent · pronounced |
| Vulva puffiness | flat · slim · puffy · very puffy |
| Pectorals | flat · small · medium · large |
| Masculine ↔ Feminine | very masculine · masculine · feminine · very feminine |
| Waist | very narrow · narrow · wide · very wide |
| Hips | very narrow · narrow · wide · very wide |
| Abs | soft · faint · defined · six-pack |
| Muscle definition | soft · light · toned · shredded |
| V-line | smooth · faint · defined · sharp |
| Body build | skinny · slim · chubby · heavy |
| Body hair (torso) | none · light · natural · hairy |
| Arm & leg hair | none · light · natural · hairy |
| Pubic hair | none · sparse · natural · thick |
| Armpit hair | none · sparse · natural · hairy |
| Shoulders | narrow · slim · broad · very broad |
| Back muscles | smooth · soft · toned · muscular |
| Lats (V-taper) | narrow · slim · wide · very wide |
| Biceps size | thin · slim · medium · large |
| Butt | flat · small · round · large |
| Anus | closed · small · puffy · very puffy |
| Nipples / areolae | tiny · small · large · puffy |
| Breast shape | very perky · perky · soft · saggy |
| Thighs | thin · slim · thick · very thick |
| Foreskin state *(dropdown)* | circumcised · short · natural · long |
| Belly | flat · trim · chubby · pot belly |
| Erection | flaccid · soft · erect · rock hard |
| Vulva wetness | bone dry · dry · wet · dripping |
| Nipple state | flat · relaxed · erect · hard |
| Skin flush | none · less · flushed · deep flush |
| Sweat | dry · less · sweaty · drenched |
| Penis veins | smooth · fewer · veiny · very veiny |
| Scrotum | tight · taut · loose · hanging |
| Vulva detail | smooth · simple · detailed · very detailed |
| Facial hair | clean-shaven · less · stubble · full beard |
| Skin realism *(Realistic, Stylized)* | airbrushed · smooth · natural · detailed |
| Cum | none · less · some · a lot |
| Skin tone | pale · fair · tan · dark |
| Nipple & areola tone | pale pink · pink · brown · dark |
| Penis wetness | dry · less · wet · dripping |
| Anal lubrication | dry · less · wet · dripping |

**Skin realism** fights the plastic, airbrushed skin of many realistic and 3D checkpoints (+: pores,
fine imperfections, subsurface scattering; −: retouched smooth skin). It is off in the Anime profile
(the slider says so): anime skin has no pores to draw. It covers the whole body with its own large
mask (0.6) and reaches the face skin; Protect face keeps eyes, eyebrows, nose and lips.

**Skin tone** colours the body and the face skin together (a wide mask, 0.7, and Protect face
keeps only the face core), so face and body match; it has no cap on the + side. **Nipple & areola tone**
is the colour of nipples and areolae, a detail slider with a small mask; Anime has no tag for pink
nipples, so its − side pushes away from `dark nipples`.

**Fluids** (Arousal tab: Vulva wetness, Penis wetness, Anal lubrication and Cum) are detail sliders;
Sweat remains in Skin. In the Realistic profile, wetness and lubrication describe a restrained surface
film, small irregular droplets or localized lubricant rather than defaulting to a full glossy coat,
continuous dripping or large pools. The high levels are still stronger, but use shorter, less uniform
fluid details. The visible label **Anal lubrication** keeps the internal key `anus-wetness`, so old
infotext remains readable. Anime vocabulary is unchanged (including its `precum` / `cum on penis`
terms).

**Cum** has a wider but reduced attention mask (0.4) so it can follow the area named in the prompt,
including face or hair when explicitly described. Protect face still keeps only the face core; cheeks,
forehead, jaw and hair can be affected. Name the intended location in the prompt: the slider cannot
infer a precise destination when none is supplied. Where Cum meets other sliders on the same pixels
(for example Penis, Erection, Penis veins, Penis wetness and Cum together), the per-pixel overlap
budget caps their sum; with many sliders on one part each still pushes less, so move the ones that
matter.
| Anatomy fix | (one-sided: 0 · +1 fix · +2 strong fix) |
| Pose energy | stiff · still · dynamic · dramatic |
| Pose style | powerful · confident · graceful · sensual |
| Posture *(direct dropdown)* | standing · leaning · sitting · kneeling · lying · side-lying · supine · prone · reclining · all-fours · one-knee · squatting · crouching · bent-over · cross-legged · knees-to-chest · legs-up · spread-legs · ass-up · on-tiptoes |
| Camera shot *(dropdown)* | close-up · upper-body · medium · cowboy shot · medium wide shot · full-body · wide-shot |
| Camera height | low below · below · above · high above (+ raises the camera; reversed from earlier builds) |
| Viewpoint *(dropdown)* | front · three-quarter · side · over-shoulder · from-behind |
| Camera roll *(dropdown)* | Dutch tilt |
| Head turn | at viewer · toward · three-quarter · away |
| Subject light direction *(dropdown)* | front · three-quarter · side · back · overhead |
| Light softness | very soft · diffused · defined · hard |
| Subject shadow depth | minimal · soft · defined · deep |
| Rim light | off · subtle · clear · pronounced |
| Subject light temperature *(dropdown)* | warm · Prompt default (neutral) · cool |
| Ambient illumination | very dim · dim · bright · very bright |
| Environment contrast | very low · low · high · very high |
| Environment color temperature *(dropdown)* | warm · Prompt default (neutral) · cool |
| Background shadow softness | very soft · soft · defined · crisp |
| Scars | none · fewer · some · many |
| Stretch marks | none · fewer · some · many |
| Cellulite | none · slight · noticeable · pronounced |
| Moles / beauty marks | none · fewer · some · many |
| Birthmarks | none · fewer · some · many |
| Freckles | none · fewer · some · dense |
| Wrinkles | (one-sided: 0 · +1 fine lines · +2 deep) |

**Body preset** (`data/presets.json`). A dropdown above the tabs and a Variant choice: picking one
fills the sliders of its scope for the panel's Profile and sets the scope's other sliders to 0. The
scope covers Body frame and Nipples, Muscle, Female and Male, plus Skin realism, Cellulite, marks,
Wrinkles and hair. Pectorals are in Muscle, but remain in the body preset scope. Never touched:
Pose, Arousal, Anus, Skin tone and Nipple & areola tone (no body type comes with a skin colour), Flush, Sweat and Anatomy fix. 26 types, 13 for each sex, 3 – 4 variants each (96 in all), Porn
star among them. Per profile: a type may override sliders on one profile (Porn star's airbrushed
skin on Realistic and Stylized), and a slider that is off on a profile (Skin realism, Cellulite and
Scrotum in Anime) stays 0 there. A variant moves at most 9 sliders and pairs none that clash, on every
profile. It is a shortcut on the panel only: nothing is computed for the preset itself, and the
image's PNG info keeps the slider values. It adjusts *Mask area* from the size of the selected parts
and *Anti-burn* from CFG, but deliberately leaves *Max concepts* untouched. The status line estimates
how many separate concept predictions the selected sliders require; raise Max concepts only when you
prefer fresher edits over the speed cost of taking turns.

**Pose presets** (`data/pose_presets.json`). A preset and Variant dropdown next to Body preset, above the tabs, apply only the eight Pose controls: Pose energy, Pose style, Posture, Camera shot, Camera height,
Viewpoint, Camera roll and Head turn. The current set contains **30 curated variants in seven groups**:
portrait, standing, seated, kneeling, reclining, dynamic and pin-up / expressive compositions. Every pair
differs in at least three of the eight controls; variants are checked for pose-control clashes on Realistic,
Anime and Stylized profiles. The preset values are intentionally sparse: a zero-valued axis is left at the
prompt's default rather than being needlessly forced. These are composition biases, not exact OpenPose
skeletons: Posture and Pose style still draw from seeded concept alternatives, so a prompt or ControlNet
OpenPose remains the way to demand a specific hand, leg or torso arrangement. Choosing a variant replaces
only the eight Pose values; Body and Lighting settings are left alone.

**Lighting presets** (`data/lighting_presets.json`). A preset and Variant dropdown next to Body preset, above the tabs,
apply coordinated settings across the nine lighting controls. Five groups provide
natural soft, dramatic chiaroscuro, studio separation, warm low-key and cool cinematic starting points,
each with three variants (15 in all). They change only Lighting & Atmosphere controls and can be adjusted afterward.

**Lighting & Atmosphere tab.** Nine controls are split into two domains:

* **Subject lighting**: *Subject light direction* (front, three-quarter, side, back or overhead), *Light
  softness* (very soft / diffused to hard directional), *Subject shadow depth* (minimal to deep), *Rim light*
  (off to pronounced) and *Subject light temperature* (warm, neutral at Prompt default, or cool). Their attention masks use
  face, body and hair terms. With Protect face on, the face's core features are protected, but the face
  planes remain available for lighting changes.
* **Environment lighting**: *Ambient illumination*, *Environment contrast* (very low through very high),
  *Environment color temperature* (warm, neutral at Prompt default, or cool) and *Background shadow softness*.
  Their masks use background / surroundings / environment words. They
  work best when the prompt already describes a visible setting or background; when no setting is described,
  the model may interpret these cues broadly or respond weakly.

Lighting runs over the **whole selected Range**, at its own SEGA locality 0.5 and with the wider edit
cap (`edit_cap_global`) that composition controls use. Earlier versions ran it only in the last 45 % of
the Range, after Pose: light and shade over large areas are settled by then, and on a GPU test none of
the nine controls made a visible change. The subject and environment masks are cross-attention maps, not
segmentation masks: they are approximate and checkpoint-dependent. This is semantic guidance, not physical
relighting. It cannot calculate light from 3D geometry, guarantee that only the background changes, or add a
new light source while preserving every other pixel. Lighting presets therefore avoid naming lamps, windows,
flames or other fixtures; the prompt should describe any actual source that belongs in the scene.

**No object words.** Each concept is appended to the prompt, so the model reads every noun in it as
something to add to the picture. Concept texts therefore describe what the viewer sees of the body
and never name the camera or the picture itself: no `camera`, `lens`, `frame` / `framing`,
`portrait`, `bust`, `bird's-eye` / `worm's-eye`, `horizon`, `silhouette`, angles in degrees, and no
words that are also objects (`golden`, `amber`, `porcelain`, `sweat beads`, `beauty mark`,
`crow's feet`, `pot belly`, `six pack`, `rock hard`). Those drew cameras, gold picture frames, badges
and tattoo-like marks. `test_no_concept_text_names_a_stray_object` keeps them out of every profile.
Anime keeps established Danbooru tags (`cowboy shot`, `dutch angle`, `cleft of venus`), which the
models learned as a framing or a body part.

**Camera guard** (automatic, no slider). Even without those words, a "from above", "full body" or
"looking at viewer" picture is, in a checkpoint's data, often a selfie or a photo shoot, so a Pose
control can still put a camera or a phone in the subject's hands. While any Pose control pushes, one
more concept pushes away from `holding a camera, camera in hand, holding a smartphone, photographer`
(Anime: `holding camera, camera, holding phone, taking picture`), measured from the prompt, over the
whole frame, in the Pose window, with the face kept. It is skipped when the prompt asks for one
(selfie, camera, phone, photographer, photo shoot, holding). The status line says `Camera guard: on`.
It is one extra concept pass during the Pose window.

**Pose tab.** Checkpoints fall back on one stock composition: a neutral body pose, eye-level camera,
and a straight gaze. Pose controls run in the **first 35 % of the schedule**, whatever Range start says
(the composition is set there), but they do not all use the same mask:

* **Pose energy** and **Pose style** describe body mechanics and hand placement. They use a body-part
  attention mask read from words such as torso, shoulders, arms, hands, hips and legs, rather than
  bypassing the concept mask across the whole frame. Their per-entry scale is also reduced. This
  helps limit incidental changes to clothing, accessories, small marks and background, but attention
  varies by checkpoint and cannot guarantee pixel-level preservation;
* **Posture**, **Camera shot**, **Camera height**, **Viewpoint**, **Camera roll** and **Head turn** are
  whole-frame composition edits: changing the subject's posture or camera requires broader spatial
  changes. Protect face limits edits on the protected face area, but cannot prevent every indirect
  redraw;
* **Pose energy** changes how much the body moves (stiff → still → dynamic → dramatic) without
  naming a standing stance, so the selected Posture or the prompt's sitting / lying posture remains the reference;
  **Pose style** is expressed through body position and hand placement: −2 powerful, −1 confident,
  +1 graceful, +2 sensual, with variants for women, men and prompts without a single gender. The
  variants avoid costume, character and genre cues. The prompt says who (1girl / woman / futa → hers,
  1boy / man → his; neither → a neutral set); with both in the prompt it is off. Each step has several
  poses and each image of a batch takes one by its seed: a batch of four shows four pose variants of
  the selected style, and the same seed always selects the same variant;
* **Camera and solo guard**: while a Pose control pushes, one concept pushes away from a camera or
  phone in the hands and from a second person (a side view or wide shot of one figure often got a
  second one). The camera part is left out when the prompt asks for a selfie, a camera, a phone or a
  photographer; the solo part when it asks for several people (2girls, 1boy + 1girl, a couple, a group,
  "with a man"...).
* **Composition controls** (Posture, Camera shot, Camera height, Camera roll, Viewpoint, Head turn)
  move most of the frame. They run at their own SEGA locality 0.5 (body sliders: 0.9, the strongest
  tenth of each difference), and while one runs the edit cap is `edit_cap_global` (3.5 × the prompt's
  CFG push instead of 1.75): the empty space around a small figure in a wide shot is where the prompt
  pushes least. Camera shot and Camera height are ordinal scales: a step pushes toward its own text and
  away from the first step on the other side, measured from its own text (wide shot against medium
  shot), with one fixed text per step so the framing does not change from seed to seed. Earlier versions
  kept the face in place during these edits, which held a close-up's face where it was and made a wide
  shot nearly impossible;
* **Protect face** covers Pose energy and Pose style. The composition controls are not protected,
  because a new posture, framing, camera height, view or gaze has to redraw the face.
  For Pose energy and Pose style, the edit is zeroed on the face like a body slider's, and the face mask
  follows the head every step. This reduces face changes but cannot stop indirect redraws. For the
  *same* face in every pose use a face-identity tool next to the extension (IP-Adapter FaceID,
  PuLID or InstantID with the default render as reference, ReActor, or a character LoRA);
* they **never run in the hires pass** (the first pass has set the composition);
* the + steps also push away from the −1 entry, the stock pose / slightly-high eye-level shot /
  straight gaze, measured from the toward concept (contrastive), which is what breaks the default
  better than a prompt word.

Camera shot's levels use the cinematography shot-size names (StudioBinder's guide): +1 is **Cowboy shot**
(framed from mid-thigh up) and +2 **Medium wide shot** (from the knees up). Their texts are those shot
names alone: texts that named the body part ("mid-thigh", "knees") made the model draw or pose that part
(a squatting figure, a back view). Old infotexts
using `camera-shot=cowboy`, `mid-thigh` or `knee-up` map to the same levels. Viewpoint and Camera roll are
separate controls: Viewpoint selects the direction around the subject, while Camera roll tilts the horizon.
Old infotexts that stored Dutch tilt as `camera-angle=dutch-angle` or `camera-angle=3` migrate to Camera roll.

**No subject position.** An earlier version had a Subject position slider that moved the model's
early x0 prediction sideways. It did not move the subject: the sampler builds the next latent mostly
from the current one (for Euler, x_next = x·σ'/σ + x0·(1 − σ'/σ), and σ'/σ is close to 1 in the
first steps), so only a sliver of the shift got in each step and the model re-centred the rest. A
post-CFG hook cannot move the latent itself. For an off-centre subject: a wider image cropped, an
OpenPose skeleton placed off centre, or regional prompting.

**Marks** (Hair & marks tab: Scars, Moles / beauty marks, Birthmarks, Freckles) are detail
sliders: body-wide masks read from their own nouns (`scar`, `mole`, `birthmark`, `freckles`),
Protect face keeps only the face core, and they wait for any shape slider. The prompt says where
(*scar on chest*, *mole under eye*); the slider says how much. **Stretch marks** (Hair & marks)
and **Cellulite** (Skin) work the same way but never touch the face; Cellulite is off in Anime (no
usable tag), and Danbooru's `stretch_marks` tag is rare, so Anime checkpoints draw it weakly. **Wrinkles** is one of them and
one-sided (0, +1 fine lines, +2 deep): it has no minus side, since smoothing wrinkles away is
pulling toward a younger look (Skin realism − already gives airbrushed skin). There is no Age
slider: a character's age is the prompt's (*mature woman*, *middle-aged man*), and no slider,
preset or concept text addresses age.

They are for "more or less" (stiff ↔ dynamic, from above ↔ from below, at the viewer ↔ away). An
exact pose (kneeling, lying on the side, a hand on the hip) is a prompt tag or ControlNet OpenPose,
which works together with the extension.

**Belly** is the belly alone (flat ↔ round pot belly, belly rolls); **Body build** is the whole build.
Its cap pushes away from a pregnant belly, which is where a big round belly drifts.

**Arousal.** Skin flush and Sweat only push *away* on the − side (from flushed / sweaty skin), never
toward a skin tone. Their edits stay off the face with Protect face on; for a blushing face, write
*blush* in the prompt. Erection is a shape slider (early steps), the others are detail sliders.

**Anatomy fix** only pushes away, in three separate concepts so they do not blur into one: extra or
fused fingers; extra arms and legs; extra nipples, breasts or penises. It costs three passes per
step. It does **not** run in the first 30 % of the range: pushing a limb while the composition is
still forming re-poses the whole body, and the face is re-drawn with it even though Protect face
keeps the edit itself off the face. Its concept mask is small (0.12 of the image, its own `area`),
so each push stays on the hands, the limbs, the chest and groin, and it has no global quality words
(`bad anatomy`, `deformed`), which change the whole picture. Its window ends at 85 % of the range, before
the finest detail forms. Its chest and genital push (`extra nipples, extra breasts, extra penis`) is
left out while any chest or genital slider is moved (`unless` in the table): pushing away from
"more breasts" on a chest that Breasts is shaping smeared both. Entries are at 0.6. It is a nudge,
not a guarantee: SEGA can only steer away from what the checkpoint associates with those words.

### Layer order

Over the steps (progress 0 = noisiest, 1 = cleanest; default range 0.10 – 0.60):

| Layer | When |
|---|---|
| Pose energy, Pose style, Posture, Camera shot, Camera height, Viewpoint, Camera roll, Head turn | 0 – 0.35 of the schedule, before the range |
| Lighting & Atmosphere (subject and environment) | The whole selected Range (it may overlap the end of the Pose window) |
| Shape sliders (sizes, build, Skin tone, nudity lock) | the first 80 % of the range; while a Pose slider moves the body, from 70 % of the Pose window on |
| Anatomy fix | 30 – 85 % of the range |
| Detail sliders (hair, textures, nipples, veins, wetness, flush, sweat, cum, Skin realism) | 30 % of the range to 1.15 × its end; **60 %** when a shape slider runs on their part or a part they sit on (`wait_for`: pubic hair waits for Penis / Testicles / Belly / Body build, Skin realism, Flush, Sweat and Cum for any shape) |

Fused descriptions never mix phases: Penis + Erection (shape) and Penis veins + Penis wetness +
Foreskin (detail) are two concepts, so a size push never runs on into the last steps. Every body
slider has a region, so this staging sees it.

**Mask words, everywhere it matters.** A concept mask reads only the slider's own nouns (Penis
Penis wetness: `penis`, `shaft`, `precum`; Anal lubrication: `anus`, `lube`, `anal`; Cum: `cum`, `semen`; Sweat: `sweat`, `drenched`; Flush: `flush`, `chest`, `neck`;
Nipple & areola tone: `nipples`, `areolae`...). Surface and colour words (*wet, glistening, fluid, skin,
shiny, pink, hard, detailed, veins*) attend to every shiny thing in the picture, a neon sign
included, and never place a mask. Realistic texts say *vulva*, not *pussy* (a plain CLIP reads a
cat), and *sparse*, not *light* (lighting). Body-wide sliders (Muscle, Body build, Masculine ↔
Feminine, Flush, Sweat, Skin tone, Skin realism) have wide masks. A test walks every slider, profile
and step and fails on a concept whose mask would fall back to all its tokens, on a surface word in
an all-token mask, on an unresolved reference or a bad window.

### Sliders on the same body part

Several controls can affect the same region: Belly, Abs and V-line on the belly; Breasts, Breast
shape, Nipples, Nipple state and Pectorals on the chest; Penis, Erection, veins, wetness and
Foreskin on the crotch. Two mechanisms keep the edits coherent without suppressing every useful
combination:

* **Overlap budget, per pixel.** Wherever distinct concepts edit the same pixels, their summed
  vector stays within **3.0 × the strongest single owner** at that pixel (`overlap_budget`), before
  and after momentum. A concept alone on its pixels is untouched. This is deliberately looser than
  the earlier 1.5 × setting: several aligned edits can reinforce one another instead of being
  clipped early, while genuinely excessive multi-control edits remain bounded.
* **Semantic fusion and bounded synergy.** Related controls are combined before prediction, so
  complementary controls are described together instead of competing through separate UNet passes:
  * Anatomy: Breasts + Breast shape; Nipples + Nipple state + Nipple & areola tone; Penis size +
    Penis girth + Erection (shape) and Penis veins + Penis wetness + Foreskin (detail); Labia
    prominence + Vulva puffiness + Vulva detail + Vulva wetness; Testicles (shape) and Scrotum
    (detail, after the testicles' shape).
  * Pose: Pose energy + Pose style (**body mechanics**); Posture + Camera shot + Camera height +
    Camera roll (**frame composition**); Viewpoint + Head turn (**view orientation**).
  * Lighting: five subject-light controls become one **subject lighting** description; four
    environment controls become one **environment lighting** description.

  Fused text combines the active instructions. The strongest member sets the base scale with a
  small bounded synergy bonus (`fuse_synergy` / `fuse_synergy_cap`); the scale does not grow
  linearly with every extra slider. Seeded Pose-style alternatives are retained in the fused
  description. The status line names the domains that were fused.
* **Shape first, then detail.** In a region where a shape concept runs (Breasts, Penis), the
  region's detail concepts (nipples, veins) start at 60 % of the range instead of 30 %
  (`detail_after_shape`): drawn on a part still changing size they land off target.
* **Edit cap.** Whatever the number of concepts, at every pixel the summed edit stays within
  **1.75 × the prompt's own CFG push** (`edit_cap`, smoothed with a floor of a quarter of its mean;
  needs CFG > 1). This allows more room than the previous 1.0 × limit while still preventing an
  arbitrarily strong edit from outrunning the prompt's own guidance. The console warns only when
  measured edits are actually being clipped.
* **Soft mask edges.** A concept mask ramps down over 1/16 of the latent (9 latent pixels at SDXL
  1024 px, two blurs) instead of a 2 – 3 pixel step: a strong edit cut off sharply at the rim of a
  small part drew a halo there.
* **Natural vector balance.** There is no sign election. When two controls push in opposite latent
  directions, their vectors cancel naturally; aligned vectors reinforce within the overlap budget.
  This preserves nuance that the earlier majority-sign rule discarded.
* **Warnings.** The overlap warning is emitted only when the pixelwise cap actually cuts a
  multi-owner region below 60 % over more than 1 % of the image (`overlap_warn`). It is based on
  measured attention/edit overlap, never on the raw number of active sliders. The separate speed
  warning is based on estimated additional concept predictions (`warn_time`).
* **Clashes.** Body/anatomy pairs that directly request incompatible states still use the explicit
  `clashes` table to remove only their conflicting counter-pushes. Pose energy and Pose style are
  no longer treated as a clash: they are joined into the same body-mechanics description so their
  seeded alternatives can cooperate rather than competing in separate passes.

**No tag, no slider.** Danbooru has no fitting tag for Nipple state (its `erect nipples` is an
alias of `covered_nipples`, nipples showing through a shirt, so it would paint the shirt on) or for
Scrotum. In the Anime profile those two are off and the status line says so; Realistic and
Stylized have them. Penis girth and Vulva puffiness use e621's `thick penis` / `puffy pussy` in
Anime: Pony knows them, Illustrious and NoobAI barely (Danbooru has neither). No shape step names a
fluid: precum is Penis wetness's, never Erection's.

**Body build** (formerly *Weight* / *Body fat*) has one meaning: thin ↔ heavy. The old +1 step "curvy" was an
hourglass shape (it overlapped Hips, Waist and Breasts and feminised men), and the old −2 "lean"
meant firm in Realistic but skinny in Anime. Firmness and visible muscle are **Muscle** and **Abs**.
Infotexts with the old step names (`body-fat=lean / curvy / plump`) still paste back.

Anime has no Danbooru tag for narrow shoulders, thin arms, a small butt or a tight anus; there those
steps push away from the opposite tag (`broad shoulders`, `biceps`, `spread anus`) or use
`flat ass`. Stylized uses the Realistic texts for these six and for the sliders added after them.

The concept texts live in `data/concepts.json`, one entry per step and profile (`text`, `direction`,
`scale`, optional `warmup`). The file is re-read when it changes; no restart needed. Anime entries
are checked against the Danbooru tag list of tag-autocomplete (`DANBOORU_CSV=... python
tests/test_concepts.py`); where no tag exists for a step, the nearest real tag is used with a
different `scale` (for example Penis −2 = `small penis` × 1.3).

### Control mode

Who wins when your prompt and a slider disagree, like ControlNet's three control modes. It changes
one number, the gain every edit gets, and whether Perp-Neg runs:

| Mode | Gain | Perp-Neg |
|---|---|---|
| Balanced (default) | × 1.0 | off: complementary directions cooperate; opposing directions balance naturally |
| Prompt | × 0.7 | on: remove the component already pushed by the prompt; needs CFG > 1 |
| Sliders | × 1.3 | off: an edit may run against the prompt (prompt *large breasts*, Breasts −2: the slider wins) |

Perp-Neg removes each edit's component along the prompt's own guidance (cond − uncond). It is reserved for Prompt mode so Balanced can retain aligned synergy.
The gains are `control` in `data/concepts.json`. Infotext: `control=prompt` / `control=sliders`
(1.x images with `control=sega` paste as Sliders).

### Nudity lock (automatic)

No slider. When the prompt asks for full nudity (`nude`, `completely nude`, `fully nude`, `naked`,
`no clothes`) and names no partial nudity (`topless`, `bottomless`, `shirtless`, `bare-chested`,
`partially nude`, `half-naked`, `nearly` / `mostly` / `almost nude`), no garment or accessory
(`shirt`, `skirt`, `dress`, `panties`, `bra`, `suit`, `uniform`, `stockings`, `thighhighs`, `heels`,
`boots`, `gloves`, `choker`…) and no clothed person (`clothed`, `CMNF`, `CFNM`), one concept pushes
away from clothes. A garment named only to say it is not there (`no clothes`, `without panties`,
`wearing nothing`) does not count as one.
measured from the prompt (so only clothes move), with its own mask area 0.5, at 0.6 of a step's push,
during the shape part of the range. `nude lipstick`, `nude-colored stockings`, `nude colour` do not count.
Anything else keeps its clothes. It costs one concept pass per step, never runs in the hires pass or
on tiles, and the status line says when it is on. With it, the extension acts on a nude prompt even
with every slider at 0. The texts are `nudity_lock` in `data/concepts.json`.

### Keeping the face

Three things keep the face: **Protect face** (no slider edit on the face at all, see Options),
the **concept mask** below (each edit only on its own body part), and the job check: the
extension's sampling callback only acts on its own job, so ADetailer's face repaint (a nested job
that runs while the main one is still open) is never touched. Masculine ↔ Feminine names jaw and
throat traits; with Protect face on, its edit on the face is zeroed too. Edits early in the steps
can still shift a face indirectly (the UNet's self-attention spreads changes); if a face drifts,
start the range later (0.15 – 0.20) or lower Strength.

Protect face has three levels, set per slider: the whole face (every body slider, Pose energy, Pose style,
Posture, Camera shot, Camera height, Camera roll and the nudity lock); only the **core**, eyes, eyebrows, nose
and lips (Facial hair, Skin realism and Cum, which have to reach jaw, chin, cheeks, forehead and hair; the core
is where the face probe's attention is above 0.65 of its peak, `face_core_threshold`, no extra pass); and
**none** (Viewpoint and Head turn, which must redraw the face for a changed view or gaze). Face shape and bone structure lie outside the
core: a beard may thicken the jawline, as a real one does. For the very same face, use a face-identity tool
(IP-Adapter FaceID, PuLID).

### The concept mask

**Mask words.** A slider can name the words its mask is read from (`mask_words`): Pubic hair reads
`pubic` / `groin`, Armpit hair `armpit`, Body hair `chest` / `stomach` / `torso`, Arm & leg hair
`arm` / `leg`, Facial hair `beard` / `stubble` / `mustache` / `face`. CLIP ties a bare *hair* to
the hair on the head: read from every token, the Hair tab's masks took in the head and the face
(and phrases like *detailed hair texture* pushed toward a hairstyle). The hair concepts now name
where the hair is (*thick dense pubic hair*, *hairy armpits, dense armpit hair*) and have a small
mask (0.15). Every other slider still reads all the tokens of its concept.

Without it, an edit can land anywhere the concept's prediction differs from your prompt's, the face
included, and early in the steps a change of build drags the face along. With **Concept mask** on
(the implicit masking of LEDITS++, Brack et al., CVPR 2024):

1. During each concept's own UNet pass, the cross-attention of the concept's words (the
   "small natural breasts" appended to your prompt) is recorded on the coarse UNet layers.
2. That map, thresholded to **Mask area** and given a soft edge, multiplies the concept's edit. For a
   contrastive pair, the map of both concepts is used.
3. Everything the words do not look at (face, hair, hands, background, the other person) gets no
   edit at all.

The token positions come from the checkpoint's own tokenizer, so long prompts, BREAK and weights are
handled. It costs about 5 – 10 % more time and no extra UNet pass. Main passes are never touched;
only the concept calls compute attention themselves (same result as the WebUI's attention, checked
in the tests). A UNet block another extension already replaced keeps that replacement and is simply
not recorded.

Limits: the mask follows what the words attend to. **Masculine ↔ Feminine** names jaw and throat
traits (`square jaw`, `soft jawline`, `thick neck`; Anime keeps the `adam's apple` tag), so its mask does include the jaw: that slider
still changes the face, by design. In the very first steps the maps are blurry; keep Range start at
0.15 or later.

### Keep apart (anti-bleed between two people)

CLIP reads the whole prompt at once, so in `1girl, blonde hair, large breasts, 1boy, black hair`
"blonde" and "large" also reach the boy. With **Keep apart** = `blonde, black, large`, every
phrase's tokens come from an encoding in which the isolate words of the *other* phrases are replaced
by padding (same token count): a phrase still sees its own words, the rest of the prompt does not.
The result is blended with the normal encoding at 0.6 (`isolate_strength`, fixed). This is the
idea of hnmr293's Cutoff, re-implemented. A phrase ends at a comma, a semicolon or a full stop (not the
dot of a number such as `1.2`), so sentence-style prompts work too: `A blonde woman lies on the bed. A
man with black hair sits beside her.` isolates per sentence.

* Applied to the main prompt's conditioning (per image, every step) and to every concept text, so the
  slider edits are measured against the same isolated prompt (Baseline Prompt).
* Costs a few text-encoder runs per batch (one per phrase that has an isolate word), nothing per step.
* Not applied to prompts with `AND` or prompt editing (`[from:to:when]`); the console says so.

### Why clothes do not come back

Earlier versions sometimes painted clothes back on, or blended body parts, even with `nude` /
`completely nude` in the prompt. Each cause and what stops it now:

| Cause | Now |
|---|---|
| A bare phrase ("small breasts") is, to these checkpoints, a clothed stock photo; measured against the negative prediction, the clothing is part of the edit. | Baseline **Prompt** (default): every concept is your prompt + the phrase, measured against your prompt, so the scene and the nudity cancel. Baseline **Negative**: the phrase is led by your prompt's own nudity words (`completely nude, small breasts`). |
| An **away** push measured from the plain prompt: "away from *prompt + large breasts*" also means "show less breast", and the cheapest way for the model to do that is to cover it. | Away pushes are **contrastive**: measured from the step's own concept ("prompt + small breasts" vs "prompt + large breasts"). Both show the same nude body, so only size is left. A step whose own entry is an "away" entry no longer adds an uncontrasted away push. |
| Baseline Negative: an away concept with the nudity words, measured against the negative prediction, pushes away from nudity itself. | It is measured against the nudity words alone (one extra reference pass, shown in the edit count). |
| A batch with different prompts (Dynamic Prompts, prompts from file, a hires prompt) built every image's concepts on the first prompt; the other images' scene differences, clothes included, leaked into their edit. | Each image's concepts are built on its own prompt (and on the hires prompt in the hires pass). |
| Concept words that imply clothing: "cinched waist" (corset / belt), "bodybuilder" (posing trunks), "adonis **belt**". | Replaced with anatomy words; a test fails if a garment, a person noun or such a word comes back into `data/concepts.json`. |

If clothes still appear: keep Baseline on Prompt, lower Strength, and make sure the nudity is in the
positive prompt (the extension reads it from there).

### If a slider will not go below 0

The WebUI saves every slider's minimum and maximum in `ui-config.json` on first start and forces them
back afterwards. The first versions of these sliders went from 0 upward, so `ui-config.json` kept
`minimum: 0`. The sliders are now kept out of `ui-config.json`, which fixes it. If you still see it,
delete the lines with `bodysliders` / `Body Sliders` from `ui-config.json` and restart.


### Futa, cuntboy, femboy

* `futa` / `futanari` / `dickgirl` / `newhalf` in the prompt: Men sliders (penis, testicles, foreskin)
  may push *toward* on a woman.
* `cuntboy` in the prompt: Women sliders (vulva, breasts, breast shape) may push *toward* on a man.
* Femboy: `1boy, femboy` is a scene with men only, so Masculine ↔ Feminine works (+1 / +2), and
  Breasts with Who = Women only pushes away (a flat chest). Set Who to Everyone to add breasts.
* Masculine ↔ Feminine is off only when the prompt has both women and men. Its concepts name jaw and
  throat traits, so it changes the face even with the concept mask on.

### Toward, away and couples

SEGA is applied to the whole image in this version.

* **Away** pushes are safe globally: pushing away from "oversized penis" does nothing to a woman.
* **Toward** pushes are not: "toward small breasts" in a couple scene can put breasts on the man.
  Toward pushes are therefore weaker, and each slider has a **Who** selector. When Who is *Women* or
  *Men* and your prompt mentions both women and men (`1girl`, `woman`, `1boy`, `man`, `hetero`, ...;
  the prompt is only read), that slider uses **away pushes only** and the status line says so.
* **Masculine ↔ Feminine** is off in a scene with both women and men (it needs per-person regions,
  planned for v2).

## What it can and cannot change

It can change **size, proportion, muscle tone and sex traits** that the checkpoint knows how to draw.
It cannot add fine detail the checkpoint never learned: SEGA steers the model toward or away from
what it already associates with a concept text. Results depend on the checkpoint; tune the levels
with the X/Y/Z plot.

## Speed, VRAM and many concepts

Each separate concept prediction is an additional UNet evaluation on the steps where it runs.
Fusion is the main speed improvement for coordinated controls: turning on every Pose and Lighting
control does **not** create 17 separate predictions. They become five coherent descriptions (three
Pose domains and two Lighting domains, plus the camera / solo guard). Because Lighting now overlaps the
end of the Pose window, with every one of them moved at once 7 run together, and at the default *Max
concepts = 6* they take turns there; raise it to 8 to avoid that. In the selected Range, this full Pose + Lighting selection averages about **2.46 extra
concept predictions per step**. Across the complete denoising schedule (including Pose before the
selected Range and Lighting's late window), the planner estimates about **+76 %** extra model work
over the ordinary two-pass CFG baseline. Before domain fusion the same 17 controls planned 27 concepts,
peaked at 14 concurrent predictions and required rotation at the default limit. These are planner
estimates, not guaranteed wall-clock timings: checkpoint, sampler, GPU, attention implementation,
CFG and the rest of the selected sliders still affect actual time.

* **Max concepts** remains user-controlled. The default 6 is enough for the five fused Pose / Lighting
  descriptions. Separate anatomy and detail concepts can still exceed it when many unrelated parts
  are selected; they then take turns, with reused differences faded × 0.6 per step. Raise the limit
  deliberately when fresher edits matter more than speed. Presets never change this setting silently.
* **VRAM** does not grow linearly with the number of concepts: they are predicted in small batches,
  as many per call as free VRAM allows; an out-of-memory error inside the extension is caught, the
  batch is halved and the step retried. A crash of the whole machine (system RAM or the driver's
  shared-memory fallback running out) cannot be caught by any extension.
* **RAM**: encoded concept texts are cached on the CPU (at most 128 entries and 64 MB; a long SDXL
  prompt is about 1 MB an entry) and dropped when the checkpoint changes. When a job ends, its
  per-step tensors (differences, attention maps, face masks, momentum) are released from the GPU.
* **Identical instructions** in the same phase are merged and predicted once. Semantic fusion goes
  further by combining controls that jointly describe one domain; other distinct anatomy/detail
  concepts remain separate so a size edit does not blur into surface texture.
* **Overlap budget** is spatial rather than count-based. A set of controls whose attention masks do
  not meet is not clipped merely because many sliders are active. Where masks genuinely meet, the
  vector sum is capped per pixel at the configured budget.
* **Edit cost estimate** in the status line counts concept predictions against the ordinary CFG
  passes over their actual windows. It is an estimate of model work, not a promise of a fixed
  percentage increase in elapsed time.

* **Odd image sizes** (1080 px, 1328 px on SDXL) are fine: the concept and face masks are read from
  attention layers whose size rounds up.

With Baseline **Prompt**, SEGA needs your prompt's prediction (`cond_denoised`), which exists at
every CFG including **CFG 1**. With Baseline **Negative** it needs the negative pass, so it does
nothing at CFG 1 (the console says so once).

## Tips

* **Lower CFG helps.** High guidance (high CFG, PAG, Pre-CFG and similar) exaggerates every concept,
  size included. Try CFG 4–6 on SDXL before raising Strength.
* Start with the defaults. If the change is too weak, raise Strength or use Control mode Sliders; if
  other parts of the image change, keep Concept mask on and lower Mask area (Advanced).
* Use the X/Y/Z plot on a fixed seed to find which levels look right with your checkpoint.

## PNG info, API and X/Y/Z plot

* Infotext, slider values only (the prompt stays exactly what you typed):
  `Lewd Anatomy: profile=anime, strength=1.0, breasts=full(w), v-line=sharp, locality=0.9, range=0.10-0.60`.
  Added when they differ from the defaults: `control=prompt|sliders`, `max=N`, `baseline=negative`,
  `face=off`, `mask=off` or `area=N`, `rescale=N`, `isolate=a|b`, `exaggerated=on`, `hires=on`.
  Infotexts of 1.x versions paste back; their `rotate`, `staggered`, `orthogonal`, `fast`,
  `range_by` and `isolate_w` are ignored (fixed in 2.0), `control=sega` reads as Sliders, and the
  old names (`Body Sliders: ...`, `Physique: ...`) are still read.
  `(w)` / `(m)` / `(e)` is the Who setting. Pasted back with the usual "Send to" / paste button.
* API: `"alwayson_scripts": {"Lewd Anatomy": {"args": [...]}}` in this order: enabled, profile,
  control (`"Balanced"` / `"Prompt"` / `"Sliders"`), options (a list of the toggle labels that are on,
  e.g. `["Protect face", "Concept mask"]`), strength, start, end, baseline (`"Prompt"` /
  `"Negative"`), mask area, max concepts, anti-burn, keep-apart words, then each slider
  (−2 … 2) in the order of `data/concepts.json` followed by its Who value if it has one.
* X/Y/Z plot axes: one per slider (step names or −2 … 2, `off` for 0), `Strength`, `Locality`,
  `Max concepts`, `Mask area`, `Anti-burn`. An axis turns Lewd Anatomy on
  for that cell.

## Compatibility

SEGA is installed as a **post-CFG function** on a clone of the WebUI's UNet patcher for each
sampling pass. That hook is a list on all three WebUIs, so it **chains** instead of replacing:

1. the CFG function, whoever set it (plain CFG, Steer's FDG / APG / CHG, Dynamic Thresholding,
   reForge's built-in APG, ...),
2. post-CFG functions registered before Lewd Anatomy (for example Steer's PAG / SEG / SAG),
3. Lewd Anatomy's SEGA correction (added on top),
4. post-CFG functions registered after it.

The concept call goes through the WebUI's own batch runner (`calc_cond_uncond_batch` on Forge /
Neo, `calc_cond_batch` on reForge, from `ldm_patched.modules.samplers` on older builds and from the
vendored `comfy.samplers` on the Gradio 6 builds) with the same timestep, `model_options`, ControlNet and patches as
the main call. Concept conditionings are encoded once with the checkpoint's own text encoder(s),
SDXL size embedding included, and cached per checkpoint.

* Models: SD 1.x / 2.x / SDXL family (UNet). **DiT models (Anima, Flux, SD3 / 3.5, Qwen-Image,
  Lumina, Chroma, Wan…) are experimental and not enabled in this version: they are skipped with a
  console note.** The SEGA core (sliders, contrastive pairs, taking turns, overlap budget, Anti-burn,
  Baseline Prompt even at CFG 1) does not depend on the architecture and is the planned DiT mode; the
  concept mask (UNet `attn2` patches) and Keep apart (CLIP chunking) would stay off there.
* **Tiled upscaling** (SD upscale, Ultimate SD upscale and other selected scripts whose title says
  upscale / tile): they run img2img on every tile with the same settings, and a tile with half a body
  would still be pushed toward the concept, so the sliders are switched off on tiles (console note).
  Anti-burn and Keep apart still run. ESRGAN-type upscalers do not use the UNet: unaffected.
* **ADetailer** (Bing-su): runs only the scripts in its allow list; Lewd Anatomy is not in it, so it
  does not run in ADetailer's repaint. Adding it there would push the face crop too: not advised.
* Batch size > 1, Hires fix (separate switch), img2img and inpainting, ControlNet, AND prompts.
* **Impact ADetailer**: its repaint is a nested job; the WebUI resets the UNet for every pass, so
  Lewd Anatomy does not run there. `lib_lewd_anatomy/api.py` exposes `current_patch(p)` for an
  extension that wants to opt in (see the docstring there).

## Tests

```bash
python tests/test_concepts.py                       # tables, planning, infotext (no torch)
python tests/test_sega.py                           # SEGA math and engine (torch)
python tests/test_extras.py                         # Perp-Neg, Control mode, sigma range, anti-burn, keep apart
cd <webui root> && python <ext>/tests/test_in_host.py   # through the WebUI's own sampling code
DANBOORU_CSV=<tagcomplete>/tags/danbooru.csv python tests/test_concepts.py   # anime tags exist
```

## Credits

* SEGA: Manuel Brack, Felix Friedrich, Dominik Hintersdorf, Lukas Struppek, Patrick Schramowski,
  Kristian Kersting. *SEGA: Instructing Text-to-Image Models using Semantic Guidance.* NeurIPS 2023.
  [arXiv:2301.12247](https://arxiv.org/abs/2301.12247). Masking and momentum follow the reference
  implementation in diffusers (Apache-2.0, see `NOTICE.md`).
* Concept mask: the implicit masking of LEDITS++ (Manuel Brack, Felix Friedrich, Katharina
  Kornmeier, Linoy Tsaban, Patrick Schramowski, Kristian Kersting, Apolinário Passos. *LEDITS++:
  Limitless Image Editing using Text-to-Image Models.* CVPR 2024.
  [arXiv:2311.16711](https://arxiv.org/abs/2311.16711)), re-implemented for the WebUI's attention
  patches; no code copied.
* Perp-Neg: Mohammadreza Armandpour, Ali Sadeghian, Huangjie Zheng, Amir Sadeghian, Mingyuan Zhou.
  *Re-imagine the Negative Prompt Algorithm: Transform 2D Diffusion into 3D, alleviate Janus problem
  and Beyond.* 2023. [arXiv:2304.04968](https://arxiv.org/abs/2304.04968).
* CFG rescale: Shanchuan Lin, Bingchen Liu, Jiashi Li, Xiao Yang. *Common Diffusion Noise Schedules
  and Sample Steps are Flawed.* WACV 2024. [arXiv:2305.08891](https://arxiv.org/abs/2305.08891).
  The arithmetic matches ComfyUI's RescaleCFG node.
* Keep apart: the idea of hnmr293's *sd-webui-cutoff*, re-implemented, no code copied.
* The hook pattern follows Steer (CFG Attention Guidance).

Thanks also to **Claude**, Anthropic's AI assistant, for help building this extension.

## Status: 2.0

2.0 trimmed the panel (Orthogonal, Staggered, Auto batch, Rotate and Range by are fixed;
Fast early steps and the AND_PERP / AND_SALT keywords are gone) and left one budget. The feature set is frozen. Every feature is checked against the three WebUIs' own sampling code with
stand-in or tiny random models (`tests/`), but **not yet on real checkpoints**. Before a release:

1. Off = byte-identical: the same seed with the extension off, and not installed, on Forge, reForge and
   Neo.
2. X/Y/Z sweeps per slider (−2 … +2) on an SDXL realistic, an anime (Illustrious / Pony) and a
   stylized checkpoint; tune `base_scale`, `step_gain`, Locality, Mask area and the range from them,
   per profile if needed.
3. Face kept with the mask on / changed with it off; no clothes coming back with `nude` in the
   prompt; a man-and-woman scene.
4. Speed and VRAM at 1, 6 and 12 concepts, Max concepts 6 and 12.
5. Anti-burn at CFG 10, Keep apart on a two-person prompt, the three Control modes.

Only fixes and tuned numbers go in until this list is done.

## License

MIT, see `LICENSE`. Third-party notices in `NOTICE.md`.
