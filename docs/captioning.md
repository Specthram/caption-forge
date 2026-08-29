# Captioning

The **Caption** tab is where a dataset gets its text. You can write every
caption by hand, generate them all with a local VLM, or — the usual case —
generate then fix.

## Caption types

A media does not have *one* caption, it has one per **caption type**. A type
is an extension: `.txt`, `.caption`, `.booru` by default, and you can add your
own in **Settings → Captions → Caption types**. A virtual `tags` type exposes
the media's tags as a caption body.

That is what lets a single dataset carry a long natural-language caption and
a short booru-style one side by side, and lets [Deploy](deploy.md) choose
which body lands in the `.txt` sidecars.

## Versions and autosave

Every edit lands as a **new revision**, so nothing is ever lost and every
change is reversible. **Settings → Captions → Auto-save caption edits**
decides whether a revision is written after a short typing pause or only when
you press Save.

## Generating with a VLM

Batch generation runs a local vision-language model over the dataset. Models
known to work include Qwen2.5-VL, Qwen3-VL, Qwen3.6, Qwen3.8, Gemma 3, Gemma 4,
JoyCaption and Mistral Small 3.2 — see [Models](models.md) for where the
weights go and how GGUF quantisations are handled.

### One preset, two prompts

Every **prompt preset** carries an **image prompt** and a **video prompt**,
and each file is routed to the right one at run time: photos take the image
prompt, clips and video aliases take the video prompt. You never maintain two
presets for the same intent.

How a clip is *sampled* — fps, seconds, frame resolution — is not part of the
preset. It belongs to the **model profile**, so a video-tuned model keeps its
own sampling settings whatever prompt you point at it.

## Search & replace

A dataset-wide search & replace across captions. It **previews how many
captions a term hits** before rewriting anything, and each rewrite lands as a
new revision — so a bad replace is undone, not repaired.

## Grounding (SigLIP 2)

Grounding checks a caption against the image it describes. Enable it in
**Settings → Beta features → Grounding (SigLIP2)**; the checkpoint size and
input resolution are configurable under **Caption grounding — SigLIP2**.

The caption is split into **claims** by a small text model (configurable), and
each claim is scored against the media. A claim below the **caption claim
validation threshold** is flagged rather than silently accepted.

## Caption score — zero-reference

A zero-reference score rates a caption without needing a ground-truth caption
to compare against: cosine similarities from CLIP and BLIP, calibrated against
generic prompts, no LLM in the loop. CLIP and BLIP weights download on first
score.

## Rule-based review

The **Review** sub-tab is the safety net over batch generation.

A **judge model** — chosen independently from the captioner, in **Settings →
Review judge → Default judge profile** — checks each caption against
plain-language **rules attached to the prompt preset** the captions were
written with. Because the rules live on the preset, they state what that
prompt asked for and follow it across every dataset it ever captions.

Rules come in three kinds:

- **deterministic** — checked in code, no model involved,
- **text-only** — the judge reads the caption alone,
- **vision** — the judge reads the media too.

Vision rules read **images and videos**. A clip is judged on frames sampled
the way the judge profile reads one; a video alias is judged inside its own
in/out points.

Every proposed fix is **human-validated** in a keyboard-driven wizard —
nothing is applied silently.

## Videos in the Caption grid

A **Target fps — all videos** bar sits above the Caption grid: it puts every
video of the dataset on one profile at once, instead of setting the rate clip
by clip. See [Media](media.md#video-aliases) for how a clip is defined.
