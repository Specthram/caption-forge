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

### The versions screen

**⑂ Versions** (grid toolbar, or the ⑂ button above the caption box)
opens a full-screen view of that history, for the current dataset and caption
type. The left column lists the media of the page with what each one shows;
the centre draws its tree — the trunk numbered `r1`, `r2`, …, sub-trees
indented under the version they branch from, each card carrying where the text
came from (VLM, review fix, search & replace, hand edit), its message and its
caption scores.

Picking a version offers four moves:

- **Use as head** — every dataset that follows the head switches to it.
- **Pin** — freeze *this* dataset here; the head can move on without it.
- **Branch** — start a sub-tree from that version, pinned for this dataset
  only, so one dataset can carry its own phrasing of a shared media.
- **Delete** — refused for the head and for anything a dataset pins;
  otherwise the children reattach to the deleted version's parent.

Any version can be given an **alias** ("gold master", "booru short") to find it
again later. Check two media or more and the centre becomes a bulk panel:
follow head, pin at the current version, roll back one version, branch the
whole selection under one label, or delete the superseded versions of those
captions.

## Generating with a VLM

Batch generation runs a local vision-language model over the dataset. Models
known to work include Qwen2.5-VL, Qwen3-VL, Qwen3.6, Qwen3.8, Qwen4, Gemma 3,
Gemma 4, JoyCaption and Mistral Small 3.2 — see [Models](models.md) for where the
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
