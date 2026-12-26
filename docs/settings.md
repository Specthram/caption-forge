# Settings & System

Two tabs: **Settings** is what the app does, **System** is what it has on
disk.

## Settings

### Directories

| Field | What it points at |
| --- | --- |
| **Model directory** | Where model weights are read from and downloaded into |
| **Internal media directory** | Derived files: thumbnails, rendered crops, watermark backups |
| **Deploy directory** | The deploy root — each dataset mirrors into `<deploy_dir>/<dataset_name>/` |
| **Watermark models directory (.pt)** | YOLO detection models for the Watermark Lab |
| **ffmpeg folder** | Leave empty to use `PATH` |

Each has a **Browse…** button that picks a folder on the machine running
Caption Forge — not on the machine your browser is on, if they differ.

### Model downloads

A **Hugging Face token**, for gated repositories.

### This machine — index scans

Which [index steps](libraries.md#indexing) run on this machine, and which IQA
metrics the quality step scores. Saved per machine, applies app-wide.

Turn a step off if this machine can't — or shouldn't — run it: every button
that needs it greys out, and libraries show that step as *off* instead of
*missing*.

### Beta features

**Grounding (SigLIP2)** — off by default. Enable it to get the claim-by-claim
caption check described in [Captioning](captioning.md#grounding-siglip-2).

### Caption grounding — SigLIP2

The checkpoint **model size** and **input resolution** for grounding. The
catalogue ships from the backend, so the app never offers a checkpoint the
server disagrees with.

### Caption score — zero-reference

Which families of the zero-reference score are used — cosine similarities from
CLIP and BLIP, calibrated against generic prompts, no LLM. Weights download on
first score.

### Captions

- **Caption types** — the caption bodies a media can carry, one per extension
  (`.txt`, `.caption`, `.booru` by default; add your own). A virtual `tags`
  type exposes the media's tags as a caption.
- **Auto-save caption edits** — on, a revision is written after a short typing
  pause; off, only the **Save** button writes one.

### Compute (GGUF)

**Device** and the default **Context (n_ctx)** for GGUF models. See
[Models](models.md#gguf-compute).

### Review judge

- **Default judge profile** — which model profile reviews captions by default.
- **Model for splitting captions into claims** — the small text model that
  breaks a caption into checkable statements.
- **Caption claim validation threshold** — below it, a claim is flagged.

### Auto-tagger (WD14)

The **tagger model**, plus two confidence floors: **general tag confidence ≥**
and **character tag confidence ≥**. See [Tags](tags.md#auto-tagger-settings).

## System

### Database

Size and contents of the SQLite database, with **Back up now** and a restore
from a previous backup. Everything the app knows lives in this one file.
While the app runs, use this backup rather than copying the file yourself: the
latest changes may still sit in the `-wal` file next to it.

### Runtime

Python version, torch build, device — what to read out when something doesn't
load.

### Maintenance

Each row shows how much it would reclaim before you touch it. Nothing here is
required maintenance; it is there for when the disk fills up.

| Purge | What it deletes | What it costs |
| --- | --- | --- |
| **Orphan media** | Media rows referenced by no file and no dataset — dead rows, invisible in every grid | Their tags and caption history cascade away |
| **Unused caption versions** | Every caption version that is neither active nor pinned | The current caption of each media is kept |
| **Captions outside datasets** | The whole caption history of media belonging to no dataset | The media stay in their library; re-adding one starts its captions from scratch |
| **Claims history (grounding)** | Stored SigLIP groundings — claims and scores | Recomputed on demand the next time you ground a caption |
| **Quality scores** | Every stored IQA score | Recomputed by the Libraries → Quality action (heavy models, GPU) |
| **Embeddings** | DINOv2 / depth vectors behind the diversity map and the auto-builder | Recomputed by the Libraries → Embeddings action |
| **Index data (dims & hashes)** | Per-media dimensions, perceptual hashes and image stats | Lookalikes and resolution filters go blind until the next Libraries → Index run |
| **Rendered crops cache** | Materialised crop PNGs | None — crops are virtual rectangles, re-rendered on demand |
| **Orphan patches** | Crop / watermark cache files whose source media or dataset is gone | None |
| **Watermark backups** | Pre-patch originals | Patched media keep their current pixels; only "restore original" is lost |
| **Thumbnail cache** | Every generated thumbnail | Rebuilt on demand as you browse — first load is slower |

**Refresh scan** re-reads the disk so the counts are current.

### Developer mode

Extra diagnostics. Off unless you're debugging the app itself.

### Hidden files

The **Hide files / Show files** toggle controls whether files marked hidden
are shown across the app or kept out of every grid.
