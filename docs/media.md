# Media

The **Media** tab is the whole collection, across every library. It is where
you look at files, judge them, and edit them non-destructively.

## Browsing

- Filter the grid by **type**: all, images only, videos only.
- Sort by **quality**, or by **length** — longest or shortest first, with
  images always last. A video alias ranks by its own segment, not by the take
  it was cut from.
- Every video thumbnail carries a `▶ duration` badge. Durations come from the
  Libraries **Index** action, so a never-indexed video shows no badge and
  sorts last.
- Click a media to open its **detail panel**.

From the detail panel you can link a media to any dataset directly, through a
quick-filter list — no need to go through the dataset composer.

## The 👁 toggle

Every media carries an eye toggle. Turning it off **excludes the media from
deploy** while keeping it in the dataset: it is greyed in the grid, still
counted where you look at it, but never written to the training folder. It is
the reversible way to park something you're unsure about.

## Quality

Once the quality index step has run, each media carries its IQA scores
(MUSIQ, TOPIQ-NR, LAION-Aes) and the model-free statistics. Those feed:

- the quality badge and quality sorting in every grid,
- the blur / noise / exposure filters,
- the resolution floor,
- the dataset-wide **quality report**, which condenses everything into a
  0–100 estimate with per-scorer chips.

## Diversity and duplicates

The DINOv2 embeddings power a **diversity map** — a visual spread of the
collection that shows where it is dense and where it is thin — and the
**near-duplicate** detection described in [Libraries](libraries.md).

## Non-destructive editing

Source files are never touched, unless you explicitly ask to override them.
Three tools produce derived material instead:

### Crops

A **virtual crop** is a new sample defined by a rectangle on a parent media.
It starts with a **copy of its parent's tags and owns them from then on** —
edit them for that framing only. Delete the crop and its tags go with it.
Crops are rendered into the cache on demand and materialised at deploy time.

### Video aliases

A **video alias** cuts a training clip out of a long video **without writing a
file**. The editor gives you a full-length overview, a wheel-zoomable
timeline, frame stepping and a precision crop. The segment snaps to the frame
counts a trainer accepts: `n × step + offset` frames, counted at the target
fps — `4n+1` for Wan at 16 fps, `8n+1` for LTX at 24 fps. **Custom** takes
any rule you type in the two *frames* boxes (`17n+5` for MiniMax-style
trainers, `24n+1` for another); typing a rule in the editor switches the
video to Custom, and the rule follows every fps change until you edit it.

An alias is a captionable sample of its own — the VLM reads frames from
inside it — and ffmpeg trims, crops and scales it into the deploy folder at
deploy time (480 short side for Wan, 512 for LTX).

A new alias starts with the latest caption its video shows in that dataset,
copied as the first revision of its own history (the video's revision tree
stays with the video). Re-editing the segment keeps the alias's caption.
Aliases cut before this existed can be backfilled once, app stopped:
`venv\Scripts\python.exe tools\inherit_clip_captions.py` (backs the database
up first, never touches an alias that already has a caption).

See [Datasets](datasets.md) for the **Target fps — all videos** bar, which
puts every video of a dataset on one profile at once instead of setting the
rate clip by clip.

### Watermark removal

The **Watermark Lab** detects watermarks with OWLv2 or a YOLO model and erases
them with FLUX.2 Klein. The original file is backed up before an erase is
applied, and the backups are listed in the [System tab](settings.md#maintenance)
so you can reclaim the space once you're happy with the result.
