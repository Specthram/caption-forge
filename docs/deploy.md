# Deploy

**Deploy** is its own workspace. One **root** folder holds what the datasets
you put on the **deploy list** write into, and a **sync** *mirrors* a dataset
into the folders its target resolves to.

Two guarantees make it safe to use casually:

- **Sources are never modified.** A synced folder is disposable — delete it
  and sync again. Captions edited in it can be taken back with
  [**Sync captions from destination**](#actions) first.
- **Writes are differential.** Only what changed is copied; the rest is left
  untouched, timestamps and all.

## The list is opt-in

A library of a hundred datasets would make a page of a hundred tiles useless,
so a dataset only gets a tile once you **add it** — the dashed tile at the end
of the grid opens a searchable picker showing, per dataset, how much is in it
and how much of it has no caption yet. Adding writes nothing: the dataset
shows up as *never synced* until you sync it.

**Undeploy** is the other direction: it deletes every folder the dataset
resolved to, prunes the now-empty parents, and takes the dataset back off the
list. Sources are untouched.

## State is always read from disk

Every state on screen is the database **diffed against the actual disk**:
*synced*, *out of date*, *never synced*, *no folder* — with a four-colour sync
bar. Nothing goes stale after a restart or after an edit made outside the app,
and **Rescan** is simply that read again.

## Where a dataset is written

The deploy root is set once, in the toolbar. Each dataset then has one path
setting — its **target** — typed relative to that root:

- `/` nests: `abc/folder1/test` creates `abc/folder1/` under the root;
- the **last segment** names the dataset's folder(s) — `test` above;
- an **empty** target uses the dataset name;
- `..` and absolute paths are refused (the segment is dropped, with a warning)
  and invalid filesystem characters are replaced by `-`.

Under the field, the resolved full path is shown, and below the layout radios
a **live preview** lists the exact folders the next sync would write, updated
as you type.

**Two datasets resolving to the same folder is blocked**, not merged: both
tiles say so, their Sync buttons are disabled, and "Sync all" skips them until
one of them gets a different target.

## Per-dataset settings

| Setting | Effect |
| --- | --- |
| **Target path** | Where the dataset is written, relative to the deploy root |
| **Repeats layout** | kohya repeat folders, or flat copies (see below) |
| **Resize** | A shortest-side resize applied on the way out. Videos too, and never upscaled |
| **Caption body** | Which [caption type](captioning.md#caption-types) lands in the `.txt` sidecars |
| **Trigger word** | A prefix prepended to every caption |
| **Split silent videos** | Sends videos with no audio track to a `<leaf>_NOAUDIO` sibling folder |
| **Prune stale files** | Off makes the sync additive — it only adds and updates |

## Repeats

The [Balance solver](balance.md)'s repeat counts are materialised here, per
dataset, in either of two layouts:

- **kohya folders** — one folder per distinct repeat count, siblings at the
  root of the target's parent: `20_test/`, `6_test/`, `1_test/`. The trainer
  reads the numeric prefix as `num_repeats`, and a count of 1 keeps its
  prefix. A media the solver dropped (`×0`) is written nowhere;
- **flat copies** — `<hash>_2`, `<hash>_3`, … side by side in a single
  `test/` folder, captions duplicated with them.

## The differential plan

Before anything is written, a **plan** spells out exactly what would happen:

- what gets **copied in**,
- what gets **rewritten**,
- what is **left alone**,
- what would be **pruned**,

next to the list of what is **excluded and why**:

- the media is hidden (👁 off),
- it has no caption *in the caption body the sidecars carry* — a dataset
  captioned only in tags deploys nothing while the body is set to `.txt`,
- the balancer gave it `×0`,
- a segment asks for a frame rate above its source.

Excluded media are **not written at all**, so the panel says so above the plan:
`⚠ 94 media are not deployed`, reason by reason.

Nothing is written until you accept the plan.

## Unclaimed folders

A renamed target, an older layout or a dataset taken off the list can leave
folders behind under the root. They are **listed** at the bottom of the page,
with their file count and size — and never deleted for you: the deploy root is
also somewhere you put things by hand.

## Actions

- **Sync** one dataset, or **sync every dataset that is out of date**.
- **Sync captions from destination** — the reverse of a sync. Edit a deployed
  `.txt` by hand (or with another tool) and this takes it back: each sidecar
  that differs from the database, trigger-word prefix and final newline set
  aside, is saved as the caption's **latest version** (tagged `deploy` in the
  [versions](captioning.md) overlay), so the next sync keeps your edit instead
  of overwriting it. The sidecars are then rewritten to the exact text a sync
  would write, so the dataset reads as synced again. A dataset frozen on a version builds on that version and
  stays frozen. With several copies of a media, the most recently edited one
  wins; a blanked file never wipes a caption. Not available for the `tags`
  body — there is no caption to take back.
- **Undeploy** — delete the folders and leave the list; the dataset itself is
  untouched.
- **Open folder** in the file explorer.
- **Export as .zip** — the plan as an archive, every folder riding along under
  its own name. Syncing first is not required: an up-to-date dataset is zipped
  straight from its folders, anything else is built on the fly, so the archive
  always holds the current captions — and a deploy root is not even needed.

## Videos

ffmpeg does the work at sync time: trimming a [video alias](media.md#video-aliases)
to its in/out points, applying its crop, and scaling it (480 short side for
Wan, 512 for LTX). ffmpeg must be on `PATH`, or its folder set in
**Settings → Directories → ffmpeg folder**.
