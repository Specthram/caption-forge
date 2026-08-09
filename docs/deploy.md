# Deploy

**Deploy** is its own workspace. One **root** folder holds one sub-folder per
dataset, and a deploy *mirrors* the dataset into it.

Two guarantees make it safe to use casually:

- **Sources are never modified.** A deployed folder is disposable — delete it
  and redeploy.
- **Writes are differential.** Only what changed is copied; the rest is left
  untouched, timestamps and all.

## State is always read from disk

Every state on screen is the database **diffed against the actual disk**:
*synced*, *out of date*, *not deployed*, *no folder* — with a four-colour sync
bar. Nothing goes stale after a restart or after an edit made outside the app,
and **Rescan** is simply that read again.

## Per-dataset settings

| Setting | Effect |
| --- | --- |
| **Folder name** | The sub-folder created under the deploy root |
| **Resize** | A shortest-side resize applied on the way out. Videos too, and never upscaled |
| **Caption body** | Which [caption type](captioning.md#caption-types) lands in the `.txt` sidecars |
| **Trigger word** | A prefix prepended to every caption |
| **Split silent videos** | Sends videos with no audio track to a `<name>_NOAUDIO` sibling folder |
| **Additive only** | Never prunes — the deploy only adds and updates |

## Repeats

The [Balance solver](balance.md)'s repeat counts are materialised here, in
either of two layouts, with a live preview of what each produces:

- **kohya folders** — `6_repeat/` style directories the trainer reads as a
  repeat count,
- **flat copies** — `<hash>_2`, `<hash>_3`, … side by side.

## The differential plan

Before anything is written, a **plan** spells out exactly what would happen:

- what gets **copied in**,
- what gets **rewritten**,
- what is **left alone**,
- what would be **pruned**,

next to the list of what is **excluded and why**:

- the media is hidden (👁 off),
- it has no caption,
- the balancer gave it `×0`,
- a segment asks for a frame rate above its source.

Nothing is written until you accept the plan.

## Actions

- **Deploy** one dataset, or **deploy every dataset that is out of date**.
- **Undeploy** — remove the mirrored folder, leaving the dataset untouched.
- **Open folder** in the file explorer.
- **Export as .zip** — a split deploy carries both folders along.

## Videos

ffmpeg does the work at deploy time: trimming a [video alias](media.md#video-aliases)
to its in/out points, applying its crop, and scaling it (480 short side for
Wan, 512 for LTX). ffmpeg must be on `PATH`, or its folder set in
**Settings → Directories → ffmpeg folder**.
