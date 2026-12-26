# Libraries

A **library** is a source folder registered in Caption Forge. The files stay
where they are — the app only records their paths and everything it learns
about them.

## Adding a library

**Libraries → add**, then pick a folder on the machine running Caption Forge.
A scan walks it and registers every supported image and video. Adding a
library does not copy, move or modify anything.

Later on you can **repoint** a library at a different folder ("Repoint this
library at the chosen folder") — useful when a drive letter changes or the
collection moves. The media keep their tags, captions and dataset
memberships.

## Indexing

"Index" is not one scan: it is a fixed chain of steps, each backed by its own
model and each stored in its own table. You choose which steps run on this
machine in **Settings → This machine — index scans** — a laptop can skip the
heavy ones, a workstation runs the lot. A step turned off greys out every
button that needs it, and libraries report it as *off* rather than *missing*.

| Step | Models | Cost | What it unlocks |
| --- | --- | --- | --- |
| **Thumbnails** | PIL / ffmpeg | CPU, ~180 KB per media | Cached previews so grids never load originals |
| **Quality scores** | MUSIQ, TOPIQ-NR, LAION-Aes | GPU, ~0.1 s per image | Quality badges, quality sorting, the dataset quality report |
| **Embeddings — similarity** | DINOv2 ViT-S | GPU, ~0.4 GB VRAM | Near-duplicates, the diversity map, Auto-build |
| **Embeddings — composition** | Depth-Anything V2 Small | GPU, ~2.1 GB VRAM | Style-invariant depth signatures that catch re-skins (same composition, different style) DINOv2 rates as far apart |
| **Embeddings — semantic search** | SigLIP 2 | GPU, ~2.8 GB VRAM (default SO400M 512) | Typing what you're looking for and having the library ranked by meaning, in the dataset composer |
| **Auto-tags** | WD14 EVA02-Large v3 | GPU, ~1.2 GB VRAM | Booru tags for search and tag-guided captions |

The chain runs cheap CPU work first, then the GPU models one at a time.
Steps marked as image-only are skipped for videos.

Two things run **alongside** the thumbnail step whether or not thumbnails
themselves are written: image dimensions and perceptual hashes, plus the
model-free statistics (blur, noise, exposure). Near-duplicate detection, the
resolution floor, the blur/noise filters and the quality report all depend on
them.

**Video durations are read by the Index action.** A never-indexed video shows
no `▶ duration` badge and sorts last in every length-sorted grid.

Indexing is incremental: re-running it only processes what is new or what a
newly enabled step has never seen. Beside the full **Index** action, the tab
exposes the heavy steps on their own — **Quality**, **Embeddings** — so you
can re-run just one after enabling it or after purging its data from the
[System tab](settings.md#maintenance).

## Near-duplicates

Once the similarity embeddings exist, **Detect** finds near-duplicate media
in the library. Results open in a side-by-side comparison so you can decide
what to keep — nothing is deleted for you.

## Bulk tags

The **Bulk tags** action adds or removes a tag on every media of the library
at once — the fastest way to stamp a whole source folder with its origin.

The library then **manages** that tag, and the card lists it under *Added* or
*Removed*. Everywhere else it is read-only on the library's media: an added tag
shows a 🔒 and cannot be taken off, a removed tag cannot be put back (the
auto-tagger skips it too). A scan applies the same tags to new files. Click ✕
on a listed tag to unlock it; media keep the tags they have at that point.

## Folder → tag rules

When a library has a meaningful sub-folder structure (`shoot-A/`, `outdoor/`,
`bw/`), map sub-folders to tags on import. Every media picks up the tag of the
folder it came from, so the structure you already curated on disk becomes
searchable and usable by the [balance solver](balance.md).

## Housekeeping

Files that disappear from disk become **orphan media**. They are not removed
automatically — the [System tab](settings.md#maintenance) lists them and lets
you purge them once you're sure the drive isn't just unplugged.
