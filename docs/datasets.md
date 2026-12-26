# Datasets

A **dataset** is a selection of media plus everything the training run needs
to know about them. Media are referenced, never copied — one media can belong
to several datasets, and removing it from one changes nothing anywhere else.

## Building one

The **dataset composer** is the picker. It opens on the whole collection and
gives you the tools to narrow it down:

- **Type** — images, videos, or both.
- **Quality thresholds** — a floor on the IQA scores, plus *exclude detected
  blur* and *exclude heavy noise*, straight from the model-free statistics.
- **Duplicates** — hide near-duplicates of what you already picked, so you
  don't stack ten frames of the same moment. Any pair can be opened in a
  side-by-side compare.
- **Diversity** — a coverage map of the selection, with the **diversity gain**
  of each candidate: what it would actually add.
- **Proximity / Clusters** — the collection grouped by visual neighbourhood.
  Highlight a cluster on the coverage map to see where the selection is thick
  and where it is thin. Depth signatures are fused in here, which is what
  catches re-skins — same composition, different style.
- **Framing** — weight the pick toward faces and close-ups, or toward
  full-body and wide shots.
- **Find images** — semantic search: type what a candidate should show and the
  library is ranked by meaning (needs the SigLIP index step, see
  [Libraries](libraries.md)).

You can also link a media to a dataset from the other direction: open its
detail panel in [Media](media.md) and pick the dataset from a quick-filter
list.

## Auto-build

The **Studio** builds a selection for you from a target size and the same
levers — quality, diversity, framing, proximity — with a live **Preview** of
what it would pick before anything is committed. You can **lock a tag** so the
builder must keep it represented.

A build either **saves as a new** dataset or runs in **replace mode** on the
existing one. A **living dataset** keeps its recipe, so it can be rebuilt as
the library grows instead of being re-picked by hand.

## The Media sub-tab

**Datasets → Media** is the dataset's own grid, with the same type filters and
length sorting as the global one. It is where you check what you actually
selected, and where the 👁 toggle parks a media — kept in the dataset, skipped
by [Deploy](deploy.md).

## Crops and clips

Both are defined per media and carried by the dataset:

- **Crops** — a virtual rectangle on an image. It starts with a copy of the
  parent's tags and owns them from then on.
- **Video aliases** — a segment cut out of a long video without writing a
  file, snapped to the frame counts a trainer accepts.

Both are detailed in [Media → Non-destructive editing](media.md#non-destructive-editing).
They are materialised by ffmpeg at deploy time, never before.

## Target fps for every video

The **Target fps — all videos** bar above the grid puts every video of the
dataset on one profile in a single action, instead of walking clip by clip.
Wan and LTX carry their own frame rule; **Custom** adds the rate and the
`step × n + offset` rule boxes (`17n+5`), written onto every video — each
video then opens its alias editor on that grid, and can still be changed
individually.
A segment asking for more frames per second than its source can give is
reported and excluded at deploy time rather than silently resampled.

## Sub-tabs

| Sub-tab | Page |
| --- | --- |
| **Media** | this page |
| **Balance** | [Balance](balance.md) |

Captioning a dataset happens in the [Caption](captioning.md) tab, writing it
to disk in [Deploy](deploy.md).
