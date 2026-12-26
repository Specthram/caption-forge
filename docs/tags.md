# Tags

Tags are the backbone of Caption Forge: they drive search, dataset building,
and the whole [balance solver](balance.md). They can also be folded into
captions.

## Categories and colors

The **Tags** tab organises tags into **categories**, each with its own color,
so a grid tells you at a glance what kind of tag you're looking at (subject,
setting, style, source…). Create a category with **New category…** and drag a
tag onto a category to move it there.

## Where tags come from

| Source | How |
| --- | --- |
| **WD14 auto-tagger** | The `wd14` index step (EVA02-Large v3) writes Booru tags into the category configured in Settings |
| **Folder mapping** | Import rules that turn a library's sub-folder structure into tags — see [Libraries](libraries.md) |
| **Bulk edits** | Add or remove a tag across a whole library in one action; the tag is then read-only elsewhere — see [Libraries](libraries.md#bulk-tags) |
| **Import** | Bring in an existing tag list |
| **By hand** | In any media's detail panel |

## Auto-tagger settings

**Settings → Auto-tagger (WD14)** controls the tagger model, and two
confidence floors:

- **General tag confidence ≥** — how sure the model must be before a general
  tag is kept.
- **Character tag confidence ≥** — the same floor for character tags, usually
  set higher.

Raise them for a cleaner but sparser tag set, lower them for recall.

## Crops inherit, then diverge

A crop starts with a copy of its parent's tags and owns them from then on.
Edit them for that framing only — they are deleted with the crop.

## Why tags matter for balance

The [balance solver](balance.md) matches media on **exact tags**: a word
counts when the media carries exactly that tag. A tidy, consistent vocabulary
is what makes a balance tree work, so it is worth spending time here before
building the tree.
