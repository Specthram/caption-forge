# Balance

**Datasets → Balance** is where you describe what the dataset should teach,
and let a solver work out how often each media has to be shown to get there.

What this tab doses is **exposure**, not headcount. It never deletes media —
it computes a repeat count per media.

## The family tree

You describe the dataset as a tree of **families**, at any depth:

```
woman
├── portrait
│   └── smiling
└── full body
```

The rail on the left holds the tree; a live **sunburst** on the right shows
how the media actually spread across it, one ring per level. A card folds
away with its whole branch when the rail gets long.

## How a family matches

Matching is on **tags**, exactly:

- A family carries one or more tags. A word counts when the media carries
  **exactly** that tag.
- **ANY** (the default) means one of the family's tags is enough. **ALL**
  means every one of them is required.
- A family can also carry **negative tags** that throw a media back out, with
  the same any/all choice.

### Inheritance

A sub-family **inherits** from its parent: it counts *inside* the parent and
reuses its excludes and its any/all mode. The parent's tags show as dashed
ghost chips — the sub-family matches on those until it has tags of its own,
which then **narrow** it further rather than replacing the parent's.

**Detach** a sub-family and it matches the whole dataset instead of its
parent's subset.

### Overlap

Siblings may overlap. A media that matches two siblings counts fully in each —
exactly as training sees it — and the rail reports how often that happens.

## Targets and the solver

Give a family a **target %** and the solver computes how many times each media
is repeated to reach it. It recomputes live, on every tag edit.

- The legend reads in **points of exposure**: `✓ +0.4pt` inside tolerance,
  orange under target, yellow over.
- Each tile carries its `×N` repeat count.

A target only ever **re-weights**. A family that sits over its target is not
ground away — the rest of the dataset is shown more instead. Whatever could
not be reached is reported as a **deviation** rather than silently ignored.

**A target of 0%** is the one explicit "drop this" lever: those media show
`×0` and a deploy skips them.

## The two sliders

| Slider | What it bounds |
| --- | --- |
| **Tolerance** | How far a family may sit from its target before it is flagged |
| **Max repeats** | How many times a single media may be repeated |

Tighten the first and the solver works harder; tighten the second and it has
less room, so more deviation gets reported.

## Most repeated

A **Most repeated** panel names the media the solver leans on hardest. A high
repeat count is a signal, not a result: it means the dataset is **thin** there
and the real cure is more images.

Both a family in deficit and every row of that panel carry a **FIND**
shortcut, which opens the library picker with the right tags already seeded.

## Working the tree

- Click a **slice** of the sunburst to filter the grid to it.
- Click a **tile** to open that media's detail panel — fix its tags there and
  the sunburst recounts on the spot.

The tree, the sliders and the computed repeat counts are all saved with the
dataset. [Deploy](deploy.md) materialises the repeats on the way out, as kohya
`N_repeat/` folders or flat copies.
