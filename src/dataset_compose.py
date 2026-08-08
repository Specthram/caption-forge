"""The dataset composer: rank library media against a dataset in progress.

The "add media" picker of the Datasets tab is a composer, not a file list:
it answers *which* image is worth adding to a LoRA set, and *why*. Nothing
here computes a new signal — every number comes from an engine the app
already runs at index time:

* the IQA scores of :mod:`src.quality` (the per-candidate badge and the
  quality pillar),
* the model-free blur / noise statistics of :mod:`src.image_stats` (the
  two exclusion checkboxes),
* the DINOv2 vectors of :mod:`src.embeddings` (the diversity gain, the
  near-duplicate alert, the 2-D coverage map and its empty zones),
* the perceptual hashes of :mod:`src.lookalike` (the stronger "probable
  duplicate" alert a cosine alone would miss on a re-encode),
* the SigLIP 2 vectors of :mod:`src.siglip_grounding` (the semantic
  search),
* the framing buckets of :mod:`src.framing` and the grade bands, pillar
  weights and thresholds of :mod:`src.dataset_quality`.

The module is pure: the caller reads the media, the vectors and the tags
from the repository and passes them in. Every geometry (the map layout,
the empty zones) is derived from the *whole* corpus — the dataset plus
every candidate, filters excluded — so a filter change never moves a dot.
"""

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from src import dataset_quality, embedding_map, framing, image_stats
from src import lookalike, quality
from src.media import is_video_file

# The coverage map's viewBox, in the units the front-end draws with.
MAP_WIDTH = 100.0
MAP_HEIGHT = 74.0

# The map is diced into this grid to find the corpus' empty zones: a cell
# holding candidates but no dataset media is a region of the visual space
# the dataset does not cover yet.
GRID_COLUMNS = 6
GRID_ROWS = 4

# An empty zone is drawn as a circle of this fraction of the cell's short
# side — big enough to read, small enough not to swallow its neighbours.
ZONE_RADIUS_FACTOR = 0.5

# A candidate whose cosine similarity to a selected media reaches this is
# "similar to the selection" (the suggestion button). Below the
# near-duplicate threshold: the button gathers variations, not clones.
SIMILAR_COSINE = 0.80

# The diversity gain saturates at this cosine distance from everything
# already in the set — the same ceiling the spread score calibrates on.
GAIN_CEILING = dataset_quality.SPREAD_CEILING

# A semantic query keeps this fraction of the pool, best matches first.
# An absolute SigLIP cosine is not comparable across queries — "a woman on
# a beach" and "hands" do not peak at the same value — but a rank is.
SEMANTIC_TOP_FRACTION = 0.15

# Each near-duplicate inside the selection costs the hygiene pillar this
# many points.
HYGIENE_PENALTY = 22.0

# A framing bucket under this share of the projected dataset is called
# out as under-represented.
FRAMING_FLOOR = 10.0

# Headroom of the size bar above the recommended maximum, so a set sitting
# exactly on the ceiling does not paint a full bar.
SIZE_HEADROOM = 10

# How many advice cards the panel shows at most.
MAX_ADVICE = 3

# The coverage map draws a density, not a list. Past this many dots the
# picture stops changing and the browser starts counting DOM nodes, so the
# point clouds are strided down to it before they reach the wire — a 100k
# corpus would otherwise ship 100k SVG circles per request.
MAP_SAMPLE = 1500

# Tile budgets of the batched comparisons, in matrix cells: a tile of the
# candidate x reference matrix never exceeds them, so the peak memory of a
# 100k-candidate scan stays flat whatever the selection size.
_COSINE_CELLS = 2_000_000
_HASH_CELLS = 4_000_000

MEDIA_TYPE_ANY = "all"
MEDIA_TYPE_IMAGE = "img"
MEDIA_TYPE_VIDEO = "vid"

SORT_QUALITY = "quality"
SORT_GAIN = "gain"
SORT_NAME = "name"


@dataclass(frozen=True)
class Filters:  # pylint: disable=too-many-instance-attributes
    """The left rail and toolbar of the composer, as one value.

    Attributes
    ----------
    metric : str
        The quality metric the badges show and the floor applies to (a
        :data:`src.quality.QUALITY_METRICS` key, or the "average"
        pseudo-metric).
    min_score : float
        The 0-100 floor a scored candidate must reach. A candidate that
        was never scored with the metric is never dropped by it — a
        library indexed without the quality step would otherwise show an
        empty grid.
    min_side : int
        The long-side floor in pixels; 0 keeps every resolution.
    exclude_blur, exclude_noise : bool
        Drop the candidates :func:`src.image_stats.is_flagged` reads as
        blurry / noisy. A media never analyzed is never dropped.
    favorites_only : bool
        Keep only the hearted media.
    media_type : str
        :data:`MEDIA_TYPE_ANY`, :data:`MEDIA_TYPE_IMAGE` or
        :data:`MEDIA_TYPE_VIDEO`.
    hide_near_dups : bool
        Drop the candidates that are near-duplicates of the dataset or of
        the current selection.
    gaps_only : bool
        Keep only the candidates sitting in an empty zone of the corpus.
    similar_to_selection : bool
        Keep only the candidates visually close to the selection.
    sort : str
        :data:`SORT_QUALITY`, :data:`SORT_GAIN` or :data:`SORT_NAME`.
    """

    metric: str = quality.DEFAULT_METRIC
    min_score: float = 0.0
    min_side: int = 0
    exclude_blur: bool = False
    exclude_noise: bool = False
    favorites_only: bool = False
    media_type: str = MEDIA_TYPE_ANY
    hide_near_dups: bool = False
    gaps_only: bool = False
    similar_to_selection: bool = False
    sort: str = SORT_QUALITY


@dataclass(frozen=True)
class Zone:
    """An empty region of the corpus, in map units."""

    x: float
    y: float
    r: float


@dataclass(frozen=True)
class Corpus:  # pylint: disable=too-many-instance-attributes
    """Everything the composer derives from the dataset and its candidates.

    Built once per request from the *unfiltered* pool, so the map layout,
    the empty zones and the near-duplicate links are stable while the user
    plays with the filters.

    Attributes
    ----------
    dataset : list of dict
        The media already linked to the dataset.
    pool : list of dict
        Every library media not in the dataset (the candidates).
    vectors : dict
        ``{media_id: unit numpy vector}`` — DINOv2, images only.
    names : dict
        ``{media_id: display name}`` over both sets.
    xy : dict
        ``{media_id: (x, y)}`` in the map viewBox; a media without a
        vector is absent.
    zones : tuple of Zone
        The empty zones of the corpus.
    hashes : dict
        ``{media_id: (phash, dhash)}`` of both sets (see
        :func:`src.sqlite_store.media_hashes`).
    depth_vectors : dict
        ``{media_id: unit numpy vector}`` — Depth-Anything V2 composition
        signatures, images only. Empty when the depth index step has not run;
        the Proximity fusion then falls back to DINOv2 alone.
    """

    dataset: list
    pool: list
    vectors: dict
    names: dict
    xy: dict
    zones: tuple
    hashes: dict = field(default_factory=dict)
    depth_vectors: dict = field(default_factory=dict)

    @cached_property
    def by_id(self) -> dict:
        """Return ``{media_id: item}`` over the dataset and the pool.

        The pool holds the dataset's own media too (the composer opens on
        the set as it stands), so one lookup answers for both.
        """
        return {
            item["id"]: item for item in list(self.dataset) + list(self.pool)
        }

    @cached_property
    def hash_table(self) -> tuple:
        """Return ``(ids, phash, dhash, rows)`` over the hashed media.

        The uint64 form :mod:`src.lookalike` compares, plus
        ``rows = {media_id: index}`` into the three arrays. Materialised
        once so a composer session pays the hex conversion a single time.
        """
        return _hash_table(self.dataset, self.pool, self.hashes)

    @cached_property
    def hash_twins(self) -> dict:
        """Return ``{media_id: set of ids}`` of the hash groups.

        The whole :math:`O(N^2)` grouping, computed on first read only. The
        composer never touches it — it asks :func:`hash_twin_map` for the
        handful of references a candidate is compared against — but the
        auto-build studio ranks against the full map.
        """
        return _hash_twins(self.dataset, self.pool, self.hashes)

    @cached_property
    def gap_ids(self) -> frozenset:
        """Return the ids sitting inside one of :attr:`zones`.

        A zone circle is inscribed in a cell holding no dataset media, so
        only candidates can land in one.
        """
        return frozenset(
            media_id
            for media_id, point in self.xy.items()
            if any(
                (point[0] - zone.x) ** 2 + (point[1] - zone.y) ** 2
                <= zone.r**2
                for zone in self.zones
            )
        )


def metric_score(item: dict, metric: str) -> float | None:
    """Return a media's 0-100 quality for one metric, or None.

    Parameters
    ----------
    item : dict
        A media dict carrying the ``quality_scores`` map.
    metric : str
        A :data:`src.quality.QUALITY_METRICS` key, or
        :data:`src.quality.AVERAGE_METRIC_ID` for the mean of every stored
        metric.

    Returns
    -------
    float or None
        None when the media carries no usable score for the metric.
    """
    scores = item.get("quality_scores") or {}
    if metric == quality.AVERAGE_METRIC_ID:
        values = [
            value
            for value in (
                quality.normalize_score(key, raw)
                for key, raw in scores.items()
            )
            if value is not None
        ]
        return sum(values) / len(values) if values else None
    if metric not in scores:
        return None
    return quality.normalize_score(metric, scores[metric])


def _unit(vector) -> np.ndarray:
    """Return one vector L2-normalized as ``float64``."""
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    return array if norm == 0 else array / norm


def _layout(ids, vectors: dict) -> dict:
    """Return ``{media_id: (x, y)}`` — a PCA projection in map units."""
    embedded = [media_id for media_id in ids if media_id in vectors]
    if len(embedded) < 2:
        return {
            media_id: (MAP_WIDTH / 2.0, MAP_HEIGHT / 2.0)
            for media_id in embedded
        }
    stacked = np.stack([vectors[media_id] for media_id in embedded])
    coords = embedding_map.project(stacked)
    return {
        media_id: (float(x) * MAP_WIDTH, float(y) * MAP_HEIGHT)
        for media_id, (x, y) in zip(embedded, coords)
    }


def _cell_of(point) -> tuple:
    """Return the grid cell ``(column, row)`` a map point falls in."""
    column = min(GRID_COLUMNS - 1, int(point[0] / MAP_WIDTH * GRID_COLUMNS))
    row = min(GRID_ROWS - 1, int(point[1] / MAP_HEIGHT * GRID_ROWS))
    return column, row


def empty_zones(dataset_points, pool_points) -> tuple:
    """Return the grid cells holding candidates but no dataset media.

    Parameters
    ----------
    dataset_points, pool_points : iterable of tuple
        The ``(x, y)`` map points of the dataset and of the candidates.

    Returns
    -------
    tuple of Zone
        One circle per uncovered cell, in reading order.
    """
    covered = {_cell_of(point) for point in dataset_points}
    populated = {_cell_of(point) for point in pool_points}
    width = MAP_WIDTH / GRID_COLUMNS
    height = MAP_HEIGHT / GRID_ROWS
    radius = min(width, height) * ZONE_RADIUS_FACTOR
    return tuple(
        Zone(
            x=(column + 0.5) * width,
            y=(row + 0.5) * height,
            r=radius,
        )
        for column, row in sorted(populated - covered)
    )


def _unique_items(dataset, pool) -> list:
    """Return the dataset and the pool as one list, one entry per media.

    The two overlap by design: the pool carries the dataset's own media,
    because the composer opens on the set as it stands (see
    :func:`candidates`). Every geometry built over "everything the session
    knows" walks this list, never the raw concatenation.
    """
    seen: set = set()
    items = []
    for item in list(dataset) + list(pool):
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        items.append(item)
    return items


def _hashed_items(dataset, pool, hashes) -> list:
    """Return the media dicts carrying their ``phash`` / ``dhash``."""
    return [
        {**item, "phash": pair[0], "dhash": pair[1]}
        for item, pair in (
            (item, hashes.get(item["id"]) or (None, None))
            for item in _unique_items(dataset, pool)
        )
    ]


def _hash_twins(dataset, pool, hashes) -> dict:
    """Return ``{media_id: {media_id}}`` of the perceptual-hash groups."""
    groups = lookalike.detect(_hashed_items(dataset, pool, hashes)).groups
    twins: dict = {}
    for group in groups:
        members = {media.media_id for media in group.media}
        for media_id in members:
            twins[media_id] = members - {media_id}
    return twins


def _hash_table(dataset, pool, hashes) -> tuple:
    """Return ``(ids, phash, dhash, rows)`` of the hashed media."""
    ids, phash_hex, dhash_hex = [], [], []
    for item in _unique_items(dataset, pool):
        pair = hashes.get(item["id"])
        if not pair or not pair[0] or not pair[1]:
            continue
        ids.append(item["id"])
        phash_hex.append(pair[0])
        dhash_hex.append(pair[1])
    if not ids:
        empty = np.empty(0, dtype=np.uint64)
        return (), empty, empty, {}
    return (
        tuple(ids),
        lookalike.to_uint64(phash_hex),
        lookalike.to_uint64(dhash_hex),
        {media_id: row for row, media_id in enumerate(ids)},
    )


def hash_twin_map(corpus: Corpus, media_ids, reference_ids) -> dict:
    """Return ``{media_id: set of reference ids}`` within hash reach.

    The batched form of "which references does this candidate perceptually
    duplicate": one tiled XOR + popcount over ``candidates x references``
    instead of the whole ``pool x pool`` triangle
    :func:`src.lookalike.detect` scans. A reference set is the dataset plus
    the selection, so the cost is linear in the candidate count.

    Parameters
    ----------
    corpus : Corpus
        The session geometry (see :func:`build_corpus`).
    media_ids : iterable of int
        The candidates to test.
    reference_ids : iterable of int
        The media they are compared against.

    Returns
    -------
    dict
        Only the candidates with at least one twin appear; a candidate is
        never its own twin.
    """
    ids, phash, dhash, rows = corpus.hash_table
    left = [rows[media_id] for media_id in media_ids if media_id in rows]
    right = sorted(
        {rows[media_id] for media_id in reference_ids if media_id in rows}
    )
    if not left or not right:
        return {}
    right_rows = np.array(right, dtype=np.int64)
    reference_p = phash[right_rows]
    reference_d = dhash[right_rows]
    limit = lookalike.similarity_to_distance(lookalike.DEFAULT_SIMILARITY)
    block = max(1, _HASH_CELLS // len(right))
    twins: dict = {}
    for start in range(0, len(left), block):
        tile = np.array(left[start : start + block], dtype=np.int64)
        near = (
            lookalike.hamming_matrix(phash[tile], reference_p) <= limit
        ) & (lookalike.hamming_matrix(dhash[tile], reference_d) <= limit)
        for local, column in zip(*np.nonzero(near)):
            media_id = ids[int(tile[local])]
            other = ids[int(right_rows[column])]
            if other != media_id:
                twins.setdefault(media_id, set()).add(other)
    return twins


def nearest_reference(corpus: Corpus, media_ids, reference_ids) -> dict:
    """Return ``{media_id: (reference_id, cosine)}`` of the closest match.

    The batched form of :func:`_cosines`: one tiled matrix product instead
    of a Python dict comprehension per candidate. At the 100k-candidate
    scale of the composer that loop *was* the request.

    Returns
    -------
    dict
        Only the embedded candidates with at least one embedded reference
        other than themselves appear.
    """
    left = [media_id for media_id in media_ids if media_id in corpus.vectors]
    right = sorted(
        {media_id for media_id in reference_ids if media_id in corpus.vectors}
    )
    if not left or not right:
        return {}
    columns = {media_id: index for index, media_id in enumerate(right)}
    reference = np.stack([corpus.vectors[media_id] for media_id in right])
    block = max(1, _COSINE_CELLS // len(right))
    nearest: dict = {}
    for start in range(0, len(left), block):
        tile = left[start : start + block]
        similarity = (
            np.stack([corpus.vectors[media_id] for media_id in tile])
            @ reference.T
        )
        # A picked candidate is its own reference: mask the diagonal it
        # would otherwise win with a cosine of 1.
        self_columns = np.array(
            [columns.get(media_id, -1) for media_id in tile]
        )
        masked = np.nonzero(self_columns >= 0)[0]
        similarity[masked, self_columns[masked]] = -np.inf
        best = similarity.argmax(axis=1)
        values = similarity[np.arange(len(tile)), best]
        for row, media_id in enumerate(tile):
            cosine = float(values[row])
            if math.isinf(cosine):
                continue
            nearest[media_id] = (right[int(best[row])], cosine)
    return nearest


def build_corpus(dataset, pool, vectors, hashes, depth_vectors=None) -> Corpus:
    """Derive the stable geometry of one composer session.

    Parameters
    ----------
    dataset : list of dict
        The dataset's media dicts.
    pool : list of dict
        Every candidate media dict (no filter applied).
    vectors : dict
        ``{media_id: numpy vector}`` DINOv2 embeddings of both sets.
    hashes : dict
        ``{media_id: (phash, dhash)}`` of both sets (see
        :func:`src.sqlite_store.media_hashes`).
    depth_vectors : dict, optional
        ``{media_id: numpy vector}`` Depth-Anything V2 composition signatures
        of both sets. ``None`` (or empty) leaves the corpus without a depth
        signal — the Proximity fusion then falls back to DINOv2 alone.

    Returns
    -------
    Corpus
        The map layout, the empty zones, the hash groups and the depth
        signatures.
    """
    units = {mid: _unit(vector) for mid, vector in vectors.items()}
    depth_units = {
        mid: _unit(vector) for mid, vector in (depth_vectors or {}).items()
    }
    everything = _unique_items(dataset, pool)
    names = {item["id"]: item["name"] for item in everything}
    ids = [item["id"] for item in everything]
    xy = _layout(ids, units)
    dataset_ids = [item["id"] for item in dataset]
    zones = empty_zones(
        [xy[media_id] for media_id in dataset_ids if media_id in xy],
        [xy[item["id"]] for item in pool if item["id"] in xy],
    )
    return Corpus(
        dataset=list(dataset),
        pool=list(pool),
        vectors=units,
        names=names,
        xy=xy,
        zones=zones,
        hashes=dict(hashes),
        depth_vectors=depth_units,
    )


def _reference_ids(corpus: Corpus, picked) -> list:
    """Return the ids a candidate is compared against (dataset + picked)."""
    return [item["id"] for item in corpus.dataset] + list(picked)


def _cosines(corpus: Corpus, media_id: int, reference_ids) -> dict:
    """Return ``{reference_id: cosine}`` of one candidate, embedded only."""
    vector = corpus.vectors.get(media_id)
    if vector is None:
        return {}
    return {
        other: float(vector @ corpus.vectors[other])
        for other in reference_ids
        if other != media_id and other in corpus.vectors
    }


def _hash_alert(corpus: Corpus, media_id: int, twins) -> dict:
    """Return the "probable duplicate" alert of a hash twin."""
    twin = min(twins)
    vector = corpus.vectors.get(media_id)
    other = corpus.vectors.get(twin)
    cosine = 0.0 if vector is None or other is None else float(vector @ other)
    return {
        "media_id": twin,
        "name": corpus.names.get(twin, ""),
        "similarity": lookalike.DEFAULT_SIMILARITY,
        "cosine": round(cosine, 3),
        "kind": "hash",
    }


def _cosine_alert(corpus: Corpus, nearest) -> dict | None:
    """Return the "close neighbour" alert of a nearest reference, or None."""
    if nearest is None:
        return None
    other, cosine = nearest
    if cosine < dataset_quality.NEAR_DUP_COSINE:
        return None
    return {
        "media_id": other,
        "name": corpus.names.get(other, ""),
        "similarity": int(round(cosine * 100)),
        "cosine": round(cosine, 3),
        "kind": "cosine",
    }


def _alert_of(corpus: Corpus, media_id: int, twins, nearest) -> dict | None:
    """Return one candidate's alert from the batched lookups."""
    group = twins.get(media_id)
    if group:
        return _hash_alert(corpus, media_id, group)
    return _cosine_alert(corpus, nearest.get(media_id))


def _gain_of(nearest, media_id: int) -> float:
    """Return one candidate's diversity gain from the batched lookup."""
    entry = nearest.get(media_id)
    if entry is None:
        return 0.0
    return max(0.0, min(1.0, (1.0 - entry[1]) / GAIN_CEILING))


def near_duplicate(
    corpus: Corpus, media_id: int, reference_ids
) -> dict | None:
    """Return the near-duplicate alert of one candidate, or None.

    A shared perceptual-hash group wins over a cosine match: a re-encoded
    copy is a *probable duplicate*, not merely a close neighbour.

    Returns
    -------
    dict or None
        ``{"media_id", "name", "similarity", "cosine", "kind"}`` where
        ``kind`` is ``"hash"`` or ``"cosine"``.
    """
    references = set(reference_ids) - {media_id}
    twins = hash_twin_map(corpus, [media_id], references)
    if twins.get(media_id):
        return _hash_alert(corpus, media_id, twins[media_id])
    cosines = _cosines(corpus, media_id, references)
    if not cosines:
        return None
    best = max(cosines, key=cosines.get)
    return _cosine_alert(corpus, (best, cosines[best]))


def diversity_gain(corpus: Corpus, media_id: int, reference_ids) -> float:
    """Return how much visual ground a candidate adds, 0-1.

    The cosine distance to the closest media already in the set, mapped
    linearly onto :data:`GAIN_CEILING`. A media without a vector, or a set
    with nothing to compare against, scores a neutral 0.
    """
    cosines = _cosines(corpus, media_id, set(reference_ids) - {media_id})
    if not cosines:
        return 0.0
    distance = 1.0 - max(cosines.values())
    return max(0.0, min(1.0, distance / GAIN_CEILING))


def in_empty_zone(corpus: Corpus, media_id: int) -> bool:
    """Return whether a candidate sits in one of the corpus' empty zones."""
    return media_id in corpus.gap_ids


def _similar_ids(corpus: Corpus, media_ids, picked) -> set:
    """Return the candidates visually close to the selection."""
    nearest = nearest_reference(corpus, media_ids, picked)
    return {
        media_id
        for media_id, (_other, cosine) in nearest.items()
        if cosine >= SIMILAR_COSINE
    }


def _similar_to_selection(corpus: Corpus, media_id: int, picked) -> bool:
    """Return whether a candidate is visually close to the selection."""
    cosines = _cosines(corpus, media_id, set(picked) - {media_id})
    return bool(cosines) and max(cosines.values()) >= SIMILAR_COSINE


def semantic_relevance(query_vector, image_vectors: dict) -> dict:
    """Return ``{media_id: cosine}`` of a text query against the images."""
    if query_vector is None or not image_vectors:
        return {}
    unit_query = _unit(query_vector)
    return {
        media_id: float(_unit(vector) @ unit_query)
        for media_id, vector in image_vectors.items()
    }


def _semantic_keep(relevance: dict) -> set:
    """Return the best-matching media ids of a semantic query."""
    if not relevance:
        return set()
    keep = math.ceil(len(relevance) * SEMANTIC_TOP_FRACTION)
    ranked = sorted(relevance, key=lambda mid: -relevance[mid])
    return set(ranked[: max(1, keep)])


def _is_video(item: dict) -> bool:
    """Return whether a media dict is a video."""
    return is_video_file(f"x.{item['file_extension']}")


def _passes_resolution(item: dict, min_side: int) -> bool:
    """Return whether a media's long side clears the floor (0 = any)."""
    if not min_side:
        return True
    side = max(item.get("width") or 0, item.get("height") or 0)
    return not side or side >= min_side


def _passes_stats(item: dict, filters: Filters) -> bool:
    """Return whether a media clears the blur / noise floors.

    A media the Index never analyzed carries no statistics; it is unknown,
    not flagged, and the checkboxes leave it alone.
    """
    stats = item.get("stats")
    if not stats:
        return True
    if filters.exclude_blur and stats["sharpness"] < image_stats.BLUR_FLOOR:
        return False
    return not (
        filters.exclude_noise
        and stats["cleanliness"] < image_stats.NOISE_FLOOR
    )


def _passes_source(item: dict, filters: Filters) -> bool:
    """Return whether a media matches the favorites / type filters."""
    if filters.favorites_only and not item.get("favorite"):
        return False
    if filters.media_type == MEDIA_TYPE_ANY:
        return True
    wants_video = filters.media_type == MEDIA_TYPE_VIDEO
    return wants_video == _is_video(item)


def _passes_static(item: dict, filters: Filters, score) -> bool:
    """Return whether a candidate passes the filters that need no corpus.

    An unscored media (no row for the selected metric) is never dropped by
    the score floor: a library indexed without the quality step would
    otherwise show an empty grid.
    """
    if score is not None and score < filters.min_score:
        return False
    return (
        _passes_resolution(item, filters.min_side)
        and _passes_stats(item, filters)
        and _passes_source(item, filters)
    )


def _sort_key(filters: Filters, row: dict):
    """Return the ordering key of an annotated candidate row."""
    if filters.sort == SORT_GAIN:
        return (-row["gain"], row["name"].lower())
    if filters.sort == SORT_NAME:
        return (row["name"].lower(),)
    score = row["score"]
    return (-(score if score is not None else -1.0), row["name"].lower())


def candidates(
    corpus: Corpus,
    filters: Filters,
    picked,
    relevance: dict | None = None,
) -> list:
    """Return the annotated, filtered and sorted candidates.

    The pool carries the media the dataset already holds as well: the
    composer opens on the dataset *as it stands*, its media ticked like
    any other pick, so a session resumes where the last one stopped. They
    are flagged ``in_dataset`` and obey every filter, which is what keeps
    a five-thousand-media dataset from burying the candidates.

    A freshly picked candidate — one the user ticked in this session, not
    one that was already in — always survives the filters: hiding an image
    just clicked, because a slider moved, would silently drop it from the
    composition.

    Parameters
    ----------
    corpus : Corpus
        The session geometry (see :func:`build_corpus`).
    filters : Filters
        The left rail and toolbar state.
    picked : set of int
        The media ids currently selected (the dataset's own included).
    relevance : dict, optional
        ``{media_id: cosine}`` of a semantic query; None when the search
        box is empty (or no SigLIP vector is stored).

    Returns
    -------
    list of dict
        One row per surviving candidate, in display order, each carrying
        the media dict under ``"item"`` plus the annotations of
        :func:`annotate` and an ``in_dataset`` flag.
    """
    picked = set(picked)
    references = _reference_ids(corpus, picked)
    pool_ids = [item["id"] for item in corpus.pool]
    # Every candidate is compared against every reference in two batched
    # passes, before the loop: the per-item cosine dict and the whole-pool
    # hash grouping the loop used to trigger were the composer's cost.
    nearest = nearest_reference(corpus, pool_ids, references)
    twins = hash_twin_map(corpus, pool_ids, references)
    similar = (
        _similar_ids(corpus, pool_ids, picked)
        if filters.similar_to_selection
        else None
    )
    semantic = _semantic_keep(relevance) if relevance else None
    member_ids = {item["id"] for item in corpus.dataset}
    rows = []
    for item in corpus.pool:
        media_id = item["id"]
        member = media_id in member_ids
        # Only a *fresh* pick is pinned through the filters. What the
        # dataset already holds is browsed like everything else — the rail
        # must be able to narrow the grid down to what is being looked at.
        pinned = media_id in picked and not member
        score = metric_score(item, filters.metric)
        near = _alert_of(corpus, media_id, twins, nearest)
        gap = media_id in corpus.gap_ids
        if not pinned:
            if not _passes_static(item, filters, score):
                continue
            if semantic is not None and media_id not in semantic:
                continue
            if filters.hide_near_dups and near:
                continue
            if filters.gaps_only and not gap:
                continue
            if similar is not None and media_id not in similar:
                continue
        point = corpus.xy.get(media_id)
        rows.append(
            {
                "item": item,
                "id": media_id,
                "name": item["name"],
                "score": score,
                "gain": _gain_of(nearest, media_id),
                "near_dup": near,
                "in_gap": gap,
                "in_dataset": member,
                "xy": _round_point(point),
            }
        )
    rows.sort(key=lambda row: _sort_key(filters, row))
    return rows


def gap_count(corpus: Corpus) -> int:
    """Return how many candidates sit in an empty zone of the corpus."""
    return len(corpus.gap_ids)


# --- live composition preview ---------------------------------------------


def _mean_quality(items, metric: str) -> float | None:
    """Return the mean 0-100 quality of the scored media of a set."""
    values = [
        score
        for score in (metric_score(item, metric) for item in items)
        if score is not None
    ]
    return sum(values) / len(values) if values else None


def _spread(corpus: Corpus, ids) -> float | None:
    """Return the 0-100 embedding spread of a set of media ids.

    The mean pairwise cosine closes in ``O(n)``: over unit vectors the sum
    of every off-diagonal dot product is ``|sum v|^2 - sum |v|^2``.
    Materialising the ``n x n`` similarity matrix instead — what
    :func:`src.embedding_map.mean_pairwise_distance` needs — stops being
    possible a few thousand media in.
    """
    vectors = [corpus.vectors[i] for i in ids if i in corpus.vectors]
    count = len(vectors)
    if count < 2:
        return None
    stacked = np.stack(vectors)
    total = stacked.sum(axis=0)
    off_diagonal = float(total @ total) - float((stacked * stacked).sum())
    distance = 1.0 - off_diagonal / (count * (count - 1))
    return dataset_quality.spread_score(distance)


def duplicate_alerts(corpus: Corpus, picked) -> list:
    """Return one alert per selected media that duplicates the set."""
    picked = set(picked)
    references = _reference_ids(corpus, picked)
    ids = sorted(picked)
    nearest = nearest_reference(corpus, ids, references)
    twins = hash_twin_map(corpus, ids, references)
    alerts = []
    # One alert per *pair*: both sides of a duplicate are in the selection
    # now that it holds the dataset itself, and counting them twice would
    # double the hygiene penalty of a single problem.
    flagged: set = set()
    for media_id in ids:
        near = _alert_of(corpus, media_id, twins, nearest)
        if near and near["media_id"] not in flagged:
            flagged.add(media_id)
            alerts.append(
                {
                    "media_id": media_id,
                    "name": corpus.names.get(media_id, ""),
                    "near_dup": near,
                }
            )
    return alerts


def _pillars(corpus: Corpus, ids, metric: str) -> dict:
    """Return the quality / diversity / hygiene pillars of one set.

    ``ids`` is the whole set being scored — the projected dataset (the
    selection) for the panel, the dataset as it stands for the baseline
    the delta is read against.
    """
    ids = sorted(set(ids))
    items = [corpus.by_id[i] for i in ids if i in corpus.by_id]
    dups = len(duplicate_alerts(corpus, ids))
    return {
        "quality": _mean_quality(items, metric),
        "diversity": _spread(corpus, ids),
        "hygiene": max(0.0, 100.0 - HYGIENE_PENALTY * dups),
        "duplicates": dups,
    }


def _overall(pillars: dict) -> float | None:
    """Return the weighted 0-100 score over the scorable pillars."""
    weights = dataset_quality.DEFAULT_WEIGHTS
    scored = [
        (pillars[key], weight)
        for key, weight in weights.items()
        if pillars.get(key) is not None
    ]
    total = sum(weight for _, weight in scored)
    if not total:
        return None
    return sum(value * weight for value, weight in scored) / total


def framing_distribution(corpus: Corpus, picked, tags_by_id, buckets) -> list:
    """Return the per-bucket framing split of the projected dataset.

    The selection *is* the projected dataset; each row separates the part
    of it the dataset already holds from the part it would gain, which is
    exactly how the panel stacks its bars.

    Returns
    -------
    list of dict
        ``{"bucket", "base", "added", "total", "share", "under"}``.
    """
    picked = set(picked)
    member_ids = {item["id"] for item in corpus.dataset}
    counts: dict = {}
    for media_id in sorted(picked):
        item = corpus.by_id.get(media_id)
        if item is None:
            continue
        bucket = framing.classify(tags_by_id.get(media_id, ()), buckets)
        key = "base" if media_id in member_ids else "added"
        counts.setdefault(bucket, {"base": 0, "added": 0})[key] += 1
    total = len(picked)
    rows = []
    for bucket in list(buckets) + [framing.UNKNOWN_BUCKET]:
        entry = counts.get(bucket)
        if not entry:
            continue
        count = entry["base"] + entry["added"]
        share = 100.0 * count / total if total else 0.0
        rows.append(
            {
                "bucket": bucket,
                "base": entry["base"],
                "added": entry["added"],
                "total": count,
                "share": share,
                "under": share < FRAMING_FLOOR,
            }
        )
    return rows


def _advice_rows(context: dict) -> list:
    """Return the advice cards, in priority order (see the handoff)."""
    rows = []
    if context["duplicates"]:
        rows.append(
            {
                "tone": "danger",
                "text": (
                    f"{context['duplicates']} selected near-duplicate(s) — "
                    "keep the best of each pair."
                ),
            }
        )
    if context["low_quality"]:
        floor = int(dataset_quality.LOW_QUALITY_FLOOR)
        rows.append(
            {
                "tone": "warn",
                "text": (
                    f"{context['low_quality']} selected image(s) under "
                    f"{floor} in quality — the projected score suffers."
                ),
            }
        )
    if context["under_framing"]:
        joined = ", ".join(context["under_framing"])
        rows.append(
            {
                "tone": "warn",
                "text": (
                    f"Under-represented framing: {joined}. Filter by tag "
                    "to fill it in."
                ),
            }
        )
    if context["gaps"] and context["picked"] < 4:
        rows.append(
            {
                "tone": "info",
                "text": (
                    f"{context['gaps']} candidates cover empty zones of the "
                    'corpus — the "Fill the gaps" button.'
                ),
            }
        )
    if not rows:
        rows.append(
            {"tone": "ok", "text": "Balanced selection — nothing flagged."}
        )
    return rows[:MAX_ADVICE]


def _round_point(point):
    """Return a map point rounded for the wire, or None."""
    if point is None:
        return None
    return [round(point[0], 2), round(point[1], 2)]


def _delta(score, base_score):
    """Return the projected score's move against the current dataset."""
    if score is None or base_score is None:
        return None
    return score - base_score


def sample_points(points, limit: int = MAP_SAMPLE) -> list:
    """Return at most ``limit`` points, evenly strided through the set.

    The coverage map draws where the corpus *is*, not a list of media: a
    regular stride keeps the shape of the cloud and caps what the browser
    has to lay out (see :data:`MAP_SAMPLE`).
    """
    points = list(points)
    if len(points) <= limit:
        return points
    step = len(points) / limit
    return [points[int(index * step)] for index in range(limit)]


def _map_points(corpus: Corpus, ids) -> list:
    """Return the rounded, sampled map points of the media that carry one."""
    return sample_points(
        [
            [round(corpus.xy[i][0], 2), round(corpus.xy[i][1], 2)]
            for i in ids
            if i in corpus.xy
        ]
    )


def preview(
    corpus: Corpus,
    picked,
    metric: str,
    tags_by_id: dict,
    buckets: dict,
    size_range: tuple = dataset_quality.DEFAULT_SIZE_RANGE,
) -> dict:
    """Return the live composition panel of one selection.

    The selection *is* the projected dataset — it opens on the media the
    dataset already holds, and unticking one is how it leaves. Every
    number is recomputed from scratch over it, and the same numbers over
    the dataset as it stands give the delta the grade card shows.

    Parameters
    ----------
    corpus : Corpus
        The session geometry (see :func:`build_corpus`).
    picked : iterable of int
        The selected media ids — the dataset as it would be saved.
    metric : str
        The quality metric of the badges and of the quality pillar.
    tags_by_id : dict
        ``{media_id: [tag names]}`` for the framing classification.
    buckets : dict
        The ``framing_buckets`` section of the auto-build config.
    size_range : tuple, optional
        The recommended ``(min, max)`` dataset size.

    Returns
    -------
    dict
        The payload of ``POST /datasets/{id}/compose/preview``.
    """
    picked = set(picked)
    dataset_ids = [item["id"] for item in corpus.dataset]
    projected = _pillars(corpus, picked, metric)
    base = _pillars(corpus, dataset_ids, metric)
    score = _overall(projected)
    base_score = _overall(base)
    low_quality = sum(
        1
        for media_id in picked
        if (metric_score(corpus.by_id.get(media_id, {}), metric) or 0.0)
        < dataset_quality.LOW_QUALITY_FLOOR
    )
    framing_rows = framing_distribution(corpus, picked, tags_by_id, buckets)
    # The kept part of the selection is what the dataset already holds; the
    # rest is what it would gain. Together they are the projected size.
    kept = len(picked & set(dataset_ids))
    total = len(picked)
    return {
        "score": score,
        "base_score": base_score,
        "delta": _delta(score, base_score),
        "grade": dataset_quality.grade_of(score),
        "pillars": {
            "quality": projected["quality"],
            "diversity": projected["diversity"],
            "hygiene": projected["hygiene"],
            "duplicates": projected["duplicates"],
        },
        "size": {
            "base": kept,
            "picked": total - kept,
            "total": total,
            "min": size_range[0],
            "max": size_range[1],
            "percent": min(
                100.0, 100.0 * total / (size_range[1] + SIZE_HEADROOM)
            ),
            "over": total > size_range[1],
        },
        "framing": framing_rows,
        "dup_alerts": duplicate_alerts(corpus, picked),
        "map": {
            "dataset": _map_points(corpus, dataset_ids),
            "selected": _map_points(corpus, sorted(picked)),
            "zones": [
                {"x": round(z.x, 2), "y": round(z.y, 2), "r": round(z.r, 2)}
                for z in corpus.zones
            ],
            "width": MAP_WIDTH,
            "height": MAP_HEIGHT,
        },
        "advice": _advice_rows(
            {
                "duplicates": projected["duplicates"],
                "low_quality": low_quality,
                "under_framing": [
                    row["bucket"] for row in framing_rows if row["under"]
                ],
                "gaps": gap_count(corpus),
                "picked": len(picked),
            }
        ),
    }
