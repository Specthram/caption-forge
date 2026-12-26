"""Gradio-free auto-build: the Studio's live preview, creation, upgrades.

Wraps the pure engines around the request. The Studio proposes a whole
training set from a library and explains every pick: the selection score,
the coverage map, the clusters and the uncovered zones all come from
:mod:`src.autobuild_studio`, which itself composes :mod:`src.dataset_compose`
(the corpus geometry), :mod:`src.siglip_grounding` (the semantic subject
signal) and :mod:`src.embeddings` (the DINOv2 vectors). No model is loaded
except SigLIP for the semantic query — kept resident between keystrokes and
released with :func:`release_model`, exactly like the composer — so the
preview runs synchronously in the request.
"""

import json
import re
import threading
from dataclasses import replace

import numpy as np

from src import (
    autobuild_studio,
    config,
    dataset_compose,
    dataset_quality,
    depth_embeddings,
    embeddings,
    framing,
    settings,
    siglip_grounding,
)
from src import sqlite_store as store
from src.autobuild_studio import Recipe
from src.media import is_video_file

# The framing presets the Studio's segmented control offers, each a set of
# ratios over the config's framing buckets. "free" ignores framing entirely.
FRAMING_PRESETS = {
    "balanced": {
        "label": "Balanced",
        "ratios": {
            "face": 30,
            "upper_body": 40,
            "full_body": 20,
            "body_part": 10,
        },
    },
    "portraits": {
        "label": "Portraits",
        "ratios": {"face": 55, "upper_body": 35, "full_body": 10},
    },
    "wide": {
        "label": "Wide",
        "ratios": {"full_body": 45, "upper_body": 35, "face": 20},
    },
    "free": {"label": "Free", "ratios": {"any": 100}},
}

# How many best-matching media a suggested-tag query aggregates over.
_SUGGEST_TOP_K = 40

# The live preview's coarse stages, in order. Surfaced to the front-end so
# the recompute overlay names the step in flight (its progress bar) rather
# than spinning blindly — the heavy work of each runs after its event.
_PREVIEW_STAGES = (
    ("pool", "Loading the pool"),
    ("vectors", "Vectors & geometry"),
    ("semantic", "SigLIP relevance"),
    ("select", "Selecting picks"),
    ("assemble", "Assembling"),
)


def _ratios_of(preset: str) -> dict:
    """Return the framing ratios of a preset (falls back to balanced)."""
    entry = FRAMING_PRESETS.get(preset) or FRAMING_PRESETS["balanced"]
    return dict(entry["ratios"])


def _recipe_of(params, buckets: dict) -> Recipe:
    """Build the engine :class:`Recipe` from a request body."""
    return Recipe(
        media_type=params.media_type,
        semantic_q=params.semantic_q or "",
        locked_tags=tuple(params.locked_tags or ()),
        exclude_tags=tuple(params.exclude_tags or ()),
        seed_media_ids=tuple(params.seed_media_ids or ()),
        library_ids=tuple(params.library_ids or ()),
        size=int(params.size),
        metric=params.metric or dataset_compose.quality.DEFAULT_METRIC,
        min_score=float(params.min_score),
        exclude_blur=bool(params.exclude_blur),
        framing_preset=params.framing_preset or "balanced",
        ratios=_ratios_of(params.framing_preset or "balanced"),
        buckets=buckets,
        live=bool(params.live),
        dropped=tuple(params.dropped or ()),
        forced=tuple(params.forced or ()),
        kept=tuple(params.kept or ()),
        rebal=bool(params.rebal),
    )


def _live_tags(recipe: Recipe) -> tuple:
    """Drop locked/excluded tags whose tag no longer exists; report them.

    A saved recipe can name a tag the user has since deleted. Left in, a
    deleted *locked* tag empties the whole build — nothing carries it, so the
    strict include filter cuts every media and the edited dataset opens
    blank. This resolves the recipe's tag names against the live vocabulary,
    keeps only the ones that still exist for filtering, and returns the stale
    names so the panel can explain why they were ignored.

    Returns
    -------
    tuple
        ``(recipe, stale)`` — the recipe with only live tag filters and the
        sorted list of normalized names that no longer exist.
    """
    named = tuple(recipe.locked_tags) + tuple(recipe.exclude_tags)
    if not named:
        return recipe, []
    live = store.existing_normalized_tag_names(named)
    stale = sorted({framing.normalize_tag(name) for name in named} - live)
    if not stale:
        return recipe, []

    def keep(names) -> tuple:
        return tuple(
            name for name in names if framing.normalize_tag(name) in live
        )

    recipe = replace(
        recipe,
        locked_tags=keep(recipe.locked_tags),
        exclude_tags=keep(recipe.exclude_tags),
    )
    return recipe, stale


def _library_scope(recipe: Recipe) -> set | None:
    """Return the media ids the recipe's libraries allow, or None for all."""
    if not recipe.library_ids:
        return None
    allowed: set = set()
    for library_id in recipe.library_ids:
        allowed.update(
            item["id"] for item in store.media_in_library(library_id)
        )
    return allowed


def _pool_of(recipe: Recipe) -> list:
    """Return the pool media dicts for a recipe, type- and scope-filtered.

    Every indexed library media of the chosen type and selected libraries
    with a file on disk: images carry hashes and DINOv2 vectors (the map,
    the diversity), videos are ranked on quality and framing alone. The
    excluded-tag filter runs later (it needs the tags).
    """
    media = store.library_media_set(quality_metric_selected=recipe.metric)
    wants_video = recipe.media_type == dataset_compose.MEDIA_TYPE_VIDEO
    scope = _library_scope(recipe)
    return [
        item
        for item in media
        if not item["missing"]
        and is_video_file(f"x.{item['file_extension']}") == wants_video
        and (scope is None or item["id"] in scope)
    ]


def _drop_excluded_tags(recipe: Recipe, pool: list, tags: dict) -> list:
    """Return the pool with every media carrying an excluded tag removed."""
    if not recipe.exclude_tags:
        return pool
    excluded = {framing.normalize_tag(name) for name in recipe.exclude_tags}
    return [
        item
        for item in pool
        if not (
            excluded
            & {
                framing.normalize_tag(row["name"])
                for row in tags.get(item["id"], [])
            }
        )
    ]


def _keep_required_tags(recipe: Recipe, pool: list, tags: dict) -> list:
    """Return the pool keeping only media that carry every locked tag.

    Locked tags are a hard include filter (the user's "must have these"):
    a media missing any locked tag is cut before scoring, so the selection
    and its coverage map are drawn over the matching media alone.
    """
    if not recipe.locked_tags:
        return pool
    required = {framing.normalize_tag(name) for name in recipe.locked_tags}
    return [
        item
        for item in pool
        if required
        <= {
            framing.normalize_tag(row["name"])
            for row in tags.get(item["id"], [])
        }
    ]


def _dinov2_vectors(ids) -> dict:
    """Return ``{id: numpy vector}`` DINOv2 embeddings for the pool."""
    return {
        media_id: embeddings.blob_to_vector(blob)
        for media_id, blob in store.media_embeddings(
            embeddings.MODEL_ID, ids
        ).items()
    }


# --- pool/geometry reuse across pick edits -------------------------------
# The pool read, the DINOv2 gather and the PCA are the slow part of a
# preview, and they depend only on the recipe's *scope* (type, metric,
# libraries, tag filters) — never on the manual pick edits (drop / force /
# keep / rebalance) that fire a recompute far more often than a knob change.
# A single-entry memo lets a pick edit reuse the last build's pool, corpus
# and per-query SigLIP relevance instead of rereading the whole library. A
# fresh Build recomputes and refills it, so index/quality changes still land.
_POOL_MEMO_LOCK = threading.Lock()
_POOL_MEMO: dict = {}
# The swap strip's own entry: it searches the whole library, whatever the
# recipe's scope. Dropped by the next Build, under the same lock.
_SWAP_MEMO: dict = {}


def _pool_fingerprint(recipe: Recipe) -> tuple:
    """Identity of a recipe's pool-and-geometry work (its scope only)."""
    return (
        recipe.media_type,
        recipe.metric,
        tuple(sorted(recipe.library_ids)),
        tuple(sorted(recipe.exclude_tags)),
        tuple(sorted(recipe.locked_tags)),
    )


def _load_pool(recipe: Recipe) -> tuple:
    """Read and tag-filter the pool. Returns ``(pool, tags, pref)``."""
    pool = _pool_of(recipe)
    tags = store.tags_for_media_bulk([item["id"] for item in pool])
    pref_before = len(pool)
    pool = _drop_excluded_tags(recipe, pool, tags)
    pool = _keep_required_tags(recipe, pool, tags)
    return pool, tags, (pref_before, len(pool))


def _depth_vectors(ids) -> dict:
    """Return ``{id: numpy vector}`` Depth-Anything V2 signatures for a pool.

    Empty when the depth index step has not run over the pool: the corpus
    then carries no composition signal and the Proximity fusion falls back
    to DINOv2 alone.
    """
    return {
        media_id: depth_embeddings.blob_to_vector(blob)
        for media_id, blob in store.media_embeddings(
            depth_embeddings.MODEL_ID, ids
        ).items()
    }


def _corpus_of_pool(pool: list):
    """Build the corpus geometry (DINOv2 + depth + hashes + PCA) of a pool."""
    ids = [item["id"] for item in pool]
    vectors = _dinov2_vectors(ids)
    return dataset_compose.build_corpus(
        [], pool, vectors, store.media_hashes(ids), _depth_vectors(ids)
    )


def _semantic_relevance(query: str, ids) -> dict | None:
    """Return ``{id: cosine}`` of a typed query, or None when unavailable."""
    if not query.strip():
        return None
    model_id = settings.get_grounding_model_id()
    vectors = {
        media_id: embeddings.blob_to_vector(blob)
        for media_id, blob in store.media_embeddings(model_id, ids).items()
    }
    if not vectors:
        return None
    siglip_grounding.load_model(
        settings.get_grounding_model_size(),
        settings.get_grounding_resolution(),
    )
    return dataset_compose.semantic_relevance(
        siglip_grounding.embed_text(query.strip()), vectors
    )


def _select_stages(recipe: Recipe, reuse: bool = False, remember: bool = True):
    """Run pool → corpus → prepare → select, yielding each stage key.

    A generator form of :func:`_select_for`: it yields the key of a stage
    *before* running its work (so a caller can surface the step in flight)
    and returns ``(corpus, candidates, picks, meta, tags, pref)`` on
    exhaustion (``StopIteration.value``); ``pref`` is the ``(before, after)``
    tag pre-filter count.

    With ``reuse`` set and a matching scope, the pool, corpus and cached
    per-query SigLIP relevance come from the memo, so a pick edit reruns
    only ``prepare`` and ``select``; the pool/vectors stages then flash by.
    ``remember`` off leaves the memo alone — for a run that is not the
    Studio's, whose next pick edit would otherwise start cold.
    """
    fingerprint = _pool_fingerprint(recipe)
    with _POOL_MEMO_LOCK:
        hit = (
            _POOL_MEMO
            if reuse and _POOL_MEMO.get("key") == fingerprint
            else None
        )
        pool = hit["pool"] if hit else None
        tags = hit["tags"] if hit else None
        corpus = hit["corpus"] if hit else None
        pref = hit["pref"] if hit else None
        relevance_by_q = dict(hit["relevance"]) if hit else {}

    yield "pool"
    if pool is None:
        pool, tags, pref = _load_pool(recipe)
        relevance_by_q = {}
    ids = [item["id"] for item in pool]
    yield "vectors"
    if corpus is None:
        corpus = _corpus_of_pool(pool)
    yield "semantic"
    query = recipe.semantic_q.strip()
    if query in relevance_by_q:
        relevance = relevance_by_q[query]
    else:
        relevance = _semantic_relevance(recipe.semantic_q, ids)
        relevance_by_q[query] = relevance
    yield "select"
    candidates = autobuild_studio.prepare(
        recipe, pool, tags, corpus.vectors, relevance
    )
    picks, meta = autobuild_studio.select(corpus, candidates, recipe)
    if not remember:
        return corpus, candidates, picks, meta, tags, pref
    with _POOL_MEMO_LOCK:
        if not reuse:
            _SWAP_MEMO.clear()
        _POOL_MEMO.clear()
        _POOL_MEMO.update(
            key=fingerprint,
            pool=pool,
            tags=tags,
            corpus=corpus,
            pref=pref,
            relevance=relevance_by_q,
        )
    return corpus, candidates, picks, meta, tags, pref


def _select_for(
    recipe: Recipe, reuse: bool = False, remember: bool = True
) -> tuple:
    """Run the pool → corpus → prepare → select pipeline for a recipe.

    The shared core of the live preview and the living-dataset upgrades:
    returns ``(corpus, candidates, picks, meta, tags, pref)``. Drives
    :func:`_select_stages` to completion, ignoring the stage keys.
    """
    stages = _select_stages(recipe, reuse, remember)
    outcome: tuple = ()
    try:
        while True:
            next(stages)
    except StopIteration as done:
        outcome = done.value
    return outcome


def run_preview(params) -> dict:
    """Run the Studio selection and return its full live payload."""
    autobuild = config.load_autobuild_config()
    buckets = autobuild.get("framing_buckets") or {}
    recipe = _recipe_of(params, buckets)
    if recipe.size <= 0:
        return _empty_preview()
    recipe, stale = _live_tags(recipe)
    reuse = bool(getattr(params, "reuse_pool", False))
    corpus, candidates, picks, meta, tags, pref = _select_for(recipe, reuse)
    return _assemble(
        recipe, corpus, candidates, picks, meta, tags, pref, stale
    )


def run_preview_events(params):
    """Yield the Studio selection as staged progress events, then result.

    Drives :func:`_select_stages` and emits one ``{"stage", "label",
    "index", "total"}`` event per step (the recompute overlay's progress
    bar), then a final ``{"result": payload}``. Each event announces the
    step about to run, so the client can name the work in flight.
    """
    autobuild = config.load_autobuild_config()
    buckets = autobuild.get("framing_buckets") or {}
    recipe = _recipe_of(params, buckets)
    total = len(_PREVIEW_STAGES)
    index_of = {key: i for i, (key, _label) in enumerate(_PREVIEW_STAGES)}
    label_of = dict(_PREVIEW_STAGES)

    def event(key: str) -> dict:
        return {
            "stage": key,
            "label": label_of[key],
            "index": index_of[key],
            "total": total,
        }

    if recipe.size <= 0:
        yield {"result": _empty_preview()}
        return
    recipe, stale = _live_tags(recipe)
    reuse = bool(getattr(params, "reuse_pool", False))
    corpus, candidates, picks, meta, tags, pref = yield from _emit_stages(
        recipe, event, reuse
    )
    yield event("assemble")
    yield {
        "result": _assemble(
            recipe, corpus, candidates, picks, meta, tags, pref, stale
        )
    }


def _emit_stages(recipe: Recipe, event, reuse: bool = False) -> tuple:
    """Yield each select stage as an event; return the select outcome.

    ``event`` maps a stage key to its wire event. Used with ``yield from``
    so the caller receives the ``(corpus, candidates, picks, meta, tags)``
    return value while the stage events stream through.
    """
    stages = _select_stages(recipe, reuse)
    outcome: tuple = ()
    try:
        while True:
            yield event(next(stages))
    except StopIteration as done:
        outcome = done.value
    return outcome


def _assemble(recipe, corpus, candidates, picks, meta, tags, pref, stale=()):
    """Assemble the preview payload from the selection outcome."""
    by_id = {cand.id: cand for cand in candidates}
    pick_cands = [by_id[mid] for mid in picks if mid in by_id]
    clusters = autobuild_studio.clusters(corpus, pick_cands, recipe)
    cluster = autobuild_studio.cluster_of(clusters)
    zones = autobuild_studio.uncovered_zones(corpus, candidates, picks)
    panel = _panel(recipe, corpus, picks, tags)
    picked_cards = [
        _pick_card(by_id[mid], meta, recipe, corpus, cluster)
        for mid in picks
        if mid in by_id
    ]
    eligible = [cand for cand in candidates if cand.eligible]
    matched = (
        sum(1 for cand in eligible if cand.subject >= 0)
        if not autobuild_studio.subject_active(recipe)
        else sum(
            1
            for cand in candidates
            if cand.subject >= autobuild_studio.ELIGIBILITY_GATE
        )
    )
    return {
        "picks": picked_cards,
        "eligible": len(eligible),
        "pool_size": len(candidates),
        "matched": matched,
        "requested": recipe.size,
        "shortfall": max(0, recipe.size - len(picks)),
        "pref_before": pref[0],
        "pref_after": pref[1],
        "clusters": clusters,
        "zones": zones,
        "map": {
            **_map_points(corpus, candidates, picks, recipe, cluster),
            "zones": zones,
        },
        "proximity": _proximity(corpus, picks),
        "undepthed": _undepthed(corpus, candidates),
        "stale_tags": list(stale),
        "dominant_tag": _dominant_tag(picked_cards),
        "semantic_available": _semantic_available(),
        **panel,
    }


def _undepthed(corpus, candidates) -> int:
    """Return how many in-scope images still lack a composition signature.

    Scoped to the build's own pool — the recipe's libraries and tag filters
    already narrowed ``candidates`` — so the Studio's composition advice
    counts only the media this build would fuse, not the whole database.
    Videos carry no depth signature (images only), so they never count.
    """
    return sum(
        1
        for cand in candidates
        if not cand.is_video and cand.id not in corpus.depth_vectors
    )


def _proximity(corpus, picks) -> dict:
    """Return the Proximity view's fused resemblance graph over the picks.

    A sparse ``[a, b, dino_sim, depth_sim]`` edge list (see
    :func:`src.autobuild_studio.proximity_edges`); node positions and quality
    ride the existing pick cards, so only the links are new on the wire.
    """
    return {
        "floor": autobuild_studio.PROXIMITY_FLOOR,
        "edges": autobuild_studio.proximity_edges(corpus, picks),
    }


def _panel(recipe, corpus, picks, tags):
    """Return the right-panel composition (grade, pillars, framing…).

    Reuses :func:`src.dataset_compose.preview` over the empty base dataset
    and the picks; the map and the zones are recomputed by the Studio
    engine (they are relative to the picks, not to an empty dataset) and
    replace the composer's here.
    """
    names = {
        media_id: [row["name"] for row in tags.get(media_id, [])]
        for media_id in [item["id"] for item in corpus.pool]
    }
    preview = dataset_compose.preview(
        corpus,
        set(picks),
        recipe.metric,
        names,
        recipe.buckets,
        dataset_quality.recommended_size_range(
            config.load_dataset_quality_config(), "character"
        ),
    )
    return {
        "grade": preview["grade"],
        "score": preview["score"],
        "pillars": preview["pillars"],
        "framing": preview["framing"],
        "size": preview["size"],
        "advice": preview["advice"],
    }


def _pick_card(cand, meta, recipe, corpus, cluster) -> dict:
    """Return one picked media as a Studio card."""
    return {
        "media_id": cand.id,
        "name": cand.name,
        "is_video": cand.is_video,
        "favorite": cand.favorite,
        "width": cand.width,
        "height": cand.height,
        "quality": cand.quality,
        "subject": round(cand.subject, 3),
        "gain": round(meta.get(cand.id, {}).get("gain", 0.0), 3),
        "bucket": cand.bucket,
        "cluster": cluster.get(cand.id),
        "reasons": autobuild_studio.reasons_for(cand, meta, recipe),
        "flag": autobuild_studio.flag_for(cand, meta, recipe),
        "xy": _round_point(corpus.xy.get(cand.id)),
    }


def _map_points(corpus, candidates, picks, recipe, cluster) -> dict:
    """Return the coverage map's size and points.

    The picks and the seeds are described one by one in ``points``. The
    plain candidates — the whole library — travel as bare columns
    (``candidates``: parallel ``ids``/``x``/``y``), which keeps the payload
    small; the name of a hovered one is read on demand
    (:func:`media_name`). ``cluster`` maps a pick id to its sub-family
    index, so the front-end can colour picks by cluster.
    """
    picked = set(picks)
    seeds = set(recipe.seed_media_ids)
    points = []
    columns: dict = {"ids": [], "x": [], "y": []}
    for cand in candidates:
        point = _round_point(corpus.xy.get(cand.id))
        if point is None:
            continue
        if cand.id not in seeds and cand.id not in picked:
            columns["ids"].append(cand.id)
            columns["x"].append(point[0])
            columns["y"].append(point[1])
            continue
        points.append(
            {
                "id": cand.id,
                "name": cand.name,
                "xy": point,
                "role": "seed" if cand.id in seeds else "pick",
                "cluster": cluster.get(cand.id),
            }
        )
    return {
        "width": dataset_compose.MAP_WIDTH,
        "height": dataset_compose.MAP_HEIGHT,
        "points": points,
        "candidates": columns,
    }


def media_name(media_id: int) -> str | None:
    """Return a media's display name, or None when it does not exist."""
    media = store.get_media_display(media_id)
    return None if media is None else media["name"]


def _dominant_tag(picks) -> dict | None:
    """Return the tag most picks share, with its share — the trigger hint."""
    counts: dict = {}
    for card in picks:
        for chip in card["reasons"]:
            if chip["icon"] == "#":
                counts[chip["label"]] = counts.get(chip["label"], 0) + 1
    if not counts:
        return None
    name = max(counts, key=lambda key: counts[key])
    if not picks:
        return None
    return {"name": name, "share": round(100.0 * counts[name] / len(picks))}


def _round_point(point):
    """Return a map point rounded for the wire, or None."""
    if point is None:
        return None
    return [round(point[0], 2), round(point[1], 2)]


def _empty_preview() -> dict:
    """Return the zero-state payload (an empty or size-0 recipe)."""
    return {
        "picks": [],
        "eligible": 0,
        "pool_size": 0,
        "matched": 0,
        "requested": 0,
        "shortfall": 0,
        "pref_before": 0,
        "pref_after": 0,
        "clusters": [],
        "zones": [],
        "map": {
            "width": dataset_compose.MAP_WIDTH,
            "height": dataset_compose.MAP_HEIGHT,
            "points": [],
            "candidates": {"ids": [], "x": [], "y": []},
            "zones": [],
        },
        "proximity": {
            "floor": autobuild_studio.PROXIMITY_FLOOR,
            "edges": [],
        },
        "undepthed": 0,
        "stale_tags": [],
        "dominant_tag": None,
        "semantic_available": _semantic_available(),
        "grade": "—",
        "score": None,
        "pillars": {},
        "framing": [],
        "size": {},
        "advice": [],
    }


def _semantic_available() -> bool:
    """Return whether the library carries SigLIP vectors at all."""
    return (
        store.count_media_with_embedding(settings.get_grounding_model_id()) > 0
    )


def suggested_tags(query: str) -> dict:
    """Return the WD14 tags the best semantic matches of a query share.

    The query is embedded with SigLIP, ranked against the library's SigLIP
    vectors, and the WD14 tags of the top matches are counted: a tag on
    most matches is what "red hair on a beach" tends to be tagged as. The
    front-end shows them as clickable chips that become locked subject tags.
    """
    query = (query or "").strip()
    if not query:
        return {"tags": []}
    model_id = settings.get_grounding_model_id()
    blobs = store.media_embeddings(model_id)
    if not blobs:
        return {"tags": []}
    vectors = {
        media_id: embeddings.blob_to_vector(blob)
        for media_id, blob in blobs.items()
    }
    siglip_grounding.load_model(
        settings.get_grounding_model_size(),
        settings.get_grounding_resolution(),
    )
    relevance = dataset_compose.semantic_relevance(
        siglip_grounding.embed_text(query), vectors
    )
    ranked = sorted(relevance, key=lambda mid: -relevance[mid])
    top = ranked[:_SUGGEST_TOP_K]
    if not top:
        return {"tags": []}
    tags = store.tags_for_media_bulk(top)
    counts: dict = {}
    for media_id in top:
        for row in tags.get(media_id, []):
            counts[row["name"]] = counts.get(row["name"], 0) + 1
    ranked_tags = sorted(counts, key=lambda name: (-counts[name], name))
    return {
        "tags": [
            {"name": name, "pct": round(100.0 * counts[name] / len(top))}
            for name in ranked_tags[:12]
        ]
    }


def _swap_pool(recipe: Recipe) -> tuple:
    """Return ``(by_id, ids, matrix)`` the swap strip searches.

    ``matrix`` holds the unit DINOv2 vector of each media of ``ids``. Kept
    until the next Build, and taken from the Studio's own pool when that
    one already spans the whole library: opening a strip never rereads it.
    """
    key = _pool_fingerprint(recipe)
    with _POOL_MEMO_LOCK:
        if _SWAP_MEMO.get("key") == key:
            return _SWAP_MEMO["search"]
        shared = dict(_POOL_MEMO) if _POOL_MEMO.get("key") == key else None
    if shared:
        pool, vectors = shared["pool"], shared["corpus"].vectors
    else:
        pool = _pool_of(recipe)
        vectors = _dinov2_vectors([item["id"] for item in pool])
    ids = list(vectors)
    matrix = np.stack([vectors[mid] for mid in ids]) if ids else np.empty(0)
    if ids:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms > 0, norms, 1.0)
    search = ({item["id"]: item for item in pool}, ids, matrix)
    with _POOL_MEMO_LOCK:
        _SWAP_MEMO.clear()
        _SWAP_MEMO.update(key=key, search=search)
    return search


def neighbors(params) -> dict:
    """Return replacement candidates for a pick: visual neighbours or a search.

    The ``⇄`` swap strip. With no query it returns the 3 DINOv2-closest
    candidates that are not themselves picks (``exclude_ids``). With a ``q``
    it instead re-ranks the eligible candidates by WD14 tag and file-name
    match (top 5, cosine distance as the tie-break), so the user can steer
    the swap toward a specific variation. Images only.
    """
    metric = params.metric or dataset_compose.quality.DEFAULT_METRIC
    recipe = Recipe(media_type=params.media_type, metric=metric)
    by_id, ids, matrix = _swap_pool(recipe)
    if params.media_id not in ids:
        return {"neighbors": []}
    exclude = set(params.exclude_ids or ()) | {params.media_id}
    cosines = matrix @ matrix[ids.index(params.media_id)]
    cosine_of = {
        media_id: cosine
        for media_id, cosine in zip(ids, cosines.tolist())
        if media_id not in exclude
    }
    query = (getattr(params, "q", "") or "").strip().lower()
    if query:
        ranked = _neighbor_search(query, by_id, cosine_of)
    else:
        ranked = [
            (media_id, "visual neighbour")
            for media_id in sorted(cosine_of, key=lambda mid: -cosine_of[mid])[
                :3
            ]
        ]
    return {
        "neighbors": [
            {
                "media_id": media_id,
                "name": by_id[media_id]["name"],
                "cosine": round(cosine_of.get(media_id, 0.0), 3),
                "quality": dataset_compose.metric_score(
                    by_id[media_id], metric
                ),
                "why": why,
            }
            for media_id, why in ranked
        ]
    }


def _neighbor_search(query: str, by_id: dict, cosine_of: dict) -> list:
    """Return ``(id, why)`` of the top tag/name matches for a swap query.

    Tokenised query; a candidate scores 2 per WD14 tag a token is a
    substring of, plus 1 for a file-name hit, cosine distance breaking ties.
    Only candidates scoring above zero survive; top 5.
    """
    tokens = [tok for tok in re.split(r"[^a-z0-9_]+", query) if tok]
    if not tokens:
        return []
    tags = store.tags_for_media_bulk(list(cosine_of))
    scored = []
    for media_id in cosine_of:
        names = [row["name"].lower() for row in tags.get(media_id, [])]
        matched = [tok for tok in tokens if any(tok in name for name in names)]
        name_hit = any(
            tok in by_id[media_id]["name"].lower() for tok in tokens
        )
        score = len(matched) * 2 + (1 if name_hit else 0)
        if score <= 0:
            continue
        why = (
            " ".join(f"#{tok}" for tok in matched) if matched else "name match"
        )
        scored.append((score, cosine_of[media_id], media_id, why))
    scored.sort(key=lambda row: (-row[0], -row[1]))
    return [(media_id, why) for _score, _cos, media_id, why in scored[:5]]


def release_model() -> None:
    """Unload the SigLIP checkpoint the semantic search kept resident."""
    siglip_grounding.unload_model()


def _recipe_from_dict(data: dict) -> Recipe:
    """Rebuild an engine :class:`Recipe` from a stored recipe blob."""
    preset = data.get("framing_preset") or "balanced"
    return Recipe(
        media_type=data.get("media_type", "img"),
        semantic_q=data.get("semantic_q", "") or "",
        locked_tags=tuple(data.get("locked_tags") or ()),
        exclude_tags=tuple(data.get("exclude_tags") or ()),
        seed_media_ids=tuple(data.get("seed_media_ids") or ()),
        library_ids=tuple(data.get("library_ids") or ()),
        size=int(data.get("size", 50)),
        metric=data.get("metric") or dataset_compose.quality.DEFAULT_METRIC,
        min_score=float(data.get("min_score", 60.0)),
        exclude_blur=bool(data.get("exclude_blur", True)),
        framing_preset=preset,
        ratios=_ratios_of(preset),
        buckets=config.load_autobuild_config().get("framing_buckets") or {},
        live=bool(data.get("live", True)),
        dropped=tuple(data.get("dropped") or ()),
        forced=tuple(data.get("forced") or ()),
        kept=tuple(data.get("kept") or ()),
        rebal=bool(data.get("rebal", False)),
    )


def _upgrade_reason(cand, gain: float, out_quality) -> str:
    """Return why an incoming candidate beats the member it replaces."""
    if any(cand.signals.get(key) for key in ("semantic", "seed")):
        return "stronger subject match"
    if cand.quality is not None and (
        out_quality is None or cand.quality > out_quality
    ):
        return "higher quality"
    if gain >= 0.5:
        return "adds visual variety"
    return "the recipe now prefers this pick"


def compute_upgrades(dataset_id: int) -> dict:
    """Replay a dataset's living recipe and return the proposed swaps.

    An upgrade is a candidate the recipe would now pick that is not in the
    dataset, paired with the member the recipe would now drop (weakest
    first). Nothing is applied — the caller confirms.
    """
    stored = store.get_autobuild_recipe(dataset_id)
    if stored is None or not stored["live"]:
        return {"dataset_id": dataset_id, "upgrades": []}
    recipe = _recipe_from_dict(stored["recipe"])
    _corpus, candidates, picks, meta, _tags, _pref = _select_for(
        recipe, remember=False
    )
    by_id = {cand.id: cand for cand in candidates}
    members = store.media_in_dataset(dataset_id)
    member_ids = {item["id"] for item in members}
    member_quality = {
        item["id"]: dataset_compose.metric_score(item, recipe.metric)
        for item in members
    }
    member_name = {item["id"]: item["name"] for item in members}
    incoming = [mid for mid in picks if mid not in member_ids]
    outgoing = sorted(
        (mid for mid in member_ids if mid not in set(picks)),
        key=lambda mid: (
            member_quality.get(mid) is not None,
            member_quality.get(mid) or 0.0,
            mid,
        ),
    )
    upgrades = []
    for in_id, out_id in zip(incoming, outgoing):
        pick = by_id.get(in_id)
        if pick is None:
            continue
        gain = meta.get(in_id, {}).get("gain", 0.0)
        upgrades.append(
            {
                "out_media_id": out_id,
                "out_name": member_name.get(out_id, ""),
                "out_quality": member_quality.get(out_id),
                "in_media_id": in_id,
                "in_name": pick.name,
                "in_quality": pick.quality,
                "reason": _upgrade_reason(
                    pick, gain, member_quality.get(out_id)
                ),
                "gain": round(gain, 3),
            }
        )
    return {"dataset_id": dataset_id, "upgrades": upgrades}


def apply_upgrades(dataset_id: int, swaps) -> dict:
    """Apply the ``out → in`` swaps to a dataset; return how many landed.

    The outgoing media are only unlinked from the dataset — they stay in
    the library.
    """
    applied = 0
    for swap in swaps:
        out_id = int(swap["out_media_id"])
        in_id = int(swap["in_media_id"])
        store.remove_media_ids_from_dataset(dataset_id, [out_id])
        store.add_media_ids_to_dataset(dataset_id, [in_id])
        applied += 1
    return {"applied": applied}


def upgrades_summary() -> dict:
    """Return the upgrade count of every living dataset (banner source)."""
    summary = []
    for row in store.live_autobuild_recipes():
        result = compute_upgrades(row["dataset_id"])
        count = len(result["upgrades"])
        if count:
            summary.append({"dataset_id": row["dataset_id"], "count": count})
    return {"datasets": summary}


def create(name: str, selection: list[int], recipe: dict | None) -> int:
    """Create a dataset from a selection and store its Studio recipe.

    Raises
    ------
    ValueError
        On an empty/duplicate name (propagated from the store).
    """
    dataset_id = store.create_dataset(name)
    store.add_media_ids_to_dataset(dataset_id, selection)
    if recipe is not None:
        store.save_autobuild_recipe(
            dataset_id, json.dumps(recipe), bool(recipe.get("live", True))
        )
    return dataset_id


def get_recipe(dataset_id: int) -> dict:
    """Return a dataset's stored Studio recipe for re-editing.

    ``{"recipe": <blob or None>, "live": bool}`` — ``recipe`` is None when
    the dataset was not built by the Studio (nothing to reopen).
    """
    stored = store.get_autobuild_recipe(dataset_id)
    if stored is None:
        return {"recipe": None, "live": False}
    return {"recipe": stored["recipe"], "live": stored["live"]}


def update(dataset_id: int, selection: list[int], recipe: dict | None) -> int:
    """Replace a dataset's media with a Studio selection; re-store its recipe.

    The re-edit's "overwrite" save: members absent from ``selection`` are
    unlinked (their files and captions are left intact), the selection is
    linked, and the recipe replaces the stored one. The dataset's id and
    name are untouched.
    """
    keep = set(selection)
    current = {item["id"] for item in store.media_in_dataset(dataset_id)}
    stale = [media_id for media_id in current if media_id not in keep]
    if stale:
        store.remove_media_ids_from_dataset(dataset_id, stale)
    store.add_media_ids_to_dataset(dataset_id, selection)
    if recipe is not None:
        store.save_autobuild_recipe(
            dataset_id, json.dumps(recipe), bool(recipe.get("live", True))
        )
    return dataset_id
