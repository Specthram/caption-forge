"""Dataset deployment for the SQLite storage mode.

Syncing mirrors a dataset to disk for training: every media that survives
:func:`skip_reason` is written beside a ``<stem>.txt`` caption, and everything
else in the folders the dataset owns is pruned. Sources are never touched, so
a synced folder is always disposable.

Where the files land is decided in exactly one place — :func:`resolve_target`
plus :func:`placements` — and the writer, the status check, the differential
plan (:func:`dataset_plan`) and the prune all read it, so they cannot drift
apart. A dataset's *target* is a relative path typed under the global deploy
root: its last segment (the **leaf**) names the dataset's folder(s), the rest
(the **parent**) is created under the root as-is. Two layouts share that rule:
``folders`` writes the media once into a kohya ``<n>_<leaf>/`` folder naming
its repeat count, ``copies`` duplicates the file inside a single ``<leaf>/``
folder. The choice is per dataset — it describes the trainer that dataset is
being fed to.

Deployment is *differential*: a copy already present with the wanted caption
is left alone, so a re-sync writes only what changed. Scope: one media
(:func:`deploy_media` / :func:`undeploy_media`) or the whole dataset
(:func:`deploy_dataset` / :func:`undeploy_dataset`).

The flow is not one-way: a sidecar edited in the folders can be taken back as
the caption's latest version (:func:`sync_from_destination`), so the next sync
keeps the edit instead of overwriting it.

The caption is the dataset's deploy type at its effective revision, trigger-
word prefix prepended — always written as ``.txt`` whatever the caption
type's own extension. The repeat counts come from the Balance solver as
stored on the dataset; nothing here recomputes them.

Sync state is derived live by diffing the folders against the DB, so it's
correct after a refresh/restart with no stored state. Each media (and the
dataset) carries one of:

* ``RED`` — not synced at all (no image file in the folders);
* ``ORANGE`` — synced but out of date (caption differs, a copy is missing,
  or a stray copy the next sync will prune is still there);
* ``GREEN`` — synced and up to date;
* ``WHITE`` — excluded from the sync (hidden, or solved to zero repeats);
* ``NONE`` — no deploy root configured, so there is nothing to compare.
"""

import re
import shutil
from pathlib import Path

from src import storage
from src import sqlite_store as store
from src.settings import get_deploy_dir

# Synchronization states. The badge a media or dataset shows is the disc in
# ``_BADGE_EMOJI`` for its state.
RED = "red"
ORANGE = "orange"
GREEN = "green"
WHITE = "white"
NONE = "none"

_BADGE_EMOJI = {
    RED: "🔴",
    ORANGE: "🟠",
    GREEN: "🟢",
    WHITE: "⚪",
    NONE: "",
}

# How a repeat count is written to disk (see :func:`placements`). "folders"
# is the kohya convention — one ``20_<leaf>/`` folder per count, the media
# written once; "copies" duplicates the file itself inside one flat folder.
LAYOUT_FOLDERS = "folders"
LAYOUT_COPIES = "copies"
LAYOUTS = (LAYOUT_FOLDERS, LAYOUT_COPIES)

#: What the sibling folder holding silent videos ends on.
NOAUDIO_SUFFIX = "_NOAUDIO"

# Why a media the dataset holds is not written out. Reported per sync so
# the panel can say what it left behind, and where to go fix it.
SKIP_HIDDEN = "hidden"
SKIP_MISSING = "missing"
SKIP_NO_CAPTION = "no_caption"
SKIP_EXCLUDED = "excluded"
SKIP_FPS = "fps"

#: The provenance a caption saved from a deployed sidecar is tagged with.
SOURCE_DEPLOY = "deploy"

# Everything a path segment may not hold, slugified to "-". Windows forbids
# most of it; the rest is kept out so a folder name a human typed stays one
# they can read back.
_UNSAFE_SEGMENT_CHARS = re.compile(r"[^A-Za-z0-9._ -]+")

#: A target segment naming a parent directory — never followed.
_PARENT_SEGMENT = ".."

#: How deep under the root an orphan scan walks looking for stray folders.
_ORPHAN_DEPTH = 4


def deploy_root() -> Path | None:
    """Return the configured deploy root directory, or None when unset."""
    return get_deploy_dir()


def resolve_target(raw: str, fallback: str) -> dict:
    r"""Return a typed target resolved into ``{parent, leaf, rejected}``.

    The one place the target grammar lives (see ``FOLDER-SPEC.md``):
    ``\`` is normalized to ``/``; ``..`` segments and absolute paths are
    dropped — ``rejected`` says so, and the cleaned path is used anyway
    rather than the sync refusing to run; each segment is trimmed and its
    invalid characters slugified to ``-``. An empty target falls back to the
    dataset name, so a dataset always resolves somewhere.

    The last segment is the ``leaf`` — it names the folder(s) the dataset
    writes — and everything before it is the ``parent``, created under the
    root as typed.
    """
    source = str(raw or "").replace("\\", "/")
    rejected = bool(
        re.search(r"(^|/)\.\.(/|$)", source)
        or re.match(r"^([A-Za-z]:)?/", source)
    )
    segments = [
        _UNSAFE_SEGMENT_CHARS.sub("-", segment.strip()).strip(". ")
        for segment in source.split("/")
        if segment.strip() and segment.strip() != _PARENT_SEGMENT
    ]
    segments = [segment for segment in segments if segment]
    if not segments:
        clean = _UNSAFE_SEGMENT_CHARS.sub("-", str(fallback or "").strip())
        return {
            "parent": "",
            "leaf": clean.strip(". ") or "dataset",
            "rejected": rejected,
        }
    return {
        "parent": "/".join(segments[:-1]),
        "leaf": segments[-1],
        "rejected": rejected,
    }


def dataset_target(dataset_id: int) -> dict | None:
    """Return everything a write needs to place a dataset's files.

    ``{root, parent, leaf, rejected, layout, parent_dir}`` — ``parent_dir``
    is ``root/parent``, the folder the ``<n>_<leaf>`` siblings are created
    in. None when no deploy root is configured or the dataset is gone: there
    is nowhere to write, and nothing to compare against.
    """
    root = deploy_root()
    if root is None:
        return None
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        return None
    resolved = resolve_target(dataset["deploy_name"] or "", dataset["name"])
    parent = resolved["parent"]
    return {
        **resolved,
        "root": root,
        "layout": _layout(dataset),
        "parent_dir": (root / parent) if parent else root,
    }


def _rootless_target(dataset_id: int) -> dict | None:
    """Return a dataset's placement rules with no deploy root behind them.

    What :func:`dataset_target` gives minus the paths: enough to lay the very
    same plan out under a directory the caller picks (the zip's staging dir,
    see :func:`stage_dataset`), including when no deploy root is configured at
    all. None when the dataset is gone.
    """
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        return None
    resolved = resolve_target(dataset["deploy_name"] or "", dataset["name"])
    return {
        **resolved,
        "root": None,
        "layout": _layout(dataset),
        "parent_dir": None,
    }


def _layout(dataset) -> str:
    """Return a dataset row's repeats layout, defaulting to kohya folders."""
    try:
        raw = dataset["deploy_layout"]
    except (KeyError, IndexError):
        return LAYOUT_FOLDERS
    return raw if raw in LAYOUTS else LAYOUT_FOLDERS


def dataset_layout(dataset_id: int) -> str:
    """Return how one dataset's repeat counts are written on disk."""
    dataset = store.get_dataset(dataset_id)
    return LAYOUT_FOLDERS if dataset is None else _layout(dataset)


def dataset_dirs(dataset_id: int) -> list:
    """Return the folders a dataset owns on disk right now.

    Every ``<n>_<leaf>``/``<leaf>`` sibling and their ``_NOAUDIO`` twins that
    actually exist under the target's parent — the whole surface a sync owns,
    is allowed to prune, and an undeploy deletes. Layout-agnostic on purpose:
    switching a dataset from repeat folders to flat copies must clean up what
    the other layout left behind.
    """
    target = dataset_target(dataset_id)
    if target is None:
        return []
    return owned_dirs(target["parent_dir"], target["leaf"])


def owned_dirs(parent_dir: Path, leaf: str) -> list:
    """Return the sub-folders of ``parent_dir`` belonging to ``leaf``.

    ``<leaf>``, ``<leaf>_NOAUDIO`` and every ``<n>_`` prefixed form of the
    two. Matched by name rather than listed from the wanted set so a folder
    left by a lowered repeat count is still recognised as ours — which is
    what lets the prune reach it.
    """
    if not parent_dir.is_dir():
        return []
    names = {leaf.casefold(), (leaf + NOAUDIO_SUFFIX).casefold()}
    found = []
    for child in sorted(parent_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name.casefold()
        head, _, rest = name.partition("_")
        if name in names or (head.isdigit() and rest in names):
            found.append(child)
    return found


def repeat_dir_name(repeats: int, leaf: str) -> str:
    """Return the kohya folder a media with ``repeats`` copies sits in."""
    return f"{repeats}_{leaf}"


def _noaudio_leaf(leaf: str) -> str:
    """Return the leaf silent videos are written under when split is on."""
    return leaf + NOAUDIO_SUFFIX


def deploy_split_audio(dataset_id: int) -> bool:
    """Return whether the dataset splits silent videos into ``_NOAUDIO``."""
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        return False
    try:
        return bool(dataset["deploy_split_audio"])
    except (KeyError, IndexError):
        return False


def deploy_prune(dataset_id: int) -> bool:
    """Return whether a sync deletes what no longer belongs in the folders.

    On by default: a synced folder is a mirror, and a mirror that keeps
    what the dataset dropped is not one. Turning it off makes a sync purely
    additive — for a folder something else also writes into.
    """
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        return True
    try:
        return bool(dataset["deploy_prune"])
    except (KeyError, IndexError):
        return True


def _video_has_audio(item: dict) -> bool:
    """Return whether a video item deploys with an audio track.

    A muted clip is rendered ``-an`` (see :func:`src.clips.render`), so it is
    silent regardless of its source. Otherwise the source video is probed;
    anything unreadable is treated as *having* audio, so an undetectable
    video stays in the main folder rather than being quietly set aside.
    """
    clip = item.get("clip")
    if clip and clip.get("mute"):
        return False
    path = item.get("path")
    if not path:
        return True
    # pylint: disable=import-outside-toplevel  # ffmpeg-backed, video only.
    from src import clips

    return bool(clips.probe(path).get("has_audio", True))


def _item_leaf(leaf: str, item: dict, split: bool) -> str:
    """Return the leaf an item writes under (the main one, or ``_NOAUDIO``).

    Only silent videos are diverted, and only when ``split`` is on; images
    and videos that carry audio always stay under the main leaf.
    """
    if split and item.get("is_video") and not _video_has_audio(item):
        return _noaudio_leaf(leaf)
    return leaf


def dataset_deploy_resolution(dataset_id: int) -> int:
    """Return a dataset's deploy resize target (shortest image side, px).

    ``0`` means resizing is disabled and media are deployed verbatim.
    """
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        return 0
    try:
        return max(0, int(dataset["deploy_resolution"]))
    except (TypeError, ValueError, KeyError, IndexError):
        return 0


def deployed_ext(
    file_ext: str, is_video: bool, resolution: int, is_clip: bool = False
) -> str:
    """Return the on-disk extension a media deploys under.

    With a resize resolution set, an image is re-encoded to lossless PNG and a
    video is re-encoded to h264 in an mp4 container (whatever it was muxed in
    before), so both land under a new extension. A *clip* is always produced
    by ffmpeg — it has a segment to trim whether or not anything is resized —
    so it is always an mp4. Everything else keeps its own extension.
    """
    if is_clip:
        return "mp4"
    if resolution and resolution > 0:
        return "mp4" if is_video else "png"
    return file_ext


def _copy_stem(sha256: str, index: int) -> str:
    """Return the filename stem of a media's ``index``-th deployed copy.

    The first copy keeps the plain hash stem; each extra repeat is numbered
    from two, the way a human counts copies — a repeat count of 3 deploys
    ``<hash>``, ``<hash>_2`` and ``<hash>_3``.
    """
    return sha256 if index == 0 else f"{sha256}_{index + 1}"


def _image_name(sha256: str, file_ext: str, index: int = 0) -> str:
    """Return a deployed image filename (``<hash>[_<index>]<ext>``).

    Files are named by their content hash so two media that share a basename
    never collide in the deploy folder.
    """
    suffix = (file_ext or "").lower().lstrip(".")
    suffix = f".{suffix}" if suffix else ""
    return f"{_copy_stem(sha256, index)}{suffix}"


def _caption_name(sha256: str, index: int = 0) -> str:
    """Return a deployed caption filename (``<hash>[_<index>].txt``)."""
    return f"{_copy_stem(sha256, index)}.txt"


def placements(
    parent_dir: Path, leaf: str, item: dict, repeats: int, layout: str
) -> list:
    """Return ``[(folder, image name, caption name)]`` — one entry per copy.

    The single place either layout is spelled out, so the writer, the status
    check, the differential plan and the prune all agree on where a media's
    files belong by construction rather than by three parallel rules:

    * ``folders`` groups the media by repeat count into ``20_<leaf>/``
      siblings at the root of ``parent_dir`` — the trainer reads the count
      off the folder name and the media is written once;
    * ``copies`` writes the media ``repeats`` times side by side inside
      ``<leaf>/``, each copy with its own sidecar.

    A repeat count of zero returns nothing at all: the media is out of the
    train set, and everything it may have left behind is pruned.
    """
    if repeats <= 0:
        return []
    sha256 = item["sha256"]
    file_ext = item.get("file_ext", "")
    if layout == LAYOUT_FOLDERS:
        folder = parent_dir / repeat_dir_name(repeats, leaf)
        return [(folder, _image_name(sha256, file_ext), _caption_name(sha256))]
    folder = parent_dir / leaf
    return [
        (
            folder,
            _image_name(sha256, file_ext, index),
            _caption_name(sha256, index),
        )
        for index in range(repeats)
    ]


def _repeats(item_repeats) -> int:
    """Return a sanitized repeat count.

    Zero is a real answer, not a missing one: the Balance solver drops a
    media out of the train set that way, and a sync then writes none of
    its copies and prunes the ones it left behind. Anything unreadable
    falls back to a single copy.
    """
    if item_repeats is None:
        return 1
    try:
        return max(0, int(item_repeats))
    except (TypeError, ValueError):
        return 1


def _wanted_caption(dataset_id: int, key: str, ext: str) -> str:
    """Return a media's deploy caption text (trigger-word prefixed)."""
    prefix = store.triggerword_prefix(dataset_id)
    text = storage.read_caption(dataset_id, key, ext)
    return f"{prefix}{text}"


def _read_deployed_caption(caption_path: Path) -> str | None:
    """Return a deployed caption file's text, or None when it is absent."""
    if not caption_path.is_file():
        return None
    try:
        return caption_path.read_text(encoding="utf-8")
    except OSError:
        return None


def image_status(
    dataset_id: int,
    key: str,
    ext: str,
    hidden: bool,
    sha256: str | None,
    file_ext: str = "",
    repeats: int = 1,
    wanted: str | None = None,
    is_video: bool = False,
) -> str:
    """Return the deployment state of one media.

    ``repeats`` copies must all be present + up to date (no extra) to be
    :data:`GREEN`. ``wanted`` is the pre-resolved caption (trigger prefix
    included) a page painter passes from a bulk read so 40 cards don't each
    re-query; None resolves it here. ``is_video`` lets a silent video be
    found in the ``_NOAUDIO`` folder too. Returns :data:`NONE`/:data:`WHITE`/
    :data:`RED`/:data:`ORANGE`/:data:`GREEN`.
    """
    target = dataset_target(dataset_id)
    if target is None:
        return NONE
    count = _repeats(repeats)
    if hidden or count == 0:
        return WHITE
    # A silent video may sit in the ``_NOAUDIO`` sibling. The status is
    # audio-agnostic (never probes): the media is looked for under both
    # leaves, so a page paint stays a few disk stats, not an ffprobe.
    item = {"sha256": sha256, "file_ext": file_ext}
    layout = target["layout"]
    parent_dir = target["parent_dir"]
    if wanted is None:
        wanted = _wanted_caption(dataset_id, key, ext)
    states = []
    for leaf in _status_leaves(target["leaf"], is_video):
        spots = placements(parent_dir, leaf, item, count, layout)
        found = [spot for spot in spots if (spot[0] / spot[1]).is_file()]
        stray = _strays(parent_dir, leaf, item, count, layout)
        if not found and not stray:
            continue
        states.append(
            GREEN if _copies_in_sync(spots, wanted) and not stray else ORANGE
        )
    if not states:
        return RED
    # Written under both leaves at once — one of them is a stale leftover.
    return GREEN if states == [GREEN] else ORANGE


def _strays(
    parent_dir: Path, leaf: str, item: dict, repeats: int, layout: str
) -> bool:
    """Return whether a media left copies where it no longer belongs.

    A lowered repeat count, or a switched layout, leaves files behind that
    the next sync will prune — until then the media is out of date, and must
    say so. Bounded on purpose: one extra stat in the flat layout, one
    listing of the sibling folders in the other, never a full walk.
    """
    if layout == LAYOUT_COPIES:
        extra = _image_name(item["sha256"], item["file_ext"], repeats)
        return (parent_dir / leaf / extra).is_file()
    wanted_dir = repeat_dir_name(repeats, leaf) if repeats else ""
    image_name = _image_name(item["sha256"], item["file_ext"])
    return any(
        folder.name != wanted_dir and (folder / image_name).is_file()
        for folder in owned_dirs(parent_dir, leaf)
    )


def _status_leaves(leaf: str, is_video: bool) -> list:
    """Return the leaves a media's deployed copy could be written under.

    Images only ever land under the main leaf; a video could also be under
    the ``_NOAUDIO`` sibling when the dataset splits by audio.
    """
    if is_video:
        return [leaf, _noaudio_leaf(leaf)]
    return [leaf]


def _copies_in_sync(spots: list, wanted: str) -> bool:
    """Return whether every copy a media should have is on disk, current.

    ``spots`` is what :func:`placements` said the media's files are, so a
    layout change reads as "nothing is where it belongs" — which is exactly
    what it is, and what flips the dataset out of date.
    """
    for folder, image_name, caption_name in spots:
        if not (folder / image_name).is_file():
            return False
        if _read_deployed_caption(folder / caption_name) != wanted:
            return False
    return True


def skip_reason(item: dict) -> str:
    """Return why a media is left out of a sync, or an empty string.

    The order is the order the user can act on: a hidden media is a choice
    already made, a missing file cannot be copied, an uncaptioned one would
    train on nothing, a solver-excluded one is the balance speaking, and a
    video alias asking for more frames per second than its source holds
    would have to invent them.
    """
    if item.get("hidden"):
        return SKIP_HIDDEN
    if item.get("missing") or not item.get("path"):
        return SKIP_MISSING
    if _repeats(item.get("repeats", 1)) == 0:
        return SKIP_EXCLUDED
    if not str(item.get("caption") or "").strip():
        return SKIP_NO_CAPTION
    if _upsampled_clip(item):
        return SKIP_FPS
    return ""


def _upsampled_clip(item: dict) -> bool:
    """Return whether a video alias asks for more fps than its source has."""
    clip = item.get("clip")
    if not clip:
        return False
    target = float(clip.get("fps") or 0)
    source = float(item.get("source_fps") or 0)
    return bool(target and source and target > source + 0.01)


def with_captions(dataset_id: int, items: list) -> list:
    """Return the items with their deploy caption resolved on each.

    A caller that already read them in bulk (a page painter, the Deploy view)
    passes them along and nothing is re-queried; anything else is resolved
    here, one media at a time. The text is the *body*, without the trigger
    prefix — that belongs to the write, not to the media.
    """
    return [
        (
            item
            if "caption" in item
            else {
                **item,
                "caption": storage.read_caption(
                    dataset_id, item["key"], item["ext"]
                ),
            }
        )
        for item in items
    ]


def wanted_files(
    dataset_id: int,
    items: list,
    layout: str = "",
    parent_dir: Path | None = None,
) -> dict:
    """Return ``{path: (item, caption path, caption text)}`` for a sync.

    Every file the dataset *should* have on disk, resolved once and reused by
    the writer, the status, the differential plan and the prune — so the four
    can never drift apart. Media the sync skips simply contribute nothing.

    ``parent_dir`` overrides where the ``<n>_<leaf>`` siblings are created —
    the same plan, written somewhere else than the deploy root (see
    :func:`stage_dataset`). Everything else about the placement is unchanged,
    so a staged copy is byte for byte what a sync would have produced.
    """
    target = dataset_target(dataset_id)
    if target is None and parent_dir is not None:
        target = _rootless_target(dataset_id)
    if target is None:
        return {}
    items = with_captions(dataset_id, items)
    layout = layout or target["layout"]
    split = deploy_split_audio(dataset_id)
    prefix = store.triggerword_prefix(dataset_id)
    parent_dir = target["parent_dir"] if parent_dir is None else parent_dir
    wanted: dict = {}
    for item in items:
        if skip_reason(item):
            continue
        leaf = _item_leaf(target["leaf"], item, split)
        text = f"{prefix}{item.get('caption') or ''}"
        repeats = _repeats(item.get("repeats", 1))
        for folder, image_name, caption_name in placements(
            parent_dir, leaf, item, repeats, layout
        ):
            wanted[folder / image_name] = (item, folder / caption_name, text)
    return wanted


def deployed_files(dataset_id: int) -> set:
    """Return every file currently sitting in a dataset's own folders.

    The whole surface a sync owns and is allowed to prune (see
    :func:`dataset_dirs`).
    """
    found: set = set()
    for folder in dataset_dirs(dataset_id):
        found.update(path for path in folder.iterdir() if path.is_file())
    return found


def dataset_plan(dataset_id: int, items: list) -> dict:
    """Return what a sync would do, without writing anything.

    Returns ``{"missing", "stale", "synced", "pruned", "files", "skipped",
    "groups"}`` — the differential plan the panel shows before the write:
    how many files are copied in for the first time, rewritten, left alone
    and deleted, plus the repeat grouping the layout preview reads.
    """
    items = with_captions(dataset_id, items)
    wanted = wanted_files(dataset_id, items)
    on_disk = deployed_files(dataset_id)
    missing = stale = synced = 0
    for path, (_item, caption_path, text) in wanted.items():
        if not path.is_file():
            missing += 1
        elif _read_deployed_caption(caption_path) != text:
            stale += 1
        else:
            synced += 1
    keep = set(wanted) | {spot[1] for spot in wanted.values()}
    skipped: dict = {}
    for item in items:
        reason = skip_reason(item)
        if reason:
            skipped.setdefault(reason, []).append(item["key"])
    groups: dict = {}
    for item in items:
        if not skip_reason(item):
            count = _repeats(item.get("repeats", 1))
            groups[count] = groups.get(count, 0) + 1
    return {
        "missing": missing,
        "stale": stale,
        "synced": synced,
        "pruned": len(on_disk - keep) if deploy_prune(dataset_id) else 0,
        "files": len(wanted),
        "skipped": skipped,
        "groups": groups,
    }


def dataset_status(dataset_id: int, items: list, captions=None) -> str:
    """Return the aggregate deployment state of a dataset.

    ``items`` is one dict per media (``key``/``ext``/``hidden``/``sha256``/
    ``file_ext``/``missing``/``repeats``/``caption``). Returns :data:`NONE`
    (no deploy root), :data:`RED` (nothing written yet), :data:`GREEN` (every
    wanted file present and current, nothing stray) or :data:`ORANGE`.
    """
    del captions  # the caption rides on the item now
    if dataset_target(dataset_id) is None:
        return NONE
    on_disk = deployed_files(dataset_id)
    if not on_disk:
        return RED
    plan = dataset_plan(dataset_id, items)
    if plan["missing"] or plan["stale"] or plan["pruned"]:
        return ORANGE
    return GREEN


def badge_html(status: str) -> str:
    """Return the inline HTML disc for a status (empty for :data:`NONE`)."""
    emoji = _BADGE_EMOJI.get(status, "")
    if not emoji:
        return ""
    return f'<span class="cf-deploy-badge" title="{status}">{emoji}</span>'


def collisions() -> list:
    """Return the deployed datasets that resolve to the very same folders.

    Two datasets sharing a ``parent/leaf`` would write their
    ``<n>_<leaf>/`` siblings into each other and prune each other's files, so
    a sync is refused rather than silently merging them. Returns
    ``[{"path", "datasets": [{"id", "name"}]}]`` — one entry per clashing
    path, empty when the fleet is sound. Compared case-insensitively: the
    filesystem this writes to is.
    """
    root = deploy_root()
    if root is None:
        return []
    seen: dict = {}
    for dataset in store.list_deploy_datasets():
        target = resolve_target(dataset["deploy_name"] or "", dataset["name"])
        path = "/".join(
            part for part in (target["parent"], target["leaf"]) if part
        )
        seen.setdefault(path.casefold(), (path, []))[1].append(
            {"id": dataset["id"], "name": dataset["name"]}
        )
    return [
        {"path": path, "datasets": rows}
        for path, rows in seen.values()
        if len(rows) > 1
    ]


def collision_of(dataset_id: int) -> dict | None:
    """Return the clash a dataset is part of, or None when it writes alone."""
    for clash in collisions():
        if any(row["id"] == dataset_id for row in clash["datasets"]):
            return clash
    return None


def orphan_dirs(max_depth: int = _ORPHAN_DEPTH) -> list:
    """Return folders under the root no deployed dataset claims.

    What an earlier layout, a renamed target or an undeployed dataset left
    behind: folders holding files that no dataset in the deploy list writes
    into any more. Reported, never deleted — the root is a place the user
    also puts things by hand, so the app says what it found and lets them
    decide. Returns ``[{"path", "name", "files", "bytes"}]``, and stops
    ``max_depth`` levels down so a deep tree can't turn a page paint into a
    full disk walk.
    """
    root = deploy_root()
    if root is None or not root.is_dir():
        return []
    owned = {
        str(folder).casefold()
        for dataset in store.list_deploy_datasets()
        for folder in dataset_dirs(dataset["id"])
    }
    found: list = []
    _scan_orphans(root, root, owned, max_depth, found)
    return sorted(found, key=lambda entry: entry["path"])


def _scan_orphans(
    root: Path, folder: Path, owned: set, depth: int, found: list
) -> None:
    """Collect unclaimed file-holding folders under ``folder`` into ``found``.

    A folder holding files is a leaf as far as this is concerned: it is
    either a dataset's, or an orphan — either way there is no reason to walk
    into it.
    """
    if depth <= 0:
        return
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return
    for child in children:
        if not child.is_dir() or str(child).casefold() in owned:
            continue
        files = [path for path in child.iterdir() if path.is_file()]
        if files:
            found.append(
                {
                    "path": str(child),
                    "name": str(child.relative_to(root)).replace("\\", "/"),
                    "files": len(files),
                    "bytes": _size_of(files),
                }
            )
            continue
        _scan_orphans(root, child, owned, depth - 1, found)


def _size_of(paths: list) -> int:
    """Return how many bytes a list of files holds (unreadable ones: 0)."""
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def deploy_dataset(dataset_id: int, items: list) -> dict:
    """Mirror a dataset's visible media into the folders its target names.

    Copies every visible media (``repeats`` copies each) with a ``.txt``
    caption, then prunes anything not belonging to the visible set (hidden,
    removed, stale captions, copies beyond the repeat count). ``items`` is one
    dict per media (``key``/``path``/``ext``/``hidden``/``sha256``/
    ``file_ext``/``missing``/``repeats``); deployed under their hash so
    basenames never collide; hidden/missing skipped. Returns ``{copied,
    written, removed, folder}`` — ``copied`` counts media, ``written`` counts
    files actually touched (differential). Raises ``ValueError`` when no root
    resolves, or when another dataset writes to the same folders.
    """
    target = _writable_target(dataset_id)
    wanted = wanted_files(dataset_id, items)
    written = 0
    for image_path, (item, caption_path, text) in wanted.items():
        image_path.parent.mkdir(parents=True, exist_ok=True)
        written += _sync_copy(
            image_path.parent, item, image_path.name, caption_path.name, text
        )
    keep = set(wanted) | {spot[1] for spot in wanted.values()}
    removed = _prune(dataset_id, keep) if deploy_prune(dataset_id) else 0
    return {
        "copied": len({item["key"] for item, _, _ in wanted.values()}),
        "written": written,
        "removed": removed,
        "folder": str(target["parent_dir"]),
    }


def sync_from_destination(
    dataset_id: int, items: list, caption_type: str
) -> dict:
    """Take the captions edited in the deploy folders back into the database.

    The reverse of :func:`deploy_dataset`, for a text file touched by hand
    (or by another tool) after a sync: each media's deployed sidecar is read,
    its trigger-word prefix and trailing blanks dropped, and when the body
    differs from the database's it is saved as a **new revision** — the
    latest version — so the next sync writes it back instead of overwriting
    it. An unchanged caption costs no revision, and the sidecars are then
    rewritten to the exact text a sync would write (see :func:`_settle`), so
    the dataset reads as up to date rather than stale.

    A dataset that follows the caption's head advances the head, exactly like
    a Save from the caption editor; one pinned on a revision starts a new one
    on top of it and stays pinned there, or the very next sync would put the
    old text back. When a media has several copies (repeats in the flat
    layout, a ``_NOAUDIO`` twin) the most recently edited one wins. An
    emptied file never wipes a caption.

    Returns ``{updated, unchanged, missing, empty}`` counted in media:
    ``missing`` has no sidecar on disk, ``empty`` had its file blanked.
    Raises ``ValueError`` when no root resolves, another dataset writes to
    the same folders, or ``caption_type`` is the virtual tags body, which has
    no revision to append to.
    """
    if caption_type == storage.TAGS_TYPE:
        raise ValueError(
            "The tags body is the media's tag list — edit the tags, not "
            "the file."
        )
    _writable_target(dataset_id)
    prefix = store.triggerword_prefix(dataset_id)
    sidecars: dict = {}
    for item, caption_path, text in wanted_files(dataset_id, items).values():
        sidecars.setdefault(item["key"], (item, text, []))[2].append(
            caption_path
        )
    result = {"updated": 0, "unchanged": 0, "missing": 0, "empty": 0}
    for key, (item, wanted, paths) in sidecars.items():
        found, body = _newest_edit(paths, prefix, item.get("caption") or "")
        if not found:
            result["missing"] += 1
        elif body is None:
            result["unchanged"] += 1
            _settle(paths, wanted)
        elif not body:
            result["empty"] += 1
        else:
            storage.write_caption(
                dataset_id,
                str(key),
                caption_type,
                body,
                scope=_edit_scope(dataset_id, key, caption_type),
                source=SOURCE_DEPLOY,
                message="edited in the deploy folder",
            )
            _settle(paths, f"{prefix}{body}")
            result["updated"] += 1
    return result


def _settle(paths: list, text: str) -> None:
    """Rewrite the sidecars that are not byte for byte ``text``.

    What an editor leaves behind — a final newline, a BOM, a trimmed prefix —
    is not part of the caption, but the sync state compares files exactly, so
    an edit that was taken back would still read as out of date. Only existing
    sidecars are touched (a missing one is the next sync's to create), and a
    file that cannot be written just stays as it is.
    """
    for path in paths:
        if _read_deployed_caption(path) in (None, text):
            continue
        try:
            path.write_text(text, encoding="utf-8")
        except OSError:
            pass


def _newest_edit(paths: list, prefix: str, current: str) -> tuple:
    """Return ``(found, body)`` for one media's deployed sidecars.

    ``found`` is whether any sidecar exists; ``body`` the caption text of the
    most recently modified one that differs from ``current`` (the database's),
    or None when every copy agrees with it.
    """
    found = False
    edits = []
    for path in paths:
        text = _read_deployed_caption(path)
        if text is None:
            continue
        found = True
        body = _strip_prefix(text, prefix)
        if body != current.rstrip():
            edits.append((path.stat().st_mtime, body))
    return found, max(edits)[1] if edits else None


def _strip_prefix(text: str, prefix: str) -> str:
    """Return a deployed caption's body: BOM, trigger prefix, end blanks off.

    An editor that saves a UTF-8 BOM or a final newline must not turn either
    into part of the caption.
    """
    text = text.lstrip("﻿")
    if prefix and text.startswith(prefix):
        text = text[len(prefix) :]
    return text.rstrip()


def _edit_scope(dataset_id: int, key, caption_type: str) -> str:
    """Return the scope an edited sidecar is saved with for this dataset.

    ``dataset`` (a new revision on the pinned one, still pinned) when the
    dataset froze a revision, ``type`` (the head moves on) when it follows.
    """
    caption = store.get_caption(
        int(key), store.get_or_create_caption_type(caption_type)
    )
    assignment = (
        None
        if caption is None
        else store.get_dataset_caption(dataset_id, caption["id"])
    )
    pinned = bool(
        assignment is not None
        and assignment["mode"] == "pinned"
        and assignment["revision_id"]
    )
    return "dataset" if pinned else "type"


def stage_dataset(dataset_id: int, items: list, dest_dir: Path) -> list:
    """Write a dataset's deploy plan under ``dest_dir``; return its folders.

    The same files a sync would produce — layout, repeats, resize, rendered
    clips, trigger-word captions — written somewhere that is *not* the deploy
    root and pruned by nobody. It is what lets the archive be built from a
    dataset that was never synced, and with no deploy root configured at all.
    Returns the folders actually created, in name order.
    """
    dest_dir = Path(dest_dir)
    wanted = wanted_files(dataset_id, items, parent_dir=dest_dir)
    for image_path, (item, caption_path, text) in wanted.items():
        image_path.parent.mkdir(parents=True, exist_ok=True)
        _sync_copy(
            image_path.parent, item, image_path.name, caption_path.name, text
        )
    return sorted(path for path in dest_dir.iterdir() if path.is_dir())


def _writable_target(dataset_id: int) -> dict:
    """Return the dataset's target, refusing to write when it is not safe.

    Two guards, both raising ``ValueError`` so the route turns them into one
    message: no deploy root at all, and a target another dataset also
    resolves to — writing then would have the two mirror into each other.
    """
    target = dataset_target(dataset_id)
    if target is None:
        raise ValueError(
            "No deploy root configured — set a deploy directory in Settings."
        )
    clash = collision_of(dataset_id)
    if clash is not None:
        names = " and ".join(row["name"] for row in clash["datasets"])
        raise ValueError(
            f"{names} both deploy to {clash['path']} — give one of them a "
            "different target before syncing."
        )
    return target


def deploy_media(dataset_id: int, item: dict) -> dict:
    """Sync a single media into the dataset's folders (differential, scoped).

    Writes just this media's copies (image + caption, honoring repeats) and
    prunes only its own leftover extras, leaving other media untouched.
    Hidden/missing writes nothing. ``item`` uses the same keys as
    :func:`deploy_dataset`. Returns ``{written, removed, folder, deployed}``
    (``deployed`` false when skipped). Raises ``ValueError`` when no folder
    resolves.
    """
    target = _writable_target(dataset_id)
    wanted = wanted_files(dataset_id, [item])
    if not wanted:
        return {
            "written": 0,
            "removed": 0,
            "folder": str(target["parent_dir"]),
            "deployed": False,
        }
    written = 0
    for image_path, (one, caption_path, text) in wanted.items():
        image_path.parent.mkdir(parents=True, exist_ok=True)
        written += _sync_copy(
            image_path.parent, one, image_path.name, caption_path.name, text
        )
    keep = set(wanted) | {spot[1] for spot in wanted.values()}
    # Clear whatever this media left elsewhere — its repeat count, the layout
    # or its audio state may have changed since the last sync.
    removed = _prune(dataset_id, keep, only=item["sha256"])
    return {
        "written": written,
        "removed": removed,
        "folder": str(next(iter(wanted)).parent),
        "deployed": True,
    }


def undeploy_media(dataset_id: int, sha256: str, file_ext: str = "") -> dict:
    """Remove every deployed copy of one media from the dataset's folders.

    Deletes the media's image + caption files wherever the layout put them,
    leaving the rest untouched. Returns ``{removed, folder}``.
    """
    del file_ext  # every copy is found by its hash stem, extension included
    target = dataset_target(dataset_id)
    if target is None:
        return {"removed": 0, "folder": ""}
    removed = _prune(dataset_id, set(), only=sha256)
    return {"removed": removed, "folder": str(target["parent_dir"])}


def undeploy_dataset(dataset_id: int) -> dict:
    """Delete every folder a dataset resolved to, and what they held.

    All ``<n>_<leaf>`` siblings and their ``_NOAUDIO`` twins go, then the
    parent directories the target created are removed as far up as they are
    left empty — a dataset that leaves the deploy list leaves no trace of
    itself under the root. Sources are untouched. Returns
    ``{removed, folder}``. Raises ``ValueError`` when no root resolves.
    """
    target = dataset_target(dataset_id)
    if target is None:
        raise ValueError(
            "No deploy root configured — set a deploy directory in Settings."
        )
    removed = _prune(dataset_id, set())
    return {"removed": removed, "folder": str(target["parent_dir"])}


def _target_size(width: int, height: int, resolution: int) -> tuple:
    """Return the downscaled ``(w, h)`` for a shortest-side ``resolution``.

    Downscale only: an image whose shortest side is already at or below the
    target keeps its original size (never upscaled). Otherwise it is scaled so
    the shortest side lands exactly on ``resolution`` and the aspect ratio is
    preserved (the long side rounded to the nearest pixel, at least 1).
    """
    short = min(width, height)
    if resolution <= 0 or short <= resolution:
        return width, height
    if width <= height:
        return resolution, max(1, round(height * resolution / width))
    return max(1, round(width * resolution / height)), resolution


def _oriented_size(img) -> tuple:
    """Return an image's ``(w, h)`` after applying its EXIF orientation.

    Reads only the orientation tag (no full decode); orientations 5-8 swap the
    width and height, matching what :func:`_write_resized_png` bakes in.
    """
    orientation = img.getexif().get(0x0112, 1)
    if orientation in {5, 6, 7, 8}:
        return img.height, img.width
    return img.width, img.height


def _write_resized_png(source: Path, dest: Path, resolution: int) -> None:
    """Write ``source`` to ``dest`` as lossless PNG, downscaled to fit.

    The EXIF orientation is baked into the pixels (PNG carries no orientation
    tag) and the shortest side is reduced to ``resolution`` with a Lanczos
    filter when the image is larger than the target; smaller images are
    re-encoded at their original size.
    """
    # pylint: disable=import-outside-toplevel  # Pillow is only needed here.
    from PIL import Image, ImageOps

    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "CMYK":
            img = img.convert("RGB")
        target = _target_size(img.width, img.height, resolution)
        if target != img.size:
            img = img.resize(target, Image.Resampling.LANCZOS)
        img.save(dest, format="PNG")


def _needs_resize_write(source: Path, dest: Path, resolution: int) -> bool:
    """Return whether a resized copy must be (re)written for ``source``.

    True when the destination is absent or its dimensions no longer match the
    target for the current ``resolution`` (the setting was changed since the
    last sync). Only image headers are read, so this stays cheap.
    """
    if not dest.exists():
        return True
    # pylint: disable=import-outside-toplevel  # Pillow is only needed here.
    from PIL import Image

    try:
        with Image.open(source) as src:
            width, height = _oriented_size(src)
        expected = _target_size(width, height, resolution)
        with Image.open(dest) as out:
            return out.size != expected
    except OSError:
        return True


def _sync_image(
    source: Path, image_dst: Path, resize: bool, resolution: int
) -> int:
    """Write one copy's image when needed; return 1 if a file was written.

    A resized image is (re)written only when missing or stale for the current
    target; an unresized image is copied only when absent.
    """
    if resize:
        if _needs_resize_write(source, image_dst, resolution):
            _write_resized_png(source, image_dst, resolution)
            return 1
        return 0
    if source.is_file() and _needs_copy(source, image_dst):
        shutil.copy2(source, image_dst)
        return 1
    return 0


def _needs_copy(source: Path, image_dst: Path) -> bool:
    """Return whether an unresized image must be (re)copied.

    Missing destination, or a source newer than what was deployed. The source
    can change without its name doing so when it is a virtual composite (a
    watermark-patched media, see :mod:`src.wm_compose`): a regenerated patch
    yields a fresh cache file whose mtime beats the stale deployed copy, so a
    re-sync picks it up. ``shutil.copy2`` preserves the mtime, so an
    unchanged source never re-copies.
    """
    if not image_dst.exists():
        return True
    try:
        return source.stat().st_mtime > image_dst.stat().st_mtime
    except OSError:
        return True


def _sync_copy(
    deploy_dir: Path,
    item: dict,
    image_name: str,
    caption_name: str,
    caption: str,
) -> int:
    """Write one media copy's file (if needed) and its caption file.

    Differential: an unresized media is copied only when absent; a resized
    image or a rendered video is (re)written only when missing or stale; the
    caption is (re)written only when its content differs — an up-to-date copy
    touches disk not at all. Returns files written (0, 1 or 2).
    """
    written = 0
    image_dst = deploy_dir / image_name
    source = Path(item["path"])
    resolution = item.get("resolution") or 0
    if item.get("is_video"):
        written += _sync_video(source, image_dst, item)
    else:
        resize = resolution > 0 and source.is_file()
        written += _sync_image(source, image_dst, resize, resolution)
    caption_dst = deploy_dir / caption_name
    if _read_deployed_caption(caption_dst) != caption:
        caption_dst.write_text(caption, encoding="utf-8")
        written += 1
    return written


def _sync_video(source: Path, video_dst: Path, item: dict) -> int:
    """Write one video copy; return 1 when a file was produced.

    Three cases, in order. A **clip** is *rendered* — trimmed, cropped, put on
    its target frame rate and scaled — because no file of it exists anywhere
    else. A plain video under a resize target is **re-encoded** at that
    resolution, the moving-image equivalent of the PNG downscale images get. A
    plain video with resizing off is **copied** verbatim, as it always was.
    """
    # pylint: disable=import-outside-toplevel  # ffmpeg-backed, video only.
    from src import clips

    clip = item.get("clip")
    if clip:
        if not _needs_video_render(video_dst, item):
            return 0
        return 1 if clips.render(source, video_dst, clip) else 0
    target = _video_target_size(item)
    if target is not None and source.is_file():
        if not _needs_video_render(video_dst, item):
            return 0
        return 1 if clips.transcode(source, video_dst, target) else 0
    if source.is_file() and _needs_copy(source, video_dst):
        shutil.copy2(source, video_dst)
        return 1
    return 0


def _video_target_size(item: dict):
    """Return the ``(w, h)`` a *plain* video is re-encoded at, or None.

    None means "do not re-encode": no resize target, unknown dimensions, or a
    video already at or below it. Downscale-only, exactly like an image (see
    :func:`_target_size`) — deploying a 480p source into a 1280 dataset must
    not blow it up to 1280. The sides are evened because h264 in 4:2:0
    refuses odd dimensions.

    A *clip* never comes through here: it carries the resolution of the
    training profile it was cut for (480 Wan, 512 LTX), and picking that
    profile is choosing the format — the dataset-wide target must not
    override it, in either direction.
    """
    resolution = max(0, int(item.get("resolution") or 0))
    width, height = item.get("width"), item.get("height")
    if resolution <= 0 or not width or not height:
        return None
    scaled = _target_size(int(width), int(height), resolution)
    target = (_even(scaled[0]), _even(scaled[1]))
    return None if target == (int(width), int(height)) else target


def _even(value: int) -> int:
    """Return a dimension rounded down to an even number, at least 2."""
    return max(2, int(value) - (int(value) % 2))


def _needs_video_render(video_dst: Path, item: dict) -> bool:
    """Return whether a video's deployed copy must be (re)produced.

    Missing, or no longer matching what the item now asks for. Comparing the
    *output's own* dimensions and frame count — rather than trusting the
    content hash the file is named after — is what catches the settings that
    are not part of a clip's identity: the deploy resolution, and the training
    profile behind it. Mirrors :func:`_needs_resize_write` for images.
    """
    if not video_dst.exists():
        return True
    # pylint: disable=import-outside-toplevel  # See _sync_video.
    from src import clips

    info = clips.probe(video_dst)
    clip = item.get("clip")
    if clip:
        expected = clips.deploy_size(
            clip["width"], clip["height"], clip.get("short_side") or 0
        )
        if (info["width"], info["height"]) != expected:
            return True
        frames = clips.frames_between(
            clip["range"]["start"], clip["range"]["end"], clip["fps"]
        )
        deployed = clips.frames_between(0.0, info["duration"], info["fps"])
        return abs(deployed - frames) > 1
    target = _video_target_size(item)
    return target is not None and (info["width"], info["height"]) != target


def _prune(dataset_id: int, keep: set, only: str = "") -> int:
    """Delete every deployed file outside ``keep``; return the count.

    The whole surface a sync owns is swept — every ``<n>_<leaf>`` sibling and
    its ``_NOAUDIO`` twin — so a lowered repeat count, a changed layout or a
    media that left the dataset all clean up by the same rule. ``only``
    narrows the sweep to one media's hash, which is what a single-media sync
    is allowed to touch. Folders left empty go too, and so do the parent
    directories the target created above them.
    """
    target = dataset_target(dataset_id)
    if target is None:
        return 0
    removed = 0
    for folder in dataset_dirs(dataset_id):
        for path in list(folder.iterdir()):
            if not path.is_file() or path in keep:
                continue
            if only and not path.stem.startswith(only):
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    for folder in dataset_dirs(dataset_id):
        _rmdir_if_empty(folder)
    _prune_empty_parents(target["root"], target["parent_dir"])
    return removed


def _rmdir_if_empty(folder: Path) -> None:
    """Remove ``folder`` when it holds no files (best effort).

    Keeps a now-unused ``_NOAUDIO`` folder from lingering once the split is
    turned off or its last silent video leaves the dataset.
    """
    try:
        if not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        pass


def _prune_empty_parents(root: Path, folder: Path) -> None:
    """Remove the empty directories a target created, up to the root.

    A nested target (``abc/folder1/test``) creates directories nobody else
    asked for; once the dataset's own folders are gone they are litter. The
    walk stops at the first non-empty directory and never touches the root
    itself — the user put that one there.
    """
    current = folder
    while current != root and root in current.parents:
        try:
            if any(current.iterdir()):
                return
            current.rmdir()
        except OSError:
            return
        current = current.parent
