"""Deploy routes: the deploy list, its differential syncs and its zip.

One global root holds what the datasets on the *deploy list* write into, and
a sync *mirrors* a dataset into the folders its target resolves to: only what
changed is written, sources are never touched, and an undeploy deletes those
folders and takes the dataset back off the list. Everything the view shows —
the per-dataset state, the differential plan, what the write would leave out
— is derived live by diffing the database against the folders, so a restart
or an edit made outside the app never leaves a stale badge behind.

The list is opt-in: a dataset gets a tile once it is added, which is what
keeps the page readable with a hundred datasets in the library.

The repeat counts come from the Balance solver as stored on the dataset; a
sync reads them, it never recomputes them.
"""

import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from server.jobs import manager
from server.schemas import (
    DeployBody,
    DeployMediaBody,
    DeploySettingsBody,
    DeployTargetBody,
    DeployTriggerBody,
)
from src import deploy as deploy_engine
from src import os_paths
from src import settings as app_settings
from src import sqlite_store as store
from src import storage, wm_compose
from src.zip import create_multi_zip_archive

router = APIRouter(prefix="/api/deploy", tags=["deploy"])


def _caption_type(dataset_id: int, fallback: str) -> str:
    """Return which caption body this dataset's sidecars carry."""
    chosen = store.get_deploy_target(dataset_id)["caption_type"]
    return chosen or fallback or "txt"


def _captions(dataset_id: int, media_ids: list, caption_type: str) -> dict:
    """Return ``{media_id: text}`` for a whole dataset, in one query.

    The virtual ``tags`` type has no revision — its text *is* the media's tag
    list, joined the way a sidecar would read it.
    """
    if caption_type == storage.TAGS_TYPE:
        return {
            media_id: ", ".join(row["name"] for row in rows)
            for media_id, rows in store.tags_for_media_bulk(media_ids).items()
        }
    type_id = store.get_or_create_caption_type(caption_type)
    return store.dataset_captions_bulk(dataset_id, media_ids, type_id)


def _deploy_items(dataset_id: int, caption_type: str = "") -> list[dict]:
    """Return the per-media items the deploy engine expects.

    Adapts :func:`src.storage.list_media` dicts to the deploy shape (the
    active ``caption_type`` resolved as ``ext``, ``file_extension`` mapped to
    the on-disk deployed extension as ``file_ext``). The dataset's deploy
    ``resolution`` (shortest-side resize target, ``0`` when off) rides along on
    every item, and images deployed under a resolution take a ``png``
    extension since they are re-encoded losslessly.

    Watermark patches are applied here too: a media with patched zones deploys
    its *composited* image (patches pasted over the original — the source file
    itself is untouched).

    A *video alias* rides along as ``clip``: its ``path`` is the source video
    (a clip owns no file), and the spec is what tells the copier to render the
    segment with ffmpeg instead of copying the whole take.

    The caption body rides along too, read for the whole dataset in one query
    — the engine needs it to know what to write *and* whether the media has
    anything to say at all.
    """
    caption_type = _caption_type(dataset_id, caption_type)
    resolution = deploy_engine.dataset_deploy_resolution(dataset_id)
    media_list = storage.list_media(dataset_id)
    ids = [int(media["key"]) for media in media_list]
    zones_by = store.zones_bulk(ids)
    clips_by = store.clip_specs_bulk(ids)
    texts = _captions(dataset_id, ids, caption_type)
    items = []
    for media in media_list:
        media_id = int(media["key"])
        path = media["path"]
        clip = clips_by.get(media_id)
        file_ext = deploy_engine.deployed_ext(
            media["file_extension"],
            media["is_video"],
            resolution,
            is_clip=clip is not None,
        )
        zones = zones_by.get(media_id, [])
        # Compositing produces a still PNG, which a video's deploy path must
        # never be handed: it would be re-encoded as a one-frame movie. A
        # video's patches are simply not applied on the way out.
        if path and zones and not media["is_video"]:
            composed = wm_compose.ensure_composed(path, media["sha256"], zones)
            if composed is not None:
                path = str(composed)
                if not resolution:
                    file_ext = "png"
        items.append(
            {
                "key": media["key"],
                "name": media["name"],
                "path": path,
                "ext": caption_type,
                "caption": texts.get(media_id, ""),
                "hidden": media["hidden"],
                "sha256": media["sha256"],
                "file_ext": file_ext,
                "is_video": media["is_video"],
                "clip": clip,
                "source_fps": media["source_fps"],
                "width": media["width"],
                "height": media["height"],
                "resolution": resolution,
                "missing": media["missing"],
                "repeats": media["repeats"],
            }
        )
    return items


def _slashes(path) -> str:
    """Return a path with forward slashes, the way the panel prints them."""
    return str(path).replace("\\", "/")


def _resolved_path(dataset_id: int) -> str:
    """Return the folder pattern a dataset writes into, for display.

    ``D:/training/abc/{repeats}_test/`` in the kohya layout — the ``{repeats}``
    placeholder standing for the one folder per distinct repeat count — or
    ``D:/training/abc/test/`` when the copies land flat.
    """
    target = deploy_engine.dataset_target(dataset_id)
    if target is None:
        return ""
    leaf = target["leaf"]
    if target["layout"] == deploy_engine.LAYOUT_FOLDERS:
        leaf = "{repeats}_" + leaf
    return f"{_slashes(target['parent_dir'])}/{leaf}/"


def _collision(dataset_id: int) -> dict | None:
    """Return the clash blocking a dataset's sync, in the view's words."""
    clash = deploy_engine.collision_of(dataset_id)
    if clash is None:
        return None
    return {
        "path": clash["path"],
        "datasets": [row["name"] for row in clash["datasets"]],
    }


@router.get("/settings")
def get_settings() -> dict:
    """Return the machine-wide deploy settings (the root, and only it)."""
    root = deploy_engine.deploy_root()
    return {"root": str(root) if root else ""}


@router.put("/settings")
def put_settings(body: DeploySettingsBody) -> dict:
    """Replace the deploy root."""
    if body.root is not None:
        app_settings.save_settings(
            {**app_settings.load_settings(), "deploy_dir": body.root.strip()}
        )
    return get_settings()


@router.get("/fleet")
def get_fleet(caption_type: str = "") -> dict:
    """Return the workspace's frame: the root, the roll, the clashes.

    Deliberately cheap — no folder is walked, no plan is computed. The view
    draws its tiles from the datasets marked ``deployed`` in one fast
    round-trip, then fills each one in from :func:`get_state`, so a slow disk
    shows a progress bar rather than a blank screen. The datasets that are
    *not* on the list ride along too, with what the "add a dataset" picker
    prints beside a name.
    """
    type_id = store.get_or_create_caption_type(caption_type or "txt")
    counts = store.dataset_caption_counts(type_id)
    empty = {"media": 0, "uncaptioned": 0}
    return {
        "root": str(deploy_engine.deploy_root() or ""),
        "datasets": [
            {
                "id": dataset["id"],
                "name": dataset["name"],
                "deployed": bool(dataset["deploy_enabled"]),
                **counts.get(dataset["id"], empty),
            }
            for dataset in store.list_datasets()
        ],
        "collisions": deploy_engine.collisions(),
    }


@router.get("/state")
def get_state(dataset_id: int, caption_type: str = "") -> dict:
    """Return one dataset's tile, diffed against its folders.

    One dataset per request on purpose: the diff walks the deployed folders,
    so the list is scanned one tile at a time and the view can report how far
    it has got. This *is* the rescan — there is no stored state to refresh.
    """
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="unknown dataset")
    return _state_of(dataset, caption_type)


def _state_of(dataset, caption_type: str) -> dict:
    """Return one dataset's tile: its state, its counts and its spec."""
    dataset_id = dataset["id"]
    target = store.get_deploy_target(dataset_id)
    items = _deploy_items(dataset_id, caption_type)
    plan = deploy_engine.dataset_plan(dataset_id, items)
    status = deploy_engine.dataset_status(dataset_id, items)
    skipped = plan["skipped"]
    return {
        "id": dataset_id,
        "name": dataset["name"],
        "deployed": bool(dataset["deploy_enabled"]),
        "target": target["target"],
        "layout": target["layout"],
        "path": _resolved_path(dataset_id),
        "status": status,
        "counts": {
            "synced": plan["synced"],
            "stale": plan["stale"],
            "missing": plan["missing"],
            "hidden": len(skipped.get(deploy_engine.SKIP_HIDDEN, [])),
        },
        "files": plan["files"],
        "media": len(items),
        "resolution": target["resolution"],
        "caption_type": _caption_type(dataset_id, caption_type),
        "split": target["split"],
        "trigger": store.triggerword_prefix(dataset_id).strip(),
        "size_bytes": _size_on_disk(dataset_id),
        "last_run": store.last_deploy_run(dataset_id),
        "collision": _collision(dataset_id),
    }


def _size_on_disk(dataset_id: int) -> int:
    """Return how many bytes a dataset's deployed folders hold."""
    total = 0
    for path in deploy_engine.deployed_files(dataset_id):
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


@router.get("/status")
def deploy_status(dataset_id: int, caption_type: str = "") -> dict:
    """Return the dataset's aggregate deploy state and folder path."""
    items = _deploy_items(dataset_id, caption_type)
    plan = deploy_engine.dataset_plan(dataset_id, items)
    return {
        "status": deploy_engine.dataset_status(dataset_id, items),
        "folder": _resolved_path(dataset_id) or None,
        "media": len(items),
        "files": plan["files"],
        "excluded": sum(len(keys) for keys in plan["skipped"].values()),
    }


@router.get("/target")
def get_target(dataset_id: int, caption_type: str = "") -> dict:
    """Return one dataset's deploy panel: target, plan, exclusions, history."""
    items = _deploy_items(dataset_id, caption_type)
    plan = deploy_engine.dataset_plan(dataset_id, items)
    by_key = {item["key"]: item for item in items}
    resolved = deploy_engine.dataset_target(dataset_id)
    return {
        "target": store.get_deploy_target(dataset_id),
        "root": _slashes(deploy_engine.deploy_root() or ""),
        "parent": resolved["parent"] if resolved else "",
        "leaf": resolved["leaf"] if resolved else "",
        "rejected": bool(resolved and resolved["rejected"]),
        "path": _resolved_path(dataset_id),
        "trigger": store.triggerword_prefix(dataset_id).strip(),
        "status": deploy_engine.dataset_status(dataset_id, items),
        "collision": _collision(dataset_id),
        "plan": {
            "missing": plan["missing"],
            "stale": plan["stale"],
            "synced": plan["synced"],
            "pruned": plan["pruned"],
            "files": plan["files"],
        },
        # The layout preview reads this: "20_test/ · 12 imgs" per line, or
        # the originals/copies split of the flat layout.
        "groups": [
            {"repeats": count, "media": number}
            for count, number in sorted(
                plan["groups"].items(), key=lambda pair: -pair[0]
            )
        ],
        "excluded": [
            {
                "reason": reason,
                "media": [
                    {
                        "key": key,
                        "name": by_key[key]["name"],
                        "thumb": f"/api/media/{key}/thumb",
                    }
                    for key in keys
                ],
            }
            for reason, keys in sorted(plan["skipped"].items())
        ],
        "runs": store.deploy_runs(dataset_id),
    }


@router.put("/target")
def put_target(body: DeployTargetBody) -> dict:
    """Patch one dataset's deploy target; return the panel as it now reads."""
    store.set_deploy_target(
        body.dataset_id,
        target=body.target,
        layout=body.layout,
        resolution=body.resolution,
        caption_type=body.caption_type,
        split=body.split,
        prune=body.prune,
    )
    return get_target(body.dataset_id)


@router.put("/trigger")
def put_trigger(body: DeployTriggerBody) -> dict:
    """Replace a dataset's trigger words with the panel's prefix field.

    The field is one comma-separated line, so it is read as the whole list:
    words it dropped are detached (the word itself survives for other
    datasets), new ones attached in the order they were typed.
    """
    wanted = [word.strip() for word in body.words.split(",") if word.strip()]
    current = store.dataset_triggerwords(body.dataset_id)
    for row in current:
        if row["name"] not in wanted:
            store.remove_triggerword_from_dataset(
                body.dataset_id, row["triggerword_id"]
            )
    have = {row["name"] for row in current}
    for word in wanted:
        if word not in have:
            store.add_triggerword_to_dataset(body.dataset_id, word)
    return get_target(body.dataset_id)


@router.post("/add")
def add_to_list(body: DeployBody) -> dict:
    """Put a dataset on the deploy list; return its tile.

    Nothing is written yet — the dataset shows up as "never synced" until a
    sync runs, which is the point of the list being opt-in.
    """
    dataset = store.get_dataset(body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="unknown dataset")
    store.set_deploy_enabled(body.dataset_id, True)
    return get_state(body.dataset_id)


@router.post("/dataset")
def deploy_dataset(body: DeployBody, caption_type: str = "") -> dict:
    """Enqueue a differential sync of a dataset; return its job id."""
    clash = _collision(body.dataset_id)
    if clash is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"{' and '.join(clash['datasets'])} both deploy to "
                f"{clash['path']} — give one of them a different target."
            ),
        )
    items = _deploy_items(body.dataset_id, caption_type)

    def run(_progress) -> dict:
        result = deploy_engine.deploy_dataset(body.dataset_id, items)
        _log(body.dataset_id, result)
        return result

    job = manager.submit("deploy", f"Sync dataset {body.dataset_id}", run)
    return {"job_id": job.id}


@router.post("/from-destination")
def sync_from_destination(body: DeployBody, caption_type: str = "") -> dict:
    """Take the captions edited in the deploy folders back as the latest.

    The reverse of a sync: what was typed in a deployed ``.txt`` becomes the
    caption's newest version, so the next sync keeps it. Light enough to run
    inline (a few small reads, a write per edited caption) rather than as a
    job.
    """
    items = _deploy_items(body.dataset_id, caption_type)
    try:
        result = deploy_engine.sync_from_destination(
            body.dataset_id,
            items,
            _caption_type(body.dataset_id, caption_type),
        )
    except ValueError as cause:
        raise HTTPException(status_code=400, detail=str(cause)) from cause
    store.log_deploy_run(
        body.dataset_id,
        f"sync from destination — {result['updated']} captions updated",
        store.STATUS_DONE,
    )
    # What a sync would still do: the captions are settled, but a missing
    # file or a stray one is not the sidecars' business — say so, so a tile
    # that stays out of date is explained rather than puzzling.
    plan = deploy_engine.dataset_plan(
        body.dataset_id, _deploy_items(body.dataset_id, caption_type)
    )
    return {
        **result,
        "remaining": {
            name: plan[name] for name in ("missing", "stale", "pruned")
        },
    }


@router.post("/all")
def deploy_all(caption_type: str = "") -> dict:
    """Enqueue a sync of every listed dataset that is out of date.

    One job per dataset, queued in order: the worker runs them one at a time
    anyway, and a failure then only costs the dataset it belongs to. A dataset
    clashing with another is skipped rather than failing the whole run — its
    tile already says why.
    """
    jobs = []
    skipped = []
    for dataset in store.list_deploy_datasets():
        dataset_id = dataset["id"]
        items = _deploy_items(dataset_id, caption_type)
        if deploy_engine.dataset_status(dataset_id, items) not in (
            deploy_engine.ORANGE,
            deploy_engine.RED,
        ):
            continue
        if _collision(dataset_id) is not None:
            skipped.append(dataset["name"])
            continue
        job = deploy_dataset(DeployBody(dataset_id=dataset_id), caption_type)
        # Paired with its dataset, so the list can show a progress bar on
        # the tile the run belongs to rather than one global spinner.
        jobs.append({"dataset_id": dataset_id, "job_id": job["job_id"]})
    return {"jobs": jobs, "count": len(jobs), "skipped": skipped}


def _log(dataset_id: int, result: dict) -> None:
    """Record what a write did, for the panel's short history."""
    written = result.get("written", 0)
    removed = result.get("removed", 0)
    store.log_deploy_run(
        dataset_id,
        f"{written} files written · {removed} pruned · differential",
        store.STATUS_WARN if removed and not written else store.STATUS_DONE,
    )


@router.post("/media")
def deploy_media(body: DeployMediaBody) -> dict:
    """Sync a selection of media into the dataset's folders (differential)."""
    items = {
        item["key"]: item
        for item in _deploy_items(body.dataset_id, body.caption_type)
    }
    written = 0
    for key in body.keys:
        item = items.get(key)
        if item is not None:
            result = deploy_engine.deploy_media(body.dataset_id, item)
            written += result.get("written", 0)
    return {"written": written, "count": len(body.keys)}


@router.post("/undeploy")
def undeploy_dataset(body: DeployBody) -> dict:
    """Delete a dataset's folders and take it off the deploy list.

    The deployed copies go, the empty parents the target created go, the
    sources are untouched — and the dataset leaves the page until it is added
    back.
    """
    result = deploy_engine.undeploy_dataset(body.dataset_id)
    store.set_deploy_enabled(body.dataset_id, False)
    store.log_deploy_run(
        body.dataset_id,
        f"undeploy — {result.get('removed', 0)} files removed, "
        "dataset removed from the list",
        store.STATUS_WARN,
    )
    return result


@router.get("/orphans")
def list_orphans() -> dict:
    """Return folders under the root no dataset on the list claims.

    What a renamed target, an older layout or an undeployed dataset left
    behind. Read-only on purpose: the deploy root is also a place the user
    drops things by hand, so the page reports and the user deletes.
    """
    return {
        "root": _slashes(deploy_engine.deploy_root() or ""),
        "folders": deploy_engine.orphan_dirs(),
    }


@router.post("/open")
def open_folder(body: DeployBody) -> dict:
    """Open a dataset's deploy folder in the system file browser."""
    target = deploy_engine.dataset_target(body.dataset_id)
    if target is None or not target["parent_dir"].is_dir():
        raise HTTPException(status_code=400, detail="nothing deployed")
    folders = deploy_engine.dataset_dirs(body.dataset_id)
    folder = folders[0] if folders else target["parent_dir"]
    os_paths.open_folder(str(folder))
    return {"folder": str(folder)}


@router.get("/zip")
def download_zip(dataset_id: int, caption_type: str = "") -> FileResponse:
    """Zip what the dataset's deploy plan says, and stream it back.

    Deploying is not a prerequisite: an up-to-date deploy is zipped straight
    from its folders (nothing to rebuild), and anything else — never synced,
    out of date, or with no deploy root configured at all — is built into a
    staging directory first, so the archive always holds the plan as it stands
    right now rather than whatever the last sync left behind.

    Every folder keeps its own name inside the archive, so a kohya layout
    arrives with its repeat folders intact and a split deploy with its
    ``_NOAUDIO`` sibling beside them.
    """
    items = _deploy_items(dataset_id, caption_type)
    folders = deploy_engine.dataset_dirs(dataset_id)
    if folders and deploy_engine.dataset_status(dataset_id, items) == (
        deploy_engine.GREEN
    ):
        return _zip_response(folders)
    with tempfile.TemporaryDirectory(prefix="cf-zip-") as staging:
        staged = deploy_engine.stage_dataset(dataset_id, items, Path(staging))
        if not staged:
            raise HTTPException(status_code=400, detail="nothing to zip")
        return _zip_response(staged)


def _zip_response(folders: list) -> FileResponse:
    """Return the archive of ``folders`` as a download response.

    A lone folder keeps its files at the archive root (unchanged behavior);
    anything else nests each folder under its own name.
    """
    if len(folders) == 1:
        parts = [(None, folders[0])]
    else:
        parts = [(folder.name, folder) for folder in folders]
    return FileResponse(
        create_multi_zip_archive(parts),
        media_type="application/zip",
        filename="collection.zip",
    )
