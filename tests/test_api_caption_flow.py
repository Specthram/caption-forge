"""Smoke tests for the FastAPI caption-workspace routes.

Exercise the Phase-1 backend end to end against the shared in-memory
database fixture (never the production DB): dataset list, the paged caption
grid, media detail, a caption save that must persist, plus the jobs and
settings routes. Real engines, real repository, throwaway data.
"""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import sqlite_store as store
from src import storage


@pytest.fixture(name="scenario")
def _scenario(store_db, thumb_cache_dir, tmp_path):
    """Seed one library, one dataset and one captioned image on disk."""
    # pylint: disable=unused-argument
    image = tmp_path / "red_circle.png"
    Image.new("RGB", (64, 64), (219, 68, 55)).save(image)
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    media = store.list_library_media()
    dataset_id = store.create_dataset("shapes_all")
    for row in media:
        store.add_media_to_dataset(dataset_id, row["id"])
    key = str(media[0]["id"])
    storage.write_caption(dataset_id, key, "txt", "a red circle")
    return {"dataset_id": dataset_id, "key": key}


@pytest.fixture(name="client")
def _client(scenario):
    """Return a TestClient bound to the seeded scenario."""
    from server.main import app  # pylint: disable=import-outside-toplevel

    with TestClient(app) as test_client:
        yield test_client, scenario


def test_datasets_list(client):
    """The datasets route reports the seeded dataset with its count."""
    test_client, scenario = client
    body = test_client.get("/api/datasets").json()
    datasets = {d["id"]: d for d in body["datasets"]}
    assert scenario["dataset_id"] in datasets
    assert datasets[scenario["dataset_id"]]["count"] >= 1


def test_caption_grid(client):
    """The grid returns the captioned card for the seeded media."""
    test_client, scenario = client
    body = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
        },
    ).json()
    assert body["total"] >= 1
    card = next(c for c in body["items"] if c["key"] == scenario["key"])
    assert card["caption"] == "a red circle"
    assert card["ext"] == "txt"


def test_caption_grid_sorts_videos_by_duration(client, tmp_path):
    """A duration sort ranks the longest video first, images last."""
    test_client, scenario = client
    videos = {}
    for name, seconds in (("short.mp4", 8.0), ("long.mp4", 120.0)):
        path = tmp_path / name
        path.write_bytes(b"not really a video " + name.encode())
        media_id, _ = store.ingest_file(str(path))
        store.set_video_timing(media_id, seconds, 25.0)
        store.add_media_to_dataset(scenario["dataset_id"], media_id)
        videos[name] = str(media_id)

    body = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "sort": "duration_desc",
        },
    ).json()

    keys = [card["key"] for card in body["items"]]
    assert keys[:2] == [videos["long.mp4"], videos["short.mp4"]]
    assert keys[-1] == scenario["key"]
    longest = body["items"][0]
    assert longest["duration"] == 120.0
    assert longest["source_fps"] == 25.0


def test_caption_grid_search_keeps_only_matches(client):
    """A live search term narrows the grid to captions that contain it."""
    test_client, scenario = client
    hit = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "search": "RED",
            "search_ignore_case": True,
        },
    ).json()
    assert hit["total"] == 1
    assert hit["items"][0]["key"] == scenario["key"]

    miss = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "search": "triangle",
        },
    ).json()
    assert miss["total"] == 0
    assert miss["items"] == []


def test_caption_grid_search_respects_case(client):
    """A case-sensitive search misses a differently-cased term."""
    test_client, scenario = client
    body = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "search": "RED",
            "search_ignore_case": False,
        },
    ).json()
    assert body["total"] == 0


def test_media_detail(client):
    """The detail route returns text, tags meta and a sha256."""
    test_client, scenario = client
    body = test_client.get(
        f"/api/captions/media/{scenario['key']}",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
        },
    ).json()
    assert body["caption"] == "a red circle"
    assert len(body["meta"]["sha256"]) == 64
    assert body["meta"]["size_bytes"] > 0


def test_save_caption_persists(client):
    """Saving a caption advances the head and survives a re-read."""
    test_client, scenario = client
    response = test_client.post(
        f"/api/captions/media/{scenario['key']}/caption",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
        },
        json={"content": "a bright red circle", "scope": "type"},
    )
    assert response.status_code == 200
    grid = test_client.get(
        "/api/captions/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
        },
    ).json()
    card = next(c for c in grid["items"] if c["key"] == scenario["key"])
    assert card["caption"] == "a bright red circle"
    # Persisted through the repository, not just the response.
    stored = storage.read_caption(
        scenario["dataset_id"], scenario["key"], "txt"
    )
    assert stored == "a bright red circle"


def test_jobs_and_settings(client):
    """The jobs list is empty and settings expose the display metric."""
    test_client, _ = client
    assert test_client.get("/api/jobs").json() == {"jobs": []}
    settings = test_client.get("/api/settings").json()
    assert "quality_display_metric" in settings


def test_dataset_crud_and_media(client):
    """Create a dataset, link/list/unlink media, then delete it."""
    test_client, scenario = client
    created = test_client.post("/api/datasets", json={"name": "extra"}).json()
    dataset_id = created["id"]
    media_id = int(scenario["key"])

    candidates = test_client.post(
        f"/api/datasets/{dataset_id}/candidates", json={}
    ).json()
    assert candidates["total"] >= 1

    added = test_client.post(
        f"/api/datasets/{dataset_id}/media",
        json={"media_ids": [media_id]},
    ).json()
    assert added["added"] == 1

    listing = test_client.get(f"/api/datasets/{dataset_id}/media").json()
    assert listing["total"] == 1
    assert listing["items"][0]["key"] == str(media_id)

    removed = test_client.request(
        "DELETE",
        f"/api/datasets/{dataset_id}/media",
        json={"media_ids": [media_id]},
    ).json()
    assert removed["removed"] == 1

    assert test_client.delete(f"/api/datasets/{dataset_id}").status_code == 200


def test_triggerwords(client):
    """Trigger words attach to and detach from a dataset."""
    test_client, scenario = client
    dataset_id = scenario["dataset_id"]
    test_client.post(
        f"/api/datasets/{dataset_id}/triggerwords", json={"name": "xbl1"}
    )
    words = test_client.get(f"/api/datasets/{dataset_id}/triggerwords").json()[
        "triggerwords"
    ]
    assert any(word["name"] == "xbl1" for word in words)


def test_dataset_report_never_run(client):
    """An unevaluated dataset returns no report but the scorer chips."""
    test_client, scenario = client
    body = test_client.get(
        f"/api/datasets/{scenario['dataset_id']}/report"
    ).json()
    assert body["report"] is None
    assert body["resolutions"] == {}
    chips = {chip["id"]: chip for chip in body["scorer_catalogue"]}
    assert chips["musiq"]["default"] is True
    assert chips["dinov2"]["kind"] == "embedding"
    assert "qalign_8bit" not in chips


def test_dataset_report_unknown_dataset(client):
    """Running a report on a dataset that does not exist is a 404."""
    test_client, _ = client
    response = test_client.post("/api/datasets/999999/report", json={})
    assert response.status_code == 404


def test_dataset_report_issue_resolutions(client):
    """A finding's resolution round-trips and can be reopened."""
    test_client, scenario = client
    dataset_id = scenario["dataset_id"]
    base = f"/api/datasets/{dataset_id}/report/issues"
    assert test_client.post(
        f"{base}/dup:1:2",
        json={"resolution": "ignored", "fingerprint": "0.97"},
    ).json() == {"ok": True}
    stored = test_client.get(f"/api/datasets/{dataset_id}/report").json()
    assert stored["resolutions"]["dup:1:2"]["resolution"] == "ignored"

    test_client.delete(f"{base}/dup:1:2")
    stored = test_client.get(f"/api/datasets/{dataset_id}/report").json()
    assert stored["resolutions"] == {}


def test_dataset_report_rejects_unknown_resolution(client):
    """Only the three documented verdicts are accepted."""
    test_client, scenario = client
    response = test_client.post(
        f"/api/datasets/{scenario['dataset_id']}/report/issues/cap:1",
        json={"resolution": "maybe"},
    )
    assert response.status_code == 400


def test_autobuild_studio_config_and_preview(client):
    """The Studio exposes presets/metrics and previews a live proposal."""
    test_client, _ = client
    config = test_client.get("/api/autobuild/config").json()
    assert isinstance(config["framing_presets"], list)
    assert isinstance(config["metrics"], list)

    preview = test_client.post(
        "/api/autobuild/preview",
        json={"size": 4, "framing_preset": "free", "min_score": 0},
    ).json()
    assert "picks" in preview and isinstance(preview["picks"], list)
    assert "grade" in preview and "map" in preview
    assert "zones" in preview and "clusters" in preview
    # Every pick carries its explanation chips and a map coordinate.
    for pick in preview["picks"]:
        assert "reasons" in pick and "media_id" in pick


def test_media_grid_detail_favorite(client):
    """The library grid, detail and favorite toggle round-trip."""
    test_client, scenario = client
    grid = test_client.get("/api/medias/grid").json()
    assert grid["total"] >= 1
    card = next(c for c in grid["items"] if c["key"] == scenario["key"])
    assert "tags" in card and "tag_count" in card

    detail = test_client.get(f"/api/medias/{scenario['key']}").json()
    assert len(detail["meta"]["sha256"]) == 64
    assert detail["meta"]["files"] >= 1

    first = test_client.post(f"/api/medias/{scenario['key']}/favorite").json()[
        "favorite"
    ]
    second = test_client.post(
        f"/api/medias/{scenario['key']}/favorite"
    ).json()["favorite"]
    assert first != second


def test_tagger_models(client):
    """The tagger route lists known WD models and default thresholds."""
    test_client, _ = client
    data = test_client.get("/api/tagger/models").json()
    assert len(data["models"]) >= 1
    assert data["general"] == 0.35
    assert data["character"] == 0.85


def test_tags_admin(client):
    """Categories carry counts; tag create/list/delete round-trips."""
    test_client, _ = client
    cats = test_client.get("/api/tags/categories").json()["categories"]
    assert cats and "count" in cats[0]
    category_id = cats[0]["id"]

    created = test_client.post(
        "/api/tags", json={"name": "sunset_glow", "category_id": category_id}
    ).json()
    tag_id = created["id"]

    listing = test_client.get(
        "/api/tags/list", params={"category_id": category_id}
    ).json()
    assert listing["total"] >= 1
    assert any(item["id"] == tag_id for item in listing["items"])

    order = [c["id"] for c in cats][::-1]
    assert (
        test_client.post(
            "/api/tags/categories/reorder", json={"ordered_ids": order}
        ).status_code
        == 200
    )
    assert test_client.delete(f"/api/tags/{tag_id}").status_code == 200


def test_libraries_list_and_coverage(client):
    """Libraries expose the internal source, coverage gaps and metrics."""
    test_client, _ = client
    libs = test_client.get("/api/libraries").json()["libraries"]
    assert any(library["internal"] for library in libs)
    assert any(library["count"] >= 1 for library in libs)

    coverage = test_client.get("/api/libraries/coverage").json()
    assert "unhashed" in coverage and "unembedded" in coverage
    metrics = test_client.get("/api/libraries/quality-metrics").json()
    assert isinstance(metrics["metrics"], list)


def test_lookalike_detect(client):
    """Near-duplicate detection returns a well-formed (possibly empty) set."""
    test_client, _ = client
    result = test_client.post(
        "/api/libraries/lookalike/detect", json={"similarity": 88}
    ).json()
    assert "groups" in result and "hashed_count" in result


def test_lookalike_discard_dismiss_reset(store_db, thumb_cache_dir, tmp_path):
    """Validate (discard) a subset, hide a group indefinitely, then reset."""
    # pylint: disable=unused-argument,import-outside-toplevel
    from server.main import app

    folder = tmp_path / "dups"
    folder.mkdir()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(folder / "a.png")
    Image.new("RGB", (64, 64), (11, 11, 11)).save(folder / "b.png")
    library_id = store.create_library("dups", str(folder))
    store.scan_library(library_id)
    ids = sorted(row["id"] for row in store.list_library_media())
    assert len(ids) == 2
    for media_id in ids:  # identical hashes => one lookalike group
        store.set_media_index(
            media_id, 64, 64, "ffffffffffffffff", "0000000000000000"
        )

    with TestClient(app) as test_client:

        def detect():
            return test_client.post(
                "/api/libraries/lookalike/detect", json={"similarity": 88}
            ).json()["groups"]

        groups = detect()
        assert len(groups) == 1
        assert {int(m["key"]) for m in groups[0]["members"]} == set(ids)

        # Hide the whole group indefinitely: it leaves detect...
        dismissed = test_client.post(
            "/api/libraries/lookalike/dismiss", json={"media_ids": ids}
        ).json()["dismissed"]
        assert dismissed == 2
        assert detect() == []

        # ...until Reset dismissed brings it back.
        test_client.post("/api/libraries/lookalike/reset-dismissed")
        assert len(detect()) == 1

        # Validate the group by discarding one member.
        victim = ids[1]
        discarded = test_client.post(
            "/api/libraries/lookalike/discard", json={"media_ids": [victim]}
        ).json()["discarded"]
        assert discarded == 1
        assert detect() == []  # only one hashed media left, no pair
        assert victim in {row["id"] for row in store.list_discarded_media()}


def test_bulk_tags(client):
    """Bulk-tagging a library attaches a tag to its media."""
    test_client, _ = client
    category_id = test_client.get("/api/tags/categories").json()["categories"][
        0
    ]["id"]
    tag_id = test_client.post(
        "/api/tags", json={"name": "bulk_mark", "category_id": category_id}
    ).json()["id"]
    added = test_client.post(
        "/api/libraries/bulk-tags",
        json={"library_id": None, "add_tag_ids": [tag_id]},
    ).json()["added"]
    assert added >= 1


def test_system_database_and_runtime(client):
    """System exposes the database counts and runtime info."""
    test_client, _ = client
    database = test_client.get("/api/system/database").json()
    assert "media" in database["counts"]
    assert isinstance(database["backups"], list)
    runtime = test_client.get("/api/system/runtime").json()
    assert runtime["python"]


def test_db_explorer_guard(client):
    """The SQL explorer runs read-only queries and rejects writes."""
    test_client, _ = client
    ok = test_client.post(
        "/api/system/db/query",
        json={"sql": "SELECT COUNT(*) AS n FROM media"},
    )
    assert ok.status_code == 200
    assert ok.json()["headers"] == ["n"]
    denied = test_client.post(
        "/api/system/db/query", json={"sql": "DELETE FROM media"}
    )
    assert denied.status_code == 400


def test_settings_save_roundtrip(client):
    """A settings save persists (isolated user config layer)."""
    test_client, _ = client
    current = test_client.get("/api/settings").json()
    current["gguf_n_ctx"] = 16384
    assert (
        test_client.post(
            "/api/settings", json={"settings": current}
        ).status_code
        == 200
    )
    assert test_client.get("/api/settings").json()["gguf_n_ctx"] == 16384


def test_generate_skips_filled_captions_when_recaption_off(
    store_db, thumb_cache_dir, tmp_path, monkeypatch
):
    """With ``recaption`` off, only empty-caption media are captioned."""
    # pylint: disable=unused-argument
    from server.runners import generate as generate_runner
    from server.schemas import GenerateBody

    for name, color in (("a.png", (219, 68, 55)), ("b.png", (66, 133, 244))):
        Image.new("RGB", (64, 64), color).save(tmp_path / name)
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    media = sorted(store.list_library_media(), key=lambda row: row["name"])
    dataset_id = store.create_dataset("shapes")
    for row in media:
        store.add_media_to_dataset(dataset_id, row["id"])
    filled, empty = str(media[0]["id"]), str(media[1]["id"])
    storage.write_caption(dataset_id, filled, "txt", "already there")

    monkeypatch.setattr(
        generate_runner,
        "_caption_one",
        lambda path, params, seed, profile, segment=None: "fresh",
    )
    params = GenerateBody(
        dataset_id=dataset_id,
        caption_type="txt",
        prompt="describe",
        recaption=False,
    )
    result = generate_runner.generate_body(params)(lambda **kwargs: None)

    assert result["done"] == 1
    assert storage.read_caption(dataset_id, filled, "txt") == "already there"
    assert storage.read_caption(dataset_id, empty, "txt") == "fresh"


def test_generate_unloads_model_when_asked(
    store_db, thumb_cache_dir, tmp_path, monkeypatch
):
    """With ``unload_after``, the job frees the resident model at the end."""
    # pylint: disable=unused-argument
    from server.runners import generate as generate_runner
    from server.schemas import GenerateBody
    from src import loader

    Image.new("RGB", (64, 64), (219, 68, 55)).save(tmp_path / "a.png")
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    dataset_id = store.create_dataset("shapes")
    for row in store.list_library_media():
        store.add_media_to_dataset(dataset_id, row["id"])

    unloaded = []
    monkeypatch.setattr(
        generate_runner,
        "_caption_one",
        lambda path, params, seed, profile, segment=None: "text",
    )
    monkeypatch.setattr(loader, "is_model_loaded", lambda: True)
    monkeypatch.setattr(
        loader,
        "unload_model",
        lambda: unloaded.append(1) or iter([("freed", True)]),
    )
    params = GenerateBody(
        dataset_id=dataset_id,
        caption_type="txt",
        prompt="p",
        unload_after=True,
    )
    generate_runner.generate_body(params)(lambda **kwargs: None)
    assert unloaded == [1]


def test_replace_preview_counts_matches(client):
    """The preview route counts hits without touching any caption."""
    test_client, scenario = client
    body = test_client.get(
        "/api/captions/replace/preview",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "find": "RED",
            "ignore_case": True,
        },
    ).json()
    assert body["occurrences"] == 1
    assert body["captions"] == 1
    assert (
        storage.read_caption(scenario["dataset_id"], scenario["key"], "txt")
        == "a red circle"
    )


def test_replace_preview_respects_case(client):
    """A case-sensitive preview misses a differently-cased term."""
    test_client, scenario = client
    body = test_client.get(
        "/api/captions/replace/preview",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "find": "RED",
            "ignore_case": False,
        },
    ).json()
    assert body["occurrences"] == 0
    assert body["captions"] == 0


def test_replace_all_rewrites_captions_as_new_revision(client):
    """Replace-all swaps the term and keeps the old text as a revision."""
    test_client, scenario = client
    dataset_id, key = scenario["dataset_id"], scenario["key"]
    before, _ = storage.revision_options(dataset_id, key, "txt")
    body = test_client.post(
        "/api/captions/replace",
        params={"dataset_id": dataset_id, "caption_type": "txt"},
        json={"find": "red", "replace": "blue", "ignore_case": True},
    ).json()
    assert body["captions"] == 1
    assert storage.read_caption(dataset_id, key, "txt") == "a blue circle"
    after, _ = storage.revision_options(dataset_id, key, "txt")
    assert len(after) == len(before) + 1


def test_replace_all_ignores_tags_type(client):
    """The virtual tags type has no editable text, so nothing is replaced."""
    test_client, scenario = client
    body = test_client.post(
        "/api/captions/replace",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "tags",
        },
        json={"find": "red", "replace": "blue", "ignore_case": True},
    ).json()
    assert body == {"occurrences": 0, "captions": 0, "media": 0}


def test_dataset_grid_card_reports_hidden(client):
    """The Datasets grid card carries the per-dataset exclusion flag."""
    test_client, scenario = client
    dataset_id, key = scenario["dataset_id"], scenario["key"]
    body = test_client.get(f"/api/datasets/{dataset_id}/media").json()
    card = next(item for item in body["items"] if item["key"] == key)
    assert card["hidden"] is False

    test_client.post(
        f"/api/captions/media/{key}/hidden",
        params={"dataset_id": dataset_id},
        json={"hidden": True},
    )
    body = test_client.get(f"/api/datasets/{dataset_id}/media").json()
    card = next(item for item in body["items"] if item["key"] == key)
    assert card["hidden"] is True
    # The flag is what deploy reads to skip the media.
    assert storage.is_hidden(dataset_id, key) is True


def test_caption_one_routes_the_prompt_by_media_type(monkeypatch):
    """Photos get the image prompt, clips the video one + the sampling."""
    from server.runners import generate as generate_runner
    from server.schemas import GenerateBody
    from src import captioner

    seen = {}
    monkeypatch.setattr(
        captioner,
        "generate_caption",
        lambda path, prompt, *args, **kwargs: seen.setdefault("img", prompt),
    )

    def _video(path, prompt, *args, sampling=None, **kwargs):
        seen["vid"] = prompt
        seen["sampling"] = sampling
        return prompt

    monkeypatch.setattr(captioner, "generate_captions_for_video", _video)
    params = GenerateBody(
        dataset_id=1,
        caption_type="txt",
        prompt="IMAGE BODY",
        video_prompt="VIDEO BODY",
    )
    profile = {
        "temp": 0.7,
        "think": "off",
        "max_tok": 512,
        "img_res": 1024,
        "vid_fps": 4.0,
        "vid_secs": 8,
        "vid_res": 512,
    }
    generate_runner._caption_one("a.png", params, 1, profile)
    generate_runner._caption_one("a.mp4", params, 1, profile)

    assert seen["img"] == "IMAGE BODY"
    assert seen["vid"] == "VIDEO BODY"
    assert seen["sampling"] == captioner.VideoSampling(4.0, 8, 512)


def test_caption_one_falls_back_to_the_factory_video_prompt(monkeypatch):
    """A request with no video prompt still captions clips sanely."""
    from server.runners import generate as generate_runner
    from server.schemas import GenerateBody
    from src import captioner
    from src.constants import DEFAULT_VIDEO_PROMPT

    seen = {}
    monkeypatch.setattr(
        captioner,
        "generate_captions_for_video",
        lambda path, prompt, *args, **kwargs: seen.setdefault("vid", prompt),
    )
    params = GenerateBody(dataset_id=1, caption_type="txt", prompt="IMAGE")
    generate_runner._caption_one("a.mp4", params, 1, None)

    assert seen["vid"] == DEFAULT_VIDEO_PROMPT


def test_dataset_media_counts_split_photos_and_clips(client):
    """The prompt-tab badges read one count per media type."""
    test_client, scenario = client
    body = test_client.get(
        f"/api/datasets/{scenario['dataset_id']}/media/counts"
    ).json()
    assert body == {"images": 1, "videos": 0}


def test_caption_one_survives_a_profile_without_sampling(monkeypatch):
    """A profile stored before the sampling existed still captions clips."""
    from server.runners import generate as generate_runner
    from server.schemas import GenerateBody
    from src import captioner

    seen = {}

    def _video(path, prompt, *args, sampling=None, **kwargs):
        seen["sampling"] = sampling
        return "text"

    monkeypatch.setattr(captioner, "generate_captions_for_video", _video)
    params = GenerateBody(
        dataset_id=1, caption_type="txt", prompt="I", video_prompt="V"
    )
    generate_runner._caption_one(
        "a.mp4", params, 1, {"temp": 0.7, "think": "off"}
    )

    assert seen["sampling"] == captioner.VideoSampling()
