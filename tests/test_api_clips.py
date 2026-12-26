"""End-to-end tests for the video-alias routes.

Real repository, real routes against the shared in-memory database. The
source's timing is stubbed (the fixture video is not decodable and ffmpeg
must not be a test dependency), everything else is the running code.
"""

import pytest
from fastapi.testclient import TestClient

from src import clips
from src import sqlite_store as store

RANGE = {"start": 2.0, "end": 7.0625}
RECT = {"x": 10.0, "y": 20.0, "w": 50.0, "h": 40.0}


@pytest.fixture(name="scenario")
def _scenario(store_db, thumb_cache_dir, monkeypatch, tmp_path):
    """Seed one video, in a library and in a dataset."""
    # pylint: disable=unused-argument
    monkeypatch.setattr(
        clips,
        "probe",
        lambda path: {
            "duration": 3600.0,
            "fps": 30.0,
            "width": 1920,
            "height": 1080,
            "has_audio": True,
        },
    )
    monkeypatch.setattr(clips, "has_ffmpeg", lambda: True)
    videos = tmp_path / "takes"
    videos.mkdir()
    (videos / "shoot.mp4").write_bytes(b"not really a video")
    library_id = store.create_library("fixtures", str(videos))
    store.scan_library(library_id)
    media_id = store.list_library_media()[0]["id"]
    dataset_id = store.create_dataset("motion")
    store.add_media_to_dataset(dataset_id, media_id)
    return {"dataset_id": dataset_id, "media_id": media_id}


@pytest.fixture(name="client")
def _client(scenario):
    """Return a TestClient bound to the seeded scenario."""
    # pylint: disable=import-outside-toplevel,unused-argument
    from server.main import app

    return TestClient(app)


def _create(client, scenario, **overrides):
    """Create one clip through the route and return its payload."""
    body = {
        "media_id": scenario["media_id"],
        "range": RANGE,
        "rect": RECT,
        "dataset_id": scenario["dataset_id"],
        "mode": "replace",
        **overrides,
    }
    response = client.post("/api/clips", json=body)
    assert response.status_code == 200, response.text
    return response.json()


class TestSource:
    """What the editor opens on."""

    def test_returns_the_timing_the_editor_needs(self, client, scenario):
        """Duration, fps and audio are probed live; the index stores none."""
        payload = client.get(
            f"/api/clips/source/{scenario['media_id']}"
        ).json()

        assert payload["duration"] == 3600.0
        assert payload["fps"] == 30.0
        assert payload["has_audio"] is True
        assert payload["ffmpeg"] is True

    def test_offers_the_clean_decimations_of_the_source(
        self, client, scenario
    ):
        """A 30 fps source decimates to 15, 10, 6 and 5."""
        payload = client.get(
            f"/api/clips/source/{scenario['media_id']}"
        ).json()

        assert [item["fps"] for item in payload["decimations"]] == [
            30.0,
            15.0,
            10.0,
            6.0,
            5.0,
        ]
        # Wan's 16 fps is not a divisor of 30: a real resample, flagged.
        assert payload["resample"] == "resample"

    def test_an_image_has_no_video_alias(self, client, tmp_path):
        """The route refuses anything but a video."""
        from PIL import Image  # pylint: disable=import-outside-toplevel

        image = tmp_path / "photo.png"
        Image.new("RGB", (64, 64), "red").save(image)
        media_id, _ = store.ingest_file(str(image))

        response = client.get(f"/api/clips/source/{media_id}")

        assert response.status_code == 400

    def test_a_clip_opens_on_its_source(self, client, scenario):
        """Re-editing a segment reopens the whole video behind it."""
        clip = _create(client, scenario)

        payload = client.get(f"/api/clips/source/{clip['id']}").json()

        assert payload["media_id"] == scenario["media_id"]


class TestCreate:
    """Creating a segment and placing it in a dataset."""

    def test_creates_a_snapped_alias_and_replaces_the_video(
        self, client, scenario
    ):
        """The dataset holds the segment instead of the whole take."""
        clip = _create(client, scenario)

        assert clip["frames"] == 81
        assert clip["replaced"] is True
        ids = store.media_ids_in_dataset(scenario["dataset_id"])
        assert clip["id"] in ids and scenario["media_id"] not in ids

    def test_reports_the_deploy_size(self, client, scenario):
        """The 960x432 crop scales to a 480 short side, both sides even."""
        clip = _create(client, scenario)

        assert (clip["deploy_width"], clip["deploy_height"]) == (1066, 480)

    def test_replaying_the_same_segment_is_idempotent(self, client, scenario):
        """An identical range resolves to the clip that already exists."""
        first = _create(client, scenario)
        second = _create(client, scenario)

        assert first["id"] == second["id"]


class TestListAndUpdate:
    """Listing a video's segments and re-editing one."""

    def test_lists_the_segments_marked_against_the_dataset(
        self, client, scenario
    ):
        """The panel shows which aliases already stand in the dataset."""
        clip = _create(client, scenario)

        payload = client.get(
            "/api/clips",
            params={
                "media_id": scenario["media_id"],
                "dataset_id": scenario["dataset_id"],
            },
        ).json()

        assert [item["id"] for item in payload["clips"]] == [clip["id"]]
        assert payload["clips"][0]["in_dataset"] is True

    def test_updating_a_single_field_keeps_the_rest(self, client, scenario):
        """Toggling the audio flag does not move the segment."""
        clip = _create(client, scenario)

        updated = client.post(
            f"/api/clips/{clip['id']}", json={"mute": True}
        ).json()

        assert updated["mute"] is True
        assert updated["range"] == clip["range"]

    def test_changing_the_fps_re_snaps_the_segment(self, client, scenario):
        """A clip cut at 16 fps lands back on the grid at 24."""
        clip = _create(client, scenario)

        updated = client.post(
            f"/api/clips/{clip['id']}", json={"fps": 24}
        ).json()

        assert updated["fps"] == 24.0
        assert (updated["frames"] - 1) % 4 == 0

    def test_the_crop_rectangle_is_kept_in_percentages(self, client, scenario):
        """Same convention as an image crop, so both re-open identically."""
        clip = _create(client, scenario)

        assert clip["rect"] == RECT
        assert (clip["width"], clip["height"]) == (960, 432)


class TestCards:
    """What the grids carry for a clip.

    The grids select a narrow set of media columns for speed, so a clip is
    only recognizable there if those queries carry its segment — miss it and
    the card silently badges itself as an image crop.
    """

    def test_the_dataset_grid_badges_the_segment(self, client, scenario):
        """The card carries the range and the frame count, not a rectangle."""
        clip = _create(client, scenario)

        items = client.get(
            f"/api/datasets/{scenario['dataset_id']}/media",
            params={"offset": 0, "limit": 50},
        ).json()["items"]
        card = next(item for item in items if item["key"] == str(clip["id"]))

        assert card["clip"]["frames"] == 81
        assert card["crop"] is None
        assert card["name"].endswith("· clip")

    def test_the_caption_grid_badges_the_segment(self, client, scenario):
        """Same for the Caption gallery, which reads its own projection."""
        clip = _create(client, scenario)

        items = client.get(
            "/api/captions/grid",
            params={
                "dataset_id": scenario["dataset_id"],
                "caption_type": "txt",
                "offset": 0,
                "limit": 50,
            },
        ).json()["items"]
        card = next(item for item in items if item["key"] == str(clip["id"]))

        assert card["clip"]["duration"] == 5.062
        assert card["crop"] is None


class TestConfigAndDelete:
    """The per-video profile, and removing an alias."""

    def test_setting_the_profile_moves_the_frame_grid(self, client, scenario):
        """Picking LTX switches the video to 24 fps and 8n+1."""
        payload = client.post(
            f"/api/clips/config/{scenario['media_id']}", json={"mode": "ltx"}
        ).json()

        assert (payload["fps"], payload["mod"]) == (24.0, 8)

    def test_a_custom_rule_travels_through_the_route(self, client, scenario):
        """``mod`` and ``base`` set the ``17n+5`` grid the editor opens on."""
        body = {"mode": "custom", "fps": 24, "mod": 17, "base": 5}

        payload = client.post(
            f"/api/clips/config/{scenario['media_id']}", json=body
        ).json()
        source = client.get(f"/api/clips/source/{scenario['media_id']}").json()

        assert (payload["mod"], payload["base"]) == (17, 5)
        assert (source["config"]["mod"], source["config"]["base"]) == (17, 5)
        assert source["profiles"]["wan"]["base"] == 1

    def test_the_dataset_bar_takes_the_rule_too(self, client, scenario):
        """The bulk route writes the rule and summarises it."""
        body = {"mode": "custom", "fps": 24, "mod": 17, "base": 5}

        payload = client.post(
            f"/api/clips/config/dataset/{scenario['dataset_id']}", json=body
        ).json()

        assert (payload["mod"], payload["base"]) == (17, 5)

    def test_deleting_restores_the_source_video(self, client, scenario):
        """The dataset does not shrink when an alias goes."""
        clip = _create(client, scenario)

        payload = client.delete(f"/api/clips/{clip['id']}").json()

        assert payload["restored"] == [scenario["dataset_id"]]
        assert store.media_ids_in_dataset(scenario["dataset_id"]) == {
            scenario["media_id"]
        }

    def test_deleting_a_plain_video_is_a_404(self, client, scenario):
        """Only an alias is deletable here."""
        response = client.delete(f"/api/clips/{scenario['media_id']}")

        assert response.status_code == 404

    def test_placing_an_existing_clip_beside_its_video(self, client, scenario):
        """A segment can be reused as a second sample of the same take."""
        clip = _create(client, scenario)
        store.delete_clip(clip["id"])
        reused = _create(client, scenario, mode="beside")

        response = client.post(
            f"/api/clips/{reused['id']}/place",
            json={
                "dataset_id": scenario["dataset_id"],
                "mode": "beside",
            },
        )

        assert response.status_code == 200
        ids = store.media_ids_in_dataset(scenario["dataset_id"])
        assert scenario["media_id"] in ids and reused["id"] in ids
