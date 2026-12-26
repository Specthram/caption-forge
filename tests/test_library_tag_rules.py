"""Library-managed tags: locked on the media, editable from Libraries."""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import sqlite_store as store


@pytest.fixture(name="scene")
def _scene(store_db, thumb_cache_dir, tmp_path):
    """Seed a one-image library, two tags and an API client."""
    # pylint: disable=unused-argument
    from server.main import app  # pylint: disable=import-outside-toplevel

    Image.new("RGB", (32, 32), (200, 30, 30)).save(tmp_path / "a.png")
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    category = store.create_tag_category("subject")
    with TestClient(app) as client:
        yield {
            "client": client,
            "library": library_id,
            "media": store.list_library_media()[0]["id"],
            "category": category,
            "red": store.get_or_create_tag("red", category),
            "blue": store.get_or_create_tag("blue", category),
            "folder": tmp_path,
        }


def _bulk(scene, add=(), remove=()):
    """Run the bulk-tags action on the seeded library."""
    response = scene["client"].post(
        "/api/libraries/bulk-tags",
        json={
            "library_id": scene["library"],
            "add_tag_ids": list(add),
            "remove_tag_ids": list(remove),
        },
    )
    assert response.status_code == 200


def _rules(scene):
    """Return ``{tag name: mode}`` as the Libraries card reads it."""
    url = f"/api/libraries/{scene['library']}/tag-rules"
    tags = scene["client"].get(url).json()["tags"]
    return {tag["name"]: tag["mode"] for tag in tags}


def _edit(scene, action, tag_id):
    """Add/remove a tag on the media; return the HTTP status."""
    url = f"/api/captions/media/{scene['media']}/tags/{action}"
    return scene["client"].post(url, json={"tag_id": tag_id}).status_code


def test_added_tag_is_locked_until_released(scene):
    """An added tag resists every per-media removal, then unlocks."""
    red, media = scene["red"], scene["media"]
    _bulk(scene, add=[red])
    assert _rules(scene) == {"red": "add"}
    detail = scene["client"].get(f"/api/medias/{media}").json()
    assert detail["tags"][0]["tags"][0]["locked"] is True
    assert _edit(scene, "remove", red) == 409
    grounded = scene["client"].post(
        "/api/grounding/tags/remove", json={"key": str(media), "tag_id": red}
    )
    assert grounded.status_code == 409
    assert store.media_tag_names(media) == ["red"]
    scene["client"].delete(
        f"/api/libraries/{scene['library']}/tag-rules/{red}"
    )
    assert _rules(scene) == {}
    assert store.media_tag_names(media) == ["red"]
    assert _edit(scene, "remove", red) == 200
    assert store.media_tag_names(media) == []


def test_removed_tag_cannot_come_back(scene):
    """A removed tag is refused per media; other tags stay editable."""
    red, media = scene["red"], scene["media"]
    _bulk(scene, add=[red])
    _bulk(scene, remove=[red])
    assert _rules(scene) == {"red": "remove"}
    assert _edit(scene, "add", red) == 409
    assert store.blocked_tag_ids(media) == {red}
    assert store.media_tag_names(media) == []
    assert _edit(scene, "add", scene["blue"]) == 200
    assert _edit(scene, "remove", scene["blue"]) == 200


def test_scan_applies_the_rules_to_new_files(scene):
    """A file added later takes the library's added tags."""
    _bulk(scene, add=[scene["red"]], remove=[scene["blue"]])
    Image.new("RGB", (32, 32), (0, 0, 9)).save(scene["folder"] / "b.png")
    store.scan_library(scene["library"])
    ids = [row["id"] for row in store.list_library_media()]
    assert len(ids) == 2
    assert all(store.media_tag_names(i) == ["red"] for i in ids)


def test_other_library_media_stay_editable(scene, tmp_path_factory):
    """The lock stops at the library that manages the tag."""
    folder = tmp_path_factory.mktemp("other")
    Image.new("RGB", (32, 32), (0, 99, 0)).save(folder / "c.png")
    other = store.create_library("other", str(folder))
    store.scan_library(other)
    media_id = store.media_in_library_page(other, 0, 1)[0]["id"]
    _bulk(scene, add=[scene["red"]])
    assert store.add_tag_to_media(media_id, scene["red"])
    assert store.remove_tag_from_media(media_id, scene["red"])


def test_merged_tag_keeps_its_rule(scene):
    """Merging a managed tag into a namesake moves the lock along."""
    _bulk(scene, add=[scene["red"]])
    target = store.create_tag_category("color")
    kept = store.get_or_create_tag("red", target)
    assert store.move_tag(scene["red"], target) == kept
    assert _rules(scene) == {"red": "add"}
    assert not store.remove_tag_from_media(scene["media"], kept)
