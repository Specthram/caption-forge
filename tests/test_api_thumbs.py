"""Thumbnail caching: versioned URLs, revalidation, stale versions."""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.main import app
from src import settings
from src import sqlite_store as store
from src import wm_compose


@pytest.fixture(name="client")
def _client(store_db, thumb_cache_dir, monkeypatch, tmp_path):
    """Return a client over one ingested image, thumbnails enabled."""
    # pylint: disable=unused-argument
    monkeypatch.setattr(settings, "is_index_step_enabled", lambda _key: True)
    monkeypatch.setattr(
        wm_compose, "get_patches_dir", lambda: tmp_path / "patches"
    )
    monkeypatch.setattr(
        wm_compose, "get_composed_dir", lambda: tmp_path / "composed"
    )
    source = tmp_path / "red.png"
    Image.new("RGB", (64, 64), "red").save(source)
    store.ingest_file(source)
    with TestClient(app) as test_client:
        yield test_client


def _grid_thumb(client) -> str:
    """Return the thumbnail URL of the only card of the Medias grid."""
    return client.get("/api/medias/grid").json()["items"][0]["thumb"]


def test_a_grid_thumbnail_is_cached_for_good(client):
    """The grid's URL carries a version, and its answer never expires."""
    url = _grid_thumb(client)
    assert "?v=" in url
    response = client.get(url)
    assert response.status_code == 200
    assert "immutable" in response.headers["cache-control"]


def test_only_the_current_version_is(client):
    """A bare URL or an outdated version is served without that promise."""
    bare = _grid_thumb(client).split("?", maxsplit=1)[0]
    for url in (bare, f"{bare}?v=outdated"):
        response = client.get(url)
        assert response.status_code == 200
        assert "cache-control" not in response.headers


def test_a_known_thumbnail_is_not_sent_again(client):
    """A matching ETag gets an empty 304."""
    url = _grid_thumb(client)
    etag = client.get(url).headers["etag"]
    response = client.get(url, headers={"If-None-Match": etag})
    assert response.status_code == 304
    assert response.content == b""


def test_patching_a_watermark_changes_the_url(client):
    """New pixels get a new URL, itself current."""
    before = _grid_thumb(client)
    media_id = int(before.split("/")[3])
    zone_id = store.create_zone(
        media_id, {"x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3}
    )
    patch_sha = wm_compose.write_patch(
        zone_id, Image.new("RGB", (32, 32), "blue")
    )
    store.set_zone_patch(
        zone_id, "test", patch_sha, status=store.STATUS_PATCHED
    )
    after = _grid_thumb(client)
    assert after != before
    assert "immutable" in client.get(after).headers["cache-control"]
