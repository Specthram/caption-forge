"""Tests of the word-group balance engine and its routes."""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import caption_balance
from src import sqlite_store as store
from src import storage

GROUPS = [
    {"id": "g1", "label": "portrait", "words": ["portrait", "close-up"]},
    {"id": "g2", "label": "full body", "words": ["full body"]},
]


@pytest.fixture(name="scenario")
def _scenario(store_db, thumb_cache_dir, tmp_path):
    """Seed a dataset of four images with captions and one tag."""
    # pylint: disable=unused-argument
    for name, color in (
        ("a.png", (219, 68, 55)),
        ("b.png", (66, 133, 244)),
        ("c.png", (52, 168, 83)),
        ("d.png", (251, 188, 5)),
    ):
        Image.new("RGB", (64, 64), color).save(tmp_path / name)
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    media = sorted(store.list_library_media(), key=lambda row: row["name"])
    dataset_id = store.create_dataset("shapes")
    for row in media:
        store.add_media_to_dataset(dataset_id, row["id"])
    keys = [str(row["id"]) for row in media]
    storage.write_caption(dataset_id, keys[0], "txt", "A PORTRAIT of a cat")
    storage.write_caption(dataset_id, keys[1], "txt", "a full body shot")
    storage.write_caption(
        dataset_id, keys[2], "txt", "a portrait, full body, both"
    )
    storage.write_caption(dataset_id, keys[3], "txt", "a landscape")
    return {"dataset_id": dataset_id, "keys": keys}


@pytest.fixture(name="client")
def _client(scenario):
    """Return a TestClient bound to the seeded scenario."""
    from server.main import app  # pylint: disable=import-outside-toplevel

    with TestClient(app) as test_client:
        yield test_client, scenario


def _bucket(data, key):
    """Return one bucket of a distribution by key."""
    return next(item for item in data["buckets"] if item["key"] == key)


def test_matching_is_case_insensitive_and_literal():
    """A word matches as a substring, whatever the case, never fuzzily."""
    groups = caption_balance.normalize_groups(GROUPS)
    assert caption_balance.matched_group_ids("A PORTRAIT", [], groups) == [
        "g1"
    ]
    assert caption_balance.matched_group_ids("full_body", [], groups) == []


def test_a_tag_matches_only_on_equality():
    """A tag matches a word exactly; a tag merely containing it does not."""
    groups = caption_balance.normalize_groups(GROUPS)
    assert caption_balance.matched_group_ids("", ["Portrait"], groups) == [
        "g1"
    ]
    assert caption_balance.matched_group_ids("", ["portraits"], groups) == []


def test_normalize_drops_idless_groups_and_dedupes_words():
    """A group without an id is dropped; its words are de-duplicated."""
    groups = caption_balance.normalize_groups(
        [
            {"label": "no id", "words": ["x"]},
            {"id": "g1", "label": " a ", "words": [" cat ", "CAT", ""]},
        ]
    )
    assert groups == [{"id": "g1", "label": "a", "words": ["cat"]}]


def test_distribution_buckets_singles_mixed_and_no_match(scenario):
    """Each media lands in its group, a mixed combination, or no match."""
    data = caption_balance.distribution(
        scenario["dataset_id"], "txt", groups=GROUPS
    )
    assert data["total"] == 4
    assert [bucket["key"] for bucket in data["buckets"]] == [
        "g1",
        "g2",
        "g1+g2",
        "none",
    ]
    assert _bucket(data, "g1+g2")["label"] == "portrait + full body"
    assert _bucket(data, "g1+g2")["kind"] == "mixed"
    assert data["mixed_media"] == 1
    assert data["no_match_media"] == 1
    # A mixed media counts for both its groups in the panel's per-group count.
    assert data["group_counts"] == {"g1": 2, "g2": 2}


def test_distribution_excludes_hidden_unless_asked(scenario):
    """Hidden media leave the distribution, and come back on demand."""
    dataset_id = scenario["dataset_id"]
    store.set_media_hidden(dataset_id, int(scenario["keys"][0]), True)
    data = caption_balance.distribution(dataset_id, "txt", groups=GROUPS)
    assert data["total"] == 3
    assert data["hidden"] == 1
    # The only portrait-only media was the hidden one: its bucket is gone.
    assert [bucket["key"] for bucket in data["buckets"]] == [
        "g2",
        "g1+g2",
        "none",
    ]
    with_hidden = caption_balance.distribution(
        dataset_id, "txt", groups=GROUPS, include_hidden=True
    )
    assert with_hidden["total"] == 4


def test_groups_round_trip_through_the_api(client):
    """Saved groups come back normalized, and drive the distribution."""
    test_client, scenario = client
    dataset_id = scenario["dataset_id"]
    saved = test_client.put(
        "/api/balance/groups",
        json={"dataset_id": dataset_id, "groups": GROUPS},
    ).json()
    assert [group["id"] for group in saved["groups"]] == ["g1", "g2"]
    assert test_client.get(
        "/api/balance/groups", params={"dataset_id": dataset_id}
    ).json() == {"groups": caption_balance.normalize_groups(GROUPS)}

    data = test_client.get(
        "/api/balance/distribution",
        params={"dataset_id": dataset_id, "caption_type": "txt"},
    ).json()
    assert data["total"] == 4
    assert data["mixed_media"] == 1
    # The distribution never ships the media ids: the grid resolves them.
    assert all("media_ids" not in bucket for bucket in data["buckets"])


def test_grid_pages_the_selected_bucket(client):
    """A bucket key filters the grid; its tiles carry their group chips."""
    test_client, scenario = client
    dataset_id = scenario["dataset_id"]
    test_client.put(
        "/api/balance/groups",
        json={"dataset_id": dataset_id, "groups": GROUPS},
    )
    body = test_client.get(
        "/api/balance/grid",
        params={
            "dataset_id": dataset_id,
            "caption_type": "txt",
            "bucket": "g1+g2",
        },
    ).json()
    assert body["total"] == 1
    assert [chip["label"] for chip in body["items"][0]["groups"]] == [
        "portrait",
        "full body",
    ]

    every = test_client.get(
        "/api/balance/grid",
        params={"dataset_id": dataset_id, "caption_type": "txt"},
    ).json()
    assert every["total"] == 4
    no_match = next(item for item in every["items"] if not item["groups"])
    assert no_match["name"] == "d.png"


def test_grid_reports_a_dissolved_bucket_as_stale(client):
    """A selection whose combination no longer exists returns nothing."""
    test_client, scenario = client
    body = test_client.get(
        "/api/balance/grid",
        params={
            "dataset_id": scenario["dataset_id"],
            "caption_type": "txt",
            "bucket": "gone",
        },
    ).json()
    assert body == {"total": 0, "items": [], "stale": True}
