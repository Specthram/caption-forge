"""Tests of the caption version trees behind the "⑂ Versions" overlay.

Cover the engine (:mod:`src.caption_versions`) against the in-memory
database fixture and the routes that expose it: labelling of the trunk and
of a sub-tree, the overview a page of media resolves to, the four single
operations (head, pin, branch, delete) and the five bulk ones.
"""

import pytest
from fastapi.testclient import TestClient

from src import caption_versions
from src import sqlite_store as store
from src import storage


@pytest.fixture(name="scenario")
def _scenario(store_db, tmp_path):
    """Seed two datasets sharing one media captioned three times."""
    # pylint: disable=unused-argument
    path = tmp_path / "shot.png"
    path.write_bytes(b"versions-fixture")
    media_id = store.ingest_file(str(path))[0]
    dataset_id = store.create_dataset("character_ryn")
    other_id = store.create_dataset("concept_rain")
    store.add_media_to_dataset(dataset_id, media_id)
    store.add_media_to_dataset(other_id, media_id)
    key = str(media_id)
    storage.write_caption(dataset_id, key, "txt", "first", source="vlm")
    storage.write_caption(dataset_id, key, "txt", "second", source="replace")
    storage.write_caption(dataset_id, key, "txt", "third")
    return {"dataset_id": dataset_id, "other_id": other_id, "key": key}


@pytest.fixture(name="client")
def _client(scenario):
    """Return a TestClient bound to the seeded scenario."""
    from server.main import app  # pylint: disable=import-outside-toplevel

    with TestClient(app) as test_client:
        yield test_client, scenario


def _tree(scenario):
    """Return the seeded media's tree for its dataset."""
    return caption_versions.tree(
        scenario["dataset_id"], scenario["key"], "txt"
    )


def test_trunk_is_numbered_oldest_first(scenario):
    """The head and its ancestors read r1, r2, r3 — newest node first."""
    tree = _tree(scenario)
    assert [node["label"] for node in tree["nodes"]] == ["r3", "r2", "r1"]
    assert tree["nodes"][0]["is_head"] is True
    assert tree["nodes"][0]["is_effective"] is True
    assert tree["effective_label"] == "r3"
    assert tree["pinned"] is False


def test_source_is_recorded_per_revision(scenario):
    """Each write tags its provenance; a hand save defaults to manual."""
    nodes = {node["label"]: node for node in _tree(scenario)["nodes"]}
    assert nodes["r1"]["source"] == "vlm"
    assert nodes["r2"]["source"] == "replace"
    assert nodes["r3"]["source"] == "manual"


def test_branch_labels_and_pins_only_this_dataset(scenario):
    """A sub-tree is named after its parent and freezes one dataset."""
    parent = _tree(scenario)["nodes"][1]["id"]  # r2
    caption_versions.branch(scenario["dataset_id"], parent, "rain variant")
    tree = _tree(scenario)
    branch = next(node for node in tree["nodes"] if node["depth"] > 0)
    assert branch["label"] == "r2·a"
    assert branch["parent_label"] == "r2"
    assert branch["alias"] == "rain variant"
    assert branch["source"] == "branch"
    assert branch["is_effective"] is True
    assert tree["pinned"] is True
    # The other dataset still follows the shared head.
    other = caption_versions.tree(scenario["other_id"], scenario["key"], "txt")
    assert other["effective_label"] == "r3"
    assert other["pinned"] is False


def test_pin_chips_name_the_pinning_datasets(scenario):
    """A pinned revision carries a chip per dataset that froze it."""
    second = _tree(scenario)["nodes"][1]["id"]
    caption_versions.set_pin(
        scenario["other_id"], scenario["key"], "txt", second
    )
    node = next(
        node for node in _tree(scenario)["nodes"] if node["id"] == second
    )
    assert [pin["name"] for pin in node["pins"]] == ["concept_rain"]
    assert node["prunable"] is False


def test_set_head_moves_every_following_dataset(scenario):
    """Making r1 the head switches the datasets that follow it."""
    first = _tree(scenario)["nodes"][2]["id"]
    assert caption_versions.set_head(first) is True
    assert (
        storage.read_caption(scenario["other_id"], scenario["key"], "txt")
        == "first"
    )


def test_delete_reattaches_children_and_guards_the_head(scenario):
    """r2 goes away with r3 reparented on r1; the head itself cannot."""
    nodes = _tree(scenario)["nodes"]
    head, second = nodes[0]["id"], nodes[1]["id"]
    assert caption_versions.delete(head) is False
    assert caption_versions.delete(second) is True
    tree = _tree(scenario)
    assert [node["label"] for node in tree["nodes"]] == ["r2", "r1"]
    assert store.get_revision(head)["parent_revision_id"] != second


def test_delete_refuses_a_pinned_revision(scenario):
    """A revision another dataset points at survives a delete."""
    second = _tree(scenario)["nodes"][1]["id"]
    caption_versions.set_pin(
        scenario["other_id"], scenario["key"], "txt", second
    )
    assert caption_versions.delete(second) is False


def test_overview_reports_the_row_state(scenario):
    """The left column says how many versions and what the dataset shows."""
    keys = [scenario["key"]]
    rows = caption_versions.overview(scenario["dataset_id"], keys, "txt")
    assert rows[0]["versions"] == 3
    assert rows[0]["state"] == "follow"
    assert rows[0]["effective_label"] == "r3"
    assert rows[0]["can_rollback"] is True
    assert rows[0]["prunable"] == 2
    caption_versions.bulk(scenario["dataset_id"], keys, "txt", "rollback")
    rows = caption_versions.overview(scenario["dataset_id"], keys, "txt")
    assert rows[0]["state"] == "pinned"
    assert rows[0]["effective_label"] == "r2"


def test_overview_row_without_caption(scenario):
    """A media with no caption of the type reads as an empty row."""
    rows = caption_versions.overview(
        scenario["dataset_id"], [scenario["key"]], "booru"
    )
    assert rows[0]["state"] == "none"
    assert rows[0]["versions"] == 0


def test_bulk_pin_then_follow_head(scenario):
    """Pinning the selection freezes it; following head releases the pins."""
    keys = [scenario["key"]]
    dataset_id = scenario["dataset_id"]
    assert caption_versions.bulk(dataset_id, keys, "txt", "pin_current") == {
        "affected": 1
    }
    assert caption_versions.overview(dataset_id, keys, "txt")[0]["pinned"]
    assert caption_versions.bulk(dataset_id, keys, "txt", "follow_head") == {
        "affected": 1
    }
    assert not caption_versions.overview(dataset_id, keys, "txt")[0]["pinned"]


def test_bulk_branch_uses_the_label(scenario):
    """A bulk sub-tree names every new node with the given label."""
    caption_versions.bulk(
        scenario["dataset_id"],
        [scenario["key"]],
        "txt",
        "branch",
        "booru short",
    )
    branch = _tree(scenario)["nodes"][0]
    assert branch["alias"] == "booru short"
    assert branch["depth"] == 1


def test_bulk_prune_keeps_head_and_pins(scenario):
    """Pruning the selection drops the superseded revisions only."""
    keys = [scenario["key"]]
    second = _tree(scenario)["nodes"][1]["id"]
    caption_versions.set_pin(
        scenario["other_id"], scenario["key"], "txt", second
    )
    assert caption_versions.bulk(
        scenario["dataset_id"], keys, "txt", "prune"
    ) == {"affected": 1}
    labels = [node["label"] for node in _tree(scenario)["nodes"]]
    assert labels == ["r2", "r1"]


def test_bulk_rejects_an_unknown_action(scenario):
    """An action outside the five offered ones is a programming error."""
    with pytest.raises(ValueError):
        caption_versions.bulk(
            scenario["dataset_id"], [scenario["key"]], "txt", "nope"
        )


def test_tags_type_has_no_history(scenario):
    """The virtual tags type is refused rather than faked."""
    assert (
        caption_versions.overview(
            scenario["dataset_id"], [scenario["key"]], storage.TAGS_TYPE
        )
        == []
    )
    assert (
        caption_versions.tree(
            scenario["dataset_id"], scenario["key"], storage.TAGS_TYPE
        )["versions"]
        == 0
    )


def test_routes_expose_the_tree_and_the_operations(client):
    """The overlay's endpoints read, pin, alias and refuse a bad delete."""
    test_client, scenario = client
    params = {
        "dataset_id": scenario["dataset_id"],
        "caption_type": "txt",
    }
    body = test_client.get(
        "/api/versions/overview",
        params={**params, "keys": [scenario["key"]]},
    ).json()
    assert body["items"][0]["versions"] == 3

    tree = test_client.get(
        "/api/versions/tree", params={**params, "key": scenario["key"]}
    ).json()
    head_id = tree["nodes"][0]["id"]
    second_id = tree["nodes"][1]["id"]

    assert (
        test_client.post(
            "/api/versions/pin",
            params={**params, "key": scenario["key"]},
            json={"revision_id": second_id},
        ).status_code
        == 200
    )
    assert (
        test_client.post(
            "/api/versions/alias",
            json={"revision_id": second_id, "alias": "gold master"},
        ).status_code
        == 200
    )
    assert (
        test_client.delete(
            "/api/versions/revision", params={"revision_id": head_id}
        ).status_code
        == 409
    )
    tree = test_client.get(
        "/api/versions/tree", params={**params, "key": scenario["key"]}
    ).json()
    node = next(n for n in tree["nodes"] if n["id"] == second_id)
    assert node["alias"] == "gold master"
    assert node["is_effective"] is True
    assert tree["pinned"] is True
