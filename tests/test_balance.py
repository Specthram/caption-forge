"""Tests of the tag balance engine, its solver and its routes."""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import balance
from src import sqlite_store as store


@pytest.fixture(name="scenario")
def _scenario(store_db, thumb_cache_dir, tmp_path):
    """Seed a dataset of four tagged images.

    ``a`` and ``b`` are women (``b`` is also a portrait), ``c`` is a man,
    ``d`` carries nothing at all — so every rule of the engine has a media
    that exercises it.
    """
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
    ids = [row["id"] for row in media]
    _tag(ids[0], "woman")
    _tag(ids[1], "woman")
    _tag(ids[1], "portrait")
    _tag(ids[2], "man")
    return {"dataset_id": dataset_id, "ids": ids}


@pytest.fixture(name="client")
def _client(scenario):
    """Return a TestClient bound to the seeded scenario."""
    from server.main import app  # pylint: disable=import-outside-toplevel

    with TestClient(app) as test_client:
        yield test_client, scenario


def _tag(media_id: int, name: str) -> None:
    """Attach a tag by name to a media (creating it if needed)."""
    category = store.list_tag_categories()[0]
    store.add_tag_to_media(
        media_id, store.get_or_create_tag(name, category["id"])
    )


def _node(data, node_id):
    """Return one node of a distribution by id."""
    return next(row for row in data["nodes"] if row["id"] == node_id)


def _family(node_id, words, **extra):
    """Return one family dict, ready to be normalized."""
    node = {
        "id": node_id,
        "label": node_id,
        "words": list(words),
        "children": [],
    }
    node.update(extra)
    return node


def _rule(words, **extra):
    """Return the effective rule of a one-family tree."""
    return balance.normalize_tree([_family("n", words, **extra)])[0]


def test_a_word_matches_a_tag_on_exact_equality():
    """A word is a tag name: no token, no substring, no caption."""
    rule = _rule(["woman"])
    assert balance.node_matches(rule, ["Woman", "sky"])
    assert not balance.node_matches(rule, ["womanly"])
    assert not balance.node_matches(rule, ["a woman standing"])


def test_all_mode_needs_every_word():
    """`all` is a conjunction: one missing tag is enough to miss."""
    rule = _rule(["woman", "portrait"], mode="all")
    assert balance.node_matches(rule, ["woman", "portrait"])
    assert not balance.node_matches(rule, ["woman"])


def test_a_negative_word_throws_a_match_back_out():
    """The positive rule decides first, the negative one can undo it."""
    rule = _rule(["woman"], neg=["nsfw"])
    assert balance.node_matches(rule, ["woman"])
    assert not balance.node_matches(rule, ["woman", "nsfw"])


def test_negative_all_mode_needs_every_negative_to_exclude():
    """`all` on the exclude side only fires on the full combination."""
    rule = _rule(["woman"], neg=["nsfw", "blur"], neg_mode="all")
    assert balance.node_matches(rule, ["woman", "nsfw"])
    assert not balance.node_matches(rule, ["woman", "nsfw", "blur"])


def test_an_empty_family_matches_nothing():
    """A family being written counts nothing, in either mode."""
    assert not balance.node_matches(_rule([]), ["woman"])
    assert not balance.node_matches(_rule([], mode="all"), ["woman"])


def test_normalize_defaults_inherit_and_clamps_targets():
    """A stored blob is read back with every key the engine expects."""
    tree = balance.normalize_tree(
        [
            {"id": "a", "words": [" woman ", "WOMAN"], "target": "140%"},
            {"label": "idless", "words": ["x"]},
            {"id": "b", "words": ["man"], "inherit": False, "target": "nope"},
        ]
    )
    assert [node["id"] for node in tree] == ["a", "b"]
    assert tree[0]["words"] == ["woman"]
    assert tree[0]["target"] == 100.0
    assert tree[0]["inherit"] is True
    assert tree[0]["mode"] == "any"
    assert tree[1]["inherit"] is False
    assert tree[1]["target"] is None


def test_an_inheriting_child_reuses_its_parents_rule():
    """A sub-family narrows its parent: parent mode and excludes apply."""
    parent = balance.normalize_tree(
        [_family("p", ["woman"], mode="all", neg=["nsfw"])]
    )[0]
    child = balance.normalize_tree([_family("c", ["portrait"])])[0]
    rule = balance.effective_node(child, parent)
    assert rule["mode"] == "all"
    assert rule["neg"] == ["nsfw"]
    assert rule["words"] == ["portrait"]


def test_a_child_without_tags_matches_on_its_parents(scenario):
    """Nothing of its own to narrow with means it *is* its parent.

    The card draws the parent's tags on it as dashed chips; they have to be
    the rule in force, or the card is describing something that is not
    happening.
    """
    tree = [
        _family(
            "w",
            ["woman"],
            children=[_family("empty", [])],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert _node(data, "empty")["count"] == _node(data, "w")["count"] == 2


def test_a_childs_own_tags_narrow_its_parent_rather_than_widen_it(scenario):
    """Adding a tag to a sub-family must never grow it back to its parent."""
    tree = [
        _family(
            "w",
            ["woman"],
            children=[_family("p", ["portrait"])],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert _node(data, "w")["count"] == 2
    assert _node(data, "p")["count"] == 1


def test_a_detached_child_keeps_its_own_rule():
    """Detaching a family cuts every tie with its parent's rule."""
    child = balance.normalize_tree([_family("c", ["portrait"])])[0]
    rule = balance.effective_node(child, None)
    assert rule["neg"] == []
    assert rule["mode"] == "any"


def test_a_sub_family_only_counts_inside_its_parent(scenario):
    """`portrait` under `man` counts nothing: no man is a portrait."""
    tree = [
        _family(
            "man",
            ["man"],
            children=[_family("portrait", ["portrait"])],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert _node(data, "man")["count"] == 1
    assert _node(data, "portrait")["count"] == 0


def test_a_detached_family_counts_on_the_whole_dataset(scenario):
    """Detached, the same sub-family finds the portrait outside its parent."""
    tree = [
        _family(
            "man",
            ["man"],
            children=[_family("portrait", ["portrait"], inherit=False)],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    row = _node(data, "portrait")
    assert row["count"] == 1
    assert row["detached"] is True
    assert row["parent_label"] is None


def test_no_match_counts_what_no_root_family_took(scenario):
    """The rest is measured against the roots, whatever the depth below."""
    data = balance.distribution(
        scenario["dataset_id"], tree=[_family("woman", ["woman"])]
    )
    assert data["total"] == 4
    assert data["no_match"] == 2


def test_sibling_overlaps_are_counted_not_bucketed(scenario):
    """A media matching two siblings counts in both, and is reported once."""
    tree = [_family("w", ["woman"]), _family("p", ["portrait"])]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert _node(data, "w")["count"] == 2
    assert _node(data, "p")["count"] == 1
    assert data["overlaps"] == 1


def test_hidden_media_leave_the_distribution_unless_asked(scenario):
    """The default view mirrors what a deploy would write."""
    store.set_media_hidden(
        scenario["dataset_id"], scenario["ids"][0], hidden=True
    )
    tree = [_family("w", ["woman"])]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert data["total"] == 3
    assert data["hidden"] == 1
    assert _node(data, "w")["count"] == 1
    wide = balance.distribution(
        scenario["dataset_id"], tree=tree, include_hidden=True
    )
    assert _node(wide, "w")["count"] == 2


def test_without_a_target_every_media_is_shown_once(scenario):
    """The solver only ever moves what a target asks it to move."""
    data = balance.distribution(
        scenario["dataset_id"], tree=[_family("w", ["woman"])]
    )
    assert set(data["repeats"].values()) == {1}
    assert data["exposure"] == 4
    assert _node(data, "w")["deviation"] is None


def test_the_solver_repeats_a_family_up_to_its_target(scenario):
    """Two women at 80% of the dataset: four copies each, target reached."""
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=80)],
    )
    row = _node(data, "w")
    assert row["exposure"] == 8
    assert data["exposure"] == 10
    assert row["deviation"] == 0.0
    assert row["within_tolerance"] is True
    assert data["out_of_tolerance"] == 0


def test_repeats_stop_at_the_datasets_ceiling(scenario):
    """The cap wins over the target, and the deviation says so."""
    store.set_balance_settings(scenario["dataset_id"], 1.0, 2)
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=80)],
    )
    row = _node(data, "w")
    assert max(data["repeats"].values()) == 2
    assert row["exposure"] == 4
    assert row["deviation"] == pytest.approx(-13.3)
    assert row["within_tolerance"] is False
    assert data["out_of_tolerance"] == 1


def test_an_unreachable_target_raises_the_rest_instead_of_deleting(scenario):
    """A target the family cannot reach must never empty the train set.

    Only ratios are solved, so the answer to "these two are too present" is
    to show the other two more — not to grind the family down to nothing.
    """
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=1)],
    )
    assert data["excluded"] == 0
    assert min(data["repeats"].values()) == 1
    assert _node(data, "w")["exposure"] == 2
    # Best effort, and honest about it: the rest hit the ceiling first.
    assert _node(data, "w")["within_tolerance"] is False


def test_a_family_covering_the_dataset_is_not_ground_to_zero(scenario):
    """The degenerate case: the family *is* its own pool, near enough."""
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman", "man", "portrait"], target=50)],
    )
    assert data["excluded"] == 0
    assert data["exposure"] >= data["total"]


def test_a_zero_target_drops_a_family_out_of_the_train_set(scenario):
    """0% is the explicit "drop this" lever — the ×0 a deploy skips."""
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=0)],
    )
    assert data["excluded"] == 2
    assert _node(data, "w")["exposure"] == 0


def test_the_solved_repeats_are_written_on_the_dataset(scenario):
    """A deploy reads the counts from the database, never recomputes them."""
    balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=80)],
    )
    assert (
        store.get_media_repeats(scenario["dataset_id"], scenario["ids"][0])
        == 4
    )
    assert (
        store.get_media_repeats(scenario["dataset_id"], scenario["ids"][2])
        == 1
    )


def test_a_read_that_does_not_persist_leaves_the_counts_alone(scenario):
    """The grid reads the same distribution without writing it twice."""
    balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=80)],
        persist=False,
    )
    assert (
        store.get_media_repeats(scenario["dataset_id"], scenario["ids"][0])
        == 1
    )


def test_exposure_is_measured_against_the_parents_own_exposure(scenario):
    """A sub-family's share is read inside its parent, repeats included."""
    tree = [
        _family(
            "w",
            ["woman"],
            target=80,
            children=[_family("p", ["portrait"])],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    child = _node(data, "p")
    assert child["parent_exposure"] == 8
    assert child["exposure"] == 4


def test_sub_families_may_sum_past_their_parent(scenario):
    """Two sub-families sharing a media each show it fully — and say so."""
    tree = [
        _family(
            "w",
            ["woman"],
            children=[
                _family("p", ["portrait"]),
                _family("all", ["woman"]),
            ],
        )
    ]
    data = balance.distribution(scenario["dataset_id"], tree=tree)
    assert _node(data, "w")["children_sum"] == 150


def test_most_repeated_lists_the_media_the_solver_leans_on(scenario):
    """The panel names the thin combinations, with the tags to go fill them."""
    data = balance.distribution(
        scenario["dataset_id"],
        tree=[_family("w", ["woman"], target=80)],
    )
    rows = data["most_repeated"]
    assert [row["repeats"] for row in rows] == [4, 4]
    assert rows[0]["words"] == ["woman"]
    assert rows[0]["families"][0]["label"] == "w"


def test_the_tree_round_trips_through_the_api(client):
    """What the panel saves is what the next read returns, normalized."""
    test_client, scenario = client
    tree = [
        _family(
            "w",
            ["woman", "woman"],
            target="60%",
            children=[_family("p", ["portrait"], inherit=False)],
        )
    ]
    saved = test_client.put(
        "/api/balance/groups",
        json={"dataset_id": scenario["dataset_id"], "tree": tree},
    )
    assert saved.status_code == 200
    read = test_client.get(
        "/api/balance/groups", params={"dataset_id": scenario["dataset_id"]}
    ).json()["tree"]
    assert read[0]["words"] == ["woman"]
    assert read[0]["target"] == 60.0
    assert read[0]["children"][0]["inherit"] is False


def test_the_solver_settings_round_trip_through_the_api(client):
    """Both sliders are stored on the dataset and clamped to a sane range."""
    test_client, scenario = client
    body = {
        "dataset_id": scenario["dataset_id"],
        "tolerance": 2.5,
        "max_repeats": 900,
    }
    saved = test_client.put("/api/balance/settings", json=body).json()
    assert saved == {"tolerance": 2.5, "max_repeats": 100}
    data = test_client.get(
        "/api/balance/distribution",
        params={"dataset_id": scenario["dataset_id"]},
    ).json()
    assert data["tolerance"] == 2.5
    assert data["max_repeats"] == 100


def test_the_distribution_route_hides_the_media_ids(client):
    """The tab reads counts; the ids stay server-side."""
    test_client, scenario = client
    test_client.put(
        "/api/balance/groups",
        json={
            "dataset_id": scenario["dataset_id"],
            "tree": [_family("w", ["woman"], target=80)],
        },
    )
    data = test_client.get(
        "/api/balance/distribution",
        params={"dataset_id": scenario["dataset_id"]},
    ).json()
    assert "repeats" not in data
    assert "media_ids" not in data["nodes"][0]
    assert data["nodes"][0]["exposure"] == 8


def test_grid_pages_the_selected_family(client):
    """Selecting a family filters the grid, and every tile carries its ×N."""
    test_client, scenario = client
    test_client.put(
        "/api/balance/groups",
        json={
            "dataset_id": scenario["dataset_id"],
            "tree": [_family("w", ["woman"], target=80)],
        },
    )
    grid = test_client.get(
        "/api/balance/grid",
        params={"dataset_id": scenario["dataset_id"], "node": "w"},
    ).json()
    assert grid["total"] == 2
    assert {item["repeats"] for item in grid["items"]} == {4}
    rest = test_client.get(
        "/api/balance/grid",
        params={"dataset_id": scenario["dataset_id"], "node": "none"},
    ).json()
    assert rest["total"] == 2


def test_grid_reports_a_removed_family_as_stale(client):
    """A selection the edits just dropped returns empty, not wrong."""
    test_client, scenario = client
    grid = test_client.get(
        "/api/balance/grid",
        params={"dataset_id": scenario["dataset_id"], "node": "ghost"},
    ).json()
    assert grid == {"total": 0, "items": [], "stale": True}
