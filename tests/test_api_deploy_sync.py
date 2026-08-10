"""End-to-end tests for the Deploy routes: the opt-in list and its syncs.

Real repository, real routes, real deploy engine against the shared in-memory
database and a throwaway deploy root — what the page shows must be what the
disk holds, and a dataset must not appear on the list until it is added.
"""

import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import deploy
from src import sqlite_store as store
from src import storage


@pytest.fixture(name="client")
def _client(store_db, monkeypatch, tmp_path):
    """Return ``(TestClient, scenario)`` with one captioned media seeded."""
    # pylint: disable=unused-argument
    root = tmp_path / "out"
    monkeypatch.setattr(deploy, "get_deploy_dir", lambda: root)
    from server.main import app  # pylint: disable=import-outside-toplevel

    image = tmp_path / "pics" / "a.png"
    image.parent.mkdir(parents=True)
    # A real PNG: the default deploy resolution re-encodes what it writes.
    Image.new("RGB", (64, 48), (120, 30, 200)).save(str(image), format="PNG")
    dataset_id = store.create_dataset("alpha")
    media_id, _ = store.ingest_file(str(image))
    store.add_media_to_dataset(dataset_id, media_id)
    storage.write_caption(dataset_id, str(media_id), "txt", "a cat")
    scenario = {
        "dataset_id": dataset_id,
        "media_id": media_id,
        "root": root,
    }
    # The worker only runs inside the app's lifespan — a sync is a job.
    with TestClient(app) as test_client:
        yield test_client, scenario


class TestTheList:
    """A dataset appears once it is added, and leaves when undeployed."""

    def test_the_fleet_starts_with_nothing_deployed(self, client):
        """Every dataset rides along, none of them on the list."""
        test_client, _ = client
        fleet = test_client.get("/api/deploy/fleet").json()
        assert [row["deployed"] for row in fleet["datasets"]] == [False]
        assert fleet["datasets"][0]["media"] == 1
        assert fleet["datasets"][0]["uncaptioned"] == 0
        assert fleet["collisions"] == []

    def test_adding_lists_the_dataset_without_writing(self, client):
        """The tile shows up as never synced; the disk is still empty."""
        test_client, scenario = client
        state = test_client.post(
            "/api/deploy/add", json={"dataset_id": scenario["dataset_id"]}
        ).json()
        assert state["deployed"] is True
        assert state["status"] == "red"
        assert not scenario["root"].exists()
        fleet = test_client.get("/api/deploy/fleet").json()
        assert fleet["datasets"][0]["deployed"] is True

    def test_undeploy_takes_it_off_the_list(self, client):
        """The folders go, the dataset leaves the page, the run is logged."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        _sync(test_client, dataset_id)
        assert (scenario["root"] / "1_alpha").is_dir()

        test_client.post(
            "/api/deploy/undeploy", json={"dataset_id": dataset_id}
        )
        assert not (scenario["root"] / "1_alpha").exists()
        fleet = test_client.get("/api/deploy/fleet").json()
        assert fleet["datasets"][0]["deployed"] is False
        runs = test_client.get(
            "/api/deploy/target", params={"dataset_id": dataset_id}
        ).json()["runs"]
        assert "removed from the list" in runs[0]["summary"]


class TestTheTargetPath:
    """The typed target decides the folders, and the panel says which."""

    def test_a_nested_target_writes_repeat_folders_at_its_parent(self, client):
        """``abc/folder1/test`` puts ``1_test/`` under ``abc/folder1/``."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        panel = test_client.put(
            "/api/deploy/target",
            json={"dataset_id": dataset_id, "target": "abc/folder1/test"},
        ).json()
        assert panel["parent"] == "abc/folder1"
        assert panel["leaf"] == "test"
        assert panel["path"].endswith("abc/folder1/{repeats}_test/")

        _sync(test_client, dataset_id)
        assert (scenario["root"] / "abc" / "folder1" / "1_test").is_dir()

    def test_flat_copies_write_one_folder(self, client):
        """The other layout is one folder named by the leaf."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        test_client.put(
            "/api/deploy/target",
            json={"dataset_id": dataset_id, "layout": "copies"},
        )
        _sync(test_client, dataset_id)
        assert (scenario["root"] / "alpha").is_dir()
        assert not (scenario["root"] / "1_alpha").exists()

    def test_a_rejected_segment_is_reported(self, client):
        """``..`` is dropped, and the panel says the target was cleaned."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        panel = test_client.put(
            "/api/deploy/target",
            json={"dataset_id": dataset_id, "target": "../abc/test"},
        ).json()
        assert panel["rejected"] is True
        assert panel["parent"] == "abc"

    def test_the_trigger_field_rewrites_the_words(self, client):
        """The panel's one-line field is the dataset's whole trigger list."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        panel = test_client.put(
            "/api/deploy/trigger",
            json={"dataset_id": dataset_id, "words": "xbl1, xbl2"},
        ).json()
        assert panel["trigger"] == "xbl1. xbl2."
        panel = test_client.put(
            "/api/deploy/trigger",
            json={"dataset_id": dataset_id, "words": "xbl2"},
        ).json()
        assert panel["trigger"] == "xbl2."


class TestCollisions:
    """Two datasets on one folder: nobody writes, and the page says so."""

    @staticmethod
    def _clash(test_client, first, second) -> None:
        """Point two listed datasets at the very same target."""
        for dataset_id in (first, second):
            test_client.post(
                "/api/deploy/add", json={"dataset_id": dataset_id}
            )
            test_client.put(
                "/api/deploy/target",
                json={"dataset_id": dataset_id, "target": "shared/out"},
            )

    def test_the_sync_is_refused(self, client):
        """A 409 naming both datasets, and nothing on disk."""
        test_client, scenario = client
        other = store.create_dataset("beta")
        self._clash(test_client, scenario["dataset_id"], other)
        response = test_client.post(
            "/api/deploy/dataset", json={"dataset_id": scenario["dataset_id"]}
        )
        assert response.status_code == 409
        assert "beta" in response.json()["detail"]
        assert not (scenario["root"] / "shared").exists()

    def test_the_fleet_and_the_tile_carry_the_clash(self, client):
        """The banner is derived state, not a toast that scrolls away."""
        test_client, scenario = client
        other = store.create_dataset("beta")
        self._clash(test_client, scenario["dataset_id"], other)
        fleet = test_client.get("/api/deploy/fleet").json()
        assert fleet["collisions"][0]["path"] == "shared/out"
        state = test_client.get(
            "/api/deploy/state", params={"dataset_id": other}
        ).json()
        assert sorted(state["collision"]["datasets"]) == ["alpha", "beta"]

    def test_sync_all_skips_the_clashing_datasets(self, client):
        """One bad pair must not cost the rest of the list its run."""
        test_client, scenario = client
        other = store.create_dataset("beta")
        self._clash(test_client, scenario["dataset_id"], other)
        result = test_client.post("/api/deploy/all", json={}).json()
        assert result["jobs"] == []
        assert sorted(result["skipped"]) == ["alpha", "beta"]


class TestOrphanFolders:
    """Folders under the root nobody claims are reported, never deleted."""

    def test_a_stray_folder_is_listed(self, client):
        """An old deploy left behind shows up with its size."""
        test_client, scenario = client
        stale = scenario["root"] / "old" / "6_repeat"
        stale.mkdir(parents=True)
        (stale / "leftover.png").write_bytes(b"xx")
        payload = test_client.get("/api/deploy/orphans").json()
        assert payload["folders"][0]["name"] == "old/6_repeat"
        assert payload["folders"][0]["files"] == 1
        assert stale.is_dir()

    def test_a_synced_dataset_is_not_an_orphan(self, client):
        """What the list claims is never reported as stray."""
        test_client, scenario = client
        test_client.post(
            "/api/deploy/add", json={"dataset_id": scenario["dataset_id"]}
        )
        _sync(test_client, scenario["dataset_id"])
        assert test_client.get("/api/deploy/orphans").json()["folders"] == []


class TestTheArchive:
    """The .zip is the plan, deployed or not."""

    def test_zipping_never_needs_a_sync(self, client):
        """A dataset that was never written still downloads its archive."""
        test_client, scenario = client
        names = _zip_names(test_client, scenario["dataset_id"])
        assert sorted(name.split(".")[-1] for name in names) == ["png", "txt"]
        # Building the archive must not deploy anything on the way.
        assert not scenario["root"].exists()

    def test_zipping_works_without_a_deploy_root(self, client, monkeypatch):
        """No root configured is no obstacle: nothing is written anyway."""
        test_client, scenario = client
        monkeypatch.setattr(deploy, "get_deploy_dir", lambda: None)
        assert len(_zip_names(test_client, scenario["dataset_id"])) == 2

    def test_the_archive_carries_the_current_captions(self, client):
        """A caption edited after the last sync is the one that is zipped."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        _sync(test_client, dataset_id)
        storage.write_caption(
            dataset_id, str(scenario["media_id"]), "txt", "a dog"
        )
        payload = test_client.get(
            "/api/deploy/zip", params={"dataset_id": dataset_id}
        )
        with zipfile.ZipFile(io.BytesIO(payload.content)) as archive:
            caption = next(
                name for name in archive.namelist() if name.endswith(".txt")
            )
            assert archive.read(caption).decode() == "a dog"

    def test_an_empty_dataset_has_nothing_to_zip(self, client):
        """Nothing to write is a 400, not an empty archive."""
        test_client, _ = client
        empty = store.create_dataset("empty")
        response = test_client.get(
            "/api/deploy/zip", params={"dataset_id": empty}
        )
        assert response.status_code == 400


def _zip_names(test_client, dataset_id: int) -> list:
    """Return the entry names of a dataset's downloaded archive."""
    response = test_client.get(
        "/api/deploy/zip", params={"dataset_id": dataset_id}
    )
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        return archive.namelist()


def _sync(test_client, dataset_id: int) -> dict:
    """Run a dataset's sync through the single worker and return its result."""
    job_id = test_client.post(
        "/api/deploy/dataset", json={"dataset_id": dataset_id}
    ).json()["job_id"]
    for _ in range(400):
        body = test_client.get(f"/api/jobs/{job_id}/result").json()
        if body["state"] in ("done", "stopped", "error"):
            assert body["state"] == "done", body
            return body["result"]
    raise AssertionError("the sync never finished")
