"""End-to-end tests for the Deploy routes: the opt-in list and its syncs.

Real repository, real routes, real deploy engine against the shared in-memory
database and a throwaway deploy root — what the page shows must be what the
disk holds, and a dataset must not appear on the list until it is added.
"""

import io
import os
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import caption_versions, deploy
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


class TestSyncFromDestination:
    """A sidecar edited in the folders is taken back as the latest caption."""

    @staticmethod
    def _sidecar(scenario):
        """Return the one ``.txt`` a synced kohya folder holds."""
        (path,) = (scenario["root"] / "1_alpha").glob("*.txt")
        return path

    @staticmethod
    def _back(test_client, dataset_id: int, caption_type: str = "txt"):
        """Post the reverse sync and return the raw response."""
        return test_client.post(
            "/api/deploy/from-destination",
            json={"dataset_id": dataset_id},
            params={"caption_type": caption_type},
        )

    def _deployed(self, test_client, scenario):
        """Add + sync the dataset; return its sidecar path."""
        dataset_id = scenario["dataset_id"]
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        _sync(test_client, dataset_id)
        return self._sidecar(scenario)

    def test_an_edited_sidecar_becomes_the_latest_version(self, client):
        """The body (prefix and final newline dropped) is a new head, kept."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        key = str(scenario["media_id"])
        store.add_triggerword_to_dataset(dataset_id, "zed")
        sidecar = self._deployed(test_client, scenario)
        assert sidecar.read_text(encoding="utf-8") == "zed. a cat"

        sidecar.write_text("zed. a black cat\n", encoding="utf-8")
        result = self._back(test_client, dataset_id).json()
        assert {
            name: result[name]
            for name in ("updated", "unchanged", "missing", "empty")
        } == {"updated": 1, "unchanged": 0, "missing": 0, "empty": 0}
        assert result["remaining"] == {"missing": 0, "stale": 0, "pruned": 0}
        assert storage.read_caption(dataset_id, key, "txt") == "a black cat"
        newest = caption_versions.tree(dataset_id, key, "txt")["nodes"][0]
        assert newest["source"] == "deploy"
        assert newest["is_head"] is True

        # The file is put back in the exact form a sync writes, so the
        # dataset reads as synced — not stale over a trailing newline.
        assert sidecar.read_text(encoding="utf-8") == "zed. a black cat"
        assert _status(test_client, dataset_id) == "green"

        # The next sync keeps the edit: it was taken back, not overwritten.
        _sync(test_client, dataset_id)
        assert sidecar.read_text(encoding="utf-8") == "zed. a black cat"
        assert self._back(test_client, dataset_id).json()["updated"] == 0

    def test_an_untouched_sidecar_writes_nothing(self, client):
        """A caption the folder agrees with costs no revision."""
        test_client, scenario = client
        self._deployed(test_client, scenario)
        key = str(scenario["media_id"])
        result = self._back(test_client, scenario["dataset_id"]).json()
        assert (result["updated"], result["unchanged"]) == (0, 1)
        tree = caption_versions.tree(scenario["dataset_id"], key, "txt")
        assert tree["versions"] == 1

    def test_an_editor_s_leftovers_are_cleaned_up(self, client):
        """A final newline alone is no edit, but it must not read as stale."""
        test_client, scenario = client
        sidecar = self._deployed(test_client, scenario)
        sidecar.write_text("a cat\n", encoding="utf-8")
        assert _status(test_client, scenario["dataset_id"]) == "orange"
        result = self._back(test_client, scenario["dataset_id"]).json()
        assert (result["updated"], result["unchanged"]) == (0, 1)
        assert sidecar.read_text(encoding="utf-8") == "a cat"
        assert _status(test_client, scenario["dataset_id"]) == "green"

    def test_a_blanked_sidecar_never_wipes_the_caption(self, client):
        """An emptied file is counted and ignored."""
        test_client, scenario = client
        sidecar = self._deployed(test_client, scenario)
        sidecar.write_text("\n", encoding="utf-8")
        result = self._back(test_client, scenario["dataset_id"]).json()
        assert (result["updated"], result["empty"]) == (0, 1)
        key = str(scenario["media_id"])
        assert storage.read_caption(scenario["dataset_id"], key, "txt") == (
            "a cat"
        )

    def test_a_missing_sidecar_is_reported(self, client):
        """A dataset never synced has nothing to take back."""
        test_client, scenario = client
        result = self._back(test_client, scenario["dataset_id"]).json()
        assert (result["updated"], result["missing"]) == (0, 1)

    def test_a_pinned_dataset_keeps_the_edit_to_itself(self, client):
        """A frozen dataset builds on its own revision and stays pinned."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        key = str(scenario["media_id"])
        storage.write_caption(
            dataset_id, key, "txt", "pinned", scope="dataset"
        )
        other = store.create_dataset("beta")
        store.add_media_to_dataset(other, scenario["media_id"])
        sidecar = self._deployed(test_client, scenario)
        assert sidecar.read_text(encoding="utf-8") == "pinned"

        sidecar.write_text("pinned, edited", encoding="utf-8")
        assert self._back(test_client, dataset_id).json()["updated"] == 1
        assert storage.read_caption(dataset_id, key, "txt") == "pinned, edited"
        assert storage.read_caption(other, key, "txt") == "a cat"
        _sync(test_client, dataset_id)
        assert sidecar.read_text(encoding="utf-8") == "pinned, edited"

    def test_the_newest_copy_wins(self, client):
        """Flat copies of one media: the most recently edited file is taken."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        store.set_media_repeats_bulk(dataset_id, {scenario["media_id"]: 2})
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        test_client.put(
            "/api/deploy/target",
            json={"dataset_id": dataset_id, "layout": "copies"},
        )
        _sync(test_client, dataset_id)
        first, second = sorted((scenario["root"] / "alpha").glob("*.txt"))
        first.write_text("older edit", encoding="utf-8")
        second.write_text("newer edit", encoding="utf-8")
        os.utime(first, (1, 1))
        result = self._back(test_client, dataset_id).json()
        assert result["updated"] == 1
        key = str(scenario["media_id"])
        assert storage.read_caption(dataset_id, key, "txt") == "newer edit"
        # The older copy is brought in line with the one that won.
        assert first.read_text(encoding="utf-8") == "newer edit"
        assert _status(test_client, dataset_id) == "green"

    def test_what_a_sync_still_has_to_do_is_reported(self, client):
        """A vanished image is not the sidecars' business — but it is said."""
        test_client, scenario = client
        self._deployed(test_client, scenario)
        (image,) = (scenario["root"] / "1_alpha").glob("*.png")
        image.unlink()
        result = self._back(test_client, scenario["dataset_id"]).json()
        assert result["remaining"]["missing"] == 1
        assert _status(test_client, scenario["dataset_id"]) == "orange"

    def test_the_workspace_caption_body_is_the_tiles_too(self, client):
        """No body on the target: tile, sync and reverse sync share one."""
        test_client, scenario = client
        dataset_id = scenario["dataset_id"]
        key = str(scenario["media_id"])
        storage.write_caption(dataset_id, key, "caption", "a long caption")
        test_client.post("/api/deploy/add", json={"dataset_id": dataset_id})
        params = {"dataset_id": dataset_id, "caption_type": "caption"}
        job = test_client.post(
            "/api/deploy/dataset",
            json={"dataset_id": dataset_id},
            params={"caption_type": "caption"},
        ).json()["job_id"]
        for _ in range(400):
            body = test_client.get(f"/api/jobs/{job}/result").json()
            if body["state"] in ("done", "error", "stopped"):
                break
        sidecar = self._sidecar(scenario)
        assert sidecar.read_text(encoding="utf-8") == "a long caption"
        state = test_client.get("/api/deploy/state", params=params).json()
        assert state["status"] == "green"
        assert state["caption_type"] == "caption"

        sidecar.write_text("a long caption, edited\n", encoding="utf-8")
        assert (
            self._back(test_client, dataset_id, "caption").json()["updated"]
            == 1
        )
        state = test_client.get("/api/deploy/state", params=params).json()
        assert state["status"] == "green"
        assert storage.read_caption(dataset_id, key, "caption") == (
            "a long caption, edited"
        )
        assert storage.read_caption(dataset_id, key, "txt") == "a cat"

    def test_the_tags_body_is_refused(self, client):
        """Tags have no revision to append to."""
        test_client, scenario = client
        response = self._back(test_client, scenario["dataset_id"], "tags")
        assert response.status_code == 400

    def test_the_run_is_logged(self, client):
        """The panel's history says what was taken back."""
        test_client, scenario = client
        self._deployed(test_client, scenario)
        self._back(test_client, scenario["dataset_id"])
        runs = test_client.get(
            "/api/deploy/target", params={"dataset_id": scenario["dataset_id"]}
        ).json()["runs"]
        assert "sync from destination" in runs[0]["summary"]


def _status(test_client, dataset_id: int) -> str:
    """Return a dataset's live sync state (green / orange / red …)."""
    return test_client.get(
        "/api/deploy/state", params={"dataset_id": dataset_id}
    ).json()["status"]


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
