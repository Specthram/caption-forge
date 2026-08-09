"""Tests for :mod:`src.deploy` (SQLite dataset deployment + sync state)."""

# Testing private helpers and a deliberate one-media item builder.
# pylint: disable=protected-access

import pytest

from src import deploy
from src import sqlite_store as store
from src import storage


@pytest.fixture(name="deployed")
def _deployed(tmp_path, monkeypatch, store_db):
    # pylint: disable=unused-argument
    """Set up a SQLite dataset with one media and a configured deploy root.

    Returns ``(dataset_id, key, image, deploy_root)`` where ``key`` is the
    media's database id, ``image`` its file path and ``deploy_root`` the deploy
    directory.
    """
    deploy_root = tmp_path / "deployed"
    monkeypatch.setattr(deploy, "get_deploy_dir", lambda: deploy_root)

    image = tmp_path / "pics" / "a.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image-bytes")
    dataset_id = store.create_dataset("my set")
    # The flat layout by default; ``TestRepeatFolders`` covers the other.
    # Both are the same placement rule under two names, so the bulk of the
    # suite exercises the one whose paths are easiest to assert on.
    store.set_deploy_target(dataset_id, layout=deploy.LAYOUT_COPIES)
    media_id, _ = store.ingest_file(str(image))
    store.add_media_to_dataset(dataset_id, media_id)
    storage.write_caption(dataset_id, str(media_id), "txt", "a cat")
    return dataset_id, str(media_id), str(image), deploy_root


def _items(key, image, hidden=False, ext="txt", missing=False, repeats=1):
    """Return a one-media deploy item list (hash from the file content)."""
    return [
        {
            "key": key,
            "path": image,
            "hidden": hidden,
            "ext": ext,
            "sha256": store.compute_sha256(image),
            "file_ext": "png",
            "missing": missing,
            "repeats": repeats,
        }
    ]


def _sha(image):
    """Return the content hash of an image file."""
    return store.compute_sha256(image)


class TestResolveTarget:
    """The typed target resolves into a parent path and a folder name."""

    def test_empty_falls_back_to_the_dataset_name(self):
        """An empty target writes under the dataset's own name."""
        assert deploy.resolve_target("", "character ryn") == {
            "parent": "",
            "leaf": "character ryn",
            "rejected": False,
        }

    def test_last_segment_is_the_leaf(self):
        """Everything before the last segment is the parent, kept as typed."""
        assert deploy.resolve_target("abc/folder1/test", "ds") == {
            "parent": "abc/folder1",
            "leaf": "test",
            "rejected": False,
        }

    def test_backslashes_are_normalized(self):
        """A Windows path is read the same as a slashed one."""
        assert deploy.resolve_target("abc\\test", "ds")["parent"] == "abc"

    def test_invalid_characters_are_slugified(self):
        """Reserved characters become dashes rather than failing the path."""
        assert deploy.resolve_target("a:b?/c*d", "ds") == {
            "parent": "a-b-",
            "leaf": "c-d",
            "rejected": False,
        }

    def test_parent_segments_are_dropped_and_flagged(self):
        """``..`` never escapes the root: it is dropped, and reported."""
        resolved = deploy.resolve_target("../../etc/test", "ds")
        assert resolved["parent"] == "etc"
        assert resolved["leaf"] == "test"
        assert resolved["rejected"] is True

    def test_an_absolute_path_is_flagged(self):
        """A drive letter or a leading slash is refused the same way."""
        assert deploy.resolve_target("D:/elsewhere/test", "ds")["rejected"]
        assert deploy.resolve_target("/etc/test", "ds")["rejected"]

    def test_a_blank_target_and_name_still_resolve(self):
        """A dataset always writes somewhere, even unnamed."""
        assert deploy.resolve_target("   ", "  ")["leaf"] == "dataset"


class TestStatusBeforeDeploy:
    """Nothing is deployed yet."""

    def test_dataset_red(self, deployed):
        """An undeployed dataset reports RED."""
        dataset_id, key, image, _ = deployed
        assert (
            deploy.dataset_status(dataset_id, _items(key, image)) == deploy.RED
        )

    def test_image_red(self, deployed):
        """An undeployed visible media reports RED."""
        dataset_id, key, image, _ = deployed
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png"
            )
            == deploy.RED
        )

    def test_no_root_is_none(self, deployed, monkeypatch):
        """With no deploy root configured the state is NONE."""
        dataset_id, key, image, _ = deployed
        monkeypatch.setattr(deploy, "get_deploy_dir", lambda: None)
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png"
            )
            == deploy.NONE
        )


class TestDeploy:
    """Deploying mirrors the dataset and turns it green."""

    def test_writes_hash_named_image_and_caption(self, deployed):
        """Files are named by content hash to avoid basename collisions."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        result = deploy.deploy_dataset(dataset_id, _items(key, image))
        folder = root / "my set"
        assert (folder / f"{sha}.png").is_file()
        assert (folder / f"{sha}.txt").read_text(encoding="utf-8") == "a cat"
        # The original basename is never used as the deployed name.
        assert not (folder / "a.png").exists()
        assert result["copied"] == 1

    def test_triggerword_prefix_applied(self, deployed):
        """Deployed captions carry the dataset's trigger-word prefix."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        store.add_triggerword_to_dataset(dataset_id, "xbl1")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        caption = (root / "my set" / f"{sha}.txt").read_text(encoding="utf-8")
        assert caption == "xbl1. a cat"

    def test_green_after_deploy(self, deployed):
        """Both image and dataset are GREEN once deployed."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png"
            )
            == deploy.GREEN
        )
        assert (
            deploy.dataset_status(dataset_id, _items(key, image))
            == deploy.GREEN
        )

    def test_edit_makes_orange(self, deployed):
        """Editing the caption after deploy makes the media ORANGE."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        storage.write_caption(dataset_id, key, "txt", "a dog")
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png"
            )
            == deploy.ORANGE
        )
        assert (
            deploy.dataset_status(dataset_id, _items(key, image))
            == deploy.ORANGE
        )


class TestHidden:
    """A hidden media is white and pruned from the folder on deploy."""

    def test_hidden_image_white(self, deployed):
        """A hidden media always reports WHITE."""
        dataset_id, key, image, _ = deployed
        assert (
            deploy.image_status(
                dataset_id, key, "txt", True, _sha(image), "png"
            )
            == deploy.WHITE
        )

    def test_deploy_prunes_hidden(self, deployed):
        """Deploying after hiding removes the media from the folder."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        # Hide it, then redeploy: the file must be pruned.
        result = deploy.deploy_dataset(
            dataset_id, _items(key, image, hidden=True)
        )
        folder = root / "my set"
        assert not (folder / f"{sha}.png").exists()
        assert not (folder / f"{sha}.txt").exists()
        assert result["removed"] == 2

    def test_hidden_still_present_makes_orange(self, deployed):
        """A hidden media left in the folder makes the dataset ORANGE."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        # Hide without redeploying: the stale file remains, so out of sync.
        assert (
            deploy.dataset_status(dataset_id, _items(key, image, hidden=True))
            == deploy.ORANGE
        )


class TestDeployTargetPath:
    """The folders written follow the dataset's configured target path."""

    def test_target_overrides_the_dataset_name(self, deployed):
        """A configured target replaces the dataset-name folder."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="custom folder")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (root / "custom folder" / f"{_sha(image)}.png").is_file()
        assert not (root / "my set").exists()

    def test_blank_target_falls_back(self, deployed):
        """A blank target is stored as unset (dataset name is used)."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="   ")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (root / "my set" / f"{_sha(image)}.png").is_file()

    def test_a_nested_target_creates_its_parents(self, deployed):
        """Only the last segment names the folder; the rest is nesting."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="abc/folder1/test")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        folder = root / "abc" / "folder1" / "test"
        assert (folder / f"{_sha(image)}.png").is_file()

    def test_undeploy_prunes_the_parents_it_created(self, deployed):
        """A nested target leaves nothing behind, empty parents included."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="abc/folder1/test")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        deploy.undeploy_dataset(dataset_id)
        assert not (root / "abc").exists()
        assert root.is_dir()

    def test_a_rejected_segment_still_writes_the_clean_path(self, deployed):
        """``..`` is dropped and the sync runs on what is left."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="../abc/test")
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (root / "abc" / "test" / f"{_sha(image)}.png").is_file()


class TestDifferentialDeploy:
    """A redeploy only rewrites what actually changed."""

    def test_first_deploy_writes_both_files(self, deployed):
        """The initial deploy writes the image and the caption (2 files)."""
        dataset_id, key, image, _ = deployed
        result = deploy.deploy_dataset(dataset_id, _items(key, image))
        assert result["written"] == 2

    def test_redeploy_unchanged_writes_nothing(self, deployed):
        """Re-deploying an up-to-date dataset touches no file."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        result = deploy.deploy_dataset(dataset_id, _items(key, image))
        assert result["written"] == 0

    def test_redeploy_after_edit_writes_only_caption(self, deployed):
        """Editing the caption then redeploying rewrites just the caption."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        storage.write_caption(dataset_id, key, "txt", "a dog")
        result = deploy.deploy_dataset(dataset_id, _items(key, image))
        assert result["written"] == 1


class TestDeployMedia:
    """Deploying a single media, scoped and differential."""

    def test_deploys_one_media(self, deployed):
        """A single media's files are written and it turns GREEN."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        result = deploy.deploy_media(dataset_id, _items(key, image)[0])
        assert result["deployed"] is True and result["written"] == 2
        assert (root / "my set" / f"{sha}.png").is_file()
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png")
            == deploy.GREEN
        )

    def test_second_deploy_is_differential(self, deployed):
        """Re-deploying the same media writes nothing."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_media(dataset_id, _items(key, image)[0])
        result = deploy.deploy_media(dataset_id, _items(key, image)[0])
        assert result["written"] == 0

    def test_hidden_media_is_not_deployed(self, deployed):
        """A hidden media writes nothing and reports not deployed."""
        dataset_id, key, image, root = deployed
        result = deploy.deploy_media(
            dataset_id, _items(key, image, hidden=True)[0]
        )
        assert result["deployed"] is False and result["written"] == 0
        assert not (root / "my set" / f"{_sha(image)}.png").exists()

    def test_leaves_other_media_untouched(self, deployed):
        """Deploying one media never prunes another media's files."""
        dataset_id, key, image, root = deployed
        folder = root / "my set"
        folder.mkdir(parents=True)
        # A stray file belonging to some other (already deployed) media.
        (folder / "otherhash.png").write_bytes(b"x")
        deploy.deploy_media(dataset_id, _items(key, image)[0])
        assert (folder / "otherhash.png").exists()

    def test_lowering_repeats_prunes_only_own_extras(self, deployed):
        """Deploying with fewer repeats prunes just this media's extras."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_media(dataset_id, _items(key, image, repeats=3)[0])
        result = deploy.deploy_media(dataset_id, _items(key, image)[0])
        folder = root / "my set"
        assert not (folder / f"{sha}_1.png").exists()
        assert not (folder / f"{sha}_2.txt").exists()
        assert result["removed"] == 4  # _1 and _2 image + caption


class TestUndeploy:
    """Removing deployed files, per media and per dataset."""

    def test_undeploy_media_removes_its_files(self, deployed):
        """Undeploying one media deletes its files and it turns RED."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        result = deploy.undeploy_media(dataset_id, sha, "png")
        folder = root / "my set"
        assert not (folder / f"{sha}.png").exists()
        assert not (folder / f"{sha}.txt").exists()
        assert result["removed"] == 2
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png")
            == deploy.RED
        )

    def test_undeploy_media_removes_all_repeats(self, deployed):
        """Every deployed copy of a media is removed, not just the first."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=3))
        result = deploy.undeploy_media(dataset_id, sha, "png")
        assert not (root / "my set").exists()
        assert result["removed"] == 6  # 3 images + 3 captions

    def test_undeploy_dataset_clears_folder(self, deployed):
        """Undeploying the dataset removes every file and turns it RED."""
        dataset_id, key, image, root = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=2))
        result = deploy.undeploy_dataset(dataset_id)
        assert not (root / "my set").exists()
        assert result["removed"] == 4
        assert (
            deploy.dataset_status(dataset_id, _items(key, image)) == deploy.RED
        )

    def test_undeploy_media_before_deploy_is_noop(self, deployed):
        """Undeploying a media that was never deployed removes nothing."""
        dataset_id, _, image, _ = deployed
        result = deploy.undeploy_media(dataset_id, _sha(image), "png")
        assert result["removed"] == 0


def _real_image(path, size):
    """Write a real solid-colour PNG at ``path``; return ``(path, sha)``."""
    from PIL import Image

    Image.new("RGB", size, (120, 30, 200)).save(str(path), format="PNG")
    return str(path), store.compute_sha256(str(path))


def _resize_items(key, image, sha, resolution, is_video=False, src_ext="png"):
    """Return a one-media deploy item carrying a resize ``resolution``."""
    return [
        {
            "key": key,
            "path": image,
            "hidden": False,
            "ext": "txt",
            "sha256": sha,
            "file_ext": deploy.deployed_ext(src_ext, is_video, resolution),
            "is_video": is_video,
            "resolution": resolution,
            "missing": False,
            "repeats": 1,
        }
    ]


class TestDeployedExt:
    """The on-disk extension follows the resize setting and media kind."""

    def test_image_becomes_png_when_resizing(self):
        """A resized image deploys as lossless PNG."""
        assert deploy.deployed_ext("jpg", False, 1280) == "png"

    def test_video_keeps_extension(self):
        """A video is never resized and keeps its extension."""
        assert deploy.deployed_ext("mp4", True, 1280) == "mp4"

    def test_no_resolution_keeps_extension(self):
        """With resizing off every media keeps its extension."""
        assert deploy.deployed_ext("jpg", False, 0) == "jpg"


class TestTargetSize:
    """Shortest-side downscaling preserves the aspect ratio, downscale only."""

    def test_downscales_to_shortest_side(self):
        """A landscape image lands its shortest side on the target."""
        assert deploy._target_size(3000, 2000, 1280) == (1920, 1280)

    def test_smaller_image_is_untouched(self):
        """An image already at or below the target is not upscaled."""
        assert deploy._target_size(800, 600, 1280) == (800, 600)

    def test_zero_resolution_is_untouched(self):
        """A zero target leaves the size unchanged."""
        assert deploy._target_size(3000, 2000, 0) == (3000, 2000)


class TestResizeDeploy:
    """Deploying under a resolution re-encodes images to fitted PNGs."""

    def test_downscales_large_image(self, deployed):
        """A large image is written at the shortest-side target as PNG."""
        from PIL import Image

        dataset_id, key, _, root = deployed
        big = root.parent / "big.png"
        image, sha = _real_image(big, (3000, 2000))
        deploy.deploy_dataset(dataset_id, _resize_items(key, image, sha, 1280))
        with Image.open(root / "my set" / f"{sha}.png") as out:
            assert min(out.size) == 1280
            assert out.size == (1920, 1280)

    def test_small_image_kept_at_original_size(self, deployed):
        """A small image is re-encoded to PNG but never upscaled."""
        from PIL import Image

        dataset_id, key, _, root = deployed
        small = root.parent / "small.jpg"
        image, sha = _real_image(small, (640, 480))
        deploy.deploy_dataset(
            dataset_id, _resize_items(key, image, sha, 1280, src_ext="jpg")
        )
        with Image.open(root / "my set" / f"{sha}.png") as out:
            assert out.size == (640, 480)

    def test_redeploy_same_resolution_writes_nothing(self, deployed):
        """An up-to-date resized copy is left untouched on redeploy."""
        dataset_id, key, _, root = deployed
        image, sha = _real_image(root.parent / "big.png", (3000, 2000))
        deploy.deploy_dataset(dataset_id, _resize_items(key, image, sha, 1280))
        result = deploy.deploy_dataset(
            dataset_id, _resize_items(key, image, sha, 1280)
        )
        assert result["written"] == 0

    def test_changing_resolution_rewrites_image(self, deployed):
        """Lowering the target rewrites the image at the new size."""
        from PIL import Image

        dataset_id, key, _, root = deployed
        image, sha = _real_image(root.parent / "big.png", (3000, 2000))
        deploy.deploy_dataset(dataset_id, _resize_items(key, image, sha, 1280))
        result = deploy.deploy_dataset(
            dataset_id, _resize_items(key, image, sha, 768)
        )
        assert result["written"] == 1
        with Image.open(root / "my set" / f"{sha}.png") as out:
            assert min(out.size) == 768


class TestTagsCaptionType:
    """Deploying on the virtual "tags" type writes the media's gallery tags."""

    def _tag(self, media_id, *names):
        """Attach one gallery tag per name (single dedicated category)."""
        existing = {
            row["name"]: row["id"] for row in store.list_tag_categories()
        }
        category = existing.get("z_deploy") or store.create_tag_category(
            "z_deploy"
        )
        for name in names:
            store.add_tag_to_media(
                media_id, store.get_or_create_tag(name, category)
            )

    def test_deploys_comma_joined_tags(self, deployed):
        """The .txt holds the media's tags, comma-separated."""
        dataset_id, key, image, root = deployed
        self._tag(int(key), "blue", "circle")
        deploy.deploy_dataset(dataset_id, _items(key, image, ext="tags"))
        txt = (root / "my set" / f"{_sha(image)}.txt").read_text(
            encoding="utf-8"
        )
        assert txt == "blue, circle"

    def test_triggerword_prefix_applied(self, deployed):
        """The trigger word prefixes the comma-joined tags, as elsewhere."""
        dataset_id, key, image, root = deployed
        store.add_triggerword_to_dataset(dataset_id, "xbl1")
        self._tag(int(key), "blue")
        deploy.deploy_dataset(dataset_id, _items(key, image, ext="tags"))
        txt = (root / "my set" / f"{_sha(image)}.txt").read_text(
            encoding="utf-8"
        )
        assert txt == "xbl1. blue"

    def test_editing_tags_makes_orange(self, deployed):
        """Adding a tag after deploy puts the media out of sync."""
        dataset_id, key, image, _ = deployed
        self._tag(int(key), "blue")
        deploy.deploy_dataset(dataset_id, _items(key, image, ext="tags"))
        assert (
            deploy.image_status(
                dataset_id, key, "tags", False, _sha(image), "png"
            )
            == deploy.GREEN
        )
        self._tag(int(key), "circle")
        assert (
            deploy.image_status(
                dataset_id, key, "tags", False, _sha(image), "png"
            )
            == deploy.ORANGE
        )


class TestRepeats:
    """A repeat count above one deploys extra suffixed copies."""

    def test_deploys_extra_copies(self, deployed):
        """Repeats write ``<hash>``, ``<hash>_2``... with their captions."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=3))
        folder = root / "my set"
        for stem in (sha, f"{sha}_2", f"{sha}_3"):
            assert (folder / f"{stem}.png").is_file()
            text = (folder / f"{stem}.txt").read_text(encoding="utf-8")
            assert text == "a cat"
        assert not (folder / f"{sha}_4.png").exists()

    def test_green_with_repeats(self, deployed):
        """Every copy present and up to date reports GREEN."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=3))
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png", 3
            )
            == deploy.GREEN
        )

    def test_raising_repeats_makes_orange(self, deployed):
        """Wanting more copies than deployed reports ORANGE."""
        dataset_id, key, image, _ = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (
            deploy.image_status(
                dataset_id, key, "txt", False, _sha(image), "png", 2
            )
            == deploy.ORANGE
        )

    def test_lowering_repeats_prunes_extras(self, deployed):
        """A leftover extra copy is ORANGE, then pruned on redeploy."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=3))
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png", 1)
            == deploy.ORANGE
        )
        deploy.deploy_dataset(dataset_id, _items(key, image))
        folder = root / "my set"
        assert not (folder / f"{sha}_1.png").exists()
        assert not (folder / f"{sha}_2.txt").exists()
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png", 1)
            == deploy.GREEN
        )

    def test_repeats_persisted_per_dataset_media(self, deployed):
        """The solver's counts round-trip through the store, zero included."""
        dataset_id, key, _, _ = deployed
        media_id = int(key)
        store.set_media_repeats_bulk(dataset_id, {media_id: 4})
        assert store.get_media_repeats(dataset_id, media_id) == 4
        assert store.media_in_dataset(dataset_id)[0]["repeats"] == 4
        store.set_media_repeats_bulk(dataset_id, {media_id: 0})
        assert store.get_media_repeats(dataset_id, media_id) == 0

    def test_a_media_the_solver_dropped_deploys_nothing(self, deployed):
        """Repeats of zero excludes a media, like hiding it does."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        result = deploy.deploy_dataset(
            dataset_id, _items(key, image, repeats=0)
        )
        assert result["copied"] == 0
        assert not (root / "my set" / f"{sha}.png").exists()
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png", 0)
            == deploy.WHITE
        )


def _video_items(dataset_id, tmp_path):
    """Return two video item lists (one with audio, one without).

    Both are plain videos (no resize, so they are copied verbatim); the audio
    flag is read from ``src.clips.probe``, patched per-test.
    """
    items = []
    for name in ("with_audio", "silent"):
        path = tmp_path / f"{name}.mp4"
        path.write_bytes(name.encode())
        media_id, _ = store.ingest_file(str(path))
        store.add_media_to_dataset(dataset_id, media_id)
        storage.write_caption(dataset_id, str(media_id), "txt", name)
        items.append(
            {
                "key": str(media_id),
                "path": str(path),
                "hidden": False,
                "ext": "txt",
                "sha256": store.compute_sha256(str(path)),
                "file_ext": "mp4",
                "is_video": True,
                "missing": False,
                "repeats": 1,
            }
        )
    return items


class TestSplitAudioDeploy:
    """Splitting silent videos into a ``_NOAUDIO`` sibling folder."""

    @staticmethod
    def _patch_audio(monkeypatch):
        """Make ``probe`` report audio for every file but ``silent.mp4``."""
        from pathlib import Path  # pylint: disable=import-outside-toplevel
        from src import clips  # pylint: disable=import-outside-toplevel

        monkeypatch.setattr(
            clips,
            "probe",
            lambda path: {"has_audio": "silent" not in Path(path).name},
        )

    def test_routes_silent_video_to_noaudio_folder(
        self, deployed, tmp_path, monkeypatch
    ):
        """A silent video lands in ``_NOAUDIO``; an audible one does not."""
        dataset_id, _, _, root = deployed
        self._patch_audio(monkeypatch)
        store.update_dataset(dataset_id, deploy_split_audio=True)
        items = _video_items(dataset_id, tmp_path)
        deploy.deploy_dataset(dataset_id, items)

        main = root / "my set"
        noaudio = root / "my set_NOAUDIO"
        audio_sha = items[0]["sha256"]
        silent_sha = items[1]["sha256"]
        assert (main / f"{audio_sha}.mp4").exists()
        assert not (main / f"{silent_sha}.mp4").exists()
        assert (noaudio / f"{silent_sha}.mp4").exists()
        assert (noaudio / f"{silent_sha}.txt").exists()

    def test_status_finds_video_in_noaudio_folder(
        self, deployed, tmp_path, monkeypatch
    ):
        """A split silent video still reads as GREEN, not RED."""
        dataset_id, _, _, _ = deployed
        self._patch_audio(monkeypatch)
        store.update_dataset(dataset_id, deploy_split_audio=True)
        items = _video_items(dataset_id, tmp_path)
        deploy.deploy_dataset(dataset_id, items)
        silent = items[1]
        assert (
            deploy.image_status(
                dataset_id,
                silent["key"],
                "txt",
                False,
                silent["sha256"],
                "mp4",
                1,
                is_video=True,
            )
            == deploy.GREEN
        )
        assert deploy.dataset_status(dataset_id, items) == deploy.GREEN

    def test_turning_split_off_repatriates_the_video(
        self, deployed, tmp_path, monkeypatch
    ):
        """Redeploying without the split clears the ``_NOAUDIO`` folder."""
        dataset_id, _, _, root = deployed
        self._patch_audio(monkeypatch)
        store.update_dataset(dataset_id, deploy_split_audio=True)
        items = _video_items(dataset_id, tmp_path)
        deploy.deploy_dataset(dataset_id, items)
        noaudio = root / "my set_NOAUDIO"
        assert noaudio.exists()

        store.update_dataset(dataset_id, deploy_split_audio=False)
        deploy.deploy_dataset(dataset_id, items)
        main = root / "my set"
        silent_sha = items[1]["sha256"]
        assert (main / f"{silent_sha}.mp4").exists()
        # The now-empty sibling is removed.
        assert not noaudio.exists()

    def test_undeploy_clears_both_folders(
        self, deployed, tmp_path, monkeypatch
    ):
        """Undeploy wipes the main and the ``_NOAUDIO`` folder."""
        dataset_id, _, _, root = deployed
        self._patch_audio(monkeypatch)
        store.update_dataset(dataset_id, deploy_split_audio=True)
        items = _video_items(dataset_id, tmp_path)
        deploy.deploy_dataset(dataset_id, items)
        deploy.undeploy_dataset(dataset_id)
        assert not (root / "my set").exists()
        assert not (root / "my set_NOAUDIO").exists()


class TestRepeatFolders:
    """The kohya layout: one ``<n>_<leaf>/`` folder per repeat count."""

    @pytest.fixture(autouse=True)
    def _folders(self, deployed):
        """Switch this dataset to the folder layout for the class."""
        store.set_deploy_target(deployed[0], layout=deploy.LAYOUT_FOLDERS)

    def test_groups_media_by_repeat_count(self, deployed):
        """A media is written once, in a folder named for its count."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=6))
        folder = root / "6_my set"
        assert (folder / f"{sha}.png").is_file()
        assert (folder / f"{sha}.txt").read_text(encoding="utf-8") == "a cat"
        assert not (root / "my set").exists()

    def test_a_single_repeat_keeps_its_prefix(self, deployed):
        """kohya reads the prefix, so there is never an unprefixed folder."""
        dataset_id, key, image, root = deployed
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (root / "1_my set" / f"{_sha(image)}.png").is_file()

    def test_the_folders_are_siblings_under_the_parent(self, deployed):
        """A nested target nests the parent, not the repeat folders."""
        dataset_id, key, image, root = deployed
        store.update_dataset(dataset_id, deploy_name="abc/folder1/test")
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=20))
        folder = root / "abc" / "folder1" / "20_test"
        assert (folder / f"{_sha(image)}.png").is_file()

    def test_a_changed_count_moves_the_media(self, deployed):
        """The old folder is emptied and dropped, not left behind."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=6))
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png", 2)
            == deploy.ORANGE
        )
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=2))
        assert (root / "2_my set" / f"{sha}.png").is_file()
        assert not (root / "6_my set").exists()
        assert (
            deploy.image_status(dataset_id, key, "txt", False, sha, "png", 2)
            == deploy.GREEN
        )

    def test_switching_layout_rewrites_everything(self, deployed):
        """Both layouts own the same leaf: one of them has to give."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=2))
        store.set_deploy_target(dataset_id, layout=deploy.LAYOUT_COPIES)
        assert (
            deploy.dataset_status(dataset_id, _items(key, image, repeats=2))
            == deploy.ORANGE
        )
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=2))
        assert not (root / "2_my set").exists()
        assert (root / "my set" / f"{sha}_2.png").is_file()

    def test_a_silent_video_keeps_the_prefix_and_gains_the_suffix(
        self, deployed, tmp_path, monkeypatch
    ):
        """The split suffixes the leaf; the repeat prefix stays in front."""
        dataset_id, _, _, root = deployed
        TestSplitAudioDeploy._patch_audio(monkeypatch)
        store.update_dataset(dataset_id, deploy_split_audio=True)
        items = _video_items(dataset_id, tmp_path)
        for item in items:
            item["repeats"] = 20
        deploy.deploy_dataset(dataset_id, items)
        assert (root / "20_my set" / f"{items[0]['sha256']}.mp4").is_file()
        noaudio = root / "20_my set_NOAUDIO"
        assert (noaudio / f"{items[1]['sha256']}.mp4").is_file()


class TestSkips:
    """What a deploy leaves behind, and what it says about it."""

    def test_a_media_without_a_caption_is_reported(self, deployed):
        """An empty caption would train on nothing: skipped, and listed."""
        dataset_id, key, image, _ = deployed
        items = _items(key, image)
        items[0]["caption"] = "   "
        plan = deploy.dataset_plan(dataset_id, items)
        assert plan["files"] == 0
        assert plan["skipped"][deploy.SKIP_NO_CAPTION] == [key]

    def test_a_clip_above_its_source_fps_is_skipped(self, deployed):
        """A segment cannot be shown more frames than its source holds."""
        dataset_id, key, image, _ = deployed
        items = _items(key, image)
        items[0].update(
            {"clip": {"fps": 24.0}, "source_fps": 16.0, "is_video": True}
        )
        plan = deploy.dataset_plan(dataset_id, items)
        assert plan["skipped"][deploy.SKIP_FPS] == [key]
        items[0]["source_fps"] = 30.0
        assert deploy.dataset_plan(dataset_id, items)["files"] == 1

    def test_the_plan_counts_what_a_deploy_would_do(self, deployed):
        """Read before write: missing, then stale, then nothing left to do."""
        dataset_id, key, image, _ = deployed
        items = _items(key, image)
        assert deploy.dataset_plan(dataset_id, items)["missing"] == 1
        deploy.deploy_dataset(dataset_id, items)
        assert deploy.dataset_plan(dataset_id, items)["synced"] == 1
        storage.write_caption(dataset_id, key, "txt", "a dog")
        items = _items(key, image)
        assert deploy.dataset_plan(dataset_id, items)["stale"] == 1

    def test_pruning_off_leaves_strays_alone(self, deployed):
        """An additive deploy never deletes — the plan says so too."""
        dataset_id, key, image, root = deployed
        sha = _sha(image)
        deploy.deploy_dataset(dataset_id, _items(key, image, repeats=3))
        store.set_deploy_target(dataset_id, prune=False)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert (root / "my set" / f"{sha}_2.png").is_file()
        assert (
            deploy.dataset_plan(dataset_id, _items(key, image))["pruned"] == 0
        )


class TestDeployHistory:
    """Every write leaves a line the panel can read back."""

    def test_runs_are_logged_newest_first(self, deployed):
        """Two runs, most recent first, an undeploy flagged as a warning."""
        dataset_id, _, _, _ = deployed
        store.log_deploy_run(dataset_id, "2 files written", store.STATUS_DONE)
        store.log_deploy_run(dataset_id, "2 files removed", store.STATUS_WARN)
        runs = store.deploy_runs(dataset_id)
        assert [run["summary"] for run in runs] == [
            "2 files removed",
            "2 files written",
        ]
        assert store.last_deploy_run(dataset_id)["status"] == "warn"

    def test_the_target_round_trips(self, deployed):
        """A patch writes only the fields it names."""
        dataset_id, _, _, _ = deployed
        store.set_deploy_target(dataset_id, target="out", caption_type="booru")
        store.set_deploy_target(dataset_id, prune=False)
        target = store.get_deploy_target(dataset_id)
        assert target["target"] == "out"
        assert target["caption_type"] == "booru"
        assert target["prune"] is False
        assert target["split"] is False
        assert target["layout"] == deploy.LAYOUT_COPIES


class TestTheDeployList:
    """The list is opt-in, and a sync refuses to write two datasets at once."""

    def test_only_added_datasets_are_listed(self, deployed):
        """A dataset shows up once it is added, and leaves when removed."""
        dataset_id, _, _, _ = deployed
        assert store.list_deploy_datasets() == []
        store.set_deploy_enabled(dataset_id, True)
        assert [row["id"] for row in store.list_deploy_datasets()] == [
            dataset_id
        ]
        assert store.get_deploy_target(dataset_id)["deployed"] is True
        store.set_deploy_enabled(dataset_id, False)
        assert store.list_deploy_datasets() == []

    def test_two_datasets_on_one_folder_collide(self, deployed):
        """Same resolved path, so neither may write: both are named."""
        dataset_id, _, _, _ = deployed
        other = store.create_dataset("other set")
        for identifier in (dataset_id, other):
            store.set_deploy_enabled(identifier, True)
            store.set_deploy_target(identifier, target="shared/out")
        clash = deploy.collision_of(dataset_id)
        assert clash is not None
        assert clash["path"] == "shared/out"
        assert sorted(row["name"] for row in clash["datasets"]) == [
            "my set",
            "other set",
        ]

    def test_a_colliding_sync_is_refused(self, deployed):
        """The write never happens: the message names both datasets."""
        dataset_id, key, image, _ = deployed
        other = store.create_dataset("other set")
        for identifier in (dataset_id, other):
            store.set_deploy_enabled(identifier, True)
            store.set_deploy_target(identifier, target="shared/out")
        with pytest.raises(ValueError, match="other set"):
            deploy.deploy_dataset(dataset_id, _items(key, image))

    def test_distinct_targets_do_not_collide(self, deployed):
        """Two datasets under one parent are fine — only the leaf matters."""
        dataset_id, _, _, _ = deployed
        other = store.create_dataset("other set")
        store.set_deploy_enabled(dataset_id, True)
        store.set_deploy_enabled(other, True)
        store.set_deploy_target(dataset_id, target="shared/one")
        store.set_deploy_target(other, target="shared/two")
        assert deploy.collisions() == []


class TestOrphans:
    """Folders under the root that no listed dataset claims."""

    def test_a_folder_nobody_writes_is_reported(self, deployed):
        """An old deploy left behind is found, and never touched."""
        dataset_id, key, image, root = deployed
        store.set_deploy_enabled(dataset_id, True)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        stale = root / "old set" / "6_repeat"
        stale.mkdir(parents=True)
        (stale / "leftover.png").write_bytes(b"x")
        orphans = deploy.orphan_dirs()
        assert [entry["name"] for entry in orphans] == ["old set/6_repeat"]
        assert orphans[0]["files"] == 1
        assert stale.is_dir()

    def test_a_listed_dataset_folder_is_not_an_orphan(self, deployed):
        """What the list claims is never reported as stray."""
        dataset_id, key, image, _ = deployed
        store.set_deploy_enabled(dataset_id, True)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        assert deploy.orphan_dirs() == []

    def test_an_undeployed_dataset_leaves_no_orphan(self, deployed):
        """Undeploy deletes the folders, so there is nothing left to report."""
        dataset_id, key, image, _ = deployed
        store.set_deploy_enabled(dataset_id, True)
        deploy.deploy_dataset(dataset_id, _items(key, image))
        deploy.undeploy_dataset(dataset_id)
        store.set_deploy_enabled(dataset_id, False)
        assert deploy.orphan_dirs() == []
