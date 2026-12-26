"""Tests for the clip repository (:mod:`src.sqlite_store.clips`).

The fixtures use a stub video file and a patched probe: creating a clip must
never depend on ffmpeg being installed, only on the row it writes.
"""

import pytest

from src import clips
from src import sqlite_store as store
from src.sqlite_store import clips as clips_store

RANGE = {"start": 2.0, "end": 7.0625}
RECT = {"x": 10, "y": 20, "w": 50, "h": 40}


@pytest.fixture(name="probe_stub", autouse=True)
def _probe_stub(monkeypatch):
    """Answer every probe with a 1920x1080, 30 fps, one-minute source."""
    monkeypatch.setattr(
        clips,
        "probe",
        lambda path: {
            "duration": 60.0,
            "fps": 30.0,
            "width": 1920,
            "height": 1080,
            "has_audio": True,
        },
    )


@pytest.fixture(name="clip_ref")
def _clip_ref(tmp_path, store_db):
    # pylint: disable=unused-argument
    """Return ``(dataset_id, media_id)`` for one video in a dataset."""
    video = tmp_path / "shoot.mp4"
    video.write_bytes(b"not really a video")
    media_id, _ = store.ingest_file(str(video))
    dataset_id = store.create_dataset("d")
    store.add_media_to_dataset(dataset_id, media_id)
    return dataset_id, media_id


class TestCreateClip:
    """Creating the virtual row that stands for a segment."""

    def test_stores_the_segment_snapped_to_the_frame_grid(self, clip_ref):
        """A range typed off-grid is stored on it, never as sent."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, {"start": 2.0, "end": 7.0})

        clip = store.get_clip(clip_id)
        assert clip["parent_media_id"] == media_id
        assert clip["frames"] == 81
        assert (clip["frames"] - 1) % 4 == 0
        assert clip["fps"] == 16.0

    def test_the_size_is_the_cropped_source_pixels(self, clip_ref):
        """Like a crop, a clip records what its rectangle holds."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        clip = store.get_clip(clip_id)
        assert (clip["width"], clip["height"]) == (960, 432)

    def test_no_file_is_created(self, clip_ref, tmp_path):
        """A clip is strictly virtual until its dataset is deployed."""
        _, media_id = clip_ref
        store.create_clip(media_id, RANGE, RECT)

        assert sorted(p.name for p in tmp_path.iterdir()) == ["shoot.mp4"]

    def test_the_effective_file_is_the_source_video(self, clip_ref):
        """Nothing is rendered: the segment lives inside the parent's bytes."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        assert store.effective_file(clip_id) == store.effective_file(media_id)

    def test_an_identical_segment_reuses_the_same_clip(self, clip_ref):
        """The synthetic hash collides, so no duplicate row is created."""
        _, media_id = clip_ref
        first = store.create_clip(media_id, RANGE, RECT)

        assert store.create_clip(media_id, dict(RANGE), dict(RECT)) == first
        assert len(store.list_clips(media_id)) == 1

    def test_a_different_audio_flag_is_a_different_clip(self, clip_ref):
        """Muting changes what ffmpeg renders, so it changes the identity."""
        _, media_id = clip_ref
        kept = store.create_clip(media_id, RANGE, RECT, mute=False)
        muted = store.create_clip(media_id, RANGE, RECT, mute=True)

        assert kept != muted

    def test_a_clip_cannot_be_aliased_again(self, clip_ref):
        """Aliases do not nest: a segment is always cut from a real video."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE)

        with pytest.raises(ValueError):
            store.create_clip(clip_id, RANGE)


class TestUpdateClip:
    """Re-editing a segment."""

    def test_re_trimming_re_hashes_and_re_snaps(self, clip_ref):
        """The new segment lands on the grid and gets a new identity."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)
        before = store.get_clip(clip_id)["sha256"]

        after = store.update_clip(clip_id, {"start": 3.0, "end": 9.0})

        assert after["sha256"] != before
        assert (after["frames"] - 1) % 4 == 0

    def test_omitted_fields_keep_their_value(self, clip_ref):
        """The editor may save a single changed field."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT, ratio="16:9")

        after = store.update_clip(clip_id, mute=True)

        assert after["mute"] is True
        assert after["rect"]["w"] == 50.0
        assert after["ratio"] == "16:9"

    def test_re_editing_onto_a_sibling_is_refused(self, clip_ref):
        """Two identical segments of one video cannot be two media."""
        _, media_id = clip_ref
        first = store.create_clip(media_id, RANGE, RECT)
        second = store.create_clip(media_id, {"start": 20.0, "end": 25.0})

        with pytest.raises(ValueError):
            store.update_clip(second, store.get_clip(first)["range"], RECT)

    def test_updating_a_plain_media_is_refused(self, clip_ref):
        """Only a clip is re-trimmed."""
        _, media_id = clip_ref

        with pytest.raises(ValueError):
            store.update_clip(media_id, RANGE)


class TestPlaceAndDelete:
    """A clip's life inside a dataset, shared with the crop repository."""

    def test_replace_swaps_the_source_video_entry(self, clip_ref):
        """The dataset keeps its sample count, framed differently."""
        dataset_id, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        store.place_clip(dataset_id, clip_id, "replace")

        ids = store.media_ids_in_dataset(dataset_id)
        assert clip_id in ids and media_id not in ids

    def test_beside_keeps_both(self, clip_ref):
        """Two samples of the same video: the whole take and the segment."""
        dataset_id, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        store.place_clip(dataset_id, clip_id, "beside")

        ids = store.media_ids_in_dataset(dataset_id)
        assert clip_id in ids and media_id in ids

    def test_deleting_restores_the_source_video(self, clip_ref):
        """Removing an alias must not silently shrink the dataset."""
        dataset_id, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)
        store.place_clip(dataset_id, clip_id, "replace")

        result = store.delete_clip(clip_id)

        assert result["restored"] == [dataset_id]
        assert store.media_ids_in_dataset(dataset_id) == {media_id}

    def test_deleting_a_plain_media_is_a_no_op(self, clip_ref):
        """The route answers 404 rather than deleting a real video."""
        _, media_id = clip_ref

        assert store.delete_clip(media_id) == {
            "deleted": False,
            "restored": [],
        }


class TestDurationSortOfADatasetGrid:
    """The dataset grid ranks an *entry*, so an alias is its segment."""

    def test_an_alias_ranks_on_its_segment_not_its_source(
        self, clip_ref, tmp_path
    ):
        """A 5 s cut of a 60 s take must sort under a 30 s video."""
        dataset_id, media_id = clip_ref
        store.set_video_timing(media_id, 60.0)
        clip_id = store.create_clip(media_id, RANGE, RECT)
        store.place_clip(dataset_id, clip_id, "replace")
        other = _video(dataset_id, tmp_path, "second.mp4", 30.0)

        page = store.media_in_dataset_page(
            dataset_id, 0, 10, sort=store.SORT_DURATION_DESC
        )

        assert [item["id"] for item in page] == [other, clip_id]

    def test_an_image_entry_sorts_last(self, clip_ref, tmp_path):
        """Images never interleave: a duration sort is videos-first."""
        dataset_id, media_id = clip_ref
        store.set_video_timing(media_id, 12.0)
        still = tmp_path / "frame.png"
        still.write_bytes(b"an image")
        image_id, _ = store.ingest_file(str(still))
        store.add_media_to_dataset(dataset_id, image_id)

        page = store.media_in_dataset_page(
            dataset_id, 0, 10, sort=store.SORT_DURATION_DESC
        )

        assert [item["id"] for item in page] == [media_id, image_id]

    def test_no_sort_keeps_the_grid_file_name_order(self, clip_ref, tmp_path):
        """Omitting the key leaves the default ordering untouched."""
        dataset_id, media_id = clip_ref
        store.set_video_timing(media_id, 1.0)
        longer = tmp_path / "aaa.mp4"
        longer.write_bytes(b"another take")
        other_id, _ = store.ingest_file(str(longer))
        store.set_video_timing(other_id, 99.0)
        store.add_media_to_dataset(dataset_id, other_id)

        page = store.media_in_dataset_page(dataset_id, 0, 10)

        assert [item["id"] for item in page] == [other_id, media_id]


def _video(dataset_id, tmp_path, name, seconds) -> int:
    """Add a second timed video to a dataset; return its media id."""
    other = tmp_path / name
    other.write_bytes(b"another take " + name.encode())
    other_id, _ = store.ingest_file(str(other))
    store.set_video_timing(other_id, seconds)
    store.add_media_to_dataset(dataset_id, other_id)
    return other_id


class TestAliasSeparation:
    """A clip and an image crop must never be mistaken for one another."""

    def test_a_clip_is_not_a_crop(self, clip_ref):
        """The crop readers ignore a row carrying a clip_range."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        assert store.get_crop(clip_id) is None
        assert store.is_crop(clip_id) is False
        assert store.is_alias(clip_id) is True
        assert store.list_crops(media_id) == []
        assert clip_id not in store.all_crop_shas()

    def test_the_display_name_says_which_alias_it_is(self, clip_ref):
        """A card labels the source it frames and the kind of alias."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE, RECT)

        assert store.get_media_display(clip_id)["name"].endswith("· clip")


class TestVideoConfig:
    """The per-video training profile the editor opens with."""

    def test_the_default_profile_is_wan(self, clip_ref):
        """There is always a frame grid to snap to."""
        _, media_id = clip_ref
        config = store.get_video_config(media_id)

        assert (config["mode"], config["fps"], config["mod"]) == (
            "wan",
            16.0,
            4,
        )

    def test_picking_a_preset_moves_the_whole_video(self, clip_ref):
        """LTX carries its own 24 fps and 8n+1 rule."""
        _, media_id = clip_ref

        config = store.set_video_config(media_id, "ltx")

        assert (config["fps"], config["mod"], config["short_side"]) == (
            24.0,
            8,
            512,
        )

    def test_a_custom_fps_is_kept(self, clip_ref):
        """Custom mode takes whatever rate the user typed."""
        _, media_id = clip_ref

        config = store.set_video_config(media_id, "custom", 10)

        assert (config["mode"], config["fps"], config["mod"]) == (
            "custom",
            10.0,
            1,
        )

    def test_a_custom_rule_is_stored_with_its_offset(self, clip_ref):
        """``17n+5`` is what a custom video answers afterwards."""
        _, media_id = clip_ref

        config = store.set_video_config(media_id, "custom", 24, 17, 5)

        assert (config["mode"], config["fps"]) == ("custom", 24.0)
        assert (config["mod"], config["base"]) == (17, 5)

    def test_the_presets_ignore_a_stored_rule(self, clip_ref):
        """Wan is 4n+1 whatever the custom rule says, and it comes back."""
        _, media_id = clip_ref
        store.set_video_config(media_id, "custom", 24, 17, 5)

        wan = store.set_video_config(media_id, "wan")
        back = store.set_video_config(media_id, "custom", 24)

        assert (wan["mod"], wan["base"]) == (4, 1)
        assert (back["mod"], back["base"]) == (17, 5)

    def test_a_video_never_given_a_rule_is_free(self, clip_ref):
        """Custom without a rule is ``1n+1``: any frame count is valid."""
        _, media_id = clip_ref

        config = store.set_video_config(media_id, "custom", 10)

        assert (config["mod"], config["base"]) == (1, 1)

    def test_one_term_can_be_changed_alone(self, clip_ref):
        """Typing the ``+5`` keeps the ``17`` already there."""
        _, media_id = clip_ref
        store.set_video_config(media_id, "custom", 24, 17, 5)

        config = store.set_video_config(media_id, base=9)

        assert (config["mod"], config["base"]) == (17, 9)

    def test_a_new_clip_lands_on_the_custom_rule(self, clip_ref):
        """A segment cut on a ``17n+5`` video holds ``17n+5`` frames."""
        _, media_id = clip_ref
        store.set_video_config(media_id, "custom", 24, 17, 5)

        clip = store.get_clip(store.create_clip(media_id, RANGE))

        assert clip["fps"] == 24.0
        assert (clip["frames"] - 5) % 17 == 0

    def test_re_editing_a_clip_follows_the_custom_rule(self, clip_ref):
        """Saving a new range re-snaps it on the video's ``17n+5``."""
        _, media_id = clip_ref
        store.set_video_config(media_id, "custom", 24, 17, 5)
        clip_id = store.create_clip(media_id, RANGE)

        clip = store.update_clip(clip_id, {"start": 0.5, "end": 2.0})

        assert (clip["frames"] - 5) % 17 == 0

    def test_a_clip_answers_its_source_configuration(self, clip_ref):
        """Asking a segment is asking the video it was cut from."""
        _, media_id = clip_ref
        clip_id = store.create_clip(media_id, RANGE)
        store.set_video_config(media_id, "ltx")

        assert store.get_video_config(clip_id)["media_id"] == media_id
        assert clips_store.source_of(clip_id) == media_id

    def test_a_new_clip_inherits_the_video_profile(self, clip_ref):
        """A segment cut after switching to LTX lands on the 8n+1 grid."""
        _, media_id = clip_ref
        store.set_video_config(media_id, "ltx")

        clip = store.get_clip(store.create_clip(media_id, RANGE))

        assert clip["fps"] == 24.0
        assert (clip["frames"] - 1) % 8 == 0


class TestClipCaptions:
    """A clip carries its video's latest caption, never its revision tree."""

    @staticmethod
    def _caption(dataset_id, media_id, type_id, text, scope="type"):
        """Save one caption revision; return its id."""
        return store.save_caption(
            dataset_id, media_id, type_id, text, scope=scope
        )

    def test_placing_copies_the_latest_caption_as_a_root(self, clip_ref):
        """The clip starts with the text, in a history of its own."""
        dataset_id, media_id = clip_ref
        type_id = store.get_or_create_caption_type("txt")
        self._caption(dataset_id, media_id, type_id, "old")
        self._caption(dataset_id, media_id, type_id, "latest")
        clip_id = store.create_clip(media_id, RANGE)

        store.place_clip(dataset_id, clip_id)

        assert store.read_caption(dataset_id, clip_id, type_id) == "latest"
        revisions = store.list_revisions(
            store.get_caption(clip_id, type_id)["id"]
        )
        assert len(revisions) == 1
        assert revisions[0]["parent_revision_id"] is None

    def test_a_pinned_dataset_revision_wins_over_the_head(self, clip_ref):
        """The copied text is the one the dataset showed on the video."""
        dataset_id, media_id = clip_ref
        type_id = store.get_or_create_caption_type("txt")
        self._caption(dataset_id, media_id, type_id, "head")
        self._caption(dataset_id, media_id, type_id, "mine", "dataset")
        clip_id = store.create_clip(media_id, RANGE)

        store.place_clip(dataset_id, clip_id)

        assert store.read_caption(dataset_id, clip_id, type_id) == "mine"

    def test_an_existing_clip_caption_is_kept(self, clip_ref):
        """Replaying the placement never overwrites the clip's own text."""
        dataset_id, media_id = clip_ref
        type_id = store.get_or_create_caption_type("txt")
        self._caption(dataset_id, media_id, type_id, "video")
        clip_id = store.create_clip(media_id, RANGE)
        self._caption(dataset_id, clip_id, type_id, "clip")

        store.place_clip(dataset_id, clip_id)

        assert store.read_caption(dataset_id, clip_id, type_id) == "clip"

    def test_re_editing_keeps_the_caption(self, clip_ref):
        """A re-trim re-hashes the row but never drops its captions."""
        dataset_id, media_id = clip_ref
        type_id = store.get_or_create_caption_type("txt")
        clip_id = store.create_clip(media_id, RANGE)
        store.place_clip(dataset_id, clip_id, "beside")
        self._caption(dataset_id, clip_id, type_id, "clip text")

        store.update_clip(clip_id, {"start": 10.0, "end": 14.0})

        assert store.read_caption(dataset_id, clip_id, type_id) == (
            "clip text"
        )

    def test_backfill_fills_only_uncaptioned_clips(self, clip_ref):
        """Clips placed before the inheritance get the video's text."""
        dataset_id, media_id = clip_ref
        type_id = store.get_or_create_caption_type("txt")
        self._caption(dataset_id, media_id, type_id, "video")
        bare = store.create_clip(media_id, RANGE)
        done = store.create_clip(media_id, {"start": 20.0, "end": 24.0})
        self._caption(dataset_id, done, type_id, "own")

        assert store.inherit_missing_clip_captions() == 1
        assert store.inherit_missing_clip_captions() == 0
        assert store.read_caption(dataset_id, bare, type_id) == "video"
        assert store.read_caption(dataset_id, done, type_id) == "own"
