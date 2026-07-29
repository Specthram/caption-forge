"""Tests for the rule-based review pipeline: repo, storage and a det run.

Covers everything reachable without a model: the ``review_rule`` /
``review_run`` / ``review_finding`` repository, the storage bridge (rules,
findings, accept / reject / undo), and a full deterministic (trigger-word)
run driven synchronously through the job body — no judge model required.
"""

import pytest
from PIL import Image

from server.runners.review_run import review_run_body
from server.schemas import ReviewRunBody
from src import captioner, loader
from src import sqlite_store as store
from src import storage


class _Progress:
    """Minimal stand-in for :class:`server.jobs.Progress`."""

    def __call__(self, done=None, total=None, sub=None):
        """Accept and ignore progress updates."""

    def warn(self, message):
        """Accept and ignore a non-fatal warning."""


@pytest.fixture(name="dataset")
def _dataset(store_db, tmp_path):
    """Seed a dataset with one captioned image missing its trigger word."""
    # pylint: disable=unused-argument
    image = tmp_path / "red.png"
    Image.new("RGB", (32, 32), (219, 68, 55)).save(image)
    library_id = store.create_library("fixtures", str(tmp_path))
    store.scan_library(library_id)
    media = store.list_library_media()
    dataset_id = store.create_dataset("shapes_all")
    for row in media:
        store.add_media_to_dataset(dataset_id, row["id"])
    key = str(media[0]["id"])
    storage.write_caption(dataset_id, key, "txt", "a red ball on the grass.")
    store.add_triggerword_to_dataset(dataset_id, "ryn")
    return {"dataset_id": dataset_id, "key": key}


# The prompt preset every test scopes its rules to (the real key is
# (model family, preset title) — see src.config.load_prompts).
PRESET = ("qwen3", "AI_Toolkit_Prompt")


def _det_rule():
    """Return the seeded deterministic (trigger-word) rule of the preset."""
    rules = storage.review_rules(*PRESET)
    return next(rule for rule in rules if rule["kind"] == "det")


def _run_det(dataset_id, scope="all", media_ids=None):
    """Run a deterministic-only review synchronously; return findings count."""
    det = _det_rule()
    body = ReviewRunBody(
        dataset_id=dataset_id,
        caption_type="txt",
        model_type=PRESET[0],
        preset_title=PRESET[1],
        media_ids=media_ids,
        judge_profile_id=None,
        scope=scope,
        rule_ids=[det["id"]],
    )
    return review_run_body(body)(_Progress())


class TestRules:
    """Rule presets and CRUD through the storage bridge."""

    def test_presets_seeded_once(self, dataset):
        """First read seeds the builtin presets on the prompt preset."""
        # pylint: disable=unused-argument
        rules = storage.review_rules(*PRESET)
        kinds = {rule["kind"] for rule in rules}
        assert kinds == {"det", "vlm"}
        det = next(rule for rule in rules if rule["kind"] == "det")
        assert det["builtin"] is True
        assert det["preset_title"] == PRESET[1]

    def test_another_preset_has_its_own_rules(self, dataset):
        """Rules are scoped to one preset, not shared by the whole family."""
        # pylint: disable=unused-argument
        storage.create_review_rule(*PRESET, "no subjective words", False)
        other = storage.review_rules(PRESET[0], "Tag-guided description")
        assert all(rule["text"] != "no subjective words" for rule in other)

    def test_seed_is_idempotent(self, dataset):
        """Reading rules twice does not duplicate the presets."""
        # pylint: disable=unused-argument
        first = storage.review_rules(*PRESET)
        second = storage.review_rules(*PRESET)
        assert len(first) == len(second)

    def test_create_custom_rule_kind_from_image(self, dataset):
        """A custom rule needing the image is a vision rule; else text."""
        # pylint: disable=unused-argument
        text_rule = storage.create_review_rule(
            *PRESET, "no subjective words", False
        )
        vision_rule = storage.create_review_rule(
            *PRESET, "clothes match", True
        )
        assert text_rule["kind"] == "text"
        assert vision_rule["kind"] == "vlm"
        assert vision_rule["needs_image"] is True

    def test_toggle_and_delete(self, dataset):
        """A custom rule can be toggled off and deleted."""
        # pylint: disable=unused-argument
        rule = storage.create_review_rule(*PRESET, "x", False)
        store.set_rule_enabled(rule["id"], False)
        assert store.get_rule(rule["id"])["enabled"] is False
        store.delete_rule(rule["id"])
        assert store.get_rule(rule["id"]) is None


class TestDetRun:
    """A deterministic run produces safe, acceptable findings."""

    def test_run_flags_missing_trigger(self, dataset):
        """The missing trigger word yields one pending det finding."""
        result = _run_det(dataset["dataset_id"])
        assert result["findings"] == 1
        findings = storage.review_findings(dataset["dataset_id"])
        assert len(findings) == 1
        finding = findings[0]
        assert finding["rule_kind"] == "det"
        assert finding["status"] == "pending"
        assert finding["caption_after"].startswith("ryn, ")

    def test_accept_writes_revision(self, dataset):
        """Accepting a finding rewrites the caption and marks it accepted."""
        _run_det(dataset["dataset_id"])
        finding = storage.review_findings(dataset["dataset_id"])[0]
        storage.decide_review_finding(finding["id"], "accept")
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption.startswith("ryn, ")
        assert store.get_finding(finding["id"])["status"] == "accepted"

    def test_second_accept_merges_with_the_first(self, dataset):
        """Two disjoint fixes accepted in sequence both land (base-coords)."""
        base = "a red ball on the grass."
        run_id = storage.open_review_run(dataset["dataset_id"], "", "all", 1)
        media_id = int(dataset["key"])
        first = storage.record_review_finding(
            run_id,
            media_id,
            "txt",
            "color",
            base,
            "a crimson ball on the grass.",
        )
        second = storage.record_review_finding(
            run_id,
            media_id,
            "txt",
            "ground",
            base,
            "a red ball on the lawn.",
        )
        storage.close_review_run(run_id, 2)
        storage.decide_review_finding(first, "accept")
        # Stored originals are never rewritten; the read path derives the
        # displayed diff against the live caption instead.
        assert store.get_finding(second)["caption_before"] == base
        shown = next(
            f
            for f in storage.review_findings(dataset["dataset_id"])
            if f["id"] == second
        )
        assert shown["caption_before"] == "a crimson ball on the grass."
        assert shown["caption_after"] == "a crimson ball on the lawn."
        assert shown["conflict"] is False
        storage.decide_review_finding(second, "accept")
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a crimson ball on the lawn."

    def test_same_phrase_conflict_flagged_and_undo_exact(self, dataset):
        """Same-phrase fixes: flagged as conflict, accept takes the judge's
        version verbatim, undo restores exactly what the accept replaced."""
        base = "a red ball on the grass."
        run_id = storage.open_review_run(dataset["dataset_id"], "", "all", 1)
        media_id = int(dataset["key"])
        first = storage.record_review_finding(
            run_id,
            media_id,
            "txt",
            "color",
            base,
            "a crimson ball on the grass.",
        )
        second = storage.record_review_finding(
            run_id,
            media_id,
            "txt",
            "wording",
            base,
            "a scarlet sphere on the grass.",
        )
        storage.close_review_run(run_id, 2)
        storage.decide_review_finding(first, "accept")
        shown = next(
            f
            for f in storage.review_findings(dataset["dataset_id"])
            if f["id"] == second
        )
        assert shown["conflict"] is True
        # The proposal is the judge's rendering, never a word mixture.
        assert shown["caption_after"] == "a scarlet sphere on the grass."
        storage.decide_review_finding(second, "accept")
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a scarlet sphere on the grass."
        # Undo the conflicting accept → back to the post-first state, not
        # the run-time original.
        storage.undo_review_finding(second)
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a crimson ball on the grass."

    def test_reject_all_then_clear_history(self, dataset):
        """Reject-all rejects every pending row; clear drops the decided."""
        _run_det(dataset["dataset_id"])
        assert storage.reject_all_findings(dataset["dataset_id"]) == 1
        counts = store.findings_counts(dataset["dataset_id"])
        assert counts["pending"] == 0
        assert counts["rejected"] == 1
        # The caption was never touched by the rejection.
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a red ball on the grass."
        assert storage.clear_review_history(dataset["dataset_id"]) == 1
        assert store.findings_counts(dataset["dataset_id"]) == {
            "pending": 0,
            "accepted": 0,
            "rejected": 0,
        }

    def test_undo_restores_caption(self, dataset):
        """Undo restores the original caption and reopens the finding."""
        _run_det(dataset["dataset_id"])
        finding = storage.review_findings(dataset["dataset_id"])[0]
        storage.decide_review_finding(finding["id"], "accept")
        storage.undo_review_finding(finding["id"])
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a red ball on the grass."
        assert store.get_finding(finding["id"])["status"] == "pending"

    def test_reject_leaves_caption(self, dataset):
        """Rejecting a finding does not touch the caption."""
        _run_det(dataset["dataset_id"])
        finding = storage.review_findings(dataset["dataset_id"])[0]
        storage.decide_review_finding(finding["id"], "reject")
        caption = storage.read_caption(
            dataset["dataset_id"], dataset["key"], "txt"
        )
        assert caption == "a red ball on the grass."
        assert store.get_finding(finding["id"])["status"] == "rejected"

    def test_clean_caption_no_finding(self, dataset):
        """A caption already carrying the trigger word yields no finding."""
        storage.write_caption(
            dataset["dataset_id"], dataset["key"], "txt", "ryn, a red ball."
        )
        assert _run_det(dataset["dataset_id"])["findings"] == 0

    def test_accept_safe_fixes_bulk(self, dataset):
        """Bulk safe-accept applies the deterministic finding."""
        _run_det(dataset["dataset_id"])
        applied = storage.accept_safe_fixes(dataset["dataset_id"])
        assert applied == 1
        counts = storage.review_counts(dataset["dataset_id"])
        assert counts["accepted"] == 1
        assert counts["pending"] == 0


class TestMergeSemantics:
    """Whole-dataset runs replace the queue; single-media runs merge."""

    def test_global_run_replaces(self, dataset):
        """A second global run replaces the first run's findings."""
        _run_det(dataset["dataset_id"])
        _run_det(dataset["dataset_id"])
        assert len(storage.review_findings(dataset["dataset_id"])) == 1

    def test_single_run_clears_only_that_media(self, dataset):
        """A single-media run clears only that media's findings."""
        _run_det(dataset["dataset_id"])
        before = storage.review_findings(dataset["dataset_id"])[0]
        _run_det(
            dataset["dataset_id"],
            scope="single",
            media_ids=[int(dataset["key"])],
        )
        after = storage.review_findings(dataset["dataset_id"])
        assert len(after) == 1
        # A fresh finding row (the old one was cleared for this media).
        assert after[0]["id"] != before["id"]


class TestFindingMediaKind:
    """A finding says whether its media is a clip (the wizard preview)."""

    def test_image_finding_is_not_a_video(self, dataset):
        """An image's finding reports ``is_video`` false."""
        _run_det(dataset["dataset_id"])
        finding = storage.review_findings(dataset["dataset_id"])[0]
        assert finding["is_video"] is False

    def test_video_finding_is_flagged(self, dataset, tmp_path):
        """A clip's finding reports ``is_video`` true, from its extension."""
        takes = tmp_path / "takes"
        takes.mkdir()
        (takes / "clip.mp4").write_bytes(b"not a real mp4")
        store.scan_library(store.create_library("takes", str(takes)))
        clip = next(
            row
            for row in store.list_library_media()
            if (row["name"] or "").endswith(".mp4")
        )
        dataset_id = dataset["dataset_id"]
        store.add_media_to_dataset(dataset_id, clip["id"])
        storage.write_caption(dataset_id, str(clip["id"]), "txt", "a square.")
        run_id = storage.open_review_run(dataset_id, "", "all", 1)
        storage.record_review_finding(
            run_id,
            clip["id"],
            "txt",
            "no motion described",
            "a square.",
            "a square sliding across the frame.",
            rule_kind="vlm",
        )
        storage.close_review_run(run_id, 1)

        finding = next(
            f
            for f in storage.review_findings(dataset_id)
            if f["media_id"] == clip["id"]
        )
        assert finding["is_video"] is True


_CLIP_CAPTION = "a square on the grass."
_CLIP_FIXED = "a square sliding on the grass."
_VERDICT = (
    '{"violates": true, "note": "no motion", '
    f'"corrected_caption": "{_CLIP_FIXED}"}}'
)


@pytest.fixture(name="clip_dataset")
def _clip_dataset(dataset, tmp_path):
    """Add a captioned video to the dataset; return its ids."""
    takes = tmp_path / "takes"
    takes.mkdir()
    (takes / "clip.mp4").write_bytes(b"not a real mp4")
    store.scan_library(store.create_library("takes", str(takes)))
    clip = next(
        row
        for row in store.list_library_media()
        if (row["name"] or "").endswith(".mp4")
    )
    dataset_id = dataset["dataset_id"]
    store.add_media_to_dataset(dataset_id, clip["id"])
    storage.write_caption(dataset_id, str(clip["id"]), "txt", _CLIP_CAPTION)
    return {"dataset_id": dataset_id, "clip_id": clip["id"]}


def _run_vision(dataset_id, media_ids):
    """Run a vision-only review synchronously through the job body."""
    rule = storage.create_review_rule(
        *PRESET, "the caption must describe the motion.", True
    )
    body = ReviewRunBody(
        dataset_id=dataset_id,
        caption_type="txt",
        model_type=PRESET[0],
        preset_title=PRESET[1],
        media_ids=media_ids,
        judge_profile_id=None,
        scope="all",
        rule_ids=[rule["id"]],
        seed=7,
    )
    return review_run_body(body)(_Progress())


class TestVisionPassOnVideo:
    """A vision rule judges a video on its frames, not just images."""

    @pytest.fixture(name="judged", autouse=True)
    def _judged(self, monkeypatch):
        """Stub the model calls; record what the vision pass asked for."""
        calls = {"video": [], "image": []}

        def _judge_video(path, prompt, seed, segment=None, sampling=None):
            calls["video"].append(
                {
                    "path": path,
                    "prompt": prompt,
                    "seed": seed,
                    "segment": segment,
                    "sampling": sampling,
                }
            )
            return _VERDICT

        def _generate_caption(path, prompt, temperature, seed, **kwargs):
            # pylint: disable=unused-argument
            calls["image"].append(path)
            return _VERDICT

        monkeypatch.setattr(loader, "is_model_loaded", lambda: True)
        monkeypatch.setattr(captioner, "judge_video", _judge_video)
        monkeypatch.setattr(captioner, "generate_caption", _generate_caption)
        return calls

    def test_video_is_judged(self, clip_dataset, judged):
        """The clip reaches the judge instead of being skipped."""
        result = _run_vision(
            clip_dataset["dataset_id"], [clip_dataset["clip_id"]]
        )
        assert len(judged["video"]) == 1
        assert judged["video"][0]["path"].endswith("clip.mp4")
        assert judged["video"][0]["seed"] == 7
        assert result["findings"] == 1

    def test_video_finding_is_recorded(self, clip_dataset, judged):
        """The verdict lands as a pending finding on the clip."""
        # pylint: disable=unused-argument
        _run_vision(clip_dataset["dataset_id"], [clip_dataset["clip_id"]])
        finding = next(
            f
            for f in storage.review_findings(clip_dataset["dataset_id"])
            if f["media_id"] == clip_dataset["clip_id"]
        )
        assert finding["caption_after"] == _CLIP_FIXED
        assert finding["rule_kind"] == "vlm"

    def test_video_carries_factory_sampling(self, clip_dataset, judged):
        """With no judge profile the clip is sampled with factory values."""
        _run_vision(clip_dataset["dataset_id"], [clip_dataset["clip_id"]])
        assert judged["video"][0]["sampling"] == captioner.VideoSampling()

    def test_image_still_goes_through_the_image_path(self, dataset, judged):
        """An image is judged by :func:`generate_caption`, unchanged."""
        _run_vision(dataset["dataset_id"], [int(dataset["key"])])
        assert judged["video"] == []
        assert len(judged["image"]) == 1


class TestTextOnlyRunTouchesNoFile:
    """A run with no vision rule never resolves a media's file."""

    @pytest.fixture(name="resolved", autouse=True)
    def _resolved(self, monkeypatch):
        """Record every media whose file the run resolves."""
        seen = []
        original = storage.media_path

        def _spy(dataset_ref, key):
            seen.append(key)
            return original(dataset_ref, key)

        monkeypatch.setattr(storage, "media_path", _spy)
        return seen

    def test_det_run_resolves_nothing(self, dataset, resolved):
        """The deterministic pass judges text alone — no path, no pixels."""
        _run_det(dataset["dataset_id"])
        assert resolved == []

    def test_text_rule_resolves_nothing(self, dataset, resolved, monkeypatch):
        """A text rule judged by the LLM stays off the disk too."""
        # pylint: disable=unused-argument
        monkeypatch.setattr(loader, "is_model_loaded", lambda: True)
        monkeypatch.setattr(
            captioner, "generate_text", lambda prompt, seed=-1: _VERDICT
        )
        rule = storage.create_review_rule(*PRESET, "no motion words.", False)
        body = ReviewRunBody(
            dataset_id=dataset["dataset_id"],
            caption_type="txt",
            model_type=PRESET[0],
            preset_title=PRESET[1],
            media_ids=[int(dataset["key"])],
            judge_profile_id=None,
            scope="all",
            rule_ids=[rule["id"]],
        )
        review_run_body(body)(_Progress())
        assert resolved == []

    def test_vision_run_resolves_the_file(
        self, dataset, resolved, monkeypatch
    ):
        """A vision rule does resolve it — that pass needs the pixels."""
        # pylint: disable=unused-argument
        monkeypatch.setattr(loader, "is_model_loaded", lambda: True)
        monkeypatch.setattr(
            captioner,
            "generate_caption",
            lambda path, prompt, temperature, seed, **kwargs: _VERDICT,
        )
        _run_vision(dataset["dataset_id"], [int(dataset["key"])])
        assert resolved == [dataset["key"]]
