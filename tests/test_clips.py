"""Tests for the video-alias engine (:mod:`src.clips`).

Pure functions only: frame math, identity, deploy sizing and the ffmpeg
command. Nothing here spawns a process, so the suite passes on a machine
without ffmpeg installed.
"""

import json
from types import SimpleNamespace

import pytest

from src import clips


class TestFrameGrid:
    """Valid frame counts and the snapping every edit goes through."""

    @pytest.mark.parametrize(
        "count,mod,expected",
        [
            (80, 4, 81),
            (81, 4, 81),
            (83, 4, 81),
            (84, 4, 85),
            (100, 8, 97),
            (7, 1, 7),
            (0, 4, 1),
            (-5, 4, 1),
        ],
    )
    def test_valid_frames_snaps_to_the_rule(self, count, mod, expected):
        """A count lands on the nearest ``mod * n + 1``, never below 1."""
        assert clips.valid_frames(count, mod) == expected

    def test_valid_counts_are_unbounded(self):
        """A two-hour segment is as legal as a one-second one."""
        assert clips.valid_frames(115_200, 4) == 115_201

    def test_snap_moves_the_out_point_by_default(self):
        """Dragging the in point keeps it and re-places the out point."""
        span = clips.snap_range(2.0, 7.0, 16.0, 4)

        assert span["start"] == 2.0
        assert clips.frames_between(span["start"], span["end"], 16.0) == 81

    def test_snap_can_hold_the_out_point_instead(self):
        """Dragging the out point keeps it and re-places the in point."""
        span = clips.snap_range(2.0, 7.0, 16.0, 4, anchor="start")

        assert span["end"] == 7.0
        assert clips.frames_between(span["start"], span["end"], 16.0) == 81

    @pytest.mark.parametrize("offset", [0, 1, 2, 3])
    def test_snap_keeps_the_held_bound_on_its_own_frame(self, offset):
        """Any frame can be an in point, not only every ``mod``-th one."""
        start = 2.0 + offset / 16.0
        span = clips.snap_range(start, start + 5.0, 16.0, 4)

        assert span["start"] == pytest.approx(start, abs=1e-3)

    def test_snap_puts_an_off_grid_bound_on_the_nearest_frame(self):
        """A bound between two frames is pulled onto the closer one."""
        span = clips.snap_range(2.13, 7.0, 16.0, 4)

        assert span["start"] == pytest.approx(34 / 16.0, abs=1e-3)

    def test_snap_never_spills_past_the_source(self):
        """A segment at the tail shrinks by one step instead of overflowing."""
        span = clips.snap_range(9.0, 10.5, 16.0, 4, duration=10.0)

        assert span["end"] <= 10.0
        frames = clips.frames_between(span["start"], span["end"], 16.0)
        assert (frames - 1) % 4 == 0

    def test_snap_clamps_a_negative_in_point(self):
        """A drag past the start of the video stops at zero."""
        span = clips.snap_range(-3.0, 4.0, 16.0, 4, anchor="start")

        assert span["start"] >= 0.0

    @pytest.mark.parametrize(
        "frames,fps,expected",
        [(33, 16, True), (81, 16, True), (40, 16, False), (97, 24, True)],
    )
    def test_whole_second_indicator(self, frames, fps, expected):
        """The counter is green only on ``fps * n + 1``."""
        assert clips.is_whole_second(frames, fps) is expected

    @pytest.mark.parametrize(
        "count,expected",
        [(50, 56), (30, 22), (22, 22), (5, 5), (0, 5), (-9, 5), (39, 39)],
    )
    def test_valid_frames_honours_an_offset(self, count, expected):
        """``17n+5``: the nearest count, never below the offset itself."""
        assert clips.valid_frames(count, 17, 5) == expected

    @pytest.mark.parametrize("start", [0.0, 2.0, 3.25])
    def test_snap_lands_on_an_offset_rule(self, start):
        """A ``17n+5`` segment at 24 fps holds ``17n+5`` frames."""
        span = clips.snap_range(start, start + 6.0, 24.0, 17, base=5)

        frames = clips.frames_between(span["start"], span["end"], 24.0)
        assert (frames - 5) % 17 == 0
        assert frames >= 5

    def test_snap_with_an_offset_never_spills_past_the_source(self):
        """The tail shrinks by whole steps of the rule, not of ``4n+1``."""
        span = clips.snap_range(8.0, 10.0, 24.0, 17, duration=10.0, base=5)

        assert span["end"] <= 10.0
        frames = clips.frames_between(span["start"], span["end"], 24.0)
        assert (frames - 5) % 17 == 0

    @pytest.mark.parametrize("start", [9.5, 9.9, 9.99])
    def test_snap_near_the_end_slides_back(self, start):
        """No room left for the 5 frames of ``17n+5``: the in point moves."""
        span = clips.snap_range(start, 10.0, 24.0, 17, duration=10.0, base=5)

        assert span["end"] <= 10.0
        assert clips.frames_between(span["start"], span["end"], 24.0) == 5

    def test_snap_never_outgrows_a_source_too_short_for_the_rule(self):
        """A source under the shortest valid count is taken whole."""
        span = clips.snap_range(0.0, 1.0, 24.0, 17, duration=1.0, base=60)

        assert span == {"start": 0.0, "end": 1.0}

    def test_snap_holding_the_out_point_keeps_the_offset(self):
        """Dragging the out point re-places the in point on ``17n+5``."""
        span = clips.snap_range(2.0, 7.0, 24.0, 17, anchor="start", base=5)

        assert span["end"] == 7.0
        frames = clips.frames_between(span["start"], span["end"], 24.0)
        assert (frames - 5) % 17 == 0


class TestProfiles:
    """The Wan / LTX / custom presets and the fps chips beside them."""

    def test_wan_and_ltx_carry_their_rule(self):
        """The frame rule is 4n+1 at 16 fps, 8n+1 at 24 fps."""
        assert clips.profile("wan")["fps"] == 16.0
        assert clips.frame_mod("wan") == 4
        assert clips.profile("ltx")["fps"] == 24.0
        assert clips.frame_mod("ltx") == 8

    def test_the_presets_carry_a_unit_offset(self):
        """Wan and LTX are ``mod * n + 1``; the rule is not editable."""
        assert clips.frame_rule("wan", 17, 5) == (4, 1)
        assert clips.frame_rule("ltx", 17, 5) == (8, 1)

    def test_custom_takes_the_typed_rule(self):
        """``17n+5`` for a trainer that asks for it, free without one."""
        assert clips.frame_rule("custom", 17, 5) == (17, 5)
        assert clips.frame_rule("custom") == (1, 1)

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ((24, 1), (24, 1)),
            ((0, 0), (1, 1)),
            ((-3, -7), (1, 1)),
            (("x", None), (1, 1)),
            ((99_999, 99_999), (clips.MAX_RULE_TERM, clips.MAX_RULE_TERM)),
        ],
    )
    def test_a_rule_is_clamped_to_whole_positive_terms(self, raw, expected):
        """A typo never yields a rule that cannot hold a frame."""
        assert clips.normalize_rule(*raw) == expected

    def test_an_unknown_mode_falls_back_to_wan(self):
        """A bogus profile never leaves the caller without a grid."""
        assert clips.normalize_mode("nope") == "wan"
        assert clips.frame_mod(None) == 4

    def test_decimations_are_the_integer_divisors(self):
        """30 fps decimates cleanly to 15, 10, 6 and 5."""
        rates = [fps for fps, _ in clips.decimations(30)]

        assert rates == [30.0, 15.0, 10.0, 6.0, 5.0]

    def test_resample_kind_flags_the_three_cases(self):
        """A clean divisor, an uneven rate and an upsample are told apart."""
        assert clips.resample_kind(30, 15) == "exact"
        assert clips.resample_kind(30, 24) == "resample"
        assert clips.resample_kind(15, 24) == "upsample"

    def test_fps_is_clamped_and_rounded(self):
        """An unusable fps falls back rather than breaking the frame grid."""
        assert clips.normalize_fps("nope", 16.0) == 16.0
        assert clips.normalize_fps(0) == 16.0
        assert clips.normalize_fps(23.976) == 23.976


class TestIdentity:
    """The synthetic hash a clip is keyed by."""

    SPEC = {
        "rng": {"start": 1.0, "end": 6.0},
        "rect": {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0},
    }

    def _sha(self, **overrides):
        """Return the hash of the reference clip with fields overridden."""
        spec = {**self.SPEC, "fps": 16.0, "mute": False, **overrides}
        return clips.clip_sha256(
            "parent", spec["rng"], spec["rect"], spec["fps"], spec["mute"]
        )

    def test_identical_segments_share_a_hash(self):
        """Two identical clips of one video are the same media."""
        assert self._sha() == self._sha()

    @pytest.mark.parametrize(
        "field,value",
        [
            ("rng", {"start": 1.5, "end": 6.5}),
            ("rect", {"x": 5.0, "y": 0.0, "w": 90.0, "h": 100.0}),
            ("fps", 24.0),
            ("mute", True),
        ],
    )
    def test_every_rendered_property_changes_the_hash(self, field, value):
        """Trim, crop, fps and audio all invalidate the deployed file."""
        assert self._sha(**{field: value}) != self._sha()


class TestDeploySize:
    """The dimensions a segment is rendered at."""

    def test_the_short_side_is_scaled_and_both_sides_are_even(self):
        """h264 in 4:2:0 refuses odd dimensions."""
        assert clips.deploy_size(1920, 1080, 480) == (852, 480)
        assert clips.deploy_size(1080, 1920, 480) == (480, 852)

    def test_a_zero_resolution_keeps_the_source_size(self):
        """ "Do not resize" still evens the dimensions."""
        assert clips.deploy_size(853, 481, 0) == (852, 480)


class TestRenderArgv:
    """The ffmpeg command a deploy runs for one clip."""

    SPEC = {
        "range": {"start": 12.0, "end": 17.0625},
        "rect": {"x": 0.0, "y": 0.0, "w": 50.0, "h": 100.0},
        "fps": 16.0,
        "mute": False,
        "short_side": 480,
    }

    def _argv(self, **overrides):
        """Return the command for the reference spec, fields overridden."""
        return clips.render_argv(
            "src.mp4", "out.mp4", {**self.SPEC, **overrides}, (1920, 1080)
        )

    def test_the_segment_is_cut_by_the_trim_filter(self):
        """Input seeking is only a pre-roll; the exact cut is a filter."""
        argv = self._argv()
        filters = argv[argv.index("-vf") + 1]

        assert argv[argv.index("-ss") + 1] == "7.000"
        assert filters.startswith("trim=start=12.000:")
        assert "-copyts" in argv

    def test_the_frame_count_is_capped_to_the_snapped_value(self):
        """A rounding wobble can never produce an invalid sample."""
        argv = self._argv()

        assert argv[argv.index("-frames:v") + 1] == "81"

    def test_the_crop_and_the_scale_are_in_source_pixels(self):
        """The rectangle is resolved against the source, then scaled."""
        filters = self._argv()[self._argv().index("-vf") + 1]

        assert "crop=960:1080:0:0" in filters
        assert "fps=16.0" in filters
        assert "scale=480:540" in filters

    def test_muting_drops_the_audio_stream(self):
        """A muted clip carries -an and no audio encoder."""
        argv = self._argv(mute=True)

        assert "-an" in argv
        assert "-c:a" not in argv

    def _audio_bounds(self, argv) -> tuple:
        """Return the ``(start, end)`` the -af chain trims the audio on."""
        chain = argv[argv.index("-af") + 1]
        assert chain.endswith("asetpts=N/SR/TB")
        head = chain.split(",")[0]
        assert head.startswith("atrim=start=")
        start, end = head[len("atrim=start=") :].split(":end=")
        return float(start), float(end)

    def test_the_audio_is_cut_on_the_video_window(self):
        """Without its own trim, the sound is what the pre-roll decoded.

        The pre-roll starts five seconds early, so an untrimmed stream plays
        a different moment of the take at the right length — cut in the
        picture, wrong in the ears.
        """
        start, end = self._audio_bounds(self._argv())

        assert start == pytest.approx(12.0, abs=0.001)
        assert end - start == pytest.approx(81 / 16.0, abs=0.002)

    def test_the_audio_starts_on_the_frame_the_editor_showed(self):
        """The video anchor sits half a frame early; the audio does not."""
        argv = clips.render_argv(
            "src.mp4",
            "out.mp4",
            self.SPEC,
            {"width": 1920, "height": 1080, "fps": 30.0},
        )
        filters = argv[argv.index("-vf") + 1]
        start, _end = self._audio_bounds(argv)

        # The trim is pulled back to 11.983 (half a frame before 12.0) so
        # ffmpeg keeps the frame the editor was showing; the sound belongs
        # to that frame's own timestamp instead.
        assert filters.startswith("trim=start=11.983:")
        assert start == pytest.approx(12.0, abs=0.001)


class TestAudioWindow:
    """The window the sound of a segment is cut on."""

    def test_it_lasts_exactly_the_rendered_segment(self):
        """Same length as the -frames:v output, so audio ends with video."""
        assert clips.audio_window(4.0, 25.0, 3.0) == (4.02, 7.02)

    def test_an_unknown_source_rate_keeps_the_anchor(self):
        """No frame grid to correct for (a variable-frame-rate source)."""
        assert clips.audio_window(4.0, 0.0, 3.0) == (4.0, 7.0)


class TestBinaryLookup:
    """Where ffmpeg is looked up."""

    def test_the_configured_folder_wins_over_the_path(
        self, tmp_path, monkeypatch
    ):
        """A machine can be pointed at a specific build from Settings."""
        chosen = tmp_path / "ffmpeg.exe"
        chosen.write_text("", encoding="utf-8")
        monkeypatch.setattr(clips, "ffmpeg_dir", lambda: str(tmp_path))

        assert clips.binary("ffmpeg") == str(chosen)

    def test_an_empty_setting_falls_back_to_the_path(self, monkeypatch):
        """The usual case: a system-wide install, found or not."""
        monkeypatch.setattr(clips, "ffmpeg_dir", lambda: "")
        monkeypatch.setattr(clips.shutil, "which", lambda name: f"/bin/{name}")

        assert clips.binary("ffprobe") == "/bin/ffprobe"


class TestProbeGeometry:
    """What a probe calls a source's size."""

    @staticmethod
    def _probe(monkeypatch, tmp_path, video: dict) -> dict:
        """Probe a fake source whose ffprobe reports one video stream."""
        source = tmp_path / "clip.mp4"
        source.write_text("", encoding="utf-8")
        stream = {
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "avg_frame_rate": "30/1",
            "duration": "12.0",
            **video,
        }
        payload = json.dumps({"streams": [stream]})
        monkeypatch.setattr(clips, "binary", lambda name: f"/bin/{name}")
        monkeypatch.setattr(
            clips.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(stdout=payload),
        )
        return clips.probe(source)

    def test_a_plain_source_keeps_its_coded_size(self, tmp_path, monkeypatch):
        """Nothing to correct: the coded frame is what is displayed."""
        info = self._probe(monkeypatch, tmp_path, {})

        assert (info["width"], info["height"]) == (1920, 1080)

    def test_a_rotated_source_reports_its_displayed_size(
        self, tmp_path, monkeypatch
    ):
        """A phone clip is shown upright, so the editor must frame it so."""
        info = self._probe(
            monkeypatch, tmp_path, {"side_data_list": [{"rotation": -90}]}
        )

        assert (info["width"], info["height"]) == (1080, 1920)

    def test_a_legacy_rotate_tag_is_honoured_too(self, tmp_path, monkeypatch):
        """Older containers carry the angle as a stream tag."""
        info = self._probe(monkeypatch, tmp_path, {"tags": {"rotate": "270"}})

        assert (info["width"], info["height"]) == (1080, 1920)

    def test_an_anamorphic_source_is_widened_by_its_sample_ratio(
        self, tmp_path, monkeypatch
    ):
        """Non-square pixels: 720x480 at 4:3 SAR is displayed 960x480."""
        info = self._probe(
            monkeypatch,
            tmp_path,
            {"width": 720, "height": 480, "sample_aspect_ratio": "4:3"},
        )

        assert (info["width"], info["height"]) == (960, 480)

    def test_an_unknown_sample_ratio_changes_nothing(
        self, tmp_path, monkeypatch
    ):
        """``0:1`` means "not specified", not "collapse the picture"."""
        info = self._probe(
            monkeypatch, tmp_path, {"sample_aspect_ratio": "0:1"}
        )

        assert (info["width"], info["height"]) == (1920, 1080)
