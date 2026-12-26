"""Tests for what a video alias produces: a deployed file and a caption.

A clip is strictly virtual until a dataset is deployed, so this is where the
whole feature is finally checked against real pixels: ffmpeg renders the
segment, and the captioner samples frames from inside it rather than over the
whole source.

The rendering tests need ffmpeg and are skipped without it; the frame-sampling
ones only need OpenCV, which is already a dependency.
"""

import subprocess

import pytest

from server.schemas import GenerateBody
from src import clips
from src import deploy
from src import sqlite_store as store
from src import storage
from src.settings import MAX_VIDEO_FPS, MIN_VIDEO_FPS, VIDEO_FPS_STEP


class _Progress:
    """Minimal stand-in for :class:`server.jobs.Progress`."""

    def __call__(self, done=None, total=None, sub=None):
        """Accept and ignore progress updates."""

    def warn(self, message):
        """Accept and ignore a non-fatal warning."""


# The fixture source: 20 s of a 640x360 test pattern at 30 fps, with audio.
SOURCE_SECONDS = 20
SOURCE_SIZE = (640, 360)
SOURCE_FPS = 30

needs_ffmpeg = pytest.mark.skipif(
    not clips.has_ffmpeg(), reason="ffmpeg is not installed"
)


def _write_source(dest) -> None:
    """Write the fixture video with ffmpeg (h264 + audio, seekable)."""
    subprocess.run(
        [
            clips.binary("ffmpeg"),
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={SOURCE_SIZE[0]}x{SOURCE_SIZE[1]}"
            f":rate={SOURCE_FPS}:duration={SOURCE_SECONDS}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={SOURCE_SECONDS}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(dest),
        ],
        check=True,
        capture_output=True,
    )


def _write_source_cv2(dest) -> None:
    """Write a silent fixture video with OpenCV (no ffmpeg needed)."""
    # pylint: disable=import-outside-toplevel  # Heavy, and only used here.
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(
        str(dest),
        cv2.VideoWriter_fourcc(*"mp4v"),
        SOURCE_FPS,
        SOURCE_SIZE,
    )
    for index in range(SOURCE_FPS * 4):
        frame = np.zeros((SOURCE_SIZE[1], SOURCE_SIZE[0], 3), dtype=np.uint8)
        # A per-frame grey level, so a sampled frame says which one it is.
        frame[:, :] = index % 256
        writer.write(frame)
    writer.release()


# The fixture tone of the audio-sync source: one second at BEEP_BASE, the
# next 100 Hz higher, and so on — so a frequency names a source second.
BEEP_BASE = 200


def _write_beeping_source(dest) -> None:
    """Write a fixture whose audio tone steps up on every second."""
    subprocess.run(
        [
            clips.binary("ffmpeg"),
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={SOURCE_SIZE[0]}x{SOURCE_SIZE[1]}"
            f":rate={SOURCE_FPS}:duration={SOURCE_SECONDS}",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc=sin(2*PI*t*({BEEP_BASE}+100*floor(t)))"
            f":s=44100:d={SOURCE_SECONDS}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(dest),
        ],
        check=True,
        capture_output=True,
    )


def _dominant_hz(path, skip: float = 0.15, window: float = 0.5) -> float:
    """Return the peak frequency of a rendered clip's audio.

    ``skip`` steps over the encoder's fade-in before the window is measured.
    """
    # pylint: disable=import-outside-toplevel  # Heavy, and only used here.
    import io
    import wave

    import numpy as np

    raw = subprocess.run(
        [
            clips.binary("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "44100",
            "-f",
            "wav",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    with wave.open(io.BytesIO(raw)) as handle:
        rate = handle.getframerate()
        samples = np.frombuffer(
            handle.readframes(handle.getnframes()), dtype=np.int16
        ).astype(np.float64)
    chunk = samples[int(skip * rate) : int((skip + window) * rate)]
    spectrum = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
    return float(np.fft.rfftfreq(len(chunk), 1 / rate)[np.argmax(spectrum)])


@pytest.fixture(name="scenario")
def _scenario(store_db, monkeypatch, tmp_path):
    """Seed one real video in a library and a dataset, with a deploy root."""
    # pylint: disable=unused-argument
    monkeypatch.setattr(deploy, "get_deploy_dir", lambda: tmp_path / "out")
    videos = tmp_path / "takes"
    videos.mkdir()
    source = videos / "take.mp4"
    if clips.has_ffmpeg():
        _write_source(source)
    else:
        _write_source_cv2(source)
    library_id = store.create_library("fixtures", str(videos))
    store.scan_library(library_id)
    media_id = store.list_library_media()[0]["id"]
    dataset_id = store.create_dataset("motion")
    store.add_media_to_dataset(dataset_id, media_id)
    return {
        "dataset_id": dataset_id,
        "media_id": media_id,
        "source": source,
        "deploy_root": tmp_path / "out",
    }


@pytest.fixture(autouse=True)
def _flat_layout(scenario):
    """Assert on flat paths; the repeat-folder layout is covered elsewhere."""
    store.set_deploy_target(
        scenario["dataset_id"], layout=deploy.LAYOUT_COPIES
    )


def _item(clip_id: int, scenario: dict, resolution: int = 0) -> dict:
    """Return the deploy item the routes build for a clip."""
    spec = store.clip_spec(clip_id)
    return {
        "key": str(clip_id),
        "path": store.effective_file(clip_id),
        "ext": "txt",
        "caption": storage.read_caption(
            scenario["dataset_id"], str(clip_id), "txt"
        )
        or "a test pattern",
        "hidden": False,
        "sha256": store.get_clip(clip_id)["sha256"],
        "file_ext": deploy.deployed_ext("mp4", True, resolution, True),
        "is_video": True,
        "clip": spec,
        "width": spec["width"],
        "height": spec["height"],
        "resolution": resolution,
        "missing": False,
        "repeats": 1,
    }


class TestDeployedExtension:
    """Which extension a media lands under in the deploy folder."""

    def test_a_clip_is_always_an_mp4(self):
        """It is produced by ffmpeg whether or not anything is resized."""
        assert deploy.deployed_ext("mkv", True, 0, True) == "mp4"
        assert deploy.deployed_ext("mkv", True, 512, True) == "mp4"

    def test_a_resized_video_is_re_encoded_to_mp4(self):
        """Scaling means re-encoding, so the container changes with it."""
        assert deploy.deployed_ext("mkv", True, 512) == "mp4"

    def test_an_unresized_video_keeps_its_container(self):
        """With resizing off a plain video is still copied verbatim."""
        assert deploy.deployed_ext("mkv", True, 0) == "mkv"

    def test_images_are_unaffected(self):
        """A resized image is still a lossless PNG."""
        assert deploy.deployed_ext("jpg", False, 512) == "png"
        assert deploy.deployed_ext("jpg", False, 0) == "jpg"


@needs_ffmpeg
class TestDeployAClip:
    """The segment becomes a file only when the dataset is deployed."""

    def test_the_deployed_file_is_the_trimmed_cropped_segment(self, scenario):
        """Frame count, dimensions and duration all match what was framed."""
        clip_id = store.create_clip(
            scenario["media_id"],
            {"start": 5.0, "end": 10.0},
            {"x": 0, "y": 0, "w": 50, "h": 100},
        )
        storage.write_caption(
            scenario["dataset_id"], str(clip_id), "txt", "a moving pattern"
        )
        sha = store.get_clip(clip_id)["sha256"]

        deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )

        rendered = scenario["deploy_root"] / "motion" / f"{sha}.mp4"
        info = clips.probe(rendered)
        # Half of 640x360 is a 320x360 portrait: its *short* side is the
        # width, so 480 lands there and the height follows.
        assert (info["width"], info["height"]) == (480, 540)
        assert info["fps"] == 16.0
        assert clips.frames_between(0.0, info["duration"], info["fps"]) == 81

    def test_the_caption_travels_with_it(self, scenario):
        """A clip is a sample like any other: it carries its own caption."""
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 2.0, "end": 7.0}
        )
        storage.write_caption(
            scenario["dataset_id"], str(clip_id), "txt", "a test pattern"
        )
        sha = store.get_clip(clip_id)["sha256"]

        deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )

        caption = scenario["deploy_root"] / "motion" / f"{sha}.txt"
        assert caption.read_text(encoding="utf-8") == "a test pattern"

    def test_the_audio_is_the_segment_the_editor_chose(self, tmp_path):
        """The sound rendered is the one heard at the in point.

        The fixture steps its tone up every second, so the dominant
        frequency of the cut names the source second it was taken from.
        Before the audio had its own trim, ffmpeg muxed whatever the
        pre-roll seek decoded — five seconds early, at the right length.
        """
        source = tmp_path / "beeps.mp4"
        _write_beeping_source(source)
        dest = tmp_path / "cut.mp4"
        spec = {
            "range": {"start": 12.0, "end": 15.0},
            "rect": {"x": 0, "y": 0, "w": 100, "h": 100},
            "fps": 16.0,
            "mute": False,
        }

        subprocess.run(
            clips.render_argv(str(source), str(dest), spec),
            check=True,
            capture_output=True,
        )

        assert _dominant_hz(dest) == pytest.approx(BEEP_BASE + 100 * 12, 60)

    def test_muting_drops_the_audio_track(self, scenario):
        """The flag reaches ffmpeg, and the rendered file has no audio."""
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 1.0, "end": 6.0}, mute=True
        )
        sha = store.get_clip(clip_id)["sha256"]

        deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )

        rendered = scenario["deploy_root"] / "motion" / f"{sha}.mp4"
        assert clips.probe(rendered)["has_audio"] is False

    def test_a_redeploy_writes_nothing(self, scenario):
        """Differential: an up-to-date segment is not re-encoded."""
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 3.0, "end": 8.0}
        )
        item = _item(clip_id, scenario)
        deploy.deploy_dataset(scenario["dataset_id"], [item])

        again = deploy.deploy_dataset(scenario["dataset_id"], [item])

        assert again["written"] == 0

    def test_changing_the_frame_rate_re_renders_it(self, scenario):
        """The deploy resolution is not part of a clip's hash.

        A clip's target fps decides which training format it is, and so which
        resolution it deploys at (480 Wan, 512 LTX). Moving it to 24 fps must
        therefore rewrite the file — whose name is a hash that *did* change
        here, but whose size only a check on the output itself can confirm.
        """
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 3.0, "end": 8.0}
        )
        deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )
        store.update_clip(clip_id, fps=24, mode="ltx")

        result = deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )

        # The video and its caption, both renamed after the new hash.
        assert result["written"] == 2
        sha = store.get_clip(clip_id)["sha256"]
        rendered = scenario["deploy_root"] / "motion" / f"{sha}.mp4"
        # LTX deploys at a 512 short side; the full frame is landscape.
        assert clips.probe(rendered)["height"] == 512

    def test_the_source_profile_does_not_touch_an_existing_clip(
        self, scenario
    ):
        """A cut segment is self-contained: it keeps its own format.

        Re-pointing the video at LTX seeds the *next* segment. Applying it
        here would give this one LTX's resolution with Wan's frame rate — a
        half-converted sample, and one the editor would not agree with.
        """
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 3.0, "end": 8.0}
        )
        deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )
        store.set_video_config(scenario["media_id"], "ltx")

        result = deploy.deploy_dataset(
            scenario["dataset_id"], [_item(clip_id, scenario)]
        )

        assert result["written"] == 0


@needs_ffmpeg
class TestDeployAPlainVideo:
    """A whole video now follows the dataset's resize target, like an image."""

    def _plain_item(self, scenario, resolution: int) -> dict:
        """Return the deploy item of the source video itself."""
        media = store.get_media_display(scenario["media_id"])
        return {
            "key": str(scenario["media_id"]),
            "path": media["eff_path"],
            "ext": "txt",
            "caption": "a moving square",
            "hidden": False,
            "sha256": media["sha256"],
            "file_ext": deploy.deployed_ext("mp4", True, resolution),
            "is_video": True,
            "clip": None,
            "width": SOURCE_SIZE[0],
            "height": SOURCE_SIZE[1],
            "resolution": resolution,
            "missing": False,
            "repeats": 1,
        }

    def test_it_is_scaled_to_the_deploy_resolution(self, scenario):
        """240 as a short side turns the 640x360 source into 426x240."""
        item = self._plain_item(scenario, 240)

        deploy.deploy_dataset(scenario["dataset_id"], [item])

        rendered = scenario["deploy_root"] / "motion" / f"{item['sha256']}.mp4"
        info = clips.probe(rendered)
        assert (info["width"], info["height"]) == (426, 240)

    def test_it_is_never_upscaled(self, scenario):
        """A target above the source is a no-op, exactly as for an image.

        Datasets default to a 1280 target, so without this every small video
        in the library would be blown up on the way out.
        """
        item = self._plain_item(scenario, 1280)

        deploy.deploy_dataset(scenario["dataset_id"], [item])

        rendered = scenario["deploy_root"] / "motion" / f"{item['sha256']}.mp4"
        assert rendered.stat().st_size == scenario["source"].stat().st_size

    def test_resizing_off_copies_it_verbatim(self, scenario):
        """The previous behaviour: no re-encode when no target is set."""
        item = self._plain_item(scenario, 0)

        deploy.deploy_dataset(scenario["dataset_id"], [item])

        rendered = scenario["deploy_root"] / "motion" / f"{item['sha256']}.mp4"
        assert rendered.stat().st_size == scenario["source"].stat().st_size

    def test_a_redeploy_does_not_re_encode(self, scenario):
        """Differential: a scaled copy already at the target is left alone."""
        item = self._plain_item(scenario, 240)
        deploy.deploy_dataset(scenario["dataset_id"], [item])

        again = deploy.deploy_dataset(scenario["dataset_id"], [item])

        assert again["written"] == 0


@needs_ffmpeg
class TestFrameExactCut:
    """The rendered segment starts and ends on the frames the editor shows.

    The editor seeks a ``<video>`` element, which displays the last frame at
    or before the playhead; ``trim`` keeps the first frame at or after it. The
    two disagree by a whole source frame at every cut position that is not
    also a source frame — seven positions out of eight for a 16 fps target on
    a 30 fps source, i.e. the Wan default. These are the regression tests for
    :func:`src.clips.cut_anchor`, which removes that disagreement.

    The fixture is a ruler: frame *i* carries a white bar at ``x = 2i``, so
    the frame a rendered clip actually starts on can be read back from its
    pixels rather than inferred.
    """

    @pytest.fixture(name="ruler")
    def _ruler(self, tmp_path):
        """Write a 30 fps video whose every frame states its own index."""
        # pylint: disable=import-outside-toplevel  # Heavy, and only here.
        import cv2
        import numpy as np

        raw = tmp_path / "raw.mp4"
        writer = cv2.VideoWriter(
            str(raw), cv2.VideoWriter_fourcc(*"mp4v"), SOURCE_FPS, SOURCE_SIZE
        )
        for index in range(SOURCE_FPS * 10):
            frame = np.zeros(
                (SOURCE_SIZE[1], SOURCE_SIZE[0], 3), dtype=np.uint8
            )
            frame[:, index * 2 : index * 2 + 8] = 255
            writer.write(frame)
        writer.release()
        # Re-encoded losslessly at a constant rate: the browser needs h264,
        # and the timestamps must be exactly ``i / 30`` for the grid to mean
        # anything.
        dest = tmp_path / "ruler.mp4"
        subprocess.run(
            [
                clips.binary("ffmpeg"),
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw),
                "-c:v",
                "libx264",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(SOURCE_FPS),
                str(dest),
            ],
            check=True,
            capture_output=True,
        )
        return dest

    @staticmethod
    def _indices(path) -> list:
        """Return the source frame index of every frame of a rendered clip."""
        # pylint: disable=import-outside-toplevel  # See the fixture.
        import cv2
        import numpy as np

        capture = cv2.VideoCapture(str(path))
        found = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found.append(int(np.argmax(grey.mean(axis=0))) // 2)
        capture.release()
        return found

    def _render(self, ruler, tmp_path, start: float):
        """Render a one-second clip from ``start`` and return its indices."""
        span = clips.snap_range(start, start + 1.0, 16.0, 4)
        dest = tmp_path / "cut.mp4"
        clips.render(
            ruler,
            dest,
            {
                "range": span,
                "rect": {"x": 0, "y": 0, "w": 100, "h": 100},
                "fps": 16.0,
                "mute": True,
                "short_side": 0,
            },
            clips.probe(ruler),
        )
        return self._indices(dest), span

    @pytest.mark.parametrize(
        "start", [0.0, 0.0625, 0.1875, 0.3125, 0.5, 5.1875, 7.3125]
    )
    def test_the_first_frame_is_the_one_shown_at_the_in_point(
        self, ruler, tmp_path, start
    ):
        """``floor`` of the in point, matching what the editor displays."""
        found, _span = self._render(ruler, tmp_path, start)

        assert found[0] == int(start * SOURCE_FPS)

    @pytest.mark.parametrize("start", [0.0625, 0.3125, 5.1875])
    def test_the_last_frame_is_the_one_shown_at_the_out_point(
        self, ruler, tmp_path, start
    ):
        """The out point inherits the alignment; nothing drifts along it.

        ``end`` is where the segment stops, so the last frame *starts* one
        target frame earlier — which is exactly where the editor's "go to
        out" button parks the playhead.
        """
        found, span = self._render(ruler, tmp_path, start)
        last_shown = span["end"] - 1 / 16.0

        assert found[-1] == int(last_shown * SOURCE_FPS)

    def test_an_unknown_source_rate_changes_nothing(self):
        """No grid to align to (a variable-frame-rate source) is a no-op."""
        assert clips.cut_anchor(12.34, 0) == 12.34

    def test_the_anchor_clears_the_frame_it_keeps(self):
        """Half a frame of margin, so the ``%.3f`` format cannot drop it."""
        anchor = clips.cut_anchor(0.0625, 30.0)

        assert anchor < 1 / 30.0
        assert anchor > 0.0


class TestGenerationScopesTheAlias:
    """The generation job hands the captioner the alias's own segment.

    The sampling engine is proven below; this covers the wiring above it,
    where an alias's *path* is its whole source video and only the segment
    tells the captioner which part of it the alias is.
    """

    def _captioned(self, scenario, monkeypatch, media_id):
        """Run the generation body on one media; return the video call."""
        # pylint: disable=import-outside-toplevel  # torch is a heavy import.
        from server.runners.generate import generate_body
        from src import captioner

        calls = []

        def _video(path, prompt, temperature, seed, **kwargs):
            # pylint: disable=unused-argument
            calls.append({"path": path, "segment": kwargs.get("segment")})
            return "a caption."

        monkeypatch.setattr(captioner, "generate_captions_for_video", _video)
        body = GenerateBody(
            dataset_id=scenario["dataset_id"],
            caption_type="txt",
            media_ids=[media_id],
            prompt="describe",
            video_prompt="describe the clip",
            profile_id=None,
            recaption=True,
        )
        generate_body(body)(_Progress())
        return calls[0]

    def test_an_alias_carries_its_segment(self, scenario, monkeypatch):
        """The clip's in/out points and rectangle reach the captioner."""
        clip_id = store.create_clip(
            scenario["media_id"],
            {"start": 2.0, "end": 4.0},
            rect={"x": 0, "y": 0, "w": 50, "h": 100},
            fps=16.0,
        )
        store.add_media_to_dataset(scenario["dataset_id"], clip_id)

        call = self._captioned(scenario, monkeypatch, clip_id)

        # The path is the whole take — a segment is virtual until deploy.
        assert call["path"] == str(scenario["source"])
        assert call["segment"]["range"]["start"] == pytest.approx(2.0, abs=0.1)
        assert call["segment"]["rect"]["w"] == pytest.approx(50.0)

    def test_a_plain_video_carries_none(self, scenario, monkeypatch):
        """An ordinary video is captioned over its own head, as before."""
        call = self._captioned(scenario, monkeypatch, scenario["media_id"])

        assert call["segment"] is None


class TestCaptionSampling:
    """Which frames the VLM is shown for a video alias."""

    def _sample(self, scenario, segment=None, fps: float = 2.0):
        """Return the frames and timestamps the captioner would use."""
        # pylint: disable=import-outside-toplevel  # torch is a heavy import.
        from src.captioner import _sample_video_frames

        return _sample_video_frames(
            str(scenario["source"]), fps, 60.0, segment
        )

    def test_a_plain_video_is_sampled_from_its_start(self, scenario):
        """Unchanged behaviour: the window is the head of the file."""
        _frames, timestamps, _meta = self._sample(scenario)

        assert timestamps[0] == pytest.approx(0.0, abs=0.05)

    def test_a_segment_is_sampled_inside_its_bounds(self, scenario):
        """No frame comes from outside the alias's in/out points."""
        segment = {
            "range": {"start": 2.0, "end": 4.0},
            "rect": {"x": 0, "y": 0, "w": 100, "h": 100},
        }

        frames, timestamps, meta = self._sample(scenario, segment)

        assert frames
        # Timestamps are relative to the segment, so they span its length.
        assert timestamps[0] == pytest.approx(0.0, abs=0.05)
        assert timestamps[-1] == pytest.approx(2.0, abs=0.1)
        assert meta["duration"] == pytest.approx(2.0, abs=0.1)

    def test_a_segment_reads_different_pixels_than_the_whole_video(
        self, scenario
    ):
        """Proof the window moved: the first frame is not the file's."""
        segment = {
            "range": {"start": 2.0, "end": 4.0},
            "rect": {"x": 0, "y": 0, "w": 100, "h": 100},
        }

        whole, _t, _m = self._sample(scenario)
        inside, _t2, _m2 = self._sample(scenario, segment)

        assert list(whole[0].getdata()) != list(inside[0].getdata())

    def test_the_rectangle_is_cropped_out_of_every_frame(self, scenario):
        """The model sees the framed pixels, not the whole frame."""
        segment = {
            "range": {"start": 1.0, "end": 3.0},
            "rect": {"x": 0, "y": 0, "w": 50, "h": 100},
        }

        frames, _timestamps, meta = self._sample(scenario, segment)

        assert frames[0].width * 2 == pytest.approx(
            frames[0].height * SOURCE_SIZE[0] / SOURCE_SIZE[1], abs=2
        )
        assert meta["width"] == frames[0].width


# The window every rate below is sampled over, in seconds. Short enough to
# stay well inside the fixture (whether ffmpeg or the OpenCV fallback wrote
# it), so the window is always a strict excerpt of the file — which is the
# only case where reading the file instead of the window goes wrong.
WINDOW = 2.0

# Every rate the profile slider can be set to, derived from the settings
# bounds rather than a hand-picked list: widening the range widens the sweep.
_FPS_SWEEP = [
    MIN_VIDEO_FPS + step * VIDEO_FPS_STEP
    for step in range(
        int(round((MAX_VIDEO_FPS - MIN_VIDEO_FPS) / VIDEO_FPS_STEP)) + 1
    )
]


class TestCaptionSamplingRate:
    """The playback rate and span transformers derives from the window.

    The native video path hands the processor a ``VideoMetadata``; the model's
    temporal encoding comes from ``sampled_fps`` (frames per second of the
    sampled video) and its frame labels from ``timestamps``. Both are computed
    from the *window* that was sampled — describing the whole source file
    instead stretches a short excerpt into minutes of apparent footage.

    Every rate on the slider is swept, not a few round ones: the invariants
    below must hold at 0.5 fps and at 25 fps alike.
    """

    def _metadata(self, scenario, fps, seconds=2.0, segment=None):
        """Return the ``VideoMetadata`` the native captioner would build."""
        # pylint: disable=import-outside-toplevel  # torch is a heavy import.
        from transformers.video_utils import VideoMetadata

        from src.captioner import _sample_video_frames

        _frames, _ts, meta = _sample_video_frames(
            str(scenario["source"]), fps, seconds, segment
        )
        return VideoMetadata(
            total_num_frames=meta["total"],
            fps=meta["src_fps"],
            width=meta["width"],
            height=meta["height"],
            duration=meta["duration"],
            video_backend="opencv",
            frames_indices=meta["indices"],
        )

    def test_inferred_clip_length_is_the_window_at_every_rate(self, scenario):
        """``frames / sampled_fps`` is the window, whatever the rate.

        This is the length the model infers from what it is handed, and it
        must not move when only the sampling density does. Reading the source
        file's frame count instead of the window's returned the *file's*
        length here — a 2s excerpt of a 20s take looked like 20s of footage.
        """
        for fps in _FPS_SWEEP:
            metadata = self._metadata(scenario, fps)

            inferred = len(metadata.frames_indices) / metadata.sampled_fps
            assert inferred == pytest.approx(WINDOW, rel=0.05), f"at {fps} fps"

    def test_timestamps_span_the_window_at_every_rate(self, scenario):
        """Changing the sampling rate never changes the clip's length."""
        for fps in _FPS_SWEEP:
            metadata = self._metadata(scenario, fps)
            stamps = metadata.timestamps

            assert stamps[0] == pytest.approx(0.0, abs=0.05), f"at {fps} fps"
            assert stamps[-1] == pytest.approx(
                WINDOW, abs=0.1
            ), f"at {fps} fps"
            assert metadata.duration == pytest.approx(
                WINDOW, abs=0.1
            ), f"at {fps} fps"

    def test_denser_sampling_only_adds_frames(self, scenario):
        """Raising the rate raises the frame count, never the clip length.

        Monotonic until the source saturates (it cannot yield more frames
        than it holds), which is where the counts plateau.
        """
        counts = [
            len(self._metadata(scenario, fps).frames_indices)
            for fps in _FPS_SWEEP
        ]

        assert counts == sorted(counts)
        assert counts[-1] > counts[0]

    def test_a_segment_is_labelled_from_its_own_start(self, scenario):
        """An alias reads 0..span, like the prompt's timing sentence says."""
        segment = {"range": {"start": 2.0, "end": 4.0}}

        for fps in _FPS_SWEEP:
            metadata = self._metadata(scenario, fps, 60.0, segment)

            stamps = metadata.timestamps
            assert stamps[0] == pytest.approx(0.0, abs=0.05), f"at {fps} fps"
            assert stamps[-1] == pytest.approx(
                WINDOW, abs=0.1
            ), f"at {fps} fps"


class TestBulkVideoConfig:
    """One training profile applied to every video of a dataset."""

    @staticmethod
    def _image(tmp_path, name="still.png"):
        """Ingest a small image so the dataset is not videos-only."""
        # pylint: disable=import-outside-toplevel  # Only needed here.
        from PIL import Image

        path = tmp_path / name
        Image.new("RGB", (8, 8), (1, 2, 3)).save(path)
        return store.ingest_file(str(path))[0]

    def test_only_videos_are_counted(self, scenario, tmp_path):
        """Images are never part of the bulk target — the count skips them."""
        store.add_media_ids_to_dataset(
            scenario["dataset_id"], [self._image(tmp_path)]
        )

        summary = store.dataset_video_config(scenario["dataset_id"])

        assert summary["videos"] == 1

    def test_a_clip_resolves_to_its_source_video(self, scenario):
        """A video framed into segments is still configured once."""
        for bounds in ({"start": 1.0, "end": 3.0}, {"start": 5.0, "end": 7.0}):
            clip_id = store.create_clip(scenario["media_id"], bounds)
            store.place_clip(scenario["dataset_id"], clip_id, "beside")

        sources = store.dataset_video_sources(scenario["dataset_id"])

        assert sources == [scenario["media_id"]]

    def test_applying_a_preset_moves_every_video(self, scenario):
        """Picking LTX puts the whole dataset on the 24 fps grid."""
        summary = store.set_dataset_video_config(scenario["dataset_id"], "ltx")

        assert (summary["mode"], summary["fps"]) == ("ltx", 24.0)
        config = store.get_video_config(scenario["media_id"])
        assert (config["mode"], config["fps"], config["mod"]) == (
            "ltx",
            24.0,
            8,
        )

    def test_a_custom_rate_is_stored_as_given(self, scenario):
        """Custom carries a free rate rather than a preset's."""
        summary = store.set_dataset_video_config(
            scenario["dataset_id"], "custom", 12
        )

        assert (summary["mode"], summary["fps"]) == ("custom", 12.0)

    def test_a_custom_rule_reaches_every_video(self, scenario):
        """The bulk bar writes ``17n+5`` onto each video and reports it."""
        summary = store.set_dataset_video_config(
            scenario["dataset_id"], "custom", 24, 17, 5
        )

        assert (summary["mode"], summary["fps"]) == ("custom", 24.0)
        assert (summary["mod"], summary["base"]) == (17, 5)
        config = store.get_video_config(scenario["media_id"])
        assert (config["mod"], config["base"]) == (17, 5)

    def test_a_preset_reports_its_own_rule(self, scenario):
        """Wan reads ``4n+1`` back, whatever the custom rule was."""
        summary = store.set_dataset_video_config(scenario["dataset_id"], "wan")

        assert (summary["mod"], summary["base"]) == (4, 1)

    def test_divergent_videos_read_as_mixed(self, scenario, tmp_path):
        """Two videos on different profiles report no shared target."""
        # Distinct bytes: media are keyed by content hash, so a byte-for-byte
        # copy would dedupe into the very video already in the dataset.
        second = tmp_path / "takes" / "other.mp4"
        second.write_bytes(scenario["source"].read_bytes() + b"\0")
        other_id = store.ingest_file(str(second))[0]
        store.add_media_ids_to_dataset(scenario["dataset_id"], [other_id])
        store.set_video_config(scenario["media_id"], "wan")
        store.set_video_config(other_id, "ltx")

        summary = store.dataset_video_config(scenario["dataset_id"])

        assert summary["videos"] == 2
        assert summary["mode"] == "mixed"
        assert summary["fps"] is None
        assert summary["mod"] is None

    def test_existing_clips_keep_the_fps_they_were_cut_at(self, scenario):
        """The bulk write moves the grid, never already-framed segments."""
        clip_id = store.create_clip(
            scenario["media_id"], {"start": 1.0, "end": 3.0}
        )
        cut_at = store.clip_spec(clip_id)["fps"]

        store.set_dataset_video_config(scenario["dataset_id"], "ltx")

        assert store.clip_spec(clip_id)["fps"] == cut_at
