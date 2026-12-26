"""Tests for the batched embedding path, with fake models only.

The scheduling (:mod:`src.embed_batches`) is driven with tiny tensors, the
three engines with stand-in models plugged into their module globals, and the
jobs (:mod:`server.runners.embedding`) with a throwaway database.
"""

import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from server.jobs import Job, JobStopped, Progress
from server.runners import dataset_report, library
from src import depth_embeddings, embed_batches, embeddings
from src import siglip_grounding
from src import sqlite_store as store

ENGINES = (embeddings, depth_embeddings, siglip_grounding)


def _prepare(value):
    """Return a tensor whose length is the tens digit, plus one."""
    if value < 0:
        raise OSError("cannot identify image file")
    return torch.full((value // 10 + 1,), float(value))


class _Forward:  # pylint: disable=too-few-public-methods
    """A model that records its batches and may run out of memory."""

    def __init__(self, capacity=1000, broken=()):
        self.capacity = capacity
        self.broken = broken
        self.sizes = []

    def __call__(self, pixels):
        self.sizes.append(len(pixels))
        assert len({tuple(item.shape) for item in pixels}) == 1
        if len(pixels) > self.capacity:
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        values = [float(item[0]) for item in pixels]
        if any(value in self.broken for value in values):
            raise ValueError("bad pixels")
        return values


def _collect(values, forward, batch_size):
    """Return ``(vectors by index, errors by index, batch lengths)``."""
    vectors, errors, lengths = {}, {}, []
    for batch in embed_batches.embed_in_batches(
        values, _prepare, forward, batch_size
    ):
        lengths.append(len(batch))
        for item in batch:
            target = vectors if item.error is None else errors
            assert item.index not in vectors and item.index not in errors
            target[item.index] = item.vector or item.error
    return vectors, errors, lengths


def test_results_keep_their_order_and_the_last_batch_is_partial():
    """Seven same-shape images in batches of three: 3, 3 and 1."""
    values = [1, 2, 3, 4, 5, 6, 7]
    forward = _Forward()
    vectors, errors, lengths = _collect(values, forward, 3)
    assert [vectors[index] for index in range(7)] == values
    assert not errors
    assert lengths == [3, 3, 1]


def test_shapes_never_share_a_batch():
    """Mixed input sizes are grouped, and each index finds its vector."""
    values = [(n * 7) % 50 + 1 for n in range(60)]
    forward = _Forward()
    vectors, errors, _ = _collect(values, forward, 4)
    assert [vectors[index] for index in range(60)] == values
    assert not errors
    assert max(forward.sizes) == 4


def test_many_distinct_shapes_do_not_pile_up():
    """The images waiting for their shape stay bounded."""
    started = []
    lock = threading.Lock()

    def prepare(value):
        with lock:
            started.append(value)
        return _prepare(value)

    values = [n * 10 + 1 for n in range(200)]
    results = embed_batches.embed_in_batches(values, prepare, _Forward(), 2)
    with closing(results):
        next(results)
        assert len(started) < 40


def test_an_unreadable_image_does_not_fail_its_batch():
    """Only the broken file carries an error."""
    vectors, errors, _ = _collect([1, -1, 3, 4], _Forward(), 4)
    assert vectors == {0: 1.0, 2: 3.0, 3: 4.0}
    assert list(errors) == [1]
    assert isinstance(errors[1], OSError)


def test_out_of_memory_halves_the_batch_and_remembers():
    """8, then 4, then 2 fits; the next group starts at 2 directly."""
    forward = _Forward(capacity=3)
    values = [n % 9 + 1 for n in range(16)]
    vectors, errors, _ = _collect(values, forward, 8)
    assert [vectors[index] for index in range(16)] == values
    assert not errors
    assert forward.sizes == [8, 4] + [2] * 8


def test_out_of_memory_on_a_single_image_only_costs_that_image():
    """Nothing fits: every image fails on its own, the run ends."""
    vectors, errors, _ = _collect([1, 2, 3], _Forward(capacity=0), 2)
    assert not vectors
    assert sorted(errors) == [0, 1, 2]


def test_a_batch_the_model_rejects_is_split_down_to_the_culprit():
    """An error that is not a memory one still spares the neighbours."""
    vectors, errors, _ = _collect(
        [1, 2, 3, 4, 5, 6, 7, 8], _Forward(broken=(6.0,)), 4
    )
    assert sorted(vectors) == [0, 1, 2, 3, 4, 6, 7]
    assert list(errors) == [5]


def test_closing_early_stops_the_reading_threads():
    """No thread outlives the generator, and the rest is never read."""
    read = []

    def prepare(value):
        read.append(value)
        return torch.zeros(1)

    results = embed_batches.embed_in_batches(
        range(500), prepare, _Forward(), 2
    )
    next(results)
    results.close()
    assert len(read) < 100
    names = [thread.name for thread in threading.enumerate()]
    assert not [name for name in names if name.startswith("embed-read")]


def test_batches_are_for_gpus():
    """A CPU runs image by image unless told otherwise."""
    resolve = embed_batches.resolve_batch_size
    assert resolve(None, 16, torch.device("cuda")) == 16
    assert resolve(None, 16, torch.device("cpu")) == 1
    assert resolve(4, 16, torch.device("cpu")) == 4


def _fake_processor(images, return_tensors):
    """Return the pixels, cropped to multiples of 8 like a real processor."""
    assert return_tensors == "pt"
    pixels = np.asarray(images, dtype=np.float32) / 255.0
    height, width = (side // 8 * 8 for side in pixels.shape[:2])
    tensor = torch.from_numpy(pixels[:height, :width].copy())
    return {"pixel_values": tensor.permute(2, 0, 1)[None]}


class _FakeModel:
    """Answers for the three engines with per-image arithmetic."""

    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        attention = SimpleNamespace(
            in_proj_weight=torch.ones(12, 4),
            in_proj_bias=torch.zeros(12),
            out_proj=lambda value: value,
        )
        self.vision_model = self
        self.head = SimpleNamespace(
            attention=attention,
            layernorm=lambda value: value,
            mlp=lambda value: value,
        )

    def __call__(self, pixel_values):
        flat = pixel_values.flatten(2)
        pooled = torch.cat([flat.mean(2), flat.std(2)[:, :1]], dim=1)
        return SimpleNamespace(
            pooler_output=pooled,
            last_hidden_state=pooled[:, None, :],
            predicted_depth=pixel_values.mean(1),
        )


@pytest.fixture(name="pictures")
def _pictures(tmp_path):
    """Return images of three sizes, the fourth one being unreadable."""
    rng = np.random.default_rng(0)
    paths = []
    for index in range(9):
        size = [(64, 48), (48, 64), (40, 40)][index % 3]
        pixels = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
        path = tmp_path / f"{index}.png"
        Image.fromarray(pixels).save(path)
        paths.append(path)
    paths[3].write_bytes(b"not an image")
    return paths


@pytest.fixture(name="fake_models")
def _fake_models(monkeypatch):
    """Plug the fake model into every engine."""
    for engine in ENGINES:
        monkeypatch.setattr(engine, "_model", _FakeModel())
        monkeypatch.setattr(engine, "_processor", _fake_processor)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.usefixtures("fake_models")
def test_a_batch_gives_the_vectors_of_the_single_path(engine, pictures):
    """Each engine's ``embed_images`` agrees with its ``embed_image``."""
    found = {}
    for batch in engine.embed_images(pictures, batch_size=4):
        found.update({item.index: item for item in batch})
    assert sorted(found) == list(range(9))
    assert found.pop(3).error is not None
    for index, item in found.items():
        expected = engine.embed_image(pictures[index])
        assert item.vector.dtype == np.float32
        np.testing.assert_allclose(item.vector, expected, atol=1e-5)


class _Manager:  # pylint: disable=too-few-public-methods
    """A job manager asking for a stop after some broadcasts."""

    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.done = []

    def broadcast(self, job) -> None:
        """Record the progress, and request the stop when due."""
        self.done.append(job.done)
        if self.stop_at is not None and job.done >= self.stop_at:
            job.stop_requested = True


@pytest.fixture(name="seeded")
def _seeded(store_db, pictures, monkeypatch):
    """Scan the pictures and return their rows, in file order."""
    # pylint: disable=unused-argument
    library_id = store.create_library("fixtures", str(pictures[0].parent))
    store.scan_library(library_id)
    monkeypatch.setattr(embeddings, "BATCH_SIZE", 2)
    monkeypatch.setattr(
        embed_batches, "resolve_batch_size", lambda _asked, size, _dev: size
    )
    rows = store.media_pending_embedding(embeddings.MODEL_ID, library_id)
    return sorted(rows, key=lambda row: row["name"])


def _run_pass(rows, stop_at=None):
    """Run the DINOv2 pass; return ``(job, manager, succeeded or None)``."""
    job = Job(id="j", type="index", name="Index")
    manager = _Manager(stop_at)
    # pylint: disable=protected-access
    chain = library._Chain(Progress(manager, job), len(rows))
    try:
        succeeded = library._embed_pass(chain, rows)
    except JobStopped:
        succeeded = None
    return job, manager, succeeded


@pytest.mark.usefixtures("fake_models")
def test_the_pass_saves_every_readable_media(seeded):
    """Progress counts images, failures are named, the model is unloaded."""
    seeded[5]["eff_path"] = None
    job, manager, succeeded = _run_pass(seeded)
    assert succeeded == 7
    assert job.done == 9
    assert manager.done == sorted(manager.done)
    assert job.warning_count == 2
    assert job.warnings[0].startswith("5.png: file missing")
    assert job.warnings[1].startswith("3.png: UnidentifiedImageError")
    assert len(store.media_embeddings(embeddings.MODEL_ID)) == 7
    assert embeddings._model is None  # pylint: disable=protected-access


@pytest.mark.usefixtures("fake_models")
def test_a_stop_keeps_the_batches_already_done(seeded):
    """The run ends with the current batch, whose vectors are saved."""
    job, _, succeeded = _run_pass(seeded, stop_at=2)
    assert succeeded is None
    saved = len(store.media_embeddings(embeddings.MODEL_ID))
    assert 0 < saved <= 4
    assert saved == job.done - job.warning_count
    assert embeddings._model is None  # pylint: disable=protected-access


@pytest.mark.usefixtures("fake_models")
def test_a_media_deleted_meanwhile_does_not_cost_its_batch(seeded):
    """The failed transaction is replayed media by media."""
    seeded[0]["id"] = 999_999
    job, _, succeeded = _run_pass(seeded)
    assert succeeded == 7
    assert any("0.png: IntegrityError" in text for text in job.warnings)


@pytest.mark.usefixtures("fake_models")
def test_the_quality_report_embeds_by_batch(seeded):
    """The report stage stores the vectors and skips the broken file."""
    dataset_id = store.create_dataset("shapes")
    for row in seeded:
        store.add_media_to_dataset(dataset_id, row["id"])
    spec = dataset_report.RunSpec(
        dataset_id, scorers=(dataset_report.dataset_quality.EMBEDDING_SCORER,)
    )
    seen = []
    done = dataset_report._embed_stage(  # pylint: disable=protected-access
        spec, lambda **kwargs: seen.append(kwargs["done"]), 9, 0
    )
    assert done == 9
    assert seen == sorted(seen)
    assert len(store.media_embeddings(embeddings.MODEL_ID)) == 8


def test_a_batch_write_is_all_or_nothing(seeded):
    """One unknown media rolls the whole transaction back."""
    first, second = seeded[0]["id"], seeded[1]["id"]
    with pytest.raises(sqlite3.IntegrityError):
        store.upsert_media_embeddings("m", [(first, b"a"), (999_999, b"b")])
    assert not store.media_embeddings("m")
    store.upsert_media_embeddings("m", [(first, b"a"), (second, b"b")])
    store.upsert_media_embeddings("m", [(first, b"c")])
    assert store.media_embeddings("m") == {first: b"c", second: b"b"}
