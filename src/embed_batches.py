"""Batched image embedding shared by the vision backends.

:mod:`src.embeddings`, :mod:`src.depth_embeddings` and
:mod:`src.siglip_grounding` differ by their model, not by the way a long list
of images is pushed through it: worker threads decode and preprocess the next
images while the GPU computes the current batch, images of one input shape are
stacked together, and a batch that does not fit in memory is retried smaller.

Every image goes through its processor alone, exactly as in the one-image
path, and is only ever stacked with images of the same shape — never padded
nor stretched — so a vector does not depend on the batch it was computed in.
"""

import os
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass

# Threads decoding and preprocessing images.
_WORKERS = min(8, os.cpu_count() or 1)

# Images read ahead of the GPU, in batches. Bounds the RAM a run holds.
_AHEAD_BATCHES = 2

# Decoded images waiting for others of their shape, in batches. Beyond it the
# fullest group is computed as it is.
_WAITING_BATCHES = 4


@dataclass(frozen=True)
class Embedded:
    """The outcome of one image: its vector, or the error that prevented it.

    Attributes
    ----------
    index : int
        The position of the image in the list given to ``embed_images``.
    vector : numpy.ndarray or None
        The unit-norm float32 vector, None on failure.
    error : Exception or None
        What went wrong, None on success.
    """

    index: int
    vector: object = None
    error: Exception | None = None


def load_rgb(source_path):
    """Return the decoded image in RGB."""
    from PIL import Image  # pylint: disable=import-outside-toplevel

    with Image.open(source_path) as image:
        return image.convert("RGB")


def resolve_batch_size(requested, default: int, device) -> int:
    """Return the batch size to run with on ``device``.

    ``requested`` wins when given. Otherwise ``default`` applies to a GPU
    only: a CPU gains nothing from batches, which would merely delay a stop.
    """
    if requested is not None:
        return max(1, int(requested))
    return default if device.type == "cuda" else 1


def _read_ahead(paths, prepare, ahead: int):
    """Yield ``(index, pixels, error)`` in order, preparing in threads.

    At most ``ahead`` images are decoded or being decoded at any time.
    """
    pool = ThreadPoolExecutor(_WORKERS, thread_name_prefix="embed-read")
    futures = deque()

    def oldest():
        index, future = futures.popleft()
        error = future.exception()
        return index, None if error else future.result(), error

    try:
        for index, path in enumerate(paths):
            futures.append((index, pool.submit(prepare, path)))
            if len(futures) >= ahead:
                yield oldest()
        while futures:
            yield oldest()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _is_out_of_memory(error: Exception) -> bool:
    """Return whether an error is a GPU allocation failure."""
    return "out of memory" in str(error).lower()


def _free_cache() -> None:
    """Hand the cached VRAM back before retrying a smaller batch."""
    import torch  # pylint: disable=import-outside-toplevel

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _attempt(forward, pixels: list) -> tuple:
    """Return ``(vectors, None)``, or ``(None, error)`` when it failed."""
    try:
        return forward(pixels), None
    except Exception as exc:  # pylint: disable=broad-except
        return None, exc


def _run_group(group: list, forward, limits: dict, batch_size: int):
    """Compute one same-shape group, yielding a list per batch done.

    A failing batch is halved until it passes or a single image is left to
    blame. ``limits`` remembers, per shape, the size that fitted in memory.
    """
    shape = tuple(group[0][1].shape)
    limit = limits.get(shape, batch_size)
    start = 0
    while start < len(group):
        batch = group[start : start + limit]
        vectors, error = _attempt(forward, [pixels for _, pixels in batch])
        if error is None:
            yield [
                Embedded(index, vector=vector)
                for (index, _), vector in zip(batch, vectors, strict=True)
            ]
            start += len(batch)
            continue
        # The traceback's frames still hold the batch's tensors.
        traceback.clear_frames(error.__traceback__)
        is_out_of_memory = _is_out_of_memory(error)
        if is_out_of_memory:
            _free_cache()
        if len(batch) == 1:
            yield [Embedded(batch[0][0], error=error)]
            start += 1
            continue
        limit = len(batch) // 2
        if is_out_of_memory:
            limits[shape] = limit


def embed_in_batches(paths, prepare, forward, batch_size: int):
    """Embed many images, yielding the results batch after batch.

    Results come out in the order they are computed, which is not the order
    of ``paths`` when the images have several input shapes: use
    :attr:`Embedded.index`. Close the generator when leaving it early, so the
    reading threads end before the model is unloaded.

    Parameters
    ----------
    paths : iterable
        The images to embed.
    prepare : callable
        ``prepare(path)`` returns the model input of one image, a tensor
        without batch dimension. Called from several threads.
    forward : callable
        ``forward(tensors)`` returns one vector per tensor, in order. The
        tensors all have the same shape.
    batch_size : int
        The largest number of images computed at once.

    Yields
    ------
    list of Embedded
        One entry per image just done; each image comes out exactly once.
    """
    groups = {}
    limits = {}
    waiting = 0
    ahead = max(_WORKERS, _AHEAD_BATCHES * batch_size)
    with closing(_read_ahead(paths, prepare, ahead)) as images:
        for index, pixels, error in images:
            if error is not None:
                yield [Embedded(index, error=error)]
                continue
            shape = tuple(pixels.shape)
            groups.setdefault(shape, []).append((index, pixels))
            waiting += 1
            if len(groups[shape]) < batch_size:
                if waiting < _WAITING_BATCHES * batch_size:
                    continue
                shape = max(groups, key=lambda key: len(groups[key]))
            group = groups.pop(shape)
            waiting -= len(group)
            yield from _run_group(group, forward, limits, batch_size)
    while groups:
        _, group = groups.popitem()
        yield from _run_group(group, forward, limits, batch_size)
