"""Tests for the reasoning-stripping helper in :mod:`src.captioner`.

Importing :mod:`src.captioner` pulls in torch and OpenCV, so these tests are
heavier than the rest of the suite but exercise the output-cleaning logic.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src import captioner, loader
from src.captioner import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    DESCRIBE_TASK,
    JUDGE_TASK,
    NO_REASONING_SYSTEM,
    VideoSampling,
    _compose_video_prompt,
    _gguf_sampling,
    _hf_sampling,
    _no_reasoning,
    _restore_sampling,
    _set_sampling,
    _strip_reasoning,
    _video_timing,
    sampling_from_profile,
)


def test_empty_input_returns_empty():
    """An empty string is returned unchanged."""
    assert _strip_reasoning("") == ""


def test_plain_text_is_untouched():
    """Text without any reasoning markers is returned as-is."""
    assert _strip_reasoning("a red car on a road") == "a red car on a road"


def test_think_block_is_removed():
    """A ``<think>...</think>`` block is stripped, keeping the answer."""
    assert _strip_reasoning("<think>let me see</think>a cat") == "a cat"


def test_think_block_is_case_insensitive_and_multiline():
    """Think blocks are matched across lines and ignoring case."""
    text = "<THINK>\nstep one\nstep two\n</THINK>\nThe final answer"
    assert _strip_reasoning(text) == "The final answer"


def test_harmony_channel_keeps_final_content():
    """With harmony channels, only the final channel's content is kept."""
    text = (
        "<|channel|>analysis<|message|>thinking out loud"
        "<|channel|>final<|message|>the clean caption"
    )
    assert _strip_reasoning(text) == "the clean caption"


def test_unclosed_think_block_is_dropped():
    """A reasoning block cut off before ``</think>`` leaves no answer.

    A thinking model whose reasoning overruns the token budget emits an open
    ``<think>`` and is truncated mid-thought — the dangling block must be
    dropped whole, not leaked as if it were the answer.
    """
    text = "<think>Got it, let's tackle this. First, I need to"
    assert _strip_reasoning(text) == ""


def test_unclosed_think_after_a_closed_one_is_dropped():
    """A closed block is removed and a later dangling one is too."""
    text = "<think>plan</think>partial answer <think>wait, actually"
    assert _strip_reasoning(text) == "partial answer"


def test_video_timing_empty_for_single_frame():
    """A single (or no) timestamp yields no timing sentence."""
    assert _video_timing([]) == ""
    assert _video_timing([1.0]) == ""


def test_video_timing_reports_span_and_pace():
    """Several timestamps produce a span/pace sentence."""
    timing = _video_timing([0.0, 1.0, 2.0])
    assert "2.0s" in timing
    assert "every 1.00s" in timing


def test_compose_video_prompt_native_preamble():
    """The native preamble frames the input as a video and keeps the body."""
    out = _compose_video_prompt("native", 4, [0.0, 1.0], "BODY")
    assert "short video clip" in out
    assert out.endswith("BODY")


def test_compose_video_prompt_frames_preamble_counts_frames():
    """The frames preamble states the still-frame count and keeps the body."""
    out = _compose_video_prompt("frames", 6, [0.0, 1.0], "BODY")
    assert "6 still frames" in out
    assert out.endswith("BODY")


def test_compose_video_prompt_defaults_to_describing():
    """Without a task the preamble asks for a description (captioning)."""
    out = _compose_video_prompt("native", 4, [0.0, 1.0], "BODY")
    assert DESCRIBE_TASK in out


def test_compose_video_prompt_swaps_the_task():
    """The judge's task replaces "describe the video" in both preambles."""
    for kind in ("native", "frames"):
        out = _compose_video_prompt(kind, 4, [0.0, 1.0], "BODY", JUDGE_TASK)
        assert JUDGE_TASK in out
        assert DESCRIBE_TASK not in out
        assert out.endswith("BODY")


def test_sampling_from_profile_falls_back_to_factory():
    """A profile missing the sampling fields keeps the factory values."""
    factory = VideoSampling()
    assert sampling_from_profile(None) == factory
    assert sampling_from_profile({"vid_fps": 0}) == factory


def test_sampling_from_profile_reads_the_profile():
    """A profile's own sampling wins over the factory values."""
    sampling = sampling_from_profile(
        {"vid_fps": 2.0, "vid_secs": 4.0, "vid_res": 320}
    )
    assert sampling == VideoSampling(fps=2.0, seconds=4.0, resolution=320)


def test_no_reasoning_only_for_the_off_mode():
    """Only ``off`` prepends the suppression system message."""
    assert _no_reasoning("auto") == []
    assert _no_reasoning("show") == []
    assert _no_reasoning("off") == [
        {"role": "system", "content": NO_REASONING_SYSTEM}
    ]


def test_sampling_defaults_without_an_override():
    """With no profile installed, the backends see the factory sampling."""
    assert _hf_sampling() == {"top_p": DEFAULT_TOP_P, "top_k": None}
    assert _gguf_sampling() == {
        "top_p": DEFAULT_TOP_P,
        "top_k": DEFAULT_TOP_K,
    }


def test_sampling_override_is_installed_and_restored():
    """An entry point installs its values and puts back what it replaced."""
    previous = _set_sampling(0.8, 40)
    try:
        assert _hf_sampling() == {"top_p": 0.8, "top_k": 40}
        assert _gguf_sampling() == {"top_p": 0.8, "top_k": 40}
        # A nested call with no values of its own keeps the installed ones
        # (a clip captioned frame by frame re-enters generate_caption).
        inner = _set_sampling(None, None)
        _restore_sampling(inner)
        assert _gguf_sampling() == {"top_p": 0.8, "top_k": 40}
    finally:
        _restore_sampling(previous)
    assert _gguf_sampling()["top_k"] == DEFAULT_TOP_K


# --- Qwen3.6 to Qwen4: the prompt opens the think block, not the answer ---

_OPEN, _CLOSE = 1, 2
_WORDS = {10: "plan", 11: " it", 20: "a", 21: " cat"}


def _words(ids) -> str:
    """Decode fake ids; only Qwen4's think tags are dropped."""
    tags = {_OPEN: "<think>", _CLOSE: "</think>"}
    if loader.current_model_type == "qwen4":
        tags = {}
    return "".join((_WORDS | tags).get(int(token), "") for token in ids)


class _FakeLlama:
    """A llama-cpp model answering ``generated`` to any chat."""

    def __init__(self, generated, handler):
        self.input_ids = np.array([5, _OPEN, *generated], dtype=np.intc)
        self.n_tokens = len(self.input_ids)
        self.generated = generated
        self.chat_handler = handler
        self.messages = None

    def tokenize(self, text, add_bos, special):
        """Return the id of a think tag."""
        assert special and not add_bos
        return [{b"<think>": _OPEN, b"</think>": _CLOSE}[text]]

    def detokenize(self, tokens):
        """Decode ids to bytes."""
        return _words(tokens).encode()

    def create_chat_completion(self, messages, **_kwargs):
        """Return the canned answer, its think tags dropped."""
        self.messages = messages
        content = _words(self.generated)
        return {"choices": [{"message": {"content": content}}]}


@pytest.fixture(name="gguf")
def _gguf(monkeypatch):
    """Install a fake Qwen4 GGUF; return a factory taking its answer ids."""

    def install(generated, family="qwen4"):
        handler = SimpleNamespace(extra_template_arguments={})
        model = _FakeLlama(generated, handler)
        monkeypatch.setattr(loader, "model", model)
        monkeypatch.setattr(loader, "current_model_type", family)
        monkeypatch.setattr(loader, "current_format", "gguf-vision")
        return model

    return install


@pytest.mark.parametrize("family", ["qwen3.6", "qwen3.8", "qwen4"])
@pytest.mark.parametrize(
    "generated, think_mode, expected",
    [
        ([10, 11, _CLOSE, 20, 21], "auto", "a cat"),
        ([10, 11, _CLOSE, 20, 21], "show", "<think>plan it</think>a cat"),
        ([_CLOSE, 20, 21], "auto", "a cat"),
        # Cut off while still reasoning: there is no caption to keep.
        ([10, 11], "auto", ""),
    ],
)
def test_gguf_reasoning_is_split(
    gguf, family, generated, think_mode, expected
):
    """The reasoning never ends up in the caption."""
    gguf(generated, family)
    image = Image.new("RGB", (32, 32))
    text = captioner.generate_caption(image, "p", 0.0, -1, think_mode)
    assert text == expected


@pytest.mark.parametrize("family", ["qwen3.6", "qwen3.8", "qwen4"])
def test_gguf_thinking_switch_follows_the_mode(gguf, family):
    """``off`` goes through the template switch, and is not sticky."""
    model = gguf([20, 21], family)
    arguments = model.chat_handler.extra_template_arguments
    assert captioner.generate_text("p", think_mode="off") == "a cat"
    assert arguments == {"enable_thinking": False}
    assert [m["role"] for m in model.messages] == ["user"]
    captioner.generate_text("p", think_mode="auto")
    assert not arguments


def test_other_gguf_families_are_told_not_to_think(gguf, monkeypatch):
    """The other families keep the system message and an unread answer."""
    model = gguf([20, 21])
    monkeypatch.setattr(loader, "current_model_type", "qwen3")
    assert captioner.generate_text("p", think_mode="off") == "a cat"
    assert model.messages[0]["content"] == NO_REASONING_SYSTEM
    assert not model.chat_handler.extra_template_arguments


@pytest.mark.parametrize("family", ["qwen3.6", "qwen3.8", "qwen4"])
@pytest.mark.parametrize(
    "prompt, generated, expected",
    [
        ([5, _OPEN], [10, 11, _CLOSE, 20, 21], "a cat"),
        ([5, _OPEN], [10, 11], ""),
        # Thinking off closes the block in the prompt; a fine-tune's template
        # may not open one at all.
        ([5, _OPEN, _CLOSE], [20, 21], "a cat"),
        ([5], [20, 21], "a cat"),
    ],
)
def test_transformers_reasoning_is_split(
    monkeypatch, family, prompt, generated, expected
):
    """The transformers path reads the same boundary from the ids."""
    processor = SimpleNamespace(
        batch_decode=lambda batch, **_kwargs: [_words(ids) for ids in batch],
        tokenizer=SimpleNamespace(
            convert_tokens_to_ids=lambda _tags: [_OPEN, _CLOSE]
        ),
    )
    monkeypatch.setattr(loader, "processor", processor)
    monkeypatch.setattr(loader, "current_model_type", family)
    raw = captioner._decode_answer(
        torch.tensor(prompt + generated), torch.tensor(prompt)
    )
    assert captioner._finalize(raw, "auto") == expected


def test_qwen4_reads_a_clip_as_native_video(monkeypatch):
    """A clip goes to the native video path, not to still frames."""
    monkeypatch.setattr(loader, "current_model_type", "qwen4")
    monkeypatch.setattr(loader, "current_format", "transformers")
    monkeypatch.setattr(
        captioner, "_caption_video_native", lambda *_args: "native"
    )
    text = captioner.generate_captions_for_video("clip.mp4", "p", 0.0, -1)
    assert text == "native"
