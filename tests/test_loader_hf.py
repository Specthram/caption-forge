"""Loader: Hugging Face download plumbing and cancel propagation.

No weights are ever fetched — the hub metadata and download callbacks are
monkeypatched, so these cover the orchestration (quant pick, byte
accounting, cooperative cancel) without touching the network.
"""

import json
import sys
from pathlib import Path

import pytest
from transformers import dynamic_module_utils

from src import loader


class TestPickGguf:
    """Choosing the preferred quant from a repo's gguf files."""

    def test_prefers_q4_k_m(self):
        """Q4_K_M wins over other quants when present."""
        names = ["m-Q8_0.gguf", "m-Q4_K_M.gguf", "m-Q5_K_M.gguf"]
        assert loader._pick_gguf(names) == "m-Q4_K_M.gguf"

    def test_falls_back_to_sorted_first(self):
        """With no preferred quant, the alphabetically first file is used."""
        assert loader._pick_gguf(["b.gguf", "a.gguf"]) == "a.gguf"


class TestByteAccounting:
    """The progress callbacks accumulate bytes against the repo total."""

    def test_report_accumulates_to_total(self, monkeypatch):
        """on_step sums increments and forwards done/total/label."""
        monkeypatch.setattr(loader, "_hf_sizes", lambda repo: {"a": 100})
        seen = []
        on_step, total = loader._hf_report(
            lambda done, tot, label: seen.append((done, tot, label)), "o/r"
        )
        assert total == 100
        on_step(30)
        on_step(70)
        assert seen[-1] == (100, 100, "downloading o/r")

    def test_report_without_sink_is_noop(self):
        """A None sink yields a callback that neither reports nor raises."""
        on_step, total = loader._hf_report(None, "o/r")
        on_step(5)
        assert total == 0

    def test_gguf_report_sums_chosen_files(self, monkeypatch):
        """Only the picked weight + mmproj sizes count toward the total."""
        monkeypatch.setattr(
            loader,
            "_hf_sizes",
            lambda repo: {"w.gguf": 40, "mmproj.gguf": 10, "other.gguf": 999},
        )
        seen = []
        on_step = loader._hf_gguf_report(
            lambda done, tot, label: seen.append((done, tot)),
            "o/r",
            ["w.gguf", "mmproj.gguf"],
        )
        on_step(25)
        assert seen[-1] == (25, 50)


class TestHfLoadFlow:
    """The download+load generator's terminal states."""

    def test_cancel_propagates(self, monkeypatch):
        """A JobStopped raised through the download reaches the caller."""

        class JobStopped(Exception):
            """Named to match the loader's by-name re-raise."""

        def boom(*_args, **_kwargs):
            raise JobStopped()

        monkeypatch.setattr(loader, "_load_hf_safetensors", boom)
        cfg = {"source": "hf", "repo": "o/r", "format": "safetensors"}
        with pytest.raises(JobStopped):
            list(loader._load_hf_model(cfg, "safetensors", "qwen3", None))

    def test_error_surfaces_as_status(self, monkeypatch):
        """A plain failure ends the generator with an error status line."""

        def boom(*_args, **_kwargs):
            raise RuntimeError("nope")

        monkeypatch.setattr(loader, "_load_hf_safetensors", boom)
        cfg = {"source": "hf", "repo": "o/r", "format": "safetensors"}
        statuses = [
            status
            for status, _loaded in loader._load_hf_model(
                cfg, "safetensors", "qwen3", None
            )
        ]
        assert any("Error" in status for status in statuses)
        assert loader.loaded_name is None


class TestRemoteCode:
    """A repo's own Python files run only with the user's consent.

    Goes through the real transformers loading path, on a fake repo whose
    code drops a marker file as soon as it is imported.
    """

    @pytest.fixture(name="marker")
    def _marker(self, monkeypatch, tmp_path):
        """Serve a repo with custom code; return the file its code writes."""
        repo = tmp_path / "repo"
        repo.mkdir()
        marker = tmp_path / "executed"
        (repo / "custom.py").write_text(
            f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8"
        )
        auto_map = {
            "AutoConfig": "custom.Config",
            "AutoProcessor": "custom.Processor",
            "AutoModelForImageTextToText": "custom.Model",
        }
        config = {"model_type": "never_heard_of_it", "auto_map": auto_map}
        for name in ("config.json", "processor_config.json"):
            (repo / name).write_text(json.dumps(config), encoding="utf-8")
        monkeypatch.setattr(
            loader, "snapshot_download", lambda **_kwargs: str(repo)
        )
        monkeypatch.setattr(loader, "_resolve_device", lambda: "cpu")
        monkeypatch.setattr(
            dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules")
        )
        monkeypatch.setattr(sys, "path", list(sys.path))
        return marker

    @staticmethod
    def _load(**over) -> str:
        """Load the fake repo; return the last status line."""
        cfg = {
            "source": "hf",
            "repo": "o/r",
            "format": "safetensors",
            "type": "text",
            **over,
        }
        return list(loader.load_model(cfg))[-1][0]

    def test_refused_by_default(self, marker):
        """Nothing runs, and the message names the switch to turn on."""
        status = self._load()
        assert not marker.exists()
        assert "Run the repository's code" in status

    def test_runs_with_consent(self, marker):
        """The switch reaches transformers, which imports the code."""
        self._load(trust_remote_code=True)
        assert marker.exists()


class TestQwen4Download:
    """A split GGUF is fetched whole; the processor needs no remote code."""

    _REPO = {
        "MTP/mtp-Qwen4-35B-A3B-Q4_K_M.gguf": 1,
        "Q4_K_M/Qwen4-Q4_K_M-00002-of-00002.gguf": 20,
        "Q4_K_M/Qwen4-Q4_K_M-00001-of-00002.gguf": 10,
        "mmproj-BF16.gguf": 5,
    }

    def test_every_shard_is_downloaded(self, monkeypatch):
        """The first shard is loaded, with all the others next to it."""
        fetched, loaded = [], []

        def download(filename, **_kwargs):
            fetched.append(filename)
            return f"/cache/{filename}"

        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
        monkeypatch.setattr(loader, "_hf_sizes", lambda _repo: self._REPO)
        monkeypatch.setattr(
            loader,
            "_load_gguf_vision",
            lambda weights, mmproj, *_args, **_kwargs: loaded.append(
                (weights.name, mmproj.name)
            ),
        )
        loader._load_hf_gguf("o/r", "qwen4")
        assert fetched == [
            "Q4_K_M/Qwen4-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/Qwen4-Q4_K_M-00002-of-00002.gguf",
            "mmproj-BF16.gguf",
        ]
        assert loaded == [
            ("Qwen4-Q4_K_M-00001-of-00002.gguf", "mmproj-BF16.gguf")
        ]

    def test_processor_repo_is_fetched_once(self, monkeypatch, tmp_path):
        """Its files are downloaded when missing, then read from disk."""
        calls = []

        def snapshot(repo_id, local_dir, **_kwargs):
            calls.append(repo_id)
            for name in loader._PROCESSOR_FILES:
                (Path(local_dir) / name).write_text("{}", encoding="utf-8")

        monkeypatch.setattr(loader, "snapshot_download", snapshot)
        monkeypatch.setattr(
            loader.hf_assets, "hf_config_dir", lambda _repo: tmp_path / "p"
        )
        for _ in range(2):
            source = loader._processor_source("qwen4", "model")
            assert source == str(tmp_path / "p")
        assert calls == ["huggingface/Qwen4-35B-A3B-processor"]
        assert loader._processor_source("qwen3", "model") == "model"
