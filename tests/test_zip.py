"""Tests for :mod:`src.zip` (deploy folder archiving)."""

import zipfile
from pathlib import Path

from src.zip import create_multi_zip_archive, create_zip_archive


def test_flat_archive_keeps_names_at_root(tmp_path):
    """A single folder zips its files at the archive root."""
    folder = tmp_path / "set"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"a")
    (folder / "a.txt").write_text("cap")
    archive = create_zip_archive(folder)
    with zipfile.ZipFile(archive) as zf:
        assert sorted(zf.namelist()) == ["a.png", "a.txt"]


def test_multi_archive_nests_each_folder(tmp_path):
    """Two folders zip under their own sub-paths in one archive."""
    main = tmp_path / "set"
    noaudio = tmp_path / "set_NOAUDIO"
    main.mkdir()
    noaudio.mkdir()
    (main / "a.png").write_bytes(b"a")
    (noaudio / "b.mp4").write_bytes(b"b")
    archive = create_multi_zip_archive(
        [("set", main), ("set_NOAUDIO", noaudio)]
    )
    with zipfile.ZipFile(archive) as zf:
        assert sorted(zf.namelist()) == [
            "set/a.png",
            "set_NOAUDIO/b.mp4",
        ]


def test_multi_archive_skips_missing_folder(tmp_path):
    """A folder that does not exist is quietly skipped."""
    main = tmp_path / "set"
    main.mkdir()
    (main / "a.png").write_bytes(b"a")
    archive = create_multi_zip_archive(
        [("set", main), ("set_NOAUDIO", tmp_path / "gone")]
    )
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == ["set/a.png"]
