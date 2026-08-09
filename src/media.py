"""Media file helpers: extension sets, discovery and sidecar caption reads.

Used by the scanner (folder ingestion), the sidecar caption import and the
video/image dispatch throughout the UI.
"""

import os
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def get_media_files(
    input_dir: Path, recursive: bool = False, skip_folder=None
) -> list[str]:
    """Return the sorted media file paths found in ``input_dir``.

    ``recursive`` descends into sub-folders; false (default) lists only the
    directory's own files.

    ``skip_folder`` is called with a folder's ``/``-joined path relative to
    ``input_dir`` and prunes the whole sub-tree when it returns true. A
    scanner that would discard those files anyway (an ``exclude`` folder rule,
    see :mod:`src.folder_rules`) passes it so the walk never enters them: an
    excluded folder can hold more files than the library itself, and listing
    them only to drop them one by one is the cost of the whole scan.
    """
    input_dir = Path(input_dir)
    if not recursive:
        return sorted(
            str(input_dir / name)
            for name in os.listdir(input_dir)
            if Path(name).suffix.lower() in MEDIA_EXTENSIONS
        )
    files = []
    for dirpath, dirnames, filenames in os.walk(input_dir):
        here = _relative_folder(dirpath, input_dir)
        if skip_folder is not None:
            # In-place, so os.walk itself never descends into them.
            dirnames[:] = [
                name
                for name in dirnames
                if not skip_folder(f"{here}/{name}" if here else name)
            ]
        files.extend(
            os.path.join(dirpath, name)
            for name in filenames
            if Path(name).suffix.lower() in MEDIA_EXTENSIONS
        )
    return sorted(files)


def _relative_folder(dir_path, root) -> str:
    """Return a folder's ``/``-joined path relative to ``root`` (``""``)."""
    relative = Path(dir_path).relative_to(Path(root))
    return "/".join(part for part in relative.parts if part not in (".", ""))


def is_video_file(path: str) -> bool:
    """Return whether ``path`` has a recognized video extension."""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def caption_path(media_path: str, ext: str = "txt") -> Path:
    """Return the caption file path for a media and a given extension.

    Uses ``with_name`` (not ``with_suffix``) so media names containing dots
    keep their full stem, e.g. ``a.b.png`` -> ``a.b.txt`` rather than
    ``a.txt``.
    """
    path = Path(media_path)
    ext = str(ext).lstrip(".")
    return path.with_name(f"{path.stem}.{ext}")


def read_caption(media_path: str, ext: str = "txt") -> str:
    """Return the caption text for a media, or "" if no caption file exists.

    Used by the Libraries tab's sidecar caption import (see
    :func:`src.sqlite_store.scan_library`).
    """
    cap = caption_path(media_path, ext)
    if cap.exists():
        return cap.read_text(encoding="utf-8").strip()
    return ""
