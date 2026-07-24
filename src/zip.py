"""Dataset export: bundle the captioned media folder into a zip archive."""

import tempfile
import zipfile
from pathlib import Path

# Archive name; kept stable so the browser download is named predictably. It
# lives in the system temp dir (not the project root) to avoid polluting the
# working directory, and is overwritten on each export.
_ARCHIVE_NAME = "collection.zip"


def create_zip_archive(input_folder: str | Path) -> str:
    """Create a flat zip archive of every file in ``input_folder``.

    Non-recursive. Returns the path to the ``collection.zip`` in the temp dir.
    """
    return create_multi_zip_archive([(None, input_folder)])


def create_multi_zip_archive(folders) -> str:
    """Create one zip bundling several folders under optional sub-paths.

    ``folders`` is an iterable of ``(arcdir, folder)`` pairs: each folder's
    files are added at the archive root when ``arcdir`` is falsy, or nested
    under ``arcdir/`` otherwise (used to keep a split deploy's main and
    ``_NOAUDIO`` folders apart in the same archive). Missing folders are
    skipped. Returns the path to the ``collection.zip`` in the temp dir.
    """
    zip_path = Path(tempfile.gettempdir()) / _ARCHIVE_NAME
    with zipfile.ZipFile(zip_path, "w") as archive:
        for arcdir, folder in folders:
            folder = Path(folder)
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.is_file():
                    arcname = f"{arcdir}/{path.name}" if arcdir else path.name
                    archive.write(path, arcname=arcname)
    return str(zip_path)
