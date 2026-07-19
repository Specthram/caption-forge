"""Resolve the best CUDA build tags for the current machine.

Detect the machine's maximum supported CUDA version from ``nvidia-smi`` and
print, on a single space-separated line, the highest CUDA build tag that fits
under that ceiling for each component, resolved independently::

    <torch_tag> <llama_tag>

``<torch_tag>`` is the highest *stable* PyTorch Windows build for the running
interpreter (preview-only CUDA tags are skipped). ``<llama_tag>`` is the
highest JamePeng ``llama-cpp-python`` release tag, or ``-`` when GGUF support
is not requested (``--gguf`` absent) or no release matches. Both tokens look
like ``cu130``.

Exits non-zero (message on stderr) when the CUDA ceiling or the PyTorch tag
cannot be determined, so the installer can fall back to a manual choice.

Usage:
======
    py -3.12 tools/resolve_cuda.py [--gguf]

The interpreter running this script fixes the CPython ABI the PyTorch wheel
must match, so the installer must invoke it with the same ``py -3.x`` it uses
for the venv.
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

TORCH_INDEX_URL = "https://download.pytorch.org/whl/torch/"
LLAMA_RELEASES_URL = (
    "https://api.github.com/repos/JamePeng/llama-cpp-python"
    "/releases?per_page=100"
)
PLATFORM_TAG = "win_amd64"
# CPython ABI tag of the running interpreter, e.g. cp311 / cp312 / cp314.
PYTHON_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"


def _cuda_ceiling() -> int | None:
    """Return the machine's max CUDA version as an int (e.g. 131), or None.

    The value is read from the ``CUDA Version: X.Y`` field of ``nvidia-smi``
    and encoded as ``major * 10 + minor`` to match the ``cuXYZ`` build tags
    (so ``13.1`` becomes ``131`` and ``12.8`` becomes ``128``).
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", proc.stdout)
    if match is None:
        return None
    return int(match.group(1)) * 10 + int(match.group(2))


def _fetch(url: str) -> str:
    """Return the decoded body of a GET request to ``url``."""
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def _torch_versions() -> dict:
    """Return ``{cuda_num: set(version_tuple)}`` for stable Windows wheels.

    Only wheels matching the running interpreter's ABI tag and the
    ``win_amd64`` platform are considered. ``cuda_num`` is the integer form of
    the ``cuXYZ`` tag (``cu130`` -> ``130``); each version tuple is the parsed
    ``x.y.z`` release, so callers can tell a stable line from a preview one.
    """
    body = _fetch(TORCH_INDEX_URL)
    pattern = re.compile(
        r"torch-(\d+(?:\.\d+)*)%2Bcu(\d+)-"
        + re.escape(PYTHON_TAG)
        + r"-[^\"']*"
        + re.escape(PLATFORM_TAG)
        + r"\.whl"
    )
    tags: dict = {}
    for version, cuda in pattern.findall(body):
        cuda_num = int(cuda)
        parts = tuple(int(part) for part in version.split("."))
        tags.setdefault(cuda_num, set()).add(parts)
    return tags


def _best_torch(ceiling: int) -> int | None:
    """Return the highest stable torch CUDA tag at or below ``ceiling``.

    A CUDA tag is treated as *preview-only* -- and skipped -- when its newest
    torch version is higher than ``stable_max``, the highest version shared by
    at least two CUDA tags (i.e. part of a real cross-build release rather than
    a single bleeding-edge channel).
    """
    tags = _torch_versions()
    if not tags:
        return None

    shared: dict = {}
    for versions in tags.values():
        for version in versions:
            shared[version] = shared.get(version, 0) + 1
    cross_build = [ver for ver, count in shared.items() if count >= 2]
    stable_max = max(cross_build) if cross_build else max(shared)

    candidates = [
        cuda_num
        for cuda_num, versions in tags.items()
        if cuda_num <= ceiling and max(versions) <= stable_max
    ]
    return max(candidates) if candidates else None


def _best_llama(ceiling: int) -> int | None:
    """Return the highest JamePeng CUDA tag at or below ``ceiling``, or None.

    Release tags look like ``v0.3.43-cu128-win-20260717``; only the CUDA part
    is needed here since the exact wheel is fetched later by
    ``resolve_llama_wheel.py``.
    """
    try:
        releases = json.loads(_fetch(LLAMA_RELEASES_URL))
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return None
    cuda_tags = {
        int(match.group(1))
        for release in releases
        for match in [
            re.search(r"-cu(\d+)-win-", release.get("tag_name", "").lower())
        ]
        if match is not None
    }
    candidates = [tag for tag in cuda_tags if tag <= ceiling]
    return max(candidates) if candidates else None


def main() -> int:
    """Detect the ceiling, resolve the tags and print the result line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf",
        action="store_true",
        help="Also resolve a llama-cpp (GGUF) CUDA tag.",
    )
    args = parser.parse_args()

    ceiling = _cuda_ceiling()
    if ceiling is None:
        print(
            "Could not read the CUDA version from nvidia-smi.",
            file=sys.stderr,
        )
        return 1

    try:
        torch_num = _best_torch(ceiling)
    except (urllib.error.URLError, OSError) as exc:
        print(f"Failed to query the PyTorch index: {exc}", file=sys.stderr)
        return 2
    if torch_num is None:
        print(
            f"No stable torch CUDA build found at or below cu{ceiling}.",
            file=sys.stderr,
        )
        return 1

    llama_num = _best_llama(ceiling) if args.gguf else None
    llama_tag = f"cu{llama_num}" if llama_num is not None else "-"
    print(f"cu{torch_num} {llama_tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
