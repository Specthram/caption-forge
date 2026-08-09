# Installation

## Prerequisites

- **Python 3.11–3.14** (3.12 recommended)
- **Node.js 20+** — only to build the React front-end; `install.bat` does it
  for you on Windows
- **An NVIDIA GPU with CUDA** — 12.8 recommended, 12.6 and 12.4 also work.
  RTX 50-series requires 12.8
- **ffmpeg** (optional) — required for video editing, clip export and video
  deploys. It must be reachable from `PATH`

Caption Forge runs entirely on the local machine and serves its UI at
<http://127.0.0.1:7776>.

## Windows

Run `install.bat` once. It:

1. Picks a supported Python interpreter (3.11–3.14, preferring 3.12).
2. Auto-detects the best CUDA build for your GPU — the highest stable torch
   build at or below your driver's CUDA version — and offers a manual
   override if you want a different one.
3. Asks whether to add GGUF support (`llama-cpp-python`), needed only if you
   plan to run `.gguf` quantised models.
4. Creates the `venv`, installs the Python dependencies, and builds the web
   front-end.

Then use `run.bat` to launch — that is the command for every launch after the
first one. `run-dev.bat` starts the same server with the Vite dev server in
front of it, for front-end development.

## Linux

```bash
python3.12 -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
( cd web && npm ci && npm run build )   # needs Node.js 20+
python -m uvicorn server.main:app --host 127.0.0.1 --port 7776
```

Swap `cu128` for `cu126` or `cu124` if your driver is older. GGUF support is
optional here too:

```bash
pip install llama-cpp-python
```

## First launch

Open <http://127.0.0.1:7776>, then go to **Settings** and set the folders —
see [Settings & System](settings.md). The two that matter immediately:

- **Model directory** — if you already have a folder of vision models, point
  Caption Forge at it and it will find them. If you don't, keep the default
  and download models into it from the app.
- **Internal media directory** — where derived files (rendered crops,
  thumbnails, watermark backups) are written.

From there, [add a library](libraries.md) and index it.

## Updating

Pull the repository, then re-run `install.bat` on Windows (it is idempotent and
will only install what changed). On Linux, re-run `pip install -r
requirements.txt` and rebuild the front-end with `npm ci && npm run build`.

The database schema migrates itself on startup; the `database/` folder is not
touched by an update.

## Where things are stored

| Path | Contents |
| --- | --- |
| `database/` | The single SQLite database — everything the app knows |
| `models/` | Default model directory (overridable in Settings) |
| `storage/` | Derived files: thumbnails, rendered crops, watermark backups |
| `cache/` | Transient caches, safe to delete |

Media files themselves are **never** copied into the app — they stay where
they are and are referenced by path.
