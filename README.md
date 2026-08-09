# Caption Forge

**Organize your image & video libraries and caption them end-to-end with AI
assistance.** Caption Forge scores the visual quality of your media, helps you
generate and refine captions, balances what the dataset actually teaches, and
mirrors a training-ready folder — all on your own GPU, nothing leaves the
machine.

React + FastAPI desktop-style UI, served at <http://127.0.0.1:7776>.

<img width="1740" height="846" alt="1" src="https://github.com/user-attachments/assets/4b9b456f-cc03-47ea-996e-9d904f51a936" />
<img width="1745" height="846" alt="2" src="https://github.com/user-attachments/assets/baaf845d-2dd3-4ed7-a819-b454bbd5b4b7" />
<img width="1742" height="910" alt="3" src="https://github.com/user-attachments/assets/1bb24b71-7902-4d4c-aea9-370eaa7b6638" />
<img width="1113" height="767" alt="4" src="https://github.com/user-attachments/assets/33eb16db-6237-4ce3-86b4-40dd365aebc5" />
<img width="1741" height="1246" alt="5" src="https://github.com/user-attachments/assets/211ea8cf-f925-4cec-ae6d-3ab22b39a5f5" />

## Requirements

- Python 3.11–3.14 (3.12 recommended)
- Node.js 20+ — `install.bat` uses it to build the front-end
- An NVIDIA GPU with CUDA 12.8 (12.6 / 12.4 also work; RTX 50-series needs 12.8)
- ffmpeg on `PATH` — optional, required for video

## Install

**Windows** — run `install.bat` once, then `run.bat` to launch (every time).

**Linux**

```bash
python3.12 -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
( cd web && npm ci && npm run build )
python -m uvicorn server.main:app --host 127.0.0.1 --port 7776
```

## First run

Open <http://127.0.0.1:7776>, go to **Settings** and set the folders. If you
already have a folder of vision models, point **Model directory** at it —
otherwise keep the default and download into it from the app.

Then:

1. **Libraries** — register a source folder, and **Index** it (thumbnails,
   quality scores, embeddings, auto-tags).
2. **Datasets** — pick the media you want, with tools for quality, diversity
   and duplicates. Crop images, cut video clips, set fps.
3. **Caption** — write captions by hand or generate them with a local VLM,
   then review them against your own rules.
4. **Datasets → Balance** — describe the dataset as a tree of tag families,
   give each a target, and let the solver work out how often every media has
   to be shown.
5. **Deploy** — add the finished dataset to the deploy list and sync it into
   your training folder: resized on the way out, repeats materialised as
   kohya folders or flat copies, only rewriting what changed.

Everything lives in one SQLite database under `database/`. Your media files are
referenced in place — never copied, never modified.

## Documentation

Full documentation is in **[docs/](docs/README.md)**:
[Installation](docs/installation.md) ·
[Settings & System](docs/settings.md) ·
[Models](docs/models.md) ·
[Libraries](docs/libraries.md) ·
[Media](docs/media.md) ·
[Tags](docs/tags.md) ·
[Captioning](docs/captioning.md) ·
[Datasets](docs/datasets.md) ·
[Balance](docs/balance.md) ·
[Deploy](docs/deploy.md)

---

Interested in a feature that isn't there? Open an issue.
