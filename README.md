# Caption Forge

**Caption Forge is an app to organize your image & video libraries and
caption them end-to-end with AI assistance.** It scores the visual quality of
your media, helps you generate and refine captions, and ships a
training-ready dataset — all on your own GPU, nothing leaves the machine.

React + FastAPI desktop-style UI, served at <http://127.0.0.1:7776>.

## Typical workflow

1. **Add a library** — register a source folder (or uploads)
2. **Index it** some automatic processing with the image to evaluate quality, apply tags. the tags allow you tu quickly find your images in your collection, and be transformed if needed into caption.
3. **Browse** browse your images, remove watermarks..
3. **Build a dataset** — select the images you want, with built in tools to choose the best for your needs. crop your images, crop your videos, change fps, select segments.
4. **Caption** — write captions by hand or **generate** them with a local VLM. caption-forge is compatible with most top
 of the notch local models like Qwen 3.6 or Gemma 4.
6. **Deploy** — mirror the finished dataset straight into your training folder,
   resized on the way out (videos too, never upscaled) and only rewriting what
   changed.

## Key features

- **Quality & diversity** — MUSIQ / TOPIQ / LAION-Aes / Q-Align scoring, a
  DINOv2 diversity map, near-duplicate detection, and a 0-100 dataset estimated
  **Quality report**.
- **Captioning** — batch VLM generation (Qwen2.5-VL, Qwen3-VL, Qwen3.6, Gemma 3,
  Gemma 4, JoyCaption, Mistral Small 3.2…), per-media versions with autosave,
  integrity review, SigLIP 2
  grounding, zero-reference caption scoring, and a dataset-wide **search &
  replace** that previews how many captions a term hits before rewriting them
  (each edit lands as a new revision, so it stays reversible).
- **One preset, two prompts** — every prompt preset carries an image prompt
  and a video prompt, and each file is routed to the right one at run time
  (photos → image prompt, clips and video aliases → video prompt). How a clip
  is sampled (fps, seconds, frame resolution) belongs to the model profile,
  so a video-tuned model keeps its own settings.
- **Rule-based review** — a **Review** sub-tab where a judge model (chosen
  independently from the captioner) checks each caption against plain-language
  rules attached to the **prompt preset** the captions were written with —
  they state what that prompt asked for, so they follow it across every
  dataset it captions (deterministic, text-only, or vision). Vision rules read
  images *and* videos — a clip is judged on frames sampled the way the judge
  profile reads one, a video alias inside its own in/out points. Every proposed
  fix is human-validated in a keyboard-driven wizard — nothing is applied
  silently.
- **Caption balance** — a **Balance** sub-tab where you define word groups
  (framing, lighting, anything you want to dose: `portrait`, `full-body`,
  `medium-shot`…) and watch how the dataset spreads across them on a live
  donut. A word matches as a substring of the caption *or* as an exact tag,
  case-insensitively, so one group can hold several spellings. Media matching
  two groups land in a **mixed** slice flagged as an anomaly, media matching
  none in a "no match" slice; clicking a slice filters the grid to it. The
  word set is saved with the dataset, and every count follows caption and tag
  edits with no refresh.
- **Tagging** — WD14 auto-tagger, colored tags in categories, and
  folder→tag mapping rules on import. you can import tags. A crop starts with
  a copy of its parent's tags and owns them from then on — edit them for that
  framing only; they are deleted with the crop.
- **Media & dataset browsing** — filter either grid by type (all / images /
  videos), link a media to any dataset straight from its detail panel with a
  quick-filter list, and toggle a media's 👁 to exclude it from deploy (greyed
  in the grid, kept in the dataset). Every video thumbnail carries a
  `▶ duration` badge, and all three grids (Caption, Datasets → Media, Media)
  sort by length — longest or shortest first, images always last. A video
  alias ranks by its own segment, not by the take it was cut from. Durations
  are read by the Libraries **Index** action, so a never-indexed video shows
  no badge and sorts last.
- **Non-destructive editing** — virtual crops, **video aliases** and AI
  watermark removal (OWLv2 / YOLO detect, FLUX.2 Klein for erase); the original
  files are never touched except if you want to override them explicitly.
- **Video aliases** — cut a training clip out of a long video without writing a
  file: an editor with a full-length overview, a wheel-zoomable timeline, frame
  stepping and precision crop, snapping the segment to the frame counts a
  trainer accepts (`4n+1` for Wan at 16 fps, `8n+1` for LTX at 24 fps). The
  segment is a captionable sample of its own — the VLM reads frames from inside
  it — and ffmpeg trims, crops and scales it into the deploy folder at deploy
  time (480 short side for Wan, 512 for LTX). A **Target fps — all videos** bar
  above the Caption grid puts every video of the dataset on one profile at
  once, instead of setting the rate clip by clip.
- **Deploy** — Copy your dataset in your training tool, export it as zip. An
  optional per-dataset toggle splits silent videos into a `<name>_NOAUDIO`
  sibling folder (both folders ride along in the .zip).

Everything is stored in a single SQLite database under `database/`; media
files are referenced in place, never duplicated.

## Prerequisites

- Python 3.11–3.14 (3.12 recommended)
- Node.js 20+ (for the React front-end; `install.bat` builds it)
- An NVIDIA GPU with CUDA (12.8 recommended; 12.6 and 12.4 also work —
  RTX 50-series requires 12.8)
- ffmpeg (facultative) for video editing, it needs to be set in `PATH`

## Installation

### Windows

Run `install.bat` once. It picks a supported Python (3.11–3.14, preferring
3.12), auto-detects the best CUDA build for your GPU — the highest stable
torch build at or below your driver's CUDA version, with a manual override
offered — and asks whether to add GGUF support (`llama-cpp-python`, for
`.gguf` models). It creates the `venv` and installs everything. Then run
`run.bat` to launch — and for every launch after.

### Linux

```bash
python3.12 -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
( cd web && npm ci && npm run build )   # needs Node.js 20+
python -m uvicorn server.main:app --host 127.0.0.1 --port 7776
```

## Settings

Go in settings and set the folders.
If you have a folder with vision models already available just set the folder.
If you don't have one juste use the default and download inside default models folder.

Authors's notes :

If you are interested in some new features, let me know in issues.

<img width="1740" height="846" alt="1" src="https://github.com/user-attachments/assets/4b9b456f-cc03-47ea-996e-9d904f51a936" />
<img width="1745" height="846" alt="2" src="https://github.com/user-attachments/assets/baaf845d-2dd3-4ed7-a819-b454bbd5b4b7" />
<img width="1742" height="910" alt="3" src="https://github.com/user-attachments/assets/1bb24b71-7902-4d4c-aea9-370eaa7b6638" />
<img width="1113" height="767" alt="4" src="https://github.com/user-attachments/assets/33eb16db-6237-4ce3-86b4-40dd365aebc5" />
<img width="1741" height="1246" alt="5" src="https://github.com/user-attachments/assets/211ea8cf-f925-4cec-ae6d-3ab22b39a5f5" />

