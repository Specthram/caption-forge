# Models

Every model runs locally, on your GPU. Nothing is sent anywhere.

## Where weights live

**Settings → Directories → Model directory**. If you already keep a folder of
vision models, point Caption Forge at it and it will find them. If you don't,
keep the default (`models/`) and download into it from the app.

Some models download themselves on first use (CLIP and BLIP for the
zero-reference caption score, the SigLIP grounding checkpoint, the index
models). A **Hugging Face token** can be set in **Settings → Model downloads**
for gated repositories.

## What runs where

| Job | Models |
| --- | --- |
| Captioning | Qwen2.5-VL, Qwen3-VL, Qwen3.6, Qwen3.8, Qwen4, Gemma 3, Gemma 4, JoyCaption, Mistral Small 3.2… |
| Caption review (judge) | Any of the above, chosen independently from the captioner |
| Quality scoring | MUSIQ, TOPIQ-NR, LAION-Aes (and Q-Align) |
| Similarity / diversity | DINOv2 ViT-S |
| Composition | Depth-Anything V2 Small |
| Semantic search & grounding | SigLIP 2 |
| Auto-tagging | WD14 EVA02-Large v3 |
| Watermark detection | OWLv2, or a YOLO `.pt` model |
| Watermark erasing | FLUX.2 Klein |

Watermark `.pt` models have their own folder: **Settings → Directories →
Watermark models directory (.pt)**.

## Model profiles

A **model profile** is a saved configuration of one model: where its weights
come from, how it is loaded, and how it reads a media. Profiles are what you
select when captioning or reviewing — you never re-enter parameters.

### Source and format

- **Hugging Face** repo, or a **local file**.
- **Weights format**: `safetensors` or `gguf`. GGUF quantisations need
  `llama-cpp-python` (offered by `install.bat`, `pip install llama-cpp-python`
  otherwise) and take an extra `mmproj` file for the vision tower. For a GGUF
  split in several files, keep them all in one folder and pick the first one
  (`…-00001-of-0000N.gguf`).
- **Type**: `caption` or `judge`, which is what the pickers filter on.

- **Run the repository's code** — `safetensors` only, off by default. Most
  architectures are built into the app; a few models ship their own Python
  files and refuse to load without them. Turning it on runs that code on your
  machine with your access rights, so do it only for an author you trust. It
  turns itself off when you point the profile at another model.

### Generation

- **Max new tokens** — the length ceiling of a caption.
- **Temperature**, **Top-p**, **Top-k** — the sampling. Top-k `0` means no
  top-k filtering; sampling only applies above temperature `0` (greedy).
- **Thinking** — `Off` suppresses reasoning, `Auto` strips it from the saved
  caption, `On` keeps it. Models with a reasoning mode are asked not to think
  through their chat template; the others (GGUF other than Qwen4, JoyCaption) are told so
  in a system message, and whatever still slips through is stripped.
- **Context (n_ctx)** — GGUF only, the context window the model is loaded
  with.

### Video sampling

This is the part that belongs to the *profile*, not to the prompt preset — so
a video-tuned model keeps its own settings whatever prompt you point at it:

| Field | Meaning |
| --- | --- |
| **Sample fps** | How many frames per second are pulled from the clip (0.5–25) |
| **Seconds sampled** | How much of the clip is read; on longer clips the frames spread evenly |
| **Frame res.** | The resolution each sampled frame is sent at (256–1024 px) |

The editor shows the resulting frame count and the cost live. If a GGUF
profile runs out of context, the fix is to sample fewer seconds, drop the fps,
or raise **Context (n_ctx)**.

## Qwen4

Qwen4-35B-A3B reads images and video. What to know before picking it:

- **Prefer GGUF.** The `safetensors` weights are loaded whole on the GPU, and
  the repositories hold about 68 GB (FP8) or 123 GB (BF16). In GGUF, a
  4-bit quantisation is about 35 GB, 11.5 GB of which is a lookup table
  llama.cpp can leave on disk.
- **Versions.** `transformers` 5.26 or later, and for GGUF a `llama-cpp-python`
  build that knows the architecture: the one `install.bat` offers, 0.4.10 or
  later. An existing install has to be updated.
- **Thinking.** It reasons before answering unless **Thinking** is `Off`. If
  captions come back empty, the reasoning used up **Max new tokens**: turn
  thinking off or raise the limit.
- **Run the repository's code** can stay off: Caption Forge uses the processor
  published by Hugging Face instead of the one shipped as code by Qwen.

## GGUF compute

**Settings → Compute (GGUF)** sets the **device** and the default **context
(n_ctx)** for GGUF models.
