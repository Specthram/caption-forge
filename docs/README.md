# Caption Forge — Documentation

The [main README](../README.md) gets you installed and running in a minute.
This folder explains everything else, one page per workspace.

## Getting set up

| Page | What it covers |
| --- | --- |
| [Installation](installation.md) | Prerequisites, `install.bat` internals, Linux setup, CUDA choice, GGUF, ffmpeg, updating |
| [Settings & System](settings.md) | Folders, model directory, Hugging Face token, defaults, maintenance and cleanup tools |
| [Models](models.md) | Which VLMs / taggers / scorers are supported, model profiles, where files live |

## The workspaces

| Page | Tab | What it covers |
| --- | --- | --- |
| [Libraries](libraries.md) | **Libraries** | Registering source folders, the index pipeline, quality scoring, duplicates, folder→tag rules |
| [Media](media.md) | **Media** | Browsing and filtering, the detail panel, crops, video aliases, watermark removal |
| [Tags](tags.md) | **Tags** | Categories, colors, WD14 auto-tagging, bulk edits, import |
| [Captioning](captioning.md) | **Caption** | Prompt presets, batch VLM generation, versions, search & replace, grounding, scoring, rule-based review |
| [Datasets](datasets.md) | **Datasets** | Building a dataset, media picking, crops and clips, target fps |
| [Balance](balance.md) | **Datasets → Balance** | Family tree, tag matching, the exposure solver, repeats, deficits |
| [Deploy](deploy.md) | **Deploy** | Deploy root, differential mirroring, resize, sidecars, kohya repeats, plan preview, export |

## Concepts worth reading first

- **Nothing is destructive.** Source files are never modified. Crops, video
  aliases and watermark erasures are stored as instructions plus derived
  files; the deploy folder is disposable and can be rebuilt at any time.
- **One SQLite database.** Everything — libraries, tags, captions, datasets,
  balance trees, deploy state — lives under `database/`. Media files are
  referenced in place, never copied into the app.
- **Local only.** Every model runs on your GPU. Nothing is sent anywhere.
