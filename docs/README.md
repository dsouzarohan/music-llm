# docs

Index of everything under `docs/`. Start with the plan for the track you're working on.

## Planning

| File | What it holds |
|---|---|
| [CONTEXT.md](CONTEXT.md) | Handoff note: what's merged, what's next on each track, what lives outside git, new-machine setup |
| [PLAN.md](PLAN.md) | ML track: the story in progress, broken into tasks with acceptance criteria |
| [PLAN-systems.md](PLAN-systems.md) | Systems track (inference, kernels, serving): the story in progress, same format |
| [ROADMAP.md](ROADMAP.md) | Long-term phases of both tracks, their goals, exit criteria and cross-track dependencies |
| [known-issues.md](known-issues.md) | Numbered bugs and gaps with file:line. Tasks in either plan refer to them by number. |

## Architecture

How the system works today. Update these when the code changes.

| File | What it holds |
|---|---|
| [architecture/model-and-training.md](architecture/model-and-training.md) | Model structure, relative attention, the parameter-count formula, training loop, checkpoints, inference, change history |
| [architecture/data-pipeline.md](architecture/data-pipeline.md) | Extraction, tokenization, augmentation, splits, datasets, corpus sizes, how to rebuild the data |
| [../src/data_prep/README.md](../src/data_prep/README.md) | Data prep module: fetch and manifest steps, every manifest column explained, failure handling |
| [data/gigamidi.md](data/gigamidi.md) | GigaMIDI v2.0.0: fetching it, schema, counts, fill rates, instruments, sizes (Phase 3 source) |
| [architecture/scaling.md](architecture/scaling.md) | Current model size, run history, the parameters-vs-data analysis |

## Guides

| File | What it holds |
|---|---|
| [lightning.md](lightning.md) | Training on a Lightning.ai Studio with `scripts/lightning.sh` |
| [colab.md](colab.md) | Running training on Colab GPUs with the `colab` CLI (not yet tested end to end) |

## Research and history

| File | What it holds |
|---|---|
| [references.md](references.md) | Papers, datasets, repos and docs the project uses or plans to use |
| [research/inference-engineering.md](research/inference-engineering.md) | Inference/GPU/systems topics mapped onto this codebase: model numbers, status by area, learning clusters, reading list (Dec 2026) |
| [journal/](journal/README.md) | Dated project log from Apr 2025 onward (migrated from Notion) |
| [learnings/](learnings/README.md) | Plain-language notes on concepts met along the way (RoPE, KV cache, MIDI), one file each |

The long-form research write-up "Scaling music-llm" (Oct 2026) is a private artifact:
https://claude.ai/artifact/2DwzEbqu9RBaqa1uVAorge. `ROADMAP.md` is its in-repo summary.
