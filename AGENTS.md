# AGENTS.md

Guide for coding agents working in this repo. Read this first. Then read `docs/CONTEXT.md` for
where each track stands, the plan for the track you're working on (`docs/PLAN.md` or
`docs/PLAN-systems.md`, see below), and `docs/README.md` for the full docs index.

## What this is

A decoder-only **music transformer**: a language model whose language is music. It generates
guitar MIDI. The pipeline has four stages:

1. Extract the guitar tracks from the Lakh MIDI Clean dataset.
2. Tokenize them with miditok REMI + BPE.
3. Train a GPT-style model with Huang-style relative attention.
4. Sample tokens and decode them back to MIDI.

This is a learning project. When making a change, explain the mechanics behind it and keep
diffs readable.

## How work is organised

- **`docs/ROADMAP.md`** holds the long-term phases, one workstream each, in two tracks that
  move forward side by side:
  - the **ML track** (phases 1–6: data, tokenizer, training, SFT, RL), mostly on the Lightning
    Studio;
  - the **systems track** (phase 7: inference engineering, kernels, serving), mostly on the
    local RTX 5070 Ti.

  The owner switches between them: a few tasks on one, then the other, keeping both moving in
  roadmap order. The roadmap names the few points where one track waits on the other.
- **Each track has one plan file**: `docs/PLAN.md` for the ML track, `docs/PLAN-systems.md` for
  the systems track. Each holds that track's story in progress, written as numbered tasks.
  Work in the plan for the track you were asked about; don't edit the other track's plan.
  - Work tasks in order unless the plan says otherwise.
  - Tick the acceptance criteria as they're met.
  - Set the task's status when it's done.
  - When a story is done, the next story of the same track becomes the new plan file.
  - **One plan ships as one PR**, so each track has at most one open story branch. Commit task
    by task on one branch, keep the PR open until the whole story is done (including any cloud
    run whose results the plan records), then squash-merge. The PR title is the squash commit,
    so write it as a Conventional Commit. `master` only accepts squash merges, and the `verify`
    check must pass.
  - Size tasks so a story has a handful of them, not dozens. Group related work into one task,
    and keep check-ins with the owner to real decisions: the owner wants to move fast.
- **`docs/known-issues.md`** lists bugs with file:line. Tasks reference issues by number.
  When you fix one, mark it fixed there.
- **`docs/learnings/`** holds plain-language notes on concepts, one file per concept, indexed in
  its README. After explaining a concept in depth, offer to add or update a note (style in its
  README).
- **`docs/journal/`** is the dated project log, one file per entry. Add an entry when a session
  produces results worth remembering, such as a training run, a finding or a decision.
  Write it in a relaxed, non-technical tone, but always cover testing, architecture, training
  and inference numbers: see `docs/journal/AGENTS.md`.

## Harness principles

- **Agent-agnostic.** Everything another agent would need to reuse lives in the repo, not in
  agent-specific hidden folders (`.claude/`, `.codex/`, `.cursor/`). That includes docs,
  scripts and, later, skills, which will go in a top-level `skills/` folder.
- **Script-driven.** Routine actions are scripts under `scripts/`: setup, verification, smoke
  training, data reports. Agents run the scripts instead of retyping commands.
  `scripts/verify.sh` is the gate: run it before calling any code change done. CI runs the
  same script on every PR.
- **Rules live in the repo, not in agent memory.** If your tool keeps its own memory, use it
  only for session state, such as where the current story stands. Conventions, rules and
  environment facts go into these docs, where every agent sees them.
- **Don't over-engineer the harness.** Add skills, agent personas or new tooling when the owner
  asks for them, not ahead of time.
- **Docs follow code.** If a change makes a doc wrong (architecture, data pipeline, commands
  in this file), update the doc in the same change.

## Environment (uv, not conda)

```bash
uv sync                      # creates .venv from pyproject.toml + uv.lock (Python 3.12)
uv run python -m src.utils.train --help
uv run jupyter lab           # playground notebooks (dev group, installed by default)
```

- Use `uv add <pkg>` or `uv add --dev <pkg>` for dependencies, never `pip install`.
- `miditok` is pinned exactly (`==3.0.5.post1`), because the saved `tokenizer.json` format
  and the `augment_dataset` API are tied to it.
- The old conda env `music-llm` is legacy. Don't use it or update it.

## Layout

```
src/model/model.py                        MusicTransformer, Attention (Huang or RoPE), block switches
src/utils/train.py                        training entry point: parse_args() + train(args)
src/utils/checkpoint.py                   save_checkpoint / load_checkpoint (one schema)
src/utils/config.py                       TOML run spec -> argparse defaults
src/utils/metrics.py                      FLOPs/token, GPU peak FLOPs, MFU
src/utils/hyperparameters.py              default hparams (CLI defaults for train.py)
configs/*.toml                            run specs (smoke, colab-186m-jan2026, ablation-30m-*, t6-*)
src/data_prep/fetch.py                    GigaMIDI download at a pinned revision + verification
src/data_prep/manifest.py                 GigaMIDI -> per-track manifest (symusic in isolated workers, resumable)
src/data_prep/report.py                   manifest -> data report (statuses, instruments, dedup, token estimate)
src/data_prep/README.md                   data prep steps and what every manifest column means
src/utils/midi_extractor.py               Lakh MIDI -> per-guitar-track .mid (music21)
src/utils/tokenizer.py                    split -> augment -> train BPE -> tokenize to JSON
src/utils/data/random_guitar_seq_dataset.py   default dataset: random windows
src/utils/data/guitar_dataset.py          sliding-window dataset (--use_guitar_ds)
playground/*.ipynb                        exploration + inference (model_run.ipynb, gigamidi.ipynb)
tests/                                    pytest suite; tests/synthetic.py writes a fake token corpus
scripts/setup.sh                          uv sync --locked
scripts/verify.sh                         the gate: pytest, including an end-to-end smoke train
scripts/train.sh                          train from a config: scripts/train.sh <config.toml> [flags]
scripts/smoke-train.sh                    configs/smoke.toml on a synthetic corpus
scripts/colab.sh                          Colab session over SSH: new/setup/train/queue/logs/status/fetch/pull/ssh/stop
scripts/fetch-gigamidi.sh                 download + verify GigaMIDI v2.0.0 into data/raw/gigamidi/ (resumable)
scripts/build-manifest.sh                 per-track manifest into data/manifest/gigamidi-v2.0.0/ (resumable)
scripts/build-corpus.sh                   rebuild the corpus from data/music: extract (parallel) -> tokenize (destructive)
scripts/lightning.sh                      Lightning Studio over SSH: start/switch/setup/build/push/train/queue/logs/status/fetch/ssh/stop
scripts/sync-runs.sh                      copy run and log folders to Drive every N s while a job runs
scripts/queue.sh                          run a queue file (configs/queues/*.txt): python -m commands in order
.github/workflows/verify.yml              CI: setup.sh + verify.sh on ubuntu
scripts/data-report.sh                    data report over the manifest: Markdown + JSON (docs/data/report-v0.md)
docs/                                     plan, roadmap, architecture, journal; see docs/README.md
data/                                     gitignored, see "Data" below
```

## Commands

Run everything **from the repo root**. Modules import `src.*`, so `python -m` from the root
is the only invocation that resolves cleanly.

```bash
# Train from a run spec; flags override it. Output goes to data/runs/<YYYY-MM-DD>/<HHMM>-<name>/
# (config.json, metrics.jsonl, checkpoints/{best,last,epoch_NNN}.pt)
scripts/train.sh configs/smoke.toml --data_root data --vocab_size 3000
scripts/train.sh configs/smoke.toml --resume data/runs/<date>/<run>   # exact resume from checkpoints/last.pt

# Real runs happen on the Lightning Studio: see docs/lightning.md (Colab fallback: docs/colab.md)
BRANCH=<branch> scripts/lightning.sh setup
scripts/lightning.sh train configs/t6-30m-equal-compute.toml

# Tiny smoke run on the local snapshot instead of synthetic tokens
scripts/smoke-train.sh --data_root data --vocab_size 3000
```

`tokenizer.py`, `midi_extractor.py` and `scripts/build-corpus.sh` are **destructive**:

- `tokenizer.py` deletes `data/splits`, `train-midi`, `val-midi`, `augmented` and `tokenized`
  at import time. Its split is seeded (`--seed`, default 0).
- `build-corpus.sh` also deletes `data/midi` and the extraction log before rebuilding.

Don't run either one unless the task is explicitly to regenerate data.

## Verification

```bash
scripts/setup.sh                 # once, or after pulling dependency changes
scripts/verify.sh                # full gate, ~10 s locally
scripts/verify.sh -k causal      # extra args go to pytest
scripts/smoke-train.sh           # just the tiny training run, output to the terminal
```

- Tests run on CPU with a tiny model and synthetic tokens from `tests/synthetic.py`. They
  never read `data/`, so they behave the same on a fresh clone and in CI.
- Known bugs have `xfail(strict=True)` tests that name their issue number. When a fix makes
  one pass, pytest reports it as a failure (XPASS): remove the marker in the same change, and
  mark the issue fixed in `docs/known-issues.md`.
- A new behaviour or bug fix comes with a test. The parameter-count test pins the formula in
  `docs/architecture/model-and-training.md`, so a change to the model's parameters updates
  both.

## Where things run

**Extraction, tokenization and training all run on cloud GPUs**, not locally: a Lightning.ai Studio
(`docs/lightning.md`), with Colab as the fallback (`docs/colab.md`). Local machines are for editing code, smoke tests and tiny-model debugging:

- an Apple Silicon Mac (MPS)
- a Linux box with an RTX 5070 Ti 16 GB (journal paths `/home/piffs/...`)

## Data

`data/` is gitignored.

**From Phase 3 on, the raw source is GigaMIDI v2.0.0** (Hugging Face `Metacreation/GigaMIDI`, gated,
CC BY-NC 4.0), about 2.1M MIDI files including Lakh. `scripts/fetch-gigamidi.sh` downloads a pinned
revision to `data/raw/gigamidi/` (~10 GB) and verifies it. It needs `uv run hf auth login` once per
machine. What's in it: `docs/data/gigamidi.md`. The Lakh Clean corpus below is what every result
up to Phase 2 used.

**Lakh Clean (Phase 1–2).** The canonical corpus lives on the **Lightning Studio** at
`/teamspace/studios/this_studio/data`, built there from raw Lakh MIDI Clean (`data/music/`,
`data/lists/`) by `scripts/build-corpus.sh` (`scripts/lightning.sh build`). Each build records how
it was made in `data/tokenized/config/corpus.json`. The settings are 147 listed artists, vocab 3500
and seed 0.

Google Drive (`MyDrive/Projects/music-llm/data`) holds the earlier corpus: 143 artists, 8,410
guitar MIDIs, ~49M training tokens, vocab 3500, with an unseeded split. Every result up to Phase 2
T5 used it. Val losses from the two corpora aren't comparable, because their val sets differ.

The local `data/` is a **frozen, stale snapshot** from before extraction moved to the VM:

- 2 artists (Green Day, Guns N' Roses)
- about 1.7M training tokens
- vocab 3000

It will not be updated. It's fine for smoke tests. Don't treat its sizes, splits or tokenizer
as representative, and don't "fix" it to match Drive.

Drive also holds old runs, including ~80 GB of Phase 1 baseline checkpoints
(`MyDrive/Projects/music-llm/data/runs/20261107-125445-baseline-186m/`). Deleting them is the
owner's call: never delete anything on Drive yourself.

## Conventions

- Comments say **what**, not **why**. Rationale belongs in the commit or PR description.
- Docstrings describe behaviour.
- Conventional Commits. No `Co-Authored-By: Claude` trailer and no "Generated with Claude Code"
  line.
- When a change affects training dynamics, put before/after `val_loss` and `ppl` in the
  commit message, with the config used. Compare val losses only between runs with the same
  `data.val_set` in their `config.json`. Runs before Phase 1 T4 used random val windows, and runs
  without a `data` field used the old Drive corpus.
- **Changes that invalidate checkpoints:** some architecture changes make old checkpoints
  unusable, for example init, activation, norm placement, or new parameters. Call that out
  explicitly. The owner resumes runs from `last.pt` and samples from `best.pt`, so they need to know.
- Keep `src/utils/hyperparameters.py` as the single source of CLI defaults.
