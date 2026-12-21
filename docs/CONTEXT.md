# Context: where things stand

A handoff note, so work can resume on any machine from a fresh clone. It holds the state that
the plans don't: what's merged, what's next on each track, and what exists only on one machine.
Update it when you stop for a while; the plans stay the source of truth for the work itself.

**Last updated:** 2026-12-21.

## Both tracks at a glance

| Track | Last shipped | Next | Plan file |
|---|---|---|---|
| ML (phases 1–6) | **3A Know GigaMIDI**: PR #6, squash-merged 2026-12-06 (`373ae81`) | Write **3B Guitar labels** as the new `docs/PLAN.md` | `docs/PLAN.md` (still 3A, done) |
| Systems (phase 7) | Track docs: PR #7, merged 2026-12-18 | Start **S1 Measure and fast decode**, task T1 | `docs/PLAN-systems.md` (planned, not started) |

The owner alternates between tracks: a few tasks on one, then the other (`AGENTS.md`). The last
switch was to the systems track (2026-12-18), and S1 hadn't started yet.

## ML track: next steps

1. Branch `feat/phase-3-labels` (or similar) off `master`.
2. Replace `docs/PLAN.md` with the 3B story, built from:
   - ROADMAP §3, row 3B;
   - 3A's "Decisions" item 5 (the three classification tiers, the audit sample and ~300 hand labels),
     kept in git history once PLAN.md is replaced (`373ae81:docs/PLAN.md`).
3. Decisions already made for 3B:
   - TypeSafe Jev is the tier-3 classifier (pinned version), only for tracks tiers 1–2 can't resolve.
   - The owner hand-labels ~300 tracks as the answer key.
   - Labels aren't reproducible, so they get backed up to Drive when they exist.
   - Still open: confirm the NOMML threshold against the GigaMIDI paper
     (`docs/learnings/` has the NOMML note).

The old `feat/phase-3-data` branch is fully contained in `master`. Don't reuse it.

## Systems track: next steps

1. Branch `feat/s1-fast-decode` off `master`.
2. Work `docs/PLAN-systems.md` from T1 (benchmark harness, roofline numbers, profiler).
   Don't edit `docs/PLAN.md` from the systems side.
3. Open suggestion, not yet decided: add an optional **Nsight Systems** mode to T1.
   - NVTX ranges around prefill, decode step and sampling.
   - Something like `scripts/bench.sh --nsys`.
   - The point is a before/after timeline picture for T3's CUDA Graphs.
   - `torch.profiler` stays the source of the numbers. Nsight Compute waits for S3/S7.
   - `nsys` needs a recent version for the 5070 Ti (Blackwell, sm_120), installed on the box,
     not through `uv`.
4. Timing runs happen on the RTX 5070 Ti box; the Mac is for writing and checking code.

## Setting up a new machine

```bash
git clone <repo> && cd music-llm
scripts/setup.sh                 # uv sync --locked
scripts/verify.sh                # should pass on a fresh clone; tests never read data/
uv run hf auth login             # once per machine, only for GigaMIDI work (gated dataset)
```

- The GigaMIDI terms are already accepted on the Hugging Face account, so logging in is enough.
- Nothing under `data/` is needed for tests or for S1 code work.
- GigaMIDI and the manifest are reproducible: `scripts/fetch-gigamidi.sh` then
  `scripts/build-manifest.sh`. The plan is to rebuild them on the Lightning Studio rather than
  copy them anywhere (3A T4).
- Before a full manifest run, check with the owner first: it's long and disk-heavy.

## What lives outside git

| What | Where | Notes |
|---|---|---|
| GigaMIDI v2.0.0 raw + full manifest (`3181cb11032c`) | the Mac, `data/raw/gigamidi/`, `data/manifest/` | Reproducible from the pinned revision; not copied anywhere on purpose |
| T6 runs: metrics, `best.pt`, samples | the Mac only, `data/runs/2026-12-03/*` | **Not backed up.** Copy to Drive if you need them elsewhere. Samples not listened to yet. |
| Studio tokenizer + val set | the Mac, `data/studio-corpus/`; originals on the Studio | |
| Canonical Lakh Clean corpus | Lightning Studio, `/teamspace/studios/this_studio/data` | See `AGENTS.md` → Data |
| Old corpus, Phase 1 checkpoints | Google Drive, `MyDrive/Projects/music-llm/data` | Never delete anything there |
| Long-form scaling write-up | private artifact linked from `docs/README.md` | |

The Lightning teamspace had ~12 credits left after T6 (2026-12-04), and the Studio was left on CPU.
Check the balance before planning any GPU run.
