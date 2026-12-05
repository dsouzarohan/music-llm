# Plan: Phase 3, Data at scale

**Story status: planning** (started 2026-12-05). Branch `feat/phase-3-data`, to ship as one PR.
Phase 2's plan is in git history (PR #5, squash-merged as `a14392b`; results in
`docs/journal/2026-12-03.md`).

## Next up: write this plan

The tasks below aren't written yet. Start from `docs/ROADMAP.md` Phase 3, the inputs and the open
questions here, and agree the story with the owner before any code.

## Where Phase 2 left things

- **Model:** the full modern block is the default. 30M (8L/512/8H) and 144M (24L/768/12H) tie at
  equal compute (val 1.468 vs 1.458), and both overfit after a few passes over ~46M training
  tokens. **Data is the bottleneck.**
- **Corpus:** rebuilt on the Lightning Studio from Lakh MIDI Clean (`scripts/build-corpus.sh`):
  147 artists, 9,040 extracted guitar MIDIs, 18,471 train / 3,616 val token files, seeded split,
  vocab 3500, val set `e8bb9ed32ff1`, build record in `data/tokenized/config/corpus.json`.
- **Compute:** Lightning Studio `music-llm` (`docs/lightning.md`). A100 80GB costs 5.68
  credits/h; `DATA_PREP` (32 vCPU) for corpus builds. Credits sit in the org and must be
  transferred to the teamspace.

## Inputs

What the data is wrong about today (`docs/known-issues.md`):

- **#30 / #8, val shares songs with train.** The split is by extracted track, so ~82% of val files
  come from a song with files in train (other guitar parts, other Lakh versions). Every val number
  so far partly measures recall.
- **#29, half the extracted MIDIs are empty, and bass parts get in.** Part selection matches
  "guitar" in music21 part names; 4,318 of 9,040 files have no notes, 211 are bass-named.
- **#15, output filename collisions** when two parts share a `partName`.
- **#16, zero-token files** stay in the file lists.
- **#11, artists with commas in their names are dropped** by `csv.reader`.
- **#17, the notebook augments val into train** if run.
- **#18, wrong default paths** in `tokenizer.py` and `midi_extractor.py`.
- **#19, `scripts/stats.sh`** isn't runnable; replace it with a scripted data report.
- macOS is case-insensitive, so copying the token corpus to the Mac drops 3 val files whose names
  differ only in case.

From the ROADMAP: extraction on symusic with GM program numbers instead of music21 name matching;
Lakh full (~177k files) and GigaMIDI guitar tracks, deduplicated by note-content hash; an
all-instrument corpus for pretraining; song-level seeded splits; a versioned corpus with a data
report; scaling and transfer curves.

From the Phase 2 runs:

- Re-score the T6 checkpoints on a clean, song-level val set, to see how much of 1.46 was recall.
- **The 50-epoch schedule is LR-starved:** same 30M model and 205M tokens, val 2.294 with the short
  schedule vs 1.553 at the same point of the long one. An LR sweep at 30M before the scaling runs.

## Open questions

- Scope of one PR: fix the guitar corpus (extractor, split, report) first, or also grow it (Lakh
  full, GigaMIDI) and add the all-instrument corpus?
- What defines a "song" for the split and for dedup: Lakh's MD5 per file, artist + title with
  version suffixes stripped, or a note-content hash?
- Guitar detection: GM programs 24–31 only, or also part names for files with wrong programs?
- Which experiments close the phase: the 30M LR sweep, re-scoring, a small scaling-law grid?
