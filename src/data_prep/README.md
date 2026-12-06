# data_prep

The Phase 3 data pipeline: from raw GigaMIDI to tables that later steps filter, label and
tokenize. What the dataset itself contains is in
[docs/data/gigamidi.md](../../docs/data/gigamidi.md). How it fits the rest of the project is in
[docs/architecture/data-pipeline.md](../../docs/architecture/data-pipeline.md).

| Step | Module | Script | Output |
|---|---|---|---|
| 1. Fetch | `fetch.py` | `scripts/fetch-gigamidi.sh` | `data/raw/gigamidi/` (Parquet shards, metadata, `fetch.json`) |
| 2. Manifest | `manifest.py` | `scripts/build-manifest.sh` | `data/manifest/gigamidi-v2.0.0/` (one row per track) |
| 3. Report | `report.py` | `scripts/data-report.sh` | `<out>.md` + `<out>.json`, e.g. `docs/data/report-v0` |

Later steps (labels in 3B; dedup, song-level split and corpora in 3C) read the manifest instead
of parsing MIDI again.

## Words used here

- **Shard:** one of GigaMIDI's Parquet files. Each split is cut into fixed-size files (10 for
  train with ~171k MIDI files each, 2 each for validation and test with ~107k), so no single file
  is too big. Shards aren't grouped by artist or anything musical. The manifest works shard by
  shard: one output file and one done-marker per shard.
- **Track:** one part inside a MIDI file, usually one instrument: the bass, the lead guitar, the
  drum kit. A file has 1 to ~50.
- **Tick, TPQN:** MIDI counts time in ticks. TPQN (ticks per quarter note) says how many make
  one beat: at TPQN 480, an eighth note is 240 ticks. Files use different TPQNs, so every
  measure below is in beats, not ticks.
- **Onset:** the moment a note starts.

## 1. Fetch

Downloads GigaMIDI v2.0.0 at a pinned Hub revision and checks every file against the Hub's
size (and sha256 with `--sha256`). A rerun resumes. Files finished so far are kept, the one in
flight is re-downloaded. It needs `uv run hf auth login` once per machine, because the dataset is
gated.

## 2. Manifest

Parses every MIDI file once with symusic and writes **one row per track** in
`<out>/<split>/<shard>.parquet`. File-level metadata (artist, title, MBID, genre, NOMML) stays in
GigaMIDI's own table, and joins on `md5`.

```bash
scripts/build-manifest.sh                                              # everything (~3 min on the Mac)
scripts/build-manifest.sh --shards validation/00000 --limit 2000 --out data/manifest/poc
```

### What each row says

**Identity**

| Column | Meaning |
|---|---|
| `md5` | GigaMIDI's MD5 of the file: the key to join with its metadata |
| `file_index` | the file's row in its input shard |
| `track_index` | the track's position in the file (as symusic loads it), or **-1** on a file-level row: one that says why the file couldn't be measured |
| `split`, `shard` | which GigaMIDI split and shard the file came from, e.g. `train`, `00003` |
| `status`, `error` | `ok`, or what went wrong (see [Statuses](#statuses)) |

**About the file** (the same on every row of a file)

| Column | Meaning |
|---|---|
| `file_bytes` | size of the MIDI file |
| `tpq` | ticks per quarter note |
| `n_tracks` | tracks symusic found. Matches GigaMIDI's `num_tracks` |

**What the file claims about the track.** These are labels someone typed, and they're often
wrong. They're for 3B to check, not to trust.

| Column | Meaning |
|---|---|
| `program` | the General MIDI instrument number, 0–127. 24–31 are guitars, 32–39 basses. 0 (piano) is also the default when a file never sets one, so 0 often means "unknown" |
| `is_drum` | the track is on the drum channel (10), so its pitches mean drum sounds, not notes |
| `name` | the track name, e.g. "Dist Gtr", "LEAD TRACK", or blank (about 42% of tracks). NUL bytes stripped, trimmed |

**What we measure from the notes**

| Column | Meaning | Example |
|---|---|---|
| `note_count` | notes in the track | a 3-minute rhythm guitar part: ~1,500 |
| `pitch_min`, `pitch_max`, `pitch_median` | lowest, highest and middle MIDI pitch (60 = middle C). Range is a strong hint for the instrument | guitar roughly 40–88 (low E to the 24th fret on high E); bass 28–67 |
| `poly_max`, `poly_mean` | how many notes sound at once, counted at every moment a note starts. Max is the biggest chord, mean the typical one | a single-note riff: 1 / 1.0; strummed chords: ~6 / ~4; a piano part: ~8 / ~3 |
| `velocity_mean`, `velocity_std` | how hard notes are hit (0–127), and how much that varies. `velocity_std` = 0 means every note is identical, so the track was programmed, not played | a played part: std ~10–20; a sequenced one: 0 |
| `duration_beats` | from the first note's start to the last note's end, in beats | 3 minutes at 120 BPM: ~360 |
| `notes_per_bar` | notes per bar, using the file's first time signature (4/4 if it has none or a broken one like 0/4). A part shorter than a bar counts as one bar | straight eighths in 4/4: 8; a busy solo: 20+ |
| `grid_share` | share of onsets that land exactly on a 16th-note or 16th-triplet grid. Our own "typed vs played" measure, next to GigaMIDI's NOMML | quantised: 1.0; played live: ~0.05 |
| `track_hash` | a fingerprint of the track's notes (see below) | |
| `file_hash` | the same fingerprint over all the file's tracks | |

Measures are null on `ok` rows with `note_count = 0`. symusic keeps some note-less tracks, such as
lyrics or named empty tracks ("Words", "Chant"). These are exactly GigaMIDI's NOMML -1 tracks.

**Reading `grid_share` with care.** A file quantised to a grid finer than 16th triplets (e.g. 1/48
of a beat) also scores ~0, like a played one. GigaMIDI's NOMML gets fooled the same way. The tell
is `velocity_std`: a human never hits every note at the same velocity. So read `grid_share`,
`velocity_std` and NOMML together. One version of *Money* scores 0.0 / 0.0 / 11: sequenced, just
on a fine grid.

### The hashes

`track_hash` is a short fingerprint of what the track plays, so that copies of the same music
can be found even when the files differ byte for byte. It's built from every note's
(start, pitch, length):

1. Convert ticks to beats, so the TPQN doesn't matter, and round to 1/48 of a beat.
2. Shift everything so the first note starts at 0, so leading silence doesn't matter.
3. Sort the notes and hash them (blake2b, 64 bits, as 16 hex characters).

So the same riff saved at TPQN 480 and at 960, or with a bar of silence in front, gets the same
hash. Moved up a whole step, it gets a different one: transposition counts as different music.
Tempo doesn't enter at all, because everything is in beats.

`file_hash` does the same over all the file's tracks together (drum notes kept apart from pitched
ones). Two files with equal `file_hash` contain the same notes, whatever their track names,
programs or MD5. 3C uses both for exact dedup.

### Statuses

Every `ok` file has one row per track. Every other status gives the file a single row with
`track_index = -1` and the reason in `error`.

| Status | Meaning |
|---|---|
| `ok` | parsed and measured |
| `empty` | the file has no notes at all |
| `too_large` | over `--max-bytes` (16 MB) before parsing, or over `--max-notes` (500k) after |
| `parse_error` | symusic couldn't read it, or the file is cut short (`truncated: …`, see below) |
| `measure_error` | our measuring code raised on it: a bug to fix, not a bad file |
| `timeout` | parsing took longer than `--timeout` (10 s) |
| `crash` | the file killed the worker process parsing it |

**Why we check for truncation ourselves:** symusic 0.5.9 reads past the end of its input on a
truncated file instead of failing, so the result is random. The same bytes gave an error 1,998
times in 2,000 and two garbage notes the other twice. Before symusic sees a file, the manifest
checks the file's track chunks: does each one fit in the file, and are there as many as the header
says? Bytes after the last track are ignored, because ~0.3% of real files carry junk there (bits
of HTML from web scraping, padding) and parse fine. The check flagged none of 21,000 sampled real
files.

### How it survives 2M messy files

- **Worker processes.** Parsing runs in separate processes. Each gets a batch of files and
  reports back after every file. If no result comes within `--timeout`, the main process kills
  that worker, logs the file as `timeout`, starts a fresh worker and hands the rest of the batch
  out again. A worker that dies gets the same treatment, with the file logged as `crash`. 50
  deaths in a row abort the run, since that points to a systemic problem rather than bad files.
- **Atomic writes.** Each shard is written to `<shard>.parquet.tmp`, flushed to disk and renamed
  into place, then `<shard>.done.json` is written the same way. A rename is all-or-nothing, so a
  file that exists is complete. A rerun skips shards with a marker and rebuilds the rest from
  scratch. Killing the run at any moment loses at most the shard in flight.
- **One build per output.** `<out>/.lock` is held for the whole run. A second build on the same
  output exits at once (code 2).
- **Same settings to resume.** The marker records the settings. Resuming with a different
  `--max-bytes`, `--max-notes` or `--limit` is refused: use a new `--out`. `--timeout` may change.
- **Bad shards.** A shard that fails (corrupt input, a bug) is logged under `failed` in
  `summary.json` and skipped, and the run exits 1. The next run retries it. A full disk deletes the
  shard's temp file and stops the run (exit 3).
- **Streaming input.** The MIDI column is over 2 GB per shard, more than Arrow's standard `binary`
  type can hold in one array, so it's read in batches and never merged.
- **Stopping a run:** Ctrl-C, or kill the Python process. `kill -9` on the `uv run` wrapper doesn't
  reach the Python under it, which keeps running and holding the lock.

`<out>/summary.json` is rewritten after each shard: files, rows, counts by status, files/s, and
peak memory of the main process and of one worker.

Rows within a shard are in the order files finished, not sorted. Sort by
`(file_index, track_index)` when order matters.

Tests: `tests/test_manifest.py` (synthetic MIDI). The drills on real shards are in the journal
(2026-12-06).

## 3. Report

`scripts/data-report.sh --out docs/data/report-v0` summarises the manifest (about 40 s):

- files by status, and the most common errors;
- tracks by GM family, guitar tracks by program, files by GigaMIDI's drum category;
- played vs quantised: NOMML against `grid_share`, with how many tracks have constant velocity;
- exact duplicates by MD5 and by note hash, for files and tracks;
- metadata coverage and the most common scraped styles;
- a token estimate: it encodes a random sample of tracks (2,000 guitar, 2,000 other pitched), each on
  its own, with the REMI+BPE tokenizer to measure tokens per note, then multiplies by the note
  counts, before and after exact dedup;
- the Chinchilla check: unique tokens against the ~150M a 30M-parameter model wants (20 tokens per
  parameter, up to 4 passes over the same data).

The header records the **manifest version**: a short hash of the GigaMIDI revision, the manifest
code's sha256 and the build settings, all read from the done markers. Two reports with the same
version id describe the same manifest.
