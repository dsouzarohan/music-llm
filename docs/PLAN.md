# Plan: Phase 3A, Know GigaMIDI

**Story status: done, merged** (planned 2026-12-05, merged 2026-12-06 as PR #6, `373ae81`). Next on
this track: 3B, see `docs/CONTEXT.md`.
Phase 3 is split into stories 3A–3D (`docs/ROADMAP.md`); this is the first. Phase 2's plan is in
git history (PR #5, `a14392b`; results in `docs/journal/2026-12-03.md`).

## Story

Phase 2 ended data-bound: a 30M model overfits ~46M training tokens after 6–7 passes, and val
shares songs with train (#30). GigaMIDI v2.0.0 has ~2.1M MIDI files and ~6.9M tracks and already
contains Lakh, so it becomes the only source.

Before classifying, deduplicating or splitting anything, we need to know what's in it and have a
pipeline that survives 2M messy files. This story fetches GigaMIDI, learns its metadata, builds a
resumable per-track **manifest**, breaks it on purpose on small samples locally, then runs it in
full and writes data report v0.

Every later story reads the manifest instead of re-parsing MIDI: 3B adds labels to it, 3C groups
its rows into songs and splits, corpora are filters over it.

## Decisions

1. **GigaMIDI v2.0.0 is the source**, pinned to a Hub revision. Lakh full is not fetched (GigaMIDI
   includes it). Lakh Clean stays on the Studio for re-scoring T6 (3D). GigaMIDI's own
   train/val/test split is by file, so it's ignored; 3C makes a song-level one.
2. **Licence:** CC BY-NC 4.0. Fine for this project; models trained on it inherit
   non-commercial use.
3. **Local first.** POCs on the Mac, then the Linux box (Ryzen 7 9700X, 64 GB RAM) on bigger
   samples, with deliberate failure drills. The full run goes wherever T3's measured throughput
   says, most likely the Linux box: it's free, and 29.5 GB of Parquet fits on any of them.
4. **The manifest is per track, and records facts, not judgements.** No guitar/bass decision in
   3A. Classification is 3B.
5. **Classification plan for 3B** (recorded here so the manifest collects what it needs):
   - Tier 1, deterministic, on every track: GM program, drum flag, note count, pitch range.
   - Tier 2, fuzzy name matching, on every track: track names against a guitar/bass vocabulary
     (`gtr`, `dist`, `lead`, `rhythm`, `gitarre`, `guitarra`, …).
   - Tier 3, TypeSafe Jev (pinned version), only on tracks tiers 1–2 leave unresolved or where
     they disagree, one request per song with one question per track.
   - Plus a random audit sample (~2k tier-1/2 tracks) sent to Jev too, and ~300 hand labels as
     the answer key for all tiers.
6. **Guitar specialisation is a mix question, not an SFT question.** 3C builds both a guitar
   corpus and an all-instrument corpus from the manifest; 3D's transfer experiment compares
   guitar-only with all → guitar. SFT (Phase 5) is for steering with control tokens.
7. **Code lives in `src/data_prep/`**, with `scripts/` entry points, tests on synthetic MIDI.

## Tasks

### T1. Fetch GigaMIDI and learn its metadata

**Status:** done (2026-12-05). Results are in `docs/data/gigamidi.md`. The NOMML threshold check moves
to 3B, where it's first used.

- `scripts/fetch-gigamidi.sh`: download the pinned revision to `data/raw/gigamidi/` with
  `huggingface_hub` (resumable), and verify the file list and sizes against the Hub. Needs an HF
  token for the gated repo (`hf auth login`, done once by the owner on each machine).
- Explore the metadata table in `playground/gigamidi.ipynb`, and write what we learn to
  `docs/data/gigamidi.md`:
  - real file and track counts (the card says both 1.4M and 2.1M files);
  - fill rates for `artist`, `title`, `audio_text_matches_mbid`, genre columns;
  - duplicate MD5s, and how many files share an MBID or an artist + title;
  - GM program distribution, drum categories, `NOMML` (expressive vs quantised);
  - which source datasets are inside, if the metadata says.

**Acceptance:**
- [x] Fetch script downloads, resumes after an interrupt (per file: Xet writes whole files), and verifies.
- [x] `docs/data/gigamidi.md` answers the questions above with numbers.
- [x] `AGENTS.md` "Data" and `docs/architecture/data-pipeline.md` describe the new raw source.

### T2. The track manifest

**Status:** done (2026-12-05), code and tests only. The first real-shard run is T3.

`src/data_prep/manifest.py`, run by `scripts/build-manifest.sh`. Reads the Parquet shards,
parses each file's MIDI bytes with symusic, writes one row per track:

- **Identity:** file MD5, track index, source shard, GigaMIDI split.
- **Claimed:** GM program, drum flag, track name.
- **Measured:** note count, pitch min / max / median, max and mean polyphony, notes per bar,
  duration in beats, share of notes on a grid (our own expressiveness check next to `NOMML`).
- **Hashes:** note-content hash per track (pitch + onset + duration, tempo-normalised) and per
  file, for 3C's dedup.
- **Status:** `ok` or the error type and message.

File-level metadata (artist, title, MBID, genre, NOMML) stays in GigaMIDI's table and joins on
MD5; the manifest doesn't copy it.

Error recovery, each with a test:
- One output Parquet per input shard, written atomically (tmp + fsync + `os.replace`), and a
  done-marker. A rerun skips done shards, so killing the run at any point loses at most the
  shards in flight.
- A bad file becomes an error row, never an aborted run.
- Parsing runs in worker processes, so a symusic crash or hang kills one worker, not the run:
  per-file timeout, the worker is replaced, the file is logged as `timeout` or `crash`.
- Size guards: files over a byte or note limit are logged as `too_large` and skipped.
- A run summary (counts by status, throughput, peak memory) is written next to the output.

**Acceptance:**
- [x] Tests: good, empty, corrupt, truncated and oversized MIDI; resume after kill; atomic writes;
      crash/hang isolation.
- [x] Manifest schema documented in `docs/data/gigamidi.md`.

### T3. POCs and failure drills (Mac, then Linux box)

**Status:** done (2026-12-06). The Mac POC and all five drills pass (journal 2026-12-06).

**Linux box step dropped, full run on the Mac:** one shard runs at ~13,600 files/s on the Mac
(11 workers), so the full set takes ~3 min where the data already is. The Linux box would need
setup, an HF login and a 10 GB download to show the same thing. CI's Ubuntu run already covers the
Linux-specific parts (spawned workers, `flock`).

- Mac: one shard, end to end. Check the numbers by hand on a few songs you know.
- Linux box: setup with `scripts/setup.sh`, then ~10% of GigaMIDI. Measure files/s, memory per
  worker, output size.
- Drills: `kill -9` mid-run and resume; a corrupt shard; a full disk; a file that hangs the
  parser; two runs started at once on the same output.
- Fix what breaks; each failure found gets a test.
- Decide where the full run goes from the measured throughput, and record it here.

**Acceptance:**
- [x] Every drill recovers without a manual cleanup step.
- [x] Throughput and full-run estimate recorded in the journal.

### T4. Full manifest and data report v0

**Status:** done (2026-12-06).

- Run the manifest on all of GigaMIDI.
- `src/data_prep/report.py` (`scripts/data-report.sh`), writing Markdown + JSON:
  - files and tracks by status, errors by type;
  - tracks by GM program family, drum category, expressive vs quantised;
  - exact duplicates by file MD5 and by note hash, at file and track level;
  - MBID / artist + title coverage, genre mix;
  - **estimated tokens:** notes × tokens-per-note measured on a sample with the current REMI+BPE
    tokenizer, for guitar-program tracks (24–31) and for all non-drum tracks, before and after
    exact dedup;
  - the Chinchilla check: estimated unique tokens vs ~150M unique for 30M params.
- The report replaces `scripts/stats.sh` (#19).
- ~~Copy the manifest and report to the Studio and Drive.~~ Dropped (owner, 2026-12-06): everything
  is reproducible, so nothing is copied. The Studio runs `fetch-gigamidi.sh` and
  `build-manifest.sh` itself when it needs them, on its persistent storage. The report is in git.
  The manifest gets a version id (hash of revision + code version + settings) recorded in the
  report. A rebuild elsewhere counts as the same manifest when its report shows the same version id
  and the same counts. Dependencies are pinned by `uv.lock`. What isn't reproducible gets backed up
  when it exists: 3B's hand and TypeSafe labels go to Drive, and 3C's tokenized corpus goes to the
  Studio.

**Acceptance:**
- [x] Full manifest, with fewer than ~1% of files in `timeout` / `crash` (otherwise investigate). 0 of
      2,136,218; manifest version `3181cb11032c`
      (rebuilt after the code review's fixes).
- [x] Data report v0 committed to `docs/data/`, numbers in the journal.
- [x] #19 marked fixed.

## Open questions

- ~~Where does the full manifest live long-term?~~ Nowhere in particular: it's rebuilt from the
  pinned revision wherever it's needed (the Studio from now on). See T4.
- ~~Size limits for `too_large`?~~ Kept at 16 MB / 500k notes: 1 file of 2.1M is over.
- ~~Keep the raw Parquet on the Studio?~~ Yes, fetched there when 3C needs it. Extraction reads
  MIDI from it.

## Out of scope (later stories)

- Labels (guitar / bass / other, lead / rhythm), TypeSafe, labelling page: **3B**.
- Song identity, near-dup, song-level split, corpora, tokenizer retraining: **3C**.
- Training, re-scoring, LR sweep, scaling and transfer: **3D**.
