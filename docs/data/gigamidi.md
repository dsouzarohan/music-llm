# GigaMIDI v2.0.0

The raw source from Phase 3 on. This page records what the dataset contains, measured with
`playground/gigamidi.ipynb`. T2 adds the manifest schema here.

**Status (2026-12-05):** the counts are from all 14 shards (2,136,218 files). The per-track GM
programs, names and sizes come from a 4,998-file symusic parse, 357 files from each shard.

## Getting it

```bash
uv run hf auth login            # once per machine; the account must have accepted the terms
scripts/fetch-gigamidi.sh       # ~10.15 GB into data/raw/gigamidi/, resumable, verified
scripts/fetch-gigamidi.sh --verify-only --sha256
```

- **Repo:** `Metacreation/GigaMIDI` (dataset, gated), **CC BY-NC 4.0**.
- **Pinned revision:** `5de331cc8c268f5ccc387731239cfc9cd0a6e17f` (2026-11-29). Set in
  `src/data_prep/fetch.py`.
- **What's fetched:**
  - the 14 `v2.0.0/{train,validation,test}/*.parquet` shards (8.90 GB);
  - `Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv` (1.25 GB);
  - the README and the source-links PDF.
- **What's skipped:** the v1.0.0 Parquet copies, the `no-drums` / `drums-only` /
  `all-instruments-with-drums` re-splits (subsets of the same files) and the 5.5 GB zip. Including
  those, the repo is 29.5 GB.
- **Fetch record:** `data/raw/gigamidi/fetch.json` holds the revision, the file list with sizes and
  sha256, and when it was verified.
- **How resume behaves:** downloads go through Xet, which writes a file only once it is complete.
  Killing the fetch loses the file in flight (up to ~1.1 GB), but the files already finished are
  kept, and a rerun skips them. The full fetch on the Mac took 21 min (~8 MB/s), and all 17 files
  passed `--sha256` (2026-12-05).

## Counts: 1.4M or 2.1M files?

## Counts

| Split | Files | Tracks |
|---|---:|---:|
| train | 1,708,973 | 5,516,550 |
| validation | 213,621 | 688,322 |
| test | 213,624 | 686,114 |
| **total** | **2,136,218** | **6,890,986** |

**1.4M or 2.1M files?** 2.1M. The 1.4M figure on the card is leftover v1 text (README line ~410).
The source-links PDF gives 2,463,126 files before dedup and 2,136,218 after, which matches the
shards exactly.

GigaMIDI's own train/val/test split is by file. Phase 3C makes a song-level split instead.

## Source datasets

No column says which subset a file came from: not in the Parquet, and not in the metadata CSV. The
CSV has the same columns as the Parquet minus `music`, plus a `file_path` from the v1.1 layout
(`./Final_GigaMIDI_V1.1_Final/training-V1.1-80%/no-drums/4/<md5>.mid`), which gives the old split
and `Type` only.

The source-links PDF lists 44 subsets with file counts before dedup. These are the ones that shape
the corpus:

| Subset | Files | Note for us |
|---|---:|---|
| The Drum Percussion MIDI Archive | 800,000 | drums only |
| PDMX | 445,640 | 222,820 are synthetic "expressive, augmented" copies |
| MetaMIDI (MMD) | 433,527 | scraped pop/rock MIDI. Lakh is in here, and also in XMIDI |
| IrishMAN | 216,284 | folk tunes from ABC, mostly single melody lines |
| XMIDI | 108,023 | |
| ABA packs (drum ×2, melody) | 150,000 | |
| SymphonyNet | 46,360 | orchestral |
| Groove MIDI + Expanded Groove MIDI | 91,075 | drums |
| Drum space | 33,000 | drums |
| Curated-style set (Cale Plut) | 29,598 | |
| DadaGP | 22,677 | **Guitar Pro transcriptions, likely the richest guitar subset** |

The rest are under 12k each: ATEPP, PIAST, MelodyTrackIdentification, ComMU, GiantMIDI-Piano,
NES-MDB, Symbolic orchestral, MID-FiLD, POP909, MAESTRO, and smaller sets. Lakh MIDI isn't its own
row. The README says it comes in through the larger aggregations.

## Parquet schema

One row per **file**. The columns we care about:

| Column | Type | Notes |
|---|---|---|
| `music` | binary | the raw MIDI bytes. **Over 2 GB per shard**, see the pitfall below |
| `md5` | string | file identity; no duplicates |
| `num_tracks` | uint16 | matches symusic's track count on all 4,998 sampled files |
| `NOMML` | list[int8] per track | Note Onset Median Metric Level, -1 to 12 ([learnings note](../learnings/nomml.md)) |
| `NOMML_Instrument` | list[str] per track | coarse instrument group (Piano, Drums, Guitar, …) |
| `Type` / `instrument_category…` | str / int8 | `drums-only`, `no-drums`, `all-instruments-with-drums` |
| `TPQN`, `tempo`, `total_notes`, velocity stats | scalars | `tempo` is a repr string, e.g. `Tempo(time=0, qpm=160, …)` |
| `artist`, `title` | str | sparse, see fill rates |
| `audio_text_matches_mbid`, `_sid`, `_score` | list / float | MusicBrainz matches |
| `music_style_scraped`, `music_styles_curated`, `music_style_audio_text_{Discogs,Lastfm,Tagtraum}` | str / lists | genres |
| `loop_*`, `* (expressive)` | lists | loop annotations; not used by us |

**Pitfall: the `music` column overflows 32-bit offsets.** Arrow's `binary` type addresses at most
2 GB per array, and a shard's decompressed MIDI bytes are larger than that. Reading a shard works
(it comes back in chunks), but anything that concatenates the chunks fails with
`ArrowInvalid: offset overflow`: `table.take(...)`, `combine_chunks()`. Either cast the column to
`pa.large_binary()` first (what the notebook does), or stream record batches and never concatenate
(what the manifest should do).

Loading the 18 metadata columns for all 2.1M files takes ~10 s on the Mac and peaks around 7 GB
of RAM, most of it in the list columns.

## Fill rates

| Column | Filled |
|---|---:|
| `NOMML` | 100% |
| `MIDI program number (expressive)` (expressive loops) | 45.7% |
| `loop_track_idx` | 40.2% |
| `title` | 9.7% |
| `artist` | 9.7% |
| `audio_text_matches_mbid` | 1.1% |
| `music_style_scraped` | ~6% (130,877 files) |
| `audio_text_matches_sid`, `music_styles_curated`, Discogs / Last.fm / Tagtraum styles | 0% |

- `artist` and `title` are filled for about 207k files, and much of that is classical, early or
  traditional music. The most repeated artist + title keys are Ravenscroft, Schütz, Gigault,
  Lully, Pachelbel's Canon and Carol of the Bells.
- The scraped styles run: renaissance 17.6k, classical 17.2k, pop 13.2k, baroque 12.1k, …,
  metal/rock 1.2k files.
- The Discogs, Last.fm and Tagtraum style columns, `music_styles_curated` and `_sid` are empty in
  v2.0.0.

So song identity in 3C can't rely on metadata for ~90% of files. It needs note-content hashing,
which is what the manifest's hashes are for.

## Duplicates

- Duplicate MD5 rows: **0**. GigaMIDI is already deduplicated by MD5. Byte-identical copies are
  gone, but re-encodings of the same song are not.
- Files with an MBID: 23,623. **13,002 of them (55%) share their MBID with another file**, so
  there are several MIDI versions of the same recording.
- Files with artist + title: 207,501. **71,155 (34%) share the key with another file.**

Both point the same way: many songs have several versions. That's the song-level leakage (#30) that
3C's grouping has to handle.

## Instruments

By `Type`, per file:

| Type | Files | Share |
|---|---:|---:|
| drums-only | 1,285,912 | 60.2% |
| no-drums | 678,754 | 31.8% |
| all-instruments-with-drums | 171,552 | 8.0% |

By `NOMML_Instrument`, per track (all 6.9M tracks):

| Group | Tracks | Share of all | Share of pitched |
|---|---:|---:|---:|
| Piano | 1,711,082 | 25.4% | 30.2% |
| Drums | 1,066,728 | 15.8% | — |
| **Guitar** | **787,992** | **11.7%** | **13.9%** |
| Ensemble | 599,765 | 8.9% | 10.6% |
| Brass | 510,848 | 7.6% | 9.0% |
| … | | | |
| Synth Pad | 85,137 | 1.3% | 1.5% |
| Percussive | 40,201 | 0.6% | 0.7% |
| Synth Effects | 38,659 | 0.6% | 0.7% |
| Ethnic | 33,260 | 0.5% | 0.6% |
| Sound Effects | 23,468 | 0.3% | 0.4% |

The full table is in the notebook. `NOMML_Instrument` is GigaMIDI's grouping, presumably from the
GM program. The manifest records the program itself.

**Guitar: ~788k tracks.** Phase 2 trained on 8,410 guitar parts, so this is about 90× more before
any dedup or quality filtering. Guitar is second to piano and isn't the majority of the source.
3C's guitar corpus is a filter over the manifest, so it's 100% guitar by construction.

The symusic sample (4,998 files, 15,779 tracks, 2,666 of them drum tracks) agrees: 1,887 of 13,113
pitched tracks are GM 24–31 (14.4%). By program:

| 24 nylon | 25 steel | 26 jazz | 27 clean | 28 muted | 29 overdriven | 30 distortion | 31 harmonics |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 356 | 409 | 141 | 245 | 103 | 246 | 371 | 16 |

### Track names (for 3B's tier 2)

- **42% of tracks have a blank name.** For those tracks, tier 1 (the GM program) has to decide.
- Some names end in NUL bytes (`piano\x00`, `bass\x00`). Strip them before matching.
- Some names are Shift-JIS bytes decoded as the wrong encoding (Japanese SC-88 files), so they
  show up as mojibake.
- The common names are instrument words (`bass`, `piano`, `drum`, `guitar`, `tenor`, `melody`),
  plus junk: `untitled`, `track 1`, `smartmusic softsynth`, URLs, song titles.

## Expressiveness (NOMML, per track)

| NOMML | Tracks | Share |
|---:|---:|---:|
| -1 | 156,963 | 2.3% |
| 0 | 2,552,131 | 37.0% |
| 1 | 183,395 | 2.7% |
| 2 | 1,346,208 | 19.5% |
| 3–11 | 427,640 | 6.2% |
| 12 | 1,925,401 | 27.9% |

The card reports ~28.6% expressive tracks, close to the share at 12, which suggests NOMML 12 means
"expressive". What NOMML is: [learnings/nomml.md](../learnings/nomml.md). To do: confirm the
threshold in the GigaMIDI paper before 3B uses it.

`len(NOMML) != num_tracks` for 752 files (0.04%). Treat the per-track lists as unreliable for
those files and recompute from the MIDI.

## Sizes: limits for the manifest's `too_large`

From the 4,998-file sample:

| Measure | p50 | p90 | p99 | p99.9 | max |
|---|---:|---:|---:|---:|---:|
| bytes | 1,191 | 33,356 | 89,889 | 186,324 | 585,125 |
| notes | 149 | 4,013 | 10,399 | 18,789 | 39,176 |
| tracks | 1 | 9 | 20 | 43 | 48 |

- The files are small: the median is a one-track drum loop.
- symusic parsed all 4,998 sampled files without an error.
- `total_notes` from the metadata, over all 2.1M files: p50 156, p99 10,676, p99.9 22,527,
  p99.99 43,991, max **1,486,725**.
  - 31 files have over 100k notes, and 1 file has over 500k.
  - **37,400 files have 0 notes.** The manifest should give them their own status (`empty`).
- So a `too_large` limit of 500k notes catches 1 file, and 100k catches 31. Pick one of those in
  T2.

TPQN (ticks per quarter note) varies: 480 (54%), 240 (16%), 960 (12%), 384, 120, 96, 192, 360.
The tempo-normalised note hash in T2 has to handle this.

## The manifest (Phase 3A T2)

`scripts/build-manifest.sh` runs `src/data_prep/manifest.py`. It turns each input shard
`data/raw/gigamidi/v2.0.0/<split>/<name>.parquet` into
`data/manifest/gigamidi-v2.0.0/<split>/<name>.parquet`, with **one row per track**. File-level
metadata (artist, title, MBID, genre, NOMML) stays in GigaMIDI's table and joins on `md5`.

### Schema

| Column | Type | Meaning |
|---|---|---|
| `md5` | str | GigaMIDI's file MD5: the join key |
| `file_index` | int32 | row of the file in its input shard |
| `track_index` | int16 | symusic track index; **-1** for a file-level row (any status but `ok`) |
| `split`, `shard` | str | GigaMIDI split and shard name, e.g. `train`, `00003` |
| `status` | str | `ok`, `empty`, `too_large`, `parse_error`, `measure_error`, `timeout`, `crash` |
| `error` | str | detail for non-`ok` rows, e.g. `truncated: …`, `RuntimeError: …`, `612345 notes` |
| `file_bytes`, `tpq`, `n_tracks` | int | file size, ticks per quarter note, symusic track count |
| `program`, `is_drum`, `name` | int16 / bool / str | claimed by the file; `name` has NULs stripped and is trimmed |
| `note_count` | int32 | notes in the track |
| `pitch_min`, `pitch_max`, `pitch_median` | int16 / float | MIDI pitch range |
| `poly_max`, `poly_mean` | int16 / float | sounding notes, sampled at each distinct onset |
| `velocity_mean`, `velocity_std` | float | velocity spread, a cheap dynamics check next to NOMML |
| `duration_beats` | float | first onset to last note end, in quarter notes |
| `notes_per_bar` | float | notes ÷ bars, using the first time signature (4/4 if none or invalid, e.g. 0/4), at least one bar |
| `grid_share` | float | share of onsets exactly on a 16th or 16th-triplet grid: our own quantised-vs-played measure. A file quantised to a finer grid (e.g. 1/48 beat) also scores ~0, so read it with `velocity_std` (0 means sequenced) and NOMML |
| `track_hash` | str | blake2b-64 of sorted (onset, pitch, duration) in 1/48-beat steps, onset 0 = the track's first note |
| `file_hash` | str | the same over all tracks of the file (drum pitches offset by 128) |

The hashes don't depend on TPQN, tempo or leading silence, so re-encodings of the same notes get the
same hash. A transposed copy gets a different one. 3C uses them for exact dedup.

Rows are in completion order, not sorted. Sort by `(file_index, track_index)` if order matters.

### Statuses and failure handling

- **`empty`:** the file has no notes at all.
- **`ok` rows with `note_count = 0`:** symusic drops some note-less tracks on load, but keeps the ones
  that carry other events (lyrics, named empty tracks: "Words", "Chant"). They have null measures
  and no hash. These are exactly GigaMIDI's NOMML -1 tracks (5,661 in validation/00000).
- **`too_large`:** over `--max-bytes` (16 MB) before parsing, or over `--max-notes` (500k) after.
- **`parse_error`:** symusic raised, or the chunk layout shows the file was cut short
  (`truncated: …`). The layout check exists because symusic 0.5.9 reads past the end of the buffer
  on truncated files: the same bytes parsed as an error 1,998 times in 2,000 and as 2 garbage notes
  twice. The check looks only at track chunks, so the ~0.3% of real files with junk after their
  last track (HTML, `\x1a` padding) still parse. It flagged none of 21,000 sampled real files.
- **`measure_error`:** our measuring code raised on the file. It's a bug to fix, not a bad file.
  The worker survives.
- **`timeout` / `crash`:** a file that takes over `--timeout` seconds (default 10), or kills its
  worker process. The worker is replaced, the rest of its batch is retried, and the run goes on.
  50 deaths in a row abort the run, since that means a systemic problem rather than a bad file.

### Resume and safety

- Each shard is written to `<name>.parquet.tmp`, fsynced and renamed, then `<name>.done.json` is
  written the same way. A rerun skips shards with a marker. A shard without one is rebuilt from
  scratch, so a `kill -9` at any point loses at most the shards in flight.
- The marker records the settings. Resuming with different `--max-bytes`, `--max-notes` or
  `--limit` is refused: use a new `--out`. `--timeout` may change between runs.
- `<out>/.lock` is held with `flock` for the whole run, so a second build on the same output exits
  at once.
- The input is streamed by record batch. The `music` column is over 2 GB per shard, and
  concatenating it overflows Arrow's 32-bit offsets.
- A shard that fails (corrupt input, a bug) is logged in `summary.json` under `failed` and skipped,
  and the run exits 1. The next run retries it. A full disk aborts the run with exit 3, after
  deleting the shard's tmp file.
- Stop a run with Ctrl-C, or kill the Python process. `kill -9` on the `uv run` wrapper doesn't
  reach the Python under it, which keeps running and holding the lock.
- `<out>/summary.json` is rewritten after each shard: files, rows, counts by status, files/s, and
  peak memory of the parent and of a worker.

### First real run and cross-check (validation/00000, Mac, 11 workers)

- **Speed:** 106,811 files in 7.8 s, about **13,600 files/s**. Peak memory: 875 MB in the parent
  (reading the shard), 132 MB per worker. Output: 17 MB per shard, so ~340 MB for the full set.
- **Statuses:** 105,093 ok, 1,715 empty, 3 parse errors (symusic: "Unexpected running status").
- **Agreement with GigaMIDI:**
  - track counts and note totals match `num_tracks` / `total_notes` for all 105,093 ok files;
  - our GM-program family agrees with `NOMML_Instrument` on 97.7% of tracks. Every disagreement
    is a track on program 0, the default when a file sets no program, which GigaMIDI groups
    differently (Ensemble, Pipe, Guitar, …). Program 0 is ambiguous for 3B.
  - median `grid_share` is 1.0 at NOMML 0–3 and falls to 0.054 at NOMML 12.
- **Exact duplicates:** 1,241 files in this one shard share a `file_hash` with another file.
- **Songs checked by hand:**
  - *Sweet Child O' Mine*: the guitar line is "LEAD TRACK" on **program 62 (Synth Brass)**, so
    neither the program nor the name says guitar.
  - *Smells Like Teen Spirit*: three versions in one shard. Two have the same arrangement, but the
    clean guitar is program 6 (Harpsichord) in one and 27 in the other.
  - *Money*: one version is quantised to a 1/48-beat grid, so it scores `grid_share` 0 and NOMML 11,
    while its `velocity_std` of 0 shows it's sequenced.
