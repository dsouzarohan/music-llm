# GigaMIDI v2.0.0

The raw source from Phase 3 on. This page records what the dataset contains, measured with
`playground/gigamidi.ipynb`. T2 adds the manifest schema here.

**Status (2026-12-05): sample numbers only.** The tables below come from one validation shard
(`v2.0.0/validation/00000.parquet`, 106,811 files, 328,155 tracks) and a 5,000-file symusic
parse of it. The full counts need a run with `SHARDS = ALL`, which is still to do.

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

**2.1M.** The card mentions both, and the 1.4M figure is leftover v1 text (README line ~410). The
source-links PDF gives the v2 totals:

- **2,463,126** files before dedup;
- **2,136,218** after MD5 dedup;
- ~6.9M tracks according to the card. To be confirmed with the full run.

## Source datasets

There is no per-file source column in the Parquet. The source-links PDF lists 44 subsets with file
counts before dedup. These are the ones that shape the corpus:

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
| `music` | binary | the raw MIDI bytes |
| `md5` | string | file identity; no duplicates in the sample |
| `num_tracks` | uint16 | matches symusic's track count on all 5,000 sampled files |
| `NOMML` | list[int8] per track | Note Onset Median Metric Level, -1 to 12 |
| `NOMML_Instrument` | list[str] per track | coarse instrument group (Piano, Drums, Guitar, …) |
| `Type` / `instrument_category…` | str / int8 | `drums-only`, `no-drums`, `all-instruments-with-drums` |
| `TPQN`, `tempo`, `total_notes`, velocity stats | scalars | `tempo` is a repr string, e.g. `Tempo(time=0, qpm=160, …)` |
| `artist`, `title` | str | sparse, see fill rates |
| `audio_text_matches_mbid`, `_sid`, `_score` | list / float | MusicBrainz matches |
| `music_style_scraped`, `music_styles_curated`, `music_style_audio_text_{Discogs,Lastfm,Tagtraum}` | str / lists | genres |
| `loop_*`, `* (expressive)` | lists | loop annotations; not used by us |

GigaMIDI's own train/val/test split is by file. Phase 3C makes a song-level split instead.

## Fill rates (sample shard)

| Column | Filled |
|---|---:|
| `NOMML` | 100% |
| `MIDI program number (expressive)` (expressive loops) | 46.4% |
| `loop_track_idx` | 39.0% |
| `title` | 9.0% |
| `artist` | 8.9% |
| `music_style_scraped` | 5.7% |
| `audio_text_matches_mbid` | 1.0% |
| `audio_text_matches_sid`, `music_styles_curated`, Discogs / Last.fm / Tagtraum styles | 0% |

`artist` and `title` are rare, and much of what is filled is classical or traditional
(Schütz, Ravenscroft, Bach). So song identity in 3C can't rely on metadata. It needs note-content
hashing, which is what the manifest's hashes are for. Genre labels will be similarly thin. This is
one shard, though: if the shards are ordered by source, the full run may look different.

## Duplicates (sample shard)

- Duplicate MD5 rows: **0**. GigaMIDI is already deduplicated by MD5.
- Files with an MBID: 1,044, of which 61 share it with another file.
- Files with artist + title: 9,552, of which 851 share it with another file.

## Instruments

By `Type`, per file:

| Type | Files | Share |
|---|---:|---:|
| drums-only | 67,290 | 63.0% |
| no-drums | 31,178 | 29.2% |
| all-instruments-with-drums | 8,343 | 7.8% |

From the symusic parse of 5,000 files: 15,788 tracks, of which 2,657 drum tracks and 13,131 pitched.

GM program family, pitched tracks:

| Family | Tracks | Family | Tracks |
|---|---:|---|---:|
| piano | 4,233 | pipe | 656 |
| **guitar** | **1,709** | chrom perc | 330 |
| ensemble | 1,283 | synth lead | 316 |
| brass | 1,114 | organ | 291 |
| reed | 968 | synth pad | 187 |
| bass | 940 | synth fx | 100 |
| strings | 801 | percussive / ethnic / sfx | 203 |

Guitar programs 24–31: 361 / 408 / 121 / 188 / 79 / 205 / 336 / 11, from nylon to harmonics. That's
13% of the pitched tracks in the sample. `NOMML_Instrument` agrees on the order: Piano 84k, Drums
52k, Guitar 37k tracks in the shard.

### Track names (for 3B's tier 2)

- **46% of tracks have a blank name.** For those tracks, tier 1 (the GM program) has to decide.
- Some names end in NUL bytes (`piano\x00`, `grand piano\x00`). Strip them before matching.
- The common names are instrument words (`bass`, `piano`, `drum`, `guitar`, `tenor`, `melody`),
  plus junk: `untitled`, `track 1`, URLs, `winjammer demo`.

## Expressiveness (NOMML, per track)

| NOMML | Share of tracks |
|---:|---:|
| -1 | 2.2% |
| 0 | 36.5% |
| 1 | 2.6% |
| 2 | 19.6% |
| 3–11 | 10.6% |
| 12 | 28.5% |

The card reports ~28.6% expressive tracks, which matches the share at NOMML 12. That suggests
NOMML 12 means "expressive" (onsets off every metric grid level). To do: confirm the threshold in
the GigaMIDI paper before 3B uses it.

`len(NOMML) != num_tracks` for 36 files (0.03%). Treat the per-track lists as unreliable for
those files and recompute from the MIDI.

## Sizes: limits for the manifest's `too_large`

From the 5,000-file sample:

| Measure | p50 | p90 | p99 | p99.9 | max |
|---|---:|---:|---:|---:|---:|
| bytes | 1,188 | 30,909 | 96,997 | 237,516 | 401,127 |
| notes | 150 | 3,783 | 10,933 | 25,543 | 36,394 |
| tracks | 1 | 9 | 25 | 41 | 48 |

- The files are small: the median is a one-track drum loop.
- symusic parsed all 5,000 sampled files without an error.
- A limit around 5 MB / 500k notes would only catch pathological files. Set the final value from
  the full run's tail.

TPQN (ticks per quarter note) varies: 480 (55%), 240, 960, 384, 120, 96, 192, 360. The
tempo-normalised note hash in T2 has to handle this.

## Still to measure on the full set

- File and track totals per split. Confirm ~2.14M files and ~6.9M tracks.
- Whether the fill rates and the drum share above hold across all shards.
- The GM program distribution on a larger, cross-shard sample.
- The metadata CSV: whether its rows match the Parquet one to one on MD5. Its header has the same
  columns as the Parquet minus `music`, plus `file_path`
  (`./Final_GigaMIDI_V1.1_Final/training-V1.1-80%/no-drums/4/<md5>.mid`). That path gives the v1.1
  split and `Type`, not the source dataset, so **no column says which subset a file came from**.
