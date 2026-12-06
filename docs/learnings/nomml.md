# NOMML (Note Onset Median Metric Level)

**One line:** NOMML is the rhythmic grid the typical note in a track sits on. 12 means "no grid":
the track was played by a person, not typed into a grid.

Where it lives: the `NOMML` column in GigaMIDI's Parquet, one value per track. Measured numbers
are in `docs/data/gigamidi.md`.

## The idea

Picture a set of rhythm grids from coarse to fine: beats, eighths, sixteenths, triplets, and so
on. Each grid is a **metric level**.

1. For each note, find the coarsest grid its start time (onset) sits on *exactly*. That's the
   note's category: "beat", "eighth", "sixteenth", …, or "no grid".
2. Take the **median** of those categories over the whole track.

That median is the track's NOMML.

- **Low (0 to ~4):** the notes fit a musical grid, so the track was programmed or quantised. The
  number tells you which grid.
- **12:** most notes fit no grid, so a human played it in real time.
- **-1:** a track with no notes (lyrics, empty named tracks). Confirmed with the manifest.

The exact list of grids behind each number, and whether 12 is the only "expressive" value, still
has to be checked against the GigaMIDI paper.

## Example: the same riff, typed vs played

TPQN 480: a beat is 480 ticks, an eighth 240. The riff is a palm-muted eighth-note chug, like the
verse of *Basket Case*.

**Typed in** (Guitar Pro, piano roll):

| Onset (ticks) | 0 | 240 | 480 | 720 | 960 | 1200 | 1440 | 1680 |
|---|---|---|---|---|---|---|---|---|
| Grid | beat | 8th | beat | 8th | beat | 8th | beat | 8th |

The median is "eighth", so the NOMML is low.

**Played in** on a MIDI guitar or keyboard, not quantised afterwards:

| Onset (ticks) | 0 | 247 | 471 | 726 | 958 | 1203 | 1436 | 1689 |
|---|---|---|---|---|---|---|---|---|
| Grid | beat | none | none | none | none | none | none | none |

The player is never more than ~10 ticks off (1/50 of a beat, barely audible), but almost no note
sits exactly on a grid. The median is "none", so the NOMML is 12.

**Same notes, different NOMML.** It describes how the file was made, not the music.

## What it is not

- **Not a distance.** A note 3 ticks late and one 60 ticks late are both "no grid". NOMML can't
  tell a tight player from a sloppy one.
- **Not the finest detail in the track.** It's a median. A riff of mostly eighths with a
  sixteenth-note fill at the end of each bar still scores "eighth".
- **Swing isn't expressive by itself.** A shuffle like *Pride and Joy*, typed in as triplets,
  sits on the triplet grid and scores low.
- **Timing only.** Velocity (how hard a note is hit), bends, slides and vibrato don't count.

Musically expressive and NOMML-expressive are different things:

| Track | Musically | NOMML |
|---|---|---|
| Chopin nocturne recorded by a pianist (MAESTRO) | expressive: rubato | 12 |
| Gilmour solo transcribed in Guitar Pro (DadaGP) | very expressive: bends, vibrato | low: every note on a 16th or triplet grid |
| Drum loop drawn in a DAW | not expressive | low |

## What it means for us

- A lot of good guitar material is likely to be the Gilmour case: transcriptions with low NOMML
  and expressive phrasing.
- The REMI tokenizer snaps onsets to its own grid, so most of a played track's timing wobble is
  lost at tokenization anyway.
- So NOMML is for counting and filtering ("how much was performed live?"). It doesn't score
  quality. The manifest's "share of notes on a grid" adds a continuous measure next to it.

## Numbers (one validation shard, 328k tracks)

The distribution is U-shaped: most tracks are cleanly quantised or clearly played.

| NOMML | -1 | 0 | 1 | 2 | 3–11 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Share of tracks | 2.2% | 36.5% | 2.6% | 19.6% | 10.6% | 28.5% |

The dataset card says ~28.6% of tracks are expressive, which matches the share at 12.
