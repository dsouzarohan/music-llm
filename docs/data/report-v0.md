# GigaMIDI data report v0

Generated 2026-12-06T14:23:50+00:00 by `src/data_prep/report.py`. What the columns mean: [src/data_prep/README.md](../../src/data_prep/README.md).

- **Manifest version:** `3181cb11032c` (14 shards)
- **GigaMIDI revision:** `5de331cc8c268f5ccc387731239cfc9cd0a6e17f`
- **Manifest code:** sha256 `e89e6a8b47e1`
- **Settings:** max 16,777,216 bytes, max 500,000 notes, timeout 10.0 s, limit None

## Headline

- 2,136,218 files, 6,734,787 tracks with notes.
- **Guitar (programs 24–31): 787,942 tracks, ~1,031.5M tokens, ~786.8M after exact dedup.** That's 5.2× the ~150.0M unique tokens a 30M model wants, enough for ~157M params.
- All pitched tracks: ~4,040.8M unique tokens (26.9× the 30M target).
- "Guitar" here means the GM program the file claims. 3B's labels will move tracks in and out.

## Files by status

| status | files | share |
|---|---|---|
| ok | 2,098,820 | 98.249% |
| empty | 37,271 | 1.745% |
| parse_error | 126 | 0.006% |
| too_large | 1 | 0.000% |

Most common errors (digits replaced by N):

| status | kind | files |
|---|---|---|
| empty | `` | 37,271 |
| parse_error | `RuntimeError: MiniMidi: Unexpected running status! Get status code: N but previous event l` | 112 |
| parse_error | `RuntimeError: MiniMidi: Unexpected EOF in running status! Cursor would be N bytes beyond t` | 8 |
| parse_error | `truncated: file ends inside track chunk N's header` | 3 |
| parse_error | `RuntimeError: MiniMidi: Division type is not ticks per quarter!` | 2 |
| parse_error | `truncated: track chunk N needs N bytes, N left` | 1 |
| too_large | `N notes` | 1 |

## Instruments

Tracks with notes, by GM program family (drum-channel tracks apart):

| family | tracks | share | notes |
|---|---|---|---|
| Piano | 1,714,340 | 25.5% | 592,253,799 |
| Drums | 1,067,097 | 15.8% | 586,790,912 |
| Guitar | 787,942 | 11.7% | 470,433,049 |
| Ensemble | 599,852 | 8.9% | 141,178,785 |
| Brass | 510,836 | 7.6% | 107,212,039 |
| Reed | 430,750 | 6.4% | 104,883,593 |
| Bass | 420,773 | 6.2% | 166,054,208 |
| Strings | 324,417 | 4.8% | 87,333,934 |
| Pipe | 282,502 | 4.2% | 65,892,990 |
| Organ | 127,985 | 1.9% | 42,325,217 |
| Synth Lead | 126,011 | 1.9% | 32,686,210 |
| Chromatic Percussion | 121,516 | 1.8% | 29,446,767 |
| Synth Pad | 85,115 | 1.3% | 13,977,161 |
| Percussive | 40,216 | 0.6% | 5,477,487 |
| Synth Effects | 38,645 | 0.6% | 7,029,306 |
| Ethnic | 33,252 | 0.5% | 13,365,643 |
| Sound Effects | 23,538 | 0.3% | 1,757,050 |

Guitar tracks by program:

| program | tracks | notes |
|---|---|---|
| 24 | 152,624 | 60,525,349 |
| 25 | 188,775 | 181,747,496 |
| 26 | 56,936 | 20,049,288 |
| 27 | 81,003 | 39,577,345 |
| 28 | 39,451 | 19,541,648 |
| 29 | 99,777 | 48,302,859 |
| 30 | 163,974 | 100,098,563 |
| 31 | 5,402 | 590,501 |

Files by GigaMIDI's drum category:

| Type | files |
|---|---|
| drums-only | 1,285,909 |
| no-drums | 641,378 |
| all-instruments-with-drums | 171,533 |

## Played vs quantised

Per track: GigaMIDI's NOMML (12 = played) against our `grid_share`. `velocity_std_0` counts tracks where every note has the same velocity, i.e. sequenced. NOMML is "unknown" where GigaMIDI's list doesn't have one entry per track.

All tracks with notes:

| nomml_band | grid_band | tracks | velocity_std_0 |
|---|---|---|---|
| quantised (0-11) | on grid (>= 0.9) | 3,812,107 | 1,641,440 |
| played (12) | off grid (< 0.1) | 1,281,235 | 197,213 |
| quantised (0-11) | mixed (0.1-0.9) | 855,396 | 137,469 |
| played (12) | mixed (0.1-0.9) | 644,133 | 35,485 |
| quantised (0-11) | off grid (< 0.1) | 141,833 | 32,364 |
| unknown | on grid (>= 0.9) | 42 | 25 |
| unknown | off grid (< 0.1) | 24 | 1 |
| unknown | mixed (0.1-0.9) | 17 | 0 |

Guitar tracks:

| nomml_band | grid_band | tracks | velocity_std_0 |
|---|---|---|---|
| quantised (0-11) | on grid (>= 0.9) | 433,832 | 185,262 |
| played (12) | off grid (< 0.1) | 151,972 | 72,013 |
| quantised (0-11) | mixed (0.1-0.9) | 131,268 | 22,330 |
| played (12) | mixed (0.1-0.9) | 48,642 | 4,047 |
| quantised (0-11) | off grid (< 0.1) | 22,210 | 3,198 |
| unknown | off grid (< 0.1) | 9 | 0 |
| unknown | on grid (>= 0.9) | 6 | 1 |
| unknown | mixed (0.1-0.9) | 3 | 0 |

## Exact duplicates

Same notes, ignoring TPQN, tempo and leading silence (see the README's hash section).

| what | items | unique | redundant | groups_with_copies |
|---|---|---|---|---|
| files by md5 | 2,098,820 | 2,098,820 | 0 | 0 |
| files by note hash | 2,098,820 | 1,771,724 | 327,096 | 213,675 |
| pitched tracks by note hash | 5,667,690 | 4,454,982 | 1,212,708 | 732,996 |
| guitar tracks by note hash | 787,942 | 599,504 | 188,438 | 122,493 |

## Metadata coverage

Of 2,136,218 files: artist + title on 207,501 (9.7%), MusicBrainz ID on 23,623 (1.1%), a scraped style on 130,877 (6.1%).

| style | files |
|---|---|
| renaissance | 17,605 |
| classical | 17,222 |
| pop | 13,202 |
| baroque | 12,134 |
| traditional | 9,390 |
| italian%2cfrench%2cspanish | 7,608 |
| romantic | 6,959 |
| rock | 6,238 |
| modern | 3,907 |
| metal | 2,622 |
| country | 2,030 |
| alternative-indie,rock | 1,548 |
| pop,rock | 1,457 |
| latino | 1,346 |
| jazz | 1,203 |

## Token estimate

Tokens per note measured by encoding 4,000 random tracks, each on its own, with `data/studio-corpus/tokenized/config/tokenizer.json` (REMI + BPE, vocab 3,500). That tokenizer was trained on guitar only, so the rate for other instruments is rougher.

| group | tracks | notes | tokens | tokens_per_note |
|---|---|---|---|---|
| other_pitched | 2,000 | 624,438 | 2,231,967 | 3.57 |
| guitar | 2,000 | 1,148,309 | 2,517,830 | 2.19 |

| corpus | tracks | notes | tokens | unique_tracks | unique_notes | unique_tokens |
|---|---|---|---|---|---|---|
| guitar | 787,942 | 470.4M | 1,031.5M | 599,504 | 358.8M | 786.8M |
| all pitched | 5,667,690 | 1,881.3M | 5,040.7M | 4,454,982 | 1,508.1M | 4,040.8M |

## Chinchilla check

Rule of thumb: ~20 training tokens per parameter, of which up to 4 passes can repeat the same data. So a 30M model wants ~150.0M unique tokens.

| corpus | unique_tokens | vs_30m_target | supports_params |
|---|---|---|---|
| guitar | 786.8M | 5.2× | ~157M |
| all pitched | 4,040.8M | 26.9× | ~808M |

These are upper bounds: exact dedup only. Near-duplicates (3C) and quality filters will cut them further.
