# Known issues

Tasks in `docs/PLAN.md` refer to issues by number. When an issue is fixed, add
`**Fixed** (<commit>)` to its line, and leave the number in place so references stay valid.

Found by a code read on 2026-10-17. #1 and the parameter count were verified by running the
code under uv (torch 2.14.1, MPS). Numbers are a rough priority
order.

## Correctness

1. **Fixed** (PR #3). **`RelativeHead` crashes when `T < block_size`** (`model.py:88-96`). `rel_bias.weight` is
   always `(block_size, Dh)`, so `.view(B, T+1, T)` fails. Training never triggers this,
   because windows are always full length. `generate()` from a short prompt does trigger it.
   Fix: use `E = self.rel_bias.weight[-T:]`.
2. **Fixed** (PR #3). **`generate()` ignores `top_k`** (`model.py:242`).
3. **Fixed** (PR #4). **Compiled checkpoints carry an `_orig_mod.` key prefix.** `train.py:180` compiles the model
   and `:333` saves `model.state_dict()`. Loading into an uncompiled model (`model_run.ipynb`)
   fails unless the prefix is stripped.
4. **Fixed** (PR #4). **Resume rebuilds `OneCycleLR` from scratch** (`train.py:238`). Warmup restarts, and the
   scheduler overwrites the restored LR. The scheduler state isn't saved.
5. **Fixed** (PR #4). **`final.pt` lacks `vocab_size` and `hyperparams`** (`train.py:373-381`), unlike `best.pt`.
6. **Fixed** (PR #4). **Last partial accumulation group is under-weighted.** Its loss is still divided by the full
   `grad_accum_steps` (`train.py:260`).
7. **Fixed** (PR #4). **Off-by-one in dataset filters.** `GuitarDataset` (`:27-29`) drops the final valid start,
   and both datasets require `len > block_size+1` where `>=` is correct.

## Data

8. **Train/val leakage.** The split is per track, so different guitar parts of one song land in
   both sets (`tokenizer.py:51-79`). Measured on the rebuilt corpus in #30: ~82% of val files.
9. **Fixed for the split** (PR #5, Phase 2: `--seed`, sorted file list). **Unseeded split.** `tokenizer.py` deletes and rebuilds `splits/`, `train-midi/`,
   `val-midi/`, `augmented/` and `tokenized/` **at import time**, with an unseeded shuffle.
10. **Fixed** (PR #4). **Val windows are random every epoch** (400 samples), so val loss is noisy.
11. **Artists with commas in their names are dropped** by `csv.reader`
    (`midi_extractor.py:46-68`).
12. **Fixed** (PR #5, Phase 2). **`midi_extractor.py:195`:** `song_file=-midi_file_name` is a unary minus on a str, which
    raises TypeError.
13. **Fixed** (PR #5, Phase 2: one row per song, after all parts). **Log block indented inside the `for part` loop** (`midi_extractor.py:235-248`). It logs one
    row per part, and can log `no_guitar_tracks_error` before a later guitar part is found.
14. **Fixed** (PR #5, Phase 2: `DONE_STATUSES`). **Resume checks the wrong status.** It looks for `"no_guitar_tracks"`, but the code writes
    `"no_guitar_tracks_error"`, so no-guitar songs are retried on every resume.
15. **Output filename collisions** when two parts share a `partName`.
16. **Zero-token files** (see #29 for why there are so many) remain in the training set (7 train files and 1 val file in the local
    snapshot).
17. **`dataset_tokenizer.ipynb` cell 3** augments all of `data/midi`, which includes val. If run,
    it leaks augmented val into train.

## Paths / ergonomics

18. **Fixed for `train.py`** (PR #4; `tokenizer.py` and `midi_extractor.py` remain, Phase 3). **Wrong default paths.** The defaults `../../data` (`train.py:44,48`, `tokenizer.py:15`,
    `midi_extractor.py:14`) assume cwd is `src/utils`. That conflicts with the `src.*` imports,
    which need cwd to be the repo root. Always pass `--data_root data --checkpoint_dir data/checkpoints`.
19. **Fixed** (Phase 3A T4): `scripts/stats.sh` removed, replaced by `scripts/data-report.sh`.
    **`scripts/stats.sh` is not runnable.** It has no shebang, uses Jupyter `!python`, contains
    hardcoded `/home/piffs/...` paths, and passes `--vocab_size 3500` while the local tokenizer
    has 3000.
20. **Fixed** (PR #4). **Unused folder paths** in `train.py:78-85`, including the `train_midi` vs `train-midi`
    typo.

## Hygiene / perf

21. **Fixed** (PR #3; `Head` and `mlp_ratio` in PR #5, Phase 2 T3). **Dead or stale code in `model.py`:**
    - unused hyperparameters import
    - unused `Head` class
    - `FeedForward.dropout` is unused
    - the stale "scalar relative bias" comment
    - hardcoded `mlp_ratio=3`
    - no `n_embd % n_head` assert
22. **Fixed** (PR #5, Phase 2 T3: `MusicTransformer.param_groups`). **Weight decay is applied to LayerNorm weights, biases and embeddings.** There are no
    decay / no-decay param groups.
23. **Fixed** (PR #5, Phase 2 T3: one batched SDPA call). **Heads run in a Python loop** with a manual softmax. There is no fused or flash path.
24. **Fixed** (PR #4). **Device-specific autocast and logging.** Autocast and GradScaler are hardcoded to
    `"cuda"`, and "Compiling model for GPU" is printed on every device.
25. **Fixed** (PR #3). **`model_run.ipynb` cell 7** plots the old scalar `rel_bias` shape, so it's stale.
26. **Fixed** (PR #5, Phase 2 T3: no buffers in the state dict). **Checkpoints are ~3× larger than needed.** Each `RelativeHead` registers its causal mask
    `tril` (`block_size²` floats) as a persistent buffer, so it's saved in every checkpoint:
    2048² × 4 B × 12 heads × 24 layers ≈ 4.8 GB of constant data. A 186M checkpoint is 6.7 GB
    instead of ~2.2 GB (weights + AdamW moments), and `save_every = 5` wrote ~80 GB to Drive in
    the T5 baseline. Phase 2's SDPA attention removes the buffer. Since Phase 2 T1, `--keep_last`
    (default 2) caps the `epoch_NNN.pt` snapshots kept on disk.
27. **Fixed** (PR #5, Phase 2). **`profile_report` overstates device time 2–3×** (`src/utils/train.py`,
    `profile_report`). It summed `self_device_time_total` over every `key_averages()` event: torch
    2.14 reports each kernel's time on the kernel and again on the CPU op that launched it, and adds
    GPU-side spans for `record_function` regions and `ProfilerStep`. Result: "device busy 300% of
    wall", and region shares understated. Now `device_kernel_time` sums device-side,
    non-annotation events only. The 2026-11-08 baseline's 38% attention share and 32% busy came
    from the old code.
28. **Fixed** (PR #5, Phase 2: `--song-timeout`, default 120 s). **music21 can hang forever on one
    MIDI file** (`midi_extractor.py`, `process_song`). On 2026-11-29, three songs (Clapton *Tears in
    Heaven.7*, Blondie *Dreaming*, Billy Joel *Pressure*) ran at 100% CPU for 55+ min, one growing to
    16 GB, and stalled their whole artist batch. A SIGALRM timeout now logs them as `timeout_error`,
    and resume skips them.
29. **Half the extracted guitar MIDIs are empty, and bass parts get in** (`midi_extractor.py`, part
    selection by name). The 2026-11-29 rebuild wrote 9,040 files: 4,318 are ~83-byte tracks with a
    part name and 0 notes, 1 is truncated, 4,721 have notes. The empty rate is 45–50% in every
    10-minute window of the run, so it's the extractor, not the machine or the restarts. The Drive
    corpus scales identically (+7.5% files, tokens and augmented files), so it almost certainly had
    the same share; T5 trained on it. Training never sees empty files (datasets drop files shorter
    than one window), but the split, file counts and #16 count them. Matching "guitar" in part
    names also keeps 211 bass-named parts (52 with notes). Phase 3: symusic with GM programs 24–31,
    and skip parts with no notes.

30. **Train and val share songs** (`src/utils/tokenizer.py:55-63`). The split shuffles extracted
    guitar-track files, not songs, so a song's other guitar parts and its other Lakh versions
    (`Enter_Sandman.3`, …) land on both sides. On the 2026-11-29 corpus, grouping files by song name
    (a heuristic, so approximate): 1,133 of the 1,654 val songs also have files in train, which is
    ~2,969 of the 3,616 val files. Val loss partly measures recall of seen songs, and it favours
    capacity and long training. The Drive corpus was split the same way, so every val number so far
    has it; comparisons within one corpus still hold. Fix: split by song (group key from the
    extraction log's `song_file`), then re-score checkpoints on the clean val set.
