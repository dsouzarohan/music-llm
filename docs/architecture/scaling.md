# Current model size, results, and what's next

## Where things stand (as of 2026-12-03)

**Default model (Phase 2):** the full modern block (RoPE, RMSNorm + QK-norm, SwiGLU, tied
embeddings), vocab 3500, context 2048, dropout 0.1, batch 64, peak LR 3e-4, OneCycle.

| | 30M | 144M |
|---|---|---|
| Layers / width / heads | 8 / 512 / 8 | 24 / 768 / 12 |
| Params | 22.8M | 144.4M |
| FLOPs/token | 237M | 1,318M |
| A100 80GB, compiled | 480k tok/s, MFU 36.5% | 93k tok/s, MFU 39.3% |

**Best result:** val **1.458** (ppl 4.30) for the 144M model and **1.468** (ppl 4.34) for the 30M
one, at equal compute (~3.2e17 FLOPs), on the rebuilt corpus (val set `e8bb9ed32ff1`). Both
overfit after a few passes over the ~46M training tokens.

**Caveat:** the split is by track, not song, so ~82% of val files share a song with train
(`docs/known-issues.md` #30). Every val number in the table below has this, and it rewards
memorisation. Phase 3 fixes the split.

**Owner's target:** ppl 5–10 (val_loss ~1.6–2.3). The Music Transformer paper reports about
6.3, on a different dataset and tokenization, so treat that number as a rough north star only.
Reached on paper, but see the caveat.

### Run history (val_loss / ppl)

| Date | Data | Model | Best val | Notes |
|---|---|---|---|---|
| 2025-09-13 | GnR, 33 tracks, vocab 8k | small | 8.9 → 11.3 (val rising) | massive overfit |
| 2025-10-01 | + augmentation | small | 4.68 / 108 | |
| 2025-11-20 | Beatles, ~51M tokens | small, rel-attn | 3.19 / 24 | Q=K=V bug |
| 2025-11-28 | 143 artists, 49M tokens, vocab 3000 | small | 3.03 / 21 | Q=K=V bug |
| 2025-12-27 | same, vocab 3500 | 12L/768/2048 | 4.20 / 67 | Q=K=V bug |
| 2025-12-29 | same | 24L, GELU, GPT-2 init | 3.72 / 41 | Q=K=V bug |
| 2026-01-31 | same | 24L, **Q/K/V fixed** | 3.46 / 32 | random val windows |
| 2026-11-08 | same | 24L, Phase 1 fixes, micro-batch 4 | **3.498 / 33.1** | **baseline**: fixed val set (512 windows); 22.2k tok/s, MFU 12.8% on A100 40GB (11.0% with the Phase 2 FLOPs formula) |
| 2026-11-12 | same | 8L/512, old block, 205M tokens | 2.684 / 14.7 | T5 run 1: new training settings only |
| 2026-11-12 | same | 8L/512, modern block, 205M tokens | 2.323 / 10.2 | T5 run 5, now the default |
| 2026-12-03 | **rebuilt**, 147 artists, 46M tokens, seeded split | 8L/512, modern, 205M tokens | 2.294 / 9.91 | T6 reference (T5 run 5 again) |
| 2026-12-03 | rebuilt | 8L/512, modern, 1.33B tokens | 1.468 / 4.34 | T6, best at epoch 74 of 325, then overfits |
| 2026-12-03 | rebuilt | 24L/768, modern, 242M tokens | **1.458 / 4.30** | T6, equal compute with the row above |

**From 2026-11-08 on, val loss is measured on the fixed val set**, so rows after it compare
directly with that baseline. Earlier rows used 400 random val windows per epoch. **From 2026-12-03
on, the corpus is the one rebuilt on the Lightning Studio** (val set `e8bb9ed32ff1`), a different
val set: the reference row shows the shift is small (T5 run 5: 2.323 old, 2.294 new).

**These numbers are not directly comparable across rows.** A BPE token covers more music at
vocab 3500 than at 3000, so the same music produces fewer tokens, and each token carries more
information and is harder to predict. A ppl of 21 at vocab 3000 is not "better" than 32 at vocab
3500.

To compare runs across vocab sizes, normalise per *base* REMI token. Total nats on the val set
divided by the number of un-BPE'd tokens is a vocab-independent number.

## The size problem: 186M params vs 49M tokens

The model is large relative to its data, and it has had very few optimizer steps. Here are the
numbers.

- **Data per parameter.** Chinchilla's rule of thumb is about 20 tokens per parameter, which
  means ~3.7B tokens for 186M params. The corpus has 49M tokens (about 0.26 per parameter), and
  the augmented copies are near-duplicates, not new music.
- **Repetition.** Muennighoff et al. (2023), "Scaling Data-Constrained LMs", found that
  repeating data is nearly as good as fresh data for about 4 epochs, then returns fall off.
  With ~49M unique tokens × 4 epochs ≈ 200M effective tokens, the compute-optimal model is about
  **10M parameters**, roughly 20× smaller than the current one.
- **Optimizer steps.** 50 epochs × ~16 steps is only **800 optimizer updates**. That is very
  few for a 24-layer model. GPT-2-small trained for hundreds of thousands of steps. The val
  curve was still falling when the LR reached ~0, so the schedule ended before the model
  converged.
- **No overfitting yet.** Train 3.17 vs val 3.46 is a small gap. The model is not memorising,
  which fits "undertrained" better than "too little capacity". Adding layers (12 → 24) bought
  about 0.5 nats, but much of that may simply be more parameters receiving updates in the same
  800 steps.

*(The analysis below is from 2026-01-31. Phase 2 ran the experiment it proposes: see the result
after the table.)*

The cheap experiment that follows from this is to **rebaseline at a smaller size with many
more steps.** For example, compare at equal compute:

| | Small | Current |
|---|---|---|
| Layers | 8 | 24 |
| d_model | 512 | 768 |
| Heads | 8 | 12 |
| Context | 1024 | 2048 |
| Params | ~30M | 186M |
| `epoch_len` | larger, for ~10k+ steps | 2000 (800 steps total) |

If the small model matches or beats 3.46, the bottleneck is data and steps, not depth. That
result would also make every later experiment about 6× cheaper.

**Result (Phase 2, 2026-12-03).** Both halves held. New training settings alone took a 30M
old-block model from 3.50 to 2.68, so the baseline was undertrained. At equal compute, 30M and
144M modern models tie (1.468 vs 1.458); the 30M one reaches its best after a quarter of the
budget, then overfits, and the 144M one flattens out over its last ~15 epochs. Neither gets more
out of the data after a few passes, so data is the bottleneck. The ~10M compute-optimal estimate
above is in the right direction: a 30M model is already more than this corpus can feed.

## Next steps, roughly in order

`docs/ROADMAP.md` supersedes this list with a phased plan. The list is kept here for the
detail.

1. **Fix the correctness bugs that block evaluation** (`docs/known-issues.md` #1–#5): short-prompt
   generation, `top_k`, the `_orig_mod.` prefix on compiled checkpoints, and scheduler state on
   resume. Without these, sampling from the current best checkpoint is unreliable.
2. **Make val honest:**
   - Split by song, not by track.
   - Seed the split.
   - Use a fixed val set: deterministic windows (`GuitarDataset`) instead of 400 random ones,
     so epoch-to-epoch val is comparable.
3. **Rebaseline small vs large at equal compute** (above). Log to a file or a tracker so runs
   can be compared.
4. **More data.** The journal plan is a FreeMIDI.org scraper targeting the 148-artist list,
   with SQLite logging, retries, rate limiting and resume. That is the only lever that makes a
   ~186M model sensible.
5. **Tokenizer v2:**
   - `num_velocities=32` and a finer `beat_res`, to capture strums and dynamics.
   - Consider pitch bends; guitar bends matter.
   - Insert BOS/EOS at song boundaries.
   - Retraining BPE changes the vocab, so all old checkpoints become incompatible.
6. **Lead-guitar focus** (journal, 2025-10-01): a monophony or "leadness" filter on extracted
   tracks, or a role token such as `<ROLE=LEAD>` for conditioning. The current extraction mixes
   rhythm and lead parts.
7. **Throughput:**
   - Batch all heads into one `(B, H, T, Dh)` op instead of a Python loop over heads.
   - Optionally share `rel_bias` across heads in a layer, which saves up to 37.7M params at the
     current config.
   - Drop the absolute position embedding as an ablation, since relative attention already
     encodes position.
8. **Sampling quality:** implement top-k / top-p, a repetition penalty, and a polyphony guard
   on decode. All are listed in the journal (2025-10-01).
