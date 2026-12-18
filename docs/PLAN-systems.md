# Plan (systems track): S1, Measure and fast decode

**Story status: planned** (2026-12-15). Branch `feat/s1-fast-decode`, ships as one PR. This is the
first story of the systems track (`docs/ROADMAP.md` §7). The ML track's plan is `docs/PLAN.md`.
Research behind it: `docs/research/inference-engineering.md`.

## Story

Sampling is slow, and not for the reason you'd expect:

- **186M on an A100:** ~23 ms per token (journal 2026-11-12).
- **30M on the Mac:** 2.6 ms per token (journal 2026-12-03).
- **144M on the Mac:** 9.0 ms per token (journal 2026-12-03).

At batch 1, reading the bf16 weights once takes ~23 µs for 30M and ~145 µs for 144M on an A100.
So we're about 100× slower than the memory-bandwidth floor. Each step runs roughly 1,100 (30M)
to 3,200 (144M) small eager PyTorch ops, and launching them from Python is the cost. The GPU
mostly waits.

There's also a hidden slowdown. Once a sample passes 2048 tokens, `generate()` re-prefills the
whole window on every step (`model.py:279-281`). `sample.py` stops at 576 tokens, so it hasn't
shown up yet. Whole-song generation in phase 5 will hit it.

This story:

1. Builds the measuring stick every later systems story uses.
2. Makes the numbers explain themselves: roofline, ops per step, where the time goes.
3. Removes the per-step overhead with a static KV cache, a compiled decode step and CUDA
   Graphs, the gpt-fast pattern.
4. Fixes long generation.

The current `generate()` stays as the reference that every faster path is checked against.

## Decisions

1. **No model changes.** No new parameters and no change to training, so every existing
   checkpoint still loads and trains exactly as before.
2. **Reference path stays.** `generate(use_cache=False)` and today's `KVCache` path remain as
   the correctness oracle. The fast path is a separate backend, chosen by a flag.
3. **Checkpoints:** the T6 runs, both RoPE models:
   - 30M: `data/runs/2026-12-03/1448-t6-30m-equal-compute`
   - 144M: `data/runs/2026-12-03/1541-t6-186m-equal-compute`

   They're on the Mac; copy them to the Linux box. The Huang path is covered by tests on tiny
   models only.
4. **Hardware:**
   - All timing on the RTX 5070 Ti.
   - The Mac for writing code and checking correctness, plus MPS numbers for comparison.
   - No Lightning spend.
5. **Compare like with like.** Benchmark results are only compared within the same device
   fingerprint (GPU, driver, torch, dtype), like val losses within one `data.val_set`.
6. **Exact vs approximate is labelled.**
   - T2–T3 are exact maths, checked with tolerance tests and greedy-token equality. They are not
     bit-identical.
   - T4's rolling cache is an approximation, and its quality cost gets measured.
   - The new GPU sampler draws from the same distribution through a different random stream, so
     a given seed gives different samples than before.

## Tasks

### T1. Benchmark harness, roofline and inference profiler

**Status:** not started

**Harness:** `src/bench/` plus `scripts/bench.sh <config.toml> [--smoke]`. Matrices live in
`configs/bench/*.toml`.

- **Timing:**
  - CUDA events on the 5070 Ti, `torch.mps.Event` on the Mac.
  - Warmup runs are discarded, and compile time is recorded separately.
  - At least 10 repeats, reporting p50, p95, p99 and the coefficient of variation.
- **Metrics per run:**
  - time to first token (TTFT);
  - time per output token (TPOT) and the gaps between tokens;
  - tokens/s, peak memory;
  - memory-bandwidth utilisation (MBU), i.e. bytes read per step ÷ peak bandwidth;
  - for music: tokens per bar, time to first playable bar, and real-time factor (musical
    seconds per wall second).
- **Output:** one JSON line per matrix cell in `data/bench/<date>/<HHMM>-<name>/results.jsonl`,
  next to an `env.json` fingerprint.

**Roofline:**
- In `src/utils/metrics.py`, add peak memory bandwidth and entries for the RTX 5070 Ti and the
  Mac.
- Add a decode bytes-and-FLOPs model (weights plus KV per step).
- Confirm the 5070 Ti's bf16 tensor TFLOPS, L2 size and shared memory against NVIDIA's
  Blackwell whitepaper.

**Inference profiler:** run `torch.profiler` over a decode loop, reusing the `--profile_steps`
helpers from `train.py`. Report:
- kernels per step;
- µs per launch;
- device busy % of wall time;
- whether any op syncs with the CPU (`torch.cuda.set_sync_debug_mode`).

**Baseline matrix** for today's `generate()`, on the 30M and 144M checkpoints:
- Mac and 5070 Ti;
- batch 1, 4, 16, 64;
- prompt 64 and 1024;
- generating 512 and 4096 tokens. The 4096 run is the one that shows the cliff past 2048.

**Acceptance:**
- [ ] `scripts/bench.sh` runs a matrix and writes results plus fingerprint.
- [ ] `--smoke` runs in `scripts/verify.sh`: CPU, tiny model, 1 repeat, no thresholds.
- [ ] Baseline numbers recorded for both checkpoints on both machines.
- [ ] These questions are answered with measurements:
  - real kernels per step and µs per launch;
  - whether `multinomial` syncs;
  - whether ms/step stays flat as batch grows;
  - the size of the cliff past 2048;
  - whether 30M weights are L2-resident on the 5070 Ti.

### T2. Cheap fixes, each measured on its own

**Status:** not started

- **Last-position logits.** When `targets is None`, compute logits for the last position only.
  Today prefill computes T × 3500 logits and uses one row.
- **bf16 weights for inference.** Cast with `model.to(torch.bfloat16)` instead of autocast over
  fp32 weights. Under autocast, every RMSNorm falls back to its unfused path because the weight
  and input dtypes differ. Logits are cast back to fp32 before sampling.
- **`sample.py`:**
  - warmup before timing;
  - report TTFT, TPOT and tokens/s, not just seconds per sample.

**Acceptance:**
- [ ] Each fix has a before/after row in the bench results, from the same matrix cell.
- [ ] Greedy output with the cache still equals greedy without it. Existing tests pass.
- [ ] In bf16, the change in teacher-forced val NLL relative to fp32 is recorded, and is
  under 0.01 nats.

### T3. Static KV cache and compiled decode

**Status:** not started

A fast decode backend in the style of gpt-fast:

- **Cache layout:**
  - A `StaticKVCache` holding preallocated buffers.
  - The current position is passed as an `input_pos` tensor, not a Python int, so the shapes
    never change.
  - Decode attends over the full buffer, with a mask hiding unwritten slots.
- **Huang static path.** Build the relative bias with a gather, so Huang also runs at a fixed
  shape.
- **GPU sampler.**
  - Temperature, top-k and top-p, then Gumbel-max sampling (`argmax(probs / Exponential(1))`)
    instead of `multinomial`.
  - It runs inside the compiled step, with no CPU sync.
  - Output tokens go into a preallocated buffer instead of `torch.cat`.
- **Compilation:**
  - Decode: `torch.compile(fullgraph=True, mode="reduce-overhead")`, which captures the step
    as a CUDA Graph.
  - Prefill: eager, or compiled for a few bucketed prompt lengths.

**Acceptance:**
- [ ] Parity tests on a tiny model:
  - greedy tokens identical to the reference for 1 and N sequences;
  - logits within tolerance;
  - Huang and RoPE both covered.
- [ ] Recompiles after warmup are zero (`TORCH_LOGS=recompiles`), and there are no graph breaks.
- [ ] 5070 Ti results recorded: ms/token at batch 1 and 64 for 30M and 144M, before and after,
      and the gap to the bandwidth floor (MBU).
- [ ] The profiler shows the per-step launch gap gone.

### T4. Long generation past 2048 tokens

**Status:** not started

Replace "re-prefill every step past the window" with:

- **Strided re-prefill (both Huang and RoPE).** When the window is full, re-prefill the last
  2048 − S tokens, then decode S steps from the cache.
- **Rolling cache (RoPE only).**
  - A ring buffer, with RoPE tables extended past `block_size`.
  - Optionally a few pinned attention-sink tokens at the start.
  - Pinned positions are where phase 5's control tokens will go.

Neither is exactly equal to re-prefill: deeper-layer keys and values were computed while
now-evicted tokens were still visible. So we measure quality on val songs longer than 4096
tokens, against exact re-prefill:
- teacher-forced NLL;
- grammar error rate past 2048;
- ms/token.

**Acceptance:**
- [ ] Quality and speed recorded for:
  - exact re-prefill (the reference);
  - strided re-prefill with S = 128, 512 and 1024;
  - rolling cache, with and without sinks.
- [ ] A default chosen and documented. Exact re-prefill stays available behind a flag.

### T5. Write-up

**Status:** not started

**Acceptance:**
- [ ] `docs/architecture/model-and-training.md` Inference section describes the backends, the
  flags and the long-generation behaviour.
- [ ] Journal entry with the before/after numbers (testing, architecture, inference).
- [ ] Learnings notes added or updated:
  - overhead-, bandwidth- or compute-bound (roofline);
  - CUDA Graphs and static shapes;
  - the KV cache note, updated with rolling caches and attention sinks.
- [ ] AGENTS.md layout and commands list `src/bench/` and `scripts/bench.sh`.
