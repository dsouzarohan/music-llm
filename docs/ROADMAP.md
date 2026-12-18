# Roadmap

The long-term plan, split into phases. Each phase is one workstream. There are two tracks that
move forward side by side:
- The **ML track** is phases 1–6. Its story in progress is `docs/PLAN.md`.
- The **systems track** is phase 7. Its story in progress is `docs/PLAN-systems.md`.

The owner alternates between the two. Each section below lists where one track waits on the
other.

Background research:
- ML track: `docs/architecture/scaling.md` and the "Scaling music-llm" notes (link in
  `docs/README.md`).
- Systems track: `docs/research/inference-engineering.md`.

**Direction:** take the project through the full modern LLM stack, from pre-training through
SFT and preference tuning to RL, applied to expressive guitar. NotaGen (pretrain → SFT →
CLaMP-DPO) is the reference recipe. The current bottleneck is data, not compute.

| # | Phase | Status |
|---|---|---|
| 1 | Foundations | **done** 2026-11-08: baseline val 3.498 (`docs/journal/2026-11-08.md`) |
| 2 | Modern block and small rebaseline | **done** 2026-12-03: modern block; 30M ≈ 186M at equal compute, data-bound (`docs/journal/2026-12-03.md`) |
| 3 | Data at scale | **in progress**: 3A Know GigaMIDI (`docs/PLAN.md`) |
| 4 | Guitar tokenizer | planned |
| 5 | Transfer and SFT | planned |
| 6 | Preference tuning and RL | planned |
| 7 | Inference and systems (systems track) | **next**: S1 Measure and fast decode (`docs/PLAN-systems.md`) |

## 1. Foundations

Make the training code trustworthy and verifiable before changing what it does.

- A script-driven verification suite (pytest plus a smoke train) that runs locally and in CI.
- Fix the correctness bugs that block sampling and resuming (`docs/known-issues.md`).
- Run config files, per-run metrics logs, and a deterministic val set.
- A first scripted Colab run that measures hardware utilisation (MFU), and a post-fix
  baseline.

**Exit:** `scripts/verify.sh` is green in CI, and a reproducible baseline val loss is recorded.

## 2. Modern block and small rebaseline

Bring the block up to current practice and find out whether depth or data is the bottleneck.

- Compute: Lightning.ai Studio over SSH (`scripts/lightning.sh`, persistent disk), with Colab
  (`scripts/colab.sh`) as the fallback.
- Run layout by date (`runs/<date>/<time>-<name>/checkpoints/{best,last}.pt`), snapshot
  retention and atomic saves.
- RoPE in place of absolute pos-emb + skewed `rel_bias`; `scaled_dot_product_attention` on
  `(B,H,T,D)`; RMSNorm with QK-norm; SwiGLU; tied embeddings; weight-decay groups. This also
  removes the per-head `tril` buffers (#26) and the Python head loop (#23).
- A KV cache for `generate()` (a 512-token sample takes ~108 s on an A100 without one).
- Baseline to beat: val **3.498** on the fixed val set; 12.8% MFU, attention 38% of GPU time.
- Train a ~30M model with many more optimizer steps. Compare it with the 186M baseline at
  equal compute.

**Exit:** a chosen block, and a measured answer to "small model, more steps vs big model".

**Learn:** the RoPE derivation, FlashAttention, MFU.

**Result (2026-12-03):** the full modern block (RoPE, RMSNorm + QK-norm, SwiGLU, tied embeddings)
won the 30M ablations. At the baseline's compute (~3.2e17 FLOPs), 30M and 144M modern models tie
(val 1.468 vs 1.458), and the 30M one gets there on a quarter of the compute, then overfits. Both
overfit after a few passes over the ~46M training tokens: data is the bottleneck, not size.

## 3. Data at scale

Grow the corpus from ~46M tokens to the hundreds of millions of unique tokens a 30M+ model
needs (Chinchilla: ~20 tokens/param, of which ~4 epochs can be repeats), with clean labels and a
song-level split.

**Source:** GigaMIDI v2.0.0 (`Metacreation/GigaMIDI` on Hugging Face, gated, CC BY-NC 4.0):
~2.1M files, ~6.9M tracks, all GM instruments. It already contains Lakh MIDI and MetaMIDI, so
Lakh full is not fetched separately. Lakh Clean stays only to re-score the Phase 2 checkpoints.
DadaGP access was requested and never answered; it's out of scope.

Phase 3 is several stories, each its own `PLAN.md` and PR:

| Story | What | Exit |
|---|---|---|
| **3A** Know GigaMIDI | Fetch, learn the metadata, a resumable per-track manifest (symusic), local POCs and failure drills, data report v0 | A full manifest and a report of what's in GigaMIDI |
| **3B** Guitar labels | Deterministic → fuzzy → TypeSafe Jev tiers for track role (guitar / bass / other) and guitar part (lead / rhythm), a labelling page, ~300 hand labels | Labels on every track, with measured accuracy per tier |
| **3C** Songs, dedup, splits, corpora | Song identity (MBID, MD5, artist + title, note hash), exact and near dedup, seeded song-level split (#30), sampling by song, versioned guitar and all-instrument corpora, tokenizer retrained | Two versioned corpora with a data report |
| **3D** Rebaseline | Re-score the T6 checkpoints on a clean val set, an LR sweep at 30M, first runs on the new corpus, a small scaling grid, the transfer experiment (guitar-only vs all → guitar) | Scaling and transfer curves that set the next model size |

Notes carried into the stories:

- Extraction moves to symusic and GM program numbers, replacing music21 name matching (#29,
  #15, #16). `scripts/stats.sh` is replaced by the scripted data report (#19).
- The dataset-preparation code (manifest, classifier, labelling page, labels, dedup, split,
  corpus builder, report) is checked in as one package, `src/data_prep/`.
- POCs run locally first (Mac, then the Linux box: Ryzen 7 9700X, 64 GB RAM) to find the
  failure modes before the full run. Where the full run happens is decided from measured
  throughput.
- The LR sweep at 30M: with the same 205M tokens, the 50-epoch T5 schedule ended at val 2.294
  and the 325-epoch one was at 1.553 by epoch 49, while its LR was still near peak.
- Only consider a FreeMIDI scraper after these sources are exhausted, and check its ToS and
  robots.txt first.

**Exit:** a deduplicated, versioned corpus with a data report, and scaling and transfer
curves that decide the next model size.

**Learn:** data-constrained scaling, label quality and dedup, scaling laws for transfer.

## 4. Guitar tokenizer

Represent what makes guitar sound like guitar.

- Bends compressed into one event per bend (e.g. `Bend_full`). Today, bends are dropped at
  parse time, even though 32.5% of Lakh guitar tracks have real ones.
- Tab-native tokens (string, fret, slide, palm mute) on DadaGP / PyGuitarPro.
- Ablation: RoPE per musical attribute (onset, pitch class, octave, duration, string),
  following Moonbeam.
- Before it: the Phase 2 T5 probe, splitting RoPE q/k energy by frequency band per token type.
- Prototype in Python. Port the hot path to Rust (PyO3 + maturin) once the format is stable.
- **Retrain bundle.** The new tokenizer makes new checkpoints anyway, so model changes that
  would otherwise invalidate checkpoints go in here:
  - Turn off biases on the Linear layers (`bias=False`). A checkpoint then converts to a stock
    `Qwen3ForCausalLM`, which systems story S8 needs.
  - An end-of-piece token, so generation can stop on its own (S4).
  - Optional 30M ablations: GQA, which shrinks the KV cache for large-batch rollouts, and
    multi-token prediction.

**Exit:** a tokenizer whose encode → decode round trip keeps bends and techniques, and a model
trained on it.

## 5. Transfer and SFT

Turn the base model into a guitar model you can steer.

- Pretrain on all instruments, then continue training on guitar, mixing in some general data
  to avoid forgetting.
- SFT on a curated lead-guitar set with control tokens (genre, artist, role). Generation is
  primed with 1–2 bars.
- Evals: symbolic statistics (pitch-class entropy, scale consistency, polyphony, empty bars,
  groove, playability) and Fréchet Music Distance.
- Uses from the systems track:
  - Whole-song generation past 2048 tokens uses S1's long-generation fix.
  - Eval sampling (K samples per prompt) runs on the S4 batched engine.
  - The eval suite is also the quality gate for approximate inference methods (S2, S5).

**Exit:** a controllable guitar model, and an eval suite that runs on every checkpoint.

## 6. Preference tuning and RL

Optimise for music that is good, not just likely.

- An A/B listening page for the owner's labels.
- DPO on chosen/rejected pairs.
- GRPO with verifiable rewards (in-key ratio, fretboard playability, rhythmic consistency)
  plus a KL penalty. Watch for reward hacking.
- Uses from the systems track:
  - GRPO rollouts (G samples per prompt) run on the S4 batched engine, with prompt fan-out and
    log-probs that match training numerics.
  - The A/B page sits on the S6 server, serving two models side by side.

**Exit:** blind A/B listening prefers the tuned model over the SFT model.

**Learn:** the DPO derivation, GRPO advantages, reward design.

## 7. Inference and systems (systems track)

Make this project a first-principles lab for inference engineering, GPU programming and ML
systems, using our own model and engine.

**Principles:**
- Measure first.
- Keep a reference path for correctness.
- Write a naive version before an optimised one, and use libraries as baselines, not black
  boxes.
- Label simulated results as simulated.
- Most of this runs free on the RTX 5070 Ti (sm_120, 16 GB). Write and debug on the Mac. Rent
  cloud GPUs only where a story says so.

The full topic map is in `docs/research/inference-engineering.md`.

**Why it starts now.** Decode today is limited by per-step overhead (~3,000 eager ops per step),
not by memory bandwidth or compute, by about 100×. The first two stories don't depend on the
architecture, so they don't wait for phase 4.

| Story | What | Needs first | Feeds |
|---|---|---|---|
| **S1** Measure and fast decode | Benchmark harness, roofline numbers and inference profiler; cheap fixes; static KV cache + compiled decode + CUDA Graphs; long generation past 2048 tokens | — | everything below; phase 5 |
| **S2** Decoding research | Acceptance-rate map (30M drafts for 144M, and drafting from the song's own earlier bars, by REMI token type); a speculative-decoding loop with an exactness test; grammar-constrained decoding; early-exit probe | S1 | — |
| **S3** Kernels I | Triton / CUDA C++ / cuda-oxide ladder: elementwise, fused SwiGLU, RMSNorm, reductions, online softmax, fused QK-norm + RoPE | S1 harness | S7 |
| **S4** Batched engine v0 | Slot-based continuous batching, prompt fan-out, stop by bar count or end-of-piece token, workload generator | S1 | phase 5 evals, phase 6 GRPO |
| **S5** Quantization | Fake-quant harness, int8/int4 by hand, fused dequant matmul, GPTQ, AWQ-lite, KV cache quantization, FP8 on the 5070 Ti; damage scored with the eval suite | S1, phase 5 eval suite | — |
| **S6** Paged KV, scheduler, server | Block manager with refcounts, chunked prefill, preemption, prefix cache (hash chain, then radix tree), FastAPI + streaming, admission control, Prometheus/NVML metrics | S4 | phase 6 A/B page |
| **S7** Kernels II | SGEMM ladder up to tensor cores, FlashAttention fwd/bwd, FlexAttention variants, tiled Huang attention, decode kernels, fused dequant GEMV | S3 | — |
| **S8** Frameworks and scale-up | Convert to Qwen3; nano-vllm, vLLM and llama.cpp as baselines; random-weight 1–3B configs to see big-model behaviour on the same engine | phase 4 retrain (`bias=False`) | — |
| **S9** Distributed | Alpha-beta collectives simulator; tensor/pipeline parallelism on gloo on the Mac (correctness only); optional ~1 h on 2× L4 for real NCCL numbers | — | — |

**Backlog, picked up when curious:** multi-LoRA batching, MoE, a routing/autoscaling
simulator, and an H100 session for TMA/wgmma/FA3.

**Ordering:**
- S1 comes first.
- S4 must land before phase 5's eval sampling.
- S6 must land before phase 6's A/B page.
- S8 waits for the phase 4 retrain.
- Everything else floats.

**Exit:** none overall; each story has its own. The track runs for the life of the project.

**Learn:** roofline and overhead-bound vs bandwidth-bound vs compute-bound; prefill vs decode;
CUDA Graphs; KV cache memory; batching and scheduling; FlashAttention; quantization;
speculative decoding.
