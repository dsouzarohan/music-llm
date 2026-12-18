# Inference engineering: research map (2026-12-15)

Research input for planning, not a plan. It maps the owner's 15 inference/GPU/systems topics
onto this codebase and roadmap. Six research passes fed it: repo inventory, GPU kernels,
inference internals and KV cache, batching and serving, quantization and speculative decoding,
distributed/frameworks/profiling. Numbers marked *est* are back-of-envelope. Numbers marked
*measured* come from the journal or from a throwaway check on 2026-12-15.

## 1. The findings that matter most

1. **Decode is overhead-bound, not memory- or compute-bound, by about 100×.**
   - *Measured:* 186M on an A100 took ~23 ms/token (journal 2026-11-12). With the KV cache on
     MPS, 30M takes 2.6 ms/token and 144M 9.0 ms/token (journal 2026-12-03).
   - The bandwidth floor at batch 1 is ~23 µs for 30M and ~145 µs for 144M on an A100 (bf16
     weights ÷ 2 TB/s).
   - One cached decode step is ~1,100 aten ops for 30M and ~3,200 for 144M (CPU profiler,
     view ops included). At ~5–10 µs of dispatch each, that is the whole step time.
   - Further evidence: 144M has 6.3× the weight bytes of 30M but is only 3.5× slower. Much of
     each step's cost doesn't scale with model size.
   - **Consequence:** the first real win is removing per-step overhead: a static KV cache, a
     compiled decode step and CUDA Graphs (the gpt-fast pattern). Until that's done, kernels,
     quantization and GQA can't show a speedup. Expect several to tens of times faster decode
     (*est*).
2. **Generation past 2048 tokens re-prefills on every step.**
   - When the cache fills, `generate()` builds a new cache and prefills the last 2048 tokens
     (`model.py:279-281`). The new cache is full straight away, so this repeats on every later
     token: each step costs a 2048-token prefill.
   - `sample.py` stops at 576 tokens, so we've never hit it. Full-song generation will.
   - Prefill also computes logits for all T positions when only the last row is used
     (`model.py:250`). That wastes ~7 GFLOP per step in this regime at 30M.
3. **Rolling caches are valid only for RoPE.**
   - The Huang path has learned absolute position embeddings that stop at `block_size`, so it
     must keep re-prefilling. It could re-prefill every S tokens instead of every token, an
     approximation.
   - RoPE only needs `rope_tables` extended past `block_size`.
   - A rolling cache never exactly equals re-prefill: deeper-layer k/v were computed while
     evicted tokens were still visible. It's a StreamingLLM-style approximation (attention
     sinks) that needs a quality measurement.
   - Phase 5 control tokens would need pinning, like sinks.
4. **Our block is nearly a stock Qwen3, except for biases.**
   - These already match exactly: RMSNorm, per-head QK-norm before RoPE, neox-style RoPE
     (`rotate_half`), SwiGLU `[gate | value]`, tied embeddings, MHA.
   - Qwen3 has no biases, but ours sit on `attn.proj`, `ffwd.up`, `ffwd.down` and `last`
     (`model.py:77,140,141,206`, checked). Llama allows the o_proj/MLP biases but has no
     QK-norm.
   - **A `bias=False` switch, set at the next retrain, makes every checkpoint a drop-in
     `Qwen3ForCausalLM`.** It would then run unmodified in HF Transformers, vLLM, SGLang,
     nano-vllm, mini-sglang and (through GGUF) llama.cpp, with `prompt_token_ids` and no text
     tokenizer.
   - That gives real external baselines for every benchmark, and a parity test against HF.
   - Without the retrain, dropping the biases gives valid *timing* numbers (biases are <0.1% of
     FLOPs and bytes) but wrong samples. Alternatively, a ~10-line fork of nano-vllm's
     `qwen3.py` adds the biases back.
5. **The roadmap already creates the workloads that make serving real.**
   - Phase 5 primes generation with 1–2 bars plus control tokens. With
     `encode_ids_split: "bar"`, an identical bar always encodes to identical ids, so shared
     prefixes match cleanly at the token level.
   - Phase 5 evals draw K samples per prompt.
   - Phase 6 GRPO draws G samples per prompt, offline, and needs log-probs that match training
     numerics.
   - The Phase 6 A/B listening page is the first interactive consumer: two models side by side,
     latency-sensitive, one user.
   - So batching, prefix sharing (fork) and a server stop being exercises once Phases 5–6 land.
6. **Speculative decoding may be unusually good here, and it's cheap to find out.**
   - The 30M and 144M models share a tokenizer and have nearly equal val loss (1.468 vs 1.458),
     so they likely agree a lot.
   - REMI has predictable stretches, and guitar riffs repeat bar for bar. That suits
     prompt-lookup drafting: copy the continuation of the last matching n-gram, with no draft
     model at all.
   - **First experiment, no decoding loop:** teacher-force both models over the val set and
     compute the acceptance rate α = Σ min(p, q) per position, split by REMI token type. Do the
     same for prompt lookup. That predicts the speedup before any engine code.
   - We found no published work on speculative decoding for symbolic REMI.
7. **Several topics don't pay at our scale. Do them as simulation or reading.**
   - **Tensor parallelism makes 144M slower:** all-reduce latency is about 10× a layer's
     compute at batch 1.
   - **MoE** adds parameters to a model that already overfits.
   - **LoRA-per-style** fragments the data. Control tokens (already planned) are better as the
     product path. Multi-LoRA batching is still a good one-off exercise.
   - **2:4 sparsity** gives no batch-1 gain. **CPU offload** is irrelevant: the KV cache is at
     most ~150 MB per sequence.
   - Honest framing for quantization: at 22.8M/144M it's a learning and quality study, not a
     speed or memory need.

## 2. Model numbers (bf16 unless noted)

| | 30M (8L/512/8H, h=1024) | 144M (24L/768/12H, h=1536) |
|---|---|---|
| Weights | 45.5 MB | 288 MB |
| Embedding / lm_head share (tied, 3500 × C) | 7.9% | 1.9% |
| KV per token = 2·L·C·2 B | 16 KiB | 72 KiB |
| KV per 2048 window | 32 MiB | 144 MiB |
| Decode FLOPs/token (weights) | 45.5 MFLOP | 288 MFLOP |
| Attention FLOPs at ctx 2048 | 33.5 MFLOP (74% of weight FLOPs) | 151 MFLOP (52%) |
| Batch-1 bandwidth ceiling, A100 / 5070 Ti | ~44k / ~20k tok/s | ~6.9k / ~3.1k tok/s |
| Measured today (MPS, eager, cached) | ~390 tok/s | ~110 tok/s |

- **Arithmetic intensity at decode:** weights give ≈ B FLOP/byte at batch B. MHA attention
  gives ≈ 1 FLOP/byte at any B, because each sequence reads its own KV.
- **Ridge points (FLOP/byte):** A100 ~156. RTX 5070 Ti ~98, using 88 TFLOPS dense bf16 with
  fp32 accumulate ÷ 896 GB/s; *confirm against NVIDIA's Blackwell whitepaper*.
- Weight streaming crosses the ridge only at B ≈ 100–150. Decode attention never does. That is
  the whole argument for GQA and KV quantization, and it only bites at large batch.
- **L2 caches:** 5070 Ti ~48 MB (*verify*), A100 40 MB. The 30M bf16 weights nearly fit, and
  int8 fits on both. Benchmarks need to account for L2 residency, or bandwidth utilisation reads
  as >100%.

## 3. Status by area

Status values:
- **done**: in the code.
- **partial**: some of it is in the code.
- **planned**: in the roadmap.
- **none**: absent.

| # | Area | Status | Evidence / where it'd land | Roadmap fit | Hardware |
|---|---|---|---|---|---|
| 1 | GPU fundamentals, roofline | partial (training MFU only) | `metrics.py` has peak FLOPs, no bandwidth, no 5070 Ti/MPS entry, no decode model | 7 (learn) | any |
| 2 | CUDA/Triton kernels | planned | ROADMAP §7: Flex, Triton fused ops, CUDA C++/Rust | 7 | 5070 Ti |
| 3 | Inference internals | partial | prefill/decode split in `generate()`; no compile at inference; autocast over fp32 weights makes every RMSNorm unfused (*measured* warning) | 2 (done), new | 5070 Ti |
| 4 | KV cache | done (basic) | `KVCache` preallocated, B fixed, no paging; re-prefill cliff (§1.2) | 2 (done) | any |
| 5 | Attention optimisation | partial | RoPE → SDPA flash; Huang → dense `(B,H,T,T)` mask, no flash | 7 | 5070 Ti |
| 6 | Batching, scheduling | none | `generate()` accepts B, all callers use 1; no padding, no EOS | → 6 (GRPO) | 5070 Ti |
| 7 | Quantization | none | — | new, eval via 5 | 5070 Ti (FP8/FP4), A100 (int8) |
| 8 | Decoding, speculative | partial | temperature/top-k/top-p only; draft/target pair already exists | new | Mac/5070 Ti |
| 9 | Distributed | none | single GPU | new, mostly simulated | gloo on Mac; 2× L4 for 1 h |
| 10 | Framework study | none | needs `bias=False` to run our model natively | new | A100 for vLLM (sm_120 patchy) |
| 11 | Model/adapter serving | none | `--finetune_from` is full FT only | 5–6 (A/B page) | 5070 Ti |
| 12 | Serving infra | none | CLI and notebook only | 6 (A/B page) | 5070 Ti |
| 13 | Profiling, benchmarking | partial (training) | `--profile_steps`, `device_kernel_time`; `sample.py` has no warmup, no TTFT/TPOT split | cross-cutting | all |
| 14 | Observability, cost | partial (training) | `metrics.jsonl`, credit cost in journal | cross-cutting | 5070 Ti (NVML) |
| 15 | Research extensions | none | block is switch-driven, so variants fit | ablations at retrains | A100 |

## 4. Clusters: one build that teaches many topics

Each cluster is a candidate story. The prerequisites run top to bottom.

**A. Measure (prerequisite for everything)**
- **Build:**
  - `src/bench/` with timing (CUDA events, `torch.mps.Event`, warmup, repeats, p50/p95/p99).
  - A roofline helper that adds `PEAK_BW` to `metrics.py`.
  - An inference profiler that reuses the `--profile_steps` machinery.
  - A JSONL result per matrix cell, plus committed baselines per device fingerprint.
  - A regression check, with `--smoke` in `verify.sh`.
- **Measure:** TTFT, TPOT/ITL, tok/s against batch, MBU, peak memory, ops per step, time to
  first playable bar, real-time factor.
- **Teaches:** areas 1, 13 and 14. It also settles open questions (does `multinomial` sync? is
  the 30M model L2-resident? the true per-op overhead).
- **Cheap probes** to run inside it:
  - the batch sweep (expect flat ms/step);
  - `model.to(bf16)` vs autocast;
  - last-position-only logits;
  - a 4k–8k token generation to show the re-prefill cliff.

**B. Fast single-stream decode (the gpt-fast stage)**
- **Build:**
  - A `StaticKVCache` buffer with an `input_pos` tensor that attends over the full buffer with
    a mask.
  - A static-shape Huang mask via a gather.
  - Sampling with no CPU sync, using Gumbel-max inside the compiled step.
  - bf16 weights.
  - `torch.compile(fullgraph=True, mode="reduce-overhead")` on decode; prefill eager or
    bucketed.
- **Teaches:** areas 3 and 4 (static vs dynamic shapes), graph breaks, recompiles, CUDA Graphs,
  launch overhead.
- **Value:** the biggest real speedup available. Keep the current path as the reference oracle,
  with a parity test (greedy outputs identical, logit max-diff under tolerance).

**C. Long generation**
- **Build:**
  - Strided re-prefill, which works for both Huang and RoPE.
  - A ring buffer, plus a ring buffer with attention sinks (RoPE only).
  - Pinned control-token prefix.
- **Measure:** teacher-forced NLL on val songs longer than 4096 tokens against exact
  re-prefill, grammar error rate past 2048, and ms/token.
- **Teaches:** area 4 (sliding windows, sinks) and RoPE's relative property.
- **Value:** needed as soon as Phase 5 generates whole songs.

**D. Speculative decoding and decoding research**
- **Step 1:** the offline α map (30M vs 144M, prompt lookup, by token type and temperature), in
  the same pass as a logit-lens early-exit probe.
- **Step 2:** a real speculative loop (rollback is just resetting `cache.length`), with a
  chi-squared test that the output distribution matches the target.
- **Step 3:** grammar-constrained decoding via a small REMI DFA. It's approximate in principle,
  but the error rate is already ~0%, so the distortion is negligible.
- **Teaches:** area 8 and the exact-vs-approximate distinction. Partly area 15 (early exit).
- **Hardware:** cheap, mostly Mac/5070 Ti.

**E. Batched engine → scheduler → server**
- **v0:** slot-based continuous batching (~200 lines). Iteration-level join/leave, prompt
  fan-out (prefill once, expand cache to G rows), GPU-side done mask, stop by `max_bars`.
- **v1:** a paged cache and `BlockManager`, refcounts and copy-on-write. Gather + SDPA first,
  then a FlexAttention paged BlockMask.
- **v2:** token-budget chunked prefill, preemption by recompute, prefix caching (hash chain,
  then a radix tree).
- **Workload generator:** Poisson and bursty arrivals, closed loop, a GRPO profile, replayable
  JSONL traces.
- **Server:**
  - FastAPI + SSE in front, one GPU worker process.
  - Admission control returning 429, timeouts, cancellation that frees blocks, health and ready
    checks after warmup, graceful shutdown.
  - Prometheus metrics and NVML joules per bar.
  - A browser player that measures time to first playable bar and buffer underruns.
- **Teaches:** areas 6, 12 and 14, plus the KV memory-management parts of 4.
- **Caveats:**
  - Without EOS or a bar stop, continuous batching buys nothing. Phase 4/5 adding a stop
    condition is a prerequisite.
  - Run the scheduling experiments on 144M on the 5070 Ti: 30M prefill is too cheap for the
    effects to show.

**F. Kernel ladder (Phase 7 track)**
Each rung is tied to a real op in this model. Write and debug on the Mac with
`TRITON_INTERPRET=1`; time on the 5070 Ti.
0. The bench harness from A.
1. Elementwise ops in Triton, CUDA C++ and cuda-oxide.
2. Fused SwiGLU (forward and backward).
3. RMSNorm (forward and backward).
4. The CUDA reduction ladder.
5. Online softmax over V=3500.
6. Fused QK-norm + RoPE.
7. The SGEMM ladder up to tensor cores, at our real shapes.
8. A Triton autotuned matmul with a fused epilogue.
9. Fused linear + cross-entropy.
10. FlashAttention forward/backward.
11. FlexAttention variants.
12. Exact tiled Huang attention, with the skew done in-tile and no T² ever written to memory.
13. The decode path: CUDA Graphs, split-K/FlashDecoding, fused top-k/top-p.
14. Fused int4/fp8 dequant GEMV.
15. Optional, on an H100: TMA/wgmma/FA3.

- **Teaches:** areas 1, 2 and 5.
- **Hardware notes:**
  - The 5070 Ti has ~99 KB of shared memory per block (vs 163 KB on the A100), so tile configs
    tuned for A100/H100 fail.
  - The 5070 Ti has FP8/FP4 tensor cores; the A100 doesn't.
  - FA3/FA4 won't run on sm_120.
  - Nsight Compute needs `NVreg_RestrictProfilingToAdminUsers=0`.
  - Lock clocks for benchmarks.

**G. Quantization ladder**
1. A fake-quant harness: Δval_loss against bits and granularity.
2. Int8 per-channel weight-only (naive dequant is slower, which is the lesson).
3. W8A8 with `torch._int_mm`, plus SmoothQuant folded into RMSNorm gains.
4. Int4 group-wise packing.
5. A fused int4 dequant-matmul in Triton.
6. GPTQ by hand.
7. AWQ-lite.
8. KV cache int8, then KIVI.
9. torchao as the reference.
10. FP8/NVFP4 on the 5070 Ti.

- **Measuring damage:**
  - teacher-forced KL, split by REMI token type;
  - coupled-seed "tokens until first divergence";
  - grammar error rate;
  - symbolic statistics and FMD.

  These are the Phase 5 eval suite, so quantization becomes its first customer.
- **Teaches:** area 7. Run it after B, otherwise the speed results are meaningless.
- Keep the tied embedding/lm_head in bf16 by default.

**H. Frameworks as baselines and reading**
- **Reading order:** nano-vllm → gpt-fast → vLLM v1 (`engine/core.py`, `core/sched/scheduler.py`,
  `core/kv_cache_manager.py`, `block_pool.py`, `worker/gpu_model_runner.py`) → mini-sglang
  (`kvcache/radix_cache.py`) → SGLang → the PyTorch compile stack (`TORCH_LOGS=output_code`)
  → llama.cpp/ggml → HF `cache_utils.py` → TensorRT-LLM last.
- **Running our model** in them depends on finding 1.4 (`bias=False`).
- **Hardware:** vLLM on sm_120 is patchy, so the A100 is the reliable place. llama.cpp is the
  only good Mac-native baseline.
- Note: the Triton *language* and NVIDIA Triton Inference *Server* are unrelated.

**I. Distributed, honestly**
- **Level 0:** an alpha-beta collectives plus roofline simulator, predicting where tensor
  parallelism starts to pay for 30M, 144M and synthetic 1B/7B configs.
- **Level 1:** `torchrun` with gloo on the Mac. Column/row-parallel Linear, a two-stage pipeline
  with bubble counting, sequence parallelism, toy ring attention, toy all-to-all MoE. Check
  correctness against single-process to 1e-5. Gloo timings mean nothing.
- **Level 2:** on the 5070 Ti, PCIe host-device bandwidth and stream overlap.
- **Level 3:** one scripted hour on 2× L4 (~$3): nccl-tests to fit α/β, our tensor-parallel
  code on NCCL, vLLM TP=1 vs TP=2 on 144M against a random ~1–3B Qwen3. It shows TP losing on
  the small model and winning on the big one.
- **Level 4** (optional): ~20 min on 8× H100 for NVLink numbers.
- **Check first:** whether the Lightning plan allows more than one GPU per Studio.
- Keep simulated and measured results clearly labelled.

## 5. Where it meets the existing roadmap

- **Phase 4 retrain = the window for changes that invalidate checkpoints.** The new tokenizer
  means new checkpoints anyway. Bundle cheap 30M ablations or defaults into it:
  - `bias=False` (Qwen3 compatibility);
  - an EOS or end-of-piece token (needed for batching);
  - optional GQA (helps only large-batch GRPO on 16 GB);
  - optional multi-token prediction (Gloeckle found it hurts small models, so ablate it, don't
    adopt it).
- **Phase 5:** long generation (C), batched eval sampling (E v0) and the symbolic eval suite.
  The eval suite doubles as the quality gate for G and approximate methods in C and D.
- **Phase 6:**
  - GRPO rollouts need batched, prefix-sharing, numerically consistent generation (E).
  - The A/B page needs a server (E) and serves two models at once (area 11).
  - Policies as LoRA adapters on one base is the one LoRA case that fits naturally.
- **Phase 7:** already holds F. Clusters A and B don't depend on the architecture settling, so
  they can start now in parallel with Phase 3 data work. The phase-4 retrain doesn't invalidate
  that work, only the parity checkpoints.
- **Phase 2 leftovers:** none block this. `scaling.md` next-step 8 (repetition penalty,
  polyphony guard) belongs with D.

## 6. Disagreements and things to verify

- **Huang priority.** The kernel research ranked the tiled Huang kernel as the biggest real win.
  But RoPE is the default since Phase 2, so for the model we actually sample from, it's a
  learning capstone, not a speedup.
- **Overhead model.** The ~10 µs/op estimate is fitted to two timings; the profiler count
  includes view ops. Cluster A should measure real kernels per step and µs per launch.
- **To confirm:**
  - 5070 Ti bf16 tensor TFLOPS (88 with fp32 accumulate?), L2 size, smem per block;
  - Lightning multi-GPU availability and price;
  - vLLM `logit_bias` ordering relative to temperature (only matters if converting biased
    checkpoints);
  - nano-vllm and vLLM file paths at the commit read.
- The local `data/` tokenizer showed `encode_ids_split: "bar"`. Confirm the Studio corpus
  matches (it should, same pinned miditok).

## 7. Decisions

Decided 2026-12-15:

- Phase 7 becomes the **systems track**, alongside the ML track, with its own plan file
  (`docs/PLAN-systems.md`). The story order S1–S9 is in `docs/ROADMAP.md` §7.
- Clusters map to stories:

  | Cluster | Story |
  |---|---|
  | A + B, and part of C | S1 |
  | D | S2 |
  | F | S3, S7 |
  | E | S4, S6 |
  | G | S5 |
  | H | S8 |
  | I | S9 |
- The Phase 4 retrain bundle lists `bias=False` and an end-of-piece token. They get confirmed
  when Phase 4 is planned.

Still open:

- Whether to spend the ~$3 on a 2× L4 hour (S9).
- Whether the Lightning plan allows more than one GPU per Studio.

## 8. Key references

- **Overhead and roofline:** Horace He, "Making Deep Learning Go Brrrr";
  [gpt-fast](https://github.com/pytorch-labs/gpt-fast) plus the "Accelerating Generative AI II"
  blog.
- **Kernels:**
  - PMPP 4th ed.;
  - [Boehm SGEMM](https://siboehm.com/articles/22/CUDA-MMM);
  - Triton tutorials;
  - GPU MODE lectures;
  - FlashAttention [1](https://arxiv.org/abs/2205.14135) / [2](https://arxiv.org/abs/2307.08691) / [3](https://arxiv.org/abs/2407.08608);
  - [online softmax](https://arxiv.org/abs/1805.02867);
  - [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html);
  - [FlexAttention](https://pytorch.org/blog/flexattention/) + [attention-gym](https://github.com/pytorch-labs/attention-gym);
  - [Liger Kernel](https://github.com/linkedin/Liger-Kernel) as reference answers.
- **KV and serving:**
  - [PagedAttention](https://arxiv.org/abs/2309.06180);
  - [Orca](https://www.usenix.org/conference/osdi22/presentation/yu);
  - [Sarathi-Serve](https://arxiv.org/abs/2403.02310);
  - [SGLang/RadixAttention](https://arxiv.org/abs/2312.07104);
  - [StreamingLLM](https://arxiv.org/abs/2309.17453);
  - [DistServe](https://arxiv.org/abs/2401.09670) (goodput);
  - [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm);
  - [mini-sglang](https://github.com/sgl-project/mini-sglang);
  - [vLLM v1 blog](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html);
  - [batch nondeterminism](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).
- **Quantization:**
  - [LLM.int8](https://arxiv.org/abs/2208.07339);
  - [SmoothQuant](https://arxiv.org/abs/2211.10438);
  - [GPTQ](https://arxiv.org/abs/2210.17323);
  - [AWQ](https://arxiv.org/abs/2306.00978);
  - [Marlin](https://arxiv.org/abs/2408.11743);
  - [KIVI](https://arxiv.org/abs/2402.02750);
  - [torchao](https://github.com/pytorch/ao).
- **Speculative decoding:**
  - [Leviathan](https://arxiv.org/abs/2211.17192);
  - [Chen](https://arxiv.org/abs/2302.01318);
  - [prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding);
  - [EAGLE](https://arxiv.org/abs/2401.15077);
  - [MTP (Gloeckle)](https://arxiv.org/abs/2404.19737);
  - [LayerSkip](https://arxiv.org/abs/2404.16710);
  - [grammar-aligned decoding](https://arxiv.org/abs/2405.21047).
- **Distributed:**
  - [Megatron-LM](https://arxiv.org/abs/1909.08053);
  - [nccl-tests performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md);
  - [Splitwise](https://arxiv.org/abs/2311.18677);
  - [Mooncake](https://arxiv.org/abs/2407.00079).
