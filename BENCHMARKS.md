# Performance Benchmarks

This document records baseline performance numbers for the Atheer inference engine.
All numbers are measured on reference hardware; actual results vary by device.

## Running Benchmarks

### Criterion (model-free microbenchmarks)

```bash
# All microbenchmarks (run without model dependencies)
cargo bench -p atheer-benches

# perf-bench Criterion harnesses (model-free ones only by default)
cargo bench -p perf-bench

# Specific microbenchmark
cargo bench -p perf-bench -- kv_cache_quantize
```

### Criterion (model-dependent benchmarks)

```bash
# All model-dependent benchmarks (requires GGUF file + tokenizer)
ATHEER_TEST_MODEL=/path/to/model.gguf ATHEER_TOKENIZER_PATH=/path/to/tokenizer.json cargo bench -p perf-bench

# Specific model-dependent benchmark
ATHEER_TEST_MODEL=/path/to/model.gguf ATHEER_TOKENIZER_PATH=/path/to/tokenizer.json cargo bench -p perf-bench -- latency
```

### Binary (sustained throughput)

```bash
cargo run --release -p perf-bench -- --model-path model.gguf --tokenizer-path tokenizer.json --duration-secs 120 --batch-sizes 1,4,8
```

## Benchmark Suites

`perf-bench` contains 10 Criterion targets: one model-free (`kv_cache_quantize`) and nine model-dependent. `atheer-benches` contains three additional model-free targets.

### Model-Free (run without GGUF file)

| Bench | File | Measures |
|-------|------|----------|
| `kv_cache_quantize` | `perf-bench/benches/kv_cache_quantize.rs` | Quantize/dequantize throughput (INT8, INT4) at 4K–128K element sizes |
| `kv_cache` | `tests/benches/benches/kv_cache.rs` | KV cache insert/get/truncate/memory operations |
| `ngram_cache` | `tests/benches/benches/ngram_cache.rs` | NGram cache insert/lookup/eviction/large-scale |
| `orchestrator` | `tests/benches/benches/orchestrator.rs` | Orchestrator creation/mode switch/mode query |

### Model-Dependent (require `ATHEER_TEST_MODEL` and `ATHEER_TOKENIZER_PATH`)

| Bench | File | Measures |
|-------|------|----------|
| `throughput` | `perf-bench/benches/throughput.rs` | Cold-start load time and generation tokens/s |
| `latency` | `perf-bench/benches/latency.rs` | P50/P95/P99 decode step latency |
| `checkpoint` | `perf-bench/benches/checkpoint.rs` | Checkpoint save/restore latency at 1K/2K/4K context |
| `memory` | `perf-bench/benches/memory.rs` | Peak RSS at 2K/4K/8K context |
| `sustained` | `perf-bench/benches/sustained.rs` | Long-run throughput and thermal drift |
| `energy` | `perf-bench/benches/energy.rs` | Energy per token |
| `mode_switching` | `perf-bench/benches/mode_switching.rs` | Mode transition latency (Turbo/Balanced/Eco) |
| `thermal_throttling` | `perf-bench/benches/thermal_throttling.rs` | Time-to-throttle under sustained load |
| `thermal_response` | `perf-bench/benches/thermal_response.rs` | Thermal mode-transition latency during generation |

## Measured Baselines (harness v2)

First measured rows from the rebuilt `perf-bench` (report_version 2:
TTFT/prefill/decode split via streaming timestamps, sustained tok/s
from cumulative tokens ÷ actual wall-clock, full run metadata).
Desktop/WSL numbers only — mobile acceptance rows are pending
physical-device runs (see `openspec/changes/gemma4-and-android-gpu-performance/`).

| Date | Device | Backend | Model (quant) | Prompt tok | TTFT | Prefill tok/s | Decode tok/s | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| 2026-12-26 | 12th Gen Intel i5-1235U (WSL2) | cpu | LFM2-700M (Q4_0, file_type=2) | 16 | 16.53 s | 1.0 | 1.6 | 913 MiB |
| 2026-12-26 | 12th Gen Intel i5-1235U (WSL2) | cpu | LFM2-700M (Q4_0, file_type=2) | 932 (req. 1024) | 488.4 s | 1.9 | 1.6 | 1283 MiB |
| 2026-12-27 | 12th Gen Intel i5-1235U (WSL2) | cpu | Gemma-4-E4B-it Q4_0 (google qat, file_type=2) | 15 (req. 16) | 32.9 s | 0.5 | 0.6 | 5888 MiB |
| 2026-12-27 | 12th Gen Intel i5-1235U (WSL2) | cpu | Gemma-4-E2B-it Q4_0 (google qat, file_type=2) | 15 (req. 16) | 18.6 s | 0.8 | 0.7 | 4733 MiB |

Sustained run (same host/model): 32 tokens in 33.3s actual (15s window
overshot by one blocking generation, correctly accounted) = **0.96 tok/s
avg/peak**, thermal `Nominal` throughout. Caveats: WSL2 shared host;
release build uses generic x86_64 target-cpu (no AVX2/FMA rustflags),
so candle's AVX quantized paths are inactive — absolute numbers are a
floor, not representative of native/ARM builds. The prefill figures
(~2 tok/s) indicate a pathological CPU prefill path worth profiling
separately; decode (~1.6 tok/s) is consistent with the pre-v2 harness.

## Feature measurements (speculation / NGram / KV quant)

Measured 2026-12-27 on the WSL2 reference host (i5-1235U, CPU backend,
release builds) after wiring the three prerequisites that previously
blocked task 10.1. All three features are output-invariant by
construction (verified below); wall-time effects on this CPU harness
are reported as measured, including where they are negative.

### NGram prompt-lookup drafting (LFM2-700M Q4_0, prompt 16 tok, 32 out)

NGramCache moved to atheer-core and wired into `generate()`
(sequential verify with early exit; rejected drafts never enter KV).
Pair via `perf-bench --ngram-drafting`: plain **14,411 ms** vs NGram
**12,823 ms** for 32 tokens (within shared-host noise — sequential
verify forwards once per token either way, so no CPU speedup is
expected from drafting alone). Drafts: proposed 4, accepted 3;
output text identical to plain greedy
(`test_ngram_drafting_matches_plain_greedy` asserts equality and
engagement on a repetitive prompt).

### INT4 KV quantization (Gemma-4-E2B Q4_0, 15-token prompt KV)

Via `perf-bench --kv-quant-bench` (Model-level snapshot/restore):
plain snapshot **552,960 B** vs INT4 **69,400 B** (~8× smaller);
quantize 1.27 ms, dequantize 0.74 ms, restore plain 0.55 ms vs INT4
0.38 ms (15-token KV; costs scale ~linearly with cached tokens).
Greedy continuation token after INT4 round-trip **matches** plain
restore exactly.

### Draft speculation (Gemma-4-E2B draft → Gemma-4-E4B target, CPU)

Via `perf-bench --draft-model-path` (same Gemma vocab family):
acceptance **14/18 = 78%** after fixing position accounting in
`generate_speculative` (previously 0/54 with identical-model tests
also failing; identical-draft test now accepts 7/7 with identical
output). Wall time: plain **77.4 s** vs speculative **135.4 s** for
16 tokens — speculative is *slower* on CPU because verification is
sequential (one target forward per token plus draft forwards).
A speedup requires batched verification (one target forward over
the draft chunk), which needs per-position logits from the loaders
(currently last-token only) — tracked as follow-up, not claimed.

## NNAPI status (de-scoped from performance claims)

As of 2026-12-27 (OpenSpec `gemma4-and-android-gpu-performance` task
8.2), NNAPI is excluded from all "beats reference" acceptance
platforms. A code audit
(`openspec/changes/gemma4-and-android-gpu-performance/notes/nnapi-audit.md`)
found quantized GGUF loading is rejected on the NNAPI device in
vendored candle, and the NNAPI storage backend lacks ops required by
the Gemma forward (RMSNorm reduce, cmp/where, `to_dtype`,
index_select). A physical-device NNAPI run remains pending future
hardware availability (task 8.1); no tok/s claim may cite NNAPI until
op coverage lands and is measured on a real device. The Android GPU
acceptance path is Vulkan/wgpu quantized kernels (verified on
lavapipe; physical-device numbers pending, tasks 6.6/10.3).

## KV Cache Quantization Throughput Baseline

*To be populated after `cargo bench -p perf-bench -- kv_cache_quantize` on reference hardware.*

| Operation | 4K elements | 16K elements | 32K elements | 128K elements |
|-----------|-------------|--------------|--------------|---------------|
| INT8 quantize | TBD | TBD | TBD | TBD |
| INT8 dequantize | TBD | TBD | TBD | TBD |
| INT8 roundtrip | TBD | TBD | TBD | TBD |
| INT4 quantize | TBD | TBD | TBD | TBD |
| INT4 dequantize | TBD | TBD | TBD | TBD |
| INT4 roundtrip | TBD | TBD | TBD | TBD |

## Decode Latency Baseline

*To be populated after `ATHEER_TEST_MODEL=... cargo bench -p perf-bench -- latency`.*

| Metric | Value |
|--------|-------|
| P50 decode | TBD |
| P95 decode | TBD |
| P99 decode | TBD |
| Samples | 1000 |

## Checkpoint Latency Baseline

*To be populated after `ATHEER_TEST_MODEL=... cargo bench -p perf-bench -- checkpoint`.*

| Context | Save (ms) | Restore (ms) |
|---------|-----------|--------------|
| 1K | TBD | TBD |
| 2K | TBD | TBD |
| 4K | TBD | TBD |

## Memory Baseline

*To be populated after `ATHEER_TEST_MODEL=... cargo bench -p perf-bench -- memory`.*

| Context | Peak RSS |
|---------|----------|
| 2K | TBD |
| 4K | TBD |
| 8K | TBD |

## Generating Baselines

1. Run on a quiet device (no competing workloads)
2. Use the same GGUF model file for all comparative runs
3. Record device specs (CPU, RAM, OS version) alongside each run
4. Run each benchmark 3 times and report the median
5. Update this file with new numbers after significant code changes
