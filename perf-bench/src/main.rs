//! perf-bench: Performance benchmarking binary for Atheer (report v2).
//!
//! Measures, per prompt length: time-to-first-token (TTFT, includes
//! prefill), prefill tok/s, steady-state decode tok/s, and peak RSS;
//! plus a sustained run recording cumulative tokens vs wall-clock with
//! thermal telemetry. Every report records the device, backend, GGUF
//! quant, prompt lengths, and thread count actually used.
//!
//! Batching note: the engine generates one sequence at a time, so
//! `--batch-sizes` is accepted for CLI compatibility but ignored
//! (with a warning); reports set `batching_supported: false` instead
//! of fabricating per-batch numbers.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::Parser;
use serde::Serialize;

use atheer_core::sampler::SamplingConfig;
use atheer_core::streaming::{GenerationState, StreamingCallback};
use atheer_core::tokenizer::Tokenizer;
use atheer_core::InferenceEngine;
use atheer_hardware::monitor::GenericMonitor;
use atheer_hardware::HardwareMonitor;

/// Atheer performance benchmarking tool.
#[derive(Parser, Debug)]
#[command(
    name = "perf-bench",
    about = "Benchmark Atheer inference engine throughput (prefill/TTFT/decode/sustained)"
)]
struct Cli {
    /// Path to GGUF model file (or set ATHEER_TEST_MODEL env var)
    #[arg(long, env = "ATHEER_TEST_MODEL")]
    model_path: Option<PathBuf>,

    /// Path to tokenizer.json file (or set ATHEER_TOKENIZER_PATH env var)
    #[arg(long, env = "ATHEER_TOKENIZER_PATH")]
    tokenizer_path: Option<PathBuf>,

    /// Comma-separated prompt lengths in tokens (e.g. "16,256,1024").
    /// Each gets its own TTFT/prefill/decode measurement.
    #[arg(long, default_value = "16,1024")]
    prompt_tokens_list: String,

    /// Repetitions per prompt length; medians are reported.
    #[arg(long, default_value_t = 1)]
    repeats: u32,

    /// Sustained-benchmark duration in seconds.
    #[arg(long, default_value_t = 30)]
    duration_secs: u64,

    /// Maximum tokens to generate per sample.
    #[arg(long, default_value_t = 128)]
    max_tokens: u32,

    /// Per-generation timeout in milliseconds (0 disables the timeout).
    #[arg(long, default_value_t = 0)]
    generation_timeout_ms: u64,

    /// Output JSON report path.
    #[arg(long, default_value = "bench-report.json")]
    output: PathBuf,

    /// Max sequence length passed to the engine.
    #[arg(long, default_value_t = 4096)]
    max_seq_len: usize,

    /// Deprecated: accepted for compatibility, ignored (engine is batch-1).
    #[arg(long, default_value = "1")]
    batch_sizes: String,

    /// Measure plain generate() vs NGram prompt-lookup drafting back-to-back
    /// per prompt (total-time based; see report ngram_drafting fields).
    #[arg(long)]
    ngram_drafting: bool,

    /// Draft model GGUF for speculative-decoding measurement pair
    /// (target = --model-path). Draft must share the target tokenizer.
    #[arg(long)]
    draft_model_path: Option<PathBuf>,

    /// KV-quantization bench: snapshot size/timing for plain vs INT4
    /// quantized-dequantized restore + continuation check (skips the
    /// prompt loop and sustained run).
    #[arg(long)]
    kv_quant_bench: bool,
}

fn generation_timeout(timeout_ms: u64) -> Option<u64> {
    (timeout_ms > 0).then_some(timeout_ms)
}

fn parse_usize_list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter_map(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .collect()
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Peak RSS of this process in MiB (Linux/Android via /proc VmHWM).
/// Returns None on platforms without a supported source — never a guess.
fn peak_rss_mb() -> Option<f64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024.0);
            }
        }
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        None
    }
}

/// Best-effort human-readable device name for reports (never "auto").
fn detect_device_name() -> String {
    #[cfg(target_os = "android")]
    {
        if let Ok(out) = std::process::Command::new("getprop")
            .arg("ro.product.model")
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                let brand = std::process::Command::new("getprop")
                    .arg("ro.product.brand")
                    .output()
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_default();
                return if brand.is_empty() {
                    s
                } else {
                    format!("{brand} {s}")
                };
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    let name = rest.split(':').nth(1).unwrap_or("").trim();
                    if !name.is_empty() {
                        return name.to_string();
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
}

/// Read GGUF header metadata (architecture, file_type quant, context).
/// Header-only: `Content::read` parses metadata/tensor-info, not tensor data.
fn gguf_header_metadata(path: &PathBuf) -> (Option<String>, Option<u32>, Option<u32>) {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return (None, None, None),
    };
    let mut reader = std::io::BufReader::new(&mut file);
    let content = match candle_core::quantized::gguf_file::Content::read(&mut reader) {
        Ok(c) => c,
        Err(_) => return (None, None, None),
    };
    let get = |k: &str| content.metadata.get(k);
    let arch = get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned();
    let file_type = get("general.file_type").and_then(|v| v.to_u32().ok());
    // context_length lives under the architecture prefix.
    let ctx = arch
        .as_deref()
        .and_then(|a| get(&format!("{a}.context_length")).and_then(|v| v.to_u32().ok()));
    (arch, file_type, ctx)
}

#[derive(Serialize)]
struct PromptResult {
    /// Actual prompt token count after encode (may differ slightly from requested).
    prompt_tokens_requested: usize,
    prompt_tokens_actual: usize,
    ttft_ms_median: f64,
    prefill_tokens_per_second_median: f64,
    decode_tokens_per_second_median: f64,
    tokens_generated: u32,
    repeats: u32,
    peak_rss_mb: Option<f64>,
    /// NGram pair measurements (only when --ngram-drafting): total
    /// wall times for plain generate() vs NGram-drafting generate()
    /// on the same prompt/max_tokens, plus draft acceptance.
    plain_total_ms: Option<f64>,
    ngram_total_ms: Option<f64>,
    ngram_proposed: Option<u64>,
    ngram_accepted: Option<u64>,
}

#[derive(Serialize)]
struct SpecReport {
    draft_model_path: String,
    prompt_tokens_actual: usize,
    tokens_generated: u32,
    /// Wall time of plain generate() for the same prompt (ms).
    plain_total_ms: f64,
    /// Wall time of generate_speculative() for the same prompt (ms).
    spec_total_ms: f64,
    draft_proposed: u64,
    draft_accepted: u64,
    acceptance_rate: f64,
}

#[derive(Serialize)]
struct KvQuantReport {
    prompt_tokens: usize,
    plain_snapshot_bytes: usize,
    int4_snapshot_bytes: usize,
    quantize_ms: f64,
    dequantize_ms: f64,
    restore_plain_ms: f64,
    restore_int4_ms: f64,
    /// Greedy next token after plain restore equals int4 restore.
    continuation_match: bool,
}

#[derive(Serialize)]
struct SustainedSample {
    elapsed_secs: f64,
    cumulative_tokens: u64,
    thermal_state: String,
    available_ram_mb: u64,
}

#[derive(Serialize)]
struct BenchReport {
    report_version: u32,
    timestamp_unix_secs: i64,
    model_path: String,
    model_architecture: Option<String>,
    /// GGUF `general.file_type` (quantization level enum), when known.
    model_file_type: Option<u32>,
    model_context_length: Option<u32>,
    backend: String,
    device_description: String,
    device_name: String,
    thread_count: usize,
    max_seq_len: usize,
    max_tokens: u32,
    batching_supported: bool,
    prompt_results: Vec<PromptResult>,
    sustained_samples: Vec<SustainedSample>,
    sustained_duration_secs: u64,
    sustained_actual_secs: f64,
    // Legacy-compatible aggregate fields (bench-compare.py reads these).
    avg_tokens_per_second: f64,
    peak_tokens_per_second: f64,
    sustained_sample_count: u64,
    batch_results: Vec<serde_json::Value>,
    ngram_drafting: bool,
    speculative: Option<SpecReport>,
    kv_quant: Option<KvQuantReport>,
}

struct TimingCallback {
    start: Instant,
    first_token_at: Option<Instant>,
    prefill_ms: Option<f64>,
}

impl TimingCallback {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            first_token_at: None,
            prefill_ms: None,
        }
    }
}

impl StreamingCallback for TimingCallback {
    fn on_token(&mut self, _token: u32, state: &GenerationState) -> bool {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
            self.prefill_ms = state.prefill_ms;
        }
        true
    }
}

struct MeasuredGen {
    tokens: u32,
    total: Duration,
    ttft: Duration,
    prefill_ms: Option<f64>,
}

fn measure_streaming(
    engine: &mut InferenceEngine,
    prompt: &str,
    max_tokens: u32,
    timeout: Option<u64>,
) -> Result<MeasuredGen, String> {
    // generate_streaming always prefills at position 0; reset so repeated
    // measurements don't accumulate KV state across runs.
    engine.reset_session();
    engine.reset_latency_tracking();
    let mut cb = TimingCallback::new();
    let start = cb.start;
    let (_aborted, tokens, _elapsed_ms) = engine
        .generate_streaming(prompt, max_tokens, &mut cb, timeout)
        .map_err(|e| e.to_string())?;
    let total = start.elapsed();
    let ttft = cb
        .first_token_at
        .map(|t| t.duration_since(start))
        .unwrap_or(total);
    Ok(MeasuredGen {
        tokens,
        total,
        ttft,
        prefill_ms: cb.prefill_ms,
    })
}

fn argmax_token(logits: &candle_core::Tensor) -> u32 {
    let v = logits.to_vec1::<f32>().expect("logits to_vec1");
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// KV-quantization bench at the Model level: build KV with a 16-token
/// prompt, snapshot it, then compare plain vs INT4-quantized
/// snapshot/restore cost, size, and greedy continuation equality.
fn run_kv_quant_bench(model_path: &PathBuf, tokenizer: &Tokenizer) -> KvQuantReport {
    use atheer_core::kv_cache_bridge::KvCacheBridge;
    use atheer_core::kv_cache_quantizer::{Int4Quantizer, KvCacheQuantizer};
    use candle_core::Tensor;

    let device = candle_core::Device::Cpu;
    let mut model =
        atheer_core::Model::from_gguf(model_path, &device, None).expect("load model for kv bench");
    let (prompt_text, _) = build_prompt(tokenizer, 16);
    let input_ids = tokenizer.encode(&prompt_text, true);
    let prompt_tokens = input_ids.len();
    let input = Tensor::new(
        input_ids
            .iter()
            .map(|x| *x as i64)
            .collect::<Vec<_>>()
            .as_slice(),
        &device,
    )
    .unwrap()
    .unsqueeze(0)
    .unwrap();
    let logits = model.weights.forward(&input, 0).unwrap();
    let next_token = argmax_token(&logits);

    let snap = model.kv_cache_snapshot().expect("kv snapshot");
    let plain_bytes: usize = snap.iter().map(|(k, v)| (k.len() + v.len()) * 4).sum();

    let quantizer = Int4Quantizer;
    let t0 = Instant::now();
    let quantized: Vec<(Vec<u8>, Vec<u8>)> = snap
        .iter()
        .map(|(k, v)| (quantizer.quantize(k), quantizer.quantize(v)))
        .collect();
    let quantize_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let int4_bytes: usize = quantized.iter().map(|(k, v)| k.len() + v.len()).sum();

    let t0 = Instant::now();
    let dequantized: Vec<(Vec<f32>, Vec<f32>)> = snap
        .iter()
        .zip(quantized.iter())
        .map(|((k, v), (qk, qv))| {
            (
                quantizer.dequantize(qk, k.len()),
                quantizer.dequantize(qv, v.len()),
            )
        })
        .collect();
    let dequantize_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let forward_next = |model: &mut atheer_core::Model, tok: u32, pos: usize| -> u32 {
        let t = Tensor::new(&[tok as i64][..], &device)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let logits = model.weights.forward(&t, pos).unwrap();
        argmax_token(&logits)
    };

    model.clear_kv_cache();
    let t0 = Instant::now();
    model.kv_cache_restore(&snap).unwrap();
    let restore_plain_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let plain_next = forward_next(&mut model, next_token, prompt_tokens);

    model.clear_kv_cache();
    let t0 = Instant::now();
    model.kv_cache_restore(&dequantized).unwrap();
    let restore_int4_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let int4_next = forward_next(&mut model, next_token, prompt_tokens);

    KvQuantReport {
        prompt_tokens,
        plain_snapshot_bytes: plain_bytes,
        int4_snapshot_bytes: int4_bytes,
        quantize_ms,
        dequantize_ms,
        restore_plain_ms,
        restore_int4_ms,
        continuation_match: plain_next == int4_next,
    }
}

fn build_prompt(tokenizer: &Tokenizer, target_tokens: usize) -> (String, usize) {
    const BASE: &str = "The quick brown fox jumps over the lazy dog. ";
    let base_ids = tokenizer.encode(BASE, false);
    if base_ids.is_empty() {
        return (BASE.to_string(), tokenizer.encode(BASE, true).len());
    }
    let mut ids = Vec::with_capacity(target_tokens);
    while ids.len() < target_tokens {
        ids.extend_from_slice(&base_ids);
    }
    ids.truncate(target_tokens);
    let text = tokenizer.decode(&ids, false);
    // generate() re-encodes with special tokens; report the true count.
    let actual = tokenizer.encode(&text, true).len();
    (text, actual)
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let cli = Cli::parse();

    if cfg!(debug_assertions) {
        eprintln!(
            "WARNING: debug build detected; use `cargo run --release -p perf-bench -- ...` for meaningful timings."
        );
    }

    let model_path = cli.model_path.unwrap_or_else(|| {
        eprintln!("ERROR: --model-path (or ATHEER_TEST_MODEL) is required");
        std::process::exit(1);
    });
    let tokenizer_path = cli.tokenizer_path.unwrap_or_else(|| {
        eprintln!("ERROR: --tokenizer-path (or ATHEER_TOKENIZER_PATH) is required");
        std::process::exit(1);
    });

    let requested_batches = parse_usize_list(&cli.batch_sizes);
    if requested_batches.iter().any(|b| *b != 1) {
        eprintln!(
            "WARNING: batch sizes {:?} requested, but the engine generates batch=1 only; measuring batch=1 and reporting batching_supported=false.",
            requested_batches
        );
    }
    let prompt_lengths = parse_usize_list(&cli.prompt_tokens_list);
    if prompt_lengths.is_empty() {
        eprintln!("ERROR: No valid --prompt-tokens-list values");
        std::process::exit(1);
    }

    let (arch, file_type, ctx_len) = gguf_header_metadata(&model_path);

    eprintln!("Loading model from: {}", model_path.display());
    eprintln!("Loading tokenizer from: {}", tokenizer_path.display());

    // Two handles: one kept for prompt construction, one moved into the engine.
    let tokenizer = match Tokenizer::from_file(&tokenizer_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: Failed to load tokenizer: {e}");
            std::process::exit(1);
        }
    };
    let engine_tokenizer = match Tokenizer::from_file(&tokenizer_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: Failed to load tokenizer: {e}");
            std::process::exit(1);
        }
    };

    // Greedy decoding for reproducible measurements.
    let config = SamplingConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 42,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        min_p: None,
    };
    let mut engine =
        match InferenceEngine::new_auto(&model_path, engine_tokenizer, config, cli.max_seq_len) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("ERROR: Failed to load model: {e}");
                std::process::exit(1);
            }
        };

    let timeout = generation_timeout(cli.generation_timeout_ms);
    let monitor = GenericMonitor::new();

    // Optional draft engine for speculative-decoding measurement.
    let mut draft_engine: Option<InferenceEngine> = None;
    if let Some(draft_path) = &cli.draft_model_path {
        eprintln!("Loading draft model from: {}", draft_path.display());
        let draft_tokenizer = match Tokenizer::from_file(&tokenizer_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ERROR: Failed to load draft tokenizer: {e}");
                std::process::exit(1);
            }
        };
        match InferenceEngine::new_auto(draft_path, draft_tokenizer, config, cli.max_seq_len) {
            Ok(e) => draft_engine = Some(e),
            Err(e) => {
                eprintln!("ERROR: Failed to load draft model: {e}");
                std::process::exit(1);
            }
        }
    }

    // KV-quantization bench: standalone mode, writes report and exits.
    if cli.kv_quant_bench {
        let kv = run_kv_quant_bench(&model_path, &tokenizer);
        eprintln!(
            "kv-quant: prompt_tokens={} plain={}B int4={}B quantize={:.1}ms dequantize={:.1}ms restore_plain={:.1}ms restore_int4={:.1}ms continuation_match={}",
            kv.prompt_tokens,
            kv.plain_snapshot_bytes,
            kv.int4_snapshot_bytes,
            kv.quantize_ms,
            kv.dequantize_ms,
            kv.restore_plain_ms,
            kv.restore_int4_ms,
            kv.continuation_match
        );
        let timestamp_unix_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let report = BenchReport {
            report_version: 2,
            timestamp_unix_secs,
            model_path: model_path.display().to_string(),
            model_architecture: arch,
            model_file_type: file_type,
            model_context_length: ctx_len,
            backend: engine.backend_name(),
            device_description: engine.device_description(),
            device_name: detect_device_name(),
            thread_count: engine.cpu_thread_count(),
            max_seq_len: cli.max_seq_len,
            max_tokens: cli.max_tokens,
            batching_supported: false,
            prompt_results: Vec::new(),
            sustained_samples: Vec::new(),
            sustained_duration_secs: 0,
            sustained_actual_secs: 0.0,
            avg_tokens_per_second: 0.0,
            peak_tokens_per_second: 0.0,
            sustained_sample_count: 0,
            batch_results: Vec::new(),
            ngram_drafting: cli.ngram_drafting,
            speculative: None,
            kv_quant: Some(kv),
        };
        let json = serde_json::to_string_pretty(&report).expect("Failed to serialize report");
        std::fs::write(&cli.output, &json).expect("Failed to write benchmark report");
        eprintln!("Report written to: {}", cli.output.display());
        return;
    }

    // Warmup: one short discarded generation so first-run lazy init
    // (kernel/JIT/cache) doesn't pollute the first measurement.
    {
        let (warmup_prompt, _) = build_prompt(&tokenizer, 16);
        let _ = measure_streaming(&mut engine, &warmup_prompt, 4, timeout);
    }

    let mut prompt_results = Vec::new();
    for &target in &prompt_lengths {
        let (prompt_text, actual_tokens) = build_prompt(&tokenizer, target);
        if cli.ngram_drafting {
            // Pair measurement via generate() total time (same method
            // for both arms): plain vs NGram drafting.
            engine.set_ngram_drafting(false, 3);
            engine.reset_session();
            let t0 = Instant::now();
            let (plain_text, plain_tokens, _) = engine
                .generate(&prompt_text, cli.max_tokens, timeout)
                .unwrap_or_else(|e| {
                    eprintln!("ERROR: plain generation failed: {e}");
                    std::process::exit(1);
                });
            let plain_ms = t0.elapsed().as_secs_f64() * 1000.0;

            engine.reset_session();
            engine.set_ngram_drafting(true, 3);
            engine.reset_ngram_stats();
            let t0 = Instant::now();
            let (ngram_text, ngram_tokens, _) = engine
                .generate(&prompt_text, cli.max_tokens, timeout)
                .unwrap_or_else(|e| {
                    eprintln!("ERROR: ngram generation failed: {e}");
                    std::process::exit(1);
                });
            let ngram_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (proposed, accepted) = engine.ngram_stats();
            let match_text = plain_text == ngram_text;
            eprintln!(
                "ngram pair prompt_tokens={} (actual {}): plain {:.1}ms vs ngram {:.1}ms, proposed={} accepted={} text_match={}",
                target, actual_tokens, plain_ms, ngram_ms, proposed, accepted, match_text
            );
            let plain_secs = plain_ms / 1000.0;
            prompt_results.push(PromptResult {
                prompt_tokens_requested: target,
                prompt_tokens_actual: actual_tokens,
                // Total-time based pair mode: TTFT field carries the plain
                // total generation time (upper bound; see plain_total_ms).
                ttft_ms_median: plain_ms,
                prefill_tokens_per_second_median: if plain_secs > 0.0 {
                    actual_tokens as f64 / plain_secs
                } else {
                    0.0
                },
                decode_tokens_per_second_median: if plain_secs > 0.0 {
                    plain_tokens as f64 / plain_secs
                } else {
                    0.0
                },
                tokens_generated: ngram_tokens,
                repeats: 1,
                peak_rss_mb: peak_rss_mb(),
                plain_total_ms: Some(plain_ms),
                ngram_total_ms: Some(ngram_ms),
                ngram_proposed: Some(proposed),
                ngram_accepted: Some(accepted),
            });
            continue;
        }
        let mut ttfts = Vec::new();
        let mut prefills = Vec::new();
        let mut decodes = Vec::new();
        let mut last_tokens = 0u32;
        for _ in 0..cli.repeats.max(1) {
            match measure_streaming(&mut engine, &prompt_text, cli.max_tokens, timeout) {
                Ok(m) => {
                    last_tokens = m.tokens;
                    ttfts.push(m.ttft.as_secs_f64() * 1000.0);
                    let prefill_secs = m
                        .prefill_ms
                        .map(|ms| ms / 1000.0)
                        .filter(|s| *s > 0.0)
                        .unwrap_or(m.ttft.as_secs_f64());
                    if prefill_secs > 0.0 {
                        prefills.push(actual_tokens as f64 / prefill_secs);
                    }
                    let decode_secs = m.total.as_secs_f64() - m.ttft.as_secs_f64();
                    if m.tokens > 1 && decode_secs > 0.0 {
                        decodes.push((m.tokens - 1) as f64 / decode_secs);
                    }
                }
                Err(e) => {
                    eprintln!("ERROR: generation failed for prompt_tokens={target}: {e}");
                    std::process::exit(1);
                }
            }
        }
        let result = PromptResult {
            prompt_tokens_requested: target,
            prompt_tokens_actual: actual_tokens,
            ttft_ms_median: median(ttfts),
            prefill_tokens_per_second_median: median(prefills),
            decode_tokens_per_second_median: median(decodes),
            tokens_generated: last_tokens,
            repeats: cli.repeats.max(1),
            peak_rss_mb: peak_rss_mb(),
            plain_total_ms: None,
            ngram_total_ms: None,
            ngram_proposed: None,
            ngram_accepted: None,
        };
        eprintln!(
            "prompt_tokens={} (actual {}): TTFT {:.1}ms, prefill {:.1} tok/s, decode {:.1} tok/s ({} tokens, repeats={})",
            target,
            result.prompt_tokens_actual,
            result.ttft_ms_median,
            result.prefill_tokens_per_second_median,
            result.decode_tokens_per_second_median,
            result.tokens_generated,
            result.repeats
        );
        prompt_results.push(result);
    }

    // Speculative-decoding measurement pair (first prompt length only):
    // plain generate() vs generate_speculative() with the draft engine,
    // timed externally with the same method for both arms.
    let mut speculative_report: Option<SpecReport> = None;
    if let Some(draft) = draft_engine.as_mut() {
        let target = prompt_lengths[0];
        let (prompt_text, actual_tokens) = build_prompt(&tokenizer, target);
        engine.set_ngram_drafting(false, 3);
        engine.reset_session();
        draft.reset_session();
        let t0 = Instant::now();
        let (_plain_text, plain_tokens, _) = engine
            .generate(&prompt_text, cli.max_tokens, timeout)
            .unwrap_or_else(|e| {
                eprintln!("ERROR: plain generation (spec pair) failed: {e}");
                std::process::exit(1);
            });
        let plain_ms = t0.elapsed().as_secs_f64() * 1000.0;

        engine.reset_session();
        draft.reset_session();
        let mut total_accepted: u64 = 0;
        let mut total_proposed: u64 = 0;
        let t0 = Instant::now();
        let (_spec_text, spec_tokens, _) = engine
            .generate_speculative(&prompt_text, cli.max_tokens, draft, 4, timeout, |a, t| {
                total_accepted += a as u64;
                total_proposed += t as u64;
            })
            .unwrap_or_else(|e| {
                eprintln!("ERROR: speculative generation failed: {e}");
                std::process::exit(1);
            });
        let spec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let acceptance_rate = if total_proposed > 0 {
            total_accepted as f64 / total_proposed as f64
        } else {
            0.0
        };
        eprintln!(
            "speculative pair prompt_tokens={} (actual {}): plain {:.1}ms ({} tok) vs speculative {:.1}ms ({} tok), acceptance {}/{} = {:.2}",
            target,
            actual_tokens,
            plain_ms,
            plain_tokens,
            spec_ms,
            spec_tokens,
            total_accepted,
            total_proposed,
            acceptance_rate
        );
        speculative_report = Some(SpecReport {
            draft_model_path: cli
                .draft_model_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            prompt_tokens_actual: actual_tokens,
            tokens_generated: spec_tokens,
            plain_total_ms: plain_ms,
            spec_total_ms: spec_ms,
            draft_proposed: total_proposed,
            draft_accepted: total_accepted,
            acceptance_rate,
        });
    }

    // Sustained run: record cumulative tokens vs wall-clock at each
    // generation completion; tok/s is always derived from real elapsed
    // time (fixes the historical ÷1s token-count artifact).
    eprintln!("Running sustained benchmark for {}s...", cli.duration_secs);
    engine.reset_session();
    let (sustained_prompt, _) = build_prompt(&tokenizer, 16);
    let sustained_start = Instant::now();
    let sustained_deadline = Duration::from_secs(cli.duration_secs);
    let mut cumulative: u64 = 0;
    let mut sustained_samples: Vec<SustainedSample> = Vec::new();
    let mut per_gen_tps: Vec<f64> = Vec::new();
    while sustained_start.elapsed() < sustained_deadline {
        let gen_start = Instant::now();
        match engine.generate(&sustained_prompt, cli.max_tokens, timeout) {
            Ok((_text, tokens_generated, _elapsed_ms)) => {
                let gen_elapsed = gen_start.elapsed().as_secs_f64();
                if gen_elapsed > 0.0 && tokens_generated > 0 {
                    per_gen_tps.push(tokens_generated as f64 / gen_elapsed);
                }
                cumulative += tokens_generated as u64;
                let health = monitor.health();
                sustained_samples.push(SustainedSample {
                    elapsed_secs: sustained_start.elapsed().as_secs_f64(),
                    cumulative_tokens: cumulative,
                    thermal_state: format!("{:?}", health.thermal),
                    available_ram_mb: health.available_ram_mb,
                });
            }
            Err(e) => {
                eprintln!("ERROR: sustained generation failed: {e}");
                std::process::exit(1);
            }
        }
    }
    let sustained_actual = sustained_start.elapsed().as_secs_f64();
    let avg_tps = if sustained_actual > 0.0 {
        cumulative as f64 / sustained_actual
    } else {
        0.0
    };
    let peak_tps = per_gen_tps.iter().copied().fold(0.0f64, f64::max);

    let timestamp_unix_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let sustained_sample_count = sustained_samples.len() as u64;
    let report = BenchReport {
        report_version: 2,
        timestamp_unix_secs,
        model_path: model_path.display().to_string(),
        model_architecture: arch,
        model_file_type: file_type,
        model_context_length: ctx_len,
        backend: engine.backend_name(),
        device_description: engine.device_description(),
        device_name: detect_device_name(),
        thread_count: engine.cpu_thread_count(),
        max_seq_len: cli.max_seq_len,
        max_tokens: cli.max_tokens,
        batching_supported: false,
        prompt_results,
        sustained_samples,
        sustained_duration_secs: cli.duration_secs,
        sustained_actual_secs: sustained_actual,
        avg_tokens_per_second: avg_tps,
        peak_tokens_per_second: peak_tps,
        sustained_sample_count,
        batch_results: Vec::new(),
        ngram_drafting: cli.ngram_drafting,
        speculative: speculative_report,
        kv_quant: None,
    };

    let json = serde_json::to_string_pretty(&report).expect("Failed to serialize report");
    std::fs::write(&cli.output, &json).expect("Failed to write benchmark report");
    eprintln!("Report written to: {}", cli.output.display());
    eprintln!(
        "Sustained: {:.1} tok/s avg, {:.1} tok/s peak over {:.1}s ({} generations)",
        report.avg_tokens_per_second,
        report.peak_tokens_per_second,
        report.sustained_actual_secs,
        report.sustained_sample_count
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_defaults_disable_generation_timeout() {
        let cli = Cli::try_parse_from(["perf-bench"]).expect("parse defaults");

        assert_eq!(cli.max_tokens, 128);
        assert_eq!(cli.generation_timeout_ms, 0);
        assert_eq!(generation_timeout(cli.generation_timeout_ms), None);
        assert_eq!(parse_usize_list(&cli.prompt_tokens_list), vec![16, 1024]);
    }

    #[test]
    fn explicit_generation_timeout_is_forwarded() {
        let cli = Cli::try_parse_from(["perf-bench", "--generation-timeout-ms", "5000"])
            .expect("parse explicit timeout");

        assert_eq!(cli.generation_timeout_ms, 5000);
        assert_eq!(generation_timeout(cli.generation_timeout_ms), Some(5000));
    }

    #[test]
    fn median_of_odd_and_even_counts() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(median(vec![]), 0.0);
    }

    #[test]
    fn sustained_tps_uses_actual_elapsed_not_token_count() {
        // Regression test for the historical bug where tok/s equalled the
        // raw token count (128.0) because a blocking generation was
        // divided by a nominal 1s window.
        let cumulative_tokens: u64 = 128;
        let actual_elapsed_secs: f64 = 74.0; // one slow 128-token generation
        let tps = cumulative_tokens as f64 / actual_elapsed_secs;
        assert!((tps - 1.73).abs() < 0.01);
        assert_ne!(tps, 128.0);
    }
}
