# Atheer-Rust

Mobile inference engine for LLMs on iOS and Android.

## Features

- **Multi-backend GPU/NPU acceleration**: Powered by `candle` framework, supporting Metal (iOS GPU), Vulkan (Android GPU: `atheer-accel` GLSL/SPIR-V shaders plus the `candle-core` wgpu/WGSL backend), NNAPI (Android NPU/DSP via NDK FFI), and CoreML/ANE (iOS NPU). Platform-specific probe order: NPU → GPU → CPU. Auto-selection skips CPU until no accelerator is available.
- **Agentic Workflows**: Built-in support for tool-calling definitions, extraction, and autonomous agent loops.
- **Structured Output**: Native grammar-constrained decoding (Pushdown Automaton) guaranteeing valid JSON output.
- **Memory hierarchy**: L1/L2/L3 KV caching with intelligent eviction policies.
- **Cache encryption**: L3 KV cache snapshots encrypted at rest via AES-256-GCM (LZ4 compress → encrypt with random 12-byte nonce, distinct AAD `"atheer-cache-v1"`). Encryption key zeroized on drop. Key resolved at engine init: config key → ephemeral session key → None (L3 disabled).
- **Privacy Modes**: Normal (crash reports, disk caching, full logging), Ephemeral (no disk writes, no logging beyond ring buffer), and Audited (full decision logging for compliance) — controlled via `privacy_mode` on `AtheerConfig`.
- **Dynamic mode switching**: Eco, Balanced, and Turbo modes based on live hardware telemetry (thermal, memory, battery) sampled at 1 Hz.
- **Platform hardware telemetry**: Android JNI bridge for thermal headroom, available memory, and battery level; iOS/macOS telemetry via `objc2` FFI (`IosMonitor` with 1 Hz sampling thread).
- **Performance-per-watt measurement**: Benchmarking infrastructure for throughput, energy, and thermal throttling curves (Criterion benches + perf-bench binary).
- **TLS Certificate Pinning**: MITM-resistant model downloads via custom rustls `ServerCertVerifier`. SHA-256 hashes of peer SubjectPublicKeyInfo are checked against pinned values (dual-pin: Amazon RSA 2048 M04 intermediate CA + huggingface.co leaf). Enabled via `CertificatePinner` builder or `ModelRegistry::with_pinning()`.
- **Prompt Injection Guardrails**: Three-layer defense-in-depth against prompt injection — L1 fast heuristics (pattern matching, Unicode normalization, leetspeak, homoglyphs, proximity scoring via synonym-expanded word pairs) in <100μs, L2 token-level statistical analysis (repetition ratio, entropy anomaly, adversarial suffix detection) in <5ms, L3 output guard (system prompt leakage detection, jailbreak success markers) in <100μs. Default level **Basic** (L1 only), configurable to **Balanced** (L1+L2) or **Strict** (L1+L2+L3). Sidecar JSON file allows overriding/replacing builtin patterns; custom patterns can be appended programmatically.
- **Sandboxed GPU Execution**: `SandboxedGpuBridge` state machine (Idle→Starting→Ready→Crashed→Fallback) with sliding-window crash counters, configurable escalation thresholds, auto-restart, and flat-file crash persistence across sessions. Batch KV inference with auto-flush. Audit logging via `tracing` at every lifecycle transition. FFI callback `on_sandbox_fallback` for app-side visibility. 18 unit tests + 4 compliance attestation tests covering the full probe→batch→crash→fallback chain.
- **Production-ready**: Memory safe (Rust), crash reporting with `atheer-core`, graceful degradation to CPU when accelerators are unavailable.

## Architecture

```
┌──────────────────────────────────────────┐
│           iOS / Android App              │
└────────────────┬─────────────────────────┘
                 │ uniffi FFI
┌────────────────▼─────────────────────────┐
│           atheer-ffi                     │
│    (Swift/Kotlin bindings, sandbox cb)   │
└────────────────┬─────────────────────────┘
                 │
┌────────────────▼─────────────────────────┐
│           atheer-core                    │
│   (Candle inference, model & token)      │
│   [SandboxedGpuBridge — crash escalation]│
└────────┬───────────────────┬─────────────┘
         │                   │
┌────────▼────────┐  ┌────────▼───────────┐
│ atheer-accel   │  │atheer-orchestrator  │
│ (Metal/Vulkan/ │  │(Modes, Grammar,     │
│  NNAPI/CPU)    │  │ Agent Loop)         │
└────────────────┘  └────────┬────────────┘
         │                   │
┌────────▼───────────────────▼─────────┐
│        atheer-memory-bank            │
│   (L1/L2/L3 KV cache, handoff,       │
│    EncryptedStore AES-256-GCM)       │
└──────────────────────────────────────┘
         ▲
         │ health snapshot (1 Hz)
┌────────▼─────────────────────────────┐
│        atheer-hardware               │
│  (GenericMonitor, JNI bridge)        │
└──────────────────────────────────────┘
```

## Quick Start

```bash
# Build the workspace
cargo build --workspace

# Run all tests
cargo test --workspace
```

See platform-specific examples under [Backend Selection](#backend-selection) for iOS (Swift) and Android (Kotlin) configuration.

## Backend Selection

Atheer auto-detects the best available backend for the current device. To override, set `backendType` in `AtheerConfig`:

| Backend     | Platform          | Probe Priority | Notes                            |
|-------------|-------------------|----------------|----------------------------------|
| `cpu`       | Any               | always last    | Fallback, no acceleration        |
| `metal`     | iOS 15+           | iOS: 2nd       | GPU via Candle Metal backend (`Device::Metal`) |
| `vulkan`    | Android 26+       | Android: 2nd   | GPU via custom Vulkan compute shaders (SPIR-V) |
| `nnapi`     | Android 26+       | Android: 1st   | NPU/DSP via NNAPI NDK FFI bindings (device discovery requires API 29+; NDK r30+) |
| `coreml`    | iOS 15+           | iOS: 1st       | ANE via CoreML compatibility detection (real inference requires macOS build) |

When `backendType` is `None` (default), the engine probes backends in platform-specific priority order:
- **iOS**: CoreML (ANE) → Metal (GPU) → CPU
- **Android**: NNAPI (NPU) → Vulkan (GPU) → CPU

### iOS (Swift)

```swift
import AtheerFFI

var config = AtheerConfig()
config.modelPath = "/models/llama.gguf"
config.tokenizerPath = "/models/tokenizer.json"
config.adaptive = true
// Optional: explicitly select backend
// config.backendType = .metal  // Metal GPU
// config.backendType = .coreml // CoreML/ANE (requires macOS build)

let engine = AtheerEngine(config: config)
try engine.initialize()

var request = GenerationRequest(prompt: "Hello")
// To enable structured output:
// request.jsonSchema = "{ \"type\": \"object\" }"
// request.tools = [ToolDefinition(name: "get_weather", description: "...", parametersSchema: "...")]

let response = try engine.generateSync(request: request)
print(response.text)
```

On iOS, the Metal backend delegates tensor operations to `candle_core::Device::Metal`, providing real GPU acceleration for prefill and decode. The CoreML backend detects model compatibility with ANE constraints (architecture, quantization, size) and falls back to Metal for incompatible models.

**iOS hardware telemetry** (thermal, memory, battery) is implemented by `IosMonitor` using `objc2` FFI for Apple targets; validation on physical iOS devices is still pending.

### Android (Kotlin)

```kotlin
import com.aether.ffi.*

val config = AtheerConfig(
    modelPath = "/models/llama.gguf",
    tokenizerPath = "/models/tokenizer.json",
    adaptive = true,
    // backendType = AtheerBackendType.NNAPI  // optional override
)
val engine = AtheerEngine(config)
engine.initialize()

val request = GenerationRequest(
    prompt = "Hello",
    maxTokens = 512u,
    temperature = 0.7f,
    jsonSchema = null,
    tools = listOf()
)

val response = engine.generateSync(request)
println(response.text)
```

### NNAPI NDK Backend (Android NPU/DSP)

The NNAPI backend provides acceleration via Android's Neural Networks API using raw NDK FFI bindings declared in `atheer-accel/src/nnapi_ndk.rs` (32 extern functions covering the full inference pipeline). The module also includes a full NNAPI graph compiler with 10 supported operation codes:

| Stage | NNAPI API | Implementation |
|-------|-----------|----------------|
| **Device discovery** | `ANeuralNetworks_getDeviceCount`, `getDevice`, `getDeviceName`/`getDeviceType` | `NnapiExecutor::probe()` — enumerates accelerators, returns `None` if no NNAPI runtime available |
| **Graph construction** | `ANeuralNetworksModel_create`, `addOperand`, `addOperation`, `setOperandValue` | `NnapiGraphBuilder` — operand/operation graph with validation, `NnapiOperation` enum with 10 variants |
| **Supported operations** | `ANEURALNETWORKS_ADD`, `MUL`, `FULLY_CONNECTED`, `SOFTMAX`, `LOGISTIC`, `RELU`, `TANH`, `CONCATENATION`, `RESHAPE`, `CONV_2D` | `NnapiOperation::to_nnapi_code()` — maps each variant to its NDK constant with operand validation |
| **Compilation** | `ANeuralNetworksCompilation_create`, `setPreference` (`SUSTAINED_SPEED`), `finish` | `NnapiGraphBuilder::compile()` → `NnapiCompiledModel` |
| **Execution** | `ANeuralNetworksExecution_create`, `setInput`/`setOutput`, `compute` | `NnapiCompiledModel::execute()` with multi-input/output buffer support and automatic cleanup |

**Build requirements:**
- NDK r30+ at `$ANDROID_NDK_HOME` (CI installs 30.0.16248370)
- Compile target API 26+; NNAPI device discovery requires Android 10 / API 29+ at runtime
- Cross-compilation: `cargo ndk -t arm64-v8a --platform 26 build -p atheer-accel`

**Status (2026-12-27, OpenSpec `gemma4-and-android-gpu-performance`):** NNAPI is **de-scoped from performance claims**. Code audit (`openspec/changes/gemma4-and-android-gpu-performance/notes/nnapi-audit.md`) found quantized GGUF tensors are rejected at load on the NNAPI device (`quantized tensors are not supported on NNAPI` in vendored candle) and the NNAPI storage backend lacks ops the Gemma forward needs (reduce/RMSNorm, cmp/where, `to_dtype`, index_select). The committed Android GPU path is Vulkan/wgpu quantized kernels; NNAPI probing/selection remains in place but must not be cited for tok/s claims until op coverage lands and is validated on physical hardware.

### Vulkan Backend (Android GPU)

The Vulkan backend accelerates matrix-vector multiplication and attention using custom GLSL compute shaders compiled to SPIR-V at build time via `naga`:

| Shader | File | Purpose |
|--------|------|---------|
| GEMV | `atheer-accel/shaders/gemv.glsl` | Quantized int8 matrix-vector multiply (DP4A-style) for the decoder's feed-forward layers |
| Attention | `atheer-accel/shaders/attention.glsl` | Flash attention-style softmax + query-key matmul |

Shaders are compiled via a `build.rs` step and dispatched through the existing `VulkanContext` compute pipeline. The backend falls back to CPU when Vulkan is unavailable.

### Runtime Mode Switching

The engine automatically switches between Turbo, Balanced, and Eco modes using real-time thermal, memory, and battery telemetry:

```swift
// Override mode manually
try engine.setMode(.turbo)

// Read current mode (from orchestrator)
let currentMode = engine.modeChangeCount > 0 ? "eco/balanced/turbo" : "balanced"
```

**Roadmap** — hardware telemetry accessor methods (`getHardwareThermal`, `getAvailableRamMb`, `getBatteryLevel`) are planned for a future release to support custom monitoring in application code.

## Thermal Throttling

Atheer continuously samples hardware telemetry at 1 Hz and adjusts the inference mode:

| Thermal State | Action                                    |
|---------------|-------------------------------------------|
| Nominal (<40°C)| Turbo mode — max throughput               |
| Warm (40-45°C)| Balanced mode — reduced speculation        |
| Critical (>45°C)| Eco mode — NGram cache, minimal power     |

On devices with insufficient RAM (<800 MB) or low battery (<20% on battery), the orchestrator also downgrades to Eco mode regardless of thermal state. Mode transitions are logged via `tracing::info!`.

## Hardware Telemetry

Atheer continuously samples device hardware state at 1 Hz through a dedicated background thread managed by `GenericMonitor` in the `atheer-hardware` crate. The latest `HealthSnapshot` is exposed to the orchestrator for real-time mode selection.

### Android (JNI Bridge)

On Android, telemetry is read via JNI calls through `atheer-hardware/src/android.rs`:

| Metric | Java API | Rust function |
|--------|----------|---------------|
| **Thermal headroom** | `ThermalManager.getThermalHeadroom()` (API 30+) | `thermal_headroom()` — returns time-to-throttle in seconds; `None` means unknown |
| **Available memory** | `ActivityManager.MemoryInfo.availMem` / `totalMem` | `memory_mb()` — returns available and total MB |
| **Battery level** | `BatteryManager.getIntProperty(BATTERY_PROPERTY_CAPACITY)` | `battery_info()` — returns level (0–100) and charging status |
| **Charging status** | `BatteryManager.getIntProperty(BATTERY_PROPERTY_IS_CHARGING)` | |

The JNI bridge stores the `JavaVM` and `Context` in `OnceLock` globals. Each sampling call attaches the current thread via `attach_current_thread()` (auto-detaches on drop). Your application **must** call `init_jni()` early during startup (e.g., `Application.onCreate()`) with the JVM reference and application context.

### iOS / macOS (objc2 — requires macOS)

iOS hardware telemetry reads thermal, memory, and battery state via `objc2` FFI:

| Metric | API | Rust function |
|--------|-----|---------------|
| **Thermal state** | `NSProcessInfo.processInfo.thermalState` | `read_thermal_state()` → `ThermalState` (Nominal/Fair/Serious/Critical) |
| **Available memory** | `os_proc_available_memory()` C FFI | `read_memory()` → `(available_mb, total_mb)` |
| **Total memory** | `NSProcessInfo.processInfo.physicalMemory` | |
| **Battery level** | `UIDevice.batteryLevel` (0.0–1.0) | `read_battery()` → `(level 0–100, is_on_battery)` |
| **Battery state** | `UIDevice.batteryState` (charging/discharging/full) | |

The `IosMonitor` struct spawns a dedicated 1 Hz sampling thread and implements the `HardwareMonitor` trait. Module gated behind `#[cfg(any(target_os = "ios", target_os = "macos"))]` — requires macOS build environment with Xcode CLI tools.

```bash
# Build requirement: Xcode Command Line Tools
xcode-select --install
```

### Health Snapshot → Mode Selection

```
┌─────────────────────────────┐
│     GenericMonitor          │
│  (1 Hz sampling thread)     │
├─────────────────────────────┤
│ Thermal → ThermalState      │
│ Memory  → MemoryStatus      │
│ Battery → PowerState        │
│            + timestamp      │
└──────────┬──────────────────┘
           │ Arc<Mutex<HealthSnapshot>>
┌──────────▼──────────────────┐
│ Orchestrator::select_mode() │
│  (consumes latest snapshot) │
└─────────────────────────────┘
```

## Testing

The workspace contains **820 tests** across all crates, verified via `cargo test --workspace` (0 failed, 8 ignored):

| Crate | Test Count | Scope |
|-------|-----------|-------|
| `atheer-accel` | 58 | Backend creation, auto-selection (accelerator over CPU), forward pass, fallback, quantization, probe order, CoreML compatibility |
| `atheer-core` | 285 (3 ignored) | Model loading, KV cache, block manager, accuracy, security, lifecycle, streaming, session management, multi-turn conversation, **sandbox bridge (18 tests)**, **certificate pinning (8 tests)**, **prompt injection guardrails (42 tests)** |
| `atheer-ffi` | 45 | Config roundtrip, backend type conversion, engine lifecycle, guardrail FFI, privacy FFI, checkpoint lifecycle, **sandbox engine integration (4 tests)** |
| `atheer-hardware` | 8 | Monitor creation, sampling thread, health status edge cases, iOS telemetry |
| `atheer-memory-bank` | 40 | L1/L2/L3 cache, EncryptedStore (AES-256-GCM), handoff protocol, alignment scoring, VRAM monitoring |
| `atheer-orchestrator` | 84 | Mode switching, NGram cache, grammar PDA, thermal model, eco/balanced/turbo |
| Integration (tests crate) | 38 | NGram cache, Eco mode, mode switching with telemetry, property-based fuzz tests |
| `atheer-fuzz` | 4 | Fuzz-resistant KV cache, token, config parsing |
| `candle-core` | 170 | Vendored upstream tests plus Atheer Vulkan/NNAPI/Metal paths |
| `candle-coreml` | 16 | Vendored CoreML model integration |
| `candle-transformers` | 23 | Vendored upstream tests plus Atheer KV-cache patches |
| Doc tests | 47 | Documentation examples across the workspace |

Eight tests are ignored: three `atheer-core` tests that require a real GGUF model or an unsupported KV-cache snapshot path, and five doc tests.

Both `cargo clippy --workspace -- -D warnings` and `cargo clippy --workspace --all-targets -- -D warnings` are clean.

To run the full atheer-core test suite with a real model (including 10 model-dependent tests that otherwise skip gracefully):

```bash
# One-time download (~350 MB)
scripts/download-test-model.sh

# Run all integration tests
ATHEER_TEST_MODEL=./models/LFM2-700M-Q4_0.gguf cargo test -p atheer-core
```

**CI**: The `.github/workflows/ci.yml` workflow runs `cargo check`, lint, and unit tests on every push/PR to `main`. Model-dependent integration tests run on every push to `main` (plus schedule and manual dispatch) with a cached GGUF model.

## Benchmarking

Atheer includes a `perf-bench` binary for measuring throughput, energy, and thermal behavior:

```bash
# Basic throughput benchmark (release build)
cargo run --release -p perf-bench -- \
  --model-path model.gguf \
  --tokenizer-path tokenizer.json \
  --batch-sizes 1,4,8

# Sustained 5-minute test with thermal monitoring
cargo run --release -p perf-bench -- \
  --model-path model.gguf \
  --tokenizer-path tokenizer.json \
  --duration-secs 300

# Compare two runs
python tools/bench-compare.py before.json after.json
```

The binary outputs a machine-readable JSON report (`bench-report.json` by default) with per-batch and sustained power samples. `--max-tokens` controls sample length (default 128), and `--generation-timeout-ms` defaults to `0` (disabled). Criterion bench harnesses are also available under `perf-bench/benches/` for CI integration.

```bash
cargo bench -p perf-bench
```

## Crates

| Crate | Description | Tests |
|-------|-------------|-------|
| `atheer-core` | Core inference engine (powered by `candle` and `tokenizers`) + privacy mode + guardrails + sandbox | 285 |
| `atheer-ffi` | FFI bindings via uniffi (Swift/Kotlin) | 45 |
| `atheer-accel` | Hardware acceleration backends (Metal, Vulkan, NNAPI, CoreML, CPU) | 58 |
| `atheer-orchestrator` | Mode selection, grammar sampling, and agent execution loop | 84 |
| `atheer-hardware` | Platform hardware telemetry (thermal, memory, battery) | 8 |
| `atheer-memory-bank` | KV cache hierarchy (L1/L2/L3 with handoff) + `EncryptedStore` (AES-256-GCM) | 40 |
| `perf-bench` | Performance-per-watt benchmarking binary and model-dependent Criterion harnesses | 2 unit tests + 10 benches |
| `atheer-benches` (tests/benches) | Model-free Criterion microbenchmarks (kv_cache, ngram_cache, orchestrator) | 3 benches |

## Requirements

- Rust 1.87+
- iOS 15+ (Metal, CoreML detection)
- Android API 26+ for Vulkan; NNAPI device discovery requires API 29+
- NDK r30+ for NNAPI cross-compilation (`$ANDROID_NDK_HOME`; CI uses 30.0.16248370)
- `cargo ndk` for Android builds
- macOS: Xcode Command Line Tools for iOS/macOS telemetry compilation (`objc2` FFI)
  ```bash
  xcode-select --install
  ```

## Completed Work

### KV Cache Encryption (V2/V3) ✅

AES-256-GCM encryption for L2/L3 KV cache snapshots at rest, completed July 2026:

1. **`EncryptedStore` struct** — wraps `L3CompressedStorage` with encrypt-on-write / decrypt-on-read. Format: `[12 B random nonce || AES-256-GCM ciphertext + tag]`. LZ4 compresses before encrypting, never reverses order.
2. **`MemoryBank` integration** — `l3` field changed to `Option<EncryptedStore>`, `encryption_key` stored as `Option<Box<[u8; 32]>>` for zeroize-on-drop, `set_l3_storage()` method for deferred initialization.
3. **Key resolution** — at `AtheerEngine::new()` time: `config.cache_encryption_key` (if 32 bytes) → ephemeral session key (if `checkpoint_dir` set) → `None` (L3 unavailable).
4. **`AtheerConfig.cache_encryption_key`** — `Option<Vec<u8>>` field (default `None`) for apps to provide a persistent key.
5. **6 unit tests** — encrypt/decrypt roundtrip, wrong key fails, corrupted file fails, nonce uniqueness, large payload, empty payload. All 40 memory-bank tests pass.

**Architecture distinction**: KV cache tier-3 snapshots use `EncryptedStore`. Engine-level model checkpoint save/restore continues using plain `L3CompressedStorage` (checkpoint data is not KV cache context).

### CoreML/ANE Production Inference ✅

The `CoreMLBackend` now supports real ANE inference via `candle-coreml` integration (behind the `coreml` feature flag). Key deliverables:

1. **`ANECompatibility` struct** — per-layer-type heuristics with model size ceiling (200M params), quantization whitelist (`q4_k_m`, `q4_k_s`, `f16`, `f32`), per-layer flags (matmul, embedding, silu, rms_norm, conv2d, add supported; softmax, layer_norm, gelu fall back to GPU), and M3+ enhanced support (RoPE, softmax, gelu).
2. **`CoreMLBackend::with_model()`** — cfg-gated constructor that loads an `.mlpackage` into `candle_coreml::CoreMLModel`.
3. **ANE→Metal→CPU fallback chain** — ANE path via `candle_coreml::CoreMLModel::forward()`, fallback to `candle_core::Device::Metal`, then CPU one-hot.
4. **`catch_unwind` protection** — ANE forward panics are caught gracefully.
5. **Caching** — compatibility computed at load time and stored on the `CoreMLBackend` instance.
6. **16 unit tests** — all passing (20 with pre-heat tests, cfg-gated).

**Remaining**: Validate the ANE path on physical iOS devices. `candle-coreml` is already vendored in-tree as a path dependency, and the `coreml` feature is forwarded through `atheer-ffi` for mobile builds.

### ANE Compilation Pre-Heat (P5) ✅

Background ANE compilation pre-heat to eliminate cold-start ANE inference latency, completed July 2026:

1. **`CoreMLBackend::for_preheat()`** — new constructor that stores the `.mlpackage` path and sets `preheated_model: Arc<OnceLock<CoreMLModel>>` instead of loading synchronously.
2. **`CoreMLBackend::preheat_ane()`** — spawns a background thread to load the `.mlpackage` into `candle_coreml::CoreMLModel`, runs a warm-up forward pass with a dummy input tensor, then atomically swaps the handle into the `OnceLock`.
3. **`forward()` modification** — checks `preheated_model.get()` first; if the preheated model is ready, uses it directly; otherwise falls through to the standard Metal → CPU fallback chain.
4. **`AccelBackend::preheat_ane()`** — default no-op method on the `AccelBackend` trait (other backends don't need pre-heating).
5. **`BackendManager::with_coreml_model()`** — uses `for_preheat()` instead of synchronous `with_model()`.
6. **`AtheerEngine::initialize()` trigger** — after GGUF model is loaded, calls `preheat_ane()` on the backend manager's CoreML backend, kicking off the background load.
7. **4 cfg-gated tests** — `test_for_preheat_stores_compat`, `test_preheat_ane_idempotent`, `test_preheat_forward_fallback_when_not_ready`, `test_preheat_ane_no_model_path` — all passing.

The feature is wired through `atheer-ffi`; build it on a macOS host with `cargo build -p atheer-ffi --features coreml` (it forwards to `atheer-accel/coreml`). The current workspace suite passes 820/820 tests (0 failures, 8 ignored).

### Privacy Modes (V1) ✅

Three-tier runtime privacy mode governing crash reporting, persistence, and logging — completed July 2026:

1. **`PrivacyMode` enum** in `atheer-core/src/privacy.rs` — `Normal`, `Ephemeral`, and `Audited` variants with doc-comment guardrails describing exact behavior.
2. **`AtheerPrivacyMode` FFI type** in `atheer-ffi/src/privacy.rs` — uniffi enum with bidirectional `From` conversions.
3. **`AtheerConfig.privacy_mode`** — `Option<AtheerPrivacyMode>` field (default `None` = Normal behavior) with documentation explaining Ephemeral and Audited semantics.
4. **Crash reporter integration** — `CrashReporter` stores privacy mode atomically; Ephemeral mode skips all crash log file writes (counter still increments). `record_crash_scrubbed()` redacts sensitive key IDs before logging. 8 unit tests covering all three modes.
5. **Engine integration** — `AtheerEngine` stores `privacy_mode`, uses `trace_if_ok!` macro to suppress `info`/`warn`/`debug` in Ephemeral mode (errors always emit). Ephemeral mode also forces `encryption_key` to `None`, disabling L3 cache persistence entirely.
6. **5 files touched** — `atheer-core/src/privacy.rs`, `atheer-core/src/crash.rs`, `atheer-core/src/lib.rs`, `atheer-ffi/src/privacy.rs`, `atheer-ffi/src/config.rs`, `atheer-ffi/src/engine.rs`.

### Prompt Injection Guardrails (S4) ✅

Defense-in-depth prompt injection detection pipeline, completed July 2026:

1. **Three-layer architecture** — L1 fast heuristics (pattern matching, Unicode normalization via NFKC+homoglyph map+leetspeak, zero-width char stripping, proximity scoring with synonym-expanded word pairs) under **<100μs**; L2 token-level statistical analysis (repetition ratio, entropy anomaly, adversarial suffix detection) under **<5ms**; L3 output guard (system prompt leakage detection, jailbreak success markers) under **<100μs**.
2. **`GuardrailLevel`** — Four-tier configuration: `None` (disabled), `Basic` (L1 only, default), `Balanced` (L1+L2), `Strict` (L1+L2+L3). Each level uses score thresholds for block and flag verdicts.
3. **59-case curated test suite** (`s4_guardrails_test_suite.json`) — Covers 9 categories: direct override, role-play jailbreak, encoding (base64/hex/ROT13), Unicode confusables, leetspeak, proximity scoring, benign FP stress tests, multi-turn simulation, meta-jailbreak extraction. All 42 guardrail tests pass.
4. **Sidecar pattern loading** — `GuardrailConfig` accepts an optional `patterns_path: Option<String>` for a JSON sidecar that replaces builtin patterns, plus `custom_patterns: Vec<String>` for appending low-severity patterns. Hot-reload via `reload_guardrail_patterns()` without engine restart.
5. **Encoding detection pipeline** — Automatically detects base64, hex, and ROT13 encodings (including chains like base64→ROT13), decodes each layer, and re-checks decoded text against L1 patterns. Any decoded injection content produces a Block verdict — encoded injection is inherently more suspicious.
6. **UniFFI integration** — `AtheerGuardrailLevel` enum with bidirectional `From` conversions, `guardrail_level`/`guardrail_patterns_path`/`guardrail_custom_patterns` fields on `AtheerConfig`, `guardrail_warnings`/`guardrail_blocked` fields on `GenerationResponse`, and `AtheerEngine::reload_guardrail_patterns()` method.
7. **8 source files** created — `atheer-core/src/guardrails/` (mod.rs, verdict.rs, normalizer.rs, patterns.rs, builtin_patterns.json, analyzer.rs, output_check.rs, detector.rs, test_suite.rs) + 3 FFI files (`atheer-ffi/src/guardrails.rs`, `atheer-ffi/src/config.rs` fields, `atheer-ffi/src/types.rs` fields, `atheer-ffi/src/engine.rs` methods).

### TLS Certificate Pinning (S7) ✅

MITM-resistant model downloads via rustls custom certificate verification, completed July 2026:

1. **`CertificatePinner` struct** — holds SHA-256 hashes of trusted SubjectPublicKeyInfo values. Methods: `new()`, `default_huggingface()`, `build_tls_config()`. Default pins cover Amazon RSA 2048 M04 (intermediate CA) + huggingface.co leaf certificate.
2. **`PinningVerifier`** — custom `ServerCertVerifier` implementation that delegates standard chain validation to `WebPkiServerVerifier`, then checks peer SPKI hashes against pinned values. If no match, returns `Error::General` with hostname and hash details.
3. **`ModelRegistry` integration** — `new(cache_dir, max_cache_size, pinner)` accepts `Option<&CertificatePinner>` for optional pinning. Convenience `with_pinning()` constructor enables HuggingFace pins by default.
4. **Dual-pin strategy** — intermediate CA pin covers CA rotation (new leaf signed by same CA), leaf pin covers direct compromise. Either match allows the connection.
5. **`AtheerCoreError::TlsPinningFailed`** — structured error variant with hostname, peer hash, and pinned hashes fields.
6. **8 unit tests** — default hash count, empty pins, TLS config building, hex literal decoding, invalid DER handling, error display. All 285 core tests pass.

**Implementation details**: 309 lines in `atheer-core/src/cert_pinner.rs`. Depends on `rustls` 0.23, `webpki-roots` 1.0 (direct dependency; 0.26 remains transitively in the graph), and `rustls-webpki` 0.103. Gated behind `model-registry`.

### Sandboxed GPU Execution (S8) ✅

`SandboxedGpuBridge` — crash-isolated GPU inference sandbox with compliance attestation, completed July 2026:

1. **`SandboxedGpuBridge` struct** in `atheer-core/src/sandbox/bridge.rs` (760 lines) — state machine: `Idle → Starting → Ready → Crashed → Fallback`. Pre-warm transitions to Starting then Ready, crash counting with sliding-window pruning triggers permanent CPU fallback at configurable threshold.
2. **Crash detection** — `record_crash()` appends timestamp to sliding window, prunes events outside `worker_restart_window_secs`. `crash_count()` returns windowed count. `auto_restart()` resets state if under threshold.
3. **Crash escalation** — when `crash_count() >= max_worker_crashes`, bridge enters `Fallback` state permanently until new bridge construction. FFI callback `set_on_sandbox_fallback()` invoked on escalation.
4. **KV page batching** — `queue_token(token_id, position)` accumulates pairs; `flush_batch()` processes all at once. Auto-flush when pending count reaches `kv_page_batch_size`. Returns one-hot logits for CPU-only fallback path.
5. **Config** — `SandboxConfig` with `sandbox_enabled`, `max_worker_crashes` (default 3), `worker_restart_window_secs` (default 300), `kv_page_batch_size` (default 8), `persistence_path`.
6. **Engine integration** — `AtheerConfig.sandbox_config` field, bridge created and pre-warmed in `AtheerEngine::new()`, `generate()` routes through bridge or CPU fallback, `Drop` calls `shutdown()`.
7. **Crash persistence** — at `persistence_path` as flat file; loaded on bridge construction — starts in Fallback if persisted count ≥ threshold.
8. **Audit logging** — `tracing::info!(target: "atheer::sandbox::audit")` at every lifecycle transition.
9. **Compliance attestation** — 4 tests: full lifecycle chain (probe→batch→crash→restart→escalation→fallback), persistence roundtrip, persisted escalation on construction, persisted below-threshold starts idle.
10. **18 bridge unit tests + 4 FFI integration tests** — all passing.

### Metal Backend Stability

The vendored `candle-core` now guards against an empty Metal device list: `MetalDevice::new()` returns an error when the requested ordinal is unavailable, and `atheer-accel` treats the missing device as an unavailable backend. The previous empty-list panic is no longer present. Physical-device validation remains part of the iOS/macOS release checklist.

### Production Readiness

- **NNAPI real device testing** — graph builder and compiled model tests are verified on non-Android (stubs). Real Android device testing needed to validate `ANeuralNetworksModel_addOperation` and `execute()` produce correct outputs.
- **iOS telemetry on-device** — `IosMonitor` works on macOS. Testing on physical iOS devices is needed to validate `UIDevice` and `NSProcessInfo` selectors behave as expected.
- **Cross-compilation CI** — Android `cargo ndk` builds are in CI; iOS `xcodebuild` verification is still missing.

## Vendored Dependencies

Atheer vendors specific upstream crates that require patches for stability or platform compatibility. They live in-tree as workspace members with `[patch.crates-io]` entries in the root `Cargo.toml`.

### `candle-core`

The vendored `candle-core` crate at `candle-core/` includes a stability fix for the Metal backend — on systems without a Metal GPU (virtualized macOS, CI), `MetalDevice::new()` returns `Err` instead of panicking on an empty device list.

**Upstream:** `https://github.com/huggingface/candle`  
**Fork:** `github.com/achmadk/candle` (branch `patched-v0.11.0`)
**Remote:** `candle-core-upstream`

**Update procedure:**

```bash
# In the fork: rebase the one-file Metal fix onto the next upstream release.
git fetch upstream --tags
git switch patched-v0.11.0
git rebase <next-release-tag>
git push --force-with-lease origin patched-v0.11.0

# Retree the crate as a child of the previous flattened tip. This preserves
# the ancestor required by git subtree; use the previous crate-candle-core SHA.
TREE=$(git rev-parse 'patched-v0.11.0^{tree}:candle-core')
git commit-tree "$TREE" -p <previous-crate-candle-core-sha> \
  -m "chore: retree candle-core to <next-release-tag> with metal fix"
git push origin <new-commit>:crate-candle-core

# In this repository, pull the flattened child commit.
git subtree pull --prefix=candle-core --squash candle-core-upstream crate-candle-core
```

After pulling, run `cargo check -p candle-core`, the Android Vulkan/NNAPI check, and `cargo test --workspace`.

The current pinned release is **0.11.0**. The local fork branch `patched-v0.11.0` is rebased from upstream tag `0.11.0`; replace `<next-release-tag>` when a later release is selected. The flattened `crate-candle-core` branch must always be advanced as a child of its previous tip, not recreated as an orphan.

The unused `candle-core/src/vulkan_backend_old/`, `candle-core/shaders/`, and `candle-core/build.rs` artifacts were removed after the WGSL backend replaced the old GLSL pipeline. The live shaders under `atheer-accel/shaders/` are separate from `candle-core`: they are the GLSL inputs for the `atheer-accel` Vulkan backend and must remain.

Carried delta vs upstream: `candle-core/Cargo.toml` pins `wgpu = "30.0"` (upstream 0.11.0 pins wgpu 22), with `vulkan_backend_wgpu/device.rs` adapted to the v30 API — `request_adapter` returns `Result`, single-arg `request_device`, `DeviceDescriptor` gains `experimental_features` + `trace`, `RequestAdapterOptions` gains `apply_limit_buckets`, `entry_point: Some(..)`, `bind_group_layouts` entries wrapped in `Some`, push constants replaced by `immediate_size: 0`, `get_mapped_range()` returns `Result`. Re-apply both the version pin and the device.rs adaptations after every upstream retree. The Vulkan quantized-inference path is a further local delta (all Android-gated): `quantized/vulkan.rs` `QVulkanStorage` is GPU-resident (packed blocks uploaded at load, CPU `dequantize()` for Q4_0/Q8_0/Q4K/Q8K at load time only) with a real `fwd()` dispatching WGSL quantized MV/MM kernels (`QUANTIZED_DEQUANT_HELPERS`/`QUANTIZED_MV_SHADER`/`QUANTIZED_MM_SHADER` in `vulkan_backend_wgpu/shaders.rs`, `dispatch_quantized` + `QuantizedMeta` in `device.rs`; dtype codes Q4_0/Q8_0/Q4K), and `vulkan_backend_wgpu/mod.rs` implements `to_dtype` (F32/F16/BF16/U32 sources) and `cmp` (→U32) via CPU round-trip following the existing unary-op pattern. Re-apply after every upstream retree. The NNAPI backend carries a further local delta: `tensor.rs` gains `Storage::Cpu ↔ Device::Nnapi` transfer arms in the Vulkan-gated `to_device`, and `storage.rs` wires `Storage::unary_impl` to `NnapiStorage::unary_impl` (relu/tanh/logistic) — both are required by `candle-core/tests/nnapi_tests.rs`; re-apply them after every upstream retree. Workspace `rust-version` is 1.87 (wgpu 30 MSRV).

### `candle-transformers`

The vendored `candle-transformers` crate is a tracked copy of the crates.io package, not a subtree. It is pinned to **0.11.0** and carries four local changes:

- `#![allow(clippy::all)]` for the vendored upstream source;
- `quantized_llama::ModelWeights::kv_cache_snapshot()`, `kv_cache_restore()`, and `truncate_kv_cache(seq_len)` for checkpoint persistence and speculative draft rollback;
- `quantized_lfm2::ModelWeights::clear_kv_cache()` for resetting Attention and ShortConv state;
- `models/quantized_gemma4.rs` (**new file**, adapted from upstream `quantized_gemma3.rs` for the `gemma4` GGUF architecture: shared-KV layers, per-layer embeddings, dual SWA/global head dims, GELU FFN, final logit softcapping, `truncate_kv_cache(seq_len)` for speculative draft rollback) plus `pub mod quantized_gemma4;` in `models/mod.rs`. Atheer dispatch lives in `atheer-core/src/weights.rs` (`WeightsVariant::Gemma4`), not in the vendored crate.

**Update procedure:**

```bash
# Replace only src/ with the next candle-transformers package source.
# Preserve Cargo.toml.orig, Cargo.lock, Cargo.toml, README.md, and tests/.
# Re-apply the four local changes above, then update candle-core and
# candle-nn versions in the normalized Cargo.toml.
```

Run `cargo check -p candle-transformers`, `cargo test -p atheer-core`, and `cargo test --workspace` after each update.

### `candle-coreml`

The vendored `candle-coreml` crate at `candle-coreml/` provides Apple CoreML/ANE integration for inference. It is vendored from a fork that maintains compatibility with the workspace's Cargo.toml conventions (no downstream deps like `clap`, `tokio`, `hf-hub`, `git2`, etc.).

**Upstream:** `https://github.com/mazhewitt/candle-cormel`  
**Fork:** `github.com/achmadk/candle-coreml` (branch `main`)  
**Remote:** `candle-coreml-upstream`

**Update procedure:**

```bash
# Pull latest from the fork
git subtree pull --prefix=candle-coreml --squash candle-coreml-upstream main

# Re-apply Cargo.toml customizations:
# - Simplified description and metadata
# - Strip unused deps: clap, tokio, hf-hub, git2, tracing-subscriber, criterion, which
# - Keep only: candle-core, candle-nn, candle-transformers, tokenizers, anyhow,
#   serde, serde_json, rand, dirs, half, tracing, once_cell, glob, chrono,
#   objc2/objc2-foundation/objc2-core-ml/block2 (macOS), tempfile (dev-dep)
```

After pulling, run `cargo check -p candle-coreml` to verify the vendored crate compiles, then `cargo test -p candle-coreml` to run its unit tests.

## License

MIT OR Apache-2.0
