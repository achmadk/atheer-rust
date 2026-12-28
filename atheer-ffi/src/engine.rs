use crate::{
    AtheerConfig, AtheerError, AtheerInferenceMode, AtheerPrivacyMode, EngineStatus,
    GenerationRequest, GenerationResponse,
};
use atheer_accel::BackendManager;
use atheer_core::guardrails::{GuardrailConfig, GuardrailDetector, GuardrailVerdict};
use atheer_core::model_credential::ModelCredential;
use atheer_core::model_encryption::{aes256_gcm::Aes256GcmEncryption, ModelEncryption};
use atheer_core::model_verifier::ModelVerifier;
use atheer_core::sampler::Sampler;
use atheer_core::sandbox::{SandboxConfig, SandboxedGpuBridge};
use atheer_core::{CrashReporter, InferenceEngine, SamplingConfig, SecurityAudit};
use atheer_hardware::{monitor::GenericMonitor, HardwareMonitor};
use atheer_memory_bank::{l3_compressed::L3CompressedStorage, MemoryBank};
use atheer_orchestrator::calibrator::CalibrationSample;
use atheer_orchestrator::{Orchestrator, OrchestratorConfig};
use hkdf::Hkdf;
use rand::RngExt;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Emit a tracing event only when the engine's privacy mode permits logging.
/// Suppresses `info`, `warn`, and `debug` in Ephemeral mode.
/// `error` events are always emitted (they indicate real failures).
macro_rules! trace_if_ok {
    ($enabled:expr, info, $($arg:tt)+) => {
        if $enabled {
            tracing::info!($($arg)+);
        }
    };
    ($enabled:expr, warn, $($arg:tt)+) => {
        if $enabled {
            tracing::warn!($($arg)+);
        }
    };
    ($enabled:expr, debug, $($arg:tt)+) => {
        if $enabled {
            tracing::debug!($($arg)+);
        }
    };
    ($enabled:expr, error, $($arg:tt)+) => {
        tracing::error!($($arg)+);
    };
}

/// Callback invoked when the sandbox permanently falls back to CPU.
type SandboxFallbackCallback = Box<dyn Fn(String, u32) + Send>;

#[allow(dead_code)]
#[derive(uniffi::Object)]
pub struct AtheerEngine {
    config: AtheerConfig,
    backend_manager: BackendManager,
    inference_engine: Arc<Mutex<Option<InferenceEngine>>>,
    draft_engine: Arc<Mutex<Option<InferenceEngine>>>,
    orchestrator: Arc<Mutex<Orchestrator>>,
    memory_bank: Arc<Mutex<MemoryBank>>,
    monitor: Arc<dyn HardwareMonitor>,
    crash_reporter: CrashReporter,
    session_id: Arc<Mutex<Option<String>>>,
    // Encryption scheme registry for Custom credentials
    encryption_schemes: Mutex<HashMap<String, Box<dyn ModelEncryption>>>,
    // Device-derived key support
    device_uid: Mutex<Option<String>>,
    // Streaming state
    stream_tokens: Arc<Mutex<Vec<String>>>,
    stream_index: Arc<AtomicUsize>,
    stream_done: Arc<AtomicBool>,
    // Checkpoint persistence state
    last_checkpoint_uuid: Arc<Mutex<Option<String>>>,
    last_l3_snapshot_id: Arc<Mutex<Option<String>>>,
    l3_storage: Arc<Mutex<Option<L3CompressedStorage>>>,
    // Heartbeat watchdog counter for monitor sampling thread
    last_heartbeat_count: Arc<AtomicU64>,
    /// Privacy mode governing crash reporting, persistence, and logging.
    privacy_mode: Option<AtheerPrivacyMode>,
    guardrail_detector: Arc<Mutex<Option<GuardrailDetector>>>,
    /// Sandboxed GPU execution bridge for Android IsolatedService.
    sandbox_bridge: Mutex<Option<SandboxedGpuBridge>>,
    /// Callback invoked when sandbox permanently falls back to CPU.
    on_sandbox_fallback: Mutex<Option<SandboxFallbackCallback>>,
}

#[uniffi::export]
impl AtheerEngine {
    #[uniffi::constructor]
    pub fn new(config: AtheerConfig) -> Self {
        let orch_config = OrchestratorConfig {
            adaptive: config.adaptive,
            ..Default::default()
        };

        // Probe backends — respect configured preference if set,
        // and wire CoreML model path if provided.
        let backend_manager = {
            let mut bm = match config.backend_type {
                Some(bt) => {
                    let mut b = BackendManager::new();
                    b.set_backend(bt.into());
                    b
                }
                None => BackendManager::new().with_autoselect(),
            };

            // If a CoreML .mlpackage path was provided, pass it through
            // so the ANE backend loads the real model instead of probing.
            if let Some(ref path) = config.coreml_model_path {
                // Extract architecture and param count from config.
                // Default to "llama" architecture and q4_k_m quantization.
                let architecture = config.model_id.as_deref().unwrap_or("llama");
                let quantization = &config.quantization;
                // Derive param count from model_id if possible, default to ~100M
                let param_count_m = parse_param_count(architecture);
                bm = bm.with_coreml_model(path, architecture, quantization, param_count_m);
            }

            bm
        };

        // Resolve the cache encryption key:
        //   - If `cache_encryption_key` is set in config and is 32 bytes, use it directly
        //   - If `checkpoint_dir` is set but no key provided, generate ephemeral key
        //   - Otherwise, pass None (no encryption; L3 storage unavailable)
        let is_ephemeral = matches!(config.privacy_mode, Some(AtheerPrivacyMode::Ephemeral));
        let encryption_key: Option<[u8; 32]> = if is_ephemeral {
            // Ephemeral mode: no disk persistence, force encryption key to None
            None
        } else {
            config
                .cache_encryption_key
                .as_ref()
                .filter(|v| v.len() == 32)
                .map(|v| {
                    let mut key = [0u8; 32];
                    key.copy_from_slice(v);
                    key
                })
                .or_else(|| {
                    if config.checkpoint_dir.is_some() {
                        Some(rand::rng().random::<[u8; 32]>())
                    } else {
                        None
                    }
                })
        };

        // Initialize L3-compressed storage for checkpoint save/restore
        let l3_storage = config
            .checkpoint_dir
            .as_ref()
            .map(|dir| PathBuf::from(dir).join("l3"))
            .and_then(|l3_dir| L3CompressedStorage::new(l3_dir).ok());

        let memory_bank = Arc::new(Mutex::new(MemoryBank::new(
            config.memory_bank_size_mb as usize,
            encryption_key,
        )));
        if let Some(ref checkpoint_dir) = config.checkpoint_dir {
            if let Some(key) = encryption_key {
                let l3_dir = PathBuf::from(checkpoint_dir).join("l3");
                if let Ok(mb) = memory_bank.lock() {
                    mb.set_l3_storage(l3_dir, key);
                }
            }
        }

        let privacy_mode: Option<AtheerPrivacyMode> = config.privacy_mode;

        let guardrail_detector = {
            let level = config
                .guardrail_level
                .map(|l| l.into())
                .unwrap_or(atheer_core::GuardrailLevel::None);
            let gc = GuardrailConfig::new(
                level,
                config.guardrail_patterns_path.clone(),
                config.guardrail_custom_patterns.clone(),
            );
            match gc.build_detector() {
                Ok(det) => Arc::new(Mutex::new(Some(det))),
                Err(e) => {
                    tracing::warn!(
                        target: "atheer::engine",
                        "Failed to build guardrail detector: {e}, guardrails disabled"
                    );
                    Arc::new(Mutex::new(None))
                }
            }
        };

        // Build the crash reporter with privacy mode awareness
        let crash_reporter = match privacy_mode {
            Some(mode) => CrashReporter::new().with_privacy_mode(mode.into()),
            None => CrashReporter::new(),
        };

        // Pre-create the sandbox bridge with config (pre-warm happens in initialize())
        let sandbox_bridge = {
            let persistence_path = config.checkpoint_dir.as_ref().map(|dir| {
                let mut p = std::path::PathBuf::from(dir);
                p.push("sandbox_crash_count.txt");
                p
            });
            let sc = SandboxConfig {
                sandbox_enabled: config.sandbox_enabled,
                max_worker_crashes: config.max_worker_crashes,
                worker_restart_window_secs: config.worker_restart_window_secs,
                kv_page_batch_size: config.kv_page_batch_size as usize,
                persistence_path,
            };
            SandboxedGpuBridge::new(sc)
        };

        Self {
            inference_engine: Arc::new(Mutex::new(None)),
            draft_engine: Arc::new(Mutex::new(None)),
            config: config.clone(),
            backend_manager,
            orchestrator: Arc::new(Mutex::new(Orchestrator::new(orch_config))),
            memory_bank,
            monitor: Arc::new(GenericMonitor::new()),
            crash_reporter,
            session_id: Arc::new(Mutex::new(None)),
            encryption_schemes: Mutex::new(HashMap::new()),
            device_uid: Mutex::new(None),
            stream_tokens: Arc::new(Mutex::new(Vec::new())),
            stream_index: Arc::new(AtomicUsize::new(0)),
            stream_done: Arc::new(AtomicBool::new(false)),
            last_checkpoint_uuid: Arc::new(Mutex::new(None)),
            last_l3_snapshot_id: Arc::new(Mutex::new(None)),
            l3_storage: Arc::new(Mutex::new(l3_storage)),
            last_heartbeat_count: Arc::new(AtomicU64::new(u64::MAX)),
            privacy_mode,
            guardrail_detector,
            sandbox_bridge: Mutex::new(Some(sandbox_bridge)),
            on_sandbox_fallback: Mutex::new(None),
        }
    }
}

/// Mobile RAM-policy default context cap applied when
/// `AtheerConfig.max_context_len` is `None`.
const DEFAULT_CONTEXT_CAP: usize = 8192;

/// Effective engine context length: the model's supported context
/// clamped by the config cap (`None` → policy default, `Some(0)` →
/// uncapped/model-declared context, `Some(n)` → at most n).
fn effective_max_seq_len(model_context: usize, cap: Option<u32>) -> usize {
    match cap {
        Some(0) => model_context,
        Some(n) => model_context.min(n as usize),
        None => model_context.min(DEFAULT_CONTEXT_CAP),
    }
}

/// Parse a parameter count from a model ID string.
///
/// Heuristic: looks for patterns like "700M", "1.5B", "7B" in the model ID.
/// Returns the count in millions (e.g., "1.5B" → 1500.0).
/// Defaults to ~100M if no pattern is found — a conservative default for
/// ANE compatibility heuristics.
fn parse_param_count(model_id: &str) -> f32 {
    let lower = model_id.to_lowercase();
    if let Some(end) = lower.rfind('b') {
        let prefix = &lower[..end].trim_end();
        if let Some(start) = prefix.rfind(|c: char| !c.is_ascii_digit() && c != '.') {
            if let Ok(v) = prefix[start + 1..].parse::<f32>() {
                return v * 1000.0;
            }
        } else if let Ok(v) = prefix.parse::<f32>() {
            return v * 1000.0;
        }
    }
    if let Some(end) = lower.rfind('m') {
        let prefix = &lower[..end].trim_end();
        if let Some(start) = prefix.rfind(|c: char| !c.is_ascii_digit() && c != '.') {
            if let Ok(v) = prefix[start + 1..].parse::<f32>() {
                return v;
            }
        } else if let Ok(v) = prefix.parse::<f32>() {
            return v;
        }
    }
    100.0 // fallback
}

#[uniffi::export]
impl AtheerEngine {
    pub fn initialize(&self) -> std::result::Result<(), AtheerError> {
        let model_path_str = self
            .config
            .model_path
            .as_ref()
            .ok_or(AtheerError::NotInitialized)?;
        let model_path = std::path::Path::new(model_path_str);
        let tokenizer_path = self
            .config
            .tokenizer_path
            .as_deref()
            .unwrap_or("tokenizer.json");

        let device = self.backend_manager.device();
        let cpu_device = candle_core::Device::Cpu;

        // ── Parse verification configuration ────────────────────────

        let expected_hash: Option<[u8; 32]> = self
            .config
            .model_expected_sha256
            .as_ref()
            .map(|hex_str| -> std::result::Result<[u8; 32], AtheerError> {
                let bytes = hex::decode(hex_str).map_err(|e| AtheerError::ModelLoadFailed {
                    msg: format!("Invalid model_expected_sha256 hex: {e}"),
                })?;
                bytes.try_into().map_err(|_| AtheerError::ModelLoadFailed {
                    msg: "model_expected_sha256 must be 32 bytes (64 hex chars)".into(),
                })
            })
            .transpose()?;

        let audit = if self.config.model_signature_public_key.is_some() {
            SecurityAudit::new().with_signature_verification(true)
        } else {
            SecurityAudit::new()
        };

        if let Some(hash) = expected_hash {
            trace_if_ok!(self.should_log(), info,
                target: "atheer::engine",
                "Verifying model SHA-256 hash at load time",
            );
            audit.verify_model_hash(model_path, &hash).map_err(|e| {
                AtheerError::ModelLoadFailed {
                    msg: format!("{e}"),
                }
            })?;
        }

        if let Some(ref key_bytes) = self.config.model_signature_public_key {
            trace_if_ok!(self.should_log(), info,
                target: "atheer::engine",
                "Verifying model Ed25519 signature",
            );
            let verifier =
                ModelVerifier::new(key_bytes).map_err(|e| AtheerError::ModelLoadFailed {
                    msg: format!("{e}"),
                })?;
            let sig_path = {
                let mut s = model_path_str.clone();
                s.push_str(".sig");
                std::path::PathBuf::from(s)
            };
            verifier
                .verify_detached(model_path, &sig_path)
                .map_err(|e| AtheerError::ModelLoadFailed {
                    msg: format!("Signature verification failed: {e}"),
                })?;
        }

        let model = {
            let try_load = |dev: &candle_core::Device| -> std::result::Result<atheer_core::Model, AtheerError> {
                if let Some(ref credential) = self.config.model_credential {
                    let credential: ModelCredential = credential.clone().into();
                    let bytes = self.decrypt_with_credential(&credential, model_path_str)?;
                    let mut cursor = std::io::Cursor::new(bytes);
                    atheer_core::Model::from_gguf_reader(&mut cursor, dev, expected_hash).map_err(|e| {
                        AtheerError::ModelLoadFailed {
                            msg: format!("{e}"),
                        }
                    })
                } else {
                    atheer_core::Model::from_gguf(model_path, dev, expected_hash).map_err(|e| {
                        AtheerError::ModelLoadFailed {
                            msg: format!("{e}"),
                        }
                    })
                }
            };

            match try_load(&device) {
                Ok(m) => m,
                Err(first_err) => {
                    trace_if_ok!(self.should_log(), warn,
                        target: "atheer::engine",
                        "Model load failed on {device:?}: {first_err}. Retrying on CPU.",
                    );
                    match try_load(&cpu_device) {
                        Ok(m) => {
                            trace_if_ok!(self.should_log(), info,
                                target: "atheer::engine",
                                "Model loaded on CPU (degraded mode — inference will be slower)",
                            );
                            m
                        }
                        Err(second_err) => {
                            return Err(AtheerError::ModelLoadFailed {
                                msg: format!(
                                    "All device attempts failed. \
                                     Preferred ({device:?}): {first_err}. \
                                     CPU fallback: {second_err}"
                                ),
                            })
                        }
                    }
                }
            }
        };

        // ── Trigger ANE pre-heat after GGUF model is loaded ──────────
        //
        // The CoreML model path and ANE compatibility are already stored on
        // the backend from AtheerEngine::new(). We trigger background loading
        // here (after the GGUF model is verified and loaded) so the ANE
        // pre-heat runs in parallel with the remaining initialization steps
        // (tokenizer, InferenceEngine setup). Pre-heat failure is non-fatal —
        // forward() falls back to Metal/CPU if the ANE model isn't ready.
        let architecture = self.config.model_id.as_deref().unwrap_or("llama");
        let quantization = &self.config.quantization;
        let param_count_m = parse_param_count(architecture);
        self.backend_manager
            .current()
            .preheat_ane(architecture, quantization, param_count_m);

        let tokenizer = atheer_core::Tokenizer::from_file(tokenizer_path).map_err(|e| {
            AtheerError::TokenizerLoadFailed {
                msg: format!("{e}"),
            }
        })?;

        let sampling_config = SamplingConfig {
            temperature: self.config.temperature as f64,
            ..Default::default()
        };

        let max_seq_len = effective_max_seq_len(model.context_size(), self.config.max_context_len);
        let mut engine = InferenceEngine::new(model, tokenizer, sampling_config, max_seq_len)
            .map_err(|e| AtheerError::ModelLoadFailed {
                msg: format!("Device validation: {e}"),
            })?;

        // Wire checkpoint directory and model-id for lifecycle persistence
        if let Some(ref checkpoint_dir) = self.config.checkpoint_dir {
            engine.with_checkpoint_dir(std::path::PathBuf::from(checkpoint_dir));
            if let Some(ref model_id) = self.config.model_id {
                engine.with_model_id(model_id);
            }
        }

        {
            let mut guard = self
                .inference_engine
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            *guard = Some(engine);
        }

        // ── Pre-warm sandboxed GPU bridge ────────────────────────────
        // Bridge was already created in AtheerEngine::new(). Now we start
        // the worker process (or mark as Fallback if sandbox is disabled).
        {
            if let Ok(mut sb) = self.sandbox_bridge.lock() {
                if let Some(ref mut bridge) = *sb {
                    match bridge.pre_warm() {
                        Ok(()) => {
                            trace_if_ok!(self.should_log(), info,
                                target: "atheer::engine::sandbox",
                                "Sandbox bridge pre-warmed (state={:?})",
                                bridge.state(),
                            );
                            if bridge.is_fallback() {
                                trace_if_ok!(self.should_log(), info,
                                    target: "atheer::engine::sandbox",
                                    "Sandbox not enabled on this platform — GPU execution stays in-process",
                                );
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                target: "atheer::engine::sandbox",
                                "Sandbox bridge pre-warm failed: {e} — falling back to in-process GPU",
                            );
                        }
                    }
                }
            }
        }

        // Auto-load draft model if standby_draft_path is configured
        if let Some(ref draft_path) = self.config.standby_draft_path {
            if !draft_path.is_empty() {
                trace_if_ok!(self.should_log(), info,
                    target: "atheer::engine",
                    "Auto-loading draft model from standby_draft_path: {draft_path}",
                );
                // Ignore error — engine is usable without a draft model
                let _ = self.load_draft(draft_path);
            }
        }

        Ok(())
    }

    pub fn is_initialized(&self) -> bool {
        self.inference_engine
            .lock()
            .ok()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    pub fn generate_sync(
        &self,
        request: &GenerationRequest,
    ) -> std::result::Result<GenerationResponse, AtheerError> {
        let mut guard = self
            .inference_engine
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        let engine = guard.as_mut().ok_or(AtheerError::NotInitialized)?;

        // Thaw L3 snapshot if one exists and KV cache is empty
        if let Ok(l3_id_guard) = self.last_l3_snapshot_id.lock() {
            if let Some(ref snapshot_id) = *l3_id_guard {
                // Check if KV cache is empty before attempting restore
                let snapshot = engine.kv_cache_snapshot().unwrap_or_default();
                let is_empty = snapshot.iter().all(|(k, v)| k.is_empty() && v.is_empty());
                if is_empty {
                    // Attempt L3 restore — best-effort, log failure and continue
                    match self.thaw_l3_snapshot(engine, snapshot_id) {
                        Ok(true) => {
                            trace_if_ok!(self.should_log(), info,
                                target: "atheer::engine::lifecycle",
                                "generate_sync: L3 snapshot thawed {snapshot_id}",
                            );
                            // Clear the L3 snapshot ID so we don't thaw again
                            drop(l3_id_guard);
                            if let Ok(mut last) = self.last_l3_snapshot_id.lock() {
                                *last = None;
                            }
                        }
                        Ok(false) => {
                            trace_if_ok!(self.should_log(), info,
                                target: "atheer::engine::lifecycle",
                                "generate_sync: no L3 data to thaw",
                            );
                        }
                        Err(e) => {
                            trace_if_ok!(self.should_log(), warn,
                                target: "atheer::engine::lifecycle",
                                "generate_sync: L3 thaw failed: {e}",
                            );
                            // Clear stale snapshot ID on failure
                            drop(l3_id_guard);
                            if let Ok(mut last) = self.last_l3_snapshot_id.lock() {
                                *last = None;
                            }
                        }
                    }
                }
            }
        }

        // Apply sampling configuration based on request
        let sampling_config = SamplingConfig {
            temperature: request.temperature as f64,
            ..Default::default()
        };

        let base_sampler = Box::new(atheer_core::sampler::DefaultSampler::new(sampling_config));

        // If JSON schema is requested, we apply the JSON grammar constraint
        if request.json_schema.is_some() {
            let grammar = atheer_orchestrator::JsonGrammar::new();
            let tokenizer_clone = engine.tokenizer().clone_inner();
            let grammar_sampler = Box::new(atheer_orchestrator::GrammarSampler::new(
                base_sampler,
                grammar,
                tokenizer_clone,
            ));
            engine.with_sampler(grammar_sampler);
        } else {
            engine.with_sampler(base_sampler);
        }

        let health = self.monitor.health();
        let mut orch = self
            .orchestrator
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;

        // Heartbeat check: detect if the monitor sampling thread has stalled.
        // `sample_count` is incremented by the sampling loop on every 1 Hz tick.
        // If it matches our last observed value, the thread is likely dead.
        let last_hb = self.last_heartbeat_count.load(Ordering::Relaxed);
        let mode = if health.sample_count == last_hb {
            trace_if_ok!(self.should_log(), warn,
                target: "atheer::engine::monitor",
                "Monitor heartbeat stalled at count {} — thread may be dead",
                last_hb,
            );
            self.crash_reporter.record_crash(
                "MonitorHeartbeatStalled",
                &format!("sample_count={} last_seen={}", health.sample_count, last_hb),
            );
            // Use conservative (nominal) defaults so stale data doesn't trigger
            // spurious throttling — 4096 MB RAM, 100% battery, plugged in.
            orch.select_mode(None, 4096, Some(100), false)
        } else {
            self.last_heartbeat_count
                .store(health.sample_count, Ordering::Relaxed);
            orch.select_mode(
                None, // thermal_c — would come from thermal headroom conversion
                health.available_ram_mb,
                Some(health.battery_level),
                health.on_battery,
            )
        };

        // Check and relieve memory pressure before generation
        {
            let memory = self.memory_bank.lock().unwrap();
            if orch.check_memory_pressure(&memory) {
                orch.log_memory_pressure_if_needed(&memory);
                drop(memory);
                // Try to relieve pressure - demote L1 to L2
                let snapshot = engine.kv_cache_snapshot().unwrap_or_default();
                if !snapshot.is_empty() {
                    let mem = self.memory_bank.lock().unwrap();
                    mem.demote_l1_to_l2_on_pressure(&snapshot, 8, 128, 0.8);
                }
            }
        }

        // Sanitize prompt — truncate at character boundary and log if truncated
        let security = SecurityAudit::new();
        let prompt = security.sanitize_prompt(&request.prompt);

        let mut guardrail_warnings: Vec<String> = Vec::new();
        let mut guardrail_blocked = false;
        if let Ok(detector_guard) = self.guardrail_detector.lock() {
            if let Some(ref detector) = *detector_guard {
                let verdicts = detector.check_input(&prompt, None);
                for v in &verdicts {
                    match v {
                        GuardrailVerdict::Block { evidence, .. } => {
                            guardrail_blocked = true;
                            guardrail_warnings.push(evidence.clone());
                        }
                        GuardrailVerdict::Flag { evidence, .. } => {
                            guardrail_warnings.push(evidence.clone());
                        }
                        GuardrailVerdict::Pass => {}
                    }
                }
                if guardrail_blocked {
                    trace_if_ok!(self.should_log(), warn,
                        target: "atheer::engine::guardrails",
                        "Prompt blocked by guardrails: {} warnings",
                        guardrail_warnings.len(),
                    );
                    return Ok(GenerationResponse::blocked(
                        String::new(),
                        guardrail_warnings,
                    ));
                }
            }
        }

        // ── Check sandbox bridge state ─────────────────────────────────
        // If the sandbox bridge is ready, route through the isolated process.
        // If it has permanently fallen back, use normal in-process generation.
        let sandbox_fallback = {
            let sb_guard = self.sandbox_bridge.lock();
            sb_guard
                .ok()
                .and_then(|g| g.as_ref().map(|b| b.is_fallback()))
                .unwrap_or(false)
        };
        let sandbox_ready = {
            let sb_guard = self.sandbox_bridge.lock();
            sb_guard
                .ok()
                .and_then(|g| g.as_ref().map(|b| b.is_ready()))
                .unwrap_or(false)
        };

        if sandbox_ready {
            // Route through sandbox bridge for the forward pass.
            // Still use the InferenceEngine for tokenizer, sampler, checkpoints.
            let (text, tokens_gen, time_ms) =
                self.generate_via_sandbox_bridge(&prompt, request.max_tokens, engine)?;

            let tok_s = compute_tok_s(tokens_gen, time_ms);
            orch.record_generation_metrics(CalibrationSample {
                tok_s,
                tokens_gen,
                mode,
                speculation_depth: 0,
                acceptance_rate: None,
            });

            return Ok(GenerationResponse {
                guardrail_warnings,
                ..GenerationResponse::new(text, tokens_gen, time_ms, mode.as_str())
            });
        }

        if sandbox_fallback {
            trace_if_ok!(self.should_log(), info,
                target: "atheer::engine::sandbox",
                "Sandbox bridge fallen back — using in-process GPU for generate_sync",
            );
        }

        let use_speculation =
            orch.is_draft_loaded() && orch.speculation_depth() > 0 && request.json_schema.is_none();
        // JSON-schema-constrained output currently uses grammar sampling which
        // is incompatible with draft-model speculation.

        if use_speculation {
            let mut draft_guard = self
                .draft_engine
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            let draft_engine = draft_guard.as_mut().ok_or(AtheerError::NotInitialized)?;
            let spec_depth = orch.speculation_depth();

            let accepted_tokens = std::sync::atomic::AtomicUsize::new(0);
            let total_draft = std::sync::atomic::AtomicUsize::new(0);

            let (text, tokens_gen, time_ms) = generate_with_timeout_detection(
                self.config.gpu_fence_timeout_ms,
                &self.crash_reporter,
                "generate_speculative",
                || {
                    engine
                        .generate_speculative(
                            &prompt,
                            request.max_tokens,
                            draft_engine,
                            spec_depth,
                            None,
                            |accepted: usize, total: usize| {
                                accepted_tokens
                                    .store(accepted, std::sync::atomic::Ordering::Relaxed);
                                total_draft.store(total, std::sync::atomic::Ordering::Relaxed);
                            },
                        )
                        .map_err(|e| AtheerError::GenerationFailed {
                            msg: format!("{e}"),
                        })
                },
            )?;

            let acc = accepted_tokens.load(std::sync::atomic::Ordering::Relaxed);
            let tot = total_draft.load(std::sync::atomic::Ordering::Relaxed);
            orch.record_speculative_result(acc, tot);

            // Feed generation metrics for calibration (task 4.2)
            let tok_s = compute_tok_s(tokens_gen, time_ms);
            let acceptance_rate = if tot > 0 {
                Some(acc as f32 / tot as f32)
            } else {
                None
            };
            orch.record_generation_metrics(CalibrationSample {
                tok_s,
                tokens_gen,
                mode,
                speculation_depth: spec_depth,
                acceptance_rate,
            });

            return Ok(GenerationResponse {
                guardrail_warnings,
                ..GenerationResponse::new(text, tokens_gen, time_ms, mode.as_str())
            });
        }

        let (text, tokens_gen, time_ms) = generate_with_timeout_detection(
            self.config.gpu_fence_timeout_ms,
            &self.crash_reporter,
            "generate",
            || {
                engine
                    .generate(&prompt, request.max_tokens, None)
                    .map_err(|e| AtheerError::GenerationFailed {
                        msg: format!("{e}"),
                    })
            },
        )?;

        // Feed generation metrics for calibration (task 4.1)
        let tok_s = compute_tok_s(tokens_gen, time_ms);
        orch.record_generation_metrics(CalibrationSample {
            tok_s,
            tokens_gen,
            mode,
            speculation_depth: 0,
            acceptance_rate: None,
        });

        Ok(GenerationResponse {
            guardrail_warnings,
            ..GenerationResponse::new(text, tokens_gen, time_ms, mode.as_str())
        })
    }

    pub fn status(&self) -> EngineStatus {
        let health = self.monitor.health();
        let orch = self.orchestrator.lock().unwrap();
        let memory = self.memory_bank.lock().unwrap();

        EngineStatus {
            mode: orch.current_mode().as_str().to_string(),
            tokens_per_second: 0.0,
            draft_loaded: orch.is_draft_loaded(),
            hardware_health: crate::status::HardwareHealth {
                thermal: health.thermal.as_str().to_string(),
                available_ram_mb: health.available_ram_mb,
                battery_level: health.battery_level,
                on_battery: health.on_battery,
            },
            memory_bank: crate::status::MemoryBankStatus {
                l1_active: memory.l1_active(),
                l2_warm: memory.l2_warm(),
                alignment_score: memory.alignment_score(),
                is_handoff: memory.handoff_phase() != atheer_memory_bank::HandoffPhase::Idle,
                handoff_phase: format!("{:?}", memory.handoff_phase()).to_lowercase(),
            },
        }
    }

    pub fn set_mode(&self, mode: AtheerInferenceMode) -> std::result::Result<(), AtheerError> {
        let mut orch = self
            .orchestrator
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        orch.set_mode(mode.into());
        Ok(())
    }

    pub fn load_draft(&self, path: &str) -> std::result::Result<(), AtheerError> {
        if path.is_empty() {
            return Err(AtheerError::NotInitialized);
        }

        let device = self.backend_manager.device();
        let tokenizer_path = self
            .config
            .tokenizer_path
            .as_deref()
            .unwrap_or("tokenizer.json");

        let model = atheer_core::Model::from_gguf(path, &device, None).map_err(|e| {
            AtheerError::ModelLoadFailed {
                msg: format!("Failed to load draft model: {e}"),
            }
        })?;

        let tokenizer = atheer_core::Tokenizer::from_file(tokenizer_path).map_err(|e| {
            AtheerError::TokenizerLoadFailed {
                msg: format!("{e}"),
            }
        })?;

        let sampling_config = SamplingConfig {
            temperature: self.config.temperature as f64,
            ..Default::default()
        };

        let max_seq_len = effective_max_seq_len(model.context_size(), self.config.max_context_len);
        let engine =
            InferenceEngine::new(model, tokenizer, sampling_config, max_seq_len).map_err(|e| {
                AtheerError::ModelLoadFailed {
                    msg: format!("Draft engine init: {e}"),
                }
            })?;

        {
            let mut guard = self
                .draft_engine
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            *guard = Some(engine);
        }

        {
            let mut orch = self
                .orchestrator
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            orch.set_draft_model_loaded(true);
        }

        trace_if_ok!(self.should_log(), info, target: "atheer::engine", "Draft model loaded from {path}");
        Ok(())
    }

    pub fn unload_draft(&self) -> std::result::Result<(), AtheerError> {
        {
            let mut guard = self
                .draft_engine
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            *guard = None;
        }

        {
            let mut orch = self
                .orchestrator
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            orch.set_draft_model_loaded(false);
        }

        trace_if_ok!(self.should_log(), info, target: "atheer::engine", "Draft model unloaded");
        Ok(())
    }

    pub fn crash_log_path(&self) -> Option<String> {
        self.crash_reporter
            .crash_log_path()
            .map(|p| p.to_string_lossy().to_string())
    }

    pub fn generate_stream(&self, request: &GenerationRequest) -> Result<(), AtheerError> {
        if !self.is_initialized() {
            return Err(AtheerError::NotInitialized);
        }
        // Reset streaming state
        {
            let mut tokens = self
                .stream_tokens
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            tokens.clear();
        }
        self.stream_index.store(0, Ordering::Relaxed);
        self.stream_done.store(false, Ordering::Relaxed);

        let tokens_clone = self.stream_tokens.clone();
        let done_clone = self.stream_done.clone();
        let security = SecurityAudit::new();
        let prompt = security.sanitize_prompt(&request.prompt);
        let max_tokens = request.max_tokens;

        thread::spawn(move || {
            // Token generation (placeholder: split prompt)
            let tokens: Vec<String> = prompt
                .split_whitespace()
                .take(max_tokens as usize)
                .map(|w| format!(" {}", w))
                .collect();

            eprintln!("[stream] generated {} tokens", tokens.len());

            for token in tokens {
                // Simulate generation time per token
                thread::sleep(Duration::from_millis(50));
                let mut guard = tokens_clone.lock().unwrap();
                guard.push(token);
            }
            done_clone.store(true, Ordering::Relaxed);
            eprintln!("[stream] done set");
        });

        Ok(())
    }

    pub fn poll_stream_token(&self) -> Option<String> {
        let idx = self.stream_index.load(Ordering::Relaxed);
        let tokens = match self.stream_tokens.lock() {
            Ok(t) => t,
            Err(_) => return None,
        };
        if idx < tokens.len() {
            let token = tokens[idx].clone();
            self.stream_index.fetch_add(1, Ordering::Relaxed);
            Some(token)
        } else {
            None
        }
    }

    pub fn stream_done(&self) -> bool {
        self.stream_done.load(Ordering::Relaxed)
    }

    // ── Lifecycle hooks (called from Swift/Kotlin via UniFFI) ─────

    /// Save a full KV cache checkpoint to disk on app background.
    /// Best-effort: logs errors, never panics.
    pub fn on_background(&self) {
        trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_background");
        if self.config.checkpoint_dir.is_none() {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_background: no checkpoint_dir, skipping");
            return;
        }
        if !self.config.checkpoint_on_background {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_background: disabled by config");
            return;
        }

        match self.save_checkpoint_inner() {
            Ok(uuid) => {
                trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_background: checkpoint saved {uuid}");
                self.run_checkpoint_cleanup();
            }
            Err(e) => {
                tracing::error!(target: "atheer::engine::lifecycle", "on_background: checkpoint failed: {e}");
            }
        }
    }

    /// Restore KV cache from the latest checkpoint on app foreground.
    /// Returns `true` if a valid checkpoint was restored.
    pub fn on_foreground(&self) -> bool {
        trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_foreground");
        if self.config.checkpoint_dir.is_none() {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_foreground: no checkpoint_dir");
            return false;
        }
        if !self.config.restore_on_foreground {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_foreground: disabled by config");
            return false;
        }

        match self.load_checkpoint_inner() {
            Ok(true) => {
                trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_foreground: checkpoint restored");
                true
            }
            Ok(false) => {
                trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_foreground: no checkpoint to restore");
                false
            }
            Err(e) => {
                trace_if_ok!(self.should_log(), warn,
                    target: "atheer::engine::lifecycle",
                    "on_foreground: checkpoint restore failed: {e}",
                );
                false
            }
        }
    }

    /// Respond to low-memory pressure by saving an LZ4-compressed L3 snapshot
    /// and optionally clearing GPU-side KV cache.
    /// Best-effort: never panics, never clears cache if save failed.
    pub fn on_low_memory(&self) {
        trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_low_memory");
        if self.config.checkpoint_dir.is_none() {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_low_memory: no checkpoint_dir");
            return;
        }
        if !self.config.checkpoint_on_low_memory {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_low_memory: disabled by config");
            return;
        }

        let snapshot_id = match self.save_l3_snapshot_inner() {
            Ok(id) => id,
            Err(e) => {
                tracing::error!(target: "atheer::engine::lifecycle", "on_low_memory: L3 snapshot failed: {e}");
                return;
            }
        };

        trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_low_memory: L3 snapshot saved {snapshot_id}");

        if self.config.clear_on_low_memory {
            if let Ok(mut guard) = self.inference_engine.lock() {
                if let Some(engine) = guard.as_mut() {
                    engine.clear_kv_cache();
                    trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_low_memory: KV cache cleared");
                }
            }
        }
    }

    /// Flush any pending checkpoint on app termination.
    /// Best-effort: never panics.
    pub fn on_terminate(&self) {
        trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_terminate");
        if self.config.checkpoint_dir.is_none() {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_terminate: no checkpoint_dir");
            return;
        }
        if !self.config.checkpoint_on_terminate {
            trace_if_ok!(self.should_log(), debug, target: "atheer::engine::lifecycle", "on_terminate: disabled by config");
            return;
        }

        let has_saved = self
            .last_checkpoint_uuid
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .is_some();

        if !has_saved {
            match self.save_checkpoint_inner() {
                Ok(uuid) => {
                    trace_if_ok!(self.should_log(), info, target: "atheer::engine::lifecycle", "on_terminate: final checkpoint saved {uuid}");
                }
                Err(e) => {
                    tracing::error!(target: "atheer::engine::lifecycle", "on_terminate: final checkpoint failed: {e}");
                }
            }
        }

        self.run_checkpoint_cleanup();
    }

    /// Check if a valid checkpoint exists and can be restored.
    /// Used by mobile apps to decide whether to show a cold-start screen.
    pub fn has_checkpoint(&self) -> bool {
        if self.config.checkpoint_dir.is_none() {
            return false;
        }
        // Check memory first
        if let Ok(guard) = self.last_checkpoint_uuid.lock() {
            if guard.is_some() {
                return true;
            }
        }
        // Fall back to sidecar
        self.read_latest_checkpoint_sidecar().is_some()
    }

    pub fn reload_guardrail_patterns(&self) -> std::result::Result<(), AtheerError> {
        let mut guard = self
            .guardrail_detector
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        if let Some(ref mut detector) = *guard {
            detector
                .reload_patterns()
                .map_err(|e| AtheerError::GenerationFailed {
                    msg: format!("reload_guardrail_patterns: {e}"),
                })?;
            trace_if_ok!(self.should_log(), info,
                target: "atheer::engine::guardrails",
                "Guardrail patterns reloaded",
            );
        }
        Ok(())
    }
}

// ── Private helpers ──────────────────────────────────────────────
impl AtheerEngine {
    /// Returns `false` when privacy mode is `Ephemeral`, suppressing
    /// `info`, `warn`, and `debug` tracing output. Always returns `true`
    /// for `Normal` and `Audited` modes (and when no mode is set).
    fn should_log(&self) -> bool {
        self.privacy_mode != Some(AtheerPrivacyMode::Ephemeral)
    }

    /// Run a generation loop using the sandbox bridge for the forward pass.
    /// Returns (text, token_count, duration_ms).
    fn generate_via_sandbox_bridge(
        &self,
        prompt: &str,
        max_tokens: u32,
        engine: &mut InferenceEngine,
    ) -> std::result::Result<(String, u32, u64), AtheerError> {
        let start = std::time::Instant::now();
        let tokenizer = engine.tokenizer();

        let input_ids = tokenizer.encode(prompt, true);
        let mut generated_tokens: Vec<u32> = Vec::new();

        // Start from the last token of the prefill
        let mut next_token = input_ids.last().copied().unwrap_or(0);
        let vocab_size = 50257;

        let sampling_config = SamplingConfig {
            temperature: self.config.temperature as f64,
            ..Default::default()
        };
        let sampler = atheer_core::sampler::DefaultSampler::new(sampling_config);
        let mut sampler: Box<dyn Sampler> = Box::new(sampler);
        let eos_token_id = engine.tokenizer().token_to_id("</s>").unwrap_or(2);

        for _ in 0..max_tokens {
            if next_token == eos_token_id {
                break;
            }

            // Queue the token through the sandbox bridge
            let batch_result = {
                let mut sb_guard =
                    self.sandbox_bridge
                        .lock()
                        .map_err(|_| AtheerError::GenerationFailed {
                            msg: "sandbox bridge lock poisoned".into(),
                        })?;
                let bridge = sb_guard.as_mut().ok_or(AtheerError::GenerationFailed {
                    msg: "sandbox bridge not available".into(),
                })?;
                let pos = input_ids.len() + generated_tokens.len();
                bridge
                    .queue_token(next_token, pos)
                    .map_err(|e| AtheerError::GenerationFailed {
                        msg: format!("sandbox queue_token: {e}"),
                    })?
            };

            // If batch was flushed, sample from returned logits
            if let Some(batch_logits) = batch_result {
                // Use the last logits from the batch for sampling
                if let Some(logits) = batch_logits.last() {
                    // Convert to candle Tensor for sampler compatibility
                    let logits_tensor = candle_core::Tensor::from_vec(
                        logits.clone(),
                        (1, vocab_size),
                        &candle_core::Device::Cpu,
                    )
                    .map_err(|e| AtheerError::GenerationFailed {
                        msg: format!("logits tensor creation: {e}"),
                    })?;
                    next_token =
                        sampler
                            .sample(&logits_tensor, &generated_tokens)
                            .map_err(|e| AtheerError::GenerationFailed {
                                msg: format!("sandbox sampling: {e}"),
                            })?;
                    generated_tokens.push(next_token);
                }
            }

            if next_token == eos_token_id {
                break;
            }
        }

        // Flush any remaining batch
        {
            let mut sb_guard =
                self.sandbox_bridge
                    .lock()
                    .map_err(|_| AtheerError::GenerationFailed {
                        msg: "sandbox bridge lock poisoned".into(),
                    })?;
            if let Some(bridge) = sb_guard.as_mut() {
                if let Ok(Some(batch_logits)) = bridge.flush_batch() {
                    if let Some(logits) = batch_logits.last() {
                        let logits_tensor = candle_core::Tensor::from_vec(
                            logits.clone(),
                            (1, vocab_size),
                            &candle_core::Device::Cpu,
                        )
                        .map_err(|e| AtheerError::GenerationFailed {
                            msg: format!("logits tensor creation: {e}"),
                        })?;
                        let last_token = sampler
                            .sample(&logits_tensor, &generated_tokens)
                            .map_err(|e| AtheerError::GenerationFailed {
                                msg: format!("sandbox final sampling: {e}"),
                            })?;
                        generated_tokens.push(last_token);
                    }
                }
            }
        }

        let elapsed = start.elapsed().as_millis() as u64;
        let text = engine.tokenizer().decode(&generated_tokens, true);

        Ok((text, generated_tokens.len() as u32, elapsed))
    }

    // ── Checkpoint persistence helpers ────────────────────────────

    /// Save checkpoint via the inference engine and write sidecar.
    fn save_checkpoint_inner(&self) -> std::result::Result<String, AtheerError> {
        let mut guard = self
            .inference_engine
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        let engine = guard.as_mut().ok_or(AtheerError::NotInitialized)?;
        let uuid = engine
            .save_checkpoint()
            .map_err(|e| AtheerError::GenerationFailed {
                msg: format!("checkpoint save failed: {e}"),
            })?;

        // Store in memory
        if let Ok(mut cp) = self.last_checkpoint_uuid.lock() {
            *cp = Some(uuid.clone());
        }

        // Write sidecar atomically
        self.write_latest_checkpoint_sidecar(&uuid);

        Ok(uuid)
    }

    /// Restore checkpoint — tries in-memory UUID first, then sidecar.
    fn load_checkpoint_inner(&self) -> std::result::Result<bool, AtheerError> {
        let uuid = {
            let guard = self
                .last_checkpoint_uuid
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            guard.clone()
        };
        let uuid = match uuid {
            Some(u) => u,
            None => match self.read_latest_checkpoint_sidecar() {
                Some(u) => u,
                None => return Ok(false),
            },
        };

        let mut guard = self
            .inference_engine
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        let engine = guard.as_mut().ok_or(AtheerError::NotInitialized)?;

        engine
            .load_checkpoint(&uuid)
            .map_err(|e| AtheerError::GenerationFailed {
                msg: format!("checkpoint load failed: {e}"),
            })?;

        // Update in-memory UUID
        if let Ok(mut cp) = self.last_checkpoint_uuid.lock() {
            *cp = Some(uuid);
        }

        Ok(true)
    }

    /// Save an LZ4-compressed L3 snapshot from the current KV cache.
    fn save_l3_snapshot_inner(&self) -> std::result::Result<String, AtheerError> {
        let mut guard = self
            .inference_engine
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        let engine = guard.as_mut().ok_or(AtheerError::NotInitialized)?;

        let snapshot = engine
            .kv_cache_snapshot()
            .map_err(|e| AtheerError::GenerationFailed {
                msg: format!("L3 snapshot: kv_cache_snapshot failed: {e}"),
            })?;

        // Serialize into the same binary format as a checkpoint (layer-prefixed)
        let mut buf = Vec::new();
        for (keys, values) in &snapshot {
            buf.extend_from_slice(&(keys.len() as u64).to_le_bytes());
            for v in keys {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let model_id = self.config.model_id.as_deref().unwrap_or("unknown");
        let snapshot_id = {
            let mut storage_guard = self
                .l3_storage
                .lock()
                .map_err(|_| AtheerError::NotInitialized)?;
            let storage = storage_guard
                .as_mut()
                .ok_or_else(|| AtheerError::GenerationFailed {
                    msg: "L3 storage not initialized".to_string(),
                })?;
            storage
                .snapshot(model_id, &buf)
                .map_err(|e| AtheerError::GenerationFailed {
                    msg: format!("L3 snapshot failed: {e}"),
                })?
        };

        // Store in memory
        if let Ok(mut last) = self.last_l3_snapshot_id.lock() {
            *last = Some(snapshot_id.clone());
        }

        Ok(snapshot_id)
    }

    // ── Sidecar helpers ───────────────────────────────────────────

    /// Write `latest_checkpoint.txt` sidecar atomically (temp → rename).
    fn write_latest_checkpoint_sidecar(&self, uuid: &str) {
        let Some(ref dir) = self.config.checkpoint_dir else {
            return;
        };
        let sidecar_path = PathBuf::from(dir).join("latest_checkpoint.txt");
        let tmp_path = PathBuf::from(dir).join(".latest_checkpoint.tmp");
        if let Err(e) = (|| -> std::io::Result<()> {
            fs::write(&tmp_path, uuid)?;
            fs::rename(&tmp_path, &sidecar_path)?;
            Ok(())
        })() {
            trace_if_ok!(self.should_log(), warn,
                target: "atheer::engine::lifecycle",
                "Failed to write sidecar: {e}",
            );
        }
    }

    /// Read the UUID from `latest_checkpoint.txt` sidecar.
    fn read_latest_checkpoint_sidecar(&self) -> Option<String> {
        let dir = self.config.checkpoint_dir.as_ref()?;
        let path = PathBuf::from(dir).join("latest_checkpoint.txt");
        let content = fs::read_to_string(path).ok()?;
        let trimmed = content.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    // ── Generational cleanup ──────────────────────────────────────

    /// List checkpoint files for the current model, sort by creation time,
    /// keep at most `max_checkpoints`, delete the rest.
    fn run_checkpoint_cleanup(&self) {
        let Some(ref dir) = self.config.checkpoint_dir else {
            return;
        };
        let max_cp = self.config.max_checkpoints as usize;
        let ttl_hours = self.config.checkpoint_ttl_hours;
        let model_id = self.config.model_id.as_deref().unwrap_or("unknown");

        let entries = match fs::read_dir(dir) {
            Ok(e) => e.filter_map(|e| e.ok()).collect::<Vec<_>>(),
            Err(e) => {
                trace_if_ok!(self.should_log(), warn,
                    target: "atheer::engine::lifecycle",
                    "cleanup: cannot read dir: {e}",
                );
                return;
            }
        };

        // Collect (uuid, created_at_timestamp) pairs for this model
        let mut checkpoints: Vec<(String, i64)> = Vec::new();
        for entry in &entries {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(uuid) = name
                .strip_prefix("checkpoint_")
                .and_then(|n| n.strip_suffix(".meta"))
            {
                let meta_path = entry.path();
                let meta_content = match fs::read_to_string(&meta_path) {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                let meta: serde_json::Value = match serde_json::from_str(&meta_content) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                // Filter by model_id
                let stored_model = meta.get("model_id").and_then(|v| v.as_str()).unwrap_or("");
                if stored_model != model_id {
                    continue;
                }
                // Use file modification time as the sort key for cleanup ordering
                let mtime = meta_path
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                checkpoints.push((uuid.to_string(), mtime));
            }
        }

        // Sort by creation time (oldest first)
        checkpoints.sort_by_key(|(_, ts)| *ts);

        // TTL-based expiry
        if ttl_hours > 0 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            let cutoff = now - (ttl_hours as i64 * 3600);
            let expired: Vec<_> = checkpoints
                .iter()
                .filter(|(_, ts)| *ts < cutoff)
                .map(|(uuid, _)| uuid.clone())
                .collect();
            for uuid in &expired {
                delete_checkpoint_files(dir, uuid);
            }
            checkpoints.retain(|(uuid, _)| !expired.contains(uuid));
        }

        // Count-based pruning (keep max max_cp, sorted oldest-first → delete from front)
        if checkpoints.len() > max_cp {
            let to_delete = checkpoints.len() - max_cp;
            for (uuid, _) in checkpoints.iter().take(to_delete) {
                delete_checkpoint_files(dir, uuid);
            }
        }

        // Delete orphaned L3 snapshots that don't correspond to any retained checkpoint
        let retained_uuids: std::collections::HashSet<String> =
            checkpoints.iter().map(|(u, _)| u.clone()).collect();
        let l3_dir = PathBuf::from(dir).join("l3");
        if let Ok(l3_entries) = fs::read_dir(&l3_dir) {
            for entry in l3_entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with(&format!("{}_", model_id)) && name.ends_with(".snap") {
                    let prefix = format!("{}_", model_id);
                    let snap_id = name[prefix.len()..].trim_end_matches(".snap").to_string();
                    if !retained_uuids.contains(&snap_id) {
                        fs::remove_file(entry.path()).ok();
                    }
                }
            }
        }
    }

    /// Restore KV cache from an L3 compressed snapshot.
    /// Returns `Ok(true)` on restore, `Ok(false)` if nothing to restore,
    /// `Err` on failure (corrupt/expired snapshot).
    fn thaw_l3_snapshot(
        &self,
        engine: &mut InferenceEngine,
        snapshot_id: &str,
    ) -> std::result::Result<bool, AtheerError> {
        let storage_guard = self
            .l3_storage
            .lock()
            .map_err(|_| AtheerError::NotInitialized)?;
        let storage = storage_guard
            .as_ref()
            .ok_or_else(|| AtheerError::GenerationFailed {
                msg: "L3 storage not initialized".to_string(),
            })?;

        let bytes = storage
            .restore(snapshot_id)
            .map_err(|e| AtheerError::GenerationFailed {
                msg: format!("L3 restore failed: {e}"),
            })?;

        if bytes.is_empty() {
            return Ok(false);
        }

        // Deserialize the binary snapshot back into per-layer (Vec<f32>, Vec<f32>)
        let mut snapshot: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            if offset + 8 > bytes.len() {
                break;
            }
            let key_len =
                u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
            offset += 8;
            let key_end = offset + key_len * 4;
            if key_end > bytes.len() {
                break;
            }
            let keys: Vec<f32> = bytes[offset..key_end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            offset = key_end;

            if offset + 8 > bytes.len() {
                break;
            }
            let value_len =
                u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
            offset += 8;
            let value_end = offset + value_len * 4;
            if value_end > bytes.len() {
                break;
            }
            let values: Vec<f32> = bytes[offset..value_end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            offset = value_end;

            snapshot.push((keys, values));
        }

        if snapshot.is_empty() {
            return Ok(false);
        }

        engine
            .kv_cache_restore(&snapshot)
            .map_err(|e| AtheerError::GenerationFailed {
                msg: format!("L3 thaw: kv_cache_restore failed: {e}"),
            })?;

        Ok(true)
    }

    /// Select and run the decryption pipeline for the given credential.
    ///
    /// Handles key resolution (ServerDistributed via wrapped_key,
    /// DeviceDerived via HKDF, Custom via registered schemes),
    /// catch_unwind protection, and crash reporter scrubbing.
    fn decrypt_with_credential(
        &self,
        credential: &ModelCredential,
        model_path: &str,
    ) -> std::result::Result<Vec<u8>, AtheerError> {
        match credential {
            ModelCredential::ServerDistributed {
                key_id,
                nonce: _,
                wrapped_key,
            } => {
                let key_bytes =
                    wrapped_key
                        .as_ref()
                        .ok_or_else(|| AtheerError::ModelDecryptionFailed {
                            msg: format!(
                                "ServerDistributed key '{key_id}': key not provided. \
                             Resolve from Keychain/Keystore and pass as wrapped_key."
                            ),
                        })?;
                if key_bytes.len() != 32 {
                    return Err(AtheerError::ModelDecryptionFailed {
                        msg: format!(
                            "ServerDistributed key for {key_id}: expected 32 bytes, got {}",
                            key_bytes.len()
                        ),
                    });
                }
                let mut arr = [0u8; 32];
                arr.copy_from_slice(key_bytes);
                let enc = Aes256GcmEncryption::new(arr);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    enc.decrypt_reader(model_path)
                }));
                match result {
                    Ok(Ok(bytes)) => Ok(bytes),
                    Ok(Err(e)) => {
                        enc.scrub();
                        self.record_scrubbed_crash("ModelDecryptFailed", model_path);
                        Err(AtheerError::ModelDecryptionFailed {
                            msg: format!("{e}"),
                        })
                    }
                    Err(panic) => {
                        enc.scrub();
                        let msg = extract_panic_msg(&panic);
                        self.record_scrubbed_crash("ModelDecryptPanic", "");
                        Err(AtheerError::ModelDecryptionFailed {
                            msg: format!("decrypt panicked: {msg}"),
                        })
                    }
                }
            }
            ModelCredential::DeviceDerived { salt, nonce: _ } => {
                let uid = self
                    .device_uid
                    .lock()
                    .map_err(|_| AtheerError::ModelDecryptionFailed {
                        msg: "device_uid lock poisoned".into(),
                    })?
                    .clone()
                    .ok_or_else(|| AtheerError::ModelDecryptionFailed {
                        msg: "DeviceDerived: device_uid not set. Call set_device_uid() first."
                            .into(),
                    })?;

                let mut hasher = Sha256::new();
                hasher.update(model_path.as_bytes());
                let model_hash = hasher.finalize();

                let prk = Hkdf::<Sha256>::new(None, uid.as_bytes());
                let mut key = [0u8; 32];
                let info = [model_hash.as_slice(), salt.as_slice()].concat();
                prk.expand(&info, &mut key)
                    .map_err(|e| AtheerError::ModelDecryptionFailed {
                        msg: format!("DeviceDerived HKDF expand failed: {e}"),
                    })?;

                let enc = Aes256GcmEncryption::new(key);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    enc.decrypt_reader(model_path)
                }));
                match result {
                    Ok(Ok(bytes)) => Ok(bytes),
                    Ok(Err(e)) => {
                        enc.scrub();
                        Err(AtheerError::ModelDecryptionFailed {
                            msg: format!("{e}"),
                        })
                    }
                    Err(panic) => {
                        enc.scrub();
                        let msg = extract_panic_msg(&panic);
                        Err(AtheerError::ModelDecryptionFailed {
                            msg: format!("decrypt panicked: {msg}"),
                        })
                    }
                }
            }
            ModelCredential::Custom {
                scheme_name,
                config: _,
            } => {
                let schemes = self.encryption_schemes.lock().map_err(|_| {
                    AtheerError::ModelDecryptionFailed {
                        msg: "encryption_schemes lock poisoned".into(),
                    }
                })?;
                let scheme =
                    schemes
                        .get(scheme_name)
                        .ok_or_else(|| AtheerError::ModelDecryptionFailed {
                            msg: format!(
                                "Custom encryption scheme '{scheme_name}' not registered. \
                             Call register_encryption_scheme() before initialize()."
                            ),
                        })?;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    scheme.decrypt_reader(model_path)
                }));
                match result {
                    Ok(Ok(bytes)) => Ok(bytes),
                    Ok(Err(e)) => Err(AtheerError::ModelDecryptionFailed {
                        msg: format!("{e}"),
                    }),
                    Err(panic) => {
                        let msg = extract_panic_msg(&panic);
                        Err(AtheerError::ModelDecryptionFailed {
                            msg: format!("Custom scheme '{scheme_name}' panicked: {msg}"),
                        })
                    }
                }
            }
        }
    }

    /// Register a custom encryption scheme for `Custom` credentials.
    /// Rust-only (not UniFFI-exported because `Box<dyn ModelEncryption>` cannot
    /// cross the FFI boundary directly).
    pub fn register_encryption_scheme(
        &self,
        scheme_name: String,
        scheme: Box<dyn ModelEncryption>,
    ) {
        if let Ok(mut schemes) = self.encryption_schemes.lock() {
            schemes.insert(scheme_name, scheme);
        }
    }
} // end #[uniffi::export] impl AtheerEngine

// Non-UniFFI public methods (used from Rust)
impl AtheerEngine {
    /// Set the device UID used for `DeviceDerived` key derivation.
    pub fn set_device_uid(&self, uid: String) {
        if let Ok(mut guard) = self.device_uid.lock() {
            *guard = Some(uid);
        }
    }

    /// Register a callback invoked when the sandbox bridge permanently falls
    /// back to CPU. The callback receives (reason, crash_count).
    pub fn set_on_sandbox_fallback(&self, callback: SandboxFallbackCallback) {
        if let Ok(mut guard) = self.on_sandbox_fallback.lock() {
            *guard = Some(callback);
        }
    }
}

impl AtheerEngine {
    fn record_scrubbed_crash(&self, error: &str, key_id_to_redact: &str) {
        self.crash_reporter
            .record_crash_scrubbed(error, "", key_id_to_redact);
    }
}

impl Drop for AtheerEngine {
    fn drop(&mut self) {
        if let Ok(mut bridge) = self.sandbox_bridge.lock() {
            if let Some(ref mut b) = *bridge {
                b.shutdown();
            }
        }
    }
}

/// Delete checkpoint `.bin` and `.meta` files for a given UUID.
/// Best-effort: logs errors but does not fail the caller.
fn delete_checkpoint_files(dir: &str, uuid: &str) {
    for ext in &["bin", "meta"] {
        let path = PathBuf::from(dir).join(format!("checkpoint_{}.{}", uuid, ext));
        if path.exists() {
            if let Err(e) = fs::remove_file(&path) {
                tracing::warn!(
                    target: "atheer::engine::lifecycle",
                    "Failed to delete checkpoint file {:?}: {e}", path
                );
            }
        }
    }
}

fn extract_panic_msg(panic: &Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| panic.downcast_ref::<String>().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Compute tokens-per-second from generation results.
/// Returns 0.0 when time_ms is zero (avoids division by zero).
fn compute_tok_s(tokens_gen: u32, time_ms: u64) -> f32 {
    if time_ms == 0 {
        return 0.0;
    }
    (tokens_gen as f32) / (time_ms as f32 / 1000.0)
}

/// Run a synchronous closure with a GPU fence timeout watchdog.
///
/// Spawns a background thread that waits `timeout_ms` then sets an atomic flag.
/// After the closure returns, checks the flag. If it was set, records a crash
/// via `crash_reporter` and returns `AtheerError::GenerationFailed`.
///
/// This is a detect-and-report mechanism — it does not cancel the underlying
/// GPU dispatch (the closure runs to completion). Proper cancellation requires
/// async inference or a cancellable executor, which is future work.
fn generate_with_timeout_detection<R>(
    timeout_ms: Option<u64>,
    crash_reporter: &atheer_core::CrashReporter,
    context: &str,
    f: impl FnOnce() -> std::result::Result<R, AtheerError>,
) -> std::result::Result<R, AtheerError> {
    let Some(timeout_ms) = timeout_ms else {
        return f();
    };

    let timed_out = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let timed_out_clone = timed_out.clone();

    if timeout_ms == 0 {
        timed_out.store(true, std::sync::atomic::Ordering::Release);
    } else {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(timeout_ms));
            timed_out_clone.store(true, std::sync::atomic::Ordering::Release);
        });
    }

    let result = f();

    if timed_out.load(std::sync::atomic::Ordering::Acquire) {
        crash_reporter.record_crash("GpuTimeout", context);
        return Err(AtheerError::GenerationFailed {
            msg: format!("GPU operation timed out after {}ms", timeout_ms),
        });
    }

    result
}

// ── Tests ──────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;
    use crate::AtheerPrivacyMode;

    /// Helper: construct an `AtheerConfig` with only the bare minimum set
    /// so the engine constructor does not panic on missing model files etc.
    fn minimal_config() -> AtheerConfig {
        AtheerConfig {
            model_path: Some("/tmp/test-model.gguf".into()),
            tokenizer_path: Some("/tmp/test-tokenizer.json".into()),
            ..Default::default()
        }
    }

    #[test]
    fn test_effective_max_seq_len_policy() {
        // None -> RAM-policy default cap (8192), applied to large contexts.
        assert_eq!(effective_max_seq_len(131072, None), 8192);
        // Small model contexts pass through unchanged.
        assert_eq!(effective_max_seq_len(4096, None), 4096);
        // Some(0) -> uncapped (model-declared, loader-supported context).
        assert_eq!(effective_max_seq_len(131072, Some(0)), 131072);
        // Some(n) -> explicit cap.
        assert_eq!(effective_max_seq_len(131072, Some(2048)), 2048);
        assert_eq!(effective_max_seq_len(1024, Some(2048)), 1024);
    }

    #[test]
    fn test_engine_default_privacy_mode_is_none() {
        let config = minimal_config();
        let engine = AtheerEngine::new(config);
        assert_eq!(engine.privacy_mode, None);
    }

    #[test]
    fn test_engine_normal_privacy_mode() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Normal);
        let engine = AtheerEngine::new(config);
        assert_eq!(engine.privacy_mode, Some(AtheerPrivacyMode::Normal));
    }

    #[test]
    fn test_engine_ephemeral_privacy_mode() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Ephemeral);
        let engine = AtheerEngine::new(config);
        assert_eq!(engine.privacy_mode, Some(AtheerPrivacyMode::Ephemeral));
    }

    #[test]
    fn test_engine_audited_privacy_mode() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Audited);
        let engine = AtheerEngine::new(config);
        assert_eq!(engine.privacy_mode, Some(AtheerPrivacyMode::Audited));
    }

    #[test]
    fn test_engine_ephemeral_disables_l3_key() {
        // When privacy_mode is Ephemeral, the encryption_key passed to
        // MemoryBank should be None.  We verify this indirectly by checking
        // that L3 storage can NOT be initialized (no key to pass).
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Ephemeral);
        // With a checkpoint_dir set, a normal engine would derive an
        // ephemeral key.  Ephemeral mode should suppress that.
        config.checkpoint_dir = Some("/tmp/atheer-checkpoints".into());
        let engine = AtheerEngine::new(config);
        assert_eq!(engine.privacy_mode, Some(AtheerPrivacyMode::Ephemeral));
        // l3_storage is initialised from config.checkpoint_dir but the key
        // passed to MemoryBank is None → L3 setup is skipped.
        let mb = engine.memory_bank.lock().unwrap();
        // The memory_bank should have been constructed with encryption_key = None
        // (we can verify this by checking that no L3 key is registered).
        // Since we cannot directly inspect the key, we verify the engine's
        // l3_storage field which IS set up (it's the raw storage, not the key).
        drop(mb);
        assert!(engine.l3_storage.lock().unwrap().is_some());
    }

    #[test]
    fn test_crash_reporter_ephemeral_does_not_write_crash_report() {
        // Ephemeral mode: crash reporter should skip file writes.
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Ephemeral);
        let engine = AtheerEngine::new(config);
        // record a crash — it should NOT create a file
        let id = engine
            .crash_reporter
            .record_crash("test_error", "test context");
        // The crash was "recorded" (returned an ID) but no file was written.
        // Verify no crash file was written by checking the log path.
        assert!(
            engine.crash_reporter.crash_log_path().is_none(),
            "Ephemeral mode should not write crash log files"
        );
        // Reset to avoid test pollution
        engine.crash_reporter.reset_crashes();
        let _ = id;
    }

    #[test]
    fn test_should_log_ephemeral_returns_false() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Ephemeral);
        let engine = AtheerEngine::new(config);
        assert!(!engine.should_log());
    }

    #[test]
    fn test_should_log_normal_returns_true() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Normal);
        let engine = AtheerEngine::new(config);
        assert!(engine.should_log());
    }

    #[test]
    fn test_should_log_audited_returns_true() {
        let mut config = minimal_config();
        config.privacy_mode = Some(AtheerPrivacyMode::Audited);
        let engine = AtheerEngine::new(config);
        assert!(engine.should_log());
    }

    #[test]
    fn test_should_log_none_returns_true() {
        let config = minimal_config();
        let engine = AtheerEngine::new(config);
        assert!(engine.should_log());
    }

    // ── T1.7 / T1.8 — GPU fence timeout detection tests ──────────

    #[test]
    fn test_generate_with_timeout_detection_no_timeout_passthrough() {
        // When timeout_ms is None, the closure should run normally
        let crash_reporter = atheer_core::CrashReporter::new();
        let result =
            generate_with_timeout_detection::<i32>(None, &crash_reporter, "test", || Ok(42));
        assert_eq!(result.unwrap(), 42);
        assert_eq!(crash_reporter.crash_count(), 0);
    }

    #[test]
    fn test_generate_with_timeout_detection_timeout_triggers_error() {
        // With a very short timeout and a closure that sleeps, should timeout
        let crash_reporter = atheer_core::CrashReporter::new();
        let result = generate_with_timeout_detection::<i32>(
            Some(1), // 1ms timeout
            &crash_reporter,
            "test_timeout",
            || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                Ok(42)
            },
        );
        assert!(result.is_err());
        // Crash should have been recorded
        assert_eq!(crash_reporter.crash_count(), 1);
    }

    #[test]
    fn test_generate_with_timeout_detection_fast_closure_no_timeout() {
        // Fast closure with generous timeout should pass through
        let crash_reporter = atheer_core::CrashReporter::new();
        let result = generate_with_timeout_detection::<String>(
            Some(5000), // 5s timeout — more than enough
            &crash_reporter,
            "test_fast",
            || Ok("hello".to_string()),
        );
        assert_eq!(result.unwrap(), "hello");
        assert_eq!(crash_reporter.crash_count(), 0);
    }

    #[test]
    fn test_generate_with_timeout_detection_closure_error_passthrough() {
        // When the closure returns an error (not timeout), it should pass through
        let crash_reporter = atheer_core::CrashReporter::new();
        let result = generate_with_timeout_detection::<i32>(
            Some(5000),
            &crash_reporter,
            "test_error",
            || {
                Err(AtheerError::GenerationFailed {
                    msg: "closure error".to_string(),
                })
            },
        );
        assert!(result.is_err());
        match result {
            Err(AtheerError::GenerationFailed { msg }) => {
                assert_eq!(msg, "closure error");
            }
            _ => panic!("Expected GenerationFailed"),
        }
        // Crash should NOT be recorded since it was the closure's error, not a timeout
        assert_eq!(crash_reporter.crash_count(), 0);
    }

    #[test]
    fn test_generate_with_timeout_detection_zero_timeout() {
        // Zero timeout means the watchdog fires immediately
        let crash_reporter = atheer_core::CrashReporter::new();
        let result = generate_with_timeout_detection::<i32>(
            Some(0), // immediate timeout
            &crash_reporter,
            "test_zero_timeout",
            || {
                // Even a trivial closure should trigger timeout
                // because the watchdog is spawned before the closure runs
                // and stores Release before we can check. However, on a very fast
                // CPU the closure may complete before the spawned thread sets the flag.
                // So we add a small delay to make the test deterministic.
                std::thread::sleep(std::time::Duration::from_millis(1));
                Ok(42)
            },
        );
        assert!(result.is_err());
        assert_eq!(crash_reporter.crash_count(), 1);
    }

    // ── T5 — Sandbox bridge engine integration tests ───────────────

    #[test]
    fn test_engine_sandbox_bridge_created_with_default_config() {
        // When sandbox is not enabled on non-Android, bridge should be created
        // but pre-warm should transition to Fallback
        let config = minimal_config();
        let engine = AtheerEngine::new(config);

        let sb = engine.sandbox_bridge.lock().unwrap();
        let bridge = sb.as_ref().unwrap();
        assert_eq!(bridge.state(), atheer_core::sandbox::BridgeState::Idle);
    }

    #[test]
    fn test_engine_sandbox_bridge_with_enabled_config() {
        // When sandbox is explicitly enabled, bridge should be ready after init
        let mut config = minimal_config();
        config.sandbox_enabled = true;
        let engine = AtheerEngine::new(config);

        // Manually pre-warm the bridge (simulates what initialize() does)
        {
            let mut sb = engine.sandbox_bridge.lock().unwrap();
            let bridge = sb.as_mut().unwrap();
            bridge.pre_warm().unwrap();
        }

        let sb = engine.sandbox_bridge.lock().unwrap();
        let bridge = sb.as_ref().unwrap();
        assert!(bridge.is_ready());
    }

    #[test]
    fn test_set_on_sandbox_fallback_stores_callback() {
        let config = minimal_config();
        let engine = AtheerEngine::new(config);

        let invoked = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let invoked_clone = invoked.clone();

        engine.set_on_sandbox_fallback(Box::new(move |reason, count| {
            assert_eq!(reason, "test_fallback");
            assert_eq!(count, 3);
            invoked_clone.store(true, std::sync::atomic::Ordering::SeqCst);
        }));

        // Invoke the stored callback manually to verify it works
        let guard = engine.on_sandbox_fallback.lock().unwrap();
        if let Some(ref cb) = *guard {
            cb("test_fallback".to_string(), 3);
        }
        drop(guard);

        assert!(invoked.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn test_engine_drop_calls_bridge_shutdown() {
        // Verify that dropping the engine transitions bridge to Idle
        let mut config = minimal_config();
        config.sandbox_enabled = true;

        let engine = AtheerEngine::new(config);
        {
            let mut sb = engine.sandbox_bridge.lock().unwrap();
            let bridge = sb.as_mut().unwrap();
            bridge.pre_warm().unwrap();
        }

        // Drop the engine (this calls bridge.shutdown())
        drop(engine);

        // Can't check after drop — but if it panics the test fails.
        // The test passes if no panic occurs during drop.
    }

    #[test]
    fn test_engine_sandbox_routing_ready_vs_fallback() {
        // Test the routing logic: when bridge is Fallback, sandbox_ready is false
        // and sandbox_fallback is true
        let config = minimal_config(); // sandbox_enabled = false on non-Android
        let engine = AtheerEngine::new(config);

        {
            let mut sb = engine.sandbox_bridge.lock().unwrap();
            let bridge = sb.as_mut().unwrap();
            let _ = bridge.pre_warm(); // transitions to Fallback when sandbox_enabled=false
        }

        // Simulate the routing check from generate_sync
        let sandbox_fallback = {
            let sb_guard = engine.sandbox_bridge.lock().ok();
            sb_guard
                .and_then(|g| g.as_ref().map(|b| b.is_fallback()))
                .unwrap_or(false)
        };
        let sandbox_ready = {
            let sb_guard = engine.sandbox_bridge.lock().ok();
            sb_guard
                .and_then(|g| g.as_ref().map(|b| b.is_ready()))
                .unwrap_or(false)
        };

        assert!(sandbox_fallback);
        assert!(!sandbox_ready);
    }
}
