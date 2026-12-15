# Candle upstream sync (0.11.1) — Design

Date: 2026-12-16
Status: draft for approval

## Intent

Bring the three vendored Candle crates up to `huggingface/candle`'s current
`main` while preserving Atheer's patches:

- `candle-core`: upstream `main` (`e3e84bdddd7166561f862054a54a82fa49bde1b8`,
  workspace version 0.11.1, 2026-12-12) via the documented `git subtree`
  lineage.
- `candle-transformers`: upstream `main` source, same commit, as a tracked
  copy (not a subtree).
- `candle-coreml`: no upstream source movement exists; keep the current
  source and make it compile against Candle 0.11.1.

Why now: the workspace already references 0.11.1 dependencies in
uncommitted manifest edits, but the vendored crates still declare 0.11.0.
That mismatch makes `[patch.crates-io]` fail to apply for members requiring
`^0.11.1` (notably `candle-coreml`), so Cargo can silently resolve a second
`candle-core` from crates.io. Updating the vendored crates also picks up
upstream bug fixes (50 files, +10,199/−1,190 in `candle-core`; 21 files,
+398/−279 in `candle-transformers` since 0.11.0).

## Goals

1. `candle-core` source equals upstream `main` plus the carried Atheer delta,
   recorded through a new flattened `crate-candle-core` commit whose parent is
   the previous tip (`9f020f291257d7f132306466729c29e8371c0b14`).
2. `candle-transformers` `src/` equals upstream `main` plus four small local
   patches.
3. `candle-coreml` compiles against `candle-core`/`candle-nn` 0.11.1; no
   source pull because its upstream has not moved.
4. No duplicate `candle-core` versions in the workspace dependency graph.
5. Workspace checks: `cargo check`, `cargo test`, `cargo clippy
   --workspace --all-targets -- -D warnings`, `cargo fmt --check` clean on
   Linux; Android `cargo check` clean for `vulkan` + `nnapi`.
6. README/CLAUDE.md vendoring notes updated: pinned version, fork branch
   names, carried-delta description, test counts if they changed.

## Non-goals

- No new features or refactors in `atheer-*` crates beyond compile fixes
  required by Candle API changes.
- No CUDA/cutile build or runtime verification (no CUDA hardware here);
  `cuda`/`cutile` remain uncompiled optional features.
- No Metal build verification (Linux host); the Metal guard is carried but
  only compile-checked on macOS.
- No push to `origin` or PR creation unless asked after verification.
- No source update to `candle-coreml` (its upstream has no new commits).

## Anti-goals (would make this a failure even if it compiles)

- Copying upstream over the local tree wholesale and deleting the Vulkan or
  NNAPI backends.
- Losing the subtree ancestry so the next upstream pull becomes a manual
  fork.
- Leaving the workspace resolving two `candle-core` versions.
- Changing Atheer runtime behavior (privacy, guardrails, cache, sandbox)
  under the guise of an update.

## Constraints

- Vendored crates use normalized standalone manifests (no workspace
  inheritance); keep that form.
- `wgpu = "30.0"` pin and the `vulkan_backend_wgpu/device.rs` v30
  adaptations stay.
- Workspace MSRV 1.87 (wgpu 30).
- `git subtree pull` calls `ensure_clean`; the working tree must be clean
  before the pull.
- Fork push access is available via the authenticated `gh` account
  (`achmadk`, repo scope).
- Android target `aarch64-linux-android` is installed.

## Approaches considered

- **A. Subtree sync through the fork (chosen).** Advance the fork's
  `crate-candle-core` branch with a flattened commit containing upstream
  `main` + Metal guard, then `git subtree pull --squash`. Git performs a
  proper three-way merge between the previous upstream tree, the local
  patched tree, and the new upstream tree. Keeps the README's documented
  lineage; future updates stay routine. Cost: fork branch/commit
  bookkeeping and conflict resolution in the big integration files.
- **B. Manual three-way merge (rejected).** Copy upstream over the tree and
  merge each file against the 0.11.0 base. Same conflicts, but the subtree
  ancestor is not advanced, so the next pull needs manual ancestry repair.
- **C. Sync to the 0.11.1 release point (rejected).** crates.io 0.11.1 was
  published 2026-10-31 but upstream has no `0.11.1` git tag; only six
  `candle-core` and two `candle-transformers` commits separate that point
  from `main`. Same conflict surface, less obvious anchor. The request says
  "upstream branch", so `main` is the target.

## Target state details

### Upstream baseline

- Commit: `e3e84bdddd7166561f862054a54a82fa49bde1b8`
- Workspace version: 0.11.1
- Crates.io latest: 0.11.1 (2026-10-31); no git tag.

### `candle-core` carried delta (must survive)

- WGPU-backed Vulkan backend: `src/vulkan_backend_wgpu/*`,
  `src/dummy_vulkan_backend.rs`, `src/quantized/vulkan.rs`, `wgpu 30` pin,
  `vulkan` feature, Android-only real backend.
- NNAPI backend: `src/nnapi_backend/*`, `nnapi` feature (implies `vulkan`),
  device constructors/enum variants, storage/tensor/quantized arms.
- Metal empty-device guard: `MetalDevice::new` returns `Err` instead of
  panicking when the ordinal is unavailable (upstream still unguarded).
- `#![allow(clippy::all)]` at crate root for vendored code.
- Normalized standalone `Cargo.toml` (no `workspace = true` inheritance),
  macOS `libc` pin, target-gated wgpu/pollster/bytemuck.
- Local extra tests: `tests/nnapi_tests.rs`, `tests/nnapi_ahb_ffi_tests.rs`,
  `tests/vulkan_tests.rs`, plus `tests/quantized_tests.rs` additions.

Overlap with upstream changes (expect conflicts): `src/custom_op.rs`,
`src/device.rs`, `src/error.rs`, `src/lib.rs`, `src/quantized/mod.rs`,
`src/quantized/tokenizer.rs`, `src/storage.rs`, `src/tensor.rs`,
`src/cpu/erf.rs`, `src/npy.rs`, `src/pickle.rs`, `src/utils.rs`,
`src/metal_backend/mod.rs`, `Cargo.toml`. Local-only changes in
`safetensors.rs`, `display.rs`, `quantized/ggml_file.rs` do not overlap and
should merge cleanly.

Upstream removals to adopt: the `ug` feature, `candle-ug` dependency, and
`UgIOp1` custom op are gone; `StorageRef`/`StorageMutRef` are newly
exported; tokenizers switches from `onig` to `fancy-regex`; `parking_lot` is
added; a CUDA-only `cutile` optional feature is added.

### `candle-transformers` carried delta (must survive)

1. `src/lib.rs`: `#![allow(clippy::all)]`.
2. `src/models/quantized_lfm2.rs`: `ModelWeights::clear_kv_cache()`.
3. `src/models/quantized_llama.rs`: `kv_cache_snapshot()` /
   `kv_cache_restore()`.
4. `src/models/voxtral/model.rs`: `use rand::RngExt` (local manifest uses
   rand 0.10).

The former `modernbert.rs` patch (`remove use core::f32`) is now upstream;
drop it. Upstream changes avoid `quantized_llama.rs` and
`quantized_lfm2.rs`, so patches 2 and 3 apply to unchanged files.

### `candle-coreml`

Fork `achmadk/candle-coreml` `main` is at `acb71991` (2026-06-25); the
original `mazhewitt/candle-cormel` has no newer commits. No pull. Keep local
patches: clippy allows, macOS `cfg` gates on cache helpers, doc `ignore`
blocks, normalized manifest. Only dependency/API alignment.

## Execution plan

### Phase 0 — branch and clear the tree

1. Create `chore/candle-0.11.1` from `main`.
2. Commit the existing uncommitted dependency bumps (8 manifests:
   `atheer-accel`, `atheer-core`, `atheer-ffi`, `atheer-memory-bank`,
   `atheer-orchestrator`, `candle-core`, `candle-coreml`,
   `candle-transformers`) as `chore(deps): bump ...`. This is required for
   `git subtree pull` and keeps the sync diff separate.
3. Leave untracked `bench-report.json` alone (does not block subtree).
4. This design document is committed separately as `a50cfff`; it is not part
   of the sync branch work. Note that `git subtree`'s `ensure_clean` rejects
   staged as well as unstaged changes, so Phase 2 starts only after the eight
   manifests are committed and `git status` shows no staged/modified tracked
   files.

### Phase 1 — advance the fork

1. Clone `achmadk/candle`; add `huggingface/candle` as `upstream`; fetch.
2. Create `patched-v0.11.1` at `e3e84bd` (upstream `main`).
3. Apply the Metal empty-device guard from `b05c9b4` (verify it is still
   absent upstream; it is at time of writing). Commit.
4. Push `patched-v0.11.1` to the fork.
5. Flatten:

   ```bash
   TREE=$(git rev-parse 'patched-v0.11.1^{tree}:candle-core')
   git commit-tree "$TREE" -p 9f020f291257d7f132306466729c29e8371c0b14 \
     -m "chore: retree candle-core to upstream main (0.11.1) with metal fix"
   ```

   Push the resulting commit to `crate-candle-core` (fast-forward from
   `9f020f2`).

### Phase 2 — `candle-core` subtree pull

1. Add remote `candle-core-upstream` →
   `https://github.com/achmadk/candle.git`; fetch.
2. `git subtree pull --prefix=candle-core --squash candle-core-upstream
   crate-candle-core`.
3. Resolve conflicts per the rules below. Keep the new subtree commit as the
   merge commit; do not squash the resolution into a plain commit.

Conflict rules:

- **Manifest**: keep the normalized standalone form. Set `version = 0.11.1`;
  `candle-kernels`/`candle-metal-kernels` 0.11.1; add `parking_lot = "0.12.5"`;
  add `cutile = "=0.5.0"` optional + `cutile` feature (declared to keep
  upstream cfgs valid, never enabled); remove `candle-ug` and `ug`; switch
  tokenizers feature to `fancy-regex`; keep `wgpu`/`pollster`/`bytemuck`
  Android-gated at wgpu 30; keep the macOS `libc` pin; keep existing local
  dep bumps (zip 9.9.0, yoke 0.8.4, etc.). Carry over every upstream target
  stanza that has a corresponding file, including `[[example]] cutile` with
  `required-features = ["cutile"]` — without the stanza, `cargo clippy
  --all-targets` would compile `examples/cutile.rs` with the feature off.
- **`lib.rs`**: keep clippy allow and Vulkan/NNAPI modules/exports; take
  upstream `StorageRef`/`StorageMutRef` exports and `ug` removal.
- **`device.rs` / `storage.rs` / `tensor.rs` / `quantized/mod.rs`**:
  take upstream's new structure, then re-insert the NNAPI/Vulkan enum
  variants, constructors, match arms, and `to_device` transfers. Where
  upstream's rewrite changed a signature, adapt the NNAPI/Vulkan side to the
  new signature; do not revert upstream.
- **`custom_op.rs`**: take upstream rewrite; drop `UgIOp1`; keep local
  changes only where still required.
- **`error.rs` / `display.rs`**: keep local Vulkan/NNAPI variants and their
  display arms; take upstream additions.
- **`metal_backend/mod.rs`**: keep the empty-device guard (it is also in the
  flattened base, so this should be a no-op).
- **`npy.rs` / `pickle.rs` / `utils.rs` / `cpu/erf.rs`**: keep local
  modifications and take upstream edits around them.
- **New local dirs/files** stay untouched:
  `nnapi_backend/`, `vulkan_backend_wgpu/`, `dummy_vulkan_backend.rs`,
  `quantized/vulkan.rs`.
- **Tests**: take upstream test changes, then re-apply local additions on
  top. In `tests/tensor_tests.rs` this means the compile-time `Tensor:
  Send + Sync` guard (protects against the NNAPI raw-pointer regression); in
  `tests/quantized_tests.rs` it means the Vulkan/NNAPI panic arms. Keep the
  local `nnapi_tests.rs`, `nnapi_ahb_ffi_tests.rs`, and `vulkan_tests.rs`
  files.

### Phase 3 — `candle-transformers`

1. Replace `src/` with upstream `main`'s `candle-transformers/src/` (from
   the upstream clone/archive).
2. Re-apply the four patches listed above.
3. Manifest: `version = 0.11.1`; `candle`/`candle-nn`/`candle-flash-attn`
   0.11.1; keep rand 0.10.5 and the normalized dependency set.
4. Keep local `tests/` as-is (README procedure: replace only `src/`).

### Phase 4 — `candle-coreml`

1. No source pull.
2. Confirm the manifest's `candle-core = "0.11.1"` resolves to the local path
   via `[patch.crates-io]`, and that `candle-nn = "0.11.1"` resolves from
   crates.io. There is no local `candle-nn` crate and no patch entry for it
   (the root entry is commented out); its own `candle-core` dependency is
   what gets patched to the local path. Do not vendor or patch `candle-nn`.
3. `cargo check -p candle-coreml`; fix only API breaks in its local code.

### Phase 5 — workspace fallout

1. `cargo tree -i candle-core` must show exactly one package (0.11.1, path).
2. Fix `atheer-*` compile breaks caused by Candle API changes (expected to
   be small; most Atheer code uses Tensor/Device APIs that are stable).
3. Regenerate `Cargo.lock` here, after the local crates actually declare
   0.11.1. Phase 0 leaves the lock stale on purpose: the manifest bumps
   reference 0.11.1 before the vendored crate versions change, so no
   resolvable lock exists until after Phase 2/3. Run `cargo update -p
   candle-core -p candle-transformers` (or a plain `cargo check` refresh)
   and commit the result as its own `chore(deps): refresh Cargo.lock`
   commit — not folded into the subtree merge.
4. Update `README.md` vendored-dependencies section: pinned release 0.11.1,
   fork branch `patched-v0.11.1`, flattened tip SHA, carried delta wording
   (drop `ug`, add `cutile` note if included), and any changed test counts.
   Update `CLAUDE.md` "820 tests" line only if the observed count changes.

### Phase 6 — verification

Run, in order, and attach output to the final report:

```bash
cargo check -p candle-core
cargo check -p candle-core --features vulkan
cargo check -p candle-core --target aarch64-linux-android --features vulkan
cargo check -p candle-core --target aarch64-linux-android --features nnapi
cargo test -p candle-core
cargo test -p candle-transformers
cargo check -p candle-coreml
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

Notes: on `x86_64-linux`, `--features vulkan` compiles the dummy backend
(real backend is Android-gated), so the Android cross-check is the meaningful
Vulkan/NNAPI compile. Metal cannot be compiled on Linux; document that gap.
If `cargo test --workspace` hits pre-existing ignored tests (3 in
`atheer-core`, 5 doc tests), keep them ignored and report the count.

### Phase 7 — commit layout

1. `chore(deps): bump ...` — existing manifest bumps (Phase 0).
2. Subtree merge commit from `git subtree pull` — `candle-core` sync plus
   conflict resolutions.
3. `chore(candle-transformers): sync src to upstream main (0.11.1)`.
4. `chore(candle-coreml): align with candle 0.11.1`.
5. `chore(deps): refresh Cargo.lock` — lockfile regenerated after the
   version bumps.
6. `docs: update vendored dependency notes`.

No push, no PR unless requested after verification.

## Decisions made (builder may treat as settled)

- Target `main` at `e3e84bd`, not the 0.11.1 publication point.
- Keep `candle-transformers` on rand 0.10.5 and re-apply the one-line
  `RngExt` patch rather than downgrading to 0.9; this preserves the existing
  local dependency choice and matches the workspace's rand 0.10 usage.
- Adopt upstream's `fancy-regex` tokenizers feature; fall back to `onig` only
  if 0.23.2 cannot build with `fancy-regex`.
- Include the `cutile` optional feature/dependency to keep upstream cfgs
  declared; it stays disabled.
- Drop `ug` entirely (upstream removed it).
- Commit the pending dependency bumps separately before the subtree pull.
- Leave `Cargo.lock` stale through Phase 0 and refresh it in a dedicated
  commit after the local crates declare 0.11.1.
- `candle-nn` stays a crates.io dependency; only its `candle-core` edge is
  patched to the local path.
- Carry all upstream target stanzas into the normalized manifests, including
  `[[example]] cutile` with its required feature.
- Re-apply local test additions (Send+Sync guard, Vulkan/NNAPI arms) on top
  of upstream test changes.
- Keep `candle-coreml` source untouched.

## Risks

- `quantized/mod.rs` and `custom_op.rs` are large upstream rewrites
  overlapping local changes; hunk-level resolution will take most of the
  time.
- Upstream's `StorageRef`/`StorageMutRef` introduction may require reshaping
  the NNAPI/Vulkan storage implementations, not just match arms.
- Android Vulkan/NNAPI is compile-verified only; no device runtime check.
- Metal and candle-coreml macOS paths cannot be compiled on this Linux host;
  they rely on the carried patch and code review.
- The subtree pull is a merge commit; a careless resolution can silently drop
  upstream changes. Verification includes the full test suite and `cargo
  tree` duplicate check.

## Left to the builder

- Exact hunk resolution decisions inside the overlapping files.
- Adapting NNAPI/Vulkan trait impls to upstream signature changes.
- Whether any Atheer-side compile fix needs a small behavior-preserving
  shim; if a fix would change behavior, stop and raise it.
- Updating test counts/docs based on observed results.
