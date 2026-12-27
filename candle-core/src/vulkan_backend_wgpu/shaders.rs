//! Inline WGSL compute shaders for the wgpu Vulkan backend.
//!
//! WGSL is the **canonical** shader source for this backend. The GLSL files
//! under `candle-core/shaders/*.glsl` are unbuilt reference material only (kept
//! for the Phase 2 quantized-forward-pass port); they are not compiled by
//! `build.rs` nor loaded at runtime. Any new GPU kernel must be added here as
//! WGSL and dispatched from `device.rs`. See change `vulkan-wgsl-gpu-matmul`.

pub const ADD_SHADER: &str = r#"
struct Buffer {
    data: array<f32>,
};

@group(0) @binding(0)
var<storage, read> lhs : Buffer;

@group(0) @binding(1)
var<storage, read> rhs : Buffer;

@group(0) @binding(2)
var<storage, read_write> output : Buffer;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx < arrayLength(&lhs.data) && idx < arrayLength(&rhs.data)) {
        output.data[idx] = lhs.data[idx] + rhs.data[idx];
    }
}
"#;

pub const AFFINE_SHADER: &str = r#"
struct Buffer {
    data: array<f32>,
};

struct Uniforms {
    mul: f32,
    add: f32,
};

@group(0) @binding(0)
var<storage, read> input : Buffer;

@group(0) @binding(1)
var<storage, read_write> output : Buffer;

@group(0) @binding(2)
var<storage, read> uniforms : Uniforms;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx < arrayLength(&input.data)) {
        output.data[idx] = input.data[idx] * uniforms.mul + uniforms.add;
    }
}
"#;

pub const BROADCAST_ADD_SHADER: &str = r#"
struct Buffer {
    data: array<f32>,
};

@group(0) @binding(0)
var<storage, read> lhs : Buffer;

@group(0) @binding(1)
var<storage, read> rhs : Buffer;

@group(0) @binding(2)
var<storage, read_write> output : Buffer;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    let lhs_size = arrayLength(&lhs.data);
    let rhs_size = arrayLength(&rhs.data);
    let out_size = arrayLength(&output.data);

    if (idx < out_size) {
        // For broadcasting, we compute the effective index in each tensor
        // This is a simplified version - full implementation would handle
        // multi-dimensional broadcasting
        let lhs_val = if idx < lhs_size { lhs.data[idx] } else { 0.0 };
        let rhs_val = if idx < rhs_size { rhs.data[idx] } else { 0.0 };
        output.data[idx] = lhs_val + rhs_val;
    }
}
"#;

pub const GEMM_SHADER: &str = r#"
struct Buffer {
    data: array<f32>,
};

// GEMM: C = A * B, shapes [b, m, k] x [b, k, n] -> [b, m, n].
//
// Correctness-first (naive, one invocation per output element). Operand
// indexing is fully strided/offset so that transposed or offset layouts (e.g.
// x.matmul(&w.t())) compute correctly. Stride semantics mirror candle's CPU
// MatMul: per-batch skip strides plus row/col strides for each operand, with a
// contiguous destination. All accumulation is in f32 regardless of I/O dtype.
struct Metadata {
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    lhs_offset: u32,
    rhs_offset: u32,
    dst_offset: u32,
    lhs_batch_stride: u32,
    rhs_batch_stride: u32,
    lhs_stride_m: u32,   // stride between rows of A (elements)
    lhs_stride_k: u32,   // stride between cols of A (elements)
    rhs_stride_k: u32,   // stride between rows of B (elements)
    rhs_stride_n: u32,   // stride between cols of B (elements)
    dst_stride_m: u32,   // contiguous dst row stride (= n)
    dst_stride_n: u32,   // contiguous dst col stride (= 1)
}

@group(0) @binding(0)
var<storage, read> a : Buffer;

@group(0) @binding(1)
var<storage, read> b : Buffer;

@group(0) @binding(2)
var<storage, read_write> c : Buffer;

@group(0) @binding(3)
var<uniform> meta : Metadata;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    let col = global_id.y;
    let batch = global_id.z;

    if (row >= meta.m || col >= meta.n || batch >= meta.batch) {
        return;
    }

    let a_base = meta.lhs_offset + batch * meta.lhs_batch_stride + row * meta.lhs_stride_m;
    let b_base = meta.rhs_offset + batch * meta.rhs_batch_stride + col * meta.rhs_stride_n;

    var sum = 0.0;
    for (var kk = 0u; kk < meta.k; kk = kk + 1u) {
        let a_idx = a_base + kk * meta.lhs_stride_k;
        let b_idx = b_base + kk * meta.rhs_stride_k;
        sum = sum + a.data[a_idx] * b.data[b_idx];
    }

    let c_idx = meta.dst_offset + batch * (meta.m * meta.n)
        + row * meta.dst_stride_m + col * meta.dst_stride_n;
    c.data[c_idx] = sum;
}
"#;

/// Shared WGSL helpers for quantized kernels: packed-byte access, f16
/// scale decoding, and per-element dequantization for Q4_0 / Q8_0 / Q4K.
/// Semantics mirror candle's CPU `Block*::to_float` in
/// `quantized/k_quants.rs` exactly. Prepend to the kernel mains below.
pub const QUANTIZED_DEQUANT_HELPERS: &str = r#"
struct BufU32 { data: array<u32> }

@group(0) @binding(0)
var<storage, read> weights : BufU32;

fn wbyte(pos: u32) -> u32 {
    let w = weights.data[pos >> 2u];
    return (w >> ((pos & 3u) * 8u)) & 0xFFu;
}

fn f16_to_f32(h: u32) -> f32 {
    let sign = (h >> 15u) & 1u;
    let exp = (h >> 10u) & 0x1Fu;
    let man = h & 0x3FFu;
    var v: f32 = 0.0;
    if (exp == 0u) {
        v = f32(man) * 5.9604645e-8;
    } else if (exp == 31u) {
        v = select(0.0, 3.4028235e38, man == 0u);
    } else {
        v = (1.0 + f32(man) / 1024.0) * exp2(f32(exp) - 15.0);
    }
    return select(v, -v, sign == 1u);
}

fn scale_f16(pos: u32) -> f32 {
    let lo = wbyte(pos);
    let hi = wbyte(pos + 1u);
    return f16_to_f32(lo | (hi << 8u));
}

fn dequant_q4_0(idx: u32) -> f32 {
    let blk = idx >> 5u;
    let j = idx & 31u;
    let bp = blk * 18u;
    let d = scale_f16(bp);
    let q = wbyte(bp + 2u + (j & 15u));
    let nib = select(q & 0xFu, q >> 4u, j >= 16u);
    return (f32(nib) - 8.0) * d;
}

fn dequant_q8_0(idx: u32) -> f32 {
    let blk = idx >> 5u;
    let j = idx & 31u;
    let bp = blk * 34u;
    let d = scale_f16(bp);
    let q = wbyte(bp + 2u + j);
    let signed = select(f32(q), f32(q) - 256.0, q >= 128u);
    return signed * d;
}

fn scale_min_k4(j: u32, base: u32) -> vec2<u32> {
    if (j < 4u) {
        let d = wbyte(base + j) & 63u;
        let m = wbyte(base + j + 4u) & 63u;
        return vec2<u32>(d, m);
    }
    let d = (wbyte(base + j + 4u) & 0xFu) | ((wbyte(base + j - 4u) >> 6u) << 4u);
    let m = (wbyte(base + j + 4u) >> 4u) | ((wbyte(base + j) >> 6u) << 4u);
    return vec2<u32>(d, m);
}

fn dequant_q4k(idx: u32) -> f32 {
    let blk = idx / 256u;
    let e = idx % 256u;
    let bp = blk * 144u;
    let d = scale_f16(bp);
    let dm = scale_f16(bp + 2u);
    let sub = e >> 5u;
    let sm = scale_min_k4(sub, bp + 4u);
    let byte_pos = bp + 16u + (e >> 6u) * 32u + (e & 31u);
    let q = wbyte(byte_pos);
    let nib = select(q & 0xFu, q >> 4u, ((e >> 5u) & 1u) == 1u);
    return d * f32(sm.x) * f32(nib) - dm * f32(sm.y);
}

fn dequant(idx: u32, dtype_code: u32) -> f32 {
    switch (dtype_code) {
        case 0u: { return dequant_q4_0(idx); }
        case 1u: { return dequant_q8_0(idx); }
        default: { return dequant_q4k(idx); }
    }
}
"#;

/// Quantized matrix-vector kernel (decode): one workgroup per output
/// row, gridDim.x = n. Activations are F32 at element offset
/// `act_offset`; each thread strides over k, then a workgroup tree
/// reduction produces the row dot product. Prepend
/// `QUANTIZED_DEQUANT_HELPERS` to this source before compiling.
pub const QUANTIZED_MV_SHADER: &str = r#"
struct BufF32 { data: array<f32> }
struct Meta {
    n: u32,
    k: u32,
    m: u32,
    act_offset: u32,
    dtype_code: u32,
}

@group(0) @binding(1)
var<storage, read> act : BufF32;

@group(0) @binding(2)
var<storage, read_write> out : BufF32;

@group(0) @binding(3)
var<uniform> params : Meta;

var<workgroup> partial : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let t = lid.x;
    var acc = 0.0;
    var idx = t;
    loop {
        if (idx >= params.k) { break; }
        acc += dequant(row * params.k + idx, params.dtype_code)
             * act.data[params.act_offset + idx];
        idx += 256u;
    }
    partial[t] = acc;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { partial[t] += partial[t + stride]; }
        workgroupBarrier();
        stride >>= 1u;
    }
    if (t == 0u) { out.data[row] = partial[0]; }
}
"#;

/// Quantized GEMM kernel (prefill): one workgroup per (output row,
/// 32-token seq block). Phase 1 dequantizes a 256-element k-chunk of
/// the weight row into workgroup memory; phase 2 accumulates it
/// against 32 activation rows, so each weight element is read once
/// per 32 tokens. Grid: (n, ceil(m/32)). Prepend
/// `QUANTIZED_DEQUANT_HELPERS` before compiling.
pub const QUANTIZED_MM_SHADER: &str = r#"
struct BufF32 { data: array<f32> }
struct Meta {
    n: u32,
    k: u32,
    m: u32,
    act_offset: u32,
    dtype_code: u32,
}

@group(0) @binding(1)
var<storage, read> act : BufF32;

@group(0) @binding(2)
var<storage, read_write> out : BufF32;

@group(0) @binding(3)
var<uniform> params : Meta;

var<workgroup> wchunk : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let seq0 = wg.y * 32u;
    let t = lid.x;
    var acc = 0.0;
    var k0 = 0u;
    loop {
        if (k0 >= params.k) { break; }
        let idx = k0 + t;
        if (idx < params.k) {
            wchunk[t] = dequant(row * params.k + idx, params.dtype_code);
        } else {
            wchunk[t] = 0.0;
        }
        workgroupBarrier();
        let remain = min(256u, params.k - k0);
        if (t < 32u) {
            let seq = seq0 + t;
            if (seq < params.m) {
                let abase = params.act_offset + seq * params.k + k0;
                var s = 0.0;
                for (var j = 0u; j < remain; j = j + 1u) {
                    s += wchunk[j] * act.data[abase + j];
                }
                acc += s;
            }
        }
        workgroupBarrier();
        k0 += 256u;
    }
    if (t < 32u && seq0 + t < params.m) {
        out.data[(seq0 + t) * params.n + row] = acc;
    }
}
"#;
