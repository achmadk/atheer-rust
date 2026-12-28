#[cfg(all(feature = "vulkan", target_os = "android"))]
mod device;
#[cfg(all(feature = "vulkan", target_os = "android"))]
mod shaders;

#[cfg(all(feature = "vulkan", target_os = "android"))]
pub use device::VulkanDevice;
#[cfg(all(feature = "vulkan", target_os = "android"))]
pub(crate) use device::{GemmMeta, QuantizedMeta};
#[cfg(all(feature = "vulkan", target_os = "android"))]
pub use shaders::{
    ADD_SHADER, AFFINE_SHADER, BROADCAST_ADD_SHADER, GEMM_SHADER, QUANTIZED_DEQUANT_HELPERS,
    QUANTIZED_MM_SHADER, QUANTIZED_MV_SHADER,
};

#[derive(thiserror::Error, Debug)]
pub enum VulkanError {
    #[error("{0}")]
    Message(String),
    #[error("wgpu error: {0}")]
    Wgpu(String),
    #[error("buffer mapping error: {0}")]
    Mapping(String),
}

impl From<String> for VulkanError {
    fn from(e: String) -> Self {
        VulkanError::Message(e)
    }
}

impl From<wgpu::Error> for VulkanError {
    fn from(e: wgpu::Error) -> Self {
        VulkanError::Wgpu(e.to_string())
    }
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanStorage")
            .field("count", &self.count)
            .field("dtype", &self.dtype)
            .finish()
    }
}

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, Error, Layout, Result, Shape};

#[cfg(all(feature = "vulkan", target_os = "android"))]
pub struct VulkanStorage {
    buffer: wgpu::Buffer,
    count: usize,
    dtype: DType,
    device: VulkanDevice,
}

#[cfg(not(all(feature = "vulkan", target_os = "android")))]
pub struct VulkanStorage;

#[cfg(all(feature = "vulkan", target_os = "android"))]
impl VulkanStorage {
    pub fn new(buffer: wgpu::Buffer, count: usize, dtype: DType, device: VulkanDevice) -> Self {
        Self {
            buffer,
            count,
            dtype,
            device,
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    #[allow(dead_code)]
    fn alloc_result_storage(&self, elem_count: usize) -> Result<VulkanStorage> {
        let size = elem_count * self.dtype.size_in_bytes();
        let buffer = self.device.allocate_buffer(
            size as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;
        Ok(VulkanStorage::new(
            buffer,
            elem_count,
            self.dtype,
            self.device.clone(),
        ))
    }

    fn bytes_to_f32(&self, bytes: &[u8], layout: &Layout) -> Result<Vec<f32>> {
        let shape = layout.shape();
        let elem_count = shape.elem_count();
        match self.dtype {
            DType::F32 => {
                let ptr = bytes.as_ptr() as *const f32;
                Ok(unsafe { std::slice::from_raw_parts(ptr, elem_count).to_vec() })
            }
            DType::F16 => {
                let ptr = bytes.as_ptr() as *const u16;
                let halfs: Vec<f32> = unsafe { std::slice::from_raw_parts(ptr, elem_count) }
                    .iter()
                    .map(|&h| half::f16::from_bits(h).to_f32())
                    .collect();
                Ok(halfs)
            }
            DType::BF16 => {
                let ptr = bytes.as_ptr() as *const u16;
                let vals: Vec<f32> = unsafe { std::slice::from_raw_parts(ptr, elem_count) }
                    .iter()
                    .map(|&h| half::bf16::from_bits(h).to_f32())
                    .collect();
                Ok(vals)
            }
            DType::U32 => {
                let ptr = bytes.as_ptr() as *const u32;
                Ok(unsafe { std::slice::from_raw_parts(ptr, elem_count) }
                    .iter()
                    .map(|&v| v as f32)
                    .collect())
            }
            _ => Err(Error::Vulkan(VulkanError::Message(format!(
                "bytes_to_f32 not supported for dtype {:?}",
                self.dtype
            )))),
        }
    }

    fn bytes_to_u32(&self, bytes: &[u8], layout: &Layout) -> Result<Vec<u32>> {
        let shape = layout.shape();
        let elem_count = shape.elem_count();
        match self.dtype {
            DType::U32 => {
                let ptr = bytes.as_ptr() as *const u32;
                Ok(unsafe { std::slice::from_raw_parts(ptr, elem_count).to_vec() })
            }
            DType::I64 => {
                let ptr = bytes.as_ptr() as *const i64;
                Ok(unsafe { std::slice::from_raw_parts(ptr, elem_count) }
                    .iter()
                    .map(|&x| x as u32)
                    .collect())
            }
            _ => Err(Error::Vulkan(VulkanError::Message(format!(
                "bytes_to_u32 not supported for dtype {:?}",
                self.dtype
            )))),
        }
    }

    /// Read this storage's values as f32 in row-major logical order,
    /// honoring `layout` strides/offset (including stride-0 broadcast
    /// layouts produced by scalar `broadcast_as`). The whole underlying
    /// buffer is decoded first (dtype must be F32/F16/BF16/U32).
    fn read_values_f32(&self, layout: &Layout) -> Result<Vec<f32>> {
        let bytes = self.read_to_bytes()?;
        let total = self.count;
        let decode =
            |bytes: &[u8]| -> Result<Vec<f32>> {
                match self.dtype {
                    DType::F32 => {
                        let ptr = bytes.as_ptr() as *const f32;
                        Ok(unsafe { std::slice::from_raw_parts(ptr, total) }.to_vec())
                    }
                    DType::F16 => Ok(unsafe {
                        std::slice::from_raw_parts(bytes.as_ptr() as *const u16, total)
                    }
                    .iter()
                    .map(|&h| half::f16::from_bits(h).to_f32())
                    .collect()),
                    DType::BF16 => Ok(unsafe {
                        std::slice::from_raw_parts(bytes.as_ptr() as *const u16, total)
                    }
                    .iter()
                    .map(|&h| half::bf16::from_bits(h).to_f32())
                    .collect()),
                    DType::U32 => Ok(unsafe {
                        std::slice::from_raw_parts(bytes.as_ptr() as *const u32, total)
                    }
                    .iter()
                    .map(|&v| v as f32)
                    .collect()),
                    _ => Err(Error::Vulkan(VulkanError::Message(format!(
                        "read_values_f32 not supported for dtype {:?}",
                        self.dtype
                    )))),
                }
            };
        let buf = decode(&bytes)?;
        let shape = layout.shape();
        let dims = shape.dims();
        let strides = layout.stride();
        let start = layout.start_offset();
        let elem_count = shape.elem_count();
        if layout.is_contiguous() {
            return Ok(buf[start..start + elem_count].to_vec());
        }
        let mut out = Vec::with_capacity(elem_count);
        for linear in 0..elem_count {
            let mut rem = linear;
            let mut offset = start;
            for d in (0..dims.len()).rev() {
                let coord = rem % dims[d];
                rem /= dims[d];
                offset += coord * strides[d];
            }
            out.push(buf[offset]);
        }
        Ok(out)
    }

    fn write_from_f32(&mut self, data: &[f32], offset: usize) -> Result<()> {
        let elem_size = self.dtype.size_in_bytes();
        let offset_bytes = offset * elem_size;
        if data.len() * elem_size + offset_bytes > self.count * elem_size {
            crate::bail!("data too large for wgpu storage");
        }

        let bytes: Vec<u8> = match self.dtype {
            DType::F32 => data.iter().flat_map(|&x| x.to_le_bytes()).collect(),
            DType::F16 => data
                .iter()
                .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                .collect(),
            DType::BF16 => data
                .iter()
                .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                .collect(),
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(format!(
                    "write_from_f32 not supported for dtype {:?}",
                    self.dtype
                ))))
            }
        };

        if offset_bytes % 4 == 0 {
            // `write_buffer` pads the payload to a 4-byte multiple itself.
            self.device
                .write_buffer(&self.buffer, offset_bytes as u64, &bytes)?;
        } else {
            // queue.write_buffer requires a 4-byte-aligned offset, which an
            // odd f16/bf16 element offset violates. Splice into the current
            // contents and rewrite the whole (padded) buffer instead.
            let mut cur = self.read_to_bytes()?;
            cur.splice(
                offset_bytes..offset_bytes + bytes.len(),
                bytes.iter().copied(),
            );
            self.device.write_buffer(&self.buffer, 0, &cur)?;
        }
        Ok(())
    }

    fn read_to_bytes(&self) -> Result<Vec<u8>> {
        // STORAGE buffers cannot be mapped directly (map_async requires
        // MAP_READ, which cannot combine with STORAGE); read back through
        // the MAP_READ staging buffer in `read_buffer`. Storage buffers
        // carry COPY_SRC so the staging copy validates. Buffers are
        // allocated 4-byte-rounded, so truncate any padding.
        let size = self.count * self.dtype.size_in_bytes();
        let mut data = self.device.read_buffer(&self.buffer)?;
        data.truncate(size);
        Ok(data)
    }

    /// Build GEMM shader metadata from operand layouts.
    ///
    /// Batch (skip) strides replicate candle's CPU `MatMul::ab_skip`; row/col
    /// strides are the trailing two layout strides. The destination is contiguous
    /// `[b, m, n]`. This makes transposed / offset operands (e.g. `x.matmul(&w.t())`)
    /// index correctly on the GPU.
    fn gemm_meta(
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<GemmMeta> {
        let (b, m, n, k) = bmnk;
        let lhs_stride = lhs_l.stride();
        let rhs_stride = rhs_l.stride();
        let lhs_rank = lhs_stride.len();
        let rhs_rank = rhs_stride.len();
        if lhs_rank < 2 || rhs_rank < 2 {
            return Err(Error::Vulkan(VulkanError::Message(
                "matmul requires rank >= 2 operands".to_string(),
            )));
        }

        let lhs_stride_m = lhs_stride[lhs_rank - 2];
        let lhs_stride_k = lhs_stride[lhs_rank - 1];
        let rhs_stride_k = rhs_stride[rhs_rank - 2];
        let rhs_stride_n = rhs_stride[rhs_rank - 1];

        // Batch skip strides (mirrors MatMul::ab_skip). Defaults assume the
        // contiguous packing m*k / k*n when there is no explicit batch dim.
        let lhs_batch_stride = match lhs_stride[..lhs_rank - 2] {
            [s1, stride] if s1 == stride * lhs_l.dims()[1] => stride,
            [_, stride] if lhs_l.dims()[0] == 1 => stride,
            [stride, _] if lhs_l.dims()[1] == 1 => stride,
            [stride] => stride,
            [] => m * k,
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(
                    "matmul: non-contiguous lhs batch striding not supported".to_string(),
                )))
            }
        };
        let rhs_batch_stride = match rhs_stride[..rhs_rank - 2] {
            [s1, stride] if s1 == stride * rhs_l.dims()[1] => stride,
            [_, stride] if rhs_l.dims()[0] == 1 => stride,
            [stride, _] if rhs_l.dims()[1] == 1 => stride,
            [stride] => stride,
            [] => n * k,
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(
                    "matmul: non-contiguous rhs batch striding not supported".to_string(),
                )))
            }
        };

        Ok(GemmMeta {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            batch: b as u32,
            lhs_offset: lhs_l.start_offset() as u32,
            rhs_offset: rhs_l.start_offset() as u32,
            dst_offset: 0,
            lhs_batch_stride: lhs_batch_stride as u32,
            rhs_batch_stride: rhs_batch_stride as u32,
            lhs_stride_m: lhs_stride_m as u32,
            lhs_stride_k: lhs_stride_k as u32,
            rhs_stride_k: rhs_stride_k as u32,
            rhs_stride_n: rhs_stride_n as u32,
            dst_stride_m: n as u32,
            dst_stride_n: 1,
        })
    }
}

/// Reinterpret an `f32` slice as its little-endian byte representation.
#[cfg(all(feature = "vulkan", target_os = "android"))]
fn bytemuck_f32(data: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

#[cfg(not(all(feature = "vulkan", target_os = "android")))]
impl VulkanStorage {
    pub fn new(_buffer: (), _count: usize, _dtype: DType, _device: VulkanDevice) -> Self {
        unreachable!()
    }
}

#[cfg(all(feature = "vulkan", target_os = "android"))]
impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "try_clone not implemented for wgpu".to_string(),
        )))
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let size = self.count * self.dtype.size_in_bytes();
        let data = self.read_to_bytes()?;
        match self.dtype {
            DType::U8 => Ok(CpuStorage::U8(data)),
            DType::U32 => {
                let values: Vec<u32> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const u32, size / 4).to_vec()
                };
                Ok(CpuStorage::U32(values))
            }
            DType::I64 => {
                let values: Vec<i64> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const i64, size / 8).to_vec()
                };
                Ok(CpuStorage::I64(values))
            }
            DType::F16 => {
                let values: Vec<half::f16> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const half::f16, size / 2).to_vec()
                };
                Ok(CpuStorage::F16(values))
            }
            DType::BF16 => {
                let values: Vec<half::bf16> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const half::bf16, size / 2)
                        .to_vec()
                };
                Ok(CpuStorage::BF16(values))
            }
            DType::F32 => {
                let values: Vec<f32> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const f32, size / 4).to_vec()
                };
                Ok(CpuStorage::F32(values))
            }
            DType::F64 => {
                let values: Vec<f64> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const f64, size / 8).to_vec()
                };
                Ok(CpuStorage::F64(values))
            }
            DType::I32 => {
                let values: Vec<i32> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const i32, size / 4).to_vec()
                };
                Ok(CpuStorage::I32(values))
            }
            DType::I16 => {
                let values: Vec<i16> = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const i16, size / 2).to_vec()
                };
                Ok(CpuStorage::I16(values))
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(Error::UnsupportedDTypeForOp(self.dtype, "to_cpu_storage"))
            }
        }
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let shape = layout.shape();
        let count = shape.elem_count();

        let output = self.device.allocate_buffer(
            (count * self.dtype.size_in_bytes()) as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;

        self.device.dispatch_affine(
            shaders::AFFINE_SHADER,
            &self.buffer,
            &output,
            count as u32,
            mul as f32,
            add as f32,
        )?;

        Ok(VulkanStorage::new(
            output,
            count,
            self.dtype,
            self.device.clone(),
        ))
    }

    fn powf(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let bytes = self.read_to_bytes()?;
        let shape = layout.shape();
        let values = self.bytes_to_f32(&bytes, layout)?;
        let result: Vec<f32> = values.iter().map(|&x| x.powf(alpha as f32)).collect();

        let mut storage = self.device.zeros_impl(&shape, self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&result, 0)?;
        Ok(storage)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let bytes = self.read_to_bytes()?;
        let shape = layout.shape();
        let values = self.bytes_to_f32(&bytes, layout)?;
        let result: Vec<f32> = values
            .iter()
            .map(|&x| {
                if x < 0.0 {
                    alpha as f32 * (x.exp() - 1.0)
                } else {
                    x
                }
            })
            .collect();

        let mut storage = self.device.zeros_impl(&shape, self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&result, 0)?;
        Ok(storage)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, _dims: &[usize]) -> Result<Self> {
        let bytes = self.read_to_bytes()?;
        let shape = layout.shape();
        let values = self.bytes_to_f32(&bytes, layout)?;

        let _elems: usize = shape.dims().iter().product();
        let result = match op {
            ReduceOp::Sum => values.iter().sum::<f32>(),
            ReduceOp::Max => values.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            ReduceOp::Min => values.iter().cloned().fold(f32::INFINITY, f32::min),
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(format!(
                    "reduce op {:?} not implemented for wgpu",
                    op
                ))))
            }
        };

        let mut storage = self.device.zeros_impl(&crate::Shape::from(1), self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&[result], 0)?;
        Ok(storage)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        // CPU round-trip (same pattern as unary_impl): decode both operands
        // in logical order honoring layouts (incl. broadcast), compare, and
        // return a U32 storage. U32 (rather than candle-CPU's U8) matches
        // what this backend's where_cond reader (bytes_to_f32) consumes and
        // what Gemma attention masks use.
        let lhs_values = self.read_values_f32(lhs_l)?;
        let rhs_values = rhs.read_values_f32(rhs_l)?;
        if lhs_values.len() != rhs_values.len() {
            return Err(Error::Vulkan(VulkanError::Message(format!(
                "cmp: operand length mismatch ({} vs {})",
                lhs_values.len(),
                rhs_values.len()
            ))));
        }
        let result: Vec<u32> = lhs_values
            .iter()
            .zip(rhs_values.iter())
            .map(|(&a, &b)| {
                let hit = match op {
                    CmpOp::Eq => a == b,
                    CmpOp::Ne => a != b,
                    CmpOp::Le => a <= b,
                    CmpOp::Ge => a >= b,
                    CmpOp::Lt => a < b,
                    CmpOp::Gt => a > b,
                };
                hit as u32
            })
            .collect();
        let shape = lhs_l.shape();
        let storage = self.device.zeros_impl(shape, DType::U32)?;
        let bytes: Vec<u8> = result.iter().flat_map(|&x| x.to_le_bytes()).collect();
        storage.device.write_buffer(&storage.buffer, 0, &bytes)?;
        Ok(storage)
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        // CPU round-trip conversion (consistent with unary_impl/powf in this
        // backend). Callers keep activations F32 in the per-token path, so
        // conversions here are load-time or prefill-only (audit: task 6.2).
        match (self.dtype, dtype) {
            (DType::F32, DType::F16)
            | (DType::F32, DType::BF16)
            | (DType::F16, DType::F32)
            | (DType::F16, DType::BF16)
            | (DType::BF16, DType::F32)
            | (DType::BF16, DType::F16)
            | (DType::U32, DType::F32)
            | (DType::U32, DType::F16)
            | (DType::U32, DType::BF16) => {}
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(format!(
                    "to_dtype {:?} -> {:?} not implemented for wgpu",
                    self.dtype, dtype
                ))))
            }
        }
        let values = self.read_values_f32(layout)?;
        let shape = layout.shape();
        let mut storage = self.device.zeros_impl(shape, dtype)?;
        storage.write_from_f32(&values, 0)?;
        Ok(storage)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let bytes = self.read_to_bytes()?;
        let shape = layout.shape();
        let values = self.bytes_to_f32(&bytes, layout)?;

        let result: Vec<f32> = match B::KERNEL {
            "usilu" => values.iter().map(|&x| x / (1.0 + (-x).exp())).collect(),
            "uexp" => values.iter().map(|&x| x.exp()).collect(),
            "usqrt" => values.iter().map(|&x| x.sqrt()).collect(),
            "usqr" => values.iter().map(|&x| x * x).collect(),
            "urecip" => values.iter().map(|&x| 1.0 / x).collect(),
            "uneg" => values.iter().map(|&x| -x).collect(),
            "uabs" => values.iter().map(|&x| x.abs()).collect(),
            "urelu" => values.iter().map(|&x| x.max(0.0)).collect(),
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(format!(
                    "unary op {} not implemented for wgpu",
                    B::KERNEL
                ))))
            }
        };

        let mut storage = self.device.zeros_impl(&shape, self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&result, 0)?;
        Ok(storage)
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let shape = lhs_l.shape();
        let count = shape.elem_count();

        match B::KERNEL {
            "add" => {
                let output = self.device.allocate_buffer(
                    (count * self.dtype.size_in_bytes()) as u64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                )?;

                self.device.dispatch_binary_op(
                    shaders::ADD_SHADER,
                    &self.buffer,
                    &rhs.buffer,
                    &output,
                    count as u32,
                )?;

                return Ok(VulkanStorage::new(
                    output,
                    count,
                    self.dtype,
                    self.device.clone(),
                ));
            }
            _ => {}
        }

        let lhs_bytes = self.read_to_bytes()?;
        let rhs_bytes = rhs.read_to_bytes()?;
        let lhs_values = self.bytes_to_f32(&lhs_bytes, lhs_l)?;
        let rhs_values = self.bytes_to_f32(&rhs_bytes, rhs_l)?;

        let result: Vec<f32> = match B::KERNEL {
            "add" => lhs_values
                .iter()
                .zip(rhs_values.iter())
                .map(|(&a, &b)| a + b)
                .collect(),
            "mul" => lhs_values
                .iter()
                .zip(rhs_values.iter())
                .map(|(&a, &b)| a * b)
                .collect(),
            "div" => lhs_values
                .iter()
                .zip(rhs_values.iter())
                .map(|(&a, &b)| a / b)
                .collect(),
            _ => {
                return Err(Error::Vulkan(VulkanError::Message(format!(
                    "binary op {} not implemented for wgpu",
                    B::KERNEL
                ))))
            }
        };

        let mut storage = self.device.zeros_impl(&shape, self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&result, 0)?;
        Ok(storage)
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        layout_t: &Layout,
        f: &Self,
        layout_f: &Layout,
    ) -> Result<Self> {
        let cond_bytes = self.read_to_bytes()?;
        let t_bytes = t.read_to_bytes()?;
        let f_bytes = f.read_to_bytes()?;
        let cond_values = self.bytes_to_f32(&cond_bytes, layout)?;
        let t_values = t.bytes_to_f32(&t_bytes, layout_t)?;
        let f_values = f.bytes_to_f32(&f_bytes, layout_f)?;

        let result: Vec<f32> = cond_values
            .iter()
            .zip(t_values.iter().zip(f_values.iter()))
            .map(|(&c, (&tv, &fv))| if c != 0.0 { tv } else { fv })
            .collect();

        let shape = layout.shape();
        let mut storage = self.device.zeros_impl(&shape, self.dtype)?;
        let storage_mut = &mut storage;
        storage_mut.write_from_f32(&result, 0)?;
        Ok(storage)
    }

    fn conv1d(
        &self,
        _layout: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "conv1d not implemented for wgpu".to_string(),
        )))
    }

    fn conv_transpose1d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "conv_transpose1d not implemented for wgpu".to_string(),
        )))
    }

    fn conv2d(
        &self,
        _layout: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "conv2d not implemented for wgpu".to_string(),
        )))
    }

    fn conv_transpose2d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "conv_transpose2d not implemented for wgpu".to_string(),
        )))
    }

    fn index_select(&self, ids: &Self, lhs_l: &Layout, rhs_l: &Layout, dim: usize) -> Result<Self> {
        let self_bytes = self.read_to_bytes()?;
        let ids_bytes = ids.read_to_bytes()?;

        let self_f32 = self.bytes_to_f32(&self_bytes, lhs_l)?;
        let ids_u32 = ids.bytes_to_u32(&ids_bytes, rhs_l)?;

        let lhs_dims = lhs_l.shape().dims();
        let left_size: usize = lhs_dims[..dim].iter().product();
        let right_size: usize = lhs_dims[dim + 1..].iter().product();
        let ids_el = rhs_l.shape().elem_count();
        let dst_el = ids_el * left_size * right_size;

        let mut result = vec![0.0f32; dst_el];

        for (i, &id) in ids_u32.iter().enumerate() {
            let id = id as usize;
            for j in 0..left_size {
                for k in 0..right_size {
                    let src_idx = j + id * right_size + k;
                    let dst_idx = i * left_size * right_size + j * right_size + k;
                    result[dst_idx] = self_f32[src_idx];
                }
            }
        }

        let _dst_shape =
            Shape::from_dims(&[&lhs_dims[..dim], &[ids_el], &lhs_dims[dim + 1..]].concat());
        self.device.storage_from_slice(&result)
    }

    fn gather(&self, layout: &Layout, rhs: &Self, rhs_l: &Layout, dim: usize) -> Result<Self> {
        let self_bytes = self.read_to_bytes()?;
        let indices_bytes = rhs.read_to_bytes()?;

        let self_f32 = self.bytes_to_f32(&self_bytes, layout)?;
        let indices_u32 = rhs.bytes_to_u32(&indices_bytes, rhs_l)?;

        let self_dims = layout.shape().dims();
        let indices_count = rhs_l.shape().elem_count();

        let mut result = Vec::with_capacity(indices_count);
        for &idx in &indices_u32 {
            let idx = idx as usize;
            if idx >= self_dims[dim] {
                crate::bail!(
                    "gather: index {} out of bounds for dim {} with size {}",
                    idx,
                    dim,
                    self_dims[dim]
                );
            }
            let offset = idx * self_dims[dim + 1..].iter().product::<usize>();
            for i in 0..self_dims[dim + 1..].iter().product::<usize>() {
                result.push(self_f32[offset + i]);
            }
        }

        let _dst_shape = Shape::from_dims(
            &[&self_dims[..dim], &[indices_count], &self_dims[dim + 1..]].concat(),
        );
        self.device.storage_from_slice(&result)
    }

    fn scatter_set(
        &mut self,
        _layout: &Layout,
        _indexes: &Self,
        _indexes_l: &Layout,
        _source: &Self,
        _source_l: &Layout,
        _dim: usize,
    ) -> Result<()> {
        Err(Error::Vulkan(VulkanError::Message(
            "scatter_set not implemented for wgpu".to_string(),
        )))
    }

    fn scatter_add_set(
        &mut self,
        _layout: &Layout,
        _indexes: &Self,
        _indexes_l: &Layout,
        _source: &Self,
        _source_l: &Layout,
        _dim: usize,
    ) -> Result<()> {
        Err(Error::Vulkan(VulkanError::Message(
            "scatter_add_set not implemented for wgpu".to_string(),
        )))
    }

    fn index_add(
        &self,
        _layout: &Layout,
        _indexes: &Self,
        _indexes_l: &Layout,
        _source: &Self,
        _source_l: &Layout,
        _dim: usize,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "index_add not implemented for wgpu".to_string(),
        )))
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let (b, m, n, k) = bmnk;

        // GPU GEMM only supports the float dtypes this backend can represent in
        // its WGSL buffers. Reject anything else explicitly rather than silently
        // falling back to a CPU round-trip.
        match self.dtype {
            DType::F32 | DType::F16 => {}
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "matmul"));
            }
        }
        if rhs.dtype != self.dtype {
            return Err(Error::Vulkan(VulkanError::Message(format!(
                "matmul dtype mismatch: lhs {:?} vs rhs {:?}",
                self.dtype, rhs.dtype
            ))));
        }

        // Derive strides/offsets from the operand layouts, mirroring candle's CPU
        // `MatMul` so transposed / offset operands compute correctly. The last two
        // dims of each operand are [m, k] and [k, n]; leading dims are the batch.
        let meta = Self::gemm_meta(bmnk, lhs_l, rhs_l)?;

        // Output is freshly allocated and contiguous: [b, m, n].
        let out_count = b * m * n;

        match self.dtype {
            DType::F32 => {
                let output = self.device.allocate_buffer(
                    (out_count * self.dtype.size_in_bytes()) as u64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                )?;
                self.device.dispatch_gemm(
                    shaders::GEMM_SHADER,
                    &self.buffer,
                    &rhs.buffer,
                    &output,
                    meta,
                )?;
                Ok(VulkanStorage::new(
                    output,
                    out_count,
                    self.dtype,
                    self.device.clone(),
                ))
            }
            DType::F16 => {
                // The GEMM shader operates on f32 storage buffers and accumulates
                // in f32. Downlevel Android adapters are not guaranteed to expose
                // the `shader-f16` feature, so we up-convert F16 operands to F32,
                // run the GPU GEMM, then convert the result back to F16. Inputs
                // still stay on the GPU except for this dtype normalization.
                let lhs_f32 = {
                    let bytes = self.read_to_bytes()?;
                    self.bytes_to_f32(&bytes, lhs_l)?
                };
                let rhs_f32 = {
                    let bytes = rhs.read_to_bytes()?;
                    rhs.bytes_to_f32(&bytes, rhs_l)?
                };
                let lhs_buf = self.device.new_buffer_with_data(bytemuck_f32(&lhs_f32))?;
                let rhs_buf = self.device.new_buffer_with_data(bytemuck_f32(&rhs_f32))?;
                // Match the backend-wide convention: STORAGE | COPY_DST buffers
                // are mapped for readback via `read_to_bytes`. (In wgpu MAP_READ
                // may only combine with COPY_DST, not STORAGE, so we do not add it.)
                let out_f32 = self.device.allocate_buffer(
                    (out_count * DType::F32.size_in_bytes()) as u64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                )?;

                // When up-converting we materialize contiguous f32 operands, so
                // the strides/offsets collapse to the contiguous layout.
                let meta_contig = GemmMeta {
                    lhs_offset: 0,
                    rhs_offset: 0,
                    dst_offset: 0,
                    lhs_batch_stride: (m * k) as u32,
                    rhs_batch_stride: (k * n) as u32,
                    lhs_stride_m: k as u32,
                    lhs_stride_k: 1,
                    rhs_stride_k: n as u32,
                    rhs_stride_n: 1,
                    dst_stride_m: n as u32,
                    dst_stride_n: 1,
                    ..meta
                };

                let f32_storage =
                    VulkanStorage::new(out_f32, out_count, DType::F32, self.device.clone());
                self.device.dispatch_gemm(
                    shaders::GEMM_SHADER,
                    &lhs_buf,
                    &rhs_buf,
                    &f32_storage.buffer,
                    meta_contig,
                )?;

                // Convert the f32 result back to F16 storage.
                let result_f32 = {
                    let bytes = f32_storage.read_to_bytes()?;
                    let ptr = bytes.as_ptr() as *const f32;
                    unsafe { std::slice::from_raw_parts(ptr, out_count).to_vec() }
                };
                let mut storage = self
                    .device
                    .zeros_impl(&Shape::from_dims(&[out_count]), DType::F16)?;
                storage.write_from_f32(&result_f32, 0)?;
                Ok(storage)
            }
            _ => unreachable!("dtype guarded above"),
        }
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        let elem_size = self.dtype.size_in_bytes();
        let src_bytes = self.read_to_bytes()?;
        let dst_count = dst.count;

        match src_l.strided_blocks() {
            crate::StridedBlocks::SingleBlock { start_offset, len } => {
                let to_copy = (dst_count - dst_offset).min(len);
                let src_start = start_offset * elem_size;
                let src_end = src_start + to_copy * elem_size;
                let _dst_start = dst_offset * elem_size;
                let data = &src_bytes[src_start..src_end];
                dst.device
                    .write_buffer(&dst.buffer, (dst_offset * elem_size) as u64, data)?;
            }
            crate::StridedBlocks::UniformBlocks {
                start_offset,
                block_len,
                count,
                src_stride,
            } => {
                let mut dst_idx = dst_offset;
                for i in 0..count {
                    if dst_idx + block_len > dst_count {
                        break;
                    }
                    let src_start = (start_offset + i * src_stride) * elem_size;
                    let src_end = src_start + block_len * elem_size;
                    dst.device.write_buffer(
                        &dst.buffer,
                        (dst_idx * elem_size) as u64,
                        &src_bytes[src_start..src_end],
                    )?;
                    dst_idx += block_len;
                }
            }
            crate::StridedBlocks::MultipleBlocks {
                block_start_index,
                block_len,
            } => {
                if block_len == 1 {
                    let mut dst_idx = dst_offset;
                    for src_idx in block_start_index {
                        if dst_idx >= dst_count {
                            break;
                        }
                        let src_byte_offset = src_idx * elem_size;
                        let src_end = src_byte_offset + elem_size;
                        dst.device.write_buffer(
                            &dst.buffer,
                            (dst_idx * elem_size) as u64,
                            &src_bytes[src_byte_offset..src_end],
                        )?;
                        dst_idx += 1;
                    }
                } else {
                    return Err(Error::Vulkan(VulkanError::Message(
                        "copy_strided_src with multiple blocks of len > 1 not implemented"
                            .to_string(),
                    )));
                }
            }
        }
        Ok(())
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        let elem_size = self.dtype.size_in_bytes();
        let src_bytes = self.read_to_bytes()?;
        let dst_count = dst.count;

        let total_elements = d1 * d2;
        if dst_o + total_elements > dst_count {
            crate::bail!("copy2d: insufficient space in destination");
        }

        let mut dst_idx = dst_o;
        let mut src_idx = src_o;
        for _ in 0..d1 {
            for _ in 0..d2 {
                let src_byte_offset = src_idx * elem_size;
                let src_end = src_byte_offset + elem_size;
                dst.device.write_buffer(
                    &dst.buffer,
                    (dst_idx * elem_size) as u64,
                    &src_bytes[src_byte_offset..src_end],
                )?;
                src_idx += 1;
                dst_idx += 1;
            }
            src_idx += src_s - d2;
            dst_idx += dst_s - d2;
        }
        Ok(())
    }

    fn avg_pool2d(
        &self,
        _layout: &Layout,
        _kernel_size: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "avg_pool2d not implemented for wgpu".to_string(),
        )))
    }

    fn max_pool2d(
        &self,
        _layout: &Layout,
        _kernel_size: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "max_pool2d not implemented for wgpu".to_string(),
        )))
    }

    fn upsample_nearest1d(&self, _layout: &Layout, _sz: usize) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "upsample_nearest1d not implemented for wgpu".to_string(),
        )))
    }

    fn upsample_nearest2d(&self, _layout: &Layout, _h: usize, _w: usize) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "upsample_nearest2d not implemented for wgpu".to_string(),
        )))
    }

    fn upsample_bilinear2d(
        &self,
        _layout: &Layout,
        _h: usize,
        _w: usize,
        _align_corners: bool,
        _scale_h: Option<f64>,
        _scale_w: Option<f64>,
    ) -> Result<Self> {
        Err(Error::Vulkan(VulkanError::Message(
            "upsample_bilinear2d not implemented for wgpu".to_string(),
        )))
    }

    fn const_set(&mut self, _scalar: crate::scalar::Scalar, _layout: &Layout) -> Result<()> {
        Err(Error::Vulkan(VulkanError::Message(
            "const_set not implemented for wgpu".to_string(),
        )))
    }
}

#[cfg(not(all(feature = "vulkan", target_os = "android")))]
impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn dtype(&self) -> DType {
        Error::NotCompiledWithVulkanSupport
    }

    fn device(&self) -> &Self::Device {
        Error::NotCompiledWithVulkanSupport
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn affine(&self, _: &Layout, _: f64, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn powf(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn elu(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn reduce_op(&self, _: ReduceOp, _: &Layout, _: &[usize]) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn cmp(&self, _: CmpOp, _: &Self, _: &Layout, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn to_dtype(&self, _: &Layout, _: DType) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn unary_impl<B: UnaryOpT>(&self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn binary_impl<B: BinaryOpT>(&self, _: &Self, _: &Layout, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn where_cond(&self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv1d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv_transpose1d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv2d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv_transpose2d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn index_select(&self, _: &Self, _: &Layout, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn gather(&self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn scatter_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn scatter_add_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn index_add(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn matmul(
        &self,
        _: &Self,
        _: (usize, usize, usize, usize),
        _: &Layout,
        _: &Layout,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn copy_strided_src(&self, _: &mut Self, _: usize, _: &Layout) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn copy2d(
        &self,
        _: &mut Self,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn avg_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn max_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_nearest1d(&self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_nearest2d(&self, _: &Layout, _: usize, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_bilinear2d(
        &self,
        _: &Layout,
        _: usize,
        _: usize,
        _: bool,
        _: Option<f64>,
        _: Option<f64>,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn const_set(&mut self, _: crate::scalar::Scalar, _: &Layout) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}
