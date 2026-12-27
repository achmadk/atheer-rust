//! Quantized tensor storage on the wgpu Vulkan backend.
//!
//! Weights are GPU-resident in their quantized form: `load_quantized`
//! uploads the packed GGML blocks into a storage buffer once, and
//! `fwd()` runs fused dequantize+matmul WGSL kernels (MV for decode,
//! MM for prefill) with no per-token CPU round-trips. `dequantize()`
//! (used at load time for embeddings/norms) reads the buffer back and
//! decodes on CPU — it is not on the generation hot path.

use super::k_quants::{BlockQ4K, BlockQ4_0, BlockQ8K, BlockQ8_0, GgmlType};
use super::{GgmlDType, QStorage};
use crate::backend::BackendDevice;
use crate::{Result, Shape, VulkanDevice, VulkanStorage, D};

pub struct QVulkanStorage {
    dtype: GgmlDType,
    device: VulkanDevice,
    buffer: wgpu::Buffer,
    byte_len: usize,
}

impl QVulkanStorage {
    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let block_size = dtype.block_size();
        let num_blocks = (elem_count + block_size - 1) / block_size;
        let size = num_blocks * dtype.type_size();
        // wgpu write_buffer requires 4-byte-aligned copy sizes; pad the
        // allocation (logical byte_len stays `size`, reads truncate).
        let buffer = device.new_buffer_with_data(&vec![0u8; size.next_multiple_of(4)])?;
        Ok(Self {
            dtype,
            device: device.clone(),
            buffer,
            byte_len: size,
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self) -> Result<Vec<u8>> {
        // STORAGE buffers are not directly mappable under wgpu 30
        // (verified on lavapipe); go through the staging readback.
        let mut data = self.device.read_buffer(&self.buffer)?;
        data.truncate(self.byte_len);
        Ok(data)
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<VulkanStorage> {
        let block_size = self.dtype.block_size();
        let num_blocks = elem_count / block_size;
        let bytes = self.read_bytes()?;

        let out: Vec<f32> = match self.dtype {
            GgmlDType::F32 => {
                let data: &[f32] =
                    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, elem_count) };
                data.to_vec()
            }
            GgmlDType::F16 => {
                let data: &[half::f16] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const half::f16, elem_count)
                };
                data.iter().map(|&x| x.to_f32()).collect()
            }
            GgmlDType::BF16 => {
                let data: &[half::bf16] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const half::bf16, elem_count)
                };
                data.iter().map(|&x| x.to_f32()).collect()
            }
            GgmlDType::Q4_0 => {
                let blocks: &[BlockQ4_0] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ4_0, num_blocks)
                };
                let mut out = vec![0.0f32; elem_count];
                BlockQ4_0::to_float(blocks, &mut out);
                out
            }
            GgmlDType::Q8_0 => {
                let blocks: &[BlockQ8_0] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ8_0, num_blocks)
                };
                let mut out = vec![0.0f32; elem_count];
                BlockQ8_0::to_float(blocks, &mut out);
                out
            }
            GgmlDType::Q4K => {
                let blocks: &[BlockQ4K] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ4K, num_blocks)
                };
                let mut out = vec![0.0f32; elem_count];
                BlockQ4K::to_float(blocks, &mut out);
                out
            }
            GgmlDType::Q8K => {
                let blocks: &[BlockQ8K] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ8K, num_blocks)
                };
                let mut out = vec![0.0f32; elem_count];
                BlockQ8K::to_float(blocks, &mut out);
                out
            }
            _ => {
                crate::bail!("unsupported dtype for vulkan dequantize: {:?}", self.dtype)
            }
        };

        let vulkan_storage = self.device.storage_from_slice(&out)?;
        Ok(vulkan_storage)
    }

    pub fn quantize(&mut self, _src: &VulkanStorage) -> Result<()> {
        Err(crate::Error::Vulkan(crate::VulkanError::Message(
            "quantize not implemented for vulkan".to_string(),
        )))
    }

    pub fn quantize_imatrix(
        &mut self,
        _src: &VulkanStorage,
        _imatrix_weights: &[f32],
        _n_per_row: usize,
    ) -> Result<()> {
        Err(crate::Error::Vulkan(crate::VulkanError::Message(
            "quantize_imatrix not implemented for vulkan".to_string(),
        )))
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        _src: &crate::CpuStorage,
        _imatrix_weights: &[f32],
        _n_per_row: usize,
    ) -> Result<()> {
        Err(crate::Error::Vulkan(crate::VulkanError::Message(
            "quantize_imatrix_onto not implemented for vulkan".to_string(),
        )))
    }

    pub fn quantize_onto(&mut self, _src: &crate::CpuStorage) -> Result<()> {
        Err(crate::Error::Vulkan(crate::VulkanError::Message(
            "quantize_onto not implemented for vulkan".to_string(),
        )))
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        self.read_bytes()
    }

    /// Quantized matmul: `storage` holds F32 activations with the last
    /// dimension equal to k (`self_shape` is [.., n, k], transposed
    /// storage like candle's CPU/Metal quantized paths). Dispatches the
    /// WGSL MV kernel for single-row decode (m == 1) and the MM kernel
    /// for prefill (m > 1). Output is a new F32 Vulkan storage with
    /// shape = activation shape with last dim replaced by n.
    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<(VulkanStorage, Shape)> {
        use crate::vulkan_backend_wgpu::QuantizedMeta;

        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        if storage.dtype() != crate::DType::F32 {
            crate::bail!(
                "quantized vulkan fwd expects f32 activations, got {:?}",
                storage.dtype()
            )
        }
        let src_shape = layout.shape();
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {src_shape:?}")
        }
        let n = self_shape.dim(D::Minus2)?;
        let k = self_shape.dim(D::Minus1)?;
        let mut dst_dims = src_shape.dims().to_vec();
        let last_k = *dst_dims.last().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {self_shape:?}")
        }
        *dst_dims.last_mut().unwrap() = n;
        let dst_shape = Shape::from(dst_dims);
        let m = src_shape.elem_count() / k;

        let dtype_code = QuantizedMeta::dtype_code(self.dtype).ok_or_else(|| {
            crate::Error::Vulkan(crate::VulkanError::Message(format!(
                "quantized vulkan fwd: unsupported dtype {:?} (supported: Q4_0, Q8_0, Q4K)",
                self.dtype
            )))
        })?;

        let device = storage.device().clone();
        let dst_elems = m * n;
        let dst_buffer = device.allocate_buffer(
            (dst_elems * 4) as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;

        let meta = QuantizedMeta {
            n: n as u32,
            k: k as u32,
            m: m as u32,
            act_offset: layout.start_offset() as u32,
            dtype_code,
        };

        if m == 1 {
            let src = format!(
                "{}\n{}",
                crate::vulkan_backend_wgpu::QUANTIZED_DEQUANT_HELPERS,
                crate::vulkan_backend_wgpu::QUANTIZED_MV_SHADER
            );
            device.dispatch_quantized(
                &src,
                &self.buffer,
                storage.buffer(),
                &dst_buffer,
                meta,
                (n as u32, 1, 1),
            )?;
        } else {
            let src = format!(
                "{}\n{}",
                crate::vulkan_backend_wgpu::QUANTIZED_DEQUANT_HELPERS,
                crate::vulkan_backend_wgpu::QUANTIZED_MM_SHADER
            );
            device.dispatch_quantized(
                &src,
                &self.buffer,
                storage.buffer(),
                &dst_buffer,
                meta,
                (n as u32, ((m + 31) / 32) as u32, 1),
            )?;
        }

        let dst_storage = VulkanStorage::new(dst_buffer, dst_elems, crate::DType::F32, device);
        Ok((dst_storage, dst_shape))
    }

    pub fn indexed_moe_forward(
        &self,
        _: &Shape,
        _: &VulkanStorage,
        _: &crate::Layout,
        _: &VulkanStorage,
        _: &crate::Layout,
    ) -> Result<(VulkanStorage, Shape)> {
        Err(crate::Error::Vulkan(crate::VulkanError::Message(
            "indexed_moe_forward not implemented for vulkan".to_string(),
        )))
    }
}

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    device: &VulkanDevice,
    data: &[T],
) -> Result<QStorage> {
    match T::DTYPE {
        GgmlDType::Q4_0
        | GgmlDType::Q8_0
        | GgmlDType::Q4K
        | GgmlDType::Q8K
        | GgmlDType::F32
        | GgmlDType::F16
        | GgmlDType::BF16 => {}
        other => crate::bail!("unsupported dtype for vulkan quantized load: {other:?}"),
    }
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            data.len() * std::mem::size_of::<T>(),
        )
    };
    // wgpu write_buffer requires 4-byte-aligned copy sizes (verified on
    // lavapipe): pad the upload when the packed size is not aligned.
    let buffer = if bytes.len() % 4 == 0 {
        device.new_buffer_with_data(bytes)?
    } else {
        let mut padded = vec![0u8; bytes.len().next_multiple_of(4)];
        padded[..bytes.len()].copy_from_slice(bytes);
        device.new_buffer_with_data(&padded)?
    };
    Ok(QStorage::Vulkan(QVulkanStorage {
        dtype: T::DTYPE,
        device: device.clone(),
        buffer,
        byte_len: bytes.len(),
    }))
}
