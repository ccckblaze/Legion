//! Cold-tier V codecs (AC922 tier-TQ, see `docs/ac922-tier-tq-landing.md`): a pool row's q8_0
//! bytes and a host arena row's TurboQuant bytes ([`super::turboquant`], 4 bits), converted when
//! the tier's blocks move instead of copied. The attention path reads q8_0 rows in the original
//! basis either way, so the caches, the kernels and `--cache-type-k/v` all stay as they are:
//! only the tier's bytes shrink (about a quarter of the V side, and V is half the pool).
//!
//! Both directions are deterministic (fixed transforms, fixed tables, fixed orders - the same
//! bytes out of the same bytes in), but a round trip is not the identity: rows that took the
//! tier read back through the t4 grid, which is what the quality gates price. The CPU functions
//! here are the references the CUDA kernels in `src/cuda/tier_tq.cu` must match bit for bit.

use super::q8_group::quantize_block;
use super::turboquant::{self, Cache};

/// Bytes of one row (the pool's `kv_row` values) as q8_0.
pub fn q8_row_bytes(row: usize) -> usize {
    crate::ggml::row_size(crate::ggml::types::Q8_0, row)
}

/// The dequantized values of the q8_0 `row` (`d × n_kv` of them, ggml blocks of 32).
fn q8_to_f32(row: &[u8], n: usize) -> Vec<f32> {
    let mut x = vec![0f32; n];
    for g in 0..n / 32 {
        let d = f32_of(&row[34 * g..][..2]);
        for l in 0..32 {
            x[g * 32 + l] = (row[34 * g + 2 + l] as i8) as f32 * d;
        }
    }
    x
}

/// `x` (`d × n_kv` values) as a q8_0 row: ggml's quantize (an F16 `amax / 127` scale,
/// round-half-away quants; see [`quantize_block`]).
fn f32_to_q8(x: &[f32], out: &mut [u8]) {
    for g in 0..x.len() / 32 {
        let (d, q) = quantize_block(&x[g * 32..][..32]);
        let bits = ffi_fp32_to_fp16(d).to_le_bytes();
        out[34 * g..][..2].copy_from_slice(&bits);
        for l in 0..32 {
            out[34 * g + 2 + l] = q[l] as u8;
        }
    }
}

fn f32_of(h: &[u8]) -> f32 {
    // SAFETY: a pure conversion.
    unsafe { ffi::ggml_fp16_to_fp32(u16::from_le_bytes([h[0], h[1]])) }
}

fn ffi_fp32_to_fp16(x: f32) -> u16 {
    // SAFETY: a pure conversion.
    unsafe { ffi::ggml_fp32_to_fp16(x) }
}

use crate::ggml::ffi;

/// A tier row's q8_0 bytes into TurboQuant bytes (the eviction direction): the CPU reference of
/// the `tier_egress` kernel. `out` takes the whole cell [`turboquant::Layout::bytes`] of the
/// cache `c` (its pad zeroed, so a content-addressed blob keys fixed bytes).
pub fn egress_ref(c: Cache, q8_row: &[u8], out: &mut [u8]) {
    let n = c.layout.d * c.layout.n_kv;
    assert_eq!(q8_row.len(), q8_row_bytes(n), "a q8_0 row of {n} values");
    assert_eq!(out.len(), c.layout.bytes(), "a t{} cell", c.layout.bits);
    c.layout.encode(c.seed, &q8_to_f32(q8_row, n), out);
}

/// A tier row's TurboQuant bytes into q8_0 bytes (the staged read, and a conv-tier hydrate):
/// the CPU reference of the `tier_ingest` kernel.
pub fn ingress_ref(c: Cache, tq_row: &[u8], out: &mut [u8]) {
    let n = c.layout.d * c.layout.n_kv;
    assert_eq!(tq_row.len(), c.layout.bytes());
    assert_eq!(out.len(), q8_row_bytes(n));
    f32_to_q8(&c.layout.decode(c.seed, tq_row, false), out);
}

/// The kernels' description of a tier pair (`TierTq` in `src/cuda/tier_tq.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
pub(crate) struct KernelCodec {
    pub q8: *const u8,
    pub tq: *mut u8,
    pub q8_stride: i64,
    pub tq_stride: i64,
    pub d: i32,
    pub n_kv: i32,
    pub bits: i32,
    pub seed: u32,
    pub rsd: f32,
}

#[cfg(feature = "cuda")]
impl KernelCodec {
    pub(crate) fn of(c: Cache, q8: *const u8, tq: *mut u8) -> Self {
        let row = c.layout.d * c.layout.n_kv;
        Self {
            q8,
            tq,
            q8_stride: q8_row_bytes(row) as i64,
            tq_stride: c.layout.bytes() as i64,
            d: c.layout.d as i32,
            n_kv: c.layout.n_kv as i32,
            bits: c.layout.bits as i32,
            seed: c.seed,
            rsd: turboquant::inv_sqrt(c.layout.d),
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_tier_tq_egress(
        p: *const KernelCodec,
        t: *const turboquant::Tables,
        rows: *const i32,
        n: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn legion_tier_tq_ingest(
        p: *const KernelCodec,
        t: *const turboquant::Tables,
        rows: *const i32,
        n: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// `n` rows from the q8_0 buffer into the TurboQuant buffer (`rows` an index table, or `None`
/// for identity): a tier's eviction. On a stream, after the pool's step that wrote the rows.
///
/// # Safety
/// The two buffers hold `n` rows of the codec's row bytes (a multiple of 32 values a row, the
/// kernels' shape checks), and `stream` is a live CUDA stream.
#[cfg(feature = "cuda")]
pub unsafe fn egress(
    c: Cache,
    q8: *const u8,
    tq: *mut u8,
    n: usize,
    rows: Option<&[i32]>,
    stream: *mut core::ffi::c_void,
) -> Result<(), String> {
    let p = KernelCodec::of(c, q8, tq);
    // SAFETY: a table of `n` indices when present.
    let (r, n) = match rows {
        Some(t) => (t.as_ptr(), t.len().min(n) as i64),
        None => (core::ptr::null(), n as i64),
    };
    // SAFETY: the caller's buffers.
    let rc = unsafe { legion_tier_tq_egress(&p, turboquant::Tables::get(), r, n, stream) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("tier egress {rc}"))
    }
}

/// The inverse of [`egress`]: the TurboQuant rows back into q8_0 rows (a staged read, a hydrate
/// upload).
///
/// # Safety
/// As [`egress`], with the buffers' roles swapped.
#[cfg(feature = "cuda")]
pub unsafe fn ingest(
    c: Cache,
    tq: *const u8,
    q8: *mut u8,
    n: usize,
    rows: Option<&[i32]>,
    stream: *mut core::ffi::c_void,
) -> Result<(), String> {
    let p = KernelCodec::of(c, q8, tq as *mut u8);
    // SAFETY: a table of `n` indices when present.
    let (r, n) = match rows {
        Some(t) => (t.as_ptr(), t.len().min(n) as i64),
        None => (core::ptr::null(), n as i64),
    };
    // SAFETY: the caller's buffers.
    let rc = unsafe { legion_tier_tq_ingest(&p, turboquant::Tables::get(), r, n, stream) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("tier ingest {rc}"))
    }
}

#[cfg(test)]
mod tests;
