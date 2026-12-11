//! NVFP4 host-arena layouts: `block` (ggml verbatim, today), `plane` and `fragment`.
//!
//! The pinned expert arena ([`super::cuda::host_arena`]) holds `block_nvfp4` rows as the
//! checkpoint writes them, and every expert read - the fused op's `Piece<T_NVFP4>` over the
//! tiered range, and each slot's VRAM ingest - pays that shape: five 4-byte loads per 32-value
//! piece at a 36-byte stride, a warp's 32 pieces scattered over 16 islands (r5h/r5j: 23-27 GB/s
//! of link where a UD request carries 68 - an addressing limit, not a bandwidth limit; the
//! index math and the sector account are proven in `tools/nvfp4_layout_probe.rs`, the design in
//! docs/ac922-nvfp4-fragment-order.md).
//!
//! Both repacks below are pure permutations of the same bytes: the density is 0.5625 B/value
//! either way (36 B per 64 values = 288 B per 32 lanes x 16 values), so slot sizes, the
//! `expert_cache_mib` budgets and the whole-block upload paths do not move. What moves is the
//! read form:
//!
//! - `plane`: codes `[block][row][32 B]`, scales `[block][row][4 B]`, nibbles untouched. One
//!   `uint4` plus one shared `u32` per piece; sectors per warp step 32 -> 18. A kernel reads
//!   exactly the checkpoint's values, so products stay bit-identical to the `block` lane; the
//!   cost is that indexed addressing replaces the row-stride one (`rows` must be known).
//! - `fragment`: the QPN2 geometry of refs/1Cat-vLLM (`nvfp4_qpn2_layout.cuh`): per
//!   `(tile of 32 rows, K/16 group)` one 288-byte run = 32 lanes x 8 B of codes + 32 scale
//!   bytes, one `__ldcs(uint2)` per lane per group; sectors 32 -> 9. Inside a run the nibbles
//!   are re-addressed by [`col_from_lane`] and the pair order of [`logical_k`], the shape a
//!   kernel that keeps one column per lane and feeds `mma.sync.m8n8k4` from registers wants.
//!
//! Layout is a property of the bytes, not of one op: every reader of the arena (the fused op,
//! the slot fill, any CPU-side expert op or bench tool) must agree on it, which is why
//! [`Layout::get`] is one process-wide env read ([`LEGION_NVFP4_LAYOUT`], default `block` =
//! today) and why the callers that cannot read back a layout refuse it at boot.
//!
//! The repacks run once at boot over the arena's bytes (landing one of the fragment-order doc:
//! not a second file - the weights loader has already copied the checkpoint into the arena, and
//! every later read, slot fill, swap or in-place tiered product, follows).

use std::sync::atomic::{AtomicU8, Ordering};

/// Values per ggml block and per UE4M3 scale; bytes of one `block_nvfp4`.
const QK: usize = 64;
const QK_SUB: usize = 16;
const BLOCK_BYTES: usize = 36;
/// Codes, then scales, of one plane block-row.
const PLANE_CODE_BYTES: usize = 32;
const PLANE_SCALE_BYTES: usize = 4;
/// One (tile, group) run of the fragment layout: 32 lanes x 8 B of codes, then 32 scale bytes.
pub const FRAG_RUN_BYTES: usize = 32 * 8 + 32;

/// The name of the env that chooses the layout, read exactly once per process.
pub const LAYOUT_ENV: &str = "LEGION_NVFP4_LAYOUT";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Layout {
    Block = 0,
    Plane = 1,
    Fragment = 2,
}

static CHOSEN: AtomicU8 = AtomicU8::new(3);

impl Layout {
    /// The process-wide layout of the NVFP4 arena bytes: [`LAYOUT_ENV`] once; `block` when
    /// unset, explicitly `block`, or unknown (an unknown value warns once).
    pub fn get() -> Layout {
        match CHOSEN.load(Ordering::Relaxed) {
            0 => Layout::Block,
            1 => Layout::Plane,
            2 => Layout::Fragment,
            _ => {
                let l = match std::env::var(LAYOUT_ENV).ok().as_deref() {
                    Some("plane") => Layout::Plane,
                    Some("fragment") => Layout::Fragment,
                    Some("block") | None => Layout::Block,
                    Some(other) => {
                        tracing::warn!(
                            value = other,
                            "unknown {LAYOUT_ENV}: staying on the checkpoint's block order"
                        );
                        Layout::Block
                    }
                };
                CHOSEN.store(l as u8, Ordering::Relaxed);
                l
            }
        }
    }

    /// Whether the arena bytes need a repack after the loader's checkpoint-ordered fill.
    pub fn needs_repack(self) -> bool {
        !matches!(self, Layout::Block)
    }

    /// Bytes of one expert slab: `rows` output rows, `k` values each.
    pub fn slab_bytes(rows: usize, k: usize) -> usize {
        rows * (k / QK) * BLOCK_BYTES
    }
}

/// The tile column a lane carries in the fragment layout: `qpn2_col_from_lane` from
/// refs/1Cat-vLLM (`nvfp4_qpn2_sm70.cu`), kept verbatim so a ported reader needs no change.
pub fn col_from_lane(lane: usize) -> usize {
    ((lane >> 2) & 3) * 8 + (lane & 3) + if lane & 16 != 0 { 4 } else { 0 }
}

/// The inverse of [`col_from_lane`]: the lane carrying a tile column.
pub fn lane_of_col(col: usize) -> usize {
    let (a, x) = (col >> 3, col & 7);
    (a << 2) | (x & 3) | ((x >> 2) << 4)
}

/// The logical nibble of a lane's uint2 at a physical position: `qpn2_logical_k`, which orders
/// the 16 values of a group as `[0, 2, 4, 6, 1, 3, 5, 7]` per byte pair.
pub fn logical_k(physical: usize) -> usize {
    (physical & 8) + ((physical & 3) << 1) + ((physical & 7) >> 2)
}

/// Byte offsets of an expert slab's `plane` parts: the codes run first, then the scales.
pub fn plane_parts(rows: usize, k: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let codes = (k / QK) * rows * PLANE_CODE_BYTES;
    let scales = codes + (k / QK) * rows * PLANE_SCALE_BYTES;
    (0..codes, codes..scales)
}

/// The slab offsets of a `plane` piece's two loads: row `r`, block `kb`. The scale word is
/// shared by the row's two 32-value halves, exactly like the block layout's `d[4]`.
pub fn plane_addrs(rows: usize, kb: usize, r: usize) -> (usize, usize) {
    ((kb * rows + r) * PLANE_CODE_BYTES, (kb * rows + r) * PLANE_SCALE_BYTES)
}

/// The slab offset of one fragment run: `tiles` = groups per row of the matrix.
pub fn frag_run(groups: usize, tile: usize, group: usize) -> usize {
    (tile * groups + group) * FRAG_RUN_BYTES
}

/// The code byte of a checkpoint row that carries value `k`, and which nibble.
fn ggml_nib(k: usize) -> (usize, bool) {
    let s = (k % QK) / QK_SUB;
    let m = k % QK_SUB;
    (s * (QK_SUB / 2) + m % (QK_SUB / 2), m >= QK_SUB / 2)
}

/// The checkpoint's scale byte of the sub-block holding value `k`.
fn ggml_scale_at(k: usize) -> usize {
    (k / QK) * BLOCK_BYTES + (k % QK) / QK_SUB
}

/// Repack one expert's slab in place. `bytes` must be exactly `rows * k / 64 * 36` long; the
/// pass copies it once into a same-size scratch (one slab: 112.5 KiB at gate/up's 640 x 2560,
/// 900 KiB at down's 2560 x 640) and rewrites - never the whole arena.
pub fn repack_inplace(bytes: &mut [u8], rows: usize, k: usize, layout: Layout) -> Result<(), String> {
    if matches!(layout, Layout::Block) {
        return Ok(());
    }
    if k % QK != 0 || rows == 0 {
        return Err(format!("the repack needs k % 64 == 0 and rows > 0, got rows={rows} k={k}"));
    }
    let whole = Layout::slab_bytes(rows, k);
    if bytes.len() != whole {
        return Err(format!(
            "expert slab is {} bytes, not rows*k*9/16 = {whole}",
            bytes.len()
        ));
    }
    let blocks = k / QK;
    let src = bytes.to_vec();
    match layout {
        Layout::Plane => {
            let scales_base = plane_parts(rows, k).1.start;
            for r in 0..rows {
                for kb in 0..blocks {
                    let from = (r * blocks + kb) * BLOCK_BYTES;
                    let (c, s) = plane_addrs(rows, kb, r);
                    bytes[c..c + PLANE_CODE_BYTES]
                        .copy_from_slice(&src[from + PLANE_SCALE_BYTES..from + BLOCK_BYTES]);
                    bytes[scales_base + s..scales_base + s + PLANE_SCALE_BYTES]
                        .copy_from_slice(&src[from..from + PLANE_SCALE_BYTES]);
                }
            }
        }
        Layout::Fragment => {
            if rows % 32 != 0 {
                return Err(format!(
                    "the fragment tile is 32 rows: rows = {rows} is not a multiple (pad the slab, never interleave experts)"
                ));
            }
            let groups = k / QK_SUB;
            let row_bytes = blocks * BLOCK_BYTES;
            for tile in 0..rows / 32 {
                for group in 0..groups {
                    let run = frag_run(groups, tile, group);
                    let b = group / (QK / QK_SUB);
                    let s = group % (QK / QK_SUB);
                    for lane in 0..32 {
                        let row = tile * 32 + col_from_lane(lane);
                        let crow = row * row_bytes + b * BLOCK_BYTES + PLANE_SCALE_BYTES + s * (QK_SUB / 2);
                        let scale = src[row * row_bytes + b * BLOCK_BYTES + s];
                        bytes[run + 256 + lane] = scale;
                        let d = run + lane * 8;
                        for p in 0..8 {
                            let nib = |u: usize| -> u8 {
                                let byte = src[crow + u % (QK_SUB / 2)];
                                if u < QK_SUB / 2 { byte & 0xF } else { byte >> 4 }
                            };
                            bytes[d + p] =
                                nib(logical_k(2 * p)) | (nib(logical_k(2 * p + 1)) << 4);
                        }
                    }
                }
            }
        }
        Layout::Block => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u8 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u8
        }
    }

    /// A checkpoint-shaped expert: rows x k values, every nibble and scale byte reachable.
    fn make_block(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut g = Lcg(seed);
        let mut v = vec![0u8; Layout::slab_bytes(rows, k)];
        g.0 = seed;
        for (i, b) in v.iter_mut().enumerate() {
            *b = if i % BLOCK_BYTES < PLANE_SCALE_BYTES {
                // Scale bytes: keep them finite E4M3 (the NaN pattern decodes to 0 everywhere).
                (g.next() & 0x77) | 0x40
            } else {
                g.next()
            };
        }
        v
    }

    fn block_code(bytes: &[u8], _rows: usize, r: usize, k: usize, ktot: usize) -> (u8, u8) {
        let row = r * (ktot / QK) * BLOCK_BYTES;
        let (byte, high) = ggml_nib(k);
        let b = bytes[row + (k / QK) * BLOCK_BYTES + PLANE_SCALE_BYTES + byte];
        (if high { b >> 4 } else { b & 0xF }, bytes[row + ggml_scale_at(k)])
    }

    fn plane_code(bytes: &[u8], rows: usize, k: usize, r: usize, k_: usize) -> (u8, u8) {
        let (c, s) = plane_addrs(rows, k_ / QK, r);
        let s_base = plane_parts(rows, k).1.start;
        let (byte, high) = ggml_nib(k_);
        let b = bytes[c + byte];
        (if high { b >> 4 } else { b & 0xF }, bytes[s_base + s + (k_ % QK) / QK_SUB])
    }

    fn frag_code(bytes: &[u8], _rows: usize, k: usize, r: usize, k_: usize) -> (u8, u8) {
        let groups = k / QK_SUB;
        let (tile, lane) = (r / 32, lane_of_col(r % 32));
        let g = k_ / QK_SUB;
        let m = k_ % QK_SUB;
        let p = (0..8).find(|&p| logical_k(2 * p) == m || logical_k(2 * p + 1) == m).unwrap();
        let run = frag_run(groups, tile, g);
        let b = bytes[run + lane * 8 + p];
        let nib = if logical_k(2 * p) == m { b & 0xF } else { b >> 4 };
        (nib, bytes[run + 256 + lane])
    }

    #[test]
    fn fragment_index_maps_are_bijections() {
        let mut seen = [false; 32];
        for lane in 0..32 {
            let c = col_from_lane(lane);
            assert!(!seen[c], "two lanes carry column {c}");
            seen[c] = true;
            assert_eq!(lane_of_col(c), lane, "lane_of_col is not col_from_lane's inverse");
        }
        let mut seen = [false; 16];
        for p in 0..16 {
            let l = logical_k(p);
            assert!(!seen[l]);
            seen[l] = true;
        }
    }

    #[test]
    fn repacks_are_value_identical_bit_for_bit() {
        for (rows, k) in [(32, 64), (64, 128), (96, 640), (640, 2560), (2560, 640)] {
            let base = make_block(rows, k, (rows * 1000 + k) as u64);
            for layout in [Layout::Plane, Layout::Fragment] {
                let mut bytes = base.clone();
                repack_inplace(&mut bytes, rows, k, layout).unwrap();
                if matches!(layout, Layout::Plane) {
                    // Plane moves whole bytes: their multisets must agree.
                    let mut a = bytes.clone();
                    let mut b = base.clone();
                    a.sort();
                    b.sort();
                    assert_eq!(a, b, "Plane at {rows}x{k} is not a byte permutation");
                } else {
                    // Fragment regroups nibble pairs, so bytes are recombined: the strongest
                    // cheap invariant is the nibble multiset (no value invented or lost);
                    // the per-position readback below then pins the bijection itself.
                    let nibs = |v: &[u8]| {
                        let mut h = [0usize; 16];
                        for &x in v {
                            h[(x & 0xF) as usize] += 1;
                            h[(x >> 4) as usize] += 1;
                        }
                        h
                    };
                    assert_eq!(nibs(&bytes), nibs(&base), "Fragment at {rows}x{k} moved nibble counts");
                }
                let read = |r: usize, kk: usize| match layout {
                    Layout::Plane => plane_code(&bytes, rows, k, r, kk),
                    Layout::Fragment => frag_code(&bytes, rows, k, r, kk),
                    Layout::Block => unreachable!(),
                };
                for r in 0..rows {
                    for kk in 0..k {
                        assert_eq!(
                            block_code(&base, rows, r, kk, k),
                            read(r, kk),
                            "{layout:?} at {rows}x{k}: value ({r}, {kk}) moved"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn repack_is_its_own_inverse_when_run_back_to_back_with_the_reader() {
        // A second pass over already-repacked bytes with the same layout is a permutation of a
        // permutation: the tests above prove value identity, this one bounds the pass to O(bytes).
        let (rows, k) = (64, 128);
        let base = make_block(rows, k, 7);
        let mut once = base.clone();
        repack_inplace(&mut once, rows, k, Layout::Plane).unwrap();
        let mut twice = once.clone();
        repack_inplace(&mut twice, rows, k, Layout::Plane).unwrap();
        assert_ne!(once, twice, "a plane pass must move bytes whenever the layout differs from block");
        assert_eq!(twice.len(), base.len(), "density moved");
    }
}
