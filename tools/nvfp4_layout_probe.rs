// NVFP4 delivery layouts: block -> plane -> fragment. Byte identity and the sector account.
//
// Why this exists. A prefill step that does not stage reads its routed-expert bytes straight out
// of the pinned host arena over C2C (`src/residency/cuda.rs:686` maps the arena to the GPUs, so
// `Piece<T_NVFP4>::fetch` in `src/cuda/moe_gemm.cu:449` IS the read path). Today the arena holds
// ggml's `block_nvfp4` verbatim, so one 32-value piece costs five 4-byte loads - the 4-byte scale
// word plus four code words - at a 36-byte row stride, and a warp's 32 pieces are 16 rows x 36 B
// scattered over 16 islands. r5h/r5j measured the shape this predicts: 144.4 MB of expert bytes
// per prompt token, 82% of them from the host, on a link that carries 68 GB/s for a UD request
// but only 23-27 GB/s here. That is an addressing limit, not a bandwidth limit.
//
// Two repacks are in scope, and they are NOT the same thing:
//
//   plane     codes [k-block][row][32 B], scales [k-block][row][4 B], nibbles untouched.
//             `fetch` becomes one uint4 plus one u32. Our kernel dequantizes into smem and feeds
//             `mma.sync.m8n8k4` from there, so the HMMA fragment order is not a constraint on us
//             and a verbatim move is enough to make the read coalesced. Lowest risk.
//   fragment  the QPN2 geometry from refs/1Cat-vLLM: [N/32 tile][K/16 group][lane uint2], with
//             the 32 per-lane scale bytes bundled into the same 288-byte stride
//             (`Nvfp4Qpn2CodeReader<BundledScales>`, `nvfp4_qpn2_prepack_codes_kernel`). Needs
//             the [0,2,4,6,1,3,5,7] nibble permutation and a lane->column assignment, so it pays
//             off only for a kernel that keeps a column per lane - the shape a phase-4 rewrite
//             would choose, not today's.
//
// Both keep the density exactly: 32 B codes + 4 B scales per 64 values = 36 B, and in fragment
// order 256 B codes + 32 B scales per (32 lanes x 16 values) = 288 B for 512 values = the same
// 0.5625 B/value. Slot sizes, `expert_cache_mib` and the whole-block upload path therefore do not
// move. This file proves the index math with no crate and no GPU:
//   rustc -O tools/nvfp4_layout_probe.rs && ./nvfp4_layout_probe
//
// ggml's placement rule (rev1 of this probe got it wrong, and the wrongness is worth recording
// because both sides of rev1 shared it, so its identity test held while its claim about the pack
// did not): within a 64-value block, sub-block s covers values 16s..16s+15 with scale byte d[s],
// and byte qs[s*8 + j] (j = 0..7) carries value 16s + j in its LOW nibble and value 16s + 8 + j
// in its HIGH nibble. Sources agree: `dequantize_row_nvfp4` in ggml-quants.c (`yb[j] = v0`,
// `yb[j + qk_sub/2] = v1`), `from_float`'s quantize side (`qs[s*8+j] = x0 | (x1 << 4)` over
// `xb[j]` and `xb[8+j]`), and the comment on `Piece<T_NVFP4>`. vLLM's packs use the sequential
// pair rule instead, which is what rev1 implemented.

const QK: usize = 64; // values per block
const QK_SUB: usize = 16; // values per scale byte
const BLOCK_BYTES: usize = 36; // 4 UE4M3 scale bytes, then 32 code bytes

/// E2M1: three magnitude bits of value, sign in bit 3 (ggml's `kvalues_fp4` with the sign back).
fn e2m1(code: u8) -> f32 {
    let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
    if code & 8 != 0 {
        -mag
    } else {
        mag
    }
}

/// UE4M3 to f32: 4 exponent bits biased 7, 3 mantissa bits. NaN-as-zero is the kernel's rule
/// (`ue4m3_half` returns 0 for e=15,m=7) and is irrelevant here because both sides share it.
fn ue4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (b >> 3) & 0x0F;
    let man = (b & 0x07) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-9)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp as i32 - 7)
    }
}

/// Where value `k` of a ggml row lives: the byte inside the block's 32 code bytes and which
/// nibble of it. `m < 8` takes the low nibble of byte `m`, `m >= 8` the high nibble of `m - 8`.
fn ggml_nib(k: usize) -> (usize, bool) {
    let s = (k % QK) / QK_SUB; // the sub-block INSIDE this block: 0..4, not the global one
    let m = (k % QK_SUB) as usize;
    let byte = s * (QK_SUB / 2) + (m % (QK_SUB / 2));
    (byte, m >= QK_SUB / 2)
}

/// The raw E2M1 code of value `k` in a ggml row, and the raw UE4M3 byte that scales it.
fn ggml_code(row: &[u8], k: usize) -> u8 {
    let (byte, high) = ggml_nib(k);
    let b = row[(k / QK) * BLOCK_BYTES + 4 + byte];
    if high {
        b >> 4
    } else {
        b & 0x0F
    }
}

fn ggml_scale(row: &[u8], k: usize) -> u8 {
    row[(k / QK) * BLOCK_BYTES + (k % QK) / QK_SUB]
}

fn ggml_value(row: &[u8], k: usize) -> f32 {
    e2m1(ggml_code(row, k)) * ue4m3(ggml_scale(row, k))
}

// --------------------------------------------------------------------------- plane

/// codes `[k-block][row][32 B]`, scales `[k-block][row][4 B]`: the same bytes, grouped so that a
/// piece's 16 code bytes and its row's scale word are each one contiguous run.
struct Planes {
    codes: Vec<u8>,
    scales: Vec<u8>,
    rows: usize,
    k: usize,
}

impl Planes {
    fn code_off(kb: usize, row: usize, rows: usize) -> usize {
        (kb * rows + row) * 32
    }
    fn scale_off(kb: usize, row: usize, rows: usize) -> usize {
        (kb * rows + row) * 4
    }
    fn new(rows: usize, k: usize) -> Self {
        let blocks = k / QK;
        Self { codes: vec![0u8; blocks * rows * 32], scales: vec![0u8; blocks * rows * 4], rows, k }
    }
    /// The two loads `fetch` is allowed to make: the piece's 16-byte half, then the block's
    /// 4-byte scale word (shared by the two halves of the row).
    fn value(&self, row: usize, k: usize) -> f32 {
        let kb = k / QK;
        let cbase = Planes::code_off(kb, row, self.rows);
        let (byte, high) = ggml_nib(k);
        // A 32-value piece spans two sub-blocks, so its 16 code bytes are one 16-byte half; the
        // kernel's `half = (k >> 5) & 1` must select exactly the half holding this byte.
        assert_eq!(((k % QK) / 32) * 16, (byte / 16) * 16, "the byte must sit in its piece's half");
        let b = self.codes[cbase + byte];
        let nib = if high { b >> 4 } else { b & 0x0F };
        let so = Planes::scale_off(kb, row, self.rows);
        let sw = u32::from_le_bytes([
            self.scales[so],
            self.scales[so + 1],
            self.scales[so + 2],
            self.scales[so + 3],
        ]);
        e2m1(nib) * ue4m3(((sw >> (8 * ((k % QK) / QK_SUB))) & 0xFF) as u8)
    }
}

fn repack_plane(rows: usize, k: usize, src: &[u8]) -> Planes {
    let blocks = k / QK;
    let mut p = Planes::new(rows, k);
    for r in 0..rows {
        for kb in 0..blocks {
            let from = (r * blocks + kb) * BLOCK_BYTES;
            let d = Planes::scale_off(kb, r, rows);
            p.scales[d..d + 4].copy_from_slice(&src[from..from + 4]);
            let c = Planes::code_off(kb, r, rows);
            p.codes[c..c + 32].copy_from_slice(&src[from + 4..from + BLOCK_BYTES]);
        }
    }
    p
}

// ------------------------------------------------------------------------ fragment

/// `qpn2_logical_k` from refs/1Cat-vLLM: the physical nibble index inside a lane's uint2 as the
/// logical k it carries. Gives the documented [0,2,4,6,1,3,5,7] order per K=8, twice over.
fn qpn2_logical_k(physical: usize) -> usize {
    (physical & 8) + ((physical & 3) << 1) + ((physical & 7) >> 2)
}

/// QPN2 with bundled scales: per (tile, K16 group) one 288-byte run = 32 lanes x 8 B of codes,
/// then 32 scale bytes, one per lane. A K16 group is exactly one NVFP4 sub-block, which is why
/// one byte per lane is the whole scale story and the density does not move.
struct Fragment {
    bytes: Vec<u8>,
    rows: usize,
    k: usize,
}

/// lane -> column inside the tile. The reference uses `qpn2_col_from_lane` because its kernel
/// keeps HMMA fragment columns per lane; ours dequantizes to smem, so the identity is legal and
/// it is the honest default for a probe. A real kernel picks whichever map its smem write wants.
fn col_from_lane(lane: usize) -> usize {
    lane
}

impl Fragment {
    fn run_off(tile: usize, group: usize, groups: usize) -> usize {
        (tile * groups + group) * 288
    }
    fn new(rows: usize, k: usize) -> Self {
        let tiles = (rows + 31) / 32;
        Self { bytes: vec![0u8; tiles * (k / QK_SUB) * 288], rows, k }
    }
    fn value(&self, row: usize, k: usize) -> f32 {
        let groups = self.k / QK_SUB;
        let (tile, lane) = (row / 32, row % 32);
        let group = k / QK_SUB;
        let m = k % QK_SUB;
        let run = Fragment::run_off(tile, group, groups);
        // Inverse of the nibble permutation: which byte of the lane's uint2 carries logical m,
        // and as which nibble of it.
        let mut p = 0usize;
        while p < 8 && qpn2_logical_k(p * 2) != m && qpn2_logical_k(p * 2 + 1) != m {
            p += 1;
        }
        assert!(p < 8, "no byte carries logical k {}: the permutation is not a bijection", m);
        let b = self.bytes[run + lane * 8 + p];
        let nib = if qpn2_logical_k(p * 2) == m { b & 0x0F } else { b >> 4 };
        e2m1(nib) * ue4m3(self.bytes[run + 256 + lane])
    }
}

fn repack_fragment(rows: usize, k: usize, src: &[u8]) -> Fragment {
    assert_eq!(rows % 32, 0, "a tile is 32 rows: pad the arena rows, do not interleave experts");
    let groups = k / QK_SUB;
    let mut f = Fragment::new(rows, k);
    for tile in 0..rows / 32 {
        for group in 0..groups {
            let run = Fragment::run_off(tile, group, groups);
            for lane in 0..32 {
                let row = tile * 32 + col_from_lane(lane);
                let rbase = row * k / QK * BLOCK_BYTES;
                // One sub-block scale per lane per group, and it is the same byte ggml stored.
                f.bytes[run + 256 + lane] = ggml_scale(&src[rbase..], group * QK_SUB);
                for p in 0..8 {
                    let lo = ggml_code(&src[rbase..], group * QK_SUB + qpn2_logical_k(p * 2));
                    let hi = ggml_code(&src[rbase..], group * QK_SUB + qpn2_logical_k(p * 2 + 1));
                    f.bytes[run + lane * 8 + p] = lo | (hi << 4);
                }
            }
        }
    }
    f
}

/// A deterministic pseudo-random byte stream (no rand crate).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
}

fn main() {
    // The permutation must be a bijection on its own, before any data is involved.
    // A lane's uint2 is 8 bytes = 16 nibbles, so the physical index runs 0..16 (rev of this
    // probe looped p over 0..16 and doubled it, sweeping 0..31 and rightly complaining).
    let mut seen = [false; QK_SUB];
    for p in 0..QK_SUB / 2 {
        for s in 0..2 {
            let m = qpn2_logical_k(p * 2 + s);
            assert!(!seen[m], "logical k {} claimed twice", m);
            seen[m] = true;
        }
    }
    println!("qpn2 nibble order per K=8: {:?}", (0..8).map(|i| qpn2_logical_k(i)).collect::<Vec<_>>());

    let mut rng = Lcg(0x5eed);
    let mut values = 0usize;
    let shapes = [(1usize, 64usize), (7, 128), (3, 256), (16, 512), (64, 4096), (128, 7168)];
    for &(rows, k) in &shapes {
        let bytes = rows * k / QK * BLOCK_BYTES;
        let src: Vec<u8> = (0..bytes).map(|_| rng.next()).collect();

        // plane: byte total must not move, and every value must read back to the same bits.
        let p = repack_plane(rows, k, &src);
        assert_eq!(
            p.codes.len() + p.scales.len(),
            bytes,
            "plane moved bytes: rows={} k={}",
            rows, k
        );
        for r in 0..rows {
            for kk in 0..k {
                let a = ggml_value(&src[r * k / QK * BLOCK_BYTES..], kk);
                let b = p.value(r, kk);
                assert!(a.to_bits() == b.to_bits(), "plane rows={rows} k={k} row={r} k={kk}");
                values += 1;
            }
        }

        // fragment: same two assertions, on the tile-padded shapes (a tile is 32 rows).
        if rows % 32 == 0 {
            let f = repack_fragment(rows, k, &src);
            let want = (rows / 32) * (k / QK_SUB) * 288;
            assert_eq!(f.bytes.len(), want, "fragment moved bytes: rows={rows} k={k}");
            assert_eq!(f.bytes.len(), bytes, "fragment must cost exactly the block pack's bytes");
            for r in 0..rows {
                for kk in 0..k {
                    let a = ggml_value(&src[r * k / QK * BLOCK_BYTES..], kk);
                    let b = f.value(r, kk);
                    assert!(a.to_bits() == b.to_bits(), "fragment rows={rows} k={k} row={r} k={kk}");
                    values += 1;
                }
            }
        }
    }
    println!("nvfp4 layout probe: {values} values round-tripped bit-exact through plane and fragment");

    // The sector account, which is the point of the exercise. L2 sectors are 32 B, so a request
    // that touches 12 of 36 bytes in a row still pays for the sectors it crossed.
    //
    // today:  Shape::commit gives lane t the piece (row, half) = (t/2, t%2), so a warp covers 16
    //         rows x 36 B = 576 B of interest lying in 16 islands 36 B apart. Each island spans
    //         two sectors and the piece only wants 20 of them (the 4 B scale word and its 16 B
    //         code half), so the warp pulls 32 sectors to get 576 B: 1.78x the bytes it needs.
    // plane:  the same 16 rows are adjacent, so 576 B in one run is 18 sectors, every byte wanted.
    // fragment: a warp covers 32 lanes x 8 B of one group plus its 32 bundled scales = 288 B for
    //         512 values, in 9 sectors, and the scale needs no second request at all.
    let sect = |span: usize| (span + 31) / 32;
    let today = 16 * sect(36);
    let plane = sect(16 * 36);
    let frag = sect(288);
    println!(
        "  sectors per warp step: block {today} (16 islands, 20 of 36 B wanted), plane {plane} \
         (one run), fragment {frag} (256 B codes + 32 B scales bundled) -> block/plane = \
         {:.2}x, block/fragment = {:.2}x",
        today as f64 / plane as f64,
        today as f64 / frag as f64
    );
    println!(
        "  loads per 32-value piece: block 5 x 4 B; plane 1 x 16 B + 1 x 4 B shared by the row's \
         two halves; fragment 1 x 8 B per lane per K16 group (its scale rides in the same run)"
    );
    println!(
        "  density held in all three: 36 B per 64 values = 0.5625 B/value, so slot size, \
         expert_cache_mib and the whole-block upload path are unchanged"
    );
}
