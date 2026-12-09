//! The CPU references: row sizes, determinism, the round trip's error, and the padding's
//! zeros (a conv-tier blob keys the whole row, so every byte must be a fixed function of the
//! values). The CUDA parity of these is priced against the kernels themselves (the dev smoke's
//! row loop, `docs/ac922-tier-tq-landing.md` section 5).

use super::*;
use crate::model::core::turboquant::{Cache, Layout};

/// Standard normal values (the cache tests' generator).
fn gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uniform = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
        })
        .collect()
}

/// A q8_0 row of `x`, as the pool's step writes it.
fn q8_row(x: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; q8_row_bytes(x.len())];
    f32_to_q8(x, &mut out);
    out
}

fn cache(d: usize, n_kv: usize) -> Cache {
    Cache {
        layout: Layout { d, n_kv, bits: 4 },
        seed: 7,
    }
}

#[test]
fn row_bytes() {
    // q8_0: 34 bytes per 32 values; t4: half a byte a value, the norms, padded to 16.
    assert_eq!(q8_row_bytes(128), 136);
    assert_eq!(q8_row_bytes(128 * 2), 272);
    let c = cache(128, 2);
    assert_eq!(c.layout.bytes(), 144); // 128 B + 4 B, up to 144
}

#[test]
fn references_are_deterministic() {
    let c = cache(128, 2);
    let x = gaussian(256, 42);
    let row = q8_row(&x);
    let mut a = vec![0u8; c.layout.bytes()];
    let mut b = vec![0u8; c.layout.bytes()];
    egress_ref(c, &row, &mut a);
    egress_ref(c, &row, &mut b);
    assert_eq!(a, b, "egress twice");
    let n = q8_row_bytes(256);
    let mut q1 = vec![0u8; n];
    let mut q2 = vec![0u8; n];
    ingress_ref(c, &a, &mut q1);
    ingress_ref(c, &a, &mut q2);
    assert_eq!(q1, q2, "ingress twice");
}

#[test]
fn round_trip_error_is_bounded() {
    // q8_0 -> t4 -> q8_0: the t4 grid's MSE per unit vector is the Lloyd-Max rate for a
    // normal (lloyd_max_mse(4) = 0.0093), plus the F16 norms' and the q8_0 grid's own noise,
    // so the squared relative error sits under about 1.5%. The bound here is loose on
    // purpose: the gate that prices the real error is the quality chain, not this test.
    let c = cache(128, 4);
    let n = c.layout.d * c.layout.n_kv;
    let x = gaussian(n, 7);
    let mut tq = vec![0u8; c.layout.bytes()];
    egress_ref(c, &q8_row(&x), &mut tq);
    let mut back = vec![0u8; q8_row_bytes(n)];
    ingress_ref(c, &tq, &mut back);
    let y = q8_to_f32(&back, n);
    for h in 0..c.layout.n_kv {
        let (a, b) = (&x[h * 128..][..128], &y[h * 128..][..128]);
        let na: f64 = a.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let de: f64 = a
            .iter()
            .zip(b)
            .map(|(u, v)| (*u as f64 - *v as f64) * (*u as f64 - *v as f64))
            .sum();
        assert!(
            de / na < 0.0225,
            "head {h}: relative error {}",
            (de / na).sqrt()
        );
    }
}

#[test]
fn whole_row_is_a_function_of_the_values() {
    // The pad (bytes past the last norm) is zeroed by the reference, and two different value
    // rows never share a cell: the blob's key is a hash of the row, so both must hold.
    let c = cache(64, 1);
    let mut tq = vec![0xAAu8; c.layout.bytes()];
    egress_ref(c, &q8_row(&gaussian(64, 1)), &mut tq);
    assert!(tq[64 * 4 / 8 + 2..].iter().all(|&b| b == 0), "the pad is zeroed");
    let mut u = vec![0u8; c.layout.bytes()];
    egress_ref(c, &q8_row(&gaussian(64, 2)), &mut u);
    assert_ne!(tq, u);
}

#[test]
fn zero_rows() {
    // An all-zero head: a zero norm, zero planes, and the ingest lands on an all-zero q8_0 row
    // (scales zero, quants zero) - no division by an unrepresentable scale.
    let c = cache(128, 1);
    let row = vec![0u8; q8_row_bytes(128)];
    let mut tq = vec![0xFFu8; c.layout.bytes()];
    egress_ref(c, &row, &mut tq);
    let mut back = vec![0xFFu8; q8_row_bytes(128)];
    ingress_ref(c, &tq, &mut back);
    assert_eq!(back, row);
}

/// The kernels against the references above, bit for bit, whole cells (the pad included: the
/// destination buffers are poisoned first, so an unwritten byte fails the compare). Skips, as
/// the other CUDA tests do, when no device answers.
#[cfg(feature = "cuda")]
#[test]
fn kernels_match_the_references() {
    use super::{ingest, turboquant::Tables};
    use std::os::raw::c_void;

    unsafe extern "C" {
        fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaFree(p: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaDeviceSynchronize() -> i32;
    }

    let mut probe = std::ptr::null_mut::<c_void>();
    if unsafe { cudaMalloc(&mut probe, 1024) } != 0 {
        eprintln!("no CUDA device, skipping");
        return;
    }
    unsafe { cudaFree(probe) };

    let _ = Tables::get(); // warm the shared tables the wrappers pass

    for (d, n_kv, n) in [(64, 1, 3), (128, 2, 8), (128, 4, 5), (256, 2, 4)] {
        let c = Cache {
            layout: Layout { d, n_kv, bits: 4 },
            seed: (d * 31 + n_kv) as u32,
        };
        let rb = q8_row_bytes(d * n_kv);
        let cb = c.layout.bytes();
        let rows: Vec<Vec<u8>> = (0..n)
            .map(|i| q8_row(&gaussian(d * n_kv, (1000 + i as u64 * d + n_kv as u64) as u64)))
            .collect();
        let want_tq: Vec<Vec<u8>> = rows
            .iter()
            .map(|r| {
                let mut t = vec![0u8; cb];
                egress_ref(c, r, &mut t);
                t
            })
            .collect();

        // egress: q8 in, whole cells out (0xCD poison: every byte, pad included, must land).
        let mut pq8 = std::ptr::null_mut::<c_void>();
        let mut ptq = std::ptr::null_mut::<c_void>();
        assert_eq!(unsafe { cudaMalloc(&mut pq8, rb * n) }, 0);
        assert_eq!(unsafe { cudaMalloc(&mut ptq, cb * n) }, 0);
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(
                unsafe { cudaMemcpy(pq8.offset((i * rb) as isize), r.as_ptr().cast(), rb, 1) },
                0
            );
        }
        let poison = vec![0xCDu8; cb];
        for i in 0..n {
            assert_eq!(
                unsafe { cudaMemcpy(ptq.offset((i * cb) as isize), poison.as_ptr().cast(), cb, 1) },
                0
            );
        }
        unsafe {
            egress(c, pq8 as *const u8, ptq as *mut u8, n, None, std::ptr::null_mut()).unwrap();
            assert_eq!(cudaDeviceSynchronize(), 0, "egress kernel");
        }
        let mut got = vec![0u8; cb * n];
        assert_eq!(unsafe { cudaMemcpy(got.as_mut_ptr().cast(), ptq, cb * n, 2) }, 0);
        for i in 0..n {
            assert_eq!(
                &got[i * cb..][..cb],
                &want_tq[i],
                "egress row {i} of a d={d} n_kv={n_kv} cache"
            );
        }

        // ingest: the same cells back into q8_0 rows, against the CPU reference.
        let want_q8: Vec<Vec<u8>> = want_tq
            .iter()
            .map(|t| {
                let mut q = vec![0u8; rb];
                ingress_ref(c, t, &mut q);
                q
            })
            .collect();
        let pq8b = {
            let mut p = std::ptr::null_mut::<c_void>();
            assert_eq!(unsafe { cudaMalloc(&mut p, rb * n) }, 0);
            p
        };
        let poison = vec![0xCDu8; rb];
        for i in 0..n {
            assert_eq!(
                unsafe { cudaMemcpy(pq8b.offset((i * rb) as isize), poison.as_ptr().cast(), rb, 1) },
                0
            );
        }
        unsafe {
            ingest(c, ptq as *const u8, pq8b as *mut u8, n, None, std::ptr::null_mut()).unwrap();
            assert_eq!(cudaDeviceSynchronize(), 0, "ingest kernel");
        }
        let mut got = vec![0u8; rb * n];
        assert_eq!(unsafe { cudaMemcpy(got.as_mut_ptr().cast(), pq8b, rb * n, 2) }, 0);
        for i in 0..n {
            assert_eq!(
                &got[i * rb..][..rb],
                &want_q8[i],
                "ingest row {i} of a d={d} n_kv={n_kv} cache"
            );
        }
        unsafe {
            cudaFree(pq8);
            cudaFree(ptq);
            cudaFree(pq8b);
        }
    }
}
