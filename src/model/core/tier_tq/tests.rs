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
