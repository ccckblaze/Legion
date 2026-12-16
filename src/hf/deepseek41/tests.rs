use super::*;
use crate::ggml::dequantize;
use crate::model::fp8::{e4m3_to_f32, e8m0_to_f32};
use crate::safetensors::TensorInfo;

/// E2M1 code -> value (OCP: sign, 2 exponent bits, 1 mantissa bit).
fn e2m1(c: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(c & 7) as usize];
    if c & 8 != 0 { -v } else { v }
}

#[test]
fn mxfp4_repack_keeps_every_value() {
    let (rows, k) = (3usize, 64usize);
    // Every code in every position, and scales around 2^0.
    let w: Vec<u8> = (0..rows * k / 2).map(|i| (i * 37 + 11) as u8).collect();
    let s: Vec<u8> = (0..rows * k / 32).map(|i| 124 + i as u8).collect();
    let out = repack_mxfp4(&w, &s, rows, k);
    assert_eq!(out.len(), crate::ggml::row_size(types::MXFP4, k) * rows);
    let got = dequantize(types::MXFP4, &out, rows * k);
    for r in 0..rows {
        for e in 0..k {
            let byte = w[r * k / 2 + e / 2];
            let code = if e % 2 == 0 { byte & 15 } else { byte >> 4 };
            let want = e2m1(code) * e8m0_to_f32(s[r * k / 32 + e / 32]);
            assert_eq!(got[r * k + e], want, "row {r} element {e}");
        }
    }
}

#[test]
fn nvfp4_scale_fold_table() {
    // 2^0 x 1.0 -> byte 127 (the E8M0 encoding of 2^0).
    assert_eq!(nvfp4_scale_to_e8m0([0x38, 0x38], 1.0), Some(127));
    // 2^-1 x 2^3 = 2^2 -> byte 129.
    assert_eq!(nvfp4_scale_to_e8m0([0x30, 0x30], 8.0), Some(129));
    // Subnormal power-of-two E4M3 values: m=1,2,4 are 2^-9, 2^-8, 2^-7.
    assert_eq!(nvfp4_scale_to_e8m0([0x01, 0x01], 1.0), Some(127 - 9));
    assert_eq!(nvfp4_scale_to_e8m0([0x02, 0x02], 1.0), Some(127 - 8));
    assert_eq!(nvfp4_scale_to_e8m0([0x04, 0x04], 1.0), Some(127 - 7));
    // Unequal sub-scales, non-power E4M3 (mantissa bits or subnormal m=3), zero, negative,
    // NaN, and non-power scale2 all fall outside the exact fold.
    assert_eq!(nvfp4_scale_to_e8m0([0x38, 0x30], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x39, 0x39], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x03, 0x03], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x00, 0x00], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0xb8, 0xb8], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x7f, 0x7f], 1.0), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x38, 0x38], 1.5), None);
    assert_eq!(nvfp4_scale_to_e8m0([0x38, 0x38], -1.0), None);
    // 2^8 x 2^120 overflows the E8M0 window.
    assert_eq!(nvfp4_scale_to_e8m0([0x78, 0x78], 2f32.powi(120)), None);
}

#[test]
fn nvfp4_fold_keeps_every_value() {
    let (rows, k) = (2usize, 64usize);
    let nb = k / 32;
    let scale2 = 0.25f32;
    // Codes sweep every nibble pair; each 16-sub-block pair is an equal power-of-two byte
    // (regular E4M3 with m=0), exponents 5..10.
    let w: Vec<u8> = (0..rows * k / 2)
        .map(|i| (i as u8).wrapping_mul(15).wrapping_add(3))
        .collect();
    let mut s = vec![0u8; rows * k / 16];
    for r in 0..rows {
        for i in 0..nb {
            let b = ((5 + (r * nb + i) % 6) as u8) << 3;
            s[r * k / 16 + 2 * i] = b;
            s[r * k / 16 + 2 * i + 1] = b;
        }
    }
    let folded = fold_nvfp4(&w, &s, scale2, rows, k).expect("foldable");
    assert_eq!(folded.len(), rows * nb * 17);
    let got = dequantize(types::MXFP4, &folded, rows * k);
    for r in 0..rows {
        for e in 0..k {
            let byte = w[r * k / 2 + (e / 32) * 16 + (e % 32) / 2];
            let code = if e % 2 == 0 { byte & 15 } else { byte >> 4 };
            let want = e2m1(code) * e4m3_to_f32(s[r * k / 16 + (e / 32) * 2]) * scale2;
            assert_eq!(got[r * k + e], want, "row {r} element {e}");
        }
    }
    // A non-power sub-scale inside the tensor is a hard error, not a requantization.
    s[1] = 0x39;
    assert!(fold_nvfp4(&w, &s, scale2, rows, k).is_err());
}

/// Every routed-expert NVFP4 tensor of a real checkpoint must fold exactly: equal sub-block
/// scale pairs whose product with `weight_scale_2` is a power of two, and `input_scale` = 1.
/// A hard error here means the serve-time loader would reject the checkpoint, so this is the
/// full-sweep gate for that path. Run: `cargo test --release --lib -- --ignored engram` is
/// separate; this one takes a few minutes of sequential disk reads over the expert shards.
#[test]
#[ignore = "reads the full DeepSeek-V4.1 NVFP4 checkpoint (~2 TB) from disk"]
fn nvfp4_fold_sweep_real_checkpoint() {
    let dir = std::env::var("LEGION_DSV41_DIR")
        .unwrap_or_else(|_| "/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4".to_string());
    let ckpt = crate::safetensors::Checkpoint::open(&dir).expect("open checkpoint");
    let scales: Vec<TensorInfo> = ckpt
        .tensors()
        .into_iter()
        .filter(|t| t.name.ends_with(".weight_scale"))
        .collect();
    assert!(
        !scales.is_empty(),
        "no NVFP4 weight_scale tensors under {dir}"
    );
    let mut folded_bytes: u64 = 0;
    for sc in &scales {
        let src = sc.name.trim_end_matches(".weight_scale");
        let wt = ckpt
            .locate(&format!("{src}.weight"))
            .map(|(_, t)| t.clone())
            .unwrap_or_else(|| panic!("`{src}.weight` missing next to its weight_scale"));
        assert_eq!(wt.dtype, Dtype::U8, "`{src}.weight` dtype {:?}", wt.dtype);
        assert_eq!(
            sc.dtype,
            Dtype::F8E4M3,
            "`{src}.weight_scale` dtype {:?}",
            sc.dtype
        );
        let ([rows, scols], [wrows, whalf]) = (&sc.shape[..], &wt.shape[..]) else {
            panic!("`{src}`: shapes {:?} / {:?}", sc.shape, wt.shape);
        };
        assert_eq!(rows, wrows);
        let k = scols * 16;
        assert_eq!(whalf * 2, k, "`{src}`: weight/scale row width disagree");
        let g2 = ckpt
            .locate(&format!("{src}.weight_scale_2"))
            .expect("`weight_scale_2`")
            .1
            .clone();
        assert_eq!(g2.dtype, Dtype::F32);
        assert!(
            g2.shape.is_empty(),
            "`{src}.weight_scale_2` shape {:?}",
            g2.shape
        );
        let ins = ckpt
            .locate(&format!("{src}.input_scale"))
            .expect("`input_scale`")
            .1
            .clone();
        assert_eq!(ins.dtype, Dtype::F32);
        assert!(
            ins.shape.is_empty(),
            "`{src}.input_scale` shape {:?}",
            ins.shape
        );
        let w = ckpt.data(&format!("{src}.weight")).expect("weight bytes");
        let s = ckpt.data(&sc.name).expect("scale bytes");
        let g = ckpt
            .data(&format!("{src}.weight_scale_2"))
            .expect("scale2 bytes");
        let i = ckpt
            .data(&format!("{src}.input_scale"))
            .expect("input_scale bytes");
        let scale2 = f32::from_le_bytes(g[..4].try_into().unwrap());
        assert_eq!(
            f32::from_le_bytes(i[..4].try_into().unwrap()),
            1.0,
            "`{src}.input_scale` is not 1.0 (a W4A4 tensor on the W4A16 path)"
        );
        let out = fold_nvfp4(w, s, scale2, *rows, k).unwrap_or_else(|e| panic!("`{src}`: {e}"));
        assert_eq!(out.len(), rows * (k / 32) * 17);
        folded_bytes += out.len() as u64;
    }
    eprintln!(
        "sweep: {} experts fold cleanly, {} MiB of MXFP4",
        scales.len(),
        folded_bytes / (1 << 20)
    );
}

#[test]
fn dense_fp8_dequant_is_exact() {
    // Two block rows x two block columns: every E4M3 code in every position, E8M0 block scales
    // around 2^0 and spread across the grid.
    let (m, k) = (64usize, 64usize);
    let (kb, block) = (k / 32, 32usize);
    let w: Vec<u8> = (0..m * k).map(|i| (i * 7 + 3) as u8).collect();
    let s: Vec<u8> = (0..(m / 32) * kb).map(|i| 125 + (i % 4) as u8).collect();
    let out = dequant_dense_fp8(&w, &s, m, k);
    assert_eq!(out.len(), m * k * 2);
    for i in 0..m {
        for j in 0..k {
            let at = (i * k + j) * 2;
            let bits = u16::from_le_bytes([out[at], out[at + 1]]);
            let got = f32::from_bits((bits as u32) << 16);
            let want = e4m3_to_f32(w[i * k + j]) * e8m0_to_f32(s[i / block * kb + j / block]);
            if want.is_nan() {
                assert!(got.is_nan(), "row {i} element {j}");
            } else {
                // Exact: the product of a 4-bit significand and a power of two is a BF16 value.
                assert_eq!(got, want, "row {i} element {j}");
            }
        }
    }
}

#[test]
fn the_yarn_attention_scale_follows_the_reference() {
    use serde_json::json;

    // A plain YaRN block declares no mscale: both terms default to 1, the ratio is 1, and the ramp
    // is the whole correction (what DeepSeek's own configs and our checkpoints carry).
    assert_eq!(attention_factor(&json!({}), 16.0), 1.0);
    assert_eq!(
        attention_factor(&json!({"mscale": 1.0, "mscale_all_dim": 1.0}), 16.0),
        1.0
    );
    // A declared attention_factor wins over the terms, and differing mscales ask for a real scale.
    assert_eq!(
        attention_factor(&json!({"attention_factor": 1.5, "mscale": 1.0}), 16.0),
        1.5
    );
    let ms = |m: f64| 0.1 * m * 16f64.ln() + 1.0;
    let got = attention_factor(&json!({"mscale": 1.0, "mscale_all_dim": 1.2}), 16.0);
    assert!((got - ms(1.0) / ms(1.2)).abs() < 1e-12);
    assert!((got - 1.0).abs() > 1e-3);
    // Factor 1 is the trained window: nothing is scaled, whatever the terms say.
    assert_eq!(attention_factor(&json!({"mscale": 2.0}), 1.0), 1.0);
}
