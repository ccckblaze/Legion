//! DeepSeek-V4.1-Flash checkpoints (`deepseek_v41`, `DeepseekV41ForCausalLM`; the text model
//! only) as the `deepseek41` GGUF that [`crate::model::deepseek41`] reads: the metadata and
//! tensor names of the released GGUFs, the tensors in the formats the checkpoint ships, never
//! converted ahead of time. The names follow DeepSeek's reference `inference/convert.py` and
//! `model.py` (MIT).
//!
//! - Dense weights shipped as FP8 E4M3 with an E8M0 scale per 32 × 32 block
//!   (`<w>.weight` / `<w>.scale`) are dequantized to BF16 at load ([`dequant_dense_fp8`]), the
//!   one format every dense matmul takes: the scale is a power of two and an E4M3 value has at
//!   most 4 significant bits, so the product is BF16 exactly, not a requantization. BF16 / F32
//!   weights are used as shipped. (A GGUF that still carries the block-scaled `I8` form is
//!   refused by [`crate::model::deepseek41::parse`]; no matmul reads those scales.)
//! - Routed experts shipped as FP4 E2M1 (`I8`, two codes a byte along the row, the even
//!   element in the low nibble) with an E8M0 scale per 32 elements are OCP MXFP4: repacked
//!   losslessly into ggml's `MXFP4` blocks (the scale byte, then element `j` and `j + 16` in a
//!   byte's low and high nibble) and stacked per layer, at load ([`repack_mxfp4`]). The same
//!   experts shipped NVFP4 (ModelOpt: `U8` codes, an E4M3 scale per 16 plus a per-tensor F32
//!   `weight_scale_2`) stack as the NVFP4 the released Flash-Next GGUFs and the CUDA expert op
//!   take ([`super::nemotron_h::stack_nvfp4`]): the bytes repacked, and, since `weight_scale_2`
//!   is not 1, the per-expert scalars as the F32 `<w>.scale` the fused pool is built from.
//!   Those experts fold into MXFP4 exactly too — each 32-block's two sub-scale bytes are equal
//!   and `scale · scale2` is a power of two inside the E8M0 window ([`nvfp4_scale_to_e8m0`],
//!   verified on `DeepSeek-V4.1-Flash-1214-NVFP4`: pairs equal throughout, `scale2` = 2⁻¹³) —
//!   but nothing runs `MXFP4` experts (no arm in [`crate::model::moe_ffn`]), so the loader does
//!   not make them.
//! - Norms, sinks, hyper-connection mixers and the router bias are F32 (BF16 widened
//!   exactly); `wo_a` is `attn_output_a` `[n_head · head / groups, o_lora, groups]`.
//! - The Engram tables (`layers.{l}.engram.embed`) keep their bytes but not their layout:
//!   where a shard ships FP8 (E4M3 rows of `engram_head_dim` with an E8M0 scale per 32),
//!   `blk.{l}.engram_embd.weight` is the E4M3 rows as `I8` and `blk.{l}.engram_embd.scale` the
//!   scale bytes, both direct file ranges; where the NVFP4 build ships them MXFP4 (E2M1 codes
//!   two a byte with an E8M0 per 32), [`engram_table`] repacks them into ggml `MXFP4`, whose
//!   interleaved layout carries the scales, so no scale tensor follows. Either way the rows are
//!   read row by row ([`crate::model::deepseek41::engram`]).
//! - The Engram hash parameters, which the checkpoint does not ship, are made from its config
//!   and tokenizer as `engram.py` makes them ([`hash`]): `engram_token_map`, `engram_primes`,
//!   `engram_offsets` and `engram_multipliers`, as the released GGUFs hold them.
//!
//! Not loaded: the MTP / DSpark layers (`mtp.*`), the vision tower and its aligner
//! (`vision.*`, `aligner.*`, `image_*`) and the router's vision bias (`ffn.gate.bias_vl`).

pub mod hash;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use serde_json::Value as Json;

use super::qwen35::text_config;
use super::{Builder, ggml_shape, num_f, num_u};
use crate::ggml::{ffi, types};
use crate::gguf::{Compute, FileRange, Mxfp4Table, Recipe, Value};
use crate::model::fp8::{e4m3_to_f32, e8m0_to_f32};
use crate::safetensors::Dtype;

const ARCH: &str = "deepseek41";

/// Elements per E8M0 scale along a row (and rows per dense block).
const BLOCK: u64 = 32;

/// The config's `key` as a list of integers.
fn ints(tc: &Json, key: &str) -> Result<Vec<u64>, String> {
    tc.get(key)
        .and_then(Json::as_array)
        .ok_or_else(|| format!("config.json: missing `{key}`"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| format!("config.json: `{key}` holds {v}"))
        })
        .collect()
}

fn i32s(v: &[u64]) -> Value {
    Value::Array(v.iter().map(|&x| Value::I32(x as i32)).collect())
}

/// What a `rope_scaling` block asks of the attention, as `transformers` computes it: the declared
/// `attention_factor`, else `mscale(factor, mscale) / mscale(factor, mscale_all_dim)` with both
/// mscales defaulting to 1 (so a plain YaRN block asks for nothing). `factor` is the extension
/// factor, and 1 leaves the rotation unscaled.
fn attention_factor(rs: &Json, factor: f64) -> f64 {
    let mscale = |m: f64| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * m * factor.ln() + 1.0
        }
    };
    if let Some(a) = rs.get("attention_factor").and_then(Json::as_f64) {
        return a;
    }
    let m = rs.get("mscale").and_then(Json::as_f64).unwrap_or(1.0);
    let all = rs
        .get("mscale_all_dim")
        .and_then(Json::as_f64)
        .unwrap_or(1.0);
    mscale(m) / mscale(all)
}

pub(super) fn build(b: &mut Builder, config: &Json) -> Result<(), String> {
    let tc = text_config(config);
    let n_layer = num_u(tc, "num_hidden_layers")?;
    let n_embd = num_u(tc, "hidden_size")?;
    let n_head = num_u(tc, "num_attention_heads")?;
    let head = num_u(tc, "head_dim")?;
    let n_expert = num_u(tc, "n_routed_experts")?;
    let ff = num_u(tc, "moe_intermediate_size")?;
    let o_groups = num_u(tc, "o_groups")?;
    let o_lora = num_u(tc, "o_lora_rank")?;
    let scoring = tc
        .get("scoring_func")
        .and_then(Json::as_str)
        .unwrap_or("sqrtsoftplus");
    if scoring != "sqrtsoftplus" {
        return Err(format!(
            "scoring_func `{scoring}`: only DeepSeek-V4.1's sqrtsoftplus router is supported"
        ));
    }
    let prefix = if b.has("model.embed.weight") {
        "model."
    } else {
        ""
    };

    // Metadata, as the released GGUFs have it.
    let u = |v: u64| Value::U32(v as u32);
    let f = |v: f64| Value::F32(v as f32);
    let k = |s: &str| format!("{ARCH}.{s}");
    b.set("general.architecture", Value::String(ARCH.into()))?;
    b.set(&k("block_count"), u(n_layer))?;
    b.set(
        &k("context_length"),
        u(num_u(tc, "max_position_embeddings")?),
    )?;
    b.set(&k("embedding_length"), u(n_embd))?;
    b.set(&k("attention.head_count"), u(n_head))?;
    b.set(
        &k("attention.head_count_kv"),
        u(num_u(tc, "num_key_value_heads")?),
    )?;
    // `rope_parameters` is what current transformers writes and `rope_scaling` what older checkpoints
    // carry; the released DeepSeek GGUFs of every other arch here read the pair in that order, and
    // reading only the older name would run a YaRN checkpoint with plain RoPE at a million positions.
    if let Some(rs) = tc
        .get("rope_parameters")
        .or_else(|| tc.get("rope_scaling"))
        .filter(|r| !r.is_null())
    {
        let kind = rs
            .get("rope_type")
            .or_else(|| rs.get("type"))
            .and_then(Json::as_str)
            .unwrap_or_default();
        if kind != "yarn" {
            return Err(format!(
                "rope_scaling of type `{kind}`: only yarn is supported"
            ));
        }
        let factor = num_f(rs, "factor")?;
        // YaRN's ramp is only half of it: the reference scales the attention next to it, and the
        // rotation here carries the ramp and no scale, so a checkpoint asking for anything but 1.0
        // is refused rather than run with uncorrected attention logits.
        let attn = attention_factor(rs, factor);
        if (attn - 1.0).abs() > 1e-6 {
            return Err(format!(
                "rope_scaling with an attention factor of {attn}: only the unscaled YaRN ramp is \
                 supported"
            ));
        }
        b.set(&k("rope.scaling.type"), Value::String(kind.into()))?;
        b.set(&k("rope.scaling.factor"), f(factor))?;
        b.set(
            &k("rope.scaling.original_context_length"),
            u(num_u(rs, "original_max_position_embeddings")?),
        )?;
        b.set(
            &k("rope.scaling.yarn_beta_fast"),
            f(num_f(rs, "beta_fast")?),
        )?;
        b.set(
            &k("rope.scaling.yarn_beta_slow"),
            f(num_f(rs, "beta_slow")?),
        )?;
    }
    b.set(&k("rope.freq_base"), f(num_f(tc, "rope_theta")?))?;
    b.set(
        &k("attention.layer_norm_rms_epsilon"),
        f(num_f(tc, "rms_norm_eps")?),
    )?;
    b.set(&k("expert_count"), u(n_expert))?;
    b.set(
        &k("expert_used_count"),
        u(num_u(tc, "num_experts_per_tok")?),
    )?;
    b.set(&k("expert_gating_func"), u(4))?;
    b.set(&k("attention.key_length"), u(head))?;
    b.set(&k("attention.value_length"), u(head))?;
    b.set(
        &k("rope.dimension_count"),
        u(num_u(tc, "qk_rope_head_dim")?),
    )?;
    b.set(&k("attention.q_lora_rank"), u(num_u(tc, "q_lora_rank")?))?;
    b.set(
        &k("attention.sliding_window"),
        u(num_u(tc, "sliding_window")?),
    )?;
    b.set(&k("expert_feed_forward_length"), u(ff))?;
    b.set(&k("expert_shared_count"), u(num_u(tc, "n_shared_experts")?))?;
    b.set(
        &k("expert_weights_scale"),
        f(num_f(tc, "routed_scaling_factor")?),
    )?;
    b.set(
        &k("expert_weights_norm"),
        Value::Bool(
            tc.get("norm_topk_prob")
                .and_then(Json::as_bool)
                .unwrap_or(false),
        ),
    )?;
    let clamp = Value::Array(vec![f(num_f(tc, "swiglu_limit")?); n_layer as usize]);
    b.set(&k("swiglu_clamp_exp"), clamp.clone())?;
    b.set(&k("swiglu_clamp_shexp"), clamp)?;
    let idx_heads = num_u(tc, "index_n_heads")?;
    let idx_dim = num_u(tc, "index_head_dim")?;
    b.set(&k("attention.indexer.head_count"), u(idx_heads))?;
    b.set(&k("attention.indexer.key_length"), u(idx_dim))?;
    b.set(&k("attention.indexer.top_k"), u(num_u(tc, "index_topk")?))?;
    b.set(&k("attention.output_group_count"), u(o_groups))?;
    b.set(&k("attention.output_lora_rank"), u(o_lora))?;
    b.set(
        &k("attention.compress_ratios"),
        i32s(&ints(tc, "compress_ratios")?),
    )?;
    b.set(
        &k("attention.compress_rope_freq_base"),
        f(num_f(tc, "compress_rope_theta")?),
    )?;
    b.set(&k("hyper_connection.count"), u(num_u(tc, "hc_mult")?))?;
    b.set(
        &k("hyper_connection.sinkhorn_iterations"),
        u(num_u(tc, "hc_sinkhorn_iters")?),
    )?;
    b.set(&k("hyper_connection.epsilon"), f(num_f(tc, "hc_eps")?))?;
    b.set(&k("hash_layer_count"), u(0))?;
    if tc.get("candidate_source_layer_id").is_some() {
        b.set(
            &k("attention.candidate_block_size"),
            u(num_u(tc, "candidate_block_size")?),
        )?;
        b.set(
            &k("attention.candidate_topk_blocks"),
            u(num_u(tc, "candidate_topk_blocks")?),
        )?;
        b.set(
            &k("attention.candidate_source_layer_id"),
            u(num_u(tc, "candidate_source_layer_id")?),
        )?;
    }
    for key in [
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "dspark_target_layer_ids",
    ] {
        if tc.get(key).is_some() {
            b.set(&k(key), i32s(&ints(tc, key)?))?;
        }
    }
    b.set(&k("expert_scoring_func"), Value::String(scoring.into()))?;

    let vocab_size = num_u(tc, "vocab_size")?;
    let dir = b.ckpt.dir().to_path_buf();
    super::vocab::gpt2(b, &dir, config, vocab_size, "joyai-llm")?;

    // Tensors.
    let s = |il: u64, t: &str| format!("{prefix}layers.{il}.{t}");
    let d = |il: u64, t: &str| format!("blk.{il}.{t}");
    linear(b, "token_embd.weight", &format!("{prefix}embed"), None)?;
    linear(b, "output.weight", &format!("{prefix}head"), None)?;
    f32_tensor(b, "output_norm.weight", &format!("{prefix}norm.weight"))?;
    let engram_layers = match tc.get("engram_layer_ids") {
        Some(_) => ints(tc, "engram_layer_ids")?,
        None => Vec::new(),
    };
    for il in 0..n_layer {
        let s = |t: &str| s(il, t);
        let d = |t: &str| d(il, t);
        f32_tensor(b, &d("attn_norm.weight"), &s("attn_norm.weight"))?;
        f32_tensor(b, &d("ffn_norm.weight"), &s("ffn_norm.weight"))?;
        linear(b, &d("attn_q_a.weight"), &s("attn.wq_a"), None)?;
        f32_tensor(b, &d("attn_q_a_norm.weight"), &s("attn.q_norm.weight"))?;
        linear(b, &d("attn_q_b.weight"), &s("attn.wq_b"), None)?;
        linear(b, &d("attn_kv.weight"), &s("attn.wkv"), None)?;
        f32_tensor(b, &d("attn_kv_a_norm.weight"), &s("attn.kv_norm.weight"))?;
        f32_tensor(b, &d("attn_sinks.weight"), &s("attn.attn_sink"))?;
        // `[groups · o_lora, n_head · head / groups]`: per group its `o_lora` rows.
        let o_a = vec![n_head * head / o_groups, o_lora, o_groups];
        linear(b, &d("attn_output_a.weight"), &s("attn.wo_a"), Some(o_a))?;
        linear(b, &d("attn_output_b.weight"), &s("attn.wo_b"), None)?;
        for which in ["attn", "ffn"] {
            for part in ["fn", "base", "scale"] {
                f32_tensor(
                    b,
                    &d(&format!("hc_{which}_{part}.weight")),
                    &s(&format!("hc_{which}_{part}")),
                )?;
            }
        }
        // Compression and the indexer, on the layers that have them.
        for (g, h) in [
            ("attn_compressor_kv", "attn.compressor.wkv"),
            ("attn_compressor_gate", "attn.compressor.wgate"),
            ("indexer.attn_k", "attn.indexer.wk"),
            ("indexer.attn_q_b", "attn.indexer.wq_b"),
            ("indexer.proj", "attn.indexer.weights_proj"),
        ] {
            if b.has(&s(&format!("{h}.weight"))) {
                linear(b, &d(&format!("{g}.weight")), &s(h), None)?;
            }
        }
        for (g, h) in [
            ("attn_compressor_norm", "attn.compressor.norm"),
            ("indexer.k_norm", "attn.indexer.k_norm"),
        ] {
            let src = s(&format!("{h}.weight"));
            if b.has(&src) {
                f32_tensor(b, &d(&format!("{g}.weight")), &src)?;
            }
        }
        // MoE: the router (as shipped), its selection bias, the routed and the shared experts.
        linear(b, &d("ffn_gate_inp.weight"), &s("ffn.gate"), None)?;
        f32_tensor(b, &d("exp_probs_b.bias"), &s("ffn.gate.bias"))?;
        for (g, h, shape) in [
            ("ffn_gate_exps", "w1", vec![n_embd, ff, n_expert]),
            ("ffn_up_exps", "w3", vec![n_embd, ff, n_expert]),
            ("ffn_down_exps", "w2", vec![ff, n_embd, n_expert]),
        ] {
            let srcs: Vec<String> = (0..n_expert)
                .map(|e| s(&format!("ffn.experts.{e}.{h}")))
                .collect();
            experts(b, &d(&format!("{g}.weight")), &srcs, shape)?;
        }
        for (g, h) in [
            ("ffn_gate_shexp", "w1"),
            ("ffn_up_shexp", "w3"),
            ("ffn_down_shexp", "w2"),
        ] {
            linear(
                b,
                &d(&format!("{g}.weight")),
                &s(&format!("ffn.shared_experts.{h}")),
                None,
            )?;
        }
        if engram_layers.contains(&il) {
            for (g, h) in [("engram_q", "q_weight"), ("engram_k", "k_weight")] {
                b.direct(&d(&format!("{g}.weight")), &s(&format!("engram.{h}")), None)?;
            }
            linear(b, &d("engram_wkv.weight"), &s("engram.wkv"), None)?;
            engram_table(b, il, &s("engram.embed"))?;
        }
    }
    if !engram_layers.is_empty() {
        engram(b, tc, &engram_layers)?;
    }
    Ok(())
}

/// `name` is the source tensor `src` (F32, or BF16 / F16 widened exactly), its shape kept.
fn f32_tensor(b: &mut Builder, name: &str, src: &str) -> Result<(), String> {
    let (_, t) = b.source(src)?;
    let shape = ggml_shape(&t.shape);
    if t.dtype == Dtype::F32 {
        return b.direct(name, src, Some(shape));
    }
    b.computed_f32(name, src, shape, |x| x)
}

/// The dense weight `<base>.weight` as `name` (ggml `shape`, default its own): BF16 / F16 /
/// F32 as shipped, or FP8 E4M3 with 32 × 32 E8M0 block scales dequantized to BF16
/// ([`dequant_dense_fp8`]).
fn linear(b: &mut Builder, name: &str, base: &str, shape: Option<Vec<u64>>) -> Result<(), String> {
    let src = format!("{base}.weight");
    let (_, t) = b.source(&src)?;
    if t.dtype != Dtype::F8E4M3 {
        return b.direct(name, &src, shape);
    }
    let [m, k] = t.shape[..] else {
        return Err(format!("`{src}`: FP8 weight of shape {:?}", t.shape));
    };
    let scale = format!("{base}.scale");
    let (_, st) = b.source(&scale)?;
    let blocks = [m.div_ceil(BLOCK as usize), k.div_ceil(BLOCK as usize)];
    if st.dtype != Dtype::F8E8M0 || st.shape != blocks {
        return Err(format!(
            "`{scale}`: {} {:?}, expected F8_E8M0 {blocks:?} (32 x 32 blocks)",
            st.dtype.name(),
            st.shape
        ));
    }
    let shape = shape.unwrap_or(vec![k as u64, m as u64]);
    if shape.iter().product::<u64>() != (m * k) as u64 {
        return Err(format!(
            "`{src}`: shape {shape:?} does not match {:?}",
            t.shape
        ));
    }
    let ckpt = b.ckpt.clone();
    let compute: Compute = Arc::new(move || {
        let w = ckpt.data(&src).map_err(|e| e.to_string())?;
        let s = ckpt.data(&scale).map_err(|e| e.to_string())?;
        if w.len() != m * k || s.len() != blocks[0] * blocks[1] {
            return Err(format!(
                "`{src}`: {} weight / {} scale bytes for {m} x {k}",
                w.len(),
                s.len()
            ));
        }
        Ok(dequant_dense_fp8(&w, &s, m, k))
    });
    b.push(name, types::BF16, shape, 0, 0);
    b.recipes
        .insert(name.to_string(), Recipe::Computed(compute));
    Ok(())
}

/// An FP8 E4M3 weight `w` (`m` rows of `k` values, row-major) with one E8M0 scale byte per
/// 32 × 32 block (`s`, `ceil(m / 32)` rows of `ceil(k / 32)`, row-major) as BF16 bytes: the
/// value `w[i][j] * 2^(s[i / 32][j / 32] - 127)`. Exact rather than requantized — an E4M3 value
/// carries at most 4 significant bits and the scale is a power of two, so every product is a
/// BF16 value — which is what lets the checkpoint's dense matrices reach the BF16 matmuls.
/// Rows go out on a few threads ([`super::nvfp4::par_items`]): the whole set is ~6.6 GB of
/// codes, ~13 GB of BF16.
pub fn dequant_dense_fp8(w: &[u8], s: &[u8], m: usize, k: usize) -> Vec<u8> {
    let lut: [f32; 256] = std::array::from_fn(|b| e4m3_to_f32(b as u8));
    let kb = k.div_ceil(BLOCK as usize);
    let (block, scales) = (BLOCK as usize, s);
    let mut out = vec![0u8; m * k * 2];
    let put = |i: usize, row: &mut [u8]| -> Result<(), String> {
        let src = &w[i * k..][..k];
        let sb = &scales[i / block * kb..][..kb];
        for (j, v) in src.iter().enumerate() {
            let v = lut[*v as usize] * e8m0_to_f32(sb[j / block]);
            row[2 * j..][..2].copy_from_slice(&super::nvfp4::f32_to_bf16(v).to_le_bytes());
        }
        Ok(())
    };
    super::nvfp4::par_items(&mut out, k * 2, &put).expect("a row is one item");
    out
}

/// One FP4 expert matrix (`rows` × `k`: `w` the E2M1 codes, two a byte along the row, the even
/// element in the low nibble; `s` one E8M0 scale per 32 elements) as ggml `MXFP4` rows. The
/// same values: ggml's E2M1 table is doubled and its scale halved.
pub fn repack_mxfp4(w: &[u8], s: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let nb = k / 32;
    let mut out = Vec::with_capacity(rows * nb * 17);
    for r in 0..rows {
        for i in 0..nb {
            let src = &w[r * k / 2 + i * 16..][..16];
            let code = |e: usize| (src[e / 2] >> (4 * (e % 2))) & 0x0f;
            out.push(s[r * nb + i]);
            out.extend((0..16).map(|j| code(j) | code(j + 16) << 4));
        }
    }
    out
}

/// One NVFP4 32-block's two equal E4M3 sub-scale bytes (`s16`), folded with the per-tensor
/// F32 `scale2` into the E8M0 byte of an MXFP4 32-block: `2^(exp(s16) + exp(scale2))`. `None`
/// when the fold is not exact (bytes unequal, not a power of two, negative, or outside the
/// E8M0 window): the loader treats that as a hard error, never a requantization.
pub fn nvfp4_scale_to_e8m0(s16: [u8; 2], scale2: f32) -> Option<u8> {
    if s16[0] != s16[1] {
        return None;
    }
    let b = s16[0];
    if b & 0x80 != 0 || b & 0x7f == 0x7f {
        return None;
    }
    let (e, m) = (((b >> 3) & 0xf) as i32, b & 7);
    let sexp = if e == 0 {
        match m {
            1 => -9,
            2 => -8,
            4 => -7,
            _ => return None,
        }
    } else if m == 0 {
        e - 7
    } else {
        return None;
    };
    if !scale2.is_finite() || scale2 <= 0.0 || scale2.to_bits() & 0x007f_ffff != 0 {
        return None;
    }
    let comb = sexp + (scale2.to_bits() >> 23) as i32 - 127;
    if comb < -126 || comb > 127 {
        return None;
    }
    Some((comb + 127) as u8)
}

/// An NVFP4 tensor (`w` U8 codes `[rows, k/2]`, `s` E4M3 sub-scales `[rows, k/16]`, per-tensor
/// F32 `scale2`) folded into the MXFP4 layout [`repack_mxfp4`] emits. Every 32-block must fold
/// through [`nvfp4_scale_to_e8m0`] exactly; the first that does not is a hard error, never a
/// requantization.
pub fn fold_nvfp4(
    w: &[u8],
    s: &[u8],
    scale2: f32,
    rows: usize,
    k: usize,
) -> Result<Vec<u8>, String> {
    let nb = k / 32;
    let mut out = Vec::with_capacity(rows * nb * 17);
    for r in 0..rows {
        for i in 0..nb {
            let pair = [s[r * k / 16 + 2 * i], s[r * k / 16 + 2 * i + 1]];
            let Some(sc) = nvfp4_scale_to_e8m0(pair, scale2) else {
                return Err(format!(
                    "NVFP4 32-block {r}:{i} scales {:02x}/{:02x} x {scale2} do not fold exactly \
                     to an E8M0 — outside the audited lossless case",
                    pair[0], pair[1]
                ));
            };
            let src16 = &w[r * k / 2 + i * 16..][..16];
            let code = |e: usize| (src16[e / 2] >> (4 * (e % 2))) & 0x0f;
            out.push(sc);
            out.extend((0..16).map(|j| code(j) | code(j + 16) << 4));
        }
    }
    Ok(out)
}

/// The routed experts `srcs` (`<src>.weight`, in expert order) stacked as `name` (ggml
/// `shape`): FP4 with E8M0 scales repacked into `MXFP4`, NVFP4 stacked as the NVFP4 the expert
/// op takes, BF16 / F16 / F32 as shipped.
fn experts(b: &mut Builder, name: &str, srcs: &[String], shape: Vec<u64>) -> Result<(), String> {
    let weights: Vec<String> = srcs.iter().map(|s| format!("{s}.weight")).collect();
    let (_, t) = b.source(&weights[0])?;
    match t.dtype {
        Dtype::I8 => {}
        Dtype::F8E4M3 => {
            return Err(format!(
                "`{}`: FP8 routed experts (a re-converted checkpoint) are not supported; the \
                 released FP4 ones are",
                weights[0]
            ));
        }
        // NVFP4: U8 codes next to a `<src>.weight_scale` E4M3 grid (ModelOpt naming).
        Dtype::U8 if b.has(&format!("{}.weight_scale", srcs[0])) => {}
        _ => return b.stack(name, &weights, shape),
    }
    let (k, rows) = (shape[0] as usize, shape[1] as usize);
    if !k.is_multiple_of(32) {
        return Err(format!("`{name}`: rows of {k}, not a multiple of 32"));
    }
    let nvfp4 = t.dtype == Dtype::U8;
    if nvfp4 && !k.is_multiple_of(64) {
        return Err(format!("`{name}`: NVFP4 rows of {k}, not a multiple of 64"));
    }
    if nvfp4 {
        // A W4A16 stack: check the shapes its direct file ranges take up front, and
        // `input_scale` = 1 (a W4A4 stack is outside this path).
        for src in srcs {
            let (_, w) = b.source(&format!("{src}.weight"))?;
            let (_, sc) = b.source(&format!("{src}.weight_scale"))?;
            let (_, g2) = b.source(&format!("{src}.weight_scale_2"))?;
            let (_, ins) = b.source(&format!("{src}.input_scale"))?;
            if w.dtype != Dtype::U8
                || w.shape != [rows, k / 2]
                || sc.dtype != Dtype::F8E4M3
                || sc.shape != [rows, k / 16]
                || g2.dtype != Dtype::F32
                || !g2.shape.is_empty()
                || ins.dtype != Dtype::F32
                || !ins.shape.is_empty()
            {
                return Err(format!(
                    "`{src}`: NVFP4 weight {} {:?} / scale {} {:?} for {rows} x {k}",
                    w.dtype.name(),
                    w.shape,
                    sc.dtype.name(),
                    sc.shape
                ));
            }
            let ckpt = &b.ckpt;
            let raw = ckpt
                .data(&format!("{src}.input_scale"))
                .map_err(|e| e.to_string())?;
            if f32::from_le_bytes(raw[..4].try_into().unwrap()) != 1.0 {
                return Err(format!("`{src}.input_scale` is not 1.0 (a W4A4 stack)"));
            }
        }
        // The same stack the released Flash-Next GGUFs ship and the CUDA expert op takes
        // ([`super::nemotron_h::stack_nvfp4`]): codes repacked into ggml's NVFP4 blocks and,
        // `weight_scale_2` being 2^-13 rather than 1, the per-expert scalars as the F32
        // `<w>.scale` its fused pool is built from. Folding to MXFP4 would be exact here too
        // ([`nvfp4_scale_to_e8m0]), but no expert op reads MXFP4 ([`crate::model::moe_ffn`]).
        return super::nemotron_h::stack_nvfp4(b, name, &weights, shape);
    }
    for src in srcs {
        let (_, w) = b.source(&format!("{src}.weight"))?;
        let (_, sc) = b.source(&format!("{src}.scale"))?;
        if w.dtype != Dtype::I8
            || w.shape != [rows, k / 2]
            || sc.dtype != Dtype::F8E8M0
            || sc.shape != [rows, k / 32]
        {
            return Err(format!(
                "`{src}`: FP4 weight {} {:?} / scale {} {:?} for {rows} x {k}",
                w.dtype.name(),
                w.shape,
                sc.dtype.name(),
                sc.shape
            ));
        }
    }
    let ckpt = b.ckpt.clone();
    let srcs = srcs.to_vec();
    let compute: Compute = Arc::new(move || {
        let mut out = Vec::with_capacity(srcs.len() * rows * k / 32 * 17);
        for src in &srcs {
            let w = ckpt
                .data(&format!("{src}.weight"))
                .map_err(|e| e.to_string())?;
            let s = ckpt
                .data(&format!("{src}.scale"))
                .map_err(|e| e.to_string())?;
            out.extend(repack_mxfp4(w, s, rows, k));
        }
        Ok(out)
    });
    b.push(name, types::MXFP4, shape, 0, 0);
    b.recipes
        .insert(name.to_string(), Recipe::Computed(compute));
    Ok(())
}

/// Layer `il`'s Engram table `<base>.weight` (+ `<base>.scale` for FP8) as file ranges.
fn engram_table(b: &mut Builder, il: u64, base: &str) -> Result<(), String> {
    let name = format!("blk.{il}.engram_embd.weight");
    let src = format!("{base}.weight");
    let (file, t) = b.source(&src)?;
    if t.dtype == Dtype::U8 {
        // MXFP4 as the NVFP4 build ships it: E2M1 codes two a row byte, one E8M0 per 32.
        // Repacked into ggml's interleaved layout, which carries its scales, so no scale
        // tensor follows.
        let scale = format!("{base}.scale");
        let [rows, half] = t.shape[..] else {
            return Err(format!("`{src}`: shape {:?}", t.shape));
        };
        let dim = half * 2;
        let (sfile, st) = b.source(&scale)?;
        if dim % 64 != 0 || st.dtype != Dtype::F8E8M0 || st.shape != [rows, dim / 32] {
            return Err(format!(
                "`{src}`: MXFP4 codes {} {:?} / scale {} {:?}, expected U8 [{rows}, {}] with \
                 F8_E8M0 [{rows}, {}]",
                t.dtype.name(),
                t.shape,
                st.dtype.name(),
                st.shape,
                dim / 2,
                dim / 32
            ));
        }
        let ckpt = b.ckpt.clone();
        let (wsrc, ssrc) = (src.clone(), scale.clone());
        let compute: Compute = Arc::new(move || {
            let w = ckpt.data(&wsrc).map_err(|e| e.to_string())?;
            let s = ckpt.data(&ssrc).map_err(|e| e.to_string())?;
            Ok(repack_mxfp4(w, s, rows, dim))
        });
        b.push(&name, types::MXFP4, vec![dim as u64, rows as u64], 0, 0);
        b.recipes.insert(name.clone(), Recipe::Computed(compute));
        // Record the row sources so a positioned read of whole rows (the pre-load check) takes
        // the checkpoint's own ranges and repacks those rows, not the full table per read.
        b.mxfp4.insert(
            name,
            Mxfp4Table {
                codes: FileRange {
                    file,
                    offset: t.data_range.start as u64,
                    len: t.data_range.len() as u64,
                },
                scales: FileRange {
                    file: sfile,
                    offset: st.data_range.start as u64,
                    len: st.data_range.len() as u64,
                },
                dim,
            },
        );
        return Ok(());
    }
    if t.dtype != Dtype::F8E4M3 {
        return b.direct(&name, &src, None);
    }
    let [rows, dim] = t.shape[..] else {
        return Err(format!("`{src}`: shape {:?}", t.shape));
    };
    let scale = format!("{base}.scale");
    let (sfile, st) = b.source(&scale)?;
    if st.dtype != Dtype::F8E8M0 || st.shape != [rows, dim.div_ceil(BLOCK as usize)] {
        return Err(format!(
            "`{scale}`: {} {:?}, expected F8_E8M0 [{rows}, {}]",
            st.dtype.name(),
            st.shape,
            dim.div_ceil(BLOCK as usize)
        ));
    }
    let (rows, dim) = (rows as u64, dim as u64);
    b.push(
        &name,
        types::I8,
        vec![dim, rows],
        file,
        t.data_range.start as u64,
    );
    b.push(
        &format!("blk.{il}.engram_embd.scale"),
        types::I8,
        vec![dim.div_ceil(BLOCK), rows],
        sfile,
        st.data_range.start as u64,
    );
    Ok(())
}

/// `name` (`ty`, ggml `shape`) is `bytes`.
fn constant(b: &mut Builder, name: &str, ty: ffi::ggml_type, shape: Vec<u64>, bytes: Vec<u8>) {
    b.push(name, ty, shape, 0, 0);
    b.recipes.insert(
        name.to_string(),
        Recipe::Computed(Arc::new(move || Ok(bytes.clone()))),
    );
}

/// The Engram metadata and hash parameters (see the module docs).
fn engram(b: &mut Builder, tc: &Json, layers: &[u64]) -> Result<(), String> {
    let k = |s: &str| format!("{ARCH}.{s}");
    let u = |v: u64| Value::U32(v as u32);
    let layout = hash::Layout {
        layers: layers.to_vec(),
        max_ngram: num_u(tc, "engram_max_ngram_size")? as usize,
        heads: num_u(tc, "engram_n_heads")? as usize,
        vocab: num_u(tc, "engram_vocab_size")?,
    };
    if layout.max_ngram < 2 || layout.heads == 0 {
        return Err(format!("Engram of {layout:?}"));
    }
    let primes = hash::primes(&layout);
    let rows: Vec<u64> = primes.iter().map(|p| p.iter().sum()).collect();
    if let Some(want) = tc.get("engram_num_embeddings") {
        let want = ints(tc, "engram_num_embeddings").map_err(|e| format!("{e} ({want})"))?;
        if want != rows {
            return Err(format!(
                "engram_num_embeddings {want:?}, but the hash buckets add up to {rows:?}"
            ));
        }
    }
    for (&l, &n) in layers.iter().zip(&rows) {
        let name = format!("blk.{l}.engram_embd.weight");
        let got = b
            .tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.shape[1]);
        if got != Some(n) {
            return Err(format!("`{name}`: {got:?} rows, the hash buckets {n}"));
        }
    }
    let dir = b.ckpt.dir().to_path_buf();
    let text = std::fs::read_to_string(dir.join("tokenizer.json"))
        .map_err(|e| format!("tokenizer.json (the Engram token map): {e}"))?;
    let tok: Json = serde_json::from_str(&text).map_err(|e| format!("tokenizer.json: {e}"))?;
    let (map, compressed) = hash::token_map(&tok)?;
    let want = num_u(tc, "engram_compressed_vocab_size")?;
    if compressed as u64 != want {
        return Err(format!(
            "the Engram token map has {compressed} ids, engram_compressed_vocab_size is {want}: \
             the hash multipliers would differ"
        ));
    }
    let mult = hash::multipliers(&layout, compressed as u64)?;
    let offsets = hash::offsets(&primes);

    b.set(&k("engram.present"), Value::Bool(true))?;
    b.set(&k("engram.layer_ids"), i32s(layers))?;
    b.set(&k("engram.num_embeddings"), i32s(&rows))?;
    b.set(&k("engram_head_dim"), u(num_u(tc, "engram_head_dim")?))?;
    b.set(&k("engram_n_heads"), u(layout.heads as u64))?;
    b.set(&k("engram_max_ngram_size"), u(layout.max_ngram as u64))?;
    b.set(&k("engram_vocab_size"), u(layout.vocab))?;
    b.set(&k("engram_compressed_vocab_size"), u(want))?;
    b.set(
        &k("engram_pad_token_id"),
        u(num_u(tc, "engram_pad_token_id")?),
    )?;

    let nl = layers.len() as u64;
    let cols = ((layout.max_ngram - 1) * layout.heads) as u64;
    let i64_bytes = |v: Vec<Vec<u64>>| -> Vec<u8> {
        v.concat()
            .iter()
            .flat_map(|&x| (x as i64).to_le_bytes())
            .collect()
    };
    constant(
        b,
        "engram_token_map.weight",
        types::I32,
        vec![map.len() as u64],
        map.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    constant(
        b,
        "engram_primes.weight",
        types::I64,
        vec![cols, nl],
        i64_bytes(primes),
    );
    constant(
        b,
        "engram_offsets.weight",
        types::I64,
        vec![cols, nl],
        i64_bytes(offsets),
    );
    let mult: Vec<u8> = mult.concat().iter().flat_map(|v| v.to_le_bytes()).collect();
    constant(
        b,
        "engram_multipliers.weight",
        types::I64,
        vec![layout.max_ngram as u64, nl],
        mult,
    );
    Ok(())
}
