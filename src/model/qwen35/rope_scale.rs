//! The RoPE scaling a Qwen-family GGUF can declare and this rope path cannot honour.
//!
//! The core feeds the shared multi-section rope op the trivial shape (`freq_scale` 1,
//! `ext_factor` 0, `attn_factor` 1, `core::Model::rope`), and the fused
//! `norm_rope` and `kv_append` kernels accept exactly that shape
//! (`core::norm_rope::Rope::fits`). Nothing reads a declared ramp, so a checkpoint that
//! was trained at a shorter window would load at native frequencies and wrap every position
//! past it in silence. Honouring one is plumbing, not a kernel: the vendored ggml rope op
//! already computes the YaRN ramp from those same parameters, and a non-trivial shape makes
//! the fused paths step aside on their own. Until that plumbing lands, refuse. Half a YaRN is
//! a wrong answer.
//!
//! The survey and the ordered cut are `docs/ac922-yarn-context-extension.md`. The same
//! discipline is `model/glm_dsa.rs` refusing scaled rope; `model/deepseek41.rs` instead
//! honours yarn because its own rope op carries the ramp.

use crate::gguf::GgufFile;

/// What a `rope.scaling` declaration costs us, when we cannot honour it. `None` is no
/// declaration, a `type` of `none`, or a factor of exactly 1: all three ask for native
/// frequencies, which is what the rope path gives them.
pub(crate) fn declared(
    rope_type: Option<&str>,
    factor: Option<f64>,
    log_multiplier: Option<f64>,
) -> Option<String> {
    if let Some(kind) = rope_type.filter(|kind| !kind.is_empty() && *kind != "none") {
        return Some(format!("`rope.scaling.type` {kind}"));
    }
    // The legacy spelling: a YaRN checkpoint that predates `rope.scaling.type` names only this.
    if log_multiplier.is_some() {
        return Some("`rope.scaling.yarn_log_multiplier`".to_string());
    }
    // A factor above 1 is the extension itself; llama.cpp leaves it out of a native file.
    match factor {
        Some(f) if f > 1.0 => Some(format!("`rope.scaling.factor` {f}")),
        _ => None,
    }
}

/// The declaration a file carries under the metadata prefix `key`, if it is one we cannot honour.
pub(crate) fn in_file(g: &GgufFile, key: impl Fn(&str) -> String) -> Option<String> {
    // `get_str` owns its answer: the file's value borrow cannot outlive the lookup.
    let kind = g.get_str(&key("rope.scaling.type"));
    let factor = g.get(&key("rope.scaling.factor")).and_then(|v| v.as_f64());
    let legacy = g
        .get(&key("rope.scaling.yarn_log_multiplier"))
        .and_then(|v| v.as_f64());
    declared(kind.as_deref(), factor, legacy)
}

#[cfg(test)]
mod tests;
