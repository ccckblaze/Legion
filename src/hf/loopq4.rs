//! The `Looped-Qwen4-35B-A3B` sidecar (`sliderforthewin/Looped-Qwen4-35B-A3B`) as metadata and
//! weights of a looped `qwen4_moe` / `qwen4_exp` checkpoint: the prelude and coda run once, the
//! core runs `T` times, and every pass after the first enters through a four-stream
//! `HCWorkspaceEntry` and passes four `GroupedCrossPassMixer`s (`hf::loopq4::apply`, and the
//! graph side in [`crate::model::qwen4::loop`]).
//!
//! What the adapter does to the synthetic GGUF, and why:
//! - **slots**: the core's layers are numbered again past the backbone (`block_count` becomes
//!   `core_end + (T-1) x core_len + (n_layer - core_end)`), and every tensor of a core layer is
//!   registered a second and third time under its slot's name. A slot's weights, KV cache and
//!   states then live on its own stage's GPU like any other layer's, which is what
//!   [`crate::engine::lm::Layout`] assumes; the extra passes' caches are separate too, as the
//!   reference runtimes make them. `il % full_attention_interval` is invariant under the slot
//!   numbering (`core_end` and `core_start` are both multiples of it), so every layer-type rule
//!   of the engine reads the same answer for a slot as for its physical layer.
//! - **the sidecar's own weights**, folded and placed where the slot that reads them lives:
//!   `blk.{slot}.loop_*`. The manifest's `*_tanh`/raw keys are folded at load (`tanh(gm)`,
//!   `tanh(gamma)`, `1 + tanh(dk - 1)`, `1 + w` for the norms), so the graph multiplies by what
//!   it reads, exactly as the vLLM reference does with its pre-folded checkpoint.
//! - **the low-rank matrices in F32, transposed to ggml order**: the bundle ships them as
//!   `entry_a_t` `[in, rank]` (MLX's Linear layout), ggml wants `[rank, in]` in memory, and the
//!   reference runs these products in F32 (`vllm_looped_qwen4_exp`: `.float().t().contiguous()`).
//!
//! Not carried over (rejected at load, not silently): the `layer_tap` mixer source (the bundle
//! at hand is `core_exit`), LoopCD (`loop_cd_omega` must be 0), the sidecar's LoRA deltas
//! (`strip_zero_loras`, none in this checkpoint), and `--spec mtp` (the head is numbered
//! `blk.{n_layer}`, which the slot numbering moves past).
//!
//! The fold runs on both model forms: [`apply`] builds it into a checkpoint's synthetic GGUF as
//! it is converted, and [`gguf`] applies the same three rewrites to a released GGUF after it is
//! opened (the AC922 line serves the NVFP4 pack as shards, and a 100 GB file is not rewritten).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;

use super::{Builder, num_u, to_f32};
use crate::ggml::{self, types};
use crate::gguf::{Compute, GgufFile, GgufWriter, Recipe, TensorInfo, Value};
use crate::safetensors::SafetensorsFile;

/// The manifest's name inside a bundle directory.
const MANIFEST: &str = "loop_adapter_mlx.json";
/// The weights' name inside a bundle directory.
const WEIGHTS: &str = "loop_adapter_mlx.safetensors";
/// The stream count and rank this adapter builds graphs for.
const MAX_RANK: usize = 1024;

/// One published loop bundle: its manifest, and its tensors as opened.
pub struct Bundle {
    /// The manifest's geometry, checked against the checkpoint's.
    pub core_start: usize,
    pub core_end: usize,
    /// Passes the checkpoint was trained for (`num_passes`); `apply` runs at most these.
    pub trained: usize,
    /// The physical layers a cross-pass mixer runs before (ascending).
    pub mixers: Vec<usize>,
    pub hc: usize,
    pub hidden: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    /// The reference's `s_hat` recipe: `true` rescales the carried state to the anchor's RMS
    /// (`rms_match`, what the `looped_qwen4_exp_v1` schema trains with); `false` multiplies the
    /// normed state by the anchor's RMS instead (`mul_ref_rms`, the `alesha_v3` schema). The
    /// graph branches on it ([`crate::model::qwen4::loopq4::Q4Loop::entry`]).
    pub rms_hat: bool,
    /// Whether the reference RMS-matches the delta it injects. Where it does, its gates run
    /// through a `tanh`; where it does not (v3), they multiply the raw low-rank product.
    pub match_delta: bool,
    /// The manifest's `sushi_compat`: the bundle stored the gates already folded, so the
    /// folding must not fold them a second time.
    pub pre_folded: bool,
    /// The coda's LoRA'd layers past `core_end` (`coda_lora_layers`; 0 with no coda adapters).
    pub coda_loras: usize,
    /// `1e-6`, the reference's eps for every norm and RMS match here.
    pub eps: f32,
    /// The manifest's `sha256`, for the boot line and the record of what ran.
    pub sha256: String,
    file: SafetensorsFile,
}

impl Bundle {
    /// Opens `dir` (a `sushi/` or `mlx/` bundle of the published repo) and reads its manifest.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mpath = dir.join(MANIFEST);
        let raw = std::fs::read(&mpath).map_err(|e| format!("{}: {e}", mpath.display()))?;
        let m: Json =
            serde_json::from_slice(&raw).map_err(|e| format!("{}: {e}", mpath.display()))?;
        let want = |k: &str, f: &dyn Fn(&Json) -> Option<u64>| -> Result<usize, String> {
            f(&m[k])
                .map(|v| v as usize)
                .ok_or_else(|| format!("{}: `{k}` is not a number", mpath.display()))
        };
        let format = m
            .get("format")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string();
        if !format.starts_with("mlx_serve_looped_qwen4") {
            return Err(format!(
                "{}: format `{format}` is not an mlx_serve_looped_qwen4 bundle",
                mpath.display()
            ));
        }
        let str_of = |k: &str| {
            m.get(k)
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string()
        };
        if str_of("mixer_source") != "core_exit" {
            return Err(format!(
                "{}: mixer_source `{}` is not supported (only `core_exit`)",
                mpath.display(),
                str_of("mixer_source")
            ));
        }
        // Both published flavours run here: the `rms_match` one the fixtures were built against,
        // and the `alesha_v3` one (`mul_ref_rms`, no RMS-matched delta, its gates raw), which is
        // what `Looped-Qwen3.8-Flash-Next` ships. They differ by one op each in the entry and the
        // mixer, and by whether a gate is stored folded, so both are recorded and branched on
        // rather than normalized to one another.
        let rms_hat = match str_of("s_hat_mode").as_str() {
            "rms_match" => true,
            "mul_ref_rms" => false,
            // The v1 schema predates the key and trains `rms_match` throughout; a published
            // exporter always writes it, so only a hand-cut manifest lands here.
            "" => true,
            other => {
                return Err(format!(
                    "{}: s_hat_mode `{other}` is neither `rms_match` nor `mul_ref_rms`",
                    mpath.display()
                ));
            }
        };
        let match_delta = m
            .get("delta_rms_match")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let pre_folded = m
            .get("sushi_compat")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let coda_loras = m
            .get("coda_lora_layers")
            .and_then(Json::as_u64)
            .unwrap_or(0) as usize;
        let omega = m.get("loop_cd_omega").and_then(Json::as_f64).unwrap_or(0.0);
        if omega != 0.0 {
            return Err(format!(
                "{}: loop_cd_omega {omega} is not supported (the reference's LoopCD is off at 0)",
                mpath.display()
            ));
        }
        let mixers: Vec<usize> = m
            .get("mixer_layers")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|v| v as usize))
                    .collect()
            })
            .unwrap_or_default();
        if mixers.is_empty() {
            return Err(format!("{}: mixer_layers is empty", mpath.display()));
        }
        let mut w = mixers.clone();
        w.dedup();
        if w != mixers {
            return Err(format!("{}: mixer_layers must ascend", mpath.display()));
        }
        let out = Self {
            core_start: want("core_start", &|v| v.as_u64())?,
            core_end: want("core_end", &|v| v.as_u64())?,
            trained: want("num_passes", &|v| v.as_u64())?,
            mixers,
            hc: want("hc_count", &|v| v.as_u64())?,
            hidden: want("hidden_size", &|v| v.as_u64())?,
            rms_hat,
            match_delta,
            pre_folded,
            coda_loras,
            entry_rank: m
                .get("entry_rank")
                .and_then(Json::as_u64)
                .map(|v| v as usize)
                .unwrap_or(128),
            mixer_rank: m
                .get("mixer_rank")
                .and_then(Json::as_u64)
                .map(|v| v as usize)
                .unwrap_or(128),
            eps: 1e-6,
            sha256: str_of("sha256"),
            file: SafetensorsFile::open(dir.join(WEIGHTS))
                .map_err(|e| format!("{}/loop_adapter_mlx.safetensors: {e}", dir.display()))?,
        };
        if !(2..=8).contains(&out.trained) {
            return Err(format!(
                "{}: num_passes {} is outside 2..8",
                mpath.display(),
                out.trained
            ));
        }
        for &r in [&out.entry_rank, &out.mixer_rank] {
            if r == 0 || r > MAX_RANK {
                return Err(format!(
                    "{}: a rank of {r} is not supported",
                    mpath.display()
                ));
            }
        }
        Ok(out)
    }

    /// One tensor of the bundle, widened to F32.
    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self
            .file
            .tensor(name)
            .ok_or_else(|| format!("the bundle has no `{name}`"))?;
        let bytes = self.file.data(name).map_err(|e| format!("`{name}`: {e}"))?;
        to_f32(&t.dtype, bytes)
            .ok_or_else(|| format!("`{name}`: dtype {} is not a float", t.dtype.name()))
    }

    /// `[rows, cols]` of the bundle read as `[cols, rows]` in memory (ggml's order for a
    /// weight whose inputs are the bundle's rows).
    fn transposed(&self, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
        let t = self
            .file
            .tensor(name)
            .ok_or_else(|| format!("the bundle has no `{name}`"))?;
        let [rows, cols] = t.shape[..] else {
            return Err(format!(
                "`{name}`: {} dimensions, 2 expected",
                t.shape.len()
            ));
        };
        let x = self.f32(name)?;
        let mut out = vec![0f32; x.len()];
        for (r, row) in x.chunks(cols).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                out[c * rows + r] = v;
            }
        }
        Ok((out, rows, cols))
    }

    /// A bundle matrix `[2h, cols]` whose rows are two feature blocks, as each block's ggml
    /// weight (`[h, cols]` in memory, one row per output). Splitting it lets the graph take the
    /// two products of the concatenated input as two GEMMs of half the rows, which is what the
    /// entry's `[ns | na]` input is: one GEMM would first need the concatenation itself.
    fn transposed_split(&self, name: &str) -> Result<(Vec<f32>, Vec<f32>, usize, usize), String> {
        let t = self
            .file
            .tensor(name)
            .ok_or_else(|| format!("the bundle has no `{name}`"))?;
        let [rows, cols] = t.shape[..] else {
            return Err(format!(
                "`{name}`: {} dimensions, 2 expected",
                t.shape.len()
            ));
        };
        if rows % 2 != 0 {
            return Err(format!("`{name}`: {rows} rows, an even number expected"));
        }
        let half = rows / 2;
        let x = self.f32(name)?;
        let mut a = vec![0f32; half * cols];
        let mut b = vec![0f32; half * cols];
        for (r, row) in x.chunks(cols).enumerate() {
            let (dst, c0) = if r < half {
                (&mut a, r)
            } else {
                (&mut b, r - half)
            };
            for (o, &v) in row.iter().enumerate() {
                dst[o * half + c0] = v;
            }
        }
        Ok((a, b, half, cols))
    }

    /// Every tensor name the bundle holds.
    pub(crate) fn keys(&self) -> Vec<String> {
        self.file.tensors().into_iter().map(|t| t.name).collect()
    }

    /// The rows of a `[hc, hidden]` vector tensor, flattened in stream order.
    fn flat(&self, name: &str, want: usize) -> Result<Vec<f32>, String> {
        let x = self.f32(name)?;
        if x.len() != want {
            return Err(format!("`{name}`: {} values, {want} expected", x.len()));
        }
        Ok(x)
    }
}

/// The slot numbering of `apply`: the layer slot physical layer `ip` runs in pass `pass`.
pub fn slot(core_end: usize, core_start: usize, pass: usize, ip: usize) -> usize {
    if pass == 0 {
        ip
    } else {
        core_end + (pass - 1) * (core_end - core_start) + (ip - core_start)
    }
}

/// The physical layer slot `il` runs, for `passes` passes over the core (`n_layer` the
/// backbone's own layer count, which caps the answer at the last layer).
pub fn phys(core_start: usize, core_end: usize, n_layer: usize, passes: usize, il: usize) -> usize {
    let len = core_end - core_start;
    let extra = core_end + (passes - 1) * len;
    let ip = if il < core_end {
        il
    } else if il < extra {
        core_start + (il - core_end) % len
    } else {
        core_end + (il - extra)
    };
    ip.min(n_layer.saturating_sub(1))
}

/// The bundle's contract against a backbone of `n_layer` layers at attention interval `interval`,
/// for `passes` passes: what [`apply`] and [`gguf`] both refuse on, and the slot arithmetic they
/// both use. Returns `(core length, layer slots, the coda's shift)`.
fn validate(
    n_layer: usize,
    interval: usize,
    bu: &Bundle,
    passes: usize,
) -> Result<(usize, usize, usize), String> {
    if interval == 0 {
        return Err("full_attention_interval is 0".into());
    }
    if passes < 2 || passes > bu.trained {
        return Err(format!(
            "loop depth {passes} needs the bundle's 2..{}",
            bu.trained
        ));
    }
    let (cs, ce) = (bu.core_start, bu.core_end);
    if !(1..n_layer).contains(&cs) || !(cs + 1..=n_layer).contains(&ce) {
        return Err(format!(
            "the bundle's core [{cs}, {ce}) does not fit {n_layer} layers"
        ));
    }
    if ce % interval != 0 || cs % interval != 0 {
        return Err(format!(
            "core_start {cs} and core_end {ce} must both be multiples of the \
             {interval}-layer attention interval, which is what keeps a slot's layer type equal \
             to its physical layer's"
        ));
    }
    for &m in &bu.mixers {
        if !(cs..ce).contains(&m) {
            return Err(format!("mixer layer {m} is outside the core [{cs}, {ce})"));
        }
    }
    let len = ce - cs;
    Ok((
        len,
        ce + (passes - 1) * len + (n_layer - ce),
        (passes - 1) * len,
    ))
}

/// Folds and registers the bundle for a depth of `passes`, and rewrites the layer-counting
/// metadata of `b` to the slot numbering. `interval` is the checkpoint's
/// `full_attention_interval`, `ratio` its indexer compress ratio (the per-layer arrays' shape).
pub(super) fn apply(
    b: &mut Builder,
    arch: &str,
    n_layer: usize,
    interval: usize,
    ratio: u64,
    bu: &Bundle,
    passes: usize,
) -> Result<(), String> {
    let key = |s: &str| format!("{arch}.{s}");
    let (cs, ce) = (bu.core_start, bu.core_end);
    let (_len, n_slots, shift) = validate(n_layer, interval, bu, passes)?;
    // The slots above `ce` belong to the loop: the coda runs the checkpoint's own `ce..n_layer`,
    // and the extra passes take `[ce, ce + (passes-1)*len)`. Those are the numbers the backbone's
    // tail was registered under, so the tail moves up first - descending, so no move lands on a
    // number a later move still has to read. Anything else numbered there (an MTP head at
    // `blk.{n_layer}`, which `check_config` refuses to run) rides up with it and falls outside
    // `block_count`, where the engine never looks at it.
    let mut tail = b.numbered_layers(ce);
    tail.sort_unstable();
    for &ip in tail.iter().rev() {
        b.move_layer(ip, ip + shift);
    }
    // The slots' weights: the core's layers, once more per extra pass. A slot's name must be
    // free, which is the check that catches a second file's numbering landing on the core
    // (`--spec mtp`'s head is `blk.{n_layer}`, and the looped slots run past it).
    for pass in 1..passes {
        for ip in cs..ce {
            let to = slot(ce, cs, pass, ip);
            let pt = format!("blk.{to}.");
            if b.tensors.iter().any(|t| t.name.starts_with(&pt)) {
                return Err(format!(
                    "slot {to} (layer {ip}, pass {pass}) is already named: a looped core owns \
                     the slots past layer {ce}, so nothing else may be numbered there"
                ));
            }
            b.replicate_layer(ip, to);
        }
    }
    // The sidecar, folded and placed at the slot that reads it.
    for f in folded(bu, passes, n_layer)? {
        constant(b, &f.name, f.shape, f.values);
    }
    // The LoRA siblings landed on real projections: a site name this architecture does not use
    // is a mapping bug, and silently no adapter is the worst way to find one.
    let n_adapters = check_loras(&b.tensors)?;
    // The layer-counting metadata, in slot numbers, and the boot line: one writer for both
    // routes, so a checkpoint's and a released GGUF's looped core cannot drift apart.
    {
        let mut set = |k: String, v: Value| b.set(&k, v);
        write_meta(
            &key,
            n_layer,
            n_slots,
            interval,
            Some(ratio),
            passes,
            bu,
            &mut set,
        )?;
    }
    report(n_layer, n_slots, passes, bu, n_adapters);
    Ok(())
}

/// The metadata a looped core rewrites, against any writer: `key` arch-prefixes a name (a
/// [`Builder`]'s and a [`GgufFile`]'s setters both take the full key), `set` writes it.
/// `ratio` is the indexer's compress ratio - `None` when the model carries no
/// `attention.compress_ratios` at all, since inventing one would give the graph a QSA pool it
/// never asked for. Both per-layer arrays follow the same rule as the weights: an entry is
/// what its slot's physical layer is (`is_recurrent` is a modulo of the slot, which the
/// numbering keeps).
fn write_meta(
    key: &dyn Fn(&str) -> String,
    n_layer: usize,
    n_slots: usize,
    interval: usize,
    ratio: Option<u64>,
    passes: usize,
    bu: &Bundle,
    set: &mut dyn FnMut(String, Value) -> Result<(), String>,
) -> Result<(), String> {
    let (cs, ce) = (bu.core_start, bu.core_end);
    set(key("block_count"), Value::U32(n_slots as u32))?;
    if let Some(ratio) = ratio {
        let ratios: Vec<Value> = (0..n_slots)
            .map(|il| {
                let ip = phys(cs, ce, n_layer, passes, il);
                let recurrent = (ip + 1) % interval != 0;
                Value::I32(if recurrent { 0 } else { ratio as i32 })
            })
            .collect();
        set(key("attention.compress_ratios"), Value::Array(ratios))?;
    }
    set(key("loop.core_start"), Value::U32(cs as u32))?;
    set(key("loop.core_end"), Value::U32(ce as u32))?;
    set(key("loop.passes"), Value::U32(passes as u32))?;
    set(key("loop.n_phys"), Value::U32(n_layer as u32))?;
    set(
        key("loop.mixers"),
        Value::Array(bu.mixers.iter().map(|&m| Value::U32(m as u32)).collect()),
    )?;
    set(
        key("loop.rank"),
        Value::U32(bu.mixer_rank.max(bu.entry_rank) as u32),
    )?;
    set(key("loop.entry_rank"), Value::U32(bu.entry_rank as u32))?;
    set(key("loop.hc"), Value::U32(bu.hc as u32))?;
    set(key("loop.hidden"), Value::U32(bu.hidden as u32))?;
    set(key("loop.eps"), Value::F32(bu.eps))?;
    set(key("loop.bundle"), Value::String(bu.sha256.clone()))?;
    // The algebra flavour, so the graph branches on what the bundle's manifest said rather than
    // on a schema guess (`Q4Loop::parse` reads both; absent means the v1 shape).
    set(key("loop.rms_hat"), Value::Bool(bu.rms_hat))?;
    set(key("loop.match_delta"), Value::Bool(bu.match_delta))?;
    Ok(())
}

/// What the load says about the core it built - the same line for both routes, because it is
/// what an arm's boot log is checked for.
fn report(n_layer: usize, n_slots: usize, passes: usize, bu: &Bundle, n_adapters: usize) {
    tracing::info!(
        "looped core: layers {n_layer} -> {n_slots} slots ({passes} x [{}, {}) passes {passes}), \
         mixers {:?}, rank {}/{}, {n_adapters} adapters, s_hat {}, delta {}{}, bundle {}",
        bu.core_start,
        bu.core_end,
        bu.mixers,
        bu.entry_rank,
        bu.mixer_rank,
        if bu.rms_hat {
            "rms_match"
        } else {
            "mul_ref_rms"
        },
        if bu.match_delta { "rms_match" } else { "raw" },
        if bu.pre_folded { " (pre-folded)" } else { "" },
        &bu.sha256[..12.min(bu.sha256.len())]
    );
}

/// One F32 tensor of the synthetic GGUF, made here rather than read from a shard.
fn constant(b: &mut Builder, name: &str, shape: Vec<u64>, values: Vec<f32>) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let compute: Compute = Arc::new(move || Ok(bytes.clone()));
    b.push(name, types::F32, shape, 0, 0);
    b.recipes
        .insert(name.to_string(), Recipe::Computed(compute));
}

/// The same fold for a **released GGUF** (`--model <pack>.gguf --loop <bundle>`), applied to the
/// opened file in memory. What it changes, and what it costs:
///
/// - the pack's **bytes do not move**: a slot above `core_end` is an index entry repeating a core
///   layer's `file_index`/`offset`/`size`, so a 100 GB shard set needs no second copy and no
///   rewrite (which is why this route exists at all - GGUF keeps its tensor infos ahead of the
///   data, so adding tensors to the *file* would shift every offset);
/// - the loader still gives each slot its own copy of the weights, as [`apply`] does for a
///   checkpoint, because that is what lets a slot's weights, KV and states live on one stage's
///   GPU ([`crate::engine::lm::Layout`]). An extra pass therefore costs the core's weight bytes
///   again in the resident sets, which is what an arm's expert budget has to be measured against;
/// - the sidecar arrives as F32 [`Recipe::Computed`] entries - the same bytes the checkpoint
///   route's [`constant`] hands the loader, and the same `folded()` computes them, so the two
///   routes cannot disagree about the algebra.
///
/// `depth == 0` runs the bundle's own passes, as `--loop-depth`'s default does. The GGUF's own
/// per-layer arrays are rewritten in slot numbers too: a file whose `attention.compress_ratios`
/// still counted 48 slots would have the graph index a 64-slot model past its end.
pub(crate) fn gguf(g: &GgufFile, dir: &Path, depth: usize) -> Result<GgufFile, String> {
    let bu = Bundle::open(dir)?;
    let arch = g
        .architecture()
        .ok_or_else(|| format!("{}: no general.architecture", g.path().display()))?;
    if arch != "qwen4exp" {
        return Err(format!(
            "architecture `{arch}`: a looped core is qwen4exp's, which is what the sidecar's \
             entry, mixers and LoRA sites are numbered against"
        ));
    }
    let key = |s: &str| format!("{arch}.{s}");
    let want = |k: &str| -> Result<u64, String> {
        g.get_u64(&key(k))
            .ok_or_else(|| format!("{}: no {}", g.path().display(), key(k)))
    };
    let n_layer = want("block_count")? as usize;
    // `check_config`'s contract, read out of the GGUF instead of the checkpoint's JSON.
    if want("embedding_length")? as usize != bu.hidden {
        return Err(format!(
            "the bundle is for hidden_size {}, this model has {}",
            bu.hidden,
            want("embedding_length")?
        ));
    }
    if want("hyper_connection.count")? as usize != bu.hc {
        return Err(format!(
            "the bundle is for hc_count {}, this model has {}",
            bu.hc,
            want("hyper_connection.count")?
        ));
    }
    if let Some(v) = g.get(&key("ple.layers")) {
        let inside = v
            .as_array()
            .ok_or_else(|| format!("`{}`: not an array", key("ple.layers")))?
            .iter()
            .filter_map(|p| p.as_u64())
            .any(|p| (bu.core_start as u64..bu.core_end as u64).contains(&p));
        if inside {
            return Err(format!(
                "the per-layer embedding runs inside the looped core [{}, {})",
                bu.core_start, bu.core_end
            ));
        }
    }
    let interval = want("full_attention_interval")? as usize;
    // The indexer's pool, as the graph reads it back out of the array the file ships. Where the
    // file has the array it must be renumbered, so a model with it but no nonzero entry (no QSA
    // pool) is refused here rather than silently rewritten to none.
    let ratios = g.get(&key("attention.compress_ratios"));
    let ratio = match ratios.as_ref() {
        None => None,
        Some(v) => Some(
            v.as_array()
                .ok_or_else(|| format!("`{}`: not an array", key("attention.compress_ratios")))?
                .iter()
                .filter_map(|r| r.as_u64())
                .find(|&r| r > 0)
                .ok_or_else(|| {
                    format!("`{}`: no compress ratio", key("attention.compress_ratios"))
                })?,
        ),
    };
    let passes = if depth == 0 { bu.trained } else { depth };
    let (_len, n_slots, shift) = validate(n_layer, interval, &bu, passes)?;
    let (cs, ce) = (bu.core_start, bu.core_end);

    // Metadata first, so the writer is untouched by the tensor walk below.
    let mut meta = GgufWriter::new();
    for (k, v) in g.metadata() {
        meta.set(&k, &v).map_err(|e| format!("{k}: {e}"))?;
    }
    {
        let mut set = |k: String, v: Value| meta.set(&k, &v).map(|_| ()).map_err(|e| e.to_string());
        write_meta(
            &key, n_layer, n_slots, interval, ratio, passes, &bu, &mut set,
        )?;
        // A file that counts its recurrent layers by slot needs the same renumbering; the graph
        // reads `compress_ratios` for the layer types, so this one is for whatever else does.
        if g.get(&key("attention.recurrent_layers")).is_some() {
            let flags: Vec<Value> = (0..n_slots)
                .map(|il| {
                    let ip = phys(cs, ce, n_layer, passes, il);
                    Value::Bool((ip + 1) % interval != 0)
                })
                .collect();
            set(key("attention.recurrent_layers"), Value::Array(flags))?;
        }
    }

    // The tensors: the backbone's tail moved up, the core's layers kept, the extra passes' slots
    // added as aliases, the sidecar added as computed F32.
    let layer_of = |n: &str| -> Option<(usize, usize)> {
        let rest = n.strip_prefix("blk.")?;
        let dot = rest.find('.')?;
        Some((rest[..dot].parse().ok()?, "blk.".len() + dot + 1))
    };
    let mut tensors: Vec<TensorInfo> = Vec::new();
    let mut recipes: HashMap<String, Recipe> = HashMap::new();
    let mut core: Vec<Vec<TensorInfo>> = vec![Vec::new(); ce - cs];
    for t in g.tensors() {
        let (name, aliased) = match layer_of(&t.name) {
            // The coda (and anything else above the core, an MTP head included) rides up; pass 0
            // keeps running the core under its own numbers, and is what the slots alias.
            Some((ip, at)) if ip >= ce => (format!("blk.{}.{}", ip + shift, &t.name[at..]), None),
            Some((ip, _)) if ip >= cs => (t.name.clone(), Some(ip)),
            _ => (t.name.clone(), None),
        };
        if let Some(r) = g.recipe(&t.name) {
            recipes.insert(name.clone(), r.clone());
        }
        if let Some(ip) = aliased {
            core[ip - cs].push(t.clone());
        }
        let mut s = t;
        s.name = name;
        tensors.push(s);
    }
    for pass in 1..passes {
        for (i, group) in core.iter().enumerate() {
            let ip = cs + i;
            let (pf, pt) = (
                format!("blk.{ip}."),
                format!("blk.{}.", slot(ce, cs, pass, ip)),
            );
            for t in group {
                let name = format!("{pt}{}", &t.name[pf.len()..]);
                if let Some(r) = g.recipe(&t.name) {
                    recipes.insert(name.clone(), r.clone());
                }
                let mut s = t.clone();
                s.name = name;
                tensors.push(s);
            }
        }
    }
    for f in folded(&bu, passes, n_layer)? {
        let mut shape = f.shape;
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
        let bytes: Vec<u8> = f.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let size = ggml::row_size(types::F32, shape[0] as usize) as u64
            * shape[1..].iter().product::<u64>();
        if size as usize != bytes.len() {
            return Err(format!(
                "`{}`: {} bytes, shape {shape:?} wants {size}",
                f.name,
                bytes.len()
            ));
        }
        let compute: Compute = Arc::new(move || Ok(bytes.clone()));
        recipes.insert(f.name.clone(), Recipe::Computed(compute));
        tensors.push(TensorInfo {
            name: f.name,
            ggml_type: types::F32,
            shape,
            file_index: 0,
            offset: 0,
            size,
        });
    }
    let n_adapters = check_loras(&tensors)?;
    let paths: Vec<std::path::PathBuf> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let mut out = GgufFile::synthetic(meta, g.path().to_path_buf(), paths, tensors, recipes)
        .map_err(|e| e.to_string())?;
    out.set_checkpoint(g.checkpoint());
    report(n_layer, n_slots, passes, &bu, n_adapters);
    Ok(out)
}

/// One folded sidecar tensor: its GGUF name, its ggml shape and its F32 values.
pub(crate) struct Folded {
    pub name: String,
    pub shape: Vec<u64>,
    pub values: Vec<f32>,
}

/// A bundle's `[hc, hidden]` vector, elementwise `f`, flat in stream order.
fn fold_vec(
    bu: &Bundle,
    name: &str,
    src: &str,
    flat: usize,
    f: impl Fn(f32) -> f32,
) -> Result<Folded, String> {
    let values: Vec<f32> = bu.flat(src, flat)?.into_iter().map(f).collect();
    Ok(Folded {
        name: name.to_string(),
        shape: vec![flat as u64],
        values,
    })
}

/// A bundle matrix, transposed into ggml order.
fn fold_matrix(bu: &Bundle, name: &str, src: &str) -> Result<Folded, String> {
    let (values, rows, cols) = bu.transposed(src)?;
    Ok(Folded {
        name: name.to_string(),
        shape: vec![rows as u64, cols as u64],
        values,
    })
}

/// A bundle matrix of two feature blocks, as the two ggml weights of the same rank.
fn fold_matrix_split(
    bu: &Bundle,
    name: &str,
    src: &str,
    out: &mut Vec<Folded>,
) -> Result<(), String> {
    let (a, b, half, cols) = bu.transposed_split(src)?;
    let shape = vec![half as u64, cols as u64];
    out.push(Folded {
        name: format!("{name}1"),
        shape: shape.clone(),
        values: a,
    });
    out.push(Folded {
        name: format!("{name}2"),
        shape,
        values: b,
    });
    Ok(())
}

/// The projection a bundle's LoRA site wraps: the sidecar names the reference's module (its
/// `GDN_LORA_SITES`, `QSA_LORA_SITES`, `SHARED_MLP_LORA_SITES` and the router's
/// `mlp.gate.lora_proj`), the checkpoint gives the same matrix the name on the left.
const LORA_SITES: &[(&str, &str)] = &[
    ("linear_attn.in_proj_qkv", "attn_qkv"),
    ("linear_attn.in_proj_z", "attn_gate"),
    ("linear_attn.in_proj_a", "ssm_alpha"),
    ("linear_attn.in_proj_b", "ssm_beta"),
    ("linear_attn.out_proj", "ssm_out"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
    ("mlp.gate.lora_proj", "ffn_gate_inp"),
];

/// The bundle's low-rank adapters, registered as the `.lora_a`/`.lora_b` siblings of the
/// projection each wraps (`blk.{slot}.{proj}.weight.lora_a`, `[in, rank]`, and `.lora_b`,
/// `[rank, out]`, both in ggml's order). [`crate::model::core::Model::mm`] adds `x @ A @ B` to a
/// projection that has them, which is what `HorizonLoRALinear.forward` computes: the same two
/// products, in the reference's order, over the same input.
///
/// Nothing else about the projection changes, so the quantization the checkpoint stored it in
/// stays: folding the pair into `attn_qkv.weight` instead would requantize a Q8_0 weight (these
/// targets are Q8_0 and BF16 here, BF16 only in the FP8 base the reference describes), and a
/// merged copy of a replicated slot would cost the VRAM the expert cache lives on.
///
/// `alpha / rank` and the per-pass gate are already folded into `b_eff_t` by the exporter, and
/// the pairs land where the reference switches them on: the core's on the extra passes' slots
/// only (its "Pass 0 (Frozen Stem)" runs the core with the adapters off, which is what leaves an
/// unlooped step bitwise alone), the coda's on the slots the coda runs (`coda_lora` is on for
/// every pass, so `apply`'s lift of the tail is what moves them up).
fn lora_folds(
    bu: &Bundle,
    passes: usize,
    n_layer: usize,
    read: &mut Vec<String>,
) -> Result<Vec<Folded>, String> {
    let keys = bu.keys();
    let (cs, ce) = (bu.core_start, bu.core_end);
    let shift = (passes - 1) * (ce - cs);
    // `(the bundle's prefix, the physical layer, the slot it runs in)` for every layer the graph
    // runs with adapters: each extra pass's core, then the coda's LoRA'd layers.
    let mut runs: Vec<(String, usize, usize)> = Vec::new();
    for pass in 1..passes {
        for ip in cs..ce {
            runs.push((format!("pass.{pass}."), ip, slot(ce, cs, pass, ip)));
        }
    }
    for lid in ce..ce + bu.coda_loras {
        // A bundle trained on more coda layers than this checkpoint has would number an adapter
        // past the last slot; the reference caps the same way (`coda_end = min(n_layers, ...)`).
        if lid >= n_layer {
            break;
        }
        runs.push(("coda.".to_string(), lid, lid + shift));
    }
    let mut out = Vec::new();
    for (pfx, lid, sl) in runs {
        for (site, proj) in LORA_SITES {
            let base = format!("{pfx}layers.{lid}.{site}");
            let (a, b) = (format!("{base}.a_t"), format!("{base}.b_eff_t"));
            let (have_a, have_b) = (keys.contains(&a), keys.contains(&b));
            if !have_a && !have_b {
                continue;
            }
            if !have_a || !have_b {
                return Err(format!("the bundle holds one half of `{base}`"));
            }
            read.push(a.clone());
            read.push(b.clone());
            out.push(fold_matrix(
                bu,
                &format!("blk.{sl}.{proj}.weight.lora_a"),
                &a,
            )?);
            out.push(fold_matrix(
                bu,
                &format!("blk.{sl}.{proj}.weight.lora_b"),
                &b,
            )?);
        }
    }
    Ok(out)
}

/// Every adapter the load registered landed on a projection the checkpoint has, with the shape
/// its pair multiplies to. A site name the architecture does not use is a mapping bug, and
/// silently no LoRA is the worst way to find it. Returns the count, for the boot line.
/// Every adapter pair in `tensors` lands on a projection that is in the same list, with the shape
/// its pair multiplies to. Takes the tensor list, not the builder, because the GGUF route checks
/// the file it just built.
fn check_loras(tensors: &[TensorInfo]) -> Result<usize, String> {
    let mut n = 0;
    for t in tensors {
        let Some(base) = t.name.strip_suffix(".lora_a") else {
            continue;
        };
        let [nin, nrank] = t.shape[..] else {
            return Err(format!(
                "`{}`: {} dimensions, 2 expected",
                t.name,
                t.shape.len()
            ));
        };
        let bname = format!("{base}.lora_b");
        let Some(tb) = tensors.iter().find(|x| x.name == bname) else {
            return Err(format!("`{}` has no `{bname}`", t.name));
        };
        let [brank, nout] = tb.shape[..] else {
            return Err(format!(
                "`{bname}`: {} dimensions, 2 expected",
                tb.shape.len()
            ));
        };
        if nrank != brank {
            return Err(format!(
                "`{}`: rank {nrank}, `{bname}`: rank {brank}",
                t.name
            ));
        }
        let Some(tw) = tensors.iter().find(|x| x.name == base) else {
            return Err(format!(
                "`{}` wraps a projection this checkpoint has no tensor for",
                t.name
            ));
        };
        if tw.shape != [nin, nout] {
            return Err(format!(
                "`{base}`: shape {:?}, the pair multiplies to [{nin}, {nout}]",
                tw.shape
            ));
        }
        n += 1;
    }
    Ok(n)
}

/// Everything the bundle contributes, folded as the graph reads it and named for the slot that
/// reads it (`blk.{slot}.loop_*`): the norms' `+1`, `tanh(gm)`, `tanh(gamma)`,
/// `1 + tanh(dk - 1)`, and the low-rank matrices transposed to ggml order. [`apply`] registers
/// exactly these; the unit test compares them with the reference runtime's own folding, tensor
/// by tensor, so the loader and the graph cannot drift apart from the published checkpoint.
/// `n_layer` is the backbone's own layer count: it caps where the coda's adapters may land.
pub(crate) fn folded(bu: &Bundle, passes: usize, n_layer: usize) -> Result<Vec<Folded>, String> {
    let (cs, ce) = (bu.core_start, bu.core_end);
    let hc = bu.hc * bu.hidden;
    let mut out = Vec::new();
    // The reference folds a gate through `tanh` only where it also RMS-matches the delta it
    // gates (`loop_math.GroupedCrossPassMixer.forward`, `FourStreamWorkspaceEntry.forward`), and a
    // `sushi_compat` bundle stored the folded value, so folding it again would square a `tanh`.
    let fold = bu.match_delta && !bu.pre_folded;
    let gate = move |v: f32| if fold { v.tanh() } else { v };
    let kappa = move |v: f32| if fold { 1.0 + (v - 1.0).tanh() } else { v };
    // Every key the folding reads, so that a key it does not read is a finding rather than a
    // silently dropped gate (`mlx` bundles hold the pre-folded twins of four of them; `sushi`
    // holds only `gs_tanh` of the pair, which is why the entry's gate is read as it is stored).
    let mut read: Vec<String> = Vec::new();
    let mut key = |n: &str| {
        read.push(n.to_string());
        n.to_string()
    };
    for pass in 1..passes {
        // The entry is the first slot of the pass; a mixer sits where its physical layer sits.
        let head = slot(ce, cs, pass, cs);
        let p = format!("blk.{head}.");
        out.push(fold_vec(
            bu,
            &format!("{p}loop_norm_s"),
            &key("workspace_entry.norm_s.weight"),
            hc,
            |v| v + 1.0,
        )?);
        out.push(fold_vec(
            bu,
            &format!("{p}loop_norm_a"),
            &key("workspace_entry.norm_a.weight"),
            hc,
            |v| v + 1.0,
        )?);
        fold_matrix_split(
            bu,
            &format!("{p}loop_entry_a"),
            &key("workspace_entry.entry_a_t"),
            &mut out,
        )?;
        out.push(fold_matrix(
            bu,
            &format!("{p}loop_entry_b"),
            &key("workspace_entry.entry_b_t"),
        )?);
        // `gs_tanh` is stored already tanh'd; `gm` is not.
        out.push(fold_vec(
            bu,
            &format!("{p}loop_gs"),
            &key(&format!("pass.{pass}.workspace_entry.gs_tanh")),
            hc,
            |v| v,
        )?);
        out.push(fold_vec(
            bu,
            &format!("{p}loop_gm"),
            &key(&format!("pass.{pass}.workspace_entry.gm")),
            hc,
            gate,
        )?);
        for &m in &bu.mixers {
            let p = format!("blk.{}.loop_mix", slot(ce, cs, pass, m));
            out.push(fold_vec(
                bu,
                &format!("{p}_norm"),
                &key(&format!("mixer.{m}.norm.weight")),
                hc,
                |v| v + 1.0,
            )?);
            out.push(fold_matrix(
                bu,
                &format!("{p}_a"),
                &key(&format!("mixer.{m}.mix_a_t")),
            )?);
            out.push(fold_matrix(
                bu,
                &format!("{p}_b"),
                &key(&format!("mixer.{m}.mix_b_t")),
            )?);
            out.push(fold_vec(
                bu,
                &format!("{p}_dk"),
                &key(&format!("pass.{pass}.mixer.{m}.one_plus_dkappa")),
                hc,
                kappa,
            )?);
            out.push(fold_vec(
                bu,
                &format!("{p}_gamma"),
                &key(&format!("pass.{pass}.mixer.{m}.gamma")),
                hc,
                gate,
            )?);
        }
    }
    out.extend(lora_folds(bu, passes, n_layer, &mut read)?);
    // Nothing else may live in the bundle: the published `mlx` flavour carries the pre-folded
    // twins (`gamma_tanh`, `gm_tanh`, `one_plus_dkappa_tanh`) of keys read above, and those are
    // the only names the folding may skip. A LoRA gate, a dflash bridge, a `layer_tap` mixer
    // source: something the graph would not run, and would run wrongly if the load passed it.
    //
    // The `dflash_bridges.` tensors are the one thing a published bundle may hold that this
    // engine has no use for: they contract a tapped layer's four streams to one for DFlash2's
    // drafter (`mlx_flash/looped_qwen38_flash.py`'s `_contract_tap`, "Contract 4-stream
    // [B, S, 10240] state to [B, S, 2560] for DFlash2"), and the vLLM runtime the published
    // scoreboards were measured on skips them the same way. The target's own logits never read
    // them, so the load says what it dropped rather than refusing a file over it.
    //
    // A `--loop-depth` shallower than the bundle's training is the other legitimate unread set:
    // the deeper passes' gates stay in the file because the same bundle serves every depth, and
    // `passes` is what the graph was told to run. The pass index runs `1..passes` above, so
    // `pass.{q}.` with `q >= passes` names exactly those keys.
    let unread_pass = |k: &str| -> bool {
        k.strip_prefix("pass.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .is_some_and(|q| q >= passes)
    };
    let skip = |k: &str| -> bool {
        unread_pass(k)
            || k.starts_with("dflash_bridges.")
            || (k.ends_with("_tanh") && read.iter().any(|r| r.as_str() == &k[..k.len() - 5]))
    };
    let left: Vec<String> = bu
        .keys()
        .into_iter()
        .filter(|k| !skip(k) && !read.contains(k))
        .collect();
    if !left.is_empty() {
        return Err(format!(
            "the bundle holds {} tensor{} the folding does not read: {}{}",
            left.len(),
            if left.len() == 1 { "" } else { "s" },
            left[..left.len().min(6)].join(", "),
            if left.len() > 6 { ", ..." } else { "" }
        ));
    }
    Ok(out)
}

/// The checkpoint's own check that this bundle is its contract: `hidden_size` and `hc_count`
/// are what the sidecar's shapes were built around. Returns the backbone's layer count.
pub(super) fn check_config(bu: &Bundle, tc: &Json) -> Result<usize, String> {
    let n_layer = num_u(tc, "num_hidden_layers")? as usize;
    if num_u(tc, "hidden_size")? as usize != bu.hidden {
        return Err(format!(
            "the bundle is for hidden_size {}, this checkpoint has {}",
            bu.hidden,
            num_u(tc, "hidden_size")?
        ));
    }
    if num_u(tc, "hc_count")? as usize != bu.hc {
        return Err(format!(
            "the bundle is for hc_count {}, this checkpoint has {}",
            bu.hc,
            num_u(tc, "hc_count")?
        ));
    }
    // The per-layer n-gram embedding runs once, at its own slot; a core that contains it would
    // run its layers again without it (the bundle was not trained that way).
    let ple = tc
        .get("ple_layer_ids")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(Json::as_u64).collect::<Vec<_>>())
        .unwrap_or_default();
    if ple
        .iter()
        .any(|&p| (bu.core_start as u64..bu.core_end as u64).contains(&p))
    {
        return Err(format!(
            "the per-layer embedding runs at {ple:?}, inside the looped core [{}, {})",
            bu.core_start, bu.core_end
        ));
    }
    Ok(n_layer)
}

#[cfg(test)]
mod gguf_tests {
    use super::*;

    const SYNTH3: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/q4loop/synth3");
    /// The fixture backbone: the layer count `model::qwen4::loopq4`'s v3 tests number, and the
    /// interval whose multiples the bundle's core boundaries are.
    const NPHYS: usize = 14;
    const INTERVAL: usize = 4;
    const RATIO: u64 = 4;

    fn key(s: &str) -> String {
        format!("qwen4exp.{s}")
    }

    /// A released GGUF of the bundle's backbone: the metadata a `qwen4exp` pack carries, and every
    /// projection the bundle's adapters wrap, at the shape its pair multiplies to. Taking the
    /// shapes from [`folded`] instead of naming them is what keeps the fixture honest when the
    /// sidecar's geometry moves.
    fn write_backbone(w: &mut GgufWriter, bu: &Bundle, passes: usize) {
        let folds = folded(bu, passes, NPHYS).expect("the v3 folding");
        let mut bases: HashMap<(usize, String), (u64, u64)> = HashMap::new();
        for f in &folds {
            let Some(full) = f.name.strip_suffix(".lora_a") else {
                continue;
            };
            let mut it = full.split('.');
            it.next();
            let sl: usize = it.next().and_then(|s| s.parse().ok()).expect("blk.{slot}");
            let proj = it.next().expect("the projection").to_string();
            let [nin, nrank] = f.shape[..] else {
                panic!("`{}`: a pair's `[in, rank]`", f.name);
            };
            let b = folds
                .iter()
                .find(|x| x.name == format!("{full}.lora_b"))
                .expect("the pair");
            let [brank, nout] = b.shape[..] else {
                panic!("`{}`: a pair's `[rank, out]`", b.name);
            };
            assert_eq!(nrank, brank, "`{full}`: the pair's ranks differ");
            let ip = phys(bu.core_start, bu.core_end, NPHYS, passes, sl);
            assert!(
                bases
                    .insert((ip, proj), (nin, nout))
                    .is_none_or(|(a, b)| (a, b) == (nin, nout)),
                "one projection, two shapes"
            );
        }
        let set = |w: &mut GgufWriter, k: &str, v: Value| {
            w.set(k, &v).unwrap_or_else(|e| panic!("{k}: {e}"));
        };
        set(w, "general.architecture", Value::String("qwen4exp".into()));
        set(w, &key("block_count"), Value::U32(NPHYS as u32));
        set(w, &key("embedding_length"), Value::U32(bu.hidden as u32));
        set(w, &key("hyper_connection.count"), Value::U32(bu.hc as u32));
        set(
            w,
            &key("full_attention_interval"),
            Value::U32(INTERVAL as u32),
        );
        // The per-layer arrays, in the backbone's own numbers: the fold has to renumber both.
        set(
            w,
            &key("attention.recurrent_layers"),
            Value::Array(
                (0..NPHYS)
                    .map(|il| Value::Bool((il + 1) % INTERVAL != 0))
                    .collect(),
            ),
        );
        set(
            w,
            &key("attention.compress_ratios"),
            Value::Array(
                (0..NPHYS)
                    .map(|il| {
                        Value::I32(if (il + 1) % INTERVAL != 0 {
                            0
                        } else {
                            RATIO as i32
                        })
                    })
                    .collect(),
            ),
        );
        for ip in 0..NPHYS {
            // Something every layer carries, adapter or not: the walk aliases a layer's tensors,
            // so this is what proves a slot holds the same bytes and not a second copy.
            let plain = format!("blk.{ip}.attn_norm.weight");
            let bytes = vec![0u8; bu.hidden * 4];
            w.add_tensor(&plain, types::F32, &[bu.hidden as i64], &bytes)
                .unwrap_or_else(|e| panic!("{plain}: {e}"));
            for (_, proj) in LORA_SITES {
                let Some(&(nin, nout)) = bases.get(&(ip, proj.to_string())) else {
                    continue;
                };
                let n = format!("blk.{ip}.{proj}.weight");
                let bytes = vec![0u8; nin as usize * nout as usize * 4];
                w.add_tensor(&n, types::F32, &[nin as i64, nout as i64], &bytes)
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
            }
        }
    }

    /// The GGUF route makes the core the checkpoint route makes: slots numbered, the backbone's
    /// tail moved clear of them, an extra pass's weights the same bytes as pass 0's, the per-layer
    /// arrays renumbered to the slots, and the sidecar's F32 what [`folded`] returns. That is the
    /// contract the graph reads, so it is the whole of what a released pack can be looped on.
    #[test]
    fn the_gguf_route_numbers_the_same_core() {
        let bu = Bundle::open(Path::new(SYNTH3)).expect("the v3 bundle");
        let passes = bu.trained;
        assert_eq!(passes, 2, "the fixture trains two passes");
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("backbone.gguf");
        let mut w = GgufWriter::new();
        write_backbone(&mut w, &bu, passes);
        w.write(&path).expect("write the fixture");

        let g = GgufFile::open(&path).expect("the fixture opens");
        let before = g.tensors();
        // Depth 0: the bundle's own, which is what `--loop` without `--loop-depth` asks for.
        let o = gguf(&g, Path::new(SYNTH3), 0).expect("the fold");

        let (cs, ce) = (bu.core_start, bu.core_end);
        let n_slots = ce + (passes - 1) * (ce - cs) + (NPHYS - ce);
        let shift = (passes - 1) * (ce - cs);
        assert_eq!(o.get_u64(&key("block_count")), Some(n_slots as u64));
        assert_eq!(o.get_u64(&key("loop.passes")), Some(passes as u64));
        assert_eq!(o.get_u64(&key("loop.n_phys")), Some(NPHYS as u64));
        assert_eq!(o.get_u64(&key("loop.core_start")), Some(cs as u64));
        assert_eq!(o.get_u64(&key("loop.core_end")), Some(ce as u64));
        assert_eq!(o.get_u64(&key("loop.hc")), Some(bu.hc as u64));
        assert_eq!(o.get_u64(&key("loop.hidden")), Some(bu.hidden as u64));
        assert!(
            o.get(&key("loop.eps"))
                .and_then(|v| v.as_f64())
                .is_some_and(|v| (v - bu.eps as f64).abs() < 1e-12),
            "loop.eps"
        );
        assert_eq!(
            o.get(&key("loop.mixers"))
                .and_then(|v| v.as_array().map(|a| a.len())),
            Some(bu.mixers.len()),
            "loop.mixers"
        );
        assert_eq!(
            o.get(&key("loop.rms_hat")).and_then(|v| v.as_bool()),
            Some(bu.rms_hat)
        );
        assert_eq!(
            o.get(&key("loop.match_delta")).and_then(|v| v.as_bool()),
            Some(bu.match_delta)
        );
        assert_eq!(
            o.get_str(&key("loop.bundle")).as_deref(),
            Some(bu.sha256.as_str())
        );

        // The arrays the graph sizes its caches by, read back at every slot.
        let array = |k: &str| -> Vec<Value> {
            o.get(&key(k))
                .and_then(|v| v.as_array().map(|a| a.to_vec()))
                .unwrap_or_else(|| panic!("`{k}`"))
        };
        let ratios = array("attention.compress_ratios");
        let recurrent = array("attention.recurrent_layers");
        assert_eq!(
            ratios.len(),
            n_slots,
            "the ratios kept the backbone's length"
        );
        assert_eq!(
            recurrent.len(),
            n_slots,
            "the flags kept the backbone's length"
        );
        for il in 0..n_slots {
            let ip = phys(cs, ce, NPHYS, passes, il);
            let pool = (ip + 1) % INTERVAL == 0;
            assert_eq!(
                ratios[il].as_u64(),
                Some(if pool { RATIO } else { 0 }),
                "slot {il} runs layer {ip}"
            );
            assert_eq!(
                recurrent[il].as_bool(),
                Some(!pool),
                "slot {il} runs layer {ip}"
            );
        }

        // The tail moved and the core aliased, entry by entry, against the file that opened.
        let after: HashMap<String, TensorInfo> = o
            .tensors()
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        let bytes = |t: &TensorInfo| (t.file_index, t.offset, t.size);
        let obytes: HashMap<String, _> =
            before.iter().map(|t| (t.name.clone(), bytes(t))).collect();
        let layer_of = |n: &str| -> Option<(usize, usize)> {
            let rest = n.strip_prefix("blk.")?;
            let dot = rest.find('.')?;
            Some((rest[..dot].parse().ok()?, "blk.".len() + dot + 1))
        };
        for t in &before {
            let Some((ip, at)) = layer_of(&t.name) else {
                continue;
            };
            let rest = &t.name[at..];
            if ip >= ce {
                let m = after
                    .get(&format!("blk.{}.{rest}", ip + shift))
                    .unwrap_or_else(|| {
                        panic!("the coda's layer {ip} did not move to {}", ip + shift)
                    });
                assert_eq!(
                    (m.file_index, m.offset, m.size),
                    (t.file_index, t.offset, t.size)
                );
                // A number in `[ce, ce + shift)` is a slot the extra passes claim, so the coda's
                // old name legitimately comes back - as another layer's alias, never with the
                // coda's bytes. Refusing the name would refuse the design; refusing the bytes is
                // what `move_layer` actually guarantees.
                if let Some(still) = after.get(&t.name) {
                    let src = cs + (ip - ce) % (ce - cs);
                    assert_ne!(
                        bytes(still),
                        bytes(t),
                        "`{}` still carries the coda's bytes at slot {ip}",
                        t.name
                    );
                    assert_eq!(
                        bytes(still),
                        obytes[&format!("blk.{src}.{rest}")],
                        "slot {ip} is not layer {src}'s alias"
                    );
                }
                continue;
            }
            assert!(after.contains_key(&t.name), "`{}`", t.name);
            if ip < cs {
                continue;
            }
            for pass in 1..passes {
                let a = after
                    .get(&format!("blk.{}.{rest}", slot(ce, cs, pass, ip)))
                    .unwrap_or_else(|| panic!("layer {ip} pass {pass} has no `{rest}`"));
                assert_eq!(
                    (&a.shape, &a.ggml_type),
                    (&t.shape, &t.ggml_type),
                    "`{rest}`"
                );
                assert_eq!(
                    (a.file_index, a.offset, a.size),
                    (t.file_index, t.offset, t.size),
                    "layer {ip} pass {pass}'s `{rest}` is not the same bytes"
                );
            }
        }

        // The sidecar, at its slot, with the bytes `folded` returns - the same folding the
        // checkpoint route registers, so neither can disagree about the algebra.
        let folds = folded(&bu, passes, NPHYS).expect("the v3 folding");
        let mut pairs = 0;
        for f in &folds {
            let t = after
                .get(&f.name)
                .unwrap_or_else(|| panic!("`{}` is not registered", f.name));
            assert_eq!(t.ggml_type, types::F32, "`{}`", f.name);
            let mut want = f.shape.clone();
            while want.len() > 1 && want.last() == Some(&1) {
                want.pop();
            }
            assert_eq!(t.shape, want, "`{}`'s shape", f.name);
            let bytes = match o.recipe(&f.name) {
                Some(Recipe::Computed(c)) => c().expect("the recipe"),
                other => panic!("`{}`: {:?}", f.name, other),
            };
            let held: Vec<u8> = f.values.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(bytes, held, "`{}`'s bytes", f.name);
            assert_eq!(t.size as usize, held.len(), "`{}`'s size", f.name);
            pairs += usize::from(f.name.ends_with(".lora_a"));
        }
        assert!(pairs > 0, "the v3 bundle carries no adapters");
    }

    /// A refused contract, not a silently unlooped model: the hidden size and the stream count are
    /// the sidecar's algebra, and a core that holds the n-gram embedding would run it twice.
    #[test]
    fn the_gguf_route_refuses_a_model_that_is_not_the_bundle_s() {
        // `GgufFile` holds a context, so it is not `Debug`: a refusal is read out by hand.
        fn refusal(g: &GgufFile, dir: &Path, depth: usize) -> String {
            match gguf(g, dir, depth) {
                Ok(_) => panic!("the fold should have refused, and did not"),
                Err(e) => e,
            }
        }
        let bu = Bundle::open(Path::new(SYNTH3)).expect("the v3 bundle");
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("wrong.gguf");
        let mut w = GgufWriter::new();
        write_backbone(&mut w, &bu, bu.trained);
        w.set(&key("embedding_length"), &Value::U32(bu.hidden as u32 + 1))
            .unwrap();
        w.write(&path).expect("write the fixture");
        let g = GgufFile::open(&path).expect("it opens");
        let e = refusal(&g, Path::new(SYNTH3), bu.trained);
        assert!(e.contains("hidden_size"), "{e}");

        let path = dir.path().join("ple.gguf");
        let mut w = GgufWriter::new();
        write_backbone(&mut w, &bu, bu.trained);
        w.set(
            &key("ple.layers"),
            &Value::Array(vec![Value::U32(bu.core_start as u32)]),
        )
        .unwrap();
        w.write(&path).expect("write the fixture");
        let g = GgufFile::open(&path).expect("it opens");
        let e = refusal(&g, Path::new(SYNTH3), bu.trained);
        assert!(e.contains("per-layer embedding"), "{e}");
    }
}
