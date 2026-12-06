//! The graph side of a looped core (`hf::loopq4` registers its weights and numbers its slots):
//! the four-stream workspace entry that re-enters the core, and the cross-pass mixers that fold
//! the previous pass's exit into every stream before a boundary layer.
//!
//! Both read and write the residual streams flat (`[hc x hidden, n]`, the same memory as the
//! `[hidden, hc, n]` streams of [`Model::hc_layers`]), so they sit between the chain's mixers
//! without touching them. The arithmetic follows the reference runtimes term by term
//! (`refs/loopedqwen-next/src/looped_qwen_next/mlx_sidecar.py`, whose every norm and RMS match is
//! F32 with eps inside the square root); the gates and the `+1` of the norms are folded at load,
//! so a graph node multiplies by what it reads.
//!
//! The entry's low-rank product takes its two input halves as two GEMMs (`loop_entry_a1`,
//! `loop_entry_a2`) rather than one over a concatenation: a `[2 x 8192, n]` temporary of a
//! prompt chunk is half a gigabyte, and the sum of the two products is the same matrix.

use crate::ggml::{Context, Tensor};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::core::{Model, ModelError};

/// A published loop bundle, as the load recorded it.
#[derive(Debug, Clone, PartialEq)]
pub struct Q4Loop {
    /// The core's physical layers are `[core_start, core_end)`.
    pub core_start: usize,
    pub core_end: usize,
    /// Passes over the core per token (the prelude and the coda run once each).
    pub passes: usize,
    /// The backbone's own layer count, before the slots were numbered.
    pub n_phys: usize,
    /// The physical layers a mixer runs before, in the core.
    pub mixers: Vec<usize>,
    /// The hyper-connection streams the bundle was built for.
    pub hc: usize,
    /// The model's `hidden_size`: a norm or an RMS match's mean runs over this many rows, per
    /// stream, exactly as the reference reshapes to `[..., hc, hidden]` before reducing.
    pub hidden: usize,
    /// Every norm and RMS match's epsilon.
    pub eps: f32,
    /// The bundle's `s_hat_mode`: `true` RMS-matches the carried state to the anchor
    /// (`rms_match`, the v1 schema), `false` scales it by the anchor's RMS (`mul_ref_rms`, the
    /// alesha-pro v3 schema `Looped-Qwen3.8-Flash-Next` ships).
    pub rms_hat: bool,
    /// The bundle's `delta_rms_match`: where false (v3) the injected deltas are the raw low-rank
    /// products, and their gates were stored raw too (`hf::loopq4::folded` skips the `tanh`).
    pub match_delta: bool,
    /// The bundle manifest's `sha256`, for the record of what ran.
    pub bundle: String,
}

impl Q4Loop {
    /// Reads what [`crate::hf::loopq4::apply`] wrote; `None` metadata (no `--loop`) is no loop.
    pub(super) fn parse(
        g: &GgufFile,
        key: &impl Fn(&str) -> String,
    ) -> Result<Option<Self>, ModelError> {
        let u = |k: &str| {
            g.get_u64(&key(k))
                .ok_or_else(|| ModelError::Metadata(key(k)))
        };
        let Some(_) = g.get(&key("loop.core_start")) else {
            return Ok(None);
        };
        let mixers = g
            .get(&key("loop.mixers"))
            .and_then(|v| {
                v.as_array().map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|x| x as usize))
                        .collect::<Vec<_>>()
                })
            })
            .ok_or_else(|| ModelError::Metadata(key("loop.mixers")))?;
        let lp = Self {
            core_start: u("loop.core_start")? as usize,
            core_end: u("loop.core_end")? as usize,
            passes: u("loop.passes")? as usize,
            n_phys: u("loop.n_phys")? as usize,
            mixers,
            hc: u("loop.hc")? as usize,
            hidden: u("loop.hidden")? as usize,
            eps: g
                .get(&key("loop.eps"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| ModelError::Metadata(key("loop.eps")))?,
            bundle: g.get_str(&key("loop.bundle")).unwrap_or_default(),
            // Absent means a GGUF built before the flavour keys existed: the v1 algebra.
            rms_hat: g
                .get(&key("loop.rms_hat"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            match_delta: g
                .get(&key("loop.match_delta"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        };
        if lp.passes < 2 || lp.core_start >= lp.core_end || lp.core_end > lp.n_phys {
            return Err(ModelError::Metadata(key("loop.passes").into()));
        }
        Ok(Some(lp))
    }

    /// The core's layers.
    pub fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    /// The flat stream width the sidecar's products run over: `hc x hidden`.
    pub fn dim(&self) -> i64 {
        (self.hc * self.hidden) as i64
    }

    /// The layer slots of one token (`block_count`, what the engine sizes its caches by).
    pub fn n_slots(&self) -> usize {
        self.core_end + (self.passes - 1) * self.core_len() + (self.n_phys - self.core_end)
    }

    /// The first slot of extra pass `pass` (where its entry runs, and where its exit was left).
    pub fn head(&self, pass: usize) -> usize {
        self.core_end + (pass - 1) * self.core_len()
    }

    /// The slot physical layer `ip` runs in pass `pass`.
    pub fn slot(&self, pass: usize, ip: usize) -> usize {
        if pass == 0 {
            ip
        } else {
            self.head(pass) + (ip - self.core_start)
        }
    }

    /// The physical layer slot `il` runs.
    pub fn phys(&self, il: usize) -> usize {
        if il < self.core_end {
            il
        } else if il < self.core_end + (self.passes - 1) * self.core_len() {
            self.core_start + (il - self.core_end) % self.core_len()
        } else {
            self.core_end + (il - (self.core_end + (self.passes - 1) * self.core_len()))
        }
    }

    /// Whether slot `il` runs a layer another slot runs too, so its own registration is a copy:
    /// an extra pass's core slot (`phys` of a pass-0 slot is that slot itself).
    pub fn is_alias(&self, il: usize) -> bool {
        il >= self.core_end && il < self.extra_end()
    }

    /// The slot whose copy of the backbone a slot reads: itself, or the pass-0 slot of its
    /// physical layer ([`Self::is_alias`]). Where an alias slot runs on the same device as its
    /// owner, the engine keeps one copy of the backbone weights and one cache of the layer's
    /// routed experts ([`crate::hf::loopq4`]'s sharing note); the sidecar and the bundle's
    /// per-pass adapters stay per slot, and so does every KV cache and state.
    pub fn owner(&self, il: usize) -> usize {
        if self.is_alias(il) { self.phys(il) } else { il }
    }

    /// [`Self::owner`] for every slot, as the table the load and the residency read.
    pub fn owners(&self) -> Vec<usize> {
        (0..self.n_slots()).map(|il| self.owner(il)).collect()
    }

    /// Whether a tensor of an alias slot is the backbone's own, so the slot can read its owner's
    /// copy. Two name families are the slot's own weights and must never redirect:
    /// the sidecar (`blk.{slot}.loop_*`, [`crate::hf::loopq4::folded`]) and the bundle's
    /// per-pass low-rank pairs (`blk.{slot}.{proj}.weight.lora_a`/`_b`,
    /// [`crate::hf::loopq4::lora_folds`], which land only on the extra passes' slots because
    /// the reference runs pass 0 with the adapters off).
    pub fn shares(rest: &str) -> bool {
        !rest.starts_with("loop_") && !rest.ends_with(".lora_a") && !rest.ends_with(".lora_b")
    }

    /// `name` as the tensor of the slot that holds it, or `None` when `name` is not a layer's
    /// shareable backbone tensor. [`crate::model::core::Model::w`] reads it: an alias slot's
    /// weights were never loaded, so its name answers with its owner's tensor.
    pub fn alias_of(owners: &[usize], name: &str) -> Option<String> {
        let rest = name.strip_prefix("blk.")?;
        let (num, rest) = rest.split_once('.')?;
        let il: usize = num.parse().ok()?;
        let owner = *owners.get(il)?;
        if owner == il || !Self::shares(rest) {
            return None;
        }
        Some(format!("blk.{owner}.{rest}"))
    }

    /// The pass whose core slot `il` is in (0 for the prelude and the first pass, none past
    /// the core, which the coda runs once).
    pub fn pass_of(&self, il: usize) -> Option<usize> {
        let last = self.core_end + (self.passes - 1) * self.core_len();
        (il >= self.core_start && il < last).then(|| {
            if il < self.core_end {
                0
            } else {
                1 + (il - self.core_end) / self.core_len()
            }
        })
    }

    /// Whether slot `il` is an extra pass's entry.
    pub fn is_entry(&self, il: usize) -> Option<usize> {
        // Bounded by the last pass: the coda starts where one more pass would.
        (il >= self.core_end
            && il < self.core_end + (self.passes - 1) * self.core_len()
            && (il - self.core_end) % self.core_len() == 0)
            .then(|| 1 + (il - self.core_end) / self.core_len())
    }

    /// Whether slot `il` runs a cross-pass mixer before its block.
    pub fn mixer_at(&self, il: usize) -> Option<usize> {
        let pass = self.pass_of(il)?.checked_sub(1)?;
        let ip = self.phys(il);
        self.mixers.contains(&ip).then_some(pass)
    }

    /// The first coda slot: the slot after the last pass's core (`phys` of the coda's layers
    /// starts again at `core_end`).
    pub fn extra_end(&self) -> usize {
        self.head(self.passes - 1) + self.core_len()
    }

    /// `names` of an alias slot's tensors that sharing leaves out of the load: its backbone,
    /// which [`Self::owner`]'s copy answers for. The sidecar's weights (`blk.{slot}.loop_*`,
    /// folded per pass) and the bundle's per-pass low-rank pairs are the slot's own and stay.
    pub fn skipped(&self, owners: &[usize], tensors: &[TensorInfo]) -> Vec<String> {
        tensors
            .iter()
            .filter(|t| match t.name.strip_prefix("blk.") {
                Some(rest) => match rest.split_once('.') {
                    Some((num, rest)) => num
                        .parse::<usize>()
                        .ok()
                        .filter(|&il| owners.get(il).copied().unwrap_or(il) != il)
                        .is_some_and(|_| Self::shares(rest)),
                    None => false,
                },
                None => false,
            })
            .map(|t| t.name.clone())
            .collect()
    }

    /// Whether a stage running the slots `layers` computes the anchor there (it is the streams
    /// entering the core's first slot).
    pub fn produces(&self, layers: &std::ops::Range<usize>) -> bool {
        layers.contains(&self.core_start)
    }

    /// Whether a stage running `layers` re-enters the core (and so reads the anchor).
    pub fn reads(&self, layers: &std::ops::Range<usize>) -> bool {
        (1..self.passes).any(|p| layers.contains(&self.head(p)))
    }

    /// [`crate::model::core::Arch::loop_aux`] for a stage running `layers`.
    pub fn aux(&self, layers: &std::ops::Range<usize>) -> (bool, bool) {
        let produces = self.produces(layers);
        let heads: Vec<usize> = (1..self.passes).map(|p| self.head(p)).collect();
        let Some(&last_head) = heads.last() else {
            return (false, false);
        };
        // The anchor is read at every extra pass's head, so it must reach the stage of the last
        // one: a stage between the producer and that reader carries it on, whether or not it
        // re-enters the core itself.
        let between = layers.start > self.core_start && layers.start <= last_head;
        let aux_in = !produces && between && (self.reads(layers) || layers.end <= last_head);
        // Handed on until the last pass that re-enters: the coda reads no anchor.
        let aux_out = (produces || aux_in) && heads.iter().any(|&h| h >= layers.end);
        (aux_in, aux_out)
    }

    /// The slot whose exit a mixer at slot `il` reads as `s_prev` (the head of the pass the
    /// mixer runs in), `None` where `il` runs no mixer.
    pub fn prev_head(&self, il: usize) -> Option<usize> {
        self.mixer_at(il)
            .and_then(|_| self.pass_of(il))
            .map(|q| self.head(q))
    }

    /// [`crate::model::core::Arch::loop_aux2`] for a stage running `layers`. One value is in
    /// flight: a pass's mixers lie in `[head(p), head(p + 1))`, so two passes' exits can never
    /// be wanted past a stage at once, and the stage's last entry (or the value it carried in)
    /// is the one a later mixer reads.
    pub fn prev(&self, layers: &std::ops::Range<usize>) -> (bool, bool) {
        let takes = (layers.start..self.n_slots())
            .any(|il| self.prev_head(il).is_some_and(|h| h < layers.start));
        let created = (1..self.passes)
            .map(|p| self.head(p))
            .filter(|h| layers.contains(h))
            .last();
        let gives = (created.is_some() || takes)
            && (layers.end..self.n_slots()).any(|il| {
                self.prev_head(il)
                    .is_some_and(|h| h < layers.end && created.map_or(true, |c| h >= c))
            });
        (takes, gives)
    }

    /// Whether every extra pass's core slots lie in one stage: an entry's `s_prev` and its
    /// pass's mixers are then the same stage's tensors, and only the anchor crosses stages.
    pub fn passes_whole(&self, layers: &std::ops::Range<usize>) -> bool {
        let len = self.core_len() as isize;
        let (h, e) = (layers.start as isize, layers.end as isize);
        (1..self.passes).all(|p| {
            let s = self.head(p) as isize;
            // [s, s + len): whole, before, or after this stage. A boundary anywhere inside it
            // would put an entry's `s_prev` and its pass's mixers on two stages' tensors.
            (s >= h && s + len <= e) || s + len <= h || s >= e
        })
    }

    /// The flat `[hc x hidden, n]` streams of `n` tokens as `[hidden, hc, n]`: the same memory,
    /// re-cut so a reduction over `ne[0]` and a norm's weight run per stream.
    fn cut<'a>(&self, ctx: &'a Context, x: Tensor<'a>, n: i64) -> Tensor<'a> {
        ctx.reshape_3d(x, self.hidden as i64, self.hc as i64, n)
    }

    /// A bundle's flat `[hc, hidden]` vector as a per-stream weight of [`Self::cut`] streams.
    fn gate<'a>(&self, ctx: &'a Context, w: Tensor<'a>) -> Tensor<'a> {
        ctx.reshape_2d(w, self.hidden as i64, self.hc as i64)
    }

    /// [`Self::cut`] streams back to the flat view the low-rank products read.
    fn flat<'a>(&self, ctx: &'a Context, x3: Tensor<'a>, n: i64) -> Tensor<'a> {
        ctx.reshape_2d(x3, (self.hidden * self.hc) as i64, n)
    }

    /// The per-token, per-stream RMS of `x3` (`[hidden, hc, n]`), `[1, hc, n]`: eps inside the
    /// root, as the reference has it, and `SUM_ROWS` reducing the hidden axis into one row.
    fn rms<'a>(&self, ctx: &'a Context, x3: Tensor<'a>) -> Tensor<'a> {
        let sq = ctx.mul(x3, x3);
        ctx.sqrt(ctx.scale_bias(ctx.sum_rows(sq), 1.0 / self.hidden as f32, self.eps))
    }

    /// `src3` rescaled to `ref3`'s RMS, per stream.
    fn rms_match<'a>(&self, ctx: &'a Context, src3: Tensor<'a>, ref3: Tensor<'a>) -> Tensor<'a> {
        let ratio = ctx.div(self.rms(ctx, ref3), self.rms(ctx, src3));
        ctx.mul(src3, ratio)
    }

    /// `x3` RMS-normed by a `+1`-folded weight (`[hc x hidden]` flat, read per stream).
    fn norm<'a>(&self, ctx: &'a Context, x3: Tensor<'a>, w: Tensor<'a>) -> Tensor<'a> {
        let w = ctx.reshape_2d(w, self.hidden as i64, self.hc as i64);
        ctx.mul(ctx.rms_norm(x3, self.eps), w)
    }

    /// The workspace entry at the head of extra pass `pass`: the anchor (the streams at the
    /// prelude's end) and `s_prev` (the previous pass's exit), both `[d, n]` F32.
    pub(super) fn entry<'a>(
        &self,
        ctx: &'a Context,
        w: &EntryW<'a>,
        anchor: Tensor<'a>,
        s_prev: Tensor<'a>,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let (a3, s3) = (self.cut(ctx, anchor, n), self.cut(ctx, s_prev, n));
        let (ns, na) = (self.norm(ctx, s3, w.norm_s), self.norm(ctx, a3, w.norm_a));
        // v1 rescales `ns` to the anchor's RMS; v3 (`mul_ref_rms`) multiplies it by the anchor's
        // RMS outright - `ns * sqrt(mean(anchor^2) + eps)`, the reference's own two shapes.
        let s_hat = if self.rms_hat {
            self.rms_match(ctx, ns, a3)
        } else {
            ctx.mul(ns, self.rms(ctx, a3))
        };
        // The entry's low rank: `cat[ns | na] @ entry_a`, one GEMM per half. The concatenation
        // never exists: the flat streams are the two feature blocks back to back, and a bundle
        // row block of `hidden x hc` rows is one half of `entry_a_t`.
        let (nsf, naf) = (self.flat(ctx, ns, n), self.flat(ctx, na, n));
        let lo = ctx.add(ctx.mul_mat(w.a1, nsf), ctx.mul_mat(w.a2, naf));
        let delta = self.cut(ctx, ctx.mul_mat(w.b, lo), n);
        let delta = if self.match_delta {
            self.rms_match(ctx, delta, a3)
        } else {
            delta
        };
        let out = ctx.add(
            a3,
            ctx.add(
                ctx.mul(ctx.sub(s_hat, a3), self.gate(ctx, w.gs)),
                ctx.mul(delta, self.gate(ctx, w.gm)),
            ),
        );
        Ok(self.flat(ctx, out, n))
    }

    /// The cross-pass mixer before slot `il`: `x` the streams entering the layer, `m_src` the
    /// previous pass's exit (both `[d, n]` F32).
    pub(super) fn mixer<'a>(
        &self,
        ctx: &'a Context,
        w: &MixerW<'a>,
        x: Tensor<'a>,
        m_src: Tensor<'a>,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let (x3, src3) = (self.cut(ctx, x, n), self.cut(ctx, m_src, n));
        let u = self.flat(ctx, self.norm(ctx, src3, w.norm), n);
        let delta = self.cut(ctx, ctx.mul_mat(w.b, ctx.mul_mat(w.a, u)), n);
        let delta = if self.match_delta {
            self.rms_match(ctx, delta, x3)
        } else {
            delta
        };
        // `ggml_mul` broadcasts its second operand onto the first (`can_repeat(b, a)`), so the
        // wide stream tensor always comes first and the `[hidden, hc]` gate second.
        let out = ctx.add(
            ctx.mul(x3, self.gate(ctx, w.dk)),
            ctx.mul(delta, self.gate(ctx, w.gamma)),
        );
        Ok(self.flat(ctx, out, n))
    }
}

/// The entry of pass `p` at slot `il`, as [`crate::hf::loopq4`] folded it into the checkpoint.
/// `a1`/`a2` are the two halves of the bundle's `entry_a_t` (`[rank, hc x hidden]` each, ggml
/// order), so `mul_mat` takes them against `norm(s_prev)` and `norm(anchor)` directly.
#[derive(Clone, Copy)]
pub(crate) struct EntryW<'a> {
    pub norm_s: Tensor<'a>,
    pub norm_a: Tensor<'a>,
    pub a1: Tensor<'a>,
    pub a2: Tensor<'a>,
    pub b: Tensor<'a>,
    pub gs: Tensor<'a>,
    pub gm: Tensor<'a>,
}

impl<'a> EntryW<'a> {
    /// Reads slot `il`'s entry weights.
    pub(crate) fn load(m: &'a Model, il: usize) -> Result<Self, ModelError> {
        let w = |n: &str| m.lw(il, n);
        Ok(Self {
            norm_s: w("loop_norm_s")?,
            norm_a: w("loop_norm_a")?,
            a1: w("loop_entry_a1")?,
            a2: w("loop_entry_a2")?,
            b: w("loop_entry_b")?,
            gs: w("loop_gs")?,
            gm: w("loop_gm")?,
        })
    }
}

/// A cross-pass mixer before slot `il` (`[rank, hc x hidden]` and `[hc x hidden, rank]`, ggml
/// order; `dk` is the manifest's kappa with the reference's `1 + tanh(k - 1)` already folded).
#[derive(Clone, Copy)]
pub(crate) struct MixerW<'a> {
    pub norm: Tensor<'a>,
    pub a: Tensor<'a>,
    pub b: Tensor<'a>,
    pub dk: Tensor<'a>,
    pub gamma: Tensor<'a>,
}

impl<'a> MixerW<'a> {
    /// Reads slot `il`'s mixer weights.
    pub(crate) fn load(m: &'a Model, il: usize) -> Result<Self, ModelError> {
        let w = |n: &str| m.lw(il, n);
        Ok(Self {
            norm: w("loop_mix_norm")?,
            a: w("loop_mix_a")?,
            b: w("loop_mix_b")?,
            dk: w("loop_mix_dk")?,
            gamma: w("loop_mix_gamma")?,
        })
    }
}

/// The contract of a published bundle, checked against what made it.
///
/// `tools/ac922/q4loop_synth.py` builds a bundle of the shipped contract at test sizes (the real
/// key names, the real manifest fields, BF16 matrices and F32 vectors), runs the reference
/// runtime's arithmetic over it, and writes both halves of what this module promises:
/// `folded.{json,f32}` is what [`crate::hf::loopq4::folded`] must register, and `chain.{json,f32}`
/// is what [`Q4Loop::entry`] and [`Q4Loop::mixer`] must compute from exactly those tensors. The
/// two fixtures together pin the whole path: sidecar bytes to ggml weights to graph numbers.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{ComputeAllocator, Context, DeviceKind, device_by_kind, types};
    use serde_json::Value as Json;
    use std::path::Path;

    /// The synthetic bundle (manifest and safetensors), for [`crate::hf::loopq4::Bundle::open`].
    const SYNTH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/q4loop/synth");
    const CHAIN_JSON: &str = include_str!("../../../tests/data/q4loop/synth/chain.json");
    const CHAIN_BLOB: &[u8] = include_bytes!("../../../tests/data/q4loop/synth/chain.f32");
    const FOLD_JSON: &str = include_str!("../../../tests/data/q4loop/synth/folded.json");
    const FOLD_BLOB: &[u8] = include_bytes!("../../../tests/data/q4loop/synth/folded.f32");

    /// The synthetic backbone's layer count: the fixture has no coda adapters, so the highest
    /// `blk.` name in `folded.json` (27) is `core_end + (trained-1) x core_len - 1` and nothing
    /// above `core_end` is the backbone's own.
    const NPHYS: usize = 12;

    /// The `alesha_v3` flavour fixture: `mul_ref_rms`, raw deltas and gates, nonzero LoRA
    /// (the core's on the extra passes, the coda's lifted with the tail), DFlash2 bridge keys,
    /// and two backbone layers above the core for that coda to live in.
    const SYNTH3: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/q4loop/synth3");
    const CHAIN3_JSON: &str = include_str!("../../../tests/data/q4loop/synth3/chain.json");
    const CHAIN3_BLOB: &[u8] = include_bytes!("../../../tests/data/q4loop/synth3/chain.f32");
    const FOLD3_JSON: &str = include_str!("../../../tests/data/q4loop/synth3/folded.json");
    const FOLD3_BLOB: &[u8] = include_bytes!("../../../tests/data/q4loop/synth3/folded.f32");
    const NPHYS3: usize = 14;

    /// A fixture: its `names`, in order, with each array's shape and its little-endian F32 values.
    fn arrays(json: &str, blob: &[u8]) -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let j: Json = serde_json::from_str(json).unwrap();
        let shapes = j["shapes"].as_object();
        let list = j["arrays"].as_array().unwrap();
        let names = j["names"].as_array().unwrap();
        assert_eq!(names.len(), list.len());
        let mut out = Vec::new();
        let mut at = 0usize;
        for n in names {
            let name = n.as_str().unwrap();
            let shape: Vec<u64> = match &shapes {
                Some(s) => s[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect(),
                None => list
                    .iter()
                    .find(|a| a[0].as_str() == Some(name))
                    .unwrap_or_else(|| panic!("the fixture has no `{name}`"))[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect(),
            };
            let len: usize = shape.iter().map(|&x| x as usize).product();
            let bytes = &blob[at * 4..(at + len) * 4];
            let values = bytes
                .chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            at += len;
            out.push((name.to_string(), shape, values));
        }
        assert_eq!(at * 4, blob.len(), "the fixture's blob is not its arrays");
        out
    }

    /// The largest difference between two arrays, scaled by the larger value either holds.
    fn relerr(a: &[f32], b: &[f32]) -> f32 {
        let scale = a.iter().chain(b).fold(1e-6f32, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
            / scale
    }

    /// The sidecar's folding: the norms' `+1`, `tanh(gm)`, `tanh(gamma)`, `1 + tanh(k - 1)`, and
    /// every matrix transposed into ggml's order, tensor by tensor against the reference's.
    #[test]
    fn folded_matches_the_sidecar() {
        let bu = crate::hf::loopq4::Bundle::open(Path::new(SYNTH)).expect("the synthetic bundle");
        assert_eq!(
            (bu.core_start, bu.core_end, bu.trained, bu.hc, bu.hidden),
            (4, 12, 3, 4, 8)
        );
        assert_eq!(bu.mixers, vec![5, 7, 9, 11]);
        assert!(bu.rms_hat && bu.match_delta && !bu.pre_folded, "v1 flavour");
        let got = crate::hf::loopq4::folded(&bu, bu.trained, NPHYS).expect("folding");
        compare_folded(got, arrays(FOLD_JSON, FOLD_BLOB));
    }

    /// The v3 contract, tensor by tensor: raw gates (no `tanh` where the delta is raw), the
    /// `.lora_a`/`.lora_b` siblings on the extra passes' slots and the lifted coda's, and the
    /// bridge keys read as the one legitimate unread set.
    #[test]
    fn folded_matches_the_alesha_bundle() {
        let bu = crate::hf::loopq4::Bundle::open(Path::new(SYNTH3)).expect("the v3 bundle");
        assert_eq!(
            (bu.core_start, bu.core_end, bu.trained, bu.hc, bu.hidden),
            (4, 12, 2, 4, 8)
        );
        assert_eq!(bu.mixers, vec![4, 5, 6, 7, 8, 9, 10, 11]);
        assert!(
            !bu.rms_hat && !bu.match_delta && !bu.pre_folded && bu.coda_loras == 2,
            "v3 flavour: rms_hat {}, match_delta {}, pre_folded {}, coda {}",
            bu.rms_hat,
            bu.match_delta,
            bu.pre_folded,
            bu.coda_loras
        );
        let got = crate::hf::loopq4::folded(&bu, bu.trained, NPHYS3).expect("folding");
        // The fixture's own geometry: pass 1's layer 4 lands on `head(1)` = 12, and the coda's
        // layer 13 on `13 + (passes-1) x core_len` = 21. One pair from each, by name.
        for name in [
            "blk.12.attn_qkv.weight.lora_a",
            "blk.12.attn_qkv.weight.lora_b",
            "blk.21.ssm_out.weight.lora_a",
            "blk.21.ffn_gate_inp.weight.lora_b",
        ] {
            assert!(got.iter().any(|f| f.name == name), "no `{name}`");
        }
        assert!(
            !got.iter().any(|f| f.name.contains("dflash")),
            "a bridge tensor folded into the model"
        );
        compare_folded(got, arrays(FOLD3_JSON, FOLD3_BLOB));
    }

    fn compare_folded(
        got: Vec<crate::hf::loopq4::Folded>,
        want: Vec<(String, Vec<u64>, Vec<f32>)>,
    ) {
        assert_eq!(got.len(), want.len(), "a different number of tensors");
        for f in &got {
            assert!(
                got.iter().filter(|g| g.name == f.name).count() == 1,
                "`{}` twice",
                f.name
            );
        }
        for (name, shape, values) in &want {
            let f = got
                .iter()
                .find(|f| &f.name == name)
                .unwrap_or_else(|| panic!("the loader registers no `{name}`"));
            assert_eq!(&f.shape, shape, "`{name}`: a different shape");
            assert_eq!(
                &f.values.len(),
                &values.len(),
                "`{name}`: a different length"
            );
            let e = relerr(&f.values, values);
            // A `+1` fold and a transpose are data movement, so they hold to the last bit. The
            // gates do not: the reference folds a float64 `tanh` rounded down, the loader a
            // float32 one, and the two differ by an ulp or two at the tanh's own curvature.
            let folded_by_tanh = ["_gs", "_gm", "_dk", "_gamma"]
                .iter()
                .any(|s| name.ends_with(s));
            assert!(
                e < if folded_by_tanh { 1e-6 } else { 1e-7 },
                "`{name}`: the folding differs by {e:e}"
            );
        }
    }

    /// `--loop-depth` below what the bundle was trained to: the deeper passes' gates are in the
    /// file for every depth to share, so unread is the expected state there, not a dropped gate.
    /// The guard used to reject it, which is what killed the first 2-card smoke boot.
    #[test]
    fn a_shallower_depth_reads_fewer_tensors() {
        let bu = crate::hf::loopq4::Bundle::open(Path::new(SYNTH)).expect("the synthetic bundle");
        assert_eq!(bu.trained, 3);
        let deep = crate::hf::loopq4::folded(&bu, 3, NPHYS).expect("the trained depth");
        let short = crate::hf::loopq4::folded(&bu, 2, NPHYS).expect("a shallower depth");
        // The fixture's own geometry, not the published one: `head(p)` is where pass p's entry
        // weights live, and it is `core_end + (p-1) * (core_end - core_start)`.
        let head = |pass: usize| bu.core_end + (pass - 1) * (bu.core_end - bu.core_start);
        let has = |set: &Vec<crate::hf::loopq4::Folded>, n: &str| set.iter().any(|f| f.name == n);
        assert!(
            has(&short, &format!("blk.{}.loop_gs", head(1))),
            "pass 1's gate"
        );
        assert!(
            !has(&short, &format!("blk.{}.loop_gs", head(2))),
            "a shallower depth still folded pass 2's entry gate"
        );
        assert!(
            has(&deep, &format!("blk.{}.loop_gs", head(2))),
            "the trained depth lost pass 2's entry gate"
        );
        // One dropped pass costs its whole slot set of weights and nothing else: an entry's seven
        // (two norms, the low rank's three matrices in two halves, and the two gates) and five per
        // mixer. The mixers' norms and low ranks come from keys without a pass prefix, shared by
        // every pass that runs the layer, so they are still folded - it is the entry's *names*
        // that multiply, which is what `replicate_layer` and this count both have to agree on.
        assert_eq!(
            deep.len() - short.len(),
            7 + 5 * bu.mixers.len(),
            "the depth changed something other than one pass's slot weights"
        );
        // The guard's real subject: the bundle does hold deeper-pass keys, and the shallower
        // folding has to read them as unread rather than refuse the boot. Were there none, the
        // assertion above would be the only thing here and this test would prove nothing.
        let deeper: Vec<String> = bu
            .keys()
            .into_iter()
            .filter(|k| k.starts_with("pass.2."))
            .collect();
        assert!(
            !deeper.is_empty(),
            "the fixture holds no pass-2 keys, so the unread guard went untested"
        );
        // And a key that is none of the three legitimate kinds stays refused: a name the graph
        // would never run is a dropped gate, whatever the depth.
        let bogus = crate::hf::loopq4::Bundle::open(Path::new(SYNTH)).expect("the bundle");
        assert!(
            crate::hf::loopq4::folded(&bogus, 4, NPHYS).is_err(),
            "a pass the bundle does not have folded anyway"
        );
    }

    /// Qwen4-35B-A3B's published geometry (`core 12..28`, mixers before 15/19/23/27, three
    /// passes), which is what the stage boundaries and the cache sizing are argued from.
    fn prod(passes: usize) -> Q4Loop {
        Q4Loop {
            core_start: 12,
            core_end: 28,
            passes,
            n_phys: 40,
            mixers: vec![15, 19, 23, 27],
            hc: 4,
            hidden: 2048,
            eps: 1e-6,
            rms_hat: true,
            match_delta: true,
            bundle: String::new(),
        }
    }

    /// The slot numbering: an entry and its mixers where the loader put them, the physical layer
    /// every slot runs, and the layer type a slot inherits (the `interval` argument of
    /// `hf::loopq4::apply`, which is what makes the engine's own rules read the right answer).
    #[test]
    fn slots_number_the_core_again() {
        let lp = prod(3);
        assert_eq!((lp.core_len(), lp.n_slots(), lp.extra_end()), (16, 72, 60));
        assert_eq!((lp.head(1), lp.head(2)), (28, 44));
        // The prelude and the coda are the backbone's own slots.
        for il in 0..12 {
            assert_eq!(
                (lp.phys(il), lp.is_entry(il), lp.mixer_at(il)),
                (il, None, None)
            );
        }
        for (p, pass) in [(1, 0usize), (2, 1)] {
            assert_eq!(lp.is_entry(lp.head(p)), Some(pass + 1));
            for ip in 12..28 {
                let il = lp.slot(p, ip);
                assert_eq!(lp.phys(il), ip, "slot {il} runs layer {ip} in pass {p}");
                // An entry is at a pass's head; a mixer sits where its layer does, and no
                // other slot is either.
                let m = lp.mixers.contains(&ip);
                assert_eq!(
                    lp.mixer_at(il).is_some(),
                    m && il != lp.head(p),
                    "slot {il}"
                );
                assert_eq!(lp.is_entry(il).is_some(), il == lp.head(p), "slot {il}");
            }
        }
        // The coda: `core_end` again, and no anchor (it re-enters nothing).
        for il in 60..72 {
            assert_eq!(lp.phys(il), il - 32, "the coda's slot {il}");
            assert_eq!((lp.is_entry(il), lp.mixer_at(il)), (None, None));
        }
        // A slot's layer type is its physical layer's: both are multiples of the interval.
        let interval = 4;
        for p in 1..3 {
            for ip in 12..28 {
                let il = lp.slot(p, ip);
                assert_eq!((il + 1) % interval, (ip + 1) % interval, "slot {il}");
            }
        }
        // The anchor lives in the stage that runs the core's first slot, and is needed by every
        // stage that reaches a later pass's head.
        assert!(lp.produces(&(0..24)));
        assert_eq!(lp.aux(&(0..24)), (false, true));
        assert_eq!(lp.aux(&(24..44)), (true, true));
        assert_eq!(lp.aux(&(44..64)), (true, false));
        assert_eq!(lp.aux(&(64..72)), (false, false));
        // Every pass of the `24 20 20 8` split sits in one stage, so no entry's `s_prev` or a
        // mixer's `m_src` is a tensor another stage holds.
        for layers in [0..24, 24..44, 44..64, 64..72] {
            assert!(lp.passes_whole(&layers), "layers {layers:?}");
        }
        // A boundary inside a pass (slot 36 cuts pass 1's [28, 44)) would need two stages'
        // tensors for one entry, which `hc_layers` refuses rather than tracing wrong numbers.
        for layers in [36..52, 24..40, 0..36, 44..59] {
            assert!(
                !lp.passes_whole(&layers),
                "layers {layers:?} straddles a pass"
            );
        }
        // The `28 16 16 12` split: one stage per pass, and the prelude with pass 0.
        assert!(lp.passes_whole(&(0..28)));
        assert!(lp.passes_whole(&(28..44)));
        assert!(lp.passes_whole(&(44..60)));
        assert!(lp.passes_whole(&(60..72)));
        // A stage holding two whole passes is fine for the graph (it is the caches it cannot
        // hold, which is the `Layout`'s and not this predicate's problem).
        assert!(lp.passes_whole(&(0..60)));
        assert!(lp.passes_whole(&(0..72)));
        // Two passes: one re-entry, so a shorter chain of stages needing the anchor.
        let lp = prod(2);
        assert_eq!((lp.n_slots(), lp.extra_end()), (56, 44));
        assert_eq!(lp.is_entry(28), Some(1));
        assert_eq!(lp.mixer_at(31), Some(0));
        assert_eq!(lp.aux(&(24..56)), (true, false));
    }

    /// Flash-Next's published geometry (`core 16..32`, one extra pass, a mixer before every core
    /// layer), which is what a 4-card split of eight stages runs.
    fn flash(passes: usize) -> Q4Loop {
        Q4Loop {
            core_start: 16,
            core_end: 32,
            passes,
            n_phys: 48,
            mixers: (16..32).collect(),
            hc: 4,
            hidden: 4096,
            eps: 1e-6,
            rms_hat: false,
            match_delta: false,
            bundle: String::new(),
        }
    }

    /// What [`crate::model::core::Executor::hand_off`] needs at every stage boundary: a stage
    /// that takes a channel has a neighbour before it that hands that channel on.
    fn channels_chain(lp: &Q4Loop, stages: &[std::ops::Range<usize>]) {
        for w in stages.windows(2) {
            assert_eq!(w[0].end, w[1].start, "test's stages are not contiguous");
            assert!(
                !lp.aux(&w[1]).0 || lp.aux(&w[0]).1,
                "anchor: stage {:?} takes it, {:?} does not hand it on",
                w[1],
                w[0]
            );
            assert!(
                !lp.prev(&w[1]).0 || lp.prev(&w[0]).1,
                "s_prev: stage {:?} takes it, {:?} does not hand it on",
                w[1],
                w[0]
            );
        }
    }

    /// A pass cut across stages: the anchor is carried through the stages between its producer
    /// and its reader, and the pass's `s_prev` crosses the boundary inside the pass. The
    /// 4-card shape that a `16 16 16 16` core wanted before [`Q4Loop::prev`] existed.
    #[test]
    fn a_cut_pass_hands_its_anchor_and_s_prev_across_stages() {
        let lp = flash(2);
        assert_eq!(lp.n_slots(), 64);
        let stages: Vec<std::ops::Range<usize>> = (0..8).map(|s| s * 8..(s + 1) * 8).collect();
        channels_chain(&lp, &stages);
        assert_eq!(
            stages
                .iter()
                .map(|l| (lp.aux(l), lp.prev(l)))
                .collect::<Vec<_>>(),
            vec![
                ((false, false), (false, false)), // [0, 8): the prelude
                ((false, false), (false, false)), // [8, 16): up to the core
                ((false, true), (false, false)),  // [16, 24): the anchor's producer
                ((true, true), (false, false)),   // [24, 32): carries the anchor to the entry
                ((true, false), (false, true)),   // [32, 40): pass 1's entry, hands `s_prev` on
                ((false, false), (true, false)),  // [40, 48): its mixers read the carried value
                ((false, false), (false, false)), // [48, 56): the coda
                ((false, false), (false, false)), // [56, 64): the coda's end
            ]
        );
        // The cuts hold for any even split of the slots, and for three passes (where pass 1's
        // `s_prev` must reach past a stage holding pass 2's entry).
        for width in [4, 6, 8, 12, 16, 24] {
            let stages: Vec<_> = (0..lp.n_slots() / width)
                .map(|s| s * width..(s + 1) * width)
                .collect();
            channels_chain(&lp, &stages);
        }
        let lp = flash(3);
        assert_eq!((lp.n_slots(), lp.head(1), lp.head(2)), (80, 32, 48));
        for width in [4, 8, 10, 16, 20] {
            let stages: Vec<_> = (0..lp.n_slots() / width)
                .map(|s| s * width..(s + 1) * width)
                .collect();
            channels_chain(&lp, &stages);
        }
        // Qwen4-35B-A3B's published geometry, split unevenly (what the autosplit searches over).
        let lp = prod(3);
        for stages in [
            [0..12, 12..28, 28..44, 44..60, 60..72].as_slice(),
            &[0..18, 18..36, 36..54, 54..72][..],
            &[0..16, 16..32, 32..48, 48..64, 64..72][..],
            &[0..13, 13..29, 29..45, 45..61, 61..72][..],
        ] {
            channels_chain(&lp, stages);
        }
    }

    /// The graph side, over the folded tensors: the entry's two-half low rank, the per-stream
    /// norms and RMS matches, and the mixers chained to a pass's exit, at 1e-4 of the reference.
    #[test]
    fn entry_and_mixers_match_the_reference_chain() {
        run_chain(CHAIN_JSON, CHAIN_BLOB, FOLD_JSON, FOLD_BLOB);
    }

    /// The same contract over the v3 fixture: `ns x rms(af)` as `s_hat`, the low-rank products
    /// injected raw, and the folded LoRA pairs' orientation against `x @ A @ B`.
    #[test]
    fn alesha_chain_and_loras_match_the_reference() {
        run_chain(CHAIN3_JSON, CHAIN3_BLOB, FOLD3_JSON, FOLD3_BLOB);
    }

    fn run_chain(cj: &str, cb: &[u8], fj: &str, fb: &[u8]) {
        let chain = arrays(cj, cb)
            .into_iter()
            .map(|(n, s, v)| (n, (s, v)))
            .collect::<std::collections::HashMap<_, _>>();
        let fold = arrays(fj, fb);
        let meta: Json = serde_json::from_str(cj).unwrap();
        let (n, hc, hidden) = (
            meta["nt"].as_u64().unwrap() as i64,
            meta["meta"]["hc_count"].as_u64().unwrap() as usize,
            meta["meta"]["hidden_size"].as_u64().unwrap() as usize,
        );
        let (passes, mixers) = (
            meta["meta"]["num_passes"].as_u64().unwrap() as usize,
            meta["meta"]["mixer_layers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>(),
        );
        let lp = Q4Loop {
            core_start: meta["meta"]["core_start"].as_u64().unwrap() as usize,
            core_end: meta["meta"]["core_end"].as_u64().unwrap() as usize,
            passes,
            n_phys: 16,
            mixers: mixers.clone(),
            hc,
            hidden,
            eps: 1e-6,
            rms_hat: meta["meta"]
                .get("s_hat_mode")
                .and_then(Json::as_str)
                .map(|m| m == "rms_match")
                .unwrap_or(true),
            match_delta: meta["meta"]
                .get("delta_rms_match")
                .and_then(Json::as_bool)
                .unwrap_or(true),
            bundle: String::new(),
        };
        let d = lp.dim();
        assert_eq!(d, (hc * hidden) as i64);

        let dev = device_by_kind(DeviceKind::Cpu).expect("a CPU backend");
        let mut cpu = dev.init().unwrap();
        let ctx = Context::new(2048, 2048);
        // Every leaf the graph reads: the two seeded streams and all 54 folded tensors. They all
        // exist before the allocation, which is what ggml's `alloc_ctx_tensors` covers; a weight
        // made after it would reach the compute unbacked.
        let mut leaves: Vec<(Tensor, &Vec<f32>)> = Vec::new();
        let (anchor, s0) = (
            ctx.new_tensor(types::F32, &[d, n]),
            ctx.new_tensor(types::F32, &[d, n]),
        );
        leaves.push((anchor, &chain["anchor"].1));
        leaves.push((s0, &chain["s_0"].1));
        let mut ts: std::collections::HashMap<String, Tensor> = Default::default();
        for (nme, shape, values) in &fold {
            let ne: Vec<i64> = shape.iter().map(|&x| x as i64).collect();
            let t = ctx.new_tensor(types::F32, &ne);
            leaves.push((t, values));
            ts.insert(nme.clone(), t);
        }
        let w = |nme: String| {
            *ts.get(&nme)
                .unwrap_or_else(|| panic!("the folding registered no `{nme}`"))
        };
        let entries: Vec<EntryW> = (1..passes)
            .map(|p| {
                let h = lp.head(p);
                EntryW {
                    norm_s: w(format!("blk.{h}.loop_norm_s")),
                    norm_a: w(format!("blk.{h}.loop_norm_a")),
                    a1: w(format!("blk.{h}.loop_entry_a1")),
                    a2: w(format!("blk.{h}.loop_entry_a2")),
                    b: w(format!("blk.{h}.loop_entry_b")),
                    gs: w(format!("blk.{h}.loop_gs")),
                    gm: w(format!("blk.{h}.loop_gm")),
                }
            })
            .collect();
        let mut mixers_w: Vec<(usize, usize, MixerW)> = Vec::new();
        for p in 1..passes {
            for &m in &mixers {
                let s = lp.slot(p, m);
                mixers_w.push((
                    p,
                    m,
                    MixerW {
                        norm: w(format!("blk.{s}.loop_mix_norm")),
                        a: w(format!("blk.{s}.loop_mix_a")),
                        b: w(format!("blk.{s}.loop_mix_b")),
                        dk: w(format!("blk.{s}.loop_mix_dk")),
                        gamma: w(format!("blk.{s}.loop_mix_gamma")),
                    },
                ));
            }
        }
        // The bundle's LoRA pair, run the way `Model::mm` runs it: `mul_mat(b, mul_mat(a, x))`
        // of the folded siblings, against the reference's `x @ a_t @ b_eff_t`. The fixture's
        // probe is the pass-1 slot of its first core layer (v3 bundles only; the v1 fixture
        // has no adapters).
        let lora = match (chain.get("lora_x"), chain.get("lora_y")) {
            (Some((sx, xv)), Some((sy, yv))) => {
                let (ntok, n_in) = (sx[0] as i64, sx[1] as i64);
                let sl = lp.slot(1, lp.core_start);
                let (a, b) = (
                    w(format!("blk.{sl}.attn_qkv.weight.lora_a")),
                    w(format!("blk.{sl}.attn_qkv.weight.lora_b")),
                );
                let x = ctx.new_tensor(types::F32, &[n_in, ntok]);
                leaves.push((x, xv));
                let y = ctx.cont(ctx.mul_mat(b, ctx.mul_mat(a, x)));
                Some((y, sy.clone(), yv.clone()))
            }
            (None, None) => None,
            _ => panic!("the fixture holds one half of the LoRA probe"),
        };
        ctx.alloc_tensors(dev.buffer_type()).unwrap();
        for (t, v) in &leaves {
            t.set_f32(v);
        }
        // The chain the reference ran: an entry per extra pass, its mixers in the core's order,
        // and the pass's exit as the next entry's `s_prev` (the core itself being identity here,
        // which is all a test of the sidecar's maths can and should assume of it).
        // The chain the reference ran, and beside it the same chain stage by stage: the norms, the
        // low-rank product before its RMS match, the match after it. `entry`/`mixer` recompose
        // these themselves, so a number that fails here while its stage passes is a composition
        // bug, and one that fails there too names the stage. The stages are separate nodes, which
        // is what makes ggml compute them at all.
        // Every leaf is read back through `cont`: a `reshape` view shares its parent's compute
        // buffer, which ggml recycles after the parent's last consumer, so two views of different
        // stages can end up at one address and each report the other's numbers.
        let mut outs: Vec<(String, Tensor)> = Vec::new();
        let mut manual: Vec<(String, Tensor)> = Vec::new();
        let mut s_prev = s0;
        for p in 1..passes {
            let ew = entries[(p - 1) as usize];
            let (a3, s3) = (lp.cut(&ctx, anchor, n), lp.cut(&ctx, s_prev, n));
            let (ns3, na3) = (lp.norm(&ctx, s3, ew.norm_s), lp.norm(&ctx, a3, ew.norm_a));
            // The low rank leaves the GEMMs flat and is cut per stream before its RMS match:
            // `rms_match` divides a `[1, hc, n]` ratio into `[hidden, hc, n]` streams, and ggml
            // repeats a smaller tensor onto a larger one, never the other way round.
            let dpre = lp.cut(
                &ctx,
                ctx.mul_mat(
                    ew.b,
                    ctx.add(
                        ctx.mul_mat(ew.a1, lp.flat(&ctx, ns3, n)),
                        ctx.mul_mat(ew.a2, lp.flat(&ctx, na3, n)),
                    ),
                ),
                n,
            );
            let (shat3, dmatch3) = (
                if lp.rms_hat {
                    lp.rms_match(&ctx, ns3, a3)
                } else {
                    ctx.mul(ns3, lp.rms(&ctx, a3))
                },
                if lp.match_delta {
                    lp.rms_match(&ctx, dpre, a3)
                } else {
                    dpre
                },
            );
            for (key, t) in [
                (format!("ns_p{p}"), lp.flat(&ctx, ns3, n)),
                (format!("na_p{p}"), lp.flat(&ctx, na3, n)),
                (format!("shat_p{p}"), lp.flat(&ctx, shat3, n)),
                (format!("dpre_p{p}"), lp.flat(&ctx, dpre, n)),
                (format!("dmatch_p{p}"), lp.flat(&ctx, dmatch3, n)),
            ] {
                outs.push((key, ctx.cont(t)));
            }
            // Beside the adapter's node, the same expression built by hand from the probes and
            // bare ops. The two share no code, so if they disagree the adapter built the wrong
            // node, and if they agree while both differ from numpy the expression is the fault.
            let hand = ctx.add(
                a3,
                ctx.add(
                    ctx.mul(ctx.sub(shat3, a3), lp.gate(&ctx, ew.gs)),
                    ctx.mul(dmatch3, lp.gate(&ctx, ew.gm)),
                ),
            );
            manual.push((format!("entry_p{p}"), ctx.cont(lp.flat(&ctx, hand, n))));
            let e = lp
                .entry(&ctx, &ew, anchor, s_prev, n)
                .expect("the entry's graph");
            outs.push((format!("entry_p{p}"), ctx.cont(e)));
            let mut h = e;
            for &m in &mixers {
                let (_, _, mw) = mixers_w
                    .iter()
                    .find(|(q, l, _)| *q == p && *l == m)
                    .expect("the folding's mixer");
                let x3 = lp.cut(&ctx, h, n);
                let u3 = lp.norm(&ctx, lp.cut(&ctx, s_prev, n), mw.norm);
                let mpre = lp.cut(
                    &ctx,
                    ctx.mul_mat(mw.b, ctx.mul_mat(mw.a, lp.flat(&ctx, u3, n))),
                    n,
                );
                let mdmatch_p = if lp.match_delta {
                    lp.rms_match(&ctx, mpre, x3)
                } else {
                    mpre
                };
                for (key, t) in [
                    (format!("mu_p{p}_L{m}"), lp.flat(&ctx, u3, n)),
                    (format!("mdpre_p{p}_L{m}"), lp.flat(&ctx, mpre, n)),
                    (format!("mdmatch_p{p}_L{m}"), lp.flat(&ctx, mdmatch_p, n)),
                ] {
                    outs.push((key, ctx.cont(t)));
                }
                let mdmatch = if lp.match_delta {
                    lp.rms_match(&ctx, mpre, x3)
                } else {
                    mpre
                };
                let hand = ctx.add(
                    ctx.mul(x3, lp.gate(&ctx, mw.dk)),
                    ctx.mul(mdmatch, lp.gate(&ctx, mw.gamma)),
                );
                manual.push((format!("mix_p{p}_L{m}"), ctx.cont(lp.flat(&ctx, hand, n))));
                h = lp.mixer(&ctx, mw, h, s_prev, n).expect("a mixer's graph");
                outs.push((format!("mix_p{p}_L{m}"), ctx.cont(h)));
            }
            outs.push((format!("core_exit_p{p}"), ctx.cont(h)));
            s_prev = h;
        }
        let mut g = ctx.new_graph(2048);
        for list in [&outs, &manual] {
            for (_, t) in list {
                g.expand(*t);
            }
        }
        if let Some((y, _, _)) = &lora {
            g.expand(*y);
        }
        ctx.alloc_graph(&g, ComputeAllocator::new(dev.buffer_type()))
            .unwrap();
        cpu.compute(&g).expect("the loop's graph");
        let nt = meta["nt"].as_u64().unwrap();
        let graph_of = |name: &str| outs.iter().find(|(k, _)| k == name).map(|(_, t)| *t);
        let mut bad: Vec<String> = Vec::new();
        let mut split: Vec<String> = Vec::new();
        for (key, t) in &manual {
            let adapter = graph_of(key).expect("the adapter's node for this stage");
            let (h, a) = (t.to_f32(), adapter.to_f32());
            let (_shape, want) = &chain[key];
            let (hand_adapter, hand_ref, adapter_ref) =
                (relerr(&h, &a), relerr(&h, want), relerr(&a, want));
            split.push(format!(
                "  `{key}`: hand-vs-adapter {hand_adapter:e}, hand-vs-numpy {hand_ref:e}, \
                 adapter-vs-numpy {adapter_ref:e}"
            ));
        }
        for (key, t) in &outs {
            let (shape, want) = &chain[key];
            assert_eq!(shape, &vec![nt, d as u64], "`{key}`");
            let got = t.to_f32();
            let e = relerr(&got, want);
            if e >= 1e-4 {
                let big = |v: &Vec<f32>| v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                bad.push(format!(
                    "  `{key}`: relerr {e:e}, max graph {} vs ref {}, graph {:?} ref {:?}",
                    big(&got),
                    big(want),
                    &got[..got.len().min(4)],
                    &want[..want.len().min(4)],
                ));
            }
        }
        if let Some((y, shape, want)) = &lora {
            let got = y.to_f32();
            assert_eq!(
                got.len(),
                (shape[0] * shape[1]) as usize,
                "the LoRA pair's y"
            );
            let e = relerr(&got, want);
            assert!(e < 1e-6, "the LoRA pair `x @ A @ B`: relerr {e:e}");
        }
        // Reported unconditionally: the split between the three comparisons is the answer.
        println!("HAND vs ADAPTER vs NUMPY:\n{}", split.join("\n"));
        assert!(
            bad.is_empty(),
            "{} of {} tensors differ from the reference:\n{}",
            bad.len(),
            outs.len(),
            bad.join("\n")
        );
    }
}
