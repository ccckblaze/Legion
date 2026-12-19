//! Where a model runs: the devices of its pipeline stages, which layers each stage runs, and
//! where every tensor goes (see [`crate::model::core::Executor`] for stages and
//! [`crate::residency`] for the routed experts).
//!
//! - One stage per device. A layer's weights, KV cache and states live on its stage's device;
//!   the output head and the MTP head on the last one.
//!   A looped core breaks that rule on purpose ([`loop_split`]): a token runs its core once per
//!   pass, so one GPU takes a stage at the core and a stage at each extra pass, and reads one
//!   copy of every layer it owns ([`Layout::loop_share`]). Every other model keeps one.
//! - With several stages the token embeddings go to pinned host memory every GPU reads (the
//!   first stage embeds the prompt, the MTP head on the last embeds its drafts; a few rows per
//!   token), and so do the RoPE frequency factors every attention layer reads; the bounded
//!   host tier's one GPU does the same ([`embd_on_host`]) for VRAM slots. A model whose
//!   LM head is its embeddings (tied, Gemma 4) also gets a copy of them on the last GPU as
//!   `output.weight` ([`HEAD_COPY`]): the head reads every row each step, which over the host
//!   link cost more than the rest of a decode step.
//! - Routed experts stay in VRAM, or go to a pinned host arena on the GPUs' NUMA node
//!   ([`ExpertMode`]); the per-layer n-gram embedding table always stays mapped on the host.

use std::ops::Range;

use super::{LmConfig, LoadError};
use crate::ggml::{Backend, BufferType, Device, DeviceKind, device_by_kind, devices};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::core::{Hparams, Model, Placement};
use crate::residency::ExpertMode;
use crate::weights::Weights;

pub(super) struct Layout {
    /// Per stage: its device (`None`: the CPU) and the layers it runs.
    pub stages: Vec<(Option<Device>, Range<usize>)>,
    /// Per stage: the CUDA ordinal of the GPU under it (`None` for the CPU, or for a meta device
    /// of its own). Several stages can share one GPU ([`loop_split`]), so a stage index is not a
    /// GPU index: everything that bills a GPU - the arenas, their NUMA nodes, the expert cache's
    /// budget, the residency's device - reads this and not the stage number.
    pub gpu: Vec<Option<usize>>,
    pub mode: ExpertMode,
    /// Per stage: the pinned host arena its layers' experts load into, and its NUMA node.
    pub arenas: Option<Vec<(BufferType, u32)>>,
    /// Pinned host memory every GPU reads (the token embeddings of a multi-stage layout, or of
    /// the bounded host tier's one GPU: [`embd_on_host`]).
    pub shared_host: Option<BufferType>,
    pub host: BufferType,
    /// Tensor parallelism: the devices under the one stage's meta device (else empty).
    pub tp_devices: Vec<Device>,
    /// A model whose LM head is its token embeddings (Gemma 4), over several GPUs: a copy of
    /// the embeddings on the last stage's GPU as `output.weight` ([`HEAD_COPY`]), so decode
    /// steps read the head from VRAM, not from the shared pinned host copy over the link.
    pub head_copy: bool,
    /// A model split over two machines (#562): this one's share; its tensors only load.
    pub node: Option<super::node::Share>,
    /// `--glm-parallel-decode` took: GLM over several GPUs, its experts in one arena split by
    /// the owning GPU's node, cached on the GPUs.
    pub glm_par: bool,
    /// Routed-expert stacks in device memory whatever the mode: GLM-5.3-Flash's BF16 MTP
    /// experts when the head drafts (#560), which the expert tier does not run. On an
    /// integrated GPU that is the memory a host arena would take, without a cache copy.
    pub device_exps: Vec<String>,
}

/// The tied head's device copy for a multi-stage layout: `(name, source)` for the loader
/// ([`crate::load_io::Options::aliases`]).
pub const HEAD_COPY: (&str, &str) = ("output.weight", "token_embd.weight");

/// Whether one stage's token embeddings (and the other [`SHARED`] tensors) go to pinned host
/// memory as a multi-stage layout's do: the bounded host tier's machine and model (`tier`,
/// [`super::ssd_tier::host_tier_wanted`]) with an LM head of its own (`untied`: a tied head
/// would read every row over the host link each step), unless `LEGION_DEBUG_EMBD_DEVICE`
/// (`keep`, an A/B switch) keeps them in VRAM. A step reads only its tokens' rows (a few KiB
/// each); Qwen3.8-Flash-Next's Q8_0 table is 644 MiB of the 4090's VRAM, ~210 expert slots.
/// Strata keeps it in mapped host memory too.
pub(super) fn embd_on_host(n_stages: usize, tier: bool, untied: bool, keep: bool) -> bool {
    n_stages == 1 && tier && untied && !keep
}

/// Tensors outside the layers that layers of any stage read: in memory every GPU reads when
/// there are several stages.
const SHARED: &[&str] = &["token_embd.weight", "rope_freqs.weight"];

/// The bytes of a `--spec-draft` head's tensors (`head`) stage `stage`'s device holds, by
/// where the head's load puts them (`stage_of`: [`Layout::mtp_device_stage`], #1394).
pub(super) fn mtp_stage_bytes(
    head: &[TensorInfo],
    stage_of: impl Fn(&str) -> Option<usize>,
    stage: usize,
) -> u64 {
    head.iter()
        .filter(|t| stage_of(&t.name) == Some(stage))
        .map(|t| t.size)
        .sum()
}

/// The BF16 routed-expert stacks of the blocks past the decoder's `n_layer` (GLM-5.3-Flash's
/// MTP block as the NVFP4 release ships it, #560).
pub(super) fn mtp_bf16_experts(tensors: &[TensorInfo], n_layer: usize) -> Vec<String> {
    tensors
        .iter()
        .filter(|t| {
            t.ggml_type == crate::ggml::types::BF16
                && t.name.contains("_exps.")
                && layer_of(&t.name).is_some_and(|il| il >= n_layer)
        })
        .map(|t| t.name.clone())
        .collect()
}

/// The layer index of a tensor name (`blk.<il>.`), if it belongs to a layer.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Split points for `n` stages over layers with `bytes[il]` device bytes each, the last stage
/// also holding `last_extra` bytes: each stage takes layers until it reaches its share of the
/// total. Returns the first layer of every stage after the first.
pub(super) fn auto_split(bytes: &[u64], last_extra: u64, n: usize) -> Vec<usize> {
    let n_layer = bytes.len();
    if n <= 1 || n_layer < n {
        return Vec::new();
    }
    let total: u64 = bytes.iter().sum::<u64>() + last_extra;
    let share = total as f64 / n as f64;
    let mut cuts = Vec::new();
    let mut acc = 0u64;
    for (il, &b) in bytes.iter().enumerate() {
        let stage = cuts.len();
        if stage + 1 < n
            && il > cuts.last().copied().unwrap_or(0)
            && (acc + b / 2) as f64 > share * (stage + 1) as f64
            && n_layer - il >= n - stage - 1
        {
            cuts.push(il);
        }
        acc += b;
    }
    // Too few cuts (tiny models): spread the rest evenly at the end.
    while cuts.len() + 1 < n {
        let first = cuts.last().map_or(1, |&c| c + 1);
        cuts.push(first.min(n_layer - (n - 1 - cuts.len())));
    }
    cuts
}

/// The automatic split of a layout over `n` stages: by bytes ([`auto_split`]), or with
/// `last_extra_layers > 0` (`--split-last-extra`) by layers, the last stage counted as also
/// doing that many layers' worth of other work per step ([`super::pipe_split::mtp_split`],
/// which takes the layers as equal).
pub(super) fn auto_cuts(
    bytes: &[u64],
    last_extra: u64,
    n: usize,
    last_extra_layers: f64,
) -> Vec<usize> {
    if last_extra_layers > 0.0 {
        super::pipe_split::mtp_split(bytes.len(), n, last_extra_layers)
    } else {
        auto_split(bytes, last_extra, n)
    }
}

/// The stages' layer ranges for split points `cuts`.
#[cfg(test)]
pub(super) fn ranges(n_layer: usize, cuts: &[usize]) -> Result<Vec<Range<usize>>, String> {
    ranges_in(0..n_layer, cuts)
}

/// The CUDA ordinal of a ggml CUDA device (`CUDA<n>`), `None` for any other.
pub(super) fn cuda_ordinal(dev: Device) -> Option<usize> {
    dev.name().strip_prefix("CUDA")?.parse().ok()
}

/// A looped core's split points and stage -> GPU map, so an extra pass's slots sit on the GPU
/// running the pass that owns their layer ([`Layout::loop_share`],
/// [`crate::model::qwen4::loopq4::Q4Loop::owner`]) and the model loads one copy of every physical
/// layer instead of one per pass.
///
/// A token runs the core once per pass, so a core layer's slots are `core_len` apart in the
/// pipeline: one block of them at the core, and one block at each extra pass. The split gives
/// each of the core's `k` GPUs a group of consecutive core layers *and* that group's block in
/// every pass - two stages, one GPU, one stack of weights, cached experts and arena rows serving
/// them all. The passes keep their own KV and states, which is what a loop genuinely costs
/// (docs/ac922-q4-loop-adapter.md 26's line 3). The layers that run once - the prelude before the
/// core and the coda after it - go to the `g - k` GPUs the core leaves over.
///
/// `k` minimises the busiest GPU's slot count. `None` when that is what the plain split already
/// does (one GPU, which holds the passes whatever the split), or when the blocks do not fit the
/// GPUs left for them: the caller then keeps the plain split, and [`Layout::loop_share_note`]
/// says what it costs. Two GPUs ask for it too: an even split there cuts the core itself in
/// halves (the 2-card boot of docs/ac922-q4-loop-adapter.md 28), which is what separates the
/// passes from their owners.
pub(super) fn loop_split(
    lp: &crate::model::qwen4::loopq4::Q4Loop,
    g: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let (passes, core_len, n) = (lp.passes, lp.core_len(), lp.n_slots());
    if g < 2 || passes < 2 || core_len < 2 {
        return None;
    }
    // The layers a token runs once, in the runs they come in (a looped model whose core is the
    // whole model has none, and every GPU then takes part of the core).
    let mut runs = Vec::new();
    if lp.core_start > 0 {
        runs.push(0..lp.core_start);
    }
    if lp.extra_end() < n {
        runs.push(lp.extra_end()..n);
    }
    let unique: usize = runs.iter().map(|r| r.len()).sum();
    // Each core GPU holds a group of `ceil(core_len / k)` layers for every pass; the rest divide
    // what runs once. The best `k` is the one whose busiest GPU runs the fewest slots.
    let mut best: Option<(usize, usize)> = None;
    for k in 1..=g.min(core_len) {
        let rest = g - k;
        if unique > 0 && rest == 0 {
            continue;
        }
        let cost = (core_len.div_ceil(k) * passes).max(if unique == 0 { 0 } else { unique.div_ceil(rest) });
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, k));
        }
    }
    let (target, k) = best?;
    let core_devs: Vec<usize> = ((g - k)..g).collect();
    let rest_devs: Vec<usize> = (0..g - k).collect();
    // The core's groups: consecutive physical layers, the odd ones first, so no group is a
    // whole layer bigger than another and every pass cuts at the same physical offsets.
    let mut groups = Vec::with_capacity(k);
    let (each, odd) = (core_len / k, core_len % k);
    let mut at = lp.core_start;
    for j in 0..k {
        let len = each + usize::from(j < odd);
        groups.push(at..at + len);
        at += len;
    }
    // Where every stage starts, and the GPU under it, in the order the pipeline meets them.
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut load = vec![0usize; g];
    for r in &runs {
        if rest_devs.is_empty() {
            return None;
        }
        // One block per GPU left for it, as even as the run divides; a run longer than the
        // GPUs times `target` cannot be placed without a GPU going over, which is the split
        // being wrong for this model, not the search.
        let n_dev = rest_devs.len().min(r.len().max(1));
        let (base, extra) = (r.len() / n_dev, r.len() % n_dev);
        let mut at = r.start;
        for (i, &d) in rest_devs.iter().take(n_dev).enumerate() {
            let len = base + usize::from(i < extra);
            if len == 0 || len > target || load[d] + len > target {
                return None;
            }
            starts.push((at, d));
            load[d] += len;
            at += len;
        }
        if at != r.end {
            return None;
        }
    }
    for pass in 0..passes {
        // Pass 0 runs the core at its own place in the layers; pass `p` runs it again at
        // `lp.head(p)`, which is where the bundle numbers that pass's copy.
        let base = if pass == 0 { lp.core_start } else { lp.head(pass) };
        for (j, grp) in groups.iter().enumerate() {
            let d = core_devs[j];
            let len = grp.len();
            if load[d] + len > target {
                return None;
            }
            starts.push((base + (grp.start - lp.core_start), d));
            load[d] += len;
        }
    }
    starts.sort_unstable();
    // Blocks on one GPU that meet at a boundary are one stage: the load passes that card's
    // layer range over once. (A card whose blocks are not adjacent stays two stages, which is
    // the point: the pipeline runs them at different depths.)
    starts.dedup_by(|a, b| a.1 == b.1);
    // The blocks tile the model's slots in order, from the first to the last, and every GPU runs
    // at least one and no more than the share the search aimed at.
    let ends: Vec<usize> = starts
        .iter()
        .skip(1)
        .map(|(s, _)| *s)
        .chain(std::iter::once(n))
        .collect();
    if starts.first().is_none_or(|(s, _)| *s != 0)
        || starts.iter().zip(&ends).any(|((s, _), &e)| e <= *s)
        || ends.windows(2).any(|w| w[0] >= w[1])
        || starts.iter().zip(&ends).map(|((s, _), &e)| e - *s).sum::<usize>() != n
        || load.iter().any(|l| *l == 0 || *l > target)
    {
        return None;
    }
    let cuts = starts.iter().skip(1).map(|(s, _)| *s).collect();
    let devs = starts.iter().map(|(_, d)| *d).collect();
    Some((cuts, devs))
}

/// The stages' layer ranges over `span` (a node's share, [`super::node`]) for split points
/// `cuts`.
pub(super) fn ranges_in(span: Range<usize>, cuts: &[usize]) -> Result<Vec<Range<usize>>, String> {
    let mut out = Vec::new();
    let mut start = span.start;
    for &c in cuts.iter().chain(std::iter::once(&span.end)) {
        if c <= start || c > span.end {
            return Err(format!(
                "layer split {cuts:?}: stage boundaries must rise within {}..{}",
                span.start + 1,
                span.end
            ));
        }
        out.push(start..c);
        start = c;
    }
    Ok(out)
}

impl Layout {
    pub fn plan(cfg: &LmConfig, gguf: &GgufFile) -> Result<Self, LoadError> {
        let hp = Hparams::from_gguf(gguf)?;
        let host = device_by_kind(DeviceKind::Cpu)
            .ok_or_else(|| LoadError::Device("no CPU device".into()))?
            .buffer_type();
        // Where the routed experts go: `--host-experts` is `--experts host`.
        let mut mode = match cfg.residency.mode {
            ExpertMode::Auto if cfg.host_experts => ExpertMode::Host,
            m => m,
        };
        // The split points and, with them, the GPU under each stage. `--layer-split` and
        // `--stage-dev` say so directly; a looped core over three or more GPUs asks for
        // [`loop_split`], which puts a core group's passes on one GPU so the extra passes read
        // one copy of the backbone; else the layers split evenly over `--gpus` by bytes and one
        // stage per GPU follows.
        let looped = (cfg.loop_share
            && cfg.gpus > 1
            && cfg.layer_split.is_empty()
            && cfg.stage_dev.is_empty()
            && cfg.node.is_none())
        .then(|| crate::model::qwen4::params(&hp).and_then(|q| q.lp.clone()))
        .flatten();
        let lp_split = looped.as_ref().and_then(|l| loop_split(l, cfg.gpus));
        let (splits, stage_dev): (Vec<usize>, Option<Vec<usize>>) =
            if !cfg.stage_dev.is_empty() {
                (cfg.layer_split.clone(), Some(cfg.stage_dev.clone()))
            } else if !cfg.layer_split.is_empty() {
                (cfg.layer_split.clone(), None)
            } else if let Some((c, d)) = &lp_split {
                (c.clone(), Some(d.clone()))
            } else {
                (Vec::new(), None)
            };
        if let Some(d) = &stage_dev {
            if d.len() != splits.len() + 1 {
                return Err(LoadError::Device(format!(
                    "--stage-dev names {} GPUs for {} stages",
                    d.len(),
                    splits.len() + 1
                )));
            }
        }
        let n_stages = splits.len() + 1;
        if cfg.tp > 1 {
            let ple = gguf.tensor("per_layer_token_embd.weight").is_some();
            return Self::plan_tp(cfg, &hp, ple, host);
        }
        // Stages and their helpers take CUDA0, CUDA1, ... by stage index.
        if cfg.first_gpu > 0 {
            return Err(LoadError::Device(
                "a replica on other GPUs than CUDA0 needs --tp 2 or more".into(),
            ));
        }
        let devs: Vec<Option<Device>> = match cfg.device {
            super::DeviceChoice::Cpu => {
                // One memory: only the cache mode means anything (its host-copy backing, for
                // tests of the residency path).
                if mode != ExpertMode::Cache {
                    mode = ExpertMode::Device;
                }
                vec![None; n_stages]
            }
            super::DeviceChoice::Cuda => {
                // Discrete GPUs, else ones sharing memory with the host (GB10 reports itself
                // as integrated).
                let mut gpus: Vec<Device> = devices()
                    .into_iter()
                    .filter(|d| d.kind() == DeviceKind::Gpu)
                    .collect();
                if gpus.is_empty() {
                    gpus = devices()
                        .into_iter()
                        .filter(|d| d.kind() == DeviceKind::IntegratedGpu)
                        .collect();
                }
                // A rank of `--tp-per-gpu`: its own GPU of the pair.
                if let Some(p) = &cfg.tp_pair {
                    gpus.drain(..p.cuda.min(gpus.len()));
                }
                // `--stage-dev` and [`loop_split`] name GPUs, so the GPUs asked for are the
                // highest one plus one - not the number of stages, which a looped core's
                // re-entry makes larger than the machine's cards.
                let want = match &stage_dev {
                    Some(d) => cfg.gpus.max(d.iter().max().map_or(1, |m| m + 1)),
                    None => cfg.gpus.max(n_stages),
                };
                if gpus.len() < want {
                    return Err(LoadError::Device(format!(
                        "{want} GPUs asked for, {} found (is legion built with --features cuda?)",
                        gpus.len()
                    )));
                }
                gpus.truncate(want);
                match &stage_dev {
                    None => gpus.into_iter().map(Some).collect(),
                    Some(d) => d.iter()
                        .map(|&i| gpus.get(i).copied())
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            LoadError::Device(format!("--stage-dev names a GPU of {want}"))
                        })?
                        .into_iter()
                        .map(Some)
                        .collect(),
                }
            }
        };
        let n_stages = devs.len();
        // The GPU under every stage, by its own number: the arenas, their nodes and the expert
        // cache's budget bill a GPU, and with a looped core two stages can share one.
        let gpu_of: Vec<Option<usize>> =
            devs.iter().map(|d| d.and_then(|d| cuda_ordinal(d))).collect();
        // The machine's VRAM, every GPU counted once: a looped core runs two stages on one
        // card, and what the expert mode and the arenas are weighed against is the cards, not
        // the stages.
        let vram: u64 = {
            let mut seen: std::collections::BTreeSet<String> = Default::default();
            devs.iter()
                .flatten()
                .filter(|d| seen.insert(d.name()))
                .map(|d| d.memory().0 as u64)
                .sum()
        };
        let model_tensors = gguf.tensors();
        // A `--spec-draft` head in place of the model's own MTP layer (#1394), read only by the
        // machine that loads it (not rank 0 of a node split, whose head runs on rank 1). Kept
        // apart: it places as `load_mtp` places it ([`Self::place_mtp`]).
        let drafting_mtp = super::drafts_with_mtp_head(&cfg.spec);
        let loads_head = cfg
            .node
            .as_ref()
            .is_none_or(|n| !(drafting_mtp && n.rank == 0));
        let named = if loads_head {
            super::named_mtp_head(cfg, &hp)?
        } else {
            None
        };
        let tensors = super::without_replaced_head(
            model_tensors.clone(),
            hp.arch.name(),
            hp.n_layer,
            named.is_some(),
        );
        // Over two machines: this one's share of the layers, and its tensors only (the MTP
        // head's on rank 1, when it drafts). The split from the model's own tensors, which both
        // ranks have; the fit on what this rank loads.
        let local: Option<Vec<TensorInfo>> = named
            .as_ref()
            .map(|h| tensors.iter().chain(h).cloned().collect());
        let node = match &cfg.node {
            Some(n) => {
                let free = vram;
                Some(super::node::Share::plan(
                    n,
                    &hp,
                    &model_tensors,
                    local.as_deref(),
                    free,
                    n_stages,
                    cfg.compute_headroom.saturating_add(
                        devs.iter()
                            .flatten()
                            .next()
                            .map_or(0, |d| super::reserve_on(d.kind(), cfg.keep_vram_free)),
                    ),
                    drafting_mtp,
                )?)
            }
            None => None,
        };
        drop(model_tensors);
        let named = named.unwrap_or_default();
        let owned = |t: &TensorInfo| node.as_ref().is_none_or(|s| s.owns(&t.name, hp.n_layer));
        let span = node.as_ref().map_or(0..hp.n_layer, |s| s.layers.clone());
        // A tied head over several GPUs: its copy on the last one counts there.
        let head_copy = (devs[0].is_some() && n_stages > 1)
            .then(|| crate::weights::alias_info(gguf, HEAD_COPY.0, HEAD_COPY.1))
            .flatten();
        let is_dev = |t: &TensorInfo, host_exps: bool| {
            Model::placement(&t.name, host_exps) == Placement::Device
        };
        let gpu = devs[0].is_some();
        let mut arenas = None;
        let mut split = None;
        if gpu {
            let free: u64 = vram;
            let all: u64 = tensors
                .iter()
                .filter(|t| is_dev(t, false) && owned(t))
                .chain(named.iter().filter(|t| is_dev(t, false)))
                .map(|t| t.size)
                .sum();
            let platform = crate::residency::Platform::of(&crate::hw::HardwareInfo::detect());
            // `--keep-vram-free` stays free for other programs on each discrete GPU.
            let reserve: usize = (devs.iter().flatten())
                .map(|d| super::reserve_on(d.kind(), cfg.keep_vram_free))
                .sum();
            // `--compute-headroom auto` measures after the weights: until then the margin, where
            // the load will measure. Placing every expert in VRAM by it means no expert cache,
            // so the load does measure; a load that will not measure (an explicit pool, a GPU
            // sharing the host's memory, ...) keeps the fixed headroom here as well.
            let discrete = devs
                .iter()
                .all(|d| d.is_some_and(|d| d.kind() == DeviceKind::Gpu));
            let compute = if cfg.compute_headroom_auto
                && super::auto_headroom_applies(cfg, false, discrete)
            {
                super::COMPUTE_MARGIN
            } else {
                cfg.compute_headroom
            };
            let headroom = compute.saturating_mul(n_stages).saturating_add(reserve) as u64;
            mode = mode.resolve(all + headroom <= free, platform);
            if node.is_some() && mode != ExpertMode::Device {
                return Err(LoadError::Device(format!(
                    "this node's share needs every weight in device memory ({:.1} GiB + \
                     headroom, {:.1} GiB free): give it fewer layers with --node-split",
                    all as f64 / (1u64 << 30) as f64,
                    free as f64 / (1u64 << 30) as f64
                )));
            }
            if mode != ExpertMode::Device {
                if cfg.residency.arena {
                    // GLM's parallel decode: every layer's experts split by the socket of
                    // the GPU owning them (`par::expert_bounds`), one arena for all stages.
                    split = (cfg.glm_parallel_decode
                        && n_stages > 1
                        && crate::model::glm5next::params(&hp).is_some())
                    .then_some(hp.n_expert as usize);
                    arenas = super::expert_arenas(
                        &mut mode,
                        &gpu_of,
                        &mut split,
                        &cfg.glm_expert_shares,
                    );
                } else if mode == ExpertMode::Cache {
                    tracing::warn!("no expert arena: reading every expert in place from the file");
                    mode = ExpertMode::Host;
                }
            }
        }
        let host_exps = gpu && mode != ExpertMode::Device;
        let device_exps = if host_exps
            && super::drafts_with_mtp_head(&cfg.spec)
            && crate::model::glm5next::params(&hp).is_some()
        {
            mtp_bf16_experts(&tensors, hp.n_layer)
        } else {
            Vec::new()
        };

        // The layer split: given, or balanced by the bytes each layer puts on its device. With
        // host experts a layer's routed experts count too: a prompt step stages and multiplies
        // all of them on the layer's GPU, so they are most of its work (and the cache's share
        // follows the layers either way).
        let cuts = if !splits.is_empty() || n_stages == 1 {
            splits.clone()
        } else {
            let mut bytes = vec![0u64; hp.n_layer];
            let mut last_extra = 0u64;
            let counted = |t: &&TensorInfo| {
                is_dev(t, host_exps)
                    || (host_exps && layer_of(&t.name).is_some_and(|l| l < hp.n_layer))
                    // The MTP head's BF16 experts stay on the last stage's GPU.
                    || device_exps.iter().any(|n| *n == t.name)
            };
            for t in tensors.iter().filter(counted).filter(|t| owned(t)) {
                match layer_of(&t.name) {
                    Some(il) if il < hp.n_layer => bytes[il] += t.size,
                    Some(_) => last_extra += t.size,
                    None if t.name != "token_embd.weight" => last_extra += t.size,
                    None => {}
                }
            }
            last_extra += head_copy.as_ref().map_or(0, |h| h.size);
            // A `--spec-draft` head runs on the last stage, its embeddings copy included.
            last_extra += named
                .iter()
                .filter(|t| is_dev(t, host_exps) || t.name == "token_embd.weight")
                .map(|t| t.size)
                .sum::<u64>();
            // Over two machines this machine's last stage need not hold the head: by bytes.
            let extra_layers = if node.is_some() {
                0.0
            } else {
                cfg.split_last_extra
            };
            auto_cuts(&bytes[span.clone()], last_extra, n_stages, extra_layers)
                .into_iter()
                .map(|c| c + span.start)
                .collect()
        };
        let ranges = ranges_in(span, &cuts).map_err(LoadError::Device)?;
        if ranges.len() != n_stages {
            return Err(LoadError::Device(format!(
                "a layer split of {} stages for {n_stages} devices",
                ranges.len()
            )));
        }
        // Several GPUs read the embeddings: pinned host memory. So does the host tier's one
        // discrete GPU (#37, [`embd_on_host`]): a step reads only its tokens' rows, and the VRAM
        // holds expert slots instead.
        let embd_host = embd_on_host(
            n_stages,
            node.is_none()
                && super::ssd_tier::host_tier_wanted(
                    std::env::consts::ARCH,
                    mode,
                    hp.arch.name(),
                    n_stages,
                    cfg.tp,
                    devs[0].map(|d| d.kind()),
                    arenas.is_some(),
                ),
            gguf.tensor("output.weight").is_some(),
            std::env::var_os("LEGION_DEBUG_EMBD_DEVICE").is_some(),
        );
        let shared_host = match &devs[0] {
            Some(d) if n_stages > 1 || embd_host => d.host_buffer_type(),
            _ => None,
        };
        let me = Self {
            stages: devs.into_iter().zip(ranges).collect(),
            gpu: gpu_of,
            mode,
            arenas,
            shared_host,
            host,
            tp_devices: Vec::new(),
            head_copy: head_copy.is_some(),
            node: node.clone(),
            glm_par: split.is_some() && mode == ExpertMode::Cache,
            device_exps,
        };
        // Which of the loop's extra-pass tensors the load will leave out, so a device's bytes are
        // counted once ([`Self::loop_share`]).
        let shared = me.loop_share(&hp, cfg.loop_share);
        let left_out: Vec<String> = match (&shared, crate::model::qwen4::params(&hp)) {
            (Some(owners), Some(q)) => {
                q.lp.as_ref()
                    .map(|lp| lp.skipped(owners, &tensors))
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let left = |t: &TensorInfo| left_out.iter().any(|n| n == &t.name);
        // Every GPU's weights must fit. A looped core runs two stages on one card, and its
        // placement gives both stages' tensors that card's buffer: bill each card once, at the
        // stage first reaching it, for everything the load will put there.
        let mut billed: Vec<Option<usize>> = Vec::new();
        for (i, (d, _)) in me.stages.iter().enumerate() {
            let Some(d) = d else { continue };
            if billed.contains(&me.gpu[i]) {
                continue;
            }
            billed.push(me.gpu[i]);
            let need: u64 = tensors
                .iter()
                .chain(&head_copy)
                .filter(|t| owned(t) && !left(t) && me.place(t) == d.buffer_type())
                .map(|t| t.size)
                .sum::<u64>()
                + mtp_stage_bytes(&named, |n| me.mtp_device_stage(n), i);
            let free = d.memory().0 as u64;
            if need > free {
                return Err(LoadError::Device(format!(
                    "{} needs {:.1} GiB for its weights on stage {i}, {} has {:.1} GiB free",
                    cfg.model_path.display(),
                    need as f64 / (1u64 << 30) as f64,
                    d.description(),
                    free as f64 / (1u64 << 30) as f64,
                )));
            }
        }
        Ok(me)
    }

    /// Tensor parallelism: one stage over a meta device of the first `cfg.tp` GPUs, every
    /// tensor split by [`crate::model::core::tp::megatron_rule`]; experts stay with the
    /// layers (dense models are the target).
    /// `ple`: the model has per-layer embeddings (Gemma 4 E2B/E4B).
    fn plan_tp(
        cfg: &LmConfig,
        hp: &Hparams,
        ple: bool,
        host: BufferType,
    ) -> Result<Self, LoadError> {
        // The cache is sized to what the measured compute buffers leave (`fit_tp_cache`); with
        // a host tier, `--kv-cache-tokens` caps its part in the GPUs.
        let tier = cfg.kv_host_tokens.is_some_and(|t| t > 0);
        if cfg.kv_cache_tokens.is_some() && cfg.kv_memory != super::KvMemory::Managed && !tier {
            return Err(LoadError::Device(
                "--tp sizes the KV cache itself: not with --kv-cache-tokens (except with \
                 --kv-memory managed or --kv-host-tokens)"
                    .into(),
            ));
        }
        // The fit measures the target's and the MTP head's buffers, not a drafter model's
        // (which would also need its own split).
        use crate::spec::SpecKind;
        let model_drafter = matches!(
            cfg.spec.kind,
            SpecKind::Draft | SpecKind::Eagle3 | SpecKind::Dflash | SpecKind::Dspark
        ) || cfg.spec.model_drafter.is_some();
        if model_drafter {
            return Err(LoadError::Device(
                "--tp takes MTP or model-free drafting, not a drafter model \
                 (--spec draft|eagle3|dflash|dspark)"
                    .into(),
            ));
        }
        // The split rule and the cell-gather attention are written for dense Gemma 4 (31B)
        // only: other architectures' layers (DeltaNet, sparse attention) have tensors the rule
        // would split wrongly, and routed experts would be mirrored on every GPU.
        if hp.arch.name() != "gemma4" || hp.n_expert > 0 {
            return Err(LoadError::Device(format!(
                "--tp supports dense Gemma 4 models only, not {}{}",
                hp.arch.name(),
                if hp.n_expert > 0 { " with experts" } else { "" }
            )));
        }
        // The E2B/E4B variants (per-layer embeddings, shared-KV layers) are untested.
        if ple {
            return Err(LoadError::Device(
                "--tp supports dense Gemma 4 without per-layer embeddings (31B) only".into(),
            ));
        }
        // The cache fit counts every cache split among the GPUs; a layer whose KV heads do
        // not divide would stay whole on each.
        let uneven = crate::model::core::tp::uneven_kv_layers(hp, cfg.tp);
        if !uneven.is_empty() {
            return Err(LoadError::Device(format!(
                "--tp {}: the KV heads of layers {uneven:?} do not divide among {} GPUs",
                cfg.tp, cfg.tp
            )));
        }
        if cfg.device != super::DeviceChoice::Cuda {
            return Err(LoadError::Device("--tp needs --device cuda".into()));
        }
        if !cfg.layer_split.is_empty() || cfg.gpus > 1 {
            return Err(LoadError::Device(
                "--tp splits every layer: not with --gpus or --layer-split".into(),
            ));
        }
        // A replica's own group (`--tp-replicas`): CUDA<first_gpu> and the next tp - 1.
        let gpus: Vec<Device> = devices()
            .into_iter()
            .filter(|d| d.kind() == DeviceKind::Gpu)
            .skip(cfg.first_gpu)
            .take(cfg.tp)
            .collect();
        if gpus.len() < cfg.tp {
            return Err(LoadError::Device(format!(
                "--tp {} asks for {} GPUs from CUDA{}, {} found",
                cfg.tp,
                cfg.tp,
                cfg.first_gpu,
                gpus.len()
            )));
        }
        let meta = crate::ggml::meta::meta_device(
            &gpus,
            crate::model::core::tp::megatron_rule(hp, gpus.len()),
        )
        .ok_or_else(|| LoadError::Device("cannot create the tensor-parallel device".into()))?;
        tracing::info!(
            devices = ?gpus.iter().map(|d| d.name()).collect::<Vec<_>>(),
            "tensor parallelism"
        );
        Ok(Self {
            stages: vec![(Some(meta), 0..hp.n_layer)],
            // The one stage is a meta device of `gpus`: no CUDA ordinal of its own, and each
            // GPU of the pair holds its share of every layer, which the pair's code reads
            // through `tp_devices` (there is no second stage to place on one card).
            gpu: vec![None],
            mode: ExpertMode::Device,
            arenas: None,
            shared_host: None,
            host,
            tp_devices: gpus,
            // One stage: the embeddings (and so the tied head) are on the meta device.
            head_copy: false,
            node: None,
            glm_par: false,
            device_exps: Vec::new(),
        })
    }

    /// The tensors of `gguf` another machine runs (#562): left out of the load.
    pub fn node_skipped(&self, gguf: &GgufFile, n_layer: usize) -> Vec<String> {
        let Some(share) = &self.node else {
            return Vec::new();
        };
        gguf.tensors()
            .into_iter()
            .filter(|t| !share.owns(&t.name, n_layer))
            .map(|t| t.name)
            .collect()
    }

    /// The stage running layer `il` (the MTP head's layer, past the last, runs on the last).
    pub fn stage_of(&self, il: usize) -> usize {
        self.stages
            .iter()
            .position(|(_, r)| r.contains(&il))
            .unwrap_or(self.stages.len() - 1)
    }

    /// The GPU ordinal stage `i` runs on, `None` for the CPU or a meta device. Not `i`: a
    /// looped core puts two stages on one GPU ([`loop_split`]), and tensor parallelism puts one
    /// stage on several.
    pub fn gpu_of(&self, i: usize) -> Option<usize> {
        *self.gpu.get(i)?
    }

    /// The distinct GPUs the layout runs on, in the order its stages first reach them - the
    /// machine's cards, not its stages, and the order the residency gives its merged devices
    /// (a looped core's two stages on one GPU are one device there).
    pub fn gpus(&self) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for g in self.gpu.iter().flatten() {
            if !out.contains(g) {
                out.push(*g);
            }
        }
        out
    }

    fn device_buft(&self, stage: usize) -> BufferType {
        match &self.stages[stage].0 {
            Some(d) => d.buffer_type(),
            None => self.host,
        }
    }

    /// Which stage's device memory holds tensor `name`; `None`: host memory (routed experts
    /// with host experts, the per-layer token embeddings, and with several stages the tensors
    /// every stage reads). A layer's tensors go to its own stage only, whatever their type:
    /// the FP16 load mode converts a tensor in place of the original, so the trim holds for
    /// converted weights too (cf. Strata-AC922 fd96643, where the converted copies had to be
    /// trimmed separately).
    pub fn device_stage(&self, name: &str) -> Option<usize> {
        // GLM's parallel decode: a GPU's own shard or mirror of a weight goes to that GPU.
        if let Some(d) = crate::model::glm5next::par::copy_device(name) {
            return Some(d.min(self.stages.len() - 1));
        }
        // The MTP head runs on the last stage.
        if self.device_exps.iter().any(|n| n == name) {
            return Some(self.stages.len() - 1);
        }
        let gpu = self.stages[0].0.is_some();
        let host_exps = gpu && self.mode != ExpertMode::Device;
        match Model::placement(name, host_exps) {
            Placement::Host => None,
            Placement::Device => match layer_of(name) {
                Some(il) => Some(self.stage_of(il)),
                // Read by layers of every stage: memory every GPU reads. (The RoPE frequency
                // factors on the last stage's GPU were an illegal access, Xid 31, on the first
                // stage's: Gemma 4's global layers read them.)
                None if SHARED.contains(&name) => self.shared_host.is_none().then_some(0),
                // The output head and its norms.
                None => Some(self.stages.len() - 1),
            },
        }
    }

    /// Which stage's device memory holds tensor `name` of an MTP head's own GGUF
    /// ([`Model::load_mtp`]): the last stage's, whatever its block number, as the head runs on
    /// the last stage only (`Executor::mtp_pass`). A Gemma 4 assistant numbers its blocks from
    /// 0: by [`Self::device_stage`] they went to the first stage's GPU, and the last stage's
    /// kernels read them there, an illegal access (Xid 31) over two GPUs.
    ///
    /// Its own token embeddings too, over several GPUs: only the head reads them (Gemma 4's
    /// assistant as its tied output head, every row on every draft; its embedding lookups take
    /// the target's table), so they go to the last GPU rather than to the host memory every
    /// GPU reads.
    pub fn mtp_device_stage(&self, name: &str) -> Option<usize> {
        let last = self.stages.len() - 1;
        if name == "token_embd.weight" && self.shared_host.is_some() {
            return Some(last);
        }
        self.device_stage(name).map(|_| last)
    }

    /// Where tensor `info` of an MTP head's own GGUF goes: as [`Self::place`], on the last
    /// stage ([`Self::mtp_device_stage`]).
    pub fn place_mtp(&self, info: &TensorInfo) -> BufferType {
        let last = self.stages.len() - 1;
        let name = info.name.as_str();
        match self.mtp_device_stage(name) {
            Some(stage) => self.device_buft(stage),
            None if name.contains("_exps.") => match &self.arenas {
                Some(a) => a[last].0,
                None => self.host,
            },
            None => self.place(info),
        }
    }

    /// Where tensor `info` goes.
    pub fn place(&self, info: &TensorInfo) -> BufferType {
        let name = info.name.as_str();
        match self.device_stage(name) {
            Some(stage) => self.device_buft(stage),
            None if name.contains("_exps.") => match (&self.arenas, layer_of(name)) {
                (Some(a), Some(il)) => a[self.stage_of(il)].0,
                _ => self.host,
            },
            None => match self.shared_host {
                Some(shared) if SHARED.contains(&name) => shared,
                _ => self.host,
            },
        }
    }

    /// The bytes of `weights` each stage's device holds (by [`Self::device_stage`], converted
    /// tensors at their loaded size).
    pub fn stage_bytes<'w>(&self, weights: impl IntoIterator<Item = &'w Weights>) -> Vec<u64> {
        let mut out = vec![0u64; self.stages.len()];
        for w in weights {
            for (name, bytes) in w.sizes() {
                if let Some(s) = self.device_stage(name) {
                    out[s] += bytes;
                }
            }
        }
        out
    }

    /// [`Self::stage_bytes`] of the target's `weights` and an MTP head's own `mtp` (by
    /// [`Self::mtp_device_stage`]).
    pub fn stage_bytes_with_mtp(&self, weights: &Weights, mtp: Option<&Weights>) -> Vec<u64> {
        let mut out = self.stage_bytes([weights]);
        for (name, bytes) in mtp.into_iter().flat_map(|w| w.sizes()) {
            if let Some(s) = self.mtp_device_stage(name) {
                out[s] += bytes;
            }
        }
        out
    }

    /// Free bytes of stage `stage`'s device for what it splits evenly over its GPUs (the KV
    /// cache), with `headroom` kept on each GPU: a meta device's own figure is the sum, but
    /// every GPU must fit its share.
    pub fn free_for_split(&self, stage: usize, headroom: usize) -> usize {
        if self.tp_devices.is_empty() {
            let Some(d) = self.stages[stage].0 else {
                return usize::MAX.saturating_sub(headroom);
            };
            // A looped core runs several stages on one GPU: what splits over the stages takes
            // an even share of the card, so the stages' joint ask cannot oversell it.
            let tenants = self
                .gpu
                .iter()
                .filter(|g| **g == self.gpu[stage])
                .count()
                .max(1);
            return d.memory().0.saturating_sub(headroom) / tenants;
        }
        let least = self
            .tp_devices
            .iter()
            .map(|d| d.memory().0.saturating_sub(headroom))
            .min()
            .unwrap_or(0);
        least * self.tp_devices.len()
    }

    /// Starts one backend per stage.
    pub fn backends(&self) -> Result<Vec<Backend>, LoadError> {
        self.stages
            .iter()
            .map(|(d, _)| match d {
                Some(d) => Ok(d.init()?),
                None => Ok(Backend::cpu()?),
            })
            .collect()
    }

    /// A looped core's slots that may read one copy of the backbone
    /// ([`crate::model::qwen4::loopq4::Q4Loop::owner`]): `slot -> the slot holding its weights`,
    /// for `--loop-share-weights` (`ask`). `None` when the model has no loop, when `ask` is off,
    /// or when an extra pass's slots run on a device that does not run the pass owning them -
    /// one GPU cannot read another's weights, so those slots keep their own copies.
    ///
    /// The rule is a property of the split, not of the model: a stage holding slots 48..56 whose
    /// owners are 32..40 on the same GPU shares; the same model split with the two passes on
    /// different GPUs does not. [`Self::loop_share_note`] says which happened, and why.
    pub fn loop_share(&self, hp: &Hparams, ask: bool) -> Option<std::sync::Arc<[usize]>> {
        let lp = crate::model::qwen4::params(hp)?.lp.as_ref()?;
        if !ask {
            return None;
        }
        let owners = lp.owners();
        owners
            .iter()
            .enumerate()
            .all(|(il, &o)| {
                o == il || self.stages[self.stage_of(il)].0 == self.stages[self.stage_of(o)].0
            })
            .then(|| owners.into())
    }

    /// What [`Self::loop_share`] decided, for the boot log: sharing on, off by flag, or refused
    /// with the first slot whose owner sits on another device.
    pub fn loop_share_note(&self, hp: &Hparams, ask: bool) -> String {
        let Some(lp) = crate::model::qwen4::params(hp).and_then(|q| q.lp.as_ref()) else {
            return String::new();
        };
        if !ask {
            return "off (--no-loop-share-weights)".to_string();
        }
        let owners = lp.owners();
        match owners.iter().enumerate().find(|(il, o)| {
            **o != *il && self.stages[self.stage_of(*il)].0 != self.stages[self.stage_of(**o)].0
        }) {
            None => format!(
                "on: {} slots read {} layers' weights and expert caches",
                lp.n_slots(),
                lp.n_phys
            ),
            Some((il, o)) => format!(
                "off: slot {il} runs layer {o}, whose pass is on another GPU ({} stage{} \u{2014} \
                 give a stage both passes to share them, e.g. --layer-split at the core's halves)",
                self.stages.len(),
                if self.stages.len() > 1 { "s" } else { "" }
            ),
        }
    }
}

#[cfg(test)]
mod tests;
