//! Decoding groups in flight over the pipeline stages (#415, [`LmConfig::pipeline_groups`]).
//!
//! A whole decode or verify step crosses the stages one after another, so each GPU of a layer
//! split waits for the others most of the time. Here the decoding sequences are split into
//! groups of consecutive state slots; every [`Executor::pipe_round`] moves each group's step in
//! flight on to the next stage and starts the next waiting group's step on stage 0, all stages
//! computing at once. The group whose step leaves the last stage is sampled, committed and
//! drafted for ([`Worker::finish_step`], as a whole step's sequences are) and waits for its
//! next turn; that work runs while the round's other stages still compute when the executor
//! hands the step out early (#762). Each group runs exactly the steps it would run as a batch
//! of its own.
//!
//! Groups form only while nothing else runs: no prompt being read, the expert cache not lent,
//! at least `--pipeline-min-group` sequences per group ([`DEFAULT_MIN_GROUP`] unless given). A
//! prompt to read, or fewer or unequal groups as sequences finish, drain them: their steps in
//! flight finish, their sequences go back to the whole batch, in slots `0..` again, and whole
//! steps run until the groups form again.
//!
//! [`LmConfig::pipeline_groups`]: super::LmConfig::pipeline_groups
//! [`Executor::pipe_round`]: crate::model::core::Executor::pipe_round

use std::collections::VecDeque;
use std::time::Instant;

use super::{
    Seq, StepPlan, Worker, DECODE_WALL_ROUNDS, decode_group, fed_tokens, pipe_allow_lend_live,
};
use crate::model::core::{PipeVeto, Pool};

/// The decoding sequences while their groups are formed (see the module docs).
#[derive(Default)]
pub(super) struct Pipe<'t> {
    /// In state-slot order: group `i` holds slots `groups[i].base..` (gaps between groups
    /// where sequences finished).
    groups: Vec<PipeGroup<'t>>,
    /// The groups not in flight, in the order their steps start.
    ready: VecDeque<usize>,
}

struct PipeGroup<'t> {
    seqs: Vec<Seq<'t>>,
    /// Its first state slot.
    base: usize,
    /// Its step in flight's plan.
    plan: Option<StepPlan>,
}

impl<'t> Pipe<'t> {
    /// Whether groups are formed.
    pub(super) fn is_active(&self) -> bool {
        !self.groups.is_empty()
    }

    /// Sequences in the groups.
    pub(super) fn len(&self) -> usize {
        self.groups.iter().map(|g| g.seqs.len()).sum()
    }

    /// The sequences in the groups.
    pub(super) fn seqs(&self) -> impl Iterator<Item = &Seq<'t>> {
        self.groups.iter().flat_map(|g| g.seqs.iter())
    }

    /// Every sequence of the groups, which are gone (after a failure).
    pub(super) fn take_all(&mut self) -> Vec<Seq<'t>> {
        self.ready.clear();
        self.groups.drain(..).flat_map(|g| g.seqs).collect()
    }

    /// Whether the groups are still as [`Self::form`] would make them of their sequences: as
    /// many, at most one sequence apart.
    fn balanced(&self, n_groups: usize, min_group: usize) -> bool {
        let n = self.len();
        let sizes = self.groups.iter().map(|g| g.seqs.len());
        let (lo, hi) = sizes.fold((usize::MAX, 0), |(lo, hi), x| (lo.min(x), hi.max(x)));
        self.groups.len() == groups_of(n, n_groups, min_group) && hi - lo <= 1
    }

    /// Splits `decoding` (slots `0..` in order) into [`groups_of`] groups of consecutive
    /// sequences, at most one sequence apart, the larger first; their slots stay.
    fn form(&mut self, decoding: &mut Vec<Seq<'t>>, n_groups: usize, min_group: usize) {
        debug_assert!(self.groups.is_empty());
        let n = decoding.len();
        let k = groups_of(n, n_groups, min_group);
        let mut rest = std::mem::take(decoding).into_iter();
        let mut base = 0;
        for (i, size) in group_sizes(n, k).into_iter().enumerate() {
            let seqs: Vec<_> = rest.by_ref().take(size).collect();
            debug_assert!(seqs.iter().enumerate().all(|(j, s)| s.slot == base + j));
            self.groups.push(PipeGroup {
                seqs,
                base,
                plan: None,
            });
            self.ready.push_back(i);
            base += size;
        }
    }
}

/// Fewest sequences per group by default (`--pipeline-min-group`): a group of one costs a
/// round's fixed time (inputs, launches, sampling, the expert cache's work per stage) for a
/// single token, which made two sequences as two groups slower than one whole step on two
/// V100s (70 vs 75 tok/s). Over four V100s (#752) four groups of one fill every stage at
/// C=4 but were no faster: with MTP 110 tok/s as two groups of two, without it 94 against
/// 101 for whole steps (a round took ~9.5 ms against ~5 ms of a stage's share of a
/// one-sequence step). Three sequences with MTP gained (95 vs 79: three groups instead of
/// whole steps).
pub const DEFAULT_MIN_GROUP: usize = 2;

/// Groups `n` decoding sequences run as with `--pipeline-groups n_groups` and
/// `--pipeline-min-group min_group`: as many as asked, each at least `min_group` sequences
/// (at least one); below 2, whole steps.
pub(super) fn groups_of(n: usize, n_groups: usize, min_group: usize) -> usize {
    let k = n_groups.min(n / min_group.max(1));
    if k >= 2 { k } else { 0 }
}

/// Sizes of `k` groups of `n` sequences, at most one apart, the larger first.
pub(super) fn group_sizes(n: usize, k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    (0..k).map(|i| n / k + usize::from(i < n % k)).collect()
}

/// The state-slot moves that bring sequences at slots `old` (ascending) to slots `0..`, in an
/// order where no move overwrites a slot still to be read.
pub(super) fn compact_moves(old: &[usize]) -> Vec<(usize, usize)> {
    debug_assert!(old.windows(2).all(|w| w[0] < w[1]));
    // Each target is at most its source and below every later source: ascending is safe.
    (old.iter().enumerate())
        .filter(|&(new, &from)| from != new)
        .map(|(new, &from)| (from, new))
        .collect()
}

/// Rounds that finished a group's step, for the `LEGION_DEBUG_STEP_TIMING` sampling (AC922 #459.25).
static PIPE_ROUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// AC922 (#51 follow): which term vetoed a group's window while sequences waited to decode.
/// Every `Worker::step_piped` with waiting sequences and no window bills one step to the term
/// that said no (`starved` sums the waiting sequences of those steps); `formed` counts the
/// windows that came up, `shape` the steps that could form nothing of the waiting rows. The
/// bill is kept between calls and emitted at most once a second, so a boot's wall clock splits
/// into prompt-occupation, lend, executor geometry and shape without any behaviour change: with
/// `LEGION_DEBUG_STEP_TIMING` unset the counters never move.
///
/// #51 follow-up 2: `shape` alone could not tell two opposite stories apart.  A boot that serves
/// one sequence at a time (a serial agent chain) bills every step of it to `shape`, and so does a
/// boot whose `--pipeline-min-group` is too high for the batch that is really waiting - the first
/// is the workload, the second is our configuration.  AC922's 2026-12-04 ship boot read
/// `veto_shape=1852 / formed=6`, which looks like a scheduler failure and is the first story: with
/// `--pipeline-groups 4 --pipeline-min-group 1`, `groups_of` needs two sequences, so a lone
/// decoding sequence is a shape step.  `single_seq_steps` and `subgroup_steps` separate them, and
/// `max_decoding` reports the deepest decode concurrency the boot reached, which is what an
/// aggregate-throughput claim is made of.
#[derive(Default)]
struct FormationBill {
    prefilling: u64,
    worker_lent: u64,
    cache_lent: u64,
    geometry: u64,
    shape: u64,
    /// Steps that waited on a single sequence: there was nothing there to group.
    single: u64,
    /// Steps that waited on two or more sequences the shape rule still refused to group
    /// (`groups_of` below 2): the only shape case a configuration change can fix.
    subgroup: u64,
    /// The largest waiting count seen in the bill window.
    max_waiting: usize,
    formed: u64,
    starved: u64,
    since: Option<std::time::Instant>,
}

static FORMATION: std::sync::Mutex<FormationBill> = std::sync::Mutex::new(FormationBill {
    prefilling: 0,
    worker_lent: 0,
    cache_lent: 0,
    geometry: 0,
    shape: 0,
    single: 0,
    subgroup: 0,
    max_waiting: 0,
    formed: 0,
    starved: 0,
    since: None,
});

/// Bill one `step_piped` decision and, once a second, log the window it accumulated.
/// `groupable`: the waiting sequences would have made at least two groups under the lane's
/// `--pipeline-groups` / `--pipeline-min-group`.
fn formation_note(
    veto: Option<PipeVeto>,
    no_prompt: bool,
    no_lend: bool,
    waiting: usize,
    formed: bool,
    groupable: bool,
) {
    let mut b = FORMATION.lock().unwrap();
    if b.since.is_none() {
        b.since = Some(std::time::Instant::now());
    }
    b.max_waiting = b.max_waiting.max(waiting);
    if waiting < 2 {
        b.single += 1;
    } else if !groupable {
        b.subgroup += 1;
    }
    if !formed {
        if !no_prompt {
            b.prefilling += 1;
        } else if !no_lend {
            b.worker_lent += 1;
        } else {
            match veto {
                Some(PipeVeto::CacheLent) => b.cache_lent += 1,
                Some(_) => b.geometry += 1,
                None => b.shape += 1,
            }
        }
        b.starved += waiting as u64;
    } else if !groupable {
        b.shape += 1;
        b.starved += waiting as u64;
    } else {
        b.formed += 1;
    }
    let stale = b.since.map_or(true, |t| t.elapsed().as_secs_f64() >= 1.0);
    if stale && (b.prefilling | b.worker_lent | b.cache_lent | b.geometry | b.shape | b.formed) > 0
    {
        tracing::info!(
            veto_prefilling = b.prefilling,
            veto_lend = b.worker_lent,
            veto_cache = b.cache_lent,
            veto_geometry = b.geometry,
            veto_shape = b.shape,
            formed = b.formed,
            starved_seq_steps = b.starved,
            single_seq_steps = b.single,
            subgroup_steps = b.subgroup,
            max_decoding = b.max_waiting,
            "decode window formation"
        );
        *b = FormationBill::default();
        b.since = Some(std::time::Instant::now());
    }
}

impl Worker {
    /// [`Worker::step`] with decoding groups in flight (see the module docs): a round of the
    /// groups' steps when they can run, otherwise (after draining any) a whole step.
    pub(super) fn step_piped<'t>(
        &mut self,
        pipe: &mut Pipe<'t>,
        decoding: &mut Vec<Seq<'t>>,
        prefilling: &mut Vec<Seq<'t>>,
    ) -> Result<(), String> {
        let allow = pipe_allow_lend_live();
        self.exec.set_pipe_allow_lend(allow);
        let can = prefilling.is_empty() && (!self.lent || allow) && self.exec.can_pipe();
        if super::step_timing() > 0 && !decoding.is_empty() {
            let no_prompt = prefilling.is_empty();
            let no_lend = !self.lent;
            let veto = self.exec.pipe_veto();
            // Whether the waiting sequences would have made two or more groups; `formation_note`
            // bills the steps that did not, and #51 follow-up 2 wants the count with and without
            // a second sequence present.
            let groupable = groups_of(
                decoding.len(),
                self.pipeline_groups,
                self.pipeline_min_group,
            ) >= 2;
            formation_note(veto, no_prompt, no_lend, decoding.len(), can, groupable);
        }
        if pipe.is_active() {
            if can
                && decoding.is_empty()
                && pipe.balanced(self.pipeline_groups, self.pipeline_min_group)
            {
                return self.pipe_round(pipe, true);
            }
            self.pipe_drain(pipe, decoding)?;
        }
        if !can
            || groups_of(
                decoding.len(),
                self.pipeline_groups,
                self.pipeline_min_group,
            ) == 0
        {
            return self.step(decoding, prefilling);
        }
        pipe.form(decoding, self.pipeline_groups, self.pipeline_min_group);
        tracing::debug!(
            groups = ?pipe.groups.iter().map(|g| g.seqs.len()).collect::<Vec<_>>(),
            "decoding groups formed"
        );
        self.exec.pipe_begin();
        self.pipe_round(pipe, true)
    }

    /// One round ([`crate::model::core::Executor::pipe_round`]): the next ready group's step
    /// enters (with `enter`), and the group whose step left the last stage is finished.
    fn pipe_round<'t>(&mut self, pipe: &mut Pipe<'t>, enter: bool) -> Result<(), String> {
        let batch = pipe.len();
        let next = if enter { pipe.ready.pop_front() } else { None };
        let mut empty = Vec::new();
        // AC922: the phase clock (`src/engine/lm/host_time.rs`) was driven only from
        // [`Worker::step`], which a batch never reaches while groups are in flight - so on the
        // production shape the dashboard's phase split accounted for a fraction of a step and the
        // round's own shape stayed invisible (docs/ac922-nvfp4-loop-ops.md #60.4: 17-33 % lapped,
        // the rest unattributed). These laps put a round in the same buckets as a whole step,
        // measured against this function's own anchors: `Plan` = the entering group's `plan_step`
        // (which bills nothing itself), `Exec` = the launch (what `submit_ms` below measures), and
        // `Device` = the wait for the stages still computing (`pipe_round_end`, #762).
        // The exiting group's half is NOT billed here: [`Worker::finish_step`] carries its own
        // `Sample`/`Finish`/`Device` chain, so a lap across it here would count that interval
        // twice; it only gets re-anchored, which leaves `Device` covering `pipe_round_end` alone.
        // No behaviour change: `HostClock::lap` returns on one relaxed load unless debug logging
        // or a dashboard has the clock on.
        let mut at = Instant::now();
        let plan = match next {
            Some(g) => {
                let seqs = &mut pipe.groups[g].seqs;
                let plan = self.plan_step(seqs, &mut empty, batch)?;
                if plan.is_none() {
                    // An empty group (never formed so: the round only moves the others).
                    pipe.ready.push_back(g);
                }
                plan.map(|p| (g, p))
            }
            None => None,
        };
        self.clock.lap(super::host_time::Phase::Plan, &mut at);
        let t = Instant::now();
        // AC922 (#452.8) put the step counters on [`Worker::step`], which the whole batch runs
        // through; with groups in flight a step never gets there, so the production shape
        // (`--pipeline-groups 4`, AC922 #415) logged no window at all and its rows, its cost per
        // extra row and its bandwidth stayed invisible (#459.23's slope was extrapolated from
        // per-row `tg` for exactly this reason). Same gate, same fields as the decode-only branch:
        // a round is one group's step, so `seqs` is the window's sequences and `rows` the
        // `verify`-padded rows of one row count. Reads counters after the round; it gates nothing.
        let timing = super::step_timing();
        let bytes_before = if timing > 0 {
            self.exec.model_bytes()
        } else {
            Default::default()
        };
        let out = match &plan {
            Some((g, p)) => {
                let group = &pipe.groups[*g];
                let fed = fed_tokens(&group.seqs, p);
                // The verify rows that are padding (`pad_rows`), while the round fills inputs.
                let _pad = crate::model::core::pad_rows::register(
                    &fed,
                    group.seqs.iter().map(|s| 1 + s.draft.tokens.len()),
                );
                let step = [decode_group(&group.seqs, &fed, p, group.base)];
                self.exec.pipe_round_begin(Some((*g, &step)))
            }
            None => self.exec.pipe_round_begin(None),
        }
        .map_err(|e| e.to_string())?;
        // In steady state a round finishes one group's step: the depth policy's cost of it.
        let round_ms = t.elapsed().as_secs_f64() * 1e3;
        self.clock.lap(super::host_time::Phase::Exec, &mut at);
        if let Some((g, p)) = plan {
            pipe.groups[g].plan = Some(p);
        }
        let mut exit = None;
        let mut timed: Option<(usize, usize, usize, bool)> = None;
        if let Some((g, out)) = out {
            // Sampled, committed and drafted for while the round's other stages may still
            // compute (#762): the exiting group's next step is ready when they are done.
            let t_exit = self.split_probe.is_some().then(Instant::now);
            let group = &mut pipe.groups[g];
            let plan = group
                .plan
                .take()
                .expect("a group's step in flight has its plan");
            let base = group.base;
            timed = if timing > 0 {
                Some((g, group.seqs.len(), plan.n_tok, plan.verify))
            } else {
                None
            };
            self.finish_step(
                plan,
                out,
                round_ms,
                &mut group.seqs,
                &mut empty,
                base,
                batch,
            )?;
            debug_assert!(empty.is_empty());
            pipe.ready.push_back(g);
            exit = t_exit.map(|t| t.elapsed());
        }
        // `finish_step` above billed its own phases from its own anchor: re-anchor, do not lap.
        at = Instant::now();
        self.exec.pipe_round_end().map_err(|e| e.to_string())?;
        self.clock.lap(super::host_time::Phase::Device, &mut at);
        // Read after the round's end: `pipe_round_begin` returns while the other stages may still
        // compute (#762), so a line taken before it would bill a group's step with the bytes and
        // the wall of only the stages already done. `round_ms` is the full round (its launch, the
        // exiting group's sample/commit/draft and the wait for the rest), `submit_ms` the launch
        // alone - the split the depth policy (#762) priced `round_ms` on.
        if let Some((group, seqs, n_tok, verify)) = timed {
            let seen = PIPE_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // A round is a step divided by the groups in flight: sampled 1/8, 1/2, all.
            let every = if timing > 2 {
                1
            } else if timing > 1 {
                2
            } else {
                8
            };
            if seen % every == 0 {
                let b = self.exec.model_bytes().since(&bytes_before);
                let roofline = self.stats.lock().map(|s| s.roofline()).unwrap_or_default();
                let (_, dec) = super::bandwidth::PhaseFigures::of_request(&b, roofline);
                // #459.26 (ticket 11): a round bills 6.45 GB for the step the whole batch bills at
                // 5.30 (anatomy S18). Either the grouping adds traffic, or the delta caught another
                // group's stages. The split says which: `dense` / `experts_*` / `kv*` are what the
                // bytes are, and `steps` is how many steps are in the bill - more than one per
                // round means the window over-counted, not that the round cost more.
                let d = b.decoding();
                // The two kinds apart, since `steps = 2` has exactly two explanations: the MTP
                // draft pass is in the bill (a round exits a group, which samples and drafts), or
                // the window caught a neighbour group's stages. `dec_*` is the target step alone.
                let (tg, ft) = (b.decode, b.draft);
                tracing::info!(
                    round = seen,
                    group,
                    seqs,
                    rows = seqs * n_tok,
                    verify,
                    in_flight = self.exec.pipe_in_flight(),
                    batch,
                    submit_ms = round_ms,
                    round_ms = t.elapsed().as_secs_f64() * 1e3,
                    decode_model_gb = dec.gb,
                    decode_model_gb_s = d.gb_s(),
                    decode_mem_gb_s = dec.device_gb_s,
                    decode_mem_roofline_pct = dec.roofline_pct,
                    decode_link_gb_s = dec.link_gb_s,
                    steps = d.steps,
                    dense_gb = d.dense as f64 / 1e9,
                    exp_dev_gb = d.experts_device as f64 / 1e9,
                    exp_host_gb = d.experts_host as f64 / 1e9,
                    staged_gb = d.staged as f64 / 1e9,
                    kv_gb = d.kv as f64 / 1e9,
                    kv_host_gb = d.kv_host as f64 / 1e9,
                    dec_steps = tg.steps,
                    dec_dense_gb = tg.dense as f64 / 1e9,
                    dec_exp_dev_gb = tg.experts_device as f64 / 1e9,
                    dec_exp_host_gb = tg.experts_host as f64 / 1e9,
                    dec_kv_gb = tg.kv as f64 / 1e9,
                    dec_kv_host_gb = tg.kv_host as f64 / 1e9,
                    dft_steps = ft.steps,
                    dft_dense_gb = ft.dense as f64 / 1e9,
                    dft_exp_dev_gb = ft.experts_device as f64 / 1e9,
                    dft_exp_host_gb = ft.experts_host as f64 / 1e9,
                    "piped round timing"
                );
            }
        }
        // `--pipeline-mtp-split` (#765): the stages' piece times and the exiting step's work.
        if let (Some(probe), Some(exit)) = (&self.split_probe, exit)
            && let Ok(mut p) = probe.lock()
        {
            let (pieces, early) = self.exec.pipe_last_round();
            p.record(pieces, early, exit);
        }
        Ok(())
    }

    /// Lets every group's step in flight finish, then gives their sequences back to
    /// `decoding` in slots `0..`.
    fn pipe_drain<'t>(
        &mut self,
        pipe: &mut Pipe<'t>,
        decoding: &mut Vec<Seq<'t>>,
    ) -> Result<(), String> {
        while self.exec.pipe_in_flight() > 0 {
            self.pipe_round(pipe, false)?;
        }
        self.exec.pipe_end();
        debug_assert!(decoding.is_empty());
        let seqs = pipe.take_all();
        let old: Vec<usize> = seqs.iter().map(|s| s.slot).collect();
        let copies: Vec<_> = compact_moves(&old)
            .into_iter()
            .map(|(from, to)| (Pool::Seq, from, Pool::Seq, to))
            .collect();
        decoding.extend(seqs);
        for (i, s) in decoding.iter_mut().enumerate() {
            s.slot = i;
        }
        tracing::debug!(
            seqs = decoding.len(),
            moves = copies.len(),
            "decoding groups drained"
        );
        self.exec.copy_states(&copies).map_err(|e| e.to_string())
    }

    /// [`Worker::wall_rounds`] with the groups in flight (AC922 #60.23): the same wall budget,
    /// bought with rounds instead of whole steps.
    ///
    /// The two paths are not the same price for the same rows. A whole step carrying four deep rows
    /// measured 176.2 ms for 4.7 tokens (37 ms each) while a pipelined round measured 15.4-18.8 ms
    /// per group, and the identical 4 x 65 536 shape in a window of nothing but decoding rows ran at
    /// 11 ms per token (#60.23's table). The prompt set parked for the budget makes
    /// [`Worker::step_piped`]'s first term true by construction, so these rounds are what the window
    /// would already be running had no prompt row entered it; where the other two terms still veto
    /// (the cache lent, a shape the stages cannot take) `step_piped` falls back to a whole step
    /// itself, which is all this budget did before.
    ///
    /// One round then feeds a group rather than every row in the window, so the per-row ceiling
    /// `decode_wall_cap_ms` bounds the same wall in different units here: the budget is still the
    /// step's, which is what the arm has to hold fixed to be comparable.
    pub(super) fn wall_rounds_pipe<'t>(
        &mut self,
        pipe: &mut Pipe<'t>,
        decoding: &mut Vec<Seq<'t>>,
        budget_ms: u128,
    ) -> Result<usize, String> {
        let mut rounds = 0;
        let mut left = budget_ms;
        while rounds < DECODE_WALL_ROUNDS && left > 0 {
            // Rows leave mid-budget (the caller's emptiness gate is at the entry); a round of an
            // empty window bills wall time for nothing.
            if decoding.is_empty() && !pipe.is_active() {
                break;
            }
            let t = Instant::now();
            self.step_piped(pipe, decoding, &mut Vec::new())?;
            rounds += 1;
            let took = t.elapsed().as_millis();
            if took >= left {
                break;
            }
            left -= took;
        }
        // `step_piped` hands the rows back whenever it runs a whole step, so groups are still formed
        // only on the budget's own exits; the caller reads `decoding`, so they have to be back.
        if pipe.is_active() {
            self.pipe_drain(pipe, decoding)?;
        }
        Ok(rounds)
    }
}

#[cfg(test)]
mod tests;
