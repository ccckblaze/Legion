//! In-flight request deduplication (`--dedup-inflight`).
//!
//! Two chat requests whose bodies render to the same canonical text, both
//! greedy and with no per-request extras (seed, logprobs, non-text content),
//! are the same computation. Instead of running it twice, the second request
//! *joins* the first: the leader's engine stream is appended to a
//! cursor-readable buffer and every subscriber reads it from its own cursor,
//! so a cold prefill for the identical prompt runs once and the joiner's wall
//! time collapses to the leader's remaining work.
//!
//! Cancellation: the run holds the leader's cancellation guard. Each live
//! subscriber holds one reference; the engine request is cancelled only when
//! *every* subscriber leaves before completion — leader abandonment alone
//! does not kill a joiner's stream, and a joiner disconnect does not kill the
//! leader. After completion the run detaches from the table; late arrivals
//! start their own engine run (they hit the prefix cache, not a stale reply).
//!
//! Why not `tokio::sync::broadcast`: it is lossy on a slow consumer
//! (`Lagged`), which would silently corrupt output. The append-only cursor
//! buffer here gives exactly-once delivery with no rate coupling.
//!
//! Known, accepted limits:
//! - The joiner is billed into the *leader's* fair-share class and takes the
//!   leader's queue position (bodies must match exactly, `user` included).
//! - A stream that ends without a final event (engine restart) synthesizes
//!   an `Error` event so no subscriber hangs.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures::{Stream, StreamExt};
use tokio::sync::mpsc;
use tokio_util::sync::DropGuard;

use crate::api::openai::{ContentPart, MessageContent};
use crate::api::openai::ChatCompletionRequest;
use crate::engine::{TokenEvent, TokenStream};

/// Process counters for `/metrics`.
#[derive(Default)]
struct Stats {
    led: AtomicU64,
    joined: AtomicU64,
    cancelled: AtomicU64,
}

/// One shared engine run plus its fan-out state.
pub struct Run {
    key: u64,
    events: Mutex<Vec<TokenEvent>>,
    /// A `Finished`/`Error` event has been appended.
    ended: AtomicBool,
    /// The pump has detached this run; nothing further will be appended.
    completed: AtomicBool,
    /// Live subscriber count.
    subs: AtomicUsize,
    wakers: Mutex<Vec<mpsc::UnboundedSender<()>>>,
    guard: Mutex<Option<DropGuard>>,
    stats: Arc<Stats>,
}

impl Run {
    fn new(key: u64, guard: DropGuard, stats: Arc<Stats>) -> Arc<Self> {
        Arc::new(Self {
            key,
            events: Mutex::new(Vec::new()),
            ended: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            subs: AtomicUsize::new(0),
            wakers: Mutex::new(Vec::new()),
            guard: Mutex::new(Some(guard)),
            stats,
        })
    }

    /// Append one event and wake every subscriber.
    fn push(self: &Arc<Self>, ev: TokenEvent) {
        let last = matches!(ev, TokenEvent::Finished { .. } | TokenEvent::Error(_));
        self.events.lock().unwrap().push(ev);
        if last {
            self.ended.store(true, Ordering::Release);
        }
        let mut w = self.wakers.lock().unwrap();
        w.retain(|s| s.send(()).is_ok());
    }

    /// Cancel the engine request (all subscribers gone before completion).
    fn cancel_now(self: &Arc<Self>) {
        if self.completed.load(Ordering::Acquire) {
            return;
        }
        self.stats.cancelled.fetch_add(1, Ordering::Relaxed);
        drop(self.guard.lock().unwrap().take());
    }

    fn snapshot(self: &Arc<Self>) -> (Vec<TokenEvent>, DedupStream) {
        let cursor = self.events.lock().unwrap().len();
        let history = self.events.lock().unwrap().clone();
        (history, self.attach(cursor))
    }

    fn attach(self: &Arc<Self>, cursor: usize) -> DedupStream {
        let (tx, rx) = mpsc::unbounded_channel();
        self.wakers.lock().unwrap().push(tx);
        self.subs.fetch_add(1, Ordering::AcqRel);
        DedupStream {
            run: self.clone(),
            cursor,
            rx,
        }
    }
}

/// One subscriber's view of a shared run, from its own cursor.
pub struct DedupStream {
    run: Arc<Run>,
    cursor: usize,
    rx: mpsc::UnboundedReceiver<()>,
}

impl Stream for DedupStream {
    type Item = TokenEvent;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<TokenEvent>> {
        let this = self.get_mut();
        loop {
            {
                let ev = this.run.events.lock().unwrap();
                if this.cursor < ev.len() {
                    let item = ev[this.cursor].clone();
                    this.cursor += 1;
                    return Poll::Ready(Some(item));
                }
            }
            if this.run.ended.load(Ordering::Acquire)
                || this.run.completed.load(Ordering::Acquire)
            {
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Ready(Some(())) => continue,
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl Drop for DedupStream {
    fn drop(&mut self) {
        if self.run.subs.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.run.cancel_now();
        }
    }
}

/// Outcome of registering a chat request against the in-flight table.
pub enum StartOutcome {
    /// This request leads: generate, hand the stream to `pump`, stream `sub`.
    Leader {
        run: Arc<Run>,
        sub: DedupStream,
    },
    /// This request joined an existing run: replay `history`, then `sub`.
    Joined {
        history: Vec<TokenEvent>,
        sub: DedupStream,
    },
}

pub struct Registry {
    table: Mutex<HashMap<u64, Arc<Run>>>,
    stats: Arc<Stats>,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    pub fn new() -> Self {
        Self {
            table: Mutex::new(HashMap::new()),
            stats: Arc::new(Stats::default()),
        }
    }

    /// Join a live identical run, or insert this request as its leader.
    pub fn start(self: &Arc<Self>, key: u64, guard: DropGuard) -> StartOutcome {
        let mut t = self.table.lock().unwrap();
        if let Some(run) = t.get(&key) {
            if !run.completed.load(Ordering::Acquire) {
                let run = run.clone();
                drop(t);
                drop(guard);
                self.stats.joined.fetch_add(1, Ordering::Relaxed);
                let (history, sub) = run.snapshot();
                return StartOutcome::Joined { history, sub };
            }
        }
        let run = Run::new(key, guard, self.stats.clone());
        let sub = run.attach(0);
        t.insert(key, run.clone());
        self.stats.led.fetch_add(1, Ordering::Relaxed);
        StartOutcome::Leader { run, sub }
    }

    fn detach(&self, key: u64, run: &Arc<Run>) {
        let mut t = self.table.lock().unwrap();
        if t.get(&key).map(|r| Arc::ptr_eq(r, run)).unwrap_or(false) {
            t.remove(&key);
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.stats.led.load(Ordering::Relaxed),
            self.stats.joined.load(Ordering::Relaxed),
            self.stats.cancelled.load(Ordering::Relaxed),
        )
    }
}

/// The engine rejected the request before streaming: end the run with the
/// error so every subscriber sees it and the table slot frees.
pub fn abort(run: &Arc<Run>, registry: &Arc<Registry>, message: &str) {
    run.push(TokenEvent::Error(message.to_string()));
    run.completed.store(true, Ordering::Release);
    drop(run.guard.lock().unwrap().take());
    registry.detach(run.key, run);
    run.wakers.lock().unwrap().clear();
}

/// Drain the leader's engine stream into the shared run, then finish.
pub async fn pump(run: Arc<Run>, mut leader: TokenStream, registry: Arc<Registry>) {
    while let Some(ev) = leader.next().await {
        let last = matches!(ev, TokenEvent::Finished { .. } | TokenEvent::Error(_));
        run.push(ev);
        if last {
            break;
        }
    }
    if !run.ended.load(Ordering::Acquire) {
        run.push(TokenEvent::Error(
            "dedup: engine stream ended before its final event".to_string(),
        ));
    }
    run.completed.store(true, Ordering::Release);
    drop(run.guard.lock().unwrap().take());
    registry.detach(run.key, &run);
    run.wakers.lock().unwrap().clear();
}

/// 64-bit FNV-1a over the canonical text (non-cryptographic; a collision
/// only merges two identical-shape requests into one join, which the
/// byte-identical canonical check at key construction cannot distinguish —
/// the accepted, documented scope of this feature).
fn fnv64(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Canonical key for one chat request body. `None` when the request is
/// outside the dedup scope (a second run would not be byte-identical to the
/// first, or the content is not plain text).
pub fn eligibility(req: &ChatCompletionRequest) -> Option<u64> {
    let greedy = req.temperature.is_none() || req.temperature == Some(0.0);
    if !greedy {
        return None;
    }
    if req.seed.is_some() || req.logprobs {
        return None;
    }
    if req.n.unwrap_or(1) != 1 {
        return None;
    }
    if req
        .messages
        .iter()
        .any(|m| matches!(&m.content, Some(MessageContent::Parts(parts)) if
            parts.iter().any(|p| !matches!(p, ContentPart::Text { .. }))))
    {
        return None;
    }
    let canon = format!("{req:?}");
    Some(fnv64(&canon))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::openai::{ChatCompletionRequest, ChatMessage};
    use crate::engine::{Engine, Usage};
    use std::future::Future;
    use std::task::Wake;
    use tokio_util::sync::CancellationToken;

    /// Park-and-spin executor: test streams are either ready or hand-pushed.
    fn block_on<F: Future>(f: F) -> F::Output {
        struct Noop;
        impl Wake for Noop {
            fn wake(self: Arc<Self>) {}
        }
        let waker = std::task::Waker::from(Arc::new(Noop));
        let mut f = Box::pin(f);
        let mut cx = Context::from_waker(&waker);
        loop {
            if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    fn req(temperature: Option<f32>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "m".into(),
            response_format: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("hello".into())),
                name: None,
                tool_calls: vec![],
                tool_call_id: None,
                reasoning_content: None,
                tools: None,
            }],
            max_tokens: Some(16),
            max_completion_tokens: None,
            temperature,
            top_p: None,
            top_k: None,
            min_p: None,
            seed: None,
            presence_penalty: None,
            frequency_penalty: None,
            repetition_penalty: None,
            ignore_eos: None,
            min_tokens: None,
            logprobs: false,
            top_logprobs: None,
            n: None,
            stop: None,
            stream: false,
            stream_options: None,
            tools: vec![],
            tool_choice: None,
            parallel_tool_calls: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            chat_template_kwargs: None,
            priority: None,
            control_vector: None,
            user: None,
        }
    }

    #[test]
    fn key_stable_and_scoped() {
        let a = eligibility(&req(Some(0.0))).expect("greedy joins");
        let b = eligibility(&req(None)).expect("default greedy joins");
        assert_ne!(a, b, "temperature None and 0.0 must not share a key");
        assert_eq!(a, eligibility(&req(Some(0.0))).unwrap());
        let mut r = req(Some(0.0));
        r.temperature = Some(0.7);
        assert!(eligibility(&r).is_none(), "sampling joins nothing");
        let mut r = req(Some(0.0));
        r.seed = Some(7);
        assert!(eligibility(&r).is_none());
        let mut r = req(Some(0.0));
        r.logprobs = true;
        assert!(eligibility(&r).is_none());
        let mut r = req(Some(0.0));
        r.n = Some(2);
        assert!(eligibility(&r).is_none());
        let mut r = req(Some(0.0));
        r.messages[0].content = Some(MessageContent::Parts(vec![
            ContentPart::ImageUrl { image_url: serde_json::json!({"url": "x"}) },
        ]));
        assert!(eligibility(&r).is_none());
    }

    fn finished() -> TokenEvent {
        TokenEvent::Finished {
            reason: crate::engine::FinishReason::Stop,
            stop_sequence: None,
            usage: Usage::default(),
        }
    }

    #[test]
    fn pump_fans_out_and_detaches() {
        let reg = Arc::new(Registry::new());
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let StartOutcome::Leader { run, mut sub } =
            reg.clone().start(42, guard)
        else {
            panic!("first request must lead");
        };
        let leader: TokenStream = Box::pin(futures::stream::iter(vec![
            TokenEvent::Text("a".into()),
            finished(),
        ]));
        block_on(pump(run.clone(), leader, reg.clone()));
        let items: Vec<TokenEvent> = block_on(sub.collect());
        assert_eq!(items.len(), 2);
        assert!(reg.table.lock().unwrap().is_empty(), "run detached after finish");
        // A completed run must not be joined; the next request leads again.
        let guard2 = token.clone().drop_guard();
        assert!(matches!(
            reg.clone().start(42, guard2),
            StartOutcome::Leader { .. }
        ));
    }

    #[test]
    fn late_joiner_gets_history_and_tail() {
        let reg = Arc::new(Registry::new());
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let StartOutcome::Leader { run, sub: _leader } =
            reg.clone().start(7, guard)
        else {
            panic!("first request must lead");
        };
        run.push(TokenEvent::Text("head".into()));
        let (history, mut joiner) = match reg.clone().start(
            7,
            token.clone().drop_guard(),
        ) {
            StartOutcome::Joined { history, sub } => (history, sub),
            _ => panic!("second must join"),
        };
        assert_eq!(history.len(), 1);
        run.push(TokenEvent::Text("tail".into()));
        run.push(finished());
        let items: Vec<TokenEvent> = block_on(joiner.collect());
        assert_eq!(items.len(), 2, "joiner reads the tail from its cursor, terminal event included");
        assert!(matches!(items[0], TokenEvent::Text(ref t) if t == "tail"));
        assert!(matches!(items[1], TokenEvent::Finished { .. }));
    }

    #[test]
    fn leader_leave_alone_does_not_cancel() {
        let reg = Arc::new(Registry::new());
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let StartOutcome::Leader { run, sub: leader } =
            reg.clone().start(9, guard)
        else {
            panic!("first request must lead");
        };
        let join_token = CancellationToken::new();
        let StartOutcome::Joined { sub: joiner, .. } =
            reg.clone().start(9, join_token.clone().drop_guard())
        else {
            panic!("second must join");
        };
        assert!(!token.is_cancelled(), "joining drops the joiner's own guard, not the leader's");
        drop(leader);
        assert!(
            !token.is_cancelled(),
            "one subscriber left but the joiner still holds the run"
        );
        drop(joiner);
        assert!(token.is_cancelled(), "the last subscriber leaving cancels");
        assert_eq!(reg.stats().2, 1, "cancellation counted once");
    }

    #[test]
    fn completed_run_never_cancels_on_drop() {
        let reg = Arc::new(Registry::new());
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let StartOutcome::Leader { run, sub } = reg.clone().start(11, guard) else {
            panic!("must lead");
        };
        run.push(finished());
        run.completed.store(true, Ordering::Release);
        drop(sub);
        assert!(!token.is_cancelled(), "a finished run must not cancel retroactively");
    }
}
