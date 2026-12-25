//! `GET /metrics`: Prometheus text exposition format.

use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;

use crate::server::AppState;

pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    state.metrics.set_replicas(&state.engine.replica_stats());
    let mut body = state
        .metrics
        .render(state.in_flight.count(), state.engine.stats());
    if state.config.dedup_inflight {
        // `# EOF` closes the openmetrics stream; dedup counters go before it.
        let (led, joined, cancelled) = state.dedup.stats();
        let tail = format!(
            "# TYPE legion_dedup_led counter\nlegion_dedup_led {led}\n\
             # TYPE legion_dedup_joined counter\nlegion_dedup_joined {joined}\n\
             # TYPE legion_dedup_cancelled counter\nlegion_dedup_cancelled {cancelled}\n"
        );
        body = match body.strip_suffix("# EOF\n") {
            Some(head) => format!("{head}{tail}# EOF\n"),
            None => format!("{body}{tail}"),
        };
    }
    (
        [(
            CONTENT_TYPE,
            "application/openmetrics-text; version=1.0.0; charset=utf-8",
        )],
        body,
    )
}
