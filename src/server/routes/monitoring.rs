//! Reverse proxy for the AC922 performance panel: the collector (`tools/ac922/perf_panel.py`)
//! runs on loopback :8077 and reads sources the engine cannot (NVML, diskstats, log tail).
//! Mounting it here keeps every browser request on the engine's own port: `GET /monitoring/`
//! serves the panel page, `GET /monitoring/api/live` its JSON. The paths carry no secrets
//! (same trust as the web UI's static files), so the auth middleware lets GETs through.
//! Set `LEGION_PANEL_PORT` when the collector listens elsewhere.

use axum::Router;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use crate::server::AppState;

fn panel_port() -> String {
    std::env::var("LEGION_PANEL_PORT").unwrap_or_else(|_| "8077".to_string())
}

/// True for the paths this module serves; the auth middleware lets them through.
pub(crate) fn is_public_path(path: &str) -> bool {
    matches!(
        path,
        "/monitoring" | "/monitoring/" | "/monitoring/api/live" | "/monitoring/healthz"
    )
}

pub fn router() -> Router<AppState> {
    Router::new()
        .route(
            "/monitoring",
            get(|| proxy("/", "text/html; charset=utf-8")),
        )
        .route(
            "/monitoring/",
            get(|| proxy("/", "text/html; charset=utf-8")),
        )
        .route(
            "/monitoring/api/live",
            get(|| proxy("/api/live", "application/json")),
        )
        .route(
            "/monitoring/healthz",
            get(|| proxy("/healthz", "text/plain")),
        )
}

fn unavailable(addr: &str, err: &str) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        format!("panel collector unreachable on {addr}: {err}. Start it with /data/work/legion/panel/panel.sh start"),
    )
        .into_response()
}

async fn proxy(rel: &'static str, content_type: &'static str) -> Response {
    let addr = format!("127.0.0.1:{}", panel_port());
    let fetched = tokio::task::spawn_blocking({
        let addr = addr.clone();
        move || {
            use std::io::{Read, Write};
            let mut sock = std::net::TcpStream::connect(&addr)?;
            sock.set_read_timeout(Some(std::time::Duration::from_secs(8)))?;
            sock.set_write_timeout(Some(std::time::Duration::from_secs(4)))?;
            write!(
                sock,
                "GET {rel} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            )?;
            let mut raw = Vec::new();
            sock.read_to_end(&mut raw)?;
            Ok::<_, std::io::Error>(raw)
        }
    })
    .await;
    let raw = match fetched {
        Ok(Ok(raw)) => raw,
        Ok(Err(e)) => return unavailable(&addr, &e.to_string()),
        Err(e) => return unavailable(&addr, &e.to_string()),
    };
    match raw.windows(4).position(|w| w == b"\r\n\r\n") {
        // `no-store` is re-asserted rather than copied because the proxy owns the response:
        // the collector does send it, but forwarding only the content type (which this did)
        // silently discarded it, and a browser then served the panel page out of its own
        // cache. Every tile on screen looked a revision behind - fixed rulers, a fixed
        // acceptance tile, and the request table all reported the old behaviour, and the
        // only way to notice was a hard reload.
        Some(idx) => (
            [
                (header::CONTENT_TYPE, content_type),
                (header::CACHE_CONTROL, "no-store"),
            ],
            raw[idx + 4..].to_vec(),
        )
            .into_response(),
        None => (StatusCode::BAD_GATEWAY, "panel reply had no body").into_response(),
    }
}
