//! A JSON body extractor with diagnosable rejections.
//!
//! axum's `Json` renders a deserialization failure as one canned sentence plus a byte
//! column, which is undiagnosable from outside a large body: the caller cannot tell which
//! message or content part was at fault. `JsonBody` keeps axum's accept rules (a JSON
//! `Content-Type` gate answering 415, a buffered body under `--max-request-mb` answering
//! 413, a trailing-token check) but rejects with an [`ApiError`] whose `param` is the
//! failing JSON path and whose message carries the serde error plus an excerpt of the
//! body around it.

use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::{BytesRejection, FailedToBufferBody};
use axum::extract::{FromRequest, Request};
use axum::http::{HeaderMap, header::CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;

use super::error::ApiError;

/// Bytes of body kept before and after the failure column when excerpting.
const BEFORE: usize = 160;
const AFTER: usize = 40;

pub struct JsonBody<T>(pub T);

/// A rejection that carries the diagnostics while satisfying `IntoResponse`; handlers
/// convert it into their own front-end error shape before the client ever sees it.
pub struct JsonBodyError(pub ApiError);

impl From<JsonBodyError> for ApiError {
    fn from(e: JsonBodyError) -> Self {
        e.0
    }
}

impl From<ApiError> for JsonBodyError {
    fn from(e: ApiError) -> Self {
        Self(e)
    }
}

impl IntoResponse for JsonBodyError {
    fn into_response(self) -> Response {
        (self.0.status(), Json(self.0.to_openai())).into_response()
    }
}

impl<T, S> FromRequest<S> for JsonBody<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = JsonBodyError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        if !json_content_type(req.headers()) {
            return Err(JsonBodyError(ApiError::unsupported(
                "Expected request with `Content-Type: application/json`",
            )));
        }
        let bytes = Bytes::from_request(req, state).await?;
        let mut de = serde_json::Deserializer::from_slice(&bytes);
        let value: T =
            serde_path_to_error::deserialize(&mut de).map_err(|e| path_error(&e, &bytes))?;
        de.end().map_err(|e| plain_error(&e, &bytes))?;
        Ok(JsonBody(value))
    }
}

impl From<BytesRejection> for JsonBodyError {
    fn from(e: BytesRejection) -> Self {
        // The body limit from `middleware::body_limit` surfaces as a length rejection
        // while buffering; everything else about the body is the caller's mistake (400).
        if matches!(
            e,
            BytesRejection::FailedToBufferBody(FailedToBufferBody::LengthLimitError(_))
        ) {
            return JsonBodyError(ApiError::too_large("request body too large"));
        }
        JsonBodyError(ApiError::invalid(e.body_text()))
    }
}

/// Deserializes an already-parsed `Value` with the failing path as the error `param`.
pub fn from_value<T: DeserializeOwned>(value: serde_json::Value) -> Result<T, ApiError> {
    serde_path_to_error::deserialize(value).map_err(|e| {
        let path = e.path().to_string();
        let message = e.inner().to_string();
        if path == "." {
            ApiError::invalid(message)
        } else {
            ApiError::invalid_param(&path, message)
        }
    })
}

/// Same accept rule as axum: an `application/json` mime or a `+json` structured suffix.
fn json_content_type(headers: &HeaderMap) -> bool {
    let Some(content_type) = headers.get(CONTENT_TYPE) else {
        return false;
    };
    let Ok(content_type) = content_type.to_str() else {
        return false;
    };
    let main = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    main == "application/json" || (main.starts_with("application/") && main.ends_with("+json"))
}

/// A serde failure with a path: `param` is the failing field, `message` the serde error
/// plus a body excerpt around its position. An untagged enum rejects at the enum's own
/// location, which is as precise as that shape allows.
fn path_error(err: &serde_path_to_error::Error<serde_json::Error>, bytes: &[u8]) -> ApiError {
    let inner = err.inner();
    let path = err.path().to_string();
    let message = match excerpt(bytes, inner.line(), inner.column()) {
        Some(snippet) => format!("{inner} near `{snippet}`"),
        None => inner.to_string(),
    };
    if path == "." {
        // A custom `Deserialize` impl that buffers the body before running the derived
        // reader (ResponsesRequest merging `extra_params`) cannot carry the inner field
        // path through serde_json's error channel; the impl writes it into the message as
        // `path: message`, and it is recovered here so `param` still names the field.
        if let Some((head, _)) = message.split_once(": ")
            && !head.is_empty()
            && head.bytes().all(|b| b.is_ascii_alphanumeric() || b".[]_".contains(&b))
        {
            let named = head.to_string();
            return ApiError::invalid_param(&named, message);
        }
        return ApiError::invalid(message);
    }
    ApiError::invalid_param(&path, message)
}

/// A serde failure without path context (a trailing token after a valid value).
fn plain_error(err: &serde_json::Error, bytes: &[u8]) -> ApiError {
    let message = match excerpt(bytes, err.line(), err.column()) {
        Some(snippet) => format!("{err} near `{snippet}`"),
        None => err.to_string(),
    };
    ApiError::invalid(message)
}

/// A bounded window of the body around a serde (1-based line, 1-based column) position,
/// clipped to char boundaries. Serde json counts columns per line, so the line has to be
/// converted back into an absolute byte offset first.
fn excerpt(bytes: &[u8], line: usize, column: usize) -> Option<String> {
    if bytes.is_empty() || column == 0 {
        return None;
    }
    let mut end = column.min(bytes.len());
    if line > 1 {
        // offset just past the (line-1)-th newline; an unterminated last line clamps to EOS
        let mut seen = 0;
        for (i, b) in bytes.iter().enumerate() {
            if *b == b'\n' {
                seen += 1;
                if seen == line - 1 {
                    end = i + column.min(bytes.len() - i - 1);
                    break;
                }
            }
        }
        if seen < line - 1 {
            end = bytes.len();
        }
    }
    let mut start = end.saturating_sub(BEFORE);
    while start < end && (bytes[start] & 0xC0) == 0x80 {
        start += 1; // forward to the lead byte under `start`
    }
    let mut stop = (end + AFTER).min(bytes.len());
    while stop < bytes.len() && (bytes[stop] & 0xC0) == 0x80 {
        stop += 1; // never cut a multi-byte char in half
    }
    let text = String::from_utf8_lossy(&bytes[start..stop]);
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if stop < bytes.len() { "…" } else { "" };
    Some(format!("{prefix}{text}{suffix}"))
}

#[cfg(test)]
mod tests;
