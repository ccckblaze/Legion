//! `POST /v1/messages/count_tokens`

use axum::Json;
use axum::extract::State;
use serde_json::{Value, json};

use crate::api::anthropic::MessagesRequest;
use crate::server::AppState;
use crate::server::convert;
use crate::server::error::AnthropicError;
use crate::server::json_body::{JsonBody, JsonBodyError};

/// The Messages body, where `max_tokens` is optional (it is irrelevant to counting).
pub async fn count_tokens(
    State(state): State<AppState>,
    body: Result<JsonBody<Value>, JsonBodyError>,
) -> Result<Json<Value>, AnthropicError> {
    let JsonBody(mut body) = body?;
    if let Some(obj) = body.as_object_mut() {
        obj.entry("max_tokens").or_insert(json!(1));
    }
    let req: MessagesRequest = crate::server::json_body::from_value(body)?;
    let gen_req = convert::messages_request(&state, &req)?;
    let input_tokens = state.engine.count_tokens(&gen_req)?;
    Ok(Json(json!({ "input_tokens": input_tokens })))
}
