//! `JsonBody` rejections: the failing path is named, a missing `text` field on a known
//! content part type deserializes as empty text, and non-JSON content types still answer 415.
mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::json;

#[tokio::test]
async fn content_part_without_text_field_is_accepted_as_empty() {
    // What an `omitempty`/`omitzero` upstream proxy sends for an empty text part.
    let (status, v) = json_of(post("/v1/chat/completions", chat(json!({"messages": [
        {"role": "user", "content": [{"type": "text"}, {"type": "text", "text": "back"}]},
    ]})))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"].as_str().unwrap(),
        "You said: back"
    );
}

#[tokio::test]
async fn empty_text_part_is_accepted() {
    let (status, v) = json_of(post("/v1/chat/completions", chat(json!({"messages": [
        {"role": "user", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": [{"type": "text", "text": "second"}]},
    ]})))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}

#[tokio::test]
async fn anthropic_block_without_text_field_is_accepted() {
    let (status, v) = json_of(post("/v1/messages", messages(json!({"messages": [
        {"role": "user", "content": [{"type": "text"}]},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    ]})))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}

#[tokio::test]
async fn rejected_body_names_the_failing_path() {
    let (status, v) = json_of(post("/v1/chat/completions", chat(json!({"messages": [{"role": 3}]})))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["param"], "messages[0].role", "{v}");
}

/// A typed failure inside `/v1/responses`' custom reader (which buffers the body to merge
/// `extra_params`, so the extractor's own path tracking stops at the root) still names the
/// failing field: in `param` as well as in the message.
#[tokio::test]
async fn responses_typed_failure_names_the_failing_field() {
    let (status, v) = json_of(post(
        "/v1/responses",
        json!({"model": "mock", "input": "hi", "temperature": "bad"}),
    ))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["param"], "temperature", "{v}");
    let message = v["error"]["message"].as_str().unwrap();
    assert!(message.contains("temperature"), "{message}");
    assert!(!message.contains("data did not match"), "{message}");
}

#[tokio::test]
async fn non_json_content_type_is_415() {
    use axum::body::Body;
    use axum::http::Request;
    for uri in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        let req = Request::post(uri)
            .header("content-type", "text/plain")
            .body(Body::from("hello"))
            .unwrap();
        let (status, _) = send(req).await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{uri}");
    }
}
