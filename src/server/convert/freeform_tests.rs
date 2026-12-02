//! `custom` (freeform) tools on `/v1/responses`: declared, replayed, echoed by name.

use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::engine::mock::{MockConfig, MockEngine};

fn state() -> AppState {
    AppState::new(Arc::new(MockEngine::new(MockConfig::default())))
}

#[tokio::test]
async fn custom_tool_declared_with_an_input_string_property() {
    let req: openai::ResponsesRequest = serde_json::from_value(json!({
        "model": "mock",
        "input": "hi",
        "tools": [
            {"type": "custom", "name": "apply_patch", "description": "Edit files",
             "format": {"type": "text"}},
            {"type": "function", "name": "search", "parameters": {"type": "object"}}
        ]
    }))
    .unwrap();
    let gre = responses_request(&state(), &req).unwrap();
    let Prompt::Chat { tools, .. } = &gre.prompt else {
        panic!("not a chat");
    };
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].name, "apply_patch");
    assert_eq!(
        tools[0].parameters,
        json!({"type": "object", "properties": {"input": {"type": "string"}},
               "required": ["input"]})
    );
    assert_eq!(
        tools[0].description.as_deref(),
        Some("Edit files"),
        "custom tools keep their description"
    );
    assert!(!tools[0].strict);
    assert_eq!(tools[1].parameters, json!({"type": "object"}));
}

#[tokio::test]
async fn non_function_non_custom_tool_still_rejected() {
    let req: openai::ResponsesRequest = serde_json::from_value(json!({
        "model": "mock",
        "input": "hi",
        "tools": [{"type": "web_search"}]
    }))
    .unwrap();
    let err = responses_request(&state(), &req).unwrap_err();
    assert_eq!(err.param.as_deref(), Some("tools[0]"));
}

#[tokio::test]
async fn custom_call_and_output_replay_as_chat() {
    let req: openai::ResponsesRequest = serde_json::from_value(json!({
        "model": "mock",
        "input": [
            {"type": "message", "role": "user", "content": "fix it"},
            {"type": "custom_tool_call", "call_id": "call_9", "name": "apply_patch",
             "input": "*** Begin Patch\n*** Update File: a.txt\n-x\n+y\n*** End Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_9", "output": "ok"}
        ]
    }))
    .unwrap();
    let gre = responses_request(&state(), &req).unwrap();
    let Prompt::Chat { messages, .. } = &gre.prompt else {
        panic!("not a chat");
    };
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, Some(Role::User));
    assert_eq!(messages[1].role, Some(Role::Assistant));
    assert_eq!(messages[1].tool_calls.len(), 1);
    let call = &messages[1].tool_calls[0];
    assert_eq!(call.id, "call_9");
    assert_eq!(call.name, "apply_patch");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&call.arguments).unwrap(),
        json!({"input": "*** Begin Patch\n*** Update File: a.txt\n-x\n+y\n*** End Patch"}),
        "the payload rides the declared string property so the template replays it"
    );
    assert_eq!(messages[2].role, Some(Role::Tool));
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_9"));
    assert_eq!(messages[2].content, "ok");
}

#[tokio::test]
async fn custom_output_accepts_the_input_field_alias() {
    // Some clients name the payload field `input` on the output item as well.
    let req: openai::ResponsesRequest = serde_json::from_value(json!({
        "model": "mock",
        "input": [
            {"type": "message", "role": "user", "content": "go"},
            {"type": "custom_tool_call", "call_id": "c1", "name": "free", "input": "text"},
            {"type": "custom_tool_call_output", "call_id": "c1", "input": "done"}
        ]
    }))
    .unwrap();
    let gre = responses_request(&state(), &req).unwrap();
    let Prompt::Chat { messages, .. } = &gre.prompt else {
        panic!("not a chat");
    };
    assert_eq!(messages.last().unwrap().content, "done");
}

#[tokio::test]
async fn custom_call_accepts_structured_input_by_stringifying() {
    let req: openai::ResponsesRequest = serde_json::from_value(json!({
        "model": "mock",
        "input": [
            {"type": "message", "role": "user", "content": "go"},
            {"type": "custom_tool_call", "call_id": "c1", "name": "free", "input": {"a": 1}}
        ]
    }))
    .unwrap();
    let gre = responses_request(&state(), &req).unwrap();
    let Prompt::Chat { messages, .. } = &gre.prompt else {
        panic!("not a chat");
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&messages[1].tool_calls[0].arguments).unwrap(),
        json!({"input": "{\"a\":1}"})
    );
}
