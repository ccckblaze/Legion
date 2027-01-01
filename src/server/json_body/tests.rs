use super::*;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use serde_json::json;

#[derive(Debug, Deserialize)]
struct Req {
    messages: Vec<Msg>,
}

#[derive(Debug, Deserialize)]
struct Msg {
    #[allow(dead_code)]
    role: String,
    #[allow(dead_code)]
    content: Option<String>,
}

#[test]
fn path_names_the_failing_field() {
    let e =
        from_value::<Req>(json!({"messages": [{"role": "user", "content": 1}]})).unwrap_err();
    assert_eq!(e.param.as_deref(), Some("messages[0].content"));
    assert!(e.message.contains("invalid type"), "{}", e.message);
}

#[test]
fn root_level_failure_has_no_path() {
    let e = from_value::<Req>(json!("nope")).unwrap_err();
    assert_eq!(e.param, None);
}

/// Mimics a custom impl that buffers the body and runs the derived reader behind it,
/// writing the inner path into the error message the way ResponsesRequest does.
#[derive(Debug)]
struct Buffered;
impl<'de> Deserialize<'de> for Buffered {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let body = serde_json::Value::deserialize(d)?;
        #[derive(Deserialize)]
        struct Typed {
            #[allow(dead_code)]
            temperature: f32,
        }
        let t: Typed = serde_path_to_error::deserialize(body)
            .map_err(|e| D::Error::custom(&format!("{}: {}", e.path(), e.inner())))?;
        let _ = t;
        Ok(Buffered)
    }
}

#[test]
fn a_buffered_inner_path_becomes_the_param() {
    let bytes = br#"{"temperature": "bad"}"#;
    let err = serde_path_to_error::deserialize::<_, Buffered>(
        &mut serde_json::Deserializer::from_slice(bytes),
    )
    .unwrap_err();
    let e = path_error(&err, bytes);
    assert_eq!(e.param.as_deref(), Some("temperature"), "{}", e.message);
}

/// A plain root type error must not be mistaken for a carried path.
#[test]
fn a_root_type_error_keeps_no_param() {
    let bytes = br#""nope""#;
    let err = serde_path_to_error::deserialize::<_, Req>(&mut serde_json::Deserializer::from_slice(
        bytes,
    ))
    .unwrap_err();
    let e = path_error(&err, bytes);
    assert_eq!(e.param, None, "{}", e.message);
}

#[test]
fn excerpt_never_splits_a_multibyte_char() {
    // Long enough, and mixed 2- and 3-byte chars, so the BEFORE and AFTER clipping edges
    // both land inside multibyte sequences at many columns; without the boundary loops in
    // `excerpt`, `from_utf8_lossy` would emit U+FFFD there.
    let text: String = "é漢".chars().cycle().take(200).collect();
    let body = format!("{{\"a\": \"{text}\"}}").into_bytes();
    assert!(body.len() > BEFORE + AFTER + 40, "fixture must clip both edges");
    let cont = |i: usize| i < body.len() && (body[i] & 0xC0) == 0x80;
    let (mut start_edge, mut stop_edge) = (0, 0);
    for col in 1..=body.len() {
        start_edge += usize::from(col >= BEFORE && cont(col - BEFORE));
        stop_edge += usize::from(col + AFTER <= body.len() && cont(col + AFTER));
        let e = excerpt(&body, 1, col).unwrap();
        assert!(!e.contains('\u{fffd}'), "col {col}: {e}");
        assert!(e.chars().count() <= BEFORE + AFTER + 2);
    }
    assert!(start_edge > 0, "no column clipped the leading edge mid-char");
    assert!(stop_edge > 0, "no column clipped the trailing edge mid-char");
}

/// Serde json restarts columns at each newline, so a position on line 2 has to land in
/// line 2 of the body. Line 1 parses cleanly and is longer than the lookahead window, so
/// a snippet that ignored the line number could never contain the failing token.
#[test]
fn excerpt_follows_the_line_of_the_position() {
    let pad = "a".repeat(256);
    let body = format!(
        "{{\"messages\": [{{\"role\": \"user\", \"content\": \"{pad}\"}},\n\
         {{\"role\": \"user\", \"content\": 999}}]}}"
    );
    let e = serde_json::from_str::<Req>(&body).unwrap_err();
    assert_eq!(e.line(), 2, "fixture must fail on line 2");
    let snippet = excerpt(body.as_bytes(), e.line(), e.column()).unwrap();
    assert!(snippet.contains("999"), "{snippet}");
}
