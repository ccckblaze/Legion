use super::*;

#[test]
fn added_tokens_are_found_by_content() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 7, "content": "<|endoftext|>"}, {"id": 9, "content": "<|user|>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<|user|>").unwrap(), Some(9));
    assert_eq!(added_token_id(dir.path(), "<|observation|>").unwrap(), None);
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(added_token_id(empty.path(), "<|user|>").unwrap(), None);
}

#[test]
fn the_compat_tokenizer_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/tokenizer.json"),
        r#"{"added_tokens": [{"id": 3, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(3));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 5, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(5));
}

#[test]
fn the_compat_chat_template_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(template_file(dir.path(), true).unwrap(), None);
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/chat_template.jinja"),
        "compat",
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("compat")
    );
    // Other checkpoints never read it.
    assert_eq!(template_file(dir.path(), false).unwrap(), None);
    std::fs::write(
        dir.path().join("chat_template.json"),
        r#"{"chat_template": "json"}"#,
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("json")
    );
    std::fs::write(dir.path().join("chat_template.jinja"), "top").unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("top")
    );
}

#[test]
fn template_processing_adds_a_leading_bos_only() {
    // Muse Glimmer 1.5's post-processor: `<|begin_of_text|> $A`, pair `<bos> $A <bos> $B`.
    let p: Json = serde_json::from_str(
        r#"{"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}]}"#,
    )
    .unwrap();
    let s = |t: &str| Some(t.to_string());
    let specials = [s("<|begin_of_text|>"), s("<|end_of_text|>"), None];
    assert_eq!(
        template_adds(&p, &specials),
        vec![("bos", true), ("sep", false)]
    );
    // Another leading token than the BOS is not added as one.
    let other = [s("<s>"), s("</s>"), None];
    assert_eq!(template_adds(&p, &other)[0], ("bos", false));
}

#[test]
fn template_processing_reads_a_trailing_eos_and_a_separator() {
    let p: Json = serde_json::from_str(
        r#"{"single": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "</s>"}}],
            "pair": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "</s>"}},
                     {"SpecialToken": {"id": "</s>"}}, {"Sequence": {"id": "B"}},
                     {"SpecialToken": {"id": "</s>"}}]}"#,
    )
    .unwrap();
    let specials = [None, Some("</s>".to_string()), None];
    assert_eq!(
        template_adds(&p, &specials),
        vec![("eos", true), ("sep", true)]
    );
}
