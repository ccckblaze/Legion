use super::declared;

#[test]
fn a_native_file_asks_for_nothing() {
    assert_eq!(declared(None, None, None), None);
}

#[test]
fn a_declared_none_is_native() {
    assert_eq!(declared(Some("none"), None, None), None);
    assert_eq!(declared(Some("none"), Some(1.0), None), None);
    assert_eq!(declared(Some(""), None, None), None);
}

#[test]
fn yarn_is_refused_by_name() {
    assert_eq!(
        declared(Some("yarn"), Some(4.0), None).as_deref(),
        Some("`rope.scaling.type` yarn")
    );
}

#[test]
fn every_other_scaling_type_is_refused_too() {
    for kind in ["linear", "llama-3", "longrope", "ntk"] {
        assert!(declared(Some(kind), None, None).is_some(), "{kind}");
    }
}

#[test]
fn a_factor_above_one_is_an_extension_without_a_type() {
    assert_eq!(
        declared(None, Some(16.0), None).as_deref(),
        Some("`rope.scaling.factor` 16")
    );
    assert_eq!(declared(None, Some(1.0), None), None);
}

#[test]
fn the_legacy_log_multiplier_names_a_scaling() {
    assert_eq!(
        declared(None, None, Some(0.1)).as_deref(),
        Some("`rope.scaling.yarn_log_multiplier`")
    );
}
