//! Correctness tests for the fused Plan7 + transducer kernel.
//!
//! Ground truth:
//!  - `t/hmmer/fused-plan7-cases.json`: exact scores, shared with the JS and
//!    Python tests (see `t/hmmer/make-fused-plan7-cases.py`).
//!  - The `boss` CLI, for the amino-acid echo transducer with fn3
//!    (`boss --hmmer-plan7 t/hmmer/fn3.hmm --compose aaecho --output-chars SEQ -L|-V`,
//!    and `--hmmer-multihit` for the multihit variants).

use std::collections::HashMap;
use std::path::PathBuf;

use fused_plan7::{
    build_fused_plan7, fused_plan7_forward, fused_plan7_viterbi, parse_hmmer, prepare_machine,
    tokenize, FusedOpts, Semiring,
};
use serde_json::{json, Value};

/// Repo root = crate dir / ../.. (crate lives at <repo>/rust/fused-plan7).
fn repo_root() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop(); // rust/
    p.pop(); // repo root
    p
}

fn read_repo(rel: &str) -> String {
    std::fs::read_to_string(repo_root().join(rel))
        .unwrap_or_else(|e| panic!("reading {rel}: {e}"))
}

/// The amino-acid echo transducer the JS test builds inline.
fn aa_echo() -> Value {
    let aa = "ACDEFGHIKLMNPQRSTVWY";
    let trans: Vec<Value> = aa
        .chars()
        .map(|c| json!({ "in": c.to_string(), "out": c.to_string(), "to": "S" }))
        .collect();
    json!({ "state": [ { "id": "S", "trans": trans } ] })
}

const FN3: &str = "t/hmmer/fn3.hmm";

// ----------------------------------------------------------------------
// Parser
// ----------------------------------------------------------------------

#[test]
fn parses_fn3_hmmer() {
    let model = parse_hmmer(&read_repo(FN3)).unwrap();
    assert_eq!(model.alph.len(), 20, "20-letter amino alphabet");
    assert_eq!(model.alph[0], "A");
    assert!(
        model.nodes.len() >= 80 && model.nodes.len() <= 100,
        "fn3 K in 80..100 (got {})",
        model.nodes.len()
    );
    let node = &model.nodes[0];
    assert_eq!(node.match_emit.len(), 20);
    assert_eq!(node.ins_emit.len(), 20);
    assert!(node.m_to_m >= 0.0 && node.m_to_m <= 1.0);
    // Null model = SwissProt background.
    assert!((model.null_emit[0] - 0.0825).abs() < 1e-4);
}

// ----------------------------------------------------------------------
// fn3 + AA-echo vs boss CLI references
// ----------------------------------------------------------------------

/// `boss --hmmer-plan7 fn3.hmm --compose aaecho --output-chars SEQ -L` (single-hit).
const FN3_SH_FORWARD: &[(&str, f64)] = &[
    ("", -15.775871523088234),
    ("A", -17.23392012512111),
    ("ACDE", -25.700850015908266),
    ("VLIWFYH", -35.40283661099204),
];

/// `... -V` (single-hit Viterbi).
const FN3_SH_VITERBI: &[(&str, f64)] = &[
    ("A", -20.979034112531608),
    ("ACDE", -29.964893469097063),
    ("VLIWFYH", -38.86027997772892),
];

/// `boss --hmmer-multihit fn3.hmm --compose aaecho --output-chars SEQ -L`.
const FN3_MH_FORWARD: &[(&str, f64)] = &[
    ("ACDE", -26.3939428352782),
    ("VLIWFYH", -36.09581217985952),
];

/// `... --hmmer-multihit ... -V`.
const FN3_MH_VITERBI: &[(&str, f64)] = &[
    ("ACDE", -30.658040649657007),
    ("VLIWFYH", -39.55342715828887),
];

fn build_fn3() -> (fused_plan7::PreparedMachine, fused_plan7::HmmerModel) {
    let model = parse_hmmer(&read_repo(FN3)).unwrap();
    let td = prepare_machine(&aa_echo(), &HashMap::new()).unwrap();
    (td, model)
}

#[test]
fn fn3_singlehit_forward_matches_boss() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: false, l: 400.0 });
    for &(seq, expected) in FN3_SH_FORWARD {
        let toks = tokenize(seq, &td.output_alphabet).unwrap();
        let got = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
        // boss's log-sum-exp is a lookup table, so it can be out by ~1e-4.
        assert!(
            (got - expected).abs() < 1e-3,
            "fn3 SH Forward '{seq}': got {got}, boss {expected}, diff {}",
            (got - expected).abs()
        );
    }
}

#[test]
fn fn3_singlehit_viterbi_matches_boss() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: false, l: 400.0 });
    for &(seq, expected) in FN3_SH_VITERBI {
        let toks = tokenize(seq, &td.output_alphabet).unwrap();
        let got = fused_plan7_viterbi(&fm, &toks);
        assert!(
            (got - expected).abs() < 1e-3,
            "fn3 SH Viterbi '{seq}': got {got}, boss {expected}, diff {}",
            (got - expected).abs()
        );
    }
}

#[test]
fn fn3_multihit_forward_matches_boss() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: true, l: 400.0 });
    for &(seq, expected) in FN3_MH_FORWARD {
        let toks = tokenize(seq, &td.output_alphabet).unwrap();
        let got = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
        assert!(
            (got - expected).abs() < 1e-3,
            "fn3 MH Forward '{seq}': got {got}, boss {expected}, diff {}",
            (got - expected).abs()
        );
    }
}

#[test]
fn fn3_multihit_viterbi_matches_boss() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: true, l: 400.0 });
    for &(seq, expected) in FN3_MH_VITERBI {
        let toks = tokenize(seq, &td.output_alphabet).unwrap();
        let got = fused_plan7_viterbi(&fm, &toks);
        assert!(
            (got - expected).abs() < 1e-3,
            "fn3 MH Viterbi '{seq}': got {got}, boss {expected}, diff {}",
            (got - expected).abs()
        );
    }
}

// ----------------------------------------------------------------------
// Structural / semiring properties (mirror the JS test)
// ----------------------------------------------------------------------

#[test]
fn forward_finite_and_negative() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts::default());
    let toks = tokenize("ACDE", &td.output_alphabet).unwrap();
    let f = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
    assert!(f.is_finite() && f < 0.0, "Forward finite & negative: {f}");
}

#[test]
fn viterbi_le_forward_and_strictly_less() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts::default());
    let toks = tokenize("ACDE", &td.output_alphabet).unwrap();
    let f = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
    let v = fused_plan7_viterbi(&fm, &toks);
    assert!(f.is_finite() && v.is_finite());
    assert!(v <= f + 1e-10, "Viterbi {v} <= Forward {f}");
    // Multiple paths contribute, so Forward strictly exceeds Viterbi.
    assert!(f > v + 1e-6, "Forward {f} > Viterbi {v}");
}

#[test]
fn empty_sequence_finite() {
    let (td, model) = build_fn3();
    let fm = build_fused_plan7(&model, &td, FusedOpts::default());
    let f = fused_plan7_forward(&fm, &[], Semiring::LogSumExp);
    assert!(f.is_finite() && f < 0.0, "empty Forward finite & negative: {f}");
}

#[test]
fn mismatched_alphabet_gives_neg_inf() {
    // fn3 (amino) composed with a 0/1 bit-echo: no amino input matches 0/1, so
    // no valid path -> -inf (mirrors the JS bitecho test).
    let model = parse_hmmer(&read_repo(FN3)).unwrap();
    let bitecho = read_repo("t/machine/bitecho.json");
    let bitecho: Value = serde_json::from_str(&bitecho).unwrap();
    let td = prepare_machine(&bitecho, &HashMap::new()).unwrap();
    let fm = build_fused_plan7(&model, &td, FusedOpts::default());
    let toks = tokenize("010101", &td.output_alphabet).unwrap();
    let f = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
    assert!(f == f64::NEG_INFINITY || f < -1e30, "expected -inf, got {f}");
}

// ----------------------------------------------------------------------
// Exact reference scores, shared with the JS and Python tests
// ----------------------------------------------------------------------

/// Parameters for a reference transducer: a list of JSON files and/or objects.
fn reference_params(spec: &Value) -> HashMap<String, f64> {
    let mut params = HashMap::new();
    for p in spec["params"].as_array().into_iter().flatten() {
        let map: HashMap<String, f64> = match p.as_str() {
            Some(path) => serde_json::from_str(&read_repo(path)).unwrap(),
            None => serde_json::from_value(p.clone()).unwrap(),
        };
        params.extend(map);
    }
    params
}

/// Covers transducers that write without reading, read without writing, have
/// silent cycles, or cannot read every residue, including `translate` and the
/// 132-state `prot2dna`.
#[test]
fn matches_exact_reference_scores() {
    let refs: Value = serde_json::from_str(&read_repo("t/hmmer/fused-plan7-cases.json")).unwrap();
    let cases = refs["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for c in cases {
        let spec = &refs["transducers"][c["transducer"].as_str().unwrap()];
        let machine = match spec["file"].as_str() {
            Some(path) => serde_json::from_str(&read_repo(path)).unwrap(),
            None => spec["machine"].clone(),
        };
        let td = prepare_machine(&machine, &reference_params(spec)).unwrap();
        let model = parse_hmmer(&read_repo(c["hmm"].as_str().unwrap())).unwrap();
        let multihit = c["multihit"].as_bool().unwrap();
        let fm = build_fused_plan7(&model, &td, FusedOpts { multihit, l: 400.0 });
        let toks = tokenize(c["seq"].as_str().unwrap(), &td.output_alphabet).unwrap();
        let fwd = fused_plan7_forward(&fm, &toks, Semiring::LogSumExp);
        let vit = fused_plan7_viterbi(&fm, &toks);
        assert!((fwd - c["forward"].as_f64().unwrap()).abs() < 1e-6, "Forward {fwd} for {c}");
        assert!((vit - c["viterbi"].as_f64().unwrap()).abs() < 1e-6, "Viterbi {vit} for {c}");
    }
}

// ----------------------------------------------------------------------
// Edge cases
// ----------------------------------------------------------------------

#[test]
fn longer_expected_length_lowers_forward() {
    // Larger expected length L shifts the N/C loop weights; the kernel should
    // remain finite and monotone-ish. Mostly a smoke test for the L plumbing.
    let (td, model) = build_fn3();
    let toks = tokenize("ACDE", &td.output_alphabet).unwrap();
    let f10 = {
        let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: false, l: 10.0 });
        fused_plan7_forward(&fm, &toks, Semiring::LogSumExp)
    };
    let f1000 = {
        let fm = build_fused_plan7(&model, &td, FusedOpts { multihit: false, l: 1000.0 });
        fused_plan7_forward(&fm, &toks, Semiring::LogSumExp)
    };
    assert!(f10.is_finite() && f1000.is_finite());
    // Matches the JS: L=10 -> -18.78, L=1000 -> -27.53 (longer L => more loop mass spread, lower).
    assert!(f1000 < f10, "L=1000 ({f1000}) < L=10 ({f10})");
}
