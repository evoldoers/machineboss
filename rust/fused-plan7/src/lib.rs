//! Fused Plan7 + transducer Forward/Viterbi kernel (Rust).
//!
//! A port of Machine Boss's CPU JavaScript kernel `js/webgpu/cpu/fused-plan7.mjs`.
//! It scores an output sequence (e.g. DNA) against a protein Plan7 profile HMM
//! *fused* with a protein->output transducer (e.g. a codon + intron model),
//! without materializing the composed state space. The result is the same as
//! `boss --hmmer-plan7 profile.hmm --compose transducer.json -L` (or `-V`; but
//! where there are silent cycles, `boss` sums them out when composing, so its
//! Viterbi score can be higher than that of the single best path).
//!
//! # What this crate provides
//!
//! - [`parse_hmmer`] — parse an HMMER3 text profile (self-contained).
//! - [`prepare_machine`] — turn a Machine Boss JSON transducer + params into a
//!   SPARSE log-transition representation (see below).
//! - [`tokenize`] — map a symbol string to 1-based token indices.
//! - [`build_fused_plan7`] — build the fused-machine data (`fm`) once.
//! - [`fused_plan7_forward`] / [`fused_plan7_viterbi`] — run the DP.
//!
//! # Cost
//!
//! Only transducer transitions that exist are visited: per `(in_tok, out_tok)`,
//! a list of `(src, dst, log_weight)` edges. The cost is `O(L * K * nnz)`, times
//! the number of passes needed for paths on which residues are read silently.
//!
//! # Numerics
//!
//! All math is f64. The tests check against exact scores to within 1e-6.
//!
//! # Wasm
//!
//! The crate builds for `wasm32-unknown-unknown`. The hot DP path uses only
//! `Vec<f64>` scratch and `f64` math (no threads / filesystem). `serde_json` is
//! used only to parse a transducer JSON `Value` up front.
//!
//! # Calling from another Rust crate
//!
//! ```no_run
//! use std::collections::HashMap;
//! use serde_json::Value;
//! use fused_plan7::{
//!     parse_hmmer, prepare_machine, tokenize,
//!     build_fused_plan7, fused_plan7_forward, fused_plan7_viterbi,
//!     FusedOpts, Semiring,
//! };
//!
//! # fn run() -> Result<(), String> {
//! let hmm_text: String = std::fs::read_to_string("profile.hmm").map_err(|e| e.to_string())?;
//! let model = parse_hmmer(&hmm_text)?;
//!
//! let machine_json: Value =
//!     serde_json::from_str(&std::fs::read_to_string("prot2dna.json").map_err(|e| e.to_string())?)
//!         .map_err(|e| e.to_string())?;
//! let params: HashMap<String, f64> = HashMap::new(); // fill codon/flank params
//! let transducer = prepare_machine(&machine_json, &params)?;
//!
//! let fm = build_fused_plan7(&model, &transducer, FusedOpts { multihit: false, l: 400.0 });
//!
//! let dna = tokenize("ATGGCAGATGAA", &transducer.output_alphabet)?;
//! let fwd = fused_plan7_forward(&fm, &dna, Semiring::LogSumExp);
//! let vit = fused_plan7_viterbi(&fm, &dna);
//! println!("forward={fwd} viterbi={vit}");
//! # Ok(())
//! # }
//! ```

pub mod fused;
pub mod hmmer;
pub mod logmath;
pub mod machine_prep;

// ---- Public re-exports (the documented API surface) ----
pub use fused::{build_fused_plan7, fused_plan7_forward, fused_plan7_viterbi, FusedOpts, FusedPlan7};
pub use hmmer::{calc_match_occupancy, parse_hmmer, HmmerModel, HmmerNode};
pub use logmath::{logaddexp, logmax, safe_log, Semiring, NEG_INF};
pub use machine_prep::{
    evaluate_weight, prepare_machine, token_index, tokenize, PreparedMachine, SparseEdge,
};
