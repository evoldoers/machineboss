//! Fused Plan7 + transducer Forward/Viterbi kernel.
//!
//! Port of `js/webgpu/cpu/fused-plan7.mjs`, with the same structure and names.
//! Computes the same quantity as
//! `boss --hmmer-plan7 profile.hmm --compose transducer.json -L` (or `-V`)
//! without materializing the composed state space.
//!
//! Each composite path must be counted exactly once, so the order in which the
//! two machines move is fixed, following the "waiting machine" convention that
//! `boss` uses for composition:
//!
//!   1. Whenever Plan7 has just emitted a residue (or is at the start), the
//!      transducer makes all its input-free moves: silent transitions, and
//!      transitions that write output without reading a residue.
//!   2. The transducer then waits, and Plan7 makes its silent moves, up to the
//!      next state that emits.
//!   3. Plan7 emits a residue, and the transducer reads it, with or without
//!      writing an output symbol.
//!
//! So there are two disjoint sets of DP cells, each with `R = 2K+3` rows of
//! `S_td` transducer states:
//!
//! ```text
//!   row          0..K-1   K..2K-1   2K   2K+1   2K+2
//!   post[row]    Mx_k     Ix_k      Nx   Cx     Jx     (just emitted; step 1)
//!   pre[row]     M_k      I_k       N    C      J      (about to emit; step 3)
//! ```
//!
//! and emission maps `pre[row]` to `post[row]` for every row.
//!
//! Wasm-safe: the DP uses only `Vec<f64>` scratch and `f64` math.

// Index loops mirror the JS reference line for line.
#![allow(clippy::needless_range_loop)]

use crate::hmmer::{calc_match_occupancy, HmmerModel};
use crate::logmath::{safe_log, Semiring, NEG_INF};
use crate::machine_prep::{PreparedMachine, SparseEdge};

/// Stop summing silent-consumption passes once each adds less than this (log units).
const CONVERGENCE_TOL: f64 = 1e-12;

/// Options for [`build_fused_plan7`] (mirrors the JS `opts`).
#[derive(Clone, Copy, Debug)]
pub struct FusedOpts {
    pub multihit: bool,
    pub l: f64,
}

impl Default for FusedOpts {
    /// Matches the JS default `{ multihit: false, L: 400 }`.
    fn default() -> Self {
        FusedOpts {
            multihit: false,
            l: 400.0,
        }
    }
}

/// The fused-machine data (`fm`) built once and reused across sequences.
///
/// Mirrors the object returned by `buildFusedPlan7`, but the transducer is held
/// by reference to a [`PreparedMachine`] (sparse edges) rather than copied as a
/// dense tensor.
pub struct FusedPlan7<'a> {
    pub k: usize,
    pub n_aa: usize,
    pub s_td: usize,

    // Per-node core transitions (log-space).
    log_m_to_m: Vec<f64>,
    log_m_to_i: Vec<f64>,
    log_m_to_d: Vec<f64>,
    log_i_to_m: Vec<f64>,
    log_i_to_i: Vec<f64>,
    log_d_to_m: Vec<f64>,
    log_d_to_d: Vec<f64>,

    // Per-node emissions (log-space), flat K*n_aa.
    log_match_emit: Vec<f64>,
    log_ins_emit: Vec<f64>,

    // Local-mode begin entry, per node (log-space).
    log_b_entry: Vec<f64>,

    // Flanking weights (log-space scalars).
    log_n_loop: f64,
    log_n_to_b: f64,
    log_e_to_cx: f64,
    log_e_to_jx: f64,
    log_c_loop: f64,
    log_c_to_t: f64,
    log_j_loop: f64,
    log_j_to_b: f64,

    // Background/null emission (log-space), length n_aa.
    log_null_emit: Vec<f64>,

    // Amino-acid index -> transducer input token. Residues the transducer cannot
    // read have all their emission weights set to NEG_INF.
    aa_to_td_in: Vec<usize>,

    // The prepared transducer (sparse edges).
    td: &'a PreparedMachine,
}

impl FusedPlan7<'_> {
    /// Emission log-weights of a row.
    #[inline]
    fn row_emit(&self, row: usize) -> &[f64] {
        let (k, n) = (self.k, self.n_aa);
        if row < k {
            &self.log_match_emit[row * n..(row + 1) * n]
        } else if row < 2 * k {
            &self.log_ins_emit[(row - k) * n..(row - k + 1) * n]
        } else {
            &self.log_null_emit
        }
    }
}

/// Build the fused Plan7 data from a parsed HMMER model + prepared transducer.
///
/// Faithful port of `buildFusedPlan7`.
pub fn build_fused_plan7<'a>(
    model: &HmmerModel,
    transducer: &'a PreparedMachine,
    opts: FusedOpts,
) -> FusedPlan7<'a> {
    let k = model.nodes.len();
    let n_aa = model.alph.len();
    let s_td = transducer.n_states;

    // Per-node core transitions.
    let mut log_m_to_m = vec![0.0; k];
    let mut log_m_to_i = vec![0.0; k];
    let mut log_m_to_d = vec![0.0; k];
    let mut log_i_to_m = vec![0.0; k];
    let mut log_i_to_i = vec![0.0; k];
    let mut log_d_to_m = vec![0.0; k];
    let mut log_d_to_d = vec![0.0; k];
    for kk in 0..k {
        let n = &model.nodes[kk];
        log_m_to_m[kk] = safe_log(n.m_to_m);
        log_m_to_i[kk] = safe_log(n.m_to_i);
        log_m_to_d[kk] = safe_log(n.m_to_d);
        log_i_to_m[kk] = safe_log(n.i_to_m);
        log_i_to_i[kk] = safe_log(n.i_to_i);
        log_d_to_m[kk] = safe_log(n.d_to_m);
        log_d_to_d[kk] = safe_log(n.d_to_d);
    }

    // Per-node emissions, flat K*n_aa.
    let mut log_match_emit = vec![0.0; k * n_aa];
    let mut log_ins_emit = vec![0.0; k * n_aa];
    for kk in 0..k {
        for a in 0..n_aa {
            log_match_emit[kk * n_aa + a] = safe_log(model.nodes[kk].match_emit[a]);
            log_ins_emit[kk * n_aa + a] = safe_log(model.nodes[kk].ins_emit[a]);
        }
    }

    // Local-mode begin entry (occupancy-weighted).
    let occ = calc_match_occupancy(model);
    let mut z = 0.0_f64;
    for kk in 1..k {
        z += occ[kk] * (k - kk + 1) as f64;
    }
    let mut log_b_entry = vec![NEG_INF; k];
    if z > 0.0 {
        for kk in 0..k.saturating_sub(1) {
            // fused index kk maps to profile node kk+1
            log_b_entry[kk] = if occ[kk + 1] > 0.0 {
                (occ[kk + 1] / z).ln()
            } else {
                NEG_INF
            };
        }
        if k >= 1 {
            log_b_entry[k - 1] = NEG_INF; // last node: no entry in local
        }
    }

    // Flanking weights.
    let l = opts.l;
    let log_n_loop = (l / (l + 1.0)).ln();
    let log_n_to_b = (1.0 / (l + 1.0)).ln();
    let log_c_loop = (l / (l + 1.0)).ln();
    let log_c_to_t = (1.0 / (l + 1.0)).ln();

    let (log_e_to_cx, log_e_to_jx, log_j_loop, log_j_to_b) = if opts.multihit {
        (
            0.5_f64.ln(),
            0.5_f64.ln(),
            (l / (l + 1.0)).ln(),
            (1.0 / (l + 1.0)).ln(),
        )
    } else {
        (0.0, NEG_INF, NEG_INF, NEG_INF)
    };

    // Null model emissions.
    let mut log_null_emit = vec![0.0; n_aa];
    for a in 0..n_aa {
        log_null_emit[a] = safe_log(model.null_emit[a]);
    }

    // aa index -> transducer input token.
    let mut aa_to_td_in = vec![0usize; n_aa];
    for a in 0..n_aa {
        let sym = &model.alph[a];
        if let Some(pos) = transducer.input_alphabet.iter().position(|t| t == sym) {
            aa_to_td_in[a] = pos;
        } else {
            // The transducer cannot read this residue, so it can never be emitted.
            // (Leaving it mapped to token 0 would treat it as epsilon.)
            log_null_emit[a] = NEG_INF;
            for kk in 0..k {
                log_match_emit[kk * n_aa + a] = NEG_INF;
                log_ins_emit[kk * n_aa + a] = NEG_INF;
            }
        }
    }

    FusedPlan7 {
        k,
        n_aa,
        s_td,
        log_m_to_m,
        log_m_to_i,
        log_m_to_d,
        log_i_to_m,
        log_i_to_i,
        log_d_to_m,
        log_d_to_d,
        log_match_emit,
        log_ins_emit,
        log_b_entry,
        log_n_loop,
        log_n_to_b,
        log_e_to_cx,
        log_e_to_jx,
        log_c_loop,
        log_c_to_t,
        log_j_loop,
        log_j_to_b,
        log_null_emit,
        aa_to_td_in,
        td: transducer,
    }
}

// =========================================================================
// Internal helpers
// =========================================================================

/// `out[dst] = plus(out[dst], offset + reduce_src(v[src] + weight))` over a
/// sparse edge list sorted by `(dst, src)`.
fn add_edges(edges: &[SparseEdge], v: &[f64], offset: f64, out: &mut [f64], sem: Semiring) {
    let mut i = 0usize;
    while i < edges.len() {
        let dst = edges[i].dst;
        let mut j = i + 1;
        while j < edges.len() && edges[j].dst == dst {
            j += 1;
        }
        let x = sem.reduce(edges[i..j].iter().map(|e| v[e.src as usize] + e.log_weight));
        let o = &mut out[dst as usize];
        *o = sem.plus(*o, offset + x);
        i = j;
    }
}

/// Close each row of `cells` under the transducer's silent transitions.
fn close_td_silent(cells: &mut [f64], fm: &FusedPlan7, sem: Semiring) {
    let silent = fm.td.edges_for(0, 0);
    if silent.is_empty() {
        return;
    }
    let s = fm.s_td;
    let mut current = vec![NEG_INF; s];
    let mut next = vec![NEG_INF; s];
    for row in cells.chunks_exact_mut(s) {
        if row.iter().all(|&x| x == NEG_INF) {
            continue;
        }
        current.copy_from_slice(row);
        for _ in 0..100 {
            next.copy_from_slice(row);
            add_edges(silent, &current, 0.0, &mut next, sem);
            let changed = next.iter().zip(&current).any(|(n, c)| (n - c).abs() > 1e-10);
            std::mem::swap(&mut current, &mut next);
            if !changed {
                break;
            }
        }
        row.copy_from_slice(&current);
    }
}

/// Plan7 emits a residue from every `pre` row; the transducer reads it and
/// writes `out_tok` (0 = nothing). Accumulates into the matching rows of `post`.
fn emit(pre: &[f64], out_tok: usize, post: &mut [f64], fm: &FusedPlan7, sem: Semiring) {
    let s = fm.s_td;
    for (row, (v, out)) in pre.chunks_exact(s).zip(post.chunks_exact_mut(s)).enumerate() {
        if v.iter().all(|&x| x == NEG_INF) {
            continue;
        }
        for (a, &w) in fm.row_emit(row).iter().enumerate() {
            if w != NEG_INF {
                add_edges(fm.td.edges_for(fm.aa_to_td_in[a], out_tok), v, w, out, sem);
            }
        }
    }
}

/// Constants for the silent cycle `B -> M_k -> E -> Jx -> B`.
struct BLoop {
    entry_sum: f64,
    star: f64,
}

impl BLoop {
    fn new(fm: &FusedPlan7, sem: Semiring) -> Self {
        let entry_sum = sem.reduce(fm.log_b_entry.iter().copied());
        let cycle = entry_sum + fm.log_e_to_jx + fm.log_j_to_b;
        let star = match sem {
            Semiring::MaxPlus => 0.0,
            Semiring::LogSumExp => -(-cycle.exp()).ln_1p(),
        };
        BLoop { entry_sum, star }
    }
}

/// Plan7's silent moves, from post-emission to pre-emission states, while the
/// transducer waits. The transducer state is unchanged, so each is independent.
///
/// Fills `pre`, and returns the weight of reaching T with the transducer in its
/// end state.
fn route_plan7(post: &[f64], pre: &mut [f64], fm: &FusedPlan7, sem: Semiring, b_loop: &BLoop) -> f64 {
    let (kk, s) = (fm.k, fm.s_td);
    let plus = |a, b| sem.plus(a, b);
    let (nx_row, cx_row, jx_row) = (2 * kk * s, (2 * kk + 1) * s, (2 * kk + 2) * s);
    let mut terminal = NEG_INF;

    for st in 0..s {
        // Core, left to right. In local mode M_k and D_k can exit to E.
        let (mut m, mut d, mut e) = (NEG_INF, NEG_INF, NEG_INF);
        for k in 0..kk {
            let mx = post[k * s + st];
            let ix = post[(kk + k) * s + st];
            pre[k * s + st] = m;
            pre[(kk + k) * s + st] = plus(mx + fm.log_m_to_i[k], ix + fm.log_i_to_i[k]);
            e = plus(e, plus(m, d));
            if k == kk - 1 {
                e = plus(e, ix + fm.log_i_to_m[k]); // the last insert state exits to E
            } else {
                let m_next = plus(
                    mx + fm.log_m_to_m[k],
                    plus(ix + fm.log_i_to_m[k], d + fm.log_d_to_m[k]),
                );
                d = plus(mx + fm.log_m_to_d[k], d + fm.log_d_to_d[k]);
                m = m_next;
            }
        }

        // Flanks. B -> M_k -> E -> Jx -> B is a silent cycle; b_loop sums it exactly.
        let (nx, cx, jx) = (post[nx_row + st], post[cx_row + st], post[jx_row + st]);
        let b = b_loop.star
            + plus(
                nx + fm.log_n_to_b,
                plus(jx, e + fm.log_e_to_jx) + fm.log_j_to_b,
            );
        for k in 0..kk {
            pre[k * s + st] = plus(pre[k * s + st], b + fm.log_b_entry[k]);
        }
        e = plus(e, b + b_loop.entry_sum);
        let c = plus(cx, e + fm.log_e_to_cx);
        pre[nx_row + st] = nx + fm.log_n_loop;
        pre[cx_row + st] = c + fm.log_c_loop;
        pre[jx_row + st] = plus(jx, e + fm.log_e_to_jx) + fm.log_j_loop;
        if st == s - 1 {
            terminal = c + fm.log_c_to_t;
        }
    }
    terminal
}

// =========================================================================
// Main DP
// =========================================================================

/// DP cells between output symbols.
struct Cells {
    post: Vec<f64>,
    pre: Vec<f64>,
    terminal: f64,
}

/// All moves that write no output, starting from newly arrived `post` cells.
/// Pass `n` covers paths on which `n` residues are read silently.
fn settle(mut arrived: Vec<f64>, fm: &FusedPlan7, sem: Semiring, b_loop: &BLoop, reads_silently: bool) -> Cells {
    let n = arrived.len();
    let mut cells = Cells {
        post: vec![NEG_INF; n],
        pre: vec![NEG_INF; n],
        terminal: NEG_INF,
    };
    let mut routed = vec![NEG_INF; n];
    for _ in 0..=2 * fm.k + 100 {
        close_td_silent(&mut arrived, fm, sem);
        let terminal = route_plan7(&arrived, &mut routed, fm, sem, b_loop);
        cells.terminal = sem.plus(cells.terminal, terminal);
        let mut changed = false;
        for i in 0..n {
            cells.post[i] = sem.plus(cells.post[i], arrived[i]);
            let old = cells.pre[i];
            cells.pre[i] = sem.plus(old, routed[i]);
            changed |= cells.pre[i] - old > CONVERGENCE_TOL;
        }
        if !reads_silently || !changed {
            break;
        }
        arrived.fill(NEG_INF);
        emit(&routed, 0, &mut arrived, fm, sem);
    }
    cells
}

/// Fused Plan7 + transducer Forward (or Viterbi) over `output_seq` (1-based
/// output token indices).
pub fn fused_plan7_forward(fm: &FusedPlan7, output_seq: &[u32], sem: Semiring) -> f64 {
    let s = fm.s_td;
    let n = (2 * fm.k + 3) * s;
    let b_loop = BLoop::new(fm, sem);
    // Can the transducer read a residue without writing anything?
    let reads_silently = (1..fm.td.n_input_tokens).any(|i| !fm.td.edges_for(i, 0).is_empty());

    let mut start = vec![NEG_INF; n];
    start[2 * fm.k * s] = 0.0; // Nx, transducer start state
    let mut cells = settle(start, fm, sem, &b_loop, reads_silently);

    for &tok in output_seq {
        let out_tok = tok as usize;
        let mut arrived = vec![NEG_INF; n];
        // Plan7 emits a residue and the transducer writes out_tok...
        emit(&cells.pre, out_tok, &mut arrived, fm, sem);
        // ...or the transducer writes out_tok without reading, before Plan7 moves on.
        let edges = fm.td.edges_for(0, out_tok);
        for (v, out) in cells.post.chunks_exact(s).zip(arrived.chunks_exact_mut(s)) {
            add_edges(edges, v, 0.0, out, sem);
        }
        cells = settle(arrived, fm, sem, &b_loop, reads_silently);
    }
    cells.terminal
}

/// Viterbi = Forward with the max-plus semiring. Mirrors `fusedPlan7Viterbi`.
#[inline]
pub fn fused_plan7_viterbi(fm: &FusedPlan7, output_seq: &[u32]) -> f64 {
    fused_plan7_forward(fm, output_seq, Semiring::MaxPlus)
}
