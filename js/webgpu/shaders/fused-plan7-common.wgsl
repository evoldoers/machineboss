// Fused Plan7+transducer common WGSL functions.
//
// Port of js/webgpu/cpu/fused-plan7.mjs; see that file for the algorithm and
// for the layout of the DP cells (R = 2K+3 rows of S_TD transducer states).
//
// The JS dispatcher prepends `const MAX_S: u32 = <S_td>u;` and appends the batch
// or single-sequence kernel, which must define the cell accessors:
//   fn rd(a: u32, row: u32, s: u32) -> f32
//   fn wr(a: u32, row: u32, s: u32, x: f32)

const NEG_INF: f32 = -3.402823466e+38f;
const LOG_ZERO: f32 = -1e+37f;          // anything below this counts as log(0)
const CONVERGENCE_TOL: f32 = 1e-6f;

override K: u32;          // number of profile nodes
override S_TD: u32;       // transducer state count
override N_AA: u32;       // amino acid alphabet size
override N_OUT_TD: u32;   // transducer output token count
override N_IN_TD: u32;    // transducer input token count
override USE_MAX: u32 = 0u; // 0 = logsumexp, 1 = max-plus
override READS_SILENTLY: u32 = 1u; // can the transducer read without writing?

@group(0) @binding(0) var<storage, read> model: array<f32>;

// Cell arrays
const ARRIVED: u32 = 0u;  // working array: post cells of this pass, then pre cells
const POST: u32 = 1u;     // Plan7 has just emitted: Mx_k, Ix_k, Nx, Cx, Jx
const PRE: u32 = 2u;      // Plan7 is about to emit: M_k, I_k, N, C, J
const N_ARRAYS: u32 = 3u;

alias TdVec = array<f32, MAX_S>;

fn n_rows() -> u32 { return 2u * K + 3u; }

// Model data layout offsets (see packFusedPlan7ModelData)
fn off_m_to_m() -> u32 { return 0u; }
fn off_m_to_i() -> u32 { return K; }
fn off_m_to_d() -> u32 { return 2u * K; }
fn off_i_to_m() -> u32 { return 3u * K; }
fn off_i_to_i() -> u32 { return 4u * K; }
fn off_d_to_m() -> u32 { return 5u * K; }
fn off_d_to_d() -> u32 { return 6u * K; }
fn off_match_emit() -> u32 { return 7u * K; }
fn off_ins_emit() -> u32 { return 7u * K + K * N_AA; }
fn off_b_entry() -> u32 { return 7u * K + 2u * K * N_AA; }
fn off_null_emit() -> u32 { return 8u * K + 2u * K * N_AA; }
fn off_flanking() -> u32 { return 8u * K + 2u * K * N_AA + N_AA; }
fn off_td_trans() -> u32 { return 8u * K + 2u * K * N_AA + N_AA + 8u; }
fn off_td_silent() -> u32 { return off_td_trans() + N_IN_TD * N_OUT_TD * S_TD * S_TD; }
fn off_aa_map() -> u32 { return off_td_silent() + S_TD * S_TD; }

// Flanking weight indices within the 8-entry block
const FW_N_LOOP: u32 = 0u;
const FW_N_TO_B: u32 = 1u;
const FW_E_TO_CX: u32 = 2u;
const FW_E_TO_JX: u32 = 3u;
const FW_C_LOOP: u32 = 4u;
const FW_C_TO_T: u32 = 5u;
const FW_J_LOOP: u32 = 6u;
const FW_J_TO_B: u32 = 7u;

fn fw(idx: u32) -> f32 { return model[off_flanking() + idx]; }

// Log-semiring plus: logsumexp or max, controlled by USE_MAX override.
fn plus(a: f32, b: f32) -> f32 {
  if (USE_MAX == 1u) { return max(a, b); }
  if (a <= LOG_ZERO) { return b; }
  if (b <= LOG_ZERO) { return a; }
  let m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}

// Constants for the silent cycle B -> M_k -> E -> Jx -> B, set by init_b_loop().
var<private> b_entry_sum: f32;
var<private> b_star: f32;

fn init_b_loop() {
  b_entry_sum = NEG_INF;
  for (var k = 0u; k < K; k++) {
    b_entry_sum = plus(b_entry_sum, model[off_b_entry() + k]);
  }
  b_star = 0.0f;
  let cycle = b_entry_sum + fw(FW_E_TO_JX) + fw(FW_J_TO_B);
  if (USE_MAX == 0u && cycle > LOG_ZERO) {
    b_star = -log(1.0f - exp(cycle));
  }
}

// (*out)[dst] = plus((*out)[dst], offset + reduce_src(v[src] + trans[src, dst]))
fn add_matvec(v: ptr<function, TdVec>, trans_base: u32, offset: f32, out: ptr<function, TdVec>) {
  for (var src = 0u; src < S_TD; src++) {
    let x = (*v)[src];
    if (x <= LOG_ZERO) { continue; }
    for (var dst = 0u; dst < S_TD; dst++) {
      let w = model[trans_base + src * S_TD + dst];
      if (w <= LOG_ZERO) { continue; }
      (*out)[dst] = plus((*out)[dst], offset + x + w);
    }
  }
}

fn clear_row(a: u32, row: u32) {
  for (var s = 0u; s < S_TD; s++) { wr(a, row, s, NEG_INF); }
}

// Accumulate ARRIVED into another array. Returns true if that changed anything.
fn accumulate_row(a: u32, row: u32) -> bool {
  var changed = false;
  for (var s = 0u; s < S_TD; s++) {
    let old = rd(a, row, s);
    let new_val = plus(old, rd(ARRIVED, row, s));
    if (new_val > LOG_ZERO && (old <= LOG_ZERO || new_val - old > CONVERGENCE_TOL)) {
      changed = true;
    }
    wr(a, row, s, new_val);
  }
  return changed;
}

// Close a row of ARRIVED under the transducer's silent transitions.
fn close_row(row: u32) {
  var start: TdVec;
  var current: TdVec;
  for (var s = 0u; s < S_TD; s++) {
    start[s] = rd(ARRIVED, row, s);
    current[s] = start[s];
  }
  for (var iter = 0u; iter < 100u; iter++) {
    var next = start;
    add_matvec(&current, off_td_silent(), 0.0f, &next);
    var changed = false;
    for (var s = 0u; s < S_TD; s++) {
      if (next[s] > LOG_ZERO && abs(next[s] - current[s]) > CONVERGENCE_TOL) { changed = true; }
    }
    current = next;
    if (!changed) { break; }
  }
  for (var s = 0u; s < S_TD; s++) { wr(ARRIVED, row, s, current[s]); }
}

// Plan7 emits a residue from a row of `a`; the transducer reads it and writes
// out_tok (0 = nothing). Accumulates into out.
fn emit_row(a: u32, row: u32, out_tok: u32, out: ptr<function, TdVec>) {
  var v: TdVec;
  for (var s = 0u; s < S_TD; s++) { v[s] = rd(a, row, s); }
  var weights = off_null_emit();
  if (row < K) {
    weights = off_match_emit() + row * N_AA;
  } else if (row < 2u * K) {
    weights = off_ins_emit() + (row - K) * N_AA;
  }
  for (var aa = 0u; aa < N_AA; aa++) {
    let w = model[weights + aa];
    if (w <= LOG_ZERO) { continue; }
    let in_tok = bitcast<u32>(model[off_aa_map() + aa]);
    add_matvec(&v, off_td_trans() + (in_tok * N_OUT_TD + out_tok) * S_TD * S_TD, w, out);
  }
}

// ARRIVED = the residues in ARRIVED (as pre cells) read silently.
fn read_silently_row(row: u32) {
  var next: TdVec;
  for (var s = 0u; s < S_TD; s++) { next[s] = NEG_INF; }
  emit_row(ARRIVED, row, 0u, &next);
  for (var s = 0u; s < S_TD; s++) { wr(ARRIVED, row, s, next[s]); }
}

// ARRIVED = all moves from the current cells that write out_tok.
fn write_token_row(row: u32, out_tok: u32) {
  var next: TdVec;
  for (var s = 0u; s < S_TD; s++) { next[s] = NEG_INF; }
  // Plan7 emits a residue and the transducer writes out_tok...
  emit_row(PRE, row, out_tok, &next);
  // ...or the transducer writes out_tok without reading, before Plan7 moves on.
  var v: TdVec;
  for (var s = 0u; s < S_TD; s++) { v[s] = rd(POST, row, s); }
  add_matvec(&v, off_td_trans() + out_tok * S_TD * S_TD, 0.0f, &next);
  for (var s = 0u; s < S_TD; s++) { wr(ARRIVED, row, s, next[s]); }
}

// Plan7's silent moves for one transducer state, which waits meanwhile.
// Turns ARRIVED from post cells into pre cells, and returns the weight of
// reaching T (only meaningful when s is the transducer's end state).
fn route_plan7(s: u32) -> f32 {
  var m = NEG_INF;
  var d = NEG_INF;
  var e = NEG_INF;
  for (var k = 0u; k < K; k++) {
    let mx = rd(ARRIVED, k, s);
    let ix = rd(ARRIVED, K + k, s);
    wr(ARRIVED, k, s, m);
    wr(ARRIVED, K + k, s, plus(mx + model[off_m_to_i() + k], ix + model[off_i_to_i() + k]));
    // In local mode M_k and D_k can exit to E
    e = plus(e, plus(m, d));
    if (k == K - 1u) {
      e = plus(e, ix + model[off_i_to_m() + k]);  // the last insert state exits to E
    } else {
      let m_next = plus(mx + model[off_m_to_m() + k],
        plus(ix + model[off_i_to_m() + k], d + model[off_d_to_m() + k]));
      d = plus(mx + model[off_m_to_d() + k], d + model[off_d_to_d() + k]);
      m = m_next;
    }
  }

  let nx = rd(ARRIVED, 2u * K, s);
  let cx = rd(ARRIVED, 2u * K + 1u, s);
  let jx = rd(ARRIVED, 2u * K + 2u, s);
  let b = b_star + plus(nx + fw(FW_N_TO_B), plus(jx, e + fw(FW_E_TO_JX)) + fw(FW_J_TO_B));
  for (var k = 0u; k < K; k++) {
    wr(ARRIVED, k, s, plus(rd(ARRIVED, k, s), b + model[off_b_entry() + k]));
  }
  e = plus(e, b + b_entry_sum);
  let c = plus(cx, e + fw(FW_E_TO_CX));
  wr(ARRIVED, 2u * K, s, nx + fw(FW_N_LOOP));
  wr(ARRIVED, 2u * K + 1u, s, c + fw(FW_C_LOOP));
  wr(ARRIVED, 2u * K + 2u, s, plus(jx, e + fw(FW_E_TO_JX)) + fw(FW_J_LOOP));
  return c + fw(FW_C_TO_T);
}
