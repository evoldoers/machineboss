// Fused Plan7+transducer batch Forward/Viterbi kernel.
//
// Dispatch: dispatchWorkgroups(B) where B = number of sequences.
// Each thread runs the full DP algorithm for one sequence.
//
// The algorithm is in fused-plan7-common.wgsl, prepended by the JS dispatcher.

@group(0) @binding(1) var<storage, read> seqs: array<u32>;     // [offset_0..offset_B, tok_0_0, ...]
@group(0) @binding(2) var<storage, read_write> output: array<f32>;  // B log-likelihoods
@group(0) @binding(3) var<storage, read_write> workspace: array<f32>;

var<private> ws_base: u32;  // start of this sequence's cells

fn rd(a: u32, row: u32, s: u32) -> f32 {
  return workspace[ws_base + (a * n_rows() + row) * S_TD + s];
}
fn wr(a: u32, row: u32, s: u32, x: f32) {
  workspace[ws_base + (a * n_rows() + row) * S_TD + s] = x;
}

// All moves that write no output, starting from the post cells in ARRIVED.
// Fills POST and PRE, and returns the weight of ending here.
fn settle() -> f32 {
  let R = n_rows();
  var terminal = NEG_INF;
  for (var row = 0u; row < R; row++) {
    clear_row(POST, row);
    clear_row(PRE, row);
  }
  // Pass n covers paths on which n residues are read silently.
  for (var iter = 0u; iter <= 2u * K + 100u; iter++) {
    for (var row = 0u; row < R; row++) {
      close_row(row);
      accumulate_row(POST, row);
    }
    var t = NEG_INF;
    for (var s = 0u; s < S_TD; s++) { t = route_plan7(s); }
    terminal = plus(terminal, t);
    var changed = false;
    for (var row = 0u; row < R; row++) {
      if (accumulate_row(PRE, row)) { changed = true; }
    }
    if (READS_SILENTLY == 0u || !changed) { break; }
    for (var row = 0u; row < R; row++) { read_silently_row(row); }
  }
  return terminal;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  let R = n_rows();
  ws_base = b * N_ARRAYS * R * S_TD;
  init_b_loop();

  for (var row = 0u; row < R; row++) { clear_row(ARRIVED, row); }
  wr(ARRIVED, 2u * K, 0u, 0.0f);  // Nx, transducer start state
  var terminal = settle();

  for (var p = seqs[b]; p < seqs[b + 1u]; p++) {
    for (var row = 0u; row < R; row++) { write_token_row(row, seqs[p]); }
    terminal = settle();
  }
  output[b] = terminal;
}
