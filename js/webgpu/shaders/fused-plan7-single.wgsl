// Fused Plan7+transducer single-sequence kernel.
//
// Dispatch: dispatchWorkgroups(1) — single workgroup, outer loop over positions.
// WG_SIZE threads share the DP rows between them; Plan7's silent moves are
// independent for each transducer state, so those are shared by state instead.
//
// The algorithm is in fused-plan7-common.wgsl, prepended by the JS dispatcher.

override WG_SIZE: u32;    // workgroup size
override N_CELLS: u32;    // N_ARRAYS * (2K+3) * S_TD
override LO: u32;         // output sequence length

@group(0) @binding(1) var<storage, read> seq: array<u32>;          // LO output tokens
@group(0) @binding(2) var<storage, read_write> result: array<f32>; // 1 float output

var<workgroup> cells: array<f32, N_CELLS>;
var<workgroup> terminal: f32;
var<workgroup> any_changed: atomic<u32>;
var<workgroup> keep_going: u32;

fn rd(a: u32, row: u32, s: u32) -> f32 {
  return cells[(a * n_rows() + row) * S_TD + s];
}
fn wr(a: u32, row: u32, s: u32, x: f32) {
  cells[(a * n_rows() + row) * S_TD + s] = x;
}

// All moves that write no output, starting from the post cells in ARRIVED.
// Fills POST, PRE and terminal. Must be entered straight after a barrier.
fn settle(lid: u32) {
  let R = n_rows();
  for (var row = lid; row < R; row += WG_SIZE) {
    clear_row(POST, row);
    clear_row(PRE, row);
  }
  if (lid == 0u) { terminal = NEG_INF; }
  workgroupBarrier();

  // Pass n covers paths on which n residues are read silently.
  for (var iter = 0u; iter <= 2u * K + 100u; iter++) {
    for (var row = lid; row < R; row += WG_SIZE) {
      close_row(row);
      accumulate_row(POST, row);
    }
    workgroupBarrier();

    for (var s = lid; s < S_TD; s += WG_SIZE) {
      let t = route_plan7(s);
      if (s == S_TD - 1u) { terminal = plus(terminal, t); }
    }
    if (lid == 0u) { atomicStore(&any_changed, 0u); }
    workgroupBarrier();

    for (var row = lid; row < R; row += WG_SIZE) {
      if (accumulate_row(PRE, row)) { atomicStore(&any_changed, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { keep_going = READS_SILENTLY * atomicLoad(&any_changed); }
    if (workgroupUniformLoad(&keep_going) == 0u) { break; }

    for (var row = lid; row < R; row += WG_SIZE) { read_silently_row(row); }
    workgroupBarrier();
  }
}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(local_invocation_index) lid: u32) {
  let R = n_rows();
  init_b_loop();

  for (var row = lid; row < R; row += WG_SIZE) { clear_row(ARRIVED, row); }
  workgroupBarrier();
  if (lid == 0u) { wr(ARRIVED, 2u * K, 0u, 0.0f); }  // Nx, transducer start state
  workgroupBarrier();
  settle(lid);

  for (var p = 0u; p < LO; p++) {
    for (var row = lid; row < R; row += WG_SIZE) { write_token_row(row, seq[p]); }
    workgroupBarrier();
    settle(lid);
  }

  if (lid == 0u) { result[0] = terminal; }
}
