/**
 * Fused Plan7 Forward/Viterbi kernel (CPU, Float64Array).
 *
 * Scores an output sequence against (Plan7 profile HMM) x (transducer) without
 * materializing the composed state space. Computes the same quantity as
 * `boss --hmmer-plan7 profile.hmm --compose transducer.json -L` (or -V).
 *
 * Each composite path must be counted exactly once, so the order in which the
 * two machines move is fixed, following the "waiting machine" convention that
 * `boss` uses for composition:
 *
 *   1. Whenever Plan7 has just emitted a residue (or is at the start), the
 *      transducer makes all its input-free moves: silent transitions, and
 *      transitions that write output without reading a residue.
 *   2. The transducer then waits, and Plan7 makes its silent moves, up to the
 *      next state that emits.
 *   3. Plan7 emits a residue, and the transducer reads it, with or without
 *      writing an output symbol.
 *
 * So there are two disjoint sets of DP cells, each with R = 2K+3 rows:
 *
 *   row          0..K-1   K..2K-1   2K   2K+1   2K+2
 *   post[row]    Mx_k     Ix_k      Nx   Cx     Jx     (just emitted; step 1)
 *   pre[row]     M_k      I_k       N    C      J      (about to emit; step 3)
 *
 * and emission maps pre[row] to post[row] for every row.
 */

import { NEG_INF, makeSemiring } from '../internal/logmath.mjs';
import { parseHmmer, calcMatchOccupancy } from '../internal/hmmer-parse.mjs';

// Stop summing silent-consumption passes once each adds less than this (log units).
const CONVERGENCE_TOL = 1e-12;

/**
 * Build the fused Plan7 data structure from parsed HMMER model + prepared transducer.
 *
 * @param {{ alph: string[], nodes: Array, null_emit: number[] }} hmmerModel
 * @param {import('../internal/machine-prep.mjs').PreparedMachine} preparedTransducer
 * @param {{ multihit?: boolean, L?: number }} [opts={}]
 * @returns {Object} FusedPlan7Data
 */
export function buildFusedPlan7(hmmerModel, preparedTransducer, opts = {}) {
  const { multihit = false, L = 400 } = opts;
  const K = hmmerModel.nodes.length;
  const n_aa = hmmerModel.alph.length;
  const S_td = preparedTransducer.nStates;
  const n_in_td = preparedTransducer.nInputTokens;
  const n_out_td = preparedTransducer.nOutputTokens;

  const safeLog = x => x > 0 ? Math.log(x) : NEG_INF;

  // Per-node core transitions (log-space)
  const log_m_to_m = new Float64Array(K);
  const log_m_to_i = new Float64Array(K);
  const log_m_to_d = new Float64Array(K);
  const log_i_to_m = new Float64Array(K);
  const log_i_to_i = new Float64Array(K);
  const log_d_to_m = new Float64Array(K);
  const log_d_to_d = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const n = hmmerModel.nodes[k];
    log_m_to_m[k] = safeLog(n.m_to_m);
    log_m_to_i[k] = safeLog(n.m_to_i);
    log_m_to_d[k] = safeLog(n.m_to_d);
    log_i_to_m[k] = safeLog(n.i_to_m);
    log_i_to_i[k] = safeLog(n.i_to_i);
    log_d_to_m[k] = safeLog(n.d_to_m);
    log_d_to_d[k] = safeLog(n.d_to_d);
  }

  // Per-node emissions (log-space), flat (K * n_aa)
  const log_match_emit = new Float64Array(K * n_aa);
  const log_ins_emit = new Float64Array(K * n_aa);
  for (let k = 0; k < K; k++) {
    for (let a = 0; a < n_aa; a++) {
      log_match_emit[k * n_aa + a] = safeLog(hmmerModel.nodes[k].match_emit[a]);
      log_ins_emit[k * n_aa + a] = safeLog(hmmerModel.nodes[k].ins_emit[a]);
    }
  }

  // Begin transitions (local mode: occupancy-weighted entry)
  const occ = calcMatchOccupancy(hmmerModel);
  let Z = 0;
  for (let k = 1; k < K; k++) {
    Z += occ[k] * (K - k + 1);
  }
  const log_b_entry = new Float64Array(K);
  if (Z > 0) {
    for (let k = 0; k < K - 1; k++) {
      // k in fused array maps to profile node k+1
      log_b_entry[k] = occ[k + 1] > 0 ? Math.log(occ[k + 1] / Z) : NEG_INF;
    }
    log_b_entry[K - 1] = NEG_INF; // last node: no entry in local
  } else {
    log_b_entry.fill(NEG_INF);
  }

  // Flanking weights
  const log_n_loop = Math.log(L / (L + 1));
  const log_n_to_b = Math.log(1.0 / (L + 1));
  const log_c_loop = Math.log(L / (L + 1));
  const log_c_to_t = Math.log(1.0 / (L + 1));

  let log_e_to_cx, log_e_to_jx, log_j_loop, log_j_to_b;
  if (multihit) {
    log_e_to_cx = Math.log(0.5);
    log_e_to_jx = Math.log(0.5);
    log_j_loop = Math.log(L / (L + 1));
    log_j_to_b = Math.log(1.0 / (L + 1));
  } else {
    log_e_to_cx = 0.0; // log(1.0)
    log_e_to_jx = NEG_INF;
    log_j_loop = NEG_INF;
    log_j_to_b = NEG_INF;
  }

  // Null model emissions
  const log_null_emit = new Float64Array(n_aa);
  for (let a = 0; a < n_aa; a++) {
    log_null_emit[a] = safeLog(hmmerModel.null_emit[a]);
  }

  // Map amino acid index -> transducer input token
  const tdInMap = {};
  for (let i = 0; i < preparedTransducer.inputAlphabet.length; i++) {
    tdInMap[preparedTransducer.inputAlphabet[i]] = i;
  }
  const aa_to_td_in = new Uint32Array(n_aa);
  for (let a = 0; a < n_aa; a++) {
    const sym = hmmerModel.alph[a];
    if (sym in tdInMap) {
      aa_to_td_in[a] = tdInMap[sym];
    } else {
      // The transducer cannot read this residue, so it can never be emitted.
      // (Leaving it mapped to token 0 would treat it as epsilon.)
      log_null_emit[a] = NEG_INF;
      for (let k = 0; k < K; k++) {
        log_match_emit[k * n_aa + a] = NEG_INF;
        log_ins_emit[k * n_aa + a] = NEG_INF;
      }
    }
  }

  // Transducer transition tensor: use directly from preparedTransducer.logTrans
  // Layout: logTrans[in_tok * n_out * S * S + out_tok * S * S + src * S + dst]
  const td_log_trans = preparedTransducer.logTrans;

  // Silent transitions: td_log_trans[0, 0, :, :] = first S*S entries
  const td_silent = new Float64Array(S_td * S_td);
  for (let i = 0; i < S_td * S_td; i++) {
    td_silent[i] = td_log_trans[i];
  }

  // Sparse form of the same tensor, used by the CPU kernel:
  // td_edges[in_tok * n_out + out_tok] = { src, dst, weight } parallel arrays.
  const td_edges = [];
  for (let block = 0; block < n_in_td * n_out_td; block++) {
    const src = [], dst = [], weight = [];
    for (let i = 0; i < S_td; i++) {
      for (let j = 0; j < S_td; j++) {
        const w = td_log_trans[(block * S_td + i) * S_td + j];
        if (w !== NEG_INF) { src.push(i); dst.push(j); weight.push(w); }
      }
    }
    td_edges.push({ src, dst, weight });
  }

  return {
    K, n_aa, S_td, n_in_td, n_out_td,
    log_m_to_m, log_m_to_i, log_m_to_d,
    log_i_to_m, log_i_to_i,
    log_d_to_m, log_d_to_d,
    log_match_emit, log_ins_emit,
    log_b_entry,
    log_n_loop, log_n_to_b,
    log_e_to_cx, log_e_to_jx,
    log_c_loop, log_c_to_t,
    log_j_loop, log_j_to_b,
    log_null_emit,
    td_log_trans, td_silent, td_edges,
    aa_to_td_in,
  };
}

// =========================================================================
// Internal helpers
// =========================================================================

/** out[dst] = plus(out[dst], offset + v[src] + weight) over a sparse edge list. */
function addEdges(edges, v, vBase, offset, out, outBase, plus) {
  const { src, dst, weight } = edges;
  for (let e = 0; e < src.length; e++) {
    const x = v[vBase + src[e]];
    if (x === NEG_INF) continue;
    const d = outBase + dst[e];
    out[d] = plus(out[d], offset + x + weight[e]);
  }
}

/** Close each row of `cells` under the transducer's silent transitions. */
function closeTdSilent(cells, fm, plus, maxIter = 100) {
  const { S_td, td_edges } = fm;
  const silent = td_edges[0];
  if (silent.src.length === 0) return;
  for (let base = 0; base < cells.length; base += S_td) {
    const start = cells.slice(base, base + S_td);
    let current = start;
    for (let iter = 0; iter < maxIter; iter++) {
      const next = start.slice();
      addEdges(silent, current, 0, 0, next, 0, plus);
      let changed = false;
      for (let s = 0; s < S_td; s++) {
        if (Math.abs(next[s] - current[s]) > 1e-10) changed = true;
      }
      current = next;
      if (!changed) break;
    }
    cells.set(current, base);
  }
}

/** Emission log-weights of a row: [array, offset]. */
function rowEmit(fm, row) {
  const { K, n_aa } = fm;
  if (row < K) return [fm.log_match_emit, row * n_aa];
  if (row < 2 * K) return [fm.log_ins_emit, (row - K) * n_aa];
  return [fm.log_null_emit, 0];
}

/**
 * Plan7 emits a residue from every pre row; the transducer reads it and writes
 * outTok (0 = nothing). Accumulates into the matching rows of `post`.
 */
function emit(pre, outTok, post, fm, plus) {
  const { K, n_aa, S_td, n_out_td, aa_to_td_in, td_edges } = fm;
  for (let row = 0; row < 2 * K + 3; row++) {
    const [weights, offset] = rowEmit(fm, row);
    for (let a = 0; a < n_aa; a++) {
      const w = weights[offset + a];
      if (w === NEG_INF) continue;
      addEdges(td_edges[aa_to_td_in[a] * n_out_td + outTok],
        pre, row * S_td, w, post, row * S_td, plus);
    }
  }
}

/**
 * Plan7's silent moves, from post-emission to pre-emission states, while the
 * transducer waits. The transducer state is unchanged, so each is independent.
 *
 * @returns {{ pre: Float64Array, terminal: number }} pre-emission cells, and the
 *   weight of reaching T with the transducer in its end state
 */
function routePlan7(post, fm, plus, bLoop) {
  const { K, S_td } = fm;
  const pre = new Float64Array(post.length).fill(NEG_INF);
  const [NX, CX, JX] = [2 * K * S_td, (2 * K + 1) * S_td, (2 * K + 2) * S_td];
  let terminal = NEG_INF;

  for (let s = 0; s < S_td; s++) {
    // Core, left to right. In local mode M_k and D_k can exit to E.
    let m = NEG_INF, d = NEG_INF, e = NEG_INF;
    for (let k = 0; k < K; k++) {
      const mx = post[k * S_td + s], ix = post[(K + k) * S_td + s];
      pre[k * S_td + s] = m;
      pre[(K + k) * S_td + s] = plus(mx + fm.log_m_to_i[k], ix + fm.log_i_to_i[k]);
      e = plus(e, plus(m, d));
      if (k === K - 1) {
        e = plus(e, ix + fm.log_i_to_m[k]);  // the last insert state exits to E
      } else {
        const mNext = plus(mx + fm.log_m_to_m[k], plus(ix + fm.log_i_to_m[k], d + fm.log_d_to_m[k]));
        d = plus(mx + fm.log_m_to_d[k], d + fm.log_d_to_d[k]);
        m = mNext;
      }
    }

    // Flanks. B -> M_k -> E -> Jx -> B is a silent cycle; bLoop sums it exactly.
    const nx = post[NX + s], cx = post[CX + s], jx = post[JX + s];
    const b = bLoop.star + plus(nx + fm.log_n_to_b, plus(jx, e + fm.log_e_to_jx) + fm.log_j_to_b);
    for (let k = 0; k < K; k++) {
      pre[k * S_td + s] = plus(pre[k * S_td + s], b + fm.log_b_entry[k]);
    }
    e = plus(e, b + bLoop.entrySum);
    const c = plus(cx, e + fm.log_e_to_cx);
    pre[NX + s] = nx + fm.log_n_loop;
    pre[CX + s] = c + fm.log_c_loop;
    pre[JX + s] = plus(jx, e + fm.log_e_to_jx) + fm.log_j_loop;
    if (s === S_td - 1) terminal = c + fm.log_c_to_t;
  }
  return { pre, terminal };
}

/** Constants for the silent cycle B -> M_k -> E -> Jx -> B. */
function silentBLoop(fm, semiringType, reduce) {
  const entrySum = reduce(fm.log_b_entry);
  const loop = entrySum + fm.log_e_to_jx + fm.log_j_to_b;
  const star = semiringType === 'maxplus' ? 0 : -Math.log1p(-Math.exp(loop));
  return { entrySum, star };
}

// =========================================================================
// Main DP
// =========================================================================

/**
 * Fused Plan7+transducer Forward algorithm.
 *
 * @param {Object} fm - FusedPlan7Data from buildFusedPlan7
 * @param {Uint32Array} outputSeq - 1-based output token indices
 * @param {string} [semiringType='logsumexp'] - 'logsumexp' or 'maxplus'
 * @returns {number} log-likelihood
 */
export function fusedPlan7Forward(fm, outputSeq, semiringType = 'logsumexp') {
  const { K, S_td, n_out_td, n_in_td, td_edges } = fm;
  const { plus, reduce } = makeSemiring(semiringType);
  const bLoop = silentBLoop(fm, semiringType, reduce);
  const R = 2 * K + 3;
  const zeros = () => new Float64Array(R * S_td).fill(NEG_INF);

  // Can the transducer read a residue without writing anything?
  let readsSilently = false;
  for (let i = 1; i < n_in_td; i++) {
    if (td_edges[i * n_out_td].src.length > 0) readsSilently = true;
  }

  // All moves that write no output, starting from newly arrived post cells.
  // Pass n covers paths on which n residues are read silently.
  const settle = arrived => {
    const post = zeros(), pre = zeros();
    let terminal = NEG_INF;
    for (let pass = 0; pass <= 2 * K + 100; pass++) {
      closeTdSilent(arrived, fm, plus);
      const routed = routePlan7(arrived, fm, plus, bLoop);
      terminal = plus(terminal, routed.terminal);
      let changed = false;
      for (let i = 0; i < post.length; i++) {
        post[i] = plus(post[i], arrived[i]);
        const old = pre[i];
        pre[i] = plus(old, routed.pre[i]);
        if (pre[i] - old > CONVERGENCE_TOL) changed = true;
      }
      if (!readsSilently || !changed) break;
      arrived = zeros();
      emit(routed.pre, 0, arrived, fm, plus);
    }
    return { post, pre, terminal };
  };

  const start = zeros();
  start[2 * K * S_td] = 0;  // Nx, transducer start state
  let cells = settle(start);

  for (const outTok of outputSeq) {
    const arrived = zeros();
    // Plan7 emits a residue and the transducer writes outTok...
    emit(cells.pre, outTok, arrived, fm, plus);
    // ...or the transducer writes outTok without reading, before Plan7 moves on.
    for (let base = 0; base < arrived.length; base += S_td) {
      addEdges(td_edges[outTok], cells.post, base, 0, arrived, base, plus);
    }
    cells = settle(arrived);
  }
  return cells.terminal;
}

/**
 * Fused Plan7+transducer Viterbi algorithm.
 *
 * @param {Object} fm - FusedPlan7Data from buildFusedPlan7
 * @param {Uint32Array} outputSeq - 1-based output token indices
 * @returns {number} log Viterbi score
 */
export function fusedPlan7Viterbi(fm, outputSeq) {
  return fusedPlan7Forward(fm, outputSeq, 'maxplus');
}
