"""Plan7-aware fused DP with nested scans.

Scores an output sequence against (Plan7 profile HMM) x (transducer) without
materializing the composed state space. Takes an HmmerModel directly (not a
generic Machine) to exploit the linear chain structure of Plan7. Computes the
same quantity as `boss --hmmer-plan7 profile.hmm --compose transducer.json -L`
(or -V).

Each composite path must be counted exactly once, so the order in which the two
machines move is fixed, following the "waiting machine" convention that `boss`
uses for composition:

  1. Whenever Plan7 has just emitted a residue (or is at the start), the
     transducer makes all its input-free moves: silent transitions, and
     transitions that write output without reading a residue.
  2. The transducer then waits, and Plan7 makes its silent moves, up to the
     next state that emits.
  3. Plan7 emits a residue, and the transducer reads it, with or without
     writing an output symbol.

So there are two disjoint sets of DP cells, each with R = 2K+3 rows of S_td
transducer states:

  row          0..K-1   K..2K-1   2K   2K+1   2K+2
  post[row]    Mx_k     Ix_k      Nx   Cx     Jx     (just emitted; step 1)
  pre[row]     M_k      I_k       N    C      J      (about to emit; step 3)

and emission maps pre[row] to post[row] for every row.

Architecture:
  - Outer jax.lax.scan over output sequence positions
  - Inner jax.lax.scan over core profile nodes k=1..K

Semiring-parameterized: same code for Forward (LOGSUMEXP) and Viterbi (MAXPLUS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..hmmer import HmmerModel
from ..eval import EvaluatedMachine
from .types import NEG_INF
from .semiring import LogSemiring, LOGSUMEXP, MAXPLUS


# Stop summing silent-consumption passes once each adds less than this (log units)
_CONVERGENCE_TOL = 1e-6


@dataclass
class FusedPlan7Machine:
    """Plan7-aware fused representation for nested-scan DP.

    Stores the Plan7 profile structure explicitly so the inner scan
    can iterate over core nodes k=1..K.
    """
    K: int                      # number of profile nodes
    n_aa: int                   # number of amino acids (Plan7 output alphabet)
    S_td: int                   # number of transducer states
    n_out_td: int               # number of transducer output tokens

    # Per-node core transition log-weights, shape (K,)
    log_m_to_m: np.ndarray
    log_m_to_i: np.ndarray
    log_m_to_d: np.ndarray
    log_i_to_m: np.ndarray
    log_i_to_i: np.ndarray
    log_d_to_m: np.ndarray
    log_d_to_d: np.ndarray

    # Per-node emission log-weights
    log_match_emit: np.ndarray   # (K, n_aa)
    log_ins_emit: np.ndarray     # (K, n_aa) — I_k for k=1..K (I_0 not used)

    # Begin transitions (B → core), shape (K,) for local entry
    log_b_entry: np.ndarray      # B → M_k log-weight for each k

    # Flanking log-weights
    log_n_loop: float            # Nx → N
    log_n_to_b: float            # Nx → B
    log_e_to_cx: float           # E → Cx
    log_e_to_jx: float           # E → Jx (NEG_INF for single-hit)
    log_c_loop: float            # Cx → C
    log_c_to_t: float            # Cx → T
    log_j_loop: float            # Jx → J (NEG_INF for single-hit)
    log_j_to_b: float            # Jx → B (NEG_INF for single-hit)

    # Flanking emission log-weights (background), shape (n_aa,)
    log_null_emit: np.ndarray

    # Transducer: (n_in_td, n_out_td, S_td, S_td)
    td_log_trans: np.ndarray

    # Alphabet mapping: aa_index (1-based in Plan7 output) → td_input_token
    aa_to_td_in: np.ndarray      # (n_aa,)

    # Transducer silent transitions
    td_silent: np.ndarray        # (S_td, S_td) = td_log_trans[0, 0]

    @classmethod
    def build(cls, hmmer: HmmerModel, transducer_em: EvaluatedMachine,
              *, multihit: bool = False, L: float = 400) -> FusedPlan7Machine:
        """Build from HmmerModel and transducer EvaluatedMachine."""
        K = len(hmmer.nodes)
        n_aa = len(hmmer.alph)
        S_td = transducer_em.n_states

        # Core transitions (log-space)
        log_m_to_m = np.array([math.log(n.m_to_m) if n.m_to_m > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_m_to_i = np.array([math.log(n.m_to_i) if n.m_to_i > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_m_to_d = np.array([math.log(n.m_to_d) if n.m_to_d > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_i_to_m = np.array([math.log(n.i_to_m) if n.i_to_m > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_i_to_i = np.array([math.log(n.i_to_i) if n.i_to_i > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_d_to_m = np.array([math.log(n.d_to_m) if n.d_to_m > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)
        log_d_to_d = np.array([math.log(n.d_to_d) if n.d_to_d > 0 else NEG_INF
                               for n in hmmer.nodes], dtype=np.float32)

        # Emissions
        log_match_emit = np.array(
            [[math.log(e) if e > 0 else NEG_INF for e in n.match_emit]
             for n in hmmer.nodes], dtype=np.float32)  # (K, n_aa)
        log_ins_emit = np.array(
            [[math.log(e) if e > 0 else NEG_INF for e in n.ins_emit]
             for n in hmmer.nodes], dtype=np.float32)  # (K, n_aa)

        # Begin transitions (local mode: occupancy-weighted entry)
        occ = hmmer.calc_match_occupancy()
        Z = sum(occ[k] * (K - k + 1) for k in range(1, K))
        if Z > 0:
            log_b_entry = np.array(
                [math.log(occ[k] / Z) if occ[k] > 0 else NEG_INF
                 for k in range(1, K)] + [NEG_INF],  # last node: no entry in local
                dtype=np.float32)
        else:
            log_b_entry = np.full(K, NEG_INF, dtype=np.float32)

        # Flanking
        log_n_loop = math.log(L / (L + 1))
        log_n_to_b = math.log(1.0 / (L + 1))
        log_c_loop = math.log(L / (L + 1))
        log_c_to_t = math.log(1.0 / (L + 1))

        if multihit:
            log_e_to_cx = math.log(0.5)
            log_e_to_jx = math.log(0.5)
            log_j_loop = math.log(L / (L + 1))
            log_j_to_b = math.log(1.0 / (L + 1))
        else:
            log_e_to_cx = 0.0  # log(1.0)
            log_e_to_jx = NEG_INF
            log_j_loop = NEG_INF
            log_j_to_b = NEG_INF

        log_null_emit = np.array(
            [math.log(e) if e > 0 else NEG_INF for e in hmmer.null_emit],
            dtype=np.float32)

        # Build transducer tensor
        n_in_td = len(transducer_em.input_tokens)
        n_out_td = len(transducer_em.output_tokens)
        td_log_trans = np.full((n_in_td, n_out_td, S_td, S_td), NEG_INF, dtype=np.float32)
        for t in transducer_em.transitions:
            cur = td_log_trans[t.in_tok, t.out_tok, t.src, t.dst]
            if cur == NEG_INF:
                td_log_trans[t.in_tok, t.out_tok, t.src, t.dst] = t.log_weight
            else:
                td_log_trans[t.in_tok, t.out_tok, t.src, t.dst] = np.logaddexp(cur, t.log_weight)

        # Map amino acid index → transducer input token
        td_in_map = {sym: i for i, sym in enumerate(transducer_em.input_tokens)}
        aa_to_td_in = np.zeros(n_aa, dtype=np.int32)
        for aa_idx, sym in enumerate(hmmer.alph):
            if sym in td_in_map:
                aa_to_td_in[aa_idx] = td_in_map[sym]
            else:
                # The transducer cannot read this residue, so it can never be
                # emitted. (Leaving it mapped to token 0 would treat it as epsilon.)
                log_match_emit[:, aa_idx] = NEG_INF
                log_ins_emit[:, aa_idx] = NEG_INF
                log_null_emit[aa_idx] = NEG_INF

        return cls(
            K=K, n_aa=n_aa, S_td=S_td, n_out_td=n_out_td,
            log_m_to_m=log_m_to_m, log_m_to_i=log_m_to_i, log_m_to_d=log_m_to_d,
            log_i_to_m=log_i_to_m, log_i_to_i=log_i_to_i,
            log_d_to_m=log_d_to_m, log_d_to_d=log_d_to_d,
            log_match_emit=log_match_emit, log_ins_emit=log_ins_emit,
            log_b_entry=log_b_entry,
            log_n_loop=log_n_loop, log_n_to_b=log_n_to_b,
            log_e_to_cx=log_e_to_cx, log_e_to_jx=log_e_to_jx,
            log_c_loop=log_c_loop, log_c_to_t=log_c_to_t,
            log_j_loop=log_j_loop, log_j_to_b=log_j_to_b,
            log_null_emit=log_null_emit,
            td_log_trans=td_log_trans,
            aa_to_td_in=aa_to_td_in,
            td_silent=td_log_trans[0, 0],
        )


def _td_matvec(td_trans, v, semiring):
    """Transducer matvec: result[dst] = reduce_src(v[src] + td_trans[src, dst])."""
    return semiring.reduce(v[:, None] + td_trans, axis=0)


def _propagate_td_silent(v_td, td_silent, semiring, max_iter=100):
    """Propagate transducer silent transitions to fixed point."""
    def body_fn(carry):
        prev, _, i = carry
        update = _td_matvec(td_silent, prev, semiring)
        return semiring.plus(v_td, update), prev, i + 1

    def cond_fn(carry):
        new, prev, i = carry
        return (i < max_iter) & jnp.any(jnp.abs(new - prev) > 1e-10)

    init = (v_td, jnp.full_like(v_td, NEG_INF), 0)
    result, _, _ = jax.lax.while_loop(cond_fn, body_fn, init)
    return result


def _fused_plan7_dp(fm: FusedPlan7Machine, output_seq: jnp.ndarray,
                    semiring: LogSemiring) -> float:
    """Fused Plan7+transducer DP. See the module docstring for the cell layout."""
    K = fm.K
    S_td = fm.S_td
    R = 2 * K + 3
    NX, CX, JX = 2 * K, 2 * K + 1, 2 * K + 2
    plus = semiring.plus

    td_log_trans = jnp.array(fm.td_log_trans)
    td_silent = jnp.array(fm.td_silent)
    aa_to_td_in = jnp.array(fm.aa_to_td_in)
    log_b_entry = jnp.array(fm.log_b_entry)

    # Emission log-weights, one row per DP row: (R, n_aa)
    row_emit = jnp.concatenate([
        jnp.array(fm.log_match_emit), jnp.array(fm.log_ins_emit),
        jnp.tile(jnp.array(fm.log_null_emit), (3, 1))])

    # The last node has no onward M/D transitions in local mode, and its insert
    # state exits to E instead of to a next match state.
    last = np.arange(K) == K - 1
    node_weights = dict(
        m_to_m=jnp.array(np.where(last, NEG_INF, fm.log_m_to_m)),
        m_to_d=jnp.array(np.where(last, NEG_INF, fm.log_m_to_d)),
        d_to_m=jnp.array(np.where(last, NEG_INF, fm.log_d_to_m)),
        d_to_d=jnp.array(np.where(last, NEG_INF, fm.log_d_to_d)),
        i_to_m=jnp.array(np.where(last, NEG_INF, fm.log_i_to_m)),
        i_to_e=jnp.array(np.where(last, fm.log_i_to_m, NEG_INF)),
        m_to_i=jnp.array(fm.log_m_to_i),
        i_to_i=jnp.array(fm.log_i_to_i))

    # B -> M_k -> E -> Jx -> B is a silent cycle; b_star sums it exactly.
    b_entry_sum = semiring.reduce(log_b_entry, axis=0)
    if semiring.plus is jnp.logaddexp:
        b_star = -jnp.log1p(-jnp.exp(b_entry_sum + fm.log_e_to_jx + fm.log_j_to_b))
    else:
        b_star = 0.0

    # Can the transducer read a residue without writing anything?
    reads_silently = bool(np.any(fm.td_log_trans[1:, 0] > NEG_INF / 2))

    def _emit(pre, out_tok):
        """Plan7 emits from every pre row; the transducer reads and writes out_tok."""
        trans = td_log_trans[aa_to_td_in, out_tok]  # (n_aa, S, S)

        def one_residue(acc, x):
            tt, w = x
            res = jax.vmap(lambda v: _td_matvec(tt, v, semiring))(pre)
            return plus(acc, w[:, None] + res), None

        out, _ = jax.lax.scan(
            one_residue, jnp.full((R, S_td), NEG_INF), (trans, row_emit.T))
        return out

    def _route_plan7(post):
        """Plan7's silent moves, from post- to pre-emission states.

        The transducer waits, so its state is unchanged. Returns the pre cells
        and the weight of reaching T with the transducer in its end state.
        """
        none = jnp.full(S_td, NEG_INF)

        def node(carry, x):
            m, d, e = carry
            mx, ix, w = x
            # In local mode M_k and D_k can exit to E
            e = plus(e, plus(plus(m, d), ix + w['i_to_e']))
            i_pre = plus(mx + w['m_to_i'], ix + w['i_to_i'])
            m_next = plus(mx + w['m_to_m'],
                          plus(ix + w['i_to_m'], d + w['d_to_m']))
            d_next = plus(mx + w['m_to_d'], d + w['d_to_d'])
            return (m_next, d_next, e), (m, i_pre)

        (_, _, e), (m_pre, i_pre) = jax.lax.scan(
            node, (none, none, none), (post[:K], post[K:2 * K], node_weights))

        nx, cx, jx = post[NX], post[CX], post[JX]
        b = b_star + plus(nx + fm.log_n_to_b,
                          plus(jx, e + fm.log_e_to_jx) + fm.log_j_to_b)
        m_pre = plus(m_pre, log_b_entry[:, None] + b[None, :])
        e = plus(e, b + b_entry_sum)
        c = plus(cx, e + fm.log_e_to_cx)
        flanks = jnp.stack([nx + fm.log_n_loop, c + fm.log_c_loop,
                            plus(jx, e + fm.log_e_to_jx) + fm.log_j_loop])
        return (jnp.concatenate([m_pre, i_pre, flanks]),
                c[S_td - 1] + fm.log_c_to_t)

    close = jax.vmap(lambda v: _propagate_td_silent(v, td_silent, semiring))

    def _settle(arrived):
        """All moves that write no output, from newly arrived post cells."""
        post = close(arrived)
        pre, terminal = _route_plan7(post)
        if not reads_silently:
            return post, pre, terminal

        # Pass n covers paths on which n residues are read silently.
        def body(carry):
            post, pre, terminal, routed, _, i = carry
            arrived = close(_emit(routed, 0))
            routed, term = _route_plan7(arrived)
            new_pre = plus(pre, routed)
            changed = jnp.any(new_pre - pre > _CONVERGENCE_TOL)
            return (plus(post, arrived), new_pre, plus(terminal, term),
                    routed, changed, i + 1)

        def cond(carry):
            return carry[4] & (carry[5] < 2 * K + 100)

        init = (post, pre, terminal, pre, jnp.array(True), 0)
        post, pre, terminal, _, _, _ = jax.lax.while_loop(cond, body, init)
        return post, pre, terminal

    start = jnp.full((R, S_td), NEG_INF).at[NX, 0].set(0.0)
    cells = _settle(start)

    if len(output_seq) == 0:
        return cells[2]

    def scan_fn(cells, out_tok):
        post, pre, _ = cells
        # Plan7 emits a residue and the transducer writes out_tok, or the
        # transducer writes out_tok without reading, before Plan7 moves on.
        td_write = td_log_trans[0, out_tok]
        arrived = plus(
            _emit(pre, out_tok),
            jax.vmap(lambda v: _td_matvec(td_write, v, semiring))(post))
        return _settle(arrived), None

    (_, _, terminal), _ = jax.lax.scan(scan_fn, cells, output_seq)
    return terminal


def fused_plan7_log_forward(fm: FusedPlan7Machine,
                            output_seq: jnp.ndarray) -> float:
    """Fused Plan7+transducer Forward algorithm with nested scans."""
    return _fused_plan7_dp(fm, output_seq, LOGSUMEXP)


def fused_plan7_log_viterbi(fm: FusedPlan7Machine,
                            output_seq: jnp.ndarray) -> float:
    """Fused Plan7+transducer Viterbi algorithm with nested scans."""
    return _fused_plan7_dp(fm, output_seq, MAXPLUS)
