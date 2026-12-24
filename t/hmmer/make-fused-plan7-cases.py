#!/usr/bin/env python3
"""Generate t/hmmer/fused-plan7-cases.json: exact scores for the fused Plan7 kernels.

    python3 t/hmmer/make-fused-plan7-cases.py >t/hmmer/fused-plan7-cases.json

Run from the repository root. Needs bin/boss (only to build the Plan7 machine),
numpy and scipy.

This is a deliberately independent reference. It composes Plan7 with the
transducer explicitly, then sums silent paths exactly by solving a linear system
(Forward) or iterates to the exact fixed point (Viterbi). `boss --compose ... -L`
agrees to within about 1e-4. `boss ... -V` can be higher than the Viterbi scores
here when there are silent cycles, because composition sums those out first.
"""

import json
import math
import subprocess

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

AA = 'ACDEFGHIKLMNPQRSTVWY'
CODON = 'data/Ecoli_codon.json'
FN3, SHORT = 't/hmmer/fn3.hmm', 't/hmmer/fn3-short.hmm'

TRANSDUCERS = {
    # One state: reads a residue, writes it
    'echo': {'machine': {'state': [
        {'id': 'S', 'trans': [{'in': c, 'out': c, 'to': 'S'} for c in AA]}]}},
    # Writes two symbols per residue, so must score "AxCx" the same as echo scores "AC"
    'echo-x': {'machine': {'state': [
        {'id': 'S', 'trans': [{'in': c, 'out': c, 'to': 'T'} for c in AA] + [{'to': 'E'}]},
        {'id': 'T', 'trans': [{'out': 'x', 'to': 'S'}]},
        {'id': 'E', 'trans': []}]}},
    # Writes without reading
    'insert': {'machine': {'state': [
        {'id': 'S', 'trans': [{'in': c, 'out': c, 'to': 'S', 'weight': 0.9} for c in AA]
         + [{'out': 'x', 'to': 'S', 'weight': 0.1}]}]}},
    # Reads without writing, has a silent cycle, and cannot read every residue
    'delete': {'machine': {'state': [
        {'id': 'S', 'trans': [{'in': c, 'out': c, 'to': 'S', 'weight': 0.6} for c in AA[:12]]
         + [{'in': c, 'to': 'S', 'weight': 0.4} for c in AA[:12]] + [{'to': 'W', 'weight': 0.3}]},
        {'id': 'W', 'trans': [{'to': 'S', 'weight': 0.5}, {'to': 'E'}]},
        {'id': 'E', 'trans': []}]}},
    'translate': {'file': 'preset/translate.json', 'params': [CODON]},
    'prot2dna': {'file': 'preset/prot2dna.json',
                 'params': [CODON, 'data/flank_introns.json',
                            {'pA': 0.25, 'pC': 0.25, 'pG': 0.25, 'pT': 0.25}]},
}

CASES = [
    (SHORT, 'echo', ['', 'AC', 'ACD']),
    (SHORT, 'echo-x', ['AxCx', 'AxCxDx']),
    (SHORT, 'insert', ['AxCD', 'xx']),
    (SHORT, 'delete', ['', 'AC', 'D']),
    (SHORT, 'translate', ['', 'GCT', 'GCTTGTGAT', 'ATGGCAGATGAA']),
    (SHORT, 'prot2dna', ['', 'ATG', 'ATGGCAGATGAA']),
    (FN3, 'echo', ['', 'A', 'ACDE', 'VLIWFYH']),
    (FN3, 'translate', ['GCTTGTGAT']),
]


def evaluate(w, params, defs):
    if isinstance(w, (bool, int, float)):
        return float(w)
    if isinstance(w, str):
        return params[w] if w in params else evaluate(defs[w], params, defs)
    (op, arg), = w.items()
    if op in ('log', 'exp', 'not'):
        x = evaluate(arg, params, defs)
        return {'log': math.log, 'exp': math.exp, 'not': lambda x: 1 - x}[op](x)
    x, y = (evaluate(a, params, defs) for a in arg)
    return {'*': lambda: x * y, '+': lambda: x + y, '-': lambda: x - y,
            '/': lambda: x / y, 'pow': lambda: x ** y}[op]()


def transitions(machine, params):
    states, defs = machine['state'], machine.get('defs', {})
    index = {json.dumps(s['id']): i for i, s in enumerate(states) if 'id' in s}
    return len(states), [
        (i, t['to'] if isinstance(t['to'], int) else index[json.dumps(t['to'])],
         t.get('in', ''), t.get('out', ''), evaluate(t.get('weight', 1), params, defs))
        for i, s in enumerate(states) for t in s.get('trans', [])]


def compose(generator, transducer, params):
    """Transitions of the composite machine, grouped by output symbol.

    Each transducer state is split into a 'continue' copy (phase 0), which makes
    input-free moves, and a 'wait' copy (phase 1), in which the generator moves.
    """
    n, gen = transitions(generator, {})
    s, trans = transitions(transducer, params)
    edges = {}

    def index(g, phase, t):
        return (g * 2 + phase) * s + t

    def add(out, src, dst, w):
        if w:
            edges.setdefault(out, []).append((src, dst, w))

    readers = {}
    for a, b, i, o, w in trans:
        if i:
            readers.setdefault(i, []).append((a, b, o, w))
    for g in range(n):
        for t in range(s):
            add('', index(g, 0, t), index(g, 1, t), 1.)
        for a, b, i, o, w in trans:
            if not i:
                add(o, index(g, 0, a), index(g, 0, b), w)
    for g, h, _, symbol, w in gen:
        if symbol:
            for a, b, o, w2 in readers.get(symbol, []):
                add(o, index(g, 1, a), index(h, 0, b), w * w2)
        else:
            for t in range(s):
                add('', index(g, 1, t), index(h, 1, t), w)
    size = n * 2 * s
    edges = {o: tuple(np.array(x) for x in zip(*e)) for o, e in edges.items()}
    return size, index(n - 1, 1, s - 1), edges


def forward(size, end, edges, seq):
    matrix = {o: sp.csc_matrix((w, (dst, src)), shape=(size, size))
              for o, (src, dst, w) in edges.items()}
    silent = sla.splu(sp.identity(size, format='csc') - matrix[''])
    x = np.zeros(size)
    x[0] = 1
    x, log_scale = silent.solve(x), 0.
    for c in seq:
        x = silent.solve(matrix[c] @ x)
        scale = x.max()
        x, log_scale = x / scale, log_scale + math.log(scale)
    return log_scale + math.log(x[end])


def viterbi(size, end, edges, seq):
    def step(symbol, x):
        y = np.full(size, -np.inf)
        src, dst, w = edges[symbol]
        np.maximum.at(y, dst, x[src] + np.log(w))
        return y

    def close(x):
        while True:
            y = np.maximum(x, step('', x))
            if np.array_equal(x, y):
                return x
            x = y

    x = np.full(size, -np.inf)
    x[0] = 0
    x = close(x)
    for c in seq:
        x = close(step(c, x))
    return float(x[end])


def main():
    cases = []
    for hmm, name, seqs in CASES:
        spec = TRANSDUCERS[name]
        machine = spec.get('machine') or json.load(open(spec['file']))
        params = {}
        for p in spec.get('params', []):
            params.update(p if isinstance(p, dict) else json.load(open(p)))
        for multihit in (False, True):
            flag = '--hmmer-multihit' if multihit else '--hmmer-plan7'
            plan7 = json.loads(subprocess.run(
                ['bin/boss', flag, hmm], check=True, capture_output=True, text=True).stdout)
            composite = compose(plan7, machine, params)
            for seq in seqs:
                cases.append({'hmm': hmm, 'transducer': name, 'multihit': multihit, 'seq': seq,
                              'forward': round(forward(*composite, seq), 9),
                              'viterbi': round(viterbi(*composite, seq), 9)})
    lines = ['{"transducers": {']
    lines.append(',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in TRANSDUCERS.items()))
    lines.append('}, "cases": [')
    lines.append(',\n'.join('  ' + json.dumps(c) for c in cases))
    lines.append(']}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
