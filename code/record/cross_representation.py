"""The 2x2 across representations, with the checks that bound what it can say.

Reads whatever of the four runs exist and prints one table per method:

    train      test          the cell, in the user's words
    shipped -> shipped       shipped train, shipped test    the BASELINE
    shipped -> co-synth      shipped train, co-syn test  the question
    co-synth -> co-synth     co-syn train, co-syn test  can it still learn
    co-synth -> shipped      co-syn train, shipped test    symmetric control

NOTHING HERE IS AN ANALYSIS. It prints the numbers and the checks; the reading
of them is the next session's job. What it does enforce is the set of things
this project has already been burned by:

 1 EVERY metric with its BASE RATE beside it. AP and precision carry the base
   rate, ROC AUC does not, and an earlier set of numbers here was retracted
   for quoting the first without the second. The co-synthesized side's base
   rate is not the shipped side's -- on the core label it runs 0.6x to 1.8x of
   it, and on the cone label 0.04x to 29x.

 2 THE shipped->shipped CELL MUST AGREE BETWEEN THE core AND cone RUNS. That cell
   never touches a co-synthesized graph: same shipped directory, same fifteen
   designs, same seed. The two label sets differ only in the `y` of the
   co-synthesized graphs (verified: x and edge_index are bit-identical between
   the two graph directories). So a difference there is contamination, not a
   result. Threshold: 0.01 on any metric, above the float-accumulation noise
   measured for eight threads.

 3 s38584-T300 REPORTED IN AND OUT. Its shipped side has 731 Trojan gates, a
   base rate of 10.15%, the highest in the corpus; its co-synthesized core
   label has ONE. That is not erasure -- its trigger is not wired to its
   payload in the shipped netlist (`Tj_Trigger` against an undriven
   `Trigger_out`), which the equivalence proof confirmed by finding the mapped
   netlist equivalent after the 288 Trojan flops were deleted. Left in, it
   contributes the largest spurious erasure signal in the corpus.

 4 THE CORPUS OF EACH RUN IS PRINTED. The protocol is leave-one-design-out, so
   a fifteen-design run trains on fourteen and a nineteen-design run on
   eighteen: per-design numbers from two corpora are not the same quantity and
   must never be spliced.

OUTPUT  logs/cross_representation.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log

CELLS = [('shipped -> shipped', 'shipped train, shipped test', 'BASELINE'),
         ('shipped -> co-synthesized', 'shipped train, co-syn test', 'the question'),
         ('co-synthesized -> co-synthesized', 'co-syn train, co-syn test',
          'can it still learn'),
         ('co-synthesized -> shipped', 'co-syn train, shipped test', 'symmetric')]
KEYS = ('tpr', 'tnr', 'precision', 'f1', 'auc', 'ap', 'base')
LANDMINE = 's38584-T300'


def load(method, label):
    p = os.path.join(EXP_DIR, 'logs',
                     'cosyn_transfer_%s_hostlib_%s.json' % (method, label))
    return (json.load(open(p)) if os.path.exists(p) else None), p


def agg(rows, drop=()):
    sub = {k: v for k, v in rows.items() if k not in drop}
    if not sub:
        return None
    return {k: float(np.nanmean([r[k] for r in sub.values()])) for k in KEYS}, \
        len(sub)


def table(d, title):
    print('\n%s' % title)
    print('  corpus: %d designs -- %s'
          % (len(d.get('matched_designs', [])),
             ', '.join(d.get('matched_designs', []))))
    print('  %-26s%8s%8s%9s%8s%8s%9s   %s'
          % ('cell', 'TPR', 'TNR', 'prec', 'AP', 'AUC', 'base', 'n'))
    out = {}
    for key, zh, note in CELLS:
        c = d.get(key)
        if not isinstance(c, dict) or 'per_design' not in c:
            print('  %-26s  not run' % zh)
            continue
        for drop, tag in (((), 'all'), ((LANDMINE,), 'without ' + LANDMINE)):
            got = agg(c['per_design'], drop)
            if not got:
                continue
            a, n = got
            out['%s|%s' % (key, tag)] = dict(a, n=n)
            lab = zh if tag == 'all' else '   (%s)' % tag
            print('  %-26s%8.4f%8.4f%9.4f%8.4f%8.4f%9.5f   %d'
                  % (lab, a['tpr'], a['tnr'], a['precision'], a['ap'],
                     a['auc'], a['base'], n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tol', type=float, default=0.01,
                    help='how far the shipped->shipped cell may differ between the '
                         'core and cone runs before it is contamination '
                         'rather than float noise')
    args = ap.parse_args()

    p = os.path.join(EXP_DIR, 'logs', 'cross_representation.json')
    archive_log(p)
    rec, missing = {}, []
    for method in ('gnn4ht', 'trojansaint'):
        for label in ('core', 'cone'):
            d, path = load(method, label)
            if d is None:
                missing.append(os.path.basename(path))
                continue
            rec['%s|%s' % (method, label)] = dict(
                complete=d.get('complete'),
                corpus=d.get('matched_designs', []),
                cells=table(d, '=== %s, label=%s%s ==='
                            % (method.upper(), label,
                               '' if d.get('complete') else '  (INCOMPLETE)')))

    print('\n=== CHECK: shipped train / shipped test must agree between core and cone ===')
    checks = {}
    for method in ('gnn4ht', 'trojansaint'):
        a = rec.get('%s|core' % method, {}).get('cells', {})
        b = rec.get('%s|cone' % method, {}).get('cells', {})
        k = 'shipped -> shipped|all'
        if k not in a or k not in b:
            print('  %-12s not both run' % method)
            continue
        worst = max((abs(a[k][m] - b[k][m]), m) for m in KEYS)
        ok = worst[0] <= args.tol
        checks[method] = dict(worst_metric=worst[1], worst_diff=worst[0], ok=ok)
        print('  %-12s largest difference %.5f on %s   %s'
              % (method, worst[0], worst[1],
                 'ok (float noise)' if ok else
                 'CONTAMINATION -- the co-synthesized labels reached the '
                 'shipped cell'))

    if missing:
        print('\nnot yet produced: %s' % ', '.join(missing))
    rec['checks'] = checks
    json.dump(rec, open(p, 'w'), indent=1, default=float)
    print('\n-> %s' % p)


if __name__ == '__main__':
    main()
