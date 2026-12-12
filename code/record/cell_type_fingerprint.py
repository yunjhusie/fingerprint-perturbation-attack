"""Recount the Trojan-versus-host cell-type profile behind the paper's L1 table.

The table (pooled L1 0.9124 -> 0.5893, mux 44.72x -> 0.35x, ...) was first
computed by an ad-hoc analysis and never written to a log, so no audit could
re-derive it. This script recomputes it from the two graph directories the
2x2 is measured on and writes logs/cell_type_fingerprint.json.

Corpus: the fifteen designs of cross_representation.json (the intersection of the
shipped and host-library co-synthesized graph directories, Ethernet excluded),
`core` labels on the co-synthesized side. The co-synthesized graphs are built
by netlist_graph, so their first eighteen columns ARE the functional groups;
cosynthesis_transfer.COSYN_LAYOUT must be 'vendor' for type18 to read them.

    python code/record/cell_type_fingerprint.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR
import cosynthesis_transfer as C
from netlist_graph import GROUPS

C.COSYN_LAYOUT = 'vendor'
SHIP = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
COSYN = os.path.join(EXP_DIR, 'data', 'cosyn_hostlib_graphs')
LOGS = os.path.join(EXP_DIR, 'logs')


def counts(gdir, rep, names):
    tj = np.zeros(len(GROUPS))
    host = np.zeros(len(GROUPS))
    n_gates = n_tj = 0
    for name in names:
        g = torch.load(os.path.join(gdir, name + '_netlist.pt'),
                       weights_only=False)
        T = C.type18(g, rep)
        y = g.y.numpy().astype(int)
        # every node carries exactly one functional group
        assert np.allclose(T.sum(1), 1.0), (name, rep)
        tj += T[y == 1].sum(0)
        host += T[y == 0].sum(0)
        n_gates += len(y)
        n_tj += int(y.sum())
    return tj, host, n_gates, n_tj


def profile(tj, host):
    pt, ph = tj / tj.sum(), host / host.sum()
    ratio = {}
    for i, grp in enumerate(GROUPS):
        if pt[i] > 0 and ph[i] > 0:
            ratio[grp] = float(pt[i] / ph[i])
    return {'l1': float(np.abs(pt - ph).sum()),
            'trojan_pct': {g: float(100 * pt[i]) for i, g in enumerate(GROUPS)},
            'host_pct': {g: float(100 * ph[i]) for i, g in enumerate(GROUPS)},
            'ratio': ratio}


def main():
    names = json.load(open(os.path.join(LOGS, 'cross_representation.json')))[
        'gnn4ht|core']['corpus']
    out = {'corpus': names, 'n': len(names)}
    for tag, drop in (('all', None), ('without s38584-T300', 's38584-T300')):
        keep = [n for n in names if n != drop]
        res = {}
        for rep, gdir in (('shipped', SHIP), ('co-synthesized', COSYN)):
            tj, host, ng, nt = counts(gdir, rep, keep)
            res[rep] = dict(profile(tj, host), gates=ng, trojan=nt)
        rev = [g for g in GROUPS
               if g in res['shipped']['ratio']
               and g in res['co-synthesized']['ratio']
               and (res['shipped']['ratio'][g] - 1)
               * (res['co-synthesized']['ratio'][g] - 1) < 0]
        res['reversed'] = rev
        out[tag] = res
        s, c = res['shipped'], res['co-synthesized']
        print('== %s (%d designs)' % (tag, len(keep)))
        print('  shipped   %6d gates / %4d Trojan   L1 %.4f'
              % (s['gates'], s['trojan'], s['l1']))
        print('  co-syn    %6d gates / %4d Trojan   L1 %.4f'
              % (c['gates'], c['trojan'], c['l1']))
        for g in rev:
            print('  %-6s Trojan %5.2f%% host %5.2f%%  ratio %6.2fx -> %5.2fx'
                  % (g, s['trojan_pct'][g], s['host_pct'][g],
                     s['ratio'][g], c['ratio'][g]))
    json.dump(out, open(os.path.join(LOGS, 'cell_type_fingerprint.json'), 'w'),
              indent=1)
    print('wrote logs/cell_type_fingerprint.json')


if __name__ == '__main__':
    main()
