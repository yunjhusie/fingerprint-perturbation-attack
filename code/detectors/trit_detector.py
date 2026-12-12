"""GNN4HT on the TRIT-TC corpus, leave-one-HOST-out. The v11 baseline gate.

The detector, its hyper-parameters and its scoring are v10's, unchanged: the
22-column shared input block (eighteen functional groups, two degrees, two
centralities) from cosynthesis_transfer.load_gnn4ht, the GIN at GNN4HT's published
Table II values via gnn4ht_scoring, and blend_construction's train/score pair.
Only three things are repointed.

    CT.SHIP_DIR   data/vendor_graphs_exact -> data/trit_graphs
    PM.family     Trust-Hub family -> TRIT host
    V9.MODEL_DIR  a SEPARATE cache

That last one is not housekeeping. blend_construction caches a trained model as
`gnn4ht_<family>_s<seed>.pt`, and `s15850` and `s35932` are host names in BOTH
corpora -- so sharing the cache would silently load a Trust-Hub model to score a
TRIT design and nothing would report an error. The separate directory is the only
thing standing between v11 and that.

Two facts this corpus forces into the open, both visible before any attack:

  * TRIT's 49 cells fall into only NINE of the eighteen functional groups (and,
    or, nand, nor, not, buf, xor, xnor, dff). Trust-Hub's fourteen include the
    compound cells -- aoi, oai, ao, oa, mux -- that v10's blend used to absorb
    Trojan logic. They do not exist here.
  * The eighteen-group block COLLAPSES DRIVE STRENGTH: and2s1 and and2s3 are
    both `and`. An earlier 0.901 cell-identity figure for TRIT was measured on
    ungrouped cell identity, so it is NOT the signal this detector reads, and it
    must not be quoted as this baseline.

Usage:

    python code/detectors/trit_detector.py --per_host 5 --seeds 0,1,2,3,4
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]

from common import EXP_DIR, archive_log

import cosynthesis_transfer as CT
import gnn4ht_scoring as PM
import blend_construction as V9

# Must be set before anything reads a graph: type18() branches on it, and the
# default 'prim9' layout would read a vendor-layout graph as all-zero compound
# columns without raising (see the COSYN_LAYOUT note in cosynthesis_transfer.py).
CT.COSYN_LAYOUT = 'vendor'

TRIT_GRAPHS = os.path.join(EXP_DIR, 'data', 'trit_graphs')
HOSTS = ('c2670', 'c3540', 'c5315', 'c6288',
         's1423', 's13207', 's15850', 's35932')
ORIGIN = {h: ('iscas85' if h.startswith('c') else 'iscas89') for h in HOSTS}

_BOUND = False


def host_of(name):
    """`c2670_T000` or `c2670-T000` -> `c2670`. Both spellings occur: the graph
    files use the underscore of the TRIT source tree, the marked directories the
    hyphen of the Trust-Hub convention."""
    return name.replace('-T', '_T').split('_T')[0]


def bind():
    """Repoint the shared modules at TRIT. Idempotent."""
    global _BOUND
    if _BOUND:
        return
    CT.SHIP_DIR = TRIT_GRAPHS
    PM.family = host_of                      # leave-one-host-out
    V9.MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v11_models')
    os.makedirs(V9.MODEL_DIR, exist_ok=True)
    _BOUND = True


def corpus(per_host=None, hosts=HOSTS):
    """Design names present as graphs, `per_host` of each, in host order."""
    have = sorted(f[:-len('_netlist.pt')] for f in os.listdir(TRIT_GRAPHS)
                  if f.endswith('_netlist.pt'))
    out = []
    for h in hosts:
        ds = [n for n in have if host_of(n) == h]
        out.extend(ds[:per_host] if per_host else ds)
    return out


def load(names):
    bind()
    return CT.load_gnn4ht('shipped', names, PM.BCK)


def baseline(names, seeds, verbose=True):
    """Shipped ROC AUC per design, leave-one-host-out. -> (rows, pooled)."""
    bind()
    all_ship = load(names)
    by_name = {d['name']: d for d in all_ship}
    in_dim = all_ship[0]['X'].shape[1]
    models, rows = {}, []
    if verbose:
        print('  %-14s %-8s %7s %7s %8s   %s'
              % ('design', 'origin', 'cells', 'trojan', 'base', 'AUC (per seed)'),
              flush=True)
    for name in names:
        h = host_of(name)
        if h not in models:
            models[h] = V9.models_for_family(h, all_ship, seeds, in_dim)
        d = by_name[name]
        sc = V9.score(models[h], dict(y=d['y'], x=d['x'], ei=d['ei']))
        auc = [r['auc'] for r in sc]
        ap = [r['ap'] for r in sc]
        rows.append(dict(design=name, host=h, origin=ORIGIN[h],
                         cells=int(len(d['y'])), trojan=int(d['y'].sum()),
                         base=sc[0]['base'], auc=auc, ap=ap,
                         ap_lift=float(np.mean(ap)) / sc[0]['base']
                         if sc[0]['base'] else None))
        if verbose:
            print('  %-14s %-8s %7d %7d %8.5f   %.3f [%.3f,%.3f]'
                  % (name, ORIGIN[h], len(d['y']), int(d['y'].sum()),
                     sc[0]['base'], np.mean(auc), min(auc), max(auc)),
                  flush=True)
    per_seed = [float(np.mean([r['auc'][i] for r in rows]))
                for i in range(len(seeds))]
    pooled = dict(n=len(rows), seeds=seeds, auc=float(np.mean(per_seed)),
                  auc_per_seed=per_seed,
                  auc_min=min(per_seed), auc_max=max(per_seed),
                  ap_lift=float(np.mean([r['ap_lift'] for r in rows
                                         if r['ap_lift'] is not None])),
                  origins=sorted({r['origin'] for r in rows}))
    return rows, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_host', type=int, default=5)
    ap.add_argument('--hosts', default='all')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('--out', default='v11_baseline.json')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(',')]
    hosts = HOSTS if args.hosts == 'all' else tuple(args.hosts.split(','))

    bind()
    names = corpus(args.per_host, hosts)
    print('TRIT baseline: %d designs, %d hosts, seeds %s\n'
          % (len(names), len({host_of(n) for n in names}), seeds), flush=True)
    rows, pooled = baseline(names, seeds)
    print('\npooled shipped AUC %.4f  per seed %s  AP lift %.1fx  origins %s'
          % (pooled['auc'], ['%.3f' % x for x in pooled['auc_per_seed']],
             pooled['ap_lift'], ','.join(pooled['origins'])), flush=True)

    # The baseline gate of docs/PREREGISTERED_RULES.md (R4). A corpus the detector cannot read
    # cannot carry an attack claim, and a low baseline flatters an attack.
    gate = pooled['auc'] >= 0.85
    print('\nGATE  shipped AUC >= 0.85 : %s (%.4f)'
          % ('PASS' if gate else 'FAIL', pooled['auc']))
    by_host = {}
    for r in rows:
        by_host.setdefault(r['host'], []).append(float(np.mean(r['auc'])))
    print('\n  per host:')
    for h in hosts:
        if h in by_host:
            v = by_host[h]
            print('    %-8s %-8s n=%d  mean AUC %.3f  [%.3f,%.3f]'
                  % (h, ORIGIN[h], len(v), np.mean(v), min(v), max(v)))

    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)
    json.dump(dict(kind='v11_baseline', per_host=args.per_host, seeds=seeds,
                   rows=rows, pooled=pooled, gate_pass=bool(gate),
                   complete=True), open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0 if gate else 1


if __name__ == '__main__':
    sys.exit(main())
