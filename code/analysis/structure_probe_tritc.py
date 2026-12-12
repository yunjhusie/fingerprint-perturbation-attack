"""Is c5315 a CHANNEL case? The v10 measurement, applied to v11's hosts.

Ten of the 27 designs in v11's pool resist, and all ten are `c5315`. It is not a
budget case: its 1% ceiling buys 23 cells, above the 18 that sufficed on
s35932-T200 and above the 12-25 that worked on the other three hosts. And it is
not a search failure: over the 57-84 constructions that built, the attacker's own
surrogate never scored better than 0.587-0.809, and the oracle over the top four
matches the selection to within 0.017.

That leaves the explanation v10 measured for s15850-T100: the detector may not be
reading the cell-type record on this host at all, in which case a blend -- whose
whole mechanism is to make the Trojan's cell types host-typical -- has nothing to
erase. v10 tested that by scoring the SHIPPED netlist with a detector given only
the four structural columns (in-degree, out-degree, and the two centralities),
and found s15850-T100 at 0.957 structure-only against 0.957 with the full input.

This runs the same test on all four hosts of the v11 pool, because the number is
only meaningful against the hosts that DO fall. Nothing here involves an attack:
both detectors score the shipped netlists.

    python code/analysis/structure_probe_tritc.py
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log

import cosynthesis_transfer as CT
import gnn4ht_scoring as PM
import blend_construction as V9
import structure_probe as DS
import trit_blend as TB
import trit_detector as TD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', default='v11_pooled.json')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--train_per_host', type=int, default=3)
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('--out', default='structure_probe_tritc.json')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(x) for x in args.seeds.split(',')]

    TB.bind()
    TD.bind()
    DS.MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v11_models')

    sel = json.load(open(os.path.join(EXP_DIR, 'logs', args.select)))
    designs = [d for d, v in sel['per_design'].items() if 'selected' in v]

    ship_names = TD.corpus(args.train_per_host)
    extra = [d.replace('-T', '_T') for d in designs]
    names = list(dict.fromkeys(ship_names + extra))

    full = CT.load_gnn4ht('shipped', names, PM.BCK)
    strc = CT.load_gnn4ht('shipped', names, PM.BCK, drop_type=True)
    by_full = {d['name']: d for d in full}
    by_strc = {d['name']: d for d in strc}
    dim_full = full[0]['X'].shape[1]
    dim_strc = strc[0]['X'].shape[1]
    print('input widths: full %d columns, structure-only %d\n'
          % (dim_full, dim_strc), flush=True)

    # the training corpus is the same three designs per host the rest of v11
    # uses; the extra targets are loaded for scoring only
    tr_full = [d for d in full if d['name'] in ship_names]
    tr_strc = [d for d in strc if d['name'] in ship_names]

    out = {'kind': 'structure_probe_tritc', 'seeds': seeds,
           'dim_full': dim_full, 'dim_struct': dim_strc,
           'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)

    mf, ms = {}, {}
    print('  %-14s %-8s %8s %8s %8s   %s'
          % ('design', 'host', 'full', 'struct', 'ratio', 'attack'), flush=True)
    for design in sorted(designs):
        host = TD.host_of(design)
        gname = design.replace('-T', '_T')
        if host not in mf:
            mf[host] = V9.models_for_family(host, tr_full, seeds, dim_full)
            ms[host] = DS.models_for(host, tr_strc, seeds, dim_strc, 'struct')
        a = by_full[gname]
        b = by_strc[gname]
        sa = [r['auc'] for r in V9.score(
            mf[host], dict(y=a['y'], x=a['x'], ei=a['ei']))]
        sb = [r['auc'] for r in V9.score(
            ms[host], dict(y=b['y'], x=b['x'], ei=b['ei']))]
        atk = float(np.mean(sel['per_design'][design]['selected']['core_auc']))
        out['per_design'][design] = dict(
            host=host, origin=TD.ORIGIN[host], full=float(np.mean(sa)),
            struct=float(np.mean(sb)), full_seeds=sa, struct_seeds=sb,
            attack=atk)
        print('  %-14s %-8s %8.3f %8.3f %8.2f   %.3f'
              % (design, host, np.mean(sa), np.mean(sb),
                 np.mean(sb) / np.mean(sa), atk), flush=True)
        json.dump(out, open(p, 'w'), indent=1, default=float)

    print('\n  %-8s %3s %8s %8s %8s   %8s'
          % ('host', 'n', 'full', 'struct', 'str/full', 'attack'))
    per_host = {}
    for h in sorted({v['host'] for v in out['per_design'].values()}):
        rs = [v for v in out['per_design'].values() if v['host'] == h]
        f = float(np.mean([v['full'] for v in rs]))
        s = float(np.mean([v['struct'] for v in rs]))
        a = float(np.mean([v['attack'] for v in rs]))
        per_host[h] = dict(n=len(rs), full=f, struct=s, ratio=s / f, attack=a)
        print('  %-8s %3d %8.3f %8.3f %8.2f   %8.3f'
              % (h, len(rs), f, s, s / f, a))
    out['per_host'] = per_host

    # The reading, stated so it cannot be reverse-engineered from the numbers
    # afterwards: a host whose SHIPPED netlist a structure-only detector already
    # identifies has no cell-type record for a blend to erase.
    res = [h for h, v in per_host.items() if v['attack'] > 0.5]
    fell = [h for h, v in per_host.items() if v['attack'] <= 0.5]
    if res and fell:
        rs = float(np.mean([per_host[h]['ratio'] for h in res]))
        fs = float(np.mean([per_host[h]['ratio'] for h in fell]))
        out['reading'] = dict(resisting=res, falling=fell,
                              ratio_resisting=rs, ratio_falling=fs)
        print('\n  structure-only as a fraction of the full input:')
        print('    hosts that RESIST the blend (%s): %.2f'
              % (','.join(res), rs))
        print('    hosts that FALL to it      (%s): %.2f'
              % (','.join(fell), fs))
        print('\n  A ratio near 1 on the resisting host and well below it on '
              'the\n  falling ones is the channel explanation. A similar ratio '
              'on both\n  is NOT, and then c5315 is unexplained -- say so.')
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
