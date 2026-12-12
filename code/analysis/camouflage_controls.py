"""The 0%-host camouflage control for the Trust-Hub pool, under
the same leave-one-design-out detectors used for the attack.

Camouflage re-maps the Trojan ALONE against the host's library, changing no host
cell. If camouflage lands where the blend does, the host patch bought nothing; if
it stays well above, the host patch is what buys the evasion. Default Trust-Hub
binding (no TRIT rebind); LOOCV models from _v12_models, so this is scored by the
exact detectors that scored the attack.

    python code/analysis/camouflage_controls.py --select v12_pooled.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
import cosynthesis_transfer as CT
import local_blend as BL
import build_cosynthesis_graphs as BG
import gnn4ht_scoring as PM
import blend_construction as V9
import search_gnn4ht as V12

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
V9.MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v12_models')
BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat', BL.MARKED]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', default='v12_pooled.json')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--protocol', default='design')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--with_eth', action='store_true')
    ap.add_argument('--out', default='camouflage_controls.json')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    eseeds = [int(x) for x in args.seeds.split(',')]

    sel = json.load(open(os.path.join(EXP_DIR, 'logs', args.select)))
    all_ship = CT.load_gnn4ht('shipped', list(V12.TRAIN_CORPUS), PM.BCK)
    in_dim = all_ship[0]['X'].shape[1]

    per, cam, bl = {}, [], []
    for design in sorted(sel['per_design']):
        v = sel['per_design'][design]
        if 'selected' not in v:
            continue
        # only the 1% pool (the small-host RS232 row is reported separately)
        if v['selected']['host_pct'] > 1.5:
            continue
        # Ethernet camouflage re-maps a 102k-node netlist per design and is far
        # slower than it is informative (Ethernet is already defeated); the
        # camouflage control's job is the mechanism check on the s-series, so
        # skip Ethernet here unless --with_eth is set.
        if design.startswith('Ethernet') and not args.with_eth:
            continue
        fam = PM.family(design)
        if args.protocol == 'design':
            models = V12.models_for_design(design, all_ship, eseeds, in_dim)
        else:
            models = V9.models_for_family(fam, all_ship, eseeds, in_dim)
        r = BL.one(design, 0, 'hostonly', budget=0)
        if 'error' in r:
            print('%-20s camouflage build error: %s' % (design, r['error']))
            continue
        got = BG.one(r['netlist'], set(r['labels']['core']))
        if got is None:
            print('%-20s camouflage unscoreable' % design)
            continue
        feat = PM.feat_from_graph(got[0], 'co-synthesized', '%s_camo' % design)
        auc = [x['auc'] for x in V9.score(models, feat)]
        c = float(np.mean(auc))
        b = float(np.mean(v['selected']['core_auc']))
        per[design] = dict(camouflage=c, blend=b, shipped=v['shipped'])
        cam.append(c)
        bl.append(b)
        print('%-20s shipped %.3f  camouflage %.3f  blend %.3f'
              % (design, v['shipped'], c, b))

    pooled = dict(n=len(cam), camouflage=float(np.mean(cam)),
                  blend=float(np.mean(bl)),
                  shipped=float(np.mean([per[d]['shipped'] for d in per])))
    print('\npooled (%d): shipped %.4f  camouflage %.4f  blend %.4f  '
          '(the patch buys %.4f)'
          % (pooled['n'], pooled['shipped'], pooled['camouflage'],
             pooled['blend'], pooled['blend'] - pooled['camouflage']))
    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)
    json.dump(dict(kind='camouflage_controls', per_design=per, pooled=pooled,
                   complete=True), open(p, 'w'), indent=1, default=float)
    print('wrote %s' % p)


if __name__ == '__main__':
    main()
