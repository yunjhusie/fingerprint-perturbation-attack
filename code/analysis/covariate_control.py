"""Covariate-shift control on the leave-one-design-out corpus.

An earlier far-patch control established that re-mapping a patch of the same
size seeded FAR from the Trojan, with the Trojan left byte-identical, does not
move the detector. Those runs used leave-one-family-out models. The attack here is
scored under leave-one-design-out (LOOCV), so this re-runs the same control under
the exact LOOCV detectors from _v12_models, on the seven s-series pool designs,
so the control and the attack share a scoring protocol.

    python code/analysis/covariate_control.py --select v12_pooled.json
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
import host_patch_control as CTRL
import search_gnn4ht as V12

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
V9.MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v12_models')
BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat', BL.MARKED]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', default='v12_pooled.json')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--out', default='covariate_control.json')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(x) for x in args.seeds.split(',')]

    sel = json.load(open(os.path.join(EXP_DIR, 'logs', args.select)))
    all_ship = CT.load_gnn4ht('shipped', list(V12.TRAIN_CORPUS), PM.BCK)
    in_dim = all_ship[0]['X'].shape[1]

    rows, far, bl = {}, [], []
    for design in sorted(sel['per_design']):
        v = sel['per_design'][design]
        if 'selected' not in v or design.startswith('Ethernet'):
            continue
        if v['selected']['host_pct'] > 1.5:      # 1% pool only
            continue
        models = V12.models_for_design(design, all_ship, seeds, in_dim)
        n = v['selected']['host_cells']
        f = CTRL.build_control(design, n)
        if isinstance(f, dict) and 'error' in f:
            print('%-16s far-patch build error: %s' % (design, f['error']))
            continue
        got = BG.one(f['netlist'], set(f['labels']))
        if got is None:
            print('%-16s far patch unscoreable' % design)
            continue
        feat = PM.feat_from_graph(got[0], 'co-synthesized', '%s_far' % design)
        fa = float(np.mean([x['auc'] for x in V9.score(models, feat)]))
        b = float(np.mean(v['selected']['core_auc']))
        rows[design] = dict(shipped=v['shipped'], far=fa, blend=b, cells=n)
        far.append(fa); bl.append(b)
        print('%-16s shipped %.3f  far-patch %.3f  blend %.3f  (%d cells)'
              % (design, v['shipped'], fa, b, n))

    pooled = dict(n=len(far), shipped=float(np.mean([r['shipped'] for r in rows.values()])),
                  far=float(np.mean(far)), blend=float(np.mean(bl)))
    print('\npooled (%d): shipped %.4f  far-patch %.4f  blend %.4f'
          % (pooled['n'], pooled['shipped'], pooled['far'], pooled['blend']))
    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)
    json.dump(dict(kind='covariate_control', per_design=rows, pooled=pooled,
                   complete=True), open(p, 'w'), indent=1, default=float)
    print('wrote %s' % p)


if __name__ == '__main__':
    main()
