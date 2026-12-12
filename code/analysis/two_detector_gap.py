"""Why the blend degrades TrojanSAINT less than GNN4HT: a model-free measurement on
the netlists each detector's attacker actually submitted.

Written 2026-09-14, BEFORE this script was run. v14_diag.py measured the
TrojanSAINT-selected blends only; a gap between two detectors cannot be read
from one of them. This script measures, on the same seven Trust-Hub s-series
designs, the blend GNN4HT's surrogate selected (v12_pooled.json) and the blend
TrojanSAINT's surrogate selected (v13_ts_search_ts_th_main.json), each against
the shipped netlist:

  * cell-type L1 between the Trojan and host histograms over the 18 groups
    (the channel the blend is built to erase);
  * the standardised Trojan-host gap on the four structural columns, exactly as
    v14_diag.py computes it (|mean_T - mean_H| / std over all cells);
  * the raw mean in-degree of Trojan and host cells, and the share of Trojan
    cells that are compound (aoi/oai/ao/oa/mux), so that a change in the
    in-degree gap can be read in cells, not only in standard deviations.

Reproducibility gate: the TrojanSAINT-selected rows must reproduce
logs/v14_diag.json to 1e-6, or the script stops before writing anything.

Pre-registered reading:
  * in-degree gap rises on BOTH selections -> the in-degree separation is a
    property of the construction; the difference between the detectors is then
    how much each relies on cell type (Table 2x2), not a difference in blends.
  * it rises only on the TrojanSAINT selection -> say so; the in-degree
    observation may then not be used to explain the gap.
  * cell-type L1 falls less on the TrojanSAINT selection than on GNN4HT's ->
    TrojanSAINT's surrogate keeps variants that erase less; report it.

    python code/analysis/two_detector_gap.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR
import local_blend as BL
import build_cosynthesis_graphs as BG
import netlist_graph as vg

BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat', BL.MARKED]
NG = len(vg.GROUPS)
SHIP = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
STRUCT = ['in-deg', 'out-deg', 'dist-PI', 'dist-PO']
COMPOUND = [vg.GROUPS.index(g) for g in ('aoi', 'oai', 'ao', 'oa', 'mux')]
S7 = ['s15850-T100', 's35932-T100', 's35932-T200', 's38417-T100', 's38417-T200',
      's38584-T100', 's38584-T200']


def profile(X, y):
    T = X[y == 1, :NG].sum(0); H = X[y == 0, :NG].sum(0)
    Tn = T / (T.sum() or 1); Hn = H / (H.sum() or 1)
    gap = {}
    for k, name in enumerate(STRUCT):
        col = X[:, NG + k].astype(float)
        gap[name] = abs(col[y == 1].mean() - col[y == 0].mean()) / (col.std() or 1.0)
    ind = X[:, NG].astype(float)
    return dict(celltype_L1=float(np.abs(Tn - Hn).sum()), gap=gap,
                indeg_trojan=float(ind[y == 1].mean()), indeg_host=float(ind[y == 0].mean()),
                compound_trojan=float(Tn[COMPOUND].sum()), compound_host=float(Hn[COMPOUND].sum()),
                n_trojan=int(y.sum()))


def blend_profile(design, s):
    b = BL.one(design, 0, 'hostonly', budget=int(s['budget']), order=s['order'],
               abc=s['abc'], cover=float(s['cover']))
    g = BG.one(b['netlist'], set(b['labels']['core']))[0]
    return profile(g.x.numpy()[:, :int(g.n_base)], g.y.numpy().astype(int))


def main():
    logs = os.path.join(EXP_DIR, 'logs')
    sel = {'GNN4HT': json.load(open(os.path.join(logs, 'v12_pooled.json')))['per_design'],
           'TrojanSAINT': json.load(open(os.path.join(logs, 'v13_ts_search_ts_th_main.json')))['per_design']}
    ref = {r['design']: r for r in json.load(open(os.path.join(logs, 'v14_diag.json')))['per_design']}
    out = {'kind': 'two_detector_gap', 'designs': S7, 'per_design': {}, 'complete': False}
    for d in S7:
        g = torch.load(os.path.join(SHIP, d + '_netlist.pt'), weights_only=False)
        rec = {'shipped': profile(g.x.numpy()[:, :int(g.n_base)], g.y.numpy().astype(int))}
        for det in ('GNN4HT', 'TrojanSAINT'):
            s = sel[det][d]['selected']
            rec[det] = dict(variant=dict(order=s['order'], abc=s['abc'], cover=s['cover'],
                                         budget=s['budget']), **blend_profile(d, s))
        r = ref[d]
        diffs = [abs(rec['shipped']['celltype_L1'] - r['celltype_L1_shipped']),
                 abs(rec['TrojanSAINT']['celltype_L1'] - r['celltype_L1_blend'])]
        diffs += [abs(rec['shipped']['gap'][k] - r['struct_shipped'][k]) for k in STRUCT]
        diffs += [abs(rec['TrojanSAINT']['gap'][k] - r['struct_blend'][k]) for k in STRUCT]
        if max(diffs) > 1e-6:
            print('REPRODUCIBILITY GATE FAILED on %s: max diff %.3g against v14_diag.json' % (d, max(diffs)))
            return 1
        out['per_design'][d] = rec
        print('%-12s L1 ship %.3f | G %.3f  T %.3f || indeg T/H ship %.2f/%.2f | G %.2f/%.2f  T %.2f/%.2f'
              ' || compound T ship %.2f | G %.2f  T %.2f'
              % (d, rec['shipped']['celltype_L1'], rec['GNN4HT']['celltype_L1'],
                 rec['TrojanSAINT']['celltype_L1'],
                 rec['shipped']['indeg_trojan'], rec['shipped']['indeg_host'],
                 rec['GNN4HT']['indeg_trojan'], rec['GNN4HT']['indeg_host'],
                 rec['TrojanSAINT']['indeg_trojan'], rec['TrojanSAINT']['indeg_host'],
                 rec['shipped']['compound_trojan'], rec['GNN4HT']['compound_trojan'],
                 rec['TrojanSAINT']['compound_trojan']), flush=True)
    pooled = {}
    for side in ('shipped', 'GNN4HT', 'TrojanSAINT'):
        rows = [out['per_design'][d][side] for d in S7]
        pooled[side] = dict(
            celltype_L1=float(np.mean([r['celltype_L1'] for r in rows])),
            gap={k: float(np.mean([r['gap'][k] for r in rows])) for k in STRUCT},
            indeg_trojan=float(np.mean([r['indeg_trojan'] for r in rows])),
            indeg_host=float(np.mean([r['indeg_host'] for r in rows])),
            compound_trojan=float(np.mean([r['compound_trojan'] for r in rows])),
            compound_host=float(np.mean([r['compound_host'] for r in rows])))
    out['pooled'] = pooled
    out['reproduces_v14_diag'] = True
    out['complete'] = True
    print('\npooled over %d designs (per-design mean)' % len(S7))
    for side, p in pooled.items():
        print('  %-11s L1 %.3f  in-deg gap %.3f  out-deg %.3f  dPI %.3f  dPO %.3f | '
              'in-degree T %.2f H %.2f | compound T %.3f H %.3f'
              % (side, p['celltype_L1'], p['gap']['in-deg'], p['gap']['out-deg'],
                 p['gap']['dist-PI'], p['gap']['dist-PO'], p['indeg_trojan'], p['indeg_host'],
                 p['compound_trojan'], p['compound_host']))
    json.dump(out, open(os.path.join(logs, 'two_detector_gap.json'), 'w'), indent=1, default=float)
    print('wrote logs/two_detector_gap.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
