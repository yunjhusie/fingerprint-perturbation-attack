"""Experiment 2: the SMALLEST fraction of the host an attacker must blend to
defeat the detector, found per design by an adaptive search over host percentage.

For each design the criterion is a target ROC AUC (default 0.5 = the detector is
no better than random). The search is the one the user prescribed: bracket by
doubling/halving from 0.2%, then bisect the bracket to the cell granularity.

Efficiency: the detector's TRAINING set never changes with the budget -- it is
always the shipped corpus with the target's family held out -- so each family's
models are trained ONCE (three seeds, to average out per-run noise) and every
candidate percentage is then just build-blend + build-graph + score, seconds each.

Reads shipped graphs from data/vendor_graphs_exact; builds blends on the fly.
Writes logs/gnn4ht_scoring.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR
import cosynthesis_transfer as CT
import local_blend as BL
import build_cosynthesis_graphs as BG
from gnn4ht import train
from node_features import centralities

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')

UNITS, LAYERS, LR, MAXEP, PAT, POSW, BCK = 95, 2, 0.001, 100, 100, 1.0, 200


def family(name):
    return name.split('-')[0]


def feat_from_graph(g, rep, name):
    """Replicate cosynthesis_transfer.load_gnn4ht's per-design feature block for one
    in-memory graph (eighteen functional groups, two degrees, two centralities;
    per-design z-scored), so a freshly built blend can be scored without file IO."""
    y = g.y.numpy().astype(int)
    ei = g.edge_index_fw
    n = len(y)
    ind, outd = CT.degrees(ei, n)
    cent = centralities(dict(rep=rep, name=name, y=y, ei=ei.numpy()), BCK)
    M = np.concatenate([CT.type18(g, rep), ind[:, None], outd[:, None], cent], 1)
    mu, sd = M.mean(0), M.std(0)
    sd[sd < 1e-9] = 1.0
    M = (M - mu) / sd
    u = torch.cat([ei, ei.flip(0)], 1)
    return dict(name=name, y=y, x=torch.tensor(M, dtype=torch.float), ei=u)


def host_comb_cells(design):
    from netlist_edit import parse_instances
    src = max((BL.MARKED / design).glob('*.v'), key=lambda f: f.stat().st_size)
    insts = parse_instances(src.read_text(errors='ignore'))
    return sum(1 for c, nm, _ in insts
               if not BL.is_trojan(nm) and not BL.FF_TYPE.search(c))


def score_auc(models, feat):
    from sklearn.metrics import roc_auc_score
    if feat['y'].sum() == 0 or feat['y'].all():
        return float('nan')
    ss = []
    for m in models:
        with torch.no_grad():
            z = m(feat['x'], feat['ei'])
            ss.append(torch.softmax(z, 1)[:, 1].numpy())
    s = np.mean(ss, 0)
    return float(roc_auc_score(feat['y'], s))


def train_family(design, all_ship, seeds):
    """Three models trained on every shipped design not in the target's family."""
    fam = family(design)
    tr = [d for d in all_ship if family(d['name']) != fam]
    return [train(tr, UNITS, LAYERS, POSW, LR, MAXEP, PAT, s) for s in seeds]


def evaluate(design, budget, models, label='core'):
    """Build the blend at this host-cell budget, build its graph, score. Returns
    (auc, actual_host_cells) or (None, reason)."""
    r = BL.one(design, 0, 'hostonly', budget=budget)
    if 'error' in r:
        return None, r['error']
    got = BG.one(r['netlist'], set(r['labels'][label]))
    if got is None:
        return None, 'no cells'
    g = got[0]
    feat = feat_from_graph(g, 'co-synthesized', '%s_b%d' % (design, budget))
    return score_auc(models, feat), r['region_host_cells']


def search(design, models, n_host, target, out):
    """Adaptive search for the smallest host % with AUC <= target."""
    log = []

    def ev(pct):
        budget = max(1, round(pct / 100.0 * n_host)) if pct > 0 else 0
        auc, hc = evaluate(design, budget, models)
        if auc is None:
            log.append(dict(pct_req=round(pct, 4), budget=budget,
                            error=str(hc)[:60]))
            print('    %-8s %5s (%s)' % ('%.3f%%' % pct, budget, str(hc)[:40]),
                  flush=True)
            return 1.0                      # a failed build is not a defeat
        actual = 100.0 * (hc or 0) / n_host if n_host else 0.0
        log.append(dict(pct_req=round(pct, 4), budget=budget,
                        host_cells=hc, host_pct=round(actual, 4),
                        auc=None if auc is None else round(auc, 4)))
        print('    %-8s %5s cells (%.3f%%)  AUC %s'
              % ('%.3f%%' % pct, hc, actual,
                 'ERR' if auc is None else '%.4f' % auc), flush=True)
        return auc if auc is not None else 1.0     # a failed build = not defeated

    # camouflage anchor (0% host) for reference
    a0 = ev(0.0)
    lo_fail, hi_ok = None, None
    pct = 0.2
    auc = ev(pct)
    if auc <= target:
        hi_ok = pct
        while pct > 0.012:
            pct /= 2.0
            auc = ev(pct)
            if auc <= target:
                hi_ok = pct
            else:
                lo_fail = pct
                break
    else:
        lo_fail = pct
        while pct < 8.0:
            pct *= 2.0
            auc = ev(pct)
            if auc <= target:
                hi_ok = pct
                break
            lo_fail = pct
    # bisect the bracket a few times (stops mattering below one-cell resolution)
    for _ in range(4):
        if lo_fail is None or hi_ok is None:
            break
        if abs(hi_ok - lo_fail) / max(hi_ok, 1e-9) < 0.1:
            break
        mid = 0.5 * (lo_fail + hi_ok)
        auc = ev(mid)
        if auc <= target:
            hi_ok = mid
        else:
            lo_fail = mid
    out[design] = dict(n_host=n_host, camouflage_auc=None if a0 == 1.0 else a0,
                       target=target, min_host_pct=hi_ok,
                       min_host_cells=(max(1, round(hi_ok / 100.0 * n_host))
                                       if hi_ok else None),
                       could_not_reach=hi_ok is None, trace=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs',
                    default='s15850-T100,s35932-T200,s38417-T100,s38417-T200')
    ap.add_argument('--target', type=float, default=0.5)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--threads', type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(',')]
    designs = [d for d in args.designs.split(',') if d]

    print('loading shipped training features (with centralities; cached)...',
          flush=True)
    # Train on the SAME set the 2x2 used: the fifteen scored designs (present in
    # both representations), Ethernet excluded. Ethernet is 102k nodes x4 and was
    # never in the co-synthesis training; putting it in makes every epoch crawl
    # and does not match the reproduced detector.
    def names_in(d):
        return {f[:-len('_netlist.pt')] for f in os.listdir(d)
                if f.endswith('.pt')}
    cosyn = os.path.join(EXP_DIR, 'data', 'cosyn_hostlib_graphs')
    ship_names = sorted((names_in(CT.SHIP_DIR) & names_in(cosyn))
                        - {n for n in names_in(CT.SHIP_DIR)
                           if n.startswith('EthernetMAC10GE')})
    print('  training corpus: %d designs' % len(ship_names), flush=True)
    all_ship = CT.load_gnn4ht('shipped', ship_names, BCK)

    out, models_by_fam = {}, {}
    p = os.path.join(EXP_DIR, 'logs', 'gnn4ht_scoring.json')
    for design in designs:
        fam = family(design)
        print('\n=== %s (target AUC <= %.2f) ===' % (design, args.target),
              flush=True)
        if fam not in models_by_fam:
            print('  training %d models, family %s held out...'
                  % (len(seeds), fam), flush=True)
            models_by_fam[fam] = train_family(design, all_ship, seeds)
        n_host = host_comb_cells(design)
        search(design, models_by_fam[fam], n_host, args.target, out)
        json.dump(out, open(p, 'w'), indent=1, default=float)

    print('\n=== minimum host touch to reach AUC <= %.2f ===' % args.target)
    for d, r in out.items():
        if r['could_not_reach']:
            print('  %-16s could not reach within 8%%' % d)
        else:
            print('  %-16s %.3f%%  (%d of %d host cells);  camouflage AUC %s'
                  % (d, r['min_host_pct'], r['min_host_cells'], r['n_host'],
                     'n/a' if r['camouflage_auc'] is None
                     else '%.3f' % r['camouflage_auc']))
    print('-> %s' % p)


if __name__ == '__main__':
    main()
