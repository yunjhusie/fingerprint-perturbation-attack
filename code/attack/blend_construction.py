"""The local blend under a HARD cap on host disturbance.

An earlier version measured the blend by RADIUS. A radius is not a cost: one hop is 32% of a
144-cell RS232 host and 1.2% of s38417. The earlier radius-based headline (pooled AUC 0.429) was
taken at radius 2, which costs 46% of the host on average -- more than a
"do not touch the host" constraint can absorb. This script re-poses the attack
as a CONSTRAINED one: the attacker may re-map the Trojan plus at most `cap`
percent of the host's combinational cells, and nothing else in the design may
change. Everything below that cap is measured; nothing above it is reported as
an attack.

PROTOCOL (identical to the 2x2 and to verify_blend_headline, deliberately):
  * detector    GNN4HT at its published hyper-parameters (2 layers, 95 units,
                lr 0.001, dropout 0.1, 100 epochs), trained on the fifteen
                scored shipped designs with the target's FAMILY held out.
  * seeds       K independently seeded detectors per family; every number is
                reported as a mean with its seed range, because a blended
                design keeps only a handful of core-labeled cells and a
                single-seed per-design AUC swings by half a unit.
  * baseline    the SAME models scoring the SAME design's shipped netlist, so
                "before" and "after" differ only in the attack.
  * labels      core (conservative) and cone (over-labeling), both reported.

The budget grid is relative to each host, so "5%" means the same thing on a
144-cell host and a 5198-cell one. Budgets that collide after rounding are
de-duplicated. Models are cached on disk so a re-run costs only the blends.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
import cosynthesis_transfer as CT
import local_blend as BL
import build_cosynthesis_graphs as BG
import gnn4ht_scoring as PM
from gnn4ht import train, GIN4HT

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v9_models')


def scored_corpus():
    """The fifteen designs the 2x2 scored: present in both representations,
    Ethernet excluded."""
    def names_in(d):
        return {f[:-len('_netlist.pt')] for f in os.listdir(d)
                if f.endswith('.pt')}
    cosyn = os.path.join(EXP_DIR, 'data', 'cosyn_hostlib_graphs')
    return sorted((names_in(CT.SHIP_DIR) & names_in(cosyn))
                  - {n for n in names_in(CT.SHIP_DIR)
                     if n.startswith('EthernetMAC10GE')})


def models_for_family(fam, all_ship, seeds, in_dim):
    """K models trained on every shipped design outside `fam`, cached to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    out = []
    tr = None
    for s in seeds:
        p = os.path.join(MODEL_DIR, 'gnn4ht_%s_s%d.pt' % (fam, s))
        if os.path.exists(p):
            m = GIN4HT(in_dim, PM.UNITS, PM.LAYERS, 0, 0.1)
            m.load_state_dict(torch.load(p, weights_only=True))
            m.eval()
        else:
            if tr is None:
                tr = [d for d in all_ship if PM.family(d['name']) != fam]
                print('    training on %d designs' % len(tr), flush=True)
            t0 = time.time()
            m = train(tr, PM.UNITS, PM.LAYERS, PM.POSW, PM.LR, PM.MAXEP,
                      PM.PAT, s)
            torch.save(m.state_dict(), p)
            print('    seed %d trained in %.0fs' % (s, time.time() - t0),
                  flush=True)
        out.append(m)
    return out


def score(models, feat):
    """Per-seed (auc, ap, base) for one feature block."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = feat['y']
    base = float((y == 1).mean())
    if y.sum() == 0 or y.all():
        return [dict(auc=float('nan'), ap=float('nan'), base=base)] * len(models)
    rows = []
    for m in models:
        with torch.no_grad():
            s = torch.softmax(m(feat['x'], feat['ei']), 1)[:, 1].numpy()
        rows.append(dict(auc=float(roc_auc_score(y, s)),
                         ap=float(average_precision_score(y, s)), base=base))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', default='')
    ap.add_argument('--grid', default='0,0.25,0.5,1,1.5,2,3,4,5',
                    help='host-disturbance budgets in PERCENT of the host '
                         'combinational cells; 0 is host-preserving camouflage')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--abc', default='maponly',
                    help='ABC script inside the region: maponly (== the '
                         'co-synthesis mapper) or classic (full optimization)')
    ap.add_argument('--order', default='nearest',
                    help='which host cells the budget buys: nearest (BFS), '
                         'fanin, fanout, or share')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(',')]
    grid = [float(x) for x in args.grid.split(',') if x != '']

    ship_names = scored_corpus()
    print('shipped training corpus: %d designs' % len(ship_names), flush=True)
    all_ship = CT.load_gnn4ht('shipped', ship_names, PM.BCK)
    by_name = {d['name']: d for d in all_ship}
    in_dim = all_ship[0]['X'].shape[1]

    designs = [x for x in args.designs.split(',') if x] or list(ship_names)
    out = dict(config=vars(args), corpus=ship_names, seeds=seeds,
               per_design={}, complete=False)
    p = os.path.join(EXP_DIR, 'logs', 'blend_construction%s.json' % args.tag)
    archive_log(p)

    fam_models = {}
    for design in designs:
        fam = PM.family(design)
        print('\n=== %s ===' % design, flush=True)
        if fam not in fam_models:
            fam_models[fam] = models_for_family(fam, all_ship, seeds, in_dim)
        models = fam_models[fam]

        rec = dict(design=design, rows=[])
        if design in by_name:
            b = score(models, dict(y=by_name[design]['y'],
                                   x=by_name[design]['x'],
                                   ei=by_name[design]['ei']))
            rec['shipped'] = dict(auc=[r['auc'] for r in b],
                                  ap=[r['ap'] for r in b], base=b[0]['base'])
            print('  shipped baseline AUC %.3f  [%.3f, %.3f]'
                  % (np.mean(rec['shipped']['auc']),
                     np.min(rec['shipped']['auc']),
                     np.max(rec['shipped']['auc'])), flush=True)

        n_host = PM.host_comb_cells(design)
        rec['n_host'] = n_host
        print('  host comb cells: %d   (5%% = %d cells)'
              % (n_host, int(0.05 * n_host)), flush=True)
        print('  %6s %6s %7s  %-24s %-24s'
              % ('host%', 'cells', 'L1', 'core AUC', 'cone AUC'), flush=True)
        seen = set()
        for pct in grid:
            budget = int(round(pct / 100.0 * n_host))
            if budget in seen:
                continue
            seen.add(budget)
            r = BL.one(design, 0, 'hostonly', budget=budget, abc=args.abc,
                       order=args.order)
            if 'error' in r:
                rec['rows'].append(dict(pct=pct, budget=budget,
                                        error=r['error'][:80]))
                print('  %5.2f%% %6d   ERROR %s'
                      % (pct, budget, r['error'][:50]), flush=True)
                continue
            row = dict(pct=pct, budget=budget,
                       host_cells=r['region_host_cells'],
                       host_pct=100.0 * r['host_diff_frac'],
                       l1_before=r['l1_before'], l1_after=r['l1_after'],
                       n_core=r['after']['trojan_core'],
                       n_cone=r['after']['trojan_cone'])
            for label in ('core', 'cone'):
                got = BG.one(r['netlist'], set(r['labels'][label]))
                if got is None:
                    row[label] = None
                    continue
                feat = PM.feat_from_graph(got[0], 'co-synthesized',
                                          '%s_v9b%d' % (design, budget))
                rows = score(models, feat)
                row[label] = dict(auc=[x['auc'] for x in rows],
                                  ap=[x['ap'] for x in rows],
                                  base=rows[0]['base'], pos=int(got[2]))
            rec['rows'].append(row)

            def fmt(k):
                d = row.get(k)
                if not d:
                    return '%-24s' % 'n/a'
                a = np.array(d['auc'], dtype=float)
                return '%.3f [%.2f,%.2f] n=%-4d' % (np.nanmean(a), np.nanmin(a),
                                                    np.nanmax(a), d['pos'])
            print('  %5.2f%% %6d %7.3f  %-24s %-24s'
                  % (row['host_pct'], row['host_cells'], row['l1_after'],
                     fmt('core'), fmt('cone')), flush=True)
        out['per_design'][design] = rec
        json.dump(out, open(p, 'w'), indent=1, default=float)

    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('\n-> %s' % p)


if __name__ == '__main__':
    main()
