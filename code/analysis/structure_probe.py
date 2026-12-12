"""v10: choose the blend so that BOTH kinds of detector lose, not just one.

v9 established that tuning a blend against one detector architecture can make it
WORSE against another: the variant chosen with a GNN4HT-like surrogate left
TrojanSAINT at ROC AUC 0.814, where the untuned recipe left it at 0.567. The
cause is that the two detectors read different channels -- GNN4HT is
cell-type-heavy, TrojanSAINT structure-heavy (the ablations put cell type's
cross-representation transfer at 1.40x against structure's 9.37x).

The fix is to give the attacker two surrogates that read the two channels and to
select for the WORSE of them:

  surrogate A   the published node block (eighteen functional groups, two
                degrees, two centralities) -- a cell-type-reading detector;
  surrogate B   the same architecture on the FOUR structural columns only -- a
                structure-reading detector, which is what TrojanSAINT is.

Both are trained with seeds disjoint from every evaluation seed, so the attacker
still never sees a defender's model. The variant kept is the one minimising
max(A, B): an attacker who does not know which detector will run should not
optimise for the average, they should optimise for the worst case.

The ceiling on host disturbance is never exceeded.

Writes logs/v10_dual<tag>.json.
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
from node_features import centralities
import cosynthesis_transfer as CT
import local_blend as BL
import build_cosynthesis_graphs as BG
import gnn4ht_scoring as PM
import blend_construction as V9
from gnn4ht import train, GIN4HT

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v10_models')


def two_views(g, rep, name):
    """Both feature views of one graph, sharing the expensive centrality pass.

    full      eighteen functional groups + two degrees + two centralities
    struct    the four structural columns only (the complement of the type
              block), which is the view a structure-reading detector has.
    """
    y = g.y.numpy().astype(int)
    ei = g.edge_index_fw
    ind, outd = CT.degrees(ei, len(y))
    cent = centralities(dict(rep=rep, name=name, y=y, ei=ei.numpy()), PM.BCK)
    blocks = dict(full=[CT.type18(g, rep), ind[:, None], outd[:, None], cent],
                  struct=[ind[:, None], outd[:, None], cent])
    u = torch.cat([ei, ei.flip(0)], 1)
    out = {}
    for k, bl in blocks.items():
        M = np.concatenate(bl, 1)
        mu, sd = M.mean(0), M.std(0)
        sd[sd < 1e-9] = 1.0
        M = (M - mu) / sd
        out[k] = dict(name=name, y=y, X=M,
                      x=torch.tensor(M, dtype=torch.float), ei=u)
    return out


def models_for(fam, graphs, seeds, in_dim, kind):
    os.makedirs(MODEL_DIR, exist_ok=True)
    out, tr = [], None
    for s in seeds:
        p = os.path.join(MODEL_DIR, 'gnn4ht_%s_%s_s%d.pt' % (kind, fam, s))
        if os.path.exists(p):
            m = GIN4HT(in_dim, PM.UNITS, PM.LAYERS, 0, 0.1)
            m.load_state_dict(torch.load(p, weights_only=True))
            m.eval()
        else:
            if tr is None:
                tr = [d for d in graphs if PM.family(d['name']) != fam]
                print('    [%s/%s] training on %d designs'
                      % (kind, fam, len(tr)), flush=True)
            t0 = time.time()
            m = train(tr, PM.UNITS, PM.LAYERS, PM.POSW, PM.LR, PM.MAXEP,
                      PM.PAT, s)
            torch.save(m.state_dict(), p)
            print('    [%s/%s] seed %d in %.0fs'
                  % (kind, fam, s, time.time() - t0), flush=True)
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs',
                    default='s15850-T100,s35932-T100,s35932-T200,'
                            's38417-T100,s38584-T100')
    ap.add_argument('--cap', type=float, default=1.0)
    ap.add_argument('--fracs', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--orders',
                    default='nearest,fanin,fanout,share,cut,payload,trigger,mix')
    ap.add_argument('--scripts', default='maponly,classic,dch')
    ap.add_argument('--covers', default='1.0,0.85')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--surrogate_seeds', default='5,6,7')
    ap.add_argument('--topk', type=int, default=3)
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    eseeds = [int(x) for x in args.seeds.split(',')]
    sseeds = [int(x) for x in args.surrogate_seeds.split(',')]
    assert not (set(eseeds) & set(sseeds))
    fracs = [float(x) for x in args.fracs.split(',') if x]
    orders = [x for x in args.orders.split(',') if x]
    scripts = [x for x in args.scripts.split(',') if x]
    covers = [float(x) for x in args.covers.split(',') if x]

    names = V9.scored_corpus()
    ship_full = CT.load_gnn4ht('shipped', names, PM.BCK)
    ship_str = CT.load_gnn4ht('shipped', names, PM.BCK, drop_type=True)
    by_full = {d['name']: d for d in ship_full}
    by_str = {d['name']: d for d in ship_str}
    dim_full = ship_full[0]['X'].shape[1]
    dim_str = ship_str[0]['X'].shape[1]
    print('input widths: full %d, structure-only %d' % (dim_full, dim_str))

    out = {'cap': args.cap, 'config': vars(args), 'evaluation_seeds': eseeds,
           'surrogate_seeds': sseeds, 'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', 'v10_dual%s.json' % args.tag)
    archive_log(p)

    sA, sB, ev = {}, {}, {}
    for design in [x for x in args.designs.split(',') if x]:
        fam = PM.family(design)
        if fam not in sA:
            sA[fam] = models_for(fam, ship_full, sseeds, dim_full, 'full')
            sB[fam] = models_for(fam, ship_str, sseeds, dim_str, 'struct')
            ev[fam] = V9.models_for_family(fam, ship_full, eseeds, dim_full)
        n_host = PM.host_comb_cells(design)
        ship = float(np.mean([r['auc'] for r in V9.score(
            ev[fam], dict(y=by_full[design]['y'], x=by_full[design]['x'],
                          ei=by_full[design]['ei']))]))
        ship_b = float(np.mean([r['auc'] for r in V9.score(
            sB[fam], dict(y=by_str[design]['y'], x=by_str[design]['x'],
                          ei=by_str[design]['ei']))]))
        print('\n=== %s   host %d, ceiling %.2f%% = %d cells | shipped: '
              'type-reading %.3f, structure-reading %.3f ==='
              % (design, n_host, args.cap, int(args.cap / 100 * n_host),
                 ship, ship_b), flush=True)

        t0, rows, seen = time.time(), [], set()
        for frac in fracs:
            budget = int(frac * args.cap / 100.0 * n_host)
            if budget <= 0 or budget in seen:
                continue
            seen.add(budget)
            for order in orders:
                for abc in scripts:
                    for cover in covers:
                        r = BL.one(design, 0, 'hostonly', budget=budget,
                                   order=order, abc=abc, cover=cover)
                        if 'error' in r:
                            continue
                        hp = 100 * r['host_diff_frac']
                        if hp > args.cap + 1e-9:
                            continue
                        got = BG.one(r['netlist'], set(r['labels']['core']))
                        if got is None:
                            continue
                        tag = '%s_%s_%s_%d_%d' % (design, order, abc, budget,
                                                  round(100 * cover))
                        v = two_views(got[0], 'co-synthesized', tag)
                        a = [x['auc'] for x in V9.score(sA[fam], v['full'])]
                        b = [x['auc'] for x in V9.score(sB[fam], v['struct'])]
                        rows.append(dict(
                            order=order, abc=abc, cover=cover, budget=budget,
                            host_cells=r['region_host_cells'], host_pct=hp,
                            core=r['after']['trojan_core'],
                            surrA=float(np.nanmean(a)),
                            surrB=float(np.nanmean(b)),
                            worst=float(max(np.nanmean(a), np.nanmean(b)))))
        print('  screened %d variants in %.0fs' % (len(rows), time.time() - t0),
              flush=True)
        if not rows:
            out['per_design'][design] = dict(n_host=n_host, shipped=ship,
                                             error='no variant built')
            continue

        rows.sort(key=lambda r: r['worst'])
        print('  %-8s %-8s %5s %6s %6s | %6s %6s %6s | %s'
              % ('order', 'script', 'cover', 'cells', 'host%', 'surrA',
                 'surrB', 'worst', 'evaluation (type-reading)'), flush=True)
        for r in rows[:args.topk]:
            b = BL.one(design, 0, 'hostonly', budget=r['budget'],
                       order=r['order'], abc=r['abc'], cover=r['cover'])
            for label in ('core', 'cone'):
                got = BG.one(b['netlist'], set(b['labels'][label]))
                if got is None:
                    continue
                v = two_views(got[0], 'co-synthesized',
                              '%s_ev_%s' % (design, label))
                sc = V9.score(ev[fam], v['full'])
                r[label + '_auc'] = [x['auc'] for x in sc]
                r[label + '_ap'] = [x['ap'] for x in sc]
                r[label + '_base'] = sc[0]['base']
            a = r.get('core_auc')
            print('  %-8s %-8s %5.2f %6d %5.2f%% | %6.3f %6.3f %6.3f | %s'
                  % (r['order'], r['abc'], r['cover'], r['host_cells'],
                     r['host_pct'], r['surrA'], r['surrB'], r['worst'],
                     'n/a' if not a else '%.3f [%.2f,%.2f]'
                     % (np.mean(a), np.min(a), np.max(a))), flush=True)
        scored = [r for r in rows[:args.topk] if r.get('core_auc')]
        rec = dict(n_host=n_host, shipped=ship, shipped_struct=ship_b,
                   n_screened=len(rows), rows=rows[:40])
        if scored:
            rec['selected'] = scored[0]
            e = scored[0]['core_auc']
            print('  -> %s/%s cover %.2f at %.2f%% (%d cells): '
                  'evaluation AUC %.3f [%.2f,%.2f]  (surrA %.3f, surrB %.3f)'
                  % (scored[0]['order'], scored[0]['abc'], scored[0]['cover'],
                     scored[0]['host_pct'], scored[0]['host_cells'],
                     np.mean(e), np.min(e), np.max(e), scored[0]['surrA'],
                     scored[0]['surrB']), flush=True)
        out['per_design'][design] = rec
        json.dump(out, open(p, 'w'), indent=1, default=float)

    good = {k: v for k, v in out['per_design'].items() if 'selected' in v}
    if good:
        ns = len(eseeds)
        per = [float(np.mean([v['selected']['core_auc'][i]
                              for v in good.values()])) for i in range(ns)]
        out['pooled'] = dict(
            n=len(good),
            shipped=float(np.mean([v['shipped'] for v in good.values()])),
            shipped_struct=float(np.mean([v['shipped_struct']
                                          for v in good.values()])),
            attack=float(np.mean(per)), attack_min=float(np.min(per)),
            attack_max=float(np.max(per)),
            surrB=float(np.mean([v['selected']['surrB']
                                 for v in good.values()])),
            mean_cells=float(np.mean([v['selected']['host_cells']
                                      for v in good.values()])),
            mean_host_pct=float(np.mean([v['selected']['host_pct']
                                         for v in good.values()])),
            max_host_pct=float(np.max([v['selected']['host_pct']
                                       for v in good.values()])))
        q = out['pooled']
        print('\nPOOLED (%d designs, ceiling %.2f%%)' % (q['n'], args.cap))
        print('  shipped: type-reading %.3f, structure-reading %.3f'
              % (q['shipped'], q['shipped_struct']))
        print('  attack : type-reading %.3f [%.3f, %.3f], '
              'structure-surrogate %.3f'
              % (q['attack'], q['attack_min'], q['attack_max'], q['surrB']))
        print('  patch  : mean %.0f cells (%.2f%%), worst %.2f%%'
              % (q['mean_cells'], q['mean_host_pct'], q['max_host_pct']))
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('-> %s' % p)


if __name__ == '__main__':
    main()
