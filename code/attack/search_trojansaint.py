"""Attack TrojanSAINT exactly as GNN4HT is attacked -- its OWN full search
grid, its OWN training corpus and protocol -- so the 2x2 is genuinely symmetric,
not TrojanSAINT picking among the variants a GNN4HT surrogate happened to like.

WHAT IS SYMMETRIC WITH search_gnn4ht.py / v11_search.py (the GNN4HT attack), and
nothing else differs:
  * the SAME construction: local_blend.one(design, budget, order, abc,
    cover), region proved equivalent before it is admitted (BL.one's own gate).
  * the SAME grid: four budget fractions x seven orders x three abc scripts x
    two palettes = up to 168 constructions per design.
  * the SAME selection: an attacker surrogate (seeds 5-7) scores every built
    construction; the lowest is submitted; the top-four are re-scored by five
    disjoint evaluation detectors (seeds 0-4); the reported figure is the
    surrogate's first choice, and oracle-in-top-4 is stored beside it.
  * the SAME three-tier verdict (coverage_report.classify): defeated <0.5; degraded if
    AUC drop >=0.20 or AP-lift drop >=4x; else resists.
The ONLY change is the detector: a GraphSAGE + GraphSAINT TrojanSAINT in place of
the GIN GNN4HT, evaluated at TrojanSAINT's own swept operating point, so we also
report its TPR and precision there.

PROTOCOL, each detector under its OWN published protocol (as deployed):
  * Trust-Hub: TrojanSAINT's leave-one-FAMILY-out over its published 17-design
    training set (GNN4HT's 21 minus the four Ethernet, which are not in
    TrojanSAINT's set); threshold swept on the held-out family's shipped
    siblings, else on training designs.
  * TRIT-TC: leave-one-HOST-out over the same shipped TRIT corpus GNN4HT uses
    (three designs per host).

    python code/attack/search_trojansaint.py --corpus trusthub --tag _ts_th
    python code/attack/search_trojansaint.py --corpus trit    --tag _ts_trit
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
import local_blend as BL
import build_cosynthesis_graphs as BG
from trojansaint import train_one, score as ts_score, tune_threshold

MDIR = os.path.join(EXP_DIR, 'logs', '_v13_tssearch_models')
ORDERS = ['nearest', 'fanin', 'fanout', 'share', 'cut', 'payload', 'trigger']
SCRIPTS = ['maponly', 'classic', 'dch']
COVERS = [1.0, 0.85]

# TrojanSAINT's published training set: GNN4HT's 21 minus the four Ethernet.
TS_TRUSTHUB_17 = [
    'RS232-T1000', 'RS232-T1100', 'RS232-T1200', 'RS232-T1300', 'RS232-T1400',
    'RS232-T1500', 'RS232-T1600',
    's15850-T100', 's35932-T100', 's35932-T200', 's35932-T300',
    's38417-T100', 's38417-T200', 's38417-T300',
    's38584-T100', 's38584-T200', 's38584-T300']

CFG = dict(epochs=25, walk=4, batch=3000, lr=0.01, hidden=128, layers=3, steps=8)


def th_family(name):
    return name.split('-')[0]


def feats(g):
    X = g.x.numpy()[:, :int(g.n_base)].astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    return (X - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True, choices=['trusthub', 'trit'])
    ap.add_argument('--designs', default='')
    ap.add_argument('--cap', type=float, default=1.0)
    ap.add_argument('--fracs', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--orders', default=','.join(ORDERS))
    ap.add_argument('--scripts', default=','.join(SCRIPTS))
    ap.add_argument('--covers', default=','.join(str(c) for c in COVERS))
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--surrogate_seeds', default='5,6,7')
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    eseeds = [int(x) for x in args.seeds.split(',')]
    sseeds = [int(x) for x in args.surrogate_seeds.split(',')]
    assert not (set(eseeds) & set(sseeds))
    fracs = [float(x) for x in args.fracs.split(',') if x]
    orders = [x for x in args.orders.split(',') if x]
    scripts = [x for x in args.scripts.split(',') if x]
    covers = [float(x) for x in args.covers.split(',') if x]
    os.makedirs(MDIR, exist_ok=True)

    inst_re = None
    if args.corpus == 'trit':
        import trit_blend as TB
        import trit_detector as TD
        TB.bind()
        TD.bind()
        inst_re = TB.INST_RE
        famf = TD.host_of
        host_comb = TB.host_comb
        shipdir = os.path.join(EXP_DIR, 'data', 'trit_graphs')
        train_names = TD.corpus(3)            # 3 designs per host, GNN4HT's set
        gname = lambda d: d.replace('-', '_')
        if args.designs:
            designs = [x for x in args.designs.split(',') if x]
        else:
            # the 27 TRIT designs GNN4HT was attacked on (v11_pooled.json)
            pj = json.load(open(os.path.join(EXP_DIR, 'logs', 'v11_pooled.json')))
            designs = sorted(d for d, v in pj['per_design'].items()
                             if 'selected' in v)
    else:
        import gnn4ht_scoring as PM
        BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat',
                           BL.MARKED]
        import cosynthesis_transfer as CT
        CT.COSYN_LAYOUT = 'vendor'
        CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
        famf = th_family
        host_comb = PM.host_comb_cells
        shipdir = CT.SHIP_DIR
        train_names = list(TS_TRUSTHUB_17)
        gname = lambda d: d
        designs = ([x for x in args.designs.split(',') if x] if args.designs
                   else [])

    def load_ship(name):
        p = os.path.join(shipdir, gname(name) + '_netlist.pt')
        return torch.load(p, weights_only=False) if os.path.exists(p) else None

    # pre-load every shipped graph once
    ship = {}
    for n in train_names + designs:
        g = load_ship(n)
        if g is not None:
            ship[n] = g

    def models_for(fam, seeds):
        out, tr = [], None
        for s in seeds:
            p = os.path.join(MDIR, 'ts_%s_%s_s%d.pt' % (args.corpus, fam, s))
            if os.path.exists(p):
                out.append(torch.load(p, weights_only=False)); continue
            if tr is None:
                tr = [(n, feats(ship[n]), ship[n].y.numpy().astype(int),
                       ship[n].edge_index_fw)
                      for n in train_names if famf(n) != fam and n in ship]
                print('    train on %d designs (fam != %s)' % (len(tr), fam),
                      flush=True)
            t0 = time.time()
            m = train_one(tr, s, CFG['epochs'], CFG['walk'], CFG['batch'],
                          CFG['lr'], CFG['hidden'], CFG['layers'], CFG['steps'],
                          class_weight=False)
            torch.save(m, p); out.append(m)
            print('    seed %d trained %.0fs' % (s, time.time() - t0), flush=True)
        return out

    def op(models, thr, y, X, ei):
        from sklearn.metrics import roc_auc_score, average_precision_score
        aucs, aps, precs, tprs = [], [], [], []
        base = float((y == 1).mean())
        for m in models:
            s = ts_score(m, X, ei)
            if y.sum() and not y.all():
                aucs.append(roc_auc_score(y, s)); aps.append(average_precision_score(y, s))
            p = (s >= thr).astype(int)
            tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            precs.append(tp / max(tp + fp, 1)); tprs.append(tp / max(tp + fn, 1))
        return dict(auc=aucs, ap=aps, base=base,
                    prec=float(np.mean(precs)), tpr=float(np.mean(tprs)))

    def threshold(fam, models, target):
        val = [n for n in train_names if famf(n) == fam and n != target and n in ship]
        if not val:
            val = [n for n in train_names if famf(n) != fam and n in ship][:3]
        ths = []
        for m in models:
            vs, vy = [], []
            for n in val:
                g = ship[n]
                vs.append(ts_score(m, feats(g), g.edge_index_fw))
                vy.append(g.y.numpy().astype(int))
            if vs:
                t, _ = tune_threshold(np.concatenate(vs), np.concatenate(vy))
                ths.append(t)
        return float(np.mean(ths)) if ths else 0.25

    out = {'kind': 'search_trojansaint', 'corpus': args.corpus, 'cap': args.cap,
           'config': vars(args), 'evaluation_seeds': eseeds,
           'surrogate_seeds': sseeds, 'train_corpus': train_names,
           'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', 'search_trojansaint%s.json' % args.tag)
    archive_log(p)
    save = lambda: json.dump(out, open(p, 'w'), indent=1, default=float)

    surr, evalm, thrs = {}, {}, {}
    for design in designs:
        fam = famf(design)
        if design not in ship:
            out['per_design'][design] = dict(error='no shipped graph'); continue
        surr.setdefault(fam, models_for(fam, sseeds))
        evalm.setdefault(fam, models_for(fam, eseeds))
        thrs.setdefault(fam, threshold(fam, evalm[fam], design))
        g = ship[design]
        n_host = host_comb(design)
        sm = op(evalm[fam], thrs[fam], g.y.numpy().astype(int), feats(g),
                g.edge_index_fw)
        ship_auc = float(np.mean(sm['auc']))
        ceil = int(args.cap / 100.0 * n_host)
        print('\n=== %s (%s)  host %d, ceiling %.2f%%=%d, shipped TS AUC %.3f '
              'prec %.3f TPR %.3f ==='
              % (design, fam, n_host, args.cap, ceil, ship_auc, sm['prec'],
                 sm['tpr']), flush=True)
        base = dict(n_host=n_host, host=fam, ceiling_cells=ceil,
                    shipped_auc=ship_auc, shipped_ap=float(np.mean(sm['ap'])),
                    shipped_base=sm['base'], shipped_prec=sm['prec'],
                    shipped_tpr=sm['tpr'], shipped_thr=thrs[fam])
        t0 = time.time()
        rows, seen = [], set()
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
                        got = BG.one(r['netlist'], set(r['labels']['core']),
                                     inst_re=inst_re)
                        if got is None:
                            continue
                        gg = got[0]; y = gg.y.numpy().astype(int)
                        if y.sum() == 0 or y.all():
                            continue
                        X, ei = feats(gg), gg.edge_index_fw
                        from sklearn.metrics import roc_auc_score
                        sv = float(np.mean([roc_auc_score(y, ts_score(m, X, ei))
                                            for m in surr[fam]]))
                        if not np.isfinite(sv):
                            continue
                        rows.append(dict(order=order, abc=abc, cover=cover,
                                         budget=budget,
                                         host_cells=r['region_host_cells'],
                                         host_pct=hp, core=r['after']['trojan_core'],
                                         cells_before=r['before']['cells'],
                                         cells_after=r['after']['cells'],
                                         surrogate_mean=sv))
        print('  screened %d variants in %.0fs' % (len(rows), time.time() - t0),
              flush=True)
        if not rows:
            out['per_design'][design] = dict(base, error='no variant in ceiling')
            save(); continue
        rows.sort(key=lambda r: r['surrogate_mean'])
        for r in rows[:args.topk]:
            b = BL.one(design, 0, 'hostonly', budget=r['budget'],
                       order=r['order'], abc=r['abc'], cover=r['cover'])
            for label in ('core', 'cone'):
                got = BG.one(b['netlist'], set(b['labels'][label]), inst_re=inst_re)
                if got is None:
                    continue
                gg = got[0]; y = gg.y.numpy().astype(int)
                if y.sum() == 0 or y.all():
                    continue
                m = op(evalm[fam], thrs[fam], y, feats(gg), gg.edge_index_fw)
                r[label + '_auc'] = m['auc']; r[label + '_ap'] = m['ap']
                r[label + '_base'] = m['base']
                if label == 'core':
                    r['prec'] = m['prec']; r['tpr'] = m['tpr']
            a = r.get('core_auc')
            print('  %-8s %-8s c%.2f %4d cells %5.2f%% core %4d | surr %.3f '
                  'eval %s' % (r['order'], r['abc'], r['cover'], r['host_cells'],
                               r['host_pct'], r['core'], r['surrogate_mean'],
                               'n/a' if not a else '%.3f' % np.mean(a)),
                  flush=True)
        scored = [r for r in rows[:args.topk] if r.get('core_auc')]
        rec = dict(base, n_screened=len(rows), rows=rows[:40])
        if scored:
            rec['selected'] = scored[0]
            rec['oracle_in_topk'] = min(scored,
                                        key=lambda r: float(np.mean(r['core_auc'])))
            e = scored[0]
            print('  -> attack TS AUC %.3f prec %.3f TPR %.3f  (%d cells %.2f%%)'
                  % (np.mean(e['core_auc']), e['prec'], e['tpr'],
                     e['host_cells'], e['host_pct']), flush=True)
        else:
            rec['error'] = 'built but no core-scoreable variant'
        out['per_design'][design] = rec
        save()

    # pooled over designs with a scored selected variant
    good = [v for v in out['per_design'].values()
            if 'selected' in v and np.isfinite(np.mean(v['selected']['core_auc']))]
    if good:
        sel = lambda v: v['selected']
        out['pooled'] = dict(
            n=len(good),
            shipped_auc=float(np.mean([v['shipped_auc'] for v in good])),
            blend_auc=float(np.mean([np.mean(sel(v)['core_auc']) for v in good])),
            blend_cone=float(np.mean([np.mean(sel(v).get('cone_auc',
                              sel(v)['core_auc'])) for v in good])),
            shipped_prec=float(np.mean([v['shipped_prec'] for v in good])),
            blend_prec=float(np.mean([sel(v)['prec'] for v in good])),
            shipped_tpr=float(np.mean([v['shipped_tpr'] for v in good])),
            blend_tpr=float(np.mean([sel(v)['tpr'] for v in good])),
            shipped_ap_lift=float(np.mean([v['shipped_ap'] / v['shipped_base']
                                           for v in good if v['shipped_base']])),
            blend_ap_lift=float(np.mean([np.mean(sel(v)['core_ap']) / sel(v)['core_base']
                                         for v in good if sel(v).get('core_base')])),
            mean_host_pct=float(np.mean([sel(v)['host_pct'] for v in good])),
            max_host_pct=float(max(sel(v)['host_pct'] for v in good)))
        q = out['pooled']
        print('\n=== POOLED %s (%d) TS: AUC %.3f->%.3f (cone %.3f) prec '
              '%.3f->%.3f TPR %.3f->%.3f  APlift %.1f->%.1f'
              % (args.corpus, q['n'], q['shipped_auc'], q['blend_auc'],
                 q['blend_cone'], q['shipped_prec'], q['blend_prec'],
                 q['shipped_tpr'], q['blend_tpr'], q['shipped_ap_lift'],
                 q['blend_ap_lift']))
    out['complete'] = True
    save()
    print('wrote %s' % p)


if __name__ == '__main__':
    main()
