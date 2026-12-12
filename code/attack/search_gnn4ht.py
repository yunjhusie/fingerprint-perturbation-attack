"""The one-percent blend over the WHOLE Trust-Hub corpus both detectors train on.

An earlier stage attacked five Trust-Hub designs of one circuit origin. This stage attacks every
Trust-Hub design GNN4HT and TrojanSAINT are trained on, excluding only designs
that a pre-registered, attack-independent rule removes:

  * ring-oscillator Trojans (s35932-T300, s38417-T300): logic-preserving
    synthesis deletes them, so there is no Trojan cell to score.
  * s38584-T300: its Trojan trigger does not reach its payload in the shipped
    netlist, so it cannot be scored either.
  * a design whose SHIPPED baseline (same five models, no attack) is below
    --min_shipped: the detector does not work on it before anything is done.
  * RS232 hosts (144-146 cells): 1% buys one cell. Reported in a SEPARATE
    small-host row at a 5% ceiling, never folded into the 1%
    headline.

WHAT DIFFERS FROM v11_trusthub_search.py, and nothing else does:
  * the training corpus is the GNN4HT published set MINUS the four Ethernet
    designs (17 designs: RS232-T1000..T1600, s15850, s35932x3, s38417x3,
    s38584x3), so the evaluation detectors are trained on the designs the
    published detector uses, target family held out. Ethernet is left out of
    TRAINING only (its 102k-node graphs make every epoch minutes long, and it
    is held out anyway whenever it is the target); it is still an attack TARGET.
  * a separate model cache, because the corpus differs from the earlier one
    and the cache is keyed by family.

Everything else -- the 168-construction grid, seven orders, three scripts, two
palettes, surrogate seeds 5-7 vs evaluation seeds 0-4, core/cone labeling, the
equivalence gate, the min_shipped rule -- is the earlier stage's code, imported unchanged.

Writes logs/search_gnn4ht<tag>.json; merge with coverage_report.py (or pool_and_verdict.py).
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
import cosynthesis_transfer as CT
import local_blend as BL
import build_cosynthesis_graphs as BG
import gnn4ht_scoring as PM
import blend_construction as V9

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
# a SEPARATE cache: this stage trains on a different (larger) corpus than the earlier one, and
# models_for_family keys the cache by family only, so sharing it would load a
# model trained on the wrong corpus. (D7 lesson: never silently reuse.)
V9.MODEL_DIR = os.path.join(EXP_DIR, 'logs', '_v12_models')

ORDERS = ['nearest', 'fanin', 'fanout', 'share', 'cut', 'payload', 'trigger']
SCRIPTS = ['maponly', 'classic', 'dch']
COVERS = [1.0, 0.85]

# GNN4HT's published 21 minus the four Ethernet designs.
TRAIN_CORPUS = [
    'RS232-T1000', 'RS232-T1100', 'RS232-T1200', 'RS232-T1300', 'RS232-T1400',
    'RS232-T1500', 'RS232-T1600',
    's15850-T100', 's35932-T100', 's35932-T200', 's35932-T300',
    's38417-T100', 's38417-T200', 's38417-T300',
    's38584-T100', 's38584-T200', 's38584-T300']

# the 1% main-pool targets: every ISCAS-89 design that is not a ring oscillator,
# not baseline-too-low and not the broken-trigger T300, plus the four Ethernet
# designs (a third circuit origin), gated on equivalence downstream.
MAIN = ('s15850-T100,s35932-T100,s35932-T200,s38417-T100,s38417-T200,'
        's38584-T100,'
        'EthernetMAC10GE-T700,EthernetMAC10GE-T710,'
        'EthernetMAC10GE-T720,EthernetMAC10GE-T730')

# the small hosts, reported in their own 5% row.
SMALL = ('RS232-T1000,RS232-T1100,RS232-T1200,RS232-T1300,RS232-T1400,'
         'RS232-T1500,RS232-T1600')


def origin_of(design):
    if design.startswith('Ethernet'):
        return 'xgemac'
    if design.startswith('RS232'):
        return 'uart'
    return 'iscas89'


def models_for_design(design, all_ship, seeds, in_dim):
    """LOOCV: K models trained on every shipped design EXCEPT this one, cached.

    This is GNN4HT's own published protocol (leave-one-design-out). It differs
    from models_for_family only in what is held out: a single design, so a
    design's same-host siblings ARE in training. Under it the detector reaches
    its published strength on every design -- including RS232, on which the
    stricter leave-one-family-out protocol (used for the fingerprint and 2x2)
    leaves it unable to generalize from the s-series. The attack is evaluated
    against the detector as it is actually deployed, which is this protocol.

    A separate cache namespace (gnn4ht_D<design>_s<seed>) so it never collides
    with the family-out models.
    """
    import time
    os.makedirs(V9.MODEL_DIR, exist_ok=True)
    out, tr = [], None
    for s in seeds:
        p = os.path.join(V9.MODEL_DIR, 'gnn4ht_D%s_s%d.pt' % (design, s))
        if os.path.exists(p):
            m = V9.GIN4HT(in_dim, PM.UNITS, PM.LAYERS, 0, 0.1)
            m.load_state_dict(torch.load(p, weights_only=True))
            m.eval()
        else:
            if tr is None:
                tr = [d for d in all_ship if d['name'] != design]
                print('    LOOCV: training on %d designs (all but %s)'
                      % (len(tr), design), flush=True)
            t0 = time.time()
            m = V9.train(tr, PM.UNITS, PM.LAYERS, PM.POSW, PM.LR, PM.MAXEP,
                         PM.PAT, s)
            torch.save(m.state_dict(), p)
            print('    seed %d trained in %.0fs' % (s, time.time() - t0),
                  flush=True)
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', default=MAIN)
    ap.add_argument('--cap', type=float, default=1.0)
    ap.add_argument('--fracs', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--orders', default=','.join(ORDERS))
    ap.add_argument('--scripts', default=','.join(SCRIPTS))
    ap.add_argument('--covers', default=','.join(str(c) for c in COVERS))
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--surrogate_seeds', default='5,6,7')
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--min_shipped', type=float, default=0.6)
    ap.add_argument('--protocol', default='family', choices=['family', 'design'],
                    help="'family' (leave-one-host-family-out, the strict "
                         "protocol of the fingerprint/2x2) or 'design' "
                         "(leave-one-design-out = GNN4HT's own published LOOCV, "
                         "under which the detector reaches its published "
                         "strength on every design)")
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    eseeds = [int(x) for x in args.seeds.split(',')]
    sseeds = [int(x) for x in args.surrogate_seeds.split(',')]
    assert not (set(eseeds) & set(sseeds)), 'seeds must be disjoint'
    fracs = [float(x) for x in args.fracs.split(',') if x]
    orders = [x for x in args.orders.split(',') if x]
    scripts = [x for x in args.scripts.split(',') if x]
    covers = [float(x) for x in args.covers.split(',') if x]

    # flattened copies first (Ethernet, s38584-T200 are hierarchical), then the
    # originals for everything already flat.
    BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat',
                       BL.MARKED]

    ship_names = list(TRAIN_CORPUS)
    all_ship = CT.load_gnn4ht('shipped', ship_names, PM.BCK)
    by_name = {d['name']: d for d in all_ship}
    in_dim = all_ship[0]['X'].shape[1]
    print('training corpus: %d shipped designs (GNN4HT 21 minus Ethernet)'
          % len(ship_names), flush=True)

    designs = [x for x in args.designs.split(',') if x]
    # targets outside the training corpus (Ethernet) are loaded for SCORING
    # only; no leakage, because models_for_family holds out the target family.
    extra = [n for n in dict.fromkeys(designs) if n not in by_name]
    if extra:
        print('loading %d target graphs not in training: %s'
              % (len(extra), ', '.join(extra)), flush=True)
        for d in CT.load_gnn4ht('shipped', extra, PM.BCK):
            by_name[d['name']] = d

    out = {'kind': 'search_gnn4ht', 'cap': args.cap, 'config': vars(args),
           'evaluation_seeds': eseeds, 'surrogate_seeds': sseeds,
           'train_corpus': ship_names, 'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', 'search_gnn4ht%s.json' % args.tag)
    archive_log(p)

    def save():
        json.dump(out, open(p, 'w'), indent=1, default=float)

    surr, evalm = {}, {}
    for design in designs:
        fam = PM.family(design)
        if design not in by_name:
            out['per_design'][design] = dict(error='no shipped graph')
            print('\n=== %s  SKIPPED: no shipped graph ===' % design, flush=True)
            continue
        # 'family' holds out the whole host family; 'design' (LOOCV) holds out
        # only this design, keyed per design so siblings stay in training.
        key = fam if args.protocol == 'family' else design
        if args.protocol == 'family':
            surr.setdefault(key, V9.models_for_family(fam, all_ship, sseeds, in_dim))
            evalm.setdefault(key, V9.models_for_family(fam, all_ship, eseeds, in_dim))
        else:
            surr.setdefault(key, models_for_design(design, all_ship, sseeds, in_dim))
            evalm.setdefault(key, models_for_design(design, all_ship, eseeds, in_dim))

        n_host = PM.host_comb_cells(design)
        d = by_name[design]
        base_rows = V9.score(evalm[key], dict(y=d['y'], x=d['x'], ei=d['ei']))
        ship = float(np.mean([r['auc'] for r in base_rows]))
        ceiling_cells = int(args.cap / 100.0 * n_host)
        print('\n=== %s (%s)  host %d cells, ceiling %.2f%% = %d cells, '
              'shipped AUC %.3f ==='
              % (design, origin_of(design), n_host, args.cap, ceiling_cells,
                 ship), flush=True)
        base = dict(n_host=n_host, shipped=ship, origin=origin_of(design),
                    host=fam, ceiling_cells=ceiling_cells,
                    shipped_ap=float(np.mean([x['ap'] for x in base_rows])),
                    shipped_base=base_rows[0]['base'])
        if ship < args.min_shipped:
            out['per_design'][design] = dict(
                base, error='baseline_too_low: shipped AUC %.3f < %.2f'
                            % (ship, args.min_shipped))
            print('  SKIPPED: detector does not work before any attack',
                  flush=True)
            save()
            continue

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
                        got = BG.one(r['netlist'], set(r['labels']['core']))
                        if got is None:
                            continue
                        feat = PM.feat_from_graph(
                            got[0], 'co-synthesized',
                            '%s_%s_%s_%d_%d' % (design, order, abc, budget,
                                                round(100 * cover)))
                        sc = V9.score(surr[key], feat)
                        if not np.isfinite(np.mean([x['auc'] for x in sc])):
                            continue
                        rows.append(dict(
                            order=order, abc=abc, cover=cover, budget=budget,
                            host_cells=r['region_host_cells'], host_pct=hp,
                            l1=r['l1_after'], core=r['after']['trojan_core'],
                            cells_before=r['before']['cells'],
                            cells_after=r['after']['cells'],
                            mapped_cells=r['label']['mapped_cells'],
                            shared=r['label']['shared'],
                            surrogate=[x['auc'] for x in sc],
                            surrogate_mean=float(np.mean(
                                [x['auc'] for x in sc]))))
        print('  screened %d variants in %.0fs' % (len(rows), time.time() - t0),
              flush=True)
        if not rows:
            out['per_design'][design] = dict(
                base, error='no variant built inside the ceiling')
            save()
            continue

        rows.sort(key=lambda r: r['surrogate_mean'])
        for r in rows[:args.topk]:
            b = BL.one(design, 0, 'hostonly', budget=r['budget'],
                       order=r['order'], abc=r['abc'], cover=r['cover'])
            for label in ('core', 'cone'):
                got = BG.one(b['netlist'], set(b['labels'][label]))
                if got is None:
                    continue
                feat = PM.feat_from_graph(
                    got[0], 'co-synthesized',
                    '%s_%s_%s_%d_%d' % (design, r['order'], r['abc'],
                                        r['budget'], round(100 * r['cover'])))
                sc = V9.score(evalm[key], feat)
                r[label + '_auc'] = [x['auc'] for x in sc]
                r[label + '_ap'] = [x['ap'] for x in sc]
                r[label + '_base'] = sc[0]['base']
            a = r.get('core_auc')
            print('  %-8s %-8s cover %.2f  %4d cells %5.2f%%  core %4d | '
                  'surr %.3f  eval %s'
                  % (r['order'], r['abc'], r['cover'], r['host_cells'],
                     r['host_pct'], r['core'], r['surrogate_mean'],
                     'n/a' if not a else '%.3f [%.2f,%.2f]'
                     % (np.mean(a), np.min(a), np.max(a))), flush=True)
        scored = [r for r in rows[:args.topk] if r.get('core_auc')]
        rec = dict(base, n_screened=len(rows), rows=rows[:40])
        if scored:
            rec['selected'] = scored[0]
            rec['oracle_in_topk'] = min(
                scored, key=lambda r: float(np.mean(r['core_auc'])))
            e = scored[0]['core_auc']
            print('  -> attack AUC %.3f [%.2f,%.2f]  (%d cells, %.2f%%)'
                  % (np.mean(e), np.min(e), np.max(e),
                     scored[0]['host_cells'], scored[0]['host_pct']),
                  flush=True)
        else:
            rec['error'] = 'built but no core-labeled variant scoreable'
        out['per_design'][design] = rec
        save()

    out['complete'] = True
    save()
    print('\nwrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
