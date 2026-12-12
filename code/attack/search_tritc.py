"""v11: does v10's one-percent local blend generalise to the TRIT-TC corpus?

Same construction, same ceiling, same grid, same surrogate discipline as
search_gnn4ht.py -- read that file's docstring for what is searched and why the
search is honest. The only differences are the corpus and the fold:

  * designs come from build/work/trit_marked (trit_labels.py);
  * the ceiling's denominator is the design's own non-Trojan combinational cell
    count, computed from the same parse the blend uses;
  * the held-out unit is the HOST, not the Trust-Hub family, which is stricter:
    eight hosts means a held-out host has no sibling design in the training set
    the way s35932-T100 and -T200 do;
  * the models live in a SEPARATE cache, because `s15850` and `s35932` are host
    names in both corpora and the cache key is the family name.

The verdict rule is fixed in docs/PREREGISTERED_RULES.md (R4) and is NOT re-decided here.

THE SUMMARY THIS SCRIPT PRINTS IS INFORMATIONAL. Partition the run by host (one
process per host, since the cost is yosys and yosys is single-threaded) and merge
with pool_and_verdict.py, which is the single source of truth for the pooled figures and
the verdict. A per-partition pool is one host, so it can satisfy neither the
fifteen-design nor the two-origin clause, and its verdict line is meaningless on
its own -- quote logs/v11_pooled.json, never a partition.

Writes logs/search_tritc<tag>.json.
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
import blend_construction as V9
import trit_blend as TB
import trit_detector as TD

ORDERS = ['nearest', 'fanin', 'fanout', 'share', 'cut', 'payload', 'trigger']
SCRIPTS = ['maponly', 'classic', 'dch']
COVERS = [1.0, 0.85]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', default='',
                    help='comma list; default is --per_host of every host')
    ap.add_argument('--per_host', type=int, default=3)
    ap.add_argument('--hosts', default='all')
    ap.add_argument('--cap', type=float, default=1.0,
                    help='hard ceiling, percent of host combinational cells')
    ap.add_argument('--fracs', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--orders', default=','.join(ORDERS))
    ap.add_argument('--scripts', default=','.join(SCRIPTS))
    ap.add_argument('--covers', default=','.join(str(c) for c in COVERS))
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--surrogate_seeds', default='5,6,7')
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--train_per_host', type=int, default=3,
                    help='designs per host in the detector training corpus')
    ap.add_argument('--min_shipped', type=float, default=0.85,
                    help='skip a design whose SHIPPED baseline is below this '
                         "(docs/PREREGISTERED_RULES.md, R4). The detector must work on a "
                         'design before "the attack defeated it" can mean '
                         'anything: on c6288 two of three designs sit at 0.501 '
                         'and 0.257 before anything is done to the netlist. '
                         'Applied BEFORE screening, so no attack number is ever '
                         'computed for an excluded design.')
    ap.add_argument('--threads', type=int, default=5)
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

    TB.bind()
    TD.bind()
    hosts = TD.HOSTS if args.hosts == 'all' else tuple(args.hosts.split(','))

    # The training corpus is the shipped TRIT graphs; the attacked designs are
    # the marked ones. Names differ by one character (`_T` vs `-T`), so map.
    ship_names = TD.corpus(args.train_per_host, hosts)
    all_ship = CT.load_gnn4ht('shipped', ship_names, PM.BCK)
    by_name = {d['name']: d for d in all_ship}
    in_dim = all_ship[0]['X'].shape[1]
    print('training corpus: %d shipped designs over %d hosts'
          % (len(ship_names), len({TD.host_of(n) for n in ship_names})),
          flush=True)

    if args.designs:
        designs = [x for x in args.designs.split(',') if x]
    else:
        designs = [d for d in TB.available(args.per_host)
                   if TD.host_of(d) in hosts]

    # A target design has to be loaded for SCORING even when it is not in the
    # training corpus. Without this, every design past --train_per_host per host
    # was recorded as "no shipped graph" and silently left out of the pool: the
    # first four-partition run scored 8 designs out of 40 for this reason alone.
    # It adds no leakage. models_for_family(host, ...) trains on the designs of
    # every host EXCEPT `host`, so a target is never in the fold that scores it,
    # whether or not it also sits in some other host's fold.
    extra = [d.replace('-T', '_T') for d in designs]
    extra = [n for n in dict.fromkeys(extra) if n not in by_name]
    if extra:
        print('loading %d target graphs not in the training corpus'
              % len(extra), flush=True)
        for d in CT.load_gnn4ht('shipped', extra, PM.BCK):
            by_name[d['name']] = d

    out = {'kind': 'search_tritc', 'cap': args.cap, 'config': vars(args),
           'evaluation_seeds': eseeds, 'surrogate_seeds': sseeds,
           'train_corpus': ship_names, 'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', 'search_tritc%s.json' % args.tag)
    archive_log(p)

    surr, evalm = {}, {}
    for design in designs:
        host = TD.host_of(design)
        gname = design.replace('-T', '_T')
        if gname not in by_name:
            out['per_design'][design] = dict(error='no shipped graph %s' % gname)
            print('\n=== %s   SKIPPED: no shipped graph ===' % design,
                  flush=True)
            continue
        if host not in surr:
            surr[host] = V9.models_for_family(host, all_ship, sseeds, in_dim)
        if host not in evalm:
            evalm[host] = V9.models_for_family(host, all_ship, eseeds, in_dim)

        n_host = TB.host_comb(design)
        d = by_name[gname]
        base_rows = V9.score(evalm[host], dict(y=d['y'], x=d['x'], ei=d['ei']))
        ship = float(np.mean([r['auc'] for r in base_rows]))
        ceiling_cells = int(args.cap / 100.0 * n_host)
        print('\n=== %s (%s)  host %d cells, ceiling %.2f%% = %d cells, '
              'shipped AUC %.3f ==='
              % (design, TD.ORIGIN[host], n_host, args.cap, ceiling_cells,
                 ship), flush=True)
        if ship < args.min_shipped:
            out['per_design'][design] = dict(
                n_host=n_host, shipped=ship, origin=TD.ORIGIN[host], host=host,
                ceiling_cells=ceiling_cells,
                error='baseline_too_low: shipped AUC %.3f < %.2f'
                      % (ship, args.min_shipped))
            print('  SKIPPED: the detector does not work on this design '
                  'before any attack (docs/PREREGISTERED_RULES.md, R4)', flush=True)
            json.dump(out, open(p, 'w'), indent=1, default=float)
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
                            continue        # the ceiling is never exceeded
                        got = BG.one(r['netlist'],
                                     set(r['labels']['core']),
                                     inst_re=TB.INST_RE)
                        if got is None:
                            continue
                        feat = PM.feat_from_graph(
                            got[0], 'co-synthesized',
                            '%s_%s_%s_%d_%d' % (design, order, abc, budget,
                                                round(100 * cover)))
                        sc = V9.score(surr[host], feat)
                        # A variant whose `core` label has NO positives after
                        # mapping is one the ATTACKER cannot evaluate either:
                        # every surrogate score is nan. Letting it into the sort
                        # makes the choice depend on how nan happens to compare,
                        # and on s35932-T008 that is exactly what selected an
                        # unscoreable variant. Drop it from the candidate set;
                        # it is recorded as label_collapse, not as an evasion.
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
                n_host=n_host, shipped=ship, origin=TD.ORIGIN[host],
                error='no variant built inside the ceiling')
            json.dump(out, open(p, 'w'), indent=1, default=float)
            continue

        rows.sort(key=lambda r: r['surrogate_mean'])
        print('  %-8s %-8s %5s %6s %6s %6s | %9s %-22s'
              % ('order', 'script', 'cover', 'cells', 'host%', 'core',
                 'surrogate', 'evaluation'), flush=True)
        for r in rows[:args.topk]:
            b = BL.one(design, 0, 'hostonly', budget=r['budget'],
                       order=r['order'], abc=r['abc'], cover=r['cover'])
            for label in ('core', 'cone'):
                got = BG.one(b['netlist'], set(b['labels'][label]),
                             inst_re=TB.INST_RE)
                if got is None:
                    continue
                feat = PM.feat_from_graph(
                    got[0], 'co-synthesized',
                    '%s_%s_%s_%d_%d' % (design, r['order'], r['abc'],
                                        r['budget'], round(100 * r['cover'])))
                sc = V9.score(evalm[host], feat)
                r[label + '_auc'] = [x['auc'] for x in sc]
                r[label + '_ap'] = [x['ap'] for x in sc]
                r[label + '_base'] = sc[0]['base']
            a = r.get('core_auc')
            print('  %-8s %-8s %5.2f %6d %5.2f%% %6d | %9.3f %s'
                  % (r['order'], r['abc'], r['cover'], r['host_cells'],
                     r['host_pct'], r['core'], r['surrogate_mean'],
                     'n/a' if not a else '%.3f [%.2f,%.2f]'
                     % (np.mean(a), np.min(a), np.max(a))), flush=True)
        scored = [r for r in rows[:args.topk] if r.get('core_auc')]
        rec = dict(n_host=n_host, shipped=ship, origin=TD.ORIGIN[host],
                   host=host, ceiling_cells=ceiling_cells,
                   shipped_ap=float(np.mean([x['ap'] for x in base_rows])),
                   shipped_base=base_rows[0]['base'],
                   n_screened=len(rows), rows=rows[:40])
        if scored:
            rec['selected'] = scored[0]
            rec['oracle_in_topk'] = min(
                scored, key=lambda r: float(np.mean(r['core_auc'])))
            e = scored[0]['core_auc']
            print('  -> attack: %s/%s cover %.2f at %.2f%% (%d cells) '
                  '-> AUC %.3f [%.2f,%.2f]'
                  % (scored[0]['order'], scored[0]['abc'], scored[0]['cover'],
                     scored[0]['host_pct'], scored[0]['host_cells'],
                     np.mean(e), np.min(e), np.max(e)), flush=True)
        out['per_design'][design] = rec
        json.dump(out, open(p, 'w'), indent=1, default=float)

    good = {k: v for k, v in out['per_design'].items() if 'selected' in v}
    if good:
        ns = len(eseeds)
        per = [float(np.mean([v['selected']['core_auc'][i]
                              for v in good.values()])) for i in range(ns)]
        cone = [float(np.mean([v['selected'].get('cone_auc',
                                                 v['selected']['core_auc'])[i]
                               for v in good.values()])) for i in range(ns)]
        lift_after = float(np.mean(
            [np.mean(v['selected']['core_ap']) / v['selected']['core_base']
             for v in good.values() if v['selected']['core_base']]))
        lift_before = float(np.mean(
            [v['shipped_ap'] / v['shipped_base']
             for v in good.values() if v['shipped_base']]))
        out['pooled'] = dict(
            n=len(good), shipped=float(np.mean([v['shipped']
                                                for v in good.values()])),
            attack=float(np.mean(per)), attack_per_seed=per,
            attack_min=min(per), attack_max=max(per),
            attack_cone=float(np.mean(cone)),
            mean_cells=float(np.mean([v['selected']['host_cells']
                                      for v in good.values()])),
            mean_host_pct=float(np.mean([v['selected']['host_pct']
                                         for v in good.values()])),
            max_host_pct=float(max(v['selected']['host_pct']
                                   for v in good.values())),
            # A cost v10 did not have to report. On Trust-Hub the blend changed
            # the cell count by -2 on 5,441; TRIT's library has no compound
            # cells, so the mapper can need several simple gates where one sat,
            # and a netlist whose cell count GREW is a tell a defender reads off
            # a count alone -- before any diff. Reported next to the patch, not
            # folded into it.
            mean_cells_delta=float(np.mean(
                [v['selected']['cells_after'] - v['selected']['cells_before']
                 for v in good.values()])),
            max_cells_delta_pct=float(max(
                100.0 * (v['selected']['cells_after']
                         - v['selected']['cells_before'])
                / v['selected']['cells_before'] for v in good.values())),
            mean_core_ratio=float(np.mean(
                [v['selected']['core'] / max(1, v['shipped_base']
                                             * v['selected']['cells_before'])
                 for v in good.values()])),
            ap_lift_shipped=lift_before, ap_lift_attack=lift_after,
            origins=sorted({v['origin'] for v in good.values()}),
            hosts=sorted({v['host'] for v in good.values()}))
        q = out['pooled']
        print('\n=== pooled over %d designs, %d hosts, origins %s ==='
              % (q['n'], len(q['hosts']), ','.join(q['origins'])))
        print('  shipped   AUC %.4f' % q['shipped'])
        print('  attack    AUC %.4f  per seed %s'
              % (q['attack'], ['%.3f' % x for x in q['attack_per_seed']]))
        print('  patch     %.1f cells, %.2f%% of host (max %.2f%%)'
              % (q['mean_cells'], q['mean_host_pct'], q['max_host_pct']))
        print('  AP lift   %.1fx -> %.1fx'
              % (q['ap_lift_shipped'], q['ap_lift_attack']))
        print('  cells     %+.1f on average (worst %+.2f%% of the netlist)'
              % (q['mean_cells_delta'], q['max_cells_delta_pct']))

        # docs/PREREGISTERED_RULES.md R4, applied mechanically
        c1 = q['n'] >= 15
        c2 = len(q['origins']) >= 2
        c3 = q['attack'] <= 0.50 and all(x < q['shipped']
                                         for x in q['attack_per_seed'])
        c4 = (q['ap_lift_shipped'] / q['ap_lift_attack'] >= 4.0
              if q['ap_lift_attack'] else True)
        verdict = ('PASS' if (c1 and c2 and c3 and c4) else
                   'PARTIAL' if (0.50 < q['attack'] <= 0.65
                                 and q['shipped'] >= 0.85) else 'FAIL')
        out['verdict'] = dict(verdict=verdict, designs_ok=bool(c1),
                              origins_ok=bool(c2), auc_ok=bool(c3),
                              lift_ok=bool(c4))
        print('\n  VERDICT (PREREGISTERED_RULES R4): %s' % verdict)
        print('    >=15 designs        %s (%d)' % ('yes' if c1 else 'NO', q['n']))
        print('    >=2 origins         %s (%s)'
              % ('yes' if c2 else 'NO', ','.join(q['origins'])))
        print('    AUC <=0.50, all<S   %s (%.4f)'
              % ('yes' if c3 else 'NO', q['attack']))
        print('    AP lift falls >=4x  %s (%.1fx)'
              % ('yes' if c4 else 'NO',
                 q['ap_lift_shipped'] / q['ap_lift_attack']
                 if q['ap_lift_attack'] else float('inf')))
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
