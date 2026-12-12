"""Merge partitioned searches and apply the pre-registered verdict rule.

WHY A MERGE STEP. The search's cost is dominated by yosys, which is
single-threaded, so running one process per host and merging is a straight
wall-clock win over one process doing every design -- the computation per design
is identical either way.

THE SINGLE SOURCE OF TRUTH. The pooled figures and the verdict are computed HERE
and only here. v11_search.py prints a per-partition summary, which is convenient
while a partition runs and is NOT the headline: a per-partition pool is one host,
so it can satisfy neither the fifteen-design nor the two-origin clause and its
verdict line would be meaningless. Quote this log.

    python code/attack/pool_and_verdict.py --logs v11_search_c5315.json,v11_search_c6288.json,...
    python code/attack/pool_and_verdict.py --glob v11_search_*.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log

LOGS = os.path.join(EXP_DIR, 'logs')


def pooled(per_design, n_seeds):
    """Pooled block over the designs that produced a selected variant.

    Every figure is a macro average over designs of a per-seed mean, in that
    order -- a fixed order, so numbers are comparable across searches
    rather than merely similar.
    """
    # `unscoreable` is one of the exclusion rules the pre-registered plan section 5 clause 3
    # permits, and it is decided with no reference to any attack score: a
    # selected variant whose `core` label has no positives yields nan for every
    # seed, and a nan cannot be averaged into a pool. The circuit is unchanged
    # and the equivalence proof still passes, so this is a measurement gap.
    good = {k: v for k, v in per_design.items()
            if 'selected' in v
            and np.isfinite(np.mean(v['selected']['core_auc']))}
    dropped = {k: 'unscoreable: the selected variant has no positives under '
                  'the core convention (label_collapse)'
               for k, v in per_design.items()
               if 'selected' in v
               and not np.isfinite(np.mean(v['selected']['core_auc']))}
    if dropped:
        for k, why in dropped.items():
            print('  %-14s EXCLUDED: %s' % (k, why))
    if not good:
        return None
    per = [float(np.mean([v['selected']['core_auc'][i] for v in good.values()]))
           for i in range(n_seeds)]
    cone = [float(np.mean([v['selected'].get('cone_auc',
                                             v['selected']['core_auc'])[i]
                           for v in good.values()]))
            for i in range(n_seeds)]
    lift_after = float(np.mean(
        [np.mean(v['selected']['core_ap']) / v['selected']['core_base']
         for v in good.values() if v['selected'].get('core_base')]))
    lift_before = float(np.mean(
        [v['shipped_ap'] / v['shipped_base']
         for v in good.values() if v.get('shipped_base')]))
    return dict(
        n=len(good),
        shipped=float(np.mean([v['shipped'] for v in good.values()])),
        attack=float(np.mean(per)), attack_per_seed=per,
        attack_min=min(per), attack_max=max(per),
        attack_cone=float(np.mean(cone)),
        mean_cells=float(np.mean([v['selected']['host_cells']
                                  for v in good.values()])),
        mean_host_pct=float(np.mean([v['selected']['host_pct']
                                     for v in good.values()])),
        max_host_pct=float(max(v['selected']['host_pct']
                               for v in good.values())),
        # a cost earlier searches did not have to report; see the pre-registered plan section 7.1
        mean_cells_delta=float(np.mean(
            [v['selected']['cells_after'] - v['selected']['cells_before']
             for v in good.values()])),
        max_cells_delta_pct=float(max(
            100.0 * (v['selected']['cells_after'] - v['selected']['cells_before'])
            / v['selected']['cells_before'] for v in good.values())),
        ap_lift_shipped=lift_before, ap_lift_attack=lift_after,
        origins=sorted({v['origin'] for v in good.values()}),
        hosts=sorted({v['host'] for v in good.values()}),
        per_host={h: sorted(k for k, v in good.items() if v['host'] == h)
                  for h in sorted({v['host'] for v in good.values()})})


def verdict(q):
    """the pre-registered plan section 4, applied mechanically. No judgement here."""
    c1 = q['n'] >= 15
    c2 = len(q['origins']) >= 2
    c3 = (q['attack'] <= 0.50
          and all(x < q['shipped'] for x in q['attack_per_seed']))
    c4 = (q['ap_lift_shipped'] / q['ap_lift_attack'] >= 4.0
          if q['ap_lift_attack'] else True)
    v = ('PASS' if (c1 and c2 and c3 and c4)
         else 'PARTIAL' if (0.50 < q['attack'] <= 0.65 and q['shipped'] >= 0.85)
         else 'FAIL')
    return dict(verdict=v, designs_ok=bool(c1), origins_ok=bool(c2),
                auc_ok=bool(c3), lift_ok=bool(c4),
                lift_ratio=(q['ap_lift_shipped'] / q['ap_lift_attack']
                            if q['ap_lift_attack'] else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default='')
    ap.add_argument('--glob', default='v11_search_*.json')
    ap.add_argument('--out', default='v11_pooled.json')
    ap.add_argument('--equiv', default='',
                    help='a v11_equiv.json. Equivalence is a GATE, not a '
                         'report: a design whose blended '
                         'netlist cannot be proved equivalent to the original '
                         'is DROPPED, not repaired. Passing the log applies '
                         'that mechanically instead of by hand.')
    ap.add_argument('--supersede', default='',
                    help='comma list of logs whose records REPLACE an earlier '
                         "partition's for the same design, e.g. a single design "
                         're-run after a code fix. Every override is printed and '
                         'recorded, so a reader can see which record was used.')
    args = ap.parse_args()

    if args.logs:
        paths = [os.path.join(LOGS, x) for x in args.logs.split(',') if x]
    else:
        paths = sorted(glob.glob(os.path.join(LOGS, args.glob)))
    if not paths:
        sys.exit('no search logs matched')

    supersede = {x for x in args.supersede.split(',') if x}
    overrides = []
    per_design, seeds, caps, incomplete = {}, None, set(), []
    for p in paths:
        d = json.load(open(p))
        if not d.get('complete'):
            incomplete.append(os.path.basename(p))
        seeds = seeds or d['evaluation_seeds']
        if d['evaluation_seeds'] != seeds:
            sys.exit('seed sets differ between partitions: %s' % p)
        caps.add(d['cap'])
        superseding = os.path.basename(p) in supersede
        for k, v in d['per_design'].items():
            if k in per_design and not superseding:
                sys.exit('design %s appears in two partitions; pass '
                         '--supersede <log> if one is meant to replace the '
                         'other' % k)
            if k in per_design:
                overrides.append((k, os.path.basename(p)))
            per_design[k] = v
    if len(caps) != 1:
        sys.exit('partitions used different ceilings: %s' % sorted(caps))
    cap = caps.pop()

    print('merged %d partitions, %d designs, ceiling %.2f%%, seeds %s'
          % (len(paths), len(per_design), cap, seeds))
    for k, src in overrides:
        print('  SUPERSEDED: %s taken from %s' % (k, src))
    if incomplete:
        print('  WARNING: these partitions are not marked complete: %s'
              % ', '.join(incomplete))

    if args.equiv:
        eq = json.load(open(os.path.join(LOGS, args.equiv)))
        bad = {r['design']: r.get('why') for r in eq['rows']
               if r.get('equivalent') is not True}
        proved = {r['design'] for r in eq['rows']
                  if r.get('equivalent') is True}
        for k in sorted(per_design):
            v = per_design[k]
            if 'selected' not in v:
                continue
            if k in bad:
                v['equiv_failed'] = bad[k]
                v['selected_dropped'] = v.pop('selected')
                v['error'] = ('no_equivalence: %s' % bad[k])
                print('  %-14s DROPPED by the equivalence gate: %s'
                      % (k, bad[k]))
            elif k not in proved:
                v['selected_dropped'] = v.pop('selected')
                v['error'] = 'no_equivalence: not present in %s' % args.equiv
                print('  %-14s DROPPED: not checked in %s' % (k, args.equiv))

    excluded = {k: v.get('error') for k, v in per_design.items()
                if 'selected' not in v}
    q = pooled(per_design, len(seeds))
    if q is None:
        sys.exit('no design produced a selected variant')
    vd = verdict(q)

    print('\n  %-14s %-8s %6s %6s %8s %8s %8s'
          % ('design', 'origin', 'cells', 'host%', 'shipped', 'attack', 'dcells'))
    for k in sorted(per_design):
        v = per_design[k]
        if 'selected' not in v:
            print('  %-14s %-8s  EXCLUDED: %s'
                  % (k, v.get('origin', '?'), v.get('error')))
            continue
        s = v['selected']
        print('  %-14s %-8s %6d %5.2f%% %8.3f %8.3f %+8d'
              % (k, v['origin'], s['host_cells'], s['host_pct'], v['shipped'],
                 float(np.mean(s['core_auc'])),
                 s['cells_after'] - s['cells_before']))

    print('\n=== pooled over %d designs, %d hosts, origins %s ==='
          % (q['n'], len(q['hosts']), ','.join(q['origins'])))
    print('  shipped   AUC %.4f' % q['shipped'])
    print('  attack    AUC %.4f  per seed %s'
          % (q['attack'], ['%.3f' % x for x in q['attack_per_seed']]))
    print('  attack    AUC %.4f under the cone convention' % q['attack_cone'])
    print('  patch     %.1f cells, %.2f%% of host (max %.2f%%)'
          % (q['mean_cells'], q['mean_host_pct'], q['max_host_pct']))
    print('  AP lift   %.1fx -> %.1fx' % (q['ap_lift_shipped'],
                                          q['ap_lift_attack']))
    print('  cells     %+.1f on average (worst %+.2f%% of the netlist)'
          % (q['mean_cells_delta'], q['max_cells_delta_pct']))

    print('\n  VERDICT: %s' % vd['verdict'])
    print('    >=15 designs        %s (%d)'
          % ('yes' if vd['designs_ok'] else 'NO', q['n']))
    print('    >=2 origins         %s (%s)'
          % ('yes' if vd['origins_ok'] else 'NO', ','.join(q['origins'])))
    print('    AUC <=0.50, all<S   %s (%.4f vs shipped %.4f)'
          % ('yes' if vd['auc_ok'] else 'NO', q['attack'], q['shipped']))
    print('    AP lift falls >=4x  %s (%.1fx)'
          % ('yes' if vd['lift_ok'] else 'NO', vd['lift_ratio'] or float('inf')))
    if vd['verdict'] != 'PASS':
        print('\n  the pre-registered plan section 5 forbids rescuing this by raising the '
              'ceiling, switching to the cone convention, or dropping designs '
              'after seeing their scores. Write it up as measured.')

    p = os.path.join(LOGS, args.out)
    archive_log(p)
    json.dump(dict(kind='v11_pooled', cap=cap, seeds=seeds,
                   partitions=[os.path.basename(x) for x in paths],
                   superseded=[{'design': k, 'from': s} for k, s in overrides],
                   incomplete_partitions=incomplete,
                   per_design=per_design, excluded=excluded,
                   pooled=q, verdict=vd, complete=True),
              open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
