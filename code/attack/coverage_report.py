"""Merge the Trust-Hub searches, apply the pre-registered verdict, and report coverage.

Reuses pool_and_verdict.pooled() (the same macro-average-over-designs-of-a-per-seed-mean
definition, so the numbers are comparable across searches). What differs is
the verdict and an explicit COVERAGE
block: of the designs GNN4HT and TrojanSAINT are trained on, how many did the search
attempt, build, prove and defeat. Coverage and success are reported separately,
because a design can be un-attackable for reasons that are not the attack's
strength (a ring-oscillator Trojan, a detector that does not work before the
attack). the pre-registered plan section 0 requires that distinction be kept.

    python code/attack/coverage_report.py --logs v12_search_main.json,v12_search_rs232.json \
        --equiv equivalence.json --out v12_pooled.json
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
from pool_and_verdict import pooled

LOGS = os.path.join(EXP_DIR, 'logs')

# The designs each published detector is trained on (Trust-Hub). GNN4HT: 21.
# TrojanSAINT: 17 (the same set minus the four Ethernet). Their UNION is the 21.
GNN4HT_21 = [
    'RS232-T1000', 'RS232-T1100', 'RS232-T1200', 'RS232-T1300', 'RS232-T1400',
    'RS232-T1500', 'RS232-T1600',
    's15850-T100', 's35932-T100', 's35932-T200', 's35932-T300',
    's38417-T100', 's38417-T200', 's38417-T300',
    's38584-T100', 's38584-T200', 's38584-T300',
    'EthernetMAC10GE-T700', 'EthernetMAC10GE-T710', 'EthernetMAC10GE-T720',
    'EthernetMAC10GE-T730']
TROJANSAINT_17 = [d for d in GNN4HT_21 if not d.startswith('Ethernet')]


def classify(v):
    """the pre-registered plan section 2.2, applied mechanically. Returns one of
    'defeated' / 'degraded' / 'resists', or None if the design was not scored."""
    if 'selected' not in v:
        return None
    s = v['selected']
    if not np.isfinite(np.mean(s['core_auc'])):
        return None
    attack = float(np.mean(s['core_auc']))
    drop = v['shipped'] - attack
    ship_lift = (v['shipped_ap'] / v['shipped_base']) if v.get('shipped_base') else None
    att_lift = (np.mean(s['core_ap']) / s['core_base']) if s.get('core_base') else None
    lift_ratio = (ship_lift / att_lift) if (ship_lift and att_lift) else None
    if attack < 0.5:
        return 'defeated'
    if drop >= 0.20 or (lift_ratio is not None and lift_ratio >= 4.0):
        return 'degraded'
    return 'resists'


def verdict(q):
    """the pre-registered plan section 6, applied mechanically."""
    c1 = q['n'] >= 8
    c3 = (q['attack'] <= 0.50
          and all(x < q['shipped'] for x in q['attack_per_seed']))
    c4 = (q['ap_lift_shipped'] / q['ap_lift_attack'] >= 4.0
          if q['ap_lift_attack'] else True)
    v = ('PASS' if (c1 and c3 and c4)
         else 'PARTIAL' if (0.50 < q['attack'] <= 0.65 and q['shipped'] >= 0.85)
         else 'FAIL')
    return dict(verdict=v, designs_ok=bool(c1), auc_ok=bool(c3), lift_ok=bool(c4),
                lift_ratio=(q['ap_lift_shipped'] / q['ap_lift_attack']
                            if q['ap_lift_attack'] else None))


def coverage(per_design, defeated_names):
    """For each published training set, how many designs the search attempted, scored,
    and DEFEATED (pooled attack below chance is a pool property; here 'defeated'
    means the per-design selected core AUC < 0.5)."""
    out = {}
    for label, corpus in (('GNN4HT_21', GNN4HT_21),
                          ('TrojanSAINT_17', TROJANSAINT_17)):
        attempted = [d for d in corpus if d in per_design]
        scored = [d for d in attempted if classify(per_design[d]) is not None]
        defeated = [d for d in scored if classify(per_design[d]) == 'defeated']
        degraded = [d for d in scored if classify(per_design[d]) == 'degraded']
        resists = [d for d in scored if classify(per_design[d]) == 'resists']
        # "attack effective" = defeated + substantially degraded
        effective = len(defeated) + len(degraded)
        out[label] = dict(
            corpus=len(corpus), attempted=len(attempted), scored=len(scored),
            defeated=len(defeated), degraded=len(degraded), resists=len(resists),
            effective=effective,
            scored_pct=round(100.0 * len(scored) / len(corpus), 1),
            effective_pct=round(100.0 * effective / len(corpus), 1),
            defeated_pct=round(100.0 * len(defeated) / len(corpus), 1),
            not_scored={d: (per_design[d].get('error', 'built, not scored')
                            if d in per_design else 'not attempted (pre-registered exclusion)')
                        for d in corpus
                        if d not in scored})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default='')
    ap.add_argument('--glob', default='v12_search_*.json')
    ap.add_argument('--out', default='v12_pooled.json')
    ap.add_argument('--equiv', default='')
    ap.add_argument('--defeat_thresh', type=float, default=0.5,
                    help='a design counts as defeated if its selected core AUC '
                         'is below this (default 0.5, chance)')
    args = ap.parse_args()

    paths = ([os.path.join(LOGS, x) for x in args.logs.split(',') if x]
             if args.logs else sorted(glob.glob(os.path.join(LOGS, args.glob))))
    if not paths:
        sys.exit('no search logs matched')

    per_design, seeds, caps, incomplete = {}, None, {}, []
    for p in paths:
        d = json.load(open(p))
        if not d.get('complete'):
            incomplete.append(os.path.basename(p))
        seeds = seeds or d['evaluation_seeds']
        if d['evaluation_seeds'] != seeds:
            sys.exit('seed sets differ: %s' % p)
        for k, v in d['per_design'].items():
            if k in per_design:
                sys.exit('design %s in two logs; caps must be separate rows' % k)
            per_design[k] = v
            caps[k] = d['cap']

    print('merged %d logs, %d designs, seeds %s' % (len(paths), len(per_design),
                                                    seeds))
    if incomplete:
        print('  WARNING not complete: %s' % ', '.join(incomplete))

    if args.equiv:
        eq = json.load(open(os.path.join(LOGS, args.equiv)))
        bad = {r['design']: r.get('why') for r in eq['rows']
               if r.get('equivalent') is not True}
        proved = {r['design'] for r in eq['rows'] if r.get('equivalent') is True}
        for k, v in per_design.items():
            if 'selected' not in v:
                continue
            if k in bad:
                v['selected_dropped'] = v.pop('selected')
                v['error'] = 'no_equivalence: %s' % bad[k]
                print('  %-20s DROPPED by equivalence gate: %s' % (k, bad[k]))
            elif proved and k not in proved:
                v['selected_dropped'] = v.pop('selected')
                v['error'] = 'no_equivalence: not in %s' % args.equiv
                print('  %-20s DROPPED: not checked' % k)

    # the 1% headline pool excludes the 5% small-host rows so the two are never
    # mixed. A design's cap is recorded per log.
    one_pct = {k: v for k, v in per_design.items() if caps.get(k) == 1.0}
    five_pct = {k: v for k, v in per_design.items() if caps.get(k) != 1.0}

    q = pooled(one_pct, len(seeds))
    if q is None:
        sys.exit('no 1% design produced a selected variant')
    vd = verdict(q)
    defeated = {k for k, v in one_pct.items()
                if 'selected' in v
                and np.isfinite(np.mean(v['selected']['core_auc']))
                and np.mean(v['selected']['core_auc']) < args.defeat_thresh}
    cov = coverage(per_design, defeated)

    print('\n  %-20s %-8s %6s %6s %8s %8s' %
          ('design', 'origin', 'cells', 'host%', 'shipped', 'attack'))
    for k in sorted(per_design):
        v = per_design[k]
        cap = caps.get(k)
        if 'selected' not in v:
            print('  %-20s %-8s  EXCLUDED (%.0f%%): %s'
                  % (k, v.get('origin', '?'), cap or 0, v.get('error')))
            continue
        s = v['selected']
        mark = '' if cap == 1.0 else '  [%.0f%% small-host row]' % cap
        print('  %-20s %-8s %6d %5.2f%% %8.3f %8.3f%s'
              % (k, v['origin'], s['host_cells'], s['host_pct'], v['shipped'],
                 float(np.mean(s['core_auc'])), mark))

    print('\n=== 1%% headline pool: %d designs, hosts %s, origins %s ==='
          % (q['n'], ','.join(q['hosts']), ','.join(q['origins'])))
    print('  shipped AUC %.4f  ->  attack AUC %.4f  (cone %.4f)'
          % (q['shipped'], q['attack'], q['attack_cone']))
    print('  per seed %s' % ['%.3f' % x for x in q['attack_per_seed']])
    print('  patch %.1f cells, %.2f%% (max %.2f%%);  AP lift %.1fx -> %.1fx'
          % (q['mean_cells'], q['mean_host_pct'], q['max_host_pct'],
             q['ap_lift_shipped'], q['ap_lift_attack']))
    print('  cells %+.1f avg (worst %+.2f%%)'
          % (q['mean_cells_delta'], q['max_cells_delta_pct']))
    print('  VERDICT: %s  [>=8 %s | AUC<=.5 all<S %s | lift>=4x %s]'
          % (vd['verdict'], vd['designs_ok'], vd['auc_ok'], vd['lift_ok']))

    qs = pooled(five_pct, len(seeds)) if five_pct else None
    if qs:
        print('\n=== 5%% small-host row: %d designs, %s ==='
              % (qs['n'], ','.join(qs['hosts'])))
        print('  shipped %.4f -> attack %.4f, patch %.1f cells %.2f%%, '
              'AP lift %.1fx -> %.1fx'
              % (qs['shipped'], qs['attack'], qs['mean_cells'],
                 qs['mean_host_pct'], qs['ap_lift_shipped'], qs['ap_lift_attack']))

    print('\n=== coverage of the published training sets ===')
    for label, c in cov.items():
        print('  %-14s corpus %d | scored %d (%.0f%%) | effective %d (%.0f%%) '
              '= defeated %d + degraded %d | resists %d'
              % (label, c['corpus'], c['scored'], c['scored_pct'],
                 c['effective'], c['effective_pct'], c['defeated'],
                 c['degraded'], c['resists']))

    out = os.path.join(LOGS, args.out)
    archive_log(out)
    json.dump(dict(kind='v12_pooled', seeds=seeds, caps=caps,
                   partitions=[os.path.basename(x) for x in paths],
                   incomplete_partitions=incomplete, per_design=per_design,
                   pooled=q, small_host=qs, verdict=vd, coverage=cov,
                   defeated=sorted(defeated), complete=True),
              open(out, 'w'), indent=1, default=float)
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
