"""Control: is the collapse caused by blending THE TROJAN, or by the netlist
merely containing a re-mapped patch of that size?

A reviewer's first alternative explanation for Section IV is that a detector
trained on shipped netlists is upset by any locally re-mapped region -- in which
case the attack would not be an attack, it would be covariate shift, and an
ordinary engineering change order would set it off too.

This script tests it directly. For each design it re-maps a patch of the SAME
SIZE as the capped attack, seeded on a HOST cell chosen far from the Trojan, and
leaves the Trojan itself byte-identical. The Trojan cells keep their marked
names, so the label is the shipped ground truth unchanged. It then scores the
result with the SAME five seeded detectors.

  attack specific      -> the control stays near the shipped baseline
  covariate shift      -> the control falls too, and Section IV must be softened

Writes logs/host_patch_control.json.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
from netlist_edit import parse_instances, module_ports
import cosynthesis_transfer as CT
import local_blend as BL
import camouflage_baseline as AC
import build_cosynthesis_graphs as BG
import gnn4ht_scoring as PM
import blend_construction as V9

CT.COSYN_LAYOUT = 'vendor'
CT.SHIP_DIR = os.path.join(EXP_DIR, 'data', 'vendor_graphs_exact')
OUT = os.path.join(EXP_DIR, 'data', 'v9_control_netlists')


def hop_distance_from_trojan(insts, drivers, readers, isff):
    """Undirected hop distance of every comb cell from the Trojan's comb cells,
    stopping at flip-flops exactly as the region growth does."""
    tj = {i for i, c in enumerate(insts)
          if BL.is_trojan(c[1]) and not isff[i]}
    dist = {i: 0 for i in tj}
    frontier = set(tj)
    d = 0
    while frontier:
        d += 1
        nxt = set()
        for i in frontier:
            ins, outs = BL.pins(insts[i])
            for n in ins + outs:
                for j in drivers[n] | readers[n]:
                    if not isff[j] and j not in dist:
                        dist[j] = d
                        nxt.add(j)
        frontier = nxt
    return dist


def build_control(design, n_cells, tries=400):
    """Re-map n_cells HOST cells seeded on the host cell furthest from the
    Trojan. Returns (netlist path, trojan label names) or an error dict."""
    d = BL.MARKED / design
    src = max(d.glob('*.v'), key=lambda f: f.stat().st_size)
    orig_text = src.read_text(errors='ignore')
    insts = parse_instances(orig_text)
    ports = module_ports(orig_text)

    drivers, readers = collections.defaultdict(set), collections.defaultdict(set)
    isff = [bool(BL.FF_TYPE.search(c[0])) for c in insts]
    for i, inst in enumerate(insts):
        ins, outs = BL.pins(inst)
        for n in outs:
            drivers[n].add(i)
        for n in ins:
            readers[n].add(i)

    dist = hop_distance_from_trojan(insts, drivers, readers, isff)
    host = [i for i, c in enumerate(insts)
            if not BL.is_trojan(c[1]) and not isff[i]
            and BL.known(c[0])]
    if not host:
        return {'error': 'no usable host cells'}

    def grow(seed_idx):
        """Grow a host-only comb region from one seed, up to n_cells."""
        region = {seed_idx}
        frontier = {seed_idx}
        while len(region) < n_cells and frontier:
            nxt = set()
            for i in frontier:
                ins, outs = BL.pins(insts[i])
                for n in ins + outs:
                    for j in drivers[n] | readers[n]:
                        if (not isff[j] and j not in region and j not in nxt
                                and not BL.is_trojan(insts[j][1])
                                and BL.known(insts[j][0])):
                            nxt.add(j)
            added = set()
            for j in sorted(nxt):
                if len(region) >= n_cells:
                    break
                region.add(j)
                added.add(j)
            frontier = added
        return region

    # Candidate seeds, furthest from the Trojan first. A single furthest cell is
    # often in a one-cell combinational island (its neighbors are all flops), so
    # candidates are tried in order until one grows to the full patch size AND
    # its mapping proves equivalent. `tries` bounds the work.
    cands = sorted(host, key=lambda i: (-dist.get(i, 10**9), i))[:tries]
    regions = []
    for c in cands:
        r = grow(c)
        if len(r) >= n_cells:
            regions.append(r)
        if len(regions) >= 8:
            break
    if not regions:                       # none reached full size; take the best
        best = max((grow(c) for c in cands), key=len, default=set())
        if len(best) < 2:
            return {'error': 'control region too small (%d)' % len(best)}
        regions = [best]

    host_counts = collections.Counter(
        __import__('re').sub(r'_RS$', '', c) for c, n, _ in insts
        if not BL.is_trojan(n))
    camolib, why = AC.build_hostonly_lib(design, host_counts, 1.0, None)
    if camolib is None:
        return {'error': why}

    why_last = 'no candidate control region worked'
    for k, region in enumerate(regions):
        mod, rev, tj_out, host_out, in_pins, iface = BL.emit_region_module(
            insts, region, drivers, readers, ports)
        AC.WORK.mkdir(parents=True, exist_ok=True)
        tag = '%s_ctrl%d_%d' % (design, n_cells, k)
        op = AC.WORK / ('%s_blorig.v' % tag)
        cp = AC.WORK / ('%s_blcamo.v' % tag)
        op.write_text(mod)
        if cp.exists():
            cp.unlink()
        rc, cout = AC.camouflage(op, cp, tag, camolib, 'maponly')
        if rc != 0 or not cp.exists():
            why_last = 'camouflage failed'
            continue
        ok, det = AC.prove_equivalent(op, cp, tag)
        if not ok:
            why_last = 'control patch NOT equivalent'
            continue
        cells, assigns = AC.read_camo_cells(cp)
        try:
            out_text = BL.splice_region(
                orig_text, {insts[i][1].lstrip('\\') for i in region},
                cells, assigns, rev, design)
        except RuntimeError as e:
            why_last = str(e)
            continue
        break
    else:
        return {'error': why_last}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, '%s_control.v' % design)
    open(p, 'w').write(out_text)
    # the Trojan is untouched, so the label is the shipped ground truth
    labels = {c[1].lstrip('\\') for c in insts if BL.is_trojan(c[1])}
    return {'netlist': p, 'labels': sorted(labels),
            'region_host_cells': len(region),
            'min_hops_from_trojan': min(dist.get(i, 10**9) for i in region)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs',
                    default='s15850-T100,s35932-T100,s35932-T200,'
                            's38417-T100,s38584-T100')
    ap.add_argument('--attack_log', default='v9_budget_attack_nearest.json')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(',')]

    atk = json.load(open(os.path.join(EXP_DIR, 'logs', args.attack_log)))
    ship_names = V9.scored_corpus()
    all_ship = CT.load_gnn4ht('shipped', ship_names, PM.BCK)
    by_name = {d['name']: d for d in all_ship}
    in_dim = all_ship[0]['X'].shape[1]

    out = {'seeds': seeds, 'per_design': {}, 'complete': False}
    p = os.path.join(EXP_DIR, 'logs', 'host_patch_control.json')
    archive_log(p)
    fam_models = {}
    print('%-16s %7s %6s | %-22s %-22s %-22s'
          % ('design', 'patch', 'hops', 'shipped', 'attack (Trojan blend)',
             'control (host patch)'), flush=True)
    for design in [x for x in args.designs.split(',') if x]:
        rec = atk['per_design'][design]
        rows = [r for r in rec['rows']
                if 'error' not in r and r.get('core')
                and r['host_pct'] <= 5.0 + 1e-9 and r['host_cells'] > 0]
        if not rows:
            continue
        best = max(rows, key=lambda r: r['host_cells'])
        n = best['host_cells']
        fam = PM.family(design)
        if fam not in fam_models:
            fam_models[fam] = V9.models_for_family(fam, all_ship, seeds, in_dim)
        models = fam_models[fam]

        c = build_control(design, n)
        if 'error' in c:
            out['per_design'][design] = {'error': c['error']}
            print('%-16s %7d   ERROR %s' % (design, n, c['error'][:50]),
                  flush=True)
            json.dump(out, open(p, 'w'), indent=1, default=float)
            continue
        got = BG.one(c['netlist'], set(c['labels']))
        if got is None:
            out['per_design'][design] = {'error': 'no cells'}
            continue
        feat = PM.feat_from_graph(got[0], 'co-synthesized',
                                  '%s_ctrl' % design)
        ctrl = V9.score(models, feat)
        ship = [x for x in by_name[design]['y']] and V9.score(
            models, dict(y=by_name[design]['y'], x=by_name[design]['x'],
                         ei=by_name[design]['ei']))
        row = dict(patch=c['region_host_cells'],
                   min_hops_from_trojan=c['min_hops_from_trojan'],
                   control_auc=[x['auc'] for x in ctrl],
                   control_pos=int(got[2]),
                   shipped_auc=[x['auc'] for x in ship],
                   attack_auc=best['core']['auc'],
                   attack_pct=best['host_pct'])
        out['per_design'][design] = row
        f = lambda v: '%.3f [%.2f,%.2f]' % (np.mean(v), np.min(v), np.max(v))
        print('%-16s %7d %6s | %-22s %-22s %-22s'
              % (design, row['patch'], row['min_hops_from_trojan'],
                 f(row['shipped_auc']), f(row['attack_auc']),
                 f(row['control_auc'])), flush=True)
        json.dump(out, open(p, 'w'), indent=1, default=float)

    good = [r for r in out['per_design'].values() if 'error' not in r]
    if good:
        ps = [float(np.mean([r['shipped_auc'][i] for r in good])) for i in range(len(seeds))]
        pc = [float(np.mean([r['control_auc'][i] for r in good])) for i in range(len(seeds))]
        pa = [float(np.mean([r['attack_auc'][i] for r in good])) for i in range(len(seeds))]
        out['pooled'] = dict(shipped=float(np.mean(ps)),
                             control=float(np.mean(pc)),
                             control_min=float(np.min(pc)),
                             control_max=float(np.max(pc)),
                             attack=float(np.mean(pa)))
        print('\nPOOLED (%d designs)  shipped %.3f | attack %.3f | '
              'control %.3f [%.3f, %.3f]'
              % (len(good), np.mean(ps), np.mean(pa), np.mean(pc),
                 np.min(pc), np.max(pc)))
        print('verdict: %s'
              % ('the collapse is SPECIFIC to blending the Trojan'
                 if np.mean(pc) > 0.5 else
                 'the control ALSO collapses -- Section IV must be softened'))
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('-> %s' % p)


if __name__ == '__main__':
    main()
