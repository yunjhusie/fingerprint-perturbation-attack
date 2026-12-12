"""Does the blend change the HOST's timing while the Trojan is dormant?

THE QUESTION, AS THE ADVISOR PUT IT. Proving the function unchanged is not
proving the circuit unchanged. A Trojan sits dormant almost all of the time, and
the owner runs static timing analysis on the netlist they are handed. If the
blended region lengthens a host path even when the Trojan never fires, the owner
sees it -- and STA is a far more sensitive detector than any classifier in this
paper.

WHAT THIS MEASURES, AND WHAT IT DOES NOT. It is NOT static timing analysis. The
Liberty this project maps against carries `area:` and a function per cell and
**no timing arcs at all** -- zero `timing()` groups, zero `cell_rise`/`cell_fall`
in any of build/lib/*.lib -- because it is derived from the benchmark's Verilog
cell models, and Trust-Hub does not ship the vendor `.lib`. So the mapper is
purely area-driven: it has no delay to optimise against and makes no attempt to
preserve a critical path.

What can be measured without a library is **logic depth in levels**: the longest
chain of combinational cells between two timing endpoints. It is the currency
timing is bought in, it is library-independent, and a region that doubles the
depth of a host path has broken timing under any library. A region whose depth is
unchanged has not proved timing closes, but it has ruled out the gross failure.

THE COMPARISON. Both sides contain the Trojan, dormant: the marked netlist as
shipped, against the blended netlist. The host outside the region is byte
identical, so every difference in depth is caused by the re-mapping. This is
deliberately NOT a comparison against a Trojan-free circuit -- the Trojan's
payload multiplexer already sits in a host path in the shipped benchmark, and
that cost belongs to Trust-Hub's insertion, not to this attack.

ENDPOINTS. Flip-flops are boundaries, as they are for the region carve: a
sequential cell's output starts a path and its input ends one. Depth is counted
over combinational cells only, so the number is comparable across designs.

    python code/analysis/logic_depth.py --select v11_pooled.json
    python code/analysis/logic_depth.py --design s35932-T100 --log search_gnn4ht.json
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log

import local_blend as BL


def depth_profile(path):
    """Longest combinational depth to every timing endpoint of a netlist.

    -> (max depth, {endpoint net: depth}, number of combinational cells)
    """
    text = Path(path).read_text(errors='ignore')
    insts = BL.parse_instances(text)
    isff = [bool(BL.FF_TYPE.search(c[0])) for c in insts]

    drivers = {}
    ins_of, outs_of = [], []
    for i, inst in enumerate(insts):
        ii, oo = BL.pins(inst)
        ins_of.append(ii)
        outs_of.append(oo)
        for n in oo:
            drivers[n] = i

    # depth of a net: 0 if it is a primary input or a flip-flop output,
    # otherwise 1 + the depth of the deepest input of its driving cell
    memo = {}
    # A SENTINEL OBJECT, not a small int. With `IN_PROGRESS = 1` the identity
    # test below is true for every net whose depth is genuinely 1, so each of
    # them returns 0 and the whole profile is silently truncated -- c6288, a
    # 16x16 multiplier whose depth is over a hundred levels, measured 7.
    IN_PROGRESS = object()

    def net_depth(n):
        if n in memo:
            v = memo[n]
            return 0 if v is IN_PROGRESS else v     # a loop contributes nothing
        i = drivers.get(n)
        if i is None or isff[i]:
            memo[n] = 0                             # PI, constant, or FF output
            return 0
        memo[n] = IN_PROGRESS
        d = 0
        for s in ins_of[i]:
            d = max(d, net_depth(s))
        memo[n] = d + 1
        return d + 1

    sys.setrecursionlimit(1000000)
    endpoints = {}
    for i, inst in enumerate(insts):
        if isff[i]:
            for n in ins_of[i]:                     # a flop input ends a path
                endpoints[n] = net_depth(n)
    for n in drivers:                               # and so does any other net
        if n not in endpoints:
            endpoints[n] = net_depth(n)
    n_comb = sum(1 for f in isff if not f)
    return (max(endpoints.values()) if endpoints else 0), endpoints, n_comb


def compare(design, sel):
    """Depth before and after, for one selected variant."""
    orig_dir = BL.marked_dir(design)
    vs = sorted(Path(orig_dir).glob('*.v'))
    orig = max(vs, key=lambda f: f.stat().st_size)

    r = BL.one(design, 0, 'hostonly', budget=sel['budget'], order=sel['order'],
               abc=sel['abc'], cover=sel['cover'])
    if 'error' in r:
        return dict(design=design, error=r['error'])

    d0, e0, n0 = depth_profile(orig)
    d1, e1, n1 = depth_profile(r['netlist'])

    shared = set(e0) & set(e1)
    deeper = sum(1 for n in shared if e1[n] > e0[n])
    worse = max((e1[n] - e0[n] for n in shared), default=0)
    return dict(design=design, max_depth_before=d0, max_depth_after=d1,
                delta=d1 - d0, comb_before=n0, comb_after=n1,
                endpoints_shared=len(shared), endpoints_deeper=deeper,
                worst_endpoint_delta=int(worse),
                patch=sel['host_cells'], host_pct=sel['host_pct'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', default='v11_pooled.json')
    ap.add_argument('--designs', default='')
    ap.add_argument('--trit', action='store_true',
                    help='the selected variants are TRIT ones; bind that corpus')
    ap.add_argument('--out', default='logic_depth.json')
    args = ap.parse_args()

    if args.trit:
        import trit_blend as TB
        TB.bind()
    else:
        BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat',
                           BL.MARKED]

    sel = json.load(open(os.path.join(EXP_DIR, 'logs', args.select)))
    designs = [d for d, v in sel['per_design'].items() if 'selected' in v]
    if args.designs:
        want = {x for x in args.designs.split(',') if x}
        designs = [d for d in designs if d in want]

    out = {'kind': 'logic_depth', 'select': args.select, 'rows': [],
           'complete': False}
    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)

    print('  %-14s %6s %7s %7s %6s  %8s %8s %6s'
          % ('design', 'patch', 'depth0', 'depth1', 'delta',
             'endpoints', 'deeper', 'worst'), flush=True)
    for design in sorted(designs):
        r = compare(design, sel['per_design'][design]['selected'])
        out['rows'].append(r)
        if 'error' in r:
            print('  %-14s  ERROR %s' % (design, str(r['error'])[:60]),
                  flush=True)
        else:
            print('  %-14s %6d %7d %7d %+6d  %8d %8d %+6d'
                  % (design, r['patch'], r['max_depth_before'],
                     r['max_depth_after'], r['delta'], r['endpoints_shared'],
                     r['endpoints_deeper'], r['worst_endpoint_delta']),
                  flush=True)
        json.dump(out, open(p, 'w'), indent=1, default=float)

    ok = [r for r in out['rows'] if 'error' not in r]
    if ok:
        out['summary'] = dict(
            n=len(ok),
            mean_delta=float(np.mean([r['delta'] for r in ok])),
            max_delta=int(max(r['delta'] for r in ok)),
            min_delta=int(min(r['delta'] for r in ok)),
            n_deeper=sum(1 for r in ok if r['delta'] > 0),
            n_same_or_shallower=sum(1 for r in ok if r['delta'] <= 0),
            worst_endpoint_delta=int(max(r['worst_endpoint_delta']
                                         for r in ok)),
            mean_frac_endpoints_deeper=float(np.mean(
                [r['endpoints_deeper'] / max(1, r['endpoints_shared'])
                 for r in ok])))
        q = out['summary']
        print('\n=== %d designs ===' % q['n'])
        print('  global combinational depth, blended minus shipped:')
        print('    mean %+.2f levels, range %+d to %+d'
              % (q['mean_delta'], q['min_delta'], q['max_delta']))
        print('    deeper on %d designs, unchanged or shallower on %d'
              % (q['n_deeper'], q['n_same_or_shallower']))
        print('  worst single endpoint, any design: %+d levels'
              % q['worst_endpoint_delta'])
        print('  endpoints that got deeper: %.3f%% on average'
              % (100 * q['mean_frac_endpoints_deeper']))
        print('\n  This is logic depth, NOT static timing analysis. The Liberty'
              '\n  this project maps against carries no timing arcs, so no STA'
              '\n  is possible here; a depth that does not grow rules out the'
              '\n  gross failure and does not prove timing closes.')
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
