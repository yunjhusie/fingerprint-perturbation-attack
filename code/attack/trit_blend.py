"""The v10 local blend, rebound to the TRIT-TC corpus. Nothing else changes.

WHY A REBINDING AND NOT A SECOND IMPLEMENTATION. The claim v11 tests is that
v10's attack generalises to a corpus with a different circuit origin and a
different cell library. That claim is only testable if the construction is
literally the same code: the region carving, the host-cell orders, the ABC
scripts, the core/cone labelling, the splice and the equivalence proof all come
import os
import sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]

from local_blend/camouflage_baseline unchanged. This module only repoints
the four things that are corpus-specific:

  * the cell models          trusthub_cells_dual.v -> trit_cells.v (48 comb + 1 FF)
  * the known-cell set       derived from those models
  * the marked netlists      build/work/marked -> build/work/trit_marked
  * the scratch and output   separate dirs, so a v11 run cannot overwrite v10's

Two facts that make the rebinding legitimate rather than lucky:

  * TRIT output pins are Q and QN, both already in AC.OUTPINS, and the only
    sequential cell is `sdffs1`, which AC.FF_TYPE (r"DFF|LAT", re.I) matches on
    the "dff" inside it. So the region boundary is still the flip-flops.
  * AC.build_hostonly_lib prices each cell by the host's own frequency
    (camouflage_baseline.py:251), so the drive-strength variants TRIT's library is
    built from -- and2s1 vs and2s3, i1s1/i1s3/i1s11/i1s12 -- are NOT equal-cost
    to the mapper even though their derived areas are equal. This matters: the
    TRIT library has no complex cells, so host-typical *sizing* is the only
    route the blend has, and it exists only because of that pricing.

Run the feasibility pilot before anything else:

    python code/attack/trit_blend.py --pilot
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP_DIR, archive_log

import camouflage_baseline as AC
import local_blend as BL            # also installs maponly/dch scripts

ROOT = Path(EXP_DIR).parent
HOSTS = ('c2670', 'c3540', 'c5315', 'c6288',
         's1423', 's13207', 's15850', 's35932')
# ISCAS-85 combinational vs ISCAS-89 scan: the two independent origins in this
# corpus, which is the whole reason v11 uses it.
ORIGIN = {h: ('iscas85' if h.startswith('c') else 'iscas89') for h in HOSTS}

MARKED = ROOT / 'build' / 'work' / 'trit_marked'
LOGS = Path(EXP_DIR) / 'logs'

# Every TRIT cell type is lower-case (`nor2s1`, `and2s1`), and netlist_graph's
# default instance regex is upper-case-only on purpose -- that is what skips
# Ethernet's lower-case DesignWare submodules. Under the default a TRIT netlist
# parses to ZERO cells and the graph builder returns None with no error, which
# is how the first search run screened 0 variants while every build had
# succeeded. trit_ingest.py uses the same regex for the shipped graphs.
import netlist_graph as _vg
INST_RE = _vg.INST_ANYCASE

_BOUND = False


def bind():
    """Repoint the shared modules at TRIT. Idempotent."""
    global _BOUND
    if _BOUND:
        return
    AC.LIBCELLS = [AC.LIB / 'trit_cells.v']
    AC.DERIVED = AC.derive_cells_from_models()
    if len(AC.DERIVED) < 40:
        raise SystemExit('only %d TRIT cells derived; the models did not parse'
                         % len(AC.DERIVED))
    AC.KNOWN_CELLS = set(AC.DERIVED) | {'sdffs1'}
    AC.WORK = LOGS / '_v11blend'
    BL.MARKED = MARKED
    BL.OUT_NETLISTS = Path(EXP_DIR) / 'data' / 'v11_blend_netlists'
    # TRIT's buffer, for the cells the splice emits where ABC returned a region
    # output as an `assign`. Without this the splice writes Trust-Hub's BUFX1
    # into a TRIT netlist: the prover rejects it and the graph builder reads it
    # as a `buf` with no error. Seven of the first run's 28 selected variants
    # -- every one of them c5315 -- carried that phantom cell.
    BL.BUF_CELL, BL.BUF_IN, BL.BUF_OUT = 'nb1s1', 'DIN', 'Q'
    _BOUND = True


def host_of(design):
    return design.split('-T')[0]


def netlist_of(design):
    d = MARKED / design
    if not d.is_dir():
        return None
    vs = sorted(d.glob('*.v'))
    return max(vs, key=lambda f: f.stat().st_size) if vs else None


def host_comb(design):
    """Non-Trojan combinational cells, the denominator the ceiling is a % of.

    Counted the same way local_blend.one() counts `n_host_total`, from
    the same parse, so the percentages in a v11 table mean what they mean in
    v10's.
    """
    p = netlist_of(design)
    if p is None:
        return None
    insts = BL.parse_instances(p.read_text(errors='ignore'))
    return sum(1 for c, n, _ in insts
               if not BL.is_trojan(n) and not BL.FF_TYPE.search(c))


def trojan_cells(design):
    p = netlist_of(design)
    if p is None:
        return None, None
    insts = BL.parse_instances(p.read_text(errors='ignore'))
    tj = [i for i in insts if BL.is_trojan(i[1])]
    comb = [i for i in tj if not BL.FF_TYPE.search(i[0])]
    return len(tj), len(comb)


def available(per_host=None):
    out = []
    for h in HOSTS:
        ds = sorted(d.name for d in MARKED.iterdir()
                    if d.is_dir() and d.name.startswith(h + '-T'))
        out.extend(ds[:per_host] if per_host else ds)
    return out


def ceiling_cells(design, cap):
    n = host_comb(design)
    return None if not n else int(cap / 100.0 * n)


def build(design, cap=1.0, order='nearest', abc='maponly', cover=1.0,
          frac=1.0):
    """One blend at a fraction of the ceiling. -> the record BL.one returns."""
    bind()
    ceil = ceiling_cells(design, cap)
    if not ceil:
        return {'design': design, 'error': 'host too small for a %.2f%% budget'
                                           % cap}
    budget = int(frac * ceil)
    if budget <= 0:
        return {'design': design, 'error': 'budget rounds to zero cells'}
    r = BL.one(design, 0, 'hostonly', budget=budget, order=order, abc=abc,
               cover=cover)
    if 'error' not in r:
        r['host_comb_cells'] = host_comb(design)
        r['ceiling_cells'] = ceil
        r['origin'] = ORIGIN[host_of(design)]
    return r


def pilot(cap, per_host, orders, scripts, out_name):
    """Can the blend build and prove equivalent on each TRIT host at all?

    This is a gate, not a result: it reports build and equivalence only, and
    scores nothing. If a host cannot produce a proved region the plan says to
    stop and say so rather than work around it.
    """
    bind()
    rows, per_host_ok = [], {h: 0 for h in HOSTS}
    designs = available(per_host)
    print('pilot: %d designs, cap %.2f%%, orders %s, scripts %s\n'
          % (len(designs), cap, ','.join(orders), ','.join(scripts)),
          flush=True)
    print('  %-14s %-8s %6s %6s %5s %6s %6s  %-8s %-7s %s'
          % ('design', 'origin', 'host', 'tj', 'ceil', 'patch', 'host%',
             'order', 'script', 'result'), flush=True)
    for design in designs:
        h = host_of(design)
        n_host = host_comb(design)
        n_tj, n_comb = trojan_cells(design)
        for order in orders:
            for abc in scripts:
                r = build(design, cap=cap, order=order, abc=abc)
                ceil = r.get('ceiling_cells') or ceiling_cells(design, cap)
                if 'error' in r:
                    res = 'ERROR: ' + str(r['error'])[:52]
                    patch, pct = None, None
                else:
                    patch = r['region_host_cells']
                    pct = 100 * r['host_diff_frac']
                    # cells_delta matters on this corpus in a way it did not
                    # on Trust-Hub: TRIT's library has no complex cells, so the
                    # mapper can need several simple gates where one compound
                    # cell used to sit, and a netlist that GROWS is a tell a
                    # defender can read off a cell count alone. Report it.
                    res = ('proved, %d->%d cells (%+d), map %d, core %d, '
                           'shared %d, L1 %.3f->%.3f'
                           % (r['before']['cells'], r['after']['cells'],
                              r['after']['cells'] - r['before']['cells'],
                              r['label']['mapped_cells'],
                              r['after']['trojan_core'],
                              r['label']['shared'],
                              r['l1_before'], r['l1_after']))
                    per_host_ok[h] += 1
                print('  %-14s %-8s %6s %6s %5s %6s %6s  %-8s %-7s %s'
                      % (design, ORIGIN[h], n_host, '%s/%s' % (n_tj, n_comb),
                         ceil, patch,
                         '%.2f' % pct if pct is not None else '-',
                         order, abc, res), flush=True)
                rows.append(dict(design=design, host=h, origin=ORIGIN[h],
                                 host_comb=n_host, tj=n_tj, tj_comb=n_comb,
                                 ceiling=ceil, order=order, abc=abc,
                                 patch=patch, host_pct=pct,
                                 error=r.get('error'),
                                 equiv_points=r.get('equiv_points'),
                                 core=(r.get('after') or {}).get('trojan_core'),
                                 cone=(r.get('after') or {}).get('trojan_cone'),
                                 shared=(r.get('label') or {}).get('shared'),
                                 l1_before=r.get('l1_before'),
                                 l1_after=r.get('l1_after'),
                                 cells_before=(r.get('before') or {}).get('cells'),
                                 cells_after=(r.get('after') or {}).get('cells'),
                                 tj_before=(r.get('before') or {}).get('trojan'),
                                 mapped_cells=(r.get('label') or {}).get('mapped_cells'),
                                 tj_outputs=(r.get('interface') or {}).get('tj_outputs')))
    print('\nhosts with at least one proved region: %d of %d'
          % (sum(1 for v in per_host_ok.values() if v), len(HOSTS)))
    for h in HOSTS:
        print('  %-8s %d built' % (h, per_host_ok[h]))
    p = LOGS / out_name
    archive_log(str(p))
    json.dump(dict(kind='v11_pilot', cap=cap, per_host=per_host,
                   orders=orders, scripts=scripts, rows=rows,
                   per_host_ok=per_host_ok, complete=True),
              open(p, 'w'), indent=1, default=float)
    print('\nwrote %s' % p)
    return 0 if any(per_host_ok.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--cap', type=float, default=1.0)
    ap.add_argument('--per_host', type=int, default=1)
    ap.add_argument('--orders', default='nearest,cut')
    ap.add_argument('--scripts', default='maponly,dch')
    ap.add_argument('--out', default='v11_pilot.json')
    ap.add_argument('--survey', action='store_true',
                    help='sizes and ceilings only, no yosys')
    args = ap.parse_args()

    bind()
    if args.survey:
        print('  %-14s %-8s %8s %8s %7s' % ('design', 'origin', 'host_comb',
                                            'tj/comb', 'ceil@%s%%' % args.cap))
        for d in available(args.per_host):
            n, (tj, comb) = host_comb(d), trojan_cells(d)
            print('  %-14s %-8s %8s %8s %7s'
                  % (d, ORIGIN[host_of(d)], n, '%s/%s' % (tj, comb),
                     ceiling_cells(d, args.cap)))
        return 0
    if args.pilot:
        return pilot(args.cap, args.per_host,
                     [x for x in args.orders.split(',') if x],
                     [x for x in args.scripts.split(',') if x], args.out)
    ap.error('nothing to do: pass --survey or --pilot')


if __name__ == '__main__':
    sys.exit(main())
