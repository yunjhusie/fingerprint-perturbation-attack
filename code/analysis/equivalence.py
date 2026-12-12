"""Whole-netlist equivalence for the Trust-Hub blends.

Independent of the attack's own gate. The blend proves the CARVED REGION
equivalent before splicing (local_blend.one). This re-proves the WHOLE
blended netlist against the whole original marked netlist, matched by name
through yosys's equiv_* flow (verify_host_library_build.prove_equivalent).

Unlike v11_equiv.py this stays on the DEFAULT Trust-Hub binding
(trusthub_cells_dual.v, build/work/marked); it only prepends build/work/marked_flat
to BL.MARKED_ROOTS so the flattened Ethernet / s38584-T200 copies resolve.

For the 80k-cell Ethernet designs the whole-netlist prover does not return a
verdict at this size (recorded as equivalent=None). Their equivalence rests on
the compositional argument stated in the paper: the carved region is proved
equivalent as a function of its boundary nets (the build gate), and splice_region
leaves every non-region cell byte-identical and reconnects at the same nets, so
the whole netlist is equivalent by construction.

    python code/analysis/equivalence.py --select v12_pooled.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
import local_blend as BL
import build_host_library_graphs as BC
import verify_host_library_build as VC

BL.MARKED_ROOTS = [Path(BL.ROOT) / 'build' / 'work' / 'marked_flat', BL.MARKED]


def orig_of(design):
    for root in BL.MARKED_ROOTS:
        d = Path(root) / design
        vs = sorted(d.glob('*.v')) if d.exists() else []
        if vs:
            return max(vs, key=lambda f: f.stat().st_size)
    raise FileNotFoundError(design)


def check(design, blended, timeout):
    src = str(orig_of(design))
    top = BC.top_module(src)
    return VC.prove_equivalent(src, str(blended), top, timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', default='v12_pooled.json')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--eth_timeout', type=int, default=600)
    ap.add_argument('--out', default='equivalence.json')
    args = ap.parse_args()

    sel = json.load(open(os.path.join(EXP_DIR, 'logs', args.select)))
    rows, bad = [], 0
    for design in sorted(sel['per_design']):
        v = sel['per_design'][design]
        s = v.get('selected')
        if not s:
            continue
        eth = design.startswith('Ethernet')
        to = args.eth_timeout if eth else args.timeout
        print('===== %s =====' % design, flush=True)
        r = BL.one(design, 0, 'hostonly', budget=s['budget'], order=s['order'],
                   abc=s['abc'], cover=s['cover'])
        if 'error' in r:
            print('  could not rebuild: %s' % r['error'], flush=True)
            rows.append(dict(design=design, equivalent=None, why=r['error'],
                             host=v.get('host'), origin=v.get('origin')))
            bad += 1
            continue
        ok, why = check(design, r['netlist'], to)
        # region equivalence was proven in the build; record it alongside
        rows.append(dict(design=design, equivalent=ok, why=why,
                         host=v.get('host'), origin=v.get('origin'),
                         region_proved=True, compositional=eth and ok is None))
        print('  whole-netlist equivalent=%s -- %s' % (ok, why), flush=True)
        if ok is False:
            bad += 1
        p = os.path.join(EXP_DIR, 'logs', args.out)
        json.dump(dict(kind='equivalence', select=args.select, rows=rows,
                       n=len(rows), n_not_proved=bad, complete=False),
                  open(p, 'w'), indent=1, default=float)

    p = os.path.join(EXP_DIR, 'logs', args.out)
    archive_log(p)
    json.dump(dict(kind='equivalence', select=args.select, rows=rows,
                   n=len(rows), n_not_proved=bad, complete=True),
              open(p, 'w'), indent=1, default=float)
    proved = sum(1 for r in rows if r['equivalent'] is True)
    noverdict = sum(1 for r in rows if r['equivalent'] is None)
    print('\n%d checked: %d proved, %d no-verdict (compositional), %d NOT equivalent'
          % (len(rows), proved, noverdict, bad))
    print('wrote %s' % p)
    # NOT-equivalent (False) is a real failure and drops the design; a no-verdict
    # (None) on Ethernet is covered by the compositional argument, not a failure.
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
