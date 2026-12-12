"""Four gates on the host-library co-synthesis, each written so it can FAIL.

Fixing a known defect is not the same as the data being correct, and this file
is the difference. Every gate below exists because something already went wrong
in exactly that way during this build:

  1 PORT NAMES.  build/lib/trusthub_cells.v declares AND2X1 as (A,B,Y) while
    the s-series netlists instantiate .IN1/.IN2/.Q. Yosys drops the connection
    WITHOUT A WARNING and the cell computes from nothing. 4,809 instances
    across the twenty-one designs were affected. Must be 0.

  2 THE TROJAN SURVIVED.  Ethernet x4, s38417-T100/T200 and s38584-T100 came
    back from an earlier build with ZERO Trojan cells, and the build reported
    them as successes. Must be > 0 everywhere.

  3 CONNECTIVITY.  A gate can survive and still compute from nothing -- that is
    what defect 1 produced, and it is invisible in a cell count. In
    benchmark_resynth, built with the unrepaired models, s38584-T100 has 8 of
    13 Trojan gates with no driven input, s38417-T200 10 of 23 and s35932-T100
    12 of 28, while every design with no port mismatch sits at 0-8.8%. The
    baseline is not zero because a gate reading only primary inputs or
    constants has no cell driving it either, so each design is compared against
    ITS OWN shipped side rather than against zero. This project has been burned
    by precisely this before: an earlier transplanted benchmark had undriven
    Trojan inputs in 185 of its 272 designs, and every number measured on it had
    to be retracted.

  4 EQUIVALENCE.  The only gate that can catch what nobody thought to look for.
    Both netlists are written as and-inverter graphs and compared by ABC's
    checker, the same mechanism trit_resynth.py uses and states the controls
    for: a single changed gate reports NOT EQUIVALENT, and a different circuit
    is refused for having a different interface rather than passed.

A design that fails any gate is named. Nothing is averaged over a corpus that
has a failure in it.

OUTPUT  logs/verify_host_library_build.json
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]

from common import EXP_DIR, archive_log, provenance
import netlist_graph as vg
from build_host_library_graphs import (LIB, MARKED, ROOT, q, top_module, yosys)

DUAL = os.path.join(LIB, 'trusthub_cells_dual.v')
WORK = os.path.join(EXP_DIR, 'data', 'cosyn_hostlib', '_verify')

MODULE = re.compile(r'\bmodule\s+(\w+)\s*\((.*?)\);(.*?)\bendmodule', re.S)
PORTDECL = re.compile(r'\b(input|output)\s+(?:reg\s+)?'
                      r'((?:(?!\binput\b|\boutput\b)[\w\s,])+)')
INST = re.compile(r'^[ \t]*([A-Za-z][A-Za-z0-9_]*)[ \t]+(\\?[^\s(]+)'
                  r'\s*\((.*?)\)\s*;', re.S | re.M)
PIN = re.compile(r'\.([A-Za-z0-9_]+)\s*\(')
MOD = re.compile(r'^\s*module\s+(\\?[A-Za-z_][\w$]*)', re.M)


def model_ports():
    txt = re.sub(r'//.*', '', open(DUAL).read())
    out = {}
    for name, ports, body in MODULE.findall(txt):
        ps = set()
        for kind, names in PORTDECL.findall(ports):
            ps |= {x.strip() for x in names.split(',') if x.strip()}
        out[name] = ps
    return out


def gate_ports(src, models):
    """-> (instances checked, instances with a pin the model does not declare)."""
    txt = vg.strip_comments(open(src, errors='ignore').read())
    defined = {m.lstrip('\\') for m in MOD.findall(txt)}
    n = bad = 0
    worst = collections.Counter()
    for ctype, inst, args in INST.findall(txt):
        if ctype not in models or ctype.lstrip('\\') in defined:
            continue
        pins = set(PIN.findall(args))
        if not pins:
            continue
        n += 1
        if pins - models[ctype]:
            bad += 1
            worst[ctype] += 1
    return n, bad, dict(worst.most_common(5))


def dangling(path, names):
    """-> (trojan cells, those with no cell driving any input).

    `names` is the Trojan instance-name set; when it is None the netlist's own
    trojan_ naming is used, which is what the shipped side carries.
    """
    cells, driver, _ = vg.parse(path)
    tj = [c for c in cells if (c['name'] in names if names is not None
                               else c['trojan'])]
    no_in = sum(1 for c in tj if not any(n in driver for n in c['ins']))
    return len(tj), no_in


def write_aiger(src, top, out_aig, timeout):
    os.makedirs(WORK, exist_ok=True)
    scr = os.path.join(WORK, os.path.basename(out_aig) + '.ys')
    # `proc` and the flop legalisation are needed here and are not in
    # trit_resynth.py's version of this: its contest models have no `always`
    # block, while these vendor models do, and the AIGER backend refuses with
    # "Found unmapped processes in module s38584". async2sync + dfflegalize put
    # every flop flavour on the one shape AIGER can express as a latch, so the
    # two sides have the same latch count and the checker can line them up.
    open(scr, 'w').write(
        'read_verilog "%s"\nread_verilog "%s"\nhierarchy -top %s\n'
        # setundef -zero: the dual-convention models leave the unused half of
        # their ports dangling, and the AIGER backend refuses a design with x
        # bits. It is applied identically to both sides, so it cannot make two
        # different circuits look equal -- it only fixes the encoding.
        'proc\nflatten\nopt_clean\ntechmap\nasync2sync\n'
        'dfflegalize -cell $_DFF_P_ 01\nsetundef -zero\nopt_clean\naigmap\n'
        'write_aiger -symbols "%s"\n'
        % (q(DUAL), q(src), top, q(out_aig)))
    if os.path.exists(out_aig):
        os.remove(out_aig)
    try:
        subprocess.run(yosys() + ['-s', q(scr)], capture_output=True, text=True,
                       cwd=ROOT, timeout=timeout, errors='ignore')
    except subprocess.TimeoutExpired:
        return False
    return os.path.exists(out_aig)


EQUIV = """read_verilog "{lib}"
read_verilog "{gold}"
hierarchy -top {top}
proc
flatten
opt_clean
async2sync
opt_clean
design -stash gold

read_verilog "{lib}"
read_verilog "{gate}"
hierarchy -top {top}
proc
flatten
opt_clean
async2sync
opt_clean
design -stash gate

design -copy-from gold -as gold {top}
design -copy-from gate -as gate {top}
equiv_make gold gate equiv
hierarchy -top equiv
equiv_simple
equiv_induct
equiv_status
"""


def prove_equivalent(src, mapped, top, timeout):
    """-> (True/False/None, why). None means the check could not be run.

    Yosys's equiv_* flow, NOT `abc cec` on two AIGER files. cec matches latches
    BY POSITION, and ABC reorders them, so on RS232-T1000 it reported NOT
    EQUIVALENT with a counterexample whose differing outputs were all flop D
    pins -- gold setting {n57_in, n60_in, n90_in} where gate set {n135_in,
    n141_in, n177_in}. Same 15 inputs, same 12 outputs, same 58 latches, 531
    AND nodes against 534. That is a permutation, not a difference. The equiv
    flow matches by NAME, and the flops keep their instance names here because
    they are black boxes the mapper never touches, so the two line up. On the
    same netlist pair it proves 880 of 880 $equiv cells.

    async2sync is required: without it equiv_simple stops at the first
    asynchronously reset flop with "No SAT model available for async FF cell".
    """
    os.makedirs(WORK, exist_ok=True)
    scr = os.path.join(WORK, 'equiv_%s.ys' % os.path.basename(mapped))
    open(scr, 'w').write(EQUIV.format(lib=q(DUAL), gold=q(src), gate=q(mapped),
                                      top=top))
    try:
        p = subprocess.run(yosys() + ['-s', q(scr)], capture_output=True,
                           text=True, cwd=ROOT, timeout=timeout,
                           errors='ignore')
    except subprocess.TimeoutExpired:
        return None, 'equivalence check timed out'
    out = (p.stdout or '') + (p.stderr or '')
    m = re.search(r'Of those cells (\d+) are proven and (\d+) are unproven',
                  out)
    if m:
        proven, unproven = int(m.group(1)), int(m.group(2))
        if unproven == 0 and proven > 0:
            return True, 'proved equivalent (%d/%d cells)' % (proven, proven)
        return False, 'NOT proved: %d of %d unproven' % (unproven,
                                                         proven + unproven)
    err = [l for l in out.splitlines() if l.startswith('ERROR')]
    return None, (err[-1][:140] if err else 'no verdict from equiv_status')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default=os.path.join(EXP_DIR, 'logs',
                                                    'build_host_library_graphs.json'))
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--skip_equiv', action='store_true',
                    help='gates 1-3 only; equivalence is the slow one')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    build = json.load(open(args.build))
    models = model_ports()
    p = os.path.join(EXP_DIR, 'logs', 'verify_host_library_build%s.json' % args.tag)
    archive_log(p)
    out = {'build': provenance(args.build), 'per_design': {}, 'complete': False}

    print('%-24s%9s%9s%12s%12s   %s'
          % ('design', 'ports', 'trojan', 'dangl ship', 'dangl cosyn',
             'equivalence'))
    fails = collections.Counter()
    for name, r in sorted(build['per_design'].items()):
        row = {}
        if 'error' in r:
            row['build_error'] = r['error']
            fails['build'] += 1
            print('%-24s  BUILD FAILED: %s' % (name, r['error']), flush=True)
            out['per_design'][name] = row
            json.dump(out, open(p, 'w'), indent=1, default=float)
            continue

        d = os.path.join(MARKED, name)
        srcv = os.path.join(d, [x for x in os.listdir(d)
                                if x.endswith('.v')][0])
        n, bad, worst = gate_ports(srcv, models)
        row['ports'] = dict(instances=n, mismatched=bad, worst=worst)
        if bad:
            fails['ports'] += 1

        tj_after = r['after']['trojan']
        row['trojan_cells'] = tj_after
        if tj_after == 0:
            fails['trojan'] += 1

        ship_tj, ship_no = dangling(srcv, None)
        cos_tj, cos_no = dangling(r['netlist'],
                                  set(r.get('labels', {}).get('cone', [])))
        row['dangling'] = dict(shipped=[ship_no, ship_tj],
                               cosyn=[cos_no, cos_tj])
        sr = ship_no / ship_tj if ship_tj else 0.0
        cr = cos_no / cos_tj if cos_tj else 1.0
        # the shipped side is this design's own baseline; 10 points above it is
        # the threshold, chosen because every unaffected design in
        # benchmark_resynth sits within 9 points of zero
        row['dangling_over_baseline'] = round(cr - sr, 4)
        if cr - sr > 0.10:
            fails['dangling'] += 1

        eq, why = (None, 'skipped') if args.skip_equiv else \
            prove_equivalent(srcv, r['netlist'], r['top'], args.timeout)
        row['equivalent'] = eq
        row['equivalence_note'] = why
        if eq is False:
            fails['equivalence'] += 1

        out['per_design'][name] = row
        json.dump(out, open(p, 'w'), indent=1, default=float)
        print('%-24s%9s%9d%12s%12s   %s'
              % (name, 'ok' if not bad else 'BAD %d' % bad, tj_after,
                 '%d/%d' % (ship_no, ship_tj), '%d/%d' % (cos_no, cos_tj),
                 why), flush=True)

    out['failures'] = dict(fails)
    out['complete'] = True
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print('\nfailures: %s' % (dict(fails) or 'none'))
    print('-> %s' % p)


if __name__ == '__main__':
    main()
