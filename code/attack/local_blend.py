"""The local-blend attack: co-synthesize the Trojan with a BOUNDED patch of the
host around it, and leave the rest of the host byte-identical.

WHY THIS EXISTS. Two constructions were already measured in this project and
they are the two extremes of one axis:

  * host-preserving camouflage (camouflage_baseline.py) re-maps the Trojan ALONE.
    It rebuilds 0% of the host. The detector does not move: the Trojan's cells
    are chosen from the host's vocabulary, but its STRUCTURE -- degree, distance,
    the shape of its cone -- is untouched, and that is the channel a learned
    detector actually reads (it transfers across representations at ~9x lift
    where cell type transfers at ~1.4x).

  * co-synthesis (build_host_library_graphs.py) re-maps the Trojan AND the whole host
    in one pass. It rebuilds 100% of the host. The detector collapses, because
    the mapper draws the Trojan's cells FROM the host's own compilation and
    structural hashing merges shared sub-logic, so the Trojan's structure
    becomes host-like. But every host cell changes, so a defender holding a
    golden netlist sees the whole design move -- it is not host-preserving.

Nobody measured the MIDDLE. This file does: carve out the Trojan together with
the host cells within `radius` hops of it, map that region jointly against the
host's own library, prove it equivalent, and splice it back into an otherwise
untouched host. r=0 is camouflage; a large r approaches co-synthesis; the host
DIFF a golden-netlist comparison sees is exactly the region -- an ECO-sized
local change at small r, which is what a real engineering change order produces.

The professor's question -- can changing the Trojan's topology and its
connection to the host defeat AI detection -- is this construction: joint
mapping rewrites the Trojan's internal topology and merges its nets with the
local host patch's, and we measure at each radius (a) what the detector does and
(b) how much of the host had to move to get it.

Output is a build JSON in build_host_library_graphs.py's schema, so build_cosynthesis_graphs.py
and cosynthesis_transfer.py read it unchanged:
  logs/attack_local_blend_r<r>.json  with per-design netlist path and core/cone labels.
"""
import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
from netlist_edit import parse_instances, module_ports, INST
import camouflage_baseline as AC
import netlist_graph as vg

ROOT = Path(__file__).resolve().parents[2]
MARKED = ROOT / "build" / "work" / "marked"
# Additional roots searched BEFORE MARKED. Empty by default, so no
# existing caller changes behavior. See marked_dir().
MARKED_ROOTS = []
OUT_NETLISTS = Path(EXP_DIR) / "data" / "blend_netlists"
LOGS = Path(EXP_DIR) / "logs"

OUTPINS = AC.OUTPINS
FF_TYPE = AC.FF_TYPE

# The buffer emitted when ABC returns a region output as a non-constant
# `assign`. Its cell type and pin names are CORPUS-SPECIFIC: Trust-Hub has
# BUFX1(.A,.Y), TRIT has nb1s1(.DIN,.Q). Writing BUFX1 into a TRIT netlist
# produces a cell that is not in that library, which the equivalence prover
# rejects with "No SAT model available for cell blendbuf_0_gate (BUFX1)" -- and
# which the graph builder happily reads as a `buf` without complaining. The
# defaults are the Trust-Hub values, so every earlier-caller netlist is unchanged.
BUF_CELL = "BUFX1"
BUF_IN = "A"
BUF_OUT = "Y"

# Map-only: the same ABC script build_host_library_graphs.py uses for the full
# co-synthesis -- strash builds the AIG, map covers it with library cells, and no
# ABC pass optimizes. NOT the same flow end to end: AC.camouflage() runs yosys
# `opt` after techmap where the co-synthesis build runs only `opt_clean` (dangling
# nets, no logic restructuring), so the region here does see one generic
# optimization pass before ABC reaches it. What the two share is the mapper, the
# script and the library, which is what "map-only" names here.
# The default -liberty script ends in the &nf supergate mapper, which aborts when
# a restricted (hostonly) library has no buffer cell; classic `map` has no such
# requirement, so the same mapper serves every design and palette.
AC.ABC_SCRIPTS["maponly"] = 'abc -liberty "{lib}" -script +strash;map'
# A third script for the bounded search. `dch` builds structural CHOICES by
# SAT-sweeping equivalent sub-circuits before mapping, which is precisely the
# mechanism that lets the mapper cover Trojan logic with cuts rooted in host
# logic. It is the natural thing to try when the budget is too small for the
# region to be large.
AC.ABC_SCRIPTS["dch"] = ('abc -liberty "{lib}" -script '
                         '+strash;dch,-f;map')

# yosys must read the netlists with BOTH port-name conventions -- the s-series
# instantiate AND2X1 as .IN1/.IN2/.Q while the models declare .A/.B/.Y -- so the
# camouflage and equivalence steps use the dual-port models build_host_library_graphs
# trusts, not the single-convention trusthub_cells.v (which silently drops the
# connection and returns a Trojan of zero cells: s38417-T100/T200, s38584-T100).
_SINGLE = [AC.LIB / "trusthub_cells.v", AC.LIB / "trusthub_cells_extra.v"]
# dual.v already contains the extra cells, so reading extra.v beside it is a
# module re-definition error (RDFFNX1). build_host_library_graphs reads dual.v alone.
AC.LIBCELLS = [AC.LIB / "trusthub_cells_dual.v"]
# The hostonly Liberty is DERIVED, and derive_cells_from_models parses one assign
# per module, which the dual models (two assigns) break. Build it from the
# single-convention models, whose functions are the same and are separately
# proved; the Liberty carries function and area, not port names.
_save = AC.LIBCELLS
AC.LIBCELLS = _SINGLE
AC.DERIVED = AC.derive_cells_from_models()
AC.LIBCELLS = _save


def known(ctype):
    """A cell type this benchmark has a functional model for, tolerating the
    _RS aliases RS232-T1100/T1500 carry (make_dual_port_models emits them)."""
    return re.sub(r"_RS$", "", ctype) in AC.KNOWN_CELLS


def is_trojan(name):
    return "trojan" in name.lstrip("\\").lower()


def pins(inst):
    outs = [n for p, n in inst[2] if p.upper() in OUTPINS and not AC.is_const(n)]
    ins = [n for p, n in inst[2] if p.upper() not in OUTPINS and not AC.is_const(n)]
    return ins, outs


def host_priority(order, insts, region, drivers, readers, cand):
    """Order in which a bounded budget spends itself on HOST cells.

    An earlier version spent the budget in netlist-index order within each BFS ring, which is
    arbitrary. Under a hard cap the choice matters, because only a few dozen
    host cells are affordable, so three principled orders are offered and the
    experiment reports which one it used:

      nearest  netlist index inside the ring (the original default, so every earlier
               number reproduces unchanged)
      fanin    host cells that DRIVE the region first. A rare trigger is a
               conjunction of host signals, and giving the mapper the logic
               that PRODUCES those signals is what lets it re-express the
               trigger over host nodes instead of over its own.
      fanout   host cells the region DRIVES first (the payload side).
      share    host cells that read a net some region cell also reads first;
               structural hashing merges common sub-functions, so shared
               inputs are where a merge can happen at all.
    """
    if order == 'nearest':
        return sorted(cand)
    region_in, region_out = set(), set()
    tj_in, tj_out = set(), set()
    for i in region:
        ins, outs = pins(insts[i])
        region_in |= set(ins)
        region_out |= set(outs)
        if is_trojan(insts[i][1]):
            tj_in |= set(ins)
            tj_out |= set(outs)
    keys = {}
    for j in cand:
        ins, outs = pins(insts[j])
        feeds = any(n in region_in for n in outs)
        reads = any(n in region_out for n in ins)
        shared = sum(1 for n in ins if n in region_in)
        if order == 'fanin':
            keys[j] = (not feeds, -shared, j)
        elif order == 'fanout':
            keys[j] = (not reads, -shared, j)
        elif order == 'share':
            keys[j] = (-shared, not feeds, j)
        elif order == 'cut':
            # Admit the cell that most reduces the region's boundary: nets it
            # already shares with the region become internal, nets it does not
            # become new ports. A region with a small interface is one the
            # mapper is freest to restructure, which is what merges the
            # Trojan's logic into the host patch's.
            touch = sum(1 for n in ins + outs
                        if n in region_in or n in region_out)
            fresh = len(set(ins + outs)) - touch
            keys[j] = (-(touch - fresh), -shared, j)
        elif order == 'payload':
            # Host cells that READ what the TROJAN drives. The conservative
            # label is "feeds only Trojan outputs", so pulling the Trojan's
            # readers inside the region is the cheapest way to stop any net
            # leaving it being attributable to the Trojan alone.
            n_read = sum(1 for n in ins if n in tj_out)
            keys[j] = (-n_read, -shared, j)
        elif order == 'mix':
            # Both boundaries at once. A budget spent entirely on one side
            # leaves the other intact, and the provenance label is decided by
            # the output side while the trigger's re-expressibility is decided
            # by the input side, so the two are not substitutes.
            n_read = sum(1 for n in ins if n in tj_out)
            n_drive = sum(1 for n in outs if n in tj_in)
            keys[j] = (-(n_read + n_drive), -min(n_read, n_drive), -shared, j)
        elif order == 'trigger':
            # Host cells that DRIVE what the TROJAN reads. A rare trigger is a
            # conjunction of host signals; giving the mapper the logic that
            # produces them is what lets it re-express the trigger over host
            # nodes rather than over the Trojan's own.
            n_drive = sum(1 for n in outs if n in tj_in)
            keys[j] = (-n_drive, -shared, j)
        else:
            raise ValueError('unknown order %r' % order)
    return sorted(cand, key=lambda j: keys[j])


def region_indices(insts, radius, budget=None, order='nearest'):
    """Comb cell indices in the blend region: Trojan comb cells, plus host comb
    cells around them. Flip-flops are boundaries and never entered, so the region
    is combinational and the equivalence proof is combinational.

    Two ways to size the region, and they answer different questions:
      * `radius` (default): every comb cell within that many undirected hops.
        radius=0 is the Trojan's own comb cells (== camouflage).
      * `budget`: expand hop by hop but stop once `budget` HOST cells have been
        absorbed, nearest first. This gives fine control over exactly how much of
        the host is touched, which is what the minimization experiment needs --
        radius jumps from 0 to a third of a small host in one hop, budget does
        not."""
    drivers = collections.defaultdict(set)
    readers = collections.defaultdict(set)
    isff = [bool(FF_TYPE.search(c[0])) for c in insts]
    for i, inst in enumerate(insts):
        ins, outs = pins(inst)
        for n in outs:
            drivers[n].add(i)
        for n in ins:
            readers[n].add(i)
    tj_comb = {i for i, inst in enumerate(insts)
               if is_trojan(inst[1]) and not isff[i]}
    region = set(tj_comb)
    frontier = set(tj_comb)
    host_added = 0
    hops = 10**9 if budget is not None else radius
    for _ in range(hops):
        nxt = set()
        for i in frontier:
            ins, outs = pins(insts[i])
            for n in ins + outs:
                for j in drivers[n] | readers[n]:
                    if not isff[j] and j not in region and j not in nxt:
                        nxt.add(j)
        if budget is not None:
            # add host cells up to the budget, in the order `order` prescribes;
            # Trojan cells (there are none left to add, all are seeded) and
            # flops are excluded already
            host_new = host_priority(
                order, insts, region,
                drivers, readers,
                [j for j in nxt if not is_trojan(insts[j][1])])
            room = budget - host_added
            if room <= 0:
                break
            take = set(host_new[:room]) | {j for j in nxt
                                           if is_trojan(insts[j][1])}
            host_added += min(len(host_new), room)
            nxt = take
        region |= nxt
        frontier = nxt
        if not frontier:
            break
    return region, drivers, readers, isff


def emit_region_module(insts, region, drivers, readers, ports):
    """Write the region as module `tj_orig` with generic pins, and return the
    reverse map plus which output pins are the Trojan's own outputs.

    inputs  : nets a region cell reads that no region cell drives (from outside)
    outputs : nets a region cell drives that a NON-region cell/port reads
    internal: nets driven and read only inside the region
    """
    region_driven, region_read = set(), set()
    for i in region:
        ins, outs = pins(insts[i])
        region_driven |= set(outs)
        region_read |= set(ins)
    portbits = set(ports)

    def read_outside(n):
        return any(j not in region for j in readers[n]) or AC.base(n) in portbits

    inputs = sorted(n for n in region_read if n not in region_driven)
    outputs = sorted(n for n in region_driven if read_outside(n))
    internal = sorted(n for n in region_driven if n not in outputs)

    # a Trojan output = an output net some TROJAN cell in the region drives
    tj_out = {n for n in outputs
              if any(is_trojan(insts[j][1]) for j in drivers[n] if j in region)}

    sym, rev = {}, {}
    for k, n in enumerate(inputs):
        sym[n] = "pin_i%d" % k
        rev["pin_i%d" % k] = n
    for k, n in enumerate(outputs):
        sym[n] = "pin_o%d" % k
        rev["pin_o%d" % k] = n
    for k, n in enumerate(internal):
        sym[n] = "w%d" % k

    def loc(n):
        return n if AC.is_const(n) else sym[n]

    lines = ["module tj_orig(%s);"
             % ", ".join([sym[n] for n in inputs] + [sym[n] for n in outputs])]
    if inputs:
        lines.append("  input " + ", ".join(sym[n] for n in inputs) + ";")
    if outputs:
        lines.append("  output " + ", ".join(sym[n] for n in outputs) + ";")
    if internal:
        lines.append("  wire " + ", ".join(sym[n] for n in internal) + ";")
    for i in region:
        ctype, name, conns = insts[i]
        pinstr = ", ".join(".%s(%s)" % (p, loc(n) if not AC.is_const(n) else n)
                           for p, n in conns)
        lines.append("  %s %s ( %s );" % (ctype, name.lstrip("\\"), pinstr))
    lines.append("endmodule\n")
    tj_out_pins = {sym[n] for n in tj_out}
    host_out_pins = {sym[n] for n in outputs} - tj_out_pins
    in_pins = {sym[n] for n in inputs}
    return ("\n".join(lines), rev, tj_out_pins, host_out_pins, in_pins,
            dict(inputs=len(inputs), outputs=len(outputs),
                 internal=len(internal), tj_outputs=len(tj_out)))


def label_core_cone(cells, assigns, tj_out_pins, host_out_pins, in_pins):
    """Provenance labels on the MAPPED region, the core/cone convention of
    build_host_library_graphs.py.

    cells/assigns come from read_camo_cells; every cell is given the splice name
    it will get, then the two label sets are returned as name sets.

      cone : every mapped cell backward-reachable from a Trojan output pin,
             stopping at an input pin. Over-labels (a shared cell counts).
      core : the cone minus every cell that also feeds a host output (a cell the
             host reads), to a fixed point. Under-labels; unambiguous.
    """
    names = []
    outs_of = []
    ins_of = []
    net_driver = {}
    for k, (ctype, name, conns) in enumerate(cells):
        nm = "blend_%d" % k
        names.append(nm)
        o = [n for p, n in conns if p.upper() in OUTPINS]
        ii = [n for p, n in conns if p.upper() not in OUTPINS]
        outs_of.append(o)
        ins_of.append(ii)
        for n in o:
            net_driver[n] = k
    base = len(cells)
    for j, (lhs, rhs) in enumerate(assigns):
        nm = "blendbuf_%d" % j
        names.append(nm)
        outs_of.append([lhs])
        ins_of.append([rhs])
        net_driver[lhs] = base + j
    readers = collections.defaultdict(set)
    for k in range(len(names)):
        for n in ins_of[k]:
            readers[n].add(k)

    seeds = [k for k in range(len(names))
             if any(n in tj_out_pins for n in outs_of[k])]
    # backward cone walk, stop at input pins
    cone = set()
    stack = list(seeds)
    while stack:
        k = stack.pop()
        if k in cone:
            continue
        cone.add(k)
        for n in ins_of[k]:
            if n in in_pins:
                continue
            d = net_driver.get(n)
            if d is not None and d not in cone:
                stack.append(d)
    # core: drop any cell whose output feeds a host output pin or a cell not in core
    core = set(cone)
    while True:
        drop = set()
        for k in core:
            for n in outs_of[k]:
                if n in host_out_pins or any(r not in core for r in readers.get(n, ())):
                    drop.add(k)
                    break
        if not drop:
            break
        core -= drop
    cone_names = {names[k] for k in cone}
    core_names = {names[k] for k in core}
    return cone_names, core_names, dict(mapped_cells=len(names),
                                        cone=len(cone), core=len(core),
                                        shared=len(cone) - len(core),
                                        seeds=len(seeds))


def splice_region(orig_text, region_names, cells, assigns, rev, design):
    """Remove the region cells from the host text and inject the mapped ones.

    Far host cells stay byte-identical. Injected cells are named blend_k /
    blendbuf_k so the labels above address them, and every port net comes from
    the reverse map; internal nets get fresh unique names.
    """
    def drop(m):
        return "" if m.group(2).lstrip("\\") in region_names else m.group(0)
    host_text = INST.sub(drop, orig_text)

    fresh = {}

    def remap(net):
        net = net.strip()
        if AC.is_const(net):
            return net
        if net in rev:
            return rev[net]
        if net not in fresh:
            fresh[net] = "\\_blend_%s_%d " % (design, len(fresh))
        return fresh[net]

    out_cells = []
    for k, (ctype, name, conns) in enumerate(cells):
        pinstr = ", ".join(".%s(%s)" % (p, remap(n)) for p, n in conns)
        out_cells.append("  %s blend_%d ( %s );" % (ctype, k, pinstr))
    for j, (lhs, rhs) in enumerate(assigns):
        l, r = remap(lhs), remap(rhs)
        if AC.is_const(r):
            # ABC proved this region output constant as a function of the region
            # inputs (equivalence already passed), so tie it. It is a host-patch
            # output, not a Trojan cell, and is emitted as a constant assign
            # rather than dropping the design.
            out_cells.append("  assign %s = %s;" % (l, r))
        else:
            out_cells.append("  %s blendbuf_%d ( .%s(%s), .%s(%s) );"
                             % (BUF_CELL, j, BUF_IN, r, BUF_OUT, l))

    wire = ""
    if fresh:
        wire = "  wire " + ", ".join(fresh.values()) + ";\n"
    inject = wire + "\n".join(out_cells) + "\n"
    i = host_text.rfind("endmodule")
    return host_text[:i] + inject + host_text[i:]


def famhist(insts, want_trojan_names):
    """cell-family histogram over the cells whose name is (or is not) Trojan."""
    tj, ho = collections.Counter(), collections.Counter()
    for ctype, name, _ in insts:
        fam = vg.family_of_cell(ctype)
        if name.lstrip("\\") in want_trojan_names:
            tj[fam] += 1
        else:
            ho[fam] += 1
    return dict(tj), dict(ho)


def marked_dir(design):
    """Where this design's marked netlist lives.

    MARKED_ROOTS lets a caller add roots ahead of the default without touching
    it: this stage puts `build/work/marked_flat` first, because the blend edits netlist
    TEXT and so needs one module, while two Trust-Hub designs and all four
    Ethernet ones are hierarchical. The default is the single original root, so
    every earlier caller resolves exactly as before.
    """
    for root in (MARKED_ROOTS or [MARKED]):
        d = Path(root) / design
        if d.is_dir() and any(d.glob("*.v")):
            return d
    return MARKED / design


def one(design, radius, palette, verbose=False, budget=None,
        abc="maponly", order="nearest", cover=1.0):
    d = marked_dir(design)
    if not d.is_dir():
        return {"design": design, "error": "no marked dir"}
    vs = sorted(f for f in d.glob("*.v"))
    if not vs:
        return {"design": design, "error": "no netlist"}
    src = max(vs, key=lambda f: f.stat().st_size)
    orig_text = src.read_text(errors="ignore")
    insts = parse_instances(orig_text)
    ports = module_ports(orig_text)
    # tag/dir key: "r<n>" for a radius sweep, "b<n>" for a host-cell budget sweep
    key = ("b%d" % budget) if budget is not None else ("r%d" % radius)
    if order != "nearest":
        key += "_" + order
    if abc != "maponly":
        key += "_" + abc
    if cover != 1.0:
        key += "_c%d" % round(100 * cover)

    tj_all = [i for i in insts if is_trojan(i[1])]
    if len(tj_all) < 3:
        return {"design": design, "error": "only %d Trojan cells" % len(tj_all)}
    unknown = sorted({c for c, n, _ in tj_all if not known(c)})
    if unknown:
        return {"design": design, "error": "unknown Trojan cell types %s" % unknown}
    tj_comb = [i for i in tj_all if not FF_TYPE.search(i[0])]
    if not tj_comb:
        return {"design": design, "error": "Trojan is pure sequential"}

    region, drivers, readers = region_indices(insts, radius, budget,
                                             order)[:3]
    n_host_in_region = sum(1 for i in region if not is_trojan(insts[i][1]))
    n_host_total = sum(1 for c, n, _ in insts
                       if not is_trojan(n) and not FF_TYPE.search(c))

    # Strip the _RS alias so a host built from AND2X1_RS matches the AND2X1
    # model DERIVED carries; the two are the same cell (RS232-T1100/T1500).
    host_counts = collections.Counter(
        re.sub(r"_RS$", "", c) for c, n, _ in insts if not is_trojan(n))
    camolib = AC.PALETTES[palette]
    if camolib == "profiled":
        camolib = AC.build_profiled_lib(design, host_counts)
    elif camolib == "hostonly":
        # `cover` < 1 keeps only the host's most frequent cell types, in
        # descending frequency, until they account for that share of the host.
        # It narrows what the mapper may use WITHOUT buying a single extra host
        # cell, so under a tight budget it is the one lever that is free.
        camolib, why = AC.build_hostonly_lib(design, host_counts, cover, None)
        if camolib is None:
            return {"design": design, "error": why}

    mod, rev, tj_out_pins, host_out_pins, in_pins, iface = emit_region_module(
        insts, region, drivers, readers, ports)
    AC.WORK.mkdir(parents=True, exist_ok=True)
    tag = "%s_%s" % (design, key)
    tj_orig_path = AC.WORK / ("%s_blorig.v" % tag)
    camo_path = AC.WORK / ("%s_blcamo.v" % tag)
    tj_orig_path.write_text(mod)
    if camo_path.exists():
        camo_path.unlink()

    rc, cout = AC.camouflage(tj_orig_path, camo_path, tag, camolib, abc)
    if rc != 0 or not camo_path.exists():
        err = next((l for l in cout.splitlines() if l.startswith("ERROR")),
                   "camouflage failed")
        return {"design": design, "error": err[:160]}
    ok, det = AC.prove_equivalent(tj_orig_path, camo_path, tag)
    if not ok:
        return {"design": design, "error": "NOT equivalent; dropped", "equiv": det}

    cells, assigns = AC.read_camo_cells(camo_path)
    cone_names, core_names, ldiag = label_core_cone(
        cells, assigns, tj_out_pins, host_out_pins, in_pins)
    # Trojan flip-flops passed through: they keep their trojan_ name in the host
    # text and are unambiguously Trojan; add them to both label sets.
    tj_ff_names = {n.lstrip("\\") for c, n, _ in tj_all if FF_TYPE.search(c)}
    cone_names |= tj_ff_names
    core_names |= tj_ff_names
    if not cone_names:
        return {"design": design, "error": "no Trojan cell after mapping",
                "label": ldiag}

    try:
        attacked = splice_region(orig_text, {insts[i][1].lstrip("\\") for i in region},
                                 cells, assigns, rev, design)
    except RuntimeError as e:
        return {"design": design, "error": str(e)}

    outd = OUT_NETLISTS / key
    outd.mkdir(parents=True, exist_ok=True)
    outp = outd / ("%s_blend.v" % design)
    outp.write_text(attacked)

    att = parse_instances(attacked)
    tj_before, ho_before = famhist(insts, {n.lstrip("\\") for c, n, _ in tj_all})
    tj_after, ho_after = famhist(att, cone_names)
    return {
        "design": design, "radius": radius, "budget": budget,
        "netlist": str(outp),
        "labels": {"cone": sorted(cone_names), "core": sorted(core_names)},
        "before": dict(cells=len(insts), trojan=len(tj_all)),
        "after": dict(cells=len(att), trojan_cone=len(cone_names),
                      trojan_core=len(core_names)),
        "region_host_cells": n_host_in_region,
        "host_comb_cells": n_host_total,
        "host_diff_frac": (n_host_in_region / n_host_total) if n_host_total else 0.0,
        "interface": iface, "label": ldiag,
        "equiv_points": det.get("points"),
        "l1_before": round(AC.l1(tj_before, ho_before) or 0.0, 4),
        "l1_after": round(AC.l1(tj_after, ho_after) or 0.0, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", default="0,1,2,3,5")
    ap.add_argument("--budgets", default="",
                    help="comma list of host-cell budgets; when set, the region "
                         "is the Trojan plus at most that many nearest HOST "
                         "cells (fine control over host disturbance), and radii "
                         "is ignored. Writes attack_local_blend_b<N>.json.")
    ap.add_argument("--palette", default="hostonly",
                    choices=list(AC.PALETTES))
    ap.add_argument("--designs", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.designs:
        names = [x for x in args.designs.split(",") if x]
    else:
        from gnn4ht_published_tables import DESIGNS
        names = list(DESIGNS)

    if args.budgets:
        specs = [("b", int(x)) for x in args.budgets.split(",")]
    else:
        specs = [("r", int(x)) for x in args.radii.split(",")]

    for kind, val in specs:
        key = "%s%d" % (kind, val)
        p = LOGS / ("attack_local_blend_%s.json" % key)
        archive_log(str(p))
        out = {"kind": kind, "value": val, "palette": args.palette,
               "designs": names, "complete": False, "per_design": {}}
        print("\n===== %s %d =====" % ("radius" if kind == "r" else "budget",
                                       val), flush=True)
        print("%-22s%7s%7s%7s%9s%9s%9s"
              % ("design", "cone", "core", "hostR", "host%", "L1 b", "L1 a"),
              flush=True)
        for n in names:
            try:
                if kind == "b":
                    r = one(n, 0, args.palette, args.verbose, budget=val)
                else:
                    r = one(n, val, args.palette, args.verbose)
            except Exception as e:
                r = {"design": n, "error": "%s: %s" % (type(e).__name__, e)}
            out["per_design"][n] = r
            json.dump(out, open(p, "w"), indent=1, default=float)
            if "error" in r:
                print("%-22s  ERROR  %s" % (n, r["error"][:60]), flush=True)
                continue
            print("%-22s%7d%7d%7d%8.1f%%%9.3f%9.3f"
                  % (n, r["after"]["trojan_cone"], r["after"]["trojan_core"],
                     r["region_host_cells"], 100 * r["host_diff_frac"],
                     r["l1_before"], r["l1_after"]), flush=True)
        out["complete"] = True
        json.dump(out, open(p, "w"), indent=1, default=float)
        print("-> %s" % p, flush=True)


if __name__ == "__main__":
    main()
