"""Construct the Trojan-free counterpart of a marked gate-level netlist, and
prove the construction is right before anything is measured on it.

Why this is needed.  Trust-Hub ships the gate-level families as one netlist with
the Trojan already inlined; there is no TjFree beside it.  Route B in
An earlier approach recovers labels under an optimizing flow by
differencing a Trojan-free run against a Trojan-inserted one, and it therefore
needs a TjFree that does not exist.

How the Trojan attaches.  In every gate-level design here the Trojan splits into
a trigger, which computes one rare condition from host signals, and a payload,
which is a small number of cells that sit between a host signal and its
consumers and pass it through unchanged until the trigger fires:

    RS232-T1000  AND2X1 (.A(iCTRL), .B(xmit_doneH_temp), .Y(xmit_doneH))
    s38417-T200  OR2X1  (.IN1(Tj_Trigger), .IN2(n4149), .Q(n4149_Tj_Payload))
    s15850-T100  MUX21X2(.IN1(g4207_Payload), .IN2(n1936), .S(Trigger_select),
                         .Q(g4207))

So TjFree is obtained by holding the trigger at the value that makes every
payload cell transparent, and letting constant propagation delete the rest of
the Trojan.  This does not touch the host, and no cell is excluded from
optimization, which is the trap section 2 of the plan warns about.

Finding that value without hand-reading each design.  Try both.  Each candidate
gives a netlist; the right one is decided by a test the design cannot fake:

  **Siblings share a host.**  The nine RS232 designs are nine different Trojans
  in one uart; s35932, s38417 and s38584 have three each.  If a tie value is
  correct, the TjFree netlists of every sibling in a family must be identical to
  each other, because they are then the same host circuit through the same
  deterministic flow.  If a tie value is wrong, the payload is left driving a
  constant and the netlists diverge.  The test is therefore not "does this look
  right" but "do independently constructed reconstructions of the same host
  agree", which is much harder to pass by accident.

A family whose siblings do not agree is reported and excluded rather than
patched.  Nothing here writes into the benchmark.

Usage:
    python code/lib/netlist_edit.py --family RS232
    python code/lib/netlist_edit.py --all
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from label_recovery import (  # noqa: E402
    FILELISTS, LOGS, MARKED, WORK, design_files, run_yosys,
)

INST = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)\s+(\\?[A-Za-z_][A-Za-z0-9_\\/\[\]\.]*)\s*"
    r"\(([^;]*?)\)\s*;",
    re.M | re.S,
)
CONN = re.compile(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]*?)\s*\)")


def parse_instances(text):
    """[(cell_type, inst_name, [(pin, net), ...]), ...] for one netlist."""
    out = []
    body = re.sub(r"//[^\n]*", "", text)
    for m in INST.finditer(body):
        ctype, name = m.group(1), m.group(2)
        if ctype in ("module", "endmodule", "input", "output", "wire",
                     "reg", "assign", "parameter", "supply0", "supply1"):
            continue
        conns = [(p, n.strip()) for p, n in CONN.findall(m.group(3))]
        if conns:
            out.append((ctype, name, conns))
    return out


def module_ports(text):
    """Declared input/output/inout names, bit indices stripped.

    A payload frequently drives a module output directly rather than another
    cell -- RS232-T1000's Trojan gates xmit_doneH, which is a port -- so a
    payload net is not always one some other cell reads.  Missing this found
    one payload cell of three in that design and none at all in eight others.
    """
    names = set()
    for m in re.finditer(r"\b(input|output|inout)\b([^;]*);", text):
        body = re.sub(r"\[[^\]]*\]", " ", m.group(2))
        for tok in re.split(r"[,\s]+", body):
            tok = tok.strip().lstrip("\\")
            if tok and tok not in ("wire", "reg", "signed"):
                names.add(tok)
    return names


def trojan_analysis(text):
    """Which nets the Trojan drives, and which of those leave the Trojan.

    A payload net is a Trojan-driven net that host logic consumes or that is a
    module port; the nets feeding those payload cells from inside the Trojan
    are the trigger nets to hold constant.
    """
    insts = parse_instances(text)
    ports = module_ports(text)
    tj = [i for i in insts if "trojan" in i[1].lower()]
    host = [i for i in insts if "trojan" not in i[1].lower()]

    # A cell's output pin is whichever pin name the library uses for it. Rather
    # than encode the library, take the net that no other pin of the same cell
    # shares and that some other cell reads -- but the reliable signal here is
    # the pin name, and these libraries use Y, Q, QN, ZN or Z for outputs.
    OUTPINS = {"Y", "Q", "QN", "Z", "ZN", "O", "OUT"}

    def outs(inst):
        return [n for p, n in inst[2] if p.upper() in OUTPINS]

    def ins(inst):
        return [n for p, n in inst[2] if p.upper() not in OUTPINS]

    tj_driven = {n for i in tj for n in outs(i)}
    host_read = {n for i in host for n in ins(i)}
    leaves = host_read | {n for n in tj_driven
                          if re.sub(r"\[[^\]]*\]", "", n).lstrip("\\") in ports}
    payload_nets = sorted(tj_driven & leaves)
    payload_cells = [i for i in tj if set(outs(i)) & set(payload_nets)]
    trigger_nets = sorted({n for i in payload_cells for n in ins(i)}
                          & tj_driven)
    return {
        "trojan_cells": len(tj),
        "payload_nets": payload_nets,
        "payload_cells": [i[1] for i in payload_cells],
        "trigger_nets": trigger_nets,
    }


def write_tjfree(src_text, trigger_nets, values):
    """Hold each trigger net at its given constant; drop the Trojan's drivers.

    The Trojan cells that drive the held nets are removed so the constant is
    not double-driven. Everything else the Trojan computes is left in place and
    is deleted by the synthesizer's own constant propagation, which is what
    makes this a logic transformation rather than a hand edit.
    """
    text = src_text
    insts = parse_instances(text)
    OUTPINS = {"Y", "Q", "QN", "Z", "ZN", "O", "OUT"}
    drivers = set()
    for ctype, name, conns in insts:
        if "trojan" not in name.lower():
            continue
        if any(p.upper() in OUTPINS and n in trigger_nets for p, n in conns):
            drivers.add(name)

    # Delete only the cells that drive a held net; the rest of the Trojan is
    # left for constant propagation to remove.
    def drop(m):
        return "" if m.group(2) in drivers else m.group(0)

    text = INST.sub(drop, text)

    assigns = "\n".join(f"  assign {n} = 1'b{v} ;"
                        for n, v in zip(trigger_nets, values))
    i = text.rfind("endmodule")
    return text[:i] + assigns + "\n" + text[i:]


def build_one(design, values, tag):
    """Synthesize one TjFree candidate with the full optimizing flow."""
    top, files = design_files(design)
    src = [Path(f) for f in files if f.lower().endswith(".v")]
    if len(src) != 1:
        return None, f"{design}: expected one source file, got {len(src)}"
    info = trojan_analysis(src[0].read_text(errors="ignore"))
    if not info["trigger_nets"]:
        return None, f"{design}: no trigger net found"
    WORK.mkdir(parents=True, exist_ok=True)
    free_v = WORK / f"{design}_tjfree_{tag}.v"
    free_v.write_text(write_tjfree(src[0].read_text(errors="ignore"),
                                   info["trigger_nets"], values))
    out_v = WORK / f"{design}_tjfree_{tag}_syn.v"
    if out_v.exists():
        out_v.unlink()
    text, dt, err = run_yosys([str(free_v)], top, out_v, "full",
                              f"{design}_free_{tag}")
    if err:
        return None, f"{design}: {err[:100]}"
    return {"sha": hashlib.sha256(text.encode()).hexdigest()[:16],
            "cells": len(re.findall(
                r"^\s*\\?(and|or|nand|nor|xor|xnor|not|buf|dff)\s", text, re.M)),
            "seconds": dt, "info": info, "values": list(values)}, None


def family_of(design):
    return design.split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    designs = sorted(t.stem for t in FILELISTS.glob("*.top"))
    designs = [d for d in designs if not d.startswith(("AES", "PIC"))]
    if args.family:
        designs = [d for d in designs if family_of(d) == args.family]

    fams = defaultdict(list)
    for d in designs:
        fams[family_of(d)].append(d)

    results = {}
    for fam, members in sorted(fams.items()):
        print(f"\n=== {fam}: {len(members)} designs sharing one host ===")
        best = {}
        for d in members:
            top, files = design_files(d)
            src = [Path(f) for f in files if f.lower().endswith(".v")]
            info = trojan_analysis(src[0].read_text(errors="ignore"))
            nt = len(info["trigger_nets"])
            print(f"  {d:<22} {info['trojan_cells']:>4} trojan cells, "
                  f"{len(info['payload_cells'])} payload, {nt} trigger net(s)")
            if nt == 0 or nt > 3:
                print("      skipped: no usable trigger net")
                continue
            cands = []
            for values in itertools.product((0, 1), repeat=nt):
                tag = "".join(str(v) for v in values)
                r, err = build_one(d, values, tag)
                if err:
                    print(f"      tie {tag}: {err[-70:]}")
                    continue
                cands.append(r)
                print(f"      tie {tag}: {r['cells']:>6} cells  sha {r['sha']}")
            if cands:
                best[d] = cands

        # the sibling-agreement test
        shas = defaultdict(list)
        for d, cands in best.items():
            for c in cands:
                shas[c["sha"]].append((d, "".join(map(str, c["values"]))))
        agreed = {s: v for s, v in shas.items()
                  if len({d for d, _ in v}) == len(best) and len(best) > 1}
        print(f"  -> {len(best)} designs reconstructed; "
              f"{len(agreed)} netlist(s) common to all of them")
        for s, v in agreed.items():
            n = next(c["cells"] for cands in best.values()
                     for c in cands if c["sha"] == s)
            print(f"     AGREED host netlist {s}: {n} cells, ties "
                  f"{ {d: t for d, t in v} }")
        results[fam] = {
            "designs": {d: [{k: c[k] for k in ("sha", "cells", "values")}
                            for c in cands] for d, cands in best.items()},
            "agreed": {s: dict(v) for s, v in agreed.items()},
        }

    LOGS.mkdir(parents=True, exist_ok=True)
    out = LOGS / "tjfree_construction.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n-> {out}")

    ok = [f for f, r in results.items() if r["agreed"]]
    print(f"\nfamilies whose siblings agree on one host netlist: "
          f"{len(ok)} of {len(results)}  {ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
