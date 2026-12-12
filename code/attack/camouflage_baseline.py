"""The attack: camouflage a hand-inserted Trojan so it is drawn from the host's
own cell vocabulary, then splice it back into the untouched host.

This is the advisor's recipe: co-synthesize the
Trojan the way the host was synthesized, extract it, and re-insert it into the
original design. The insertion fingerprint version 3 measures -- Trojan cells
avoiding the composite cells (AOI/OAI/AO/OA) the host is full of -- exists
because the Trojan was hand-mapped, not synthesized. An attacker who instead
runs the Trojan through an ordinary area-driven technology mapping removes that
tell, at no cost to what the Trojan does.

WHAT THIS SCRIPT DOES, per design, from build/work/marked:
  1. carve the marked `trojan_` cells out as a standalone module, with the nets
     that cross the Trojan/host boundary as its ports;
  2. re-synthesize that module against a Liberty view of the same cell library
     the host uses (lib/trusthub_camo.lib), area-driven, so the mapper reaches
     for composite cells -- `abc -liberty`;
  3. PROVE the result equivalent to the original Trojan (Yosys equiv). A design
     whose camouflage does not verify is dropped, not patched -- the same
     completeness discipline the paper holds Trust-Hub to;
  4. splice the camouflaged cells back at the same boundary nets, leaving every
     host cell byte-identical and every camouflaged cell named `trojan_*` so the
     labels stay exact by construction.

The output is a drop-in benchmark, benchmark_attacked/marked/<design>/, that the
existing vendor-cell parser and fingerprint probe read unchanged.

WHY EQUIVALENCE IS LOAD-BEARING. An attack that changes the Trojan's function
is not an attack on a Trojan detector; it is a different circuit. The proof is
the guarantee that the camouflage is free.

Usage:
    python code/attack/camouflage_baseline.py --design RS232-T1000 --verbose
    python code/attack/camouflage_baseline.py --all
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from netlist_edit import parse_instances, module_ports, INST  # noqa: E402
from label_recovery import OSS, yosys_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# benchmark/construction was renamed to build/ when the tree was tidied; these
# paths were left pointing at the old names, so this script could not find its
# cell models or its palettes and could not run at all. The published Trust-Hub
# numbers predate the rename and are unaffected -- their logs are on disk -- but
# nothing here was re-runnable until this was fixed.
MARKED = ROOT / "build" / "work" / "marked"
LIB = ROOT / "build" / "lib"
LIBCELLS = [LIB / "trusthub_cells.v", LIB / "trusthub_cells_extra.v"]
PALETTES = {"full": LIB / "trusthub_camo.lib",
            "complex": LIB / "trusthub_camo_complex.lib",
            "profiled": "profiled",
            # only the cell types this host actually contains; see
            # build_hostonly_lib for why it cannot be built from CELLDEFS
            "hostonly": "hostonly"}
OUT_BENCH = ROOT / "benchmark_attacked" / "marked"
WORK = ROOT / "experiments" / "logs" / "_attack"
LOGS = ROOT / "experiments" / "logs"

OUTPINS = {"Y", "Q", "QN", "Z", "ZN", "O", "OUT", "SO", "CO", "C1"}
CONST = re.compile(r"^\d*'[bhd]?[0-9a-fxzA-FXZ_]+$|^\d+$")
FF_TYPE = re.compile(r"DFF|LAT", re.I)

# Complexity-driven base area (um^2, Nangate-45-like) and Liberty pin/function
# text for every cell the camouflage mapper is allowed to choose from. Used
# directly by the "full" and "complex" fixed palettes above, and as the base
# that the "profiled" palette (build_profiled_lib, below) scales per design.
CELLDEFS = {
    "INVX1":   (0.532, 'pin(A){direction:input;} pin(Y){direction:output; function:"A\'";}'),
    "BUFX1":   (0.798, 'pin(A){direction:input;} pin(Y){direction:output; function:"A";}'),
    "AND2X1":  (1.064, 'pin(A){direction:input;} pin(B){direction:input;} pin(Y){direction:output; function:"A*B";}'),
    "OR2X1":   (1.064, 'pin(A){direction:input;} pin(B){direction:input;} pin(Y){direction:output; function:"A+B";}'),
    "NAND2X1": (0.798, 'pin(A){direction:input;} pin(B){direction:input;} pin(Y){direction:output; function:"(A*B)\'";}'),
    "NOR2X1":  (0.798, 'pin(A){direction:input;} pin(B){direction:input;} pin(Y){direction:output; function:"(A+B)\'";}'),
    "XOR2X1":  (1.596, 'pin(A){direction:input;} pin(B){direction:input;} pin(Y){direction:output; function:"(A^B)";}'),
    "XNOR2X1": (1.596, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(Q){direction:output; function:"(IN1^IN2)\'";}'),
    "NAND3X1": (1.064, 'pin(A){direction:input;} pin(B){direction:input;} pin(C){direction:input;} pin(Y){direction:output; function:"(A*B*C)\'";}'),
    "NAND4X1": (1.330, 'pin(A){direction:input;} pin(B){direction:input;} pin(C){direction:input;} pin(D){direction:input;} pin(Y){direction:output; function:"(A*B*C*D)\'";}'),
    "OR4X1":   (1.596, 'pin(A){direction:input;} pin(B){direction:input;} pin(C){direction:input;} pin(D){direction:input;} pin(Y){direction:output; function:"(A+B+C+D)";}'),
    "AOI21X1": (0.798, 'pin(A0){direction:input;} pin(A1){direction:input;} pin(B0){direction:input;} pin(Y){direction:output; function:"((A0*A1)+B0)\'";}'),
    "AOI22X1": (1.064, 'pin(A0){direction:input;} pin(A1){direction:input;} pin(B0){direction:input;} pin(B1){direction:input;} pin(Y){direction:output; function:"((A0*A1)+(B0*B1))\'";}'),
    "OAI21X1": (0.798, 'pin(A0){direction:input;} pin(A1){direction:input;} pin(B0){direction:input;} pin(Y){direction:output; function:"((A0+A1)*B0)\'";}'),
    "OAI22X1": (1.064, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(IN3){direction:input;} pin(IN4){direction:input;} pin(QN){direction:output; function:"((IN1+IN2)*(IN3+IN4))\'";}'),
    "AO21X1":  (1.064, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(IN3){direction:input;} pin(Q){direction:output; function:"((IN1*IN2)+IN3)";}'),
    "AO22X1":  (1.330, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(IN3){direction:input;} pin(IN4){direction:input;} pin(Q){direction:output; function:"((IN1*IN2)+(IN3*IN4))";}'),
    "OA21X1":  (1.064, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(IN3){direction:input;} pin(Q){direction:output; function:"((IN1+IN2)*IN3)";}'),
    "OA22X1":  (1.330, 'pin(IN1){direction:input;} pin(IN2){direction:input;} pin(IN3){direction:input;} pin(IN4){direction:input;} pin(Q){direction:output; function:"((IN1+IN2)*(IN3+IN4))";}'),
}

# How strongly a cell absent from the host is penalized relative to one the
# host uses heavily. Chosen once, before any AUC was looked at, as "roughly an
# order of magnitude", not tuned against the detector's score.
PROFILE_ALPHA = 20.0


def build_profiled_lib(design, host_counts):
    """A Liberty file whose area costs make ABC prefer exactly the cell types
    this specific host design already uses, and avoid the ones it does not.

    This is not fitting the attack to a detector's score -- no detector result
    is read before this runs. It is a real attacker's cheapest reconnaissance
    step: the host netlist is sitting right there, so is its cell-type
    histogram, and using it to steer the mapper costs nothing extra. A fixed,
    generic palette (the "full" and "complex" options above) is what an
    attacker gets for free without even that much effort; this is what one
    gets for doing the recon any competent attacker would do anyway.
    """
    lines = [f"library(trusthub_camo_profiled) {{",
             "  technology(cmos);", "  delay_model : table_lookup;", ""]
    for cell, (base, pins) in CELLDEFS.items():
        freq = host_counts.get(cell, 0)
        area = round(base * (1 + PROFILE_ALPHA / (freq + 1)), 3)
        lines.append(f"  cell({cell}) {{ area: {area}; {pins} }}")
    lines.append("}")
    path = WORK / f"{design}_profiled.lib"
    path.write_text("\n".join(lines))
    return path


MODULE_RE = re.compile(
    r"^module\s+(\w+)\s*\(([^)]*)\)\s*;\s*assign\s+(\w+)\s*=\s*(.+?);\s*endmodule",
    re.M | re.S)
MUX_RE = re.compile(r"^\s*(\w+)\s*\?\s*(\w+)\s*:\s*(\w+)\s*$")


def derive_cells_from_models():
    """Liberty pin/function text for every combinational cell in the benchmark.

    WHY DERIVE RATHER THAN CURATE. CELLDEFS above is a generic palette of
    nineteen cells, and it is not what these hosts are built from: s35932's host
    uses twelve cell types of which only two appear in CELLDEFS -- the rest are
    drive-strength variants (INVX0, NOR2X0, NBUFFX2) and composites (AO221X1,
    XOR3X1) it does not carry. A library restricted to a host's own vocabulary
    therefore cannot be assembled from CELLDEFS; it has to come from the models
    the benchmark actually ships.

    Those models are one-line continuous assignments in lib/trusthub_cells.v and
    lib/trusthub_cells_extra.v, and every one of them was separately proved. This
    reads them and rewrites the Verilog operators into Liberty's: ~ becomes !,
    & becomes *, | becomes +, and a conditional becomes its sum of products. It
    is a transcription of a proved model, not a guess from a cell's name, which
    for INVX0 -- whose output pin is called QN -- would have been the wrong way
    round.

    Sequential cells and the two multi-output adders are skipped: the attack
    leaves flip-flops untouched by construction, and a multi-output cell needs a
    Liberty form this mapper path does not emit.

    -> {cell name: (arity, liberty pin/function text)}
    """
    out = {}
    for f in LIBCELLS:
        if not f.exists():
            continue
        for name, ports, opin, expr in MODULE_RE.findall(f.read_text()):
            if "reg" in ports or "always" in expr:
                continue
            ins = []
            for chunk in ports.split(","):
                w = chunk.split()
                if not w:
                    continue
                if w[0] == "output" or (ins and w[0] not in ("input",)
                                        and opin == w[-1]):
                    continue
                ins.append(w[-1])
            ins = [i for i in ins if i != opin]
            if not ins:
                continue
            e = " ".join(expr.split())
            m = MUX_RE.match(e)
            if m:
                s, b, a = m.groups()
                e = f"({s}*{b})+(!{s}*{a})"
            else:
                e = e.replace("~", "!").replace("&", "*").replace("|", "+")
            if any(ch in e for ch in "?:{}"):
                continue
            # A multi-output cell has two assigns, and MODULE_RE's non-greedy
            # body swallows BOTH: FADDX1 comes out as
            #   function:"A ^ B ^ CI; assign CO = (A * B) + (CI * (A ^ B))"
            # which ABC rejects with `Mio_ParseFormula(): cannot find var`,
            # aborting the whole mapping. The docstring above has always said
            # the two adders are skipped; this is the line that skips them.
            # Measured 2026-09-13: it affects HADDX1 and FADDX1 only, and no
            # host in any scored design contains either, so no existing number
            # moves -- what it unblocks is the four Ethernet hosts, whose host
            # does contain a full adder and which could not be mapped at all.
            if "assign" in e:
                continue
            base = CELLDEFS[name][0] if name in CELLDEFS else 0.266 * (len(ins) + 1)
            pins = " ".join(f"pin({i}){{direction:input;}}" for i in ins)
            out[name] = (len(ins), round(base, 3),
                         f'{pins} pin({opin}){{direction:output; '
                         f'function:"{e}";}}')
    return out


DERIVED = None


def build_hostonly_lib(design, host_counts, cover=1.0, topk=None):
    """A Liberty file holding ONLY the cell types this host actually contains.

    build_profiled_lib prices a foreign cell twenty-one times dearer; this one
    does not offer it at all, which is the difference between steering the
    mapper and restricting it.

    Two ways to narrow it further, and they are not the same experiment.
    `cover` keeps types in descending frequency until they account for that
    share of the host. `topk` keeps exactly that many types, which is what the
    halving ladder in cover_best.py walks: all of them, then half, then half
    again, down to three. A conclusion drawn from one does not transfer to the
    other, so both are available and each run records which it used.

    -> (path, None) or (None, reason).
    """
    global DERIVED
    if DERIVED is None:
        DERIVED = derive_cells_from_models()
    present = [(c, n) for c, n in host_counts.items() if n > 0]
    total = sum(n for _, n in present)
    if not total:
        return None, "the host has no cells"
    if topk is not None:
        # Only modeled types can be emitted, so k counts those: including a
        # host's flip-flops in k would silently give a narrower library than
        # was asked for.
        modeled = [(c, n) for c, n in present if c in DERIVED]
        chosen = [c for c, _ in
                  sorted(modeled, key=lambda x: (-x[1], x[0]))[:topk]]
        keep = {c: DERIVED[c] for c in chosen}
        return _emit_hostonly(design, keep, host_counts)
    chosen, acc = [], 0
    for c, n in sorted(present, key=lambda x: (-x[1], x[0])):
        if acc / total >= cover:
            break
        chosen.append(c)
        acc += n
    keep = {c: DERIVED[c] for c in chosen if c in DERIVED}
    return _emit_hostonly(design, keep, host_counts)


def _emit_hostonly(design, keep, host_counts):
    """Write the Liberty for `keep`, after checking it can express anything."""
    if not keep:
        return None, "no host cell type has a combinational functional model"
    fams = {family_of(c) for c in keep}
    if not (fams & {"nand", "nor", "aoi", "oai"}
            or ("not" in fams and fams & {"and", "or", "ao", "oa"})):
        return None, ("host vocabulary is not functionally complete: "
                      + " ".join(sorted(fams)))
    lines = ["library(trusthub_camo_hostonly) {", "  technology(cmos);",
             "  delay_model : table_lookup;", ""]
    for cell, (k, base, pins) in sorted(keep.items()):
        area = round(base * (1 + PROFILE_ALPHA / (host_counts[cell] + 1)), 3)
        lines.append(f"  cell({cell}) {{ area: {area}; {pins} }}")
    lines.append("}")
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"{design}_hostonly.lib"
    path.write_text("\n".join(lines))
    return path, None


def family_of(cell):
    """Functional family of a vendor cell name, for the completeness check."""
    c = cell.upper()
    for pat, grp in (("AOI", "aoi"), ("OAI", "oai"), ("AO", "ao"),
                     ("OA", "oa"), ("NAND", "nand"), ("NOR", "nor"),
                     ("XNOR", "xnor"), ("XOR", "xor"), ("MUX", "mux"),
                     ("MX", "mux"), ("INV", "not"), ("NBUFF", "buf"),
                     ("BUF", "buf"), ("AND", "and"), ("OR", "or")):
        if pat in c:
            return grp
    return "other"

# The exact vendor-cell vocabulary this benchmark is built from (every module
# defined in lib/trusthub_cells.v and lib/trusthub_cells_extra.v). A Trojan
# that instantiates anything outside this set -- e.g. the DesignWare
# incrementer instances two of the s38584 Trojans carry -- cannot be given a
# functional model for the equivalence proof, so it is excluded rather than
# guessed at.
KNOWN_CELLS = {
    "AND2X1", "AND2X2", "AND3X1", "AND3X4", "AND4X1", "AO21X1", "AO221X1",
    "AO222X1", "AO22X1", "AOI21X1", "AOI221X1", "AOI222X1", "AOI22X1",
    "BUFX1", "DFFARX1", "DFFNX2", "DFFX2", "FADDX1", "HADDX1", "INVX0",
    "INVX1", "INVX8", "ISOLANDX1", "LSDNENX1", "LSDNX1", "MUX21X1",
    "MUX21X2", "MUX41X1", "MX2X1", "NAND2X0", "NAND2X1", "NAND3X0",
    "NAND3X1", "NAND3X4", "NAND4X0", "NAND4X1", "NBUFFX2", "NOR2X0",
    "NOR2X1", "NOR2X2", "NOR3X0", "NOR3X1", "NOR4X0", "NOR4X1", "OA21X1",
    "OA221X1", "OA222X1", "OA22X1", "OAI21X1", "OAI221X1", "OAI222X1",
    "OAI22X1", "OR2X1", "OR3X1", "OR4X1", "RDFFNX1", "RDFFX1", "SDFFARX1",
    "SDFFASRX1", "SDFFASX1", "SDFFSRX1", "SDFFX1", "XNOR2X1", "XNOR3X1",
    "XOR2X1", "XOR3X1",
}


def yrun(script, tag, timeout=1800):
    WORK.mkdir(parents=True, exist_ok=True)
    sf = WORK / f"_{tag}.ys"
    sf.write_text(script)
    p = subprocess.run([str(OSS / "bin" / "yosys.exe"), "-s", str(sf)],
                       env=yosys_env(), capture_output=True, text=True,
                       timeout=timeout, errors="ignore")
    return p.returncode, p.stdout + p.stderr


def largest_v(design):
    d = MARKED / design
    vs = [f for f in d.glob("*.v")]
    return max(vs, key=lambda f: f.stat().st_size) if vs else None


def is_const(net):
    return bool(CONST.match(net.strip()))


def interface(insts):
    """Trojan boundary: inputs from host, outputs to host, and internal nets.

    A net driven by a Trojan cell and read anywhere outside the Trojan cell set
    (a host cell, or a module output port) is an output; a net a Trojan cell
    reads that no Trojan cell drives is an input; the rest are internal.
    """
    tj = [i for i in insts if "trojan" in i[1].lower()]
    host = [i for i in insts if "trojan" not in i[1].lower()]

    def outs(i):
        return [n for p, n in i[2] if p.upper() in OUTPINS]

    def ins(i):
        return [n for p, n in i[2] if p.upper() not in OUTPINS]

    tj_driven, tj_read = set(), set()
    for i in tj:
        tj_driven |= {n for n in outs(i) if not is_const(n)}
        tj_read |= {n for n in ins(i) if not is_const(n)}
    host_read = set()
    for i in host:
        host_read |= set(ins(i))
    return tj, tj_driven, tj_read, host_read


def base(net):
    return re.sub(r"\[[^\]]*\]", "", net).strip().lstrip("\\")


def emit_tj_module(tj, tj_driven, tj_read, host_read, ports):
    """Write the Trojan as a module with generic ports, and the reverse map.

    Every boundary net becomes a generic port name (pin_iN / pin_oN) so bit
    selects and escaped names never reach the module header; the reverse map
    carries the real net back for the splice. Constants pass through untouched.
    """
    portbits = set(ports)
    outputs = sorted(n for n in tj_driven
                     if (n in host_read) or (base(n) in portbits))
    inputs = sorted(n for n in tj_read if n not in tj_driven)
    internal = sorted(n for n in tj_driven if n not in outputs)

    sym, rev = {}, {}
    for k, n in enumerate(inputs):
        sym[n] = f"pin_i{k}"; rev[f"pin_i{k}"] = n
    for k, n in enumerate(outputs):
        sym[n] = f"pin_o{k}"; rev[f"pin_o{k}"] = n
    for k, n in enumerate(internal):
        sym[n] = f"w{k}"

    def loc(net):
        return net if is_const(net) else sym[net]

    lines = []
    plist = [sym[n] for n in inputs] + [sym[n] for n in outputs]
    lines.append(f"module tj_orig({', '.join(plist)});")
    if inputs:
        lines.append("  input " + ", ".join(sym[n] for n in inputs) + ";")
    if outputs:
        lines.append("  output " + ", ".join(sym[n] for n in outputs) + ";")
    if internal:
        lines.append("  wire " + ", ".join(sym[n] for n in internal) + ";")
    for ctype, name, conns in tj:
        pins = ", ".join(f".{p}({loc(n)})" for p, n in conns)
        lines.append(f"  {ctype} {name.lstrip(chr(92))} ({pins});")
    lines.append("endmodule\n")
    return "\n".join(lines), rev, dict(inputs=inputs, outputs=outputs,
                                       internal=internal)


# Yosys's default ABC pass for -liberty finishes in &nf, the supergate mapper,
# and that mapper aborts with return code -2 when the library contains no buffer
# cell. A library restricted to one host's own vocabulary often does not, so the
# classic SOP-based `map`, which has no such requirement, is used instead. It is
# selected per run rather than per design, so every design in a run is mapped by
# the same mapper and the only thing that differs between runs is the palette.
ABC_SCRIPTS = {
    "default": 'abc -liberty "{lib}"',
    "classic": ('abc -liberty "{lib}" -script '
                '+strash;ifraig;scorr;dc2;dretime;strash;dch,-f;map;'),
}


def camouflage(tj_orig_path, camo_path, tag, camolib, abc="default"):
    """Area-driven technology mapping against the host's own cell library."""
    libs = " ".join(f'"{c.as_posix()}"' for c in LIBCELLS)
    script = f"""
read_verilog {libs}
read_verilog "{tj_orig_path.as_posix()}"
hierarchy -top tj_orig
proc
flatten
techmap
opt
{ABC_SCRIPTS[abc].format(lib=camolib.as_posix())}
opt_clean -purge
rename tj_orig tj_camo
write_verilog -noattr -noexpr -nohex -nodec "{camo_path.as_posix()}"
stat
"""
    rc, out = yrun(script, f"camo_{tag}")
    return rc, out


def prove_equivalent(tj_orig_path, camo_path, tag):
    """Yosys combinational equivalence between the original and camouflaged
    Trojan modules. Returns (ok, detail)."""
    libs = " ".join(f'"{c.as_posix()}"' for c in LIBCELLS)
    script = f"""
read_verilog {libs}
read_verilog "{tj_orig_path.as_posix()}"
read_verilog "{camo_path.as_posix()}"
hierarchy
proc
flatten tj_orig
flatten tj_camo
equiv_make tj_orig tj_camo equiv
hierarchy -top equiv
equiv_simple
equiv_status -assert
"""
    rc, out = yrun(script, f"equiv_{tag}")
    ok = rc == 0 and "Equivalence successfully proven" in out
    m = re.search(r"Found (\d+) equivalence points", out)
    npts = int(m.group(1)) if m else None
    return ok, {"rc": rc, "points": npts,
                "tail": "\n".join(out.splitlines()[-6:])}


CELLDEF = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s+(\S+)\s*\(([^;]*)\)\s*;",
                     re.M | re.S)
ASSIGN = re.compile(r"^\s*assign\s+([^=]+?)\s*=\s*([^;]+?)\s*;", re.M)


def read_camo_cells(camo_path):
    """Cells and assign statements of the camouflaged module."""
    text = camo_path.read_text(errors="ignore")
    body = text[text.find("module tj_camo"):]
    body = body[:body.find("endmodule")]
    cells = []
    for ctype, name, args in CELLDEF.findall(body):
        if ctype in ("module", "wire", "input", "output", "assign"):
            continue
        conns = re.findall(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]*?)\s*\)", args)
        cells.append((ctype, name, conns))
    assigns = [(l.strip(), r.strip()) for l, r in ASSIGN.findall(body)]
    return cells, assigns


def splice(design, orig_text, tj, camo_path, rev, verbose=False):
    """Replace the marked Trojan cells with the camouflaged ones.

    Host cells are left byte-identical. Camouflaged cells take the boundary net
    on each port from the reverse map and a fresh unique name for every internal
    net, and every camouflaged cell keeps a trojan_ prefix so the labels stay
    exact.
    """
    tj_names = {i[1].lstrip("\\") for i in tj}

    def drop(m):
        return "" if m.group(2).lstrip("\\") in tj_names else m.group(0)
    host_text = INST.sub(drop, orig_text)

    cells, assigns = read_camo_cells(camo_path)
    fresh = {}

    def remap(net):
        net = net.strip()
        if is_const(net):
            return net
        if net in rev:
            return rev[net]
        if net not in fresh:
            fresh[net] = f"\\_camo_{design}_{len(fresh)} "
        return fresh[net]

    out_cells = []
    for k, (ctype, name, conns) in enumerate(cells):
        pins = ", ".join(f".{p}({remap(n)})" for p, n in conns)
        out_cells.append(f"  {ctype} trojan_camo{k} ( {pins} );")
    # assign statements (buffers/constants the mapper left) -> explicit cells,
    # so every Trojan gate is a countable instance and the label set is complete
    for k, (lhs, rhs) in enumerate(assigns):
        l, r = remap(lhs), remap(rhs)
        if is_const(r):
            raise RuntimeError(f"{design}: constant-driven output {lhs}; "
                               "camouflage degenerated, dropping design")
        out_cells.append(f"  BUFX1 trojan_camobuf{k} ( .A({r}), .Y({l}) );")

    wire_decl = ""
    if fresh:
        wire_decl = "  wire " + ", ".join(fresh.values()) + ";\n"
    inject = wire_decl + "\n".join(out_cells) + "\n"
    i = host_text.rfind("endmodule")
    attacked = host_text[:i] + inject + host_text[i:]
    if verbose:
        print(f"    spliced {len(out_cells)} camouflaged cells, "
              f"{len(fresh)} fresh internal nets")
    return attacked


def celltype_mix(insts, which):
    from netlist_graph import family_of_cell
    c = Counter()
    for ctype, name, _ in insts:
        tj = "trojan" in name.lower()
        if which == "tj" and tj:
            c[family_of_cell(ctype)] += 1
        elif which == "host" and not tj:
            c[family_of_cell(ctype)] += 1
    return c


def l1(a, b):
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb:
        return None
    keys = set(a) | set(b)
    return sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in keys)


def attack_one(design, camolib, verbose=False, abc='default', cover=1.0,
               topk=None):
    """Camouflage the combinational part of the Trojan; leave any flip-flop
    exactly where it is.

    A Trust-Hub trigger built around a counter or an LFSR has flip-flops in
    it, and hand-mapping a whole module including its FF is a materially
    harder problem (scan enable/reset semantics) with real correctness risk
    if got wrong. It is also unnecessary: the FF is not what carries the
    cell-type fingerprint version 3 measures -- the vocabulary of FF cells is
    small and shared with the host's own registers -- the fingerprint is in
    the combinational logic around it. So the FF is left untouched, byte
    for byte, and only the comb cells the Trojan is built from go through
    camouflage-synthesis and the equivalence proof. This is done by treating
    every FF cell exactly like a host cell for boundary purposes: a net it
    reads or drives is as external to the comb block as one a host cell reads
    or drives.
    """
    src = largest_v(design)
    if src is None:
        return {"design": design, "error": "no netlist"}
    orig_text = src.read_text(errors="ignore")
    insts = parse_instances(orig_text)
    ports = module_ports(orig_text)

    tj_all = [i for i in insts if "trojan" in i[1].lower()]
    if len(tj_all) < 3:
        return {"design": design, "error": f"only {len(tj_all)} Trojan cells"}

    unknown = sorted({i[0] for i in tj_all if i[0] not in KNOWN_CELLS})
    if unknown:
        return {"design": design, "error": f"unknown/black-box cell type(s) "
                f"{unknown}; no functional model for the equivalence proof",
                "trojan_cells": len(tj_all)}

    host_counts = Counter(i[0] for i in insts if "trojan" not in i[1].lower())
    if camolib == "profiled":
        camolib = build_profiled_lib(design, host_counts)
    elif camolib == "hostonly":
        camolib, libwhy = build_hostonly_lib(design, host_counts, cover,
                                             topk)
        if camolib is None:
            return {"design": design, "error": libwhy,
                    "trojan_cells": len(tj_all)}

    ff_insts = [i for i in tj_all if FF_TYPE.search(i[0])]
    ff_names = {i[1] for i in ff_insts}
    if len(ff_insts) == len(tj_all):
        return {"design": design, "error": "Trojan is pure sequential logic, "
                "nothing for the combinational camouflage step to touch",
                "trojan_cells": len(tj_all)}

    insts_for_boundary = [(c, "hostff_passthrough", cc) if n in ff_names
                          else (c, n, cc) for c, n, cc in insts]
    tj, tj_driven, tj_read, host_read = interface(insts_for_boundary)

    WORK.mkdir(parents=True, exist_ok=True)
    tj_orig_path = WORK / f"{design}_tjorig.v"
    camo_path = WORK / f"{design}_tjcamo.v"

    mod, rev, iface = emit_tj_module(tj, tj_driven, tj_read, host_read, ports)
    tj_orig_path.write_text(mod)

    rc, cout = camouflage(tj_orig_path, camo_path, design, camolib, abc)
    if rc != 0 or not camo_path.exists():
        err = next((l for l in cout.splitlines() if l.startswith("ERROR")),
                   "camouflage failed")
        return {"design": design, "error": err[:160], "trojan_cells": len(tj_all)}

    ok, det = prove_equivalent(tj_orig_path, camo_path, design)
    if not ok:
        return {"design": design, "error": "NOT equivalent; dropped",
                "equiv": det, "trojan_cells": len(tj_all)}

    try:
        attacked = splice(design, orig_text, tj, camo_path, rev, verbose)
    except RuntimeError as e:
        return {"design": design, "error": str(e)}

    att_insts = parse_instances(attacked)
    tj_before = celltype_mix(insts, "tj")
    tj_after = celltype_mix(att_insts, "tj")
    host_mix = celltype_mix(insts, "host")
    n_tj_after = sum(1 for _, n, _ in att_insts if "trojan" in n.lower())
    l1b, l1a = l1(tj_before, host_mix), l1(tj_after, host_mix)
    if n_tj_after == 0 or l1a is None:
        return {"design": design, "error": "no labeled Trojan cell survived "
                "the splice", "trojan_cells_after": n_tj_after}

    # Only a design that passes every check above is written to the output
    # benchmark. A design dropped after this point must not leave a file
    # behind for something downstream to accidentally treat as valid --
    # this bit it, once: three now-corrected designs briefly had a
    # zero-Trojan-label netlist sitting in benchmark_attacked/marked because
    # the write happened before the check that rejects them.
    outd = OUT_BENCH / design
    outd.mkdir(parents=True, exist_ok=True)
    (outd / src.name).write_text(attacked)

    r = {
        "design": design,
        "trojan_cells_before": len(tj_all),
        "ff_cells_passthrough": len(ff_insts),
        "comb_cells_camouflaged": len(tj),
        "trojan_cells_after": n_tj_after,
        "equiv_points": det.get("points"),
        "l1_before": round(l1b, 4),
        "l1_after": round(l1a, 4),
        "tj_mix_before": dict(tj_before),
        "tj_mix_after": dict(tj_after),
        "composite_before": sum(tj_before[g] for g in ("aoi", "oai", "ao", "oa")),
        "composite_after": sum(tj_after[g] for g in ("aoi", "oai", "ao", "oa")),
    }
    if verbose:
        print(f"    equivalence proven, {det.get('points')} points")
        print(f"    L1 to host: {r['l1_before']} -> {r['l1_after']}")
        print(f"    Trojan cells {len(tj)} -> {n_tj_after}; "
              f"composite {r['composite_before']} -> {r['composite_after']}")
        print(f"    before: {dict(tj_before)}")
        print(f"    after:  {dict(tj_after)}")
    return r


MIN_TYPES = 3


def ladder_for_design(design):
    """This host's halving ladder: all modeled types, then half, down to three.

    Counted over the types that have a combinational functional model, since
    those are the only ones the camouflage library can offer; a host's
    flip-flops inflate the count without widening the library.
    """
    global DERIVED
    if DERIVED is None:
        DERIVED = derive_cells_from_models()
    d = MARKED / design
    if not d.is_dir():
        return [None]
    p = next((f for f in sorted(d.iterdir()) if f.suffix == ".v"), None)
    if p is None:
        return [None]
    insts = parse_instances(p.read_text(errors="ignore"))
    types = {c for c, n, _ in insts
             if "trojan" not in n.lower() and c in DERIVED}
    n = len(types)
    if n <= MIN_TYPES:
        return [n] if n else [None]
    out, k = [], n
    while k > MIN_TYPES:
        out.append(k)
        k //= 2
    out.append(MIN_TYPES)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="RS232-T1000")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--palette", choices=list(PALETTES), default="complex",
                    help="camouflage cell palette: complex (the attack), "
                         "full (a naive area-optimal synthesis), profiled "
                         "(foreign cells priced dearer) or hostonly (foreign "
                         "cells not offered at all)")
    # Suffix for the log and the attacked-netlist directory, so a new palette
    # cannot overwrite the run the paper's numbers come from.
    ap.add_argument("--tag", default="")
    ap.add_argument("--abc", choices=tuple(ABC_SCRIPTS), default="default")
    # Fraction of the host the kept vocabulary must cover, for --palette
    # hostonly. 1.0 keeps every type the host contains; lower drops the
    # rare tail the host is not really built from.
    ap.add_argument("--cover", type=float, default=1.0)
    # Per-design halving ladder: all modeled host types, then half, then
    # half again, down to three, keeping the rung with the lowest L1. Every
    # rung is tried rather than stopping on the first regression, because on
    # TRIT s13207 the middle rung is worse than both its neighbors and an
    # early stop would miss the best one.
    ap.add_argument("--ladder", action="store_true")
    args = ap.parse_args()
    global OUT_BENCH
    if args.tag:
        OUT_BENCH = ROOT / f"benchmark_attacked{args.tag}" / "marked"

    designs = sorted(d.name for d in MARKED.iterdir() if d.is_dir()) \
        if args.all else [args.design]
    camolib = PALETTES[args.palette]

    results = []
    for d in designs:
        print(f"\n=== {d} ===", flush=True)
        ks = ladder_for_design(d) if args.ladder else [None]
        tried, best = [], None
        for k in ks:
            try:
                r = attack_one(d, camolib, verbose=args.verbose or not args.all,
                               abc=args.abc, cover=args.cover, topk=k)
            except subprocess.TimeoutExpired:
                r = {"design": d, "error": "timeout"}
            except Exception as e:  # one design must not kill the batch
                r = {"design": d, "error": f"{type(e).__name__}: {e}"}
            if k is not None:
                r["types_used"] = k
                tried.append({"types": k, **({"l1": r["l1_after"]}
                                             if "l1_after" in r
                                             else {"failed": r["error"]})})
                print(f"    {k} types -> "
                      f"{r.get('l1_after', r.get('error'))}", flush=True)
            if "l1_after" in r and (best is None
                                    or r["l1_after"] < best["l1_after"]):
                best = r
        # attack_one writes the attacked netlist on every rung, so after the
        # ladder the file on disk is the LAST rung tried, not the best one. The
        # log would then report a result no netlist matches. Re-run the winner
        # so the two agree; on RS232-T1000 the winner is six types and the last
        # rung is three, and their L1s are 1.297 against 1.525.
        if args.ladder and best is not None and len(ks) > 1 \
                and best.get("types_used") != ks[-1]:
            try:
                again = attack_one(d, camolib,
                                   verbose=args.verbose or not args.all,
                                   abc=args.abc, cover=args.cover,
                                   topk=best["types_used"])
                if "l1_after" in again:
                    again["types_used"] = best["types_used"]
                    best = again
                else:
                    print(f"    winner did not reproduce: {again.get('error')}")
            except Exception as e:
                print(f"    winner did not reproduce: {type(e).__name__}: {e}")
        r = best if best is not None else r
        if args.ladder:
            r["ladder"] = tried
            r["types_ladder"] = ks
        if "error" in r:
            print(f"    {r['error']}")
        results.append(r)

    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"camouflage_baseline{args.tag}.json").write_text(
        json.dumps(results, indent=2))
    ok = [r for r in results if "l1_after" in r]
    print(f"\n=== {len(ok)} designs camouflaged and proven equivalent ===")
    if ok:
        import statistics
        print(f"  mean L1 to host: "
              f"{statistics.mean(r['l1_before'] for r in ok):.3f} -> "
              f"{statistics.mean(r['l1_after'] for r in ok):.3f} "
              f"(shipped mean over 17 designs: 1.456)")
    print(f"-> {LOGS / 'camouflage_baseline.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
