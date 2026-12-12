"""Falsification tests for the full-synthesis measurement, run before anyone
books time on a licensed tool.

The paper normalizes with pure technology mapping and answers "that is not a
real synthesis flow" by argument rather than by measurement.  Closing that gap
means running a flow that optimizes the Trojan and the host together, and the
blocker is not the tool -- ABC ships with Yosys and is already used here.  The
blocker is that optimization destroys the labels, and the obvious fix,
`keep`/`set_dont_touch` on the Trojan, excludes those cells from optimization
and so rebuilds the exact asymmetry this paper criticises.

An earlier plan proposes differencing two synthesis runs (Route B)
and says its falsification test is whether the flow is deterministic at all.
That test needs no licence and no TjFree, so it runs here first.  If Yosys with
ABC is not reproducible run to run, differencing cannot separate a Trojan from
run-to-run noise, and the same doubt has to be settled on DC before trusting a
number from it.

Three tests, cheapest first.  Each prints a verdict of ALIVE or DEAD for the
route it bears on, and nothing here writes into the benchmark.

  1. determinism   synthesize one design twice, identical settings, and compare
                   the outputs byte for byte.
  2. survival      synthesize with full optimization and no protection at all,
                   and count how many of the Trojan's marked cells still carry
                   a recoverable name.  This is the measurement that says
                   whether the labels need rescuing in the first place.
  3. perturbation  how far the netlist moves between pure mapping and full
                   optimization, as the scale any differencing has to beat.

Usage:
    python code/lib/label_recovery.py                    # RS232-T1000
    python code/lib/label_recovery.py --design s15850-T100
    python code/lib/label_recovery.py --all
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKED = ROOT / "benchmark" / "construction" / "work" / "marked"
FILELISTS = ROOT / "benchmark" / "construction" / "work" / "filelists_marked"
LIB = ROOT / "benchmark" / "construction" / "lib"
LIBCELLS = [LIB / "trusthub_cells.v", LIB / "trusthub_cells_extra.v"]
LIBMAP = LIB / "contest_cells_map.v"
OSS = ROOT / "tools" / "oss-cad-suite"
LOGS = ROOT / "experiments" / "logs"
WORK = ROOT / "experiments" / "logs" / "_fullsynth"


def yosys_env():
    env = dict(os.environ)
    env["PATH"] = f"{OSS/'bin'};{OSS/'lib'};" + env["PATH"]
    env["YOSYS_DATDIR"] = str(OSS / "share" / "yosys")
    return env


def design_files(design):
    top = (FILELISTS / f"{design}.top").read_text().strip()
    files = [l.strip() for l in (FILELISTS / f"{design}.f").read_text().splitlines()
             if l.strip()]
    return top, files


def script(files, top, out_v, mode):
    """mode: 'puremap' (what the paper does) or 'full' (ABC, nothing protected).

    The `full` script deliberately sets no keep attribute anywhere.  That is the
    point: it is the flow a reviewer means by a real synthesis flow, and what it
    does to the labels is the thing being measured.
    """
    lines = [f'read_verilog "{c.as_posix()}"' for c in LIBCELLS]
    lines += [f'read_verilog "{Path(f).as_posix()}"' for f in files
              if f.lower().endswith(".v")]
    lines += [f"hierarchy -top {top}", "proc",
              "delete t:$print", "delete t:$check", "delete t:$assert",
              "flatten"]
    if mode == "puremap":
        lines += ["setattr -set keep 1 c:*trojan*",
                  "setattr -set keep 1 w:*trojan*",
                  "techmap",
                  "setattr -set keep 1 c:*trojan*",
                  "setattr -set keep 1 w:*trojan*",
                  "async2sync", "techmap",
                  "dfflegalize -cell $_DFF_P_ 01",
                  f'techmap -map "{LIBMAP.as_posix()}"',
                  "setattr -set keep 1 c:*trojan*",
                  "setattr -set keep 1 w:*trojan*",
                  "opt_clean"]
    else:
        lines += ["opt_expr", "opt_clean", "check",
                  "synth -run coarse", "opt -full", "memory_map", "techmap",
                  "opt -full", "async2sync", "opt -full",
                  "abc -g AND,OR,NAND,NOR,XOR,XNOR",
                  "opt_clean", "techmap", "dfflegalize -cell $_DFF_P_ x",
                  "opt_clean", f'techmap -map "{LIBMAP.as_posix()}"',
                  "opt_clean -purge"]
    lines += [f'write_verilog -noattr -noexpr -nohex -nodec "{out_v.as_posix()}"',
              "stat"]
    return "\n".join(lines) + "\n"


def run_yosys(files, top, out_v, mode, tag, timeout=1800):
    WORK.mkdir(parents=True, exist_ok=True)
    sf = WORK / f"_{tag}.ys"
    sf.write_text(script(files, top, out_v, mode))
    t0 = time.time()
    p = subprocess.run([str(OSS / "bin" / "yosys.exe"), "-s", str(sf)],
                       env=yosys_env(), capture_output=True, text=True,
                       timeout=timeout, errors="ignore")
    dt = round(time.time() - t0, 1)
    if p.returncode != 0 or not out_v.exists():
        err = next((l for l in (p.stdout + p.stderr).splitlines()
                    if l.startswith("ERROR")), "unknown error")
        return None, dt, err
    return out_v.read_text(errors="ignore"), dt, None


CELL = re.compile(r"^\s*\\?(and|or|nand|nor|xor|xnor|not|buf|dff)\s+\\?(\S+)",
                  re.M)


def cells(text):
    return [(m.group(1), m.group(2)) for m in CELL.finditer(text)]


def marked_instances(design):
    """The Trojan instance names mark_trojans renamed in the source."""
    names = set()
    for f in (MARKED / design).glob("*.v"):
        names |= set(re.findall(r"\btrojan_[A-Za-z0-9_]+", f.read_text(errors="ignore")))
    return names


def probe(design, keep_work=False):
    top, files = design_files(design)
    WORK.mkdir(parents=True, exist_ok=True)
    marks = marked_instances(design)
    out = {"design": design, "top": top, "marked_instances": len(marks)}
    print(f"\n=== {design}  (top {top}, {len(marks)} marked Trojan instances) ===")

    # --- 1. determinism ---------------------------------------------------
    print("  [1] determinism: two full-optimization runs, identical settings")
    a, dta, err = run_yosys(files, top, WORK / f"{design}_full_a.v", "full",
                            f"{design}_a")
    if err:
        print(f"      synthesis failed: {err[:120]}")
        out["error"] = err
        return out
    b, dtb, err = run_yosys(files, top, WORK / f"{design}_full_b.v", "full",
                            f"{design}_b")
    if err:
        print(f"      second run failed: {err[:120]}")
        out["error"] = err
        return out
    ha = hashlib.sha256(a.encode()).hexdigest()[:16]
    hb = hashlib.sha256(b.encode()).hexdigest()[:16]
    same = ha == hb
    out["determinism"] = {"identical": same, "sha_a": ha, "sha_b": hb,
                          "seconds": [dta, dtb]}
    print(f"      run A {ha} ({dta}s), run B {hb} ({dtb}s)")
    print(f"      -> {'IDENTICAL' if same else 'DIFFERENT'}: Route B is "
          f"{'ALIVE' if same else 'DEAD'} on this tool")

    # --- 2. label survival under an unprotected full flow -----------------
    print("  [2] label survival: full optimization, nothing protected")
    ca = cells(a)
    surviving = sorted({n for _, n in ca if "trojan" in n.lower()})
    frac = len(surviving) / len(marks) if marks else 0.0
    out["survival"] = {"marked": len(marks), "recoverable": len(surviving),
                       "fraction": round(frac, 4), "cells_total": len(ca)}
    print(f"      {len(ca)} cells out; {len(surviving)} carry a trojan name "
          f"against {len(marks)} marked ({frac:.1%})")
    print(f"      -> Route A (recover labels from names) is "
          f"{'ALIVE' if frac >= 0.95 else 'DEAD'}")

    # --- 3. how far the netlist moves -------------------------------------
    print("  [3] perturbation: pure mapping against full optimization")
    pm, dtp, err = run_yosys(files, top, WORK / f"{design}_pure.v", "puremap",
                             f"{design}_p")
    if err:
        print(f"      pure map failed: {err[:120]}")
    else:
        cp = cells(pm)
        by_type_p, by_type_f = {}, {}
        for t, _ in cp:
            by_type_p[t] = by_type_p.get(t, 0) + 1
        for t, _ in ca:
            by_type_f[t] = by_type_f.get(t, 0) + 1
        out["perturbation"] = {"puremap_cells": len(cp), "full_cells": len(ca),
                               "ratio": round(len(ca) / max(1, len(cp)), 4),
                               "puremap_types": by_type_p,
                               "full_types": by_type_f}
        print(f"      pure map {len(cp)} cells, full {len(ca)} cells "
              f"({len(ca)/max(1,len(cp)):.2f}x)")
        print(f"      pure map types: {by_type_p}")
        print(f"      full types:     {by_type_f}")

    if not keep_work:
        for f in WORK.glob(f"{design}_*.v"):
            f.unlink(missing_ok=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="RS232-T1000")
    ap.add_argument("--all", action="store_true",
                    help="every design with a marked source and a filelist")
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()

    if args.all:
        designs = sorted(t.stem for t in FILELISTS.glob("*.top"))
    else:
        designs = [args.design]

    results = []
    for d in designs:
        if not (FILELISTS / f"{d}.top").exists():
            print(f"no filelist for {d}; skipping")
            continue
        try:
            results.append(probe(d, args.keep_work))
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT on {d}")
            results.append({"design": d, "error": "timeout"})

    LOGS.mkdir(parents=True, exist_ok=True)
    outp = LOGS / "label_recovery.json"
    outp.write_text(json.dumps(results, indent=2))

    print("\n=== verdict ===")
    det = [r for r in results if r.get("determinism", {}).get("identical")]
    nondet = [r for r in results
              if "determinism" in r and not r["determinism"]["identical"]]
    alive = [r for r in results if r.get("survival", {}).get("fraction", 0) >= 0.95]
    print(f"  deterministic: {len(det)} of {len(det)+len(nondet)}")
    print(f"  labels recoverable from names without protection: "
          f"{len(alive)} of {len(results)}")
    print(f"  -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
