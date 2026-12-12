"""Submission-readiness checks on the built paper.

Two things can be got wrong silently and are expensive to get wrong:

  * anonymity.  Double-blind venues require that the authors not be
    identifiable, directly or indirectly.  A named author block is obvious;
    PDF document properties and an institution name in a footnote are not.
  * the page budget.  DATE allows six pages of body plus one page that holds
    only references.  A paper that is over is returned without review, and the
    only honest way to find out is to count the built PDF.

Both are checked against the built PDF, because what is submitted is the PDF.
Exits non-zero if anything fails.

Usage:  python code/checks/submission_check.py [--venue date] [--pdf PATH]
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "paper" / "paper.tex"
PDF = ROOT / "paper" / "paper.pdf"

VENUES = {
    # name: (body pages, reference pages, double-blind)
    "host": (10, 2, True),      # IEEE HOST 2027, long paper format
    "date": (6, 1, True),       # DATE 2027 regular paper
    "vts": (6, None, True),     # VTS, references not counted
}

# Anything here appearing in the rendered text de-anonymises the submission.
# Names and addresses come from the non-anonymous author block; the rest are
# indirect identifications this project has had to remove before.
# Concrete author names and affiliation are intentionally NOT committed to this
# public repository. Fill in your own identifiers before running the anonymity
# check, e.g. "Jane-Doe", "Some University", "example.edu".
IDENTIFIERS = [
]

# Phrases that give away authorship by construction rather than by name.
SELF_REFERENCE = [
    r"our (?:previous|earlier|prior) (?:work|paper|submission)",
    r"we (?:previously|earlier) (?:showed|reported|published)",
    r"\backnowledg",
]


def rendered_text() -> str:
    """The PDF's text as a reviewer's tooling would extract it."""
    out = subprocess.run(
        ["pdftotext", "-layout", str(PDF), "-"],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    )
    if out.returncode != 0:
        sys.exit("pdftotext failed; cannot check the built PDF")
    return out.stdout


def page_split(text: str):
    """(total pages, page the references start on)."""
    pages = text.split("\f")
    while pages and not pages[-1].strip():
        pages.pop()
    refs_on = None
    refs_alone = False
    for i, p in enumerate(pages, 1):
        # The heading is not always alone on a rendered line: once the body
        # shortened, REFERENCES came to sit beside body text in the other
        # column, and an anchored match then found nothing at all.
        m = re.search(r"R\s*E\s*F\s*E\s*R\s*E\s*N\s*C\s*E\s*S", p)
        if m:
            refs_on = i
            # Nothing rendered above the heading on this page means the
            # references begin a fresh page, so the page before it is the last
            # body page. The layout extractor interleaves the two columns, so
            # body text in either column of this page shows up here.
            refs_alone = not p[:m.start()].strip()
            break
    return len(pages), refs_on, refs_alone


def metadata_fields():
    """Document-property strings pdflatex wrote into the PDF."""
    blob = PDF.read_bytes()
    found = {}
    for key in (b"Author", b"Title", b"Subject", b"Keywords",
                b"Creator", b"Producer"):
        for m in re.finditer(rb"/" + key + rb"\s*\(([^)]*)\)", blob):
            val = m.group(1).decode("latin-1", "replace")
            if val:
                found.setdefault(key.decode(), val)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="date", choices=sorted(VENUES))
    ap.add_argument("--pdf", default=None,
                    help="PDF to check; defaults to paper/paper.pdf")
    args = ap.parse_args()
    global PDF, TEX
    if args.pdf:
        PDF = Path(args.pdf)
        for cand in ("paper.tex", PDF.stem + ".tex"):
            if (PDF.parent / cand).exists():
                TEX = PDF.parent / cand
                break
    body_limit, ref_limit, blind = VENUES[args.venue]

    if not PDF.exists():
        sys.exit("no built paper.pdf; run pdflatex first")

    text = rendered_text()
    failures = []
    print(f"checking the built paper against {args.venue.upper()}")

    # ---- anonymity -------------------------------------------------------
    if blind:
        print("\n== anonymity ==")
        src = TEX.read_text(encoding="utf-8")
        bs = chr(92)
        # comments explain both settings, so only live lines are inspected
        live = chr(10).join(l for l in src.splitlines()
                            if not l.lstrip().startswith("%"))
        if (bs + "anontrue") not in live or (bs + "anonfalse") in live:
            failures.append("paper.tex does not set \\anontrue")
            print("  [FAIL] \\anontrue is not set")
        else:
            print("  [PASS] \\anontrue is set")

        hits = [w for w in IDENTIFIERS if w.lower() in text.lower()]
        if hits:
            failures.append(f"identifying strings in the PDF: {hits}")
            print(f"  [FAIL] identifying strings in the rendered text: {hits}")
        else:
            print(f"  [PASS] none of {len(IDENTIFIERS)} identifying strings "
                  "appear in the rendered text")

        selfrefs = [p for p in SELF_REFERENCE
                    if re.search(p, text, re.I)]
        if selfrefs:
            failures.append(f"self-identifying phrasing: {selfrefs}")
            print(f"  [FAIL] self-identifying phrasing: {selfrefs}")
        else:
            print("  [PASS] no self-identifying phrasing")

        meta = metadata_fields()
        if meta:
            failures.append(f"non-empty PDF document properties: {meta}")
            print(f"  [FAIL] PDF document properties are not empty: {meta}")
        else:
            print("  [PASS] PDF document properties are empty")

    # ---- page budget -----------------------------------------------------
    print("\n== page budget ==")
    total, refs_on, refs_alone = page_split(text)
    if refs_on is None:
        failures.append("could not find the REFERENCES heading in the PDF")
        print("  [FAIL] no REFERENCES heading found; cannot split the count")
        return report(failures)

    # The page the references start on is counted as body (conservative: body
    # text may share it). Both venues state the rule as "N pages of body plus
    # up to M further pages used only for references", so what must hold is
    # body <= N and total <= N + M. The earlier version also demanded that the
    # references themselves span no more than M pages, which fails a paper whose
    # references start part-way down its last body page and spill onto the extra
    # page -- exactly the layout both rules allow.
    # A page that carries body text as well as the heading counts as body. A
    # page the references start at the top of does not: the body ended on the
    # page before it. Counting it regardless failed a paper that is inside the
    # rule, which is how this was found.
    body = refs_on - 1 if refs_alone else refs_on
    print(f"  {total} pages total, references start on page {refs_on}"
          + (" (at the top of it)" if refs_alone else " (below body text)"))
    print(f"  body occupies at most pages 1-{body}")

    if body > body_limit:
        failures.append(
            f"body is {body} pages against a limit of {body_limit}")
        print(f"  [FAIL] body {body} > {body_limit}")
    else:
        print(f"  [PASS] body {body} <= {body_limit}")

    if ref_limit is not None:
        cap = body_limit + ref_limit
        if total > cap:
            failures.append(f"{total} pages against a limit of {cap}")
            print(f"  [FAIL] total {total} > {body_limit} + {ref_limit}")
        else:
            print(f"  [PASS] total {total} <= {body_limit} + {ref_limit} "
                  f"({cap - total} page(s) unused)")

    # ---- format ------------------------------------------------------------
    # Only for DATE, whose call and template state these rules; running them
    # for the other venues would silently change results recorded before.
    if args.venue == "date":
        print("\n== format ==")
        format_checks(text, total, failures)
    return report(failures)


def format_checks(text, total, failures):
    """What DATE's call states and a built PDF can show: A4 or Letter pages,
    no Type 3 fonts, every font embedded, no page numbers, no math in the title
    or abstract (the template's instruction), no baseline stretch, a 10pt class,
    and no acknowledgement or funding note in an anonymous build."""
    def item(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            failures.append(msg)

    info = subprocess.run(["pdfinfo", "-f", "1", "-l", str(total), str(PDF)],
                          capture_output=True, text=True, errors="ignore").stdout
    sizes = set(re.findall(r"Page\s+\d+ size:\s+([\d.]+) x ([\d.]+)", info))
    def paper(w, h):
        w, h = float(w), float(h)
        if abs(w - 595.28) < 2 and abs(h - 841.89) < 2:
            return "A4"
        if abs(w - 612) < 2 and abs(h - 792) < 2:
            return "Letter"
        return f"{w}x{h}"
    kinds = {paper(w, h) for w, h in sizes}
    item(bool(kinds) and kinds <= {"A4", "Letter"} and len(kinds) == 1,
         f"every page is A4 or Letter and all the same ({sorted(kinds)})")

    fonts = subprocess.run(["pdffonts", str(PDF)], capture_output=True,
                           text=True, errors="ignore").stdout.splitlines()[2:]
    type3 = [l for l in fonts if "Type 3" in l]
    item(not type3, f"no Type 3 fonts ({len(type3)} found)")
    unembedded = [l.split()[0] for l in fonts
                  if len(l.split()) >= 5 and re.search(r"\s(no)\s+\S+\s+\S+\s+\d+\s+\d+\s*$", l)]
    item(not unembedded, f"all fonts embedded ({unembedded or 'none missing'})")

    pages = [p for p in text.split("\f") if p.strip()]
    numbered = []
    for i, p in enumerate(pages, 1):
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        if lines and re.fullmatch(r"\d{1,2}", lines[-1]) and int(lines[-1]) == i:
            numbered.append(i)
    item(not numbered, f"no page numbers printed ({numbered or 'none'})")

    src = TEX.read_text(encoding="utf-8")
    live = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", live, re.S)
    t = re.search(r"\\title\{(.*?)\}\s*\n\s*\n", live, re.S)
    item(m is not None and "$" not in m.group(1),
         "no math in the abstract")
    item(t is not None and "$" not in t.group(1) and "\\thanks" not in t.group(1),
         "no math or footnote in the title")
    item(not re.search(r"\\(baselinestretch|linespread)", live),
         "no baseline stretch")
    cls = re.search(r"\\documentclass\[([^\]]*)\]\{IEEEtran\}", live)
    opts = cls.group(1) if cls else ""
    item(cls is not None and not re.search(r"\b([89]|9\.5)pt\b", opts),
         f"IEEEtran at its 10pt default (options: {opts})")
    item(not re.search(r"\\section\*?\{Acknowledg", live, re.I)
         and "\\thanks" not in live.split("\\ifanon")[0],
         "no acknowledgement section or funding note")


def report(failures) -> int:
    print()
    if failures:
        print(f"{len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("submission checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
