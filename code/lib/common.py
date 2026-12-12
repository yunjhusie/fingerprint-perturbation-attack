"""Shared paths and helpers.

The baseline detector under sources/baseline_detector/ is referenced
READ-ONLY and never modified.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(HERE)                        # the directory above lib/
MODEL_DIR = EXP_DIR                                    # legacy alias
ROOT = os.path.dirname(EXP_DIR)                        # the repository root

BASELINE_SCRIPTS = os.path.join(ROOT, 'sources', 'baseline_detector',
                                'model', 'scripts')
CADA_SCRIPTS = BASELINE_SCRIPTS                        # legacy alias

NETLIST_DIR = os.path.join(ROOT, 'benchmark', 'netlists')
RESULT_DIR = os.path.join(ROOT, 'benchmark', 'labels')

GRAPH_DIR = os.path.join(MODEL_DIR, 'graphs')
SPLIT_DIR = os.path.join(MODEL_DIR, 'splits')
RESULTS_DIR = os.path.join(MODEL_DIR, 'results')
LOG_DIR = os.path.join(MODEL_DIR, 'logs')

SPLIT_JSON = os.path.join(SPLIT_DIR, 'split.json')
MODEL_PT = os.path.join(MODEL_DIR, 'model.pt')

SEED = 42

# DATASET.md sec.9 documents the intended benchmark as 72 designs and lists
# s38584-T300 as excluded: "80.2% Trojan -- label exact, benchmark degenerate".
# It shipped in the dataset anyway. All 4 of its variants sit at 80-85% Trojan
# while the next highest design is 35.6% and the median is 4.8%; it alone holds
# 20% of every positive label in the set. Kept out of the primary split and
# scored separately as an addendum.
EXCLUDED_FAMILIES = {'s38584-T300'}

# Augmented variants are named <family>_0.5_<k>_netlist.v; the original is <family>_netlist.v
VARIANT_SUFFIXES = ['', '_0.5_0', '_0.5_1', '_0.5_2']


def use_cada_scripts():
    """Put the baseline detector on sys.path so we import IT, unmodified."""
    if CADA_SCRIPTS not in sys.path:
        sys.path.insert(0, CADA_SCRIPTS)


def all_designs():
    """Return {family: [design_name, ...]} covering every netlist in paper_dataset."""
    names = [f[:-len('_netlist.v')] for f in os.listdir(NETLIST_DIR)
             if f.endswith('_netlist.v')]
    fams = {}
    for n in sorted(names):
        fam = n
        for suf in VARIANT_SUFFIXES:
            if suf and n.endswith(suf):
                fam = n[:-len(suf)]
                break
        fams.setdefault(fam, []).append(n)
    return fams


def netlist_path(design):
    return os.path.join(NETLIST_DIR, design + '_netlist.v')


def result_path(design):
    return os.path.join(RESULT_DIR, design + '_results.txt')


def graph_path(design):
    return os.path.join(GRAPH_DIR, design + '.pt')


def provenance(path):
    """A path fit to be written into a log, as a repository-relative string.

    Logs record which input produced them. Written verbatim, that field carries
    whatever the caller typed, including an absolute path that names the local
    account, so provenance fields are written relative to the repository.

    Use this for provenance fields only -- fields no code reads back. Fields
    that a later run opens as a file (a netlist, a library) must keep the path
    the caller gave, or that run cannot find the file.
    """
    a = os.path.abspath(path)
    r = os.path.abspath(ROOT)
    if a.startswith(r + os.sep):
        return a[len(r) + 1:].replace(os.sep, '/')
    return os.path.basename(a)


def archive_log(path):
    """Move an existing log out of the way before a run replaces it.

    A run that rebuilds its output from scratch and writes over the old name
    destroys the previous measurement without any warning, because overwriting
    a log looks exactly like updating it. This keeps a timestamped copy.

    Call this ONCE at the start of a run, before the first write -- never from
    inside a checkpointing loop, which would archive on every fold.

    Returns the archive path, or None if there was nothing to move.
    """
    import shutil
    import time as _t
    if not os.path.exists(path):
        return None
    d = os.path.join(os.path.dirname(path), '_superseded')
    os.makedirs(d, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(path))
    stamp = _t.strftime('%Y%m%d_%H%M%S', _t.localtime(os.path.getmtime(path)))
    dst = os.path.join(d, f'{stem}.{stamp}{ext}')
    if not os.path.exists(dst):
        shutil.copy2(path, dst)
    return dst
