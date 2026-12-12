"""Cross-representation transfer: train on the shipped netlists, test on the
co-synthesized ones.

WHAT THIS MEASURES, AND HOW IT DIFFERS FROM gnn4ht.py / trojansaint.py.

Those two scripts run the whole protocol INSIDE one representation: the folds
that train and the fold that is tested are both shipped, or both
co-synthesized. That answers "if the entire corpus had been co-synthesized, how
well would their method work" -- the record-erasure question.

This script answers the deployment question instead. The defender trains on
Trust-Hub exactly as published; the attacker delivers a netlist that has been
through one logic-preserving re-synthesis. Training set and test set are then in
DIFFERENT representations, which no run in this project has measured for a
verified reproduction of somebody else's method.

WHY ALL FOUR CELLS AND NOT JUST ONE. Taking shipped -> co-synthesized alone is
uninterpretable: any drop could be the erased record, or it could be plain
covariate shift, and one number cannot tell them apart. The 2x2 can:

    shipped -> shipped                the baseline, their operating point
    shipped -> co-synthesized         the attack
    co-synthesized -> co-synthesized  can the method still learn once the
                                      record is gone?
    co-synthesized -> shipped         the symmetric direction

If the attack cell falls AND the co-synthesized diagonal also falls, the record
was carrying the signal. If the attack cell falls but the co-synthesized
diagonal holds, the loss is transfer, not erasure, and must be written that way.

THE FEATURE SPACE IS SHARED, AND THAT IS NOT A FUDGE. netlist_graph.py stores
eighteen functional groups; the co-synthesized netlists are mapped into nine
basic gates, and those nine ARE GROUPS[:9], in the same order. A co-synthesized
netlist genuinely contains no AOI, OAI, MUX, ADD or LATCH cell, so the nine
extra columns are zero because the circuit has none of those cells, not because
information was withheld. That IS the fingerprint being erased, stated in the
input.

KNOWN DEVIATION, WHICH MUST BE WRITTEN DOWN. Both methods z-score per design. A
column that is all zero within a design keeps the value zero after
standardisation, while in a shipped design a gate that merely is not an AOI
gets a small negative value. The two are therefore not on the same scale in the
nine collapsed columns. This is inherent to per-design standardisation, is
applied identically in gnn4ht.py's TRIT path, and is not corrected here.

THE THRESHOLD. TrojanSAINT tunes a decision threshold on held-out designs. A
defender who has only shipped netlists can only tune it on shipped ones, so
that is the operating point reported. The threshold tuned on the TARGET
representation is reported beside it as an oracle the victim does not have, so
that a fall in TPR/TNR can be split into "the ranking collapsed" and "the
threshold moved". ROC AUC and average precision need no threshold and settle
the first question on their own.

METRICS ARE FIXED BEFORE THE RUN. TPR, TNR, precision, F1, ROC AUC and average
precision are all recorded for every cell, with the base rate beside them. This
project's own record has TrojanSAINT's full model losing only
0.07 of AUC while average precision fell 3.4x, so choosing the headline metric
after seeing the numbers would be choosing the answer.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]

from common import EXP_DIR, archive_log
from feature_columns import IDX
from graph_encoding import TYPE9
from netlist_graph import GROUPS

# WARNING (2026-09-10). This default is the STALE shipped side. data/vendor_graphs
# was built 2026-09-01, BEFORE the two parsing fixes (same-file submodule
# instantiations counted as gates; Trojan marking by prefix instead of
# TrojanSAINT's substring rule), and it holds 23 designs -- RS232-T1100 and
# RS232-T1500 are MISSING. data/vendor_graphs_exact holds 25 and is correct.
# Every 2x2 job passes --ship_dir data/vendor_graphs_exact explicitly. The
# default is left alone only so that older measurements stay reproducible; do
# not run this file without --ship_dir unless you mean the stale corpus.
SHIP_DIR = os.path.join(EXP_DIR, 'data/vendor_graphs')
# Default is the OLD co-synthesized side: nine generic primitives from a pure
# techmap, five of eighteen functional columns ever live. --cosyn_dir points at
# the host-library build instead, whose graphs come from the same netlist_graph
# code as the shipped side.
#
# CORRECTED 2026-09-10. This comment used to end "so no column is dead and the
# 'erased record' and 'changed vocabulary' explanations stop being confounded".
# BOTH HALVES WERE FALSE. Counted on the eighteen columns actually fed to both
# methods, over the fifteen scored designs:
#
#   ao 7054, oa 4144, aoi 891, oai 875, add 300, mux 15, other 11 -> ALL ZERO
#   on the co-synthesized side, 13,290 gates = 23.24% of the shipped corpus.
#
# ABC's `+strash;map` into the host's own library selected no compound cell at
# all, so only eight groups survive: and, or, nand, nor, not, buf, xor, dff.
# The host-library build REDUCES the confound (the old techmap side had nine
# dead columns covering 21,777 gates); it does not remove it. A shipped-trained
# model still meets 23% of its gates in columns it never saw at zero, so the
# full-input cross-representation cells still cannot separate "the record was
# erased" from "the vocabulary was swapped". `--drop_type` removes all eighteen
# columns from both sides and IS the dead-column-free control.
#
# CORRECTED AGAIN 2026-09-11. The 2026-09-10 note above ("seven columns ...
# 13,290 gates ... 23.24%") is WRONG. type18() branches on the MODULE-LEVEL
# COSYN_LAYOUT, default 'prim9'; the ad-hoc script that produced that figure
# never set it to 'vendor', so it read host-library graphs through the nine
# primitive-gate indices and every compound cell came out all-zero. Recounted
# correctly: only `add` (300 gates) and `other` (7) are dead on the co-syn
# side -- 307 gates, 0.67%. Compound cells survive co-synthesis in quantity
# (aoi 3,283, oai 5,773, mux 1,854, ao 1,283, oa 764). The host-library build
# DOES separate "record erased" from "vocabulary swapped".

COSYN_DIR = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
COSYN_LAYOUT = 'prim9'          # or 'vendor', set by --cosyn_dir/--cosyn_layout

# TrojanSAINT's two distance columns, named as feature_columns.IDX has them.
DIST = ['min_from_PI', 'min_to_PO']

# The nine basic gates the co-synthesized netlists are mapped into are the first
# nine functional groups, in the same order. Asserted rather than assumed: if
# either list is reordered this file must fail, not quietly transfer a model
# across mismatched columns.
assert list(GROUPS[:9]) == [t[len('is_'):] for t in TYPE9], \
    'GROUPS[:9] and TYPE9 no longer agree; the shared feature space is invalid'

# TrojanSAINT's own scaling, Parser.py: the gate-type one-hot is left at 0/1
# and the four numeric columns are divided by fixed constants -- len(ins)/10,
# num_neighbs/20, and both distances /10. Nothing is fitted to the data, so the
# same semantic fact lands on the same number in both representations.
FIXED_DIV = np.array([10.0, 20.0, 10.0, 10.0])

REPS = ('shipped', 'co-synthesized')
# Every cell name this file can produce, in the order they are run.
CELLS_ALL = ['shipped -> shipped', 'shipped -> co-synthesized',
             'co-synthesized -> co-synthesized', 'co-synthesized -> shipped']
KEYS = ('tpr', 'tnr', 'precision', 'f1', 'auc', 'ap', 'base')


def degrees(ei, n):
    a = ei.numpy() if hasattr(ei, 'numpy') else ei
    ind, outd = np.zeros(n), np.zeros(n)
    for u, v in zip(a[0], a[1]):
        outd[u] += 1
        ind[v] += 1
    return ind, outd


def type18(g, rep):
    """The eighteen-column functional block, in GROUPS order, for either
    representation.

    MEASURED 2026-09-10, and it bounds what the cross-representation cells can
    mean: of these eighteen columns only FIVE are live on the co-synthesized
    side -- and, or, not, xor, dff. Thirteen are identically zero, nand, nor and
    buf among them, because the co-synthesized netlists come from a pure
    technology-mapping pass. On the
    shipped side fourteen are live. A column that is constant in BOTH train and
    test is simply ignored by the model, so the same-representation cells are
    untouched; a column that varies in training and is constant at test time is
    a real shift, so the cross-representation cells carry it. `--drop_type`
    removes the block entirely and is the control for exactly that."""
    X = g.x.numpy().astype(np.float64)
    if rep == 'shipped' or COSYN_LAYOUT == 'vendor':
        # a host-library co-synthesized graph is built by netlist_graph, so its
        # first eighteen columns ARE the functional groups, exactly as on the
        # shipped side, and every one of them can be non-zero
        return X[:, :len(GROUPS)]
    nine = X[:, [IDX[c] for c in TYPE9]]
    return np.concatenate([nine, np.zeros((len(nine), len(GROUPS) - 9))], 1)


def matched_names():
    def names(d):
        return {f[:-len('_netlist.pt')] for f in os.listdir(d)
                if f.endswith('.pt')}
    return sorted(names(SHIP_DIR) & names(COSYN_DIR))


def load_saint(rep, keep, drop_type=False, fixed_scale=False,
               type_only=False):
    """TrojanSAINT's four feature groups in the shared 22-column layout:
    eighteen functional groups, in-degree, out-degree, distance to PI, distance
    to PO."""
    gdir = SHIP_DIR if rep == 'shipped' else COSYN_DIR
    out = []
    for name in keep:
        g = torch.load(os.path.join(gdir, name + '_netlist.pt'),
                       weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        X = g.x.numpy().astype(np.float64)
        ei = g.edge_index_fw
        if rep == 'shipped' or COSYN_LAYOUT == 'vendor':
            base = X[:, :int(g.n_base)]
        else:
            ind, outd = degrees(ei, len(y))
            base = np.column_stack([type18(g, rep), ind, outd,
                                    X[:, [IDX[c] for c in DIST]]])
        assert base.shape[1] == len(GROUPS) + 4, base.shape
        if drop_type:
            base = base[:, len(GROUPS):]      # four numeric columns only
        elif type_only:
            # The complement of --drop_type: the cell-type block ALONE, with
            # the two degrees and the two distances removed. --drop_type asks
            # "what survives without cell type"; this asks "what does cell type
            # do by itself". Neither answers the other: a fall under
            # --drop_type could be four columns being too narrow, and a rise
            # here could be cell type merely correlating with something else.
            # Run both, and believe the mechanism only if they agree.
            base = base[:, :len(GROUPS)]
        if fixed_scale and type_only:
            pass          # nothing but one-hot survives; no divisor applies
        elif fixed_scale:
            # One-hot stays 0/1; numeric columns take their published divisors.
            # This is what removes the cross-representation distortion: under
            # per-design z-scoring, "this gate is an AND gate" is encoded at
            # +6.00 on the shipped side and +1.44 on the co-synthesized side,
            # because AND gates are 2.3% of one corpus and 37.2% of the other.
            # A model trained on the first meets a number it never saw at test
            # time. With fixed divisors both sides read 1.0.
            base = base.copy()
            base[:, -4:] = base[:, -4:] / FIXED_DIV
        else:
            mu, sd = base.mean(0), base.std(0)
            sd[sd < 1e-9] = 1.0
            base = (base - mu) / sd
        out.append((name, base, y, ei))
    return out


def load_gnn4ht(rep, keep, bc_k, drop_type=False, fixed_scale=False,
                type_only=False):
    """GNN4HT's node block at the coarsest granularity the two representations
    share: the eighteen functional groups, the two degrees, and their two
    centralities. Their published block is the 91 ungrouped library names,
    which a co-synthesized netlist does not have and cannot be given, so the
    reproduction's verified 91-D configuration cannot be transferred as-is.
    Rows from this file are attributed to their ARCHITECTURE AND PROTOCOL on a
    shared input, never to their published input."""
    from node_features import centralities
    gdir = SHIP_DIR if rep == 'shipped' else COSYN_DIR
    out = []
    for name in keep:
        g = torch.load(os.path.join(gdir, name + '_netlist.pt'),
                       weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        ei = g.edge_index_fw
        n = len(y)
        ind, outd = degrees(ei, n)
        cent = centralities(dict(rep=rep, name=name, y=y, ei=ei.numpy()), bc_k)
        blocks = [ind[:, None], outd[:, None], cent]
        if not drop_type:
            blocks.insert(0, type18(g, rep))
        if type_only:
            # see the note in load_saint: the exact complement of --drop_type
            blocks = [type18(g, rep)]
        M = np.concatenate(blocks, 1)
        if fixed_scale and type_only:
            pass          # nothing but one-hot survives; no divisor applies
        elif fixed_scale:
            # one-hot at 0/1, the two degrees by the same published divisors,
            # the two centralities already live in [0, 1]
            M = M.copy()
            M[:, -4:-2] = M[:, -4:-2] / FIXED_DIV[:2]
        else:
            mu, sd = M.mean(0), M.std(0)
            sd[sd < 1e-9] = 1.0
            M = (M - mu) / sd
        u = torch.cat([ei, ei.flip(0)], 1)
        out.append(dict(name=name, y=y, X=M,
                        x=torch.tensor(M, dtype=torch.float),
                        ty=torch.tensor(y, dtype=torch.long),
                        ei=u))
    return out


def metrics(y, p, s):
    from sklearn.metrics import (average_precision_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    two = len(set(y.tolist())) > 1
    return dict(
        tpr=float(recall_score(y, p, zero_division=0)),
        tnr=float(((p == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
        precision=float(precision_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        auc=float(roc_auc_score(y, s)) if two else float('nan'),
        ap=float(average_precision_score(y, s)) if two else float('nan'),
        base=float((y == 1).mean()))


def aggregate(rows):
    return {k: float(np.nanmean([r[k] for r in rows.values()])) for k in KEYS}


def summary(cell, a):
    return (f'\n  {cell}: TPR {a["tpr"]:.4f}  TNR {a["tnr"]:.4f}  '
            f'prec {a["precision"]:.4f}  AP {a["ap"]:.4f}  '
            f'AUC {a["auc"]:.4f}  base {a["base"]:.4f}\n')


def run_saint(args, keep, out, flush):
    from trojansaint import family, score, train_one, tune_threshold
    data = {r: {d[0]: d for d in load_saint(r, keep, args.drop_type,
                                                 args.fixed_scale,
                                                 args.type_only)}
            for r in REPS}
    names = sorted(set(data['shipped']) & set(data['co-synthesized']))
    print('  %d matched designs, %d families, %d shared input features\n'
          % (len(names), len({family(n) for n in names}),
             data['shipped'][names[0]][1].shape[1]), flush=True)
    for tr_rep, te_rep in args.cells:
        cell = tr_rep + ' -> ' + te_rep
        print('  === %s ===' % cell, flush=True)
        print(f'  {"design":<18}{"TPR":>8}{"TNR":>8}{"prec":>9}{"AP":>8}'
              f'{"AUC":>8}{"thr":>7}{"orcTPR":>8}', flush=True)
        rows = {}
        for name in names:
            fam = family(name)
            tr = [data[tr_rep][n] for n in names if family(n) != fam]
            val = [n for n in names if family(n) == fam and n != name]
            if not val:
                val = [n for n in names if family(n) != fam][:3]
            best = None
            for s in range(args.seeds):
                m = train_one(tr, s, args.epochs, args.walk, args.batch,
                              args.lr, args.hidden, args.layers, args.steps,
                              not args.no_class_weight)
                # The defender calibrates on what the defender has: the SOURCE
                # representation.
                vs = np.concatenate([score(m, data[tr_rep][n][1],
                                           data[tr_rep][n][3]) for n in val])
                vy = np.concatenate([data[tr_rep][n][2] for n in val])
                thr, vsc = tune_threshold(vs, vy)
                if best is None or vsc > best[0]:
                    best = (vsc, m, thr)
            _, m, thr = best
            # Oracle threshold, tuned in the TARGET representation on the same
            # held-out designs. Not available to a real defender; reported so a
            # fall in TPR/TNR can be split from a fall in the ranking.
            ovs = np.concatenate([score(m, data[te_rep][n][1],
                                        data[te_rep][n][3]) for n in val])
            ovy = np.concatenate([data[te_rep][n][2] for n in val])
            othr, _ = tune_threshold(ovs, ovy)
            _, X, y, ei = data[te_rep][name]
            sc = score(m, X, ei)
            r = metrics(y, (sc >= thr).astype(int), sc)
            r['threshold'] = thr
            r['oracle'] = metrics(y, (sc >= othr).astype(int), sc)
            r['oracle']['threshold'] = othr
            rows[name] = r
            print(f'  {name:<18}{r["tpr"]:>8.3f}{r["tnr"]:>8.3f}'
                  f'{r["precision"]:>9.4f}{r["ap"]:>8.4f}{r["auc"]:>8.4f}'
                  f'{thr:>7.3f}{r["oracle"]["tpr"]:>8.3f}', flush=True)
            out['_partial'] = {'cell': cell, 'done': len(rows),
                               'of': len(names)}
            flush()
        a = aggregate(rows)
        a['oracle'] = {k: float(np.nanmean([r['oracle'][k]
                                            for r in rows.values()]))
                       for k in KEYS}
        out[cell] = {'aggregate': a, 'per_design': rows, 'n': len(rows)}
        out.pop('_partial', None)
        flush()
        print(summary(cell, a), flush=True)


def run_gnn4ht(args, keep, out, flush):
    from gnn4ht import train
    data = {r: {d['name']: d for d in load_gnn4ht(r, keep, args.bc_k,
                                                 args.drop_type,
                                                 args.fixed_scale,
                                                 args.type_only)}
            for r in REPS}
    names = sorted(set(data['shipped']) & set(data['co-synthesized']))
    print('  %d matched designs, %d shared input features\n'
          % (len(names), data['shipped'][names[0]]['X'].shape[1]), flush=True)
    for tr_rep, te_rep in args.cells:
        cell = tr_rep + ' -> ' + te_rep
        print('  === %s ===' % cell, flush=True)
        print(f'  {"design":<18}{"TPR":>8}{"TNR":>8}{"prec":>9}{"AP":>8}'
              f'{"AUC":>8}', flush=True)
        rows = {}
        for name in names:
            tr = [data[tr_rep][n] for n in names if n != name]
            model = train(tr, args.units, args.layers, args.pos_weight,
                          args.lr, args.max_epochs, args.patience, args.seed)
            te = data[te_rep][name]
            with torch.no_grad():
                z = model(te['x'], te['ei'])
                p = z.argmax(1).numpy()
                sc = torch.softmax(z, 1)[:, 1].numpy()
            r = metrics(te['y'], p, sc)
            rows[name] = r
            print(f'  {name:<18}{r["tpr"]:>8.3f}{r["tnr"]:>8.3f}'
                  f'{r["precision"]:>9.4f}{r["ap"]:>8.4f}{r["auc"]:>8.4f}',
                  flush=True)
            out['_partial'] = {'cell': cell, 'done': len(rows),
                               'of': len(names)}
            flush()
        a = aggregate(rows)
        out[cell] = {'aggregate': a, 'per_design': rows, 'n': len(rows)}
        out.pop('_partial', None)
        flush()
        print(summary(cell, a), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['trojansaint', 'gnn4ht'],
                    required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--exclude', default='',
                    help='comma-separated design-name prefixes to leave out. '
                         'EthernetMAC10GE is 267,508 of the 314,086 nodes in '
                         'the host-library co-synthesized corpus -- 85 percent '
                         'of the compute -- and carries THREE OR FOUR core '
                         'Trojan cells per design, a base rate of 0.004%. An '
                         'AUC over three positives is noise, and those four '
                         'designs are the ones whose formal equivalence could '
                         'not be established (the WebAssembly yosys traps at '
                         '102k nodes). Excluding them takes the 2x2 from about '
                         '19 hours to about 1.5.')
    ap.add_argument('--ship_dir', default='',
                    help='the shipped graph directory. The default, '
                         'data/vendor_graphs, was built BEFORE the two parsing '
                         'fixes of 2026-09-10 (same-file submodule '
                         'instantiations counted as gates; Trojan marking by '
                         'prefix instead of substring) and is missing '
                         'RS232-T1100 and RS232-T1500. Use '
                         'data/vendor_graphs_exact.')
    ap.add_argument('--cosyn_dir', default='',
                    help='the co-synthesized graph directory. Empty keeps the '
                         'old nine-primitive benchmark_resynth build, whose '
                         'thirteen dead type columns confound "erased record" '
                         'with "changed vocabulary". Point it at '
                         'data/cosyn_hostlib_graphs for the host-library build '
                         'and pass --cosyn_layout vendor with it.')
    ap.add_argument('--cosyn_layout', choices=['prim9', 'vendor'],
                    default='prim9',
                    help="how to read the co-synthesized side's feature "
                         'matrix. vendor = built by netlist_graph, first '
                         'eighteen columns are the functional groups.')
    ap.add_argument('--tag', default='')
    ap.add_argument('--only_offdiagonal', action='store_true',
                    help='skip the two same-representation cells')
    ap.add_argument('--type_only', action='store_true',
                    help='the exact complement of --drop_type: keep ONLY the '
                         'eighteen cell-type columns and drop the degrees, '
                         'distances and centralities. Run both; a mechanism '
                         'claim needs the two to agree.')
    ap.add_argument('--drop_type', action='store_true',
                    help='remove the gate-type block from BOTH representations. '
                         'The four columns left -- in-degree, out-degree, '
                         'distance to PI, distance to PO -- have standard '
                         'deviation 1.0 on both sides, so there is no scaling '
                         'mismatch left for a cross-representation fall to be '
                         'blamed on.')
    ap.add_argument('--fixed_scale', action='store_true',
                    help="TrojanSAINT's own scaling instead of per-design "
                         "z-scoring: one-hot at 0/1, numeric columns by fixed "
                         "divisors. Keeps the gate-type block in place -- the "
                         "controlled variable does not move -- while removing "
                         "the 4x to 7x encoding difference z-scoring puts on "
                         "the same gate type across the two representations.")
    ap.add_argument('--cells', default='',
                    help='comma-separated 1-based indices into the fixed cell '
                         'order (1 shipped->shipped, 2 shipped->co-synthesized, '
                         '3 co-syn->co-syn, 4 co-syn->shipped). Empty = all.')
    ap.add_argument('--resume', action='store_true',
                    help='keep the cells an earlier run finished and run only '
                         'the rest; the existing log is not archived')
    # TrojanSAINT
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--walk', type=int, default=4)
    ap.add_argument('--batch', type=int, default=3000)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--no_class_weight', action='store_true')
    # GNN4HT
    ap.add_argument('--units', type=int, default=64)
    ap.add_argument('--pos_weight', type=float, default=1.0)
    ap.add_argument('--max_epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bc_k', type=int, default=200)
    args = ap.parse_args()
    global SHIP_DIR, COSYN_DIR, COSYN_LAYOUT
    if args.ship_dir:
        SHIP_DIR = args.ship_dir
    if args.cosyn_dir:
        COSYN_DIR = args.cosyn_dir
    COSYN_LAYOUT = args.cosyn_layout
    assert not (args.cosyn_dir and args.cosyn_layout == 'prim9'
                and 'hostlib' in args.cosyn_dir), (
        'the host-library graphs are in the vendor layout; reading them as '
        'nine primitives would silently take the wrong eighteen columns')

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Ordered so that an interruption still leaves the pair that answers the
    # question: the baseline first, the attack second.
    cells = [('shipped', 'shipped'), ('shipped', 'co-synthesized'),
             ('co-synthesized', 'co-synthesized'),
             ('co-synthesized', 'shipped')]
    if args.only_offdiagonal:
        cells = [c for c in cells if c[0] != c[1]]
    if args.cells:
        pick = [int(x) for x in args.cells.split(',')]
        cells = [cells[i - 1] for i in pick]
    args.cells = cells

    keep = matched_names()
    bad = tuple(x for x in args.exclude.split(',') if x)
    if bad:
        dropped = [n for n in keep if n.startswith(bad)]
        keep = [n for n in keep if not n.startswith(bad)]
        print('  --exclude dropped %d designs: %s\n'
              % (len(dropped), ', '.join(dropped)), flush=True)
    p = os.path.join(EXP_DIR,
                     'logs/cosyn_transfer_%s%s.json' % (args.method, args.tag))
    out = {'config': {k: v for k, v in vars(args).items() if k != 'cells'},
           'cells': [a + ' -> ' + b for a, b in cells],
           'matched_designs': keep, 'complete': False}
    if args.resume and os.path.exists(p):
        # A cell is finished only when its aggregate was written, which happens
        # after its last fold; a cell interrupted mid-sweep left its folds under
        # '_partial' and is rerun whole. The existing file is NOT archived here
        # -- archiving it would move the finished cells out of the way and the
        # resumed run would have nothing to keep.
        old = json.load(open(p))
        done = [c for c in CELLS_ALL
                if isinstance(old.get(c), dict) and 'aggregate' in old[c]]
        for c in done:
            out[c] = old[c]
        args.cells = [c for c in cells if (c[0] + ' -> ' + c[1]) not in done]
        print('resuming: %d cell(s) already finished, %d to run'
              % (len(done), len(args.cells)))
        for c in done:
            print('  keeping  %s' % c)
    else:
        archive_log(p)

    def flush():
        json.dump(out, open(p, 'w'), indent=1, default=float)

    flush()
    t0 = time.time()
    print('Cross-representation transfer, %s\n' % args.method, flush=True)
    if args.method == 'trojansaint':
        run_saint(args, keep, out, flush)
    else:
        run_gnn4ht(args, keep, out, flush)
    out['complete'] = True
    flush()
    print('  %.0fs  -> %s' % (time.time() - t0, p), flush=True)


if __name__ == '__main__':
    main()
