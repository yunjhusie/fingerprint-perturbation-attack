"""Cross-family generalization for gate-level Trojan detection, and a normalization that targets it.

THE PROBLEM. Published gate-level Trojan detectors report high numbers under
protocols that keep sibling circuits in training. When the held-out circuit comes
from an architecture the detector has not seen, the numbers collapse. An
independent study reports micro-F1 0.80 within the RS232 family against 0.06
across ISCAS circuits (arXiv 2601.18696); transfer_matrix.py measures 0.2803
leave-one-design-out against 0.0238 leave-one-host-family-out on the original
Trust-Hub circuits here. Both are the same failure.

THE DIAGNOSIS THIS FILE ACTS ON. feature_separability.py measures which single
features carry the Trojan/benign signal in an original circuit, and the strongest
are distances to the ports -- min_from_PI at ROC AUC 0.718, min_to_PO at 0.679.
Those are absolute hop counts. RS232 is a few thousand gates and around twenty
logic levels deep; s38417 is eighteen thousand gates. "Eight hops from a primary
input" is a different statement in each, so a model fitted on one family is
reading a scale that does not exist in the next.

THE PROPOSAL. Replace every scale-carrying feature by its RANK WITHIN ITS OWN
DESIGN, expressed as a quantile in [0, 1]. Fan-out of 3 becomes "larger than 90%
of the gates in this circuit". A model then learns a statement about a gate's
position in its own circuit, which is the kind of statement that can transfer.
Binary features -- gate type, port flags, pin roles -- are left alone; there is
no scale in them to remove.

Normalization is computed per design at inference time from that design alone, so
nothing about the test circuit leaks into training and the transform is available
for a netlist arriving on its own.

    --mode raw     features as the graph builder produces them (the baseline)
    --mode rank    per-design quantile for the scale-carrying columns
    --mode both    print both, which is the comparison that matters

EVALUATION. Leave one host family out, over whatever families the graph
directories supply. Gate-level precision, recall and F1 pooled over the held-out
designs, plus average precision, which is the metric that survives a 1% base rate
-- at that density a threshold of 0.5 says more about calibration than about
whether the ranking is any good.

OUTPUT  logs/feature_columns.json
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import EXP_DIR

FEATURE_ORDER = [
    'is_and', 'is_or', 'is_nand', 'is_nor', 'is_not', 'is_buf', 'is_xor',
    'is_xnor', 'is_dff',
    'is_ck', 'is_d', 'is_q', 'is_rst', 'is_set',
    'is_PI', 'is_PO',
    'is_sink_gate', 'fanin_2level', 'fanout_2level', 'fanout_dff_count',
    'fanin_same_type', 'level',
    'min_from_PI', 'max_from_PI', 'min_to_PO', 'max_to_PO',
    'min_from_DFF', 'max_from_DFF', 'min_to_DFF', 'max_to_DFF',
    'min_from_COMB', 'max_from_COMB', 'min_to_COMB', 'max_to_COMB',
    'min_from_GND', 'max_from_GND', 'min_from_VDD', 'max_from_VDD',
    'in_4lvl_cnt', 'out_4lvl_cnt', 'in_type_cnt', 'out_type_cnt',
    'p_is_1',
    'num_1to0', 'num_0to1', 'longest_1', 'longest_0', 'total_1',
]
IDX = {f: i for i, f in enumerate(FEATURE_ORDER)}

# Columns that are constant zero in every design (build_graph.py's
# DISABLED_FEATURES) carry nothing and are dropped from both modes so the two
# are compared on the same input width.
LIVE = [f for f in FEATURE_ORDER
        if f not in {'fanin_same_type', 'min_from_DFF', 'max_from_DFF',
                     'min_to_DFF', 'max_to_DFF', 'min_from_COMB',
                     'max_from_COMB', 'min_to_COMB', 'min_from_GND',
                     'max_from_GND', 'min_from_VDD', 'max_from_VDD', 'p_is_1'}]

# Binary indicators. Everything else in LIVE is a count, a depth or a tally, and
# is what the normalization is for.
BINARY = {'is_and', 'is_or', 'is_nand', 'is_nor', 'is_not', 'is_buf', 'is_xor',
          'is_xnor', 'is_dff', 'is_ck', 'is_d', 'is_q', 'is_rst', 'is_set',
          'is_PI', 'is_PO', 'is_sink_gate'}
SCALED = [f for f in LIVE if f not in BINARY]

# SCOAP controllability/observability, appended when --scoap supplies a cache.
# These are counts of primary-input assignments, so they carry design scale and
# belong in SCALED for the rank mode.
SCOAP_NAMES = ['cc0', 'cc1', 'co', 'cc_min', 'cc_max', 'cc_sum', 'ct',
               'log_cc_min', 'log_ct']

# set from --model; kept in a list so fit_predict can read it without threading
# another argument through every call site
MODEL = ['gbm']


def rank_normalise(X, cols):
    """Replace each named column by its within-design quantile.

    Ties take their average rank, so a column that is constant within a design
    becomes 0.5 everywhere rather than an arbitrary ordering, and contributes
    nothing -- which is the correct behavior for a feature that does not vary
    in this circuit.
    """
    Y = X.copy()
    n = len(X)
    if n == 0:
        return Y
    for j in cols:
        col = X[:, j]
        order = np.argsort(col, kind='mergesort')
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        # average ranks over ties
        s = col[order]
        i = 0
        while i < n:
            k = i
            while k + 1 < n and s[k + 1] == s[i]:
                k += 1
            if k > i:
                ranks[order[i:k + 1]] = (i + k) / 2.0
            i = k + 1
        Y[:, j] = ranks / max(n - 1, 1)
    return Y


def host_family(name):
    n = name.replace('_netlist', '')
    for v in ('_0.5_0', '_0.5_1', '_0.5_2'):
        if n.endswith(v):
            n = n[:-len(v)]
    if n.startswith('TRIT-'):
        m = re.match(r'TRIT-([a-z]\d+)', n)
        return 'TRIT-' + (m.group(1) if m else '?')
    if n.startswith('dc_') or n.startswith('genus_'):
        m = re.match(r'\w+?_top(\d+)', n)
        return 'contest-top' + (m.group(1) if m else '?')
    return n.split('-')[0]


def load_dir(d, tag, include=None, scoap_dir=None):
    """Load a graph directory, optionally keeping only names matching a regex.

    The filter exists because data/graphs holds both the TRIT-TC designs, which
    are used unmodified and are known to be correctly wired, and the
    transplanted designs, whose Trojans were found disconnected. Mixing them
    would put known-broken data into a study about generalization.
    """
    pat = re.compile(include) if include else None
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith('.pt'):
            continue
        if pat and not pat.search(f):
            continue
        g = torch.load(os.path.join(d, f), weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        X = g.x.numpy().astype(np.float64)[:, [IDX[c] for c in LIVE]]
        if scoap_dir:
            sp = os.path.join(scoap_dir, f[:-3] + '.npy')
            if not os.path.exists(sp):
                continue
            S = np.load(sp).astype(np.float64)
            if len(S) != len(X):
                continue
            X = np.concatenate([X, S], axis=1)
        out.append(dict(name=f[:-3], source=tag, family=host_family(f[:-3]),
                        X=X, y=y))
    return out


def oracle_f1(y, s):
    """Best gate F1 any threshold on this design's scores could reach.

    This is not a result -- the threshold is chosen with the labels in hand. It
    is the ceiling that per-design calibration could aim at, and the distance
    between it and the F1 at a fixed 0.5 is how much of the reported failure is
    calibration rather than ranking. Reported alongside the honest number, never
    instead of it.
    """
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    pos = max(int(y.sum()), 1)
    f1 = 2 * tp / (k + pos)
    return float(f1.max())


def topk_f1(y, s, k):
    """F1 when exactly k gates are flagged, k estimated without the labels."""
    k = max(1, min(int(k), len(s)))
    thr = np.partition(-s, k - 1)[k - 1]
    p = (-s <= thr).astype(int)
    return float(f1_score(y, p, zero_division=0))


def fit_predict(train, test, mode, seed, max_iter, class_weight='balanced'):
    width = train[0]['X'].shape[1]
    has_scoap = width > len(LIVE)
    names = LIVE + (SCOAP_NAMES if has_scoap else [])
    scaled = SCALED + (SCOAP_NAMES if has_scoap else [])
    cols = [names.index(c) for c in scaled]
    sc_cols = list(range(len(LIVE), width)) if has_scoap else []

    def prep(d):
        X = d['X']
        if mode == 'scoap_only':
            # the testability block on its own, to see how much of the gain the
            # released features were contributing at all
            X = X[:, sc_cols]
        elif mode == 'scoap_shuffled':
            # keep every SCOAP column's marginal distribution within the design
            # and destroy only which gate each value belongs to. If the gain
            # survives this, the gain was the extra columns rather than the
            # measurement, and the result is a confound.
            X = X.copy()
            rng = np.random.default_rng(abs(hash(d['name'])) % (2 ** 32))
            for j in sc_cols:
                X[:, j] = X[rng.permutation(len(X)), j]
        elif mode == 'rank':
            X = rank_normalise(X, cols)
        return X

    Xtr = np.concatenate([prep(d) for d in train])
    ytr = np.concatenate([d['y'] for d in train])
    cw = None if class_weight == 'none' else class_weight
    if MODEL[0] == 'logreg':
        # a linear model of a different family entirely, so a gain that shows up
        # in both is a property of the features rather than of tree splitting
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight=cw,
                                             random_state=seed, C=1.0))
    else:
        m = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=0.1, l2_regularization=1.0,
            class_weight=cw, random_state=seed)
    m.fit(Xtr, ytr)
    # the training-side Trojan rate, which is the only thing a deployed detector
    # would have to size its flag count with
    rate = float(ytr.mean())
    scores, labels, per = [], [], []
    for d in test:
        p = m.predict_proba(prep(d))[:, 1]
        scores.append(p)
        labels.append(d['y'])
        per.append(dict(design=d['name'],
                        ap=float(average_precision_score(d['y'], p))
                        if 0 < d['y'].sum() < len(d['y']) else float('nan'),
                        f1=float(f1_score(d['y'], (p >= .5).astype(int),
                                          zero_division=0)),
                        oracle_f1=oracle_f1(d['y'], p),
                        topk_f1=topk_f1(d['y'], p, rate * len(d['y']))))
    return np.concatenate(scores), np.concatenate(labels), per


def score(y, s):
    p = (s >= 0.5).astype(int)
    return dict(precision=float(precision_score(y, p, zero_division=0)),
                recall=float(recall_score(y, p, zero_division=0)),
                f1=float(f1_score(y, p, zero_division=0)),
                ap=float(average_precision_score(y, s)),
                auc=float(roc_auc_score(y, s)),
                base_rate=float(y.mean()), n_gates=int(len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', required=True,
                    help='tag=path or tag=path:regex -- the regex keeps only '
                         'matching design names from that directory')
    ap.add_argument('--modes', nargs='+', default=['raw', 'rank'],
                    choices=['raw', 'rank', 'scoap_only', 'scoap_shuffled'])
    ap.add_argument('--scoap', nargs='*', default=[],
                    help='tag=path pairs giving a SCOAP cache per --dirs tag. '
                         'A tag with no entry is loaded without SCOAP, so the '
                         'two feature sets must not be mixed within one run.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_iter', type=int, default=300)
    ap.add_argument('--model', choices=['gbm', 'logreg'], default='gbm',
                    help='the second model exists to check that a feature-set '
                         'gain is not a property of one learner')
    ap.add_argument('--class_weight', choices=['balanced', 'none'],
                    default='balanced',
                    help="'balanced' calibrates the model's probabilities to a "
                         "50/50 prior, which at a 0.2% Trojan rate guarantees "
                         "over-flagging at a 0.5 threshold. 'none' is the "
                         "control that separates that choice from the finding.")
    ap.add_argument('--min_family', type=int, default=1,
                    help='skip families with fewer designs than this')
    ap.add_argument('--out', default='logs/feature_columns.json')
    args = ap.parse_args()

    MODEL[0] = args.model
    designs = []
    for spec in args.dirs:
        tag, path = spec.split('=', 1)
        inc = None
        # a Windows drive letter also contains a colon, so only treat a colon as
        # the filter separator when it is not the second character of the path
        if ':' in path[2:]:
            head, tail = path[:2], path[2:]
            tail, inc = tail.split(':', 1)
            path = head + tail
        p = path if os.path.isabs(path) else os.path.join(EXP_DIR, path)
        sc = dict(x.split('=', 1) for x in args.scoap).get(tag)
        if sc and not os.path.isabs(sc):
            sc = os.path.join(EXP_DIR, sc)
        got = load_dir(p, tag, inc, sc)
        designs += got
        print(f'{tag}: {len(got)} designs from {p}')
    fams = sorted({d['family'] for d in designs})
    print(f'\n{len(designs)} designs, {len(fams)} host families')
    for f in fams:
        sub = [d for d in designs if d['family'] == f]
        dens = np.mean([d['y'].mean() for d in sub])
        print(f'  {f:<18}{len(sub):>4} designs   mean density {100 * dens:>6.3f}%')

    out = {}
    for mode in args.modes:
        S, Y, per = [], [], []
        print(f'\n=== mode {mode} : leave one host family out ===')
        print(f'  {"held-out family":<18}{"n":>4}{"P":>9}{"R":>9}{"F1@.5":>9}'
              f'{"AP":>9}{"AUC":>8}{"F1@topk":>9}{"F1@oracle":>9}')
        rows = {}
        for f in fams:
            te = [d for d in designs if d['family'] == f]
            tr = [d for d in designs if d['family'] != f]
            if len(te) < args.min_family or not tr:
                continue
            s, y, p = fit_predict(tr, te, mode, args.seed, args.max_iter,
                                  args.class_weight)
            r = score(y, s)
            rows[f] = dict(n=len(te), **r)
            S.append(s)
            Y.append(y)
            per += p
            ora = float(np.mean([x['oracle_f1'] for x in p]))
            tk = float(np.mean([x['topk_f1'] for x in p]))
            rows[f].update(oracle_f1=ora, topk_f1=tk)
            print(f'  {f:<18}{len(te):>4}{r["precision"]:>9.4f}{r["recall"]:>9.4f}'
                  f'{r["f1"]:>9.4f}{r["ap"]:>9.4f}{r["auc"]:>8.4f}'
                  f'{tk:>9.4f}{ora:>9.4f}', flush=True)
        S, Y = np.concatenate(S), np.concatenate(Y)
        pooled = score(Y, S)
        macro_ap = float(np.nanmean([x['ap'] for x in per]))
        out[mode] = dict(pooled=pooled, per_family=rows,
                         macro_ap=macro_ap,
                         macro_f1=float(np.mean([x['f1'] for x in per])),
                         macro_topk_f1=float(np.mean([x['topk_f1'] for x in per])),
                         macro_oracle_f1=float(np.mean([x['oracle_f1'] for x in per])),
                         per_design=per)
        print(f'  {"POOLED":<18}{"":>4}{pooled["precision"]:>9.4f}'
              f'{pooled["recall"]:>9.4f}{pooled["f1"]:>9.4f}'
              f'{pooled["ap"]:>9.4f}{pooled["auc"]:>8.4f}')
        print(f'  per-design mean: AP {macro_ap:.4f}   F1@.5 '
              f'{out[mode]["macro_f1"]:.4f}   F1@topk '
              f'{out[mode]["macro_topk_f1"]:.4f}   F1@oracle '
              f'{out[mode]["macro_oracle_f1"]:.4f}')

    if len(out) > 1:
        a, b = args.modes[0], args.modes[1]
        print(f'\n{b} vs {b if a == b else a}:')
        for k in ('f1', 'ap', 'auc'):
            va, vb = out[a]['pooled'][k], out[b]['pooled'][k]
            print(f'  pooled {k:<4} {va:.4f} -> {vb:.4f}'
                  f'   ({vb / va:.2f}x)' if va > 0 else
                  f'  pooled {k:<4} {va:.4f} -> {vb:.4f}')
        print(f'  per-design mean AP {out[a]["macro_ap"]:.4f} -> '
              f'{out[b]["macro_ap"]:.4f}')

    json.dump(out, open(os.path.join(EXP_DIR, args.out), 'w'), indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
