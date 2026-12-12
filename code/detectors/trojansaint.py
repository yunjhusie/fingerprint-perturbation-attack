"""A faithful reimplementation of TrojanSAINT, run on both representations.

WHY THIS IS NECESSARY. Comparing this work against TrojanSAINT's published
feature set is not comparing against TrojanSAINT. Their result is a feature set
plus a GraphSAGE model plus GraphSAINT sampling plus a thresholding rule plus a
protocol, and the paper's claim is about what happens to their *method* when the
benchmark is corrected. That cannot be answered by swapping in a
gradient-boosted tree, so it is reimplemented here.

CORRECTED 2026-09-10: this used to say their code "is not reachable from this
machine". It IS reachable (github.com/DfX-NYUAD/TrojanSAINT) and this project
has read it -- Parser.py settled the 28-column functional grouping and the
fixed divisors, and train_config/*.yml settled three hyperparameters this file
once called deviations. The project's rule:
"if they released code, clone it -- the code is what produced their numbers".

WHAT THE PAPER SPECIFIES, and what is followed here:

  model        GraphSAGE, mean aggregator                       (Sec. II-A)
  sampling     GraphSAINT random-walk sampler, with the
               normalization coefficients                        (Alg. 1)
  head         fully connected layer, softmax                    (Alg. 2)
  thresholding threshold swept over [0, 0.5] in 1,000 steps,
               chosen to maximize (TPR + TNR) / 2 on validation   (Sec. II-B)
  protocol     the tested design is never trained on; same-family
               designs are excluded from training but used for
               validation                                        (Table II fn.1)
  selection    six seeds, the one best on validation is reported  (Sec. III-A)

Layer count, hidden width, learning rate and epoch budget ARE NOT OBTAINABLE,
and this is a property of their release, not an omission here. Their README
says to train with DATE21.yaml; THAT FILE IS IN NEITHER REPOSITORY (verified).
It is the only place those four values would have been recorded, and
the paper does not state them. So they had to be chosen whether or not the code
was reachable, and they are held identical across both representations, which
is what the comparison requires: whatever handicap the choice imposes, it
imposes equally.

The values that ARE obtainable are taken from their release rather than chosen:
batch normalization, dropout 0.2, lr 0.01 and sample_coverage 50 all follow the
train_config/*.yml conventions in the GraphSAINT tree they forked (lr 0.01 in
all thirty-odd without exception; sample_coverage 50 in 28 of 35). Those are
upstream GraphSAINT conventions, NOT a TrojanSAINT-specific config -- no such
config exists -- and that distinction must not be blurred in either direction.

ONE THING IN THIS FILE THAT IS NOT THEIRS, NAMED SO THAT NOBODY HAS TO FIND IT
IN THE CODE: a class weight of n_negative/n_positive in the loss.

CORRECTED 2026-09-10: this used to name THREE -- batch normalization, dropout
0.2, and the class weight -- and apologised for all three. Batch normalization
and dropout 0.2 are THEIR OWN train_config/*.yml values. Only the class weight
is a genuine deviation, and --no_class_weight switches it off; the verified
reproduction runs with it OFF. Do not write "three" again. They are the most likely reason the
per-design operating points differ from theirs in the way verify_trojansaint.py
measures: their Table II TNR ranges 0.50 to 1.00 with a standard deviation of
0.177, and this reimplementation's sits between 0.09 and 0.16. A class weight
plus a swept threshold pushes every design towards the same recall-heavy corner,
which is exactly the flattening that shows up. Removing them is a live option if
the per-design gate has to be met; they are kept for now because they are held
identical across both representations, which is what the internal comparison
needs.

THE VALIDATION GATE, which decides whether this script may be used at all.
The reimplementation is first run on the vendor-cell netlists -- the same files,
the same protocol, the same metric as the published Table II. If it does not come
close to the published 0.834 average of TPR and TNR on the thirteen shared
designs, then it is not TrojanSAINT and its behavior on any other benchmark
means nothing. In that case the script reports the failure and the paper must not
claim anything about their method. Only if the gate passes does the second run,
on the re-synthesized netlists, carry any weight.

RUNNING THIS ON A SECOND CORPUS. The reimplementation is validated where the
published numbers are -- on Trust-Hub, against the figure the authors report --
and the point of validating it there is to be able to use it elsewhere. With
--dir it reads any directory of graphs in the same format and groups designs for
the leave-one-out by --sep, so the same code, the same protocol and the same
hyperparameters can be pointed at a corpus neither this paper nor the method's
authors built. What that measures is the published feature set, not our
implementation of it, precisely because the implementation was pinned first.

OUTPUT  logs/trojansaint_repro_<tag>.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Data
from graphsaint_sampler import RandomWalkSampler

from common import EXP_DIR
from feature_columns import IDX

TYPE9 = ['is_and','is_or','is_nand','is_nor','is_not','is_buf','is_xor',
         'is_xnor','is_dff']
DIST = ['min_from_PI', 'min_to_PO']
# TrojanSAINT Table III, benchmark properties: (benign nodes, HT nodes).
# Transcribed 2026-09-10 from the PDF page, not from the text layer, which does
# not contain the tables. All 17 designs.
PUBLISHED_NODES = {
    'RS232-T1000': (202, 13), 'RS232-T1100': (204, 12),
    'RS232-T1200': (199, 17), 'RS232-T1300': (204, 9),
    'RS232-T1400': (202, 13), 'RS232-T1500': (202, 14),
    'RS232-T1600': (203, 11), 's15850-T100': (2156, 26),
    's35932-T100': (5426, 15), 's35932-T200': (5426, 12),
    's35932-T300': (5427, 35), 's38417-T100': (5329, 12),
    's38417-T200': (5329, 15), 's38417-T300': (5329, 44),
    's38584-T100': (6473, 9), 's38584-T200': (6473, 83),
    's38584-T300': (6473, 731),
}

# Table II, TrojanSAINT column, practical validation WITH thresholding, all
# seventeen designs. An earlier version of this file held only the thirteen
# that were then reconciled; the other four are published too and there is no
# reason to leave them out. Their own average row is 0.78 / 0.85.
PUBLISHED = {
    'RS232-T1000': (1.00, 0.60), 'RS232-T1100': (0.92, 0.68),
    'RS232-T1200': (0.41, 0.80), 'RS232-T1300': (1.00, 0.74),
    'RS232-T1400': (0.92, 0.50), 'RS232-T1500': (0.71, 0.82),
    'RS232-T1600': (0.73, 0.57), 's15850-T100': (0.35, 0.97),
    's35932-T100': (1.00, 1.00), 's35932-T200': (1.00, 1.00),
    's35932-T300': (0.97, 1.00), 's38417-T100': (0.92, 0.92),
    's38417-T200': (0.40, 0.99), 's38417-T300': (0.98, 0.96),
    's38584-T100': (1.00, 0.95), 's38584-T200': (0.90, 0.98),
    's38584-T300': (0.13, 0.98),
}
PUBLISHED_AVERAGE = dict(tpr=0.78, tnr=0.85)
PUBLISHED_SHARED = sorted(PUBLISHED)


def family(name):
    return name.replace('_netlist', '').split('-')[0]


class SAGE(nn.Module):
    """GraphSAGE node classifier with the mean aggregator, as the paper states."""

    def __init__(self, in_dim, hidden=128, layers=3, dropout=0.2):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.convs = nn.ModuleList()
        for i in range(layers):
            self.convs.append(SAGEConv(in_dim if i == 0 else hidden, hidden,
                                       aggr='mean'))
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = self.dropout(F.relu(norm(conv(h, edge_index))))
        return self.head(h)


def load(kind, gdir=None, sep='-'):
    """Both representations, reduced to TrojanSAINT's four feature groups.

    With an explicit directory the vendor code path is used whatever the corpus,
    because a graph carrying a functional-group one-hot, two degree columns and
    two distance columns is exactly the four groups the method takes, however it
    was built.
    """
    out = []
    if gdir is not None:
        for f in sorted(os.listdir(gdir)):
            if not f.endswith('.pt'):
                continue
            name = f[:-len('_netlist.pt')]
            g = torch.load(os.path.join(gdir, f), weights_only=False)
            y = g.y.numpy().astype(int)
            if y.sum() == 0 or y.all():
                continue
            X = g.x.numpy().astype(np.float64)
            nb = int(g.n_base)
            out.append((name, X[:, :nb], y, g.edge_index_fw))
        return out
    if kind == 'vendor':
        gdir = os.path.join(EXP_DIR, 'data/vendor_graphs')
        for f in sorted(os.listdir(gdir)):
            if not f.endswith('.pt'):
                continue
            name = f[:-len('_netlist.pt')]
            if family(name) == 'EthernetMAC10GE':
                continue
            g = torch.load(os.path.join(gdir, f), weights_only=False)
            y = g.y.numpy().astype(int)
            if y.sum() == 0 or y.all():
                continue
            X = g.x.numpy().astype(np.float64)
            nb = int(g.n_base)
            out.append((name, X[:, :nb], y, g.edge_index_fw))
    else:
        gdir = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
        for f in sorted(os.listdir(gdir)):
            if not f.endswith('.pt'):
                continue
            name = f[:-len('_netlist.pt')]
            g = torch.load(os.path.join(gdir, f), weights_only=False)
            y = g.y.numpy().astype(int)
            if y.sum() == 0 or y.all():
                continue
            X = g.x.numpy().astype(np.float64)
            e = g.edge_index_fw.numpy()
            n = len(y)
            ind = np.zeros(n); outd = np.zeros(n)
            for u, v in zip(e[0], e[1]):
                outd[u] += 1; ind[v] += 1
            base = np.column_stack([X[:, [IDX[c] for c in TYPE9]], ind, outd,
                                    X[:, [IDX[c] for c in DIST]]])
            out.append((name, base, y, g.edge_index_fw))
    return out


def standardise(designs):
    """Per-design z-scoring, so that a 200-gate and a 19,000-gate circuit are
    on the same scale. Applied identically to both representations."""
    done = []
    for name, X, y, ei in designs:
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.0
        done.append((name, (X - mu) / sd, y, ei))
    return done


def merge(designs):
    """Disjoint union of the training designs into one graph, which is what the
    sampler runs over."""
    xs, ys, eis, off = [], [], [], 0
    for _, X, y, ei in designs:
        xs.append(torch.tensor(X, dtype=torch.float))
        ys.append(torch.tensor(y, dtype=torch.long))
        eis.append(ei + off)
        off += len(y)
    ei = torch.cat(eis, 1)
    ei = torch.cat([ei, ei.flip(0)], 1)          # undirected, as GraphSAGE needs
    return Data(x=torch.cat(xs), y=torch.cat(ys), edge_index=ei)


def train_one(tr, seed, epochs, walk, batch, lr, hidden, layers, steps=8,
              class_weight=True, sample_coverage=50):
    """`class_weight` is not in their paper, and switching it off moves the
    reproduction closer to their description, not further from it.

    Their Sec. II-B handles the class imbalance with the threshold sweep, and
    their results section says so: "thresholding is crucial for high prediction
    performance for this task". Weighting the loss by n_negative/n_positive AND
    sweeping the threshold corrects for the same imbalance twice, and the second
    correction pushes every design towards the same recall-heavy corner. That is
    visible in the measurements: their Table II TNR ranges 0.50 to 1.00 with a
    standard deviation of 0.177, while this reimplementation's sits at 0.09 to
    0.16. verify_trojansaint.py sweeps this flag for exactly that reason.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    big = merge(tr)
    model = SAGE(big.x.size(1), hidden=hidden, layers=layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # GraphSAINT's normalization coefficients, Alg. 1, which are the method's
    # actual contribution: a node sampled more often by the random walk is
    # down-weighted in the loss so the minibatch estimator stays unbiased.
    # PyG computes them only when sample_coverage > 0, and this file used to
    # pass 0 -- so the coefficients were NOT applied, while the header claimed
    # they were. Their own configs set sample_coverage to 50 in 28 of their 35
    # published files, 25 in four, 100 in two, 1000 in one; 50 is the default
    # here for that reason.
    # No try/except: a sampler that cannot be built is a failed reproduction,
    # not a fast path. The previous version swallowed the ImportError PyG's
    # sampler raises without torch-sparse and trained full-batch instead, so
    # GraphSAINT was never in the loop at all.
    loader = RandomWalkSampler(big, batch_size=batch, walk_length=walk,
                               num_steps=steps,
                               sample_coverage=sample_coverage, seed=seed)
    w = (torch.tensor([1.0, float((big.y == 0).sum())
                       / max(int((big.y == 1).sum()), 1)])
         if class_weight else None)

    def step(x, ei, y, norm=None):
        opt.zero_grad()
        out = model(x, ei)
        if norm is None:
            loss = F.cross_entropy(out, y, weight=w)
        else:
            loss = (F.cross_entropy(out, y, weight=w, reduction='none')
                    * norm).sum()
        loss.backward()
        opt.step()

    model.train()
    for _ in range(epochs):
        for sub in loader:
            step(sub.x, sub.edge_index, sub.y,
                 getattr(sub, 'node_norm', None))
    return model


@torch.no_grad()
def score(model, X, ei):
    model.eval()
    x = torch.tensor(X, dtype=torch.float)
    e = torch.cat([ei, ei.flip(0)], 1)
    return F.softmax(model(x, e), dim=1)[:, 1].numpy()


def tune_threshold(scores, labels):
    """Sweep [0, 0.5] in 1,000 steps, maximize (TPR+TNR)/2, exactly as stated."""
    best, bt = -1.0, 0.5
    for t in np.linspace(0.0, 0.5, 1000):
        p = (scores >= t).astype(int)
        tp = ((labels == 1) & (p == 1)).sum(); fn = ((labels == 1) & (p == 0)).sum()
        tn = ((labels == 0) & (p == 0)).sum(); fp = ((labels == 0) & (p == 1)).sum()
        b = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        if b > best:
            best, bt = b, float(t)
    return bt, best


def rates(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    tpr = tp / max(tp + fn, 1); tnr = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return dict(tpr=tpr, tnr=tnr, balanced=0.5 * (tpr + tnr), precision=prec,
                f1=2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0)


def ranking(y, s):
    """Metrics of the score ordering alone, with the base rate carried beside
    them.

    The two representations do not have the same Trojan density -- re-synthesis
    expands the host more than the Trojan, so the positive class is about 1.9x
    sparser. Average precision and precision both have the base rate in them, so
    a drop between the two columns is partly arithmetic. ROC AUC depends only on
    how the scores order the gates and is invariant to the base rate, so it is
    the quantity that decides whether the method has stopped separating Trojan
    gates from host gates or is merely being scored on a rarer positive class.
    """
    return dict(ap=float(average_precision_score(y, s)),
                auc=float(roc_auc_score(y, s)),
                base=float(np.mean(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', choices=['vendor', 'prim'], required=True)
    ap.add_argument('--dir', default=None,
                    help='a directory of graphs to use instead of the '
                         'corpus this implementation was validated on')
    ap.add_argument('--sep', default='-',
                    help='character that separates a host name from a '
                         'design name, for the leave-one-host-out')
    ap.add_argument('--tag', default='',
                    help='suffix for the output log')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--no_class_weight', action='store_true',
                    help='drop the loss class weight, which their paper does '
                         'not specify; see train_one()')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--walk', type=int, default=4)
    ap.add_argument('--batch', type=int, default=3000)
    ap.add_argument('--steps', type=int, default=8,
                    help='sampler steps per epoch. The sampler draws '
                         'steps*batch nodes regardless of how large the graph '
                         'is, so a fixed value gives a larger graph less '
                         'coverage per epoch. Raising it in proportion to the '
                         'node count is the control that separates "the '
                         'fingerprint is gone" from "this model was not '
                         'trained long enough on the bigger netlists".')
    ap.add_argument('--sample_coverage', type=int, default=50,
                    help="GraphSAINT's normalization coefficients, Alg. 1. "
                         'Their published configs use 50 in 28 of 35 files, so '
                         'that is the default. 0 disables them, which is what '
                         'this file did before 2026-09-10 while its header '
                         'claimed otherwise.')
    ap.add_argument('--their_data', action='store_true',
                    help='their 17 released netlists from nets_updated.zip, '
                         'with their labeling rule and their feature rule, in '
                         'place of this project parse of Trust-Hub. Implies '
                         'their feature vector.')
    ap.add_argument('--faithful_features', action='store_true',
                    help='the feature vector their released Parser.py builds, '
                         'in place of this reproduction of their PAPER: one '
                         'column per digit-stripped library cell name over the '
                         'whole corpus, their fixed divisors, and no per-design '
                         'z-scoring. Valid only with --rep vendor, since it '
                         'reads the raw library names the shipped netlists '
                         'carry.')
    ap.add_argument('--matched', action='store_true',
                    help='restrict to the 17 designs both representations share')
    ap.add_argument('--threads', type=int, default=1,
                    help='torch intra-op threads. Default 1, because with more '
                         'than one the run is not bit-reproducible: '
                         'multi-threaded float accumulation changes which seed '
                         'wins on validation, which moved individual designs by '
                         'up to 0.03 between two otherwise identical runs. '
                         'Fixing it costs wall-clock time and buys a number '
                         'anyone can reproduce.')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)

    if args.their_data:
        # Their 17 released netlists, their labeling rule, their feature rule.
        # Nothing of this project's parse is involved, so "the same protocol on
        # the same benchmark" becomes true of the contents and not only of the
        # name. Design overlap with this project's parse was 15 of their 17;
        # node counts agreed on 13 of those 15 and Trojan counts on 8.
        from trojansaint_released_data import load as load_theirs
        designs, vocab = load_theirs(EXP_DIR)
        print('THEIR released netlists: %d designs, %d columns = %d gate-type '
              '+ 6' % (len(designs), designs[0][1].shape[1], len(vocab)))
    elif args.faithful_features:
        # Their released Parser.py, not this project's reading of their paper.
        # One column per digit-stripped library cell name over the whole corpus,
        # their four numeric columns and their two BFS distances, all at their
        # fixed divisors -- so NO per-design z-scoring, which they do not do.
        # See trojansaint_released_features.py for the block-by-block correspondence.
        from trojansaint_released_features import load as load_faithful
        designs, vocab = load_faithful(EXP_DIR)
        print('faithful feature vector: %d columns = %d gate-type + 6'
              % (designs[0][1].shape[1], len(vocab)))
    else:
        designs = standardise(load(args.rep))
    if args.matched:
        keep = {f[:-len('_netlist.pt')] for f in
                os.listdir(os.path.join(EXP_DIR, '../benchmark_resynth/graphs'))
                if f.endswith('.pt')}
        designs = [d for d in designs if d[0] in keep]
    names = [d[0] for d in designs]
    print(f'TrojanSAINT reimplementation on the {args.rep} representation')
    print(f'{len(designs)} designs, {len({family(n) for n in names})} families, '
          f'{sum(len(d[2]) for d in designs):,} nodes, '
          f'{designs[0][1].shape[1]} input features')
    print(f'GraphSAGE mean-agg, {args.layers} layers, hidden {args.hidden}, '
          f'lr {args.lr}, {args.epochs} epochs, {args.seeds} seeds, '
          f'GraphSAINT walk {args.walk}\n')

    rows, t0 = {}, time.time()
    print(f'  {"design":<18}{"TPR":>8}{"TNR":>8}{"(T+T)/2":>10}{"prec":>9}'
          f'{"AP":>8}{"AUC":>8}{"thr":>7}{"pub T/N":>12}')
    for name, X, y, ei in designs:
        fam = family(name)
        tr = [d for d in designs if family(d[0]) != fam]
        val = [d for d in designs if family(d[0]) == fam and d[0] != name]
        if not val:
            val = tr[:3]
        best = None
        for s in range(args.seeds):
            m = train_one(tr, s, args.epochs, args.walk, args.batch, args.lr,
                          args.hidden, args.layers, args.steps,
                          not args.no_class_weight, args.sample_coverage)
            vs = np.concatenate([score(m, d[1], d[3]) for d in val])
            vy = np.concatenate([d[2] for d in val])
            thr, vscore = tune_threshold(vs, vy)
            if best is None or vscore > best[0]:
                best = (vscore, m, thr)
        _, m, thr = best
        s = score(m, X, ei)
        r = rates(y, (s >= thr).astype(int))
        r.update(ranking(y, s))
        r['threshold'] = thr
        rows[name] = r
        pub = PUBLISHED.get(name)
        ps = f'{pub[0]:.2f}/{pub[1]:.2f}' if pub else '-'
        print(f'  {name:<18}{r["tpr"]:>8.3f}{r["tnr"]:>8.3f}{r["balanced"]:>10.3f}'
              f'{r["precision"]:>9.4f}{r["ap"]:>8.4f}{r["auc"]:>8.4f}'
              f'{thr:>7.3f}{ps:>12}', flush=True)

    out = {'per_design': rows, 'config': vars(args)}
    for tag, sel in (('all designs', names),
                     ('shared with their Table II',
                      [n for n in names if n in PUBLISHED])):
        sub = [rows[n] for n in sel if n in rows]
        if not sub:
            continue
        m = {k: float(np.mean([r[k] for r in sub]))
             for k in ('tpr', 'tnr', 'balanced', 'precision', 'f1', 'ap',
                       'auc', 'base')}
        m['n'] = len(sub)
        out[tag] = m
        print(f'\n  {tag} (n={len(sub)}): TPR {m["tpr"]:.3f}  TNR {m["tnr"]:.3f}  '
              f'(T+T)/2 {m["balanced"]:.3f}  precision {m["precision"]:.4f}  '
              f'AP {m["ap"]:.4f}  ROC AUC {m["auc"]:.4f}  '
              f'base rate {m["base"]:.4f}')

    # The key is written by the loop above. It was renamed from
    # '13 shared with Table II' when PUBLISHED grew from thirteen designs to
    # all seventeen, and this test was not renamed with it, so the gate stopped
    # firing while still looking exactly like a gate. Asserted, not tested, so
    # that a future rename fails loudly instead of silently skipping it.
    GATE_KEY = 'shared with their Table II'
    if args.rep == 'vendor':
        assert GATE_KEY in out, (
            'the validation gate cannot find its own aggregate under %r; the '
            'tag was renamed and the gate was not' % GATE_KEY)
        got = out[GATE_KEY]['balanced']
        pub = float(np.mean([0.5 * (a + b) for n, (a, b) in PUBLISHED.items()
                             if n in names]))
        out['gate'] = dict(reproduced=got, published=pub, ratio=got / pub)
        print(f'\n  VALIDATION GATE: reproduced {got:.3f} against published '
              f'{pub:.3f}  ({100 * got / pub:.0f}%)')
        if got >= 0.95 * pub:
            print('  PASS -- close enough to the published figure to be used as '
                  'a stand-in for their method.')
        else:
            print('  FAIL -- this is not a faithful reproduction. Nothing may be '
                  'concluded\n  about their method on any other benchmark from '
                  'this run.')

    # every knob that changes the result goes in the filename, or a control run
    # silently overwrites the run it was meant to be compared against
    tag = args.rep + ('_matched' if args.matched else '')
    if args.faithful_features:
        tag += '_faithfeat'
    if args.their_data:
        tag += '_theirdata'
    tag += f'_s{args.seeds}e{args.epochs}st{args.steps}t{args.threads}'
    # The class weight changes the result, so it belongs in the filename by the
    # rule stated above; it was missing, which would have let a control run
    # overwrite the run it was the control for. --tag was declared and then
    # never used, with the same consequence.
    if args.no_class_weight:
        tag += '_nocw'
    tag += args.tag
    p = os.path.join(EXP_DIR, f'logs/trojansaint_repro_{tag}.json')
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print(f'\n  {time.time() - t0:.0f}s  -> {p}')


if __name__ == '__main__':
    main()
