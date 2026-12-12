"""Is the fingerprint a property of TrojanSAINT, or of any input carrying cell type?

THE OBJECTION THIS ANSWERS. The paper's claim that a published detector reads the
record of separate mapping rests on one method. TrojanSAINT's four feature groups
fall from ROC AUC 0.7701 to 0.5019 when the netlist is re-synthesised, and their
full GraphSAGE loses a factor of 3.4 in average precision. A reader is entitled to
ask whether that is a fact about graph networks on gate-level netlists, or a fact
about that one 2023 architecture.

THIS FILE'S PREMISE WAS WRITTEN BEFORE THE OTHER REPRODUCTIONS EXISTED, AND HALF
OF IT NO LONGER HOLDS. It used to say that the population of reproducible
gate-level GNN detectors is one. That was wrong, and this project has since built
four: TrojanSAINT, NHTD-GL, GNN4HT and FP-GNN, each scored against its own
paper's published figures (see results/02_reproductions/). What remains true
is the part that motivated the file: TrojanSAINT's own Table I states that
GNN4TJ, HW2VEC and GRFTL are limited to RTL and cannot handle gate-level
netlists, and GNN4HT releases no code and identifies its designs only in a
figure.

WHY IT IS STILL WORTH RUNNING. Sampling four published methods is not a
controlled comparison: they differ in architecture AND in input AND in protocol
at once, so a difference between them cannot be attributed. This file holds
everything fixed except the two things in question.

WHAT THIS DOES INSTEAD. It stops sampling methods and isolates the cause. Three
message-passing architectures built on different principles -- GraphSAGE with the
mean aggregator, GCN with symmetric normalisation, GIN with a learned MLP
aggregator -- are each run twice: once on TrojanSAINT's own input, and once on
that same input with the cell-type one-hot deleted and nothing else changed. Each
of the six is run on both representations of the same seventeen circuits.

If the drop between representations tracks the presence of the cell-type columns
rather than the architecture, the finding is about the input, and it applies to
architectures nobody has built yet. If the drop differs by architecture, the cause
is architectural and the claim must stay confined to TrojanSAINT.

WHAT THIS DOES NOT CLAIM. It does not establish that published GNN detectors put
cell type in their inputs. That is a fact about their papers, read off their
feature tables, not measured here. This file supplies one leg: any architecture
whose input carries cell type inherits the record. Which published methods carry
it is the other leg.

PREDICTIONS, WRITTEN BEFORE THE RUN.

  P1  With cell type, every architecture falls further between the shipped and
      the co-synthesized netlists than the same architecture does without it.
  P2  Without cell type, every architecture is roughly flat across the two
      representations -- a drop under 0.05 of ROC AUC.
  P3  The drops with cell type agree within about 0.05 across the three
      architectures, because the cause is the deleted columns, not the aggregator.
  P4  On the shipped netlists, cell type helps: with-type AUC exceeds without-type
      AUC. It is real information there; it is information about who ran the
      synthesis.

  FALSIFIER. If the with-type drops differ by more than 0.10 across architectures,
  or if an architecture drops as far without cell type as with it, the effect is
  not attributable to the input and the general claim fails. That outcome is
  reported as it comes out.

PROTOCOL. Leave one host family out, per-design ROC AUC, mean over the held-out
designs -- mapping_invariance.py's protocol exactly, so the rows can be read
against the paper's invariance table. ROC AUC only: it is invariant to the base
rate, which differs by 1.9x between the representations, and it needs no
threshold, so nothing here depends on the operating-point choice that
trojansaint.py has to make. Labels shuffled within each design is the
control; a row whose shuffled column leaves 0.5 is reading something it should not.

OUTPUT  logs/architecture_vs_input.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]

from common import EXP_DIR
from trojansaint import family, load, merge, standardise


class Net(nn.Module):
    """One node classifier, three interchangeable aggregators.

    Everything outside the convolution -- depth, width, batch norm, dropout,
    head, optimiser -- is held identical, so the only thing that differs between
    the three is how a node combines its neighbours.
    """

    def __init__(self, arch, in_dim, hidden=128, layers=3, dropout=0.2):
        super().__init__()
        from torch_geometric.nn import GCNConv, GINConv, SAGEConv
        self.convs = nn.ModuleList()
        for i in range(layers):
            d = in_dim if i == 0 else hidden
            if arch == 'SAGE':
                self.convs.append(SAGEConv(d, hidden, aggr='mean'))
            elif arch == 'GCN':
                self.convs.append(GCNConv(d, hidden))
            elif arch == 'GIN':
                self.convs.append(GINConv(nn.Sequential(
                    nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden))))
            else:
                raise ValueError(arch)
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = self.dropout(F.relu(norm(conv(h, edge_index))))
        return self.head(h)


def train_one(arch, tr, seed, epochs, lr, hidden, layers):
    torch.manual_seed(seed)
    np.random.seed(seed)
    big = merge(tr)
    model = Net(arch, big.x.size(1), hidden=hidden, layers=layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = torch.tensor([1.0, float((big.y == 0).sum())
                      / max(int((big.y == 1).sum()), 1)])
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(big.x, big.edge_index), big.y, weight=w)
        loss.backward()
        opt.step()
    model.eval()
    return model


def score(model, X, ei):
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float)
        e = torch.cat([ei, ei.flip(0)], 1)
        return F.softmax(model(x, e), 1)[:, 1].numpy()


def evaluate(arch, ds, seeds, epochs, lr, hidden, layers, shuffle=False):
    aucs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        work = [(n, X, rng.permutation(y) if shuffle else y, ei)
                for n, X, y, ei in ds]
        for fam in sorted({family(n) for n, _, _, _ in work}):
            tr = [d for d in work if family(d[0]) != fam]
            te = [d for d in work if family(d[0]) == fam]
            if not tr:
                continue
            m = train_one(arch, tr, seed, epochs, lr, hidden, layers)
            for name, X, y, ei in te:
                aucs.append(float(roc_auc_score(y, score(m, X, ei))))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--archs', default='SAGE,GCN,GIN')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    seeds = tuple(range(args.seeds))

    keep = {f[:-len('_netlist.pt')] for f in
            os.listdir(os.path.join(EXP_DIR, '../benchmark_resynth/graphs'))
            if f.endswith('.pt')}
    reps = {}
    for tag, kind in (('shipped', 'vendor'), ('co-synthesized', 'prim')):
        reps[tag] = standardise([d for d in load(kind) if d[0] in keep])
    common = set.intersection(*[{d[0] for d in v} for v in reps.values()])
    for k in reps:
        reps[k] = [d for d in reps[k] if d[0] in common]

    ncol = reps['shipped'][0][1].shape[1]
    print(f'{len(common)} matched designs, '
          f'{len({family(n) for n in common})} families, '
          f'{ncol} input columns on the shipped side (last 4 = degree, distance)')
    print(f'{args.archs}; {args.seeds} seeds; {args.epochs} epochs\n')

    # "without cell type" is the same feature matrix with the one-hot deleted:
    # the two degree and two distance columns are the last four in both loaders.
    views = (('with cell type', lambda X: X),
             ('without cell type', lambda X: X[:, -4:]))

    out, t0 = {}, time.time()
    print(f'  {"arch":<6}{"input":<20}{"shipped":>10}{"co-syn":>10}'
          f'{"drop":>9}{"ship shuf":>11}')
    for arch in args.archs.split(','):
        for vname, sl in views:
            row = {}
            for rep, ds in reps.items():
                sub = [(n, sl(X), y, ei) for n, X, y, ei in ds]
                mu, sd = evaluate(arch, sub, seeds, args.epochs, args.lr,
                                  args.hidden, args.layers)
                row[rep] = {'auc': mu, 'sd': sd}
            sub = [(n, sl(X), y, ei) for n, X, y, ei in reps['shipped']]
            sh, _ = evaluate(arch, sub, seeds, args.epochs, args.lr,
                             args.hidden, args.layers, shuffle=True)
            row['shipped_shuffled'] = sh
            row['drop'] = row['shipped']['auc'] - row['co-synthesized']['auc']
            out[f'{arch}/{vname}'] = row
            print(f'  {arch:<6}{vname:<20}{row["shipped"]["auc"]:>10.4f}'
                  f'{row["co-synthesized"]["auc"]:>10.4f}{row["drop"]:>+9.4f}'
                  f'{sh:>11.4f}', flush=True)

    out['config'] = vars(args)
    p = os.path.join(EXP_DIR, f'logs/architecture_vs_input{args.tag}.json')
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print(f'\n  {time.time() - t0:.0f}s  -> {p}')


if __name__ == '__main__':
    main()
