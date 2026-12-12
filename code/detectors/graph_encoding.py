"""A reproduction of NHTD-GL, run on both representations of the same circuits.

THE METHOD, TRANSCRIBED FROM THE PAPER. Hasegawa, Yamashita, Hidano, Fukushima,
Hashimoto and Togawa, "Node-Wise Hardware Trojan Detection Based on Graph
Learning", IEEE Trans. Computers 74(3):749-761, 2025 (arXiv:2112.02213v2).

  node vector  Table VI, 46 dimensions:
                 1     in-degree
                 2     out-degree
                 3-42  NODE TYPES                    <- 40 of the 46
                 43    min. distance to any primary input
                 44    min. distance to any primary output
                 45    static probability of 0
                 46    static probability of 1
  graph        EAUG, an undirected graph carrying a directional edge attribute
               (Table V), the attribute concatenated to the neighbor's feature
               vector during aggregation (Sec. VI-D)
  models       GAT, MPNN and GIN. Table VII gives the searched parameters:
               GAT 3 layers / 16 units / 20 mini-batches, MPNN 2 / 32 / 15,
               GIN 2 / 16 / 20
  training     Algorithm 1, Trojan Sampling: split the normal nodes into m
               random subsets, and every mini-batch is one such subset plus
               ALL Trojan nodes. Algorithm 2 trains over the batches per graph.
               lr 0.1, Adam, ELU, binary cross-entropy, at most 1000 epochs,
               early stopping when the loss has not fallen for 50
  protocol     leave one netlist out over their 24 Trust-Hub netlists
  published    Table VIII: GAT recall 0.890, precision 0.978, F1 0.921,
               accuracy 0.998; MPNN 0.865/0.933/0.887/0.998;
               GIN 0.585/0.616/0.498/0.988. Table XIII gives per-netlist counts.

WHAT DIFFERS HERE, STATED RATHER THAN BURIED.

  designs   they use 24 Trust-Hub netlists; this project has 23, and 19 of
            theirs are in it. B19-T100, B19-T200, wb_conmax-T100, RS232-T1100
            and RS232-T1500 are not in this project's corpus and cannot be
            added without re-deriving labels. Four of the 19 are Ethernet and
            are excluded, because the co-synthesized corpus has none and the
            two columns have to cover the same circuits, which leaves 15 that
            a run here can share with them. A run may cover fewer still: the
            faithful Algorithm 1 costs 7.2x the rejected shortcut, so the first
            affordable faithful run was RS232 only.
            Whatever a run covers, it is scored against THEIR figures over
            exactly those designs, recomputed from their Appendix G by
            nhtd_tables.average(), never against their 24-netlist Table VIII
            average. That distinction is not cosmetic: their own RS232 rows
            average F1 0.955 for GAT where their 24-netlist figure is 0.921, so
            scoring an RS232 run against 0.921 flatters the reproduction.
  node type they encode 40 node types. The library here yields a different
            number of distinct cell names, so the block is the ungrouped cell
            name one-hot over a vocabulary shared across the corpus, truncated
            to the 40 most frequent with a shared "other" column. The
            granularity, which is what the comparison turns on, is theirs: the
            ungrouped name, not this project's 18 functional groups.
  batches   their m is a count of mini-batches per graph; Algorithm 1 is
            implemented exactly, so m is honoured.
  static    dimensions 45-46 are present, but this project's graph builder does
  prob.     not carry them, so they are computed here analytically -- signal
            probabilities propagated from the primary inputs at 0.5 in
            topological order, with feedback cut at the flip-flops. Their paper
            does not say whether theirs are analytic or simulated. All 46 of
            their dimensions are therefore filled; one pair may be filled by a
            different estimator than theirs.
  standard- their Sec. VI-B says the feature values are standardized, and this
  isation   file standardizes PER GRAPH and across ALL 46 columns, the 40
            node-type indicators included. Their text mentions standardizing in
            the same breath as the degrees and the static probabilities, so
            whether they standardized the one-hot block too is not stated.
            This matters and is stated rather than buried: z-scoring a one-hot
            column within one netlist encodes how rare that cell is IN THAT
            NETLIST, which is a signal a plain indicator does not carry -- and
            it is a signal that points the same way as this project's claim,
            so the choice has to be visible.
  GIN       their Appendix E names GINEConv, which takes the edge attribute;
            an earlier version of this file used plain GINConv, which does not.
            GIN was then the only one of the three architectures denied the
            EAUG's edge direction, and also the only one whose published result
            the reproduction could not match. The layer now matches their text.

WHY IT IS RUN TWICE. Validated against their published numbers, the
reimplementation is then pointed at the co-synthesized netlists -- the same
circuits, the same protocol, the same code, one logic-preserving synthesis pass
that maps Trojan and host together. Their node vector is 40 parts node type out
of 46. If the record of separate mapping is what those 40 columns carry, the
reproduction falls; if it is reading the circuit, it does not. The run with the
node-type block deleted separates the two.

PREDICTION, WRITTEN BEFORE THE RUN. The reproduction falls substantially between
the two representations with its node-type block and much less without it. If it
falls as far without the block as with it, the account is wrong for this method
and this file reports that.

OUTPUT  logs/graph_encoding.json
"""
import argparse
import collections
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score

from common import EXP_DIR, archive_log
from netlist_graph import GROUPS

# Their Appendix G, all twenty-four netlists for all three architectures, in
# nhtd_tables.py, whose self_check() recomputes their Table VIII averages
# from the transcribed counts. Used only to score the reproduction; never an
# input to it. PUBLISHED keeps the GAT row for callers that want one dictionary.
import nhtd_tables                                          # noqa: E402
PUBLISHED = nhtd_tables.TABLES['GAT']
PUBLISHED_AGG = nhtd_tables.TABLE_VIII['GAT']

# Probability of a 1 at the output of each functional group, given the
# probabilities of its inputs. Sequential elements are cut: a flip-flop output
# is a source at 0.5, which is also how the project's equivalence proofs treat
# them.
def prop(group, ps):
    if not ps:
        return 0.5
    if group == 'and':
        return float(np.prod(ps))
    if group == 'nand':
        return 1.0 - float(np.prod(ps))
    if group == 'or':
        return 1.0 - float(np.prod([1 - p for p in ps]))
    if group == 'nor':
        return float(np.prod([1 - p for p in ps]))
    if group == 'not':
        return 1.0 - ps[0]
    if group == 'buf':
        return ps[0]
    if group in ('xor', 'xnor'):
        p = 0.0
        for q in ps:
            p = p * (1 - q) + (1 - p) * q
        return p if group == 'xor' else 1.0 - p
    return 0.5


def static_probability(groups, ei, n):
    """Dimensions 45 and 46: the static probabilities of 0 and of 1.

    Signal probabilities are propagated from the primary inputs at 0.5 in
    topological order. Feedback, which a scan design has plenty of, is cut at
    the flip-flops, whose outputs are sources at 0.5; any node still unresolved
    after the sweep keeps 0.5.
    """
    preds = collections.defaultdict(list)
    indeg = np.zeros(n, dtype=int)
    for u, v in zip(ei[0], ei[1]):
        preds[int(v)].append(int(u))
        indeg[int(v)] += 1
    succs = collections.defaultdict(list)
    for u, v in zip(ei[0], ei[1]):
        succs[int(u)].append(int(v))

    p1 = np.full(n, 0.5)
    ready = [i for i in range(n) if indeg[i] == 0 or groups[i] == 'dff']
    seen = set(ready)
    order, queue = [], list(ready)
    left = indeg.copy()
    while queue:
        u = queue.pop()
        order.append(u)
        for v in succs[u]:
            left[v] -= 1
            if left[v] <= 0 and v not in seen:
                seen.add(v)
                queue.append(v)
    for v in order:
        if groups[v] == 'dff' or not preds[v]:
            continue
        p1[v] = min(max(prop(groups[v], [p1[u] for u in preds[v]]), 0.0), 1.0)
    return np.column_stack([1.0 - p1, p1])


class EAUG(nn.Module):
    """Their three encoders, each named with the PyTorch Geometric layer their
    Appendix E names for it. The edge attribute is two columns, one marking the
    original direction of the wire, which is what Table V's third row means by
    an undirected graph with a directional edge attribute.

      GAT   GATConv, their Eq. (10): the attribute is concatenated to the
            neighbor's transformed feature inside the attention
      MPNN  NNConv, their Eq. (12): an MLP maps the attribute to the message
            matrix
      GIN   GINEConv, their Eq. (13): m_v = sum ReLU(h_u + W d_{u->v}). Their
            words are "To adopt to the edge attributes in an EAUG ... This
            convolution layer is defined as GINEConv in PyTorch Geometric."

    All three therefore see the edge attribute. An earlier version of this file
    built the GIN branch from plain GINConv, which takes no edge attribute at
    all, so the one architecture whose published result this reproduction could
    not match was also the only one denied the EAUG's edge direction. That was
    a defect in the reproduction, not a finding about their method.
    """

    def __init__(self, arch, in_dim, units, layers, edge_dim=2):
        super().__init__()
        from torch_geometric.nn import GATConv, GINEConv, NNConv
        self.arch = arch
        self.convs = nn.ModuleList()
        for i in range(layers):
            d = in_dim if i == 0 else units
            if arch == 'GAT':
                self.convs.append(GATConv(d, units, heads=1,
                                          edge_dim=edge_dim))
            elif arch == 'MPNN':
                self.convs.append(NNConv(d, units, nn.Sequential(
                    nn.Linear(edge_dim, 32), nn.ELU(),
                    nn.Linear(32, d * units))))
            elif arch == 'GIN':
                self.convs.append(GINEConv(nn.Sequential(
                    nn.Linear(d, units), nn.ELU(), nn.Linear(units, units)),
                    edge_dim=edge_dim))
            else:
                raise ValueError(arch)
        self.head = nn.Linear(units, 2)

    def forward(self, x, ei, ea):
        h = x
        for conv in self.convs:
            h = F.elu(conv(h, ei, ea))
        return self.head(h)


def batches(y, m, rng):
    """Algorithm 1. Every mini-batch is one m-th of the normal nodes plus all
    of the Trojan nodes."""
    t = np.flatnonzero(y == 1)
    nrm = np.flatnonzero(y == 0)
    rng.shuffle(nrm)
    return [np.concatenate([part, t]) for part in np.array_split(nrm, m)]


def train(graphs, arch, units, layers, m, lr, max_epochs, patience, seed,
          fast=False):
    """Algorithm 2, with an optional exact-loss shortcut.

    The faithful path is `fast=False`: Algorithm 1 builds m mini-batches per
    graph, each one m-th of the normal nodes plus ALL Trojan nodes, and the
    weights are updated once per batch. That costs m forward passes over the
    whole graph per graph per epoch, which on this corpus -- four Ethernet
    netlists of 102,060 nodes are 87% of it -- is days of CPU.

    `fast=True` computes ONE forward per graph per epoch and sums the loss the
    m batches would have produced. That sum is exact, not an approximation:
    every normal node appears in exactly one batch and every Trojan node in all
    m, so the total is the cross-entropy with Trojan nodes weighted m and normal
    nodes weighted one. What it does change is the granularity of the descent --
    one step per graph per epoch instead of m -- so the two are not the same
    optimizer. verify_fast() below runs both on the small designs and reports
    whether they land in the same place; nothing is claimed for the fast path
    that that check does not support.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EAUG(arch, graphs[0]['X'].shape[1], units, layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad = float('inf'), 0
    for _ in range(max_epochs):
        model.train()
        tot = 0.0
        for g in graphs:
            if fast:
                opt.zero_grad()
                out = model(g['x'], g['ei'], g['ea'])
                w = torch.tensor([1.0, float(m)])
                loss = F.cross_entropy(out, g['ty'], weight=w)
                loss.backward()
                opt.step()
                tot += float(loss.detach())
            else:
                for b in batches(g['y'], m, rng):
                    opt.zero_grad()
                    out = model(g['x'], g['ei'], g['ea'])
                    idx = torch.as_tensor(b, dtype=torch.long)
                    loss = F.cross_entropy(out[idx], g['ty'][idx])
                    loss.backward()
                    opt.step()
                    tot += float(loss.detach())
        if tot < best - 1e-6:
            best, bad = tot, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.eval()
    return model


TYPE9 = ['is_and', 'is_or', 'is_nand', 'is_nor', 'is_not', 'is_buf', 'is_xor',
         'is_xnor', 'is_dff']
GROUP9 = ['and', 'or', 'nand', 'nor', 'not', 'buf', 'xor', 'xnor', 'dff']


def load(gdir, vocab, drop_type):
    """The two representations do not share a feature layout.

    A shipped graph carries the 18 functional GROUPS, two degree and two
    distance columns, then SCOAP, with n_base marking the boundary, and the
    ungrouped library name in cell_types. A co-synthesized graph carries
    feature_columns.FEATURE_ORDER, and after one logic-preserving pass into nine
    basic gates those nine ARE the ungrouped names, so the node-type block is
    the nine columns and no vocabulary is needed.
    """
    from feature_columns import IDX
    out = []
    for f in sorted(os.listdir(gdir)):
        if not f.endswith('.pt'):
            continue
        g = torch.load(os.path.join(gdir, f), weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        X = g.x.numpy().astype(np.float64)
        ei = g.edge_index_fw.numpy()
        n = len(y)
        ind = np.zeros(n)
        outd = np.zeros(n)
        for u, v in zip(ei[0], ei[1]):
            outd[u] += 1
            ind[v] += 1
        names = getattr(g, 'cell_types', None)
        if names is None:
            block = X[:, [IDX[c] for c in TYPE9]]
            groups = [GROUP9[i] for i in block.argmax(1)]
            types = block
            dist = X[:, [IDX['min_from_PI'], IDX['min_to_PO']]]
        else:
            nb = int(g.n_base)
            groups = [GROUPS[i] for i in X[:, :len(GROUPS)].argmax(1)]
            types = np.zeros((n, len(vocab) + 1))
            for i, c in enumerate(names):
                types[i, vocab.get(c, len(vocab))] = 1
            dist = X[:, nb - 2:nb]
        sp = static_probability(groups, ei, n)
        cols = [ind[:, None], outd[:, None]]
        if not drop_type:
            cols.append(types)
        cols += [dist, sp]
        M = np.concatenate(cols, 1)
        mu, sd = M.mean(0), M.std(0)
        sd[sd < 1e-9] = 1.0
        M = (M - mu) / sd
        u = np.concatenate([ei, ei[::-1]], 1)
        ea = np.zeros((u.shape[1], 2))
        ea[:ei.shape[1], 0] = 1
        ea[ei.shape[1]:, 1] = 1
        out.append(dict(name=f[:-len('_netlist.pt')], y=y, X=M,
                        x=torch.tensor(M, dtype=torch.float),
                        ty=torch.tensor(y, dtype=torch.long),
                        ei=torch.tensor(u, dtype=torch.long),
                        ea=torch.tensor(ea, dtype=torch.float)))
    return out


def vocabulary(gdir, k=40):
    c = collections.Counter()
    for f in sorted(os.listdir(gdir)):
        if f.endswith('.pt'):
            g = torch.load(os.path.join(gdir, f), weights_only=False)
            c.update(getattr(g, 'cell_types', []))
    return {n: i for i, (n, _) in enumerate(c.most_common(k))}


def leave_one_out(ds, arch, units, layers, m, lr, max_epochs, patience, seed,
                  fast=False, label='', on_row=None):
    from progress import Progress
    bar = Progress(len(ds), label or arch)
    rows = {}
    for te in ds:
        tr = [d for d in ds if d['name'] != te['name']]
        model = train(tr, arch, units, layers, m, lr, max_epochs, patience,
                      seed, fast)
        with torch.no_grad():
            p = model(te['x'], te['ei'], te['ea']).argmax(1).numpy()
        y = te['y']
        rows[te['name']] = dict(
            tn=int(((p == 0) & (y == 0)).sum()), fp=int(((p == 1) & (y == 0)).sum()),
            fn=int(((p == 0) & (y == 1)).sum()), tp=int(((p == 1) & (y == 1)).sum()),
            recall=float(recall_score(y, p, zero_division=0)),
            precision=float(precision_score(y, p, zero_division=0)),
            f1=float(f1_score(y, p, zero_division=0)),
            accuracy=float((p == y).mean()))
        bar.step(te['name'])
        if on_row:
            on_row(rows, len(ds))
    return rows


def agg(rows):
    k = ('recall', 'precision', 'f1', 'accuracy')
    return {m: float(np.mean([r[m] for r in rows.values()])) for m in k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='GAT')
    ap.add_argument('--units', type=int, default=16)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--batches', type=int, default=20)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--max_epochs', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--fast', action='store_true',
                    help='one exact-loss step per graph per epoch instead of m; '
                         'see train() and verify_fast_vs_faithful.py')
    ap.add_argument('--exclude', default='',
                    help='comma-separated design-name prefixes to drop, for '
                         'when a corpus member dominates the runtime')
    ap.add_argument('--matched', action='store_true',
                    help='restrict both columns to the designs the two '
                         'representations share. Excluding Ethernet by name '
                         'was not enough: the shipped corpus also carries '
                         's38584-T200 and s38584-T300, which the '
                         'co-synthesized one does not, so the two columns were '
                         '19 designs against 17 and the extra two are among '
                         'the largest.')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ship = os.path.join(EXP_DIR, 'data/vendor_graphs_exact')
    cosyn = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
    vocab = vocabulary(ship)
    print(f'NHTD-GL reproduction, {args.arch} '
          f'{args.layers} layers / {args.units} units / {args.batches} batches')
    print(f'node-type vocabulary: {len(vocab)} ungrouped cell names\n')

    out = {'config': vars(args), 'published': PUBLISHED_AGG, 'complete': False}

    # Written after every fold. Four leave-one-out sweeps run back to back on
    # the faithful Algorithm 1 path, which is 7.2x the shortcut; dumping once
    # at the end means an interruption in the fourth discards the first three.
    # Folds in progress go under '_partial', which nothing reads, so a
    # half-finished sweep can never be averaged and quoted.
    p = os.path.join(EXP_DIR, f'logs/graph_encoding{args.tag}.json')

    archive_log(p)          # keep the run this one replaces

    def flush():
        json.dump(out, open(p, 'w'), indent=1, default=float)

    keep = None
    if args.matched:
        def names(g):
            return {f[:-len('_netlist.pt')] for f in os.listdir(g)
                    if f.endswith('.pt')}
        keep = names(ship) & names(cosyn)
        out['matched_designs'] = sorted(keep)

    print(f'  {"representation":<18}{"input":<10}{"recall":>9}{"prec":>9}'
          f'{"F1":>9}{"acc":>9}')
    for rep, gdir in (('shipped', ship), ('co-synthesized', cosyn)):
        for label, drop in (('full', False), ('no type', True)):
            ds = load(gdir, vocab, drop)
            if args.exclude:
                bad = tuple(args.exclude.split(','))
                ds = [d for d in ds if not d['name'].startswith(bad)]
            if keep is not None:
                ds = [d for d in ds if d['name'] in keep]

            def note(rows, n, _cell=f'{rep}/{label}'):
                out['_partial'] = {'cell': _cell, 'done': len(rows), 'of': n,
                                   'per_design': rows}
                flush()

            rows = leave_one_out(ds, args.arch, args.units, args.layers,
                                 args.batches, args.lr, args.max_epochs,
                                 args.patience, args.seed, args.fast,
                                 on_row=note)
            a = agg(rows)
            out[f'{rep}/{label}'] = {'aggregate': a, 'per_design': rows}
            out.pop('_partial', None)
            flush()
            print(f'  {rep:<18}{label:<10}{a["recall"]:>9.3f}'
                  f'{a["precision"]:>9.3f}{a["f1"]:>9.3f}{a["accuracy"]:>9.3f}',
                  flush=True)

    # The gate: their Appendix G figures for THIS architecture, recomputed over
    # exactly the designs both sides cover, against the reproduction on the
    # shipped netlists. Their 24-netlist average is printed beside it for
    # context and is never what the gate compares to.
    got = out['shipped/full']['per_design']
    shared = sorted(n for n in nhtd_tables.TABLES[args.arch] if n in got)
    if shared:
        # Not named agg: that is the module-level function this main() calls
        # once per cell, and binding the name anywhere in the function makes it
        # local throughout, so the first `a = agg(rows)` raised
        # UnboundLocalError. main() had never been run to completion.
        theirs, _ = nhtd_tables.average(args.arch, shared)
        pub_f1 = float(theirs['f1'])
        rep_f1 = float(np.mean([got[n]['f1'] for n in shared]))
        passed = rep_f1 >= 0.8 * pub_f1
        out['gate'] = {'architecture': args.arch, 'designs': shared,
                       'published_f1_on_shared': pub_f1,
                       'published_f1_at_24':
                           nhtd_tables.TABLE_VIII[args.arch]['f1'],
                       'reproduced_f1_on_shared': rep_f1,
                       'declared': 'reproduced F1 >= 0.8x published F1 on the '
                                   'designs both cover', 'passed': bool(passed)}
        print(f'\n  GATE on {len(shared)} shared designs ({args.arch}): '
              f'their F1 {pub_f1:.3f} over those designs '
              f'(their 24-netlist figure is '
              f'{nhtd_tables.TABLE_VIII[args.arch]["f1"]:.3f}), '
              f'reproduced {rep_f1:.3f} -- {"PASS" if passed else "FAIL"}')
        if not passed:
            print('  FAIL means nothing may be concluded about THEIR method '
                  'from the\n  co-synthesized rows; the input finding stands on '
                  'its own.')

    out['complete'] = True
    flush()
    print(f'\n  -> {p}')


if __name__ == '__main__':
    main()
