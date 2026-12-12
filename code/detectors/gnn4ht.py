"""A reproduction of GNN4HT's first stage, run on both representations.

THE METHOD, TRANSCRIBED FROM THE PAPER. Chen et al., "GNN4HT: A Two-Stage
GNN-Based Approach for Hardware Trojan Multifunctional Classification", IEEE
TCAD 44(1):174-187, 2025. Only the FIRST stage is reproduced: Trojan
localization, a node-wise task. The second stage classifies the functionality of
an already-located Trojan and has nothing to say about whether localization
reads the record of separate mapping.

  node vector  Sec. V-A, verbatim: "each node of the transformed undirected
               graph is built into a 95-D feature vector, where 93 dimensions
               represent circuit features, including a 91-D ONE-HOT ENCODING OF
               GATE TYPES and two dimensions for the in-degree and out-degree.
               The remaining two dimensions represent global features."
               Sec. IV-B names the two global features: betweenness centrality
               and eigenvector centrality. 91 of the 95 columns are gate type.
  edge         50-D one-hot of the port number the wire arrives on.
  model        GIN with learn_eps set True and SUM aggregation, which the paper
               says preserves the discriminative power of neighboring features.
  protocol     leave one netlist out over 21 Trust-Hub netlists.
  published    BOTH corpora give a pair. Trust-Hub, Sec. V-B: "GNN4HT exhibits
               an exceptional performance in the experiments, with TPR and TNR
               reaching 94.28% and 97.22%, respectively". TRIT-TC, Sec. V-B:
               "A TPR of 95.81% and a TNR of 99.02%". An earlier version of
               this file recorded no Trust-Hub TNR and gated on TPR alone
               there; that was a misreading, and a TPR-only gate certifies
               nothing because calling every gate a Trojan meets it.

WHAT DIFFERS HERE, STATED RATHER THAN BURIED.

  designs   RETRACTED 2026-09-10. This used to say their 21 netlists "are
            identified only in a figure, so the exact set cannot be recovered".
            FALSE -- Table I (PDF p.9 = journal p.180) lists all 21 by name AND
            gives per-design TPR/TNR. They are RS232-T1000..T1600 (seven),
            s15850-T100, s35932 x3, s38417 x3, s38584 x3, and FOUR
            EthernetMAC10GE. gnn4ht_published_tables.py transcribes that table and
            --published_set locks the run to it, asserting rather than silently
            running a smaller set. The lesson, now a top-priority
            rule 1: tables are images in the PDF, so "grep found nothing" is
            not "the paper does not say" -- open the page.
  TRIT      they use FIFTEEN TRIT-TC netlists (Sec. V-A) under leave one
            netlist out. This runs on twenty-four, three from each of the eight
            host circuits, and leaves out the whole HOST rather than the one
            netlist, because TRIT's seventy-odd siblings per host would
            otherwise sit in training. That is STRICTLY HARDER than their
            protocol, and the training set is capped at --per_host so its size
            stays comparable to their fourteen.
  TRIT dims their TRIT node vector is 48-D (Sec. V-A: 46 circuit features plus
            2 global), so 44 gate-type columns. This corpus yields 49, giving
            53 columns in all. Wider, same granularity.
  gate type they encode 91 gate types. This library yields fewer distinct cell
            names; the block is the ungrouped cell name one-hot over a
            vocabulary shared across the corpus. The granularity is theirs --
            the ungrouped name -- which is the point; the width is this
            library's.
  standard- the whole node vector is z-scored PER GRAPH, the gate-type block
  isation   included. Their paper does not say. This is named rather than left
            implicit because z-scoring a one-hot column within one netlist
            encodes how rare that cell is in that netlist, which is a signal a
            plain indicator does not carry and which points the same way as
            this project's claim.
  edge      IMPLEMENTED 2026-09-10. This used to say the 50-D port one-hot
            "is not reproducible: this project's graphs carry no port number".
            --edge_feat now builds it (data/vendor_graphs_edge, 28 columns from
            this corpus rather than their 50) and the convolution switches to
            GINE, degrading to plain GIN when no edge features are present. The
            verified run logs/gnn4ht_repro_published.json has edge_feat True.
            IT STILL CANNOT CROSS REPRESENTATIONS: a co-synthesized netlist
            carries no port information, so cosynthesis_transfer.py has no such flag
            and its rows are plain GIN on both sides.
  Ethernet  DEPENDS ON THE RUN, and the two must not be conflated.
            --published_set INCLUDES all four, because their Table I does; the
            verified 21-design reproduction scores them. The
            cross-representation runs in cosynthesis_transfer.py EXCLUDE them, for a
            measured reason: on the co-synthesized side their Trojan label is
            only 3-4 cells (base rate 0.004%) and they are the only four
            designs whose formal equivalence is not established (WASM trap), so
            an AUC over three positives is noise. Excluding them there also
            removes 87% of the nodes and with them the betweenness cost.

THE TEST. The reproduction is run on the shipped netlists and scored against
their published TPR. Then, unchanged, on the co-synthesized netlists: the same
circuits after one logic-preserving pass that maps Trojan and host together.
Then both again with the gate-type block deleted -- 91 of their 95 columns --
which is what separates "reads the circuit" from "reads the record".

PREDICTION, WRITTEN BEFORE THE RUN. A method whose node vector is 96% gate type
falls hard between the two representations, and much less once the gate-type
block is gone, because what is left is degree and centrality. If it falls as far
without the block as with it, the account is wrong here and this file says so.

OUTPUT  logs/gnn4ht.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score,
                             roc_auc_score)

from common import EXP_DIR, archive_log
from graph_encoding import TYPE9, batches, vocabulary
from netlist_graph import GROUPS
from node_features import centralities

# Their published operating points, one pair per corpus, both from Sec. V-B.
# Single source of truth: verify_gnn4ht.py imports this rather than repeating
# it, so the two cannot drift apart again.
#   Trust-Hub  "with TPR and TNR reaching 94.28% and 97.22%, respectively"
#   TRIT-TC    "A TPR of 95.81% and a TNR of 99.02% surpass existing methods"
PUBLISHED = {'trusthub': {'tpr': 0.9428, 'tnr': 0.9722},
             'trit': {'tpr': 0.9581, 'tnr': 0.9902}}


class GIN4HT(nn.Module):
    """GIN with learn_eps and sum aggregation, as their Sec. V-B specifies."""

    def __init__(self, in_dim, units, layers, edge_dim=0, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        from torch_geometric.nn import GINConv, GINEConv
        self.edge_dim = edge_dim
        self.convs = nn.ModuleList()
        for i in range(layers):
            d = in_dim if i == 0 else units
            mlp = nn.Sequential(nn.Linear(d, units), nn.ReLU(),
                                nn.Linear(units, units))
            if edge_dim:
                # Their Sec. IV-A puts the input port number on the EDGE, so
                # the convolution has to be able to read an edge feature. GIN
                # cannot; GINE is GIN with exactly that addition and reduces to
                # GIN when the edge feature is dropped, so the architecture
                # their paper names is preserved.
                self.convs.append(GINEConv(mlp, train_eps=True, aggr='add',
                                           edge_dim=edge_dim))
            else:
                self.convs.append(GINConv(mlp, train_eps=True, aggr='add'))
        self.head = nn.Linear(units, 2)

    def forward(self, x, ei, ea=None):
        h = x
        for conv in self.convs:
            h = self.drop(F.relu(conv(h, ei, ea) if self.edge_dim
                                 else conv(h, ei)))
        return self.head(h)


def load(gdir, rep, vocab, drop_type, bc_k, limit=None, pinvocab=None):
    """The gate-type block at the granularity each corpus carries it.

    Trust-Hub shipped graphs hold the ungrouped library name in cell_types.
    TRIT graphs hold it already one-hot encoded in x_exact, 49 columns against
    GNN4HT's 44 for the same corpus. A co-synthesized graph of either corpus has
    been mapped into nine basic gates, and those nine ARE its ungrouped names,
    so the block is read from the functional one-hot and no vocabulary applies.
    """
    from feature_columns import IDX
    out = []
    files = sorted(f for f in os.listdir(gdir) if f.endswith('.pt'))
    if limit:
        # Stratified by host circuit: taking the first N alphabetically would
        # take them all from one host, and leaving that host out then empties
        # the training set.
        byh = {}
        for f in files:
            byh.setdefault(f.split('_')[0].split('-')[0], []).append(f)
        k = max(1, limit // max(len(byh), 1))
        files = sorted(f for v in byh.values() for f in v[:k])
    for f in files:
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
        exact = getattr(g, 'x_exact', None)
        if exact is not None:
            types = exact.numpy().astype(np.float64)
        elif names is not None:
            types = np.zeros((n, len(vocab) + 1))
            for i, c in enumerate(names):
                types[i, vocab.get(c, len(vocab))] = 1
        elif X.shape[1] >= 31 and 'trit' in gdir.replace('\\', '/'):
            types = X[:, :len(GROUPS)]      # co-synthesized TRIT: nine of 18 live
        else:
            types = X[:, [IDX[c] for c in TYPE9]]
        name = f[:-len('_netlist.pt')]
        cent = centralities(dict(rep=rep, name=name, y=y, ei=ei), bc_k)
        cols = [ind[:, None], outd[:, None]]
        if not drop_type:
            cols.insert(0, types)
        cols.append(cent)
        M = np.concatenate(cols, 1)
        mu, sd = M.mean(0), M.std(0)
        sd[sd < 1e-9] = 1.0
        M = (M - mu) / sd
        u = np.concatenate([ei, ei[::-1]], 1)   # their graph is undirected
        ea = None
        if pinvocab is not None:
            pins = getattr(g, 'edge_pins', None) or []
            E = np.zeros((len(pins), len(pinvocab)))
            for k, p in enumerate(pins):
                j = pinvocab.get(p)
                if j is not None:
                    E[k, j] = 1
            # the graph was made undirected above, so the edge feature is
            # duplicated in the same order the edges were
            ea = torch.tensor(np.concatenate([E, E], 0), dtype=torch.float)
        out.append(dict(name=name, y=y, X=M, ea=ea,
                        x=torch.tensor(M, dtype=torch.float),
                        ty=torch.tensor(y, dtype=torch.long),
                        ei=torch.tensor(u, dtype=torch.long)))
    return out


def class_weights(graphs, scale=1.0):
    """Their Eq. (14): "w_i refers to the weights for each category (based on
    the ratio of Trojan and non-Trojan nodes)". The weight is therefore derived
    from the data, not chosen -- inverse class frequency over the training set,
    with `scale` the one knob their text leaves open."""
    pos = sum(int(g['ty'].sum()) for g in graphs)
    neg = sum(len(g['ty']) - int(g['ty'].sum()) for g in graphs)
    return torch.tensor([1.0, scale * neg / max(pos, 1)])


def train(graphs, units, layers, m, lr, max_epochs, patience, seed,
          edge_dim=0, dropout=0.1):
    torch.manual_seed(seed)
    model = GIN4HT(graphs[0]['X'].shape[1], units, layers, edge_dim,
                   dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = class_weights(graphs, m)
    best, bad = float('inf'), 0
    for _ in range(max_epochs):
        model.train()
        tot = 0.0
        for g in graphs:
            opt.zero_grad()
            loss = F.cross_entropy(model(g['x'], g['ei'], g.get('ea')),
                                   g['ty'], weight=w)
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


def host(name):
    return name.split('_')[0].split('-')[0]


def loocv(ds, units, layers, m, lr, max_epochs, patience, seed,
          by_host=False, per_host=None, rng_seed=0, on_row=None,
          edge_dim=0, dropout=0.1):
    """Leave one netlist out, as their Sec. V-B specifies. On TRIT, where 580
    designs share eight host circuits, leaving one NETLIST out would leave its
    seventy-odd siblings in training; the host is left out instead, which is
    strictly harder than their protocol and is reported as such."""
    rng = np.random.default_rng(rng_seed)
    rows = {}
    for te in ds:
        if by_host:
            tr = [d for d in ds if host(d['name']) != host(te['name'])]
        else:
            tr = [d for d in ds if d['name'] != te['name']]
        if per_host and len(tr) > per_host:
            tr = [tr[i] for i in rng.choice(len(tr), per_host, replace=False)]
        if not tr:
            continue
        model = train(tr, units, layers, m, lr, max_epochs, patience,
                      seed, edge_dim, dropout)
        with torch.no_grad():
            z = model(te['x'], te['ei'], te.get('ea'))
            p = z.argmax(1).numpy()
            # Ranking scores, so the comparison is not hostage to one
            # threshold. ROC AUC is immune to the base rate, which matters
            # here because the positive class is about 1.9x sparser after
            # co-synthesis; average precision is not, and both are reported so
            # that neither can be quoted alone.
            sc = torch.softmax(z, 1)[:, 1].numpy()
        y = te['y']
        two = len(set(y.tolist())) > 1
        rows[te['name']] = dict(
            tpr=float(recall_score(y, p, zero_division=0)),
            tnr=float(((p == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            precision=float(precision_score(y, p, zero_division=0)),
            f1=float(f1_score(y, p, zero_division=0)),
            auc=float(roc_auc_score(y, sc)) if two else float('nan'),
            ap=float(average_precision_score(y, sc)) if two else float('nan'),
            base=float((y == 1).mean()))
        if on_row:
            on_row(rows, len(ds))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=64)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--pos_weight', type=float, default=1.0,
                    help='scale on their inverse-frequency class weight; 1.0 is '
                         'their Eq. (14) exactly')
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--max_epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bc_k', type=int, default=200)
    ap.add_argument('--exclude', default='EthernetMAC10GE')
    ap.add_argument('--matched', action='store_true',
                    help='restrict both columns to the designs the two '
                         'representations share. Excluding Ethernet by name '
                         'was not enough on Trust-Hub: the shipped corpus also '
                         'carries s38584-T200 and s38584-T300, which the '
                         'co-synthesized one does not, so the two columns were '
                         '19 designs against 17 and the extra two are among '
                         'the largest. TRIT is 580 against 580 and unaffected.')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--corpus', default='trusthub',
                    choices=['trusthub', 'trit'])
    ap.add_argument('--per_host', type=int, default=60,
                    help='cap on training designs per fold; TRIT has 580')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dropout', type=float, default=0.1,
                    help='their Table II value. This file had no dropout at '
                         'all until 2026-09-10, because the table is a page '
                         'image and the text layer does not contain it.')
    ap.add_argument('--edge_feat', action='store_true',
                    help="GNN4HT's 50-D input-port one-hot on each edge, which "
                         'this reproduction did not have. Reads '
                         'data/vendor_graphs_edge and switches the convolution '
                         'from GIN to GINE, which is GIN plus an edge feature '
                         'and reduces to GIN without one.')
    ap.add_argument('--published_set', action='store_true',
                    help="restrict the corpus to the twenty-one Trust-Hub "
                         'netlists GNN4HT Table I actually names, and ASSERT '
                         'that every one of them is present. Without it the '
                         "--exclude default drops the four Ethernet designs "
                         'that ARE theirs and keeps RS232-T1700..T2000 that '
                         'are NOT, which happens to come to twenty-one as '
                         'well, so the count alone cannot catch it. That is '
                         'exactly what job 71 ran on 2026-09-10 before this '
                         'flag existed.')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.corpus == 'trit':
        ship = os.path.join(EXP_DIR, 'data/trit_graphs')
        cosyn = os.path.join(EXP_DIR, 'data/trit_resynth_graphs')
        published = PUBLISHED['trit']
    else:
        ship = os.path.join(EXP_DIR, 'data/vendor_graphs_exact')
        cosyn = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
        published = PUBLISHED['trusthub']
        if args.edge_feat:
            # the only build that carries the input pin per edge
            ship = os.path.join(EXP_DIR, 'data/vendor_graphs_edge')
    vocab = vocabulary(ship, k=91) if args.corpus == 'trusthub' else {}

    # GNN4HT's edge block, Sec. IV-A: a one-hot of the input port the wire
    # arrives on. Their design set gives 50 columns; the vocabulary here is
    # built from the shipped graphs and is whatever this library yields. Until
    # now the reproduction had NO edge feature at all, which was its last
    # remaining gap against their published description.
    pinvocab = None
    if args.edge_feat:
        seen = set()
        for f in sorted(os.listdir(ship)):
            if not f.endswith('.pt'):
                continue
            g = torch.load(os.path.join(ship, f), weights_only=False)
            seen |= set(getattr(g, 'edge_pins', None) or [])
        pinvocab = {p: i for i, p in enumerate(sorted(seen))}
        print('edge feature: %d input-port columns (their block is 50 wide)'
              % len(pinvocab))
    print(f'GNN4HT stage-1 reproduction, GIN {args.layers} layers / '
          f'{args.units} units, learn_eps, sum aggregation')
    print(f'gate-type vocabulary: {len(vocab)} ungrouped cell names '
          f'(their block is 91 wide)\n')
    print(f'  {"representation":<18}{"input":<10}{"cols":>6}{"TPR":>9}'
          f'{"TNR":>9}{"prec":>9}{"F1":>9}{"AUC":>9}{"AP":>9}')

    out, t0 = {'config': vars(args), 'published': published}, time.time()
    out['complete'] = False

    # Written after every fold. Four leave-one-out sweeps run back to back
    # here; dumping once at the end means an interruption in the fourth
    # discards the first three. Folds in progress go under '_partial', which
    # nothing reads, so a half-finished sweep can never be averaged and quoted.
    p = os.path.join(EXP_DIR, f'logs/gnn4ht{args.tag}.json')

    archive_log(p)          # keep the run this one replaces

    def flush():
        json.dump(out, open(p, 'w'), indent=1, default=float)

    bad = tuple(x for x in args.exclude.split(',') if x)
    keep = None
    if args.published_set:
        # Their Table I, transcribed in gnn4ht_published_tables.py and re-checked
        # against the page image on 2026-09-10: 21/21 rows.
        from gnn4ht_published_tables import DESIGNS as THEIRS
        have = {f[:-len('_netlist.pt')] for f in os.listdir(ship)
                if f.endswith('.pt')}
        missing = sorted(set(THEIRS) - have)
        assert not missing, (
            'GNN4HT Table I names %d designs and this corpus is missing %s. '
            'Running without them is not their protocol -- their leave-one-out '
            'trains on the other twenty.' % (len(THEIRS), missing))
        keep = set(THEIRS)
        bad = ()               # --exclude must not silently undo this
        out_designs = sorted(keep)
        print('--published_set: their 21 Trust-Hub netlists, all present '
              '(%d Ethernet, %d RS232, %d ISCAS-89)'
              % (sum(n.startswith('Ethernet') for n in keep),
                 sum(n.startswith('RS232') for n in keep),
                 sum(n.startswith('s') for n in keep)))
        out['designs'] = out_designs
    assert not (args.published_set and args.matched), (
        '--matched intersects with the co-synthesized corpus and would drop '
        'designs their Table I names; the two flags answer different '
        'questions and must not be combined')
    if args.matched:
        def names(g):
            return {f[:-len('_netlist.pt')] for f in os.listdir(g)
                    if f.endswith('.pt')}
        keep = names(ship) & names(cosyn)
        out['matched_designs'] = sorted(keep)
    reps = (('shipped', ship), ('co-synthesized', cosyn))
    if args.edge_feat:
        # the co-synthesized graphs carry no port information, so running them
        # here would silently compare an edge-aware model against an
        # edge-blind one. Shipped only; the comparison keeps its own run.
        reps = (('shipped', ship),)
        print('--edge_feat: shipped side only, the co-synthesized graphs '
              'carry no port information\n')
    for rep, gdir in reps:
        for label, drop in (('full', False), ('no type', True)):
            ds = load(gdir, rep, vocab, drop, args.bc_k,
                      args.limit or None, pinvocab)
            if bad:
                ds = [d for d in ds if not d['name'].startswith(bad)]
            if keep is not None:
                ds = [d for d in ds if d['name'] in keep]

            def note(rows, n, _cell=f'{rep}/{label}'):
                out['_partial'] = {'cell': _cell, 'done': len(rows), 'of': n,
                                   'per_design': rows}
                flush()

            rows = loocv(ds, args.units, args.layers, args.pos_weight, args.lr,
                         args.max_epochs, args.patience, args.seed,
                         by_host=(args.corpus == 'trit'),
                         per_host=args.per_host, on_row=note,
                         edge_dim=len(pinvocab) if pinvocab else 0,
                         dropout=args.dropout)
            a = {k: float(np.mean([r[k] for r in rows.values()]))
                 for k in ('tpr', 'tnr', 'precision', 'f1', 'auc', 'ap',
                           'base')}
            out[f'{rep}/{label}'] = {'aggregate': a, 'per_design': rows,
                                     'n': len(ds)}
            out.pop('_partial', None)
            flush()
            print(f'  {rep:<18}{label:<10}{ds[0]["X"].shape[1]:>6}'
                  f'{a["tpr"]:>9.3f}{a["tnr"]:>9.3f}{a["precision"]:>9.3f}'
                  f'{a["f1"]:>9.3f}{a["auc"]:>9.4f}{a["ap"]:>9.4f}',
                  flush=True)

    # Both corpora publish a TPR and a TNR, so both are gated. A TPR-only gate
    # is met by calling every gate a Trojan and certifies nothing.
    agg = out['shipped/full']['aggregate']
    got_t, got_n = agg['tpr'], agg['tnr']
    passed = got_t >= 0.8 * published['tpr'] and got_n >= 0.8 * published['tnr']
    out['gate'] = {'declared': f'shipped TPR >= 0.8 x {published["tpr"]} AND '
                               f'TNR >= 0.8 x {published["tnr"]}',
                   'published_tpr': published['tpr'],
                   'published_tnr': published['tnr'],
                   'reproduced_tpr': got_t, 'reproduced_tnr': got_n,
                   'passed': bool(passed)}
    print(f'\n  GATE: reproduced TPR {got_t:.4f} against {published["tpr"]}, '
          f'TNR {got_n:.4f} against {published["tnr"]} '
          f'-- {"PASS" if passed else "FAIL"}')
    if not passed:
        print('  FAIL. The 50-D port edge feature is missing here and their '
              'design set is\n  unknown, so this bounds what may be said: the '
              'co-synthesized rows describe\n  THIS input under THIS protocol, '
              'not their published result.')

    out['complete'] = True
    flush()
    print(f'\n  {time.time() - t0:.0f}s  -> {p}')


if __name__ == '__main__':
    main()
