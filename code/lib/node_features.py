"""Four published gate-level GNN detectors, each on its own documented input.

WHY. The paper's claim that a published detector reads the record of separate
mapping has so far rested on one method. This file asks whether the reliance is
a property of TrojanSAINT or of the input every one of these methods chose.

THE FOUR METHODS AND WHERE THEIR NODE VECTORS COME FROM. Each is transcribed
from the paper's own table, not inferred:

  TrojanSAINT   Lashen et al., ISCAS 2023. Gate type one-hot, in- and
                out-degree, distance to a primary input and to a primary
                output. Model: GraphSAGE, mean aggregator.

  NHTD-GL       Hasegawa et al., IEEE Trans. Computers 2025 (arXiv 2112.02213),
                Table VI: 1 in-degree, 2 out-degree, 3-42 NODE TYPES,
                43 min. distance to any primary input, 44 min. distance to any
                primary output, 45-46 static probability of 0 and of 1.
                46 dimensions, 40 of them node type. Model: they report GAT,
                MPNN and GIN; GIN is used here, which their Table VII tunes to
                2 layers.

  GNN4HT        Chen et al., IEEE TCAD 2025, Sec. V-A: "each node ... is built
                into a 95-D feature vector, where 93 dimensions represent
                circuit features, including a 91-D one-hot encoding of gate
                types and two dimensions for the in-degree and out-degree. The
                remaining two dimensions represent global features" -- the two
                being betweenness centrality and eigenvector centrality
                (Sec. IV-B). 95 dimensions, 91 of them gate type. Model: GIN.

  FP-GNN        Tiempo and Jeong, IEICE Trans. Inf. & Syst. 2025, Sec. 2.2:
                "Ten (10) basic logic block types are used ... and represented
                by 1 if specific logic type is observed within the signal path."
                The node vector is gate type and nothing else. Model: an MPNN
                with GRU updates and a transformer readout.

DEVIATIONS, STATED RATHER THAN BURIED.

  NHTD-GL   dimensions 45-46, the static probabilities, are not computed on the
            shipped graphs by this project's graph builder, so they are omitted
            and the vector is 44 of their 46 columns. All 40 node-type columns,
            which is what the test turns on, are present.

  GNN4HT    betweenness centrality is sampled (k pivots, --bc_k) rather than
            exact; exact betweenness is O(VE) and these graphs reach 19k nodes.
            Their 50-D port one-hot edge feature is not reproducible from this
            project's graphs, which carry no port information, so the edge
            attribute is dropped and the convolution is the plain one.

  FP-GNN    their method is a GRAPH-level task over fanout-point sub-graphs,
            with a node standing for a signal path. That segmentation is not
            reproduced. What is reproduced is their node representation --
            logic-gate type and nothing else -- evaluated node-wise like the
            others. The row therefore reports what their INPUT carries, not
            what their pipeline achieves, and is labeled as such.

  all       layer count, width, learning rate and epoch budget are held
            identical across every method and both representations, so whatever
            handicap the choice imposes, it imposes equally. That is what the
            comparison needs; it is not a claim to have matched anyone's
            published accuracy, and no such claim is made here. The one
            reproduction validated against a published figure is
            trojansaint.py, and its own per-design fidelity is weak.

THE TEST. Each method is run four ways: its own input and its own input with
the cell-type block deleted, on the shipped netlists and on the co-synthesized
ones. If the fall between representations tracks the cell-type block across all
four methods, the reliance is a property of the input the field converged on. If
a method falls as far without its type columns as with them, it does not read
the record and this file says so.

PREDICTIONS, WRITTEN BEFORE THE RUN.

  P1  Every method falls further between shipped and co-synthesized with its
      cell-type block than without it.
  P2  The fall is largest for FP-GNN, whose node vector is nothing but gate
      type, and smallest for TrojanSAINT, whose vector has the largest
      non-type fraction.
  P3  With the type block deleted, all four converge to nearly the same pair of
      numbers, because what is left of each is degree and distance.
  FALSIFIER  A method that falls as far without its type block as with it, or a
      method whose shipped score is unchanged by deleting 87-100% of its input
      columns, breaks the account and is reported as it comes out.

PROTOCOL. Leave one host family out, per-design ROC AUC, mean over held-out
designs, seeds averaged -- cell_type_transfer.py's protocol. ROC AUC only: it is
invariant to the base rate, which differs 1.9x between representations, and needs
no threshold. Labels shuffled within design is the control.

OUTPUT  logs/node_features.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from architecture_vs_input import Net, score, train_one
from common import EXP_DIR
from cell_type_transfer import family, load_prim, load_vendor, matched


def centralities(d, bc_k, seed=0):
    """GNN4HT's two global features: betweenness and eigenvector centrality.

    Cached per design and representation, because betweenness dominates the
    runtime of this file.
    """
    import networkx as nx
    cdir = os.path.join(EXP_DIR, 'data/centrality')
    os.makedirs(cdir, exist_ok=True)
    n = len(d['y'])
    # The node count is part of the KEY, not just checked afterwards. The key
    # used to be representation + design + k, which does not say WHICH build of
    # a representation, and there are now two co-synthesized ones: the old
    # nine-primitive benchmark_resynth (RS232-T1000: 2,336 nodes) and the
    # host-library build (220). Reading the first for the second is a silent
    # wrong answer everywhere except where the shapes happen to disagree, and
    # there it is a crash -- which is how this was found.
    p = os.path.join(cdir, f"{d['rep']}_{d['name']}_k{bc_k}_n{n}.npy")
    if os.path.exists(p):
        c = np.load(p)
        assert len(c) == n, (p, len(c), n)
        return c
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(d['ei'][0].tolist(), d['ei'][1].tolist()))
    k = min(bc_k, n)
    bc = nx.betweenness_centrality(G, k=k, seed=seed)
    try:
        ec = nx.eigenvector_centrality_numpy(G)
    except Exception:
        ec = {i: 0.0 for i in range(n)}
    out = np.column_stack([[bc.get(i, 0.0) for i in range(n)],
                           [ec.get(i, 0.0) for i in range(n)]])
    np.save(p, out)
    return out


# Each entry is (architecture, the blocks its paper lists, whether the paper's
# vector carries a cell-type block). 'cent' is computed on demand.
METHODS = {
    'TrojanSAINT (ISCAS 2023)':
        dict(arch='SAGE', blocks=['type', 'degree', 'dist']),
    'NHTD-GL (IEEE TC 2025)':
        dict(arch='GIN', blocks=['type', 'degree', 'dist']),
    'GNN4HT (IEEE TCAD 2025)':
        dict(arch='GIN', blocks=['type', 'degree', 'cent']),
    'FP-GNN (IEICE 2025)':
        dict(arch='GIN', blocks=['type']),
}


def build(d, blocks, drop, bc_k):
    """`drop` names the block to delete: 'type', 'dist', or None.

    Deleting 'dist' is what isolates the cell-type channel. One co-synthesis
    pass expands RS232-T1000 from 215 gates to 2336, so the distance to a
    primary input or output is a different quantity on the two sides -- read
    alone it falls from 0.6227 to 0.4290, which is a fact about the graph
    growing and not about the record of separate mapping. A method whose input
    carries distance therefore mixes two channels. With distance removed, cell
    type is the only block in the input that one co-synthesis pass can move,
    and degree, which survives at 0.6856 to 0.6160, holds the rest steady.
    """
    cols = []
    for b in blocks:
        if b == drop:
            continue
        if b == 'type':
            cols.append(d['type'])
        elif b == 'cent':
            cols.append(centralities(d, bc_k))
        else:
            cols.append(d[b])
    if not cols:                      # FP-GNN with its only block deleted
        return None
    X = np.concatenate(cols, axis=1).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    return (X - mu) / sd


def evaluate(arch, ds, seeds, epochs, lr, hidden, layers, shuffle=False):
    aucs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        work = [(d['name'], d['X'],
                 rng.permutation(d['y']) if shuffle else d['y'],
                 torch.as_tensor(d['ei'])) for d in ds]
        for fam in sorted({family(n) for n, _, _, _ in work}):
            tr = [w for w in work if family(w[0]) != fam]
            te = [w for w in work if family(w[0]) == fam]
            if not tr:
                continue
            m = train_one(arch, tr, seed, epochs, lr, hidden, layers)
            for _, X, y, ei in te:
                aucs.append(float(roc_auc_score(y, score(m, X, ei))))
    return float(np.mean(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--bc_k', type=int, default=200)
    ap.add_argument('--only', default='')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    seeds = tuple(range(args.seeds))

    keep = matched()
    reps = {'shipped': load_vendor(keep), 'co-synthesized': load_prim(keep)}
    common = set.intersection(*[{d['name'] for d in v} for v in reps.values()])
    for k in reps:
        reps[k] = [d for d in reps[k] if d['name'] in common]
        for d in reps[k]:
            d['rep'] = k
            g = os.path.join(
                EXP_DIR,
                'data/vendor_graphs' if k == 'shipped'
                else '../benchmark_resynth/graphs',
                d['name'] + '_netlist.pt')
            d['ei'] = torch.load(g, weights_only=False).edge_index_fw.numpy()

    print(f'{len(common)} matched designs, '
          f'{len({family(n) for n in common})} families; '
          f'{args.seeds} seeds, {args.epochs} epochs, '
          f'{args.layers} layers, {args.hidden} units\n')
    print(f'  {"method":<26}{"input":<12}{"cols":>6}{"shipped":>10}'
          f'{"co-syn":>10}{"drop":>9}{"shuf":>8}')

    out, t0 = {}, time.time()
    want = [m for m in METHODS if not args.only or args.only in m]
    for name in want:
        cfg = METHODS[name]
        conds = [('full', None)]
        # 'no distance' only means something for a method whose paper puts
        # distance in the vector. GNN4HT (type, degree, centrality) and FP-GNN
        # (type alone) carry none, so for them it would repeat 'full'.
        if 'dist' in cfg['blocks']:
            conds.append(('no distance', 'dist'))
        conds.append(('no type', 'type'))
        for label, drop in conds:
            row, ok = {}, True
            for rep, ds in reps.items():
                sub = []
                for d in ds:
                    X = build(d, cfg['blocks'], drop, args.bc_k)
                    if X is None:
                        ok = False
                        break
                    sub.append({**d, 'X': X})
                if not ok:
                    break
                row[rep] = evaluate(cfg['arch'], sub, seeds, args.epochs,
                                    args.lr, args.hidden, args.layers)
                row[f'cols_{rep}'] = sub[0]['X'].shape[1]
            if not ok:
                print(f'  {name:<26}{label:<12}{"--":>6}   '
                      f'(input is cell type alone; deleting it leaves nothing)',
                      flush=True)
                out[f'{name}/{label}'] = 'empty input'
                continue
            sub = [{**d, 'X': build(d, cfg['blocks'], drop, args.bc_k)}
                   for d in reps['shipped']]
            row['shuffled'] = evaluate(cfg['arch'], sub, seeds, args.epochs,
                                       args.lr, args.hidden, args.layers,
                                       shuffle=True)
            row['drop'] = row['shipped'] - row['co-synthesized']
            row['arch'] = cfg['arch']
            out[f'{name}/{label}'] = row
            print(f'  {name:<26}{label:<12}{row["cols_shipped"]:>6}'
                  f'{row["shipped"]:>10.4f}{row["co-synthesized"]:>10.4f}'
                  f'{row["drop"]:>+9.4f}{row["shuffled"]:>8.4f}', flush=True)

    out['config'] = vars(args)
    p = os.path.join(EXP_DIR, f'logs/node_features{args.tag}.json')
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print(f'\n  {time.time() - t0:.0f}s  -> {p}')


if __name__ == '__main__':
    main()
