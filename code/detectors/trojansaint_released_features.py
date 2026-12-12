"""TrojanSAINT's feature vector, built exactly as their released Parser.py builds it.

WHY THIS REPLACES THE FUNCTIONAL-GROUP BLOCK.

The reproduction was written from their paper, which says only

    "we group functionally related gates together, e.g., all AND gates are
     grouped regardless of the number of inputs and the driver strengths"

and it was built when their repository was believed unreachable. That sentence
was implemented as the eighteen hand-defined functional groups of
netlist_graph.py. Their code, cloned 2026-09-10, does something different, and
the difference is not cosmetic:

    Parser.py:175-178      s = gatetype
                           s = ''.join(c for c in s if not c.isdigit())
                           s = s.split('BWP')[0]
    Parser.py:485          gatelookup = {g: i for i, g in enumerate(gates)}

Strip every digit, cut at 'BWP', then one column per distinct surviving string
over the whole corpus. On the nineteen shipped Trust-Hub designs that is 28
columns against our 18 groups, of which only 15 are ever used.

The gap that matters is the flip-flops. Their rule keeps SDFFX, SDFFSRX,
DFFARX, DFFX and DFFNX as five separate columns; SDFFX is 14,214 gates and none
of them is a Trojan, DFFARX is 320 gates and all of them are. The functional
grouping collapses all five into one `dff` column and destroys that separation.
Counted over the corpus: 17 of their 28 columns are pure (all host or all
Trojan), against 4 of our 15.

    ours   15 columns,  4 pure
    theirs 28 columns, 17 pure

So the reproduction was running on a strictly weaker input than their method
actually uses. It still reached balanced accuracy 0.8480 against their published
0.8338, but "weaker input, same score" is a bound, not a reproduction of their
method. This module removes the gap.

WHAT IS BUILT, block by block, against Parser.py:

    featsleft   one-hot over truncate(cell name)           :345-359
    featsright  in-degree / 10                             :362
                out-degree / 20                            :363
                connected to a primary input, binary       :367-368
                connected to a primary output, binary      :370-371
    distances   BFS distance to a primary output / 10      :497-512
                BFS distance to a primary input  / 10

Their scaling is fixed divisors, not per-design z-scoring, so a gate type reads
the same number in every design and in every representation.

The raw library name per node is already stored in data/vendor_graphs_exact as
`cell_types`, and that graph has bit-identical topology and labels to
data/vendor_graphs, so nothing has to be re-parsed or re-synthesised.
"""
import os

import numpy as np
import torch

EXACT = 'data/vendor_graphs_exact'
GROUPED = 'data/vendor_graphs'


def truncate(cell):
    """Parser.py:175-178, verbatim: drop every digit, then cut at 'BWP'."""
    s = ''.join(c for c in cell if not c.isdigit())
    return s.split('BWP')[0]


def build_vocab(names_per_design):
    """Parser.py:485 -- one column per distinct truncated name, over the WHOLE
    corpus, which is what makes a Trojan-only cell type learnable from one
    design and applicable to another."""
    seen = sorted({truncate(c) for names in names_per_design for c in names})
    return {g: i for i, g in enumerate(seen)}


def degrees(ei, n):
    a = ei.numpy() if hasattr(ei, 'numpy') else ei
    ind, outd = np.zeros(n), np.zeros(n)
    for u, v in zip(a[0], a[1]):
        outd[u] += 1
        ind[v] += 1
    return ind, outd


def load(exp_dir, keep=None, exclude_family=('EthernetMAC10GE',)):
    """(name, X, y, edge_index) per design, X exactly their feature vector.

    The grouped graph supplies the two BFS distances, which netlist_graph.py
    already computes and stores as the last two of its 22 base columns; the
    exact graph supplies the raw cell name. The two are the same circuit --
    asserted, not assumed.
    """
    ex = os.path.join(exp_dir, EXACT)
    gr = os.path.join(exp_dir, GROUPED)
    files = sorted(f for f in os.listdir(ex) if f.endswith('.pt'))
    picked = []
    for f in files:
        name = f[:-len('_netlist.pt')]
        if any(name.startswith(b) for b in exclude_family):
            continue
        if keep is not None and name not in keep:
            continue
        a = torch.load(os.path.join(ex, f), weights_only=False)
        b = torch.load(os.path.join(gr, f), weights_only=False)
        assert torch.equal(a.edge_index_fw, b.edge_index_fw), name
        assert torch.equal(a.y, b.y), name
        picked.append((name, a, b))

    vocab = build_vocab([a.cell_types for _, a, _ in picked])
    out = []
    for name, a, b in picked:
        y = a.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        n = len(y)
        ei = a.edge_index_fw
        ind, outd = degrees(ei, n)

        types = np.zeros((n, len(vocab)))
        for i, c in enumerate(a.cell_types):
            types[i, vocab[truncate(c)]] = 1

        base = b.x.numpy().astype(np.float64)[:, :int(b.n_base)]
        d_pi, d_po = base[:, -2], base[:, -1]

        # Their two binary columns are exactly the zero-distance indicators:
        # Parser.py seeds distances at 0 for the same sets that set the flags.
        at_pi = (d_pi == 0).astype(np.float64)
        at_po = (d_po == 0).astype(np.float64)

        X = np.column_stack([types, ind / 10.0, outd / 20.0, at_pi, at_po,
                             d_po / 10.0, d_pi / 10.0])
        out.append((name, X, y, ei))
    return out, vocab


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import EXP_DIR
    ds, vocab = load(EXP_DIR)
    tj = np.concatenate([d[2] for d in ds])
    print('%d designs, %d gates, %d Trojan' % (len(ds), len(tj), tj.sum()))
    print('feature vector: %d columns = %d type + 6'
          % (ds[0][1].shape[1], len(vocab)))
    pure = 0
    for g, i in sorted(vocab.items(), key=lambda kv: kv[1]):
        h = t = 0
        for _, X, y, _ in ds:
            col = X[:, i] > 0
            h += int((col & (y == 0)).sum())
            t += int((col & (y == 1)).sum())
        tag = ''
        if h == 0:
            tag = '   <- TROJAN ONLY'
            pure += 1
        elif t == 0:
            tag = '   <- host only'
            pure += 1
        print('  %-34s host %7d  trojan %6d%s' % (g, h, t, tag))
    print('\n  %d of %d type columns are pure' % (pure, len(vocab)))
