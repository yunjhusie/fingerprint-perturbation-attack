"""GNN4HT's Table I and Table II, transcribed from the PDF page image.

WHY THIS FILE EXISTS. An earlier version of the project notes, and
gnn4ht.py's own header, that GNN4HT's design set "is identified only in a
figure, so the exact set cannot be recovered", and that their layer count,
width, learning rate and epoch budget "are not given in the paper". Both
statements are FALSE. They were reached by searching the text layer of the PDF,
which does not contain the tables; the tables are page images, and reading the
page settles both questions in a minute.

  Table I  (p. 180)  every benchmark they used, with its normal-gate and
                     Trojan-gate counts, its effect type, and GNN4HT's TPR and
                     TNR ON THAT DESIGN. Twenty-one rows. So the design set is
                     known, and the gate can be per design instead of against
                     an aggregate.
  Table II (p. 180)  "BEST PARAMETERS FOR THE FIRST STAGE OF GNN4HT":
                     GIN, 100 epochs, 2 layers, lr 0.001, dropout 0.1, 95 units.

Transcribed 2026-09-10 by reading the page. Anything here that later proves
mis-transcribed invalidates the comparison that uses it, so the raw counts are
kept beside the rates rather than only the rates.
"""

# Table II, verbatim.
PARAMS = dict(model='GIN', epochs=100, layers=2, lr=0.001, dropout=0.1,
              units=95)

# Table I. (normal gates, Trojan gates, effect, GNN4HT TPR %, GNN4HT TNR %)
# Effect: CF change function, DoS denial of service, LI leak information.
TABLE1 = {
    'RS232-T1000': (202, 13, 'CF', 100.00, 99.01),
    'RS232-T1100': (204, 12, 'CF', 100.00, 99.02),
    'RS232-T1200': (202, 14, 'CF', 100.00, 99.01),
    'RS232-T1300': (204, 9, 'CF', 100.00, 99.01),
    'RS232-T1400': (202, 13, 'CF', 100.00, 99.50),
    'RS232-T1500': (202, 14, 'CF', 100.00, 99.01),
    'RS232-T1600': (202, 12, 'CF', 100.00, 100.00),
    's35932-T100': (5426, 15, 'LI', 99.33, 96.19),
    's35932-T200': (5422, 16, 'DoS', 93.75, 91.83),
    's35932-T300': (5426, 36, 'DoS', 100.00, 97.97),
    's38417-T100': (5329, 12, 'DoS', 100.00, 95.62),
    's38417-T200': (5329, 15, 'DoS', 100.00, 97.24),
    's38417-T300': (5358, 15, 'DoS', 53.33, 95.13),
    's15850-T100': (2155, 27, 'DoS', 59.26, 90.35),
    's38584-T100': (6473, 9, 'DoS', 88.89, 87.72),
    's38584-T200': (6473, 83, 'LI', 97.06, 97.03),
    's38584-T300': (6473, 731, 'LI', 94.28, 99.04),
    'EthernetMAC10GE-T700': (102047, 13, 'CF', 100.00, 99.86),
    'EthernetMAC10GE-T710': (102047, 13, 'CF', 100.00, 99.90),
    'EthernetMAC10GE-T720': (102047, 13, 'CF', 100.00, 99.63),
    'EthernetMAC10GE-T730': (102047, 13, 'CF', 100.00, 99.85),
}

# Their own row for the whole table.
TOTAL_AVERAGE = dict(tpr=94.28, tnr=97.22)

# Fig. 7, p. 181: their own ablation. This is the calibration a reproduction
# missing the port edge feature should be scored against -- NOT the full
# 94.28 / 97.22, which includes a block it does not have.
ABLATION = {
    'without both':   dict(tpr=79.16, tnr=82.66),   # no global, no port
    'without port':   dict(tpr=92.12, tnr=89.43),   # global only
    'without global': dict(tpr=78.11, tnr=98.59),   # port only
    'gnn4ht':         dict(tpr=94.28, tnr=97.22),   # both
}

# Table VII, p. 182, names all 21 benchmarks, confirming Table I.
# Their Sec. V-C protocol, verbatim: "if the netlist RS232-T1000 is considered
# as the test netlist, the first-stage model will be trained on the remaining
# 20 netlists" -- leave one netlist out over the 21.
#
# FEATURE STANDARDISATION IS NOT MENTIONED ANYWHERE. Sec. IV-B defines the gate
# type one-hot, the port edge one-hot, the two degrees, betweenness and
# eigenvector centrality, and Eq. (14) defines the weighted cross-entropy. No
# normalization of the node vector is described. Checked by reading pages
# 4-6 and 10-12, not by grepping the text layer.

DESIGNS = sorted(TABLE1)


def compare_to_ours(exp_dir, gdir='data/vendor_graphs_edge'):
    """Their published node counts against this project's parse, design by
    design. A disagreement here bounds every claim built on top."""
    import os
    import torch
    out = []
    for name in DESIGNS:
        p = os.path.join(exp_dir, gdir, name + '_netlist.pt')
        if not os.path.exists(p):
            out.append((name, TABLE1[name][0], TABLE1[name][1], None, None))
            continue
        g = torch.load(p, weights_only=False)
        y = g.y.numpy().astype(int)
        out.append((name, TABLE1[name][0], TABLE1[name][1],
                    int(len(y) - y.sum()), int(y.sum())))
    return out


if __name__ == '__main__':
    import os
    import sys
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                    for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
    from common import EXP_DIR
    rows = compare_to_ours(EXP_DIR)
    print('GNN4HT Table I against this parse\n')
    print('%-24s %10s %8s   %10s %8s   %s'
          % ('design', 'their nrm', 'their tj', 'our nrm', 'our tj', 'verdict'))
    ok = miss = diff = 0
    for name, tn, tt, on, ot in rows:
        if on is None:
            print('%-24s %10d %8d   %10s %8s   NOT IN OUR CORPUS'
                  % (name, tn, tt, '-', '-'))
            miss += 1
            continue
        v = 'same' if (tn == on and tt == ot) else 'DIFFERS'
        ok += v == 'same'
        diff += v == 'DIFFERS'
        print('%-24s %10d %8d   %10d %8d   %s' % (name, tn, tt, on, ot, v))
    print('\n%d identical, %d differ, %d absent, of their %d designs'
          % (ok, diff, miss, len(rows)))
    print('\nTable II parameters: %s' % PARAMS)
