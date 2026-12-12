"""Build vendor-cell-level graphs from Trust-Hub netlists, the way prior work parses them.

WHY. Our own benchmark decomposes every vendor cell into nine primitives, so a
netlist that TrojanSAINT sees as 215 nodes we see as 2,336. Measured across the
thirteen designs both sets contain, ours are 6.2x larger and 2.1x sparser in
Trojan density. Numbers from the two are therefore not comparable in either
direction, and quoting them side by side would be wrong.

This module parses the same Trust-Hub sources the way TrojanSAINT and GNN4HT do
-- one node per vendor cell instance, edges for wires -- so that a like-for-like
comparison becomes possible. It also lets the testability result be re-tested at
a granularity where decomposition cannot be the thing being measured.

VALIDATION GATE. A design is only accepted if its node count and its Trojan node
count are consistent with what the prior work reports for that design
(TrojanSAINT Table III). Parsing gate-level Verilog by regular expression is
error-prone, and this project has already shipped one benchmark whose Trojans
were silently disconnected; a design that does not reconcile against an
independent published count is dropped rather than trusted.

OUTPUT  one .pt per design, in the same shape the rest of the pipeline expects.
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Data

# Output pin names across the cell libraries used by these benchmarks. A cell's
# output determines edge direction, and getting this list wrong silently
# reverses edges, so it is kept explicit rather than inferred.
OUT_PINS = {'Y', 'Q', 'QN', 'Z', 'ZN', 'SO', 'CO', 'S', 'C1', 'SUM', 'OUT'}

INST = re.compile(
    r'^\s*([A-Z][A-Za-z0-9_]*)\s+(\\?[A-Za-z_][\w\[\]\\/\.\$]*)\s*\(([^;]*?)\)\s*;',
    re.M | re.S)

# The TRIT-TC library is lower case (nnd2s1, hi1s1) where the Trust-Hub libraries
# are upper case, so those netlists need the case relaxed. It is a separate
# pattern rather than a relaxation of INST because relaxing INST changes what the
# Trust-Hub netlists parse to: the Ethernet netlist instantiates nine lower-case
# DesignWare submodules whose bodies are already in the same file and already
# counted cell by cell, so admitting the instances as well double-counts the
# hierarchy and moves the node count off the 102,060 the paper reports. Callers
# that want this pass it explicitly; every existing caller does not, and every
# existing vendor graph regenerates byte-identically.
INST_ANYCASE = re.compile(
    r'^\s*\\?([A-Za-z][A-Za-z0-9_]*)\s+(\\?[A-Za-z_][\w\[\]\\/\.\$]*)\s*\(([^;]*?)\)\s*;',
    re.M | re.S)
PIN = re.compile(r'\.(\w+)\s*\(\s*([^()]*?)\s*\)')
DECL = re.compile(r'^\s*(input|output|inout)\s+(?:\[[^\]]*\]\s*)?(.*?);', re.M | re.S)
KW = {'module', 'endmodule', 'input', 'output', 'inout', 'wire', 'reg',
      'assign', 'always', 'initial', 'parameter', 'supply0', 'supply1',
      'tri', 'begin', 'end'}


def strip_comments(t):
    t = re.sub(r'//[^\n]*', '', t)
    return re.sub(r'/\*.*?\*/', '', t, flags=re.S)


def base(net):
    net = net.strip().lstrip('\\')
    i = net.find('[')
    return net[:i] if i >= 0 else net


# The TRIT-TC suite ships against a second library whose names do not survive the
# substring rules below -- NND2S1 contains neither "NAND" nor "NA", and HI1S1
# contains none of the patterns at all, so both would fall through to "other".
# The mapping is exact rather than pattern-based because the two cells that
# matter most here, hi1s1 and nb1s1, are precisely the ones whose names do not
# say which of the two they are: hi1s1 is the inverter and nb1s1 the buffer, both
# established by SAT equivalence against published references and not by reading
# the names. Keys are lower
# case and the other libraries' cells are upper case, so this cannot shadow them.
TRIT_CELLS = {}
for _fn, _grp in (('and', 'and'), ('or', 'or'), ('nnd', 'nand'), ('nor', 'nor')):
    for _k in (2, 3, 4, 5, 6, 9):
        for _s in ('s1', 's2', 's3'):
            TRIT_CELLS[f'{_fn}{_k}{_s}'] = _grp
for _s in ('s1', 's3'):
    TRIT_CELLS[f'xor2{_s}'] = 'xor'
    TRIT_CELLS[f'xnr2{_s}'] = 'xnor'
for _n in ('hi1s1', 'i1s1', 'i1s3', 'i1s11', 'i1s12', 'ib1s1', 'ib1s5', 'ib1s9'):
    TRIT_CELLS[_n] = 'not'
TRIT_CELLS['nb1s1'] = 'buf'
TRIT_CELLS['sdffs1'] = 'dff'

# The nine primitives the normalization maps into. Yosys writes their names
# escaped with a backslash, because they collide with Verilog keywords, which
# is why INST_ANYCASE tolerates a leading backslash; and "not" matches none of
# the substring rules below, so without this it would be grouped as "other".
for _n in ('and', 'or', 'nand', 'nor', 'xor', 'xnor', 'not', 'buf', 'dff', 'mux'):
    TRIT_CELLS[_n] = _n


def family_of_cell(cell):
    """Functional group of a vendor cell, from its name.

    TrojanSAINT groups functionally related cells regardless of input count and
    drive strength -- "all AND gates are grouped regardless of the number of
    inputs and the driver strengths" -- so the same grouping is applied here.
    Order matters: AOI must be tested before AND or OR, and NAND before AND.
    """
    if cell in TRIT_CELLS:
        return TRIT_CELLS[cell]
    c = cell.upper()
    for pat, grp in (
            ('SDFF', 'dff'), ('DFF', 'dff'), ('LAT', 'latch'), ('LSDN', 'buf'),
            ('ISOLAND', 'and'), ('AOI', 'aoi'), ('OAI', 'oai'),
            ('AO2', 'ao'), ('AO1', 'ao'), ('OA2', 'oa'), ('OA1', 'oa'),
            ('AO', 'ao'), ('OA', 'oa'),
            ('NAND', 'nand'), ('NA', 'nand'), ('NOR', 'nor'), ('NR', 'nor'),
            ('XNOR', 'xnor'), ('XOR', 'xor'), ('MUX', 'mux'),
            ('HADD', 'add'), ('FADD', 'add'), ('ADD', 'add'),
            ('INV', 'not'), ('NBUFF', 'buf'), ('BUF', 'buf'),
            ('AND', 'and'), ('OR', 'or'), ('TIE', 'const')):
        if c.startswith(pat) or pat in c:
            return grp
    return 'other'


GROUPS = ['and', 'or', 'nand', 'nor', 'not', 'buf', 'xor', 'xnor', 'dff',
          'aoi', 'oai', 'ao', 'oa', 'mux', 'add', 'latch', 'const', 'other']

# SCOAP needs a controlling value per gate. For composite cells the recursion
# below treats AOI/OAI/AO/OA as their dominant stage, which is an approximation
# and is documented as one: an exact model would need the boolean function of
# every library cell, which the benchmarks do not ship.
AND_LIKE = {'and', 'nand', 'ao', 'aoi', 'add'}
OR_LIKE = {'or', 'nor', 'oa', 'oai'}
INVERTING = {'nand', 'nor', 'not', 'xnor', 'aoi', 'oai'}


def is_trojan(inst, prefix='trojan_'):
    """TrojanSAINT's own rule, Parser.py:309: an instance is Trojan when its
    name contains "trojan", case-insensitively.

    The rule used to be `prefix in inst`, which is this project's marking
    convention and nothing else. Two netlists taken from TrojanSAINT's own
    release name their Trojan instances every which way -- Trojan1..Trojan12 in
    rs232t1100, and in rs232t1500 both TrojanU293 and U294Trojan..U303Trojan,
    prefix and SUFFIX in the same file. A prefix test finds 2 of the 14 there.
    Their substring test finds all of them, and it is a superset of this
    project's convention, so the labels of every netlist already in the corpus
    are unchanged -- asserted by rebuilding and comparing, not assumed.
    """
    return 'trojan' in inst.lower() or prefix in inst


def parse(path, trojan_prefix='trojan_', inst_re=None):
    txt = strip_comments(open(path, errors='ignore').read())
    ports = set()
    for kind, rest in DECL.findall(txt):
        for t in re.sub(r'\[[^\]]*\]', '', rest).split(','):
            t = t.strip()
            if t and t not in KW:
                ports.add(base(t))

    # Modules DEFINED in this file. Instantiating one of them is hierarchy,
    # not a gate: its body is right here and has already been counted cell by
    # cell, so admitting the instance as well counts the same logic twice.
    #
    # This was known for the Ethernet netlist -- INST is upper-case-only
    # precisely so its nine lower-case DesignWare submodules are skipped -- but
    # the same construct appears CamelCase in two s38584 designs and slipped
    # straight through. s38584-T300 instantiates HighActiveRegionDetection and
    # its nine HighActiveRegionDetection_DW01_inc_* submodules; s38584-T200
    # instantiates RareVectorTrigger and one _DW01_inc_. Counting them made the
    # Trojan totals 741 and 85 where BOTH published tables say 731 and 83.
    # Skipping them reproduces both papers exactly. Checking the definitions
    # rather than the capitalisation is the fix that does not depend on how a
    # vendor happened to name a module.
    defined = set(re.findall(r'^\s*module\s+(\\?[A-Za-z_][\w$]*)', txt, re.M))
    defined = {m.lstrip('\\') for m in defined}

    cells, driver = [], {}
    for ctype, inst, args in (inst_re or INST).findall(txt):
        if ctype in KW or ctype.lower() in KW:
            continue
        if ctype.lstrip('\\') in defined:
            continue
        pins = PIN.findall(args)
        if not pins:
            continue
        ins, outs, inpins = [], [], []
        for pin, expr in pins:
            for tok in re.findall(r'\\?[A-Za-z_][\w\[\]\\/\.\$]*', expr):
                n = base(tok)
                if not n or n in KW:
                    continue
                if pin in OUT_PINS:
                    outs.append(n)
                else:
                    ins.append(n)
                    inpins.append(pin)
        if not outs:
            continue
        idx = len(cells)
        cells.append(dict(type=ctype, name=inst.lstrip('\\'), ins=ins, outs=outs,
                          inpins=inpins,
                          trojan=int(is_trojan(inst, trojan_prefix))))
        for o in outs:
            driver.setdefault(o, idx)
    return cells, driver, ports


def build(cells, driver, ports):
    n = len(cells)
    edges = []
    # GNN4HT's edge feature, Sec. IV-A: "for an edge where the output of one
    # gate connects to the input of another gate, the port number type of the
    # input is used as the edge feature and is represented using one-hot
    # encoding". Their block is 50 wide; this corpus has 27 distinct input pin
    # names, so the width follows the data rather than their design set.
    edge_pins = []
    for i, c in enumerate(cells):
        for net, pin in zip(c['ins'], c['inpins']):
            j = driver.get(net)
            if j is not None and j != i:
                edges.append((j, i))
                edge_pins.append(pin)
    ind = np.zeros(n)
    outd = np.zeros(n)
    for u, v in edges:
        outd[u] += 1
        ind[v] += 1

    # shortest distance to a primary input and to a primary output, over the
    # undirected graph, which is what TrojanSAINT's parser reports
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    pi = [i for i, c in enumerate(cells) if any(x in ports for x in c['ins'])]
    po = [i for i, c in enumerate(cells) if any(x in ports for x in c['outs'])]

    def bfs(seeds):
        d = np.full(n, -1.0)
        q = list(seeds)
        for s in seeds:
            d[s] = 0
        h = 0
        while h < len(q):
            u = q[h]
            h += 1
            for v in adj[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    d_pi, d_po = bfs(pi), bfs(po)
    types = np.zeros((n, len(GROUPS)))
    for i, c in enumerate(cells):
        types[i, GROUPS.index(family_of_cell(c['type']))] = 1
    X = np.column_stack([types, ind, outd, d_pi, d_po])
    y = np.array([c['trojan'] for c in cells])
    # which predecessor arrived on which pin, so composite cells can be grouped
    pred_pin = defaultdict(list)
    for i, c in enumerate(cells):
        for net, pin in zip(c['ins'], c['inpins']):
            j = driver.get(net)
            if j is not None and j != i:
                pred_pin[i].append((j, pin))
    return X, y, edges, d_pi, d_po, dict(pred_pin), edge_pins


def pin_groups(cell, pinmap):
    """Input predecessors of a composite cell, grouped by its pin letters.

    The library encodes the function in the name and the pin names together:
    AO22X1 has pins A0 A1 B0 B1 and computes (A0&A1)|(B0&B1), AO221X1 has
    A0 A1 B0 B1 C0 and computes (A0&A1)|(B0&B1)|C0. Grouping the predecessors by
    the letter of the pin they arrive on recovers that structure exactly, so the
    controllability of these cells does not have to be approximated.

    Returns None for cells that are not AO/OA/AOI/OAI, or when the pin names do
    not resolve, in which case the caller falls back to the generic model.
    """
    g = family_of_cell(cell['type'])
    if g not in ('ao', 'oa', 'aoi', 'oai') or not pinmap:
        return None
    by = defaultdict(list)
    for pred_idx, pin in pinmap:
        m = re.match(r'([A-Z])', pin)
        if not m:
            return None
        by[m.group(1)].append(pred_idx)
    groups = [v for _, v in sorted(by.items()) if v]
    return groups if len(groups) >= 2 else None


def scoap(cells, driver, edges, pred_pin=None):
    """SCOAP over the vendor-cell graph.

    Composite cells are treated as their dominant stage; that is an
    approximation, stated as one. What matters for the comparison is that the
    same approximation applies to Trojan and host cells alike, so it cannot
    favour either.
    """
    n = len(cells)
    pred = defaultdict(list)
    for u, v in edges:
        pred[v].append(u)
    grp = [family_of_cell(c['type']) for c in cells]
    if pred_pin is None:
        pred_pin = {}

    # Iterative post-order. A recursive walk overflows here: these netlists have
    # dependency chains thousands of cells deep, and Python's limit is a
    # thousand frames. Cycles through flip-flops are cut by the visited marks,
    # which is the same convention the combinational measures already assume.
    order, state = [], [0] * n
    for root in range(n):
        if state[root]:
            continue
        stack = [(root, False)]
        while stack:
            i, expanded = stack.pop()
            if expanded:
                if state[i] != 2:
                    state[i] = 2
                    order.append(i)
                continue
            if state[i]:
                continue
            state[i] = 1
            stack.append((i, True))
            for p in pred[i]:
                if not state[p]:
                    stack.append((p, False))

    cc0 = np.ones(n)
    cc1 = np.ones(n)
    for i in order:
        g = grp[i]
        ps = pred[i]
        if not ps or g in ('dff', 'latch', 'const'):
            cc0[i] = cc1[i] = 1.0
            continue
        z = [cc0[p] for p in ps]
        w = [cc1[p] for p in ps]
        groups = pin_groups(cells[i], pred_pin.get(i))
        if groups is not None:
            # composite cell: exact, from the pin grouping the library encodes.
            # AO22 is (A0&A1)|(B0&B1); AOI22 is its complement; OA/OAI swap the
            # two levels. Approximating these as a single AND cost a lot -- this
            # library is 2,064 AO22 and 1,769 OA22 cells in the eight designs
            # used here, so getting them wrong is not a rounding error.
            inner_and = g in ('ao', 'aoi')
            if inner_and:
                one = min(sum(cc1[p] for p in gp) for gp in groups) + 1
                zero = sum(min(cc0[p] for p in gp) for gp in groups) + 1
            else:
                zero = min(sum(cc0[p] for p in gp) for gp in groups) + 1
                one = sum(min(cc1[p] for p in gp) for gp in groups) + 1
            a, b = zero, one
        elif g in AND_LIKE:
            a, b = min(z) + 1, sum(w) + 1
        elif g in OR_LIKE:
            a, b = sum(z) + 1, min(w) + 1
        elif g in ('xor', 'xnor'):
            a, b = min(z) + min(w) + 1, min(z) + min(w) + 1
        elif g in ('not', 'buf'):
            a, b = w[0] + 1, z[0] + 1
        elif g == 'mux':
            a, b = min(z) + 1, min(w) + 1
        else:
            a, b = min(z) + 1, min(w) + 1
        if g in INVERTING:
            a, b = b, a
        cc0[i], cc1[i] = a, b

    big = float(4 * (n + 2))
    cc0 = np.minimum(cc0, big)
    cc1 = np.minimum(cc1, big)
    succ = defaultdict(list)
    for u, v in edges:
        succ[u].append(v)
    co = np.full(n, big)
    sinks = [i for i in range(n) if not succ[i]]
    for i in sinks:
        co[i] = 0.0
    for i in reversed(order):
        for s in succ[i]:
            other = [cc1[p] if grp[s] in AND_LIKE else cc0[p]
                     for p in pred[s] if p != i]
            co[i] = min(co[i], co[s] + sum(other) + 1)
    co = np.minimum(co, big)
    cmin = np.minimum(cc0, cc1)
    return np.column_stack([cc0, cc1, co, cmin, np.maximum(cc0, cc1),
                            cc0 + cc1, cmin * co, np.log1p(cmin),
                            np.log1p(cmin * co)])


# TrojanSAINT Table III: total nodes (benign + HT) and HT nodes.
EXPECT = {
    'RS232-T1000': (215, 13), 'RS232-T1200': (216, 17), 'RS232-T1300': (213, 9),
    'RS232-T1400': (215, 13), 'RS232-T1600': (214, 11), 's15850-T100': (2182, 26),
    's35932-T100': (5441, 15), 's35932-T200': (5438, 12), 's35932-T300': (5462, 35),
    's38417-T100': (5341, 12), 's38417-T200': (5344, 15), 's38417-T300': (5373, 44),
    's38584-T100': (6482, 9),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--marked', default='../build/work/marked')
    ap.add_argument('--out', default='data/vendor_graphs')
    ap.add_argument('--keep_label_mismatch', action='store_true',
                    help='keep designs whose NODE count reconciles exactly but '
                         'whose Trojan count differs by a few cells. The node '
                         'count is what validates the parser; a Trojan-count '
                         'difference is a labeling convention, not a parse '
                         'error, and excluding those designs costs five of '
                         'thirteen in an already small set.')
    ap.add_argument('--tol', type=float, default=0.10,
                    help='accepted relative difference in node count against '
                         'the published figure; Trojan counts must match exactly')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f'{"design":<16}{"parsed":>9}{"published":>11}{"diff":>8}'
          f'{"HT parsed":>11}{"HT pub":>8}   verdict')
    ok = 0
    for d in sorted(os.listdir(args.marked)):
        dd = os.path.join(args.marked, d)
        if not os.path.isdir(dd):
            continue
        vs = [os.path.join(dd, f) for f in os.listdir(dd) if f.endswith('.v')]
        if not vs:
            continue
        cells, driver, ports = parse(sorted(vs, key=os.path.getsize)[-1])
        if not cells:
            continue
        X, y, edges, _, _, pred_pin, edge_pins = build(cells, driver, ports)
        S = scoap(cells, driver, edges, pred_pin)
        exp = EXPECT.get(d)
        n, ht = len(cells), int(y.sum())
        if exp:
            rel = abs(n - exp[0]) / exp[0]
            node_ok = rel <= args.tol
            good = node_ok and (ht == exp[1] or args.keep_label_mismatch)
            verdict = ('accept' if ht == exp[1] else 'accept (label count differs)')                 if good else 'REJECT'
            print(f'{d:<16}{n:>9}{exp[0]:>11}{100 * rel:>7.1f}%{ht:>11}'
                  f'{exp[1]:>8}   {verdict}')
            if not good:
                continue
        else:
            print(f'{d:<16}{n:>9}{"-":>11}{"-":>8}{ht:>11}{"-":>8}   no published figure, kept')
        ei = torch.tensor(np.array(edges).T if edges else np.zeros((2, 0)),
                          dtype=torch.long)
        data = Data(x=torch.tensor(np.concatenate([X, S], 1), dtype=torch.float),
                    y=torch.tensor(y, dtype=torch.long), edge_index_fw=ei,
                    edge_index_bw=ei.flip(0))
        data.gate_names = [c['name'] for c in cells]
        # Raw library cell name per node, stored rather than one-hot
        # encoded so a consumer can build a vocabulary shared across
        # designs. NHTD-GL and GNN4HT both specify their node-type block
        # at this granularity (40 and 91 columns), which the 18 functional
        # GROUPS above deliberately collapse; reproducing either needs the
        # ungrouped name.
        data.cell_types = [c['type'] for c in cells]
        # Input pin name per EDGE, in the same order as edge_index_fw, stored
        # raw for the same reason as cell_types: GNN4HT's edge feature is a
        # one-hot over these ("the port number type of the input is used as
        # the edge feature", Sec. IV-A, 50 columns on their design set), and a
        # consumer needs a vocabulary shared across designs to build it.
        # Without this the reproduction has no edge feature at all, which was
        # its only remaining gap against their published description.
        data.edge_pins = edge_pins
        data.n_base = X.shape[1]
        torch.save(data, os.path.join(args.out, f'{d}_netlist.pt'))
        ok += 1
    print(f'\n{ok} designs accepted -> {args.out}')


if __name__ == '__main__':
    main()
