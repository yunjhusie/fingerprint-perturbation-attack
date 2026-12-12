"""TrojanSAINT's own netlists, their own labels, their own feature rule.

THE LAST DATA-SIDE GAP. Until now the reproduction ran on this project's parse
of Trust-Hub -- 19 designs from build/work/marked -- while TrojanSAINT ships the
17 netlists it actually used in nets_updated.zip. The two sets share 15
designs; they have RS232-T1100 and RS232-T1500 that this project does not, and
this project has RS232-T1700/T1800/T1900/T2000 that they do not. So "the same
protocol on the same benchmark" was true of the benchmark's name and not of its
contents.

This module removes that. It reads their .v files directly, so:

  designs   theirs, all 17, no substitutions
  labels    theirs: Parser.py:309, a gate is Trojan when its instance name
            contains "trojan"
  types     theirs: Parser.py:175-178, strip every digit then cut at 'BWP',
            one column per surviving string over the whole corpus
  degrees   in-degree / 10 and out-degree / 20, their divisors
  ports     connected-to-primary-input and connected-to-primary-output, binary
  distances breadth-first shortest distance to a primary output and to a
            primary input, both / 10

Nothing here is this project's convention. Where their code and their paper
agree the code is followed, because the code is what produced their numbers.

WHAT REMAINS UNKNOWABLE, and it is not the data: layer count, hidden width and
epoch budget. Their paper states none of the three and the config their README
names, DATE21.yaml, is in neither repository. Every other hyperparameter this
reproduction uses appears in their published configs -- learning rate 0.01 in
every one of the thirty-odd, bias 'norm' in every one, dropout 0.2 among their
two commonest values, hidden 128 the value they use on their largest graph.

CROSS-CHECK AGAINST THIS PROJECT'S PARSE, measured 2026-09-10: rs232t1000
215 nodes / 13 Trojan / 202 host, identical; s38417t300 5373 / 44 / 5329,
identical; s15850t100 2182 nodes identical and 26 Trojan against this project's
27 -- one gate, inside the Trojan-boundary spread already on record.

OUTPUT  used by trojansaint.py --their_data
"""
import collections
import os
import re
import zipfile

import numpy as np
import torch

ZIP = '../sources/trojansaint_released/nets_updated.zip'

# Output pins across these libraries. Direction depends on this list, and
# getting it wrong silently reverses every edge, so it is explicit.
OUT_PINS = {'Y', 'Q', 'QN', 'Z', 'ZN', 'SO', 'CO', 'S', 'C1', 'SUM', 'OUT'}

INST = re.compile(r'^\s*([A-Za-z][A-Za-z0-9_]*)\s+(\S+)\s*\((.*)$')
PORT = re.compile(r'\.([A-Za-z0-9_]+)\s*\(\s*([^)]*?)\s*\)')
DECL = re.compile(r'^\s*(input|output|inout)\s+(?:\[[^\]]*\]\s*)?(.*?);', re.M | re.S)
NOT_A_CELL = {'module', 'input', 'output', 'inout', 'wire', 'reg', 'assign',
              'endmodule', 'parameter', 'supply0', 'supply1', 'tri'}


def truncate(cell):
    """Parser.py:175-178."""
    s = ''.join(c for c in cell if not c.isdigit())
    return s.split('BWP')[0]


def base(net):
    net = net.strip().lstrip('\\')
    i = net.find('[')
    return net[:i] if i >= 0 else net


def design_name(f):
    """rs232t1000.v -> RS232-T1000, matching this project's naming so the two
    parses can be compared design by design."""
    s = f.split('/')[-1][:-2]
    m = re.match(r'^(rs232|s\d+)t(\d+)$', s)
    if not m:
        return s
    return ('RS232' if m.group(1) == 'rs232' else m.group(1)) + '-T' + m.group(2)


def parse(text):
    """(cells, driver, ports) from one of their netlists."""
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    text = re.sub(r'//[^\n]*', ' ', text)

    ports = set()
    for _kind, rest in DECL.findall(text):
        for t in re.sub(r'\[[^\]]*\]', '', rest).split(','):
            t = t.strip()
            if t and t not in NOT_A_CELL:
                ports.add(base(t))

    cells, driver = [], {}
    for stmt in text.split(';'):
        flat = re.sub(r'\s+', ' ', stmt).strip()
        m = INST.match(' ' + flat)
        if not m or m.group(1) in NOT_A_CELL:
            continue
        ctype, inst = m.group(1), m.group(2).lstrip('\\')
        ins, outs = [], []
        for pin, net in PORT.findall(m.group(3)):
            n = base(net)
            if not n or n.startswith("1'") or n.startswith("0'"):
                continue
            (outs if pin in OUT_PINS else ins).append(n)
        if not outs:
            continue
        i = len(cells)
        for n in outs:
            driver.setdefault(n, i)
        cells.append(dict(type=ctype, name=inst, ins=ins, outs=outs,
                          trojan=int('trojan' in inst.lower())))
    return cells, driver, ports


def build_one(cells, driver, ports):
    n = len(cells)
    edges = []
    for i, c in enumerate(cells):
        for net in c['ins']:
            j = driver.get(net)
            if j is not None and j != i:
                edges.append((j, i))
    ind, outd = np.zeros(n), np.zeros(n)
    adj = collections.defaultdict(list)
    for u, v in edges:
        outd[u] += 1
        ind[v] += 1
        adj[u].append(v)
        adj[v].append(u)

    pi = [i for i, c in enumerate(cells) if any(x in ports for x in c['ins'])]
    po = [i for i, c in enumerate(cells) if any(x in ports for x in c['outs'])]

    def bfs(seeds):
        d = np.full(n, -1.0)
        q = collections.deque(seeds)
        for s in seeds:
            d[s] = 0
        while q:
            u = q.popleft()
            for v in adj[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    return edges, ind, outd, bfs(pi), bfs(po)


def load(exp_dir):
    """(name, X, y, edge_index) per design, and the type vocabulary."""
    z = zipfile.ZipFile(os.path.join(exp_dir, ZIP))
    files = sorted(f for f in z.namelist() if f.endswith('.v'))
    parsed = []
    for f in files:
        cells, driver, ports = parse(z.read(f).decode('utf8', 'replace'))
        if not cells:
            continue
        parsed.append((design_name(f), cells, driver, ports))

    vocab = {g: i for i, g in enumerate(sorted(
        {truncate(c['type']) for _, cells, _, _ in parsed for c in cells}))}

    out = []
    for name, cells, driver, ports in parsed:
        y = np.array([c['trojan'] for c in cells], dtype=int)
        if y.sum() == 0 or y.all():
            continue
        edges, ind, outd, d_pi, d_po = build_one(cells, driver, ports)
        n = len(cells)
        types = np.zeros((n, len(vocab)))
        for i, c in enumerate(cells):
            types[i, vocab[truncate(c['type'])]] = 1
        X = np.column_stack([types, ind / 10.0, outd / 20.0,
                             (d_pi == 0).astype(float),
                             (d_po == 0).astype(float),
                             d_po / 10.0, d_pi / 10.0])
        ei = torch.tensor(np.array(edges).T if edges else np.zeros((2, 0)),
                          dtype=torch.long)
        out.append((name, X, y, ei))
    return out, vocab


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import EXP_DIR
    ds, vocab = load(EXP_DIR)
    print('%d designs from THEIR release, %d type columns, %d total columns\n'
          % (len(ds), len(vocab), ds[0][1].shape[1]))
    print('%-16s %8s %8s %8s   %s' % ('design', 'nodes', 'trojan', 'host',
                                      'ours (build/work/marked)'))
    import subprocess
    for name, X, y, ei in ds:
        p = os.path.join(EXP_DIR, 'data/vendor_graphs', name + '_netlist.pt')
        if os.path.exists(p):
            g = torch.load(p, weights_only=False)
            oy = g.y.numpy().astype(int)
            same = '=' if (len(oy) == len(y) and oy.sum() == y.sum()) else '<-- DIFFERS'
            ours = '%d / %d / %d  %s' % (len(oy), oy.sum(), len(oy) - oy.sum(), same)
        else:
            ours = '(not in ours)'
        print('%-16s %8d %8d %8d   %s'
              % (name, len(y), y.sum(), len(y) - y.sum(), ours))
