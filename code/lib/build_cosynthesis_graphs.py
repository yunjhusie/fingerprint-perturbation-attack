"""Graphs for the host-library co-synthesized netlists, in the shipped side's
own format, with the Trojan labels injected from the build.

WHY IT IS A SEPARATE SCRIPT. netlist_graph.py labels a cell Trojan from its
INSTANCE NAME, which is what the shipped netlists carry. After a real mapping
almost no mapped cell keeps a name, so running netlist_graph.py on these
netlists would return a corpus with essentially no positives. The labels come
from build_host_library_graphs.py instead, which computed them from net provenance,
and everything else -- the eighteen functional groups, the degrees, the
distances, SCOAP -- is built by the SAME netlist_graph code that builds the
shipped side, so the two sides are in one feature space by construction rather
than by a mapping table.

THAT IS THE POINT OF THE WHOLE EXERCISE. The co-synthesized side this replaces,
benchmark_resynth/, is nine generic primitives of which only FIVE are ever
live, against FOURTEEN on the shipped side, so a model trained on shipped
netlists met nine identically-zero columns at test time and a fall in its score
could not be told apart from a changed vocabulary. Mapped into the host's own
library the problem is SMALLER BUT NOT GONE -- corrected 2026-09-10, this
paragraph used to end "there are no dead columns", which measurement does not
support. Seven columns are alive on the shipped side and identically zero on
the co-synthesized side (ao 7054, oa 4144, aoi 891, oai 875, add 300, mux 15,
other 11 = 13,290 gates, 23.24% of the shipped corpus), because ABC selected no
compound cell. Eight of eighteen groups survive. Nine dead columns / 21,777
gates became seven / 13,290; that is an improvement, not a clean separation.

CORRECTED AGAIN 2026-09-11. The 2026-09-10 note above ("seven columns ...
13,290 gates ... 23.24%") is WRONG. type18() branches on the MODULE-LEVEL
COSYN_LAYOUT, default 'prim9'; the ad-hoc script that produced that figure
never set it to 'vendor', so it read host-library graphs through the nine
primitive-gate indices and every compound cell came out all-zero. Recounted
correctly: only `add` (300 gates) and `other` (7) are dead on the co-syn
side -- 307 gates, 0.67%. Compound cells survive co-synthesis in quantity
(aoi 3,283, oai 5,773, mux 1,854, ao 1,283, oa 764). The host-library build
DOES separate "record erased" from "vocabulary swapped".


WHICH LABEL. Two are written, to separate directories:

  core (default)  cells that feed ONLY the Trojan's outputs. Conservative: a
                  detector that flags one is unambiguously right.
  cone            every cell reachable backward from a Trojan output, stopping
                  at the pinned interface. NOT a Trojan label on every design
                  and must not be used as one without saying so: `keep` on a
                  wire is only an OUTPUT boundary in yosys's abc, so ABC
                  re-expresses the Trojan's trigger over deeper host signals
                  and the cone swallows host logic -- 333 cells for a 27-gate
                  Trojan on s15850-T100, 349 for a 12-gate one on s38417-T100.

Base rates move between the two and between the two representations. They are
printed per design and stored, because AP and precision carry the base rate and
ROC AUC does not, and this project has already retracted one set of numbers for
quoting the first without the second.

OUTPUT  data/cosyn_hostlib_graphs/       (core labels)
        data/cosyn_hostlib_graphs_cone/  (cone labels)
        logs/build_cosynthesis_graphs.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch_geometric.data import Data

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d)
                for _d in ('lib', 'record', 'detectors', 'attack', 'analysis', 'checks')]
from common import EXP_DIR, archive_log
import netlist_graph as vg


def one(netlist, label_names, inst_re=None):
    """Graph for one built netlist, with y taken from `label_names`.

    `inst_re` is for corpora whose cell types are not upper-case. netlist_graph's
    default INST is upper-case-only on purpose -- that is what skips Ethernet's
    lower-case DesignWare submodules -- so a TRIT netlist, whose every cell type
    is lower-case (`nor2s1`, `and2s1`), parses to ZERO cells under it and this
    function returns None with no error. Pass vg.INST_ANYCASE for those, exactly
    as the TRIT ingest does. Defaulting to None keeps every earlier caller on the
    original regex, so no existing number moves.
    """
    cells, driver, ports = vg.parse(netlist, inst_re=inst_re)
    if not cells:
        return None
    X, y, edges, _, _, pred_pin, edge_pins = vg.build(cells, driver, ports)
    S = vg.scoap(cells, driver, edges, pred_pin)
    y = np.array([1 if c['name'] in label_names else 0 for c in cells],
                 dtype=np.int64)
    ei = torch.tensor(np.array(edges).T if edges else np.zeros((2, 0)),
                      dtype=torch.long)
    d = Data(x=torch.tensor(np.concatenate([X, S], 1), dtype=torch.float),
             y=torch.tensor(y, dtype=torch.long), edge_index_fw=ei,
             edge_index_bw=ei.flip(0))
    d.gate_names = [c['name'] for c in cells]
    d.cell_types = [c['type'] for c in cells]
    d.edge_pins = edge_pins
    d.n_base = X.shape[1]
    return d, len(cells), int(y.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default=os.path.join(EXP_DIR, 'logs',
                                                    'build_host_library_graphs.json'))
    ap.add_argument('--out', default=os.path.join(EXP_DIR, 'data',
                                                  'cosyn_hostlib_graphs'))
    args = ap.parse_args()

    build = json.load(open(args.build))
    outs = {'core': args.out, 'cone': args.out + '_cone'}
    for p in outs.values():
        os.makedirs(p, exist_ok=True)

    log = os.path.join(EXP_DIR, 'logs', 'build_cosynthesis_graphs.json')
    archive_log(log)
    rec = {'build': args.build, 'per_design': {}}

    print('%-24s%9s%9s%9s%11s%11s'
          % ('design', 'nodes', 'core', 'cone', 'base core', 'base cone'))
    made = 0
    for name, r in sorted(build['per_design'].items()):
        if 'error' in r:
            print('%-24s  skipped: %s' % (name, r['error']))
            rec['per_design'][name] = dict(skipped=r['error'])
            continue
        labels = r.get('labels') or {}
        row = {}
        for which, d in outs.items():
            got = one(r['netlist'], set(labels.get(which, ())))
            if got is None:
                row[which] = 'parse produced no cells'
                continue
            data, n, ht = got
            torch.save(data, os.path.join(d, '%s_netlist.pt' % name))
            row[which] = dict(nodes=n, trojan=ht, base=ht / n if n else 0.0)
        rec['per_design'][name] = row
        made += 1
        c, k = row.get('core', {}), row.get('cone', {})
        print('%-24s%9d%9d%9d%11.5f%11.5f'
              % (name, c.get('nodes', 0), c.get('trojan', 0),
                 k.get('trojan', 0), c.get('base', 0), k.get('base', 0)),
              flush=True)
        json.dump(rec, open(log, 'w'), indent=1, default=float)

    rec['designs'] = made
    json.dump(rec, open(log, 'w'), indent=1, default=float)
    print('\n%d designs -> %s and %s' % (made, outs['core'], outs['cone']))
    print('-> %s' % log)


if __name__ == '__main__':
    main()
