"""Does the insertion fingerprint hold on a sixth family at a 0.0127% base rate?

WHY THIS IS THE RIGHT TEST FOR ETHERNET. The paper's central measurement pairs
each circuit's shipped netlist against its re-synthesized one, and needs both.
The four EthernetMAC10GE designs have no re-synthesized counterpart -- each
recovers 12 of its 13 Trojan cells and is rejected by the label-completeness
gate -- so they cannot enter the paired tables at all. The fingerprint claim does
not need them to. It is a claim about what the SHIPPED files contain, and it can
be tested on the shipped files alone.

So this asks one question: given only the cell-type one-hot, does a model trained
on other families rank Trojan gates above host gates in EthernetMAC10GE -- a
different circuit by a different group, 102,060 cells against at most 7,213 for
anything else, with 13 Trojan cells in it?

WHAT THIS IS NOT, SINCE AN EARLIER VERSION OF THIS DOCSTRING SAID IT WAS. It is
not a library whose cell names the model has never seen: 36 of Ethernet's 51
cell names also occur in the ISCAS-89 designs it trains on, which share its
naming convention, and four of the Trojan's five types are among them. Only
RS232 is a genuinely separate vocabulary (15 names, 6 shared). The point does
not depend on it either way, because the model is given the FUNCTIONAL grouping
and never sees a cell name: INVX0 and INVX1 reach it as one column.

Reported with and without those four designs, per family, so the effect of adding
them is visible rather than absorbed into an average.

OUTPUT  logs/held_out_family.json
"""
import json
import os

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from common import EXP_DIR

SEEDS = (1, 7, 42, 123)


def family(name):
    return name.replace('_netlist', '').split('-')[0]


def load():
    gdir = os.path.join(EXP_DIR, 'data/vendor_graphs')
    out = []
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
        # the type one-hot only: no degree, no distance, no connectivity at all
        out.append(dict(name=name, family=family(name), y=y, X=X[:, :nb - 4]))
    return out


def run(ds, seed):
    per = {}
    for fam in sorted({d['family'] for d in ds}):
        tr = [d for d in ds if d['family'] != fam]
        if not tr:
            continue
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, l2_regularization=1.0,
            class_weight='balanced', random_state=seed)
        m.fit(np.concatenate([d['X'] for d in tr]),
              np.concatenate([d['y'] for d in tr]))
        for te in [d for d in ds if d['family'] == fam]:
            s = m.predict_proba(te['X'])[:, 1]
            per[te['name']] = dict(ap=float(average_precision_score(te['y'], s)),
                                   auc=float(roc_auc_score(te['y'], s)),
                                   base=float(te['y'].mean()))
    return per


def summarise(per, sel):
    ap = float(np.mean([per[n]['ap'] for n in sel]))
    auc = float(np.mean([per[n]['auc'] for n in sel]))
    base = float(np.mean([per[n]['base'] for n in sel]))
    return ap, auc, base


def main():
    ds = load()
    names = [d['name'] for d in ds]
    eth = [n for n in names if n.startswith('EthernetMAC10GE')]
    rest = [n for n in names if n not in eth]
    print(f'{len(ds)} vendor-cell designs, '
          f'{len({d["family"] for d in ds})} host families')
    print('features: the cell-type one-hot only -- no degree, no distance, no '
          'connectivity\n')

    runs = [run(ds, s) for s in SEEDS]
    per = {n: {k: float(np.mean([r[n][k] for r in runs]))
               for k in ('ap', 'auc', 'base')} for n in names}

    print(f'  {"design":<26}{"nodes":>9}{"base":>9}{"AP":>9}{"ROC AUC":>10}')
    for d in ds:
        p = per[d['name']]
        print(f'  {d["name"]:<26}{len(d["y"]):>9}{p["base"]:>9.4f}'
              f'{p["ap"]:>9.4f}{p["auc"]:>10.4f}')

    a_all, u_all, b_all = summarise(per, names)
    a_r, u_r, b_r = summarise(per, rest)
    out = dict(per_design=per, n=len(ds))
    print(f'\n  {"set":<34}{"AP":>9}{"ROC AUC":>10}{"base":>9}')
    print(f'  {"all " + str(len(names)) + " designs":<34}{a_all:>9.4f}'
          f'{u_all:>10.4f}{b_all:>9.4f}')
    print(f'  {"the " + str(len(rest)) + " without Ethernet":<34}{a_r:>9.4f}'
          f'{u_r:>10.4f}{b_r:>9.4f}')
    out['all'] = dict(ap=a_all, auc=u_all, base=b_all, n=len(names))
    out['without_ethernet'] = dict(ap=a_r, auc=u_r, base=b_r, n=len(rest))
    if eth:
        a_e, u_e, b_e = summarise(per, eth)
        print(f'  {"the " + str(len(eth)) + " Ethernet, held out":<34}{a_e:>9.4f}'
              f'{u_e:>10.4f}{b_e:>9.4f}')
        out['ethernet'] = dict(ap=a_e, auc=u_e, base=b_e, n=len(eth))
        print(f'\n  Ethernet is a held-out sixth family, 102,060 cells at a base '
              f'rate of {b_e:.4%}.\n  Cell type alone reaches ROC AUC {u_e:.4f} '
              f'on it. Its cell NAMES overlap the\n  training set (36 of 51); '
              f'the model sees functional groups, not names.')

    p = os.path.join(EXP_DIR, 'logs/held_out_family.json')
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print(f'\n-> {p}')


if __name__ == '__main__':
    main()
