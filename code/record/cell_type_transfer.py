"""Which Trojan signals survive a change of technology mapping, and which do not.

THIS IS THE PAPER'S MECHANISM, AND IT HAS TO BE MEASURED RATHER THAN ASSERTED.

The argument being made is a causal chain:

  1 the shipped netlists record that the Trojan was mapped separately from the
    host, and cell type reads that record;
  2 a published detector built on cell type plus local structure therefore
    scores high on those files;
  3 re-synthesizing in one pass destroys the record, so that detector collapses;
  4 analytic controllability and the cone built on it encode what makes a Trojan
    a Trojan -- a trigger that is almost never satisfied -- which is a property
    of the logic and not of the mapping, so it survives;
  5 hence the ordering of the two methods reverses.

Steps 1 and 3 are measured elsewhere. Step 4 is the one that has only been
asserted, and it is the one that makes the reversal a mechanism rather than a
coincidence. If controllability turns out to be just as mapping-dependent as cell
type, then this work's advantage on the re-synthesized netlists is luck and must
be reported as such.

THE TEST. Every feature block is run on both representations of the same
seventeen circuits, under the same protocol and the same learner, and what is
read off is the RATIO. A block whose cross-family average precision survives
re-synthesis is measuring the circuit. A block whose average precision collapses
was measuring the file.

Cone features are computed the same way in both cases -- rank by cc0+cc1, expand
the fan-in cone of the top roots -- so the block is genuinely the same construction
at both granularities, not two different things sharing a name.

OUTPUT  logs/cell_type_transfer.json
"""
import json
import os

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from common import EXP_DIR
from feature_columns import IDX

SEEDS = (1, 7, 42, 123)
TYPE9 = ['is_and','is_or','is_nand','is_nor','is_not','is_buf','is_xor',
         'is_xnor','is_dff']
DIST = ['min_from_PI', 'min_to_PO']


def family(name):
    return name.replace('_netlist', '').split('-')[0]


def matched():
    g = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
    return {f[:-len('_netlist.pt')] for f in os.listdir(g) if f.endswith('.pt')}


def load_vendor(keep):
    gdir = os.path.join(EXP_DIR, 'data/vendor_graphs')
    cdir = os.path.join(EXP_DIR, 'data/cone/vendor')
    out = []
    for f in sorted(os.listdir(gdir)):
        if not f.endswith('.pt'):
            continue
        name = f[:-len('_netlist.pt')]
        if name not in keep:
            continue
        g = torch.load(os.path.join(gdir, f), weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        cp = os.path.join(cdir, f[:-3] + '.npy')
        if not os.path.exists(cp):
            continue
        C = np.load(cp).astype(np.float64)
        if len(C) != len(y):
            continue
        X = g.x.numpy().astype(np.float64)
        nb = int(g.n_base)
        out.append(dict(name=name, family=family(name), y=y,
                        type=X[:, :nb - 4], degree=X[:, nb - 4:nb - 2],
                        dist=X[:, nb - 2:nb], scoap=X[:, nb:], cone=C))
    return out


def load_prim(keep):
    gdir = os.path.join(EXP_DIR, '../benchmark_resynth/graphs')
    sdir = os.path.join(EXP_DIR, 'data/scoap/original18')
    cdir = os.path.join(EXP_DIR, 'data/cone/original18')
    out = []
    for f in sorted(os.listdir(gdir)):
        if not f.endswith('.pt'):
            continue
        name = f[:-len('_netlist.pt')]
        if name not in keep:
            continue
        g = torch.load(os.path.join(gdir, f), weights_only=False)
        y = g.y.numpy().astype(int)
        if y.sum() == 0 or y.all():
            continue
        sp = os.path.join(sdir, f[:-3] + '.npy')
        cp = os.path.join(cdir, f[:-3] + '.npy')
        if not (os.path.exists(sp) and os.path.exists(cp)):
            continue
        X = g.x.numpy().astype(np.float64)
        e = g.edge_index_fw.numpy()
        n = len(y)
        ind = np.zeros(n); outd = np.zeros(n)
        for u, v in zip(e[0], e[1]):
            outd[u] += 1; ind[v] += 1
        out.append(dict(name=name, family=family(name), y=y,
                        type=X[:, [IDX[c] for c in TYPE9]],
                        degree=np.column_stack([ind, outd]),
                        dist=X[:, [IDX[c] for c in DIST]],
                        scoap=np.load(sp).astype(np.float64),
                        cone=np.load(cp).astype(np.float64)))
    return out


def run(ds, parts, seed):
    """-> (mean AP, mean ROC AUC, mean base rate) over the held-out designs.

    ROC AUC is carried alongside average precision because the two
    representations do not have the same Trojan density: re-synthesis expands
    the host more than the Trojan, so the base rate falls by about 1.9x. Average
    precision has the base rate as its floor, so part of any drop between the
    columns is arithmetic rather than a loss of information. ROC AUC is
    invariant to the base rate -- it depends only on the ordering of the scores
    -- so a block that collapses on AUC as well has genuinely stopped separating
    Trojan gates from host gates. Reporting only AP would leave the paper's
    central comparison open to exactly that objection.
    """
    for d in ds:
        d['X'] = np.concatenate([d[p] for p in parts], axis=1)
    aps, aucs, base = [], [], []
    for fam in sorted({d['family'] for d in ds}):
        tr = [d for d in ds if d['family'] != fam]
        if not tr:
            continue
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=.1, l2_regularization=1.,
            class_weight='balanced', random_state=seed)
        m.fit(np.concatenate([d['X'] for d in tr]),
              np.concatenate([d['y'] for d in tr]))
        for te in [d for d in ds if d['family'] == fam]:
            s = m.predict_proba(te['X'])[:, 1]
            aps.append(float(average_precision_score(te['y'], s)))
            aucs.append(float(roc_auc_score(te['y'], s)))
            base.append(float(te['y'].mean()))
    return float(np.mean(aps)), float(np.mean(aucs)), float(np.mean(base))


def main():
    keep = matched()
    V, P = load_vendor(keep), load_prim(keep)
    common = {d['name'] for d in V} & {d['name'] for d in P}
    V = [d for d in V if d['name'] in common]
    P = [d for d in P if d['name'] in common]
    print(f'mapping invariance over {len(common)} matched designs, '
          f'{len({d["family"] for d in V})} families')
    print('same circuits, same protocol, same learner; only the mapping differs\n')

    blocks = [
        ('cell type only', ['type'], 'records the mapping'),
        ('degree only', ['degree'], 'structural'),
        ('distance only', ['dist'], 'structural'),
        ("TrojanSAINT's set", ['type', 'degree', 'dist'], 'their inputs'),
        ('SCOAP only', ['scoap'], 'analytic, logic property'),
        ('cone only', ['cone'], 'analytic, logic property'),
        ('SCOAP + cone', ['scoap', 'cone'], 'what this work adds'),
        ('all of it', ['type', 'degree', 'dist', 'scoap', 'cone'], ''),
    ]
    out = {}
    print(f'  {"feature block":<22}{"vendor AP":>11}{"re-syn AP":>11}'
          f'{"surv AP":>9}{"vend AUC":>10}{"re-syn AUC":>12}{"surv AUC":>10}'
          f'   what it is')
    for bname, parts, note in blocks:
        rv = [run(V, parts, s) for s in SEEDS]
        rp = [run(P, parts, s) for s in SEEDS]
        v, vauc, vbase = (float(np.mean([r[i] for r in rv])) for i in range(3))
        p, pauc, pbase = (float(np.mean([r[i] for r in rp])) for i in range(3))
        ratio = p / v if v > 0 else float('nan')
        # AUC is centred on 0.5, so a bare ratio of two AUCs is not a survival
        # fraction. The comparable quantity is how much of the separation ABOVE
        # chance survives, (AUC - 0.5) after over (AUC - 0.5) before.
        auc_ratio = ((pauc - .5) / (vauc - .5)) if abs(vauc - .5) > 1e-9 \
            else float('nan')
        out[bname] = dict(vendor=v, resynth=p, survival=ratio,
                          vendor_auc=vauc, resynth_auc=pauc,
                          survival_auc_above_chance=auc_ratio,
                          vendor_base=vbase, resynth_base=pbase)
        print(f'  {bname:<22}{v:>11.4f}{p:>11.4f}{ratio:>8.2f}x'
              f'{vauc:>10.4f}{pauc:>12.4f}{auc_ratio:>9.2f}x   {note}',
              flush=True)
        json.dump(out, open(os.path.join(EXP_DIR,
                  'logs/cell_type_transfer.json'), 'w'), indent=1, default=float)

    print(f'\n  mean Trojan base rate: vendor {out["cell type only"]["vendor_base"]:.4f}, '
          f're-synthesized {out["cell type only"]["resynth_base"]:.4f} '
          f'({out["cell type only"]["vendor_base"] / out["cell type only"]["resynth_base"]:.2f}x)')
    print('  "surv AP" is re-synthesized AP divided by vendor-cell AP, and is')
    print('  therefore partly arithmetic: AP has the base rate as its floor.')
    print('  "surv AUC" divides the separation above chance and is invariant to')
    print('  the base rate, so it is the one that settles whether a block has')
    print('  stopped carrying information or is merely being scored on a')
    print('  sparser positive class.')
    t = out['cell type only']['survival']
    sc = out['SCOAP + cone']['survival']
    print(f'\n  cell type survives at {t:.2f}x; SCOAP+cone at {sc:.2f}x')
    print('\n-> logs/cell_type_transfer.json')


if __name__ == '__main__':
    main()
