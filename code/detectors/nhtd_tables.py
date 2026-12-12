"""NHTD-GL's own per-netlist results, transcribed, so that any subset of their
corpus can be compared like for like.

WHY THIS FILE EXISTS. Their Table VIII reports one average per architecture over
all twenty-four netlists. This project's corpus does not contain all
twenty-four, and the affordable runs cover fewer still, so comparing a
reproduction on nine RS232 designs against an average taken over twenty-four --
which is what was being done -- compares two different things. Their Appendix G
gives the per-netlist counts for every architecture, so the correct comparison
is available: recompute THEIR average over exactly the designs the reproduction
evaluated.

SOURCE. Hasegawa, Yamashita, Hidano, Fukushima, Hashimoto and Togawa,
"Node-Wise Hardware Trojan Detection Based on Graph Learning", IEEE Trans.
Computers 74(3):749-761, 2025 (arXiv:2112.02213v2), Appendix G:

    Table XIII   the proposed method with GAT
    Table XIV    the proposed method with MPNN
    Table XV     the proposed method with GIN

Each row is (TN, FP, FN, TP), exactly as printed. Nothing is derived here that
their own table does not already contain, and self_check() below recomputes
their published averages from these counts as a transcription check: 0.921,
0.887 and 0.498 must come back out.

Names are normalized to this project's convention (their "wbconmax-T100" is
"wb_conmax-T100"). Used only to score a reproduction; never an input to one.
"""

# (TN, FP, FN, TP) per netlist, per architecture.
TABLES = {
    'GAT': {                                                  # Table XIII
        'RS232-T1000': (289, 0, 0, 13),
        'RS232-T1100': (292, 1, 0, 11),
        'RS232-T1200': (295, 1, 0, 10),
        'RS232-T1300': (290, 0, 0, 9),
        'RS232-T1400': (289, 1, 0, 12),
        'RS232-T1500': (291, 0, 0, 13),
        'RS232-T1600': (290, 0, 4, 9),
        's15850-T100': (2397, 0, 0, 27),
        's35932-T100': (5967, 0, 3, 12),
        's35932-T200': (5962, 0, 4, 11),
        's35932-T300': (5972, 3, 5, 21),
        's38417-T100': (5656, 0, 4, 8),
        's38417-T200': (5656, 0, 0, 15),
        's38417-T300': (5687, 1, 1, 14),
        's38584-T100': (7063, 0, 6, 3),
        's38584-T200': (7064, 0, 1, 82),
        's38584-T300': (7064, 0, 177, 554),
        'EthernetMAC10GE-T700': (102453, 0, 0, 13),
        'EthernetMAC10GE-T710': (102452, 0, 0, 13),
        'EthernetMAC10GE-T720': (102453, 0, 1, 12),
        'EthernetMAC10GE-T730': (102453, 0, 0, 13),
        'B19-T100': (63170, 0, 0, 83),
        'B19-T200': (63161, 9, 0, 83),
        'wb_conmax-T100': (23194, 0, 4, 11),
    },
    'MPNN': {                                                 # Table XIV
        'RS232-T1000': (289, 0, 0, 13),
        'RS232-T1100': (293, 0, 0, 11),
        'RS232-T1200': (296, 0, 1, 9),
        'RS232-T1300': (288, 2, 0, 9),
        'RS232-T1400': (288, 2, 0, 12),
        'RS232-T1500': (290, 1, 0, 13),
        'RS232-T1600': (290, 0, 3, 10),
        's15850-T100': (2387, 10, 2, 25),
        's35932-T100': (5967, 0, 3, 12),
        's35932-T200': (5961, 1, 2, 13),
        's35932-T300': (5973, 2, 9, 17),
        's38417-T100': (5656, 0, 6, 6),
        's38417-T200': (5656, 0, 1, 14),
        's38417-T300': (5687, 1, 4, 11),
        's38584-T100': (7063, 0, 3, 6),
        's38584-T200': (7060, 4, 0, 83),
        's38584-T300': (7044, 20, 21, 710),
        'EthernetMAC10GE-T700': (102453, 0, 0, 13),
        'EthernetMAC10GE-T710': (102452, 0, 1, 12),
        'EthernetMAC10GE-T720': (102453, 0, 1, 12),
        'EthernetMAC10GE-T730': (102453, 0, 6, 7),
        'B19-T100': (63170, 0, 0, 83),
        'B19-T200': (63170, 0, 0, 83),
        'wb_conmax-T100': (23180, 14, 5, 10),
    },
    'GIN': {                                                  # Table XV
        'RS232-T1000': (285, 4, 6, 7),
        'RS232-T1100': (289, 4, 6, 5),
        'RS232-T1200': (294, 2, 4, 6),
        'RS232-T1300': (287, 3, 9, 0),
        'RS232-T1400': (280, 10, 1, 11),
        'RS232-T1500': (289, 2, 7, 6),
        'RS232-T1600': (290, 0, 9, 4),
        's15850-T100': (2389, 8, 1, 26),
        's35932-T100': (5957, 10, 1, 14),
        's35932-T200': (5961, 1, 13, 2),
        's35932-T300': (5950, 25, 0, 26),
        's38417-T100': (5656, 0, 5, 7),
        's38417-T200': (5655, 1, 0, 15),
        's38417-T300': (5663, 25, 2, 13),
        's38584-T100': (7027, 36, 8, 1),
        's38584-T200': (7063, 1, 1, 82),
        's38584-T300': (7047, 17, 1, 730),
        'EthernetMAC10GE-T700': (102453, 0, 13, 0),
        'EthernetMAC10GE-T710': (102452, 0, 12, 1),
        'EthernetMAC10GE-T720': (102453, 0, 9, 4),
        'EthernetMAC10GE-T730': (102443, 10, 1, 12),
        'B19-T100': (62891, 279, 14, 69),
        'B19-T200': (60742, 2428, 1, 82),
        'wb_conmax-T100': (23194, 0, 14, 1),
    },
}

# Table VIII, their headline averages over all twenty-four netlists. Quoted only
# where a comparison really is over all twenty-four; self_check() verifies that
# TABLES reproduces them.
TABLE_VIII = {'GAT': dict(recall=0.890, precision=0.978, f1=0.921,
                          accuracy=0.998),
              'MPNN': dict(recall=0.865, precision=0.933, f1=0.887,
                           accuracy=0.998),
              'GIN': dict(recall=0.585, precision=0.616, f1=0.498,
                          accuracy=0.988)}

# Table VII, the parameters their grid search selected: mini-batches, layers,
# units.
TABLE_VII = {'GAT': dict(batches=20, layers=3, units=16),
             'MPNN': dict(batches=15, layers=2, units=32),
             'GIN': dict(batches=20, layers=2, units=16)}


def rates(counts):
    """Their own definitions, Appendix G."""
    tn, fp, fn, tp = counts
    rc = tp / (tp + fn) if tp + fn else 0.0
    pr = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn) if tp + tn + fp + fn else 0.0
    return dict(recall=rc, precision=pr, f1=f1, accuracy=acc)


def average(arch, designs=None):
    """Their average over exactly `designs`, which is what makes a comparison
    against a subset of their corpus a like-for-like one.

    Their Sec. VII-B states the aggregate is the mean of the per-netlist
    results -- "evaluate the average of the 24 classification results" -- so the
    mean is taken over designs, not over nodes.
    """
    tab = TABLES[arch]
    names = sorted(tab) if designs is None else [d for d in designs if d in tab]
    if not names:
        return None, []
    rows = [rates(tab[n]) for n in names]
    keys = ('recall', 'precision', 'f1', 'accuracy')
    return ({k: sum(r[k] for r in rows) / len(rows) for k in keys}, names)


def self_check(tol=0.001):
    """Recompute their Table VIII from the transcribed counts. A transcription
    error in Appendix G shows up here as a mismatch against the number they
    printed, so this runs before the tables are used for anything."""
    bad = []
    for arch, pub in TABLE_VIII.items():
        got, names = average(arch)
        if len(names) != 24:
            bad.append(f'{arch}: {len(names)} netlists transcribed, expected 24')
        for k, v in pub.items():
            if abs(got[k] - v) > tol:
                bad.append(f'{arch} {k}: recomputed {got[k]:.4f} against their '
                           f'printed {v:.4f}')
    return bad


if __name__ == '__main__':
    problems = self_check()
    for arch in TABLES:
        got, names = average(arch)
        print(f'{arch:<5} over {len(names)} netlists: '
              f'recall {got["recall"]:.3f} precision {got["precision"]:.3f} '
              f'F1 {got["f1"]:.3f} accuracy {got["accuracy"]:.3f}   '
              f'(their Table VIII: {TABLE_VIII[arch]["f1"]:.3f} F1)')
    print('\nself check:', 'PASS' if not problems else 'FAIL')
    for p in problems:
        print('  ', p)
