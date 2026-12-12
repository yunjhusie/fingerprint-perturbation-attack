# A Fingerprint Perturbation Attack on Learned Gate-Level Trojan Detectors

This is joint work by Tzu-Chi Huang, Yun-Chu Hsieh, and TingTing Hwang, and I am the
second author. The paper is being revised for resubmission. The PDF here is the
anonymized version prepared for double-blind review.

Paper, code, and result files for a study of learned hardware Trojan detectors on
gate-level netlists.

## Overview

Machine-learning detectors for gate-level hardware Trojans score well on the
Trust-Hub benchmark. Each Trust-Hub netlist, however, was built by synthesizing the
host circuit and the Trojan separately, so the two parts end up with different
cell-type mixes. The paper calls this difference a fingerprint. It shows that two
published detectors, GNN4HT and TrojanSAINT, largely rely on this fingerprint rather
than on the Trojan logic.

The paper then uses the fingerprint in an attack. Local re-synthesis takes the
Trojan plus at most one percent of the host cells and maps them again, leaving the
rest of the netlist as it was. Every attacked netlist is proved formally equivalent
to the original. On 11 Trust-Hub designs, the attack lowers GNN4HT's ROC AUC from
0.967 to 0.477, below chance.

## Results

### Attack on Two Detectors

ROC AUC before and after the attack, pooled over the listed number of designs.

| Detector | Benchmark | Designs | Original | Attacked |
|---|---|---|---|---|
| GNN4HT | Trust-Hub | 11 | 0.967 | 0.477 |
| GNN4HT | TRIT-TC | 27 | 0.961 | 0.381 |
| TrojanSAINT | Trust-Hub | 7 | 0.908 | 0.752 |
| TrojanSAINT | TRIT-TC | 27 | 0.940 | 0.825 |

GNN4HT's AP lift falls from 149x to 22x on Trust-Hub and from 273x to 20x on
TRIT-TC. TrojanSAINT's TPR at its own threshold falls from 0.70 to 0.42 on
Trust-Hub and from 0.81 to 0.45 on TRIT-TC.

On the same seven s-series Trust-Hub designs, GNN4HT falls from 0.967 to 0.497 while
TrojanSAINT falls from 0.908 to 0.752. The two attackers change the Trojan cells in
the same way: compound cells rise from 3.0% to 25.5 to 26.6% of them, close to the
host's 22.6%. The gap between the two results therefore comes from the detectors.

### GNN4HT on Trust-Hub, per Design

GNN4HT is trained leave-one-design-out, and the attack uses the one-percent budget.
Host % is the share of host cells that the attack changes. Each design is classed
with thresholds fixed in advance. It is defeated if its ROC AUC falls below 0.5, and
substantially degraded if its ROC AUC drops by at least 0.20 or its AP lift drops
by at least a factor of four. Otherwise it resists.

| Design | Trojan cells | Host % | ROC AUC original | ROC AUC attacked | AP lift | Class |
|---|---|---|---|---|---|---|
| s35932-T200 | 6 | 0.49 | 0.883 | 0.059 | 220x to 0.7x | defeated |
| s38584-T100 | 5 | 0.48 | 0.919 | 0.217 | 134x to 0.7x | defeated |
| s35932-T100 | 13 | 0.24 | 1.000 | 0.357 | 347x to 74x | defeated |
| s38417-T200 | 9 | 0.24 | 0.995 | 0.377 | 307x to 0.9x | defeated |
| EthMAC-T700 | 10 | 1.00 | 0.976 | 0.209 | 25x to 1.7x | defeated |
| EthMAC-T730 | 7 | 1.00 | 0.977 | 0.437 | 23x to 10x | defeated |
| EthMAC-T720 | 8 | 1.00 | 0.975 | 0.511 | 23x to 17x | degraded |
| EthMAC-T710 | 9 | 1.00 | 0.939 | 0.615 | 23x to 9.0x | degraded |
| s38584-T200 | 47 | 0.98 | 1.000 | 0.752 | 79x to 33x | degraded |
| s38417-T100 | 8 | 0.74 | 1.000 | 0.850 | 419x to 69x | degraded |
| s15850-T100 | 25 | 0.97 | 0.970 | 0.868 | 36x to 29x | resists |
| Pooled (11) | | 0.74 | 0.967 | 0.477 | 149x to 22x | |

Six designs are defeated and four are substantially degraded. s38417-T100 is
defeated at a 1.5% budget (ROC AUC 0.011, AP lift 0.8x). The result does not depend
on how Trojan cells are labeled after the attack: under the alternative cone
labeling, the pooled ROC AUC is 0.531, still at chance. The attacker also does not
need access to the evaluated detectors. Its surrogates' pick scores 0.477 on them,
and with direct queries the best of its top four candidates would reach only 0.460.

The seven RS232 hosts have only 144 cells, so one percent is a single cell. At a
five-percent budget, four of them are degraded and three resist, and even a
ten-percent budget (14 cells) does not defeat the three. Three other designs cannot
be scored. In s35932-T300 and s38417-T300, the Trojan is a ring oscillator that
drives no logic, so logic-preserving synthesis deletes it. In s38584-T300, the
trigger does not reach the payload. These are defects in the benchmark, not
failures of the attack.

### GNN4HT on TRIT-TC, per Host

GNN4HT is trained leave-one-family-out on TRIT-TC.

| Host | Origin | Designs | ROC AUC original | ROC AUC attacked | Class |
|---|---|---|---|---|---|
| s35932 | ISCAS-89 | 5 | 0.942 | 0.101 | defeated |
| c6288 | ISCAS-85 | 3 | 1.000 | 0.130 | defeated |
| s15850 | ISCAS-89 | 9 | 0.977 | 0.215 | defeated |
| c5315 | ISCAS-85 | 10 | 0.945 | 0.745 | resists |
| Pooled | | 27 | 0.961 | 0.381 | |

Three of the four hosts are defeated, and they cover both circuit origins.

### The Fingerprint

Cell-type shares of Trojan and host cells in the original netlists of fifteen
designs. The ratio is the Trojan share divided by the host share.

| Cell group | Trojan % | Host % | Ratio, original | Ratio, co-synthesized |
|---|---|---|---|---|
| MUX | 0.60 | 0.013 | 44.72 | 0.35 |
| OR | 3.22 | 0.95 | 3.38 | 0.73 |
| NOR | 7.54 | 13.78 | 0.55 | 1.51 |
| XOR | 1.01 | 3.05 | 0.33 | 2.28 |

All four groups reverse direction after co-synthesis, and the L1 distance between
the two distributions falls from 0.9124 to 0.5893, where the largest possible value
is 2. Co-synthesis does not change any function, so the difference comes from how
the netlists were mapped.

A classifier that sees only cell type, trained on designs built on other host
circuits, reaches ROC AUC 0.744 on a separate paired build of the benchmark. On
EthernetMAC10GE, a host family held out from training and from a different circuit
origin, it reaches 0.876. That design has only 13 Trojan cells among 102,060 cells,
a base rate of 0.0127%.

### Dependence on Cell Type

Detectors trained on one netlist version and tested on either, on the same fifteen
designs. AP lift is mean AP over mean base rate.

| Trained on | Tested on | GNN4HT AUC | GNN4HT AP lift | TrojanSAINT AUC | TrojanSAINT AP lift |
|---|---|---|---|---|---|
| original | original | 0.9780 | 23.44 | 0.8034 | 11.64 |
| original | co-synthesized | 0.7028 | 3.51 | 0.7576 | 6.33 |
| co-synthesized | co-synthesized | 0.8821 | 13.01 | 0.6795 | 3.24 |
| co-synthesized | original | 0.7939 | 7.52 | 0.7819 | 6.07 |

Splitting the 22 shared input features shows where the drop comes from. Trained on
original netlists and tested on co-synthesized ones, GNN4HT keeps an AP lift of 9.37
with its 4 structural features but only 1.40 with its 18 cell-type features.
TrojanSAINT's structural features alone still reach 8.09, so it loses a factor of
1.84 in AP lift, against 6.67 for GNN4HT. On original netlists, cell type by itself
accounts for 96.8% of GNN4HT's AP lift and 59% of TrojanSAINT's.

### Controls

The controls use the same construction and the same GNN4HT detectors as the attack.
On the seven s-series designs, re-mapping the same number of host cells far from
the Trojan, with the Trojan unchanged, leaves ROC AUC at 0.966. This compares with
0.967 on the original netlists and 0.497 under the attack, so an edit of the same
size elsewhere does not trip the detector. Re-mapping only the Trojan, with no host
cell changed, gives 0.741. The host cells re-mapped around the Trojan are what bring
these designs to chance. On two designs, re-mapping the Trojan alone already falls
below chance (0.402 on s35932-T100 and 0.443 on s38584-T100), and the attack lowers
them further, to 0.357 and 0.217.

Each attack region is proved equivalent before it is spliced back, and the splice
leaves every other cell unchanged, so the whole netlist is equivalent by
construction. An independent whole-netlist proof also completes for six of the
seven s-series designs.

### Timing and Cell Count

The benchmark libraries have area and function but no timing data, so logic depth
is measured instead. On all eighteen scored Trust-Hub designs, the longest path is
unchanged or shorter, and the worst single endpoint grows by 2 levels. On the 27
TRIT-TC designs, depth grows by one level on average and by at most four. When the
library has no compound cells, the attack can raise the cell count, by up to 1.24%
on TRIT-TC against 0.20% on Trust-Hub.

For defenders, structural features transfer across co-synthesis, and because the
edit is local, a comparison with a golden netlist still locates it.

## Method

### Benchmarks

On Trust-Hub (Salmani, Tehranipoor and Karri, ICCD 2013), the attack covers the 21
designs that GNN4HT published results for. These are seven RS232 UART designs, four
EthernetMAC10GE designs, s15850-T100, and three designs each on the ISCAS-89
circuits s35932, s38417, and s38584. TRIT-TC (Cruz, Huang, Mishra and Bhunia, DATE 2018) inserts
Trojans automatically into ISCAS-85 and ISCAS-89 hosts. Neither benchmark is
included in this repository.

### Co-Synthesis

Co-synthesis maps host and Trojan together into the host's own cell library with
Yosys 0.68 and its bundled ABC. This removes the fingerprint and keeps the logic.
Each co-synthesized netlist must pass four checks, each written so that it can
fail: port-name agreement, Trojan survival, connectivity, and formal equivalence.
For Trust-Hub, cell functions are taken from the Verilog cell models included with
the benchmark. TRIT-TC has no cell models, so each cell's function was checked by
proving it against a published netlist of the same circuit.

### Reproduced Detectors

GNN4HT is a graph isomorphism network that describes each cell with a
95-dimensional vector, including its cell type. With its published
hyper-parameters, 21 designs, and leave-one-design-out protocol, the reproduction
reaches TPR 0.8774 and TNR 0.9967, against the published 0.9428 and 0.9722, with a
ROC AUC of 0.9678.

TrojanSAINT is a GraphSAGE model trained with GraphSAINT sampling. On the seventeen
netlists its authors released, with their labels, feature scaling, and
leave-one-family-out protocol, the reproduction has a balanced accuracy of 0.8333
(the published value is 0.815). The released code uses Adam where the paper
states SGD, and adds batch normalization that the paper does not mention. The
reproduction follows the code.

In every later experiment, both detectors keep their own architectures, samplers,
thresholds, and protocols.

### Attack

The attack region is the Trojan plus a bounded patch of host cells, at most one
percent of the host. The region is re-mapped, proved equivalent, and spliced back at
the same boundary nets. For each design, the search builds up to 168 candidates
(4 x 7 x 3 x 2). It varies the budget level (0.25, 0.5, 0.75, or 1 times the
one-percent budget), the rule that selects host cells (seven rules), the ABC script
(no optimization, full logic optimization, or `dch`), and the allowed cells (every
cell type the host uses, or only its most frequent types).

Each detector is trained with eight seeds. Seeds 5 to 7 act as the attacker's
surrogates and choose the candidate they score lowest in ROC AUC. Seeds 0 to 4 never take
part in the search, and every reported score is their mean. Against TrojanSAINT, the
same search runs with TrojanSAINT surrogates under its own protocol.

The scored designs, budgets, result classes, seeds, and the set of TRIT-TC designs
were all decided before the corresponding experiments were run. They are
recorded in `docs/PREREGISTERED_RULES.md`, and `docs/METHODOLOGY.md` explains the
pipeline step by step.

## Files

- `paper/` contains the LaTeX source, the PDF (six pages plus one page of
  references), and the IEEE class file.
- `code/lib/` parses netlists into typed graphs, groups library cells into
  functional families, builds node features, and builds the co-synthesized
  netlists.
- `code/record/` measures the fingerprint and how much each detector depends on it.
- `code/detectors/` reproduces GNN4HT and TrojanSAINT, and runs GNN4HT on TRIT-TC.
- `code/attack/` implements local re-synthesis (`local_blend.py` and
  `blend_construction.py`), the search against each detector, and the pooled
  verdicts.
- `code/analysis/` runs the controls, the whole-netlist equivalence proofs, the
  logic-depth measurement, and the analysis of the gap between the two detectors.
- `code/checks/` checks the paper against the results, the PDF against the venue's
  format rules, and the co-synthesized builds.
- `results/` holds one JSON file per measurement, in five folders that follow the
  paper's sections. `results/README.md` describes each file, and `code/README.md`
  describes each script.
- `docs/` holds the methodology and the rules fixed in advance.
- `requirements.txt` lists the package versions used for every result.

## Usage

`code/checks/paper_numbers.py` re-derives every measured number in the paper from
`results/` and checks the sentence that contains it. It needs only Python and
NumPy, so no experiment has to be re-run.

```
pip install numpy
python code/checks/paper_numbers.py
```

The summary line should read `298 checks, 0 mismatches, 0 strings not found`. The
PDF can be rebuilt by running `pdflatex paper.tex` three times inside `paper/`.

Re-running the experiments needs the packages in `requirements.txt` (including
PyTorch 2.13 and PyTorch Geometric 2.6.1), the benchmark netlists, and Yosys 0.68,
either the `yowasp-yosys` package or a native build. The scripts expect the
benchmarks and Yosys outside this repository, with the paths set in
`code/lib/common.py`.

## Notes

The code still calls the attack "local blend", its working name before the paper
named it local re-synthesis.

## License

MIT. See `LICENSE`.
