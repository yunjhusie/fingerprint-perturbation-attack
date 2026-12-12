# Rules fixed before the numbers

Every rule below was written down before the attack scores it governs were
computed, and each script applies it mechanically. They are collected here because
the code refers to them by name.

## R1. Which Trust-Hub designs are scored

The attack targets every design in GNN4HT's published 21-design Trust-Hub set.

- **Not scored (benchmark defects).** `s35932-T300` and `s38417-T300`: the Trojan
  is a ring oscillator that drives no logic, so logic-preserving synthesis deletes
  it and no Trojan cell is left to score. `s38584-T300`: in the original netlist the
  trigger drives `Tj_Trigger` while the payload reads `Trigger_out`, which nothing
  drives, so the Trojan cannot reach the circuit. All three stay in the training
  set; only their attacked netlists cannot be scored.
- **Scored but not trained on.** The four `EthernetMAC10GE` designs have
  102,060-node graphs, which make every training epoch minutes long, so the
  attack's detectors leave them out of training (the reproduction of GNN4HT
  trains on all 21). Detectors trained on the other
  seventeen designs score them (ROC AUC 0.94-0.98 on their original netlists).

This leaves 18 of the 21 designs scored.

## R2. Budget (the g-budget)

- **Larger hosts** (ISCAS-89, EthernetMAC10GE): at most one percent of the host's
  combinational cells. The search tries 0.25, 0.5, 0.75 and 1.0 of that cap, and
  the reported patch is the one actually used, not the cap.
- **Small hosts** (the seven 144-cell RS232 designs): one percent buys a single
  cell, so they are reported separately at five percent, and the three that resist
  were rerun at ten percent (14 cells). They are never pooled with the larger
  designs.

## R3. Three classes per scored design

With `A` the ROC AUC after the attack under the `core` label, and the drop measured
against the same detectors on the original netlist:

| class | condition |
|---|---|
| defeated | `A < 0.5` |
| substantially degraded | not defeated, and the ROC AUC drops by at least 0.20 or the AP lift drops by at least a factor of four |
| resists | otherwise |

"Effective" means defeated or substantially degraded.

## R4. TRIT-TC

Fixed before any TRIT-TC attack score:

- **Protocol.** Leave-one-host-out for both detectors: each TRIT-TC host carries
  several Trojan versions, and leaving out one design would keep its siblings in
  training.
- **Host gate.** A host enters the pool only if its one-percent g-budget is at
  least 18 cells, the smallest patch that sufficed on Trust-Hub
  (`s35932-T200`). This admits `s35932`, `s15850`, `c5315` and `c6288`, which
  cover both TRIT-TC circuit origins (ISCAS-89 and ISCAS-85).
- **Baseline gate.** A design enters the pool only if the five evaluation
  detectors reach ROC AUC at least 0.85 on its original netlist. The filter uses no
  attack number and keeps the designs the detector is already good at, so it
  cannot flatter the attack. It excludes seven `c6288` designs, on which the
  detector is at or below chance before anything is done.
- **Equivalence is a gate.** A design whose region cannot be proved equivalent is
  dropped, not repaired. One design (`s15850-T009`) was dropped this way, which is
  why the pool has 27 designs.
- **Verdict.** PASS requires at least 15 scored designs, at least two circuit
  origins, a pooled ROC AUC at most 0.50 with every evaluation seed below the
  original value, and a fall of the pooled AP lift by at least a factor of four.
  The run met all four (27 designs, two origins, 0.961 to 0.381, AP lift 273 to 20).

## R5. Seeds

Every detector is trained eight times, differing only in the random seed. Seeds
5-7 are the attacker's surrogates, which rank the candidate netlists. Seeds 0-4
are the evaluation detectors, which the attacker never sees; every reported score
is their mean. The two sets are asserted disjoint in the code.
