# Results

Every number in the paper is read from one of these files, and
[`../code/checks/paper_numbers.py`](../code/checks/paper_numbers.py) checks each one against the paper. The folders
follow the paper. A script writes its log under its own name (for example
`v12_pooled.json`); the `RESULT_FILES` table at the top of [`paper_numbers.py`](../code/checks/paper_numbers.py) maps
each of those names to the readable file here. The files are copies of the logs,
with one change: "co-synthesised" is spelled "co-synthesized" throughout.

Terms used below: an *original* netlist is the netlist as the benchmark releases
it; a *co-synthesized* netlist implements the same circuit with host and Trojan
mapped to cells together; `core` and `cone` are the two ways of labeling Trojan
cells after re-synthesis (Sec. III-E); *AP lift* is average precision divided by
the fraction of Trojan cells, so 1.0 is random.

## 01_fingerprint (Sec. III)

| File | Contents |
|------|----------|
| [`cell_type_distribution.json`](01_fingerprint/cell_type_distribution.json) | Trojan and host cell-type shares over fifteen Trust-Hub designs, original and co-synthesized, and their L1 distance (0.9124 to 0.5893). Table I. |
| [`cosynthesis_build_gates.json`](01_fingerprint/cosynthesis_build_gates.json) | The co-synthesized netlists, design by design, and the four gates each build must pass: port names match the cell models, the Trojan survives, the netlist stays connected, and the result is formally equivalent to the original. |
| [`cell_type_transfer_auc.json`](01_fingerprint/cell_type_transfer_auc.json) | A classifier that sees only cell type, trained on other host circuits (ROC AUC 0.744). It is measured on a separate paired build of the benchmark, not on the fifteen designs of Table I. |
| [`held_out_family_auc.json`](01_fingerprint/held_out_family_auc.json) | The same classifier on EthernetMAC10GE, a circuit from a different origin held out from training (ROC AUC 0.876). |
| [`cross_representation.json`](01_fingerprint/cross_representation.json) | Both detectors trained on one netlist version and tested on either, under both labels. Table II, upper block. |
| [`cross_representation_gnn4ht_core.json`](01_fingerprint/cross_representation_gnn4ht_core.json) | The GNN4HT run behind Table II, design by design, including the list of the fifteen designs. |
| [`cross_representation_{gnn4ht,trojansaint}_{structure_only,cell_type_only}.json`](01_fingerprint/) | The same runs with only the four structural features, or only the eighteen cell-type features. Table II, lower block. |
| [`compilation_scope_probe.json`](01_fingerprint/compilation_scope_probe.json) | A probe of whether heavier optimization, rather than co-synthesis, removes the fingerprint. Its own recorded verdict is that nothing should be claimed from it, and the paper claims nothing from it. |

## 02_reproductions (Sec. III-D)

| File | Contents |
|------|----------|
| [`gnn4ht.json`](02_reproductions/gnn4ht.json) | GNN4HT at its published hyper-parameters on its published 21 designs, leave-one-design-out: TPR 0.8774 and TNR 0.9967 against the published 0.9428 and 0.9722; ROC AUC 0.9678. |
| [`trojansaint.json`](02_reproductions/trojansaint.json) | TrojanSAINT on the seventeen netlists its authors released, with their labels and feature scaling, leave-one-family-out: balanced accuracy 0.8333 against the published 0.815. |

## 03_attack_gnn4ht (Sec. V-A and V-C)

| File | Contents |
|------|----------|
| [`trusthub_pooled.json`](03_attack_gnn4ht/trusthub_pooled.json) | The pooled result over the eleven larger Trust-Hub designs (ROC AUC 0.967 to 0.477, AP lift 149 to 22), the class of every scored design, and the coverage over GNN4HT's 21 designs (18 scored, 14 effective). Table III. |
| [`trusthub_main_search.json`](03_attack_gnn4ht/trusthub_main_search.json) | The candidate search on the seven ISCAS-89 (s-series) designs: the number of candidates built, the 40 the surrogates rank highest with their scores, and the evaluation scores of the top four. |
| [`ethernet_search_1.json`](03_attack_gnn4ht/ethernet_search_1.json), [`ethernet_search_2.json`](03_attack_gnn4ht/ethernet_search_2.json) | The same search on the four EthernetMAC10GE designs. |
| [`rs232_search.json`](03_attack_gnn4ht/rs232_search.json) | The seven 144-cell RS232 designs with a five-percent g-budget: four degraded, three resist. |
| [`rs232_ten_percent.json`](03_attack_gnn4ht/rs232_ten_percent.json) | The three resisting RS232 designs rerun with a ten-percent g-budget (14 cells); none is defeated. |
| [`s38417_higher_budget.json`](03_attack_gnn4ht/s38417_higher_budget.json) | `s38417-T100` at 1.5 percent: defeated (ROC AUC 0.011), against degraded at one percent. |
| [`tritc_pooled.json`](03_attack_gnn4ht/tritc_pooled.json) | GNN4HT on TRIT-TC, 27 designs (0.961 to 0.381, AP lift 273 to 20), per host. Tables IV and V. |

## 04_attack_trojansaint (Sec. V-B and V-C)

| File | Contents |
|------|----------|
| [`trusthub.json`](04_attack_trojansaint/trusthub.json) | TrojanSAINT on the seven s-series designs, attacked with its own surrogates: ROC AUC 0.908 to 0.752, TPR at its own threshold 0.70 to 0.42. Fig. 3 and Table IV. |
| [`trusthub_rs232.json`](04_attack_trojansaint/trusthub_rs232.json) | TrojanSAINT on the seven RS232 designs with a five-percent g-budget. |
| [`tritc.json`](04_attack_trojansaint/tritc.json) | TrojanSAINT on TRIT-TC, 27 designs: ROC AUC 0.940 to 0.825, TPR 0.81 to 0.45, AP lift 185 to 45. Table IV. |

## 05_controls_and_mechanism (Sec. V-B, V-D and VII)

| File | Contents |
|------|----------|
| [`two_detector_gap.json`](05_controls_and_mechanism/two_detector_gap.json) | What the netlists selected against each detector change in the Trojan cells: the share of compound cells (3.0% to 25.5-26.6%, host 22.6%), the cell-type L1 distance and the in-degree. The paper uses the compound-cell share. |
| [`structure_probe_trusthub.json`](05_controls_and_mechanism/structure_probe_trusthub.json) | A GNN4HT given only the four structural features, on the original Trust-Hub netlists. On `s15850-T100` it matches the full detector. |
| [`structure_probe_tritc.json`](05_controls_and_mechanism/structure_probe_tritc.json) | The same probe on the four TRIT-TC hosts: it matches the full detector on all four, and the attack still defeats three of them. |
| [`covariate_control.json`](05_controls_and_mechanism/covariate_control.json) | The same number of host cells re-mapped far from the Trojan, with the Trojan unchanged: ROC AUC 0.966, against 0.967 original and 0.497 under the attack. |
| [`camouflage_controls.json`](05_controls_and_mechanism/camouflage_controls.json) | The Trojan re-mapped alone, with no host cell changed: ROC AUC 0.741, against 0.497 under the attack. |
| [`equivalence_attacked_netlists.json`](05_controls_and_mechanism/equivalence_attacked_netlists.json) | An independent whole-netlist equivalence proof of each attacked netlist. It completes on six of the seven s-series designs; it returns no verdict on `s38584-T200` and the four Ethernet designs, and leaves one point unproved on three RS232 designs. Every region is proved before splicing, so all of them are equivalent by construction. |
| [`logic_depth_trusthub.json`](05_controls_and_mechanism/logic_depth_trusthub.json), [`logic_depth_tritc.json`](05_controls_and_mechanism/logic_depth_tritc.json) | Logic depth of the original and attacked netlists. On all eighteen Trust-Hub designs the longest path is unchanged or shorter; on TRIT-TC it grows by one level on average and at most four. |
