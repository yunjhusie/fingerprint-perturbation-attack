# Methodology

The pipeline in plain language, in the order the paper builds its argument. Each
step names the script that runs it (in [`../code/`](../code/)) and the file it writes (in
[`../results/`](../results/)). The rules that were fixed before the numbers are in
[`PREREGISTERED_RULES.md`](PREREGISTERED_RULES.md).

## Background

A gate-level netlist is a list of standard cells and the wires between them. A
learning-based Trojan detector gives every cell a score and flags the cells that
look like part of a Trojan. The question here is what these detectors actually
recognize on the Trust-Hub benchmark, and whether an attacker can exploit it.

## Step 1: the fingerprint, measured without a model (Sec. III-C)

In each Trust-Hub design, optimizing synthesis mapped the host to standard cells
and used the library's compound cells, such as AOI and OAI cells. The Trojan was
added afterwards and mapped on its own. The two sets of cells therefore use
different mixes of cell types.

[`record/cell_type_fingerprint.py`](../code/record/cell_type_fingerprint.py) groups the cell types by logic function and
compares the Trojan and host shares over fifteen designs. Their L1 distance is
0.9124 out of a maximum of 2 ([`01_fingerprint/cell_type_distribution.json`](../results/01_fingerprint/cell_type_distribution.json)).

The difference could have a functional cause, since Trojans contain comparators and
counters. Co-synthesis tests this. [`lib/build_host_library_graphs.py`](../code/lib/build_host_library_graphs.py) maps each
whole netlist, host and Trojan together, into a library of the host's own cell
types, and [`checks/verify_host_library_build.py`](../code/checks/verify_host_library_build.py) proves each of the fifteen results
equivalent to the original ([`01_fingerprint/cosynthesis_build_gates.json`](../results/01_fingerprint/cosynthesis_build_gates.json)). The function is
unchanged, yet the L1 distance falls to 0.5893 and four groups reverse direction.
The difference comes from the mapping.

A classifier given only cell type then finds Trojan cells in host circuits it has
never seen, at ROC AUC 0.744 ([`record/cell_type_transfer.py`](../code/record/cell_type_transfer.py)), and at 0.876 on
EthernetMAC10GE, a circuit from a different origin ([`record/held_out_family.py`](../code/record/held_out_family.py)).

## Step 2: reproduce two published detectors (Sec. III-D)

GNN4HT ([`detectors/gnn4ht.py`](../code/detectors/gnn4ht.py)) is reproduced with its published hyper-parameters,
design set and leave-one-design-out protocol. TrojanSAINT
([`detectors/trojansaint.py`](../code/detectors/trojansaint.py)) is reproduced on the seventeen netlists its authors
released, with their labels, feature scaling and leave-one-family-out protocol.
Where their code and their text differ, the code is followed. Both land close to
their published accuracy ([`02_reproductions/`](../results/02_reproductions/)).

## Step 3: how much of each detector rests on the fingerprint (Sec. III-E)

Both detectors are trained on one netlist version (original or co-synthesized) and
tested on either, with the same 22 input features per cell: 18 cell-type groups and
4 structural features ([`record/cross_representation.py`](../code/record/cross_representation.py)). After co-synthesis some
cells implement Trojan and host logic at once, so the Trojan cells are labeled two
ways: `cone` marks every cell in the fan-in cone of a Trojan output, and `core`
keeps only the cone cells that feed no host logic.

GNN4HT falls from an AP lift of 23.44 on original netlists to 3.51 on co-synthesized
ones. With cell type alone it reaches 22.69 on original netlists but only 1.40 on
co-synthesized ones, while the four structural features keep 9.37. TrojanSAINT relies
less on cell type and falls only from 11.64 to 6.33 ([`01_fingerprint/cross_representation*.json`](../results/01_fingerprint/)).

## Step 4: the attack (Sec. IV)

The attacker sits in the supply chain, holds the synthesized netlist, and must
return it with the Trojan inside. It cannot query the owner's detector, and a
golden-netlist comparison would report every changed cell.

Local re-synthesis ([`attack/local_blend.py`](../code/attack/local_blend.py), [`attack/blend_construction.py`](../code/attack/blend_construction.py))
re-maps only a small region of the netlist:

1. The region starts as the Trojan's combinational cells.
2. Neighboring host cells are added one at a time, by one of seven priority rules,
   until the g-budget (at most one percent of the host's combinational cells) is
   spent.
3. ABC maps the region to the host's own cell types, with one of three settings and
   one of two cell-type sets.
4. The new region is proved equivalent to the old one and spliced back at the same
   boundary nets, so the whole netlist is equivalent by construction.

This gives up to 168 candidate netlists per design. Three copies of the detector
trained with seeds 5-7 act as the attacker's surrogates and pick the candidate with
the lowest ROC AUC ([`attack/search_gnn4ht.py`](../code/attack/search_gnn4ht.py)).

## Step 5: attack results (Sec. V)

Five copies trained with seeds 0-4, never seen by the attacker, score the selected
netlist.

- **GNN4HT on Trust-Hub** ([`attack/coverage_report.py`](../code/attack/coverage_report.py),
  [`03_attack_gnn4ht/trusthub_pooled.json`](../results/03_attack_gnn4ht/trusthub_pooled.json)). Over the eleven larger designs the
  ROC AUC falls from 0.967 to 0.477; six designs are defeated and four
  substantially degraded. The seven 144-cell RS232 designs use a five-percent
  g-budget: four are degraded and three resist. In total the attack is effective on
  14 of the 18 scored designs.
- **TrojanSAINT on Trust-Hub** ([`attack/search_trojansaint.py`](../code/attack/search_trojansaint.py),
  [`04_attack_trojansaint/trusthub.json`](../results/04_attack_trojansaint/trusthub.json)). The search is repeated with TrojanSAINT
  surrogates. The ROC AUC falls from 0.908 to 0.752 on the seven s-series designs.
  Both attackers make the same change to the Trojan cells
  ([`analysis/two_detector_gap.py`](../code/analysis/two_detector_gap.py)), so the smaller drop comes from the detector,
  which relies less on cell type.
- **Both detectors on TRIT-TC** ([`attack/trit_blend.py`](../code/attack/trit_blend.py), [`attack/search_tritc.py`](../code/attack/search_tritc.py),
  [`03_attack_gnn4ht/tritc_pooled.json`](../results/03_attack_gnn4ht/tritc_pooled.json), [`04_attack_trojansaint/tritc.json`](../results/04_attack_trojansaint/tritc.json)). The
  same construction on a benchmark built by an automated insertion tool: GNN4HT
  falls from 0.961 to 0.381 over 27 designs, TrojanSAINT from 0.940 to 0.825.
- **Resisting hosts** ([`analysis/structure_probe.py`](../code/analysis/structure_probe.py),
  [`analysis/structure_probe_tritc.py`](../code/analysis/structure_probe_tritc.py)). On `s15850-T100`, a detector given only the
  four structural features matches the full detector, so cell type adds little
  there. On TRIT-TC this holds for all four hosts, and the attack still defeats
  three of them, so it does not predict resistance there.
- **Controls** ([`analysis/covariate_control.py`](../code/analysis/covariate_control.py), [`analysis/camouflage_controls.py`](../code/analysis/camouflage_controls.py),
  [`analysis/equivalence.py`](../code/analysis/equivalence.py)). The same number of host cells re-mapped far from the
  Trojan leaves the ROC AUC at 0.966, so an ordinary engineering change does not
  trip the detector. Re-mapping only the Trojan leaves it at 0.741, so the re-mapped
  host cells are what bring it to chance. An independent whole-netlist proof
  confirms the equivalence wherever the prover returns a verdict.

## Step 6: what the attack costs, and what a defender keeps (Sec. VI and VII)

The benchmark libraries hold no timing data, so [`analysis/logic_depth.py`](../code/analysis/logic_depth.py) measures
logic depth instead: on all eighteen Trust-Hub designs the longest path is
unchanged or shorter. When the library has no compound cells, as on TRIT-TC, the
attack can raise the cell count by up to 1.24 percent.

The change is small but local, so a comparison with a golden netlist locates it.
That comparison, supported by a detector that reads structure, is the defense the
paper recommends.

## Checking the paper

[`checks/paper_numbers.py`](../code/checks/paper_numbers.py) re-derives every number in the paper from [`../results/`](../results/)
and checks that the sentence carrying it is in [`paper/paper.tex`](../paper/paper.tex). Rows that read a
script check that the protocol the paper describes is the one the code implements.
