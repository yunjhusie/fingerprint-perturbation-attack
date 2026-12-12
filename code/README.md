# Code

The pipeline that produced the paper, grouped into one folder per stage. Each file
carries a header comment explaining what it does; this index gives the one-line role
and the paper section it supports.

The scripts share the modules in [`lib/`](lib/) and expect the Trust-Hub and TRIT-TC
gate-level netlists plus the Yosys and ABC synthesis tools as external inputs (see the
top-level README). They are organized here for reading; the result of every run is in
[`../results/`](../results/).

```
code/
  lib/         shared library: netlist parsing, graph construction, feature builders
  record/      Stage 1 - the compilation fingerprint and the detectors that read it
  detectors/   the two reproduced detectors
  attack/      Stage 2 - the attack (local re-synthesis) and its search
  analysis/    Stage 3 - controls, equivalence, and the two-detector mechanism
  checks/      the paper checked against results/, its format, and the co-synthesis build
```

## lib/ - shared library

| File | Role |
|------|------|
| [`common.py`](lib/common.py) | Shared paths and small helpers used across the pipeline. |
| [`progress.py`](lib/progress.py) | A progress line for the long leave-one-out runs, so a multi-hour fold loop reports where it is. |
| [`netlist_graph.py`](lib/netlist_graph.py) | Parses a gate-level netlist into a typed graph and groups library cells into functional families (NAND, NOR, compound AND-OR-INVERT, and so on). This grouping is the basis of the cell-type fingerprint. |
| [`feature_columns.py`](lib/feature_columns.py) | Feature-column bookkeeping shared by the reproductions. |
| [`node_features.py`](lib/node_features.py) | Builds the published node features (degrees, centralities) for the reproduced detectors. |
| [`graphsaint_sampler.py`](lib/graphsaint_sampler.py) | Random-walk graph sampler used by the TrojanSAINT reproduction. |
| [`cosynthesis_transfer.py`](lib/cosynthesis_transfer.py) | Feature loaders and detector runners for the cross-representation experiment; both detectors read the same shared feature space, so the comparison is like for like. |
| [`build_cosynthesis_graphs.py`](lib/build_cosynthesis_graphs.py), [`build_host_library_graphs.py`](lib/build_host_library_graphs.py) | Produce the co-synthesized graphs (whole-netlist re-synthesis into the host's own cell library), used to erase the compilation record and measure how much accuracy depends on it. |
| [`netlist_edit.py`](lib/netlist_edit.py) | Netlist parsing and splicing used when constructing attack variants. |
| [`label_recovery.py`](lib/label_recovery.py) | Recovers Trojan labels through a synthesis flow. |

## record/ - Stage 1: the fingerprint (paper Sec. III-C and III-E)

| File | Role |
|------|------|
| [`cell_type_fingerprint.py`](record/cell_type_fingerprint.py) | Measures the model-free cell-type fingerprint: the L1 distance between the Trojan and host cell-type distributions, original versus co-synthesized. Produces Table I. |
| [`cell_type_transfer.py`](record/cell_type_transfer.py) | Trains a cell-type-only classifier under leave-one-family-out and reports its transfer AUC (0.744). |
| [`held_out_family.py`](record/held_out_family.py) | Holds out a sixth host family from a different circuit origin (EthernetMAC10GE) and measures the same cell-type-only AUC (0.876). |
| [`cross_representation.py`](record/cross_representation.py) | The cross-representation (2x2) experiment and its ablations for both detectors. Produces Table II. |
| [`architecture_vs_input.py`](record/architecture_vs_input.py) | Asks whether the fingerprint belongs to one published architecture or to any model given inputs that carry cell type, by running the same feature blocks through an ordinary learner. |

## detectors/ - the reproduced detectors (paper Sec. III-D)

| File | Role |
|------|------|
| [`gnn4ht.py`](detectors/gnn4ht.py) | Reproduction of GNN4HT, a graph isomorphism network over a 95-dimensional node vector, at its published hyper-parameters and design set. |
| [`gnn4ht_published_tables.py`](detectors/gnn4ht_published_tables.py) | GNN4HT's published tables (design set and hyper-parameters), transcribed from the paper's page images, used to lock the reproduction to the correct configuration. |
| [`graph_encoding.py`](detectors/graph_encoding.py) | Shared gate-graph encoding helpers (functional gate vocabulary and Trojan-balanced batching) used by the GNN4HT reproduction. |
| [`nhtd_tables.py`](detectors/nhtd_tables.py) | Transcribed published per-netlist counts, used as a comparison baseline by the encoding helpers. |
| [`trojansaint.py`](detectors/trojansaint.py) | Reproduction of TrojanSAINT, a GraphSAGE model with GraphSAINT sampling, following the released code where it differs from the paper text. |
| [`trojansaint_released_data.py`](detectors/trojansaint_released_data.py) | Loads the seventeen netlists TrojanSAINT's authors released, with their own labels, so the reproduction can be scored on their data rather than on this project's parse. |
| [`trojansaint_released_features.py`](detectors/trojansaint_released_features.py) | Builds TrojanSAINT's node vector exactly as their released Parser.py builds it, including its fixed feature divisors. |
| [`trit_detector.py`](detectors/trit_detector.py) | GNN4HT on the TRIT-TC corpus under leave-one-host-out, the baseline the second benchmark's attack is measured against. |

## attack/ - Stage 2: the attack (paper Sec. IV, V-A to V-C)

The code calls the attack the *local blend*; the paper calls it local re-synthesis.

| File | Role |
|------|------|
| [`camouflage_baseline.py`](attack/camouflage_baseline.py) | The camouflage baseline: re-map only the Trojan, change no host cell. A control that isolates what the host patch buys. |
| [`local_blend.py`](attack/local_blend.py) | The core contribution. Re-synthesizes the Trojan together with a bounded patch of host cells, keeps the rest unchanged, proves the region equivalent, and splices it back at the same boundary nets. |
| [`blend_construction.py`](attack/blend_construction.py) | The budget-constrained construction primitives: which host cells the region grows into, how it is re-mapped, and how much of the library the mapper may use. |
| [`gnn4ht_scoring.py`](attack/gnn4ht_scoring.py) | GNN4HT feature construction and scoring for a freshly built variant, used by the search. |
| [`search_gnn4ht.py`](attack/search_gnn4ht.py) | Runs the search over the whole Trust-Hub corpus: up to 168 constructions per design, selected by an attacker surrogate and scored by disjoint evaluation detectors. |
| [`search_trojansaint.py`](attack/search_trojansaint.py) | The symmetric attack against TrojanSAINT: same search, but selected and scored with TrojanSAINT surrogates under TrojanSAINT's own protocol. |
| [`pool_and_verdict.py`](attack/pool_and_verdict.py) | Pools the per-design results and applies the pre-registered three-tier verdict (defeated / substantially degraded / resistant). |
| [`coverage_report.py`](attack/coverage_report.py) | Reports coverage: of the designs the detectors are trained on, how many are attacked, scored, and effective. |
| [`search_tritc.py`](attack/search_tritc.py) | The GNN4HT search on TRIT-TC under leave-one-host-out, with the host and baseline gates of [`docs/PREREGISTERED_RULES.md`](../docs/PREREGISTERED_RULES.md) (R4). |
| [`trit_blend.py`](attack/trit_blend.py) | The same local re-synthesis, rebound to the TRIT-TC corpus. Only the corpus bindings change, so the second benchmark tests the same construction. |

## analysis/ - Stage 3: controls, equivalence, mechanism (paper Sec. V-B, V-D, VII)

| File | Role |
|------|------|
| [`camouflage_controls.py`](analysis/camouflage_controls.py) | The camouflage and attribution controls on the main pool. |
| [`covariate_control.py`](analysis/covariate_control.py) | The covariate-shift control: a patch of the same size placed far from the Trojan, with the Trojan left unchanged. |
| [`host_patch_control.py`](analysis/host_patch_control.py) | The host-patch control used by the covariate-shift measurement. |
| [`equivalence.py`](analysis/equivalence.py) | The whole-netlist formal equivalence proofs for the selected variants. |
| [`structure_probe.py`](analysis/structure_probe.py) | Trains GNN4HT on the four structural features alone and scores the original Trust-Hub netlists; on `s15850-T100` it matches the full detector. |
| [`structure_probe_tritc.py`](analysis/structure_probe_tritc.py) | The same structure-only probe on the four TRIT-TC hosts. |
| [`logic_depth.py`](analysis/logic_depth.py) | Logic depth of the original and attacked netlists (the paper's stand-in for timing, which the benchmark libraries cannot support). |
| [`two_detector_gap.py`](analysis/two_detector_gap.py) | The model-free diagnostic behind the two-detector gap: shows that both attackers' selected blends make the same edit, so the difference is the detectors' reliance on the cell-type channel, not the blends. |

## checks/

| File | Role |
|------|------|
| [`paper_numbers.py`](checks/paper_numbers.py) | Re-derives every result in [`../paper/paper.tex`](../paper/paper.tex) from [`../results/`](../results/) and checks the sentence that carries it. Needs only NumPy. |
| [`submission_check.py`](checks/submission_check.py) | Verifies the built PDF against the venue's format rules (page budget, fonts, anonymity, and so on). |
| [`verify_host_library_build.py`](checks/verify_host_library_build.py) | Four gates on the host-library co-synthesis, each written so that it can fail: port-name agreement, Trojan survival, connectivity, and formal equivalence. |
