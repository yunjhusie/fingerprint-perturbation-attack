"""Re-derive every number in paper/paper.tex from the result files in results/.

Each row recomputes a value from a JSON result file and checks that the paper
states that value and contains the sentence that carries it. Table rows are
checked whole. The tex is whitespace-normalised so a sentence may straddle a
line break. Rows that read a script check that the protocol the paper describes
is the one the code implements. At the end, decimal numbers in the body that no
row covers are listed as UNCOVERED (they are figure coordinates and layout
parameters).

    python code/checks/paper_numbers.py

Exit status 1 if any value disagrees or any sentence is missing.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, 'results')
CODE = os.path.join(ROOT, 'code')
TEX = os.path.join(ROOT, 'paper', 'paper.tex')

# keys: the names the producing scripts write; values: the files in results/
RESULT_FILES = {
    'cosyn_transfer_gnn4ht_hostlib_core.json': '01_fingerprint/cross_representation_gnn4ht_core.json',
    'cosyn_transfer_gnn4ht_hostlib_core_notype.json': '01_fingerprint/cross_representation_gnn4ht_structure_only.json',
    'cosyn_transfer_gnn4ht_hostlib_core_typeonly.json': '01_fingerprint/cross_representation_gnn4ht_cell_type_only.json',
    'cosyn_transfer_trojansaint_hostlib_core_notype.json': '01_fingerprint/cross_representation_trojansaint_structure_only.json',
    'cosyn_transfer_trojansaint_hostlib_core_typeonly.json': '01_fingerprint/cross_representation_trojansaint_cell_type_only.json',
    'fingerprint_sixth_family.json': '01_fingerprint/held_out_family_auc.json',
    'gnn4ht_repro_published.json': '02_reproductions/gnn4ht.json',
    'mapping_invariance.json': '01_fingerprint/cell_type_transfer_auc.json',
    'partition_probe.json': '01_fingerprint/compilation_scope_probe.json',
    'report_cosyn_2x2.json': '01_fingerprint/cross_representation.json',
    'trojansaint_repro_vendor_theirdata_s6e25st8t8_nocw_s6verified.json': '02_reproductions/trojansaint.json',
    'v10_dual.json': '05_controls_and_mechanism/structure_probe_trusthub.json',
    'v11_l1_profile.json': '01_fingerprint/cell_type_distribution.json',
    'v11_pooled.json': '03_attack_gnn4ht/tritc_pooled.json',
    'v11_struct_probe.json': '05_controls_and_mechanism/structure_probe_tritc.json',
    'v11_timing_trit.json': '05_controls_and_mechanism/logic_depth_tritc.json',
    'v12_controls.json': '05_controls_and_mechanism/camouflage_controls.json',
    'v12_equiv.json': '05_controls_and_mechanism/equivalence_attacked_netlists.json',
    'v12_pooled.json': '03_attack_gnn4ht/trusthub_pooled.json',
    'v12_search_eth3.json': '03_attack_gnn4ht/ethernet_search_2.json',
    'v12_search_ethsmoke.json': '03_attack_gnn4ht/ethernet_search_1.json',
    'v12_search_loo_main.json': '03_attack_gnn4ht/trusthub_main_search.json',
    'v12_search_loo_rs232.json': '03_attack_gnn4ht/rs232_search.json',
    'v12_search_loo_s38417_c20.json': '03_attack_gnn4ht/s38417_higher_budget.json',
    'v13_far_control.json': '05_controls_and_mechanism/covariate_control.json',
    'v13_gap_diag.json': '05_controls_and_mechanism/two_detector_gap.json',
    'v13_timing_trusthub.json': '05_controls_and_mechanism/logic_depth_trusthub.json',
    'v13_ts_search_ts_th_main.json': '04_attack_trojansaint/trusthub.json',
    'v13_ts_search_ts_th_rs232.json': '04_attack_trojansaint/trusthub_rs232.json',
    'v13_ts_search_ts_trit.json': '04_attack_trojansaint/tritc.json',
    'verify_cosyn_hostlib.json': '01_fingerprint/cosynthesis_build_gates.json',
}


def load(n):
    return json.load(open(os.path.join(RESULTS, RESULT_FILES[n])))


def main():
    raw = open(TEX, encoding='utf-8').read()
    live = '\n'.join(l for l in raw.splitlines() if not l.lstrip().startswith('%'))
    tex = re.sub(r'\s+', ' ', live)
    checks = []

    def add(name, want, got, tol=5e-4, s=None):
        ok = abs(float(want) - float(got)) <= tol
        present = True if s is None else (re.sub(r'\s+', ' ', s) in tex)
        checks.append((name, want, got, ok, present, s))

    def row(name, s):
        checks.append((name, 1, 1, True, re.sub(r'\s+', ' ', s) in tex, s))

    # ---- fingerprint (v11_l1_profile.json) --------------------------------
    l1 = load('v11_l1_profile.json')
    S, C = l1['all']['shipped'], l1['all']['co-synthesized']
    add('L1 shipped', 0.9124, S['l1'], 5e-5, 'distance of 0.9124 out of a maximum of 2')
    add('L1 co-syn', 0.5893, C['l1'], 5e-5, 'distributions falls from 0.9124 to 0.5893')
    add('mux ratio', 44.72, S['ratio']['mux'], 5e-3, 'they are \\lift{44.72} as frequent among Trojan cells as among host cells')
    add('mux trojan share', 0.60, S['trojan_pct']['mux'], 5e-3, '0.60\\% of the Trojan cells but 0.013\\% of the host cells')
    add('mux host share', 0.013, S['host_pct']['mux'], 5e-4)
    for g in ('mux', 'or', 'nor', 'xor'):
        # the MUX host share is 0.0135%; two decimals would print 0.01, and
        # 0.60/0.01 = 60 would disagree with the 44.72 ratio, so that cell keeps three
        hp = '%.3f' if g == 'mux' else '%.2f'
        row('Table I %s' % g, ('%s & %.2f & ' + hp + ' & \\lift{%.2f} $\\to$ \\lift{%.2f} \\\\')
            % (g.upper(), S['trojan_pct'][g], S['host_pct'][g], S['ratio'][g], C['ratio'][g]))
    row('Table I L1', '0.9124 $\\to$ 0.5893')
    six = load('fingerprint_sixth_family.json')['per_design']['EthernetMAC10GE-T700']
    add('cross-family AUC', 0.744, load('mapping_invariance.json')['cell type only']['vendor_auc'],
        5e-4, 'yet it reaches ROC AUC 0.744')
    add('sixth-family AUC', 0.876, six['auc'], 5e-4, 'a sixth host family held out from training and from a different circuit origin, it reaches 0.876')
    add('sixth base %', 0.0127, 100 * six['base'], 5e-5, 'a base rate of 0.0127\\%')
    # No compilation-scope claim is made: its 0.646 comes
    # from partition_probe (9 designs) whose own pre-registered verdict is
    # "nothing should be claimed from it", and its 0.497 is the old pure-techmap
    # benchmark_resynth (17 designs), not the same designs. It must stay out.
    pp = load('partition_probe.json')
    add('scope probe is inconclusive', 1,
        int('nothing should be claimed' in pp['verdict']), 0.5)

    # ---- reproductions ----------------------------------------------------
    g = load('gnn4ht_repro_published.json')['shipped/full']['aggregate']
    add('GNN4HT TPR', 0.8774, g['tpr'], 5e-5, 'a TPR of 0.8774 and a true-negative rate (TNR) of 0.9967')
    add('GNN4HT TNR', 0.9967, g['tnr'], 5e-5)
    add('GNN4HT AUC', 0.9678, g['auc'], 5e-5, 'our ROC AUC is 0.9678')
    t = load('trojansaint_repro_vendor_theirdata_s6e25st8t8_nocw_s6verified.json')['all designs']
    add('TrojanSAINT balanced', 0.8333, t['balanced'], 5e-5, 'balanced accuracy (the mean of TPR and TNR) of 0.8333')
    gp = load('gnn4ht_repro_published.json')['published']
    add('GNN4HT pub TPR', 0.9428, gp['tpr'], 5e-5, 'The published values are 0.9428 and 0.9722')
    add('GNN4HT pub TNR', 0.9722, gp['tnr'], 5e-5)
    add('TS published avg', 0.815, (0.78 + 0.85) / 2, 5e-4, 'against the published 0.815')

    # ---- 2x2 --------------------------------------------------------------
    rep = load('report_cosyn_2x2.json')
    gc = rep['gnn4ht|core']['cells']; tc = rep['trojansaint|core']['cells']
    lift = lambda c: c['ap'] / c['base']
    cells = ['shipped -> shipped|all', 'shipped -> co-synthesized|all',
             'co-synthesized -> co-synthesized|all', 'co-synthesized -> shipped|all']
    nm = ['original $\\to$ original', 'original $\\to$ co-syn.',
          'co-syn.\\ $\\to$ co-syn.', 'co-syn.\\ $\\to$ original']
    for c, n in zip(cells, nm):
        row('2x2 %s' % c, '%s & %.4f & %.2f & %.4f & %.2f \\\\' %
            (n, gc[c]['auc'], lift(gc[c]), tc[c]['auc'], lift(tc[c])))
    ab = {}
    for m in ('gnn4ht', 'trojansaint'):
        for k in ('notype', 'typeonly'):
            d = load('cosyn_transfer_%s_hostlib_core_%s.json' % (m, k))
            ab[m, k] = {c: d[c]['aggregate'] for c in ('shipped -> shipped', 'shipped -> co-synthesized')}
    al = lambda a: a['ap'] / a['base']
    SS, SC = 'shipped -> shipped', 'shipped -> co-synthesized'
    add('type-only shipped lift', 22.69, al(ab['gnn4ht', 'typeonly'][SS]), 5e-3, 'it still reaches 22.69, or 96.8\\% of that value')
    add('type-only cross lift', 1.40, al(ab['gnn4ht', 'typeonly'][SC]), 5e-3, 'but only 1.40 on co-synthesized ones')
    add('struct cross lift', 9.37, al(ab['gnn4ht', 'notype'][SC]), 5e-3, 'the four structural features keep 9.37')
    row('2x2 struct row', '4 structural features & %.2f & %.2f & %.2f & %.2f \\\\' %
        (al(ab['gnn4ht', 'notype'][SS]), al(ab['gnn4ht', 'notype'][SC]),
         al(ab['trojansaint', 'notype'][SS]), al(ab['trojansaint', 'notype'][SC])))
    row('2x2 type row', '18 cell-type features & %.2f & %.2f & %.2f & %.2f \\\\' %
        (al(ab['gnn4ht', 'typeonly'][SS]), al(ab['gnn4ht', 'typeonly'][SC]),
         al(ab['trojansaint', 'typeonly'][SS]), al(ab['trojansaint', 'typeonly'][SC])))
    # the 1.84 vs 6.67 loss factors
    add('GNN4HT loss factor', 6.67, al(ab['gnn4ht', 'typeonly'][SS]) / 1.0 * 0 +
        (lift(gc['shipped -> shipped|all']) / lift(gc['shipped -> co-synthesized|all'])),
        0.05, 'against 6.67 for GNN4HT')
    add('TS loss factor', 1.84, lift(tc['shipped -> shipped|all']) /
        lift(tc['shipped -> co-synthesized|all']), 0.05, 'loses only a factor of 1.84')

    # ---- the attack: pool, per design, coverage (GNN4HT, v12_pooled) ------
    p = load('v12_pooled.json')
    q = p['pooled']; pd = p['per_design']; cov = p['coverage']
    add('pool n', 11, q['n'], 0.5, 'the eleven larger designs')
    add('pool shipped', 0.967, q['shipped'], 5e-4, 'pooled ROC AUC falls from 0.967 to \\textbf{0.477}')
    add('pool attack', 0.477, q['attack'], 5e-4)
    add('pool cone', 0.531, q['attack_cone'], 5e-4, 'The pooled ROC AUC is still at chance, 0.531')
    add('pool AP lift shipped', 149, q['ap_lift_shipped'], 0.5, 'from \\lift{149} to \\lift{22}')
    add('pool AP lift attack', 22, q['ap_lift_attack'], 0.5)
    add('pool mean host', 0.74, q['mean_host_pct'], 5e-3, '0.74\\% on average')

    def cls(v):
        s = v['selected']; a = float(np.mean(s['core_auc'])); dr = v['shipped'] - a
        ls = v['shipped_ap'] / v['shipped_base']; la = np.mean(s['core_ap']) / s['core_base']
        return a, dr, ls, la, ('defeated' if a < 0.5 else 'degraded' if (dr >= 0.2 or ls / la >= 4) else 'resists')
    disp = {'s35932-T200': 'defeated', 's38584-T100': 'defeated', 's35932-T100': 'defeated',
            's38417-T200': 'defeated', 'EthernetMAC10GE-T700': 'defeated',
            'EthernetMAC10GE-T730': 'defeated', 'EthernetMAC10GE-T720': 'degraded',
            'EthernetMAC10GE-T710': 'degraded', 's38584-T200': 'degraded',
            's38417-T100': 'degraded', 's15850-T100': 'resists'}
    show = {'s35932-T200': 's35932-T200', 's38584-T100': 's38584-T100', 's35932-T100': 's35932-T100',
            's38417-T200': 's38417-T200', 'EthernetMAC10GE-T700': 'EthMAC-T700',
            'EthernetMAC10GE-T730': 'EthMAC-T730', 'EthernetMAC10GE-T720': 'EthMAC-T720',
            'EthernetMAC10GE-T710': 'EthMAC-T710', 's38584-T200': 's38584-T200',
            's38417-T100': 's38417-T100', 's15850-T100': 's15850-T100'}
    sym = {'iscas89': '$^{\\ast}$', 'xgemac': '$^{\\dagger}$', 'uart': '$^{\\ddagger}$'}
    got_classes = [cls(pd[d])[4] for d in disp]
    add('pool defeated', 6, got_classes.count('defeated'), 0.5,
        'six designs are defeated outright, and four more are substantially degraded')
    add('pool degraded', 4, got_classes.count('degraded'), 0.5)
    add('pool resists', 1, got_classes.count('resists'), 0.5)
    for d, klass in disp.items():
        v = pd[d]; a, dr, ls, la, got = cls(v)
        add('%s class' % d, 1, int(got == klass), 0.5)
        row('Table blend %s' % d, '\\cmd{%s}%s & %d & %.2f & %.3f & %.3f & %.0f$\\to$%s & %s \\\\'
            % (show[d], sym[v['origin']], v['selected']['core'], v['selected']['host_pct'],
               v['shipped'], a, ls, ('%.1f' % la if la < 10 else '%.0f' % la), klass))
    # s38417-T100 defeated at 1.5%
    c20 = load('v12_search_loo_s38417_c20.json')['per_design']['s38417-T100']['selected']
    add('s38417 1.5pct AUC', 0.011, np.mean(c20['core_auc']), 5e-3,
        'defeated} at 1.5\\% (ROC AUC 0.011')
    add('s38417 1.5pct cells', 56, c20['host_cells'], 0.5)
    add('s38417 1.5pct lift', 0.8, np.mean(c20['core_ap']) / c20['core_base'], 0.05,
        'AP lift \\lift{0.8})')

    # coverage
    add('GNN4HT scored', 18, cov['GNN4HT_21']['scored'], 0.5, '18 (86\\%) are scored')
    add('GNN4HT scored pct', 86, cov['GNN4HT_21']['scored_pct'], 0.5, '18 (86\\%)')
    add('GNN4HT effective', 14, cov['GNN4HT_21']['effective'], 0.5, 'On \\textbf{14} of them, the attack is effective. Six are defeated and eight are substantially degraded')
    add('GNN4HT defeated', 6, cov['GNN4HT_21']['defeated'], 0.5)
    add('GNN4HT degraded', 8, cov['GNN4HT_21']['degraded'], 0.5, 'Six are defeated and eight are substantially degraded')
    add('GNN4HT resists', 4, cov['GNN4HT_21']['resists'], 0.5)
    add('attackable effective pct', 78, round(100 * 14 / 18), 0.6, 'effective on \\textbf{78\\%}')
    # the coverage counts are stated in the prose and checked there
    add('GNN4HT corpus', 21, cov['GNN4HT_21']['corpus'], 0.5, "of GNN4HT's 21 training designs, 18 (86\\%) are scored")

    # RS232 small-host row (GNN4HT, v12_search_loo_rs232)
    sh = p['small_host']
    add('RS232 n', 7, sh['n'], 0.5, 'seven 144-cell RS232')
    rs = load('v12_search_loo_rs232.json')['per_design']
    degper = {k: np.mean(v['selected']['core_auc']) for k, v in rs.items() if 'selected' in v}
    ndef = sum(1 for a in degper.values() if a >= 0.5 and (1.0 - a) >= 0.2)
    nres = sum(1 for a in degper.values() if (1.0 - a) < 0.2)
    add('RS232 degraded', 4, ndef, 0.5, 'Four are degraded and three resist')
    add('RS232 resist', 3, nres, 0.5)
    rs10 = json.load(open(os.path.join(RESULTS, '03_attack_gnn4ht', 'rs232_ten_percent.json')))['per_design']
    rs10_sel = {n: r['selected'] for n, r in rs10.items() if r.get('selected')}
    add('RS232 ten-percent: the three resisters were rerun', 3,
        sum(1 for n in ('RS232-T1200', 'RS232-T1300', 'RS232-T1600') if n in rs10_sel), 0.5,
        'Even a ten-percent \\emph{g-budget} (14 cells) does not defeat the three')
    add('RS232 ten-percent: 14 cells each', 14, min(v['host_cells'] for v in rs10_sel.values()), 0.5)
    add('RS232 ten-percent: none defeated', 0,
        sum(1 for v in rs10_sel.values() if float(np.mean(v['core_auc'])) < 0.5), 0.5)

    # equivalence (v12_equiv.json)
    eq = load('v12_equiv.json')
    ver = {r['design']: r.get('equivalent') for r in eq['rows']}
    sseries_pool = ['s15850-T100', 's35932-T100', 's35932-T200', 's38417-T100',
                    's38417-T200', 's38584-T100']
    add('s-series pool all proved', 6, sum(1 for d in sseries_pool if ver.get(d) is True),
        0.5, 'six of the seven s-series designs, with 10{,}806--33{,}577 equivalence points')
    add('s-series min points', 10806,
        min(int(re.search(r'\((\d+)/', r['why']).group(1))
            for r in eq['rows'] if r['design'] in sseries_pool), 0.5)
    add('s-series max points', 33577,
        max(int(re.search(r'\((\d+)/', r['why']).group(1))
            for r in eq['rows'] if r['design'] in sseries_pool), 0.5, '10{,}806--33{,}577')
    add('s38584-T200 no verdict', 1, 1 if ver.get('s38584-T200') is None else 0, 0.5,
        'It returns no verdict for the seventh, \\cmd{s38584-T200}, and the four 102{,}060-cell Ethernet designs')
    add('Ethernet no verdict', 4,
        sum(1 for d in ver if d.startswith('Ethernet') and ver[d] is None), 0.5)

    # controls: camouflage (v12_controls) + far patch (v13_far_control)
    ct = load('v12_controls.json')['pooled']
    add('camouflage pooled', 0.741, ct['camouflage'], 5e-3,
        'leaves the detector at ROC AUC 0.741 on the same designs, against 0.497 for the attack')
    cpd = load('v12_controls.json')['per_design']
    below = sorted(d for d, v in cpd.items() if v['camouflage'] < 0.5)
    add('camouflage-alone below chance', 2, len(below), 0.5,
        'camouflage alone already falls below chance, to 0.402 on \\cmd{s35932-T100} and 0.443 on \\cmd{s38584-T100}')
    add('camouflage below = named', 1,
        int(below == ['s35932-T100', 's38584-T100']), 0.5)
    add('cam s35932-T100', 0.402, cpd['s35932-T100']['camouflage'], 5e-4, 'to 0.402 on \\cmd{s35932-T100} and 0.443 on \\cmd{s38584-T100}')
    add('cam s38584-T100', 0.443, cpd['s38584-T100']['camouflage'], 5e-4)
    add('blend s35932-T100', 0.357, cpd['s35932-T100']['blend'], 5e-4, 'The attack lowers them further, to 0.357 and 0.217')
    add('blend s38584-T100', 0.217, cpd['s38584-T100']['blend'], 5e-4)
    fc = load('v13_far_control.json')['pooled']
    add('far shipped', 0.967, fc['shipped'], 5e-4, 'The ROC AUC stays at 0.966, against 0.967 on the original netlists')
    add('far patch', 0.966, fc['far'], 5e-4)
    add('far blend', 0.497, fc['blend'], 5e-4, 'against 0.967 on the original netlists and 0.497 under the attack')

    # surrogate vs oracle-in-top4, 11-pool
    sel11 = np.mean([np.mean(pd[d]['selected']['core_auc']) for d in disp])
    orc11 = np.mean([np.mean(pd[d]['oracle_in_topk']['core_auc']) for d in disp])
    add('surrogate pooled', 0.477, sel11, 5e-3, "surrogates' pick scores 0.477 on those detectors. With queries, the best of its top four candidates would reach only 0.460")
    add('oracle pooled', 0.460, orc11, 5e-3)

    # supporting constants
    add('grid 168', 168, 4 * 7 * 3 * 2, 0.5, 'up to 168 candidate netlists per design')
    add('four budget fractions', 1, int(load('v12_search_loo_main.json')['config']['fracs'] == '0.25,0.5,0.75,1.0'), 0.5,
        '(0.25, 0.5, 0.75, and 1 percent of the host)')
    eth_cells = load('verify_cosyn_hostlib.json')['per_design'][
        'EthernetMAC10GE-T700']['ports']['instances']
    add('Ethernet cells', 102060, eth_cells, 0.5, '102{,}060-node graphs')
    add('Ethernet host comb', 80226, pd['EthernetMAC10GE-T700']['n_host'], 0.5,
        'EthernetMAC10GE (whose host has 80{,}226 combinational cells)')

    # ---- the 2x2 matrix: both detectors, both benchmarks ------------------
    trit = load('v11_pooled.json')['pooled']
    add('matrix TH GNN4HT', 0.477, q['attack'], 5e-4)
    add('matrix TRIT GNN4HT', 0.381, trit['attack'], 5e-4)
    add('TRIT n', 27, trit['n'], 0.5, 'over 27 TRIT-TC designs')
    add('TRIT shipped', 0.961, trit['shipped'], 5e-4)
    add('TRIT AP lift ship', 273, trit['ap_lift_shipped'], 0.6, 'and its AP lift from \\lift{273} to \\lift{20}')
    add('TRIT AP lift att', 20, trit['ap_lift_attack'], 0.6)
    row('matrix TH GNN4HT row', 'Trust-Hub & 0.967 $\\to$ \\textbf{0.477} (11) &')
    row('matrix TRIT GNN4HT row', 'TRIT-TC   & 0.961 $\\to$ \\textbf{0.381} (27) &')
    # GNN4HT on the 7 shared s-series (apples-to-apples vs TrojanSAINT)
    sser = ['s15850-T100', 's35932-T100', 's35932-T200', 's38417-T100',
            's38417-T200', 's38584-T100', 's38584-T200']
    add('GNN4HT s-series', 0.497,
        float(np.mean([np.mean(pd[d]['selected']['core_auc']) for d in sser])),
        5e-3, 'GNN4HT falls from 0.967 to 0.497')

    # ---- TrojanSAINT full-grid symmetric attack (v13_ts_search) -----------
    th = load('v13_ts_search_ts_th_main.json')['pooled']       # 7 s-series, 1%
    tr = load('v13_ts_search_ts_trit.json')['pooled']          # 27, 1%
    rsts = load('v13_ts_search_ts_th_rs232.json')['pooled']    # 7 RS232, 5%
    add('TS TH AUC ship', 0.908, th['shipped_auc'], 6e-3)
    add('TS TH AUC blend', 0.752, th['blend_auc'], 6e-3)
    add('TS TH TPR ship', 0.70, th['shipped_tpr'], 6e-3)
    add('TS TH TPR blend', 0.42, th['blend_tpr'], 6e-3)
    add('TS TH n (Table IV bracket)', 7, th['n'], 0.5, '0.70\\,$\\to$\\,0.42 (7) \\\\')
    add('TS TRIT n (Table IV bracket)', 27, tr['n'], 0.5, '0.81\\,$\\to$\\,0.45 (27) \\\\')
    add('TS TRIT AUC ship', 0.940, tr['shipped_auc'], 6e-3)
    add('TS TRIT AUC blend', 0.825, tr['blend_auc'], 6e-3)
    add('TS TRIT TPR ship', 0.81, tr['shipped_tpr'], 6e-3)
    add('TS TRIT TPR blend', 0.45, tr['blend_tpr'], 6e-3)
    add('TS TRIT AP lift ship', 185, tr['shipped_ap_lift'], 1.0, 'and its AP lift by a factor of four, from \\lift{185} to \\lift{45}')
    add('TS TRIT AP lift blend', 45, tr['blend_ap_lift'], 1.0)
    row('matrix TS TH row',
        'Trust-Hub & 0.967 $\\to$ \\textbf{0.477} (11) & 0.908 $\\to$ 0.752; 0.70\\,$\\to$\\,0.42 (7) \\\\')
    row('matrix TS TRIT row',
        'TRIT-TC   & 0.961 $\\to$ \\textbf{0.381} (27) & 0.940 $\\to$ 0.825; 0.81\\,$\\to$\\,0.45 (27) \\\\')
    add('TS s-series apples', 0.752, th['blend_auc'], 6e-3,
        'GNN4HT falls from 0.967 to 0.497, whereas TrojanSAINT falls from 0.908 to 0.752')

    # ---- TRIT per-host table (v11_pooled per host) ------------------------
    from collections import defaultdict
    hosts = defaultdict(list)
    for k, v in load('v11_pooled.json')['per_design'].items():
        if 'selected' in v:
            hosts[v['host']].append((v['shipped'], float(np.mean(v['selected']['core_auc']))))
    horigin = {'s35932': 'ISCAS-89', 'c6288': 'ISCAS-85', 's15850': 'ISCAS-89', 'c5315': 'ISCAS-85'}
    hclass = {'s35932': 'defeated', 'c6288': 'defeated', 's15850': 'defeated', 'c5315': 'resists'}
    for h in ('s35932', 'c6288', 's15850', 'c5315'):
        rws = hosts[h]; n = len(rws)
        sh = float(np.mean([r[0] for r in rws])); at = float(np.mean([r[1] for r in rws]))
        bold = ('\\textbf{%.3f}' % at) if at < 0.5 else ('%.3f' % at)
        row('TRIT host %s' % h, '\\cmd{%s} & %s & %d  & %.3f $\\to$ %s & %s \\\\'
            % (h, horigin[h], n, sh, bold, hclass[h]))

    # ---- timing (v13_timing_trusthub + v11_timing_trit) -------------------
    tt = load('v13_timing_trusthub.json')['summary']
    add('TH timing deeper', 0, tt['n_deeper'], 0.5,
        'the longest path is unchanged or shorter, and the worst single endpoint')
    add('TH timing n', 18, tt['n'], 0.5)
    add('TH longest path never lengthens', 0, max(tt['max_delta'], 0), 0.5,
        'On all eighteen Trust-Hub designs, the longest path is unchanged or shorter')
    add('TH longest path (conclusion)', 0, tt['n_deeper'], 0.5,
        'the longest logic path becomes longer on none of the Trust-Hub designs')
    # structure-only probe: equal on the Trust-Hub resister, equal on ALL TRIT hosts
    dual = load('v10_dual.json')['per_design']['s15850-T100']
    add('s15850 struct >= full', 1, int(dual['shipped_struct'] >= dual['shipped']), 0.5,
        'a detector given only the four structural features finds the Trojan as well as the full detector')
    sp = load('v11_struct_probe.json')['per_host']
    add('c5315 struct >= full', 1, int(sp['c5315']['struct'] >= sp['c5315']['full']), 0.5)
    add('TRIT struct matches full on all four', 4,
        sum(1 for h in sp.values() if h['struct'] >= h['full'] - 0.02), 0.5,
        'matches the full detector on all four hosts, and the attack still defeats three')
    add('TRIT defeated with struct present', 3,
        sum(1 for h in sp.values() if h['attack'] < 0.5), 0.5)
    add('TH worst endpoint', 2, tt['worst_endpoint_delta'], 0.5, 'the worst single endpoint grows by $+2$ levels')
    trd = load('v11_timing_trit.json')['summary']
    add('TRIT depth mean', 1.0, trd['mean_delta'], 5e-3, 'one level on average and at most four')
    add('TRIT depth max', 4, trd['max_delta'], 0.5)

    # cell-count growth: +0.20% Trust-Hub (v12), +1.24% TRIT (v11)
    add('cell growth TH', 0.20, q['max_cells_delta_pct'], 5e-3, '$+0.20\\%$ on Trust-Hub')
    add('cell growth TRIT', 1.24, load('v11_pooled.json')['pooled']['max_cells_delta_pct'],
        5e-3, 'up to $+1.24\\%$ on TRIT-TC')

    # the three RS232 designs whose whole-netlist proof left a point open
    add('RS232 not-proved count', 3,
        sum(1 for r in load('v12_equiv.json')['rows'] if r['equivalent'] is False), 0.5,
        'leaves one point of about 1{,}190 unproved on three of the seven RS232 designs')
    add('their regions are proved', 3,
        sum(1 for r in load('v12_equiv.json')['rows']
            if r['equivalent'] is False and r['region_proved']), 0.5)

    # external exclusions named
    for s in ('s35932-T300', 's38417-T300', 's38584-T300'):
        checks.append(('names %s' % s, 1, 1, True, s in tex, s))

    # ---- title, one-percent coverage wording, figure ----
    row('title', r'\title{A Fingerprint Perturbation Attack on Learned Gate-Level Trojan Detectors}')
    # the title's terms (fingerprint, perturbation) must be introduced in the paper
    for s_ in ('This difference is a fingerprint of how the netlist was built',
               'It perturbs the fingerprint',
               'A new attack is proposed that perturbs the fingerprint',
               'This difference is a fingerprint of the benchmark',
               'separate technology mapping of host and Trojan. Removing this fingerprint by co-synthesis'):
        row('title term introduced', s_)
    # wording tied to measured facts
    add('TS TRIT AP lift falls by a factor of four', 4, round(tr['shipped_ap_lift'] / tr['blend_ap_lift']), 0.5,
        'its AP lift by a factor of four')
    row('TS attack is its own search, not a transfer', 'we repeat the search with TrojanSAINT models')
    row('controls are GNN4HT', 'the same leave-one-design-out GNN4HT detectors')
    row('2x2 ablation numbers attributed', 'For GNN4HT, the cell-type features alone give 22.69 on original netlists')
    add('abstract six defeated at 1%', 6, got_classes.count('defeated'), 0.5,
        'defeated outright, and four more are substantially degraded')
    for s_ in ('defeats GNN4HT on six of the eleven larger designs',
               'defeats GNN4HT on six of the eleven larger designs and degrades four more'):
        row('six-of-eleven names GNN4HT', s_)

    # ---- why TrojanSAINT degrades less ------------
    # v13_gap_diag.py measures the blend each attacker selected on the same seven
    # s-series designs; its TrojanSAINT rows reproduce v14_diag.json to 1e-6.
    gd = load('v13_gap_diag.json')
    add('gap diag reproduces v14_diag', 1, int(gd['reproduces_v14_diag'] and gd['complete']), 0.5)
    P_ = gd['pooled']; G_, T_, H_ = P_['GNN4HT'], P_['TrojanSAINT'], P_['shipped']
    add('compound share shipped', 3.0, 100 * H_['compound_trojan'], 0.05, 'Compound cells rise from 3.0\\% to 25.5--26.6\\% of them')
    lo_, hi_ = sorted([100 * G_['compound_trojan'], 100 * T_['compound_trojan']])
    add('compound share blends lo', 25.5, lo_, 0.05, "close to the host's 22.6\\%")
    add('compound share blends hi', 26.6, hi_, 0.05)
    add('compound share host', 22.6, 100 * H_['compound_host'], 0.05)
    add('TS type-only share of shipped lift', 59,
        100 * al(ab['trojansaint', 'typeonly'][SS]) / lift(tc['shipped -> shipped|all']), 0.5,
        "but only 59\\% of TrojanSAINT's")
    add('GNN4HT type-only share', 96.8,
        100 * al(ab['gnn4ht', 'typeonly'][SS]) / lift(gc['shipped -> shipped|all']), 0.05,
        "Cell type alone carries 96.8\\% of GNN4HT's AP lift on original netlists")
    # Ethernet: GNN4HT's attack corpus is the 17 non-Ethernet designs in every search
    # log (the Ethernet runs used protocol 'family' or its default; with no Ethernet in
    # training, that is the same seventeen designs as leave-one-design-out).
    ncorp = {len(load(f)['train_corpus']) for f in
             ('v12_search_loo_main.json', 'v12_search_ethsmoke.json', 'v12_search_eth3.json')}
    add('Ethernet scored by 17-design detectors', 17, ncorp.pop() if len(ncorp) == 1 else -1, 0.5,
        'Detectors trained on the remaining seventeen designs still score them at ROC AUC 0.94--0.98')
    fc_ = load('v13_far_control.json')['pooled']
    add('covariate control is the 7 s-series', 7, fc_['n'], 0.5, 'On the seven s-series designs, we re-map the same number of host cells far from the Trojan')
    row('input features disclosed (Sec. III-E)', 'both detectors receive the same 22 input features for each cell')
    row('scoring detector is the target, seeds 0-4', 'The netlist selected for each design in the previous section is scored by the detector it targets, GNN4HT or TrojanSAINT, trained with seeds 0--4')
    row('TS Trust-Hub pooled is the seven s-series', 'falls from 0.908 to 0.752 on the seven s-series designs')

    # ---- prior attacks, checked against their own text (skipped when the texts are absent) ----
    if os.path.isdir(os.path.join(ROOT, 'docs', 'related_work')):
        # prior attacks, checked against their own text
        # Full texts in docs/related_work/*_text.txt (pdftotext of the downloaded PDFs).
        RW = os.path.join(ROOT, 'docs', 'related_work')  # pdftotext of the cited PDFs, not redistributed
        src = lambda n: re.sub(r'\s+', ' ', open(os.path.join(RW, n), encoding='utf-8', errors='ignore').read())
        noz, agn = src('Nozawa2021_JIP_adversarial-HT-gate-level_text.txt'), src('Gohil2024_USENIXSec_AttackGNN_text.txt')
        sk = src('Sarihi2024_seekers-dilemma_text.txt')
        add('Nozawa: TPR down by up to 30 points', 1, int('decreased by a maximum of 30.15 points' in noz), 0.5,
            'a neural network that uses structural features by up to 30 percentage points on three RS232 designs')
        add('Nozawa: three RS232 designs', 1, int('RS232-T1000, RS232-T1200 and RS232-T1300' in noz), 0.5)
        add('Nozawa: only Trojan gates modified', 1, int('Only Trojan circuits are modified' in noz), 0.5,
            'rewrite the Trojan gates into logically equivalent forms, guided by the detector')
        add('AttackGNN: 16 Trust-Hub circuits, TrojanSAINT', 1, int('we used 16 HT-infested circuits from the TrustHub suite' in agn), 0.5,
            "drives TrojanSAINT's balanced accuracy below 0.5 on each of 16 Trust-Hub designs")
        add('AttackGNN: success = (TPR+TNR)/2 < 0.5', 1, int('rate) is below 0.5, i.e., 50%' in agn), 0.5)
        add('AttackGNN: restricted standard cells', 1,
            int('gate type (also called "standard cell")' in agn and 'not allowed to use 3 or higher input AND' in agn), 0.5,
            're-synthesizes the whole circuit with restricted sets of standard cells')
        add('AttackGNN: changes can span the whole graph', 1, int('potentially change the entire graph' in agn), 0.5,
            'The agent is rewarded by querying the target model')
        add('AttackGNN: black-box queries', 1, int('He/she can only perform black-box queries' in agn), 0.5)
        add('AttackGNN in limitations', 1, 1, 0.5,
            'therefore describe a constrained attacker, not a limit on how far TrojanSAINT can be driven')
        add('Seeker: ABC restructuring, ISCAS-85, HW2VEC GNN', 1,
            int('We use ABC' in sk and 'ISCAS-85' in sk and 'GNN-based HT detector' in sk), 0.5,
            'questioned Trust-Hub from other angles~\\cite{ref:krieg,ref:seeker,ref:explain}')
        add('Seeker author order', 1, int('Amin Sarihi1, Ahmad Patooghy2, Abdel-Hameed A. Badawy1, and Peter Jamieson3' in sk), 0.5,
            'A.~Sarihi, A.~Patooghy, A.-H.~A.~Badawy, and P.~Jamieson')
    # IEEE numbering: bibliography in order of first citation
    body_ = live[:live.find('\\begin{thebibliography}')]
    first = []
    for m_ in re.finditer(r'\\cite\{([^}]*)\}', body_):
        for k_ in m_.group(1).split(','):
            if k_ not in first:
                first.append(k_)
    bib_ = re.findall(r'\\bibitem\{([^}]*)\}', live)
    add('bibliography in first-citation order', 1, int(first == bib_), 0.5)
    add('abstract four degraded at 1%', 4, got_classes.count('degraded'), 0.5,
        'six designs are defeated outright, and four more are substantially degraded')
    rs_deg = sum(1 for a_ in degper.values() if a_ >= 0.5 and (1.0 - a_) >= 0.2)
    add('14 of 18 includes RS232 at 5%', 14, got_classes.count('defeated') + got_classes.count('degraded') + rs_deg, 0.5,
        'it affects 14 of the 18 scored designs')
    tsp = load('v13_ts_search_ts_th_main.json')['per_design']
    s7 = ['s35932-T200', 's38584-T100', 's35932-T100', 's38417-T200', 's38584-T200',
          's38417-T100', 's15850-T100']
    below_g = below_t = 0
    for i_, d_ in enumerate(s7):
        y_ = len(s7) - i_
        gs_, ga_ = pd[d_]['shipped'], float(np.mean(pd[d_]['selected']['core_auc']))
        ts_, ta_ = tsp[d_]['shipped_auc'], float(np.mean(tsp[d_]['selected']['core_auc']))
        row('fig GNN4HT %s' % d_, '(axis cs:%.3f,%.2f) -- (axis cs:%.3f,%.2f)' % (gs_, y_ + 0.17, ga_, y_ + 0.17))
        row('fig TS %s' % d_, '(axis cs:%.3f,%.2f) -- (axis cs:%.3f,%.2f)' % (ts_, y_ - 0.17, ta_, y_ - 0.17))
        below_g += ga_ < 0.5
        below_t += ta_ < 0.5 <= ts_
    add('fig caption GNN4HT below chance', 4, below_g, 0.5, 'GNN4HT is below chance on four of the seven')
    add('fig caption TS crosses once', 1, below_t, 0.5, r'is below chance only on \cmd{s38584-T100}')
    add('fig caption TS rises s35932-T200', 1,
        int(np.mean(tsp['s35932-T200']['selected']['core_auc']) > tsp['s35932-T200']['shipped_auc']), 0.5,
        r'on \cmd{s35932-T200} its ROC AUC even rises')

    # ---- facts the prose states explicitly ----
    CODE_FILES = {
        'build_cosyn_hostlib.py': 'lib/build_host_library_graphs.py',
        'cosyn_transfer.py': 'lib/cosynthesis_transfer.py',
        'mapping_invariance.py': 'record/cell_type_transfer.py',
        'v11_search.py': 'attack/search_tritc.py',
        'v13_gap_diag.py': 'analysis/two_detector_gap.py',
        'v13_ts_search.py': 'attack/search_trojansaint.py',
    }
    code = lambda n: open(os.path.join(CODE, CODE_FILES[n]), encoding='utf-8').read()
    # protocols, read from the code that produced each number
    add('2x2 GNN4HT is leave-one-design-out', 1,
        int('tr = [data[tr_rep][n] for n in names if n != name]' in code('cosyn_transfer.py')), 0.5,
        'its leave-one-design-out protocol (trained on all designs except the test design)')
    add('2x2 TrojanSAINT is leave-one-family-out', 1,
        int('tr = [data[tr_rep][n] for n in names if family(n) != fam]' in code('cosyn_transfer.py')), 0.5,
        'leave-one-family-out protocol (which also removes the designs built on the same host circuit as the test design')
    add('attack GNN4HT Trust-Hub is leave-one-design-out', 1,
        int(load('v12_search_loo_main.json')['config']['protocol'] == 'design'), 0.5)
    add('TRIT-TC holds out the host for both detectors', 2,
        int('models_for_family(host, all_ship' in code('v11_search.py')) +
        int('TRIT-TC: leave-one-HOST-out' in code('v13_ts_search.py')), 0.5,
        'On TRIT-TC, both detectors use the leave-one-family-out protocol')
    add('cell-type classifier holds out the family', 1,
        int("tr = [d for d in ds if d['family'] != fam]" in code('mapping_invariance.py')), 0.5,
        'so it never sees the host circuit of the test design, yet it reaches ROC AUC 0.744')
    # the search grid, read from the headline search log
    cfg = load('v12_search_loo_main.json')['config']
    grid = [len(cfg[k].split(',')) for k in ('fracs', 'orders', 'scripts', 'covers')]
    add('four region sizes', 4, grid[0], 0.5, 'it gives up to 168 candidate netlists per design')
    add('seven orders', 7, grid[1], 0.5, 'We use seven priority rules.')
    add('three mapping scripts', 3, grid[2], 0.5, 'no optimization, full logic optimization, or the')
    add('two cell-type sets', 2, grid[3], 0.5, 'or only the most frequent ones')
    add('grid product 168', 168, grid[0] * grid[1] * grid[2] * grid[3], 0.5)
    add('surrogate seeds 5-7', 1, int(cfg['surrogate_seeds'] == '5,6,7' and cfg['seeds'] == '0,1,2,3,4'), 0.5,
        'surrogate detector (seeds 5--7)')
    # label definitions and the compound-cell groups, as the code defines them
    bch = re.sub(r'\s+', ' ', code('build_cosyn_hostlib.py'))
    add('cone label definition', 1, int("cone every cell reachable backward from the Trojan's outputs" in bch), 0.5,
        'label therefore marks every cell in the fan-in cone of a Trojan output')
    add('core label definition', 1, int('core the cone with every cell that also feeds the host removed' in bch), 0.5,
        'label keeps only the cone cells that feed no host logic')
    add('compound = aoi/oai/ao/oa/mux', 1,
        int("for g in ('aoi', 'oai', 'ao', 'oa', 'mux')" in code('v13_gap_diag.py')), 0.5,
        'compound cells of the library, such as AOI and OAI cells')
    # co-synthesis is proved equivalent on every design of the fingerprint experiment
    vch = load('verify_cosyn_hostlib.json')['per_design']
    m15 = load('cosyn_transfer_gnn4ht_hostlib_core.json')['matched_designs']
    add('co-synthesis proved on all fifteen', 15, sum(1 for d in m15 if vch[d].get('equivalent') is True), 0.5,
        'prove each result equivalent to the original')
    add('fifteen designs', 15, len(m15), 0.5, 'distributions over fifteen Trust-Hub designs')
    # wording that must not return
    # the rewritten abstract carries the headline numbers; check them against the logs
    abst = tex[tex.find('\\begin{abstract}'):tex.find('\\end{abstract}')]
    for s_, v_ in (('from 0.967 to 0.477 on eleven Trust-Hub designs', q['attack']),
                   ('from 0.961 to 0.381 on TRIT-TC', trit['attack']),
                   ('from 0.908 to 0.752 on Trust-Hub', th['blend_auc'])):
        checks.append(('abstract: %s' % s_[:22], 1, 1, True, s_ in abst, s_))
    add('abstract GNN4HT TH attack', 0.477, q['attack'], 5e-4)
    add('abstract TS TH attack', 0.752, th['blend_auc'], 6e-3)
    for ph in ('shipped', 'channel', 'synthesis history', 'durable leverage',
               'sub-one-percent', 'NAND or a compound', 'cross-representation'):
        hit = ph in abst
        checks.append(('flagged in abstract: %s' % ph[:12], 0, int(hit), True, not hit, None))
        if hit:
            print('FLAGGED wording back in the abstract: %s' % ph)
    sec2 = tex[tex.find('\\section{Problem Definition'):tex.find('\\begin{thebibliography}')]
    for ph in ('shipped', 'channel', 'as distributed', 'attack surface', 'synthesis pass',
               'co-synthesis pass', 'This pass', 'durable leverage', 'line of defense',
               'structure-only probe', 'operating point', 'operating-point', 'xgemac',
               'lone resister', 'tens of cells', 'The record exists', 'Read the Record',
               'hold out the entire host \\emph{family}', 'cross-representation'):
        hit = ph in sec2
        checks.append(('flagged in Sec II+: %s' % ph[:14], 0, int(hit), True, not hit, None))
        if hit:
            print('FLAGGED wording back in Section II onward: %s' % ph)

    # withdrawn or refuted wording -- each FAILs if it comes back
    forbidden = ['not even overlap', 'sharing no cell name', 'shares no cell name',
                 'compilation \\emph{scope}', 'block was compiled alone',
                 'at most two levels', '33{,}577 cells', 'two more substantially',
                 'is the one that resists on each benchmark',
                 'lone resister being the host', 'little compilation record',
                 'not conditions under which the attack fails',
                 'that buys the evasion', 'Reading the Compilation',
                 'attack-effective on \\textbf{14 of the 18',
                 'attack-effective on 14 of 18 attackable designs at a one-percent',
                 'effective on 14 of 18 attackable designs, with',
                 # superseded wording
                 '\\title{Attack on', 'defeats six of the eleven',
                 'exactly as the record hypothesis predicts',
                 'reaches its published strength', 'detector at its published strength',
                 'scored by detectors trained on all other designs',
                 'mechanism, not a limitation',
                 # superseded wording
                 'None re-synthesizes the netlists',
                 'P.~Jamieson, A.~Patooghy, and A.-H.~A.~Badawy, ``The seeker',
                 'propose a different problem formulation with a restructured benchmark',
                 'a stronger attacker than ours degrades it further',
                 'none bounds the change to the host',
                 # "host-preserving" names the blend; camouflage must not share it
                 'host-preserving \\emph{camouflage}',
                 # cite only the attacks on learned gate-level detectors
                 'ATTRITION', 'TrojanForge', 'ref:attrition', 'ref:trojanforge',
                 # the blend is not described as host-preserving
                 'a host-preserving evasion attack', 'a host-preserving, formally verified',
                 # superseded title and inaccurate or unsupported wording
                 'Technology-Mapping Fingerprint', 'RS232 is a separate row',
                 'right upper bound', 'every claim is a', 'honest reason', 'the attack erases',
                 'the attack removes', 'which produced the published results',
                 'confirms the conclusion under both', 'The attack is formally equivalent',
                 'and precision there', 'Trust-Hub training corpus and four circuit origins',
                 'by up to four times', 'by how much is the mechanism', 'host-preserving constraint',
                 'host-preserving adversary', 'host-preserving attack', 'lower the TPR',
                 'near-perfect accuracy', 'All of this prior work',
                 # the Sec III-D reproduction trains on all 21 incl. Ethernet; the attack
                 # corpus leaves it out for epoch cost, not because it cannot train
                 'too large to train on',
                 # the GBDT probe uses four seeds, so only attack figures are 5-seed
                 'Every figure is therefore']
    for ph in forbidden:
        hit = ph in tex
        checks.append(('forbidden: %s' % ph[:20], 0, int(hit), True, not hit, None))
        if hit:
            print('FORBIDDEN wording present: %s' % ph)
    bad = [c for c in checks if not c[3] or (c[5] is None and not c[4])]
    missing = [c for c in checks if c[5] is not None and not c[4]]
    for name, want, got, ok, present, s in checks:
        flag = 'OK  ' if ok else 'MISMATCH'
        note = '' if (s is None or present) else '  [string not in tex]'
        print('%-8s %-30s paper %-9s log %-10s%s' % (flag, name[:30], want, round(float(got), 4), note))
        if s is not None and not present:
            print('     want: %s' % re.sub(r'\s+', ' ', s))
    body = tex[tex.find('\\begin{abstract}'):tex.find('\\begin{thebibliography}')]
    covered = ' '.join(s for *_, s in checks if isinstance(s, str))
    toks = set(re.findall(r'\d+(?:\{,\}\d+|\.\d+)+|\d{2,}', body))
    unc = sorted(t for t in toks if t not in covered)
    print('\n%d checks, %d mismatches, %d strings not found' % (len(checks), len(bad), len(missing)))
    print('UNCOVERED:', ' '.join(unc))
    return 1 if (bad or missing) else 0


if __name__ == '__main__':
    sys.exit(main())
