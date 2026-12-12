"""One screen showing where the co-synthesis comparison has got to.

Run it at any time:  .venv/Scripts/python.exe src/progress.py

Reads only the queue log and the result files, starts nothing, and never
averages a sweep that is still running: folds in flight live under '_partial',
which is reported as progress and never as a number.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP_DIR

QUEUE = os.path.join(EXP_DIR, 'queue')
LOGS = os.path.join(EXP_DIR, 'logs')

# job name -> (what it produces, result file, weight in the overall bar)
JOBS = [
    ('60_gnn4ht_cosyn_trusthub', 'GNN4HT Trust-Hub, within-rep both columns',
     'gnn4ht_repro.json', 4),
    ('60b_gnn4ht_transfer', 'GNN4HT 2x2 cross-rep transfer',
     'cosyn_transfer_gnn4ht.json', 4),
    ('60c_trojansaint_transfer', 'TrojanSAINT 2x2 cross-rep transfer  <-- headline',
     'cosyn_transfer_trojansaint.json', 30),
    ('61_gnn4ht_cosyn_trit', 'GNN4HT TRIT, within-rep both columns',
     'gnn4ht_repro_trit.json', 8),
    ('60d_released_netlist_probe',
     'fingerprint on THEIR released netlists',
     'released_netlist_probe.json', 1),
    ('60e_gnn4ht_transfer_fixedscale',
     'GNN4HT 2x2, their fixed scaling (control)',
     'cosyn_transfer_gnn4ht_fixedscale.json', 3),
    ('60f_trojansaint_transfer_fixedscale',
     'TrojanSAINT cells 1-2, fixed scaling  <-- deciding',
     'cosyn_transfer_trojansaint_fixedscale.json', 8),
    ('60g_gnn4ht_transfer_notype',
     'GNN4HT 2x2, type dropped (secondary)',
     'cosyn_transfer_gnn4ht_notype.json', 3),
    ('99_report', 'regenerate the reproduction report', None, 1),
]


def queue_state():
    """START/END lines, most recent wins, so a restarted queue reads right."""
    state, started = {}, {}
    p = os.path.join(QUEUE, 'queue.log')
    if not os.path.exists(p):
        return state, started
    for line in open(p):
        m = re.match(r'=== (\d\d:\d\d:\d\d) (START|END)\s+(\S+)(?:\s+exit=(\d+))?',
                     line.strip())
        if not m:
            continue
        t, kind, name, code = m.groups()
        if kind == 'START':
            state[name], started[name] = 'running', t
        else:
            state[name] = 'done' if code == '0' else 'FAILED exit=' + code
    return state, started


def cells_of(path):
    """(finished cells, cell in flight, done, of) for a result file."""
    if not os.path.exists(path):
        return [], None, 0, 0
    try:
        d = json.load(open(path))
    except Exception:
        return [], None, 0, 0            # mid-write
    done = [k for k in d if isinstance(d.get(k), dict)
            and 'aggregate' in d[k]]
    part = d.get('_partial') or {}
    return done, part.get('cell'), part.get('done', 0), part.get('of', 0)


def daemons():
    """How many run_queue.sh are alive. Two of them claim the same job and
    fight for the same cores; it has happened twice in this project. The match
    is anchored to the end of the command line so that a shell running this
    check does not count itself."""
    import subprocess
    try:
        o = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "@(Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" |"
             " Where-Object { $_.CommandLine -match 'run_queue\\.sh\"?\\s*$' })"
             ".Count"],
            capture_output=True, text=True, timeout=60)
        return o.stdout.strip() or '?'
    except Exception:
        return '?'


def main():
    state, started = queue_state()
    pending = {f[:-4] for f in os.listdir(QUEUE) if f.endswith('.cmd')}
    total = sum(w for *_, w in JOBS)
    earned = 0.0
    print('\n  co-synthesis comparison  --  %s\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
    print('  %-28s %-46s %s' % ('job', 'produces', 'state'))
    print('  ' + '-' * 92)
    for name, what, res, w in JOBS:
        st = state.get(name, 'not queued')
        # run_queue.sh moves a .cmd to done/ only when the job ENDS, so a file
        # still in queue/ means either "not started" or "running right now".
        # An END line from an EARLIER phase must not be allowed to report a
        # requeued job as finished -- 99_report is requeued every phase, and
        # reading the log alone called it done before it had rerun.
        if name in pending and st != 'running':
            st = 'queued'
        frac = 0.0
        detail = ''
        if st == 'done':
            frac = 1.0
        elif st == 'running':
            if res:
                # every sweep-based job here runs four sweeps; fpgnn is folds,
                # not sweeps, so its bar comes from the fold counter alone
                done, cell, k, n = cells_of(os.path.join(LOGS, res))
                sweeps = 2 if name.startswith('60f_') else 4
                if cell and n:
                    detail = '  in flight: %s %d/%d' % (cell, k, n)
                    frac = min(0.95, (len(done) + k / n) / sweeps)
                elif done:
                    frac = min(0.95, len(done) / sweeps)
                if done:
                    detail = ('  sweeps done: %d/%d' % (len(done), sweeps)) + detail
            frac = max(frac, 0.05)
        earned += frac * w
        print('  %-28s %-46s %s%s' % (name, what, st, detail))
    print('  ' + '-' * 92)
    n = daemons()
    warn = '' if n == '1' else '   <-- MUST BE 1'
    print('  OVERALL  %.0f%%  (weighted by expected wall-clock)'
          % (100 * earned / total))
    print('  run_queue.sh alive: %s%s\n' % (n, warn))

    print('  results on disk')
    print('  ' + '-' * 92)
    for f in ('cosyn_transfer_trojansaint.json', 'cosyn_transfer_gnn4ht.json',
              'gnn4ht_repro.json', 'gnn4ht_repro_trit.json'):
        p = os.path.join(LOGS, f)
        if not os.path.exists(p):
            print('  %-40s -- not started' % f)
            continue
        try:
            d = json.load(open(p))
        except Exception:
            print('  %-40s -- being written' % f)
            continue
        print('  %s   complete=%s' % (f, d.get('complete')))
        for k, v in d.items():
            if isinstance(v, dict) and 'aggregate' in v:
                a = v['aggregate']
                print('      %-34s n=%-3s AUC %.4f  AP %.4f  TPR %.3f  '
                      'TNR %.3f  base %.5f'
                      % (k, v.get('n', '?'), a['auc'], a['ap'], a['tpr'],
                         a['tnr'], a['base']))
        pt = d.get('_partial')
        if pt:
            print('      in flight: %s  %s/%s' % (pt.get('cell'),
                                                  pt.get('done'), pt.get('of')))
    print()


if __name__ == '__main__':
    main()
