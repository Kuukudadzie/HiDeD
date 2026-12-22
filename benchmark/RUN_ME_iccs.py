"""
Open this file in Spyder and press Run (F5).

Runs the experiments of the ICCS paper that were not yet run on your laptop, then builds every table, figure and
in-text number, and packs the results into ICCS_results_upload.zip (send that file back).

  step 0  checks that all inputs are present (data pools are checked by MD5 against the original study)
  step 0b run_go_no_go_2.py   regenerates the controlled-benchmark chunks of test 2 (same seeds) if not present
  step 1  stream_dep.py       LHRD-Dep on the 7,000 streams of the original stream benchmark
  step 2  hidden_streams.py   new benchmark: hidden dependence drift in real-data streams, all 11 detectors
  step 3  ablation.py         ablation on the controlled benchmark
  step 4  cost.py             run time per chunk (single process; keep the laptop otherwise idle)
  step 5  make_iccs_tables.py tables, figures, numbers  ->  paper_iccs/
  step 6  ICCS_results_upload.zip

Everything is resumable: if it stops, press Run again and finished jobs are skipped.
Expected time on 12 cores: about 40-60 minutes.
"""
import hashlib
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
JOBS = max(1, (os.cpu_count() or 2) - 1)

POOLS = {'wine.csv': '431207e0c5341f89aabfa35aab930662', 'breast_cancer.csv': '8f7fbd2f0b4d8f87e98057d86fc76311',
         'elec.csv': 'e6d1d627e72702f4b40595a501a0d673', 'weather.csv': '923b0061d576dfb7ae5b3b0af113e227',
         'covtype10.csv': '33d85a5ecffcada9d2714f95516721a0'}
NEEDED = ['core.py', 'pyscores.py', 'run_study.py', 'analyze.py', 'run_extension.py', 'extension_cases.py', 'hoeffding.py',
          'chatterjee.py', 'run_go_no_go.py', 'run_go_no_go_2.py', os.path.join('source', 'driftbench', 'inject.py'),
          os.path.join('work_go_no_go_2', 'map_raw.csv'), os.path.join('numerical_results', 'synthetic_calibration_raw.csv'),
          os.path.join('numerical_results', 'synthetic_validation_raw.csv'),
          os.path.join('numerical_results', 'stream_test_raw.csv'), os.path.join('numerical_results', 'stream_validation_raw.csv'),
          os.path.join('work_extension', 'mechanism_effects.csv'), os.path.join('work_extension', 'population_check.txt')]


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check():
    missing = [p for p in NEEDED if not os.path.exists(p)]
    for name, digest in POOLS.items():
        p = os.path.join('source', 'data', name)
        if not os.path.exists(p):
            missing.append(p)
        elif md5(p) != digest:
            missing.append(p + '  (present, but not the same file as in the original study: MD5 differs)')
    if missing:
        print('MISSING OR WRONG INPUTS:')
        for p in missing:
            print('   ', p)
        print('\nSee README_iccs.md, section "Inputs", for where each file comes from.')
        raise SystemExit(1)
    print('all inputs present; the five data pools match the original study', flush=True)


def run(cmd, may_fail=False):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end='', flush=True)
    if proc.wait() != 0:
        if may_fail:
            print('!!! failed (continuing): ' + ' '.join(cmd), flush=True)
            return False
        raise SystemExit('failed: ' + ' '.join(cmd))
    return True


def pack():
    """Results only (no framework code), with the large original stream files reduced to the needed columns."""
    import pandas as pd
    out = 'ICCS_results_upload.zip'
    keep = ['dataset', 'rep', 'seed', 'scenario', 'action', 'kind', 'drift_type', 'magnitude', 'k', 'method', 'threshold',
            'f1', 'recall', 'precision', 'delay', 'n_alarms', 'monitored', 'tp', 'missed', 'false_alarms', 'loc_top1']
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ['work_streams', 'work_hidden']:
            for name in ['calibration.json', 'calibration_raw.csv', 'validation_raw.csv', 'test_raw.csv', 'config.json']:
                p = os.path.join(folder, name)
                if os.path.exists(p):
                    z.write(p)
        for p in [os.path.join('work_go_no_go_2', n) for n in ['ablation_raw.csv', 'cost.csv', 'test_raw.csv', 'null_raw.csv', 'cutoffs.json']]:
            if os.path.exists(p):
                z.write(p)
        s = pd.read_csv(os.path.join('numerical_results', 'stream_test_raw.csv'), usecols=lambda c: c in keep)
        z.writestr('numerical_results/stream_test_raw.csv', s.to_csv(index=False))
        v = pd.read_csv(os.path.join('numerical_results', 'stream_validation_raw.csv'),
                        usecols=lambda c: c in ['dataset', 'rep', 'method', 'threshold', 'n_alarms', 'monitored'])
        z.writestr('numerical_results/stream_validation_raw.csv', v.to_csv(index=False))
        for root, _, files in os.walk('paper_iccs'):
            for f in files:
                z.write(os.path.join(root, f))
    print('\n==> send this file back:', os.path.abspath(out), flush=True)


if __name__ == '__main__':
    py = sys.executable
    print('===== step 0: inputs =====', flush=True); check()
    if not os.path.exists(os.path.join('work_go_no_go_2', 'test_raw.csv')):
        print('===== step 0b: controlled benchmark (test-2 chunks) =====', flush=True)
        run([py, 'run_go_no_go_2.py', '--jobs', str(JOBS)])
    print('===== step 1: LHRD-Dep on the original stream benchmark =====', flush=True)
    run([py, 'stream_dep.py', '--jobs', str(JOBS)])
    print('===== step 2: hidden dependence drift on real-data streams =====', flush=True)
    run([py, 'hidden_streams.py', '--jobs', str(JOBS)])
    print('===== step 3: ablation =====', flush=True); run([py, 'ablation.py'])
    print('===== step 4: run times =====', flush=True); run([py, 'cost.py'])
    print('===== step 5: tables, figures, numbers =====', flush=True); run([py, 'make_iccs_tables.py'], may_fail=True)
    print('===== step 6: pack results =====', flush=True); pack()
