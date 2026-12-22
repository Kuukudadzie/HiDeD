"""
Open this file in Spyder and press Run (F5).

Five-part LHRD-Dep (LHRD + Spearman + Hoeffding D + Chatterjee xi + copula cell counts H), December 2026.

  step 0  checks the inputs (data pools by MD5, results of the earlier runs that are reused)
  step 1  controlled benchmark: copula components C and H on the stored chunks + the new mirrored-relation cases,
          and all LHRD-Dep variants at false-alarm rate 0.01          (copula_prototype.py, copula_eval.py)
  step 2  real-data streams with LHRD-Dep5: calibration, validation and test, hidden and standard  (dep5.py)
          + row-order sensitivity of the dependence parts on tied data  (tie_permutation.py)
  step 3  Pearson/Spearman check of the injected relations on the original scales  (pearson_check.py)
  step 4  matched false-alarm rates: LHRD, Chatterjee-only, L+xi, L+S+xi, L+D+xi, L+xi+H, LHRD-Dep, LHRD-Dep5,
          plus fixed-reference sensitivity (AUC, no threshold, no renewal)  (matched_fa.py)
  step 5  run time per chunk  (cost.py)
  step 6  results_v5_upload.zip  (send this file back)

Everything is resumable: if it stops, press Run again and finished jobs are skipped.
Expected time on 12 cores: about 2.5-3.5 hours. Keep the laptop plugged in and awake.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
JOBS = max(1, (os.cpu_count() or 2) - 1)

POOLS = {'wine.csv': '431207e0c5341f89aabfa35aab930662', 'breast_cancer.csv': '8f7fbd2f0b4d8f87e98057d86fc76311',
         'elec.csv': 'e6d1d627e72702f4b40595a501a0d673', 'weather.csv': '923b0061d576dfb7ae5b3b0af113e227',
         'covtype10.csv': '33d85a5ecffcada9d2714f95516721a0'}
J = os.path.join
NEEDED = ['core.py', 'pyscores.py', 'run_study.py', 'stream_dep.py', 'hidden_streams.py', 'hoeffding.py', 'chatterjee.py',
          'run_go_no_go.py', 'run_go_no_go_2.py', 'run_extension.py', 'extension_cases.py', 'copula_pair.py',
          'copula_prototype.py', 'copula_eval.py', 'dep5.py', 'matched_fa.py', 'pearson_check.py', 'cost.py',
          'tie_permutation.py',
          J('source', 'driftbench', 'inject.py'),
          J('work_hidden', 'calibration.json'), J('work_hidden', 'test_raw.csv'),
          J('work_streams', 'calibration.json'), J('work_streams', 'test_raw.csv'),
          J('work_go_no_go_2', 'null_raw.csv'), J('work_go_no_go_2', 'map_raw.csv'), J('work_go_no_go_2', 'test_raw.csv'),
          J('numerical_results', 'synthetic_calibration_raw.csv')]


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check():
    missing = [p for p in NEEDED if not os.path.exists(p)]
    for name, digest in POOLS.items():
        p = J('source', 'data', name)
        if not os.path.exists(p):
            missing.append(p)
        elif md5(p) != digest:
            missing.append(p + '  (present, but not the same file as in the original study: MD5 differs)')
    if missing:
        print('MISSING OR WRONG INPUTS:')
        for p in missing:
            print('   ', p)
        print('\nThis file must be in the LHRD_ICCS folder that you used for RUN_ME_iccs.py (with work_hidden, '
              'work_streams and work_go_no_go_2 from that run), and v5_kit.zip must be unzipped into the same folder.')
        raise SystemExit(1)
    # an older matched run (three methods) cannot be resumed with four methods: keep it aside
    cfg = J('work_matched', 'config.json')
    if os.path.exists(cfg) and 'L+xi+H' not in json.load(open(cfg)).get('methods', []):
        if os.path.exists(J('work_matched', 'checkpoints')):
            old = J('work_matched', 'checkpoints_old')
            while os.path.exists(old):
                old += '_'
            shutil.move(J('work_matched', 'checkpoints'), old)
            print('older matched run moved to', old, flush=True)
    # validation checkpoints of an earlier kit lack the per-component alarm counts: recompute them
    for rg in ('hidden', 'standard'):
        ck = J('work_dep5', rg, 'checkpoints')
        if os.path.isdir(ck):
            for name in os.listdir(ck):
                if name.startswith('validate_') and name.endswith('.json'):
                    rows = json.load(open(J(ck, name)))
                    if rows and 'alarms_by_L' not in rows[0]:
                        os.remove(J(ck, name))
    print('all inputs present; the five data pools match the original study', flush=True)


def run(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end='', flush=True)
    if proc.wait() != 0:
        raise SystemExit('failed: ' + ' '.join(cmd))


def pack():
    out = 'results_v5_upload.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ['work_copula', J('work_dep5', 'hidden'), J('work_dep5', 'standard'), 'work_matched']:
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                p = J(folder, name)
                if os.path.isfile(p) and name.endswith(('.csv', '.json')):
                    z.write(p)
        for p in [J('work_go_no_go_2', 'cost.csv'), J('work_dep5', 'tie_permutation.csv')]:
            if os.path.exists(p):
                z.write(p)
    print('\n==> send this file back:', os.path.abspath(out), flush=True)


if __name__ == '__main__':
    py = sys.executable
    print('===== step 0: inputs =====', flush=True); check()
    print('===== step 1: controlled benchmark with the copula components =====', flush=True)
    run([py, 'copula_prototype.py', '--jobs', str(JOBS)]); run([py, 'copula_eval.py'])
    print('===== step 2: real-data streams with LHRD-Dep5 =====', flush=True)
    run([py, 'dep5.py', '--jobs', str(JOBS)])
    if not os.path.exists(J('work_dep5', 'tie_permutation.csv')):
        run([py, 'tie_permutation.py'])
    print('===== step 3: correlation check on the original scales =====', flush=True)
    if not os.path.exists(J('work_matched', 'pearson_check_summary.csv')):
        run([py, 'pearson_check.py'])
    else:
        print('already done', flush=True)
    print('===== step 4: matched false-alarm comparison =====', flush=True)
    run([py, 'matched_fa.py', '--jobs', str(JOBS)])
    print('===== step 5: run time per chunk (do not use the laptop meanwhile) =====', flush=True)
    run([py, 'cost.py'])
    print('===== step 6: pack results =====', flush=True); pack()
