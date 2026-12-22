"""
Open this file in Spyder and press Run (F5).

New experiments requested after Prof. Porwik's Chatterjee-only comparison (ICCS paper, revision of December 2026):

  step 0  checks the inputs (data pools by MD5, calibration files of the earlier runs, Chatterjee-only results)
  step 1  pearson_check.py         Pearson and Spearman correlation of the injected relations on the original
                                   feature scales, for every pair of every pool (about 5-10 minutes)
  step 2  matched_fa.py            LHRD, Chatterjee-only and LHRD-Dep at matched false-alarm rates
                                   (0.25, 0.5, 0.75, 1.0 per 100 chunks): thresholds set on new stationary streams,
                                   checked on fresh stationary streams, then the 900 + 6,600 test streams
  step 3  make_coverage_tables.py  coverage table, matched-rate table and figure, numbers  ->  paper_iccs/
  step 4  matched_results_upload.zip  (send this file back)

Everything is resumable: if it stops, press Run again and finished jobs are skipped.
Expected time on 12 cores: about 30-60 minutes.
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
NEEDED = ['core.py', 'pyscores.py', 'run_study.py', 'stream_dep.py', 'hidden_streams.py', 'hoeffding.py', 'chatterjee.py',
          'run_go_no_go.py', 'run_go_no_go_2.py', 'matched_fa.py', 'pearson_check.py', 'make_coverage_tables.py',
          os.path.join('source', 'driftbench', 'inject.py'),
          os.path.join('work_hidden', 'calibration.json'), os.path.join('work_hidden', 'test_raw.csv'),
          os.path.join('work_streams', 'calibration.json'), os.path.join('work_streams', 'test_raw.csv'),
          os.path.join('numerical_results', 'stream_test_raw.csv')]
XI = ['%s_%s_test.csv' % (r, d) for r in ('hidden', 'standard') for d in ('wine', 'breast_cancer', 'elec', 'weather', 'covtype')]


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check():
    missing = [p for p in NEEDED if not os.path.exists(p)]
    missing += [os.path.join('work_xi', f) for f in XI if not os.path.exists(os.path.join('work_xi', f))]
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
        print('\nThis file must be in the LHRD_ICCS folder that you used for RUN_ME_iccs.py (with work_hidden and '
              'work_streams from that run), and matched_kit.zip must be unzipped into the same folder.')
        raise SystemExit(1)
    print('all inputs present; the five data pools match the original study', flush=True)


def run(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end='', flush=True)
    if proc.wait() != 0:
        raise SystemExit('failed: ' + ' '.join(cmd))


def pack():
    out = 'matched_results_upload.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ['config.json', 'thresholds.json', 'matching_raw.csv', 'validation_raw.csv', 'test_raw.csv',
                     'pearson_check.csv', 'pearson_check_summary.csv']:
            p = os.path.join('work_matched', name)
            if os.path.exists(p):
                z.write(p)
        for p in ['numbers_coverage.tex', 'tests_coverage.csv', 'matched_summary.csv',
                  os.path.join('tables', 'tab_coverage.tex'), os.path.join('tables', 'tab_matched.tex'),
                  os.path.join('figures', 'fig_matched.pdf')]:
            q = os.path.join('paper_iccs', p)
            if os.path.exists(q):
                z.write(q)
    print('\n==> send this file back:', os.path.abspath(out), flush=True)


if __name__ == '__main__':
    py = sys.executable
    print('===== step 0: inputs =====', flush=True); check()
    print('===== step 1: correlation check on the original scales =====', flush=True)
    if not os.path.exists(os.path.join('work_matched', 'pearson_check_summary.csv')):
        run([py, 'pearson_check.py'])
    else:
        print('already done', flush=True)
    print('===== step 2: matched false-alarm comparison =====', flush=True)
    run([py, 'matched_fa.py', '--jobs', str(JOBS)])
    print('===== step 3: tables, figure, numbers =====', flush=True); run([py, 'make_coverage_tables.py'])
    print('===== step 4: pack results =====', flush=True); pack()
