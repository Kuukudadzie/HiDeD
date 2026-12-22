"""Unpack the stored raw results (Python 3.8+, standard library only).

    python unpack_data.py

The raw results are kept as three zip files so that the repository stays small:
  benchmark/results_raw.zip          -> benchmark/numerical_results/ and benchmark/work_*/  (12.8 MB, 72 CSV files)
  ablation/multi/simulation_outputs.zip -> ablation/multi/r{d}_{id}.csv                    (2.2 MB, 1,500 CSV files)
  ablation/multi/timing_outputs.zip  -> ablation/multi/b*.txt, noS*.txt                    (90 timing logs)
Nothing is overwritten: an archive is skipped when its files are already there.
verify_all.py and make_figures.py call this automatically.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVES = [ROOT / 'benchmark' / 'results_raw.zip', ROOT / 'ablation' / 'multi' / 'simulation_outputs.zip',
            ROOT / 'ablation' / 'multi' / 'timing_outputs.zip']


def unpack(verbose=True):
    for archive in ARCHIVES:
        dest = archive.parent
        with zipfile.ZipFile(str(archive)) as z:
            names = [n for n in z.namelist() if not n.endswith('/')]
            for n in names:                               # refuse paths that leave the folder
                target = (dest / n).resolve()
                if dest.resolve() not in target.parents:
                    raise SystemExit('unsafe path in %s: %s' % (archive.name, n))
            if all((dest / n).exists() for n in names):
                if verbose:
                    print('already unpacked:', archive.relative_to(ROOT))
                continue
            z.extractall(str(dest))
            if verbose:
                print('unpacked %d files from %s' % (len(names), archive.relative_to(ROOT)))


if __name__ == '__main__':
    unpack()
