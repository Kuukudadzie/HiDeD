"""Download the two raw files that are not stored in this repository (Python 3.8+, standard library only).

    python data/fetch_data.py            # both files
    python data/fetch_data.py taxi       # NYC taxi series only (needed by mobility/)
    python data/fetch_data.py dsads      # Daily and Sports Activities archive (only for motion/screen.py, measure.py)

taxi  -> mobility/taxi.csv   from the Numenta Anomaly Benchmark (NAB, AGPL-3.0; raw data from the NYC Taxi and
         Limousine Commission). Not redistributed here because of the NAB licence.
dsads -> data/DSADS_UCI.zip  from the UCI Machine Learning Repository (CC BY 4.0, doi 10.24432/C5C59F), 171 MB.
Each file is checked against the SHA-256 of the copy used for the paper.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    'taxi': ('https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv',
             ROOT / 'mobility' / 'taxi.csv',
             '5773585a649175b64e67307ab9873b61afb8ea42b939ffd2ac822acf02bb414b'),
    'dsads': ('https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip',
              ROOT / 'data' / 'DSADS_UCI.zip',
              'f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    url, dest, expected = FILES[name]
    if dest.exists() and sha256(dest) == expected:
        print('already present and verified:', dest)
        return
    print('downloading', url)
    tmp = dest.with_suffix(dest.suffix + '.part')
    urllib.request.urlretrieve(url, str(tmp))
    got = sha256(tmp)
    tmp.replace(dest)
    if got == expected:
        print('OK, checksum matches the copy used in the paper:', dest)
    else:
        print('WARNING: %s was saved, but its SHA-256 differs from the copy used in the paper.\n'
              '  The source may have been re-packaged or updated; results can differ.\n  expected %s\n  got      %s'
              % (dest, expected, got))


if __name__ == '__main__':
    for n in (sys.argv[1:] or ['taxi', 'dsads']):
        fetch(n)
