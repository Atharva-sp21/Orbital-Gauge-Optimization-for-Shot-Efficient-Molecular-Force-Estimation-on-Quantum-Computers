"""Independent recomputation: rerun a random subset of stored records from scratch and compare every number.
Usage: python verify.py [n_per_kind]   (records under 16 qubits, for speed). Records folder: $GAUGE_RECORDS or ./out"""
import sys, os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gaugelib as L

ROOT = os.path.dirname(HERE)


def _records():
    """Records folder: $GAUGE_RECORDS, else <repo>/records, unpacked from <repo>/records.tar.gz on first use."""
    d = os.environ.get('GAUGE_RECORDS', os.path.join(ROOT, 'records'))
    if not os.path.isdir(d) and os.path.exists(os.path.join(ROOT, 'records.tar.gz')):
        import tarfile
        with tarfile.open(os.path.join(ROOT, 'records.tar.gz')) as t:
            t.extractall(ROOT, filter='data')
    os.makedirs(d, exist_ok=True)
    return d
O = _records()
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rng = np.random.default_rng(2026)


def flat(d, pre=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, pre + str(k) + '/'))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, pre + str(i) + '/'))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[pre] = float(d)
    return out


def compare(old, new):
    a, b = flat(old), flat(new)
    keys = [k for k in a if k in b and not k.startswith('X/')]
    return len(keys), max((abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in keys), default=0.0)


def small(tag):
    f = os.path.join(O, f'main_{tag}.json')
    return os.path.exists(f) and json.load(open(f))['result']['qubits'] < 16


jobs = {
    'main': lambda m, s, X: L.evaluate_geometry_v4(m, X, seed=s),
    'practical': lambda m, s, X: L.practical_record(m, X),
    'pilot2': lambda m, s, X: L.pilot_v5(m, X, seed=s),
}
worst = 0.0
for kind, fn in jobs.items():
    files = [f for f in sorted(glob.glob(os.path.join(O, f'{kind}_*.json')))
             if not os.path.basename(f).startswith('practical_stretch') and small(os.path.basename(f)[len(kind) + 1:-5])]
    for f in rng.choice(files, size=min(n, len(files)), replace=False):
        tag = os.path.basename(f)[len(kind) + 1:-5]
        m, s = tag.rsplit('_', 1)
        X = np.array(json.load(open(os.path.join(O, f'main_{tag}.json')))['result']['X'])
        k, d = compare(json.load(open(f))['result'], fn(m, int(s), X))
        worst = max(worst, d)
        print(f'{os.path.basename(f)}: {k} numbers, largest relative difference {d:.1e}', flush=True)
for f in sorted(glob.glob(os.path.join(O, 'pi_N2_*.json')))[:1]:
    old = json.load(open(f))['result']
    k, d = compare(old, L.pi_orientation_test('N2', np.array(old['X'])))
    worst = max(worst, d)
    print(f'{os.path.basename(f)}: {k} numbers, largest relative difference {d:.1e}', flush=True)
print(f'largest relative difference: {worst:.1e}')
