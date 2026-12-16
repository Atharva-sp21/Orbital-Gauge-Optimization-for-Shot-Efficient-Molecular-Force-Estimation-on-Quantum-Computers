"""v5 runs. python run_v5.py PART  (p1 | p2). Records saved as they finish."""
import sys, os, json, time, glob, traceback
import numpy as np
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
OUT = _records()


def plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def cached(tag, fn):
    path = os.path.join(OUT, tag + '.json')
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time()
    try:
        rec = fn()
    except Exception:
        print('FAILED', tag, flush=True)
        traceback.print_exc()
        return None
    rec = dict(result=rec, seconds=time.time() - t)
    json.dump(rec, open(path + '.tmp', 'w'), default=plain)
    os.replace(path + '.tmp', path)
    print(f'{tag}: {rec["seconds"]:.1f} s', flush=True)
    return rec


def new_main(name, seeds):
    for s in seeds:
        cached(f'main_{name}_{s}', lambda: L.evaluate_geometry_v4(name, L.geometry(name, 500 + s), seed=s, pilot=0))


def practical_all(filter_fn=lambda m: True):
    for f in sorted(glob.glob(os.path.join(OUT, 'main_*.json'))):
        tag = os.path.basename(f)[5:-5]
        m, s = tag.rsplit('_', 1)
        if not filter_fn(m):
            continue
        X = np.array(json.load(open(f))['result']['X'])
        cached(f'practical_{tag}', lambda: L.practical_record(m, X))


def p1():
    new_main('H10', [2, 3, 4])
    new_main('H2O-631g-10', [3, 4, 5, 6, 7, 8])
    practical_all(lambda m: m in ('H10', 'H2O-631g-10'))


def p2():
    new_main('H10', [5, 6, 7])
    new_main('H2O-631g-9', [3, 4, 5])
    for s in range(3):
        cached(f'pi_N2_{s}', lambda: L.pi_orientation_test('N2', L.geometry('N2', 500 + s)))
    for name, s in (('N2', 0), ('N2', 1), ('H2O-631g', 0), ('H2O-631g', 1), ('H4', 0), ('BeH2', 0)):
        cached(f'pilotdiag_{name}_{s}', lambda: L.pilot_diagnosis(name, L.geometry(name, 500 + s), seed=s))
    practical_all(lambda m: m not in ('H10', 'H2O-631g-10'))


def p3():
    for s in range(3):
        cached(f'pi_N2_{s}', lambda: L.pi_orientation_test('N2', L.geometry('N2', 500 + s)))
    for name, s in (('N2', 0), ('N2', 1), ('H2O-631g', 0), ('H2O-631g', 1), ('H4', 0), ('BeH2', 0)):
        cached(f'pilotdiag_{name}_{s}', lambda: L.pilot_diagnosis(name, L.geometry(name, 500 + s), seed=s))


def p4():
    for f in sorted(glob.glob(os.path.join(OUT, 'main_*.json'))):
        tag = os.path.basename(f)[5:-5]
        m, s = tag.rsplit('_', 1)
        r = json.load(open(f))['result']
        if 'pilot:qwc' not in r['budget'] or r['qubits'] > 16:
            continue
        X = np.array(r['X'])
        cached(f'pilot2_{tag}', lambda: L.pilot_v5(m, X, seed=int(s)))


def p5():
    # 18-20 qubits: natural-connection Pauli baselines keep their oracle score (never the cheapest there)
    for f in sorted(glob.glob(os.path.join(OUT, 'main_*.json'))):
        tag = os.path.basename(f)[5:-5]
        m, s = tag.rsplit('_', 1)
        if m in ('H10', 'H2O-631g-10'):
            X = np.array(json.load(open(f))['result']['X'])
            cached(f'practical_{tag}', lambda: L.practical_record(m, X, natural_pauli=False))


def p6():
    for f in sorted(glob.glob(os.path.join(OUT, 'stretch_*.json'))):
        tag = os.path.basename(f)[8:-5]
        m, fac = tag.rsplit('_', 1)
        X = np.array(json.load(open(f))['result']['X'])
        cached(f'practical_stretch_{tag}', lambda: L.practical_record(m, X))
    p4()


def p7():
    for f in sorted(glob.glob(os.path.join(OUT, 'main_*.json')), reverse=True):
        tag = os.path.basename(f)[5:-5]
        m, s = tag.rsplit('_', 1)
        if m in ('H10', 'H2O-631g-10') and not os.path.exists(os.path.join(OUT, f'practical_{tag}.json')):
            X = np.array(json.load(open(f))['result']['X'])
            cached(f'practical_{tag}', lambda: L.practical_record(m, X, natural_pauli=False))


if __name__ == '__main__':
    {'p1': p1, 'p2': p2, 'p3': p3, 'p4': p4, 'p5': p5, 'p6': p6, 'p7': p7}[sys.argv[1]]()
    print('done', sys.argv[1], flush=True)
