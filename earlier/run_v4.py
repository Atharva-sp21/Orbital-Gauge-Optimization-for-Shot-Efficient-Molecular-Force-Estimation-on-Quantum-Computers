"""v2 experiments. Usage: python run_v2.py PART   (PART = a | b). Each record is saved as it finishes."""
import sys, os, json, time, traceback
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import gaugelib as L

OUT = os.environ.get('GAUGE_RECORDS', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'records'))
os.makedirs(OUT, exist_ok=True)


def plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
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


RANDOM = {'H4': 20, 'H2O': 20, 'BeH2': 20, 'N2': 10, 'H8': 10, 'H2O-631g': 6}
STRETCH = {'H4': [1.0, 1.5, 2.0, 2.5], 'H2O': [1.0, 1.4, 1.8, 2.2], 'N2': [1.0, 1.45, 1.8, 2.2]}
SCALE = {'H6': 5, 'H2O-631g-6': 5, 'H2O-631g-7': 5, 'H2O-631g-9': 3, 'H2O-631g-10': 3, 'H10': 3}


def ev(name, X, s):
    return L.evaluate_geometry_v4(name, X, seed=s)


def df_record(name, seed):
    X = L.geometry(name, 500 + seed)
    U = L.frames(name, X)['internal']
    r = L.GeometryResult(name, X, groupings=('fc',), transform=U)
    p = r.prob
    t = time.time()
    c, trip = L.df_native(r, r.ci_cisd, starts=[r.groups['fc']['optimised']['c']])
    secs = time.time() - t
    nat = L.NaturalOperators(r)
    comp = {}
    for lab, tr in (('standard:df-shifted', p.dforce), ('standard:natural-df-shifted', nat.prob.dforce),
                    ('optimised-pauli-fit:df-shifted', r.optimised_integrals('fc')), ('optimised-df-fit:df-shifted', trip)):
        comp[lab] = L.df_components(p, r.ci, tr)[0].tolist()
    return dict(molecule=name, seed=seed, per_component_sigma_sum=comp, optimisation_seconds=secs)


def part_a():
    for name, k in RANDOM.items():
        for s in range(k):
            cached(f'main_{name}_{s}', lambda: ev(name, L.geometry(name, 500 + s), s))
    for name, fs in STRETCH.items():
        for f in fs:
            cached(f'stretch_{name}_{f}', lambda: ev(name, L.geometry(name, 7, f), 0))
    for name, k in SCALE.items():
        for s in range(k):
            cached(f'main_{name}_{s}', lambda: ev(name, L.geometry(name, 500 + s), s))


def part_b():
    for name in ('H4', 'H2O', 'BeH2', 'N2'):
        for s in range(6):
            cached(f'df_{name}_{s}', lambda: df_record(name, s))
    for name in ('H4', 'H2O', 'BeH2', 'N2', 'H8'):
        for s in range(4):
            for kind in ('qwc', 'fc'):
                cached(f'convex_{name}_{s}_{kind}', lambda: L.convex_check(name, L.geometry(name, 500 + s), kind))
    for name in ('H4', 'H2O', 'BeH2', 'N2'):
        for s in range(3):
            cached(f'rotation_{name}_{s}', lambda: L.rotation_check(name, L.geometry(name, 500 + s), s))
    for name, k in (('H4', 5), ('H2O', 2), ('BeH2', 2)):
        for s in range(k):
            cached(f'fcsample_{name}_{s}', lambda: L.sampled_fc_check(name, L.geometry(name, 500 + s), seed=s))


def part_c():
    for name in ('H4', 'H2O', 'BeH2'):
        for s in range(10):
            cached(f'bias_{name}_{s}', lambda: L.bias_study(name, L.geometry(name, 500 + s)))
    for name in ('H4', 'H2O', 'BeH2', 'H6'):
        for s in range(6):
            cached(f'conv_{name}_{s}', lambda: L.convergence_study(name, L.geometry(name, 500 + s)))
    for name in ('H4', 'H2O', 'BeH2'):
        for part, count, offset in (('train', 60, 0), ('test', 150, 10000)):
            for i in range(count):
                cached(f'model_{name}_{part}_{i}', lambda: L.model_record_v2(name, L.geometry(name, offset + i)))


def part_h():
    for s in range(2):
        cached(f'main_H10_{s}', lambda: L.evaluate_geometry_v4('H10', L.geometry('H10', 500 + s), seed=s, pilot=0))


if __name__ == '__main__':
    {'a': part_a, 'b': part_b, 'c': part_c, 'h': part_h}[sys.argv[1]]()
    print('done', sys.argv[1], flush=True)
