"""v2 experiments. Usage: python run_v2.py PART   (PART = a | b). Each record is saved as it finishes."""
import sys, os, json, time, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gaugelib as L

OUT = os.environ.get('GAUGE_RECORDS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'records'))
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
SHADOWS = {'H4': 400, 'H2O': 300, 'BeH2': 300}


def n2_decomposition(seed):
    """Which orbital rotations carry the N2 saving (internal coordinate = bond stretch)."""
    from pyscf import scf
    X = L.geometry('N2', 500 + seed)
    U = L.frames('N2', X)['internal']
    r = L.GeometryResult('N2', X, groupings=('fc',), transform=U)
    p = r.prob
    # orbital character: weight of p functions perpendicular to the bond, for the 8 active orbitals
    m = L._mol('N2', X)
    C = scf.RHF(m).run(conv_tol=1e-11).mo_coeff[:, 2:]
    b = (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
    labels = m.ao_labels(fmt=False)
    pi = []
    for k in range(C.shape[1]):
        perp = tot = 0.0
        for atom in (0, 1):
            ix = [i for i, l in enumerate(labels) if l[0] == atom and l[2] == '2p']
            v = C[ix, k]
            perp += np.sum((v - (v @ b) * b) ** 2)
            tot += np.sum(v ** 2)
        allw = np.sum(C[:, k] ** 2)
        pi.append(perp / allw)
    kind = ['pi' if w > 0.5 else 'sigma' for w in pi]
    pairs = [(i, j) for i in range(p.norb) for j in range(i + 1, p.norb)]
    nocc = p.nelec[0]
    g1 = L.group_fc(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
    ex = L.stats_for(r.state, r.x, r.z, g1)
    sc = L.stats_for(r.state_cisd, r.x, r.z, g1)
    base = L.cost_of(g1, ex, r.A)
    full = L.cost_of(g1, ex, r.A + r.B @ L.optimise_gauge(g1, sc, r.A, r.B))
    rows = []
    for k, (i, j) in enumerate(pairs):
        alone = L.cost_of(g1, ex, r.A + r.B[:, [k]] @ L.optimise_gauge(g1, sc, r.A, r.B[:, [k]]))
        keep = [t for t in range(len(pairs)) if t != k]
        without = L.cost_of(g1, ex, r.A + r.B[:, keep] @ L.optimise_gauge(g1, sc, r.A, r.B[:, keep]))
        rows.append(dict(p=i, q=j, types=f'{kind[i]}-{kind[j]}',
                         block=('occ' if i < nocc else 'vir') + '-' + ('occ' if j < nocc else 'vir'),
                         saving_alone=base / alone, loss_without=without / full))
    # degenerate pi pairs: rotations that mix two pi orbitals of equal energy
    return dict(seed=seed, standard=base, optimised=full, orbital_type=kind, pi_weight=pi, pairs=rows)


def part_a():
    for name, k in RANDOM.items():
        for s in range(k):
            cached(f'internal_{name}_{s}', lambda: L.evaluate_geometry(name, L.geometry(name, 500 + s), shadows_samples=SHADOWS.get(name, 0), frame='internal'))
    for name, fs in STRETCH.items():
        for f in fs:
            cached(f'stretch_internal_{name}_{f}', lambda: L.evaluate_geometry(name, L.geometry(name, 7, f), frame='internal'))
    for s in range(10):
        cached(f'n2decomp_{s}', lambda: n2_decomposition(s))
    for name in ('H4', 'H2O', 'BeH2', 'N2', 'H8', 'H2O-631g', 'H10'):
        cached(f'timing_{name}', lambda: L.timing(name, L.geometry(name, 500)))


def part_b():
    for name, fs in STRETCH.items():
        for f in fs:
            cached(f'surrogate_stretch_{name}_{f}', lambda: L.surrogate_study(name, L.geometry(name, 7, f)))
    for name in ('H4', 'H2O', 'BeH2', 'N2'):
        for s in range(5):
            cached(f'surrogate_random_{name}_{s}', lambda: L.surrogate_study(name, L.geometry(name, 500 + s), seed=s))
    for name in ('H4', 'H2O', 'BeH2'):
        for s in range(10):
            cached(f'bias_{name}_{s}', lambda: L.bias_study(name, L.geometry(name, 500 + s)))
    for name in ('H4', 'H2O', 'BeH2'):
        for part, count, offset in (('train', 60, 0), ('test', 150, 10000)):
            for i in range(count):
                cached(f'model_{name}_{part}_{i}', lambda: L.model_record_v2(name, L.geometry(name, offset + i)))




def df_record(name, seed):
    X = L.geometry(name, 500 + seed)
    U = L.frames(name, X)['internal']
    r = L.GeometryResult(name, X, groupings=('fc',), transform=U)
    p = r.prob
    t = time.time()
    c, trip = L.df_native(r, r.ci_cisd, starts=[r.groups['fc']['optimised']['c']])
    secs = time.time() - t
    nat = L.NaturalOperators(r)
    cost = {'standard:df-shifted': L.double_factorised_cost(p, r.ci, p.dforce)['shifted'],
            'standard:natural-df-shifted': L.double_factorised_cost(p, r.ci, nat.prob.dforce)['shifted'],
            'optimised-for-df:df-shifted': L.double_factorised_cost(p, r.ci, trip)['shifted'],
            'standard:fc': r.groups['fc']['standard']['cost'], 'optimised:fc': r.groups['fc']['optimised']['cost'],
            'standard:natural-fc': nat.cost('fc')}
    means = L.double_factorised_cost(p, r.ci, trip)['means']
    shift = float(np.abs(means - L.double_factorised_cost(p, r.ci, p.dforce)['means']).max())
    return dict(molecule=name, seed=seed, cost=cost, optimisation_seconds=secs, mean_shift_on_exact=shift)


def part_c():
    for name, k in (('H2O', 6), ('BeH2', 6), ('N2', 6), ('H4', 6), ('H2O-631g', 3), ('H8', 3)):
        for s in range(k):
            cached(f'df_{name}_{s}', lambda: df_record(name, s))


def part_d():
    for name, k in (('H8', 3), ('H2O-631g', 3)):
        for s in reversed(range(k)):
            cached(f'df_{name}_{s}', lambda: df_record(name, s))


if __name__ == '__main__':
    {'a': part_a, 'b': part_b, 'c': part_c, 'd': part_d}[sys.argv[1]]()
    print('done', sys.argv[1], flush=True)
