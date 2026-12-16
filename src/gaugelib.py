"""Orbital-gauge optimisation of quantum force operators: benchmark library.

Exact energies do not depend on how active orbitals rotate among themselves, so
F_x + sum_k c_xk <i[H, A_k]> keeps its value on the exact state for any c, while
its shot variance changes.  c is chosen from a classical CISD state.

Conventions: qubit 2p = orbital p spin up, 2p+1 = spin down (Jordan-Wigner).
Integrals are chemist notation (pq|rs).  Costs are (summed force variance) x (shots),
so lower is better and a ratio of costs is the factor of shots saved.
"""
import itertools, copy, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
from pyscf import gto, scf, ao2mo
from pyscf.fci import cistring, direct_spin1

BOHR = 0.529177210903

# ----------------------------------------------------------------- backend
XP = np
DTYPE = np.float64
CHUNK_BYTES = 1.5e9


def use_gpu(flag=True, single_precision=True, chunk_gb=4.0):
    """Put the Pauli-string statistics on the GPU (CuPy)."""
    global XP, DTYPE, CHUNK_BYTES
    if not flag:
        XP, DTYPE, CHUNK_BYTES = np, np.float64, 1.5e9
        return "numpy (CPU)"
    import cupy
    cupy.cuda.runtime.getDeviceCount()
    XP = cupy
    DTYPE = cupy.float32 if single_precision else cupy.float64
    CHUNK_BYTES = chunk_gb * 1e9
    return "cupy (GPU)"


def to_cpu(a):
    return a if isinstance(a, np.ndarray) else a.get()


# ----------------------------------------------------------------- molecules
def _chain(n):
    return ['H'] * n, [[0.95 * i, 0.12 * (-1) ** i + 0.03 * i, 0.07 * (i % 3 - 1)] for i in range(n)]


MOLECULES = {
    #  name        symbols, reference geometry (Angstrom), basis, frozen core, active orbitals (None = all)
    'H4':   dict(sym=['H'] * 4, X=[[0, 0, 0], [0.9, 0.15, 0], [1.75, -0.1, 0.2], [2.7, 0.1, -0.1]], basis='sto-3g', ncore=0, nact=None),
    'H2O':  dict(sym=['O', 'H', 'H'], X=[[0, 0, 0], [0.758, 0.587, 0], [-0.758, 0.587, 0]], basis='sto-3g', ncore=1, nact=None),
    'BeH2': dict(sym=['Be', 'H', 'H'], X=[[0, 0, 0], [1.30, 0.25, 0], [-1.25, 0.35, 0]], basis='sto-3g', ncore=1, nact=None),
    'N2':   dict(sym=['N', 'N'], X=[[0, 0, 0], [1.10, 0, 0]], basis='sto-3g', ncore=2, nact=None),
    'H8':   dict(sym=_chain(8)[0], X=_chain(8)[1], basis='sto-3g', ncore=0, nact=None),
    'H2O-631g': dict(sym=['O', 'H', 'H'], X=[[0, 0, 0], [0.758, 0.587, 0], [-0.758, 0.587, 0]], basis='6-31g', ncore=1, nact=8),
    'H10':  dict(sym=_chain(10)[0], X=_chain(10)[1], basis='sto-3g', ncore=0, nact=None),
    'H6':   dict(sym=_chain(6)[0], X=_chain(6)[1], basis='sto-3g', ncore=0, nact=None),
    **{f'H2O-631g-{k}': dict(sym=['O', 'H', 'H'], X=[[0, 0, 0], [0.758, 0.587, 0], [-0.758, 0.587, 0]], basis='6-31g', ncore=1, nact=k) for k in (6, 7, 9, 10)},
}


def _rotation(rng):
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q *= np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def geometry(name, seed, stretch=None):
    """Random geometry (stretch=None) or a controlled bond stretch by the given factor."""
    mol = MOLECULES[name]
    X0 = np.array(mol['X'], float)
    rng = np.random.default_rng(seed)
    X = X0.copy()
    if stretch is not None:
        X = X0 * stretch + rng.normal(0, 0.03, X.shape)
    elif name in ('H2O', 'BeH2') or name.startswith('H2O-631g'):
        for i in (1, 2):
            X[i] = X0[0] + (X0[i] - X0[0]) * rng.uniform(0.8, 1.7)
        X += rng.normal(0, 0.10, X.shape)
    else:
        X = X0 * rng.uniform(0.85, 1.5) + rng.normal(0, 0.10, X.shape)
    X -= X.mean(0)
    return X @ _rotation(rng).T


# ----------------------------------------------------------------- integrals and derivatives
def _mol(name, X):
    m = MOLECULES[name]
    return gto.M(atom=[(s, tuple(x)) for s, x in zip(m['sym'], X)], basis=m['basis'], unit='Angstrom', verbose=0)


def _active(m, C, ncore, nact):
    h = C.T @ (m.intor('int1e_kin') + m.intor('int1e_nuc')) @ C
    n = ncore + nact
    C_ = C[:, :n]
    g = ao2mo.restore(1, ao2mo.kernel(m, C_), n)
    c, a = slice(0, ncore), slice(ncore, n)
    ecore = 2 * np.trace(h[c, c]) + 2 * np.einsum('iijj->', g[c, c, c, c]) - np.einsum('ijji->', g[c, c, c, c])
    heff = h[a, a] + 2 * np.einsum('pqii->pq', g[a, a, c, c]) - np.einsum('piiq->pq', g[a, c, c, a])
    return heff, g[a, a, a, a].copy(), float(ecore) + m.energy_nuc()


def _natural(m0, m2, C, C2, nc, na):
    """Natural connection (Olsen et al. 1995): rotate within each orbital block for maximum overlap
    with the orbitals at the reference geometry. Same subspaces, so exact forces are unchanged."""
    S = gto.intor_cross('int1e_ovlp', m0, m2)
    out = C2.copy()
    for block in (slice(0, nc), slice(nc, nc + na), slice(nc + na, C.shape[1])):
        if C[:, block].shape[1]:
            P, _, Qt = np.linalg.svd(C[:, block].T @ S @ C2[:, block])
            out[:, block] = C2[:, block] @ Qt.T @ P.T
    return out


class Problem:
    """Integrals, force derivatives and gauge derivatives for one geometry."""

    def __init__(self, name, X, delta=1e-3, connection='symmetric', mo_rotation=None):
        spec = MOLECULES[name]
        m = _mol(name, X)
        mf = scf.RHF(m)
        mf.conv_tol = 1e-11
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        C = mf.mo_coeff
        if mo_rotation is not None:
            C = mo_rotation(C, mf.mo_energy)
        nc = spec['ncore']
        na = spec['nact'] or C.shape[1] - nc
        self.name, self.X, self.norb = name, np.array(X, float), na
        self.nelec = ((m.nelectron - 2 * nc) // 2,) * 2
        self.h, self.eri, self.econst = _active(m, C, nc, na)
        forces = []
        for a in range(len(spec['sym'])):
            for al in range(3):
                side = []
                for s in (1, -1):
                    Y = np.array(X, float)
                    Y[a, al] += s * delta
                    m2 = _mol(name, Y)
                    w, U = np.linalg.eigh(C.T @ m2.intor('int1e_ovlp') @ C)      # co-moving (Lowdin) orbitals
                    C2 = C @ (U / np.sqrt(w)) @ U.T
                    if connection == 'natural':
                        C2 = _natural(m, m2, C, C2, nc, na)
                    side.append(_active(m2, C2, nc, na))
                b = 2 * delta / BOHR
                forces.append(tuple((side[0][i] - side[1][i]) / b for i in range(3)))
        self.dforce = forces
        gauge = []
        for p, q in itertools.combinations(range(na), 2):
            K = np.zeros((na, na))
            K[p, q], K[q, p] = 1, -1
            dh = K.T @ self.h + self.h @ K
            dg = sum(np.moveaxis(np.tensordot(K, self.eri, axes=([0], [ax])), 0, ax) for ax in range(4))
            gauge.append((dh, dg, 0.0))
        self.dgauge = gauge


# ----------------------------------------------------------------- Jordan-Wigner as one sparse matrix
_POP16 = np.array([bin(i).count('1') for i in range(1 << 16)], np.int8)


def popcount(a):
    a = np.asarray(a, np.int64)
    return _POP16[a & 0xFFFF].astype(np.int64) + _POP16[(a >> 16) & 0xFFFF] + _POP16[(a >> 32) & 0xFFFF]


def _ladder(q, dag):
    """a_q or a_q^dagger as two Pauli strings; q is an array. Returns x, z, coefficient of shape (len, 2)."""
    x = np.stack([1 << q, 1 << q], 1)
    low = (1 << q) - 1
    z = np.stack([low, low | (1 << q)], 1)
    c = np.tile(np.array([0.5, -0.5j if dag else 0.5j]), (len(q), 1))
    return x, z, c


def _product(ops):
    x, z, c = ops[0]
    for x2, z2, c2 in ops[1:]:
        x1, z1 = x[:, :, None], z[:, :, None]
        x2, z2 = x2[:, None, :], z2[:, None, :]
        x3, z3 = x1 ^ x2, z1 ^ z2
        power = (popcount(x1 & z1) + popcount(x2 & z2) - popcount(x3 & z3)) % 4
        sign = 1 - 2 * (popcount(z1 & x2) % 2)
        c = (c[:, :, None] * c2[:, None, :] * (1j ** power) * sign).reshape(len(x), -1)
        x, z = x3.reshape(len(x), -1), z3.reshape(len(x), -1)
    return x, z, c


_JW_CACHE = {}


def jw_map(norb):
    """Sparse T with  pauli_coefficients = T @ concatenate([h.ravel(), eri.ravel()])."""
    if norb in _JW_CACHE:
        return _JW_CACHE[norb]
    keys, cols, vals = [], [], []
    r = np.arange(norb)
    p, q = [a.ravel() for a in np.meshgrid(r, r, indexing='ij')]
    for s in (0, 1):
        x, z, c = _product([_ladder(2 * p + s, True), _ladder(2 * q + s, False)])
        keys.append((x | (z << 32)).ravel())
        cols.append(np.repeat(p * norb + q, x.shape[1]))
        vals.append(c.ravel())
    p, q, u, v = [a.ravel() for a in np.meshgrid(r, r, r, r, indexing='ij')]
    col = norb ** 2 + (((p * norb + q) * norb + u) * norb + v)
    for s, t in itertools.product((0, 1), repeat=2):
        x, z, c = _product([_ladder(2 * p + s, True), _ladder(2 * u + t, True),
                            _ladder(2 * v + t, False), _ladder(2 * q + s, False)])
        keys.append((x | (z << 32)).ravel())
        cols.append(np.repeat(col, x.shape[1]))
        vals.append(0.5 * c.ravel())
    keys, cols, vals = map(np.concatenate, (keys, cols, vals))
    uniq, row = np.unique(keys, return_inverse=True)
    T = coo_matrix((vals, (row, cols)), shape=(len(uniq), norb ** 2 + norb ** 4)).tocsr()
    T.sum_duplicates()
    _JW_CACHE[norb] = (uniq, T)
    return uniq, T


def pauli_coefficients(norb, triples):
    """triples: list of (h, eri, const). Returns (x, z, coef[n_strings, n_ops], identity_coef[n_ops])."""
    keys, T = jw_map(norb)
    V = np.stack([np.concatenate([h.ravel(), g.ravel()]) for h, g, _ in triples], 1)
    coef = np.asarray(T @ V)
    assert np.abs(coef.imag).max() < 1e-8, 'non-Hermitian operator'
    coef = coef.real
    ident = keys == 0
    idc = coef[ident][0] if ident.any() else np.zeros(V.shape[1])
    k = keys[~ident]
    return k & 0xFFFFFFFF, k >> 32, coef[~ident], idc


# ----------------------------------------------------------------- states (CI vectors and statevectors)
def _strings(norb, nelec):
    a = np.asarray(cistring.make_strings(range(norb), nelec[0]), np.int64)
    b = np.asarray(cistring.make_strings(range(norb), nelec[1]), np.int64)
    return a, b


def ci_to_statevector(ci, norb, nelec):
    a, b = _strings(norb, nelec)
    A, B = np.meshgrid(a, b, indexing='ij')
    idx = np.zeros_like(A)
    swaps = np.zeros_like(A)
    for p in range(norb):
        idx |= ((A >> p) & 1) << (2 * p)
        idx |= ((B >> p) & 1) << (2 * p + 1)
        swaps += ((B >> p) & 1) * popcount(A >> (p + 1))
    psi = np.zeros(1 << (2 * norb))
    psi[idx] = ci.reshape(A.shape) * (1 - 2 * (swaps % 2))
    return psi


def fci_state(prob):
    solver = direct_spin1.FCI()
    solver.conv_tol, solver.max_cycle, solver.max_space = 1e-12, 300, 30
    e, ci = solver.kernel(prob.h, prob.eri, prob.norb, prob.nelec)
    return float(e) + prob.econst, np.asarray(ci)


def truncated_ci_state(prob, max_excitation):
    """CI limited to a given excitation level from the Hartree-Fock determinant (2 = CISD, 0 = HF)."""
    a, b = _strings(prob.norb, prob.nelec)
    ref = (1 << prob.nelec[0]) - 1
    level = popcount(a ^ ref)[:, None] // 2 + popcount(b ^ ref)[None, :] // 2
    mask = level <= max_excitation
    n = int(mask.sum())
    h2 = direct_spin1.absorb_h1e(prob.h, prob.eri, prob.norb, prob.nelec, 0.5)

    def matvec(v):
        full = np.zeros(mask.shape)
        full[mask] = np.ravel(v)
        return np.asarray(direct_spin1.contract_2e(h2, full, prob.norb, prob.nelec))[mask]

    if n <= 1200:
        H = np.column_stack([matvec(e) for e in np.eye(n)])
        w, V = np.linalg.eigh((H + H.T) / 2)
        e, v = w[0], V[:, 0]
    else:
        v0 = np.zeros(n)
        v0[0] = 1.0
        w, V = eigsh(LinearOperator((n, n), matvec=matvec), k=1, which='SA', v0=v0, tol=1e-10)
        e, v = w[0], V[:, 0]
    out = np.zeros(mask.shape)
    out[mask] = v
    return float(e) + prob.econst, out


# ----------------------------------------------------------------- grouping
def _order(x, z, weight):
    keep = np.flatnonzero(weight > 1e-7)
    return keep[np.lexsort((z[keep], x[keep], -np.round(weight[keep], 5)))]


def group_qwc(x, z, weight):
    order = _order(x, z, weight)
    gx = np.zeros(len(order), np.int64)
    gz, gs = gx.copy(), gx.copy()
    members, n = [], 0
    for k in order:
        xk, zk = x[k], z[k]
        s = xk | zk
        o = gs[:n] & s
        ok = (((xk ^ gx[:n]) & o) == 0) & (((zk ^ gz[:n]) & o) == 0)
        if n and ok.any():
            j = int(np.argmax(ok))
        else:
            j, n = n, n + 1
            members.append([])
        gx[j] |= xk
        gz[j] |= zk
        gs[j] |= s
        members[j].append(k)
    return [np.array(m) for m in members]


def group_fc(x, z, weight):
    """Greedy fully commuting groups (needs Clifford measurement circuits on hardware)."""
    order = _order(x, z, weight)
    px = np.zeros(len(order), np.int64)
    pz = px.copy()
    gid = np.zeros(len(order), np.int64)
    members, n = [], 0
    for i, k in enumerate(order):
        anti = ((popcount(px[:i] & z[k]) + popcount(pz[:i] & x[k])) % 2).astype(bool)
        bad = np.bincount(gid[:i][anti], minlength=n + 1) > 0
        j = int(np.argmin(bad[:n + 1]))
        if j == n:
            n += 1
            members.append([])
        px[i], pz[i], gid[i] = x[k], z[k], j
        members[j].append(k)
    return [np.array(m) for m in members]


GROUPERS = {'qwc': group_qwc, 'fc': group_fc}


# ----------------------------------------------------------------- statistics of Pauli strings on a state
class State:
    """A real statevector, with Pauli-string means and covariances."""

    def __init__(self, psi):
        xp = XP
        self.n = int(round(np.log2(len(psi))))
        self.psi = xp.asarray(psi, DTYPE)
        idx = np.arange(len(psi), dtype=np.int64)
        self.parity = xp.asarray(1 - 2 * (popcount(idx) % 2), DTYPE)
        # columns that any particle-number-conserving-up-to-flips image can reach
        self.support = np.flatnonzero(np.abs(psi) > 1e-12)

    def _columns(self, x):
        """Basis indices on which some P|psi> in the group is nonzero."""
        xs = np.unique(x)
        if len(self.support) * len(xs) >= (1 << self.n):
            hit = np.zeros(1 << self.n, bool)
            for v in xs:
                hit[self.support ^ v] = True
            return np.flatnonzero(hit)
        return np.unique((self.support[None, :] ^ xs[:, None]).ravel())

    def group_stats(self, x, z):
        """Means e_m and covariance Re<P_m P_n> - e_m e_n of commuting strings."""
        xp = XP
        cols_np = self._columns(x)
        cols = xp.asarray(cols_np)
        m = len(x)
        step = max(1, int(CHUNK_BYTES / (8 * m * 3)))
        gram = xp.zeros((m, m))
        overlap = xp.zeros(m)
        xg, zg = xp.asarray(x)[:, None], xp.asarray(z)[:, None]
        for s in range(0, len(cols_np), step):
            c = cols[s:s + step]
            src = c[None, :] ^ xg
            W = self.parity[src & zg] * self.psi[src]
            gram += (W @ W.T).astype(np.float64)
            overlap += (W @ self.psi[c]).astype(np.float64)
        ph = xp.asarray((1j) ** (popcount(x & z) % 4))
        e = (ph * overlap).real
        G = (xp.conj(ph)[:, None] * ph[None, :]).real * gram - xp.outer(e, e)
        return to_cpu(G), to_cpu(e)


def stats_for(state, x, z, groups):
    return [state.group_stats(x[g], z[g]) for g in groups]


# ----------------------------------------------------------------- costs and the gauge optimisation
def cost_of(groups, stats, R):
    """(sum over groups of sqrt(summed variance))^2 for operators with coefficients R[strings, ops]."""
    return float(sum(np.sqrt(max(np.sum(R[g] * (G @ R[g])), 0.0)) for g, (G, _) in zip(groups, stats)) ** 2)


def optimise_gauge(groups, stats, A, B, iters=60, tol=1e-6):
    """min over c of cost_of(A + B c): convex, solved by iteratively reweighted least squares."""
    num_generators = B.shape[1]
    coefficients = np.zeros((num_generators, A.shape[1]))
    previous_total = np.inf
    for _ in range(iters):
        normal_matrix, right_hand_side, total = 0.0, 0.0, 0.0
        for indices, (covariance, _) in zip(groups, stats):
            force_terms, gauge_terms = A[indices], B[indices]
            residual = force_terms + gauge_terms @ coefficients
            group_scale = np.sqrt(max(np.sum(residual * (covariance @ residual)), 0.0) + 1e-10)
            total += group_scale
            weighted_terms = covariance @ gauge_terms
            normal_matrix = normal_matrix + gauge_terms.T @ weighted_terms / group_scale
            right_hand_side = right_hand_side + weighted_terms.T @ force_terms / group_scale
        coefficients = -np.linalg.solve(normal_matrix + 1e-9 * np.eye(num_generators), right_hand_side)
        if previous_total - total < tol * total:
            break
        previous_total = total
    return coefficients


def means_of(groups, stats, R):
    return sum(R[g].T @ e for g, (_, e) in zip(groups, stats))


def combine(terms, T):
    """Linear combinations of derivative integrals: column j of T gives sum_x T[x, j] * terms[x]."""
    T = np.asarray(T)
    return [tuple(sum(T[x, j] * terms[x][i] for x in range(len(terms))) for i in range(3)) for j in range(T.shape[1])]


def frames(name, X):
    """Orthonormal bases of R^3N: internal (shape-changing), translation, rotation."""
    N = len(MOLECULES[name]['sym'])
    X = np.asarray(X)
    pairs = list(itertools.combinations(range(N), 2))
    dr = np.zeros((len(pairs), 3 * N))
    for k, (i, j) in enumerate(pairs):
        u = (X[i] - X[j]) / np.linalg.norm(X[i] - X[j])
        dr[k, 3 * i:3 * i + 3], dr[k, 3 * j:3 * j + 3] = u, -u
    n_int = 1 if N == 2 else 3 * N - 6
    U = np.linalg.svd(dr.T, full_matrices=False)[0][:, :n_int]
    Tr = np.kron(np.ones((N, 1)), np.eye(3)) / np.sqrt(N)
    P = np.eye(3 * N) - U @ U.T - Tr @ Tr.T
    w, V = np.linalg.eigh(P)
    Rot = V[:, w > 0.5]
    return dict(internal=U, translation=Tr, rotation=Rot)


class GeometryResult:
    """Everything needed for one geometry: states, operators, groupings and optimised operators.
    transform (3N x m): measure these linear combinations of force components instead of all 3N."""

    def __init__(self, name, X, groupings=('qwc', 'fc'), transform=None, prob=None):
        p = copy.copy(prob) if prob is not None else Problem(name, X)
        self.transform = transform
        if transform is not None:
            p.dforce = combine(p.dforce, transform)
        self.prob = p
        n_force = len(p.dforce)
        x, z, coef, ident = pauli_coefficients(p.norb, p.dforce + p.dgauge)
        keep = np.abs(coef).max(1) > 1e-9
        self.x, self.z = x[keep], z[keep]
        self.A, self.B = coef[keep][:, :n_force], coef[keep][:, n_force:]
        self.const = ident[:n_force] + np.array([t[2] for t in p.dforce])
        self.E, self.ci = fci_state(p)
        self.E_cisd, self.ci_cisd = truncated_ci_state(p, 2)
        self.state = State(ci_to_statevector(self.ci, p.norb, p.nelec))
        self.state_cisd = State(ci_to_statevector(self.ci_cisd, p.norb, p.nelec))
        self.groups = {}
        for kind in groupings:
            self._build(kind)

    def _build(self, kind):
        fn = GROUPERS[kind]
        x, z, A, B = self.x, self.z, self.A, self.B
        rec = {}
        g0 = fn(x, z, np.sqrt((A ** 2).sum(1)))
        s0 = stats_for(self.state, x, z, g0)
        rec['standard'] = dict(groups=g0, stats=s0, R=A, cost=cost_of(g0, s0, A))
        # candidate 1: group the union of force and gauge strings, choose c on CISD
        g1 = fn(x, z, np.sqrt((A ** 2).sum(1) + (B ** 2).sum(1)))
        sc = stats_for(self.state_cisd, x, z, g1)
        c = optimise_gauge(g1, sc, A, B)
        R = A + B @ c
        R[np.abs(R) < 1e-10] = 0
        best = (cost_of(g1, sc, R), g1, R, c)
        # candidate 2: regroup the optimised operators themselves; keep whichever CISD says is cheaper
        g2 = fn(x, z, np.sqrt((R ** 2).sum(1)))
        sc2 = stats_for(self.state_cisd, x, z, g2)
        if cost_of(g2, sc2, R) < best[0]:
            best = (cost_of(g2, sc2, R), g2, R, c)
        _, g, R, c = best
        s = stats_for(self.state, x, z, g)
        rec['optimised'] = dict(groups=g, stats=s, R=R, c=c, cost=cost_of(g, s, R))
        self.groups[kind] = rec

    def force(self, kind='qwc', which='standard'):
        r = self.groups[kind][which]
        return -(means_of(r['groups'], r['stats'], r['R']) + self.const)

    def covariances(self, kind, which, cisd=False):
        r = self.groups[kind][which]
        stats = stats_for(self.state_cisd, self.x, self.z, r['groups']) if cisd else r['stats']
        return np.array([r['R'][g].T @ G @ r['R'][g] for g, (G, _) in zip(r['groups'], stats)])

    def optimised_integrals(self, kind='fc'):
        """Force integrals with the optimised gauge added (for fermionic measurement methods)."""
        c = self.groups[kind]['optimised']['c']
        out = []
        for x_, (dh, dg, dc) in enumerate(self.prob.dforce):
            out.append((dh + sum(c[k, x_] * self.prob.dgauge[k][0] for k in range(len(c))),
                        dg + sum(c[k, x_] * self.prob.dgauge[k][1] for k in range(len(c))), dc))
        return out


# ----------------------------------------------------------------- baseline: double factorisation + symmetry shift
def double_factorised_cost(prob, ci, triples):
    """Basis-rotation measurement of each operator, without and with optimal particle-number shifts."""
    n, ne = prob.norb, sum(prob.nelec)

    def apply(M, v):
        return np.asarray(direct_spin1.contract_1e(M, v, n, prob.nelec))

    ci = ci.reshape(cistring.num_strings(n, prob.nelec[0]), -1)
    plain, shifted, means = 0.0, 0.0, []
    for h, g, _ in triples:
        h1 = h - 0.5 * np.einsum('prrq->pq', g)

        def centred(M):
            v = apply(M, ci)
            m = float(np.sum(v * ci))
            return (v - m * ci).ravel(), m

        v0, mean = centred(h1)
        lam, U = np.linalg.eigh((g.reshape(n * n, n * n) + g.reshape(n * n, n * n).T) / 2)
        lin, quad, lam_kept = [], [], []
        for l, u in zip(lam, U.T):
            if abs(l) < 1e-7:
                continue
            M = u.reshape(n, n)
            M = (M + M.T) / 2
            a = apply(M, ci)
            aa = apply(M, a)
            m1, m2 = np.sum(a * ci), np.sum(a * a)
            m3, m4 = np.sum(a * aa), np.sum(aa * aa)
            # Var[(O - s)^2] = Var[O^2] - 4 s Cov[O^2, O] + 4 s^2 Var[O]
            quad.append((max(m4 - m2 * m2, 0.0), m3 - m2 * m1, max(m2 - m1 * m1, 0.0)))
            lin.append((a - m1 * ci).ravel())
            lam_kept.append(l)
            mean += 0.5 * l * m2
        means.append(mean)
        lam_kept = np.array(lam_kept)
        q = np.array(quad).reshape(-1, 3)
        V = np.array(lin) if lin else np.zeros((0, v0.size))
        Gm, gv, g00 = V @ V.T, V @ v0, v0 @ v0

        def f(s):
            ls = lam_kept * s
            var1 = max(g00 + 2 * ls @ gv + ls @ Gm @ ls, 0.0)
            var2 = np.maximum(q[:, 0] - 4 * s * q[:, 1] + 4 * s * s * q[:, 2], 0.0)
            s1, s2 = np.sqrt(var1 + 1e-12), np.sqrt(var2 + 1e-12)
            grad = lam_kept * (gv + Gm @ ls) / s1 + 0.5 * np.abs(lam_kept) * (-2 * q[:, 1] + 4 * s * q[:, 2]) / s2
            return s1 + 0.5 * np.abs(lam_kept) @ s2, grad

        s0 = np.zeros(len(lam_kept))
        f0 = f(s0)[0]
        res = minimize(f, s0, jac=True, method='L-BFGS-B', options=dict(maxiter=500))
        plain += f0
        shifted += min(res.fun, f0)
    return dict(plain=float(plain ** 2), shifted=float(shifted ** 2), means=np.array(means))


# ----------------------------------------------------------------- baseline: fermionic (matchgate) shadows
def _majorana(q):
    low = (1 << q // 2) - 1
    return 1 << (q // 2), low | ((q % 2) << (q // 2))


def shadows_cost(result, R, samples=1000, seed=0):
    """Single-shot variance of matchgate shadows, averaged over random Majorana matchings."""
    rng = np.random.default_rng(seed)
    x, z, state = result.x, result.z, result.state
    n = state.n
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(x, z))}
    means = np.zeros(len(x))
    for g in group_qwc(x, z, np.sqrt((R ** 2).sum(1))):
        means[g] = state.group_stats(x[g], z[g])[1]
    p2 = 1.0 / (2 * n - 1)
    p4 = 3.0 / ((2 * n - 1) * (2 * n - 3))
    total = 0.0
    for _ in range(samples):
        perm = rng.permutation(2 * n)
        pairs = []
        for i in range(n):
            a, b = _majorana(int(perm[2 * i])), _majorana(int(perm[2 * i + 1]))
            pairs.append((a[0] ^ b[0], a[1] ^ b[1]))
        hit, weight = [], []
        for k in pairs:
            if k in index:
                hit.append(index[k])
                weight.append(1 / p2)
        for a, b in itertools.combinations(pairs, 2):
            k = (a[0] ^ b[0], a[1] ^ b[1])
            if k in index:
                hit.append(index[k])
                weight.append(1 / p4)
        if not hit:
            continue
        hit = np.array(hit)
        G, e = state.group_stats(x[hit], z[hit])
        C = R[hit] * np.array(weight)[:, None]
        total += np.sum(C * ((G + np.outer(e, e)) @ C))
    return float(total / samples - np.sum((R.T @ means) ** 2))


class NaturalOperators:
    """Force operators built with the natural connection (a stronger 'standard' baseline)."""

    def __init__(self, result):
        self.result = result
        self.prob = p = Problem(result.prob.name, result.prob.X, connection='natural')
        if result.transform is not None:
            p.dforce = combine(p.dforce, result.transform)
        x, z, coef, ident = pauli_coefficients(p.norb, p.dforce)
        keep = np.abs(coef).max(1) > 1e-9
        self.x, self.z, self.R = x[keep], z[keep], coef[keep]
        self.const = ident + np.array([t[2] for t in p.dforce])
        self.cache = {}

    def stats(self, kind):
        if kind not in self.cache:
            g = GROUPERS[kind](self.x, self.z, np.sqrt((self.R ** 2).sum(1)))
            self.cache[kind] = (g, stats_for(self.result.state, self.x, self.z, g))
        return self.cache[kind]

    def cost(self, kind):
        g, s = self.stats(kind)
        return cost_of(g, s, self.R)

    def force(self, kind):
        g, s = self.stats(kind)
        return -(means_of(g, s, self.R) + self.const)


def evaluate_geometry(name, X, shadows_samples=0, frame='cartesian', prob=None):
    """One benchmark record: the cost of every method on one geometry (measured on the exact state)."""
    T = None if frame == 'cartesian' else frames(name, X)[frame]
    r = GeometryResult(name, X, transform=T, prob=prob)
    p = r.prob
    cost = {}
    for kind in ('qwc', 'fc'):
        for which in ('standard', 'optimised'):
            cost[f'{which}:{kind}'] = r.groups[kind][which]['cost']
    df = double_factorised_cost(p, r.ci, p.dforce)
    cost['standard:df'] = df['plain']
    cost['standard:df-shifted'] = df['shifted']
    cost['optimised:df-shifted'] = double_factorised_cost(p, r.ci, r.optimised_integrals('fc'))['shifted']
    natural = NaturalOperators(r)
    for kind in ('qwc', 'fc'):
        cost[f'standard:natural-{kind}'] = natural.cost(kind)
    ndf = double_factorised_cost(p, r.ci, natural.prob.dforce)
    cost['standard:natural-df-shifted'] = ndf['shifted']
    if shadows_samples:
        cost['standard:shadows'] = shadows_cost(r, r.A, shadows_samples)
        cost['optimised:shadows'] = shadows_cost(r, r.groups['fc']['optimised']['R'], shadows_samples)
    # checks
    F = r.force('qwc', 'standard')
    df_F = -(df['means'] + np.array([t[2] for t in p.dforce]))
    weights = r.ci ** 2
    checks = dict(
        force_df_vs_pauli=float(np.abs(df_F - F).max()),
        force_natural_vs_symmetric=float(np.abs(natural.force('qwc') - F).max()),
        force_shift_on_exact=float(np.abs(r.force('qwc', 'optimised') - F).max()),
        force_shift_on_cisd=float(np.abs(
            means_of(r.groups['qwc']['optimised']['groups'],
                     stats_for(r.state_cisd, r.x, r.z, r.groups['qwc']['optimised']['groups']),
                     r.B @ r.groups['qwc']['optimised']['c'])).max()),
    )
    standard = {k: v for k, v in cost.items() if k.startswith('standard')}
    best_std = min(standard, key=standard.get)
    return dict(molecule=name, frame=frame, components=r.A.shape[1], qubits=2 * p.norb, X=np.array(X).tolist(), energy=r.E,
                cisd_error=r.E_cisd - r.E, hf_weight=float(weights.max()), cost=cost, checks=checks,
                best_standard=best_std,
                # headline method is fixed in advance: fully commuting groups with optimised operators
                saving_vs_best_standard=standard[best_std] / cost['optimised:fc'],
                saving_same_grouping_qwc=cost['standard:qwc'] / cost['optimised:qwc'],
                saving_same_grouping_fc=cost['standard:fc'] / cost['optimised:fc'])


# ----------------------------------------------------------------- ADAPT-VQE (a state a device can prepare)
def _excitation(n_qubits, occ, vir):
    """Index pairs and fermion signs for a+_vir a_occ - h.c."""
    idx = np.arange(1 << n_qubits, dtype=np.int64)
    om = sum(1 << q for q in occ)
    vm = sum(1 << q for q in vir)
    s = idx[((idx & om) == om) & ((idx & vm) == 0)]
    cur = s.copy()
    sign = np.ones(len(s))
    for q in list(occ) + list(vir)[::-1]:          # annihilate occ, then create vir
        sign *= 1 - 2 * (popcount(cur & ((1 << q) - 1)) % 2)
        cur ^= 1 << q
    return s, cur, sign


def _rotate(psi, ex, theta):
    s, t, sign = ex
    a, b = psi[s], psi[t]
    out = psi.copy()
    out[s] = np.cos(theta) * a - np.sin(theta) * sign * b
    out[t] = np.cos(theta) * b + np.sin(theta) * sign * a
    return out


def _generator(psi, ex):
    s, t, sign = ex
    out = np.zeros_like(psi)
    out[t] = sign * psi[s]
    out[s] = -sign * psi[t]
    return out


def adapt_vqe(prob, max_ops=40, grad_tol=2e-3, energy_tol=1.6e-3, e_exact=None, keep_path=False):
    """ADAPT-VQE with spin-conserving generalised singles and doubles (exact statevector)."""
    n = 2 * prob.norb
    x, z, coef, ident = pauli_coefficients(prob.norb, [(prob.h, prob.eri, 0.0)])
    idx = np.arange(1 << n, dtype=np.int64)
    par = 1 - 2 * (popcount(idx) % 2)
    rows, cols, vals = [], [], []
    for xv in np.unique(x):
        sel = x == xv
        src = idx ^ xv
        d = np.zeros(len(idx), complex)
        for zz, c in zip(z[sel], coef[sel, 0]):
            d += c * (1j ** int(popcount(xv & zz))) * par[src & zz]
        nz = np.abs(d.real) > 1e-12
        rows.append(idx[nz])
        cols.append(src[nz])
        vals.append(d.real[nz])
    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(1 << n,) * 2).tocsr()
    const = ident[0] + prob.econst
    spin = lambda q: q % 2
    pool = [((i,), (a,)) for i, a in itertools.combinations(range(n), 2) if spin(i) == spin(a)]
    for occ, vir in itertools.combinations(list(itertools.combinations(range(n), 2)), 2):
        if not set(occ) & set(vir) and sorted(map(spin, occ)) == sorted(map(spin, vir)):
            pool.append((occ, vir))
    exs = [_excitation(n, o, v) for o, v in pool]
    na, nb = prob.nelec
    hf = np.zeros(1 << n)
    hf[sum(1 << 2 * i for i in range(na)) | sum(1 << (2 * i + 1) for i in range(nb))] = 1

    def energy_grad(theta, chosen):
        psi = hf
        for k, t in zip(chosen, theta):
            psi = _rotate(psi, exs[k], t)
        lam = H @ psi
        E = psi @ lam
        grad = np.zeros(len(theta))
        for i in range(len(theta) - 1, -1, -1):
            grad[i] = 2 * lam @ _generator(psi, exs[chosen[i]])
            psi = _rotate(psi, exs[chosen[i]], -theta[i])
            lam = _rotate(lam, exs[chosen[i]], -theta[i])
        return E + const, grad

    chosen, theta, psi = [], np.zeros(0), hf
    E = float(hf @ (H @ hf) + const)
    path = []
    while len(chosen) < max_ops:
        if e_exact is not None and E - e_exact < energy_tol:
            break
        lam = H @ psi
        g = np.array([2 * lam @ _generator(psi, ex) for ex in exs])
        k = int(np.argmax(np.abs(g)))
        if abs(g[k]) < grad_tol:
            break
        chosen.append(k)
        res = minimize(energy_grad, np.append(theta, 0.0), args=(chosen,), jac=True, method='BFGS',
                       options=dict(gtol=1e-6, maxiter=500))
        theta, E = res.x, float(res.fun)
        psi = hf
        for kk, t in zip(chosen, theta):
            psi = _rotate(psi, exs[kk], t)
        if keep_path:
            path.append((len(chosen), E, psi.copy()))
    if keep_path:
        return path
    ops = [dict(occupied=list(pool[k][0]), virtual=list(pool[k][1]), theta=float(t)) for k, t in zip(chosen, theta)]
    return E, psi, ops


def approximate_state_test(name, X, max_ops=40):
    """Force error of both estimators when the measured state is not exact."""
    r = GeometryResult(name, X, groupings=('qwc',))
    exact = r.force('qwc', 'standard')
    E_a, psi_a, ops = adapt_vqe(r.prob, max_ops=max_ops, e_exact=r.E)
    states = {'HF': State(ci_to_statevector(truncated_ci_state(r.prob, 0)[1], r.prob.norb, r.prob.nelec)),
              'CISD': r.state_cisd, 'ADAPT-VQE': State(psi_a)}
    energies = {'HF': truncated_ci_state(r.prob, 0)[0], 'CISD': r.E_cisd, 'ADAPT-VQE': E_a}
    out = dict(molecule=name, X=np.array(X).tolist(), adapt_operators=len(ops), states={})
    for label, st in states.items():
        rec = dict(energy_error=energies[label] - r.E)
        for which in ('standard', 'optimised'):
            gr = r.groups['qwc'][which]
            s = stats_for(st, r.x, r.z, gr['groups'])
            F = -(means_of(gr['groups'], s, gr['R']) + r.const)
            rec[f'force_error_{which}'] = float(np.sqrt(np.mean((F - exact) ** 2)))
            rec[f'cost_{which}'] = cost_of(gr['groups'], s, gr['R'])
        out['states'][label] = rec
    return out


# ----------------------------------------------------------------- sampled-shot check
def sampled_variance(state_psi, x, z, groups, R, shots, repeats, rng):
    """Draw real qubit-wise measurement outcomes and return (total variance x shots, mean estimate)."""
    n = int(round(np.log2(len(state_psi))))
    idx = np.arange(1 << n, dtype=np.int64)
    par = 1 - 2 * (popcount(idx) % 2)
    s = []
    st = State(state_psi)
    for g in groups:
        G, _ = st.group_stats(x[g], z[g])
        s.append(np.sqrt(max(np.sum(R[g] * (G @ R[g])), 0.0)))
    alloc = np.maximum(np.round(shots * np.array(s) / sum(s)), 2).astype(int)
    est = np.zeros((repeats, R.shape[1]))
    for g, k in zip(groups, alloc):
        xm = np.bitwise_or.reduce(x[g])
        zm = np.bitwise_or.reduce(z[g])
        v = state_psi.astype(complex)
        for q in range(n):
            if not (xm >> q) & 1:
                continue
            t = v.reshape(-1, 2, 2 ** q)
            v0, v1 = t[:, 0].copy(), t[:, 1].copy()
            if (zm >> q) & 1:
                v1 = -1j * v1
            t[:, 0], t[:, 1] = (v0 + v1) / np.sqrt(2), (v0 - v1) / np.sqrt(2)
            v = t.reshape(-1)
        p = np.abs(v) ** 2
        p /= p.sum()
        signs = np.array([par[idx & m] for m in (x[g] | z[g])])
        est += rng.multinomial(k, p, size=repeats) @ (R[g].T @ signs).T / k
    return float(est.var(0, ddof=1).sum() * alloc.sum()), est.mean(0)


# ----------------------------------------------------------------- force model learning curves
def model_record(name, X):
    """Exact force and group covariances of both estimators, for the force model."""
    r = GeometryResult(name, X, groupings=('qwc',))
    nat = NaturalOperators(r)
    g, s = nat.stats('qwc')
    return dict(X=np.array(X), F=r.force('qwc', 'standard'),
                standard=r.covariances('qwc', 'standard'), optimised=r.covariances('qwc', 'optimised'),
                natural=np.array([nat.R[m].T @ G @ nat.R[m] for m, (G, _) in zip(g, s)]))


def _features(name, data, degree, scale):
    sym = MOLECULES[name]['sym']
    N = len(sym)
    pairs = list(itertools.combinations(range(N), 2))
    where = {p: i for i, p in enumerate(pairs)}
    perms = [p for p in itertools.permutations(range(N)) if all(sym[p[i]] == sym[i] for i in range(N))]
    maps = [[where[tuple(sorted((p[i], p[j])))] for i, j in pairs] for p in perms]
    orbits = {}
    for deg in range(1, degree + 1):
        for c in itertools.combinations_with_replacement(range(len(pairs)), deg):
            e = np.bincount(c, minlength=len(pairs))
            images = set()
            for m in maps:
                f = np.zeros_like(e)
                f[m] = e
                images.add(tuple(f))
            orbits[min(images)] = sorted(images)
    orbits = [np.array(v) for v in orbits.values()]
    n_internal = 1 if N == 2 else 3 * N - 6
    out = []
    for o in data:
        X = o['X']
        r = np.array([np.linalg.norm(X[i] - X[j]) for i, j in pairs])
        y = np.exp(-r / scale)
        dr = np.zeros((len(pairs), 3 * N))
        for k, (i, j) in enumerate(pairs):
            u = (X[i] - X[j]) / r[k]
            dr[k, 3 * i:3 * i + 3], dr[k, 3 * j:3 * j + 3] = u, -u
        dy = (-y[:, None] * dr) * BOHR / scale
        J = np.array([(np.prod(y ** ob, axis=1)[:, None] * (ob / y)).sum(0) @ dy for ob in orbits])
        U = np.linalg.svd(dr.T, full_matrices=False)[0][:, :n_internal]
        rec = dict(G=U.T @ (-J.T), U=U, F=o['F'], y=U.T @ o['F'])
        for key in [k for k in ('standard', 'natural', 'optimised', 'optimised_internal') if k in o]:
            C = np.einsum('ab,gac,cd->gbd', U, o[key], U)
            rec[key] = (C + C.transpose(0, 2, 1)) / 2
        out.append(rec)
    return out


def learning_curve(name, train, test, shots_list, degree=7, seeds=30, scales=(1.0, 2.0)):
    """Force MAE (mHa/bohr) of a permutation-invariant energy model fitted to simulated noisy forces."""
    n_val = len(test) // 3
    best_scale = None
    for scale in scales:                                    # chosen on noiseless validation error only
        data = _features(name, train + test, degree, scale)
        tr, te = data[:len(train)], data[len(train):]
        A = np.concatenate([o['G'] for o in tr])
        th = np.linalg.lstsq(A, np.concatenate([o['y'] for o in tr]), rcond=1e-7)[0]
        err = np.mean([np.abs(o['U'] @ (o['G'] @ th) - o['F']).mean() for o in te[:n_val]])
        if best_scale is None or err < best_scale[0]:
            best_scale = (err, scale, tr, te, th)
    _, scale, tr, te, th0 = best_scale
    val, test_ = te[:n_val], te[n_val:]
    _, s, Vt = np.linalg.svd(np.concatenate([o['G'] for o in tr]) / np.sqrt(len(tr)), full_matrices=False)
    T = Vt[s > 1e-5 * s[0]].T / s[s > 1e-5 * s[0]]
    for o in tr + te:
        o['G'] = o['G'] @ T
    k, P = tr[0]['G'].shape[0], T.shape[1]
    G = np.array([o['G'] for o in tr])
    Y = np.array([o['y'] for o in tr])
    phi = max(float(np.mean((np.einsum('iap,p->ia', G, np.linalg.lstsq(G.reshape(-1, P), Y.ravel(), rcond=1e-7)[0]) - Y) ** 2)), 1e-10)
    floor = 1000 * np.mean([np.abs(o['U'] @ (o['G'] @ np.linalg.lstsq(G.reshape(-1, P), Y.ravel(), rcond=1e-7)[0]) - o['F']).mean() for o in test_])
    rows = []
    for shots in shots_list:
        row = dict(molecule=name, shots=shots, scale=scale, parameters=P, noiseless_error=float(floor))
        for which in [k for k in ('standard', 'natural', 'optimised', 'optimised_internal') if k in tr[0]]:
            Sig = []
            for o in tr:
                v = np.sqrt(np.maximum(np.einsum('gaa->g', o[which]), 0))
                frac = v / v.sum()
                Sig.append(sum(c / (shots * f) for c, f in zip(o[which], frac) if f > 1e-9))
            Sig = np.array(Sig)
            w, V = np.linalg.eigh(Sig)
            half = V * np.sqrt(np.maximum(w, 0))[:, None, :]
            W = np.linalg.inv(Sig + phi * np.eye(k))
            A = np.einsum('iap,iab,ibq->pq', G, W, G, optimize=True)
            errs = []
            for seed in range(seeds):
                noise = np.einsum('iab,ib->ia', half, np.random.default_rng(100 + seed).standard_normal((len(tr), k)))
                b = np.einsum('iap,iab,ib->p', G, W, Y + noise, optimize=True)
                best = None
                for ridge in np.logspace(-8, 4, 13) * np.trace(A) / P * 1e-4:
                    th = np.linalg.solve(A + ridge * np.eye(P), b)
                    v = np.mean([np.abs(o['U'] @ (o['G'] @ th) - o['F']).mean() for o in val])
                    if best is None or v < best[0]:
                        best = (v, th)
                errs.append(1000 * np.mean([np.abs(o['U'] @ (o['G'] @ best[1]) - o['F']).mean() for o in test_]))
            row[which] = float(np.mean(errs))
            row[which + '_stderr'] = float(np.std(errs, ddof=1) / np.sqrt(len(errs)))
        rows.append(row)
    return rows


# ----------------------------------------------------------------- v2 studies
def sampled_group_cov(psi, x, z, g, shots, rng):
    """Estimate covariance and means of the strings in one QWC group from simulated shots."""
    n = int(round(np.log2(len(psi))))
    idx = np.arange(1 << n, dtype=np.int64)
    xm, zm = np.bitwise_or.reduce(x[g]), np.bitwise_or.reduce(z[g])
    v = psi.astype(complex)
    for q in range(n):
        if not (xm >> q) & 1:
            continue
        t = v.reshape(-1, 2, 2 ** q)
        v0, v1 = t[:, 0].copy(), t[:, 1].copy()
        if (zm >> q) & 1:
            v1 = -1j * v1
        t[:, 0], t[:, 1] = (v0 + v1) / np.sqrt(2), (v0 - v1) / np.sqrt(2)
        v = t.reshape(-1)
    p = np.abs(v) ** 2
    p /= p.sum()
    counts = rng.multinomial(shots, p)
    hit = np.flatnonzero(counts)
    w = counts[hit] / shots
    vals = 1 - 2 * (popcount(hit[None, :] & (x[g] | z[g])[:, None]) % 2)
    e = vals @ w
    G = (vals * w) @ vals.T - np.outer(e, e)
    return G * shots / max(shots - 1, 1), e


def surrogate_study(name, X, frame='internal', pilots=(100, 1000), seed=0):
    """Cost on the exact state when c is chosen from different surrogate covariances (union grouping)."""
    T = frames(name, X)[frame]
    r = GeometryResult(name, X, groupings=(), transform=T)
    p = r.prob
    psi = {'exact': r.state}
    for lvl, lab in ((0, 'HF'), (2, 'CISD'), (4, 'CISDTQ')):
        psi[lab] = State(ci_to_statevector(truncated_ci_state(p, lvl)[1], p.norb, p.nelec))
    out = dict(molecule=name, X=np.array(X).tolist(), hf_weight=float((r.ci ** 2).max()), results={})
    exact_psi = ci_to_statevector(r.ci, p.norb, p.nelec)
    rng = np.random.default_rng(seed)
    for kind in ('qwc', 'fc'):
        fn = GROUPERS[kind]
        g0 = fn(r.x, r.z, np.sqrt((r.A ** 2).sum(1)))
        std = cost_of(g0, stats_for(r.state, r.x, r.z, g0), r.A)
        g1 = fn(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
        ex = stats_for(r.state, r.x, r.z, g1)
        rec = dict(standard=std, groups=len(g1))
        for lab, st in psi.items():
            sc = ex if lab == 'exact' else stats_for(st, r.x, r.z, g1)
            c = optimise_gauge(g1, sc, r.A, r.B)
            rec[lab] = cost_of(g1, ex, r.A + r.B @ c)
            # how well this surrogate predicts the per-group noise of the standard operator
            s_true = np.array([np.sqrt(max(np.sum(r.A[g] * (G @ r.A[g])), 0)) for g, (G, _) in zip(g1, ex)])
            s_pred = np.array([np.sqrt(max(np.sum(r.A[g] * (G @ r.A[g])), 0)) for g, (G, _) in zip(g1, sc)])
            rec['sigma_error_' + lab] = float(np.abs(s_pred - s_true).sum() / s_true.sum())
        if kind == 'qwc':
            for m in pilots:      # adaptive: covariances estimated from m pilot shots per group on the device state
                sc = [sampled_group_cov(exact_psi, r.x, r.z, g, m, rng) for g in g1]
                c = optimise_gauge(g1, sc, r.A, r.B)
                rec[f'pilot{m}'] = cost_of(g1, ex, r.A + r.B @ c)
        out['results'][kind] = rec
    return out


def bias_study(name, X, frame='internal', max_ops=40):
    """Force error on approximate states, and the orbital gradient that sets the gauge shift."""
    T = frames(name, X)[frame]
    r = GeometryResult(name, X, groupings=('qwc',), transform=T)
    p = r.prob
    exact = r.force('qwc', 'standard')
    E_a, psi_a, ops = adapt_vqe(p, max_ops=max_ops, e_exact=r.E)
    E_hf, ci_hf = truncated_ci_state(p, 0)
    states = {'HF': (E_hf, State(ci_to_statevector(ci_hf, p.norb, p.nelec))), 'CISD': (r.E_cisd, r.state_cisd),
              'ADAPT-VQE': (E_a, State(psi_a))}
    gr_s, gr_o = r.groups['qwc']['standard'], r.groups['qwc']['optimised']
    out = dict(molecule=name, X=np.array(X).tolist(), adapt_operators=len(ops), states={})
    for lab, (E, st) in states.items():
        Fs = -(means_of(gr_s['groups'], stats_for(st, r.x, r.z, gr_s['groups']), gr_s['R']) + r.const)
        so = stats_for(st, r.x, r.z, gr_o['groups'])
        Fo = -(means_of(gr_o['groups'], so, gr_o['R']) + r.const)
        grad = means_of(gr_o['groups'], so, r.B)              # orbital gradient <phi|Q_pq|phi>
        shift = Fo - Fs                                       # = -c^T grad
        out['states'][lab] = dict(energy_error=E - r.E, error_standard=(Fs - exact).tolist(), error_optimised=(Fo - exact).tolist(),
                                  orbital_gradient_norm=float(np.linalg.norm(grad)), shift=shift.tolist())
    return out


def timing(name, X):
    """Wall-clock seconds of each classical step for one geometry (internal coordinates, FC grouping)."""
    t = {}
    t0 = time.time(); p = Problem(name, X); t['integrals_and_derivatives'] = time.time() - t0
    T = frames(name, X)['internal']; p.dforce = combine(p.dforce, T)
    t0 = time.time(); x, z, coef, ident = pauli_coefficients(p.norb, p.dforce + p.dgauge); t['pauli_operators'] = time.time() - t0
    keep = np.abs(coef).max(1) > 1e-9; x, z, coef = x[keep], z[keep], coef[keep]
    nf = len(p.dforce); A, B = coef[:, :nf], coef[:, nf:]
    t0 = time.time(); _, ci_c = truncated_ci_state(p, 2); t['cisd'] = time.time() - t0
    st = State(ci_to_statevector(ci_c, p.norb, p.nelec))
    t0 = time.time(); g1 = group_fc(x, z, np.sqrt((A ** 2).sum(1) + (B ** 2).sum(1))); t['grouping'] = time.time() - t0
    t0 = time.time(); sc = stats_for(st, x, z, g1); t['surrogate_covariances'] = time.time() - t0
    t0 = time.time(); c = optimise_gauge(g1, sc, A, B); t['irls'] = time.time() - t0
    t0 = time.time(); e, ci = fci_state(p); t['fci_reference_not_needed_in_practice'] = time.time() - t0
    return dict(molecule=name, qubits=2 * p.norb, strings=int(len(x)), gauge_operators=B.shape[1], components=nf, groups=len(g1),
                cisd_determinants=int((np.abs(ci_c) > 0).sum()), seconds=t)


def model_record_v2(name, X):
    """As model_record, plus operators optimised for internal coordinates (stored back in 3N space)."""
    rec = model_record(name, X)
    U = frames(name, X)['internal']
    r = GeometryResult(name, X, groupings=('qwc',), transform=U)
    Ci = r.covariances('qwc', 'optimised')
    rec['optimised_internal'] = np.einsum('ia,gab,jb->gij', U, Ci, U)
    return rec


def df_native(r, state_ci, starts=None, maxiter=60):
    """Choose gauge coefficients for each component to minimise the shifted double-factorised cost directly
    (non-convex; L-BFGS with numerical gradients, started from zero and from the Pauli-optimised c)."""
    p = r.prob
    K = len(p.dgauge)
    best_c = np.zeros((K, len(p.dforce)))
    for x, (h0, g0, c0) in enumerate(p.dforce):
        def f(c):
            h = h0 + sum(c[k] * p.dgauge[k][0] for k in range(K))
            g = g0 + sum(c[k] * p.dgauge[k][1] for k in range(K))
            return np.sqrt(double_factorised_cost(p, state_ci, [(h, g, c0)])['shifted'])
        cands = [np.zeros(K)] + ([s[:, x] for s in starts] if starts else [])
        best = None
        for c_init in cands:
            res = minimize(f, c_init, method='L-BFGS-B', options=dict(maxiter=maxiter, eps=1e-4))
            if best is None or res.fun < best[0]:
                best = (res.fun, res.x)
        best_c[:, x] = best[1]
    trip = []
    for x, (h0, g0, c0) in enumerate(p.dforce):
        c = best_c[:, x]
        trip.append((h0 + sum(c[k] * p.dgauge[k][0] for k in range(K)), g0 + sum(c[k] * p.dgauge[k][1] for k in range(K)), c0))
    return best_c, trip



def convergence_study(name, X, steps=(1, 2, 4, 8, 12, 16, 24, 32)):
    """Force errors of both estimators along an ADAPT-VQE run (internal components)."""
    T = frames(name, X)['internal']
    r = GeometryResult(name, X, groupings=('qwc',), transform=T)
    exact = r.force('qwc', 'standard')
    path = adapt_vqe(r.prob, max_ops=max(steps), grad_tol=1e-6, energy_tol=0.0, e_exact=r.E, keep_path=True)
    gs, go = r.groups['qwc']['standard'], r.groups['qwc']['optimised']
    out = []
    for k, E, psi in path:
        if k not in steps:
            continue
        st = State(psi)
        so = stats_for(st, r.x, r.z, go['groups'])
        Fs = -(means_of(gs['groups'], stats_for(st, r.x, r.z, gs['groups']), gs['R']) + r.const)
        Fo = -(means_of(go['groups'], so, go['R']) + r.const)
        grad = means_of(go['groups'], so, r.B)
        out.append(dict(ops=k, energy_error=E - r.E, err_std=float(np.linalg.norm(Fs - exact)), err_opt=float(np.linalg.norm(Fo - exact)),
                        grad=float(np.linalg.norm(grad)), components=len(exact)))
    return dict(molecule=name, X=np.array(X).tolist(), path=out)


# ================================================================= v4 additions
# Practical (surrogate-only) evaluation, a no-loss fallback, per-component budgets, linear molecules,
# sampled fully-commuting measurement, and an independent convex check.

def frames(name, X, tol=1e-6):
    """Orthonormal bases of R^3N: internal, translation, rotation. Internal dimension is the numerical rank of
    the interatomic-distance Jacobian (3N-6, or 3N-5 for a linear molecule)."""
    N = len(MOLECULES[name]['sym'])
    X = np.asarray(X)
    pairs = list(itertools.combinations(range(N), 2))
    dr = np.zeros((len(pairs), 3 * N))
    for k, (i, j) in enumerate(pairs):
        u = (X[i] - X[j]) / np.linalg.norm(X[i] - X[j])
        dr[k, 3 * i:3 * i + 3], dr[k, 3 * j:3 * j + 3] = u, -u
    U_all, sv, _ = np.linalg.svd(dr.T, full_matrices=False)
    rank = int((sv > tol * sv[0]).sum())
    centred = X - X.mean(0)
    linear = np.linalg.matrix_rank(centred, tol=1e-6) <= 1
    expected = 3 * N - (5 if linear else 6) if N > 2 else 1
    assert rank == expected, (name, rank, expected)
    U = U_all[:, :rank]
    Tr = np.kron(np.ones((N, 1)), np.eye(3)) / np.sqrt(N)
    P = np.eye(3 * N) - U @ U.T - Tr @ Tr.T
    w, V = np.linalg.eigh(P)
    Rot = V[:, w > 0.5]
    assert Rot.shape[1] == (2 if linear else 3)
    return dict(internal=U, translation=Tr, rotation=Rot, rank=rank, linear=bool(linear),
                smallest_singular_value=float(sv[rank - 1] / sv[0]))


def _sigma(groups, stats, R):
    return np.array([np.sqrt(max(np.sum(R[g] * (G @ R[g])), 0.0)) for g, (G, _) in zip(groups, stats)])


def practical_cost(groups, stats_true, stats_pred, R):
    """Cost when shots are split by the predicted (surrogate) noise but measured on the true state:
    (sum sigma_pred) * sum(sigma_true^2 / sigma_pred). Equals cost_of when the prediction is exact."""
    st, sp = _sigma(groups, stats_true, R), _sigma(groups, stats_pred, R)
    sp = np.maximum(sp, 1e-6 * max(sp.sum(), 1e-30))
    return float(sp.sum() * np.sum(st ** 2 / sp))


def budget_pauli(groups, stats_true, stats_pred, R, eps):
    """Shots so that EVERY component has standard error <= eps, with shots split by predicted group noise."""
    sp = np.maximum(_sigma(groups, stats_pred, R), 1e-12)
    v = np.array([np.einsum('ix,ij,jx->x', R[g], G, R[g]) for g, (G, _) in zip(groups, stats_true)])   # groups x comps
    per = sp.sum() * (v / sp[:, None]).sum(0)
    return float(per.max() / eps ** 2)


def df_components(prob, ci, triples):
    """Per-component shifted (and plain) double-factorised sum of standard deviations (oracle allocation)."""
    out = [double_factorised_cost(prob, ci, [t]) for t in triples]
    return np.sqrt([o['shifted'] for o in out]), np.sqrt([o['plain'] for o in out])


def _build_v4(self, kind):
    """Groupings and gauge coefficients chosen from the CISD state only, with a no-loss fallback:
    the standard operator on its own grouping is always a candidate, so the predicted cost never rises."""
    fn = GROUPERS[kind]
    x, z, A, B = self.x, self.z, self.A, self.B
    rec = {}
    g0 = fn(x, z, np.sqrt((A ** 2).sum(1)))
    s0, s0c = stats_for(self.state, x, z, g0), stats_for(self.state_cisd, x, z, g0)
    rec['standard'] = dict(groups=g0, stats=s0, pred=s0c, R=A, cost=cost_of(g0, s0, A))
    cands = [(cost_of(g0, s0c, A), 'fallback', g0, A, np.zeros((B.shape[1], A.shape[1])), s0c)]
    g1 = fn(x, z, np.sqrt((A ** 2).sum(1) + (B ** 2).sum(1)))
    sc = stats_for(self.state_cisd, x, z, g1)
    c = optimise_gauge(g1, sc, A, B)
    R = A + B @ c
    R[np.abs(R) < 1e-10] = 0
    cands.append((cost_of(g1, sc, R), 'union', g1, R, c, sc))
    g2 = fn(x, z, np.sqrt((R ** 2).sum(1)))
    sc2 = stats_for(self.state_cisd, x, z, g2)
    cands.append((cost_of(g2, sc2, R), 'regroup', g2, R, c, sc2))
    _, choice, g, R, c, sp = min(cands, key=lambda t: t[0])
    s = s0 if choice == 'fallback' else stats_for(self.state, x, z, g)
    rec['optimised'] = dict(groups=g, stats=s, pred=sp, R=R, c=c, cost=cost_of(g, s, R), choice=choice,
                            union_cost_exact=cost_of(g1, stats_for(self.state, x, z, g1), A + B @ c))
    self.groups[kind] = rec


GeometryResult._build = _build_v4


def pilot_fit(r, m, rng):
    """Adaptive variant (QWC): covariances from m pilot shots per group on the device state fix c and the shot split."""
    psi = ci_to_statevector(r.ci, r.prob.norb, r.prob.nelec)
    g1 = group_qwc(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
    sp = [sampled_group_cov(psi, r.x, r.z, g, m, rng) for g in g1]
    c = optimise_gauge(g1, sp, r.A, r.B)
    R = r.A + r.B @ c
    st = stats_for(r.state, r.x, r.z, g1)
    return dict(groups=g1, stats=st, pred=sp, R=R, overhead=m * len(g1), cost=practical_cost(g1, st, sp, R))


def evaluate_geometry_v4(name, X, eps=1e-3, pilot=100, seed=0, prob=None):
    """One record: oracle and practical costs and per-component shot budgets, internal components."""
    F = frames(name, X)
    r = GeometryResult(name, X, transform=F['internal'], prob=prob)
    p = r.prob
    m = r.A.shape[1]
    oracle, practical, budget = {}, {}, {}
    for kind in ('qwc', 'fc'):
        for which in ('standard', 'optimised'):
            g = r.groups[kind][which]
            oracle[f'{which}:{kind}'] = g['cost']
            practical[f'{which}:{kind}'] = practical_cost(g['groups'], g['stats'], g['pred'], g['R'])
            budget[f'{which}:{kind}'] = budget_pauli_minimax(g['groups'], g['stats'], g['pred'], g['R'], eps)
            budget[f'{which}:{kind}:oracle'] = budget_pauli_minimax(g['groups'], g['stats'], g['stats'], g['R'], eps)
    nat = NaturalOperators(r)
    for kind in ('qwc', 'fc'):
        gg, ss = nat.stats(kind)
        oracle[f'standard:natural-{kind}'] = cost_of(gg, ss, nat.R)
        budget[f'standard:natural-{kind}:oracle'] = budget_pauli_minimax(gg, ss, ss, nat.R, eps)
    for lab, trip in (('standard:df', p.dforce), ('standard:natural-df', nat.prob.dforce), ('optimised:df', r.optimised_integrals('fc'))):
        sh, pl = df_components(p, r.ci, trip)
        oracle[lab + '-shifted'] = float(sh.sum() ** 2)
        budget[lab + '-shifted:oracle'] = float((sh ** 2).sum() / eps ** 2)
        if lab == 'standard:df':
            oracle['standard:df'] = float(pl.sum() ** 2)
            budget['standard:df:oracle'] = float((pl ** 2).sum() / eps ** 2)
    pf = pilot_fit(r, pilot, np.random.default_rng(seed)) if pilot else None
    if pf:
        practical['pilot:qwc'] = pf['cost']
        budget['pilot:qwc'] = budget_pauli_minimax(pf['groups'], pf['stats'], pf['pred'], pf['R'], eps) + pf['overhead']
        budget['pilot:qwc:overhead'] = pf['overhead']
    std_oracle = {k: v for k, v in oracle.items() if k.startswith('standard')}
    std_budget = {k: v for k, v in budget.items() if k.startswith('standard')}
    ours_pr = {k: v for k, v in practical.items() if not k.startswith('standard')}
    ours_bud = {k: v for k, v in budget.items() if k.startswith(('optimised:qwc', 'optimised:fc', 'pilot:qwc')) and not k.endswith(('oracle', 'overhead'))}
    exact = r.force('qwc', 'standard')
    checks = dict(shift_on_exact=float(max(np.abs(r.force(k, 'optimised') - exact).max() for k in ('qwc', 'fc'))),
                  natural_vs_lowdin=float(np.abs(nat.force('qwc') - exact).max()),
                  internal_rank=F['rank'], linear=F['linear'], smallest_singular_value=F['smallest_singular_value'])
    return dict(molecule=name, qubits=2 * p.norb, components=m, X=np.array(X).tolist(), hf_weight=float((r.ci ** 2).max()),
                cisd_error=r.E_cisd - r.E, choice={k: r.groups[k]['optimised']['choice'] for k in ('qwc', 'fc')},
                union_exact_vs_standard={k: r.groups[k]['standard']['cost'] / r.groups[k]['optimised']['union_cost_exact'] for k in ('qwc', 'fc')},
                oracle=oracle, practical=practical, budget=budget, checks=checks,
                best_standard=min(std_oracle, key=std_oracle.get),
                saving_practical_vs_best_oracle=min(std_oracle.values()) / min(ours_pr.values()),
                saving_oracle_vs_best_oracle=min(std_oracle.values()) / min(v for k, v in oracle.items() if k.startswith('optimised')),
                budget_best_standard=min(std_budget.values()), budget_ours=min(ours_bud.values()),
                budget_ours_cisd_only=min(budget['optimised:qwc'], budget['optimised:fc']),
                saving_same_practical={k: oracle[f'standard:{k}'] / practical[f'optimised:{k}'] for k in ('qwc', 'fc')})


# ----------------------------------------------------------------- sampled fully-commuting measurement
def _pmul(x1, z1, x2, z2):
    """H(x1,z1) H(x2,z2) = w H(x1^x2, z1^z2); returns (x, z, w) with w = +-1 for commuting strings."""
    x3, z3 = x1 ^ x2, z1 ^ z2
    power = (int(popcount(x1 & z1)) + int(popcount(x2 & z2)) - int(popcount(x3 & z3)) + 2 * int(popcount(z1 & x2))) % 4
    w = 1j ** power
    assert abs(w.imag) < 1e-12, 'strings do not commute'
    return x3, z3, int(round(w.real))


def _mean_string(psi, par, idx, x, z):
    src = idx ^ x
    return float(np.real((1j) ** (int(popcount(x & z)) % 4) * np.dot(par[src & z] * psi[src], psi)))


def fc_joint_distribution(psi, x, z):
    """Joint distribution of a set of commuting Pauli strings: generators by GF(2) elimination, expectations of
    all 2^k generator products, and a Walsh-Hadamard transform. Returns (p over 2^k outcomes, values[k_out, strings])."""
    n = int(round(np.log2(len(psi))))
    idx = np.arange(1 << n, dtype=np.int64)
    par = (1 - 2 * (popcount(idx) % 2)).astype(float)
    vec = [int(a) | (int(b) << n) for a, b in zip(x, z)]
    basis, comb = [], []                  # reduced basis vectors and which generators they contain
    gens = []
    expr = []
    for v in vec:
        cur, mask = v, 0
        for bv, bm in zip(basis, comb):
            if cur ^ bv < cur:
                cur ^= bv
                mask ^= bm
        if cur:
            j = len(gens)
            gens.append(v)
            basis.append(cur)
            comb.append(mask ^ (1 << j))
            # keep basis in decreasing leading-bit order for elimination
            order = np.argsort([-b.bit_length() for b in basis], kind='stable')
            basis = [basis[i] for i in order]
            comb = [comb[i] for i in order]
            cur, mask = 0, 1 << j
            expr.append(mask)
        else:
            expr.append(mask)
    # recompute each string's generator mask exactly by elimination against final basis
    expr = []
    for v in vec:
        cur, mask = v, 0
        for bv, bm in zip(basis, comb):
            if cur ^ bv < cur:
                cur ^= bv
                mask ^= bm
        assert cur == 0
        expr.append(mask)
    k = len(gens)
    mask_n = (1 << n) - 1
    gx = [g & mask_n for g in gens]
    gz = [g >> n for g in gens]
    px, pz, w = np.zeros(1 << k, np.int64), np.zeros(1 << k, np.int64), np.ones(1 << k, int)
    for b in range(1, 1 << k):
        j = (b & -b).bit_length() - 1
        a = b ^ (1 << j)
        px[b], pz[b], ww = _pmul(int(px[a]), int(pz[a]), gx[j], gz[j])
        w[b] = w[a] * ww
    e = np.array([w[b] * _mean_string(psi, par, idx, int(px[b]), int(pz[b])) for b in range(1 << k)])
    # Walsh-Hadamard: p(s) = 2^-k sum_b (-1)^{s.b} e_b
    p = e.copy()
    h = 1
    while h < len(p):
        p = p.reshape(-1, 2, h)
        p = np.stack([p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]], 1).reshape(-1)
        h *= 2
    p = p / (1 << k)
    assert p.min() > -1e-9 and abs(p.sum() - 1) < 1e-9, (p.min(), p.sum())
    p = np.clip(p, 0, None)
    p /= p.sum()
    s = np.arange(1 << k)
    vals = np.array([w[c] * (1 - 2 * (popcount(s & c) % 2)) for c in expr]).T          # outcomes x strings
    return p, vals


def sampled_fc_check(name, X, total_shots=200000, repeats=200, seed=0):
    """Draw simulated FC measurement outcomes for standard and optimised operators; compare with prediction."""
    rng = np.random.default_rng(seed)
    r = GeometryResult(name, X, groupings=('fc',), transform=frames(name, X)['internal'])
    psi = ci_to_statevector(r.ci, r.prob.norb, r.prob.nelec)
    exact = r.force('fc', 'standard')
    out = {}
    for which in ('standard', 'optimised'):
        g = r.groups['fc'][which]
        sp = np.maximum(_sigma(g['groups'], g['pred'], g['R']), 1e-12)
        alloc = np.maximum(np.round(total_shots * sp / sp.sum()), 2).astype(int)
        est = np.zeros((repeats, r.A.shape[1]))
        for grp, k in zip(g['groups'], alloc):
            pr, vals = fc_joint_distribution(psi, r.x[grp], r.z[grp])
            V = vals @ g['R'][grp]                         # outcomes x components
            est += rng.multinomial(k, pr, size=repeats) @ V / k
        F = -(est + r.const)
        out[which] = dict(predicted=practical_cost(g['groups'], g['stats'], g['pred'], g['R']),
                          sampled=float(est.var(0, ddof=1).sum() * alloc.sum()),
                          mean_error=float(np.abs(F.mean(0) - exact).max()),
                          mean_error_sigmas=float((np.abs(F.mean(0) - exact) / (F.std(0, ddof=1) / np.sqrt(repeats))).max()))
    return dict(molecule=name, X=np.array(X).tolist(), result=out)


# ----------------------------------------------------------------- independent convex check
def convex_check(name, X, kind='fc'):
    """Solve the gauge problem (CISD covariances, union grouping) with IRLS and with an SOCP solver (cvxpy)."""
    import cvxpy as cp
    r = GeometryResult(name, X, groupings=(), transform=frames(name, X)['internal'])
    fn = GROUPERS[kind]
    g1 = fn(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
    sc = stats_for(r.state_cisd, r.x, r.z, g1)
    t = time.time(); c_irls = optimise_gauge(g1, sc, r.A, r.B); t_irls = time.time() - t
    phi = lambda c: sum(np.sqrt(max(np.sum((r.A[g] + r.B[g] @ c) * (G @ (r.A[g] + r.B[g] @ c))), 0)) for g, (G, _) in zip(g1, sc))
    C = cp.Variable(c_irls.shape)
    terms = []
    for g, (G, _) in zip(g1, sc):
        w, V = np.linalg.eigh((G + G.T) / 2)
        keep = w > 1e-12 * max(w.max(), 1e-30)
        if not keep.any():
            continue
        L = (V[:, keep] * np.sqrt(w[keep])).T              # G = L^T L
        terms.append(cp.norm(L @ (r.A[g] + r.B[g] @ C), 'fro'))
    prob = cp.Problem(cp.Minimize(sum(terms)))
    t = time.time(); prob.solve(solver=cp.CLARABEL if 'CLARABEL' in cp.installed_solvers() else None); t_socp = time.time() - t
    zero_groups = int(sum(np.sum(r.A[g] * (G @ r.A[g])) < 1e-20 for g, (G, _) in zip(g1, sc)))
    return dict(molecule=name, kind=kind, irls=phi(c_irls), socp=float(prob.value), at_zero=phi(np.zeros_like(c_irls)),
                rel_gap=(phi(c_irls) - prob.value) / prob.value, seconds_irls=t_irls, seconds_socp=t_socp,
                groups=len(g1), variables=int(c_irls.size), zero_noise_groups_standard=zero_groups)


def rotation_check(name, X, seed=0):
    """Costs for a geometry and a rigidly rotated copy (internal components)."""
    Q = _rotation(np.random.default_rng(1000 + seed))
    out = {}
    for lab, Y in (('original', np.asarray(X)), ('rotated', np.asarray(X) @ Q.T)):
        r = GeometryResult(name, Y, transform=frames(name, Y)['internal'])
        out[lab] = {f'{w}:{k}': r.groups[k][w]['cost'] for k in ('qwc', 'fc') for w in ('standard', 'optimised')}
        out[lab]['force_norm'] = float(np.linalg.norm(r.force('qwc', 'standard')))
    out['max_rel_diff'] = max(abs(out['rotated'][k] / out['original'][k] - 1) for k in out['original'])
    return dict(molecule=name, **out)


def budget_pauli_minimax(groups, stats_true, stats_pred, R, eps):
    """Fewest shots so that every component's standard error is <= eps. Shots per group are found by convex
    optimisation (min sum S_g s.t. sum_g v_gx / S_g <= eps^2 for all x) using PREDICTED variances, then scaled
    until the TRUE variances meet the target."""
    import cvxpy as cp
    vp = np.array([np.einsum('ix,ij,jx->x', R[g], G, R[g]) for g, (G, _) in zip(groups, stats_pred)])
    vt = np.array([np.einsum('ix,ij,jx->x', R[g], G, R[g]) for g, (G, _) in zip(groups, stats_true)])
    vp, vt = np.maximum(vp, 0), np.maximum(vt, 0)
    active = vp.sum(1) > 1e-14 * max(vp.sum(), 1e-30)
    S = np.zeros(len(groups))
    if active.any():
        a = vp[active] / eps ** 2
        y = cp.Variable(int(active.sum()), pos=True)       # y = 1/S
        cons = [a.T @ y <= 1]
        # minimise sum 1/y
        prob = cp.Problem(cp.Minimize(cp.sum(cp.inv_pos(y))), cons)
        prob.solve(solver=cp.CLARABEL)
        S[active] = 1 / np.maximum(y.value, 1e-300)
    # groups predicted noiseless but truly noisy get a small floor
    S = np.maximum(S, 1e-3 * max(S.max(), 1.0))
    var_true = (vt / S[:, None]).sum(0)
    return float(S.sum() * max(var_true.max() / eps ** 2, 0.0))


def budget_pauli_minimax(groups, stats_true, stats_pred, R, eps, iters=400, lr=0.5):
    """Fewest shots so that every component's standard error is <= eps (replaces the cvxpy version).
    Shots per group are Neyman-allocated on a weighted variance sum_x lam_x v_gx; the weights lam are tuned by
    exponentiated-gradient steps on the PREDICTED variances (uniform lam = the trace allocation, so this is never
    worse than budget_pauli). The chosen split is then checked against the TRUE variances."""
    vp = np.maximum(np.array([np.einsum('ix,ij,jx->x', R[g], G, R[g]) for g, (G, _) in zip(groups, stats_pred)]), 0)
    vt = np.maximum(np.array([np.einsum('ix,ij,jx->x', R[g], G, R[g]) for g, (G, _) in zip(groups, stats_true)]), 0)
    m = vp.shape[1]
    lam = np.ones(m) / m
    floor = 1e-9

    def split(l):
        w = np.sqrt(vp @ l)
        w = np.maximum(w, floor * max(w.max(), 1e-30))
        return w / w.sum()

    best = (np.inf, split(lam))
    for _ in range(iters):
        S = split(lam)
        var = (vp / S[:, None]).sum(0)
        if var.max() < best[0]:
            best = (var.max(), S)
        lam = lam * np.exp(lr * var / var.max())
        lam /= lam.sum()
    S = best[1]
    return float((vt / S[:, None]).sum(0).max() / eps ** 2)



# ================================================================= v5 additions
def df_terms(prob, ci, triple, shifts=None):
    """Standard deviations of every term of the shifted double-factorised measurement of one operator.
    Shifts are optimised on `ci` when not given (so a surrogate can choose them and the exact state score them).
    Returns (sigmas, shifts): sigmas[0] is the one-body part, sigmas[1:] the squared factors (times |lambda|/2)."""
    n = prob.norb
    ci = ci.reshape(cistring.num_strings(n, prob.nelec[0]), -1)
    apply = lambda M, v: np.asarray(direct_spin1.contract_1e(M, v, n, prob.nelec))
    h, g, _ = triple
    h1 = h - 0.5 * np.einsum('prrq->pq', g)
    v = apply(h1, ci)
    v0 = (v - np.sum(v * ci) * ci).ravel()
    G2 = g.reshape(n * n, n * n)
    lam, U = np.linalg.eigh((G2 + G2.T) / 2)
    lin, quad, lk = [], [], []
    for l, u in zip(lam, U.T):
        if abs(l) < 1e-7:
            continue
        M = u.reshape(n, n)
        M = (M + M.T) / 2
        a = apply(M, ci)
        aa = apply(M, a)
        m1, m2, m3, m4 = np.sum(a * ci), np.sum(a * a), np.sum(a * aa), np.sum(aa * aa)
        quad.append((max(m4 - m2 * m2, 0.0), m3 - m2 * m1, max(m2 - m1 * m1, 0.0)))
        lin.append((a - m1 * ci).ravel())
        lk.append(l)
    lk = np.array(lk)
    q = np.array(quad).reshape(-1, 3)
    V = np.array(lin) if lin else np.zeros((0, v0.size))
    Gm, gv, g00 = V @ V.T, V @ v0, v0 @ v0

    def parts(s):
        ls = lk * s
        var1 = max(g00 + 2 * ls @ gv + ls @ Gm @ ls, 0.0)
        var2 = np.maximum(q[:, 0] - 4 * s * q[:, 1] + 4 * s * s * q[:, 2], 0.0)
        return np.sqrt(var1), 0.5 * np.abs(lk) * np.sqrt(var2)

    if shifts is None:
        def f(s):
            ls = lk * s
            var1 = max(g00 + 2 * ls @ gv + ls @ Gm @ ls, 0.0)
            var2 = np.maximum(q[:, 0] - 4 * s * q[:, 1] + 4 * s * s * q[:, 2], 0.0)
            s1, s2 = np.sqrt(var1 + 1e-12), np.sqrt(var2 + 1e-12)
            grad = lk * (gv + Gm @ ls) / s1 + 0.5 * np.abs(lk) * (-2 * q[:, 1] + 4 * s * q[:, 2]) / s2
            return s1 + 0.5 * np.abs(lk) @ s2, grad
        s0 = np.zeros(len(lk))
        res = minimize(f, s0, jac=True, method='L-BFGS-B', options=dict(maxiter=500))
        shifts = res.x if res.fun < f(s0)[0] else s0
    a, b = parts(shifts)
    return np.concatenate([[a], b]), shifts


def df_practical(prob, ci_exact, ci_surrogate, triples, eps=1e-3, shifted=True):
    """Practical shifted (or plain) double factorisation: shifts and the shot split chosen on the surrogate,
    scored on the exact state. Returns per-component budget, total-variance cost, and the oracle versions."""
    pred, true, orac = [], [], []
    for t in triples:
        sp, sh = df_terms(prob, ci_surrogate, t, None if shifted else np.zeros(0) if False else None)
        if not shifted:
            sp, sh = df_terms(prob, ci_surrogate, t, np.zeros(len(sp) - 1))
        st, _ = df_terms(prob, ci_exact, t, sh)
        so, _ = df_terms(prob, ci_exact, t, None if shifted else np.zeros(len(sp) - 1))
        pred.append(np.maximum(sp, 1e-12)); true.append(st); orac.append(so)
    bud = sum(p.sum() * np.sum(t ** 2 / p) for p, t in zip(pred, true)) / eps ** 2
    bud_or = sum(o.sum() ** 2 for o in orac) / eps ** 2
    P, T = np.concatenate(pred), np.concatenate(true)
    return dict(budget=float(bud), budget_oracle=float(bud_or), cost=float(P.sum() * np.sum(T ** 2 / P)),
                cost_oracle=float(sum(o.sum() for o in orac) ** 2))


def practical_record(name, X, eps=1e-3, prob=None, natural_pauli=True):
    """Practical (CISD-chosen) budgets for every double-factorised scheme and the natural-connection Pauli schemes."""
    U = frames(name, X)['internal']
    r = GeometryResult(name, X, groupings=('fc',), transform=U, prob=prob)
    p = r.prob
    nat = NaturalOperators(r)
    out = {}
    for lab, trip, sh in (('standard:df', p.dforce, False), ('standard:df-shifted', p.dforce, True),
                          ('standard:natural-df-shifted', nat.prob.dforce, True), ('optimised:df-shifted', r.optimised_integrals('fc'), True)):
        out[lab] = df_practical(p, r.ci, r.ci_cisd, trip, eps, sh)
    for kind in (('qwc', 'fc') if natural_pauli else ()):
        g = GROUPERS[kind](nat.x, nat.z, np.sqrt((nat.R ** 2).sum(1)))
        st, sp = stats_for(r.state, nat.x, nat.z, g), stats_for(r.state_cisd, nat.x, nat.z, g)
        out[f'standard:natural-{kind}'] = dict(budget=budget_pauli_minimax(g, st, sp, nat.R, eps), cost=practical_cost(g, st, sp, nat.R),
                                               budget_oracle=budget_pauli_minimax(g, st, st, nat.R, eps), cost_oracle=cost_of(g, st, nat.R))
    return dict(molecule=name, X=np.array(X).tolist(), schemes=out)


def pi_orientation_test(name, X, angles=8, seed=0):
    """Rotate the reference orbitals within each degenerate pair (e.g. the two pi orbitals of N2) at a FIXED geometry
    and report how the costs change: a purely conventional choice that alters the Pauli representation."""
    U = frames(name, X)['internal']
    out = []
    for k, th in enumerate(np.linspace(0, np.pi / 2, angles, endpoint=False)):
        def rot(C, e, th=th):
            C = C.copy()
            used = set()
            for i in range(len(e)):
                for j in range(i + 1, len(e)):
                    if i in used or j in used or abs(e[i] - e[j]) > 1e-5:
                        continue
                    c, s_ = np.cos(th), np.sin(th)
                    C[:, [i, j]] = C[:, [i, j]] @ np.array([[c, -s_], [s_, c]])
                    used |= {i, j}
            return C
        prob = Problem(name, X, mo_rotation=rot)
        r = GeometryResult(name, X, transform=U, prob=prob)
        rec = {f'{w}:{k_}': r.groups[k_][w]['cost'] for k_ in ('qwc', 'fc') for w in ('standard', 'optimised')}
        for k_ in ('qwc', 'fc'):
            for w in ('standard', 'optimised'):
                g = r.groups[k_][w]
                rec[f'budget:{w}:{k_}'] = budget_pauli_minimax(g['groups'], g['stats'], g['pred'], g['R'], 1e-3)
        sh = df_components(prob, r.ci, prob.dforce)[0]
        so = df_components(prob, r.ci, r.optimised_integrals('fc'))[0]
        rec['budget:standard:df-shifted'] = float(np.sum(sh ** 2)) / 1e-6
        rec['budget:optimised:df-shifted'] = float(np.sum(so ** 2)) / 1e-6
        rec['mo_energies'] = prob.mo_energy.tolist() if hasattr(prob, 'mo_energy') else None
        rec['force'] = float(r.force('qwc', 'standard')[0])
        rec['angle'] = float(th)
        out.append(rec)
    return dict(molecule=name, X=np.array(X).tolist(), scan=out)


def pilot_diagnosis(name, X, m=100, seed=0):
    """Separate the two uses of pilot shots: fitting c, and splitting shots. Total-variance costs, QWC, union grouping."""
    U = frames(name, X)['internal']
    r = GeometryResult(name, X, groupings=(), transform=U)
    psi = ci_to_statevector(r.ci, r.prob.norb, r.prob.nelec)
    g1 = group_qwc(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
    rng = np.random.default_rng(seed)
    sp = [sampled_group_cov(psi, r.x, r.z, g, m, rng) for g in g1]
    st = stats_for(r.state, r.x, r.z, g1)
    sc = stats_for(r.state_cisd, r.x, r.z, g1)
    c_p, c_c, c_e = optimise_gauge(g1, sp, r.A, r.B), optimise_gauge(g1, sc, r.A, r.B), optimise_gauge(g1, st, r.A, r.B)
    R = lambda c: r.A + r.B @ c
    g0 = group_qwc(r.x, r.z, np.sqrt((r.A ** 2).sum(1)))
    std = cost_of(g0, stats_for(r.state, r.x, r.z, g0), r.A)
    sizes = np.array([len(g) for g in g1])
    return dict(molecule=name, groups=len(g1), largest_group=int(sizes.max()), mean_group=float(sizes.mean()), standard_oracle=std,
                c_exact_split_exact=cost_of(g1, st, R(c_e)), c_pilot_split_exact=cost_of(g1, st, R(c_p)),
                c_pilot_split_pilot=practical_cost(g1, st, sp, R(c_p)), c_cisd_split_cisd=practical_cost(g1, st, sc, R(c_c)),
                c_exact_split_pilot=practical_cost(g1, st, sp, R(c_e)),
                b_standard_own=budget_pauli_minimax(g0, stats_for(r.state, r.x, r.z, g0), stats_for(r.state_cisd, r.x, r.z, g0), r.A, 1e-3),
                b_c_exact_split_exact=budget_pauli_minimax(g1, st, st, R(c_e), 1e-3),
                b_c_pilot_split_exact=budget_pauli_minimax(g1, st, st, R(c_p), 1e-3),
                b_c_pilot_split_pilot=budget_pauli_minimax(g1, st, sp, R(c_p), 1e-3),
                b_c_cisd_split_cisd=budget_pauli_minimax(g1, st, sc, R(c_c), 1e-3),
                b_overhead=float(m * len(g1)))


def pilot_v5(name, X, m=100, seed=0, eps=1e-3):
    """Pilot route with the same regroup-and-fallback as the CISD route. Round 1: m shots per group of the union
    grouping fit c. Round 2: m shots per group of the regrouped optimised operator. Round 3: m shots per group of the
    standard operator's own grouping. The candidate with the smallest pilot-predicted budget is used; all pilot shots count."""
    U = frames(name, X)['internal']
    r = GeometryResult(name, X, groupings=(), transform=U)
    psi = ci_to_statevector(r.ci, r.prob.norb, r.prob.nelec)
    rng = np.random.default_rng(seed)
    floor = 4.0 / (m + 2) * (1 - 1.0 / (m + 2))   # variance of a +-1 outcome with one success in m+2 trials (add-one rule)

    def floored(G, e):
        G = np.array(G, float, copy=True)
        d = np.diag_indices_from(G)
        G[d] = np.maximum(G[d], floor)    # a string never seen to fluctuate is not assumed noiseless
        return G, e
    pil = lambda g: [floored(*sampled_group_cov(psi, r.x, r.z, gg, m, rng)) for gg in g]
    g1 = group_qwc(r.x, r.z, np.sqrt((r.A ** 2).sum(1) + (r.B ** 2).sum(1)))
    s1 = pil(g1)
    c = optimise_gauge(g1, s1, r.A, r.B)
    R = r.A + r.B @ c
    R[np.abs(R) < 1e-10] = 0
    g2 = group_qwc(r.x, r.z, np.sqrt((R ** 2).sum(1)))
    s2 = pil(g2)
    g0 = group_qwc(r.x, r.z, np.sqrt((r.A ** 2).sum(1)))
    s0 = pil(g0)
    overhead = m * (len(g1) + len(g2) + len(g0))
    cands = {'union': (g1, s1, R), 'regroup': (g2, s2, R), 'standard': (g0, s0, r.A)}
    pred = {k: budget_pauli_minimax(g, s, s, RR, eps) for k, (g, s, RR) in cands.items()}
    true = {k: budget_pauli_minimax(g, stats_for(r.state, r.x, r.z, g), s, RR, eps) for k, (g, s, RR) in cands.items()}
    choice = min(pred, key=pred.get)
    return dict(molecule=name, choice=choice, pred=pred, true=true, overhead=float(overhead),
                budget=true[choice] + overhead, groups=[len(g1), len(g2), len(g0)])
