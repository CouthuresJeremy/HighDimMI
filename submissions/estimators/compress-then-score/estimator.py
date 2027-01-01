"""Compress-then-Score: mutual information I(X; Y) for wide X (single file), v2.0.

    estimate_mi(x, y, *, seed=0) -> float        # nats

1. COMPRESS.  Learn a few numbers T(X) that keep as much of what X says about
   Y as the data allow.  Several candidate compressions are built.
2. SCORE.  On rows that were not used to build them, measure how much better Y
   is predicted when T(X) is known than when it is not.  That average
   log-likelihood gain is a lower bound on I(T; Y), and I(T; Y) <= I(X; Y).

Rows are split in four; each quarter is scored by compressions learned on the
other three.  (Versions 1.x called this "Cross-Fitted Sufficient Summary":
"sufficient summary" is T(X), "cross-fitted" is the rotation of the quarters.)

Ranks.  Mutual information does not change under invertible transforms of each
column, so every column is first replaced by its normal scores.  Tied values
of Y are spread at random inside their own rank interval: the random part is
independent of X, so the information is unchanged and Y becomes continuous.

Cost.  Sums over rows are computed once per quarter and shared by the four
training sets.  Expensive fits run on one fold first and go on to the other
three only if they are not clearly beaten there.  Above cfg["dense_max"]
columns no d x d matrix is stored.

Nothing outside the two arrays is consulted: no file names, case names,
generator parameters, informative-feature indices or true values.
"""

from __future__ import annotations

import ctypes
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import cho_factor, cho_solve, solveh_banded
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import logsumexp, ndtri

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    _HAS_GB = True
except Exception:  # pragma: no cover
    _HAS_GB = False

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except Exception:  # pragma: no cover
    threadpool_info = threadpool_limits = None

__version__ = "2.0.0"

LOG_2PI = float(np.log(2.0 * np.pi))
LIM = 4.5

CFG = dict(
    n_jobs="auto",            # threads; "auto" respects an outer BLAS limit
    folds=4,
    slices=32,
    y_freqs=(1, 2, 3, 4, 6, 8),
    ridge_lams=(1e-6, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    screen_rounds=3,
    screen_per_round=8,
    max_coords=24,
    max_pairs=6,
    max_eigs=10,
    eig_rounds=4,
    pool_cap=72,
    gb_iters=150,
    gb_iters_first=40,        # trees in the rounds that only choose the transform of Y
    gb_bins=64,
    ace_rounds=2,
    n_cca_pool=5,
    dense_max=1536,           # widest X for which d x d matrices are stored
    block=1024,               # block width of the pair search above that
    triples=True,
    triple_block=128,
    triple_max_d=2048,        # the third-order search costs O(n d^3)
    escalate_below=0.02,
    n_full=3,
    race_z=4.0,               # drop what loses the first fold by this many std errors
    max_levels=32,            # Y with at most this many values is categorical
)


# ==========================================================================
# threads
# ==========================================================================
def _find_numpy_openblas():
    """(get, set) thread-count functions of NumPy's own OpenBLAS, or None.

    threadpoolctl recognises libraries by file name and misses the one in
    recent NumPy wheels for Windows.  Every small matrix product then wakes
    all cores, which was measured at over 100 times slower than one thread.
    """
    root = os.path.dirname(os.path.dirname(np.__file__))
    for path in glob.glob(os.path.join(root, "numpy.libs", "*openblas*")):
        try:
            lib = ctypes.CDLL(path)             # already loaded: same handle
        except OSError:
            continue
        for pre in ("scipy_openblas", "openblas"):
            for post in ("64_", "", "_64"):
                get = getattr(lib, f"{pre}_get_num_threads{post}", None)
                put = getattr(lib, f"{pre}_set_num_threads{post}", None)
                if get is not None and put is not None:
                    get.restype, put.argtypes, put.restype = ctypes.c_int, [ctypes.c_int], None
                    return get, put
    return None


_NUMPY_BLAS = _find_numpy_openblas()


def _auto_jobs():
    """All cores, unless the caller has limited BLAS to fewer threads."""
    limits = [os.cpu_count() or 1]
    if threadpool_info is not None:
        blas = [i["num_threads"] for i in threadpool_info() if i.get("user_api") == "blas"]
        limits += [max(blas)] if blas else []
    return max(1, min(limits))


def _one_thread():
    # OpenMP, and some OpenBLAS builds, keep the thread count per calling
    # thread: a limit set by the caller alone does not reach the workers
    if threadpool_limits is not None:
        threadpool_limits(limits=1)
    if _NUMPY_BLAS is not None:
        _NUMPY_BLAS[1](1)


@contextmanager
def _one_thread_each():
    """One BLAS/OpenMP thread per worker inside the block, restored after it."""
    before = _NUMPY_BLAS[0]() if _NUMPY_BLAS is not None else None
    limit = threadpool_limits(limits=1) if threadpool_limits is not None else None
    if before is not None:
        _NUMPY_BLAS[1](1)
    try:
        yield
    finally:
        if limit is not None:
            limit.restore_original_limits()
        if before is not None:
            _NUMPY_BLAS[1](before)


def _pmap(fn, items, n_jobs):
    """Ordered map over independent tasks, one core each.

    Results do not depend on n_jobs: every task carries its own seed.
    """
    items = list(items)
    with _one_thread_each():
        if n_jobs <= 1 or len(items) <= 1:
            return [fn(i) for i in items]
        with ThreadPoolExecutor(min(n_jobs, len(items)), initializer=_one_thread) as ex:
            return list(ex.map(fn, items))


def _fit_models(models, data, n_jobs):
    """Fit scikit-learn models side by side, in worker processes.

    Boosting holds the interpreter lock for about half of its run time, so
    threads barely help.  Only scikit-learn objects and arrays are sent.
    joblib keeps the processes alive between calls as long as their number
    does not change, so it is fixed here whatever the number of models.
    """
    if n_jobs > 1 and len(models) > 1:
        try:
            from joblib import Parallel, delayed
            return Parallel(n_jobs=min(n_jobs, 8), backend="loky")(
                delayed(m.fit)(X, t) for m, (X, t) in zip(models, data))
        except Exception:                       # no subprocesses here: use threads
            pass
    return _pmap(lambda a: a[0].fit(*a[1]), list(zip(models, data)), n_jobs)


# ==========================================================================
# ranks and bases
# ==========================================================================
def _as_columns(A):
    A = np.asarray(A, dtype=np.float64)
    return A[:, None] if A.ndim == 1 else A


def column_normal_scores(x, dtype=np.float32, n_jobs=1):
    """Normal scores of every column (ties get their average rank)."""
    x = np.asarray(x)
    n, d = x.shape
    table = ndtri((np.arange(n) + 0.5) / n).astype(dtype)
    out = np.empty((n, d), dtype=dtype)

    def work(start):
        cols = slice(start, min(start + 32, d))
        A = np.ascontiguousarray(x[:, cols].T)
        order = np.argsort(A, axis=1, kind="stable")
        Zb = np.empty(A.shape, dtype=dtype)
        for a, o, z in zip(A, order, Zb):
            s = a[o]
            new = np.r_[True, s[1:] != s[:-1]]
            if new.all():
                z[o] = table
            else:
                st = np.flatnonzero(new)
                en = np.r_[st[1:], n]
                z[o] = np.repeat(ndtri((0.5 * (st + en - 1) + 0.5) / n), en - st)
        out[:, cols] = Zb.T

    _pmap(work, range(0, d, 32), n_jobs)
    return out


def bspline_basis(x, lo, hi, n_basis, degree=3):
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    if degree == 0:
        edges = np.linspace(lo, hi, n_basis + 1)
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_basis - 1)
        B = np.zeros((x.size, n_basis))
        B[np.arange(x.size), idx] = 1.0
        return B
    n_basis = max(n_basis, degree + 1)
    n_inner = n_basis - degree - 1
    inner = np.linspace(lo, hi, n_inner + 2)[1:-1] if n_inner > 0 else np.empty(0)
    knots = np.r_[np.full(degree + 1, lo), inner, np.full(degree + 1, hi)]
    return np.asarray(BSpline.design_matrix(x, knots, degree, extrapolate=True).todense())


def _diff_penalty(q, order=2):
    d = np.eye(q)
    for _ in range(min(order, max(q - 1, 0))):
        d = np.diff(d, axis=0)
    return d.T @ d


# ==========================================================================
# conditional-density models: log q(y | t) - log p(y)
# ==========================================================================
def _grid_index(A, lo, hi, cells):
    """Flat index of every row in the product grid with `cells` per axis."""
    A = _as_columns(A)
    idx = np.zeros(A.shape[0], dtype=np.int64)
    for k in range(A.shape[1]):
        c = ((A[:, k] - lo) * (cells / (hi - lo))).astype(np.int64)
        idx = idx * cells + np.clip(c, 0, cells - 1)
    return idx


def _counts(ia, ib, na, nb):
    return np.bincount(ia * nb + ib, minlength=na * nb).reshape(na, nb).astype(np.float64)


class HistDensity:
    """Dirichlet-smoothed conditional histogram on uniform ranks.

    With `edges`, the cells of y are the given intervals (the levels of a
    categorical Y) instead of an even grid.
    """

    def __init__(self, n_a=8, n_b=8, alpha=1.0, edges=None):
        self.n_a, self.n_b, self.alpha, self.edges = n_a, n_b, alpha, edges
        if edges is not None:
            self.n_b = len(edges) + 1

    def _b(self, b):
        if self.edges is not None:
            return np.searchsorted(self.edges, b, side="right")
        return np.clip((np.asarray(b) * self.n_b).astype(np.int64), 0, self.n_b - 1)

    def fit(self, A, b):
        m = _as_columns(A).shape[1]
        N = _counts(_grid_index(A, 0.0, 1.0, self.n_a), self._b(b), self.n_a ** m, self.n_b)
        width = (np.full(self.n_b, 1.0 / self.n_b) if self.edges is None
                 else np.diff(np.r_[0.0, self.edges, 1.0]))
        prior = self.alpha * self.n_b * width
        P = (N + prior) / (N.sum(axis=1, keepdims=True) + self.alpha * self.n_b)
        self.logc = np.log(P / width)                       # density wrt U(0,1)
        return self

    def log_gain(self, A, b):
        return self.logc[_grid_index(A, 0.0, 1.0, self.n_a), self._b(b)]


class CondDensity:
    """log q(b | a) as a penalised tensor spline, fitted from a count grid.

    `space` is 'normal' (reference N(0,1)) or 'uniform' (reference U(0,1)).
    With one conditioner the Newton matrix is banded (B-splines overlap only
    their neighbours), so a fit costs O(n_a n_b^3) instead of O(n_a^3 n_b^3).
    With two it is small enough to be solved dense.
    """

    def __init__(self, space="normal", n_a=10, n_b=10, lam=1.0, degree=3,
                 grid_a=40, grid_b=160, iters=14):
        self.space, self.n_a, self.n_b = space, n_a, n_b
        self.lam, self.degree, self.iters = lam, degree, iters
        self.grid_a, self.grid_b = grid_a, grid_b
        self.lo, self.hi = (-LIM, LIM) if space == "normal" else (0.0, 1.0)

    def fit(self, A, b):
        A = _as_columns(A)
        m, lo, hi = A.shape[1], self.lo, self.hi
        if m > 2:
            raise ValueError("tensor conditional density supports at most 2 conditioners")
        ea, eb = np.linspace(lo, hi, self.grid_a + 1), np.linspace(lo, hi, self.grid_b + 1)
        ca, cb = 0.5 * (ea[1:] + ea[:-1]), 0.5 * (eb[1:] + eb[:-1])
        B1 = bspline_basis(ca, lo, hi, self.n_a, self.degree)
        pa1, pb = _diff_penalty(self.n_a), _diff_penalty(self.n_b)
        if m == 1:
            Ba, Pa = B1, pa1
        else:
            I1 = np.eye(self.n_a)
            Ba, Pa = np.kron(B1, B1), np.kron(pa1, I1) + np.kron(I1, pa1)
        Bb = self.Bb = bspline_basis(cb, lo, hi, self.n_b, self.degree)
        logref = -0.5 * cb ** 2 - 0.5 * LOG_2PI if self.space == "normal" else np.zeros_like(cb)
        self.wb = np.exp(logref) * (eb[1] - eb[0])

        N = _counts(_grid_index(A, lo, hi, self.grid_a), _grid_index(b, lo, hi, self.grid_b),
                    self.grid_a ** m, self.grid_b)
        keep = N.sum(axis=1) > 0
        Ba, N = Ba[keep], N[keep]
        row_n = N.sum(axis=1)
        G = Ba.T @ (N @ Bb)
        na, nb = Ba.shape[1], self.n_b
        # products of two y-splines: nonzero only for neighbouring pairs
        l, mm = np.divmod(np.arange(nb * nb), nb)
        near = np.flatnonzero(np.abs(l - mm) <= self.degree)
        BB = np.ascontiguousarray(Bb[:, l[near]] * Bb[:, mm[near]])
        ridge = 1e-7 * max(1.0, float(row_n.sum()))
        solve = (self._banded_solver if m == 1 else self._dense_solver)(Ba, Pa, pb, ridge)

        theta = np.zeros((na, nb))
        for _ in range(self.iters):
            eta = Ba @ theta @ Bb.T
            ex = np.exp(eta - eta.max(axis=1, keepdims=True)) * self.wb
            mu = ex * (row_n / ex.sum(axis=1))[:, None]
            Sb = mu @ Bb
            grad = G - Ba.T @ Sb - self.lam * (Pa @ theta + theta @ pb)
            W = (Sb[:, :, None] * (Sb / -row_n[:, None])[:, None, :]).reshape(len(Sb), -1)
            W[:, near] += mu @ BB
            try:
                step = solve(W, grad)
            except np.linalg.LinAlgError:
                break
            s = float(np.abs(step).max())
            if s > 4.0:
                step *= 4.0 / s
            theta = theta + step
            if s < 1e-4:
                break
        self.theta = theta
        return self

    def _banded_solver(self, Ba, Pa, pb, ridge):
        na, nb, deg = Ba.shape[1], self.n_b, self.degree
        bw = min((deg + 1) * nb, na * nb) - 1
        l, mm = np.divmod(np.arange(nb * nb), nb)           # column l, row mm of a block
        layout = []
        for o in range(min(deg, na - 1) + 1):               # block (k + o, k), lower storage
            k = np.arange(na - o)
            pen = self.lam * np.diagonal(Pa, o)[:, None] * np.eye(nb).ravel()
            if o == 0:
                pen = pen + self.lam * pb.ravel() + ridge * np.eye(nb).ravel()
            use = np.flatnonzero(o * nb + mm - l >= 0)
            rows = np.broadcast_to(o * nb + mm[use] - l[use], (len(k), len(use)))
            cols = k[:, None] * nb + l[use]
            layout.append((o, (Ba[:, k] * Ba[:, k + o]).T, pen, use, rows, cols))

        def solve(W, grad):
            ab = np.zeros((bw + 1, na * nb))
            for _, BaBa, pen, use, rows, cols in layout:
                ab[rows, cols] = (BaBa @ W + pen)[:, use]
            return solveh_banded(ab, grad.ravel(), lower=True, overwrite_ab=True,
                                 check_finite=False).reshape(grad.shape)
        return solve

    def _dense_solver(self, Ba, Pa, pb, ridge):
        na, nb = Ba.shape[1], self.n_b
        P = na * nb
        pen = self.lam * (np.kron(Pa, np.eye(nb)) + np.kron(np.eye(na), pb)) + ridge * np.eye(P)
        BaBa = (Ba[:, :, None] * Ba[:, None, :]).reshape(len(Ba), na * na)

        def solve(W, grad):
            H = (BaBa.T @ W).reshape(na, na, nb, nb).transpose(0, 2, 1, 3).reshape(P, P) + pen
            return cho_solve(cho_factor(H, lower=True, overwrite_a=True, check_finite=False),
                             grad.ravel(), check_finite=False).reshape(grad.shape)
        return solve

    def _basis_a(self, A):
        Ba = bspline_basis(A[:, 0], self.lo, self.hi, self.n_a, self.degree)
        for k in range(1, A.shape[1]):
            Bk = bspline_basis(A[:, k], self.lo, self.hi, self.n_a, self.degree)
            Ba = (Ba[:, :, None] * Bk[:, None, :]).reshape(len(Ba), -1)
        return Ba

    def _log_norm(self, Ba):
        eta = Ba @ self.theta @ self.Bb.T
        mx = eta.max(axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.exp(eta - mx) @ self.wb)

    def log_gain(self, A, b):
        A = _as_columns(A)
        Ba = self._basis_a(A)
        Bb = bspline_basis(np.asarray(b), self.lo, self.hi, self.n_b, self.degree)
        eta = np.einsum("il,il->i", Ba @ self.theta, Bb)
        if A.shape[1] == 1 and len(A) > 2000:
            # log Z is a smooth function of the one conditioner
            g = np.linspace(self.lo, self.hi, 1001)
            logZ = CubicSpline(g, self._log_norm(self._basis_a(g[:, None])))(
                np.clip(A[:, 0], self.lo, self.hi))
        else:
            logZ = self._log_norm(Ba)
        return eta - logZ


class AdditiveMultinomial:
    """log P(bin j | t) = sum_k f_jk(t_k) - log Z(t), on binned uniform ranks.

    Additive in the natural parameters: exactly right when Y carries several
    independent pieces of information, each read off its own direction, and
    the only model here that scales past two conditioners.  Binning Y can only
    lose information.  `edges` as in HistDensity.
    """

    def __init__(self, n_bins=16, q=6, lam=2.0, maxiter=160, edges=None):
        self.n_bins, self.q, self.lam, self.maxiter = n_bins, q, lam, maxiter
        self.edges = np.linspace(0, 1, n_bins + 1)[1:-1] if edges is None else np.asarray(edges)
        self.n_bins = len(self.edges) + 1
        self.logw = np.log(np.diff(np.r_[0.0, self.edges, 1.0]))

    def _design(self, A):
        A = _as_columns(A)
        return np.hstack([np.ones((A.shape[0], 1))]
                         + [bspline_basis(A[:, k], 0.0, 1.0, self.q) for k in range(A.shape[1])])

    def fit(self, A, v):
        X = self._design(A)
        (n, p), C = X.shape, self.n_bins
        rows, yb = np.arange(n), np.searchsorted(self.edges, v, side="right")
        XtY = np.stack([np.bincount(yb, X[:, j], minlength=C) for j in range(p)])
        P = np.zeros((p, p))
        for s in range(1, p, self.q):
            P[s:s + self.q, s:s + self.q] = _diff_penalty(self.q) * self.lam * n / 100.0

        def obj(w):
            W = w.reshape(p, C)
            eta = X @ W
            eta -= eta.max(axis=1, keepdims=True)
            own = eta[rows, yb]
            np.exp(eta, out=eta)
            Z = eta.sum(axis=1)
            eta /= Z[:, None]
            PW = P @ W
            val = np.log(Z).sum() - own.sum() + 0.5 * float((W * PW).sum())
            return val / n, ((X.T @ eta - XtY + PW) / n).ravel()

        res = minimize(obj, np.zeros(p * C), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.maxiter, maxfun=self.maxiter * 2))
        self.W = res.x.reshape(p, C)
        return self

    def log_gain(self, A, v):
        eta = self._design(A) @ self.W
        yb = np.searchsorted(self.edges, v, side="right")
        return eta[np.arange(len(yb)), yb] - logsumexp(eta, axis=1) - self.logw[yb]


class LocScale:
    """b = mu(a) + sigma(a) * eps with a spline-modelled residual density.

    Removing a smooth ridge first is what lets the same machinery cover
    near-deterministic channels, whose conditional density is far narrower
    than any practical tensor grid, as well as broad ones.
    """

    def __init__(self, n_mu=8, n_sig=5, lam=1e-2, resid="gauss", n_e=12,
                 lam_e=1.0, n_ea=1, degree=3):
        self.n_mu, self.n_sig, self.lam = max(n_mu, 4), n_sig, lam
        self.resid, self.n_e, self.lam_e, self.n_ea = resid, n_e, lam_e, n_ea
        self.degree = degree

    def _b(self, a, q):
        return bspline_basis(a, -LIM, LIM, q, self.degree)

    @staticmethod
    def _ridge(B, t, pen, n):
        return np.linalg.solve(B.T @ B + pen * n / 100.0 + 1e-8 * np.eye(B.shape[1]), B.T @ t)

    def fit(self, a, b):
        a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
        Bm = self._b(a, self.n_mu)
        self.cm = self._ridge(Bm, b, _diff_penalty(self.n_mu) * self.lam, n)
        r = b - Bm @ self.cm
        Bs = self._b(a, self.n_sig)
        Ps = _diff_penalty(self.n_sig)
        lv = np.log(np.maximum(r ** 2, 1e-10)) + 1.2703628454614782
        self.cs = self._ridge(Bs, lv, Ps, n)
        ls = np.clip(0.5 * (Bs @ self.cs), -7.0, 3.0)
        eps = r / np.exp(ls)
        self.eps_scale = max(float(np.std(eps)), 1e-8)
        e = np.clip(eps / self.eps_scale, -LIM, LIM)
        if self.resid == "gauss":
            self.edens = None
        else:
            aa = a if self.n_ea > 1 else np.zeros_like(a)
            self.edens = CondDensity("normal", n_a=max(self.n_ea, 4), n_b=self.n_e,
                                     lam=self.lam_e, grid_a=max(16, 4 * self.n_ea),
                                     grid_b=160, iters=12).fit(aa, e)
            self.flat = self.n_ea <= 1
        return self

    def log_gain(self, a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        mu = self._b(a, self.n_mu) @ self.cm
        ls = np.clip(0.5 * (self._b(a, self.n_sig) @ self.cs), -7.0, 3.0)
        e = (b - mu) / np.exp(ls) / self.eps_scale
        ec = np.clip(e, -LIM, LIM)
        logq = -ls - np.log(self.eps_scale) + (-0.5 * ec ** 2 - 0.5 * LOG_2PI)
        if self.edens is not None:
            aa = a if self.n_ea > 1 else np.zeros_like(a)
            logq = logq + self.edens.log_gain(aa, ec)
        return logq - (-0.5 * b ** 2 - 0.5 * LOG_2PI)


class GaussianModel:
    """Multivariate-normal conditional on the normal scores (any conditioner dim)."""

    def fit(self, A, b):
        A = _as_columns(A)
        X = np.c_[np.ones(len(b)), A]
        self.coef, *_ = np.linalg.lstsq(X, b, rcond=None)
        r = b - X @ self.coef
        self.s2 = max(float(np.mean(r ** 2)), 1e-10)
        return self

    def log_gain(self, A, b):
        A = _as_columns(A)
        X = np.c_[np.ones(len(b)), A]
        r = b - X @ self.coef
        logq = -0.5 * r ** 2 / self.s2 - 0.5 * np.log(2 * np.pi * self.s2)
        return logq - (-0.5 * np.asarray(b, float) ** 2 - 0.5 * LOG_2PI)


class ShiftDensity:
    """q(v|u) = w * g((v - m(u)) mod 1) + (1 - w) * 1, g a circular histogram.

    `n_m` = 0 uses the identity shift m(u) = u; otherwise m is a spline fit of
    v on u.  `res` is the histogram resolution for g, offered over a wide
    ladder so that held-out likelihood can find the scale of the structure.
    """

    def __init__(self, res=64, n_m=0, alpha=1.0):
        self.res, self.n_m, self.alpha = res, n_m, alpha

    def _shift(self, u):
        if self.n_m <= 0:
            return u
        B = bspline_basis(u, 0.0, 1.0, self.n_m)
        return B @ self.cm

    def fit(self, A, v):
        A = _as_columns(A)
        u = A[:, 0]
        v = np.asarray(v, float)
        if self.n_m > 0:
            B = bspline_basis(u, 0.0, 1.0, self.n_m)
            pen = _diff_penalty(self.n_m) * 1e-2 * len(u) / 100.0 + 1e-8 * np.eye(self.n_m)
            self.cm = np.linalg.solve(B.T @ B + pen, B.T @ v)
        r = np.mod(v - self._shift(u), 1.0)
        idx = np.clip((r * self.res).astype(np.int64), 0, self.res - 1)
        cnt = np.bincount(idx, minlength=self.res).astype(np.float64)
        p = (cnt + self.alpha) / (cnt.sum() + self.alpha * self.res)
        self.logg = np.log(p * self.res)
        return self

    def log_gain(self, A, v):
        A = _as_columns(A)
        r = np.mod(np.asarray(v, float) - self._shift(A[:, 0]), 1.0)
        idx = np.clip((r * self.res).astype(np.int64), 0, self.res - 1)
        return self.logg[idx]


class MixShiftDensity(ShiftDensity):
    """Shift model blended with the uniform, the blend fitted by moments.

    Keeps a very fine resolution usable when only a small fraction of pairs
    lie on the diagonal: the fine part carries the spike, the uniform part
    carries everything else, so the estimate does not collapse.
    """

    def fit(self, A, v):
        super().fit(A, v)
        g = np.exp(self.logg) / self.res            # probability per cell
        # shrink towards uniform by the fraction of excess mass that is real
        excess = np.maximum(g - 1.0 / self.res, 0.0).sum()
        w = float(np.clip(excess / max(1e-12, 1.0 - 1.0 / self.res), 0.0, 1.0))
        mix = w * g * self.res + (1.0 - w)
        self.logg = np.log(np.maximum(mix, 1e-300))
        return self


class _AdditiveLocScale:
    """Location-scale where mu and log-sigma are additive splines in several t."""

    def __init__(self, n_mu=8):
        self.n_mu = n_mu

    def _design(self, A):
        A = _as_columns(A)
        return np.hstack([bspline_basis(A[:, k], -LIM, LIM, self.n_mu) for k in range(A.shape[1])])

    def fit(self, A, b):
        B = self._design(A); n = len(b)
        pen = np.eye(B.shape[1]) * 1e-2 * n / 100.0 + 1e-8 * np.eye(B.shape[1])
        self.cm = np.linalg.solve(B.T @ B + pen, B.T @ b)
        r = b - B @ self.cm
        lv = np.log(np.maximum(r ** 2, 1e-10)) + 1.2703628454614782
        self.cs = np.linalg.solve(B.T @ B + pen * 10, B.T @ lv)
        return self

    def log_gain(self, A, b):
        B = self._design(A)
        mu = B @ self.cm
        ls = np.clip(0.5 * (B @ self.cs), -7.0, 3.0)
        e = (b - mu) / np.exp(ls)
        logq = -ls - 0.5 * e ** 2 - 0.5 * np.log(2 * np.pi)
        return logq - (-0.5 * np.asarray(b, float) ** 2 - 0.5 * np.log(2 * np.pi))


# ==========================================================================
# model libraries
# ==========================================================================
# Resolutions stay far below the sample size: at a resolution approaching n
# the rank lattice, not the data, decides which cells are occupied.
SHIFT_RES = (8, 16, 32, 64, 128, 256, 512)
HIST_GRID = {1: (3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 56, 80, 112),
             2: (3, 4, 5, 6, 8, 10, 14)}


def _hist(name, a, b, alpha):
    return name, lambda: HistDensity(a, b, alpha), "uniform"


def rank_library(m, edges=None):
    """Small library used only to rank candidate compressions."""
    qs = (4, 8, 16, 32, 64) if m == 1 else (3, 4, 6, 8)
    if edges is not None:
        return [(f"c{q}", lambda q=q: HistDensity(q, alpha=1.0, edges=edges), "uniform")
                for q in qs]
    lib = [("gauss", GaussianModel, "normal")] + [_hist(f"h{q}", q, q, 1.0) for q in qs]
    if m == 1:
        lib.append(("lsg10", lambda: LocScale(n_mu=10, resid="gauss"), "normal"))
        for r in (64, 256):
            lib.append((f"sh{r}", lambda r=r: ShiftDensity(res=r, n_m=0), "uniform"))
    return lib


def light_library(m, edges=None):
    """Closed-form models: all of them together cost less than one heavy fit."""
    if edges is not None:
        return [(f"c{q}-{al}", lambda q=q, a=al: HistDensity(q, alpha=a, edges=edges), "uniform")
                for q in HIST_GRID.get(m, (2, 3, 4, 5)) for al in (0.5, 3.0)]
    lib = [("gauss", GaussianModel, "normal")]
    for q in HIST_GRID.get(m, (2, 3, 4, 5)):
        lib += [_hist(f"h{q}-{al}", q, q, al) for al in (0.5, 3.0)]
    if m == 1:
        lib += [_hist(f"hb{nb}", 8, nb, 1.0) for nb in (8, 16, 32, 64)]
        for k in (4, 10, 20):
            lib.append((f"lsg{k}", lambda k=k: LocScale(n_mu=k, resid="gauss"), "normal"))
        for r in SHIFT_RES:
            lib.append((f"sh{r}", lambda r=r: ShiftDensity(res=r, n_m=0), "uniform"))
        for r in (16, 64, 256):
            lib.append((f"shs{r}", lambda r=r: MixShiftDensity(res=r, n_m=8), "uniform"))
    if m == 2:
        for k in (6, 12):
            lib.append((f"ls2-{k}", lambda k=k: _AdditiveLocScale(n_mu=k), "normal"))
    return lib


def heavy_library(m, edges=None):
    """Iteratively fitted models; each one is its own parallel task."""
    lib = []
    if edges is not None:
        for q, lam in ((5, 3.0), (8, 1.0)):
            lib.append((f"ac{q}", lambda q=q, l=lam: AdditiveMultinomial(q=q, lam=l, edges=edges),
                        "uniform"))
        return lib
    if m == 1:
        for na, nb, lam in ((44, 40, 0.15), (34, 30, 0.2), (24, 24, 0.3), (16, 16, 0.5),
                            (10, 10, 1.0)):
            lib.append((f"cdu{na}", lambda a=na, b=nb, l=lam: CondDensity(
                "uniform", a, b, l, grid_a=2 * a, grid_b=max(120, 5 * b)), "uniform"))
        for na, nb, lam in ((20, 18, 0.3), (14, 14, 0.5), (8, 10, 1.0)):
            lib.append((f"cdn{na}", lambda a=na, b=nb, l=lam: CondDensity(
                "normal", a, b, l, grid_a=max(40, 2 * a), grid_b=max(160, 6 * b)), "normal"))
        for n_mu, n_ea in ((4, 1), (10, 1), (20, 1), (10, 4), (20, 6)):
            lib.append((f"lsf{n_mu}-{n_ea}", lambda n=n_mu, k=n_ea: LocScale(
                n_mu=n, resid="flex", n_e=14, n_ea=k), "normal"))
        return lib
    for nb, q, lam in ((16, 8, 1.0), (16, 5, 2.0), (8, 5, 3.0)):
        lib.append((f"am{nb}-{q}", lambda b=nb, q=q, l=lam: AdditiveMultinomial(b, q, l),
                    "uniform"))
    if m == 2:
        for na, nb, lam in ((7, 12, 0.5), (5, 10, 1.0)):
            lib.append((f"cdn2-{na}", lambda a=na, b=nb, l=lam: CondDensity(
                "normal", a, b, l, grid_a=16, grid_b=140), "normal"))
    return lib


# ==========================================================================
# scoring on held-out rows
# ==========================================================================
class RankMap:
    """Monotone map to (0,1) estimated on training values only.

    Values strictly between two training values are placed by linear
    interpolation rather than snapped to a rank.  Without that, held-out
    points land on exactly the same rank lattice as the training points, and
    any model fine enough to resolve the lattice spacing can read off the
    training sample through the grid -- an artefact that looks like genuine
    held-out signal.
    """

    def __init__(self, train_values):
        self.v = np.sort(np.asarray(train_values, dtype=np.float64))
        self.m = len(self.v)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x, kind="stable")    # sorted queries search much faster
        out = np.empty(len(x))
        out[order] = self._map_sorted(x[order])
        return out

    def _map_sorted(self, x):
        lo = np.searchsorted(self.v, x, side="left")
        hi = np.searchsorted(self.v, x, side="right")
        r = 0.5 * (lo + hi)
        inside = (lo == hi) & (lo > 0) & (lo < self.m)
        if inside.any():
            i = lo[inside]
            left = self.v[i - 1]
            r[inside] = (i - 1) + 0.5 + (x[inside] - left) / (self.v[i] - left)
        return np.clip((r + 0.5) / (self.m + 1.0), 1e-9, 1 - 1e-9)


def _uniform_and_normal(train, x):
    u = RankMap(train)(x)
    return u, np.clip(ndtri(u), -LIM, LIM)


class _Response:
    """Y of one fold: training and held-out rows under the training rank map."""

    def __init__(self, yv, tr, te, n_levels):
        mp = RankMap(yv[tr])
        u = mp(yv)
        z = np.clip(ndtri(u), -LIM, LIM)
        self.tr, self.te = tr, te
        self.uniform, self.normal = (u[tr], u[te]), (z[tr], z[te])
        # level k of a categorical Y occupies [k, k + 1) on the yv scale
        self.edges = mp(np.arange(1, n_levels, dtype=np.float64)) if n_levels else None
        if self.edges is not None and np.any(np.diff(np.r_[0.0, self.edges, 1.0]) < 1e-6):
            self.edges = None                   # a level is missing from this fold


def fold_gains(T, resp, library):
    """{model: (held-out gains, mean training gain)} for one compression, one fold."""
    T = _as_columns(T)
    tr, te = resp.tr, resp.te
    U, N = np.empty_like(T), np.empty_like(T)
    for k in range(T.shape[1]):
        U[:, k], N[:, k] = _uniform_and_normal(T[tr, k], T[:, k])
    A = {"uniform": (U[tr], U[te]), "normal": (N[tr], N[te])}
    out = {}
    for name, factory, space in library:
        (Atr, Ate), (btr, bte) = A[space], getattr(resp, space)
        try:
            model = factory().fit(Atr, btr)
            g, gt = model.log_gain(Ate, bte), float(np.mean(model.log_gain(Atr, btr)))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if np.isfinite(gt) and np.all(np.isfinite(g)):
            out[name] = (g, gt)
    return out


def combine_folds(per_fold, test_idx, n):
    """Full-length held-out gains of every model that was fitted in all folds."""
    names = [k for k in per_fold[0] if all(k in d for d in per_fold[1:])]
    out = {}
    for nm in names:
        g = np.empty(n)
        for d, idx in zip(per_fold, test_idx):
            g[idx] = d[nm][0]
        out[nm] = g
    return out


def in_the_race(gains, keys, z):
    """The `keys` not beaten on one fold's held-out rows by z standard errors."""
    means = {k: float(g[0].mean()) for k, g in gains.items()}
    lead = gains[max(means, key=means.get)][0]
    out = []
    for k in keys:
        diff = lead - gains[k][0]
        if diff.mean() <= z * diff.std() / np.sqrt(len(diff)) + 1e-12:
            out.append(k)
    return out


def select_and_score(gains, *, seed=0, repeats=12):
    """Pick the model on one half of the points, score it on the other."""
    names = sorted(gains)
    G = np.stack([gains[k] for k in names])
    total, n = G.sum(axis=1), G.shape[1]
    rng = np.random.default_rng(seed + 991)
    vals, picks = [], []
    for _ in range(repeats):
        m = rng.random(n) < 0.5
        if m.sum() < 20 or (~m).sum() < 20:
            continue
        s, k = G @ m.astype(np.float64), int(m.sum())
        for sel, ev, ne in ((s, total - s, n - k), (total - s, s, k)):
            i = int(np.argmax(sel))
            vals.append(ev[i] / ne)
            picks.append(names[i])
    if not vals:
        i = int(np.argmax(total))
        return float(total[i] / n), names[i]
    return float(np.mean(vals)), max(sorted(set(picks)), key=picks.count)


# ==========================================================================
# linear algebra
# ==========================================================================
def _ridge_path(matvec, C, shifts, tol=1e-8, maxiter=120):
    """Solve (G + s I) X = C for every s in `shifts` by multi-shift CG.

    All shifts share one Krylov space, so the whole path costs about as many
    products with G as its hardest member.  Returns {s: X or None}; None means
    not converged within maxiter.
    """
    shifts = sorted(shifts)
    s0, sig = shifts[0], np.array(shifts)[:, None] - shifts[0]
    k = C.shape[1]
    norm = np.maximum(np.linalg.norm(C, axis=0), 1e-300)
    R, P = C.copy(), C.copy()
    X = np.zeros((len(shifts),) + C.shape)
    Ps = np.repeat(C[None], len(shifts), axis=0)
    zo, z = np.ones((len(shifts), k)), np.ones((len(shifts), k))
    rho, a_old, b_old = np.einsum("ij,ij->j", R, R), np.ones(k), np.zeros(k)
    live = np.sqrt(rho) > tol * norm
    for _ in range(maxiter):
        if not live.any():
            break
        AP = matvec(P) + s0 * P
        a = np.where(live, rho / np.maximum(np.einsum("ij,ij->j", P, AP), 1e-300), 0.0)
        den = a * b_old * (zo - z) + zo * a_old * (1.0 + sig * a)
        zn = np.where(live, z * zo * a_old / np.where(den == 0, 1.0, den), z)
        ratio = zn / np.where(z == 0, 1.0, z)
        X += (a * ratio)[:, None, :] * Ps
        R -= a * AP
        new = np.einsum("ij,ij->j", R, R)
        b = np.where(live, new / np.maximum(rho, 1e-300), 0.0)
        P = R + b * P
        Ps *= (b * ratio ** 2)[:, None, :]
        Ps += zn[:, None, :] * R[None]
        zo, z = z, zn
        a_old, b_old, rho = np.where(live, a, 1.0), b, new
        live = live & (np.sqrt(rho) > tol * norm)
    res = np.abs(z) * np.sqrt(rho) / norm
    return {s: (X[i] if res[i].max() <= 10 * tol else None) for i, s in enumerate(shifts)}, X


def _top_eig(op, r, d):
    """The r eigenpairs of largest |eigenvalue| of a symmetric matrix or operator."""
    if r <= 0:
        return np.zeros(0), np.zeros((d, 0), np.float32)
    if isinstance(op, np.ndarray) and d < 200:
        w, V = np.linalg.eigh(op.astype(np.float64))
    else:
        try:
            v0 = np.random.default_rng(0).standard_normal(d).astype(np.float32)
            w, V = eigsh(op, k=r, which="LM", ncv=min(d, max(4 * r, 40)), v0=v0, tol=1e-5)
        except Exception:
            if not isinstance(op, np.ndarray):
                return np.zeros(0), np.zeros((d, 0), np.float32)
            w, V = np.linalg.eigh(op.astype(np.float64))
    o = np.argsort(-np.abs(w), kind="stable")[:r]
    return w[o].astype(np.float64), V[:, o].astype(np.float32)


# ==========================================================================
# data shared by all folds
# ==========================================================================
def _y_basis(bn, v, freqs, walsh=5):
    """Hermite, Walsh and Fourier features of the response.

    The three families are complementary: Hermite for smooth location and
    scale effects, Fourier for periodic or phase-type dependence, Walsh
    (dyadic square waves) for responses that carry several independent bits.
    """
    cols = [bn,
            (bn ** 2 - 1) / np.sqrt(2.0),
            (bn ** 3 - 3 * bn) / np.sqrt(6.0),
            (bn ** 4 - 6 * bn ** 2 + 3) / np.sqrt(24.0)]
    # Walsh before Fourier: the orthogonalisation below keeps earlier columns
    # whole, and a square wave left until last survives only as the thin
    # residual its harmonics do not already span.
    for j in range(1, walsh + 1):
        cols.append(np.sign(np.sin((2.0 ** j) * np.pi * v) + 1e-12))
    for m in freqs:
        cols.append(np.cos(2 * np.pi * m * v))
        cols.append(np.sin(2 * np.pi * m * v))
    P = np.column_stack(cols)
    P -= P.mean(axis=0)
    return np.linalg.qr(P)[0] * np.sqrt(len(P))


class _Data:
    """Features, and the sums over rows that every fold needs.

    A training set is "all rows minus one quarter", so each sum is taken once
    per quarter and the training versions follow by subtraction.
    """

    def __init__(self, Z, Psi, v, part, cfg, jobs):
        self.Z, self.Psi, self.cfg, self.jobs = Z, Psi, cfg, jobs
        self.n, self.d = Z.shape
        self.K = Psi.shape[1]
        nf = cfg["folds"]
        self.te = [np.flatnonzero(part == f) for f in range(nf)]
        self.tr = [np.flatnonzero(part != f) for f in range(nf)]
        self.slice_of = np.minimum((v * cfg["slices"]).astype(int), cfg["slices"] - 1)
        # value of each y-basis function on each slice of y
        cnt = np.maximum(np.bincount(self.slice_of, minlength=cfg["slices"]), 1)
        self.pbar = np.stack([np.bincount(self.slice_of, Psi[:, k], minlength=cfg["slices"])
                              for k in range(self.K)], axis=1) / cnt[:, None]

        # columns 0..d-1: normal scores; d..2d-1: their second Hermite function
        self.F = np.empty((self.n, 2 * self.d), dtype=np.float32)
        self.F[:, :self.d] = Z
        np.multiply(Z, Z, out=self.F[:, self.d:])
        self.F[:, self.d:] -= np.float32(1.0)
        self.F[:, self.d:] /= np.float32(np.sqrt(2.0))

        self.dense = self.d <= cfg["dense_max"]
        Psi32 = Psi.astype(np.float32)
        C_q, G_q, self.ntr = [], [], [len(t) for t in self.tr]
        for te in self.te:
            Fq = self.F[te]
            C_q.append((Fq.T @ Psi32[te]).astype(np.float64))
            if self.dense:
                G_q.append(Fq.T @ Fq)
        tot = sum(C_q)
        self.C = [(tot - c) / m for c, m in zip(C_q, self.ntr)]
        if self.dense:
            tot = sum(G_q)
            self.G = [(tot - g) / np.float32(m) for g, m in zip(G_q, self.ntr)]
            self.M = self._moment_block(slice(0, self.d), slice(0, self.d))
            self.pairs = [self._best_pairs([(0, 0, self._pair_stat(M))]) for M in self.M]
        else:
            self.G = self.M = None
            self.pairs = self._pairs_by_blocks()

    # ---- y-weighted second moments: M_k = E[psi_k(y) z z'] -----------------
    def _moment_block(self, a, b):
        """Training moments (K, |a|, |b|) of every fold for one block of columns."""
        na, nb = a.stop - a.start, b.stop - b.start
        pb = self.pbar.T.astype(np.float32)
        quarters = []
        for te in self.te:
            rows = te[np.argsort(self.slice_of[te], kind="stable")]
            cuts = np.searchsorted(self.slice_of[rows], np.arange(self.cfg["slices"] + 1))
            Za = self.Z[rows, a]
            Zb = Za if a == b else self.Z[rows, b]
            grams = np.empty((self.cfg["slices"], na, nb), dtype=np.float32)

            def one_slice(s):
                rows_s = slice(cuts[s], cuts[s + 1])
                np.matmul(Za[rows_s].T, Zb[rows_s], out=grams[s])

            _pmap(one_slice, range(len(grams)), self.jobs)
            quarters.append((pb @ grams.reshape(len(grams), -1)).reshape(self.K, na, nb))
        del grams
        tot = sum(quarters)
        for q, m in zip(quarters, self.ntr):
            np.subtract(tot, q, out=q)
            q /= np.float32(m)
        return quarters

    @staticmethod
    def _pair_stat(M):
        stat = np.zeros(M.shape[1:], dtype=np.float32)
        for Mk in M:
            stat += Mk * Mk
        return stat

    def _best_pairs(self, blocks, z_thresh=4.5):
        """Most associated coordinate pairs; blocks = [(row0, col0, stat), ...]."""
        K, top, ntr = self.K, self.cfg["max_pairs"], self.ntr[0]
        n_pairs = max(self.d * (self.d - 1) // 2, 2)
        cut = K + z_thresh * np.sqrt(2.0 * K) + 2.0 * np.log(n_pairs)
        out = []
        for r0, c0, stat in blocks:
            i, j = np.nonzero(stat * ntr > cut)
            keep = (i + r0) < (j + c0)
            i, j = i[keep], j[keep]
            s = stat[i, j] * ntr
            o = np.argsort(-s)[:top]
            out += [(int(i[t] + r0), int(j[t] + c0), float(s[t])) for t in o]
        return sorted(out, key=lambda p: -p[2])[:top]

    def _pairs_by_blocks(self):
        B, d = self.cfg["block"], self.d
        found = [[] for _ in self.tr]
        for a in range(0, d, B):
            for b in range(a, d, B):
                Ms = self._moment_block(slice(a, min(a + B, d)), slice(b, min(b + B, d)))
                for f, M in enumerate(Ms):
                    found[f] += self._best_pairs([(a, b, self._pair_stat(M))])
        return [sorted(p, key=lambda q: -q[2])[:self.cfg["max_pairs"]] for p in found]

    def moment(self, f, c):
        """M(c) = sum_k c_k M_k on the training rows of fold f (matrix or operator)."""
        if self.dense:
            return np.tensordot(c.astype(np.float32), self.M[f], axes=1)
        te = self.te[f]
        w = (self.pbar @ c)[self.slice_of].astype(np.float32)
        w[te] = 0.0
        w /= np.float32(self.ntr[f])
        mv = lambda x: self.Z.T @ (w * (self.Z @ x.ravel().astype(np.float32)))
        return LinearOperator((self.d, self.d), matvec=mv, dtype=np.float32)

    # ---- CCA between a block of features and the y-basis -------------------
    def directions(self, f, cols, lams, tag, n_comp, raw=False, sub=None):
        """Regularised CCA along a ridge path, for F[:, cols] on fold f.

        The whole path is returned: the in-sample canonical correlation always
        prefers the least-regularised fit, so the choice is left to held-out
        scoring.  With `raw`, the unrotated predictor of each y-basis function
        is returned too: a canonical rotation mixes directions whose canonical
        correlations are close, the unrotated ones keep them apart.
        """
        tr, ntr = self.tr[f], self.ntr[f]
        Fs = self.F[:, cols]
        C = self.C[f][cols]
        p = C.shape[0]
        if self.dense:
            G = self.G[f][cols][:, cols].astype(np.float64)
        elif p <= 2 * self.cfg["dense_max"]:
            Ft = Fs[tr]
            G = (Ft.T @ Ft).astype(np.float64) / ntr
        else:
            G = None
        if G is not None:
            sc = float(np.trace(G)) / p + 1e-12
            sol, _ = _ridge_path(lambda P: G @ P, C, [l * sc for l in lams])
        else:
            mask = np.zeros((self.n, 1), np.float32)
            mask[tr] = 1.0 / ntr
            sc = float(np.einsum("ij,ij->", Fs[tr], Fs[tr], dtype=np.float64)) / ntr / p
            sol, X = _ridge_path(
                lambda P: (Fs.T @ (mask * (Fs @ P.astype(np.float32)))).astype(np.float64),
                C, [l * sc for l in lams], tol=1e-5, maxiter=200)
            # stopped early: CG iterates are themselves a regularised path
            sol = {s: X[i] for i, s in enumerate(sorted(sol))}
        A = []
        for lam in lams:
            x = sol[lam * sc]
            if x is None:
                H = G.copy()
                H.flat[::p + 1] += lam * sc
                try:
                    x = cho_solve(cho_factor(H, lower=True, overwrite_a=True,
                                             check_finite=False), C, check_finite=False)
                except np.linalg.LinAlgError:
                    x = np.full_like(C, np.nan)
            A.append(x)
        PP = (Fs @ np.hstack(A).astype(np.float32)).astype(np.float64)
        PP -= PP[tr].mean(axis=0)
        Psi_tr = self.Psi[tr]
        out, raws = [], []
        for i, lam in enumerate(lams):
            P = PP[:, i * self.K:(i + 1) * self.K]
            if not np.all(np.isfinite(P)):
                continue
            if raw and i == len(lams) // 2:
                raws = [(f"{tag}raw{k}", P[:, k].copy()) for k in range(self.K)]
            Pt = P[tr]
            try:
                Lc = np.linalg.cholesky(Pt.T @ Pt / ntr + 1e-10 * np.eye(self.K))
            except np.linalg.LinAlgError:
                continue
            R = np.linalg.solve(Lc, Pt.T @ Psi_tr / ntr)
            U, sv, _ = np.linalg.svd(R)
            T = P @ np.linalg.solve(Lc.T, U[:, :n_comp])
            out += [(f"{tag}{lam:g}.{c}", T[:, c], float(sv[c]), lam, c)
                    for c in range(T.shape[1])]
        return out, raws


# ==========================================================================
# order 1: coordinates that matter on their own
# ==========================================================================
def _forward_screen(D, f):
    cfg, d, K, tr, ntr = D.cfg, D.d, D.K, D.tr[f], D.ntr[f]
    cut = 2 * K + 4.5 * np.sqrt(4.0 * K) + 2.0 * np.log(max(d, 2))
    sel, C = [], D.C[f]
    for _ in range(cfg["screen_rounds"]):
        score = ntr * ((C[:d] ** 2).sum(axis=1) + (C[d:] ** 2).sum(axis=1))
        score[sel] = -np.inf
        cand = np.flatnonzero(score > cut)
        if cand.size == 0:
            break
        sel += [int(c) for c in cand[np.argsort(-score[cand])[:cfg["screen_per_round"]]]]
        if len(sel) >= cfg["max_coords"]:
            break
        # cross-moments of every feature with the residual of Psi given `sel`
        idx = np.r_[sel, d + np.asarray(sel)]
        B = D.F[:, idx]
        Bt = B[tr].astype(np.float64)
        coef = np.linalg.solve(Bt.T @ Bt + 1e-6 * np.eye(len(idx)), Bt.T @ D.Psi[tr])
        if D.dense:
            C = D.C[f] - D.G[f][:, idx] @ coef
        else:
            r = np.zeros((D.n, K), np.float32)
            r[tr] = Bt @ coef / ntr
            C = D.C[f] - D.F.T @ r
    return np.asarray(sel, dtype=int)


# ==========================================================================
# order 2: index subspaces
# ==========================================================================
def _best_subspace(D, f, n_keep, cols=None):
    """Extreme eigenvectors of M(c), with c chosen jointly with them."""
    Z = D.Z if cols is None else D.Z[:, cols]
    te = D.te[f]
    c = np.zeros(D.K); c[0] = 1.0

    def op(c):
        if cols is None:
            return D.moment(f, c)
        return np.tensordot(c.astype(np.float32), sub, axes=1)

    if cols is not None:
        if D.dense:
            sub = D.M[f][:, cols][:, :, cols]
        else:
            Zt = Z[D.tr[f]]
            sub = np.stack([(Zt * D.pbar[D.slice_of[D.tr[f]], k:k + 1].astype(np.float32)).T @ Zt
                            for k in range(D.K)]) / np.float32(D.ntr[f])
    w, V = _top_eig(op(c), n_keep, Z.shape[1])
    first = (w, V)
    for _ in range(max(D.cfg["eig_rounds"], 1)):
        if V.shape[1] == 0:
            break
        q = ((Z @ V) ** 2) @ np.sign(w)
        q[te] = 0.0
        new = D.pbar.T @ np.bincount(D.slice_of, q, minlength=len(D.pbar))
        nrm = np.linalg.norm(new)
        if nrm < 1e-12 * D.n:
            break
        new /= nrm
        done = np.linalg.norm(new - c) < 1e-3
        c = new
        if done:
            break
        w, V = _top_eig(op(c), n_keep, Z.shape[1])
    return V, c, first[1]


# ==========================================================================
# order 3: pure three-way interactions
# ==========================================================================
def _find_triples(D, rng):
    """Coordinates that act only as a triple, for every fold.

    Such a triple leaves no first- or second-order trace.  The sign tensor
    E[psi(y) s_i s_j s_k] is contracted along k with random signs over one
    block of coordinates at a time; the blocks cover every coordinate, so each
    member of a triple is tried once.  A large entry (i, j) of the contraction
    names two members, and a direct scan over all coordinates names the third.
    """
    cfg, d = D.cfg, D.d
    S = np.where(D.Z >= 0, np.float32(1), np.float32(-1))
    thresh = 1.2 * np.sqrt(2.0 * np.log(max(d * d / 2.0, 2.0)))
    confirm = np.sqrt(2.0 * np.log(d)) + 2.0
    hits = [{} for _ in D.tr]
    for k_psi in (0, 1):
        psi = D.Psi[:, k_psi].astype(np.float32)
        order = rng.permutation(d)
        for b0 in range(0, d, cfg["triple_block"]):
            blk = order[b0:b0 + cfg["triple_block"]]
            g = rng.choice(np.float32([-1, 1]), size=len(blk)) / np.float32(np.sqrt(len(blk)))
            w = psi * (S[:, blk] @ g)

            def signed_part(task):              # M = A'A over w > 0 minus A'A over w < 0
                te, sign = task
                r = te[sign * w[te] > 0]
                A = S[r] * np.sqrt(np.abs(w[r]))[:, None]
                return A.T @ A

            parts = _pmap(signed_part, [(te, s) for te in D.te for s in (1, -1)], D.jobs)
            quarters = [p - q for p, q in zip(parts[::2], parts[1::2])]
            tot = sum(quarters)
            for f, tr in enumerate(D.tr):
                M = np.abs(tot - quarters[f])
                np.fill_diagonal(M, 0.0)
                i, j = divmod(int(np.argmax(M)), d)
                if M[i, j] / np.sqrt(D.ntr[f]) <= thresh:
                    continue
                r = psi * S[:, i] * S[:, j]
                r[D.te[f]] = 0.0
                t = np.abs(S.T @ r) / np.sqrt(D.ntr[f])
                t[[i, j]] = 0.0
                k = int(np.argmax(t))
                if t[k] > confirm:
                    key = tuple(sorted((i, j, k)))
                    hits[f][key] = max(hits[f].get(key, 0.0), float(t[k]))
        if any(hits):
            break
    return [sorted(h, key=lambda t: -h[t])[:cfg["max_pairs"]] for h in hits]


# ==========================================================================
# the compressions of one fold
# ==========================================================================
def build_candidates(D, f):
    """Candidate compressions {name: T} and the feature pool for the learner."""
    cfg, Z, F, d, K, tr, ntr = D.cfg, D.Z, D.F, D.d, D.K, D.tr[f], D.ntr[f]
    cands, pool = {}, {}
    stack = lambda *t: np.column_stack(t).astype(np.float64)
    lead = lambda ds: [a for a in ds if a[4] == 0]

    # ---- order 1: dense directions -----------------------------------------
    dirs, raws = D.directions(f, slice(0, 2 * d), cfg["ridge_lams"], "r",
                              cfg["n_cca_pool"], raw=True)
    dz, rawz = D.directions(f, slice(0, d), (1e-3, 1e-1, 1.0), "rz", 2, raw=True)
    dq, _ = D.directions(f, slice(d, 2 * d), (1e-3, 1e-1, 1.0), "rq", 2)
    for name, t, *_ in lead(dirs + dz + dq):
        cands[name] = t
    best = sorted(lead(dirs + dz + dq), key=lambda a: -a[2])
    if len(best) >= 2:
        cands["dir2d"] = stack(best[0][1], best[1][1])
    at = {(lam, c): (name, t) for name, t, _, lam, c in dirs}
    for m in (2, 4):
        if all((1e-1, c) in at for c in range(m)):
            cands[f"rcomp{m}d"] = stack(*(at[1e-1, c][1] for c in range(m)))
    for lam in (1e-2, 1e-1, 1.0):
        for c in range(cfg["n_cca_pool"]):
            if (lam, c) in at:
                pool[at[lam, c][0]] = at[lam, c][1]
    for name, t, *_ in lead(dz + dq):
        pool[name] = t
    # a linear and an even (scale) direction together: the natural pair when
    # Y has both a location and a dispersion channel
    bz, bq = (next((a[1] for a in ds if a[4] == 0), None) for ds in (dz, dq))
    if bz is not None and bq is not None:
        cands["zq2d"] = stack(bz, bq)
    strength = []
    for nm, col in rawz or raws:
        c0 = col[tr] - col[tr].mean()
        s = np.max(np.abs(D.Psi[tr].T @ c0)) / (ntr * (float(np.std(c0)) + 1e-12))
        strength.append((float(s), nm, col))
    strength.sort(key=lambda s: -s[0])
    for _, nm, col in strength[:8]:
        pool[nm] = col
    for m in (2, 3, 4):
        if len(strength) >= m:
            cands[f"raw{m}d"] = stack(*(s[2] for s in strength[:m]))

    # ---- order 1: sparse directions ----------------------------------------
    # A sparsity path beside the ridge path.  A fixed significance cut is one
    # guess at how many coordinates matter; several selection sizes are
    # offered and held-out likelihood decides.
    C0 = D.C[f]
    sq = C0[:d] ** 2 + C0[d:] ** 2
    # rank on the strongest few basis functions: the signal usually lives in
    # one or two, and the rest only add noise
    top = min(4, K)
    order0 = np.argsort(-np.partition(sq, -top, axis=1)[:, -top:].sum(axis=1))
    for kk in (4, 16, 64, 256):
        if kk >= d:
            continue
        ik = np.sort(order0[:kk])
        for name, t, *_ in D.directions(f, np.r_[ik, d + ik], (1e-3, 1e-1), f"k{kk}.", 1)[0]:
            cands[name] = t
        # the hardest shrinkage there is: equal weights with fitted signs,
        # which wins whenever the true direction is close to uniform
        kstar = int(np.argmax(sq[ik].sum(axis=0)))
        for blk, tag in ((0, "az"), (d, "aq")):
            sg = np.where(C0[blk + ik, kstar] >= 0, np.float32(1), np.float32(-1))
            cands[f"{tag}{kk}"] = (F[:, blk + ik] @ sg).astype(np.float64) / np.sqrt(kk)

    sel = _forward_screen(D, f)
    if sel.size:
        ds, _ = D.directions(f, np.r_[sel, d + sel], (1e-4, 1e-1, 1.0), "s", 2)
        for name, t, *_ in lead(ds):
            cands[name] = t
        ds0 = sorted(lead(ds), key=lambda a: -a[2])
        if len(ds0) >= 2:
            cands["sel2d"] = stack(ds0[0][1], ds0[1][1])
        # the strongest coordinates untouched: a monotone summary keeps the
        # copula intact where a linear-plus-quadratic mixture would not
        for r, j in enumerate(sel[:2]):
            cands[f"coord{r}"] = Z[:, j].astype(np.float64)
        if sel.size >= 2:
            cands["coord2d"] = stack(Z[:, sel[0]], Z[:, sel[1]])
        if bq is not None:
            cands["coordq2d"] = stack(Z[:, sel[0]], bq)

    # ---- order 2 -----------------------------------------------------------
    pairs = D.pairs[f]
    V, cstar, V1 = _best_subspace(D, f, min(cfg["max_eigs"], d))
    spaces = [("o", V, None), ("1", V1, None)]
    # Again inside the coordinates found so far: the moment matrix has a
    # thousand times fewer entries there, so a rotation that is invisible at
    # full width comes out cleanly.
    act = np.array(sorted({int(c) for c in sel} | {c for p in pairs for c in p[:2]}), dtype=int)
    if 2 <= len(act) <= 64:
        spaces.append(("s", _best_subspace(D, f, min(len(act), 8), act)[0], act))
    for tag, Vx, cols in spaces:
        if Vx.shape[1] == 0:
            continue
        pj = ((Z if cols is None else Z[:, cols]) @ Vx).astype(np.float64)
        for c in range(pj.shape[1]):
            pool[f"e{tag}{c}"] = pj[:, c]
        for r in {min(r, pj.shape[1]) for r in (2, 4, 6, 8, pj.shape[1])}:
            cands[f"quad{tag}{r}"] = (pj[:, :r] ** 2).sum(axis=1)
        if pj.shape[1] >= 2:
            cands[f"idx{tag}2d"] = pj[:, :2].copy()
    for i, j, _ in pairs:
        pool[f"z{i}"], pool[f"z{j}"] = Z[:, i], Z[:, j]
        pool[f"p{i}.{j}"] = Z[:, i] * Z[:, j]
    for j in sel[:16]:
        pool[f"z{j}"], pool[f"q{j}"] = Z[:, j], F[:, d + j]
    info = dict(n_sel=int(sel.size), pairs=[p[:2] for p in pairs], n_pool=len(pool))
    return dict(cands=cands, pool=pool, cstar=cstar, info=info,
                lead=best[0][1] if best else None)


def _screen_pool(D, f, pool):
    """Columns of the pool worth showing to the learner.

    A tree ensemble given forty mostly-empty columns spends its capacity on
    them.  Each column is scored on itself and its square; columns the
    structure search put there are kept regardless, because a coordinate found
    only through an interaction has no marginal signal of its own.
    """
    names = list(pool)[:D.cfg["pool_cap"]]
    P = np.column_stack([pool[k] for k in names]).astype(np.float64)
    tr, ntr, K = D.tr[f], D.ntr[f], D.K
    score = 0.0
    X = P[tr]
    for _ in range(2):
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
        score = score + ntr * ((D.Psi[tr].T @ X / ntr) ** 2).sum(axis=0)
        X = X ** 2
    cut = 2 * K + 4.0 * np.sqrt(4.0 * K) + 2.0 * np.log(max(len(names), 2))
    order = np.argsort(-score)
    protected = [j for j, nm in enumerate(names) if nm.startswith(("p", "t", "es", "z", "q"))]
    keep = list(dict.fromkeys(protected[:28] + [j for j in order if score[j] > cut][:24]))[:34]
    if len(keep) < 6:
        keep = list(order[:min(8, len(names))])
    return P[:, keep]


def _learned_candidates(D, built, prefix, seed, folds):
    """Boosted trees alternated with the best transform of Y (ACE), per fold.

    Their fitted values become candidate compressions.
    """
    if not _HAS_GB:
        return {f: {} for f in folds}
    cfg, E, tasks, n_jobs = D.cfg, np.eye(D.K), [], D.jobs
    for f in folds:
        b = built[f]
        pa = _screen_pool(D, f, b["pool"])
        cross = np.linalg.svd(D.Psi[D.tr[f]].T @ pa[D.tr[f]], full_matrices=False)[0][:, 0]
        runs = [(pa, E[0]), (pa, E[1]), (pa, b["cstar"]), (pa, cross)]
        if pa.shape[1] > 8:
            runs.append((pa[:, :8], E[0]))
        tasks += [dict(f=f, i=i, X=X, c=c) for i, (X, c) in enumerate(runs)]
    for it in range(cfg["ace_rounds"]):
        last = it + 1 == cfg["ace_rounds"]
        tasks = [t for t in tasks if np.linalg.norm(t["c"]) > 1e-10]
        models = [HistGradientBoostingRegressor(
            max_iter=cfg["gb_iters" if last else "gb_iters_first"], learning_rate=0.1,
            max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, max_bins=cfg["gb_bins"],
            random_state=seed + 101 * t["f"] + 17 * (t["i"] + 1) + it) for t in tasks]
        data = [(t["X"][D.tr[t["f"]]], D.Psi[D.tr[t["f"]]] @ (t["c"] / np.linalg.norm(t["c"])))
                for t in tasks]
        models = _fit_models(models, data, n_jobs)
        fits = _pmap(lambda a: a[0].predict(a[1]["X"]), list(zip(models, tasks)), n_jobs)
        for t, fit in zip(tasks, fits):
            tr = D.tr[t["f"]]
            t["fit"], t["c"] = fit, D.Psi[tr].T @ fit[tr] / len(tr)
    out = {f: {} for f in folds}
    for t in tasks:
        if float(np.std(t["fit"][D.tr[t["f"]]])) > 1e-10:
            out[t["f"]][f"{prefix}gb{t['i'] + 1}"] = t["fit"]
    for f, got in out.items():
        made = list(got.values())
        if len(made) >= 2:
            got[f"{prefix}gb2d"] = np.column_stack(made[:2])
        if len(made) >= 3:
            got[f"{prefix}gb2db"] = np.column_stack([made[0], made[2]])
            got[f"{prefix}gb3d"] = np.column_stack(made[:3])
        if made and built[f]["lead"] is not None:
            got[f"{prefix}gbdir2d"] = np.column_stack([made[0], built[f]["lead"]])
    return out


# ==========================================================================
# main entry point
# ==========================================================================
def _prepare_response(y, rng):
    """One continuous column for Y, and its number of levels if categorical."""
    if y.shape[1] == 1:
        yv = y[:, 0]
        if yv.dtype.kind not in "fiub":
            yv = np.unique(yv, return_inverse=True)[1]
        yv = yv.astype(np.float64)
    else:
        Zy = column_normal_scores(y, dtype=np.float64)
        Zy -= Zy.mean(axis=0)
        U, s, _ = np.linalg.svd(Zy, full_matrices=False)
        yv = U[:, 0] * s[0]
    levels, code = np.unique(yv, return_inverse=True)
    if len(levels) == len(yv):
        return yv, 0
    # Ties.  Every density model below assumes that the rank of Y is uniform,
    # which fails when Y has atoms: a fine histogram then "predicts" the
    # atoms and reports information that is not there.  Spreading each atom
    # uniformly over its own interval restores the assumption, and since the
    # spread is independent of X it leaves I(X; Y) unchanged.
    return code.ravel() + rng.random(len(yv)), len(levels)


def estimate_mi(x, y, *, seed=0, cfg=None, diagnostics=None):
    """Estimate I(X; Y) in nats.  Blind to everything but the two arrays."""
    cfg = dict(CFG, **(cfg or {}))
    jobs = _auto_jobs() if cfg["n_jobs"] in (None, "auto") else max(1, int(cfg["n_jobs"]))
    x, y = np.asarray(x), np.asarray(y)
    x = x[:, None] if x.ndim == 1 else x
    y = y[:, None] if y.ndim == 1 else y
    n = x.shape[0]
    if n < 64:
        return 0.0
    varies = np.ptp(x, axis=0) > 0
    if not varies.any():
        return 0.0
    Z = column_normal_scores(x if varies.all() else x[:, varies], n_jobs=jobs)
    yv, n_levels = _prepare_response(y, np.random.default_rng([seed, 7919]))
    if n_levels == 1:
        return 0.0
    if n_levels > cfg["max_levels"]:
        n_levels = 0

    v = (np.argsort(np.argsort(yv, kind="stable"), kind="stable") + 0.5) / n
    Psi = _y_basis(np.clip(ndtri(v), -LIM, LIM), v, cfg["y_freqs"])
    folds = range(cfg["folds"])
    part = np.random.default_rng(seed).permutation(n) % cfg["folds"]
    D = _Data(Z, Psi, v, part, cfg, jobs)
    resp = [_Response(yv, D.tr[f], D.te[f], n_levels) for f in folds]
    if any(r.edges is None for r in resp):
        for r in resp:
            r.edges = None
    edges = [r.edges for r in resp]

    # ---- compress ----------------------------------------------------------
    built = _pmap(lambda f: build_candidates(D, f), folds, jobs)
    D.G = D.M = None
    cands = [b["cands"] for b in built]
    gains = [{} for _ in folds]
    width = lambda T: 1 if T.ndim == 1 else T.shape[1]

    def add_and_rank(new):
        """Score new candidates with the small library, in every fold."""
        names = set.intersection(*(set(c) for c in new.values()))
        tasks = [(f, k) for k in sorted(names) for f in new]
        res = _pmap(lambda t: fold_gains(new[t[0]][t[1]], resp[t[0]], rank_library(
            width(new[t[0]][t[1]]), edges[t[0]])), tasks, jobs)
        for (f, k), g in zip(tasks, res):
            gains[f].update({f"{k}|{m}": val for m, val in g.items()})
        for f in new:
            cands[f].update(new[f])

    def learn(prefix, seed):
        """The learner, on the other folds only if it competes on the first."""
        add_and_rank(_learned_candidates(D, built, prefix, seed, [0]))
        mine = [k for k in gains[0] if k.startswith(f"{prefix}gb")]
        if in_the_race(gains[0], mine, cfg["race_z"]):
            add_and_rank(_learned_candidates(D, built, prefix, seed, list(folds)[1:]))

    add_and_rank({f: dict(c) for f, c in enumerate(cands)})
    learn("", seed)
    merged = combine_folds(gains, D.te, n)

    # the third order is searched only when the first two find nothing
    triples = None
    best_gain = max((float(g.mean()) for g in merged.values()), default=0.0)
    if cfg["triples"] and best_gain < cfg["escalate_below"] and 3 <= D.d <= cfg["triple_max_d"]:
        triples = _find_triples(D, np.random.default_rng([seed, 3]))
        if any(triples):
            tri = {f: {} for f in folds}
            for f, b in enumerate(built):
                own = {}
                for r, t in enumerate(triples[f]):
                    own.update({f"z{c}": Z[:, c] for c in t})
                    own["t%d.%d.%d" % t] = tri[f][f"tri{r}"] = np.prod(
                        np.sign(Z[:, t]), axis=1, dtype=np.float64)
                b["pool"] = {**own, **b["pool"]}
            add_and_rank(tri)
            learn("x", seed + 7)
            merged = combine_folds(gains, D.te, n)
    if not merged:
        return 0.0

    # ---- score -------------------------------------------------------------
    top = {}
    for key, g in merged.items():
        nm = key.split("|")[0]
        top[nm] = max(top.get(nm, -np.inf), float(g.mean()))
    ranked = sorted(top, key=lambda s: -top[s])
    multi = [s for s in ranked if width(cands[0][s]) > 1][:1]
    ranked = list(dict.fromkeys(ranked[:cfg["n_full"]] + multi))
    for group in ([0], list(folds)[1:]):
        tasks = []
        for nm in ranked:
            m = width(cands[0][nm])
            for f in group:
                heavy = heavy_library(m, edges[f])
                if f > 0:
                    done = [f"{nm}|{h[0]}" for h in heavy if f"{nm}|{h[0]}" in gains[0]]
                    alive = set(in_the_race(gains[0], done, cfg["race_z"]))
                    heavy = [h for h in heavy if f"{nm}|{h[0]}" in alive]
                tasks += [(f, nm, [h]) for h in heavy]
                tasks.append((f, nm, light_library(m, edges[f])))
        tasks.sort(key=lambda t: len(t[2]))     # the slow single fits first
        for (f, nm, _), g in zip(tasks, _pmap(
                lambda t: fold_gains(cands[t[0]][t[1]], resp[t[0]], t[2]), tasks, jobs)):
            gains[f].update({f"{nm}|{k}": val for k, val in g.items()})
    merged = combine_folds(gains, D.te, n)

    # A compression learned on finitely many rows is a noisy version of the
    # ideal one: the held-out gain is biased low and the training gain biased
    # high by about the same amount.  The model is chosen on held-out gain
    # alone; the reported value is the mean of the two.  Without significant
    # held-out gain there is nothing to correct: the training gain is then
    # pure overfitting, and averaging it in would report it as information.
    value_te, pick = select_and_score(merged, seed=seed)
    value_tr = float(np.mean([gains[f][pick][1] for f in folds]))
    if diagnostics is not None:
        diagnostics.update(pick=pick, ranked=ranked, value_te=value_te, value_tr=value_tr,
                           n_models=len(merged), escalated=triples is not None,
                           triples=triples, n_levels=n_levels, n_jobs=jobs,
                           folds=[b["info"] for b in built])
    g = merged[pick]
    significant = value_te > 3.0 * float(g.std()) / np.sqrt(n)
    return float(0.5 * (value_te + value_tr) if significant else value_te)
