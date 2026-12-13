"""Faithful Python ports of the helpers in the last {ojs} cell of index.en.qmd.

Use these to reproduce the exact numbers a seeded simulation in the deck shows
(mulberry32 + randn give the same stream as the browser), and numpy/scipy for
independent re-derivations. Python 3.9+, numpy, scipy only.
"""
import math

import numpy as np

_M32 = 0xFFFFFFFF


def _imul(a, b):
    """JavaScript Math.imul: 32-bit signed integer multiply."""
    r = ((a & _M32) * (b & _M32)) & _M32
    return r - (1 << 32) if r & 0x80000000 else r


def _i32(x):
    x &= _M32
    return x - (1 << 32) if x & 0x80000000 else x


def mulberry32(seed):
    """Same stream as the deck's mulberry32(seed)."""
    a = int(seed) & _M32

    def rng():
        nonlocal a
        a = _i32(a)
        a = _i32(a + 0x6D2B79F5)
        t = _imul(a ^ ((a & _M32) >> 15), 1 | a)
        t = _i32(t + _imul(t ^ ((t & _M32) >> 7), 61 | t)) ^ t
        return ((_i32(t) ^ ((t & _M32) >> 14)) & _M32) / 4294967296

    return rng


def randn(rng):
    """Box-Muller, exactly as the deck: two uniforms per normal draw."""
    u = 0.0
    while u == 0.0:
        u = rng()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * rng())


def expit(x):
    return 1 / (1 + math.exp(-x))


def dnorm(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def pnorm(z):
    """Abramowitz-Stegun 26.2.17, as in the deck (abs error < 7.5e-8)."""
    t = 1 / (1 + 0.2316419 * abs(z))
    p = dnorm(z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    return 1 - p if z >= 0 else p


def qnorm(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if pnorm(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ols_fit(X, y, w=None):
    """Weighted least squares via the normal equations (deck: olsFit)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    A = X.T @ (X * w[:, None])
    b = X.T @ (w * y)
    return np.linalg.solve(A, b)


def logit_fit(X, y, iters=10, tol=1e-6):
    """IRLS logistic regression, as the deck's logitFit (10 iterations max)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta
        mu = np.clip(1 / (1 + np.exp(-eta)), 1e-6, 1 - 1e-6)
        w = mu * (1 - mu)
        z = eta + (y - mu) / w
        nxt = ols_fit(X, z, w)
        delta = np.max(np.abs(nxt - beta))
        beta = nxt
        if delta < tol:
            break
    return beta


class Checker:
    """Collects PASS/FAIL lines; call .done() last (exits 1 if anything failed)."""

    def __init__(self, name):
        self.name, self.fails, self.n = name, 0, 0
        print(f"== {name}")

    def close(self, label, got, want, tol):
        self.n += 1
        ok = abs(got - want) <= tol
        self.fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {label}: got {got:.6g}, deck says {want:.6g} (tol {tol:g})")
        return ok

    def true(self, label, cond, detail=""):
        self.n += 1
        self.fails += not cond
        print(f"{'PASS' if cond else 'FAIL'}  {label}{(' — ' + detail) if detail else ''}")
        return cond

    def done(self):
        print(f"-- {self.name}: {self.n - self.fails}/{self.n} checks passed")
        if self.fails:
            raise SystemExit(1)
