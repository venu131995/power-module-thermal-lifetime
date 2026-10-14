"""Exact steady solution for a disc heat source on a single-layer cylinder with a convective base.

Cylinder 0 < r < b, 0 < z < t, conductivity k. Flux q enters over r < a at z = 0; the rest of the top and
the rim r = b are adiabatic; at z = t, -k dT/dz = h (T - T_f). Separation of variables gives

    theta(r, z) = A0 + B0 z + sum_n J0(l_n r) [A_n cosh(l_n z) + B_n sinh(l_n z)],   J1(l_n b) = 0

with the top flux expanded in the same Bessel basis. Derived from scratch for this project; used to verify
the finite-volume solver (spreading resistance is the hard part to get right).
"""
import numpy as np
from scipy.special import j0, j1, jn_zeros


def _coeffs(q, a, b, t, k, h, n_terms):
    lam = jn_zeros(1, n_terms) / b
    c0 = q * a ** 2 / b ** 2
    cn = (q * a * j1(lam * a) / lam) / (0.5 * b ** 2 * j0(lam * b) ** 2)
    A0 = c0 / h + c0 * t / k
    th = np.tanh(lam * t)
    phi = (k * lam + h * th) / (k * lam * th + h)
    An = cn * phi / (k * lam)          # amplitude of J0 terms at z = 0
    return lam, A0, An


def top_temperature(r, q, a, b, t, k, h, n_terms=20000):
    """theta(r, z = 0) above the fluid temperature."""
    lam, A0, An = _coeffs(q, a, b, t, k, h, n_terms)
    r = np.atleast_1d(r)
    return A0 + (An[None, :] * j0(lam[None, :] * r[:, None])).sum(axis=1)


def mean_source_temperature(q, a, b, t, k, h, n_terms=20000):
    """Area-mean theta over the heated disc r < a at z = 0."""
    lam, A0, An = _coeffs(q, a, b, t, k, h, n_terms)
    return A0 + float((An * 2.0 * j1(lam * a) / (lam * a)).sum())
