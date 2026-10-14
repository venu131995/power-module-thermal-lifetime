"""Thermal impedance Zth(t) and its Foster RC network, the form used in power-module datasheets."""
import numpy as np
from scipy.optimize import least_squares

from .fv import log_steps


def zth_curve(model, t_end=200.0, dt0=1e-6, growth=1.04):
    """Junction temperature rise per watt after a 1 W step, from the finite-volume model."""
    dts = log_steps(t_end, dt0, growth)
    r = model.transient(np.ones(len(dts)), dts)
    return r['t'][1:], r['tj'][1:], r


def fit_foster(t, z, n_terms=5, rth=None):
    """Fit Zth(t) = sum R_i (1 - exp(-t / tau_i)) with positive R_i, tau_i.

    If rth is given, the R_i are constrained to sum to it (exact steady state).
    Residuals are relative to the steady value on log-spaced samples, so all time scales count equally.
    """
    zinf = rth if rth is not None else z[-1]
    tau0 = np.logspace(np.log10(t[0] * 10), np.log10(t[-1] / 5), n_terms)
    x0 = np.concatenate([np.log(np.full(n_terms, zinf / n_terms)), np.log(tau0)])

    def unpack(x):
        R = np.exp(x[:n_terms])
        if rth is not None:
            R = R * rth / R.sum()
        return R, np.exp(x[n_terms:])

    def res(x):
        with np.errstate(over='ignore', invalid='ignore'):
            R, tau = unpack(x)
            r = (zfun(t, R, tau) - z) / zinf
        return np.where(np.isfinite(r), r, 1e3)

    sol = least_squares(res, x0, method='lm', max_nfev=20000)
    R, tau = unpack(sol.x)
    order = np.argsort(tau)
    return R[order], tau[order], float(np.abs(res(sol.x)).max())


def zfun(t, R, tau):
    t = np.asarray(t, float)
    return (R[None, :] * (1.0 - np.exp(-t[:, None] / tau[None, :]))).sum(axis=1)


def simulate(R, tau, P, dt, state0=None):
    """Junction rise for a power held constant within each step (exact for piecewise-constant P).

    P: (n,) or (n, cases); dt scalar or (n,). Returns the rise at the END of each step and the RC states.
    """
    P = np.asarray(P, float)
    squeeze = P.ndim == 1
    P2 = P[:, None] if squeeze else P
    dt = np.broadcast_to(np.asarray(dt, float), P2.shape[:1])
    x = np.zeros((P2.shape[1], len(R))) if state0 is None else np.array(state0, float).reshape(P2.shape[1], len(R))
    out = np.empty(P2.shape)
    E = np.exp(-dt[:, None] / tau[None, :])
    for i in range(P2.shape[0]):
        RP = R[None, :] * P2[i][:, None]
        x = RP + (x - RP) * E[i]
        out[i] = x.sum(axis=1)
    return (out[:, 0], x[0]) if squeeze else (out, x)


def periodic_ripple(R, tau, p_wave, period, n_periods=20):
    """Peak-to-peak and mean junction rise for a periodic loss waveform (periodic steady state).

    The slow RC branches are started at their mean-power steady value so few periods are needed.
    """
    p_wave = np.asarray(p_wave, float)
    n = len(p_wave)
    dt = period / n
    x = R * p_wave.mean()
    for _ in range(n_periods):
        out, x = simulate(R, tau, p_wave, dt, x)
    return float(out.max() - out.min()), float(out.mean()), out
