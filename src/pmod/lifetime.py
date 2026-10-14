"""Rainflow cycle counting (ASTM E1049-85, three-point method) and power-cycling lifetime models."""
import numpy as np


def turning_points(x):
    """Indices of the local extrema of a series (plateaus collapsed), keeping the end points."""
    x = np.asarray(x, float)
    d = np.diff(x)
    keep = np.nonzero(d)[0]
    if len(keep) == 0:
        return np.array([0])
    idx = np.concatenate([[keep[0]], keep + 1])          # remove repeated values
    xs = x[idx]
    s = np.sign(np.diff(xs))
    turn = np.nonzero(s[1:] != s[:-1])[0] + 1
    return idx[np.concatenate([[0], turn, [len(idx) - 1]])]


def rainflow(x, t=None):
    """Return arrays (range, mean, minimum, count, duration) of the cycles in x.

    count is 1.0 for full cycles and 0.5 for half cycles left in the residue. duration is the time of the
    excursion that forms the range (heating or cooling time), using t if given, else sample indices.
    """
    x = np.asarray(x, float)
    t = np.arange(len(x), dtype=float) if t is None else np.asarray(t, float)
    tp = turning_points(x)
    stack = []
    out = []
    for i in tp:
        stack.append(i)
        while len(stack) >= 3:
            X = abs(x[stack[-1]] - x[stack[-2]])
            Y = abs(x[stack[-2]] - x[stack[-3]])
            if X < Y:
                break
            a, b = stack[-3], stack[-2]
            if len(stack) == 3:
                out.append((a, b, 0.5))
                stack.pop(0)
            else:
                out.append((a, b, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:]):
        out.append((a, b, 0.5))
    if not out:
        return {k: np.array([]) for k in ('range', 'mean', 'min', 'count', 'duration')}
    a = np.array([o[0] for o in out])
    b = np.array([o[1] for o in out])
    return dict(range=np.abs(x[b] - x[a]), mean=0.5 * (x[a] + x[b]), min=np.minimum(x[a], x[b]),
                count=np.array([o[2] for o in out]), duration=np.abs(t[b] - t[a]))


# ---------------------------------------------------------------- lifetime models
def nf_lesit(dT, t_mean_c, A=640.0, alpha=-5.0, Q=7.8e4):
    """LESIT (Held et al., 1997): Nf = A dT^alpha exp(Q / (R Tm)), Tm the mean junction temperature."""
    dT = np.maximum(np.asarray(dT, float), 1e-9)
    return A * dT ** alpha * np.exp(Q / (8.314 * (np.asarray(t_mean_c) + 273.15)))


def nf_bayerer(dT, t_min_c, t_on, i_wire=10.0, v_class=12.0, d_wire=400.0, clip_ton=True):
    """Bayerer et al., CIPS 2008, for IGBT modules (bond wires and chip solder).

    Validity ranges of the original fit: dT 45-150 K, Tj,min 20-120 degC, t_on 1-15 s. With clip_ton the
    heating time is clipped to that range (the published model is not meant for hour-long cycles).
    i_wire: current per bond-wire foot (A); v_class: blocking voltage / 100 V; d_wire in um.
    """
    dT = np.maximum(np.asarray(dT, float), 1e-9)
    ton = np.asarray(t_on, float)
    if clip_ton:
        ton = np.clip(ton, 1.0, 15.0)
    else:
        ton = np.maximum(ton, 1e-3)
    return (9.30e14 * dT ** -4.416 * np.exp(1285.0 / (np.asarray(t_min_c) + 273.15)) * ton ** -0.463
            * i_wire ** -0.716 * v_class ** -0.761 * d_wire ** -0.5)


def miner_damage(counts, nf):
    return float(np.sum(np.asarray(counts) / np.asarray(nf)))
