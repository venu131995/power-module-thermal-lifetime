"""Independent checks, written without reusing the solver code they check.

1. Thermal resistance: separate 3-D Cartesian finite-volume solver with the real SQUARE die
   (quarter symmetry), against the axisymmetric equivalent-disc model.
2. Losses: carrier-based PWM simulated switch by switch, against the averaged loss formulas.
3. Lifetime models: hand evaluation of LESIT and Bayerer.
4. Rainflow: four-point method implemented separately, against the three-point ASTM implementation.
5. Hottest instant of the mission: quasi-steady estimate Tj = T_coolant + Rth P, against the pipeline.
6. Mission statistics quoted in the README text (cloud swings, winter load, the most damaging cycles).

Writes results/independent_checks.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / 'results' / 'summary.json').read_text())


# ------------------------------------------------------------------ 1. 3-D square die
def rth_3d(dx, h=5000.0):
    k = {'Si': 148, 'SAC': 57, 'Cu': 390, 'AlN': 170, 'TIM': 2.0}
    layers = [('Si', 0.12e-3, 5e-3), ('SAC', 0.08e-3, 5e-3), ('Cu', 0.3e-3, 10e-3), ('AlN', 0.63e-3, 10e-3),
              ('Cu', 0.3e-3, 10e-3), ('SAC', 0.15e-3, 10e-3), ('Cu', 3e-3, 14e-3), ('TIM', 75e-6, 14e-3)]
    W = 14e-3
    n = int(round(W / dx))
    xc = (np.arange(n) + 0.5) * dx
    zk, dz, hw = [], [], []
    for mat, t, w in layers:
        nz = max(3, int(round(t / 0.05e-3))) if t < 1e-3 else 30
        zk += [k[mat]] * nz
        dz += [t / nz] * nz
        hw += [w] * nz
    zk, dz, hw = map(np.array, (zk, dz, hw))
    nz = len(zk)
    act = (xc[None, :, None] < hw[:, None, None]) & (xc[None, None, :] < hw[:, None, None])
    idx = -np.ones(act.shape, int)
    idx[act] = np.arange(act.sum())
    N = int(act.sum())
    A = dx * dx
    rows, cols, vals = [], [], []
    diag = np.zeros(N)

    def link(i, j, g):
        rows.extend([i, j])
        cols.extend([j, i])
        vals.extend([-g, -g])
        diag[i] += g
        diag[j] += g

    for kk, iy, ix in zip(*np.nonzero(act)):
        i = idx[kk, iy, ix]
        if ix + 1 < n and act[kk, iy, ix + 1]:
            link(i, idx[kk, iy, ix + 1], zk[kk] * dz[kk])
        if iy + 1 < n and act[kk, iy + 1, ix]:
            link(i, idx[kk, iy + 1, ix], zk[kk] * dz[kk])
        if kk + 1 < nz and act[kk + 1, iy, ix]:
            link(i, idx[kk + 1, iy, ix], 1.0 / (dz[kk] / (2 * zk[kk] * A) + dz[kk + 1] / (2 * zk[kk + 1] * A)))
        if kk == nz - 1:
            diag[i] += 1.0 / (dz[kk] / (2 * zk[kk] * A) + 1 / (h * A))
    M = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr() + sp.diags(diag)
    src = (xc[:, None] < 5e-3) & (xc[None, :] < 5e-3)
    q = 1.0 / (10e-3 * 10e-3)          # 1 W over the full 10 x 10 mm die
    b = np.zeros(N)
    b[idx[0][src]] = q * A
    T = spla.spsolve(M.tocsc(), b)
    return float((T[idx[0][src]] + q * dz[0] / (2 * zk[0])).mean()), N


print('1. Rth, square die in 3-D vs equivalent disc (axisymmetric)')
vals = []
for dx in (1.0e-3, 0.5e-3, 0.25e-3):     # grids that align with the 5, 10 and 14 mm edges
    t0 = time.time()
    r, N = rth_3d(dx)
    vals.append(r)
    print(f'   dx = {dx * 1e3:.2f} mm, {N} cells: {r:.5f} K/W ({time.time() - t0:.0f} s)')
p = math.log((vals[0] - vals[1]) / (vals[1] - vals[2])) / math.log(2)
extrap = vals[2] - (vals[1] - vals[2]) / (2 ** p - 1)
axi = S['verification']['module_rth_mesh']['2']
print(f'   observed order {p:.2f}; extrapolated 3-D {extrap:.5f} K/W; axisymmetric {axi:.5f} K/W '
      f'({100 * (axi - extrap) / extrap:+.2f} %)')
OUT = dict(rth_3d_square_die=dict(dx_mm=[1.0, 0.5, 0.25], rth=vals, observed_order=p, extrapolated=extrap,
                                  axisymmetric_finest=axi, rel_diff_axi_vs_3d=(axi - extrap) / extrap))

sys.path.insert(0, str(ROOT / 'src'))
from pmod.lifetime import nf_bayerer, nf_lesit, rainflow     # noqa: E402
from pmod.losses import Inverter, average_losses             # noqa: E402

# ------------------------------------------------------------------ 2. PWM switch by switch
print('2. losses: carrier PWM, 5 grid periods, 2e6 samples')
inv = Inverter()
c = inv.chip
ipk, m = inv.i_peak_die(inv.s_rated), inv.m
t = np.arange(2_000_000) / 2_000_000 * 0.1
ref = m * np.sin(2 * np.pi * 50 * t)
car = 4 * np.abs(((t * inv.f_sw) % 1) - 0.5) - 1
up = ref > car
i = ipk * np.sin(2 * np.pi * 50 * t)
p_cond_t = np.where(up & (i > 0), c.vce0 * i + c.rce * i * i, 0).mean()
p_cond_d = np.where(~up & (i > 0), c.vf0 * i + c.rf * i * i, 0).mean()
tr = np.nonzero(np.diff(up.astype(int)) != 0)[0]
isw = i[tr][i[tr] > 0]
p_sw_t = (c.e_sw / 2 * isw / c.i_ref * inv.v_dc / c.v_ref).sum() / t[-1]
p_rec = (c.e_rec * isw / c.i_ref * inv.v_dc / c.v_ref).sum() / 2 / t[-1]
pt, pd_ = average_losses(inv, ipk)
print(f'   IGBT : PWM {p_cond_t + p_sw_t:.3f} W, formula {pt:.3f} W')
print(f'   diode: PWM {p_cond_d + p_rec:.3f} W, formula {pd_:.3f} W')
OUT['pwm_losses_w'] = dict(igbt_pwm=p_cond_t + p_sw_t, igbt_formula=pt, diode_pwm=p_cond_d + p_rec, diode_formula=pd_)

# ------------------------------------------------------------------ 3. lifetime by hand
print('3. lifetime models by hand')
hand_l = 640 * 60 ** -5 * math.exp(78000 / (8.314 * (90 + 273.15)))
hand_b = (9.30e14 * 60 ** -4.416 * math.exp(1285 / (40 + 273.15)) * 15 ** -0.463 * 10 ** -0.716
          * 12 ** -0.761 * 400 ** -0.5)
print(f'   LESIT dT 60 K, Tm 90 C : hand {hand_l:.6g}, code {float(nf_lesit(60, 90)):.6g}')
print(f'   Bayerer dT 60, Tmin 40, 15 s: hand {hand_b:.6g}, code {float(nf_bayerer(60, 40, 15)):.6g}')


# ------------------------------------------------------------------ 4. rainflow, four-point method
def rainflow_4pt(x):
    x = np.asarray(x, float)
    x = x[np.r_[True, np.diff(x) != 0]]
    s = np.sign(np.diff(x))
    tp = np.r_[0, np.nonzero(s[1:] != s[:-1])[0] + 1, len(x) - 1]
    st, cyc = [], []
    for v in x[tp]:
        st.append(v)
        while len(st) >= 4:
            a, b, cc, dd = st[-4:]
            if abs(b - cc) <= abs(a - b) and abs(b - cc) <= abs(cc - dd):
                cyc.append((abs(b - cc), 1.0))
                del st[-3:-1]
            else:
                break
    cyc += [(abs(b - a), 0.5) for a, b in zip(st[:-1], st[1:])]
    return np.array(cyc)


print('4. rainflow: four-point vs three-point on a 20 000-point random walk')
xw = np.cumsum(np.random.default_rng(3).standard_normal(20000))
c4, c3 = rainflow_4pt(xw), rainflow(xw)
print(f'   cycles {c4[:, 1].sum():.1f} vs {c3["count"].sum():.1f}; '
      f'sum(range^5 * count) {np.sum(c4[:, 0] ** 5 * c4[:, 1]):.6e} vs {np.sum(c3["range"] ** 5 * c3["count"]):.6e}')

# ------------------------------------------------------------------ 5. hottest instant
print('5. hottest instant of the mission (quasi-steady: 10-min steps >> 3 s module time constant)')
from pmod.losses import inverter_losses                     # noqa: E402
from pmod.mission import Plant, ac_power, coolant, load_meteo  # noqa: E402
met, _ = load_meteo(ROOT / 'data' / 'ogd-smn_bus_t_historical_2020-2029.csv', S['data']['years'])
pl = Plant()
p = ac_power(pl, inv, met.ghi.values, met.tamb.values)
pt_all, _ = average_losses(inv, inv.i_peak_die(p))
_, _, tc = coolant(pl, inv, inverter_losses(inv, p), met.tamb.values)
tj = tc + S['base_design']['rth_j_coolant'] * pt_all
k = int(tj.argmax())
print(f'   quasi-steady {tj.max():.3f} C at {met.time[k]} (air {met.tamb.values[k]:.1f} C); '
      f'pipeline {S["base_design"]["tj_max"]:.3f} C')
OUT['hottest_instant'] = dict(quasi_steady_c=float(tj.max()), pipeline_c=S['base_design']['tj_max'],
                              time_utc=str(met.time[k]), air_c=float(met.tamb.values[k]))

# ------------------------------------------------------------------ 6. mission statistics in the README text
print('6. mission statistics, base design (pipeline junction temperature)')
sys.path.insert(0, str(ROOT / 'scripts'))
import run_analysis as ra                                    # noqa: E402
from pmod import stack                                       # noqa: E402
from pmod.foster import fit_foster, zth_curve                # noqa: E402
from pmod.fv import AxiFV                                    # noqa: E402
from pmod.lifetime import nf_lesit as lesit                  # noqa: E402

base = AxiFV(stack.base_module())
tz, zz, _ = zth_curve(base)
Rf, tauf, _ = fit_foster(tz, zz, ra.N_FOSTER, rth=base.rth())
case = ra.run_case(Rf, tauf, inv, pl, met, p, ra.ripple_table_for(Rf, tauf, inv))
tjm = case['tj']
swing = float(np.abs(np.diff(tjm)).max())
win = np.isin(met.time.dt.month.values, [12, 1, 2])
winter_share = float(((p > 0.4 * inv.s_rated) & win).sum() / ((p > 0) & win).sum())
sel = met.time.dt.year.values == 2023
secs = met.time.values.astype('datetime64[s]').astype(float)
rf = rainflow(tjm[sel], secs[sel])
big = rf['range'] > 0.5
r, cnt, mn = rf['range'][big], rf['count'][big], rf['min'][big]
dmg = cnt / lesit(r, rf['mean'][big])
g45 = r > 45
OUT['mission_stats'] = dict(
    max_10min_swing_K=swing,
    winter_share_of_operating_time_above_40pct=winter_share,
    cycles_2023_above_45K=float(cnt[g45].sum()),
    lesit_damage_share_2023_above_45K=float(dmg[g45].sum() / dmg.sum()),
    mean_min_tj_cycles_above_45K_c=float(np.average(mn[g45], weights=cnt[g45])),
    mean_min_tj_cycles_above_5K_c=float(np.average(mn[r > 5], weights=cnt[r > 5])))
for key, v in OUT['mission_stats'].items():
    print(f'   {key}: {v:.4g}')

(ROOT / 'results' / 'independent_checks.json').write_text(json.dumps(OUT, indent=2, default=float))
