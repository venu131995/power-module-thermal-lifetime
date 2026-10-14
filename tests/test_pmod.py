import collections
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pmod import exact                       # noqa: E402
from pmod import stack as S                  # noqa: E402
from pmod.foster import fit_foster, periodic_ripple, simulate, zfun   # noqa: E402
from pmod.fv import AxiFV, log_steps         # noqa: E402
from pmod.lifetime import nf_bayerer, nf_lesit, rainflow              # noqa: E402
from pmod.losses import Inverter, average_losses, igbt_loss_waveform, inverter_losses  # noqa: E402
from pmod.mission import Plant, ac_power, coolant                     # noqa: E402

S.MATERIALS['test'] = (150.0, 1.0, 1.0)


def _slab():
    return S.Stack((S.Layer('slab', 'test', 2e-3, 10e-3),), 3e-3, 5000.0)


def test_exact_series_converged():
    args = (1e6, 3e-3, 10e-3, 2e-3, 150.0, 5000.0)
    assert exact.mean_source_temperature(*args, 20000) == pytest.approx(
        exact.mean_source_temperature(*args, 80000), rel=1e-8)


def test_fv_matches_exact_spreading_second_order():
    q, a = 1e6, 3e-3
    P = q * math.pi * a ** 2
    ex = exact.mean_source_temperature(q, a, 10e-3, 2e-3, 150.0, 5000.0, 80000)
    errs = []
    for ref in (1, 2, 4):
        m = AxiFV(_slab(), refine=ref)
        errs.append(abs(m.junction_temperature(m.steady(P), P) - ex) / ex)
    assert errs[0] < 2e-3
    assert np.log2(errs[0] / errs[2]) / 2 > 1.7


def test_one_d_series_resistance_exact():
    st = S.Stack((S.Layer('a', 'Cu', 1e-3, 5e-3), S.Layer('b', 'AlN', 0.6e-3, 5e-3),
                  S.Layer('c', 'TIM', 0.1e-3, 5e-3)), 5e-3, 4000.0)
    assert AxiFV(st).rth() == pytest.approx(st.one_d_resistance(), rel=1e-10)


def test_layer_breakdown_adds_up():
    m = AxiFV(S.base_module())
    assert sum(v for _, v in m.layer_drops()) == pytest.approx(m.rth(), rel=1e-10)


def test_transient_energy_balance_and_steady_limit():
    m = AxiFV(S.base_module(), refine=0.5)
    dts = log_steps(100.0, 1e-5, 1.15)
    r = m.transient(np.full(len(dts), 3.0), dts)
    assert r['glob_resid'].max() < 1e-9
    assert r['local_resid'].max() < 1e-9
    assert r['tj'][-1] == pytest.approx(3.0 * m.rth(), rel=1e-4)


def test_spreading_helps():
    st = S.base_module()
    assert AxiFV(st).rth() < st.one_d_resistance()


def test_foster_simulation_is_exact_for_constant_power():
    R = np.array([0.01, 0.05, 0.3])
    tau = np.array([1e-3, 0.05, 3.0])
    dt = 0.01
    out, _ = simulate(R, tau, np.full(500, 2.0), dt)
    assert np.allclose(out, 2.0 * zfun(np.arange(1, 501) * dt, R, tau), atol=1e-12)
    # batched equals single
    P = np.random.default_rng(0).uniform(0, 5, (300, 2))
    ob, _ = simulate(R, tau, P, dt)
    o1, _ = simulate(R, tau, P[:, 1], dt)
    assert np.allclose(ob[:, 1], o1)


def test_foster_fit_recovers_known_network():
    R = np.array([0.02, 0.08, 0.3])
    tau = np.array([2e-3, 0.08, 2.5])
    t = np.logspace(-5, 2, 300)
    Rf, tf, err = fit_foster(t, zfun(t, R, tau), 3, rth=R.sum())
    assert err < 1e-6
    assert np.allclose(Rf, R, rtol=1e-3) and np.allclose(tf, tau, rtol=1e-3)


def test_loss_waveform_mean_equals_average_formula():
    inv = Inverter()
    for i in (10.0, 50.0, 81.6):
        w = igbt_loss_waveform(inv, i, 20000)
        assert w.mean() == pytest.approx(average_losses(inv, i)[0], rel=1e-6)
    eff = 1 - inverter_losses(inv, inv.s_rated) / inv.s_rated
    assert 0.97 < eff < 0.995


def test_ripple_grows_with_current():
    R = np.array([0.005, 0.02, 0.05, 0.06, 0.32])
    tau = np.array([4e-5, 8e-4, 0.016, 0.14, 3.0])
    inv = Inverter()
    r1 = periodic_ripple(R, tau, igbt_loss_waveform(inv, 40.0, 200), 0.02)[0]
    r2 = periodic_ripple(R, tau, igbt_loss_waveform(inv, 80.0, 200), 0.02)[0]
    assert 0 < r1 < r2


def test_rainflow_astm_example():
    # ASTM E1049-85, rainflow counting example
    r = rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    c = collections.defaultdict(float)
    for rng, n in zip(r['range'], r['count']):
        c[float(rng)] += n
    assert dict(c) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_rainflow_sine_counts_full_cycles():
    x = np.sin(np.linspace(0, 2 * np.pi * 20, 4001))
    r = rainflow(x)
    full = r['count'][np.isclose(r['range'], 2.0, atol=1e-3)].sum()
    assert full == pytest.approx(20.0, abs=0.5)


def test_lifetime_models_monotonic():
    assert nf_lesit(40, 80) > nf_lesit(60, 80) > nf_lesit(60, 110)
    assert nf_bayerer(50, 40, 5) > nf_bayerer(80, 40, 5)
    assert nf_bayerer(50, 40, 100, clip_ton=True) == pytest.approx(nf_bayerer(50, 40, 15))
    assert nf_bayerer(50, 40, 100, clip_ton=False) < nf_bayerer(50, 40, 15)


def test_pv_power_and_coolant_balance():
    inv, plant = Inverter(), Plant()
    ghi = np.array([0.0, 200.0, 800.0, 1100.0])
    p = ac_power(plant, inv, ghi, np.full(4, 20.0))
    assert p[0] == 0 and np.all(np.diff(p) >= 0) and p.max() <= inv.s_rated
    loss = inverter_losses(inv, p)
    t_in, t_out, t_m = coolant(plant, inv, loss, np.full(4, 20.0))
    assert np.allclose(plant.m_dot * plant.cp * (t_out - t_in), loss)
