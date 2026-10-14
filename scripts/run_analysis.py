"""Verification, mission-profile simulation, lifetime and cooling / substrate design study.

Writes results/summary.json, results/design_study.csv and figures/.
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pmod import exact                                       # noqa: E402
from pmod import stack as S                                  # noqa: E402
from pmod.fv import AxiFV, log_steps                         # noqa: E402
from pmod.foster import fit_foster, periodic_ripple, simulate, zfun, zth_curve   # noqa: E402
from pmod.lifetime import miner_damage, nf_bayerer, nf_lesit, rainflow           # noqa: E402
from pmod.losses import Inverter, average_losses, igbt_loss_waveform, inverter_losses  # noqa: E402
from pmod.mission import Plant, ac_power, coolant, load_meteo                    # noqa: E402

FIG, RES = ROOT / 'figures', ROOT / 'results'
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 130, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
DT = 600.0
TJ_MAX = 150.0
LIFE_TARGET = 25.0
N_FOSTER = 5


# ============================================================================ verification
def verification():
    out = {}
    # (a) single layer vs exact Bessel series
    S.MATERIALS['test'] = (150.0, 1.0, 1.0)
    a, b, t, k, h = 3e-3, 10e-3, 2e-3, 150.0, 5000.0
    q = 1e6
    P = q * math.pi * a ** 2
    ex = exact.mean_source_temperature(q, a, b, t, k, h, 80000)
    st = S.Stack((S.Layer('slab', 'test', t, b),), a, h)
    refs, errs = [1, 2, 4, 8], []
    for ref in refs:
        m = AxiFV(st, refine=ref)
        errs.append(abs(m.junction_temperature(m.steady(P), P) - ex) / ex)
    out['exact_single_layer'] = dict(theta_mean_exact=ex, rel_err=dict(zip(map(str, refs), errs)),
                                     order=float(-np.polyfit(np.log(refs), np.log(errs), 1)[0]))
    # centre-line profile for the figure
    m8 = AxiFV(st, refine=4)
    T = m8.field(m8.steady(P))
    r_top = m8.rc
    fv_top = T[0] + q * (m8.rc < a) * m8.half_dz_top_over_k
    ex_top = exact.top_temperature(r_top, q, a, b, t, k, h, 20000)
    out['exact_single_layer']['top_profile_max_rel_err_refine4'] = float(np.abs(fv_top - ex_top).max() / ex_top.max())
    # (b) 1-D multilayer: exact series resistance
    st1 = S.Stack((S.Layer('a', 'Cu', 1e-3, 5e-3), S.Layer('b', 'AlN', 0.6e-3, 5e-3), S.Layer('c', 'TIM', 0.1e-3, 5e-3)),
                  5e-3, 4000.0)
    m1 = AxiFV(st1)
    out['one_d_series'] = dict(fv=m1.rth(), exact=st1.one_d_resistance(),
                               rel_err=abs(m1.rth() - st1.one_d_resistance()) / st1.one_d_resistance())
    # (c) mesh convergence of the module Rth
    rth = {}
    for ref in [0.5, 1, 2]:
        rth[str(ref)] = AxiFV(S.base_module(), refine=ref).rth()
    out['module_rth_mesh'] = rth
    return out, (r_top, fv_top, ex_top, a, refs, errs)


def transient_checks(model):
    out = {}
    t, z, res = zth_curve(model)
    out['zth_energy_balance_max_rel'] = float(res['glob_resid'].max())
    out['zth_local_residual_max_rel'] = float(res['local_resid'].max())
    out['zth_final_over_rth'] = float(z[-1] / model.rth())
    # time-step convergence of backward Euler: growth factor of the log-spaced steps
    probe = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    vals = {}
    for g in [1.08, 1.04, 1.02, 1.01]:
        tt, zz, _ = zth_curve(model, t_end=2.0, growth=g)
        vals[g] = np.interp(np.log(probe), np.log(tt), zz)
    ref = vals[1.01]
    out['zth_step_convergence'] = {str(g): float(np.abs(vals[g] - ref).max() / ref.max()) for g in [1.08, 1.04, 1.02]}
    R, tau, err = fit_foster(t, z, N_FOSTER, rth=model.rth())
    out['foster'] = dict(R=R.tolist(), tau=tau.tolist(), max_fit_err_rel=err)
    return out, (t, z, R, tau)


def ripple_check(model, R, tau, inv):
    """50 Hz junction ripple: Foster network vs direct finite-volume simulation."""
    i_pk = inv.i_peak_die(inv.s_rated)
    n = 200
    wave = igbt_loss_waveform(inv, i_pk, n)
    period = 1 / inv.f_grid
    dT_f, mean_f, prof_f = periodic_ripple(R, tau, wave, period)
    # FV: start from the mean-power steady state, run 25 periods
    T0 = model.steady(wave.mean())
    P = np.tile(wave, 25)
    r = model.transient(P, np.full(len(P), period / n), T0=T0)
    last = r['tj'][-n:]
    return dict(ripple_foster_K=dT_f, ripple_fv_K=float(last.max() - last.min()),
                mean_rise_foster_K=mean_f, mean_rise_fv_K=float(last.mean()),
                fv_energy_balance_max_rel=float(r['glob_resid'].max())), (prof_f, last, period)


# ============================================================================ mission
def mission_inputs(inv, plant):
    met, n_gap = load_meteo(ROOT / 'data' / 'ogd-smn_bus_t_historical_2020-2029.csv', YEARS)
    p_ac = ac_power(plant, inv, met.ghi.values, met.tamb.values)
    return met, p_ac, n_gap


def run_case(R, tau, inv, plant, met, p_ac, ripple_table=None):
    """Junction temperature over the mission and the yearly damage with each lifetime model."""
    i_pk = inv.i_peak_die(p_ac)
    p_t, _ = average_losses(inv, i_pk)
    p_loss = inverter_losses(inv, p_ac)
    t_in, t_out, t_cool = coolant(plant, inv, p_loss, met.tamb.values)
    rise, _ = simulate(R, tau, p_t, DT, R * p_t[0])
    tj = t_cool + rise            # mean over a 50 Hz period
    tj_peak = tj + (np.interp(i_pk, ripple_table[0], ripple_table[2]) if ripple_table is not None else 0.0)
    years = met.time.dt.year.values
    d = dict(lesit=[], bayerer=[], bayerer_ext=[], ripple=[])
    secs = (met.time.values.astype('datetime64[s]').astype(float))
    for y in YEARS:
        sel = years == y
        rf = rainflow(tj[sel], secs[sel])
        big = rf['range'] > 0.5
        d['lesit'].append(miner_damage(rf['count'][big], nf_lesit(rf['range'][big], rf['mean'][big])))
        d['bayerer'].append(miner_damage(rf['count'][big], nf_bayerer(rf['range'][big], rf['min'][big], rf['duration'][big])))
        d['bayerer_ext'].append(miner_damage(rf['count'][big], nf_bayerer(rf['range'][big], rf['min'][big],
                                                                         rf['duration'][big], clip_ton=False)))
        if ripple_table is not None:
            dT = np.interp(i_pk[sel], ripple_table[0], ripple_table[1])
            on = p_ac[sel] > 0
            n_cyc = DT * inv.f_grid
            d['ripple'].append(float(np.sum(n_cyc / nf_lesit(dT[on], tj[sel][on]))))
    return dict(tj=tj, tj_peak=tj_peak, t_cool=t_cool, p_t=p_t, p_loss=p_loss, t_in=t_in, t_out=t_out,
                damage={k: np.array(v) for k, v in d.items()})


def ripple_table_for(R, tau, inv, n_pts=25):
    i_max = inv.i_peak_die(inv.s_rated)
    grid = np.linspace(0, i_max, n_pts)
    dT, over = [], []
    for i in grid:
        if i > 0:
            ptp, mean, prof = periodic_ripple(R, tau, igbt_loss_waveform(inv, i, 200), 1 / inv.f_grid, 12)
            dT.append(ptp)
            over.append(prof.max() - mean)   # instantaneous peak above the period mean
        else:
            dT.append(0.0)
            over.append(0.0)
    return grid, np.array(dT), np.array(over)


def life_years(damage_per_year):
    m = float(np.mean(damage_per_year))
    return math.inf if m == 0 else 1.0 / m


# ============================================================================ design study
CONFIGS = [
    ('Al2O3, grease, h=5000', dict(substrate='Al2O3', h=5000.0)),
    ('Si3N4, grease, h=5000', dict(substrate='Si3N4', h=5000.0)),
    ('AlN, grease, h=2500', dict(substrate='AlN', h=2500.0)),
    ('AlN, grease, h=5000 (base)', dict(substrate='AlN', h=5000.0)),
    ('AlN, grease, h=10000', dict(substrate='AlN', h=10000.0)),
    ('AlN, grease, h=20000', dict(substrate='AlN', h=20000.0)),
    ('AlN, pin-fin baseplate, h=15000', dict(substrate='AlN', baseplate=False, h_pinfin=15000.0)),
]
N_PAR = [2, 3, 4, 5, 6, 7, 8, 10, 12]
# design criteria: each adds a more speculative failure mechanism to the previous one
CRITERIA = {
    'A: Tj limit + daily/cloud cycles (LESIT, Bayerer)': ['life_lesit', 'life_bayerer'],
    'B: A + Bayerer with hour-long heating extrapolated': ['life_lesit', 'life_bayerer_ext'],
    'C: B + 50 Hz ripple (LESIT extrapolated to small dT)': ['life_lesit', 'life_bayerer_ext', 'ripple'],
}


def design_study(inv0, plant, met, p_ac):
    rows, fosters = [], {}
    for label, kw in CONFIGS:
        model = AxiFV(S.base_module(**kw))
        t, z, _ = zth_curve(model)
        R, tau, err = fit_foster(t, z, N_FOSTER, rth=model.rth())
        fosters[label] = (R, tau, model.layer_drops())
        for n in N_PAR:
            inv = inv0.with_(n_par=n)
            case = run_case(R, tau, inv, plant, met, p_ac, ripple_table_for(R, tau, inv))
            dm = case['damage']
            rows.append(dict(config=label, n_par=n, rth=model.rth(), tj_max=float(case['tj'].max()),
                             tj_peak_max=float(case['tj_peak'].max()),
                             tj_p99=float(np.percentile(case['tj'][p_ac > 0], 99)),
                             life_lesit=life_years(dm['lesit']), life_bayerer=life_years(dm['bayerer']),
                             life_bayerer_ext=life_years(dm['bayerer_ext']),
                             life_ripple_only=life_years(dm['ripple']),
                             life_A=life_years(np.maximum(dm['lesit'], dm['bayerer'])),
                             life_B=life_years(np.maximum(dm['lesit'], dm['bayerer_ext'])),
                             life_C=life_years(np.maximum(dm['lesit'], dm['bayerer_ext']) + dm['ripple']),
                             loss_mwh_per_year=float(case['p_loss'].sum() * DT / 3.6e9 / len(YEARS))))
        print(f'  {label}: Rth {model.rth():.4f} K/W, Foster fit err {err:.2e}', flush=True)
    df = pd.DataFrame(rows)
    cols = {}
    for crit, col in zip(CRITERIA, ['life_A', 'life_B', 'life_C']):
        ok = df[(df.tj_peak_max <= TJ_MAX) & (df[col] >= LIFE_TARGET)]
        cols[crit] = ok.groupby('config').n_par.min().reindex([c for c, _ in CONFIGS])
    min_par = pd.DataFrame(cols)
    return df, min_par, fosters


# ============================================================================ figures
def fig_verification(vdata, tdata, rdata, model):
    r_top, fv_top, ex_top, a, refs, errs = vdata
    t, z, R, tau = tdata
    prof_f, prof_fv, period = rdata
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4))
    ax[0, 0].plot(r_top * 1e3, ex_top, 'k', label='exact (Bessel series)')
    ax[0, 0].plot(r_top * 1e3, fv_top, 'C1--', label='finite volume')
    ax[0, 0].axvline(a * 1e3, color='grey', lw=0.6)
    ax[0, 0].set(xlabel='r (mm)', ylabel='top-surface rise (K)', title='disc source on a convectively cooled cylinder')
    ax[0, 0].legend(frameon=False, fontsize=7)
    h = np.array([1.0 / r for r in refs])
    ax[0, 1].loglog(h, errs, 'o-', label='mean source temperature')
    ax[0, 1].loglog(h, errs[0] * h ** 2, 'k:', label='slope 2')
    ax[0, 1].set(xlabel='relative cell size', ylabel='relative error', title='mesh convergence')
    ax[0, 1].legend(frameon=False, fontsize=7)
    ax[1, 0].semilogx(t, z, 'k', label='finite volume')
    ax[1, 0].semilogx(t, zfun(t, R, tau), 'C1--', label=f'{len(R)}-term Foster fit')
    ax[1, 0].set(xlabel='time after 1 W step (s)', ylabel='Zth junction-coolant (K/W)', title='thermal impedance')
    ax[1, 0].legend(frameon=False, fontsize=7)
    tt = np.arange(len(prof_fv)) / len(prof_fv) * period * 1e3
    ax[1, 1].plot(tt, prof_fv, 'k', label='finite volume')
    ax[1, 1].plot(tt, prof_f, 'C1--', label='Foster network')
    ax[1, 1].set(xlabel='time in one 50 Hz period (ms)', ylabel='junction rise (K)', title='ripple at rated power')
    ax[1, 1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'fig1_verification.png')
    plt.close(fig)


def fig_breakdown(fosters):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = list(fosters)
    names = []
    for _, (_, _, drops) in fosters.items():
        for n, _ in drops:
            key = 'ceramic' if n.startswith('ceramic') else n
            if key not in names:
                names.append(key)
    bottom = np.zeros(len(labels))
    cmap = plt.get_cmap('tab10')
    for j, nm in enumerate(names):
        v = np.array([sum(x for n, x in fosters[l][2] if (('ceramic' if n.startswith('ceramic') else n) == nm))
                      for l in labels])
        ax.barh(labels, v, left=bottom, color=cmap(j % 10), label=nm)
        bottom += v
    ax.set(xlabel='junction-to-coolant thermal resistance per die (K/W)')
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7, ncol=3, loc='lower right')
    fig.tight_layout()
    fig.savefig(FIG / 'fig2_resistance_breakdown.png')
    plt.close(fig)


def fig_mission(met, p_ac, case, inv):
    fig, ax = plt.subplots(3, 2, figsize=(9, 6.5), sharex='col')
    for j, (start, lab) in enumerate([('2023-07-10', 'clear and cloudy summer days'), ('2023-12-11', 'winter days')]):
        s = (met.time >= pd.Timestamp(start, tz='UTC')) & (met.time < pd.Timestamp(start, tz='UTC') + pd.Timedelta(days=3))
        tt = met.time[s].dt.tz_convert('Europe/Zurich').dt.tz_localize(None)
        ax[0, j].plot(tt, met.ghi[s], color='C1')
        ax[0, j].set(ylabel='irradiance (W/m2)' if j == 0 else None, title=lab)
        ax[1, j].plot(tt, p_ac[s] / inv.s_rated, color='C0')
        ax[1, j].set(ylabel='inverter output (pu)' if j == 0 else None, ylim=(0, 1.05))
        ax[2, j].plot(tt, case['tj'][s], color='C3', label='junction')
        ax[2, j].plot(tt, case['t_cool'][s], color='C2', label='coolant (mean)')
        ax[2, j].plot(tt, met.tamb[s], color='grey', lw=0.8, label='air')
        ax[2, j].set(ylabel='temperature (degC)' if j == 0 else None)
        ax[2, j].tick_params(axis='x', labelrotation=30, labelsize=7)
    ax[2, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'fig3_mission_profile.png')
    plt.close(fig)


def fig_cycles(case, met):
    sel = met.time.dt.year.values == 2023
    secs = met.time.values.astype('datetime64[s]').astype(float)
    rf = rainflow(case['tj'][sel], secs[sel])
    big = rf['range'] > 0.5
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    bins = np.arange(0, rf['range'].max() + 2.5, 2.5)     # cover every cycle
    ax[0].hist(rf['range'][big], bins=bins, weights=rf['count'][big], color='C0')
    ax[0].set(xlabel='junction cycle range (K)', ylabel='cycles in 2023', yscale='log')
    dmg = rf['count'][big] / nf_lesit(rf['range'][big], rf['mean'][big])
    hist, _ = np.histogram(rf['range'][big], bins=bins, weights=dmg)
    ax[1].bar(bins[:-1], hist / hist.sum() * 100, width=2.5, align='edge', color='C3')
    ax[0].set_title(f'{rf["count"][big].sum():.0f} cycles; the largest add the day-night air swing to the loss-driven rise', fontsize=7)
    ax[1].set(xlabel='junction cycle range (K)', ylabel='share of damage (%)', title='LESIT, base design')
    fig.tight_layout()
    fig.savefig(FIG / 'fig4_cycles_and_damage.png')
    plt.close(fig)


def fig_design(df, min_par):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for c, _ in CONFIGS:
        s = df[df.config == c]
        ax[0].semilogy(s.n_par, s.life_B, 'o-', ms=3, label=c)
    ax[0].axhline(LIFE_TARGET, color='k', lw=0.8, ls='--')
    ax[0].set(xlabel='IGBT dies in parallel per switch', ylabel='lifetime, criterion B (years)', ylim=(0.1, 1e4))
    ax[0].legend(frameon=False, fontsize=6)
    lab = [c for c, _ in CONFIGS]
    y = np.arange(len(lab))
    w = 0.27
    for k, crit in enumerate(min_par.columns):
        v = min_par[crit].values
        ax[1].barh(y + (k - 1) * w, v, height=w, label=crit.split(':')[0], color=f'C{k}')
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(lab, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set(xlabel=f'dies per switch for {LIFE_TARGET:.0f} years and Tj <= {TJ_MAX:.0f} C')
    ax[1].legend(frameon=False, fontsize=7, title='criterion', title_fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(FIG / 'fig5_design_study.png')
    plt.close(fig)


# ============================================================================ main
def main():
    t0 = time.time()
    inv, plant = Inverter(), Plant()
    ver, vdata = verification()
    base = AxiFV(S.base_module())
    tr, tdata = transient_checks(base)
    R, tau = tdata[2], tdata[3]
    rip, rdata = ripple_check(base, R, tau, inv)
    ver.update(tr)
    ver['ripple_50Hz'] = rip
    print(json.dumps(ver, indent=1, default=float), flush=True)
    fig_verification(vdata, tdata, rdata, base)

    met, p_ac, n_gap = mission_inputs(inv, plant)
    case = run_case(R, tau, inv, plant, met, p_ac, ripple_table_for(R, tau, inv))
    # coolant loop energy balance: m_dot cp (T_out - T_in) = losses
    q_cool = plant.m_dot * plant.cp * (case['t_out'] - case['t_in'])
    loop_err = float(np.abs(q_cool - case['p_loss']).max() / case['p_loss'].max())
    fig_mission(met, p_ac, case, inv)
    fig_cycles(case, met)

    df, min_par, fosters = design_study(inv, plant, met, p_ac)
    df.to_csv(RES / 'design_study.csv', index=False, float_format='%.5g')
    fig_breakdown(fosters)
    fig_design(df, min_par)

    energy_mwh = p_ac.sum() * DT / 3.6e9 / len(YEARS)
    dm = case['damage']
    summary = dict(
        data=dict(source='MeteoSwiss SwissMetNet BUS (Buchs/Aarau), 10-min global radiation and air temperature',
                  years=YEARS, intervals=len(met), gaps_filled=n_gap),
        inverter=dict(s_rated_kva=inv.s_rated / 1e3, v_ll=inv.v_ll, v_dc=inv.v_dc, f_sw=inv.f_sw, n_par=inv.n_par,
                      modulation_index=inv.m, i_peak_per_die_rated=float(inv.i_peak_die(inv.s_rated)),
                      igbt_loss_per_die_rated_w=float(average_losses(inv, inv.i_peak_die(inv.s_rated))[0]),
                      diode_loss_per_die_rated_w=float(average_losses(inv, inv.i_peak_die(inv.s_rated))[1]),
                      efficiency_rated=float(1 - inverter_losses(inv, inv.s_rated) / inv.s_rated)),
        verification=ver,
        base_design=dict(
            rth_j_coolant=base.rth(), layer_breakdown=dict(base.layer_drops()),
            energy_mwh_per_year=float(energy_mwh), full_load_hours=float(energy_mwh * 1e3 / (inv.s_rated / 1e3)),
            clipping_share_of_time=float((p_ac >= inv.s_rated * 0.9999).mean()),
            tj_max=float(case['tj'].max()), tj_peak_max=float(case['tj_peak'].max()),
            tj_mean_operating=float(case['tj'][p_ac > 0].mean()),
            coolant_loop_balance_max_rel=loop_err,
            life_years=dict(lesit=life_years(dm['lesit']), bayerer=life_years(dm['bayerer']),
                            bayerer_ton_extrapolated=life_years(dm['bayerer_ext']),
                            ripple_50Hz_lesit=life_years(dm['ripple'])),
            damage_per_year=dict(lesit=dm['lesit'].tolist(), bayerer=dm['bayerer'].tolist(),
                                 bayerer_ext=dm['bayerer_ext'].tolist(), ripple=dm['ripple'].tolist())),
        design_min_dies_per_switch={c: min_par[c].to_dict() for c in min_par.columns},
        runtime_s=round(time.time() - t0, 1),
    )
    (RES / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary['base_design'], indent=1, default=float))
    print(df.round(3).to_string())
    print(min_par)


if __name__ == '__main__':
    main()
