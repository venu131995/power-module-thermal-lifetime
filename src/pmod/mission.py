"""PV-inverter mission profile from measured irradiance and air temperature, and the coolant loop.

PV plant: DC capacity = dc_ac x inverter rating, module temperature from the NOCT model, power temperature
coefficient gamma, inverter output clipped at its rating. Global horizontal irradiance is used as the
plane-of-array value (no transposition model).
Coolant: water-glycol loop with a dry cooler. Inlet = ambient + approach scaled with the heat load;
the die sees the mean of inlet and outlet. The outlet follows from the loop's energy balance
m_dot cp (T_out - T_in) = inverter losses.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .losses import inverter_losses


@dataclass(frozen=True)
class Plant:
    dc_ac: float = 1.25
    gamma: float = -0.0035     # 1/K
    noct: float = 45.0         # degC
    eta_inv: float = 0.985
    m_dot: float = 0.25        # kg/s coolant
    cp: float = 3600.0         # J/kg/K water-glycol
    approach_rated: float = 5.0   # K, dry-cooler approach at rated losses


def load_meteo(path, years=None):
    df = pd.read_csv(path, sep=';', usecols=['reference_timestamp', 'gre000z0', 'tre200s0'])
    df['time'] = pd.to_datetime(df['reference_timestamp'], format='%d.%m.%Y %H:%M').dt.tz_localize('UTC')
    df = df.rename(columns={'gre000z0': 'ghi', 'tre200s0': 'tamb'})[['time', 'ghi', 'tamb']]
    if years is not None:
        df = df[df.time.dt.year.isin(years)]
    df = df.set_index('time')
    n_gap = int(df.isna().any(axis=1).sum())
    df = df.interpolate(limit_direction='both')
    df['ghi'] = df['ghi'].clip(lower=0.0)
    return df.reset_index(), n_gap


def ac_power(plant, inv, ghi, tamb):
    g = np.asarray(ghi, float)
    t_cell = np.asarray(tamb, float) + g * (plant.noct - 20.0) / 800.0
    p_dc = plant.dc_ac * inv.s_rated * g / 1000.0 * (1 + plant.gamma * (t_cell - 25.0))
    return np.clip(p_dc * plant.eta_inv, 0.0, inv.s_rated)


def coolant(plant, inv, p_loss, tamb):
    rated_loss = inverter_losses(inv, inv.s_rated)
    t_in = np.asarray(tamb, float) + plant.approach_rated * np.asarray(p_loss) / rated_loss
    t_out = t_in + np.asarray(p_loss) / (plant.m_dot * plant.cp)
    return t_in, t_out, 0.5 * (t_in + t_out)
