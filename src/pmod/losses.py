"""IGBT and diode losses in a three-phase two-level inverter with sinusoidal PWM.

Chip parameters are representative of a 1200 V / 100 A trench field-stop IGBT chip and its freewheeling
diode at Tj = 125 degC; they are not taken from a particular datasheet. Linear conduction models
(threshold + slope resistance), switching energies proportional to current and to DC voltage.
"""
from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass(frozen=True)
class Chip:
    vce0: float = 0.85       # V
    rce: float = 11.5e-3     # ohm  -> Vce(sat) = 2.0 V at 100 A
    e_sw: float = 21e-3      # J, Eon + Eoff at i_ref, v_ref
    vf0: float = 1.0         # V
    rf: float = 7.5e-3       # ohm  -> VF = 1.75 V at 100 A
    e_rec: float = 8e-3      # J
    i_ref: float = 100.0     # A
    v_ref: float = 600.0     # V


@dataclass(frozen=True)
class Inverter:
    s_rated: float = 400e3   # VA
    v_ll: float = 400.0      # V rms line-to-line (grid side)
    v_dc: float = 750.0      # V
    f_sw: float = 4000.0     # Hz
    f_grid: float = 50.0     # Hz
    n_par: int = 10          # IGBT dies in parallel per switch
    cos_phi: float = 1.0
    chip: Chip = Chip()

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def m(self):
        """Modulation index of sinusoidal PWM."""
        return 2.0 * math.sqrt(2.0) * self.v_ll / math.sqrt(3.0) / self.v_dc

    def i_peak_die(self, p_ac):
        """Peak phase current per die for AC power p_ac (W)."""
        return math.sqrt(2.0) * np.asarray(p_ac, float) / (math.sqrt(3.0) * self.v_ll * self.cos_phi) / self.n_par


def average_losses(inv, i_pk):
    """Mean IGBT and diode losses per die (W) over a fundamental period, for peak current i_pk per die."""
    c, m, cphi = inv.chip, inv.m, inv.cos_phi
    i = np.asarray(i_pk, float)
    sw = inv.f_sw * (i / (math.pi * c.i_ref)) * (inv.v_dc / c.v_ref)
    p_t = c.vce0 * i * (1 / (2 * math.pi) + m * cphi / 8) + c.rce * i ** 2 * (1 / 8 + m * cphi / (3 * math.pi)) \
        + c.e_sw * sw
    p_d = c.vf0 * i * (1 / (2 * math.pi) - m * cphi / 8) + c.rf * i ** 2 * (1 / 8 - m * cphi / (3 * math.pi)) \
        + c.e_rec * sw
    return p_t, p_d


def igbt_loss_waveform(inv, i_pk, n=400):
    """Instantaneous IGBT loss over one fundamental period (switching losses averaged per PWM period).

    The upper IGBT conducts while the phase current is positive, with duty (1 + m sin(wt + phi)) / 2.
    The period mean equals the IGBT part of `average_losses`.
    """
    c, m = inv.chip, inv.m
    phi = math.acos(inv.cos_phi)
    wt = (np.arange(n) + 0.5) * 2 * math.pi / n
    i = i_pk * np.sin(wt)
    d = 0.5 * (1 + m * np.sin(wt + phi))
    on = i > 0
    p = np.where(on, (c.vce0 * i + c.rce * i ** 2) * d
                 + inv.f_sw * c.e_sw * (i / c.i_ref) * (inv.v_dc / c.v_ref), 0.0)
    return p


def inverter_losses(inv, p_ac):
    """Total semiconductor losses of the inverter (6 switch positions x n_par dies), W."""
    p_t, p_d = average_losses(inv, inv.i_peak_die(p_ac))
    return 6 * inv.n_par * (p_t + p_d)
