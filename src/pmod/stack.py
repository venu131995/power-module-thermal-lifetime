"""Layer stack of one IGBT die in a liquid-cooled power module.

The die and its share of the substrate and baseplate are modelled as coaxial discs with the same areas
(axisymmetric equivalent of the square chip). Properties are room-temperature handbook values; the model is
linear (no temperature-dependent conductivity).
"""
from dataclasses import dataclass, field, replace
import math

# k [W/m/K], rho [kg/m^3], cp [J/kg/K]
MATERIALS = {
    'Si':      (148.0, 2330.0, 712.0),
    'SAC solder': (57.0, 7400.0, 220.0),
    'Cu':      (390.0, 8960.0, 385.0),
    'AlN':     (170.0, 3260.0, 740.0),
    'Al2O3':   (24.0, 3750.0, 880.0),
    'Si3N4':   (90.0, 3200.0, 680.0),
    'TIM':     (2.0, 2500.0, 800.0),     # thermal grease
}


@dataclass(frozen=True)
class Layer:
    name: str
    material: str
    thickness: float   # m
    radius: float      # m

    @property
    def k(self):
        return MATERIALS[self.material][0]

    @property
    def rho_cp(self):
        m = MATERIALS[self.material]
        return m[1] * m[2]


def equiv_radius(side):
    """Radius of the disc with the area of a square of the given side."""
    return side / math.sqrt(math.pi)


@dataclass(frozen=True)
class Stack:
    layers: tuple
    source_radius: float       # heated area on the die top (m)
    h: float                   # heat-transfer coefficient at the bottom of the last layer, W/m^2/K
    name: str = 'stack'
    meta: dict = field(default_factory=dict, compare=False)

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def radii(self):
        return sorted({l.radius for l in self.layers} | {self.source_radius})

    def one_d_resistance(self):
        """Series 1-D resistance with no heat spreading (every layer only as wide as the source): an upper bound."""
        A = math.pi * self.source_radius ** 2
        return sum(l.thickness / (l.k * A) for l in self.layers) + 1.0 / (self.h * A)


def base_module(substrate='AlN', h=5000.0, baseplate=True, h_pinfin=None):
    """1200 V IGBT die (10 x 10 mm, 120 um) on a DBC substrate, solder, Cu baseplate, grease, cold plate.

    substrate: 'AlN' (0.63 mm), 'Al2O3' (0.38 mm) or 'Si3N4' (0.32 mm, AMB).
    baseplate=False with h_pinfin: direct-cooled pin-fin baseplate (no grease layer); h_pinfin is the
    effective coefficient on the projected baseplate area.
    """
    a = equiv_radius(10e-3)
    r_sub = equiv_radius(20e-3)    # substrate area per die
    r_bp = equiv_radius(28e-3)     # baseplate area per die
    t_cer = {'AlN': 0.63e-3, 'Al2O3': 0.38e-3, 'Si3N4': 0.32e-3}[substrate]
    layers = [
        Layer('die', 'Si', 0.12e-3, a),
        Layer('die solder', 'SAC solder', 0.08e-3, a),
        Layer('DBC Cu top', 'Cu', 0.30e-3, r_sub),
        Layer('ceramic ' + substrate, substrate, t_cer, r_sub),
        Layer('DBC Cu bottom', 'Cu', 0.30e-3, r_sub),
        Layer('system solder', 'SAC solder', 0.15e-3, r_sub),
        Layer('baseplate', 'Cu', 3.0e-3, r_bp),
    ]
    if baseplate:
        layers.append(Layer('grease', 'TIM', 75e-6, r_bp))
        hh = h
        name = f'{substrate}, grease, h = {h:g}'
    else:
        hh = h_pinfin
        name = f'{substrate}, pin-fin baseplate, h = {h_pinfin:g}'
    return Stack(tuple(layers), a, hh, name, meta=dict(substrate=substrate))
