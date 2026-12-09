# Power-Module Thermal & Lifetime Model of a Solar Inverter on Real Swiss Weather

How hot do the IGBT chips in a liquid-cooled solar inverter get over six real years of Swiss weather, how
long will they last, and how much silicon can a better substrate or cold plate save?

The project chains five models, each verified on its own:

1. **Heat conduction in the module stack** (die, solders, DBC substrate, baseplate, grease, cold plate):
   an axisymmetric finite-volume solver, steady and transient.
2. **Thermal impedance Zth(t)** and a 5-term **Foster network**, the form used in module datasheets.
3. **Inverter losses**: conduction and switching losses of a three-phase, two-level inverter with sinusoidal PWM.
4. **Mission profile**: 315,648 ten-minute intervals (2020-2025) of measured irradiance and air temperature
   from MeteoSwiss station Buchs/Aarau (near Baden), turned into PV-inverter output and coolant temperature.
5. **Lifetime**: rainflow counting of the junction temperature, then Miner's rule with two published
   power-cycling models (LESIT and Bayerer/CIPS 2008), including the 50 Hz ripple within each grid period.

## In short

| Question | Answer |
|---|---|
| Junction-to-coolant resistance of one 10 x 10 mm IGBT die (AlN DBC, Cu baseplate, grease, h = 5000 W/m2K) | **0.454 K/W**. An independent 3-D model with the real square die gives 0.453 K/W. |
| Where is the resistance? | 65 % in the coolant film, 12 % in the grease, 6 % each in the AlN ceramic and the baseplate. Better cooling helps far more than a better substrate. |
| Base design over 2020-2025 (400 kVA, 10 dies per switch) | Hottest junction **73.8 degC** (19 June 2022, 34 degC air, full power), including 4.5 K of 50 Hz ripple on top of the period mean. |
| Lifetime of the base design | **98 years** even with every wear-out mechanism below combined (108 years or more for each model on its own), so a 10-die design has a large margin. |
| How much silicon does better cooling save? (25-year life, peak Tj <= 150 degC) | **25-40 % fewer dies** with a pin-fin baseplate (h = 15,000) than the base design. A weak cold plate (h = 2500) needs **20-43 % more**. AlN or Si3N4 instead of Al2O3 saves up to 20 %. The range depends on the lifetime criterion. |
| How sure are the lifetime numbers? | Not very. For the same base design the published models differ by about **2,400x** (108 to 261,000 years), because Swiss PV cycles are slow and small, outside the range the models were fitted on. The design ranking is robust; absolute lifetimes are not. |

## Models

**Stack.** One IGBT die (10 x 10 mm, 120 um Si) on 80 um SAC solder, a DBC substrate (0.3 mm Cu / ceramic /
0.3 mm Cu) on a 20 x 20 mm share, 150 um system solder, a 3 mm Cu baseplate on a 28 x 28 mm share, 75 um of grease
(k = 2 W/mK), and a cold plate described by its heat-transfer coefficient h. Squares are replaced by discs of
equal area. Properties are handbook values at room temperature, and the model is linear.

**Finite volumes.** Axisymmetric (r, z) mesh aligned with every layer and footprint edge. Radial conductances
use the exact logarithmic form for cylindrical shells; axial ones use half-cell resistances in series, so the
large conductivity jumps between layers are handled exactly. Transient runs use backward Euler with the matrix
factorised once per time step size.

**Losses** (representative 1200 V / 100 A trench field-stop chip at 125 degC, not a specific datasheet):
Vce = 0.85 V + 11.5 mOhm x I, Eon + Eoff = 21 mJ at 100 A / 600 V; diode VF = 1.0 V + 7.5 mOhm x I, Erec = 8 mJ.
Inverter: 400 kVA, 400 V grid, 750 V DC (modulation index 0.871), 4 kHz, unity power factor. At full power
each IGBT die dissipates **62.6 W** and each diode 16.1 W, an inverter efficiency of 98.8 %.

**Mission.** PV plant with a DC/AC ratio of 1.25, NOCT module temperature, -0.35 %/K, inverter clipped at its
rating (1.2 % of the time). Coolant: 0.25 kg/s water-glycol and a dry cooler with a 5 K approach at full load.
The mean coolant temperature follows from the loop's energy balance. The die sees the coolant temperature plus
the Foster-network response to its loss. The 50 Hz ripple comes from the Foster network driven by the
instantaneous loss over one grid period.

**Lifetime.** Rainflow counting (ASTM E1049 three-point method) of each year's junction temperature, then
Miner's rule with:
* **LESIT** (Held et al. 1997): Nf = 640 dT^-5 exp(78 kJ/mol / (R Tm)).
* **Bayerer** (CIPS 2008), with the heating time clipped to its fitted range of 1-15 s.
* **Bayerer with the heating time extrapolated** to the real minutes-to-hours of PV cycles.
* **50 Hz ripple**: 30,000 cycles per operating 10-minute interval, with LESIT extrapolated to a few kelvin.

## Verification

| Check | Result |
|---|---|
| Disc source on a convectively cooled cylinder vs my exact Bessel-series solution (derived for this project) | relative error 9.1e-4, 2.5e-4, 7.0e-5, 1.9e-5 on 4 meshes: **order 1.86**; whole surface profile within 3.4e-4 |
| Uniform 1-D stack of three layers vs series resistance | 2.3e-12 |
| Module Rth on 3 meshes | 0.45454 / 0.45423 / 0.45414 K/W |
| Independent 3-D solver, real square die, 1 / 0.5 / 0.25 mm grids | 0.45568 / 0.45393 / 0.45337 K/W, extrapolated 0.4531 K/W: the disc approximation (0.45414 K/W) is 0.23 % higher |
| Transient energy balance (stored = generated - convected), every step | 1.7e-11 globally, 1.5e-12 per cell |
| Zth time-step convergence (step growth 1.08 / 1.04 / 1.02 vs 1.01) | 2.0e-3 / 9.1e-4 / 3.1e-4 |
| 5-term Foster fit of Zth (1 us to 200 s) | max error 0.2 % of Rth; Zth(200 s) = Rth to 2e-13 |
| 50 Hz ripple at full power: Foster network vs direct finite-volume run | 7.29 vs 7.35 K peak-to-peak; mean rise 28.45 vs 28.45 K |
| Averaged loss formulas vs carrier PWM simulated switch by switch | IGBT 62.559 vs 62.563 W; diode 16.132 vs 16.129 W |
| Rainflow vs the ASTM E1049 worked example; vs an independent four-point implementation | exact; identical counts on a 20,000-point random walk |
| Coolant loop energy balance (m cp dT = losses) | 7.7e-16 |
| Hottest instant vs a quasi-steady hand estimate (10-min steps are much longer than the 3 s module time constant) | 69.359 vs 69.359 degC (period mean) |

The model is pure conduction in solids. The coolant is represented by h and a lumped loop energy balance, so
there is no flow field and no momentum balance; the energy balance is checked globally and cell by cell
(above). 14 automated tests in `tests/`; the independent checks are in `scripts/independent_checks.py`
(output, including the mission statistics quoted below, in `results/independent_checks.json`).

![verification](figures/fig1_verification.png)

## Results

### Where the thermal resistance sits

![resistance breakdown](figures/fig2_resistance_breakdown.png)

| Design | Rth junction-coolant (K/W) |
|---|---|
| Al2O3 DBC, grease, h = 5000 | 0.534 |
| Si3N4 AMB, grease, h = 5000 | 0.460 |
| AlN DBC, grease, h = 2500 | 0.710 |
| **AlN DBC, grease, h = 5000 (base)** | **0.454** |
| AlN DBC, grease, h = 10,000 | 0.326 |
| AlN DBC, grease, h = 20,000 | 0.260 |
| AlN DBC, pin-fin baseplate (no grease), h = 15,000 | 0.233 |

### Six years of Swiss weather

![mission](figures/fig3_mission_profile.png)

Clouds make the junction temperature swing by up to 33 K from one 10-minute interval to the next. In winter
the inverter runs above 40 % of its rating for only 4.5 % of its operating time. In the base design the junction peaks at 73.8 degC; the
annual yield is 1,190 kWh per kWp.

![cycles](figures/fig4_cycles_and_damage.png)

The most damaging cycles are the largest ones, above 45 K, which cause about two thirds of the LESIT damage
(2023, 78 cycles). They pair a cool night with a sunny, high-power day: their minimum is 11 degC on average,
against 23 degC for all cycles above 5 K, so the day-night swing of the air, passed on through the coolant, adds
to the 28 K loss-driven rise of the junction.

### Lifetime and silicon needed

Lifetime in years for 10 dies per switch:

| Design | LESIT | Bayerer (1-15 s) | Bayerer, heating extrapolated | 50 Hz ripple only | All combined |
|---|---|---|---|---|---|
| Al2O3, h = 5000 | 126,510 | 5,199 | 73 | 644 | 65 |
| AlN, h = 2500 | 29,534 | 2,254 | 34 | 313 | 31 |
| **AlN, h = 5000 (base)** | **261,260** | **8,023** | **108** | **1,082** | **98** |
| AlN, h = 20,000 | 1,902,600 | 27,956 | 314 | 3,001 | 284 |
| AlN, pin-fin, h = 15,000 | 2,606,500 | 34,355 | 372 | 3,504 | 336 |

Because the lifetime models disagree so much, the minimum number of dies per switch (for 25 years and
peak Tj <= 150 degC) is reported under three criteria, each adding a more speculative mechanism:

| Design | A: Tj limit + daily and cloud cycles | B: A + extrapolated Bayerer | C: B + 50 Hz ripple |
|---|---|---|---|
| Al2O3, grease, h = 5000 | 5 | 8 | 10 |
| Si3N4, grease, h = 5000 | 5 | 7 | 8 |
| AlN, grease, h = 2500 | 6 | 10 | 10 |
| **AlN, grease, h = 5000 (base)** | **5** | **7** | **8** |
| AlN, grease, h = 10,000 | 4 | 6 | 7 |
| AlN, grease, h = 20,000 | 4 | 5 | 7 |
| AlN, pin-fin baseplate, h = 15,000 | 3 | 5 | 6 |

![design study](figures/fig5_design_study.png)

Under every criterion the ranking is the same: cooling first, then substrate. Under criterion A the peak
junction temperature, not wear-out, sets the size.

### Heat spreading after switch-on

![heat spreading](figures/heat_spreading.gif)

The die heats within milliseconds, the solder and ceramic within tens of ms, and the baseplate and coolant film
within about 3 s. This is why 10-minute weather steps see the module almost in steady state, while 50 Hz
reaches into the die and the top copper (`figures/heat_spreading.mp4`).

## Limitations

* **Representative chip and module data**, not a specific product; linear, temperature-independent properties
  and losses evaluated at 125 degC, which is conservative for most of the mission.
* **One die**, with no thermal coupling to its neighbours or to the diode, and an axisymmetric equivalent of the
  square die (checked in 3-D: 0.23 %).
* **Ten-minute weather data** smooths out cloud edges that act within seconds, so the number of medium cycles
  is underestimated.
* **Horizontal irradiance** is used as the plane-of-array value, with no soiling, cable or mismatch losses (yield
  1,190 kWh/kWp, against roughly 1,000 for real Swiss Plateau plants), so the thermal load is somewhat high.
* **Lifetime models** are used outside their fitted ranges (slow PV cycles, few-kelvin ripple), which is the
  reason for the three criteria above. Only bond-wire and chip-solder wear-out are covered; system-solder fatigue
  driven by case temperature is not.
* The coolant is a lumped h; the topology-optimised and pin-fin cold plates of my earlier projects would set
  this value in a real design.

## Files

| Path | Content |
|---|---|
| `src/pmod/stack.py` | materials and layer stacks |
| `src/pmod/fv.py` | axisymmetric finite-volume solver, steady and transient, energy balance, resistance breakdown |
| `src/pmod/exact.py` | exact Bessel-series solution for verification |
| `src/pmod/foster.py` | Zth extraction, Foster fit, exact piecewise-constant simulation, periodic ripple |
| `src/pmod/losses.py` | IGBT and diode losses, instantaneous loss over a grid period |
| `src/pmod/mission.py` | MeteoSwiss data, PV output, coolant loop |
| `src/pmod/lifetime.py` | rainflow counting, LESIT, Bayerer, Miner's rule |
| `scripts/run_analysis.py` | all results, figures, `results/summary.json`, `results/design_study.csv` |
| `scripts/independent_checks.py` | 3-D square-die solver, switch-by-switch PWM, hand calculations, second rainflow, mission statistics; `results/independent_checks.json` |
| `scripts/make_movie.py` | heat-spreading animation |

## Run

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh                 # MeteoSwiss 10-min data, about 40 MB
python scripts/run_analysis.py             # about 3.5 min
python scripts/independent_checks.py       # about 3 min of CPU time
python scripts/make_movie.py
python -m pytest -q tests                  # 14 tests
```

Data: Federal Office of Meteorology and Climatology MeteoSwiss, SwissMetNet open data (opendata.swiss).
