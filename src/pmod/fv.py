"""Axisymmetric (r, z) finite-volume heat conduction in a layered stack.

* z = 0 is the die top. A uniform heat flux q = P / (pi a^2) enters over r < a.
* Other top surfaces and all outer rims are adiabatic.
* The bottom of the last layer exchanges heat with the coolant through h.
* Layers are perfectly bonded; a cell exists only inside its layer's radius.

Radial conductances use the exact log form for cylindrical shells; axial ones use half-cell resistances in
series, so any contrast in conductivity between layers is handled exactly at the interface.
Transient: backward Euler. The discrete energy balance (sum of stored heat = source - convective loss)
holds to round-off, which is checked by `energy_residuals`.
"""
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class AxiFV:
    def __init__(self, stack, nr_per_mm=6, nz_min=3, nz_per_mm=40, refine=1.0):
        self.stack = stack
        # radial faces: uniform within each segment between radii breakpoints
        rf = [0.0]
        for r0, r1 in zip([0.0] + stack.radii[:-1], stack.radii):
            n = max(4, int(round(refine * nr_per_mm * (r1 - r0) * 1e3)))
            rf.extend(np.linspace(r0, r1, n + 1)[1:])
        self.rf = np.array(rf)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        # axial faces, cells per layer
        zf = [0.0]
        lay = []
        for j, l in enumerate(stack.layers):
            n = max(int(round(refine * nz_min)), int(round(refine * nz_per_mm * l.thickness * 1e3)))
            zf.extend(zf[-1] + np.linspace(0, l.thickness, n + 1)[1:])
            lay.extend([j] * n)
        self.zf = np.array(zf)
        self.layer_of_row = np.array(lay)
        self.nr, self.nz = len(self.rc), len(lay)
        self._build()

    # ------------------------------------------------------------------ assembly
    def _build(self):
        st = self.stack
        nr, nz = self.nr, self.nz
        dz = np.diff(self.zf)
        k_row = np.array([st.layers[j].k for j in self.layer_of_row])
        rc_row = np.array([st.layers[j].rho_cp for j in self.layer_of_row])
        rad_row = np.array([st.layers[j].radius for j in self.layer_of_row])
        active = self.rc[None, :] < rad_row[:, None] - 1e-12           # (nz, nr)
        idx = -np.ones((nz, nr), int)
        idx[active] = np.arange(active.sum())
        self.active, self.idx, self.n = active, idx, int(active.sum())
        area_z = math.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)        # annulus areas (nr,)
        vol = dz[:, None] * area_z[None, :]
        self.C = (rc_row[:, None] * vol)[active]

        rows, cols, vals = [], [], []

        def add(i, j, g):
            rows.extend([i, j, i, j])
            cols.extend([i, j, j, i])
            vals.extend([g, g, -g, -g])

        # radial links
        for jz in range(nz):
            k = k_row[jz]
            for ir in range(nr - 1):
                if active[jz, ir] and active[jz, ir + 1]:
                    rf = self.rf[ir + 1]
                    R = (math.log(rf / self.rc[ir]) + math.log(self.rc[ir + 1] / rf)) / (2 * math.pi * k * dz[jz])
                    add(idx[jz, ir], idx[jz, ir + 1], 1.0 / R)
        # axial links
        for jz in range(nz - 1):
            for ir in range(nr):
                if active[jz, ir] and active[jz + 1, ir]:
                    A = area_z[ir]
                    R = dz[jz] / (2 * k_row[jz] * A) + dz[jz + 1] / (2 * k_row[jz + 1] * A)
                    add(idx[jz, ir], idx[jz + 1, ir], 1.0 / R)
        G = sp.coo_matrix((vals, (rows, cols)), shape=(self.n, self.n)).tocsr()
        # convection at the bottom
        jz = nz - 1
        g_conv = np.zeros(self.n)
        for ir in range(nr):
            if active[jz, ir]:
                A = area_z[ir]
                g_conv[idx[jz, ir]] = 1.0 / (dz[jz] / (2 * k_row[jz] * A) + 1.0 / (st.h * A))
        self.g_conv = g_conv
        self.K = (G + sp.diags(g_conv)).tocsc()
        # source on the die top
        a = st.source_radius
        src_cells = active[0] & (self.rc < a)
        self.src_area = np.where(src_cells, area_z, 0.0)
        self.src_idx = idx[0, src_cells]
        self.src_w = area_z[src_cells] / area_z[src_cells].sum()
        self.q_unit = np.zeros(self.n)
        self.q_unit[self.src_idx] = area_z[src_cells] / (math.pi * a ** 2)  # fraction of P per cell
        self.half_dz_top_over_k = dz[0] / (2 * k_row[0])
        self.dz, self.area_z, self.k_row = dz, area_z, k_row

    # ------------------------------------------------------------------ helpers
    def source_vector(self, P):
        return P * self.q_unit

    def junction_temperature(self, T, P):
        """Area-mean die-top temperature (virtual junction), surface value from the flux condition."""
        q = P / (math.pi * self.stack.source_radius ** 2)
        return float(self.src_w @ (T[self.src_idx] + q * self.half_dz_top_over_k))

    def field(self, T):
        F = np.full((self.nz, self.nr), np.nan)
        F[self.active] = T
        return F

    # ------------------------------------------------------------------ solvers (temperature above coolant)
    def steady(self, P, T_cool=0.0):
        b = self.source_vector(P) + self.g_conv * T_cool
        return spla.spsolve(self.K, b)

    def rth(self):
        """Junction-to-coolant thermal resistance, K/W."""
        T = self.steady(1.0)
        return self.junction_temperature(T, 1.0)

    def layer_drops(self):
        """Resistance breakdown for a 1 W source, K/W per layer and for the convective film.

        Each value is the drop in mean temperature over the heated footprint (r < a) across that layer;
        they add up to rth().
        """
        T = self.steady(1.0)
        F = self.field(T)
        a = self.stack.source_radius
        w = np.where(self.rc < a, self.area_z, 0.0)
        tops = [self.junction_temperature(T, 1.0)]
        for j in range(1, len(self.stack.layers)):
            rows = np.where(self.layer_of_row == j)[0]
            above = F[rows[0] - 1]
            here = F[rows[0]]
            g_up = self.dz[rows[0] - 1] / (2 * self.k_row[rows[0] - 1])
            g_dn = self.dz[rows[0]] / (2 * self.k_row[rows[0]])
            iface = (above * g_dn + here * g_up) / (g_up + g_dn)   # flux-continuous interface value
            tops.append(float(np.nansum(iface * w) / w.sum()))
        # bottom surface: T_s = flux / h, flux from the convective conductance
        last = F[-1]
        g = self.field(self.g_conv)[-1]
        flux = g * last / self.area_z
        tops.append(float(np.nansum(flux / self.stack.h * w) / w.sum()))
        names = [l.name for l in self.stack.layers] + ['coolant film (1/h)']
        drops = np.diff(np.append(tops, 0.0)) * -1
        return list(zip(names, drops.tolist()))

    def transient(self, P_of_step, dts, T0=None, record=None):
        """Backward Euler with a list of steps dts and power P_of_step[i] during step i.

        Returns times, junction temperature, energy-balance residuals and optional recorded fields.
        """
        T = np.zeros(self.n) if T0 is None else T0.copy()
        t, out_t, out_tj, glob, loc, fields = 0.0, [0.0], [], [], [], []
        out_tj.append(self.junction_temperature(T, P_of_step[0]))
        cache = {}
        for i, dt in enumerate(dts):
            key = round(dt, 15)
            if key not in cache:
                cache[key] = spla.splu((self.K + sp.diags(self.C / dt)).tocsc())
            S = self.source_vector(P_of_step[i])
            T_new = cache[key].solve(self.C / dt * T + S)
            stored = float(self.C @ (T_new - T))
            q_out = float(self.g_conv @ T_new) * dt
            # residuals relative to the largest energy flow of the step (the source can be zero,
            # e.g. while the IGBT is off for half of each grid period)
            scale = max(abs(S.sum() * dt), abs(q_out), abs(stored), 1e-300)
            glob.append(abs(stored - (S.sum() * dt - q_out)) / scale)
            r = self.C / dt * (T_new - T) + self.K @ T_new - S
            flows = np.abs(self.C / dt * (T_new - T)) + np.abs(self.K @ T_new) + np.abs(S)
            loc.append(float(np.abs(r).max() / max(flows.max(), 1e-300)))
            T = T_new
            t += dt
            out_t.append(t)
            out_tj.append(self.junction_temperature(T, P_of_step[i]))
            if record is not None and i in record:
                fields.append((t, self.field(T)))
        return dict(t=np.array(out_t), tj=np.array(out_tj), glob_resid=np.array(glob),
                    local_resid=np.array(loc), T=T, fields=fields)


def log_steps(t_end, dt0, growth):
    """Geometrically growing time steps from dt0 until t_end."""
    dts, t, dt = [], 0.0, dt0
    while t < t_end:
        dt = min(dt, t_end - t)
        dts.append(dt)
        t += dt
        dt *= growth
    return np.array(dts)
