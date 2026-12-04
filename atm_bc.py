"""
Module: atm_bc.py — Atmosphere boundary conditions for planetary evolution.

Provides classes that map interior state variables (surface gravity, entropy,
helium fraction, metallicity) to boundary temperatures (T_int, T_eff) and
their derivatives (dTint/dS, dTint/dY, dTint/dZ). These derivatives couple
the atmosphere to the interior Newton-Raphson solver in transport.py.

Each class loads pre-computed atmosphere tables and builds interpolators for
forward evaluation (state -> T) and inverse root-finding (T -> state).

Available boundary condition models:
    | Class          | Config key   | Best for              | Method                   |
    |----------------|-------------|------------------------|--------------------------|
    | chen_atm       | c23, c26    | Jupiter, Saturn,       | 2D-4D RGI on tables     |
    | tc26_atm       | tc26        | sheet families (tc26)  | 4D RGI, hole fill       |
    |                |             | Super-Jupiters         |                          |
    | m21_atm        | m21         | T > 200 K gas giants   | 3D RGI (SONORA-BOBCAT)  |
    | p20_atm        | p20         | Gas giants             | 2D RGI (Phillips 2020)  |
    | f11_atm        | f11         | All solar system       | 3D RGI (Fortney 2011)   |
    | b97_atm        | b97         | Gas giants             | 2D RGI (Burrows 1997)   |
    | g75_atm        | g75         | Uranus, Neptune        | Analytical (Guillot 95) |
    | f07_atm        | f07         | Sub-Neptunes           | 4D RGI (Fortney 2007)   |
    | bare_atm       | bare        | Bare super-Earths      | Stefan-Boltzmann         |
    | rock_gray_atm  | gray        | Rocky w/ atmosphere    | Eddington semi-gray      |
    | ideal_gray_atm | ideal_gray  | Sub-Neptunes           | Dry adiabat + gray       |

Key interface methods (all classes provide):
    get_tint_teff(g, T_ref, Y, Z) -> (T_int, T_eff)
    get_dtintds(g, tint, Y, Z)    -> dTint/dS  (finite-difference)
    get_dtintdy(g, tint, S, Z)    -> dTint/dY  (finite-difference)

Developers:
    - Rob Tejada Arevalo (APPLE+ORCHARD)
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.optimize import root, root_scalar
from astropy import units as u
from astropy.constants import k_B
from astropy.constants import u as amu

import pandas as pd
from scipy.interpolate import interp1d, griddata
from utils import const
import re
import os
import glob
import logging

mp = amu.to('g') # grams
kb = k_B.to('erg/K') # ergs/K

erg_to_kbbar = (u.erg/u.Kelvin/u.gram).to(k_B/mp)

def _fill_grid_nan_gaps(grid):
    """Fill NaN gaps in a 2D grid: linear griddata first, then
    nearest-neighbor for the edge gaps linear cannot reach. No-op when the
    grid is already complete. Shared by _fill2d_from_scatter and the m21
    loader (previously verbatim copies). p20's loader deliberately uses an
    ungated, linear-only fill and is NOT routed through this helper — doing
    so would change its edge values.
    """
    if np.isnan(grid).any():
        mask = ~np.isnan(grid)
        pts = np.argwhere(mask)
        vals = grid[mask]
        all_pts = np.indices(grid.shape).reshape(2, -1).T

        lin = griddata(pts, vals, all_pts, method='linear').reshape(grid.shape)
        if np.isnan(lin).any():
            nn = griddata(pts, vals, all_pts, method='nearest').reshape(grid.shape)
            lin[np.isnan(lin)] = nn[np.isnan(lin)]
        grid = lin
    return grid


def _fill2d_from_scatter(tint_col, g_col, val_col, tint_axis, g_axis):
    """
    Convert scattered (Tint, g, value) data into a regular 2D grid with gap-filling.

    First maps known data points onto the grid using rounded-value dictionaries
    for fast index lookup, then fills NaN gaps using scipy.griddata (linear
    interpolation first, nearest-neighbor for remaining edge gaps).

    Parameters
    ----------
    tint_col, g_col, val_col : array-like
        Columns of (Tint, gravity, value) data from atmosphere tables.
    tint_axis, g_axis : array-like
        Regular grid axes for the output 2D array.

    Returns
    -------
    np.ndarray, shape (len(tint_axis), len(g_axis))
        Filled 2D grid with no NaN values (unless entire rows/columns are missing).
    """
    Nt, Ng = len(tint_axis), len(g_axis)
    grid = np.full((Nt, Ng), np.nan)

    tint_key = np.round(tint_axis, 12)
    g_key    = np.round(g_axis, 12)
    ti_map = {v: i for i, v in enumerate(tint_key)}
    gi_map = {v: j for j, v in enumerate(g_key)}

    t = np.round(tint_col.astype(float), 12)
    g = np.round(g_col.astype(float), 12)
    v = val_col.astype(float)

    for tt, gg, vv in zip(t, g, v):
        if tt in ti_map and gg in gi_map:
            grid[ti_map[tt], gi_map[gg]] = vv

    # Fill any holes (linear then nearest at edges)
    return _fill_grid_nan_gaps(grid)


def _fill2d_tc26(tint_col, g_col, val_col, tint_axis, g_axis):
    """The tc26 sheets' (T_int, log g) grid from their scattered cells, with the holes filled.

    (1) A hole bracketed by computed cells in its own row is linear in log g between them: the rows are
    the physical regimes, and the cells that did not converge are typically the bistable boundary cells
    of a regime, for which the mean of the two branches on either side is the unbiased estimate.  In the
    3.16x Y' 0.25 and 0.30 sheets that is the (150 K, log g 3.4) cell of the NH3 cloud onset, where
    Jupiter sits today and where the twins sit at 1-1.5 Gyr; in the 3.16x Y' 0.15 / 0.20 and the 5x
    sheets both log g 3.4 and 3.6 are holes at 150 K, which rule (2) fills along the column instead.
    (2) The remaining holes (the hot end of a column whose chain stopped, typically at 475 K, and the
    500-800 K band) follow their own column by interpolation / extrapolation in sqrt T_int, never from
    another column.  sqrt T_int is the variable in which the deep-adiabat entropy of a cooling giant is
    closest to linear from 450 to 1300 K (slope 0.09-0.11 per sqrt K on the Sonora Bobcat ladder,
    2026-10-28 check, and on these sheets), so a column that stops at 475 K extrapolates to 900 K within
    ~0.05 in S; the index-space fill this replaces copied the nearest computed cell and then extrapolated
    linearly in T_int from a 25 K baseline, overshooting by ~0.25.  A plane fit through neighbouring
    columns is not used: it left the 850 and 900 K nodes of a column almost equal and the inversion then
    sent S 10 to 1300 K and beyond.  (3) Every column is then made increasing in T_int the same way.
    Between computed nodes the interpolator itself works in T_int, the better variable at the cold end.
    The filled cells are the only places where a value is not a converged model; the cell maps in
    atmospheres/Jupiter_boundary/tc26_sidecars/cell_maps.txt say which they are."""
    Nt, Ng = len(tint_axis), len(g_axis)
    grid = np.full((Nt, Ng), np.nan)
    ti_map = {v: i for i, v in enumerate(np.round(np.asarray(tint_axis, dtype=float), 12))}
    gi_map = {v: j for j, v in enumerate(np.round(np.asarray(g_axis, dtype=float), 12))}
    for tt, gg, vv in zip(np.round(np.asarray(tint_col, dtype=float), 12),
                          np.round(np.asarray(g_col, dtype=float), 12), np.asarray(val_col, dtype=float)):
        if tt in ti_map and gg in gi_map:
            grid[ti_map[tt], gi_map[gg]] = vv
    x = np.sqrt(np.asarray(tint_axis, dtype=float))
    if np.isnan(grid).any():
        y = np.asarray(g_axis, dtype=float)
        # (1) a hole bracketed by computed cells in its own row: linear in log g.  The rows are the
        # physical regimes (the NH3 cloud onset at 150 K, the water rainout) and S and T_eff vary
        # smoothly, almost linearly, along a row; the cells that did not converge are typically the
        # bistable boundary cells of a regime (the 150 K row at log g 3.4), for which the mean of the
        # two branches on either side is the unbiased estimate
        for i in range(Nt):
            row = grid[i]
            ok = np.isfinite(row)
            if 2 <= ok.sum() < Ng:
                idx = np.where(ok)[0]
                inside = ~ok & (np.arange(Ng) > idx[0]) & (np.arange(Ng) < idx[-1])
                if inside.any():
                    row[inside] = np.interp(y[inside], y[ok], row[ok])
        # (2) the remaining holes along their own column: interpolation between the column's computed
        # rows and extrapolation beyond its last (first) computed row, both in sqrt T_int.  Never from
        # another column: a plane fit through cells of neighbouring columns can leave the 850 and 900 K
        # nodes of a column almost equal, and the interpolator's extrapolation beyond 900 K then sends
        # S 10 to 1300 K and more (the first tc26 twins started at T_int 1339 K at log g 2.5 against 829 K
        # on c23 and lost their surface cell).  A column with fewer than two computed cells (none in the
        # family) takes the nearest computed cell of the sheet.
        mask = np.isfinite(grid)
        for j in range(Ng):
            col = grid[:, j]
            ok = np.isfinite(col)
            if ok.all():
                continue
            if ok.sum() >= 2:
                xs, cs = x[ok], col[ok]
                fill = np.interp(x, xs, cs)
                fill = np.where(x < xs[0], cs[0] + (cs[1] - cs[0]) / (xs[1] - xs[0]) * (x - xs[0]), fill)
                fill = np.where(x > xs[-1], cs[-1] + (cs[-1] - cs[-2]) / (xs[-1] - xs[-2]) * (x - xs[-1]), fill)
                col[~ok] = fill[~ok]
            else:
                xn = (x - x[0]) / (x[-1] - x[0]) if x[-1] > x[0] else np.zeros_like(x)
                yn = (y - y[0]) / (y[-1] - y[0]) if y[-1] > y[0] else np.zeros_like(y)
                X, Y = np.meshgrid(xn, yn, indexing='ij')
                pts = np.column_stack([X[mask], Y[mask]])
                allp = np.column_stack([X.ravel(), Y.ravel()])
                nn = griddata(pts, grid[mask], allp, method='nearest').reshape(grid.shape)
                col[~ok] = nn[:, j][~ok]
    # every column increasing in T_int, for the S -> T_int inversion to have one root
    for j in range(Ng):
        col = grid[:, j]
        ok = np.ones(Nt, dtype=bool)
        for i in range(1, Nt):
            last = np.max(col[:i][ok[:i]]) if ok[:i].any() else -np.inf
            if not (col[i] > last):
                ok[i] = False
        if ok.sum() >= 2 and not ok.all():
            xs, cs = x[ok], col[ok]
            fill = np.interp(x, xs, cs)
            fill = np.where(x < xs[0], cs[0] + (cs[1] - cs[0]) / (xs[1] - xs[0]) * (x - xs[0]), fill)
            fill = np.where(x > xs[-1], cs[-1] + (cs[-1] - cs[-2]) / (xs[-1] - xs[-2]) * (x - xs[-1]), fill)
            col[~ok] = fill[~ok]
    return grid


class TintInversionError(Exception):
    """The S -> Tint inversion found no root in the bracket: the requested
    atmospheric entropy lies outside the table's invertible range at this
    (g, Y, Z).  During evolution this marks an invalid TRIAL state -- the
    loop rejects the step and retries at dt/2 (same treatment as an HSE
    NaN sentinel) -- while at initialization it still aborts loudly."""


class chen_atm:
    """
    Chen et al. 2023/2026 atmosphere boundary condition tables.

    Supports two table versions:
        c23: Jupiter/Saturn-specific tables with 4 configurations
             (cloud/irradiation combinations). 2D or 3D RGI on (g, Tint, Y).
        c26: Super-Jupiter general tables. Cloudless version supports 4D
             interpolation over (g, Tint, Y, Z) for 6 metallicity-helium
             combinations. Cloud version is 2D at fixed Y=0.275, Z=1 solar.

    Provides forward evaluation (state -> S_atm, T_eff) and inverse
    root-finding (S -> T_int) plus finite-difference derivatives for
    Newton-Raphson coupling to the transport solver.
    """
    def __init__(self, planet, bc_table, cloud=True, irradiation=True, table_shape=(9,7)):
        self.planet = planet
        self.table_shape = table_shape
        self.has_z = False
        self.bc_table = bc_table

        if self.bc_table == 'c23':

            if planet == 'Jupiter':

                if cloud and irradiation: # irradiated, cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_table_ammocloud_size1_FACFLX05_Y025CMS.dat'
                    y_15_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_ammocloud_1micron_FACFLX05_Y015CMS.dat'

                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15, 0.25]
                    self.data = [self.data_y15, self.data_y25]

                elif cloud and not irradiation: # isolated, cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_ammocloud_1micron_Y25CMS.dat'
                    #y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_ammocloud_1micron.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]

                elif not cloud and irradiation: # irradiated, no cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_FACFLX05_Y25CMS.dat'
                    #y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_FACFLX05_Y25CMS.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]

                elif not (cloud or irradiation): # isolated, no cloud
                    if self.table_shape == (9, 7):
                        y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_table_Y025CMS.dat'
                    elif self.table_shape == (8, 10):
                        y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_table.dat'
                    else:
                        raise Exception('Only (9,7) or (8, 10) shapes available for Chen+23 BC tables.')
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]


            elif planet == 'Saturn':
                if cloud and irradiation:
                    y_25_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_FACFLX05_Y25CMS.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)
                    y_15_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_Y15CMS_new.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)
                    y_05_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_FACFLX05_Y05CMS.dat'
                    self.data_y05 = np.genfromtxt(y_05_dir, unpack=True)

                    #else:
                    self.ys = [0.05, 0.15, 0.25]
                    self.data = [self.data_y05, self.data_y15, self.data_y25]

                elif cloud and not irradiation:
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_isolated_5solar_ammocloud_10micron_Y15CMS.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]


                elif not cloud and irradiation:
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_Y15CMS_extend.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]

                elif not (cloud or irradiation):
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_isolated_5solar_Y15CMS.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]

        elif self.bc_table == 'c26':
            self.cloud = cloud

            if cloud:
                # ----------------------------------------------------------
                # Ammonia-cloud table: single table at Y=0.275, Z=1 solar.
                # No Y-Z interpolation — build a 2D RGI on (g, tint) only.
                # ----------------------------------------------------------
                self.has_z = False
                cloud_file = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1_Y275_ammocloud.dat'
                data = np.genfromtxt(cloud_file, unpack=True)

                tint_vals = np.unique(np.round(data[0].astype(float), 12))
                g_vals    = np.unique(np.round(data[1].astype(float), 12))
                self.tint_arr = np.sort(tint_vals)
                self.g_arr    = np.sort(g_vals)
                self.table_shape = (len(self.tint_arr), len(self.g_arr))

                S_2d    = _fill2d_from_scatter(data[0], data[1], data[2],
                                               self.tint_arr, self.g_arr)
                Teff_2d = _fill2d_from_scatter(data[0], data[1], data[3],
                                               self.tint_arr, self.g_arr)

                # RGI axes: (g, tint); values transposed from (Nt, Ng) -> (Ng, Nt)
                self.s_atm_rgi = RGI((self.g_arr, self.tint_arr),
                                     S_2d.T, method='linear',
                                     bounds_error=False, fill_value=None)
                self.teff_rgi  = RGI((self.g_arr, self.tint_arr),
                                     Teff_2d.T, method='linear',
                                     bounds_error=False, fill_value=None)
                return

            # ----------------------------------------------------------
            # Standard cloudless c26: 6-table Y-Z grid (unchanged)
            # ----------------------------------------------------------
            self.has_z = True

            # axes
            self.ys = np.array([0.15, 0.275], dtype=float)
            self.fzs = np.array([1.0, 3.16, 10.0], dtype=float)
            fz_conv_z = 0.017 / (1 - 0.017)  # solar Z=0.017; fz_conv_z is technically Z / (X + Y), or the relative fraction of metals to H/He
            self.zs = self.fzs * fz_conv_z / (1 + self.fzs * fz_conv_z) # converting to mass fraction from solar enhancement factor

            # filenames
            y_15_z_1_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1.0_Y0.15.dat'
            y_15_z_3_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z3.16_Y0.15.dat'
            y_15_z_10_dir = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z10.0_Y0.15.dat'

            y_275_z_1_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1.0_Y0.275.dat'
            y_275_z_3_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z3.16_Y0.275.dat'
            y_275_z_10_dir = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z10.0_Y0.275.dat'

            # load (each is 4 x N arrays: Tint, g(or log_g), S, Teff)
            self.data_y15_z1  = np.genfromtxt(y_15_z_1_dir,  unpack=True)
            self.data_y15_z3  = np.genfromtxt(y_15_z_3_dir,  unpack=True)
            self.data_y15_z10 = np.genfromtxt(y_15_z_10_dir, unpack=True)

            self.data_y275_z1  = np.genfromtxt(y_275_z_1_dir,  unpack=True)
            self.data_y275_z3  = np.genfromtxt(y_275_z_3_dir,  unpack=True)
            self.data_y275_z10 = np.genfromtxt(y_275_z_10_dir, unpack=True)

            # arrange as [iz][iy] to match (Z, Y)
            tables = [
                [self.data_y15_z1,  self.data_y275_z1],   # Z=1.0,   Y=0.15/0.275
                [self.data_y15_z3,  self.data_y275_z3],   # Z=3.16
                [self.data_y15_z10, self.data_y275_z10],  # Z=10.0
            ]

            # infer axes from the first table (robust to any table_shape mismatch)
            t0 = tables[0][0]
            # columns: 0=Tint, 1=g(or log_g), 2=S, 3=Teff
            tint_vals = np.unique(np.round(t0[0].astype(float), 12))
            g_vals    = np.unique(np.round(t0[1].astype(float), 12))

            self.tint_arr = np.sort(tint_vals)
            self.g_arr    = np.sort(g_vals)
            self.table_shape = (len(self.tint_arr), len(self.g_arr))

            Nz, Ny = len(self.zs), len(self.ys)
            Nt, Ng = self.table_shape

            # Build 4D grids: (Nz, Ny, Nt, Ng)
            self.S_grid    = np.empty((Nz, Ny, Nt, Ng), dtype=float)
            self.Teff_grid = np.empty((Nz, Ny, Nt, Ng), dtype=float)

            for iz in range(Nz):
                for iy in range(Ny):
                    tab = tables[iz][iy]
                    self.S_grid[iz, iy] = _fill2d_from_scatter(
                        tab[0], tab[1], tab[2], self.tint_arr, self.g_arr
                    )
                    self.Teff_grid[iz, iy] = _fill2d_from_scatter(
                        tab[0], tab[1], tab[3], self.tint_arr, self.g_arr
                    )

            # RGI expects values shaped as (Ng, Nt, Ny, Nz) for axes (g, tint, y, z)
            self.S_vals    = self.S_grid.transpose(3, 2, 1, 0)
            self.Teff_vals = self.Teff_grid.transpose(3, 2, 1, 0)

            self.s_atm_rgi = RGI((self.g_arr, self.tint_arr, self.ys, self.zs),
                                 self.S_vals, method='linear', bounds_error=False, fill_value=None)
            self.teff_rgi  = RGI((self.g_arr, self.tint_arr, self.ys, self.zs),
                                 self.Teff_vals, method='linear', bounds_error=False, fill_value=None)

            # IMPORTANT: we're done; skip the legacy 3D table-building below.
            return

        # ===== legacy 3D path (unchanged) for Jupiter/Saturn/Exoplanet etc =====
        self.tint_grid = []
        self.teff_grid = []
        self.g_grid = []
        self.s_grid = []

        for tables in self.data:
            if irradiation:
                self.tint_grid.append(tables[0].reshape(self.table_shape))
                self.teff_grid.append(tables[3].reshape(self.table_shape))
                self.g_grid.append(tables[1].reshape(self.table_shape))
                self.s_grid.append(tables[2].reshape(self.table_shape))
            else:
                self.tint_grid.append(tables[0].reshape(self.table_shape))
                self.teff_grid.append(tables[0].reshape(self.table_shape))
                self.g_grid.append(tables[1].reshape(self.table_shape))
                self.s_grid.append(tables[2].reshape(self.table_shape))

        self.g_arr = np.array(self.g_grid)[:, 0, :][0]
        self.tint_arr = np.array(self.tint_grid)[:, :, 0][0]

        self.s_atm_rgi = RGI((self.g_arr, self.tint_arr, self.ys), np.array(self.s_grid).T,
                             method='linear', bounds_error=False, fill_value=None)
        self.teff_rgi = RGI((self.g_arr, self.tint_arr, self.ys), np.array(self.teff_grid).T,
                            method='linear', bounds_error=False, fill_value=None)

    # -------------------
    # small helper
    # -------------------
    def _stack_points(self, *arrs):
        arrs = np.broadcast_arrays(*arrs)
        pts = np.column_stack([a.ravel() for a in arrs])
        return pts, arrs[0].shape

    def get_s_atm(self, g, tint, y_atm, z_atm=1.0):
        if getattr(self, 'cloud', False):
            if np.isscalar(g):
                return float(self.s_atm_rgi((g, tint)))
            return self.s_atm_rgi(np.array([g, tint]).T)
        elif self.has_z:
            if np.isscalar(g) and np.isscalar(tint) and np.isscalar(y_atm) and np.isscalar(z_atm):
                return float(self.s_atm_rgi((g, tint, y_atm, z_atm)))
            pts, shp = self._stack_points(g, tint, y_atm, z_atm)
            return self.s_atm_rgi(pts).reshape(shp)
        else:
            if np.isscalar(g):
                return float(self.s_atm_rgi((g, tint, y_atm)))
            return self.s_atm_rgi(np.array([g, tint, y_atm]).T)

    def get_teff(self, g, tint, y_atm, z_atm=1.0):
        if getattr(self, 'cloud', False):
            if np.isscalar(g):
                return float(self.teff_rgi((g, tint)))
            return self.teff_rgi(np.array([g, tint]).T)
        elif self.has_z:
            if np.isscalar(g) and np.isscalar(tint) and np.isscalar(y_atm) and np.isscalar(z_atm):
                return float(self.teff_rgi((g, tint, y_atm, z_atm)))
            pts, shp = self._stack_points(g, tint, y_atm, z_atm)
            return self.teff_rgi(pts).reshape(shp)
        else:
            if np.isscalar(g):
                return float(self.teff_rgi((g, tint, y_atm)))
            return self.teff_rgi(np.array([g, tint, y_atm]).T)

    # -------------------
    # S -> Tint inversion (now Z-aware)
    # -------------------
    def _tint_root(self, tint, sval, gval, yval, zval=1.0):
        return self.get_s_atm(gval, tint, yval, zval) - sval

    def get_tint(self, s, g, y, z=1.0, bracket=(0, 10000.0)):
        s, g, y, z = np.broadcast_arrays(s, g, y, z)
        out = np.empty_like(s, dtype=float)

        it = np.nditer([s, g, y, z, out],
                       flags=['refs_ok', 'multi_index'],
                       op_flags=[['readonly']]*4 + [['writeonly']])

        for s_, g_, y_, z_, tint_slot in it:
            try:
                sol = root_scalar(self._tint_root,
                                  args=(float(s_), float(g_), float(y_), float(z_)),
                                  bracket=bracket, method='brenth')
                tint_slot[...] = sol.root
            except Exception:
                raise TintInversionError(
                    "S->Tint inversion failed: no root in bracket %s for "
                    "S_atm=%.4f, logg=%.4f, Y=%.4f, Z=%.4f. State is outside "
                    "the atmosphere table's invertible range (at init: try a "
                    "lower initial entropy or adjust the bracket)."
                    % (bracket, float(s_), float(g_), float(y_), float(z_)))

        return out if out.size > 1 else out.item()

    def get_tint_teff(self, s, g, y, z=1.0):
        tint = self.get_tint(s, g, y, z=z)
        teff = self.get_teff(g, tint, y, z_atm=z if self.has_z else 1.0)
        return tint, teff

    # -------------------
    # finite-diff derivatives (now pass Z through where relevant)
    # -------------------
    def get_dtintds(self, g, tint, y_atm, z_atm=1.0, dt=0.1):
        T1 = tint*(1+dt)
        T2 = tint*(1-dt)
        S1 = self.get_s_atm(g, T1, y_atm, z_atm)
        S2 = self.get_s_atm(g, T2, y_atm, z_atm)
        return (T1 - T2)/(S1 - S2)

    def get_dtintdy(self, s, g, y, z=1.0, dy=0.05):
        if getattr(self, 'cloud', False):
            return 0.0
        T1 = self.get_tint(s, g, y*(1+dy), z=z)
        T2 = self.get_tint(s, g, y*(1-dy), z=z)
        return (T1 - T2)/(2*y*dy)

    def get_dtintdz(self, s, g, y, z=1.0, dz=0.05):
        """
        dtint/dz at fixed (Teff, g, y), using Teff inversion (Super_Jupiter only).
        """
        if getattr(self, 'cloud', False):
            return 0.0
        if not self.has_z:
            raise ValueError("dtintdz is only defined for Z-dependent (Super_Jupiter) tables.")
        z1 = z*(1+dz)
        z2 = z*(1-dz)
        T1 = self.get_tint(s, g, y, z=z1)
        T2 = self.get_tint(s, g, y, z=z2)
        return (T1 - T2)/(2*z*dz)
    
class tc26_atm:
    """
    tc26 sheets (Tejada Arevalo & Claude 2026): cooltpy atmosphere sheets on (T_int, log g) at helium nodes Y'
    and metallicity nodes, read from one folder (tc26_sheet_dir) with an optional tc26_family.txt manifest.

    Ported to orchard_public on branch aflepb-tc26 (2026-12-03) from the developer ORCHARD (worktree
    blissful-gagarin-872817, branch tc26_planet_families, HEAD 38ebbfe + its uncommitted atm_bc.py, md5
    73dcdd3f8363c93786aae38539dcaaba): the developer chen_atm class, which carries the c23, c26 and tc26 paths,
    copied whole and renamed, and used here for bc_atm = tc26 only.  bc_atm = c23 and c26 keep the public
    chen_atm unchanged, so their results are unaffected.  atm_s_convert (the sheets' own entropy convention)
    reads the coolTLUSTY EOS tables in atmospheres/coolTLusty_eos through utils.atm_eos_tables.
    """
    def __init__(self, planet, bc_table, cloud=True, irradiation=True, table_shape=(9,7),
                 s_convert=False, eos_table_dir='atmospheres/coolTLusty_eos', tc26_sheet_dir=None,
                 tc26_interp='linear', tc26_tint_axis='linear', tc26_z_axis='mass', tc26_hull_warn=False):
        if bc_table != 'tc26':
            raise ValueError("tc26_atm handles bc_atm = tc26 only; c23 and c26 use chen_atm")
        self.planet = planet
        self.table_shape = table_shape
        self.has_z = False
        self.bc_table = bc_table
        # atm_s_convert: express the interior's match-window state in the sheets' own entropy
        # convention (the coolTLUSTY EOS tables that built them) before inverting S -> T_int.
        # Loaded at the end of the c23 path; c26's provenance is not established, so refuse there.
        self.s_convert = bool(s_convert)
        self._sheet_eos = {}
        if self.s_convert and bc_table not in ('c23', 'tc26'):
            raise ValueError("atm_s_convert = True is implemented for bc_atm = c23 and tc26 only (their sheets "
                             "were built with coolTLUSTY EOS tables that ship with ORCHARD; the c26 sheets' EOS "
                             "tables are not on hand).")

        if self.bc_table == 'c23':

            if planet == 'Jupiter':

                if cloud and irradiation: # irradiated, cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_table_ammocloud_size1_FACFLX05_Y025CMS.dat'
                    y_15_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_ammocloud_1micron_FACFLX05_Y015CMS.dat'

                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15, 0.25]
                    self.data = [self.data_y15, self.data_y25]

                elif cloud and not irradiation: # isolated, cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_ammocloud_1micron_Y25CMS.dat'
                    #y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_ammocloud_1micron.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]

                elif not cloud and irradiation: # irradiated, no cloud
                    y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_FACFLX05_Y25CMS.dat'
                    #y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_irradiated_3.16solar_FACFLX05_Y25CMS.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]

                elif not (cloud or irradiation): # isolated, no cloud
                    if self.table_shape == (9, 7):
                        y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_table_Y025CMS.dat'
                    elif self.table_shape == (8, 10):
                        y_25_dir = 'atmospheres/Jupiter_boundary/Jupiter_isolated_3.16solar_table.dat'
                    else:
                        raise Exception('Only (9,7) or (8, 10) shapes available for Chen+23 BC tables.')
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)

                    self.ys=[0.25]
                    self.data = [self.data_y25]


            elif planet == 'Saturn':
                if cloud and irradiation:
                    y_25_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_FACFLX05_Y25CMS.dat'
                    self.data_y25 = np.genfromtxt(y_25_dir, unpack=True)
                    y_15_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_Y15CMS_new.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)
                    y_05_dir = \
                        'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_ammocloud_10micron_FACFLX05_Y05CMS.dat'
                    self.data_y05 = np.genfromtxt(y_05_dir, unpack=True)

                    #else:
                    self.ys = [0.05, 0.15, 0.25]
                    self.data = [self.data_y05, self.data_y15, self.data_y25]

                elif cloud and not irradiation:
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_isolated_5solar_ammocloud_10micron_Y15CMS.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]


                elif not cloud and irradiation:
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_irradiated_5solar_Y15CMS_extend.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]

                elif not (cloud or irradiation):
                    y_15_dir = 'atmospheres/Saturn_boundary/Saturn_isolated_5solar_Y15CMS.dat'
                    self.data_y15 = np.genfromtxt(y_15_dir, unpack=True)

                    self.ys = [0.15]
                    self.data = [self.data_y15]

        elif self.bc_table == 'c26':
            self.cloud = cloud

            if cloud:
                # ----------------------------------------------------------
                # Ammonia-cloud table: single table at Y=0.275, Z=1 solar.
                # No Y-Z interpolation — build a 2D RGI on (g, tint) only.
                # ----------------------------------------------------------
                self.has_z = False
                cloud_file = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1_Y275_ammocloud.dat'
                data = np.genfromtxt(cloud_file, unpack=True)

                tint_vals = np.unique(np.round(data[0].astype(float), 12))
                g_vals    = np.unique(np.round(data[1].astype(float), 12))
                self.tint_arr = np.sort(tint_vals)
                self.g_arr    = np.sort(g_vals)
                self.table_shape = (len(self.tint_arr), len(self.g_arr))

                S_2d    = _fill2d_from_scatter(data[0], data[1], data[2],
                                               self.tint_arr, self.g_arr)
                Teff_2d = _fill2d_from_scatter(data[0], data[1], data[3],
                                               self.tint_arr, self.g_arr)

                # RGI axes: (g, tint); values transposed from (Nt, Ng) -> (Ng, Nt)
                self.s_atm_rgi = RGI((self.g_arr, self.tint_arr),
                                     S_2d.T, method='linear',
                                     bounds_error=False, fill_value=None)
                self.teff_rgi  = RGI((self.g_arr, self.tint_arr),
                                     Teff_2d.T, method='linear',
                                     bounds_error=False, fill_value=None)
                return

            # ----------------------------------------------------------
            # Standard cloudless c26: 6-table Y-Z grid (unchanged)
            # ----------------------------------------------------------
            self.has_z = True

            # axes
            self.ys = np.array([0.15, 0.275], dtype=float)
            self.fzs = np.array([1.0, 3.16, 10.0], dtype=float)
            fz_conv_z = 0.017 / (1 - 0.017)  # solar Z=0.017; fz_conv_z is technically Z / (X + Y), or the relative fraction of metals to H/He
            self.zs = self.fzs * fz_conv_z / (1 + self.fzs * fz_conv_z) # converting to mass fraction from solar enhancement factor

            # filenames
            y_15_z_1_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1.0_Y0.15.dat'
            y_15_z_3_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z3.16_Y0.15.dat'
            y_15_z_10_dir = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z10.0_Y0.15.dat'

            y_275_z_1_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z1.0_Y0.275.dat'
            y_275_z_3_dir  = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z3.16_Y0.275.dat'
            y_275_z_10_dir = 'atmospheres/Super_Jupiter_YZ/Super_Jupiter_Z10.0_Y0.275.dat'

            # load (each is 4 x N arrays: Tint, g(or log_g), S, Teff)
            self.data_y15_z1  = np.genfromtxt(y_15_z_1_dir,  unpack=True)
            self.data_y15_z3  = np.genfromtxt(y_15_z_3_dir,  unpack=True)
            self.data_y15_z10 = np.genfromtxt(y_15_z_10_dir, unpack=True)

            self.data_y275_z1  = np.genfromtxt(y_275_z_1_dir,  unpack=True)
            self.data_y275_z3  = np.genfromtxt(y_275_z_3_dir,  unpack=True)
            self.data_y275_z10 = np.genfromtxt(y_275_z_10_dir, unpack=True)

            # arrange as [iz][iy] to match (Z, Y)
            tables = [
                [self.data_y15_z1,  self.data_y275_z1],   # Z=1.0,   Y=0.15/0.275
                [self.data_y15_z3,  self.data_y275_z3],   # Z=3.16
                [self.data_y15_z10, self.data_y275_z10],  # Z=10.0
            ]

            # infer axes from the first table (robust to any table_shape mismatch)
            t0 = tables[0][0]
            # columns: 0=Tint, 1=g(or log_g), 2=S, 3=Teff
            tint_vals = np.unique(np.round(t0[0].astype(float), 12))
            g_vals    = np.unique(np.round(t0[1].astype(float), 12))

            self.tint_arr = np.sort(tint_vals)
            self.g_arr    = np.sort(g_vals)
            self.table_shape = (len(self.tint_arr), len(self.g_arr))

            Nz, Ny = len(self.zs), len(self.ys)
            Nt, Ng = self.table_shape

            # Build 4D grids: (Nz, Ny, Nt, Ng)
            self.S_grid    = np.empty((Nz, Ny, Nt, Ng), dtype=float)
            self.Teff_grid = np.empty((Nz, Ny, Nt, Ng), dtype=float)

            for iz in range(Nz):
                for iy in range(Ny):
                    tab = tables[iz][iy]
                    self.S_grid[iz, iy] = _fill2d_from_scatter(
                        tab[0], tab[1], tab[2], self.tint_arr, self.g_arr
                    )
                    self.Teff_grid[iz, iy] = _fill2d_from_scatter(
                        tab[0], tab[1], tab[3], self.tint_arr, self.g_arr
                    )

            # RGI expects values shaped as (Ng, Nt, Ny, Nz) for axes (g, tint, y, z)
            self.S_vals    = self.S_grid.transpose(3, 2, 1, 0)
            self.Teff_vals = self.Teff_grid.transpose(3, 2, 1, 0)

            self.s_atm_rgi = RGI((self.g_arr, self.tint_arr, self.ys, self.zs),
                                 self.S_vals, method='linear', bounds_error=False, fill_value=None)
            self.teff_rgi  = RGI((self.g_arr, self.tint_arr, self.ys, self.zs),
                                 self.Teff_vals, method='linear', bounds_error=False, fill_value=None)

            # IMPORTANT: we're done; skip the legacy 3D table-building below.
            return

        elif self.bc_table == 'tc26':
            # ----------------------------------------------------------
            # tc26 (Tejada Arevalo & Claude 2026): Jupiter sheets on (T_int, log g) at helium nodes
            # Y' = 0.15, 0.20, 0.25, 0.30 and opacity metallicities 1, 3.16, 5, 10 x solar, irradiated
            # at 5.2 au with the 1-micron NH3 cloud (the c23 recipe), computed with cooltpy on the
            # pure H-He CMS19 + HG23 EOS tables of atmospheres/coolTLusty_eos (atmospheres/tc26_build).
            # Rows reach T_int = 900 K.  Column 3 is the pseudo-T_eff from the emergent flux longward of
            # 4.5 micron, as in c23.  4-D RGI on (g, T_int, Y', Z) as the cloudless c26 path; sheets
            # missing from the declared node lists are skipped (the axes shrink to the sheets on hand,
            # and the Y nodes kept are those present at every metallicity kept), so a partial family
            # can be used while it is being built.  Cells without a model (NaN rows) are filled by
            # _fill2d_tc26: holes bracketed in their row are linear in log g, every other hole follows
            # its own column in sqrt T_int, and columns are made increasing in T_int.
            # ----------------------------------------------------------
            import os
            self.has_z = True
            # The folder of the sheet set (the tc26 file names): tc26_sheet_dir, passed in by create_atm, which
            # evolution.py and transport.py resolve from [boundary_condition] with tc26_sheet_dir_from_bc (the
            # hot-end extension tc26x, the albedo-calibrated tc26xa, its extra-cloud members tc26xc); default = the
            # 2026-10-28 family.  The loader imports no configuration itself, so standalone tools that build a
            # tc26 chen_atm are not driven through utils.common's argument parser (2026-11-06 review).
            sheet_dir = tc26_sheet_dir or 'atmospheres/Jupiter_boundary'
            self.tc26_sheet_dir = sheet_dir
            y_nodes = (0.15, 0.20, 0.25, 0.30)
            fz_nodes = (1.0, 3.16, 5.0, 10.0)
            zname = {1.0: '1', 3.16: '3.16', 5.0: '5', 10.0: '10'}
            fz_conv_z = 0.017 / (1 - 0.017)
            file_prefix, file_infix = 'Jupiter_irradiated', 'ammocloud_1micron_FACFLX05'
            # tc26_family.txt (optional, key = value): a family built after tc26xbc2 (wider log g, colder rows, another
            # orbit) declares its own nodes and file names, y_nodes = 0.10, 0.15, ... (Y'), fz_nodes = 1, 3.16, ...
            # (x solar), file_prefix (default Jupiter_irradiated), file_infix (default ammocloud_1micron_FACFLX05),
            # allow_partial (default False).  Such a family is held to one (T_int, log g) grid on every sheet and to a
            # complete node set.  A folder without the file loads exactly as before (the tracked families).
            fam_path = os.path.join(sheet_dir, 'tc26_family.txt')
            fam = {}
            if os.path.exists(fam_path):
                for ln in open(fam_path):
                    ln = ln.split('#')[0].strip()
                    if '=' in ln:
                        k, v = (x.strip() for x in ln.split('=', 1))
                        fam[k] = v
                unknown = set(fam) - {'y_nodes', 'fz_nodes', 'file_prefix', 'file_infix', 'allow_partial'}
                if unknown:
                    raise ValueError(f"tc26: unknown keys {sorted(unknown)} in {fam_path}")
                if 'y_nodes' in fam:
                    y_nodes = tuple(sorted(float(x) for x in fam['y_nodes'].split(',')))
                if 'fz_nodes' in fam:
                    fz_nodes = tuple(sorted(float(x) for x in fam['fz_nodes'].split(',')))
                file_prefix = fam.get('file_prefix', file_prefix)
                file_infix = fam.get('file_infix', file_infix)

            def _tc26_file(fz, y):
                return os.path.join(sheet_dir, f"{file_prefix}_{zname.get(fz, f'{fz:g}')}solar_{file_infix}_"
                                               f"Y{int(round(y * 1000)):03d}cmsHG23_tc26.dat")

            present = {(fz, y): _tc26_file(fz, y) for fz in fz_nodes for y in y_nodes
                       if os.path.exists(_tc26_file(fz, y))}
            fzs = sorted({fz for fz, _ in present})
            ys = sorted({y for _, y in present if all((fz, y) in present for fz in fzs)})
            if not fzs or not ys:
                raise FileNotFoundError(f"tc26: no complete set of sheets under {sheet_dir} "
                                        f"(expected files like {_tc26_file(3.16, 0.25)})")
            if len(fzs) < len(fz_nodes) or len(ys) < len(y_nodes):
                # a partial family is read on the axes it has (by design, while a family is being built), which
                # at a single Y' node returns the same S at every Y': say so (2026-11-07, a jupiter_point_check
                # of tc26xb with its three 1x sheets still building returned its Y' 0.15 values at Y' 0.25)
                missing = [os.path.basename(_tc26_file(fz, y)) for fz in fz_nodes for y in y_nodes
                           if (fz, y) not in present]
                if fam and fam.get('allow_partial', 'False').strip().lower() not in ('true', '1', 'yes', 'on'):
                    raise FileNotFoundError(f"tc26: {fam_path} declares {len(fz_nodes) * len(y_nodes)} sheets, "
                                            f"{len(missing)} missing ({', '.join(missing)}); allow_partial = True to "
                                            f"use the sheets on hand")
                print(f"tc26 WARNING: partial sheet set under {sheet_dir}: {len(missing)} of "
                      f"{len(fz_nodes) * len(y_nodes)} sheets missing ({', '.join(missing)}); the loader uses "
                      f"metallicities {fzs} x solar and Y' {ys} only", flush=True)
            self.ys = np.array(ys, dtype=float)
            self.fzs = np.array(fzs, dtype=float)
            self.zs = self.fzs * fz_conv_z / (1 + self.fzs * fz_conv_z)
            self.tc26_files = {k: v for k, v in present.items() if k[0] in fzs and k[1] in ys}

            tables = []
            for fz in fzs:
                row = []
                for y in ys:
                    tab = np.genfromtxt(present[(fz, y)], unpack=True)
                    ok = np.isfinite(tab[2]) & np.isfinite(tab[3])
                    row.append(tab[:, ok])
                tables.append(row)
            t0 = np.genfromtxt(present[(fzs[0], ys[0])], unpack=True)
            self.tint_arr = np.sort(np.unique(np.round(t0[0].astype(float), 12)))
            self.g_arr = np.sort(np.unique(np.round(t0[1].astype(float), 12)))
            self.table_shape = (len(self.tint_arr), len(self.g_arr))
            if fam:
                # the axes are the first sheet's; a cell of another sheet off them would be dropped and a row it lacks
                # filled, both silently, so a declared family must list every (T_int, log g) cell (NaN for a hole) in
                # every sheet
                def _cells(t):
                    return set(zip(np.round(t[0].astype(float), 12), np.round(t[1].astype(float), 12)))
                cells0 = _cells(t0)
                if len(cells0) != len(self.tint_arr) * len(self.g_arr):
                    raise ValueError(f"tc26: {present[(fzs[0], ys[0])]} is not a full (T_int, log g) product grid "
                                     f"({len(cells0)} cells, {len(self.tint_arr)} x {len(self.g_arr)} expected)")
                for key, path in sorted(self.tc26_files.items()):
                    if _cells(np.genfromtxt(path, unpack=True)) != cells0:
                        raise ValueError(f"tc26: {path} is not on the (T_int, log g) grid of "
                                         f"{present[(fzs[0], ys[0])]}")
            Nz, Ny = len(self.zs), len(self.ys)
            Nt, Ng = self.table_shape
            self.S_grid = np.empty((Nz, Ny, Nt, Ng), dtype=float)
            self.Teff_grid = np.empty((Nz, Ny, Nt, Ng), dtype=float)
            for iz in range(Nz):
                for iy in range(Ny):
                    tab = tables[iz][iy]
                    # holes (uncomputed cells) filled in sqrt T_int, columns made increasing in T_int
                    self.S_grid[iz, iy] = _fill2d_tc26(tab[0], tab[1], tab[2], self.tint_arr, self.g_arr)
                    self.Teff_grid[iz, iy] = _fill2d_tc26(tab[0], tab[1], tab[3], self.tint_arr, self.g_arr)
            # A family whose rows at or below a T_int are another family's models, copied, says so in
            # tc26_cold_rows_base.txt (base_dir relative to its folder, max_tint): the extra-cloud members tc26xc
            # and tc26xbc copy their base's rows <= 150 K so that tc26_extra_clouds leaves the present-day
            # calibration exact.  Those rows then take the base family's FILLED values, so that their holes are
            # filled as the base fills them and not through this family's own hotter rows (2026-11-07 audit: the
            # column fill in sqrt T_int carried tc26xc's 200 K water deck into 29 hole nodes at 130-150 K, log g
            # 3.4-3.6, S up to +0.018).  Families without the file load as before.
            self.tc26_cold_rows_base = None
            marker = os.path.join(sheet_dir, 'tc26_cold_rows_base.txt')
            if os.path.exists(marker):
                kv = {}
                for ln in open(marker):
                    ln = ln.split('#')[0].strip()
                    if '=' in ln:
                        k, v = (x.strip() for x in ln.split('=', 1))
                        kv[k] = v
                base_dir = os.path.normpath(os.path.join(sheet_dir, kv['base_dir']))
                t_max = float(kv['max_tint'])
                if os.path.realpath(base_dir) == os.path.realpath(sheet_dir):
                    raise ValueError(f"tc26: {marker} names its own folder as the base family")
                base = tc26_atm(planet, 'tc26', tc26_sheet_dir=base_dir)
                if not (np.array_equal(base.tint_arr, self.tint_arr) and np.array_equal(base.g_arr, self.g_arr)
                        and np.array_equal(base.ys, self.ys) and np.array_equal(base.fzs, self.fzs)):
                    raise ValueError(f"tc26: the base family {base_dir} named in {marker} is not on the grid of "
                                     f"{sheet_dir}")
                rows = self.tint_arr <= t_max + 1e-9
                self.S_grid[:, :, rows, :] = base.S_grid[:, :, rows, :]
                self.Teff_grid[:, :, rows, :] = base.Teff_grid[:, :, rows, :]
                if not (np.diff(self.S_grid, axis=2) > 0).all():
                    raise ValueError(f"tc26: S is not increasing in T_int in {sheet_dir} with the rows <= {t_max:g} K "
                                     f"of {base_dir}; the S -> T_int inversion needs it")
                self.tc26_cold_rows_base = (base_dir, t_max)
            self.S_vals = self.S_grid.transpose(3, 2, 1, 0)
            self.Teff_vals = self.Teff_grid.transpose(3, 2, 1, 0)
            # tc26_interp ([boundary_condition], 2026-11-07): the interpolant between the sheet nodes.  'linear'
            # (default, bit-identical) is the tensor-product linear RGI; 'pchip' the monotone piecewise-cubic one
            # (Fritsch-Carlson along each axis, no overshoot at the NH3 onset, the S columns stay increasing so the
            # S -> T_int inversion keeps one root); 'cubic' the not-a-knot spline (can overshoot at the onset).
            # Twins linear vs pchip measure how much an evolution depends on the interpolation between nodes.
            self.tc26_interp = str(tc26_interp).strip().lower()
            if self.tc26_interp not in ('linear', 'pchip', 'cubic'):
                raise ValueError(f"tc26_interp = {tc26_interp!r}: linear, pchip or cubic")
            # tc26_tint_axis / tc26_z_axis ([boundary_condition], 2026-11-07, RTA: "the temperature spans three orders
            # of magnitude, have we tried interpolating in the log10?"): the coordinate the interpolant is linear (or
            # cubic) in along T_int (linear = T_int, log = log10 T_int) and along Z (mass = the Z mass fraction, the
            # default; log = log10 of the metallicity x solar).  Leave-one-node-out on tc26xb / tc26xc
            # (atmospheres/tc26_build/interp_scheme_test.py): log Z cuts the error of a removed metallicity 3-4x
            # (S RMS 0.044 -> 0.012 at 3.16x, 0.024 -> 0.008 at 5x); log T_int helps the onset rows and T_eff in the hot
            # rows but not S in the cloudy rows near today.  Defaults = the axes the loader always used, bit-identical.
            self.tc26_tint_axis = str(tc26_tint_axis).strip().lower()
            self.tc26_z_axis = str(tc26_z_axis).strip().lower()
            if self.tc26_tint_axis not in ('linear', 'log'):
                raise ValueError(f"tc26_tint_axis = {tc26_tint_axis!r}: linear or log")
            if self.tc26_z_axis not in ('mass', 'log'):
                raise ValueError(f"tc26_z_axis = {tc26_z_axis!r}: mass or log")
            ax_t = np.log10(self.tint_arr) if self.tc26_tint_axis == 'log' else self.tint_arr
            ax_z = np.log10(self.fzs) if self.tc26_z_axis == 'log' else self.zs
            self._tc26_axes = (self.g_arr, ax_t, self.ys, ax_z)
            self._tc26_route = self.tc26_tint_axis != 'linear' or self.tc26_z_axis != 'mass'
            self.s_atm_rgi = RGI(self._tc26_axes, self.S_vals,
                                 method=self.tc26_interp, bounds_error=False, fill_value=None)
            self.teff_rgi = RGI(self._tc26_axes, self.Teff_vals,
                                method=self.tc26_interp, bounds_error=False, fill_value=None)
            if self.tc26_interp != 'linear':
                # outside the node hull a cubic's end polynomial curls back (pchip read S(6662 K) = S(107 K) at
                # Jupiter's point), so beyond the nodes the reading stays the linear extrapolation it always was
                self._tc26_lin = (RGI(self._tc26_axes, self.S_vals, method='linear',
                                      bounds_error=False, fill_value=None),
                                  RGI(self._tc26_axes, self.Teff_vals, method='linear',
                                      bounds_error=False, fill_value=None))
                self._tc26_lo = np.array([a[0] for a in self._tc26_axes], dtype=float)
                self._tc26_hi = np.array([a[-1] for a in self._tc26_axes], dtype=float)
                # a state ON an edge node within round-off (Y' = Y / (1 - Z) of a run started at the Y' = 0.30 node
                # reads 0.30000000002) is inside: 1e-6 of each axis span, clamped onto the hull for the spline
                self._tc26_tol = 1e-6 * np.maximum(self._tc26_hi - self._tc26_lo, 1e-300)
            if self.s_convert:
                # one pure H-He CMS19 + HG23 pair per Y' node, the tables the sheets were computed with
                from utils.atm_eos_tables import CoolTlustyEOS
                for y in self.ys:
                    if abs(round(y, 2) - y) > 1e-9:
                        # the table tag carries two decimals: Y' 0.275 would read the Y 0.28 pair
                        raise ValueError(f"atm_s_convert: the EOS tables are tagged cms_hg23_Y<y:.2f>_Z0, so the tc26 "
                                         f"Y' node {y} of {sheet_dir} has no table of its own")
                    tag = f"cms_hg23_Y{y:.2f}_Z0"
                    self._sheet_eos[y] = CoolTlustyEOS(os.path.join(eos_table_dir, f"stab_{tag}.dat"),
                                                       os.path.join(eos_table_dir, f"ptab_{tag}.dat"))
            # tc26_hull_warn ([boundary_condition], default False): say once per axis and side when an accepted
            # boundary evaluation (get_tint_teff) leaves the node box, where the sheets are extrapolated linearly
            self._tc26_hull_warn = bool(tc26_hull_warn)
            self._tc26_hull_seen = set()
            return

        # ===== legacy 3D path (unchanged) for Jupiter/Saturn/Exoplanet etc =====
        self.tint_grid = []
        self.teff_grid = []
        self.g_grid = []
        self.s_grid = []

        for tables in self.data:
            if irradiation:
                self.tint_grid.append(tables[0].reshape(self.table_shape))
                self.teff_grid.append(tables[3].reshape(self.table_shape))
                self.g_grid.append(tables[1].reshape(self.table_shape))
                self.s_grid.append(tables[2].reshape(self.table_shape))
            else:
                self.tint_grid.append(tables[0].reshape(self.table_shape))
                self.teff_grid.append(tables[0].reshape(self.table_shape))
                self.g_grid.append(tables[1].reshape(self.table_shape))
                self.s_grid.append(tables[2].reshape(self.table_shape))

        self.g_arr = np.array(self.g_grid)[:, 0, :][0]
        self.tint_arr = np.array(self.tint_grid)[:, :, 0][0]

        self.s_atm_rgi = RGI((self.g_arr, self.tint_arr, self.ys), np.array(self.s_grid).T,
                             method='linear', bounds_error=False, fill_value=None)
        self.teff_rgi = RGI((self.g_arr, self.tint_arr, self.ys), np.array(self.teff_grid).T,
                            method='linear', bounds_error=False, fill_value=None)

        if self.s_convert:
            # One coolTLUSTY ptab/stab pair per Y sheet.  The Jupiter Y 0.25 pairing (s25_cms /
            # p25_cms, CMS at Y_He 0.25) is the one the 2026-10 coolTLusty reproduction established;
            # the Y 0.15 and Saturn Y 0.05 pairings follow Yixian's delivered file names.
            import os
            from utils.atm_eos_tables import CoolTlustyEOS
            files = {0.25: ('s25_cms.dat', 'p25_cms.dat'),
                     0.15: ('s15_cms.dat', 'p15_cms.dat'),
                     0.05: ('s05_CMSnew.dat', 'p05_CMSnew.dat')}
            for y in self.ys:
                if y not in files:
                    raise ValueError(f"atm_s_convert: no coolTLUSTY EOS table pairing for the Y = {y} sheet")
                s_file, p_file = (os.path.join(eos_table_dir, f) for f in files[y])
                self._sheet_eos[y] = CoolTlustyEOS(s_file, p_file)

    # -------------------
    # sheet-convention entropy of an interior state (atm_s_convert)
    # -------------------
    def _interp_y(self, vals, y):
        """Linear interpolation across the Y sheets with linear extrapolation beyond the end sheets,
        the same rule the (g, T_int, Y) RegularGridInterpolator applies to the sheets themselves."""
        ys = np.asarray(self.ys, dtype=float)
        if len(ys) == 1:
            return vals[0]
        j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
        w = (float(y) - ys[j]) / (ys[j + 1] - ys[j])
        return vals[j] * (1.0 - w) + vals[j + 1] * w

    def sheet_entropy(self, lgp, lgt, y):
        """Entropy the sheets' own EOS assigns to the states (log10 P [dyn/cm^2], log10 T [K]), at the
        helium fraction `y` the sheet is read at.  This is the quantity the sheet's S column is
        made of, so it (and not ORCHARD's mixture entropy) is what the S -> T_int inversion expects."""
        vals = [self._sheet_eos[yy].s_pt(lgp, lgt) for yy in self.ys]
        return self._interp_y(vals, y)

    def sheet_dsdlnt(self, lgp, lgt, y):
        """(dS_sheet / d ln T) at fixed P for the same states: the numerator of the chain-rule factor
        that converts the sheet's dT_int/dS_sheet into dT_int/dS_mixture for the Newton Jacobian."""
        vals = [self._sheet_eos[yy].dsdlnt_pt(lgp, lgt) for yy in self.ys]
        return self._interp_y(vals, y)

    # -------------------
    # small helper
    # -------------------
    def _stack_points(self, *arrs):
        arrs = np.broadcast_arrays(*arrs)
        pts = np.column_stack([a.ravel() for a in arrs])
        return pts, arrs[0].shape

    def _tc26_coords(self, pts):
        """Query points (n, 4) in (log g, T_int, Y', Z mass fraction) on the interpolant's axes (tc26_tint_axis,
        tc26_z_axis).  T_int is held at >= 1 K and the metallicity at >= 1e-3 x solar under the log axes, so that the
        S -> T_int root bracket (0, 1e4) K stays finite."""
        pts = np.array(pts, dtype=float, copy=True)
        if self.tc26_tint_axis == 'log':
            pts[:, 1] = np.log10(np.maximum(pts[:, 1], 1.0))
        if self.tc26_z_axis == 'log':
            c = 0.017 / (1 - 0.017)
            z = np.clip(pts[:, 3], 0.0, 1.0 - 1e-12)
            pts[:, 3] = np.log10(np.maximum(z / (c * (1.0 - z)), 1e-3))
        return pts

    def _tc26_eval(self, k, pts):
        """tc26 with tc26_interp pchip / cubic: the spline inside the node hull, the linear RGI outside (k = 0 S,
        k = 1 T_eff); pts is (n, 4) on the interpolant's axes (_tc26_coords)."""
        rgi = self.s_atm_rgi if k == 0 else self.teff_rgi
        inside = np.all((pts >= self._tc26_lo - self._tc26_tol) & (pts <= self._tc26_hi + self._tc26_tol), axis=1)
        out = np.empty(len(pts), dtype=float)
        if inside.any():
            out[inside] = rgi(np.clip(pts[inside], self._tc26_lo, self._tc26_hi))
        if (~inside).any():
            out[~inside] = self._tc26_lin[k](pts[~inside])
        return out

    def get_s_atm(self, g, tint, y_atm, z_atm=1.0):
        if getattr(self, 'cloud', False):
            if np.isscalar(g):
                return float(self.s_atm_rgi((g, tint)))
            return self.s_atm_rgi(np.array([g, tint]).T)
        elif self.has_z:
            if getattr(self, '_tc26_lin', None) is not None or getattr(self, '_tc26_route', False):
                pts, shp = self._stack_points(g, tint, y_atm, z_atm)
                pts = self._tc26_coords(pts) if self._tc26_route else pts
                v = self._tc26_eval(0, pts) if getattr(self, '_tc26_lin', None) is not None else self.s_atm_rgi(pts)
                return float(v[0]) if v.size == 1 and np.isscalar(g) and np.isscalar(tint) else v.reshape(shp)
            if np.isscalar(g) and np.isscalar(tint) and np.isscalar(y_atm) and np.isscalar(z_atm):
                return float(self.s_atm_rgi((g, tint, y_atm, z_atm)))
            pts, shp = self._stack_points(g, tint, y_atm, z_atm)
            return self.s_atm_rgi(pts).reshape(shp)
        else:
            if np.isscalar(g):
                return float(self.s_atm_rgi((g, tint, y_atm)))
            return self.s_atm_rgi(np.array([g, tint, y_atm]).T)

    def get_teff(self, g, tint, y_atm, z_atm=1.0):
        if getattr(self, 'cloud', False):
            if np.isscalar(g):
                return float(self.teff_rgi((g, tint)))
            return self.teff_rgi(np.array([g, tint]).T)
        elif self.has_z:
            if getattr(self, '_tc26_lin', None) is not None or getattr(self, '_tc26_route', False):
                pts, shp = self._stack_points(g, tint, y_atm, z_atm)
                pts = self._tc26_coords(pts) if self._tc26_route else pts
                v = self._tc26_eval(1, pts) if getattr(self, '_tc26_lin', None) is not None else self.teff_rgi(pts)
                return float(v[0]) if v.size == 1 and np.isscalar(g) and np.isscalar(tint) else v.reshape(shp)
            if np.isscalar(g) and np.isscalar(tint) and np.isscalar(y_atm) and np.isscalar(z_atm):
                return float(self.teff_rgi((g, tint, y_atm, z_atm)))
            pts, shp = self._stack_points(g, tint, y_atm, z_atm)
            return self.teff_rgi(pts).reshape(shp)
        else:
            if np.isscalar(g):
                return float(self.teff_rgi((g, tint, y_atm)))
            return self.teff_rgi(np.array([g, tint, y_atm]).T)

    # -------------------
    # S -> Tint inversion (now Z-aware)
    # -------------------
    def _tint_root(self, tint, sval, gval, yval, zval=1.0):
        return self.get_s_atm(gval, tint, yval, zval) - sval

    def get_tint(self, s, g, y, z=1.0, bracket=(0, 10000.0)):
        s, g, y, z = np.broadcast_arrays(s, g, y, z)
        out = np.empty_like(s, dtype=float)

        it = np.nditer([s, g, y, z, out],
                       flags=['refs_ok', 'multi_index'],
                       op_flags=[['readonly']]*4 + [['writeonly']])

        for s_, g_, y_, z_, tint_slot in it:
            try:
                sol = root_scalar(self._tint_root,
                                  args=(float(s_), float(g_), float(y_), float(z_)),
                                  bracket=bracket, method='brenth')
                tint_slot[...] = sol.root
            except Exception:
                raise TintInversionError(
                    "S->Tint inversion failed: no root in bracket %s for "
                    "S_atm=%.4f, logg=%.4f, Y=%.4f, Z=%.4f. State is outside "
                    "the atmosphere table's invertible range (at init: try a "
                    "lower initial entropy or adjust the bracket)."
                    % (bracket, float(s_), float(g_), float(y_), float(z_)))

        return out if out.size > 1 else out.item()

    def get_tint_teff(self, s, g, y, z=1.0):
        tint = self.get_tint(s, g, y, z=z)
        teff = self.get_teff(g, tint, y, z_atm=z if self.has_z else 1.0)
        if getattr(self, '_tc26_hull_warn', False):
            self._tc26_hull_note(g, tint, y, z)
        return tint, teff

    def _tc26_hull_note(self, g, tint, y, z):
        """tc26_hull_warn: one line per axis and side the first time an accepted evaluation leaves the node box.
        Reads only; never changes a value and never raises (the S -> T_int bracket itself always leaves the box, so
        the check sits here, on the root, and not in get_s_atm)."""
        try:
            box = (('log g', g, self.g_arr), ('T_int', tint, self.tint_arr), ("Y'", y, self.ys), ('Z', z, self.zs))
            for name, v, ax in box:
                v = np.asarray(v, dtype=float).ravel()
                lo, hi = float(ax[0]), float(ax[-1])
                tol = 1e-9 * max(hi - lo, 1e-300)
                for side, bad, val in (('below', v < lo - tol, v.min()), ('above', v > hi + tol, v.max())):
                    if bad.any() and (name, side) not in self._tc26_hull_seen:
                        self._tc26_hull_seen.add((name, side))
                        print(f"tc26 NOTE: {name} = {val:.6g} is {side} the sheet nodes of {self.tc26_sheet_dir} "
                              f"({lo:.6g} .. {hi:.6g}); the loader extrapolates linearly from the edge cell "
                              f"(said once per axis and side)", flush=True)
        except Exception:
            pass

    # -------------------
    # finite-diff derivatives (now pass Z through where relevant)
    # -------------------
    def get_dtintds(self, g, tint, y_atm, z_atm=1.0, dt=0.1):
        T1 = tint*(1+dt)
        T2 = tint*(1-dt)
        S1 = self.get_s_atm(g, T1, y_atm, z_atm)
        S2 = self.get_s_atm(g, T2, y_atm, z_atm)
        return (T1 - T2)/(S1 - S2)

    def _probe_derivative(self, f_plus, f_minus, f_center, h, axis, state):
        """Centered difference (T(x+h) - T(x-h)) / (2h) of the Newton Jacobian's dT_int/dY or dT_int/dZ.

        A probe point 5 % beyond the state can lie where the sheets have no S -> T_int root even though the state
        itself inverts (2026-11-24: two 0.3 M_J runs at Y' 0.06, 11.9x solar died this way at 4.08 and 4.41 Gyr
        while their accepted states inverted to 63.3 and 57.2 K).  The entry only shapes the Newton step, the
        residual uses the state's own T_int, so a failed probe falls back to the one-sided difference from the
        state, and to 0 if both probes fail.  When both probes invert the arithmetic is exactly the centered
        difference as before (bit-identical)."""
        try:
            t_plus = f_plus()
        except TintInversionError:
            t_plus = None
        try:
            t_minus = f_minus()
        except TintInversionError:
            t_minus = None
        if t_plus is not None and t_minus is not None:
            return (t_plus - t_minus)/(2*h)
        if not getattr(self, '_probe_fallback_noted', False):
            self._probe_fallback_noted = True
            print(f"atm_bc NOTE: the d T_int / d {axis} probe at {state} has no S -> T_int root on one or both "
                  f"sides; the Newton Jacobian uses a one-sided difference from the state (0 if both fail).  "
                  f"Said once per run.", flush=True)
        if t_plus is None and t_minus is None:
            return 0.0
        t_center = f_center()
        if t_plus is not None:
            return (t_plus - t_center)/h
        return (t_center - t_minus)/h

    def get_dtintdy(self, s, g, y, z=1.0, dy=0.05):
        if getattr(self, 'cloud', False):
            return 0.0
        return self._probe_derivative(lambda: self.get_tint(s, g, y*(1+dy), z=z),
                                      lambda: self.get_tint(s, g, y*(1-dy), z=z),
                                      lambda: self.get_tint(s, g, y, z=z), y*dy, "Y'",
                                      f"S {s:.4f}, log g {g:.4f}, Y' {y:.4f}, Z {z:.4f}")

    def get_dtintdz(self, s, g, y, z=1.0, dz=0.05):
        """
        dtint/dz at fixed (Teff, g, y), using Teff inversion (Super_Jupiter only).
        """
        if getattr(self, 'cloud', False):
            return 0.0
        if not self.has_z:
            raise ValueError("dtintdz is only defined for Z-dependent (Super_Jupiter) tables.")
        z1 = z*(1+dz)
        z2 = z*(1-dz)
        return self._probe_derivative(lambda: self.get_tint(s, g, y, z=z1),
                                      lambda: self.get_tint(s, g, y, z=z2),
                                      lambda: self.get_tint(s, g, y, z=z), z*dz, "Z",
                                      f"S {s:.4f}, log g {g:.4f}, Y' {y:.4f}, Z {z:.4f}")

class m21_atm:
    """
    SONORA-BOBCAT atmosphere tables (Marley et al. 2021).

    Loads T_10 tables at three metallicities (M/H = -0.5, 0.0, +0.5),
    builds a 3D RGI on (logg, Teff, Z_atm), and provides T_10 -> Teff
    inversion via root-finding. Best for T > 200 K gas giants.
    """
    def __init__(self):
        """
        SONORA-BOBCAT atmosphere tables (Marley et al. 2021). Good for above 200 K.
        Loads all three metallicity tables (M/H = -0.5, 0.0, +0.5) and builds a
        3D interpolator T10(logg, Teff, Z_atm) to allow interpolation across metallicities.
        """
        files = {
            0.316: "atmospheres/sonora-0.5.dat",   # M/H = -0.5
            1.0:   "atmospheres/sonora+0.0.dat",    # M/H =  0.0
            3.16:  "atmospheres/sonora+0.5.dat",    # M/H = +0.5
        }
        self.z_atm_vals = np.array(sorted(files.keys()))

        # Collect the union of logg and Teff axes across all files
        all_logg = set()
        all_teff = set()
        raw_data = {}
        for z_key, fname in files.items():
            data = pd.read_csv(fname, sep=r"\s+", header=None, names=["Teff", "logg", "T10"])
            data = data.dropna()
            data["logg"] = data["logg"].round(5)
            data["Teff"] = data["Teff"].round(5)
            all_logg.update(data["logg"].unique())
            all_teff.update(data["Teff"].unique())
            raw_data[z_key] = data

        self.logg_vals = np.sort(np.array(list(all_logg)))
        self.teff_vals = np.sort(np.array(list(all_teff)))
        Ng, Nt, Nz = len(self.logg_vals), len(self.teff_vals), len(self.z_atm_vals)

        logg_to_i = {val: i for i, val in enumerate(self.logg_vals)}
        teff_to_j = {val: j for j, val in enumerate(self.teff_vals)}

        # Build 3D grid: (logg, Teff, Z_atm)
        T10_3d = np.full((Ng, Nt, Nz), np.nan)

        for iz, z_key in enumerate(self.z_atm_vals):
            data = raw_data[z_key]
            grid_2d = np.full((Ng, Nt), np.nan)
            for _, row in data.iterrows():
                if row["logg"] in logg_to_i and row["Teff"] in teff_to_j:
                    grid_2d[logg_to_i[row["logg"]], teff_to_j[row["Teff"]]] = row["T10"]

            # Fill NaN gaps: linear first, then nearest for edges
            grid_2d = _fill_grid_nan_gaps(grid_2d)

            T10_3d[:, :, iz] = grid_2d

        # Construct 3D interpolator: T10 = f(logg, Teff, Z_atm)
        self.interpolator = RGI(
            (self.logg_vals, self.teff_vals, self.z_atm_vals),
            T10_3d,
            bounds_error=False,
            fill_value=None
        )

    def get_teff(self, logg, t10_target, Z_atm=1.0, bracket=(0, 10000)):
        """
        Invert T10(logg, Teff, Z_atm) to return Teff such that T10(logg, Teff, Z_atm) == t10_target.
        Works for scalars or arrays.
        """
        logg, t10_target = np.broadcast_arrays(logg, t10_target)
        out = np.empty_like(t10_target, dtype=float)

        it = np.nditer([logg, t10_target, out],
                       flags=['refs_ok', 'multi_index'],
                       op_flags=[['readonly'], ['readonly'], ['writeonly']])

        z = float(Z_atm)
        for g, t10_val, teff_out in it:
            def func(teff):
                return self.interpolator((float(g), float(teff), z)) - float(t10_val)

            sol = root_scalar(func, bracket=bracket, method='brentq')
            teff_out[...] = sol.root

        return out if out.size > 1 else out.item()

    def get_tint_teff(self, logg, t10_target, Z_atm=1.0, bracket=(0, 10000)):
        teff = self.get_teff(logg, t10_target, Z_atm=Z_atm, bracket=bracket)
        tint = teff
        return tint, teff

    def get_dtintdt10(self, g_input, t10_input, Z_atm=1.0, dt=0.25):
        teff_plus = self.get_teff(g_input, t10_input + dt, Z_atm=Z_atm)
        teff_minus = self.get_teff(g_input, t10_input - dt, Z_atm=Z_atm)
        return (teff_plus - teff_minus) / (2 * dt)

    def get_dtintdz(self, g_input, t10_input, Z_atm=1.0, dz=0.05):
        """
        dTint/dZ at fixed (logg, T10), using finite differences in Z_atm.
        """
        z1 = Z_atm * (1 + dz)
        z2 = Z_atm * (1 - dz)
        T1 = self.get_teff(g_input, t10_input, Z_atm=z1)
        T2 = self.get_teff(g_input, t10_input, Z_atm=z2)
        return (T1 - T2) / (2 * Z_atm * dz)

class p20_atm:
    """
    Phillips et al. 2020 atmosphere tables.

    2D RGI on (logg, Teff) -> T_10. Similar to m21_atm but without
    metallicity dependence.
    """
    def __init__(self, filename="atmospheres/phillips2020_atmospheres/phillips2020_ATMO.txt"):
        """
        Initialize the TeffInverter by loading data and constructing T10(logg, Teff) interpolator.
        """
        # Load and clean data
        data = pd.read_csv(filename, sep=r"\s+", header=None, names=["Teff", "logg", "T10"])
        data = data.dropna()
        data["logg"] = data["logg"].round(5)
        data["Teff"] = data["Teff"].round(5)

        # Create axes
        self.logg_vals = np.sort(data["logg"].unique())
        self.teff_vals = np.sort(data["Teff"].unique())

        # Initialize grid
        T10_grid = np.full((len(self.logg_vals), len(self.teff_vals)), np.nan)
        logg_to_i = {val: i for i, val in enumerate(self.logg_vals)}
        teff_to_j = {val: j for j, val in enumerate(self.teff_vals)}

        # Populate grid
        for _, row in data.iterrows():
            i = logg_to_i[row["logg"]]
            j = teff_to_j[row["Teff"]]
            T10_grid[i, j] = row["T10"]

        # Fill missing values using linear interpolation
        valid_mask = ~np.isnan(T10_grid)
        known_points = np.argwhere(valid_mask)
        known_values = T10_grid[valid_mask]
        all_points = np.indices(T10_grid.shape).reshape(2, -1).T
        filled_values = griddata(known_points, known_values, all_points, method='linear')
        self.T10_grid_filled = filled_values.reshape(T10_grid.shape)

        # Construct interpolator: T10 = f(logg, Teff)
        self.interpolator = RGI(
            (self.logg_vals, self.teff_vals),
            self.T10_grid_filled,
            bounds_error=False,
            fill_value=None
        )

    def get_teff(self, logg, t10_target, bracket=(0, 10000)):
        """
        Invert T10(logg, Teff) to return Teff such that T10(logg, Teff) == t10_target.
        Works for scalars or arrays.
        """
        logg, t10_target = np.broadcast_arrays(logg, t10_target)
        out = np.empty_like(t10_target, dtype=float)

        it = np.nditer([logg, t10_target, out],
                       flags=['refs_ok', 'multi_index'],
                       op_flags=[['readonly'], ['readonly'], ['writeonly']])

        for g, t10_val, teff_out in it:
            def func(teff):
                return self.interpolator((float(g), float(teff))) - float(t10_val)

            sol = root_scalar(func, bracket=bracket, method='brentq')
            teff_out[...] = sol.root

        return out if out.size > 1 else out.item()
    
    def get_tint_teff(self, logg, t10_target, bracket=(0, 10000)):
        teff = self.get_teff(logg, t10_target, bracket=bracket)
        tint = teff
        return tint, teff

    def get_dtintdt10(self, g_input, t10_input, dt=0.25):
        teff_plus = self.get_teff(g_input, t10_input + dt)
        teff_minus = self.get_teff(g_input, t10_input - dt)
        return (teff_plus - teff_minus) / (2 * dt)

class f11_atm:
    """
    Fortney et al. 2011 atmosphere tables for Jupiter, Saturn, Uranus, Neptune.

    Loads T_eff and T_10 tables at multiple irradiation factors. Builds 3D RGI
    on (irradiation, logg, Tint) for gas giants, or 3D on (flux, g, Tint) for
    ice giants. Supports T_10 -> Tint inversion via root-finding.
    """
    def __init__(self, planet):
        self.planet = planet
        if self.planet == 'Jupiter':
            self._load_gas_giant_tables('atmospheres/fortney2011_jup.txt')
        elif self.planet == 'Saturn':
            self._load_gas_giant_tables('atmospheres/fortney2011_sat.txt')
        elif planet == 'Uranus':
            self._load_ice_giant_tables(flux_axis=np.array([1.0, 1.8]),
                                        col_labels=('1.0U', '1.8U'))
        elif planet == 'Neptune':
            self._load_ice_giant_tables(flux_axis=np.array([0.12, 1.0]),
                                        col_labels=('0.12N', '1.0N'))

    def _load_gas_giant_tables(self, filename):
        """Load a Fortney+2011 gas-giant table (Jupiter or Saturn).

        The two planets shared this ~55-line loader verbatim, differing only
        in the data file. Builds four 2-D (logg, Tint) RGIs at the 1.0x and
        0.7x irradiation factors plus two 3-D RGIs on the (age-like)
        irradiation axis [0, 4.56].
        """
        # reading data and cleaning it
        self.data = pd.read_csv(filename, sep='\t')
        self.data['logg'] = np.log10(self.data['Gravity'].ffill() * 100) # now in log10 of cm/s^2
        self.data = self.data.replace(' ... ', np.nan, regex=False)
        self.data = self.data.astype(float)


        self.teff_1 = []
        self.teff_07 = []
        self.t10_1 = []
        self.t10_07 = []

        self.t_int = []
        self.grav = []

        for name, group in self.data.groupby('logg'):
            group_ = group[group['T_eff, 1.0'].notnull()]
            T_int_ = np.array(group_['T_int'])
            T_eff_1 = np.array(group_['T_eff, 1.0'])
            T_10_1 = np.array(group_['T_10, 1.0'])

            T_eff_07 = np.array(group_['T_eff, 0.7'])
            T_10_07 = np.array(group_['T_10, 0.7'])

            # filling '...' with linear extrapolations to have complete data
            Teff_1_interp = interp1d(T_int_, T_eff_1, kind='linear', fill_value='extrapolate')
            T10_1_interp = interp1d(T_int_, T_10_1, kind='linear', fill_value='extrapolate')
            Teff_07_interp = interp1d(T_int_, T_eff_07, kind='linear', fill_value='extrapolate')
            T10_07_interp = interp1d(T_int_, T_10_07, kind='linear', fill_value='extrapolate')

            self.teff_1.append(Teff_1_interp(np.array(group['T_int'])))
            self.teff_07.append(Teff_07_interp(np.array(group['T_int'])))
            self.t10_1.append(T10_1_interp(np.array(group['T_int'])))
            self.t10_07.append(T10_07_interp(np.array(group['T_int'])))

            self.t_int.append(np.array(group['T_int']))
            self.grav.append(np.array(group['logg']))

        self.teff_1_rgi = RGI((np.array(self.grav)[:,0], np.array(self.t_int[0])), self.teff_1, method='linear',\
            bounds_error=False, fill_value=None)
        self.teff_07_rgi = RGI((np.array(self.grav)[:,0], np.array(self.t_int[0])), self.teff_07, method='linear',\
                         bounds_error=False, fill_value=None)
        self.t10_1_rgi = RGI((np.array(self.grav)[:,0], np.array(self.t_int[0])), self.t10_1, method='linear',\
                        bounds_error=False, fill_value=None)
        self.t10_07_rgi = RGI((np.array(self.grav)[:,0], np.array(self.t_int[0])), self.t10_07, method='linear',\
                         bounds_error=False, fill_value=None)

        self.t10_rgi = RGI((np.array([0, 4.56]), np.array(self.grav)[:,0], np.array(self.t_int[0])), [self.t10_07, self.t10_1], method='linear',\
                        bounds_error=False, fill_value=None)

        self.teff_rgi = RGI((np.array([0, 4.56]), np.array(self.grav)[:,0], np.array(self.t_int[0])), [self.teff_07, self.teff_1], method='linear',\
            bounds_error=False, fill_value=None)


    def _load_ice_giant_tables(self, flux_axis, col_labels):
        """Load the shared Fortney+2011 Uranus/Neptune table.

        Both ice giants read the SAME data file; they differ only in which
        insolation-flux pair they use — Uranus columns '1.0U'/'1.8U' on flux
        axis [1.0, 1.8], Neptune columns '0.12N'/'1.0N' on [0.12, 1.0]. The
        stack order of the grids follows col_labels, matching flux_axis.
        Builds three 3-D (flux, logg, Tint) RGIs.
        """
        self.data = pd.read_csv(
                    "atmospheres/fortney2011_uranus_neptune.txt",
                    sep='\t',
                    comment="#",
                    na_values=["", "NaN"])      # treat missing entries as real NaNs
        self.data["Gravity"] = (
                    self.data["Gravity"]
                    .ffill()                           # copy the preceding g-value downward
                    .astype(float) * 100               # m s⁻² → cm s⁻²
            ).pipe(np.log10) # log(g) in cm/s²

        self.data.drop('Unnamed: 14', axis=1, inplace=True)

        self.grav_vals = np.sort(self.data["Gravity"].unique())          # 6 gravities
        self.tint_vals = np.sort(self.data["T_int"].unique())            # 9 T_int values (27–217 K)

        # Build a (g, T_int) → value pivot for every column of interest
        twoD = {
            col: self.data.pivot(index="Gravity", columns="T_int", values=col)
                    .reindex(index=self.grav_vals, columns=self.tint_vals)
                    .to_numpy()
            for col in self.data.columns if col not in {"Gravity"}
        }

        g_axis    = self.grav_vals
        tint_axis = self.tint_vals
        lo, hi = col_labels

        T10_grid = np.stack([
                twoD[f"T_10, {lo}"],              # shape (6,9)
                twoD[f"T_10, {hi}"]               # shape (6,9)
            ], axis=0)                            # final shape (2,6,9)

        T1_grid = np.stack([
                twoD[f"T_1, {lo}"],               # shape (6,9)
                twoD[f"T_1, {hi}"]                # shape (6,9)
            ], axis=0)                            # final shape (2,6,9)

        Teff_grid = np.stack([
                twoD[f"T_eff, {lo}"],             # shape (6,9)
                twoD[f"T_eff, {hi}"]              # shape (6,9)
            ], axis=0)

        self.t10_rgi = RGI((flux_axis, g_axis, tint_axis), T10_grid,
                    method="linear", bounds_error=False, fill_value=None)

        self.t1_rgi = RGI((flux_axis, g_axis, tint_axis), T1_grid,
                    method="linear", bounds_error=False, fill_value=None)

        self.teff_rgi = RGI((flux_axis, g_axis, tint_axis), Teff_grid,
                    method="linear", bounds_error=False, fill_value=None)

    def get_teff(self, log_g, tint, flux=1.0):
        if np.isscalar(log_g):
            return self.teff_rgi(np.array([flux, log_g, tint]).T)[0]
        return self.teff_rgi(np.array([flux, log_g, tint]).T)

    def get_t10(self, log_g, tint, flux=1.0):
        if np.isscalar(log_g):
            return self.t10_rgi(np.array([flux, log_g, tint]).T)[0]
        return self.t10_rgi(np.array([np.full_like(log_g, flux), log_g, tint]).T)

    def _tint_root(self, tint, log_g, t10_target, flux):
        """
        Scalar residual for a single (log_g, flux) point.
        """
        return self.get_t10(log_g, tint, flux) - t10_target

    def get_tint(self, log_g, t10, flux=1.0, bracket=(0, 1000.0)):
        """
        Vectorised inversion: returns Tint such that
            T10(log_g, Tint, flux) == t10
        Works for scalars or arbitrary-shape arrays (broadcast rules).
        """
        flux, log_g, t10 = np.broadcast_arrays(flux, log_g, t10)
        out = np.empty_like(t10, dtype=float)

        # iterate over the broadcasted arrays with an nditer
        it = np.nditer([log_g, t10, flux, out],
                       flags=['refs_ok', 'multi_index'],
                       op_flags=[['readonly']]*3 + [['writeonly']])

        for g, t10_target, f, tint_slot in it:
            sol = root_scalar(self._tint_root,
                              args=(float(g), float(t10_target), float(f)),
                              bracket=bracket, method='brenth')
            tint_slot[...] = sol.root   # write into 'out'

        return out if out.size > 1 else out.item()

    def get_tint_teff(self, log_g, t10, flux=1.0):
        tint = self.get_tint(log_g, t10, flux)
        teff = self.get_teff(log_g, tint, flux)
        return tint, teff

    def get_dtintdt10(self, log_g, t10, flux=1.0, dt=0.1):

        #T0 = self.get_tint(log_g, t10, flux)
        T1 = self.get_tint(log_g, t10*(1+dt), flux)
        T2 = self.get_tint(log_g, t10*(1-dt), flux)

        return (T1 - T2)/(2*t10*dt)

class b97_atm:
    """
    Burrows et al. 1997 atmosphere models.

    Direct 2D lookup (logg, T_10) -> T_eff with no inversion needed.
    Loads Burrows data file with 31 gravity values x 501 temperature entries.
    """
    def __init__(self):
        col1, col2 = np.genfromtxt("atmospheres/Burrows_atms/Burrows_data.dat",unpack=True)

        gravity = col2[::502]
        Teffec = []
        T10 = []
        gr = []
        g_length = round(31)
        for i in range(g_length):
            Teffec.append(list(col1[i+1+i*501:502*(i+1)]))
            T10.append(list(col2[i+1+i*501:502*(i+1)]))
            gr.append(list(np.repeat(gravity[i],501)))

        self.log_g_grid = np.array(np.log10(gr))
        self.t10_grid = np.array(T10)
        self.teff_grid = np.array(Teffec)

        self.get_teff_rgi = RGI((self.log_g_grid[:,0], self.t10_grid[0]), self.teff_grid, method='linear',\
                bounds_error=False, fill_value=None)

    def get_teff(self, log_g, t10):
        if np.isscalar(log_g):
            return float(self.get_teff_rgi((log_g, t10)))
        else:
            return self.get_teff_rgi(np.array([log_g, t10]).T)

    def get_tint_teff(self, log_g, t10):
        tint = self.get_teff(log_g, t10)
        teff = self.get_teff(log_g, t10)
        return tint, teff

    def get_dtintdt10(self, log_g, t10, dt=0.05):

        T0 = self.get_teff(log_g, t10)
        T1 = self.get_teff(log_g, t10*(1+dt))
        T2 = self.get_teff(log_g, t10*(1-dt))

        return (T1 - T2)/(2*t10*dt)

class g75_atm:
    """
    Guillot 1995 analytical atmosphere model for Uranus and Neptune.

    Uses an analytical power-law relation between T_1bar, g, and T_eff:
        T_eff = (T_1bar * g^(1/6) / K)^(1/1.244)
        T_int = (T_eff^4 - T_eq^4)^(1/4)
    where K is a planet-specific constant derived from orbital parameters.
    No table loading required.
    """
    def __init__(self, planet):
        self.planet = planet

        if self.planet == 'Uranus':
            self.a = 19.191226393*u.au.to('cm')
            self.A = 0.3 # Uranus albedo
            self.Teq = (0.25*(1 - self.A) * (u.Rsun.to('cm')/self.a)**2 * 5776 ** 4)**(1/4)
            self.K = 1.481

        elif self.planet == 'Neptune':
            self.a = 30.06896348*u.au.to('cm')
            self.A = 0.29 # Neptune albedo
            self.Teq = (0.25*(1 - self.A) * (u.Rsun.to('cm')/self.a)**2 * 5776 ** 4)**(1/4)
            self.K = 1.451

        else:
            raise ValueError('Only Uranus and Neptune are supported for this atm model')

    def get_tint_teff(self, g, T1_bar):
        """Compute T_int and T_eff from surface gravity and T at 1 bar."""
        Teff = (1/self.K * T1_bar * g**(1/6))**(1/1.244)
        T_int = (Teff**4 - self.Teq**4) ** (1/4)

        if np.isnan(T_int):
            T_int = self.Teq

        return T_int, Teff

    def get_dtintdt1(self, g, T1_bar, dt=0.1):
        """dTint/dT_1bar via central finite differences."""
        T_eff_1 = (1/self.K * T1_bar*(1 - dt) * g**(1/6))**(1/1.244)
        T_eff_2 = (1/self.K * T1_bar*(1 + dt) * g**(1/6))**(1/1.244)

        T_int_1 = (T_eff_1**4 - self.Teq**4) ** (1/4)
        T_int_2 = (T_eff_2**4 - self.Teq**4) ** (1/4)

        if np.isnan(T_int_1):
            T_int_1 = self.Teq

        if np.isnan(T_int_2):
            T_int_2 = self.Teq

        return (T_int_2 - T_int_1)/(2*T1_bar*dt)

class f07_atm:
    """
    Fortney et al. 2007 metallicity-dependent atmosphere models.

    Loads pre-computed .npz tables and builds 4D RGI on (metallicity,
    incident_flux, logg, logT_1kbar) -> logT_int. Used primarily for
    sub-Neptune evolution with T_eq-driven irradiation.
    """
    def __init__(self, teq, A=0.3, atm_z=True):
        """
        teq : float or astropy.Quantity (K)
        A   : Bond albedo (0..1)
        atm_z : bool, use metallicity-dependent grid if True
        """
        self.atm_z = bool(atm_z)
        self.teq = float(teq)     # K
        self.A = float(A)

        # load tables
        if self.atm_z:
            self.data = np.load('atmospheres/modelAtmospheres_metallicity_yao_fortney.npz')
        else:
            self.data = np.load('atmospheres/modelAtmospheres_yaotang_forntey.npz')

        self.logT_1kbar = self.data['logT990']
        self.log_g_grid = self.data['logGravity']
        self.incident_flux_grid = self.data['flux']   # grid axis: flux (cgs)
        self.logT_int_grid = self.data['logTint']

        # build RGI -- ordering must match how you call it later:
        # axes = (metallicity, incident_flux, log_g, logT_1kbar)
        # NOTE: get_tint is responsible for clipping inputs to the grid before
        # calling the RGI. ~21% of grid cells contain sentinel logTint=-4054
        # values at unconverged corners, and the table's physical max is only
        # ~3.75 (T_int ~ 5600 K), so silent extrapolation produces nonsense.
        self.metallicity_grid = self.data['metallicity']
        self.logT_int_rgi = RGI(
            (self.metallicity_grid, self.incident_flux_grid, self.log_g_grid, self.logT_1kbar),
            self.logT_int_grid,
            method='linear', bounds_error=False, fill_value=None
        )

        # Physical max of logTint across non-sentinel cells (sentinels are <= -10).
        _phys = self.logT_int_grid[self.logT_int_grid > -10.0]
        self._logTint_phys_max = float(_phys.max()) if _phys.size else 4.0

        # Bounds used by get_tint to clamp inputs into the table.
        self._mh_lo, self._mh_hi = float(self.metallicity_grid.min()), float(self.metallicity_grid.max())
        self._lg_lo, self._lg_hi = float(self.log_g_grid.min()), float(self.log_g_grid.max())
        self._lt_lo, self._lt_hi = float(self.logT_1kbar.min()), float(self.logT_1kbar.max())
        self._oob_warned = False

        # compute stellar flux in cgs (erg / cm^2 / s)
        # absorbed/global-mean flux = 4 sigma Teq^4
        # incident (stellar) flux = absorbed/(1-A) = 4 sigma Teq^4 / (1 - A)
        # use astropy cgs value of sigma_sb to be explicit about units
        self.stellar_flux = 4.0 * const.sigma_sb * (self.teq ** 4) / (1.0 - self.A)

    def get_tint(self, log_g, logT_1kbar_, mh_):
        """
        log_g : scalar or array-like (same shape as logT_1kbar_ and mh_). Should match grid units.
        logT_1kbar_ : scalar or array-like (log T at 1kbar; same shape)
        mh_ : scalar or array-like (metallicity axis values; same shape)
        Returns: Tint in K (scalar if scalar inputs, array if array inputs)

        Inputs are clipped to the table grid bounds to avoid silent linear
        extrapolation of an RGI built with `bounds_error=False, fill_value=None`.
        Hot/young or strongly-irradiated planets routinely push logT_1kbar above
        the table's max of 4.0 (T = 1e4 K), and the unclamped RGI then returns
        unphysical T_int (e.g. >1e4 K), which blows up the surface BC Jacobian
        in transport.py via dL/dT_int ~ T_int^3.
        """
        mh_c = np.clip(mh_, self._mh_lo, self._mh_hi)
        lg_c = np.clip(log_g, self._lg_lo, self._lg_hi)
        lt_c = np.clip(logT_1kbar_, self._lt_lo, self._lt_hi)

        if not self._oob_warned:
            if (np.any(np.asarray(mh_) != mh_c) or
                np.any(np.asarray(log_g) != lg_c) or
                np.any(np.asarray(logT_1kbar_) != lt_c)):
                # Use the ORCHARD logger ('APPLE') so the message survives the
                # blanket warnings.filterwarnings("ignore") installed by parts
                # of the eos submodule. Logger goes to stderr + log file.
                logging.getLogger('APPLE').warning(
                    "f07_atm: input clipped to table grid "
                    "(metallicity in [%s, %s], log_g in [%s, %s], "
                    "logT_1kbar in [%s, %s]). T_int from f07 may be at the "
                    "edge of validity; consider bc_atm='gray'/'ideal_gray' "
                    "or a cooler S_ini.",
                    self._mh_lo, self._mh_hi,
                    self._lg_lo, self._lg_hi,
                    self._lt_lo, self._lt_hi,
                )
                self._oob_warned = True

        # quick scalar path (call RGI with a tuple)
        if np.isscalar(log_g) and np.isscalar(logT_1kbar_) and np.isscalar(mh_):
            val = self.logT_int_rgi((float(mh_c), float(self.stellar_flux), float(lg_c), float(lt_c)))
            val = min(float(val), self._logTint_phys_max)
            return float(10.0 ** val)

        # vectorized path -- broadcast all inputs to a common shape
        mh_a, flux_a, lg_a, lt_a = np.broadcast_arrays(mh_c, np.full_like(np.atleast_1d(mh_c), self.stellar_flux),
                                                       lg_c, lt_c)
        # flatten and stack as (N, 4) rows in the same axis order used by RGI
        pts = np.column_stack((mh_a.ravel(), flux_a.ravel(), lg_a.ravel(), lt_a.ravel()))
        out_logTint = np.minimum(self.logT_int_rgi(pts), self._logTint_phys_max)
        out_Tint = (10.0 ** np.array(out_logTint)).astype(float)
        return out_Tint.reshape(mh_a.shape)

    def get_tint_teff(self, log_g, logT_1kbar_, mh_):

        tint = self.get_tint(log_g, logT_1kbar_, mh_)
        teff = (tint ** 4 + self.teq **4) ** 0.25
        return tint, teff

    def get_dtintdt1000(self, log_g, logT_1kbar_, mh_, dt=0.1):

        T_1000 = 10 ** logT_1kbar_
        T_1000_1 = T_1000 * (1 - dt)
        T_1000_2 = T_1000 * (1 + dt)

        T_int_1 = self.get_tint(log_g, np.log10(T_1000_1), mh_)
        T_int_2 = self.get_tint(log_g, np.log10(T_1000_2), mh_)

        return (T_int_2 - T_int_1)/(T_1000_2 -T_1000_1)

class bare_atm:
    """
    Bare (airless / vanishingly thin) boundary condition.

    Convention matches your evolution.py:
      L_int = 4*pi*R^2*sigma*T_int^4

    We take:
      T_eff = T_surf
      T_int^4 = max(T_eff^4 - T_eq^4, 0)
    """

    def __init__(self, T_eq):
        self.Teq = float(T_eq)

    def get_intrinsic_flux(self, T_surf):
        """
        Intrinsic emergent flux (per unit area) in cgs:
            F_int = sigma * max(T_surf^4 - T_eq^4, 0)
        """
        T = np.asarray(T_surf, dtype=float)
        x = T**4 - self.Teq**4
        F_int = np.where(x > 0.0, const.sigma_sb * x, 0.0)
        return F_int.item() if F_int.size == 1 else F_int

    def get_tint_from_intrinsic_flux(self, F_int):
        """
        Convert intrinsic flux (cgs) to Tint via:
            F_int = sigma * Tint^4
        """
        F = np.asarray(F_int, dtype=float)
        Tint = np.zeros_like(F, dtype=float)
        mask = F > 0.0
        if np.any(mask):
            Tint[mask] = (F[mask] / const.sigma_sb) ** 0.25
        return Tint.item() if Tint.size == 1 else Tint

    def get_tint_teff(self, T_surf):
        T = np.asarray(T_surf, dtype=float)
        Teff = T
        F_int = np.asarray(self.get_intrinsic_flux(Teff), dtype=float)
        Tint = np.asarray(self.get_tint_from_intrinsic_flux(F_int), dtype=float)

        return (Tint.item(), Teff.item()) if Tint.size == 1 else (Tint, Teff)

class rock_gray_atm:
    """
    Semi-gray radiative atmosphere for rocky planets.

    Eddington relation T^4 = T_eq^4 + (3/4) T_int^4 (tau + 2/3) evaluated
    at the photosphere, tau = 2/3, which is placed at the top model cell:
        T_int^4 = max(T_surf^4 - T_eq^4, 0)
    kappa_ir and P_match are accepted for interface compatibility with
    ideal_gray_atm but are not used. T_int is zero whenever T_surf <= T_eq,
    so an envelope can never cool below S(P_top, T_eq); this BC is meant
    for cool planets, not strongly irradiated H/He envelopes (use f07).

    Inputs:
      - T_surf: temperature at the top model cell [K] (the rock surface,
                or the 1-bar level of a thin envelope)
      - g:      surface gravity [cm/s^2] (unused)

    Outputs:
      - T_int: intrinsic temperature used in L_int = 4*pi*R^2*sigma*T_int^4
      - T_eff: effective temperature including irradiation, (T_int^4 + T_eq^4)^(1/4)
    """

    def __init__(self, T_eq, kappa_ir=1e-3, P_match=1e6):
        self.Teq = float(T_eq)
        self.kappa_ir = float(kappa_ir)  # cm^2 / g
        self.P_match = float(P_match)    # dyn / cm^2
        if self.kappa_ir <= 0.0:
            raise ValueError("rock_gray_atm requires kappa_ir > 0.")
        if self.P_match <= 0.0:
            raise ValueError("rock_gray_atm requires P_match > 0.")

    def get_tint_teff(self, T_surf, g):
        T_arr = np.asarray(T_surf, dtype=float)
        intrinsic_term = np.maximum(T_arr**4 - self.Teq**4, 0.0)
        Tint = intrinsic_term ** 0.25
        Teff = (Tint**4 + self.Teq**4) ** 0.25

        if Tint.size == 1:
            return Tint.item(), Teff.item()
        return Tint, Teff

class ideal_gray_atm:
    """
    Ideal-gas dry-adiabat + gray photosphere boundary condition for rocky planets.

    Assumptions:
      - Matching temperature T_surf is at pressure P_match.
      - Atmosphere between P_match and photosphere follows a dry adiabat:
            T(P) = T_match * (P / P_match)^nabla_ad
        with nabla_ad = R_specific / c_p and R_specific = k_B / (mu * m_u).
      - Photosphere pressure in a gray atmosphere:
            P_ph = (2/3) * g / kappa_ir
      - Intrinsic flux emerges from the photosphere:
            F_int = sigma * max(T_ph^4 - T_eq^4, 0)
    """

    def __init__(self, T_eq, kappa_ir=1e-3, P_match=1e6, mu=28.0, cp=1.0e7):
        self.Teq = float(T_eq)
        self.kappa_ir = float(kappa_ir)  # cm^2 / g
        self.P_match = float(P_match)    # dyn / cm^2
        self.mu = float(mu)              # mean molecular weight in amu
        self.cp = float(cp)              # erg / (g K)

        if self.kappa_ir <= 0.0:
            raise ValueError("ideal_gray_atm requires kappa_ir > 0.")
        if self.P_match <= 0.0:
            raise ValueError("ideal_gray_atm requires P_match > 0.")
        if self.mu <= 0.0:
            raise ValueError("ideal_gray_atm requires mu > 0.")
        if self.cp <= 0.0:
            raise ValueError("ideal_gray_atm requires cp > 0.")

        self.r_specific = const.k / (self.mu * const.amu)
        if self.cp <= self.r_specific:
            raise ValueError("ideal_gray_atm requires cp > R_specific for a physical dry adiabat.")
        self.nabla_ad = self.r_specific / self.cp

    def get_photosphere_pressure(self, g):
        g_arr = np.asarray(g, dtype=float)
        p_ph = (2.0 / 3.0) * np.maximum(g_arr, 1e-30) / self.kappa_ir
        return p_ph.item() if p_ph.size == 1 else p_ph

    def get_t_photosphere(self, T_surf, g):
        T_arr = np.asarray(T_surf, dtype=float)
        g_arr = np.asarray(g, dtype=float)
        T_arr, g_arr = np.broadcast_arrays(T_arr, g_arr)

        p_ph = np.asarray(self.get_photosphere_pressure(g_arr), dtype=float)
        alpha = np.maximum(p_ph / self.P_match, 1e-30) ** self.nabla_ad
        T_ph = T_arr * alpha
        return T_ph.item() if T_ph.size == 1 else T_ph

    def get_intrinsic_flux(self, T_surf, g):
        T_ph = np.asarray(self.get_t_photosphere(T_surf, g), dtype=float)
        x = T_ph**4 - self.Teq**4
        F_int = np.where(x > 0.0, const.sigma_sb * x, 0.0)
        return F_int.item() if F_int.size == 1 else F_int

    def get_dintrinsic_flux_dtsurf(self, T_surf, g):
        T_arr = np.asarray(T_surf, dtype=float)
        g_arr = np.asarray(g, dtype=float)
        T_arr, g_arr = np.broadcast_arrays(T_arr, g_arr)

        p_ph = np.asarray(self.get_photosphere_pressure(g_arr), dtype=float)
        alpha = np.maximum(p_ph / self.P_match, 1e-30) ** self.nabla_ad
        T_ph = T_arr * alpha

        out = np.zeros_like(T_arr, dtype=float)
        mask = T_ph > self.Teq
        if np.any(mask):
            out[mask] = 4.0 * const.sigma_sb * (alpha[mask] ** 4) * T_arr[mask] ** 3

        return out.item() if out.size == 1 else out

    def get_tint_teff(self, T_surf, g):
        F_int = np.asarray(self.get_intrinsic_flux(T_surf, g), dtype=float)
        Tint = np.zeros_like(F_int, dtype=float)
        mask = F_int > 0.0
        if np.any(mask):
            Tint[mask] = (F_int[mask] / const.sigma_sb) ** 0.25
        Teff = (Tint**4 + self.Teq**4) ** 0.25
        if Tint.size == 1:
            return Tint.item(), Teff.item()
        return Tint, Teff


def tc26_interp_from_bc(bc):
    """[boundary_condition] tc26_interp (bc_atm = tc26 only): the interpolant between the sheet nodes, linear
    (default, bit-identical), pchip or cubic; chen_atm validates it."""
    return bc.get('tc26_interp', 'linear').split('#')[0].strip().lower()


def tc26_axes_from_bc(bc):
    """[boundary_condition] tc26_tint_axis (linear | log) and tc26_z_axis (mass | log), bc_atm = tc26 only: the
    coordinates the interpolant works in along T_int and Z (defaults = linear T_int and the Z mass fraction, the axes
    the loader always used); chen_atm validates them.  Returned as create_atm keyword arguments."""
    return dict(tc26_tint_axis=bc.get('tc26_tint_axis', 'linear').split('#')[0].strip().lower(),
                tc26_z_axis=bc.get('tc26_z_axis', 'mass').split('#')[0].strip().lower())


def tc26_hull_warn_from_bc(bc):
    """[boundary_condition] tc26_hull_warn (bc_atm = tc26 only, default False): a one-time message per axis and side
    when an accepted boundary evaluation leaves the sheet nodes.  Prints only; every value is unchanged."""
    return bc.getboolean('tc26_hull_warn', fallback=False)


def tc26_sheet_dir_from_bc(bc):
    """The tc26 sheet folder selected by a [boundary_condition] section (any mapping with ConfigParser's get /
    getboolean): tc26_sheet_dir (default the 2026-10-28 family); tc26_albedo_calibrated = True gives a family with the
    NH3 cloud calibrated to Jupiter's Bond albedo and absorbed power, chosen by tc26_albedo_recipe: thick (default)
    tc26_albedo_sheet_dir (tc26xa, 3 micron particles, FACCL0 0.005, atmospheres/tc26_build/tc26xa_albedo.py), thin
    tc26_albedo_thin_sheet_dir (tc26xb, 1 micron particles, FACCL0 0.0013, tc26xb_thin.py, within 3 K of Galileo's
    1-bar temperature where tc26xa is 12.6 K warmer).  With tc26_extra_clouds = True as well, the family's extra-cloud
    members: tc26_cloud_sheet_dir (tc26xc, tc26xa plus water, forsterite and iron clouds, tc26xc_clouds.py) or
    tc26_cloud_thin_sheet_dir (tc26xbc, the same clouds on tc26xb, tc26xbc_clouds.py).  tc26_extra_clouds without the
    calibration raises: the extra-cloud members exist only on a calibrated base; so does tc26_albedo_recipe = thin
    without it.  Both False (and the recipe thick) reproduce the previous default."""
    sheet_dir = bc.get('tc26_sheet_dir', 'atmospheres/Jupiter_boundary')
    cal = bc.getboolean('tc26_albedo_calibrated', fallback=False)
    xcl = bc.getboolean('tc26_extra_clouds', fallback=False)
    if xcl and not cal:
        raise ValueError("[boundary_condition] tc26_extra_clouds = True needs tc26_albedo_calibrated = True: "
                         "the extra-cloud members (tc26xc, tc26xbc) are built on a calibrated NH3 cloud")
    recipe = bc.get('tc26_albedo_recipe', 'thick').split('#')[0].strip().lower()
    # the recipe is checked whatever the calibration (2026-11-07 audit: a misspelled recipe was ignored without it)
    if recipe not in ('thick', 'thin'):
        raise ValueError(f"[boundary_condition] tc26_albedo_recipe = {recipe!r}: thick (tc26xa, 3 micron, FACCL0 0.005) "
                         "or thin (tc26xb, 1 micron, FACCL0 0.0013)")
    if not cal:
        if recipe == 'thin':
            # a thin recipe asked for without the calibration would silently read the uncalibrated sheets
            raise ValueError("[boundary_condition] tc26_albedo_recipe = thin needs tc26_albedo_calibrated = True")
        return sheet_dir
    if recipe == 'thin':
        if xcl:
            return bc.get('tc26_cloud_thin_sheet_dir', 'atmospheres/Jupiter_boundary/tc26xbc')
        return bc.get('tc26_albedo_thin_sheet_dir', 'atmospheres/Jupiter_boundary/tc26xb')
    if xcl:
        return bc.get('tc26_cloud_sheet_dir', 'atmospheres/Jupiter_boundary/tc26xc')
    return bc.get('tc26_albedo_sheet_dir', 'atmospheres/Jupiter_boundary/tc26xa')


def create_atm(BC_atm, planet, *, cloud, irradiation, T_eq, bond_albedo,
               rock_gray_kappa_ir, rock_gray_p_match,
               s_convert=False, eos_table_dir='atmospheres/coolTLusty_eos', tc26_sheet_dir=None,
               tc26_interp='linear', tc26_tint_axis='linear', tc26_z_axis='mass', tc26_hull_warn=False):
    """Construct the atmosphere boundary-condition object for `BC_atm`.

    Single factory shared by evolution.py and transport.py, replacing the
    twin 10-branch instantiation ladders those modules used to carry. Only
    the object for the selected BC is constructed (table loading happens in
    the class __init__, so building all ten would be wasteful). Branch order
    mirrors the historical ladders; an unknown BC_atm raises the same
    exception text the evaluation dispatch has always used.
    """
    if BC_atm in ('c23', 'c26'):
        if s_convert:
            raise ValueError("atm_s_convert = True is implemented here for bc_atm = tc26 only (aflepb-tc26 port)")
        return chen_atm(planet, bc_table=BC_atm, cloud=cloud, irradiation=irradiation)
    elif BC_atm == 'tc26':
        return tc26_atm(planet, bc_table=BC_atm, cloud=cloud, irradiation=irradiation,
                        s_convert=s_convert, eos_table_dir=eos_table_dir, tc26_sheet_dir=tc26_sheet_dir,
                        tc26_interp=tc26_interp, tc26_tint_axis=tc26_tint_axis, tc26_z_axis=tc26_z_axis,
                        tc26_hull_warn=tc26_hull_warn)
    elif BC_atm == 'm21':
        return m21_atm()
    elif BC_atm == 'p20':
        return p20_atm()
    elif BC_atm == 'b97':
        return b97_atm()
    elif BC_atm == 'f11':
        return f11_atm(planet)
    elif BC_atm == 'g75':
        return g75_atm(planet)
    elif BC_atm == 'f07':
        return f07_atm(teq=T_eq, A=bond_albedo)
    elif BC_atm == 'gray':
        return rock_gray_atm(T_eq=T_eq, kappa_ir=rock_gray_kappa_ir,
                             P_match=rock_gray_p_match)
    elif BC_atm == 'ideal_gray':
        return ideal_gray_atm(T_eq=T_eq, kappa_ir=rock_gray_kappa_ir,
                              P_match=rock_gray_p_match)
    elif BC_atm == 'bare':
        return bare_atm(T_eq=T_eq)
    raise Exception('Atmospheric boundary condition name error.')