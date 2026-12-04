"""coolTLUSTY equation-of-state tables (``ptab`` / ``stab``) evaluated the way the atmosphere code
evaluates them, so ORCHARD can express an interior state in the entropy convention of the boundary
sheets that were built with those tables.

Background (audit of 2026-10-26, ``jupiter_static/results/checkpoint_2026-10-26_bc_entropy_audit.md``):
the c23 Jupiter / Saturn boundary sheets carry the entropy that coolTLUSTY's own EOS table assigns to
the bottom of each atmosphere model, i.e. the H-He entropy at the sheet's helium fraction (Chen et al.
2023 used Yixian Chen's CMS tables at Y = 0.25 / 0.15 / 0.05, pure H-He).  ORCHARD passes the mean of
its H-He-Z mixture entropy over the match window, a different function of the same (P, T) state: at
3-4x solar it sits 0.3-0.5 k_B/baryon below the sheet's own label, so the sheet returns the T_int of a
colder atmosphere than the one sitting on the interior.  With ``atm_s_convert = True`` ORCHARD
evaluates the sheet's own table at the window's (P, T) instead and passes that.

File format (header ``YHEA INDEX R1 R2 T1 T2 T12 T22``, then INDEX rows of 100 values, FORMAT(10F8.5)):
row i (0-based) sits at log10 rho = R1 + i (R2 - R1) / (INDEX - 1); within row i the 100 columns run
over log10 T from alpha_i to alpha_i + beta_i in steps of beta_i / 99, with alpha and beta linear in
log rho between (T1, T2) at R1 and (T12, T22) at R2.  ``stab`` holds log10 S with S in units of
RCON = 8.31434e7 erg/g/K (k_B per amu; Yixian's files are measured to be per m_H, 0.78 % higher), and
``ptab`` holds log10 P [dyn/cm^2].  The six-point bivariate quadratic of LOOKSC
(``c102.jwst.contrast.f`` 9397-9457; ``cooltpy/equation_of_state.py:_looksc``) is reproduced here.
"""
import numpy as np


class CoolTlustyEOS:
    """P(rho, T) and S(rho, T) from one ``ptab`` / ``stab`` pair, plus the inversions ORCHARD needs."""

    def __init__(self, stab_path, ptab_path):
        self.stab_path, self.ptab_path = stab_path, ptab_path
        self.stab = self._read_tab(stab_path)
        self.ptab = self._read_tab(ptab_path)
        for key in ("index", "r1", "r2", "t1", "t2", "t12", "t22"):
            if not np.isclose(self.stab[key], self.ptab[key]):
                raise ValueError(f"stab / ptab grids differ in {key}: {stab_path} vs {ptab_path}")
        self.y_he = self.stab["yhea"]

    # ------------------------------------------------------------------ I/O
    @staticmethod
    def _read_tab(path):
        with open(path) as fh:
            head = fh.readline().split()
            yhea, index, r1, r2, t1, t2, t12, t22 = (float(x) for x in head[:8])
            vals = []
            for line in fh:
                line = line.rstrip("\n")
                # fixed-width F8.5 fields; adjacent fields can run together, so never split on blanks
                for i in range(0, len(line), 8):
                    s = line[i:i + 8].strip()
                    if s:
                        vals.append(float(s))
        index = int(index)
        if len(vals) != index * 100:
            raise ValueError(f"{path}: expected {index * 100} values, read {len(vals)}")
        return dict(yhea=yhea, index=index, r1=r1, r2=r2, t1=t1, t2=t2, t12=t12, t22=t22,
                    tab=np.array(vals, dtype=float).reshape(index, 100))

    # --------------------------------------------------------------- lookup
    def _cell(self, lgrho, lgt):
        """Row / column offsets of LOOKSC for arrays of (log10 rho, log10 T); True where on the table."""
        tb = self.stab
        r1, r2, t1, t2, t12, t22, n = tb["r1"], tb["r2"], tb["t1"], tb["t2"], tb["t12"], tb["t22"], tb["index"]
        rl = np.asarray(lgrho, dtype=float)
        alpha = t1 + (rl - r1) / (r2 - r1) * (t12 - t1)
        beta = (t2 - t1) + ((t22 - t12) - (t2 - t1)) * (rl - r1) / (r2 - r1)
        ql = (np.asarray(lgt, dtype=float) - alpha) / beta
        delta = (rl - r1) / (r2 - r1) * float(n - 1)
        jr = 1 + np.floor(delta).astype(int)          # IDINT truncates toward zero; delta >= 0 on the table
        jq = 1 + np.floor(99.0 * ql).astype(int)
        on = (jr >= 2) & (jr <= n - 1) & (jq >= 2) & (jq <= 99)
        return jr, jq, delta, 99.0 * ql, on

    def _interp(self, tab, lgrho, lgt):
        jr, jq, delta, qq, on = self._cell(lgrho, lgt)
        if not np.all(on):
            bad = np.where(~on)[0][:5]
            raise ValueError("coolTLusty EOS lookup off the table at log rho = "
                             f"{np.asarray(lgrho, dtype=float)[bad]}, log T = {np.asarray(lgt, dtype=float)[bad]} "
                             f"(table {self.stab_path}: log rho {self.stab['r1']}..{self.stab['r2']})")
        p = delta - (jr - 1)
        q = qq - (jq - 1)
        i, k = jr - 1, jq - 1
        a = 0.5 * q * (q - 1.0)
        b = 0.5 * p * (p - 1.0)
        c = 1.0 + p * q - p * p - q * q
        d = 0.5 * p * (p - 2.0 * q + 1.0)
        e = 0.5 * q * (q - 2.0 * p + 1.0)
        g = p * q
        return (a * tab[i, k - 1] + b * tab[i - 1, k] + c * tab[i, k]
                + d * tab[i + 1, k] + e * tab[i, k + 1] + g * tab[i + 1, k + 1])

    def logp_rhot(self, lgrho, lgt):
        """log10 P [dyn/cm^2] at (log10 rho, log10 T)."""
        return self._interp(self.ptab["tab"], np.atleast_1d(lgrho), np.atleast_1d(lgt))

    def logs_rhot(self, lgrho, lgt):
        """log10 S (table units) at (log10 rho, log10 T)."""
        return self._interp(self.stab["tab"], np.atleast_1d(lgrho), np.atleast_1d(lgt))

    # ----------------------------------------------------------- inversions
    def logrho_pt(self, lgp, lgt, n_iter=60):
        """log10 rho at (log10 P, log10 T) by bisection on the table's own P(rho, T) along each row ladder.

        The bracket is the table's rho range at the given T, narrowed to the rows where (rho, T) is on
        the table; P is monotonic in rho along an isotherm, so the bisection is unconditionally safe."""
        lgp = np.atleast_1d(np.asarray(lgp, dtype=float))
        lgt = np.atleast_1d(np.asarray(lgt, dtype=float))
        tb = self.stab
        r1, r2, n = tb["r1"], tb["r2"], tb["index"]
        # rows 2 .. n-1 (1-based) are usable: keep one row of margin at both ends.  Along an isotherm
        # the on-table set is contiguous from the low-density end (the T ladder's lower edge alpha
        # rises with rho), so the usable bracket is [lo, largest on-table rho].
        # bracket at the middle of the first and last usable rows (1.5 and n - 2.5 intervals), not on the
        # row nodes themselves, where round-off in delta = (lo - r1)/(r2 - r1) (n - 1) can land one row low
        lo = np.full(lgp.shape, r1 + 1.5 * (r2 - r1) / (n - 1))
        hi = np.full(lgp.shape, r1 + (n - 2.5) * (r2 - r1) / (n - 1))
        _, _, _, _, on_lo = self._cell(lo, lgt)
        if not np.all(on_lo):
            # The isotherm is off the table at the low-density end: the T ladder there (t1 .. t2) is
            # narrower than at high density (t12 .. t22), so a hot isotherm enters the table only above
            # some density (the ORCHARD tables span 50-3000 K at log rho -15 and 100-9000 K at 0; Yixian's
            # 126 K-100 kK and 1-10 MK never trip this).  Scan up in density for the first on-table
            # point, then converge to the isotherm's lower edge, which becomes the bracket's low end.
            need = ~on_lo
            prev = lo.copy()
            found = np.full(lgp.shape, np.nan)
            below = np.full(lgp.shape, np.nan)
            for f in np.linspace(0.0, 1.0, 65)[1:]:
                cand = lo + f * (hi - lo)
                _, _, _, _, on = self._cell(cand, lgt)
                hit = need & on & np.isnan(found)
                found = np.where(hit, cand, found)
                below = np.where(hit, prev, below)
                prev = cand
            if np.any(need & np.isnan(found)):
                bad = np.where(need & np.isnan(found))[0][:5]
                raise ValueError(f"coolTLusty EOS: log T = {lgt[bad]} is outside the table's T ladder at every "
                                 f"density (table {self.stab_path})")
            a, b = np.where(need, below, lo), np.where(need, found, lo)      # a off the table, b on it
            for _ in range(60):
                mid = 0.5 * (a + b)
                _, _, _, _, m_on = self._cell(mid, lgt)
                b = np.where(need & m_on, mid, b)
                a = np.where(need & ~m_on, mid, a)
            lo = np.where(need, b, lo)
        _, _, _, _, on_hi = self._cell(hi, lgt)
        if not np.all(on_hi):
            # edge search: a stays on the table, b off it; converge to the upper edge of the isotherm
            a, b = lo.copy(), hi.copy()
            for _ in range(60):
                mid = 0.5 * (a + b)
                _, _, _, _, m_on = self._cell(mid, lgt)
                a = np.where(m_on, mid, a)
                b = np.where(m_on, b, mid)
            hi = np.where(on_hi, hi, a)
        p_lo, p_hi = self.logp_rhot(lo, lgt), self.logp_rhot(hi, lgt)
        if np.any(lgp < p_lo) or np.any(lgp > p_hi):
            bad = np.where((lgp < p_lo) | (lgp > p_hi))[0][:5]
            raise ValueError("coolTLusty EOS: requested P outside the table's rho range at this T: "
                             f"log P = {lgp[bad]}, log T = {lgt[bad]}, table log P range {p_lo[bad]}..{p_hi[bad]}")
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            below = self.logp_rhot(mid, lgt) < lgp
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def s_pt(self, lgp, lgt):
        """S at (log10 P, log10 T) in the table's own units (k_B per amu nominally; see module docstring)."""
        lgp = np.atleast_1d(np.asarray(lgp, dtype=float))
        lgt = np.atleast_1d(np.asarray(lgt, dtype=float))
        return 10.0 ** self.logs_rhot(self.logrho_pt(lgp, lgt), lgt)

    def dsdlnt_pt(self, lgp, lgt, dlgt=0.005):
        """(dS / d ln T) at fixed P, centred finite difference of s_pt in log10 T."""
        lgp = np.atleast_1d(np.asarray(lgp, dtype=float))
        lgt = np.atleast_1d(np.asarray(lgt, dtype=float))
        return (self.s_pt(lgp, lgt + dlgt) - self.s_pt(lgp, lgt - dlgt)) / (2.0 * dlgt * np.log(10.0))
