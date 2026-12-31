"""Exact Monolithic MILP Solver using SciPy HiGHS (scipy.optimize.milp).

Zero imports from rom_mpc_v5_clean.
Jointly optimizes discrete AHU ON/OFF, one-hot SAT/recirc modes, VAV airflow +
MIN_DAMPER, VAV reheat, HWS tank temperature + boiler + pump, and exact
comfort + energy + carbon regret over a receding horizon.
"""
from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .thermal import StandaloneThermalROM

RA = 1.2 * 1006.0
TD = 308.15
COP = 3.5
FAN_EFF = 0.9
FULL_FLOW = 2.0 * np.sqrt(200.0 / 2000.0)  # 0.6324555 m3/s
LEAST_FLOW = 0.1 * FULL_FLOW               # 0.06324555 m3/s
FMAX_VAV = 2.0
FMAX_AHU = 20.0
KV = 4180e3 * 0.108 / 3600.0
UMAX = KV * np.sqrt(20.0) * 0.99
C_TANK = 4180.0 * 1000.0 * 1.5             # 6.27e6 J/K
TANK_LOSS_UA = 6.25                        # W/K
TANK_AMB = 293.15
Q_BURNER_EX = C_TANK * (0.5 / 60.0)        # 52,250 W above draw+loss (0.5 K/min)
COLD = 294.0
HOT = 297.0
COMFORT_SLOPE = 0.12                       # 0.6 / 5.0 K

# Compact 24-block 24h schedule: 3x1 (15m) + 5x3 (1.25h) + 6x6 (3h) + 6x12 (6h) + 4x36 (12h) = 288 steps
DEFAULT_BLOCKS = [1] * 3 + [3] * 5 + [6] * 6 + [12] * 6 + [36] * 4

# Exact simulator electricity & carbon tables
CARBON_HR = np.array([
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
]) / 1e6
WEEKDAY_HR = np.array([16.0] * 6 + [18.0] * 6 + [20.0] * 7 + [16.0] * 5) / 1e5
WEEKEND_HR = 16e-5
GAS_CARBON = 53.12 / 293.07107 / 1000.0


def exact_reward_weights(
    hour_utc: np.ndarray, is_work_utc: np.ndarray, gas_price_arr: np.ndarray, na: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-step reward loss per Watt of electricity (wE) and gas (wG)."""
    h = np.asarray(hour_utc, dtype=np.int64) % 24
    pe = np.where(is_work_utc, WEEKDAY_HR[h], WEEKEND_HR)
    pg = np.asarray(gas_price_arr, dtype=np.float64) / 293.07107 / 1000.0
    ce = CARBON_HR[h]
    f_e = 0.2 / (pe * 80e3 * na + pg * 205e3 * na)
    f_c = 0.2 / (ce * 80e3 * na + GAS_CARBON * 205e3 * na)
    return f_e * pe + f_c * ce, f_e * pg + f_c * GAS_CARBON


class MonolithicMILPSolver:
    """Receding-horizon monolithic MILP solver for joint AHU + VAV + HWS optimization."""

    def __init__(
        self,
        rom: StandaloneThermalROM,
        ahu_zones: list[np.ndarray],
        mode_regime: str = "heat",  # "heat" (K=1 passive) or "cool" (K=4 one-hot SAT)
        blocks: list[int] | None = None,
        mip_rel_gap: float = 0.005,
        time_limit: float = 1.5,
        max_modes: int = 24,
    ) -> None:
        self.rom = rom
        self.nz = rom.nz
        self.ahu_zones = ahu_zones
        self.na = len(ahu_zones)
        self.z_to_ahu = np.zeros(self.nz, dtype=np.int64)
        for h, zs in enumerate(ahu_zones):
            self.z_to_ahu[zs] = h
        self.mode_regime = mode_regime
        self.blocks = list(blocks) if blocks is not None else list(DEFAULT_BLOCKS)
        self.B = len(self.blocks)
        self.mip_rel_gap = mip_rel_gap
        self.time_limit = time_limit

        # Real modal decomposition + balanced truncation to max_modes for ultra-fast HiGHS solves
        eigvals, eigvecs = np.linalg.eig(rom.A_d)
        lam_all = eigvals.real
        P = eigvecs.real
        P_inv = np.linalg.inv(P)
        C_all = rom.C_z @ P          # (nz, nx_full)
        Bq_all = P_inv @ rom.B_q     # (nx_full, nz)
        Bo_all = P_inv @ rom.B_o     # (nx_full,)

        # Rank modes by output-input DC gain importance (preserving slow & high-gain modes)
        dc_fac = 1.0 / np.maximum(1.0 - lam_all, 1e-3)
        imp = np.linalg.norm(C_all, axis=0) * (
            np.linalg.norm(Bq_all, axis=1) * 1e4 + np.abs(Bo_all) * 20.0
        ) * dc_fac
        m_keep = min(max_modes, len(lam_all))
        keep = np.argsort(imp)[::-1][:m_keep]
        drop = np.setdiff1d(np.arange(len(lam_all)), keep)

        self.nm = m_keep
        self.lam = lam_all[keep]
        self.P_inv_k = P_inv[keep]
        self.C_m = C_all[:, keep]
        self.Bq_m = Bq_all[keep]
        self.Bo_m = Bo_all[keep]

        # Exact static residual feedthrough for truncated fast modes:
        # z_drop ~ (1 - lam_drop)^{-1} (Bq_drop q + Bo_drop T_out)
        if len(drop) > 0:
            inv_d = 1.0 / np.maximum(1.0 - lam_all[drop], 1e-3)
            self.D_q = C_all[:, drop] @ (inv_d[:, None] * Bq_all[drop])  # (nz, nz)
            self.D_o = C_all[:, drop] @ (inv_d * Bo_all[drop])           # (nz,)
        else:
            self.D_q = np.zeros((self.nz, self.nz))
            self.D_o = np.zeros(self.nz)

        # Precompute modal block factors
        self._modal_blk: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for L in set(self.blocks):
            lam_L = self.lam ** L
            geo_L = np.where(np.abs(1.0 - self.lam) > 1e-9, (1.0 - lam_L) / (1.0 - self.lam), float(L))
            self._modal_blk[L] = (lam_L, geo_L[:, None] * self.Bq_m, geo_L * self.Bo_m)

        # One-hot SAT modes
        if mode_regime == "heat":
            self.K = 1
            self.sat_grid = np.array([305.0])
            self.rec_grid = np.array([0.7])
        else:
            self.K = 3  # K=3 compact exact cooling modes: 285K (max cool), 290K (mid), 305K (passive/econ)
            self.sat_grid = np.array([285.0, 290.0, 305.0])
            self.rec_grid = np.array([0.7, 0.7, 0.7])

        self.T_ref_prev: np.ndarray | None = None
        self.Tw_ref_prev: np.ndarray | None = None

    def solve(
        self,
        x0: np.ndarray,
        Tw0: float,
        T_out_steps: np.ndarray,
        N_occ_steps: np.ndarray,
        office_steps: np.ndarray,
        wE_steps: np.ndarray,
        wG_steps: np.ndarray,
        bias_z: np.ndarray | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        B, nz, na, nm, K = self.B, self.nz, self.na, self.nm, self.K
        blks = np.asarray(self.blocks, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(blks[:-1])])
        ends = np.cumsum(blks)
        bias = np.zeros(nz) if bias_z is None else np.asarray(bias_z, dtype=np.float64)

        T_out_b = np.array([T_out_steps[s:e].mean() for s, e in zip(starts, ends)])
        wE_b = np.array([wE_steps[s:e].mean() for s, e in zip(starts, ends)])
        wG_b = np.array([wG_steps[s:e].mean() for s, e in zip(starts, ends)])
        q_int_b = np.zeros((B, nz), dtype=np.float64)
        w_comf_b = np.zeros((B, nz), dtype=np.float64)
        for bi, (s, e) in enumerate(zip(starts, ends)):
            occ_slice = N_occ_steps[s:e]
            off_slice = office_steps[s:e]
            q_int_b[bi] = (
                10.0 * self.rom.zone_areas * np.where(off_slice, 1.0, 0.2).mean()
                + 70.0 * occ_slice.mean(axis=0)
            )
            ntot = occ_slice.sum(axis=1)
            occ_m = ntot > 0
            if occ_m.any():
                w_comf_b[bi] = COMFORT_SLOPE * (occ_slice[occ_m] / ntot[occ_m, None]).sum(axis=0)

        T0_z = self.rom.C_z @ x0 + bias
        if self.T_ref_prev is not None and self.T_ref_prev.shape == (B, nz):
            T_ref = np.clip(self.T_ref_prev, 290.0, 299.0)
        else:
            T_ref = np.tile(np.clip(T0_z, 292.0, 298.0), (B, 1))
        Tw_ref = np.full(B, max(Tw0, 325.0)) if self.Tw_ref_prev is None else self.Tw_ref_prev
        use_hws = (self.mode_regime == "heat")

        # Variable layout
        off = 0
        def _alloc(shape):
            nonlocal off
            sz = int(np.prod(shape))
            sl = slice(off, off + sz)
            off += sz
            return sl

        sl_zm = _alloc((B, nm))
        sl_Tz = _alloc((B, nz))
        sl_qh = _alloc((B, nz))
        sl_s = _alloc((B, na, K))
        sl_m = _alloc((B, nz, K))
        sl_Fm = _alloc((B, na))
        sl_pf = _alloc((B, na))
        sl_rh = _alloc((B, nz)) if use_hws else None
        sl_dlo = _alloc((B, nz))
        sl_dhi = _alloc((B, nz))
        sl_dlo2 = _alloc((B, nz))
        sl_dhi2 = _alloc((B, nz))
        sl_Tw = _alloc((B,)) if use_hws else None
        sl_Qb = _alloc((B,)) if use_hws else None
        sl_pp = _alloc((B,)) if use_hws else None
        n_vars = off

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, np.inf, dtype=np.float64)
        integrality = np.zeros(n_vars, dtype=np.int8)
        c_obj = np.zeros(n_vars, dtype=np.float64)

        lb[sl_zm] = -1e7; ub[sl_zm] = 1e7
        lb[sl_Tz] = 240.0; ub[sl_Tz] = 340.0
        lb[sl_qh] = -2e5; ub[sl_qh] = 2e5
        ub[sl_s] = 1.0; integrality[sl_s] = 1
        ub[sl_m] = FMAX_VAV; ub[sl_Fm] = FMAX_VAV
        ub[sl_dlo] = 5.0; ub[sl_dhi] = 5.0
        if use_hws:
            lb[sl_Tw] = 310.0; ub[sl_Tw] = 350.0

        # Precompute mode supply temp & chiller W/(m3/s)
        T_sup_bhk = np.zeros((B, na, K), dtype=np.float64)
        chill_w_bhk = np.zeros((B, na, K), dtype=np.float64)
        rec_bhk = np.zeros((B, na, K), dtype=np.float64)
        for b in range(B):
            for h in range(na):
                T_ret_h = float(T_ref[b, self.ahu_zones[h]].mean())
                for k in range(K):
                    r = self.rec_grid[k]
                    if self.mode_regime != "heat" and k == K - 1 and T_out_b[b] < T_ret_h - 0.5:
                        r = 0.0
                    rec_bhk[b, h, k] = r
                    T_mix = r * T_ret_h + (1.0 - r) * T_out_b[b]
                    T_sup = min(T_mix, self.sat_grid[k])
                    T_sup_bhk[b, h, k] = T_sup
                    chill_w_bhk[b, h, k] = RA * max(T_mix - T_sup, 0.0) / COP

        # Objective (vectorized)
        c_obj[sl_pf] = np.repeat(blks * wE_b, na)
        # Chiller cost on m_zk
        chill_z = chill_w_bhk[:, self.z_to_ahu, :]  # (B, nz, K)
        c_obj[sl_m] = (blks[:, None, None] * wE_b[:, None, None] * chill_z).ravel()
        c_obj[sl_dlo] = w_comf_b.ravel()
        c_obj[sl_dhi] = w_comf_b.ravel()
        c_obj[sl_dlo2] = (3.0 * w_comf_b).ravel()
        c_obj[sl_dhi2] = (3.0 * w_comf_b).ravel()
        if use_hws:
            c_obj[sl_Qb] = blks * wG_b
            c_obj[sl_pp] = blks * wE_b

        # Vectorized COO builder (chunks of (r, c, v) arrays)
        R_chunks, C_chunks, V_chunks = [], [], []
        LB_chunks, UB_chunks = [], []
        row_cur = 0

        def _add_block(r_arr, c_arr, v_arr, lo_arr, hi_arr, n_rows):
            nonlocal row_cur
            R_chunks.append(r_arr + row_cur)
            C_chunks.append(c_arr)
            V_chunks.append(v_arr)
            LB_chunks.append(lo_arr)
            UB_chunks.append(hi_arr)
            row_cur += n_rows

        z0_m = self.P_inv_k @ x0
        n_bz = B * nz
        n_bzk = B * nz * K
        ar_bz = np.arange(n_bz, dtype=np.int64)
        r_m = np.repeat(ar_bz, K)
        c_m = sl_m.start + np.arange(n_bzk, dtype=np.int64)

        # 0. Exact net zone HVAC heat definition (eliminates Kx blowup in modal & T_z rows!):
        #    q_hvac[b,z] - sum_k air_gain[b,z,k]*m[b,z,k] - q_rh[b,z] = 0
        air_gain = RA * (T_sup_bhk[:, self.z_to_ahu, :] - T_ref[:, :, None])  # (B, nz, K)
        rr_q = [ar_bz, r_m]
        cc_q = [sl_qh.start + ar_bz, c_m]
        vv_q = [np.ones(n_bz), -air_gain.ravel()]
        if use_hws:
            rr_q.append(ar_bz)
            cc_q.append(sl_rh.start + ar_bz)
            vv_q.append(-np.ones(n_bz))
        _add_block(np.concatenate(rr_q), np.concatenate(cc_q), np.concatenate(vv_q), np.zeros(n_bz), np.zeros(n_bz), n_bz)

        # 1. Vectorized modal dynamics using q_hvac: (B * nm) equality rows
        for b in range(B):
            L = int(blks[b])
            lam_L, Bq_L, Bo_L = self._modal_blk[L]
            rhs = Bo_L * T_out_b[b] + Bq_L @ q_int_b[b]
            if b == 0:
                rhs = rhs + lam_L * z0_m

            rr = [np.arange(nm, dtype=np.int64)]
            cc = [sl_zm.start + b * nm + np.arange(nm, dtype=np.int64)]
            vv = [np.ones(nm)]
            if b > 0:
                rr.append(np.arange(nm, dtype=np.int64))
                cc.append(sl_zm.start + (b - 1) * nm + np.arange(nm, dtype=np.int64))
                vv.append(-lam_L)
            # Sparsify Bq_L at 2e-3 of row max
            thr = 2e-3 * np.maximum(np.abs(Bq_L).max(axis=1, keepdims=True), 1e-12)
            ri, zi = np.nonzero(np.abs(Bq_L) >= thr)
            if len(ri):
                rr.append(ri)
                cc.append(sl_qh.start + b * nz + zi)
                vv.append(-Bq_L[ri, zi])
            _add_block(np.concatenate(rr), np.concatenate(cc), np.concatenate(vv), rhs, rhs, nm)

        # 2. Vectorized zone temp output using q_hvac: T_z - C_m @ z_m - D_q @ q_hvac = bias + D_o * T_out + D_q @ q_int
        thr_c = 2e-3 * np.maximum(np.abs(self.C_m).max(axis=1, keepdims=True), 1e-12)
        ri_c, mi_c = np.nonzero(np.abs(self.C_m) >= thr_c)
        thr_d = 5e-3 * np.maximum(np.abs(self.D_q).max(axis=1, keepdims=True), 1e-12)
        ri_d, zi_d = np.nonzero(np.abs(self.D_q) >= thr_d)
        for b in range(B):
            rhs = bias + self.D_o * T_out_b[b] + self.D_q @ q_int_b[b]
            rr = [np.arange(nz, dtype=np.int64), ri_c]
            cc = [sl_Tz.start + b * nz + np.arange(nz, dtype=np.int64), sl_zm.start + b * nm + mi_c]
            vv = [np.ones(nz), -self.C_m[ri_c, mi_c]]
            if len(ri_d):
                rr.append(ri_d)
                cc.append(sl_qh.start + b * nz + zi_d)
                vv.append(-self.D_q[ri_d, zi_d])
            _add_block(np.concatenate(rr), np.concatenate(cc), np.concatenate(vv), rhs, rhs, nz)

        # 3. Comfort constraints (vectorized across all (b, z) with w_comf > 0)
        bz_occ = np.flatnonzero(w_comf_b.ravel() > 0.0)
        if len(bz_occ):
            n_c = len(bz_occ)
            ar = np.arange(n_c, dtype=np.int64)
            # T_z + d_lo + d_lo2 >= COLD
            _add_block(
                np.concatenate([ar, ar, ar]),
                np.concatenate([sl_Tz.start + bz_occ, sl_dlo.start + bz_occ, sl_dlo2.start + bz_occ]),
                np.ones(3 * n_c),
                np.full(n_c, COLD),
                np.full(n_c, np.inf),
                n_c,
            )
            # T_z - d_hi - d_hi2 <= HOT
            _add_block(
                np.concatenate([ar, ar, ar]),
                np.concatenate([sl_Tz.start + bz_occ, sl_dhi.start + bz_occ, sl_dhi2.start + bz_occ]),
                np.concatenate([np.ones(n_c), -np.ones(2 * n_c)]),
                np.full(n_c, -np.inf),
                np.full(n_c, HOT),
                n_c,
            )

        # 4. AHU & VAV coupling (vectorized per block-AHU)
        # 4a. One-hot mode sum_k s_hk <= 1
        if K > 1:
            n_bh = B * na
            ar = np.repeat(np.arange(n_bh, dtype=np.int64), K)
            cc = sl_s.start + np.arange(n_bh * K, dtype=np.int64)
            _add_block(ar, cc, np.ones(n_bh * K), np.zeros(n_bh), np.ones(n_bh), n_bh)

        # 4b. Per-(b, z, k) airflow bounds: LEAST_FLOW * s_hk <= m_zk <= FMAX_VAV * s_hk
        n_bzk = B * nz * K
        ar = np.arange(n_bzk, dtype=np.int64)
        b_idx = np.repeat(np.arange(B, dtype=np.int64), nz * K)
        z_idx = np.tile(np.repeat(np.arange(nz, dtype=np.int64), K), B)
        k_idx = np.tile(np.arange(K, dtype=np.int64), B * nz)
        h_idx = self.z_to_ahu[z_idx]
        m_col = sl_m.start + ar
        s_col = sl_s.start + (b_idx * na + h_idx) * K + k_idx
        _add_block(np.concatenate([ar, ar]), np.concatenate([m_col, s_col]),
                   np.concatenate([np.ones(n_bzk), np.full(n_bzk, -LEAST_FLOW)]),
                   np.zeros(n_bzk), np.full(n_bzk, np.inf), n_bzk)
        _add_block(np.concatenate([ar, ar]), np.concatenate([m_col, s_col]),
                   np.concatenate([np.ones(n_bzk), np.full(n_bzk, -FMAX_VAV)]),
                   np.full(n_bzk, -np.inf), np.zeros(n_bzk), n_bzk)

        # 4c. Fm_h >= sum_k m_zk AND sum_k m_zk >= 0.1 * Fm_h
        n_bz = B * nz
        ar_bz = np.arange(n_bz, dtype=np.int64)
        b_bz = np.repeat(np.arange(B, dtype=np.int64), nz)
        h_bz = self.z_to_ahu[np.tile(np.arange(nz, dtype=np.int64), B)]
        fm_col = sl_Fm.start + b_bz * na + h_bz
        r_m = np.repeat(ar_bz, K)
        c_m = sl_m.start + np.arange(n_bzk, dtype=np.int64)
        # Fm_h - sum_k m_zk >= 0
        _add_block(np.concatenate([ar_bz, r_m]), np.concatenate([fm_col, c_m]),
                   np.concatenate([np.ones(n_bz), -np.ones(n_bzk)]),
                   np.zeros(n_bz), np.full(n_bz, np.inf), n_bz)
        # sum_k m_zk - 0.1 * Fm_h >= 0
        _add_block(np.concatenate([r_m, ar_bz]), np.concatenate([c_m, fm_col]),
                   np.concatenate([np.ones(n_bzk), np.full(n_bz, -0.1)]),
                   np.zeros(n_bz), np.full(n_bz, np.inf), n_bz)

        # 4d. Total AHU airflow <= FMAX_AHU * sum_k s_hk, and Fan power PWL cuts
        n_bh = B * na
        ar_bh = np.arange(n_bh, dtype=np.int64)
        bh_of_bzk = b_idx * na + h_idx
        bh_of_bhk = np.repeat(ar_bh, K)
        # sum_{z in h, k} m_zk - FMAX_AHU * sum_k s_hk <= 0
        _add_block(np.concatenate([bh_of_bzk, bh_of_bhk]),
                   np.concatenate([m_col, sl_s.start + np.arange(n_bh * K, dtype=np.int64)]),
                   np.concatenate([np.ones(n_bzk), np.full(n_bh * K, -FMAX_AHU)]),
                   np.full(n_bh, -np.inf), np.zeros(n_bh), n_bh)

        # Fan base 200 Pa regime: pfan - sum_{z,k} (200*(2-r)/0.9) * m_zk >= 0
        fan_c0 = 200.0 * (2.0 - rec_bhk[b_idx, h_idx, k_idx]) / FAN_EFF
        _add_block(np.concatenate([ar_bh, bh_of_bzk]),
                   np.concatenate([sl_pf.start + ar_bh, m_col]),
                   np.concatenate([np.ones(n_bh), -fan_c0]),
                   np.zeros(n_bh), np.full(n_bh, np.inf), n_bh)

        # 3 tangent planes above 0.6325
        nz_per_h = np.array([len(zs) for zs in self.ahu_zones], dtype=np.float64)
        r_nom_bh = rec_bhk[:, :, 0].ravel()
        k_fan_bh = (2.0 - r_nom_bh) / FAN_EFF
        nz_bh = np.tile(nz_per_h, B)
        for fm0 in (0.90, 1.35, 1.80):
            m0 = 0.45 * nz_bh * fm0
            p0 = k_fan_bh * m0 * 500.0 * fm0 * fm0
            dp_dm = k_fan_bh * 500.0 * fm0 * fm0
            dp_dfm = k_fan_bh * m0 * 1000.0 * fm0
            rhs_f = p0 - dp_dm * m0 - dp_dfm * fm0
            _add_block(np.concatenate([ar_bh, ar_bh, bh_of_bzk]),
                       np.concatenate([sl_pf.start + ar_bh, sl_Fm.start + ar_bh, m_col]),
                       np.concatenate([np.ones(n_bh), -dp_dfm, -dp_dm[bh_of_bzk]]),
                       rhs_f, np.full(n_bh, np.inf), n_bh)

        # 5. Reheat & HWS Tank/Boiler/Pump (heat regime)
        if use_hws:
            # Discharge-air cap: q_rh - sum_k RA*(TD - T_sup_k)*m_zk <= 0
            cap_air = RA * np.maximum(TD - T_sup_bhk[b_idx, h_idx, k_idx], 0.0)
            _add_block(np.concatenate([ar_bz, r_m]),
                       np.concatenate([sl_rh.start + ar_bz, c_m]),
                       np.concatenate([np.ones(n_bz), -cap_air]),
                       np.full(n_bz, -np.inf), np.zeros(n_bz), n_bz)
            # Coil cap ub on q_rh
            ub[sl_rh] = (UMAX * np.maximum(Tw_ref[:, None] - T_sup_bhk[:, self.z_to_ahu, 0], 1.0)).ravel()

            # Tank energy balance (B rows)
            ar_b = np.arange(B, dtype=np.int64)
            c_dt = C_TANK / (blks * 300.0)
            rhs_tw = np.full(B, TANK_LOSS_UA * TANK_AMB)
            rhs_tw[0] += c_dt[0] * Tw0
            rr_tw = [ar_b, ar_b, b_bz]
            cc_tw = [sl_Tw.start + ar_b, sl_Qb.start + ar_b, sl_rh.start + ar_bz]
            vv_tw = [c_dt + TANK_LOSS_UA, -np.ones(B), np.ones(n_bz)]
            if B > 1:
                rr_tw.append(ar_b[1:])
                cc_tw.append(sl_Tw.start + ar_b[:-1])
                vv_tw.append(-c_dt[1:])
            _add_block(np.concatenate(rr_tw), np.concatenate(cc_tw), np.concatenate(vv_tw), rhs_tw, rhs_tw, B)

            # Boiler max rate: Q_blr - 6.25*Tw - sum_z q_rh <= Q_BURNER_EX - 6.25*TANK_AMB
            _add_block(np.concatenate([ar_b, ar_b, b_bz]),
                       np.concatenate([sl_Qb.start + ar_b, sl_Tw.start + ar_b, sl_rh.start + ar_bz]),
                       np.concatenate([np.ones(B), np.full(B, -TANK_LOSS_UA), -np.ones(n_bz)]),
                       np.full(B, -np.inf), np.full(B, Q_BURNER_EX - TANK_LOSS_UA * TANK_AMB), B)

            # Linearized pump power: p_pmp - 0.002 * sum_z q_rh >= 0
            _add_block(np.concatenate([ar_b, b_bz]),
                       np.concatenate([sl_pp.start + ar_b, sl_rh.start + ar_bz]),
                       np.concatenate([np.ones(B), np.full(n_bz, -0.002)]),
                       np.zeros(B), np.full(B, np.inf), B)

        A_csc = sp.csc_matrix(
            (np.concatenate(V_chunks), (np.concatenate(R_chunks), np.concatenate(C_chunks))),
            shape=(row_cur, n_vars),
        )
        t_asm = (time.perf_counter() - t0) * 1000.0
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_csc, np.concatenate(LB_chunks), np.concatenate(UB_chunks)),
            options={"mip_rel_gap": self.mip_rel_gap, "time_limit": self.time_limit},
        )
        solve_ms = (time.perf_counter() - t0) * 1000.0

        if res.x is None:
            return dict(ok=False, status=int(res.status), msg=str(res.message), solve_ms=solve_ms, asm_ms=t_asm, nnz=A_csc.nnz)

        sol = res.x
        T_sol = sol[sl_Tz].reshape(B, nz)
        s_sol = sol[sl_s].reshape(B, na, K)
        m_sol = sol[sl_m].reshape(B, nz, K)
        rh_sol = sol[sl_rh].reshape(B, nz) if use_hws else np.zeros((B, nz))
        Tw_sol = sol[sl_Tw] if use_hws else np.full(B, 310.0)

        self.T_ref_prev = T_sol.copy()
        self.Tw_ref_prev = Tw_sol.copy()

        y_blk = s_sol.sum(axis=2)
        sat_blk = np.full((B, na), 305.0)
        rec_blk = np.full((B, na), 0.7)
        for b in range(B):
            for h in range(na):
                if y_blk[b, h] >= 0.5:
                    k_star = int(np.argmax(s_sol[b, h]))
                    sat_blk[b, h] = self.sat_grid[k_star]
                    rec_blk[b, h] = rec_bhk[b, h, k_star]
        m_blk = m_sol.sum(axis=2)

        mip_gap = float(getattr(res, "mip_gap", 0.0)) if hasattr(res, "mip_gap") else 0.0
        hit_tl = (res.status == 1)

        return dict(
            ok=True,
            status=int(res.status),
            obj=float(res.fun),
            mip_gap=mip_gap,
            hit_tl=bool(hit_tl),
            solve_ms=solve_ms,
            asm_ms=t_asm,
            nnz=A_csc.nnz,
            y_blk=y_blk,
            sat_blk=sat_blk,
            rec_blk=rec_blk,
            m_blk=m_blk,
            rh_blk=rh_sol,
            Tw_blk=Tw_sol,
            T_sol=T_sol,
        )
