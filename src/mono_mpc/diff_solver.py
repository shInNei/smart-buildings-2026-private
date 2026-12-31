"""Standalone Monolithic Differentiable NLP Solver (Pure NumPy Reverse-Mode Adjoint + L-BFGS-B).

Zero imports from rom_mpc_v5_clean.
Jointly optimizes physical HVAC controls over full-rank StandaloneThermalROM:
  - y[t, h] in [0, 1]: smooth AHU ON/OFF gate
  - p[t, h] in [0, 1]: AHU static pressure / Gmax fraction in [FULL_FLOW, 2.0] m3/s
  - r[t, h] in [0, 0.7]: AHU recirculation fraction
  - c[t, h] in [0, 1]: AHU chiller cooling-coil fraction
  - u[t, z] in [0, 1]: VAV damper fraction above MIN_DAMPER (0.1 -> 1.0)
  - a[t, z] in [0, 1]: VAV reheat discharge fraction (0 -> TD=308.15 K)
  - w[t]    in [0, 1]: HWS tank temperature setpoint fraction in [310, 350] K
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from .thermal import StandaloneThermalROM

RA = 1.2 * 1006.0
TD = 308.15
COP = 3.5
FAN_EFF = 0.9
FULL_FLOW = 2.0 * np.sqrt(200.0 / 2000.0)  # 0.6324555320336759 m3/s
FMAX_VAV = 2.0
FMAX_AHU = 20.0
KV = 4180e3 * 0.108 / 3600.0
UMAX = KV * np.sqrt(20.0) * 0.99
C_TANK = 4180.0 * 1000.0 * 1.5             # 6.27e6 J/K
TANK_LOSS_UA = 6.25                        # W/K
TANK_AMB = 293.15
HEATUP_PER_STEP = 2.5                      # 0.5 K/min * 5 min
COLD = 294.0
HOT = 297.0
COMFORT_SLOPE = 0.12                       # 0.6 / 5.0 K

# 48-block 24h schedule: 6x1 (30m) + 14x3 (3.5h) + 16x6 (8h) + 12x12 (12h) = 288 steps
BLOCKS_24H = [1] * 6 + [3] * 14 + [6] * 16 + [12] * 12
# 60-block 36h schedule: 24h + 12x12 (12h) = 432 steps
BLOCKS_36H = BLOCKS_24H + [12] * 12


def _softplus(x: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable softplus(x, beta) = log(1 + exp(beta*x))/beta and its derivative sigmoid(beta*x)."""
    bx = beta * x
    sp = (np.maximum(bx, 0.0) + np.log1p(np.exp(-np.abs(bx)))) / beta
    bx_c = np.clip(bx, -500.0, 500.0)
    sig = 1.0 / (1.0 + np.exp(-bx_c))
    return sp, sig


def _smooth_pos(x: np.ndarray, eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Smooth approximation of max(x, 0) = 0.5*(x + sqrt(x^2 + eps^2)) - 0.5*eps, and derivative."""
    s = np.sqrt(x * x + eps * eps)
    val = 0.5 * (x + s) - 0.5 * eps
    dval = 0.5 * (1.0 + x / s)
    return val, dval


class MonolithicDiffSolver:
    """Vectorized pure-NumPy reverse-mode adjoint + L-BFGS-B monolithic HVAC NLP solver."""

    def __init__(
        self,
        rom: StandaloneThermalROM,
        ahu_zones: list[np.ndarray],
        blocks: list[int] | None = None,
        use_hws: bool = True,
    ) -> None:
        self.rom = rom
        self.nz = rom.nz
        self.nx = rom.nx
        self.ahu_zones = [np.asarray(zs, dtype=np.int64) for zs in ahu_zones]
        self.na = len(ahu_zones)
        self.z_to_ahu = np.zeros(self.nz, dtype=np.int64)
        for h, zs in enumerate(self.ahu_zones):
            self.z_to_ahu[zs] = h
        self.blocks = list(blocks) if blocks is not None else list(BLOCKS_24H)
        self.J = len(self.blocks)
        self.blks = np.asarray(self.blocks, dtype=np.float64)
        self.use_hws = use_hws

        # Exact full-rank real modal diagonalization (ZERO truncation!)
        eigvals, eigvecs = np.linalg.eig(rom.A_d)
        self.lam = np.ascontiguousarray(eigvals.real, dtype=np.float64)
        P = eigvecs.real
        self.P_inv = np.ascontiguousarray(np.linalg.inv(P), dtype=np.float64)
        self.C_m = np.ascontiguousarray(rom.C_z @ P, dtype=np.float64)          # (nz, nx)
        self.Bq_m = np.ascontiguousarray(self.P_inv @ rom.B_q, dtype=np.float64)  # (nx, nz)
        self.Bo_m = np.ascontiguousarray(self.P_inv @ rom.B_o, dtype=np.float64)  # (nx,)

        # Precompute block modal transition & implicit diagonal air sensitivity Sd_b[t, z]
        self.lam_b = np.empty((self.J, self.nx), dtype=np.float64)
        self.geo_b = np.empty((self.J, self.nx), dtype=np.float64)
        self.Sd_b = np.empty((self.J, self.nz), dtype=np.float64)
        for t, L in enumerate(self.blocks):
            lam_L = self.lam ** L
            geo_L = np.where(np.abs(1.0 - self.lam) > 1e-9, (1.0 - lam_L) / (1.0 - self.lam), float(L))
            self.lam_b[t] = lam_L
            self.geo_b[t] = geo_L
            # Exact diagonal sensitivity dT_end_z / dq_z over L steps
            self.Sd_b[t] = np.einsum("zi,i,iz->z", self.C_m, geo_L, self.Bq_m)

        # Build sparse AHU-zone indicator matrix H_mat (na, nz) for fast vectorized sums
        self.H_mat = np.zeros((self.na, self.nz), dtype=np.float64)
        for h, zs in enumerate(self.ahu_zones):
            self.H_mat[h, zs] = 1.0

        # Variable layout per block t:
        # y (na), p (na), r (na), c (na), u (nz), a (nz), [w (1) if use_hws]
        J, na, nz = self.J, self.na, self.nz
        off = 0
        def _sl(n):
            nonlocal off
            s = slice(off, off + n)
            off += n
            return s
        self.sl_y = _sl(J * na)
        self.sl_p = _sl(J * na)
        self.sl_r = _sl(J * na)
        self.sl_c = _sl(J * na)
        self.sl_u = _sl(J * nz)
        self.sl_a = _sl(J * nz)
        self.sl_w = _sl(J) if use_hws else None
        self.n_vars = off

        # Box bounds for L-BFGS-B
        lb = np.zeros(self.n_vars, dtype=np.float64)
        ub = np.ones(self.n_vars, dtype=np.float64)
        ub[self.sl_r] = 0.7
        self.bounds = list(zip(lb.tolist(), ub.tolist()))

        # Warm-start buffer
        self.prev_v: np.ndarray | None = None
        self.prev_starts: np.ndarray | None = None

    def unpack(self, v: np.ndarray):
        J, na, nz = self.J, self.na, self.nz
        y = v[self.sl_y].reshape(J, na)
        p = v[self.sl_p].reshape(J, na)
        r = v[self.sl_r].reshape(J, na)
        c = v[self.sl_c].reshape(J, na)
        u = v[self.sl_u].reshape(J, nz)
        a = v[self.sl_a].reshape(J, nz)
        w = v[self.sl_w] if self.use_hws else None
        return y, p, r, c, u, a, w

    def eval_obj_grad(
        self,
        v: np.ndarray,
        x0_m: np.ndarray,
        Tw0: float,
        T_out_b: np.ndarray,
        q_int_b: np.ndarray,
        w_comf_b: np.ndarray,
        wE_b: np.ndarray,
        wG_b: np.ndarray,
        bias: np.ndarray,
        lam_bin: float = 0.0,
    ) -> tuple[float, np.ndarray]:
        """Exact forward rollout + reverse-mode adjoint in pure NumPy float64."""
        J, na, nz, nx = self.J, self.na, self.nz, self.nx
        z2a = self.z_to_ahu
        H_mat = self.H_mat
        blks = self.blks
        C_m, Bq_m, Bo_m = self.C_m, self.Bq_m, self.Bo_m
        lam_b, geo_b, Sd_b = self.lam_b, self.geo_b, self.Sd_b

        y, p, r, c, u, a, w = self.unpack(v)

        # Forward caches
        X = np.empty((J + 1, nx), dtype=np.float64)
        T_hist = np.empty((J + 1, nz), dtype=np.float64)
        X[0] = x0_m
        T_hist[0] = C_m @ x0_m + bias

        Gmax_h = FULL_FLOW + p * (FMAX_VAV - FULL_FLOW)        # (J, na)
        Pstat_h = 500.0 * Gmax_h * Gmax_h                      # (J, na)
        dam_z = 0.1 + 0.9 * u                                  # (J, nz)
        m_z = y[:, z2a] * dam_z * Gmax_h[:, z2a]               # (J, nz)
        M_h = m_z @ H_mat.T                                    # (J, na)
        dam_sum_h = dam_z @ H_mat.T                            # (J, na)

        # Per-block caches needed for exact backprop
        T_ret_h = np.empty((J, na), dtype=np.float64)
        T_mix_h = np.empty((J, na), dtype=np.float64)
        sp_cool_h = np.empty((J, na), dtype=np.float64)
        sig_cool_h = np.empty((J, na), dtype=np.float64)
        dT_cool_h = np.empty((J, na), dtype=np.float64)
        SAT_h = np.empty((J, na), dtype=np.float64)
        sp_td_z = np.empty((J, nz), dtype=np.float64)
        sig_td_z = np.empty((J, nz), dtype=np.float64)
        q_rh_z = np.empty((J, nz), dtype=np.float64)
        T_free_z = np.empty((J, nz), dtype=np.float64)
        denom_z = np.empty((J, nz), dtype=np.float64)
        q_air_z = np.empty((J, nz), dtype=np.float64)

        total_cost = 0.0

        # ---- Forward Rollout (t = 0 .. J-1) ----
        for t in range(J):
            T_prev = T_hist[t]
            # PR #3 airflow-weighted return air temperature (dam_z weighted, independent of y_h!)
            T_ret = (dam_z[t] * T_prev) @ H_mat.T / dam_sum_h[t]
            T_mix = r[t] * T_ret + (1.0 - r[t]) * T_out_b[t]
            sp_c, sig_c = _softplus(T_mix - 285.0, 10.0)
            dTc = c[t] * sp_c
            sat = T_mix - dTc

            sat_z = sat[z2a]
            sp_td, sig_td = _softplus(TD - sat_z, 5.0)
            q_rh = a[t] * RA * m_z[t] * sp_td

            # Air-free next state
            u_free = (q_int_b[t] + q_rh) @ Bq_m.T + T_out_b[t] * Bo_m
            x_free = lam_b[t] * X[t] + geo_b[t] * u_free
            T_free = C_m @ x_free + bias

            # Implicit air-side coupling
            G_z = RA * m_z[t]
            den = 1.0 + Sd_b[t] * G_z
            q_air = G_z * (sat_z - T_free) / den
            x_next = x_free + geo_b[t] * (q_air @ Bq_m.T)
            T_next = C_m @ x_next + bias

            X[t + 1] = x_next
            T_hist[t + 1] = T_next
            T_ret_h[t] = T_ret
            T_mix_h[t] = T_mix
            sp_cool_h[t] = sp_c
            sig_cool_h[t] = sig_c
            dT_cool_h[t] = dTc
            SAT_h[t] = sat
            sp_td_z[t] = sp_td
            sig_td_z[t] = sig_td
            q_rh_z[t] = q_rh
            T_free_z[t] = T_free
            denom_z[t] = den
            q_air_z[t] = q_air

        # ---- Vectorized Energy, Comfort, HWS, & Barrier Costs ----
        # 1. Fan power (exact air_handler.py)
        P_fan = M_h * Pstat_h * (2.0 - r) / FAN_EFF            # (J, na)
        # 2. Chiller electricity
        P_chill = RA * M_h * dT_cool_h / COP                   # (J, na)
        # 3. AHU max airflow soft barrier (M_h <= 20 m3/s)
        ex_m, dex_m = _smooth_pos(M_h - FMAX_AHU, 0.05)
        pen_m = 0.05 * ex_m * ex_m

        total_cost += float(np.sum(blks[:, None] * wE_b[:, None] * (P_fan + P_chill) + pen_m))

        # 4. Comfort cost at end of each block (exact linear-then-quadratic w=5.0K)
        T_end = T_hist[1:]  # (J, nz)
        d_lo, dd_lo = _smooth_pos(COLD - T_end, 1e-3)
        d_hi, dd_hi = _smooth_pos(T_end - HOT, 1e-3)
        # Quadratic tail beyond 5.0 K: shortfall = d/5 + ((d-5)/5)^2 * 1_{d>5}
        # In regret units: COMFORT_SLOPE * (d + 0.2 * max(d-5, 0)^2)
        t_lo, dt_lo = _smooth_pos(d_lo - 5.0, 1e-2)
        t_hi, dt_hi = _smooth_pos(d_hi - 5.0, 1e-2)
        comf_term = w_comf_b * (d_lo + 0.2 * t_lo * t_lo + d_hi + 0.2 * t_hi * t_hi)
        total_cost += float(np.sum(comf_term))

        # 5. Binary sharpening penalty: lam_bin * sum(blks * y * (1 - y))
        if lam_bin > 0.0:
            total_cost += float(lam_bin * np.sum(blks[:, None] * y * (1.0 - y)))

        # 6. HWS Tank + Boiler + Pump (or direct gas when use_hws=False)
        Q_rh_tot = q_rh_z.sum(axis=1)  # (J,)
        g_qrh_hws = np.zeros((J, nz), dtype=np.float64)
        g_sat_hws = np.zeros((J, na), dtype=np.float64)
        g_w = np.zeros(J, dtype=np.float64) if self.use_hws else None

        if self.use_hws:
            Tw = 310.0 + 40.0 * w                              # (J,)
            Tw_prev = np.empty(J, dtype=np.float64)
            Tw_prev[0] = Tw0
            Tw_prev[1:] = Tw[:-1]
            dt_b = blks * 300.0
            # Burner heat needed (W)
            Q_loss = TANK_LOSS_UA * (Tw - TANK_AMB)
            Q_need = C_TANK * (Tw - Tw_prev) / dt_b + Q_rh_tot + Q_loss
            Q_blr, dQ_blr = _softplus(Q_need, 1e-3)            # smooth max(Q_need, 0)
            total_cost += float(np.sum(blks * wG_b * Q_blr))

            # Heatup rate soft barrier: Tw - Tw_prev <= HEATUP_PER_STEP * blks
            ex_hu, dex_hu = _smooth_pos((Tw - Tw_prev) - HEATUP_PER_STEP * blks, 0.1)
            pen_hu_w = 0.01 * blks
            total_cost += float(np.sum(pen_hu_w * ex_hu * ex_hu))

            # Coil capacity soft barrier & smooth pump power:
            # u_coil = q_rh / (KV * max(Tw - SAT, 1.0)); dp ~ max(u_coil)^2 <= 20
            dT_w, ddT_w = _softplus(Tw[:, None] - SAT_h[:, z2a] - 1.0, 2.0)
            dT_w = dT_w + 1.0
            u_coil = q_rh_z / (KV * dT_w)                      # (J, nz)
            # Smooth max of u_coil^2 over zones (p-norm / logsumexp)
            u2 = u_coil * u_coil
            beta_u = 2.0
            u2_max_raw = u2.max(axis=1, keepdims=True)
            exp_u = np.exp(np.clip(beta_u * (u2 - u2_max_raw), -50.0, 0.0))
            sum_eu = exp_u.sum(axis=1)
            dp_raw = u2_max_raw[:, 0] + np.log(sum_eu) / beta_u
            dp_eff, ddp_eff = _softplus(dp_raw - 0.02, 5.0)
            dp_eff = dp_eff + 0.02
            # Smooth pump gate when Q_rh_tot > 0
            gate_p = np.tanh(Q_rh_tot / 500.0)
            dgate_p = (1.0 - gate_p * gate_p) / 500.0
            u_sum = u_coil.sum(axis=1)
            P_pump = 3.06 * u_sum * dp_eff * gate_p
            total_cost += float(np.sum(blks * wE_b * P_pump))

            # Coil pressure cap barrier: dp_raw <= 20.0
            ex_dp, dex_dp = _smooth_pos(dp_raw - 20.0, 0.2)
            total_cost += float(np.sum(0.05 * blks * ex_dp * ex_dp))

            # ---- Backprop HWS ----
            # dCost / dQ_blr = blks * wG_b
            g_Qneed = (blks * wG_b) * dQ_blr
            g_Qrh_tot = g_Qneed.copy()
            g_Tw = g_Qneed * (C_TANK / dt_b + TANK_LOSS_UA)
            g_Tw_prev = -g_Qneed * (C_TANK / dt_b)

            # Heatup barrier
            g_hu = 2.0 * pen_hu_w * ex_hu * dex_hu
            g_Tw += g_hu
            g_Tw_prev -= g_hu

            # Pump & coil cap
            g_Pp = blks * wE_b
            g_usum = g_Pp * 3.06 * dp_eff * gate_p
            g_dpeff = g_Pp * 3.06 * u_sum * gate_p
            g_Qrh_tot += g_Pp * 3.06 * u_sum * dp_eff * dgate_p
            g_dpraw = g_dpeff * ddp_eff + (0.1 * blks * ex_dp * dex_dp)

            # d(dp_raw)/d(u2) = exp_u / sum_eu
            w_lse = exp_u / sum_eu[:, None]
            g_ucoil = g_usum[:, None] + (g_dpraw[:, None] * w_lse) * (2.0 * u_coil)
            # u_coil = q_rh_z / (KV * dT_w)
            g_qrh_hws = g_Qrh_tot[:, None] + g_ucoil / (KV * dT_w)
            g_dTw = -g_ucoil * u_coil / dT_w
            g_Tw += np.sum(g_dTw * ddT_w, axis=1)
            # Scatter -g_dTw * ddT_w to SAT_h
            g_sat_hws = -(g_dTw * ddT_w) @ H_mat.T

            # Fold g_Tw_prev[1:] into g_Tw[:-1]
            g_Tw[:-1] += g_Tw_prev[1:]
            g_w = 40.0 * g_Tw
        else:
            # Direct gas billing on reheat
            g_qrh_hws = (blks * wG_b)[:, None] * np.ones((1, nz))
            total_cost += float(np.sum(blks[:, None] * wG_b[:, None] * q_rh_z))

        # ---- Reverse-Mode Adjoint (t = J-1 .. 0) ----
        # Gradients from direct costs
        bwE = (blks * wE_b)[:, None]  # (J, 1)
        g_M_h = bwE * (Pstat_h * (2.0 - r) / FAN_EFF + RA * dT_cool_h / COP) + 0.1 * ex_m * dex_m
        g_Pstat_h = bwE * M_h * (2.0 - r) / FAN_EFF
        g_r = -bwE * M_h * Pstat_h / FAN_EFF
        g_dTc = bwE * RA * M_h / COP

        # Comfort gradient w.r.t. T_end = T_hist[1:]
        g_T_end = w_comf_b * (
            -(1.0 + 0.4 * t_lo * dt_lo) * dd_lo + (1.0 + 0.4 * t_hi * dt_hi) * dd_hi
        )

        g_y = lam_bin * blks[:, None] * (1.0 - 2.0 * y) if lam_bin > 0.0 else np.zeros((J, na))
        g_p = np.zeros((J, na), dtype=np.float64)
        g_c = np.zeros((J, na), dtype=np.float64)
        g_u = np.zeros((J, nz), dtype=np.float64)
        g_a = np.zeros((J, nz), dtype=np.float64)

        g_m_z = g_M_h[:, z2a].copy()
        g_dam_z = np.zeros((J, nz), dtype=np.float64)

        # Backpropagate through time
        gx_next = np.zeros(nx, dtype=np.float64)
        gT_carry = np.zeros(nz, dtype=np.float64)  # carries dL/dT_hist[t+1] from T_ret at step t+1

        for t in range(J - 1, -1, -1):
            gT_tot = g_T_end[t] + gT_carry
            # T_hist[t+1] = C_m @ x_next + bias
            gx = gx_next + gT_tot @ C_m

            # x_next = x_free + geo_b[t] * (q_air @ Bq_m.T)
            gx_free = gx.copy()
            g_qair = (gx * geo_b[t]) @ Bq_m  # (nz,)

            # q_air = G_z * (sat_z - T_free) / den, where G_z = RA * m_z[t], den = 1 + Sd_b[t] * G_z
            G_z = RA * m_z[t]
            sat_z = SAT_h[t, z2a]
            den = denom_z[t]
            g_Tfree = -g_qair * (G_z / den)
            g_sat_z = g_qair * (G_z / den)
            # dq_air / dG_z = (sat_z - T_free) / den^2
            g_Gz = g_qair * (sat_z - T_free_z[t]) / (den * den)
            g_m_z[t] += RA * g_Gz

            # T_free = C_m @ x_free + bias
            gx_free = gx_free + g_Tfree @ C_m

            # x_free = lam_b[t] * X[t] + geo_b[t] * ((q_int + q_rh) @ Bq_m.T + T_out * Bo_m)
            gx_next = gx_free * lam_b[t]
            g_qrh = (gx_free * geo_b[t]) @ Bq_m + g_qrh_hws[t]

            # q_rh = a[t] * RA * m_z[t] * sp_td_z[t]
            g_a[t] = g_qrh * RA * m_z[t] * sp_td_z[t]
            g_m_z[t] += g_qrh * a[t] * RA * sp_td_z[t]
            g_sat_z -= g_qrh * a[t] * RA * m_z[t] * sig_td_z[t]

            # Gather g_sat_z to g_sat_h + HWS SAT gradient
            g_sat_h = g_sat_z @ H_mat.T + g_sat_hws[t]

            # sat = T_mix - dTc; dTc = c[t] * sp_c
            g_Tmix = g_sat_h.copy()
            g_dTc_t = g_dTc[t] - g_sat_h
            g_c[t] = g_dTc_t * sp_cool_h[t]
            g_Tmix += g_dTc_t * c[t] * sig_cool_h[t]

            # T_mix = r[t] * T_ret + (1 - r[t]) * T_out_b[t]
            g_r[t] += g_Tmix * (T_ret_h[t] - T_out_b[t])
            g_Tret = g_Tmix * r[t]

            # T_ret = (dam_z[t] * T_prev) @ H_mat.T / dam_sum_h[t]
            g_Tret_norm = g_Tret / dam_sum_h[t]
            gT_carry = g_Tret_norm[z2a] * dam_z[t]
            g_dam_z[t] += g_Tret_norm[z2a] * (T_hist[t] - T_ret_h[t, z2a])

        # ---- Chain rule for m_z = y[:, z2a] * dam_z * Gmax_h[:, z2a] ----
        g_y += (g_m_z * dam_z * Gmax_h[:, z2a]) @ H_mat.T
        g_Gmax_h = (g_m_z * y[:, z2a] * dam_z) @ H_mat.T + g_Pstat_h * (1000.0 * Gmax_h)
        g_p = g_Gmax_h * (FMAX_VAV - FULL_FLOW)
        g_dam_z += g_m_z * y[:, z2a] * Gmax_h[:, z2a]
        g_u = 0.9 * g_dam_z

        grad = np.empty(self.n_vars, dtype=np.float64)
        grad[self.sl_y] = g_y.ravel()
        grad[self.sl_p] = g_p.ravel()
        grad[self.sl_r] = g_r.ravel()
        grad[self.sl_c] = g_c.ravel()
        grad[self.sl_u] = g_u.ravel()
        grad[self.sl_a] = g_a.ravel()
        if self.use_hws:
            grad[self.sl_w] = g_w
        return total_cost, grad

    def _init_guess(self, T_out_b: np.ndarray, w_comf_b: np.ndarray, Tw0: float, k_step: int) -> np.ndarray:
        """Build warm-started or physics-initialized decision vector v."""
        J, na, nz = self.J, self.na, self.nz
        starts = k_step + np.concatenate([[0], np.cumsum(self.blocks[:-1])])
        if self.prev_v is not None and self.prev_starts is not None:
            # Shift previous solution along time
            idx = np.clip(np.searchsorted(self.prev_starts, starts, side="right") - 1, 0, J - 1)
            yp, pp, rp, cp, up, ap, wp = self.unpack(self.prev_v)
            v = np.empty(self.n_vars, dtype=np.float64)
            v[self.sl_y] = yp[idx].ravel()
            v[self.sl_p] = pp[idx].ravel()
            v[self.sl_r] = rp[idx].ravel()
            v[self.sl_c] = cp[idx].ravel()
            v[self.sl_u] = up[idx].ravel()
            v[self.sl_a] = ap[idx].ravel()
            if self.use_hws:
                v[self.sl_w] = wp[idx]
            return v

        v = np.zeros(self.n_vars, dtype=np.float64)
        v[self.sl_r] = 0.7
        # Turn AHUs gently ON during/before occupied blocks
        occ_b = (w_comf_b.sum(axis=1) > 0)
        y0 = np.broadcast_to(np.where(occ_b[:, None], 0.8, 0.2), (J, na))
        v[self.sl_y] = y0.ravel()
        v[self.sl_u] = 0.3
        if T_out_b.mean() < 292.0:
            v[self.sl_a] = 0.3
        else:
            v[self.sl_c] = 0.5
        if self.use_hws:
            v[self.sl_w] = np.clip((Tw0 - 310.0) / 40.0, 0.0, 1.0)
        return v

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
        k_step: int = 0,
        maxiter_s1: int = 75,
        maxiter_s2: int = 18,
    ) -> dict:
        """2-stage L-BFGS-B homotopy + discrete block-0 AHU rounding."""
        t0 = time.perf_counter()
        J, nz, na = self.J, self.nz, self.na
        blks_i = np.asarray(self.blocks, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(blks_i[:-1])])
        ends = np.cumsum(blks_i)
        bias = np.zeros(nz) if bias_z is None else np.asarray(bias_z, dtype=np.float64)

        T_out_b = np.array([T_out_steps[s:e].mean() for s, e in zip(starts, ends)])
        wE_b = np.array([wE_steps[s:e].mean() for s, e in zip(starts, ends)])
        wG_b = np.array([wG_steps[s:e].mean() for s, e in zip(starts, ends)])
        q_int_b = np.zeros((J, nz), dtype=np.float64)
        w_comf_b = np.zeros((J, nz), dtype=np.float64)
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

        x0_m = self.P_inv @ x0
        v0 = self._init_guess(T_out_b, w_comf_b, Tw0, k_step)

        # Stage 1: Continuous L-BFGS-B
        eval_cnt = [0]
        def _fg1(v):
            eval_cnt[0] += 1
            return self.eval_obj_grad(v, x0_m, Tw0, T_out_b, q_int_b, w_comf_b, wE_b, wG_b, bias, lam_bin=0.0)

        res1 = minimize(
            _fg1, v0, method="L-BFGS-B", jac=True, bounds=self.bounds,
            options={"maxiter": maxiter_s1, "ftol": 1e-9, "gtol": 1e-7},
        )
        v_cur = res1.x

        # Stage 2: Stronger binary sharpening on y_h so y approaches {0, 1} cleanly
        lam_bin = float(np.mean(wE_b) * 800.0)
        def _fg2(v):
            eval_cnt[0] += 1
            return self.eval_obj_grad(v, x0_m, Tw0, T_out_b, q_int_b, w_comf_b, wE_b, wG_b, bias, lam_bin=lam_bin)

        res2 = minimize(
            _fg2, v_cur, method="L-BFGS-B", jac=True, bounds=self.bounds,
            options={"maxiter": maxiter_s2, "ftol": 1e-9, "gtol": 1e-7},
        )
        v_cur = res2.x
        self.prev_v = v_cur.copy()
        self.prev_starts = k_step + starts

        # Discrete Rounding of blocks 0..2 + L-BFGS-B continuous polish with y[0..2] FIXED!
        y_sol, p_sol, r_sol, c_sol, u_sol, a_sol, w_sol = self.unpack(v_cur.copy())
        y_round = (y_sol >= 0.5).astype(np.float64)

        # Fix y on the executed window (blocks 0..2) to {0, 1} and polish (p, r, c, u, a, w)
        # so rounding y from e.g. 0.6 -> 1.0 never over-blows airflow/reheat/chiller!
        b_pol = list(self.bounds)
        v_pol = v_cur.copy()
        y_fix = y_sol.copy()
        y_fix[:3] = y_round[:3]
        v_pol[self.sl_y] = y_fix.ravel()
        for bi in range(min(3, J)):
            for h in range(na):
                idx_yh = self.sl_y.start + bi * na + h
                val_yh = float(y_round[bi, h])
                b_pol[idx_yh] = (val_yh, val_yh)
        res_p = minimize(
            _fg1, v_pol, method="L-BFGS-B", jac=True, bounds=b_pol,
            options={"maxiter": 20, "ftol": 1e-9, "gtol": 1e-7},
        )
        v_pol = res_p.x
        best_f = float(res_p.fun)
        y_sol, p_sol, r_sol, c_sol, u_sol, a_sol, w_sol = self.unpack(v_pol)
        y_round = (y_sol >= 0.5).astype(np.float64)

        # Recompute physical actions for blocks 0..5 from rounded y and continuous (p, r, c, u, a, w)
        Gmax_h = FULL_FLOW + p_sol * (FMAX_VAV - FULL_FLOW)
        dam_z = 0.1 + 0.9 * u_sol
        m_blk = y_round[:, self.z_to_ahu] * dam_z * Gmax_h[:, self.z_to_ahu]
        T0_z = self.C_m @ x0_m + bias
        sat_blk = np.full((J, na), 305.0)
        rh_blk = np.zeros((J, nz))
        for bi in range(min(6, J)):
            dam_sum = dam_z[bi] @ self.H_mat.T
            T_ret = (dam_z[bi] * T0_z) @ self.H_mat.T / dam_sum
            T_mix = r_sol[bi] * T_ret + (1.0 - r_sol[bi]) * T_out_b[bi]
            sp_c, _ = _softplus(T_mix - 285.0, 10.0)
            sat_blk[bi] = T_mix - c_sol[bi] * sp_c
            sp_td, _ = _softplus(TD - sat_blk[bi, self.z_to_ahu], 5.0)
            rh_blk[bi] = a_sol[bi] * RA * m_blk[bi] * sp_td

        Tw_blk = (310.0 + 40.0 * w_sol) if self.use_hws else np.full(J, 310.0)
        # Predicted block-0 energy cost (E and G) for fidelity check
        P_fan0 = float((m_blk[0] @ self.H_mat.T * (500.0 * Gmax_h[0] ** 2) * (2.0 - r_sol[0]) / FAN_EFF).sum())
        T_ret0 = (dam_z[0] * T0_z) @ self.H_mat.T / (dam_z[0] @ self.H_mat.T)
        T_mix0 = r_sol[0] * T_ret0 + (1.0 - r_sol[0]) * T_out_b[0]
        dTc0 = np.maximum(T_mix0 - sat_blk[0], 0.0)
        P_ch0 = float((RA * (m_blk[0] @ self.H_mat.T) * dTc0 / COP).sum())
        pred_E0 = float(wE_b[0] * (P_fan0 + P_ch0))
        pred_G0 = float(wG_b[0] * rh_blk[0].sum())

        solve_ms = (time.perf_counter() - t0) * 1000.0
        return dict(
            ok=True,
            obj=float(best_f),
            solve_ms=solve_ms,
            evals=int(eval_cnt[0]),
            y_blk=y_round,
            sat_blk=sat_blk,
            rec_blk=r_sol,
            m_blk=m_blk,
            rh_blk=rh_blk,
            Tw_blk=Tw_blk,
            pred_E0=pred_E0,
            pred_G0=pred_G0,
        )
