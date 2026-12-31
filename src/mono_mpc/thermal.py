"""Standalone low-order thermal ROM extracted directly from sbsim FiniteDifferenceSolver.

Zero imports from rom_mpc_v5_clean.
Builds a compact discrete-time linear model (dt = 300 s):
    x_{k+1} = A_d x_k + B_q q_k + B_o T_out_k
    T_zone_k = C_z x_k
via Galerkin projection of sbsim's exact sparse 2-node (air/wall + interior mass)
backward-Euler system onto zone-air indicators + Krylov/POD wall modes.
"""
from __future__ import annotations

import re
import numpy as np
import scipy.sparse as sp


def _nat_key(t: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(t))]


class StandaloneThermalROM:
    """Compact linear discrete-time thermal model for monolithic MILP MPC."""

    def __init__(
        self,
        A_d: np.ndarray,
        B_q: np.ndarray,
        B_o: np.ndarray,
        C_z: np.ndarray,
        zone_names: list[str],
        zone_areas: np.ndarray,
        V_air: np.ndarray,
        n_basis: int,
        T_init: float = 294.0,
    ) -> None:
        self.A_d = A_d.astype(np.float64)
        self.B_q = B_q.astype(np.float64)
        self.B_o = B_o.astype(np.float64)
        self.C_z = C_z.astype(np.float64)
        self.zone_names = zone_names
        self.nz = len(zone_names)
        self.nx = A_d.shape[0]
        self.zone_areas = zone_areas.astype(np.float64)
        self.V_air = V_air
        self.n_basis = n_basis
        self.x = self.uniform_state(T_init)
        self.bias = np.zeros(self.nz, dtype=np.float64)
        # Precompute block powers for common block lengths
        self._blk_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def uniform_state(self, T_val: float) -> np.ndarray:
        """State vector corresponding to uniform temperature T_val everywhere."""
        # xi = V^T * (T_val * 1_N), eta = V^T * (T_val * 1_N)
        v_sum = self.V_air.sum(axis=0) * T_val
        return np.concatenate([v_sum, v_sum])

    def reset(self, T_val: float = 294.0) -> None:
        self.x = self.uniform_state(T_val)
        self.bias[:] = 0.0

    def block_matrices(self, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (A_L, Bq_L, Bo_L) for L constant-input 5-min steps."""
        if L not in self._blk_cache:
            A_L = np.eye(self.nx, dtype=np.float64)
            S_L = np.zeros((self.nx, self.nx), dtype=np.float64)
            for _ in range(L):
                S_L = S_L @ self.A_d + np.eye(self.nx, dtype=np.float64)
                A_L = A_L @ self.A_d
            self._blk_cache[L] = (A_L, S_L @ self.B_q, S_L @ self.B_o)
        return self._blk_cache[L]

    def step(self, q_total_w: np.ndarray, T_out: float) -> np.ndarray:
        """Advance state by 1 step (300 s) and return predicted zone temperatures."""
        self.x = self.A_d @ self.x + self.B_q @ q_total_w + self.B_o * T_out
        return self.C_z @ self.x

    def anchor_state(self, T_obs: np.ndarray, gain: float = 0.5) -> None:
        """Re-anchor air-mode temperatures to observed sbsim T_obs + update residual bias."""
        T_pred = self.C_z @ self.x
        err = T_obs - T_pred
        # Project error onto the first r air modes via minimum-norm lstsq
        C_a = self.C_z[:, : self.n_basis]
        dx_a = np.linalg.lstsq(C_a, err, rcond=None)[0]
        self.x[: self.n_basis] += gain * dx_a
        self.bias = 0.85 * self.bias + 0.15 * np.clip(err, -0.5, 0.5)

    @classmethod
    def from_sbsim(cls, env, md: dict, n_wall_modes: int = 20) -> "StandaloneThermalROM":
        """Build standalone ROM directly from sbsim's FiniteDifferenceSolver sparse matrices."""
        sim = env.building.simulator
        slv = sim._solver
        bld = sim.building
        h_conv = float(sim._weather_controller.get_air_convection_coefficient(sim._current_timestamp))

        # Ensure factorization is ready at h_conv
        M_step = slv.matrix(h_conv)
        if slv._factorization is None or slv._factorized_at != h_conv:
            M_lu = sp.linalg.splu(M_step)
        else:
            M_lu = slv._factorization

        solved = slv._solved
        N_s = len(solved)
        inv_map = np.full(bld.temp.size, -1, dtype=np.int64)
        inv_map[solved] = np.arange(N_s, dtype=np.int64)

        # Zone ordering matching building_meta_data['zone_action_indices']
        za = md["zone_action_indices"]
        zones_ordered = sorted(za.keys(), key=_nat_key)
        nz = len(zones_ordered)
        room_dict = bld.room_dict
        room_names = [rn for rn in room_dict if rn not in ("exterior_space", "interior_wall")]

        # Map metadata zone name -> room_dict key
        z_to_room = {}
        for zn in zones_ordered:
            if zn in room_names:
                z_to_room[zn] = zn
            else:
                m = re.search(r"(\d+)$", str(zn))
                num = m.group(1) if m else ""
                cand = [
                    rn for rn in room_names
                    if re.search(r"(\d+)$", str(rn)) and re.search(r"(\d+)$", str(rn)).group(1) == num
                ]
                z_to_room[zn] = cand[0]

        n_cols = bld.temp.shape[1]
        cv_m = float(bld.cv_size_cm) / 100.0
        cv_area = cv_m * cv_m

        # Build zone-average sensing matrix S (nz x N_s) and uniform heat input B_u (N_s x nz)
        S_rows, S_cols, S_vals = [], [], []
        B_rows, B_cols, B_vals = [], [], []
        zone_areas = np.zeros(nz, dtype=np.float64)
        V_zone = np.zeros((N_s, nz), dtype=np.float64)

        for zi, zn in enumerate(zones_ordered):
            coords = np.asarray(room_dict[z_to_room[zn]], dtype=np.int64)
            flat = coords[:, 0] * n_cols + coords[:, 1]
            s_idx = inv_map[flat]
            s_idx = s_idx[s_idx >= 0]
            ncv = len(s_idx)
            zone_areas[zi] = ncv * cv_area
            S_rows.extend([zi] * ncv)
            S_cols.extend(s_idx.tolist())
            S_vals.extend([1.0 / ncv] * ncv)
            B_rows.extend(s_idx.tolist())
            B_cols.extend([zi] * ncv)
            B_vals.extend([1.0 / ncv] * ncv)
            V_zone[s_idx, zi] = 1.0 / np.sqrt(ncv)

        S_mat = sp.csc_matrix((S_vals, (S_rows, S_cols)), shape=(nz, N_s))
        B_mat = sp.csc_matrix((B_vals, (B_rows, B_cols)), shape=(N_s, nz))

        g_amb = slv.ambient_conductance(h_conv) + slv._dirichlet_conductance
        C_a = slv._capacitance_rate
        G_m = slv._mass_coupling
        # On wall CVs where G_m == 0, a_ret=a_gain=0 in sbsim; set a_ret=1 there so a_ret+a_gain=1 everywhere
        # (wall eta has G_m=0 so it never couples back into air T, while preserving exact uniform-T conservation!)
        a_ret = np.where(G_m > 0.0, slv._mass_retained, 1.0)
        a_gain = slv._mass_gained

        # Build multi-timescale coupled (air+wall) Krylov subspace WITHOUT forcing
        # piecewise-constant room air. This captures both exterior-wall and in-room gradients!
        K_cond = (M_step - sp.diags(C_a + G_m)).tocsc()
        amb_snaps = []
        zone_snaps = []
        ones_q = np.asarray(B_mat.sum(axis=1)).ravel()
        for shift in (1.0, 0.1, 0.01, 0.002):
            lu_s = M_lu if shift == 1.0 else sp.linalg.splu((K_cond + sp.diags(shift * (C_a + G_m))).tocsc())
            va = lu_s.solve(g_amb)
            amb_snaps.append(va)
            amb_snaps.append(lu_s.solve(C_a * va))
            vq = lu_s.solve(ones_q)
            amb_snaps.append(vq)
            if shift >= 0.01:
                for zi in range(nz):
                    rhs = np.zeros(N_s, dtype=np.float64)
                    rhs[V_zone[:, zi] > 0] = 1.0 / (V_zone[:, zi] > 0).sum()
                    zone_snaps.append(lu_s.solve(rhs))

        # 1) Exact constant vector 1_N (guarantees exact steady-state conservation)
        v_one = np.ones((N_s, 1), dtype=np.float64) / np.sqrt(N_s)
        # 2) Orthonormalize ambient + uniform-heat Krylov snapshots (all ~9 kept!)
        A_raw = np.column_stack(amb_snaps)
        A_orth = A_raw - v_one @ (v_one.T @ A_raw)
        A_n = np.linalg.norm(A_orth, axis=0)
        A_orth = A_orth[:, A_n > 1e-12] / A_n[A_n > 1e-12]
        Ua, sa, _ = np.linalg.svd(A_orth, full_matrices=False)
        Va = Ua[:, sa > 1e-7 * sa[0]]
        V_base = np.column_stack([v_one, Va])

        # 3) Orthonormalize per-zone 1-step/multi-shift responses against V_base
        Z_raw = np.column_stack(zone_snaps)
        Z_orth = Z_raw - V_base @ (V_base.T @ Z_raw)
        Z_n = np.linalg.norm(Z_orth, axis=0)
        Z_orth = Z_orth[:, Z_n > 1e-12] / Z_n[Z_n > 1e-12]
        Uz, sz, _ = np.linalg.svd(Z_orth, full_matrices=False)
        k_z = min(nz + n_wall_modes, int(np.sum(sz > 1e-5 * sz[0])))
        V = np.column_stack([V_base, Uz[:, :k_z]])
        r = V.shape[1]

        # Galerkin projection of exact 2-node backward-Euler step onto V
        M_r = V.T @ (M_step @ V)
        Ca_r = (V.T * C_a) @ V
        Gm_r = (V.T * G_m) @ V
        ar_r = (V.T * a_ret) @ V
        ag_r = (V.T * a_gain) @ V
        gb_r = V.T @ g_amb
        Bq_r = V.T @ B_mat.toarray()

        M_inv_Ca = np.linalg.solve(M_r, Ca_r)
        M_inv_Gm = np.linalg.solve(M_r, Gm_r)
        M_inv_gb = np.linalg.solve(M_r, gb_r)
        M_inv_Bq = np.linalg.solve(M_r, Bq_r)

        nx = 2 * r
        A_d = np.zeros((nx, nx), dtype=np.float64)
        A_d[:r, :r] = M_inv_Ca
        A_d[:r, r:] = M_inv_Gm
        A_d[r:, :r] = ag_r @ M_inv_Ca
        A_d[r:, r:] = ar_r + ag_r @ M_inv_Gm

        B_q = np.zeros((nx, nz), dtype=np.float64)
        B_q[:r, :] = M_inv_Bq
        B_q[r:, :] = ag_r @ M_inv_Bq

        B_o = np.zeros(nx, dtype=np.float64)
        B_o[:r] = M_inv_gb
        B_o[r:] = ag_r @ M_inv_gb

        C_z = np.zeros((nz, nx), dtype=np.float64)
        C_z[:, :r] = S_mat @ V

        rom = cls(A_d, B_q, B_o, C_z, zones_ordered, zone_areas, V, r)
        rom.x = rom.uniform_state(float(bld.temp[bld.floor_plan == 0].mean()))
        return rom

    def uniform_state(self, T_val: float) -> np.ndarray:
        v_sum = self.V_air.sum(axis=0) * T_val
        return np.concatenate([v_sum, v_sum])
