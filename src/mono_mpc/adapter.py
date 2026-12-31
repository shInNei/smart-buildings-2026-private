"""Exact sbsim action mapper for the standalone Monolithic MILP MPC.

Zero imports from rom_mpc_v5_clean.
Maps MILP block-0 decisions (y_h, sat_h, rec_h, m_z, q_rh_z, tws, y_p)
directly to sbsim continuous_action [-1, 1] and discrete_action {0, 1}.
"""
from __future__ import annotations

import re
import numpy as np

RA = 1.2 * 1006.0
TD = 308.15
KV = 4180e3 * 0.108 / 3600.0
UMAX = KV * np.sqrt(20.0) * 0.99


def _nat_key(t: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(t))]


class ActionAdapter:
    """Maps physical HVAC commands to exact sbsim action_spec arrays."""

    def __init__(self, md: dict) -> None:
        f = [str(q) for q in md["observation_field_names"]]
        ix = {q: i for i, q in enumerate(f)}
        za = md["zone_action_indices"]
        self.zones = sorted(za.keys(), key=_nat_key)
        self.nz = len(self.zones)
        asg = md["ahu_zone_assignments"]
        self.ahus = sorted(asg.keys(), key=_nat_key)
        self.na = len(self.ahus)

        no = lambda t: int(re.search(r"(\d+)$", str(t)).group(1))
        num_to_zi = {no(z): i for i, z in enumerate(self.zones)}
        self.Z = np.zeros(self.nz, dtype=np.int64)
        for a, h in enumerate(self.ahus):
            for r in asg[h]:
                self.Z[num_to_zi[no(r)]] = a

        self.ahu_zones = [np.where(self.Z == a)[0] for a in range(self.na)]

        # Action indices
        self.di = np.array([za[z]["supply_air_damper_percentage_command"] for z in self.zones], dtype=np.int64)
        self.vi = np.array([za[z]["reheat_valve_percentage_command"] for z in self.zones], dtype=np.int64)
        self.ti = np.array(md["temp_indices"], dtype=np.int64)
        pi = list(md["pressure_indices"])
        self.pi = np.array(pi[: self.na], dtype=np.int64)
        self.dpi = int(pi[self.na] if len(pi) > self.na else list(md["water_indices"])[1])
        self.ri = np.array(md["recirculation_indices"], dtype=np.int64)
        self.wi = int(list(md["water_indices"])[0])
        self.nc = int(md["n_continuous_action"])
        self.nd = int(md["n_discrete_action"])

        # Observation indices
        self.oT = np.array([ix[f"{z}_zone_air_temperature_sensor"] for z in self.zones], dtype=np.int64)
        self.oO = ix[f"ahs_{self.ahus[0]}_outside_air_temperature_sensor"]
        self.oW = ix["hws_supply_water_temperature_sensor"]
        self.oN = ix["num_occupants"]
        nm = md.get("observation_normalization_metadata", {}).get("zone_air_temperature_sensor", {})
        self.tm = float(nm.get("sample_mean", 295.0))
        self.ts = float(nm.get("sample_std", 5.0))

    def parse_obs(self, obs) -> tuple[np.ndarray, float, float, float]:
        o = np.asarray(obs, dtype=np.float64)
        T = o[self.oT]
        T = np.where((T > 150.0) & (T < 450.0), T, T * self.ts + self.tm)
        return T, float(o[self.oO]), float(o[self.oW]), float(round(o[self.oN]))

    def encode(
        self,
        y_ahu: np.ndarray,
        sat_ahu: np.ndarray,
        rec_ahu: np.ndarray,
        m_zone: np.ndarray,
        q_rh_zone: np.ndarray,
        tws: float,
        T_obs: np.ndarray,
        T_out: float,
        Tw_obs: float,
    ) -> tuple[dict, dict]:
        """Convert physical MILP block-0 commands to exact sbsim action dict + debug info."""
        on = (np.asarray(y_ahu, dtype=np.float64) >= 0.5)
        rec = np.clip(np.asarray(rec_ahu, dtype=np.float64), 0.0, 0.7)
        sat = np.clip(np.asarray(sat_ahu, dtype=np.float64), 285.0, 305.0)
        m_z = np.maximum(np.asarray(m_zone, dtype=np.float64), 0.0)
        q_rh = np.maximum(np.asarray(q_rh_zone, dtype=np.float64), 0.0)

        pr = np.full(self.na, 200.0, dtype=np.float64)
        dam = np.full(self.nz, 0.1, dtype=np.float64)
        u_req = np.zeros(self.nz, dtype=np.float64)
        T_sup_z = np.full(self.nz, 294.0, dtype=np.float64)
        fm_ahu = np.zeros(self.na, dtype=np.float64)

        for h in range(self.na):
            zs = self.ahu_zones[h]
            if not on[h]:
                m_z[zs] = 0.0
                q_rh[zs] = 0.0
                sat[h] = 305.0
                rec[h] = 0.7
                continue
            # Ensure airflow covers reheat discharge limit TD=308.15K
            fm = float(np.max(m_z[zs]))
            fm_ahu[h] = fm
            pr[h] = float(np.clip(2000.0 * (fm / 2.0) ** 2 * 1.0005, 200.0, 2000.0))
            gmax = 2.0 * np.sqrt(pr[h] / 2000.0)
            dam[zs] = np.clip(m_z[zs] / max(gmax, 1e-6), 0.1, 1.0)
            actual_m = dam[zs] * gmax
            m_tot = float(actual_m.sum())
            T_ret = float((actual_m * T_obs[zs]).sum() / max(m_tot, 1e-9))
            T_mix = rec[h] * T_ret + (1.0 - rec[h]) * T_out
            T_sup = min(T_mix, sat[h])
            if T_mix <= sat[h]:
                sat[h] = 305.0  # avoid unnecessary chiller rounding
            T_sup_z[zs] = T_sup
            # Cap reheat at physical coil & discharge-air limits
            q_cap_air = RA * actual_m * max(TD - T_sup, 0.0)
            q_cap_coil = UMAX * max(Tw_obs - T_sup, 0.1)
            q_rh[zs] = np.minimum(q_rh[zs], np.minimum(q_cap_air, q_cap_coil))
            u_req[zs] = q_rh[zs] / (KV * max(Tw_obs - T_sup, 1.0))

        has_rh = bool(q_rh.max() > 1.0)
        if has_rh:
            dp = float(np.clip(float(u_req.max()) ** 2 * 1.001, 0.02, 20.0))
            val = np.clip(u_req / np.sqrt(dp), 0.0, 1.0)
        else:
            dp = 0.0
            val = np.zeros(self.nz, dtype=np.float64)

        tws_c = float(np.clip(tws, 310.0, 350.0))

        c = np.zeros(self.nc, dtype=np.float64)
        d = np.zeros(self.nd, dtype=np.int32)
        c[self.ti] = (sat - 285.0) / 10.0 - 1.0
        c[self.pi] = pr / 1000.0 - 1.0
        c[self.ri] = 2.0 * rec - 1.0
        c[self.wi] = (tws_c - 310.0) / 20.0 - 1.0
        c[self.dpi] = dp / 10.0 - 1.0
        c[self.di] = 2.0 * dam - 1.0
        c[self.vi] = 2.0 * val - 1.0
        c = np.clip(c, -1.0, 1.0).astype(np.float32)

        d[: self.na] = on.astype(np.int32)
        d[self.na] = 1 if has_rh else 0

        # Compute actual net zone heat applied (W) for ROM state propagation
        q_net = np.zeros(self.nz, dtype=np.float64)
        for h in range(self.na):
            if not on[h]:
                continue
            zs = self.ahu_zones[h]
            gmax = 2.0 * np.sqrt(pr[h] / 2000.0)
            actual_m = dam[zs] * gmax
            q_net[zs] = RA * actual_m * (T_sup_z[zs] - T_obs[zs]) + q_rh[zs]

        return (
            {"continuous_action": c, "discrete_action": d},
            {
                "on": on,
                "fm": fm_ahu,
                "sat": sat,
                "rec": rec,
                "pr": pr,
                "dp": dp,
                "tws": tws_c,
                "q_net": q_net,
                "q_rh": q_rh,
            },
        )
