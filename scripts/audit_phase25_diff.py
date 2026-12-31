#!/usr/bin/env python3
"""Phase 25 Step 1: rom_full 1-step MAE diagnosis, anchors, and 48-block forward/backward timing."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from src.mono_mpc.thermal import StandaloneThermalROM
from src.mono_mpc.adapter import ActionAdapter, RA
from scripts.bench_phase24_mono import extract_oracle_series


def main():
    p24 = json.loads((PROJECT_ROOT / "results" / "phase24_mono_milp_gate.json").read_text(encoding="utf-8"))
    print("=" * 90)
    print("3. EXACT DAY-2 & 3-DAY ANCHORS (results/phase24_mono_milp_gate.json)")
    print("=" * 90)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        ao = p24["anchors"][sc]["oracle_occ_wx"]
        ar = p24["anchors"][sc]["rec_L3"]
        print(f"  {sc}:")
        print(f"    v5_ora : Day2={ao['d2_tot']:.6f} | Days1-3={ao['d3_tot']:.6f} (C={ao['d3_C']:.5f}, E+G={ao['d3_EG']:.5f}) | PL={ao['pl_pct']:.1f}%")
        print(f"    rec_L3 : Day2={ar['d2_tot']:.6f} | Days1-3={ar['d3_tot']:.6f} (C={ar['d3_C']:.5f}, E+G={ar['d3_EG']:.5f}) | PL={ar['pl_pct']:.1f}%")

    for sc_id, regime in (("building_holdout_0704/minneapolis_h1", "heat"), ("building_holdout_0710/phoenix_h2", "cool")):
        print("\n" + "=" * 90)
        print(f"SCENARIO: {sc_id} ({regime})")
        print("=" * 90)
        sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)

        ad = ActionAdapter(md)
        rom = StandaloneThermalROM.from_sbsim(env, md, n_wall_modes=12)
        toa_t, N_occ, off_l, wE, wG = extract_oracle_series(env, ad.zones, ad.na, 100, pad=10)

        print(f"  1) rom_full dims: nx={rom.nx}, nz={rom.nz}, na={ad.na}, dtype={rom.A_d.dtype}")
        print(f"     A_d={rom.A_d.shape}, B_q={rom.B_q.shape}, C_z={rom.C_z.shape}, B_o={rom.B_o.shape} (Galerkin-Krylov dense)")

        # 2) Diagnose step 0,1,2,5,10 error: explicit q_net(T_obs) vs implicit q_net(T_next)
        # Note: diagonal 1-step air sensitivity Sd = diag(C_z @ B_q)
        Sd = np.diag(rom.C_z @ rom.B_q)
        rom_exp = StandaloneThermalROM(rom.A_d, rom.B_q, rom.B_o, rom.C_z, rom.zone_names, rom.zone_areas, rom.V_air, rom.n_basis)
        rom_exp.x = rom.x.copy()
        rom_imp = StandaloneThermalROM(rom.A_d, rom.B_q, rom.B_o, rom.C_z, rom.zone_names, rom.zone_areas, rom.V_air, rom.n_basis)
        rom_imp.x = rom.x.copy()

        T_sim, T_exp, T_imp = [], [], []
        for k in range(20):
            T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
            T_sim.append(T_obs)
            if regime == "heat":
                act, dbg = ad.encode(np.ones(ad.na), np.full(ad.na, 305.0), np.full(ad.na, 0.7),
                                     np.full(ad.nz, 0.8), np.full(ad.nz, 12000.0), 345.0, T_obs, toa_obs, Tw_obs)
            else:
                act, dbg = ad.encode(np.ones(ad.na), np.full(ad.na, 285.0), np.full(ad.na, 0.7),
                                     np.full(ad.nz, 0.8), np.zeros(ad.nz), 310.0, T_obs, toa_obs, Tw_obs)
            q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
            # Explicit
            T_exp.append(rom_exp.step(q_int + dbg["q_net"], toa_obs))
            # Implicit air-side coupling: T_free = C_z @ (A_d x + B_q (q_int + q_rh) + B_o toa)
            # Then q_air = G * (T_sup - T_next) => T_next = (T_free + Sd * G * T_sup) / (1 + Sd * G)
            G_z = np.zeros(ad.nz)
            T_sup_z = np.full(ad.nz, 294.0)
            for h in range(ad.na):
                zs = ad.ahu_zones[h]
                gmax = 2.0 * np.sqrt(dbg["pr"][h] / 2000.0)
                m_a = np.clip((act["continuous_action"][ad.di[zs]] + 1.0) * 0.5, 0.1, 1.0) * gmax
                G_z[zs] = RA * m_a
                T_ret = float((m_a * T_obs[zs]).sum() / max(m_a.sum(), 1e-9))
                T_mix = dbg["rec"][h] * T_ret + (1.0 - dbg["rec"][h]) * toa_obs
                T_sup_z[zs] = min(T_mix, dbg["sat"][h])
            x_free = rom_imp.A_d @ rom_imp.x + rom_imp.B_q @ (q_int + dbg["q_rh"]) + rom_imp.B_o * toa_obs
            T_free = rom_imp.C_z @ x_free
            q_air_imp = G_z * (T_sup_z - T_free) / (1.0 + Sd * G_z)
            T_imp.append(rom_imp.step(q_int + dbg["q_rh"] + q_air_imp, toa_obs))
            obs, _, _, _, _ = env.step(act)

        T_last, _, _, _ = ad.parse_obs(obs)
        T_sim.append(T_last)
        T_sim = np.array(T_sim); T_exp = np.array(T_exp); T_imp = np.array(T_imp)
        print("  2) Step-by-step MAE (exact 1-step sensor lag: T_pred[k] vs T_sim[k+2]):")
        for st in (0, 1, 2, 5, 10, 15):
            e_e = np.abs(T_exp[st] - T_sim[st + 2]).mean()
            e_i = np.abs(T_imp[st] - T_sim[st + 2]).mean()
            print(f"     step {st:2d}: explicit_MAE={e_e:.4f}K | implicit_MAE={e_i:.4f}K | sim_dT={T_sim[st+2].mean()-T_sim[0].mean():+.3f}K")

        # 4) Benchmark 1 forward + backward pass over J = 48 blocks (dense A_b vs exact full-rank modal lam)
        J = 48
        blks = [1] * 6 + [3] * 14 + [6] * 16 + [12] * 12
        eigvals, eigvecs = np.linalg.eig(rom.A_d)
        lam = eigvals.real
        P = eigvecs.real
        P_inv = np.linalg.inv(P)
        C_m = np.ascontiguousarray(rom.C_z @ P)
        Bq_m = np.ascontiguousarray(P_inv @ rom.B_q)
        Bo_m = np.ascontiguousarray(P_inv @ rom.B_o)
        lam_b = np.array([lam ** L for L in blks])
        geo_b = np.array([np.where(np.abs(1.0 - lam) > 1e-9, (1.0 - lam ** L) / (1.0 - lam), float(L)) for L in blks])

        x0_m = P_inv @ rom.x
        Q = np.zeros((J, rom.nz), dtype=np.float64)
        T_out_b = np.full(J, 280.0)
        # Warm up
        X = np.empty((J, rom.nx))
        L_adj = np.empty((J, rom.nx))
        for _ in range(5):
            U = Q @ Bq_m.T + np.outer(T_out_b, Bo_m)
            x = x0_m
            for t in range(J):
                x = lam_b[t] * x + geo_b[t] * U[t]
                X[t] = x
            T_z = X @ C_m.T
            gT = T_z - 295.0
            S = gT @ C_m
            l = np.zeros(rom.nx)
            for t in range(J - 1, -1, -1):
                l = S[t] + (lam_b[t + 1] * l if t < J - 1 else 0.0)
                L_adj[t] = geo_b[t] * l
            gQ = L_adj @ Bq_m

        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            U = Q @ Bq_m.T + np.outer(T_out_b, Bo_m)
            x = x0_m
            for t in range(J):
                x = lam_b[t] * x + geo_b[t] * U[t]
                X[t] = x
            T_z = X @ C_m.T
            gT = T_z - 295.0
            S = gT @ C_m
            l = np.zeros(rom.nx)
            for t in range(J - 1, -1, -1):
                l = S[t] + (lam_b[t + 1] * l if t < J - 1 else 0.0)
                L_adj[t] = geo_b[t] * l
            gQ = L_adj @ Bq_m
            times.append((time.perf_counter() - t0) * 1000.0)
        print(f"  4) 48-block FULL-RANK modal fwd+bwd (nx={rom.nx}, float64): mean={np.mean(times):.3f} ms, p95={np.percentile(times, 95):.3f} ms")
        env.close()


if __name__ == "__main__":
    main()
