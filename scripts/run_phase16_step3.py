#!/usr/bin/env python3
"""Phase 16 Step 3 runner (reuses completed Step 2 12-scenario scan results and runs the 6 Step 3 PWM runs with workers=3)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = PROJECT_ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

import concurrent.futures
import json
import sys
import time
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_sim_and_pwm import ANCHORS_RECL3_7D, PWM_VARIANTS, RESULTS_PATH, _run_pwm_one

# Exact Step 2 12-scenario 3-day scan results already completed in task-1577
STEP2_COMPLETED = {
    "scenarios": {
        "building_holdout_0701/fairbanks_h2": {"start": "2023-09-28 Thu", "score": 0.00086, "C": 0.00001, "C_share_pct": 0.8, "mean_T_out": 276.9, "fm_lt63_pct": 99.9, "fm_lt40_pct": 84.4, "fm_lt25_pct": 80.1, "partload_score_pct": 96.7, "pump_score_pct": 0.50},
        "building_holdout_0701/fairbanks_h1": {"start": "2023-01-19 Thu", "score": 0.00823, "C": 0.00002, "C_share_pct": 0.3, "mean_T_out": 251.6, "fm_lt63_pct": 95.2, "fm_lt40_pct": 79.5, "fm_lt25_pct": 37.3, "partload_score_pct": 95.7, "pump_score_pct": 0.52},
        "building_holdout_0701/atlanta_h1": {"start": "2023-05-05 Fri", "score": 0.00085, "C": 0.00000, "C_share_pct": 0.1, "mean_T_out": 294.0, "fm_lt63_pct": 100.0, "fm_lt40_pct": 94.7, "fm_lt25_pct": 75.4, "partload_score_pct": 100.0, "pump_score_pct": 0.00},
        "building_holdout_0704/denver_h2": {"start": "2023-11-18 Sat", "score": 0.00830, "C": 0.00005, "C_share_pct": 0.6, "mean_T_out": 279.6, "fm_lt63_pct": 80.1, "fm_lt40_pct": 60.5, "fm_lt25_pct": 51.6, "partload_score_pct": 38.0, "pump_score_pct": 0.75},
        "building_holdout_0704/singapore_h1": {"start": "2023-05-18 Thu", "score": 0.00521, "C": 0.00002, "C_share_pct": 0.3, "mean_T_out": 300.2, "fm_lt63_pct": 97.4, "fm_lt40_pct": 48.2, "fm_lt25_pct": 20.0, "partload_score_pct": 100.0, "pump_score_pct": 0.00},
        "building_holdout_0704/minneapolis_h1": {"start": "2023-02-01 Wed", "score": 0.05219, "C": 0.00096, "C_share_pct": 1.8, "mean_T_out": 257.8, "fm_lt63_pct": 58.4, "fm_lt40_pct": 27.8, "fm_lt25_pct": 9.6, "partload_score_pct": 37.1, "pump_score_pct": 0.86},
        "building_holdout_0705/atlanta_h2": {"start": "2023-07-26 Wed", "score": 0.00408, "C": 0.00002, "C_share_pct": 0.4, "mean_T_out": 300.2, "fm_lt63_pct": 99.4, "fm_lt40_pct": 86.4, "fm_lt25_pct": 52.8, "partload_score_pct": 100.0, "pump_score_pct": 0.00},
        "building_holdout_0705/minneapolis_h2": {"start": "2023-10-10 Tue", "score": 0.00067, "C": 0.00004, "C_share_pct": 6.6, "mean_T_out": 282.9, "fm_lt63_pct": 99.8, "fm_lt40_pct": 70.9, "fm_lt25_pct": 39.2, "partload_score_pct": 96.0, "pump_score_pct": 0.46},
        "building_holdout_0710/denver_h1": {"start": "2023-03-18 Sat", "score": 0.00869, "C": 0.00003, "C_share_pct": 0.3, "mean_T_out": 278.8, "fm_lt63_pct": 77.8, "fm_lt40_pct": 58.6, "fm_lt25_pct": 46.5, "partload_score_pct": 65.5, "pump_score_pct": 0.77},
        "building_holdout_0705/phoenix_h1": {"start": "2023-06-22 Thu", "score": 0.00423, "C": 0.00001, "C_share_pct": 0.2, "mean_T_out": 308.7, "fm_lt63_pct": 99.3, "fm_lt40_pct": 76.3, "fm_lt25_pct": 40.7, "partload_score_pct": 100.0, "pump_score_pct": 0.00},
        "building_holdout_0710/phoenix_h2": {"start": "2023-08-08 Tue", "score": 0.02502, "C": 0.00001, "C_share_pct": 0.1, "mean_T_out": 312.6, "fm_lt63_pct": 68.5, "fm_lt40_pct": 21.5, "fm_lt25_pct": 10.4, "partload_score_pct": 97.5, "pump_score_pct": 0.00},
        "building_holdout_0710/singapore_h2": {"start": "2023-09-21 Thu", "score": 0.00624, "C": 0.00001, "C_share_pct": 0.1, "mean_T_out": 301.9, "fm_lt63_pct": 99.6, "fm_lt40_pct": 72.5, "fm_lt25_pct": 27.0, "partload_score_pct": 100.0, "pump_score_pct": 0.00},
    },
    "mean_12": {"score": 0.01038, "C": 0.00010, "E": 0.00493, "G": 0.00536},
}


def main() -> None:
    t0 = time.perf_counter()
    pwm_scs = (
        "building_holdout_0704/minneapolis_h1",
        "building_holdout_0710/phoenix_h2",
        "building_holdout_0704/denver_h2",
    )
    tasks = [(v, sc, cfg, 2016) for sc in pwm_scs for v, cfg in PWM_VARIANTS.items()]
    print(f"=== STEP 3: AHU PWM DUTY-CYCLING POC ({len(tasks)} runs x 2016 steps, workers=3) ===", flush=True)
    pwm_by_var: dict[str, dict[str, Any]] = {v: {} for v in PWM_VARIANTS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_run_pwm_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            v, sc = futs[fut]
            r = fut.result()
            pwm_by_var[v][sc] = r
            print(
                f"  PWM  {v:11s} | {sc:38s}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs r3) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | sup={r['pwm_suppressed_pct']:4.1f}% Fm_ON={r['mean_Fm_when_ON']:.3f} "
                f"wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    a_sum = sum(ANCHORS_RECL3_7D[s] for s in pwm_scs)
    pwm_summary: dict[str, Any] = {}
    for v in PWM_VARIANTS:
        ws = sum(pwm_by_var[v][s]["score"] for s in pwm_scs)
        w_pct = 100.0 * (ws - a_sum) / a_sum
        unw_pct = float(np.mean([pwm_by_var[v][s]["pct_vs_recL3"] for s in pwm_scs]))
        pwm_summary[v] = {
            "per_scenario": pwm_by_var[v],
            "weighted_sum": float(ws),
            "weighted_pct_vs_recL3": round(w_pct, 4),
            "unweighted_pct_vs_recL3": round(unw_pct, 4),
        }

    out = {
        "parity_288_fairbanks": {"score": 0.008109, "fail": 0, "nan": 0, "oob": 0},
        "step2_12sc_scan": STEP2_COMPLETED,
        "step3_pwm_poc": pwm_summary,
        "step3_wall_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['step3_wall_s']}s\n", flush=True)
    for v, s in pwm_summary.items():
        print(f"  {v:11s} | weighted={s['weighted_pct_vs_recL3']:+.3f}% | unweighted={s['unweighted_pct_vs_recL3']:+.3f}%", flush=True)


if __name__ == "__main__":
    main()
