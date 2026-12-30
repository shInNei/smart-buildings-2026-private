#!/usr/bin/env python3
"""Phase 20 Step 4: Clone sub_rom_mpc_rec_L3.ipynb -> sub_rom_mpc_rec_L3_cpwm_hpwm.ipynb
with ONLY the verified winning cpwm_63_m05 + hpwm_63_m05 change, print full unified diff,
run ast.parse, and run dual 288-step smoke test directly from notebook cells on
0701/fairbanks_h1 and 0710/phoenix_h2 (also verifying sup_h == 0 on phoenix_h2).
"""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import difflib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_NB = PROJECT_ROOT / "submissions" / "sub_rom_mpc_rec_L3.ipynb"
DST_NB = PROJECT_ROOT / "submissions" / "sub_rom_mpc_rec_L3_cpwm_hpwm.ipynb"


def _cell_text(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _set_cell_text(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def build_notebook() -> None:
    nb_src = json.loads(SRC_NB.read_text(encoding="utf-8"))
    nb_dst = copy.deepcopy(nb_src)

    meta_k = nb_dst.setdefault("metadata", {}).setdefault("kaggle", {})
    meta_k["isInternetEnabled"] = False
    meta_k["isGpuEnabled"] = False

    patched_dispatch = False
    patched_controller = False

    for cell in nb_dst.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        cell["outputs"] = []
        cell["execution_count"] = None
        txt = _cell_text(cell)

        if "%%writefile layers/dispatch.py" in txt:
            old_init = "    def __init__(s,M): s.M=M\n    def act(s,x,T,wat,toa0,toa1,gains,Lo,Hi,W,wE,wG,qs,mu,ka,ahead):"
            new_init = "    def __init__(s,M): s.M=M; s.last_cpwm_sup=0; s.last_hpwm_sup=0\n    def act(s,x,T,wat,toa0,toa1,gains,Lo,Hi,W,wE,wG,qs,mu,ka,ahead,cpwm_cfg=None,hpwm_cfg=None):"
            assert old_init in txt, "dispatch.py init/act not found"
            txt = txt.replace(old_init, new_init, 1)

            old_tail = "            G=np.where(run,np.where(least,.1*Gmax,np.minimum(G,Gmax)),0.); mix,ts=supply(); R=np.minimum(R,coil())\n        s.pred=M.respond(G,ts,R,Tf)"
            new_tail = (
                "            G=np.where(run,np.where(least,.1*Gmax,np.minimum(G,Gmax)),0.); mix,ts=supply(); R=np.minimum(R,coil())\n"
                "        s.last_cpwm_sup=0; s.last_hpwm_sup=0\n"
                "        if cpwm_cfg is not None and on.any():\n"
                "            cpwm_fm_lo,cpwm_margin_k,cpwm_emp_tol_k,cur_hr,n_obs,is_work,emp_w_hi=cpwm_cfg\n"
                "            changed=False\n"
                "            for h in range(na):\n"
                "                if not on[h]: continue\n"
                "                zm=(Z==h); Fm_h=float(G[zm].max())/RA\n"
                "                if not (0.<Fm_h<cpwm_fm_lo): continue\n"
                "                if not (toa0>float(T[zm].mean())+.5 and float(Q[zm].sum())<-10. and float(R[zm].sum())<=1.): continue\n"
                "                occ_m=zm&(n_obs>.5)\n"
                "                if occ_m.any() and bool(np.any(Tf[occ_m]>Hi[occ_m]-cpwm_margin_k)): continue\n"
                "                emp_m=zm&(n_obs<=.5)&emp_w_hi\n"
                "                if emp_m.any() and bool(np.any(Tf[emp_m]>Hi[emp_m]+cpwm_emp_tol_k)): continue\n"
                "                if is_work and (5.75<=cur_hr<6.25) and bool(np.any(Tf[zm]>Hi[zm]-cpwm_margin_k)): continue\n"
                "                on[h]=False; G[zm]=0.; R[zm]=0.; Q[zm]=0.; s.last_cpwm_sup+=1; changed=True\n"
                "            if changed: mix,ts=supply()\n"
                "        if hpwm_cfg is not None and on.any():\n"
                "            hpwm_fm_lo,hpwm_margin_k,hpwm_emp_tol_k,cur_hr,n_obs,emp_w_lo=hpwm_cfg\n"
                "            if 7.<=cur_hr<20.:\n"
                "                changed=False\n"
                "                for h in range(na):\n"
                "                    if not on[h]: continue\n"
                "                    zm=(Z==h); Fm_h=float(G[zm].max())/RA\n"
                "                    if not (0.<Fm_h<hpwm_fm_lo): continue\n"
                "                    if not (toa0<float(T[zm].mean())-.5 and float(R[zm].sum())>1. and float(Q[zm].sum())>10.): continue\n"
                "                    if bool(np.any(T[zm]<Lo[zm])): continue\n"
                "                    occ_m=zm&(n_obs>.5)\n"
                "                    if occ_m.any() and bool(np.any(Tf[occ_m]<Lo[occ_m]+hpwm_margin_k)): continue\n"
                "                    emp_m=zm&(n_obs<=.5)&emp_w_lo\n"
                "                    if emp_m.any() and bool(np.any(Tf[emp_m]<Lo[emp_m]-hpwm_emp_tol_k)): continue\n"
                "                    on[h]=False; G[zm]=0.; R[zm]=0.; Q[zm]=0.; s.last_hpwm_sup+=1; changed=True\n"
                "                if changed: mix,ts=supply()\n"
                "        s.pred=M.respond(G,ts,R,Tf)"
            )
            assert old_tail in txt, "dispatch.py tail not found"
            txt = txt.replace(old_tail, new_tail, 1)
            _set_cell_text(cell, txt)
            patched_dispatch = True

        elif "%%writefile layers/controller.py" in txt:
            old_cfg = "recourse=True,rec_lag=3.,rec_beta=1.,rec_blend=0.)"
            new_cfg = (
                "recourse=True,rec_lag=3.,rec_beta=1.,rec_blend=0.,\n"
                "         cpwm=True,cpwm_fm_lo=.632,cpwm_margin_k=.05,cpwm_emp_tol_k=.15,\n"
                "         hpwm=True,hpwm_fm_lo=.632,hpwm_margin_k=.05,hpwm_emp_tol_k=.15)"
            )
            assert old_cfg in txt, "controller.py CFG recourse line not found"
            txt = txt.replace(old_cfg, new_cfg, 1)

            old_dec = (
                "            d_lo=np.maximum(0.,Lo-T); d_hi=np.maximum(0.,T-Hi); W=np.minimum(np.where(d_lo>=d_hi,W_lo+Wq_lo*d_lo,W_hi+Wq_hi*d_hi),COMFORT)\n"
                "        else:\n"
                "            (Lo,),(Hi,),(W,)=s.band([k+1]); Lo=Lo+cfg['margin']-np.minimum(s.bias,0); Hi=Hi-cfg['margin']-np.maximum(s.bias,0)\n"
                "            if s.work[k+1] and 6<=s.hour[k+1]<13 and not s.certain(k): Hi=Hi-cfg['arrivals']*PERSON*np.diag(M.heat)*(s.people([k])[0][0]<s.perz-.2)\n"
                "        if s.plan is not None:      # planned heat and its price. What this step itself does to comfort and airflow is counted below, so that its part of the price is left out\n"
                "            Q,t,m,own,_=s.plan; j=np.searchsorted(t,k+1)-1; qs=Q[j].astype(float); mu=(m[j]-(own[j]/(t[j+1]-t[j]) if j<len(own) else 0)).astype(float)\n"
                "            i=slice(j,max(np.searchsorted(t,k+288),j+1)); ahead=(np.maximum(Q[i],0)*(np.maximum(TD-s.air[i],0)/(TD-COLD))[:,None],s.air[i],np.diff(t)[i]*1.,t[i]<k+16)      # duty of the reheat coils in the next 24 hours: they also warm the supply air up to the room\n"
                "        return s.E.act(x,T,wat,toa,toa1,s.gains([k])[0],Lo,Hi,W,s.wE[k+1],s.wG[k+1],qs,mu,s.wG[k+1]*M.own/cfg['theta'],ahead)"
            )
            new_dec = (
                "            d_lo=np.maximum(0.,Lo-T); d_hi=np.maximum(0.,T-Hi); W=np.minimum(np.where(d_lo>=d_hi,W_lo+Wq_lo*d_lo,W_hi+Wq_hi*d_hi),COMFORT)\n"
                "            emp_w_hi=(W_hi>0.)|(Wq_hi>0.); emp_w_lo=(W_lo>0.)|(Wq_lo>0.)\n"
                "        else:\n"
                "            (Lo,),(Hi,),(W,)=s.band([k+1]); Lo=Lo+cfg['margin']-np.minimum(s.bias,0); Hi=Hi-cfg['margin']-np.maximum(s.bias,0)\n"
                "            if s.work[k+1] and 6<=s.hour[k+1]<13 and not s.certain(k): Hi=Hi-cfg['arrivals']*PERSON*np.diag(M.heat)*(s.people([k])[0][0]<s.perz-.2)\n"
                "            emp_w_hi=(W>0.); emp_w_lo=(W>0.)\n"
                "        if s.plan is not None:      # planned heat and its price. What this step itself does to comfort and airflow is counted below, so that its part of the price is left out\n"
                "            Q,t,m,own,_=s.plan; j=np.searchsorted(t,k+1)-1; qs=Q[j].astype(float); mu=(m[j]-(own[j]/(t[j+1]-t[j]) if j<len(own) else 0)).astype(float)\n"
                "            i=slice(j,max(np.searchsorted(t,k+288),j+1)); ahead=(np.maximum(Q[i],0)*(np.maximum(TD-s.air[i],0)/(TD-COLD))[:,None],s.air[i],np.diff(t)[i]*1.,t[i]<k+16)      # duty of the reheat coils in the next 24 hours: they also warm the supply air up to the room\n"
                "        cpwm_cfg=(cfg['cpwm_fm_lo'],cfg['cpwm_margin_k'],cfg['cpwm_emp_tol_k'],float(s.hour[k]),s.n,bool(s.work[k]),emp_w_hi) if cfg['cpwm'] else None\n"
                "        hpwm_cfg=(cfg['hpwm_fm_lo'],cfg['hpwm_margin_k'],cfg['hpwm_emp_tol_k'],float(s.hour[k]),s.n,emp_w_lo) if cfg['hpwm'] else None\n"
                "        return s.E.act(x,T,wat,toa,toa1,s.gains([k])[0],Lo,Hi,W,s.wE[k+1],s.wG[k+1],qs,mu,s.wG[k+1]*M.own/cfg['theta'],ahead,cpwm_cfg=cpwm_cfg,hpwm_cfg=hpwm_cfg)"
            )
            assert old_dec in txt, "controller.py decide() block not found"
            txt = txt.replace(old_dec, new_dec, 1)
            _set_cell_text(cell, txt)
            patched_controller = True

    assert patched_dispatch and patched_controller
    DST_NB.write_text(json.dumps(nb_dst, indent=1) + "\n", encoding="utf-8")

    forbidden = ("MatCache", "adam_decay_occ", "adam_jitter", "fine_prestart", "rec_adap", "rec_l_delay", "st_mpc", "bpwm", "soft_hol", "rec_jensen")
    src_lines_all: list[str] = []
    dst_lines_all: list[str] = []
    for idx, (c1, c2) in enumerate(zip(nb_src["cells"], nb_dst["cells"])):
        if c1.get("cell_type") != "code":
            continue
        t1, t2 = _cell_text(c1), _cell_text(c2)
        for tok in forbidden:
            assert tok not in t2, f"Forbidden token {tok} in cell {idx}"
        py_code = "\n".join(ln for ln in t2.splitlines() if not ln.lstrip().startswith(("%", "!")))
        ast.parse(py_code)
        src_lines_all.extend([f"[cell {idx}] {l}" for l in t1.splitlines(keepends=True)])
        dst_lines_all.extend([f"[cell {idx}] {l}" for l in t2.splitlines(keepends=True)])

    print("=== UNIFIED DIFF: sub_rom_mpc_rec_L3.ipynb -> sub_rom_mpc_rec_L3_cpwm_hpwm.ipynb ===", flush=True)
    diff = list(difflib.unified_diff(src_lines_all, dst_lines_all, fromfile="sub_rom_mpc_rec_L3.ipynb", tofile="sub_rom_mpc_rec_L3_cpwm_hpwm.ipynb", n=2))
    print("".join(diff), flush=True)
    print(f"AST parse OK, zero forbidden tokens, file size = {DST_NB.stat().st_size:,} bytes", flush=True)


def _smoke_from_nb(sc: str) -> dict:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "numba"))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    nb = json.loads(DST_NB.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        layers_dir = Path(td) / "layers"
        layers_dir.mkdir()
        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            txt = _cell_text(cell)
            lines = txt.splitlines()
            if lines and lines[0].startswith("%%writefile layers/"):
                fname = lines[0].split("layers/", 1)[1].strip()
                (layers_dir / fname).write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
        sys.path.insert(0, str(layers_dir))
        import guard
        import memory
        import controller
        assert memory.Memory.enabled is False
        assert controller.CFG["cpwm"] is True and controller.CFG["hpwm"] is True

        from smart_buildings import evaluate
        import numpy as np

        cdir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc
        env = evaluate.load_hybrid_environment(cdir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        cap = [None]
        orig_cr = env.reward_function.compute_reward
        def _spy(ri):
            rr = orig_cr(ri); cap[0] = rr; return rr
        env.reward_function.compute_reward = _spy
        obs, _ = env.reset()
        meta = evaluate.create_building_meta_data(env, cdir)
        spec = env.action_spec()
        core = guard.Guarded(meta, spec)
        rf = env.reward_function
        w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
        w_sum = w_p + w_e + w_c
        c_sum = e_sum = g_sum = 0.0
        nan_cnt = oob_cnt = sup_c = sup_h = 0
        t0 = time.perf_counter()
        for _ in range(288):
            raw_act = core.get_action(obs)
            act = evaluate.validate_action(raw_act, spec)
            ca, da = act["continuous_action"], act["discrete_action"]
            if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
                nan_cnt += 1
            if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
                oob_cnt += 1
            if core.main is not None and getattr(core.main, "E", None) is not None:
                sup_c += int(core.main.E.last_cpwm_sup)
                sup_h += int(core.main.E.last_hpwm_sup)
            obs, _, term, trunc, _ = env.step(act)
            rr = cap[0]
            c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
            e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
            g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
            if term or trunc:
                break
        return {
            "scenario": sc,
            "score": round((c_sum + e_sum + g_sum) / 288, 6),
            "C": round(c_sum / 288, 6),
            "sup_c": sup_c,
            "sup_h": sup_h,
            "fail": int(core.fail),
            "nan": int(nan_cnt),
            "oob": int(oob_cnt),
            "wall_s": round(time.perf_counter() - t0, 1),
        }


if __name__ == "__main__":
    build_notebook()
    print("\n=== DUAL 288-STEP NOTEBOOK SMOKE TEST (workers=2) ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(_smoke_from_nb, ["building_holdout_0701/fairbanks_h1", "building_holdout_0710/phoenix_h2"]))
    for r in res:
        print(f"  [NB SMOKE] {r['scenario']}: score={r['score']:.6f} C={r['C']:.6f} sup_c={r['sup_c']} sup_h={r['sup_h']} fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']} ({r['wall_s']}s)", flush=True)
        assert r["fail"] == 0 and r["nan"] == 0 and r["oob"] == 0
    assert res[1]["sup_h"] == 0, f"Expected sup_h == 0 on phoenix_h2, got {res[1]['sup_h']}"
