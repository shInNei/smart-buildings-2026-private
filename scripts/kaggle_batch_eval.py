#!/usr/bin/env python3
"""Lightweight Kaggle CPU notebook runner for sharded holdout_gen evaluation.

Assumes the local starter-kit repo (excluding .venv, results, .git, .cache) has
been uploaded as a private Kaggle Dataset and attached to the notebook.

Example inside a Kaggle notebook cell:
    !python /kaggle/input/smart-buildings-repo/scripts/kaggle_batch_eval.py \
        --policy v1_analytic --split holdout_gen --shard 0/3 --workers 4

Local zip bundle command (run from starter-kit/ parent or inside starter-kit/):
    python scripts/kaggle_batch_eval.py --print-zip-cmd
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ZIP_CMD_POWERSHELL = (
    'tar -a -cf smart_buildings_repo.zip '
    '--exclude=".venv" --exclude="results" --exclude=".git" '
    '--exclude=".cache" --exclude="submissions" --exclude="__pycache__" '
    '-C starter-kit .'
)


def find_repo_root() -> Path:
    here = Path(__file__).resolve().parents[1]
    if (here / "scripts" / "harness.py").exists():
        return here
    for cand in Path("/kaggle/input").rglob("scripts/harness.py"):
        return cand.parents[1]
    raise FileNotFoundError("Could not locate starter-kit repo root containing scripts/harness.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="v1_analytic", help="Policy key or 'module:ClassName'.")
    ap.add_argument("--split", default="holdout_gen", choices=("train30", "holdout_gen", "stress_gen"))
    ap.add_argument("--shard", default="0/3", help="Shard spec 'k/N', e.g. '0/3'.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (Kaggle CPU has 4 vCPUs).")
    ap.add_argument("--steps", type=int, default=8641, help="Steps per episode (default: 8641).")
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory for shard JSON.")
    ap.add_argument("--print-zip-cmd", action="store_true", help="Print the 1-line zip command and exit.")
    args = ap.parse_args()

    if args.print_zip_cmd:
        print(ZIP_CMD_POWERSHELL)
        return 0

    repo_root = find_repo_root()
    shard_k, shard_n = args.shard.split("/")
    safe_pol = args.policy.replace(":", "_").replace(".", "_")
    out_dir = args.out_dir if args.out_dir.exists() else (repo_root / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.split}_{safe_pol}_shard{shard_k}of{shard_n}.json"

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[var] = "1"
    env.setdefault("NUMBA_CACHE_DIR", str(out_dir / ".numba_cache"))
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "harness.py"),
        "--split",
        args.split,
        "--policies",
        args.policy,
        "--shard",
        args.shard,
        "--workers",
        str(args.workers),
        "--steps",
        str(args.steps),
        "--save-json",
        str(out_json),
    ]
    print("Repo root :", repo_root, flush=True)
    print("Output    :", out_json, flush=True)
    print("Command   :", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(repo_root), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
