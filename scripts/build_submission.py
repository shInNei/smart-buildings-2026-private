#!/usr/bin/env python3
"""Build a self-contained offline Kaggle submission script/notebook.

Reads the clean modular policy source from ``smart_buildings/policies/v1_hml.py``
and emits a single standalone offline Kaggle submission file wired to:

    SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=COMPETITION_DATA_FOLDER
    )

For ``--variant v1_analytic`` (default) and ``--variant v1_base``, all simulator-twin
subprocess code is stripped cleanly so the submission is lightweight, fast, and
strictly offline.

Usage:
    python scripts/build_submission.py --variant v1_analytic
    python scripts/build_submission.py --variant v1_analytic --out submissions/sub_v1_analytic.py --ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1_SOURCE = PROJECT_ROOT / "smart_buildings" / "policies" / "v1_hml.py"
DEFAULT_OUT_DIR = PROJECT_ROOT / "submissions"

VARIANT_CLASS = {
    "v1_base": "V1BasePolicy",
    "v1_analytic": "V1AnalyticPolicy",
    "v2_slab65_cool": "V2Slab65CoolPolicy",
    "v1_full": "V1FullPolicy",
}

HEADER_TEMPLATE = '''"""Self-contained offline Kaggle submission for NeurIPS 2026 Smart Buildings.

Variant: {variant}
Generated automatically by scripts/build_submission.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

COMPETITION_DATA_FOLDER = "/kaggle/input/competitions/neurips-2026-smart-buildings/"
if Path(COMPETITION_DATA_FOLDER).exists():
    if COMPETITION_DATA_FOLDER not in sys.path:
        sys.path.insert(0, COMPETITION_DATA_FOLDER)
    _ke = str(Path(COMPETITION_DATA_FOLDER) / "kaggle_evaluation")
    if _ke not in sys.path:
        sys.path.insert(0, _ke)

from kaggle_evaluation import smart_buildings_inference_server
'''

FOOTER_TEMPLATE = '''

class SubmissionPolicy(smart_buildings_inference_server.Policy):
    """Kaggle inference server wrapper for {variant}."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.policy = {policy_cls}(building_meta_data, action_spec)
        self.c_low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
        self.c_high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
        self.d_low = np.asarray(action_spec["discrete_action"].low, dtype=np.int32)
        self.d_high = np.asarray(action_spec["discrete_action"].high, dtype=np.int32)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        act = self.policy.get_action(np.asarray(obs))
        cont = np.clip(act["continuous_action"], self.c_low, self.c_high).astype(np.float32)
        disc = np.clip(act["discrete_action"], self.d_low, self.d_high).astype(np.int32)
        return {{"continuous_action": cont, "discrete_action": disc}}


if __name__ == "__main__":
    inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy)
    inference_server.run(competition_data_folder=COMPETITION_DATA_FOLDER)
'''

ANALYTIC_VARIANT_DEFS = '''

class V1BasePolicy(SmartBasePolicy):
    """v1_base: SmartBasePolicy only (use_jump_tracker=False)."""

    name = "v1_base"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec, use_jump_tracker=False)


class V1AnalyticPolicy(SmartBasePolicy):
    """v1_analytic: SmartBasePolicy + DigitalTwinJumpTracker (use_jump_tracker=True)."""

    name = "v1_analytic"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec, use_jump_tracker=True)


class V2Slab65CoolPolicy(SmartBasePolicy):
    """v2_slab65_cool: exp_tz + prestart_slab_weight=0.65 + use_cool_prestart_v2."""

    name = "v2_slab65_cool"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
        )
'''


def extract_body(source_text: str, include_twin: bool) -> str:
    """Extract clean policy body from v1_hml.py without module docstring or future import."""
    lines = source_text.splitlines()
    # Skip module docstring & future import
    start_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("import ") or line.startswith("from "):
            if "future" in line:
                continue
            start_idx = i
            break

    if include_twin:
        body_lines = lines[start_idx:]
    else:
        twin_marker = "# 3. Simulator Twin"
        end_idx = len(lines)
        for i, line in enumerate(lines):
            if twin_marker in line:
                # Back up over the preceding dashed separator if present
                end_idx = i - 1 if i > 0 and lines[i - 1].startswith("# ---") else i
                break
        body_lines = lines[start_idx:end_idx]

    # Strip imports only needed by TwinPolicy when include_twin is False
    if not include_twin:
        twin_only = {"import atexit", "import pickle", "import queue", "import subprocess", "import tempfile", "import threading", "import time"}
        body_lines = [ln for ln in body_lines if ln.strip() not in twin_only]

    # Strip duplicate os/sys/Path imports already in header
    dup_imports = {"import os", "import sys", "from pathlib import Path"}
    body_lines = [ln for ln in body_lines if ln.strip() not in dup_imports]

    body = "\n".join(body_lines).rstrip()
    if not include_twin:
        body += "\n" + ANALYTIC_VARIANT_DEFS
    return body


def verify_offline_safety(code: str, variant: str) -> list[str]:
    """AST-verify syntax and ensure no local-only or network imports exist."""
    tree = ast.parse(code)
    forbidden_roots = {
        "smart_buildings",
        "urllib",
        "requests",
        "httpx",
        "socket",
        "kagglehub",
    }
    if variant != "v1_full":
        forbidden_roots.add("subprocess")

    imports_found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports_found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports_found.add(node.module.split(".")[0])

    bad = sorted(imports_found & forbidden_roots)
    if bad:
        raise ValueError(f"Offline/safety import violation for {variant}: {bad}")
    return sorted(imports_found)


def write_ipynb(py_code: str, ipynb_path: Path) -> None:
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in py_code.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANT_CLASS), default="v1_analytic")
    ap.add_argument("--out", type=Path, default=None, help="Output .py path (default: submissions/sub_<variant>.py)")
    ap.add_argument("--ipynb", action="store_true", help="Also emit a matching .ipynb file.")
    args = ap.parse_args()

    out_py = args.out or (DEFAULT_OUT_DIR / f"sub_{args.variant}.py")
    out_py.parent.mkdir(parents=True, exist_ok=True)

    src = V1_SOURCE.read_text(encoding="utf-8")
    include_twin = args.variant == "v1_full"
    body = extract_body(src, include_twin=include_twin)
    full_code = (
        HEADER_TEMPLATE.format(variant=args.variant)
        + "\n"
        + body
        + FOOTER_TEMPLATE.format(variant=args.variant, policy_cls=VARIANT_CLASS[args.variant])
    )

    imports_used = verify_offline_safety(full_code, args.variant)
    out_py.write_text(full_code, encoding="utf-8")
    print(f"Built offline Kaggle submission: {out_py} ({len(full_code.splitlines())} lines)")
    print(f"  variant : {args.variant} -> {VARIANT_CLASS[args.variant]}")
    print(f"  imports : {imports_used}")
    print("  AST syntax & offline import safety check: PASS")

    if args.ipynb:
        out_nb = out_py.with_suffix(".ipynb")
        write_ipynb(full_code, out_nb)
        print(f"  notebook: {out_nb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
