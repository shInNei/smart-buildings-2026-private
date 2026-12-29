"""Thin wrappers around the clean ROM-MPC v5 layers (Memory.enabled = False) and opt-in Phase 4B ablations."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_LAYERS_DIR = Path(__file__).resolve().parent / "layers"
if str(_LAYERS_DIR) not in sys.path:
    sys.path.insert(0, str(_LAYERS_DIR))

from guard import Budget, Guarded  # noqa: E402
from memory import Memory  # noqa: E402


class RomMpcV5CleanPolicy:
    """Clean baseline ROM-MPC v5 policy matching sub_rom_mpc_v5_clean.ipynb."""

    CFG_OVERRIDES: dict[str, Any] | None = None

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        self.core = Guarded(building_meta_data, action_spec, cfg=self.CFG_OVERRIDES)

    def get_action(self, obs: Any) -> dict[str, Any]:
        return self.core.get_action(obs)


class RomMpcFixRebuildPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_rebuild": True}


class RomMpcFixBiasPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_bias": True}


class RomMpcFixAirPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_air": True}


class RomMpcFixBandPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_band": True}


class RomMpcFixGasPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_gas": True}


class RomMpcV6CleanPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"fix_air": True, "fix_band": True, "fix_gas": True}


class RomMpcHedge050Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"empty_w_morn": 0.50}


class RomMpcHedge025Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"empty_w_morn": 0.25}


class RomMpcTheta4Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"theta": 4.0}


class RomMpcArrivals0Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"arrivals": 0.0}


class RomMpcRecL2Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 2.0, "rec_beta": 1.0, "rec_blend": 0.0}


class RomMpcRecL3Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}


class RomMpcRecL2B3Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 2.0, "rec_beta": 3.0, "rec_blend": 0.0}


class RomMpcRecBlend50Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 2.0, "rec_beta": 1.0, "rec_blend": 0.5}


class RomMpcRecL4B1Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 4.0, "rec_beta": 1.0, "rec_blend": 0.0}


class RomMpcRecL5B1Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 5.0, "rec_beta": 1.0, "rec_blend": 0.0}


class RomMpcRecL3B3Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 3.0, "rec_blend": 0.0}


class RomMpcRecL4B2Policy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 4.0, "rec_beta": 2.0, "rec_blend": 0.0}


class RomMpcUnlockOccPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0, "adam_decay_occ": 0.1, "adam_lr_mult": 2.0, "adam_jitter": 0.0}


class RomMpcUnlockJitterPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0, "adam_decay_occ": 0.0, "adam_lr_mult": 2.5, "adam_jitter": 0.05}


class RomMpcFinePrePolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0, "fine_prestart": True}


class RomMpcUnlockComboPolicy(RomMpcV5CleanPolicy):
    CFG_OVERRIDES = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0, "adam_decay_occ": 0.1, "adam_lr_mult": 2.0, "adam_jitter": 0.05, "fine_prestart": True}


__all__ = [
    "Budget",
    "Guarded",
    "Memory",
    "RomMpcV5CleanPolicy",
    "RomMpcFixRebuildPolicy",
    "RomMpcFixBiasPolicy",
    "RomMpcFixAirPolicy",
    "RomMpcFixBandPolicy",
    "RomMpcFixGasPolicy",
    "RomMpcV6CleanPolicy",
    "RomMpcHedge050Policy",
    "RomMpcHedge025Policy",
    "RomMpcTheta4Policy",
    "RomMpcArrivals0Policy",
    "RomMpcRecL2Policy",
    "RomMpcRecL3Policy",
    "RomMpcRecL2B3Policy",
    "RomMpcRecBlend50Policy",
    "RomMpcRecL4B1Policy",
    "RomMpcRecL5B1Policy",
    "RomMpcRecL3B3Policy",
    "RomMpcRecL4B2Policy",
    "RomMpcUnlockOccPolicy",
    "RomMpcUnlockJitterPolicy",
    "RomMpcFinePrePolicy",
    "RomMpcUnlockComboPolicy",
]
