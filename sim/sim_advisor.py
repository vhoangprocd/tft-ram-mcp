#!/usr/bin/env python3
"""
sim/sim_advisor.py — Pure-NumPy (<0.5 ms) inference wrapper for the Colab-trained
636-dim Set 19 Hex-Combat Policy+Value+Placement network (`sim/models/tft_sim_policy_v1.npz`).

Zero PyTorch/GPU dependency at runtime. Compatible with `TFTSet19Env(mode="hybrid")`
and `sim/telemetry_to_dataset.py` observations.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .gym_env import HYBRID_ACTIONS

DEFAULT_SIM_POLICY_PATH = Path(__file__).resolve().parent / "models" / "tft_sim_policy_v1.npz"

REQ_KEYS = (
    "fc_in.weight", "fc_in.bias", "ln_in.weight", "ln_in.bias",
    "fc_r1.weight", "fc_r1.bias", "ln_r1.weight", "ln_r1.bias",
    "fc_r2.weight", "fc_r2.bias", "ln_r2.weight", "ln_r2.bias",
    "fc_r3.weight", "fc_r3.bias", "ln_r3.weight", "ln_r3.bias",
    "fc_r4.weight", "fc_r4.bias", "ln_r4.weight", "ln_r4.bias",
    "fc_head.weight", "fc_head.bias", "ln_head.weight", "ln_head.bias",
    "actor.weight", "actor.bias", "critic.weight", "critic.bias",
    "place_head.weight", "place_head.bias",
)


def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class TFTSimPolicyAdvisor:
    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_SIM_POLICY_PATH
        self.weights: Optional[Dict[str, np.ndarray]] = None
        self.ready = False
        self._cat: Any = None
        self._enc_to_idx: Optional[Dict[str, int]] = None
        self.reload()

    def reload(self) -> bool:
        if not self.weights_path.exists():
            self.weights = None
            self.ready = False
            return False
        data = np.load(self.weights_path)
        if not all(k in data for k in REQ_KEYS):
            self.weights = None
            self.ready = False
            return False
        self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in REQ_KEYS}
        for opt_k in ("cap_head.weight", "cap_head.bias"):
            if opt_k in data:
                self.weights[opt_k] = np.asarray(data[opt_k], dtype=np.float32)
        self.ready = True
        return True

    def advise(self, obs: np.ndarray, mask: np.ndarray) -> Optional[Dict[str, Any]]:
        if not self.ready or self.weights is None:
            return None
        w = self.weights
        x = np.asarray(obs, dtype=np.float32)
        in_dim = int(w["fc_in.weight"].shape[1])
        # Backward-compatible adapter between 636-dim (v1/v2: opp 7x8) and 664-dim (v3+: opp 7x12)
        if x.shape[-1] == 664 and in_dim == 636:
            opp_12 = x[580:664].reshape(7, 12)
            x = np.concatenate([x[:580], opp_12[:, :8].ravel()], axis=0)
        elif x.shape[-1] == 636 and in_dim == 664:
            opp_8 = x[580:636].reshape(7, 8)
            opp_12 = np.zeros((7, 12), dtype=np.float32)
            opp_12[:, :8] = opp_8
            x = np.concatenate([x[:580], opp_12.ravel()], axis=0)
        elif x.shape[-1] != in_dim:
            if x.shape[-1] > in_dim:
                x = x[:in_dim]
            else:
                x = np.pad(x, (0, in_dim - x.shape[-1]))
        m_arr = np.asarray(mask, dtype=np.float32)
        h = _silu(_ln(x @ w["fc_in.weight"].T + w["fc_in.bias"], w["ln_in.weight"], w["ln_in.bias"]))
        r1 = _silu(_ln(h @ w["fc_r1.weight"].T + w["fc_r1.bias"], w["ln_r1.weight"], w["ln_r1.bias"]))
        h = h + _silu(_ln(r1 @ w["fc_r2.weight"].T + w["fc_r2.bias"], w["ln_r2.weight"], w["ln_r2.bias"]))
        r2 = _silu(_ln(h @ w["fc_r3.weight"].T + w["fc_r3.bias"], w["ln_r3.weight"], w["ln_r3.bias"]))
        h = h + _silu(_ln(r2 @ w["fc_r4.weight"].T + w["fc_r4.bias"], w["ln_r4.weight"], w["ln_r4.bias"]))
        z = _silu(_ln(h @ w["fc_head.weight"].T + w["fc_head.bias"], w["ln_head.weight"], w["ln_head.bias"]))
        logits = np.where(m_arr >= 0.5, z @ w["actor.weight"].T + w["actor.bias"], -1e9)
        mx = float(np.max(logits))
        ex = np.exp(logits - mx)
        probs = ex / max(1e-12, float(np.sum(ex)))
        act = int(np.argmax(probs))
        val = float((z @ w["critic.weight"].T + w["critic.bias"]).item())
        pl_raw = float((z @ w["place_head.weight"].T + w["place_head.bias"]).item())
        exp_pl = 1.0 + 7.0 / (1.0 + math.exp(-max(-30.0, min(30.0, pl_raw))))
        out: Dict[str, Any] = {
            "action_id": act,
            "action_name": HYBRID_ACTIONS[act] if 0 <= act < len(HYBRID_ACTIONS) else str(act),
            "confidence": float(probs[act]),
            "value": val,
            "expected_placement": exp_pl,
            "probs": {HYBRID_ACTIONS[i]: float(probs[i]) for i in range(len(HYBRID_ACTIONS))},
        }
        if "cap_head.weight" in w and "cap_head.bias" in w:
            cap_labels = ("CAP_HOLD_ECON", "CAP_PUSH_LV9_10", "CAP_ROLL_5C_2STAR", "CAP_FINISH_3STAR")
            cap_lg = z @ w["cap_head.weight"].T + w["cap_head.bias"]
            cap_ex = np.exp(cap_lg - float(np.max(cap_lg)))
            cap_p = cap_ex / max(1e-12, float(np.sum(cap_ex)))
            cap_i = int(np.argmax(cap_p))
            out["endgame_cap"] = cap_labels[cap_i] if 0 <= cap_i < len(cap_labels) else str(cap_i)
            out["endgame_cap_probs"] = {cap_labels[i]: float(cap_p[i]) for i in range(min(len(cap_labels), len(cap_p)))}
        return out

    def advise_from_live_state(
        self,
        state: Dict[str, Any],
        *,
        stage_str: str = "",
        level: int = 3,
        xp_needed: int = 0,
        gold: int = 0,
        hp: int = 100,
        streak: int = 0,
        alive_count: int = 8,
        owned_counts: Optional[Dict[str, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Encode live `smart_autoplay` state into 636-dim obs + 12-dim mask and run pure-NumPy inference (<0.6ms)."""
        if not self.ready or self.weights is None:
            return None
        try:
            if self._cat is None:
                from .catalog import get_sim_catalog
                self._cat = get_sim_catalog()
                self._enc_to_idx = {eid: i for i, eid in enumerate(self._cat.encounter_pool_ids)}
            from .telemetry_to_dataset import _encode_telemetry_obs

            rec = {
                "screen": str(state.get("screen") or "planning_board"),
                "stage": stage_str or str(state.get("stage") or "2-1"),
                "hp": hp,
                "gold": gold,
                "level": level,
                "xp_needed": xp_needed,
                "streak": streak,
                "team_size": state.get("team_size") or len(state.get("board_units") or []) or level,
                "team_size_max": state.get("team_size_max") or level,
                "alive_count": alive_count,
                "encounter": state.get("encounter") or "",
                "held_augments": state.get("held_augments") or state.get("augments") or [],
                "owned_counts": owned_counts if owned_counts is not None else (state.get("owned_counts") or {}),
                "shop": state.get("shop") or [],
                "active_traits": state.get("active_traits") or [],
                "enemy_scout": state.get("enemy_scout") or {},
            }
            obs, mask = _encode_telemetry_obs(rec, self._cat, self._enc_to_idx or {})
            # Enrich board_t equipped-item counts (dims 32..368) & item_t (dims 480..530) from live state if present
            raw_items = list(state.get("items") or state.get("held_items") or [])
            if raw_items:
                n_items = max(1.0, float(len(self._cat.items)))
                item_off = 32 + 28 * 12 + 9 * 8 + 5 * 8  # 480
                for ii, it_obj in enumerate(raw_items[:10]):
                    nm_it = it_obj.get("en_name") or it_obj.get("name") if isinstance(it_obj, dict) else str(it_obj)
                    idef = self._cat.item_by_name.get(str(nm_it or ""))
                    if idef is not None:
                        base_i = item_off + ii * 5
                        obs[base_i + 0] = 1.0
                        obs[base_i + 1] = (idef.iid + 1) / n_items
                        obs[base_i + 2] = 1.0 if idef.category == "component" else 0.0
                        obs[base_i + 3] = 1.0 if idef.category in ("craftable", "radiant", "artifact") else 0.0
                        obs[base_i + 4] = 1.0 if idef.category == "emblem" else 0.0
            res = self.advise(obs, mask)
            if res is not None:
                res["model"] = "sim_v1_636"
            return res
        except Exception:
            return None
