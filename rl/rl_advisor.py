#!/usr/bin/env python3
"""
rl_advisor.py — Pure-NumPy (~0.4 ms) inference bridge for the Colab-trained TFT Set 19 MaskablePPO Policy+Value Network.

Zero PyTorch/GPU dependency at runtime. Safely maps live brain.py state dicts into the exact 40-dim
observation vector and 9-action legal mask used during training.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from set19_combat_stats import get_combat_model
except ImportError:
    from rl.set19_combat_stats import get_combat_model

ACTION_NAMES = [
    "HOLD_ECON",
    "BUY_XP_1",
    "PUSH_LEVEL",
    "ROLL_50",
    "ROLL_30",
    "ROLL_20",
    "ROLL_10",
    "ROLL_ALL_IN",
    "PUSH_AND_ROLL_10",
]
ACT_HOLD_ECON = 0
ACT_BUY_XP_1 = 1
ACT_PUSH_LEVEL = 2
ACT_ROLL_50 = 3
ACT_ROLL_30 = 4
ACT_ROLL_20 = 5
ACT_ROLL_10 = 6
ACT_ROLL_ALL_IN = 7
ACT_PUSH_AND_ROLL_10 = 8

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "tft_rl_policy.npz"


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class TFTRLAdvisor:
    def __init__(self, weights_path: Optional[Path] = None):
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self.weights: Optional[Dict[str, np.ndarray]] = None
        self.ready = False
        self.reload()

    def reload(self) -> bool:
        if not self.weights_path.exists():
            self.weights = None
            self.ready = False
            return False
        try:
            data = np.load(self.weights_path)
            req = (
                "fc_in.weight", "fc_in.bias", "ln_in.weight", "ln_in.bias",
                "fc_r1.weight", "fc_r1.bias", "ln_r1.weight", "ln_r1.bias",
                "fc_r2.weight", "fc_r2.bias", "ln_r2.weight", "ln_r2.bias",
                "fc_head.weight", "fc_head.bias", "ln_head.weight", "ln_head.bias",
                "actor.weight", "actor.bias", "critic.weight", "critic.bias",
                "place_head.weight", "place_head.bias",
            )
            if not all(k in data for k in req):
                return False
            self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in req}
            self.ready = True
            return True
        except Exception:
            self.weights = None
            self.ready = False
            return False

    def build_obs_and_mask(
        self,
        *,
        stage_num: int,
        round_num: int,
        level: int,
        xp_needed: int,
        gold: int,
        hp: int,
        win_streak: int,
        alive_count: int,
        comp: Dict[str, Any],
        comp_unit_sets: Dict[str, set],
        owned: Dict[str, int],
        completed_items: float,
        contested_count: int,
        free_rerolls: int,
        bench_count: int,
        enemy_players: Optional[List[Dict[str, Any]]] = None,
        gold_per_xp: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        eff_lv = max(1, min(10, int(level)))
        xp_need = max(0, int(xp_needed))
        clicks_lvl = int(math.ceil(xp_need / 4.0)) if (eff_lv < 10 and xp_need > 0) else 0
        cost_lvl = clicks_lvl * gold_per_xp

        # Lobby context from live enemy_scout
        ep_list = [p for p in (enemy_players or []) if isinstance(p, dict) and (p.get("hp") or 0) > 0]
        all_hps = [hp] + [int(p.get("hp") or hp) for p in ep_list]
        avg_hp = sum(all_hps) / max(1, len(all_hps))
        hp_rank = 1 + sum(1 for p in ep_list if int(p.get("hp") or 0) > hp)
        # Approximate lobby level from stage if not explicitly reported per opponent
        est_lobby_lv = min(9.0, max(3.0, stage_num + 2.0 + (0.4 if round_num >= 5 else 0.0)))

        tp = str(comp.get("tempo_profile") or "fast_8").lower()
        mc_nm = str((comp.get("main_carry") or {}).get("en_name") or "")
        mt_nm = str((comp.get("main_tank") or {}).get("en_name") or "")
        sc_nm = str((comp.get("secondary_carry") or {}).get("en_name") or "")
        mc_cost = int((comp.get("main_carry") or {}).get("cost") or 4)
        ct0 = (comp.get("core_traits") or [{}])[0]
        prim_tgt = max(2, int(ct0.get("target") or 4))
        mt_avg = float(comp.get("metatft_avg") or 4.50)

        num_2s = sum(1 for c in owned.values() if c >= 3)
        num_3s = sum(1 for c in owned.values() if c >= 9)
        mc_c = int(owned.get(mc_nm, 0))
        mt_c = int(owned.get(mt_nm, 0))
        sc_c = int(owned.get(sc_nm, 0))
        all_set = comp_unit_sets.get("all") or set()
        late_set = comp_unit_sets.get("late") or set()
        comp_pairs = sum(1 for u, c in owned.items() if u in all_set and (c % 3) == 2)
        late_own = sum(1 for u in late_set if owned.get(u, 0) > 0)
        prim_ratio = min(1.0, sum(1 for u in owned if u in all_set) / prim_tgt)
        # Exact Full-Stat + Full-Trait-Web board power (1:1 shared with tft_set19_sim.py via Set19CombatModel!)
        cm = get_combat_model()
        _, _, cur_pwr = cm.evaluate_board(
            owned=owned,
            level=eff_lv,
            completed_items=completed_items,
            stage=stage_num,
            comp_id=str(comp.get("id") or ""),
            main_carry=mc_nm,
            main_tank=mt_nm,
            sec_carry=sc_nm,
        )
        exp_pwr = cm.stage_expected_power(stage_num, round_num)
        rel_pwr = max(-1.0, min(1.0, (cur_pwr - exp_pwr) / max(60.0, exp_pwr * 0.65)))

        obs = np.array(
            [
                min(1.0, stage_num / 7.0),
                round_num / 7.0,
                1.0 if round_num == 7 else 0.0,
                1.0 if (stage_num, round_num) in ((2, 1), (3, 2), (4, 2)) else 0.0,
                eff_lv / 10.0,
                min(1.0, xp_need / 84.0),
                min(1.0, cost_lvl / 84.0),
                min(1.0, max(0, gold) / 70.0),
                min(5, max(0, gold) // 10) / 5.0,
                max(0.0, min(100.0, float(hp))) / 100.0,
                min(1.0, max(0, win_streak) / 6.0),
                min(1.0, max(0, -win_streak) / 6.0),
                max(1, min(8, int(alive_count))) / 8.0,
                max(1, min(8, hp_rank)) / 8.0,
                max(-1.0, min(1.0, (hp - avg_hp) / 50.0)),
                max(-1.0, min(1.0, (eff_lv - est_lobby_lv) / 3.0)),
                max(-1.0, min(1.0, (gold - {2: 18.0, 3: 32.0, 4: 26.0, 5: 22.0, 6: 16.0, 7: 12.0}.get(stage_num, 24.0)) / 40.0)),
                rel_pwr,
                1.0 if "fast_8" in tp else 0.0,
                1.0 if "fast_9" in tp else 0.0,
                1.0 if "reroll_6" in tp else 0.0,
                1.0 if "reroll_7" in tp else 0.0,
                max(-1.0, min(1.0, (4.50 - mt_avg) / 0.35)),
                min(1.0, mc_cost / 7.0),
                min(1.0, num_2s / 9.0),
                min(1.0, num_3s / 3.0),
                min(1.0, mc_c / 9.0),
                min(1.0, mt_c / 9.0),
                min(1.0, sc_c / 9.0),
                1.0 if mc_c >= 3 else 0.0,
                1.0 if mt_c >= 3 else 0.0,
                1.0 if sc_c >= 3 else 0.0,
                1.0 if mc_c >= 9 else 0.0,
                min(1.0, comp_pairs / 5.0),
                min(1.0, late_own / 9.0),
                prim_ratio,
                min(1.0, completed_items / 9.0),
                min(1.0, contested_count / 3.0),
                min(1.0, free_rerolls / 6.0),
                min(1.0, bench_count / 9.0),
            ],
            dtype=np.float32,
        )

        mask = np.zeros(len(ACTION_NAMES), dtype=np.float32)
        mask[ACT_HOLD_ECON] = 1.0
        is_pve = (round_num == 7)
        if eff_lv < 10 and gold >= gold_per_xp:
            mask[ACT_BUY_XP_1] = 1.0
        if eff_lv < 10 and cost_lvl > 0 and gold >= cost_lvl:
            mask[ACT_PUSH_LEVEL] = 1.0
        if not is_pve:
            if gold >= 52 or free_rerolls > 0:
                mask[ACT_ROLL_50] = 1.0
            if gold >= 32:
                mask[ACT_ROLL_30] = 1.0
            if gold >= 22:
                mask[ACT_ROLL_20] = 1.0
            if gold >= 12:
                mask[ACT_ROLL_10] = 1.0
            if gold >= 2:
                mask[ACT_ROLL_ALL_IN] = 1.0
            if eff_lv < 10 and cost_lvl > 0 and gold >= cost_lvl + 12:
                mask[ACT_PUSH_AND_ROLL_10] = 1.0
        return obs, mask

    def advise(self, obs: np.ndarray, mask: np.ndarray) -> Optional[Dict[str, Any]]:
        if not self.ready or self.weights is None:
            return None
        w = self.weights
        h = _np_silu(_np_layernorm(obs @ w["fc_in.weight"].T + w["fc_in.bias"], w["ln_in.weight"], w["ln_in.bias"]))
        r = _np_silu(_np_layernorm(h @ w["fc_r1.weight"].T + w["fc_r1.bias"], w["ln_r1.weight"], w["ln_r1.bias"]))
        h = h + _np_silu(_np_layernorm(r @ w["fc_r2.weight"].T + w["fc_r2.bias"], w["ln_r2.weight"], w["ln_r2.bias"]))
        z = _np_silu(_np_layernorm(h @ w["fc_head.weight"].T + w["fc_head.bias"], w["ln_head.weight"], w["ln_head.bias"]))
        logits = np.where(mask >= 0.5, z @ w["actor.weight"].T + w["actor.bias"], -1e9)
        m = float(np.max(logits))
        ex = np.exp(logits - m)
        probs = ex / float(np.sum(ex))
        act = int(np.argmax(probs))
        val = float((z @ w["critic.weight"].T + w["critic.bias"]).item())
        pl_raw = float((z @ w["place_head.weight"].T + w["place_head.bias"]).item())
        exp_pl = 1.0 + 7.0 / (1.0 + math.exp(-max(-30.0, min(30.0, pl_raw))))
        return {
            "action_id": act,
            "action_name": ACTION_NAMES[act],
            "confidence": round(float(probs[act]), 3),
            "value": round(val, 3),
            "expected_placement": round(exp_pl, 2),
            "probs": {ACTION_NAMES[i]: round(float(probs[i]), 3) for i in range(len(ACTION_NAMES)) if mask[i] >= 0.5},
        }
