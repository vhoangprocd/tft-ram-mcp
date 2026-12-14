#!/usr/bin/env python3
"""
sim/telemetry_to_dataset.py — Convert Real TFT Mobile Ranked/Normal Telemetry Logs into
Exact 636-Dim Simulator Training Tensors (`real_matches_dataset.npz`).

Maps every completed match in `logs/smart_telemetry_*.jsonl`
using 100% canonical English (`en_US`) unit/trait/item/augment/encounter IDs from
`sim/catalog.py` so Imitation Learning / Offline RL pre-training aligns 1:1 with `TFTSet19Env`.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.catalog import Set19Catalog, get_sim_catalog
from sim.gym_env import HYBRID_ACTIONS, PLACEMENT_REWARD

LOG_DIR = Path("logs")
OUT_NPZ = Path(__file__).resolve().parent / "real_matches_dataset.npz"


def _parse_stage(st_str: Optional[str]) -> Tuple[int, int]:
    if not st_str or "-" not in str(st_str):
        return 2, 1
    parts = str(st_str).split("-", 1)
    try:
        return max(1, int(parts[0])), max(1, int(parts[1]))
    except ValueError:
        return 2, 1


def _infer_hybrid_action(rec: Dict[str, Any]) -> Optional[int]:
    """Map real telemetry tick (`screen`, `action`, `brain_decision`) to exact 12-action hybrid ID."""
    scr = str(rec.get("screen") or "")
    act = str(rec.get("action") or "")
    bd = rec.get("brain_decision") or {}

    if scr == "augment_choice":
        m = re.search(r"pick_augment_(\d+)_", act)
        if m:
            slot = max(0, min(2, int(m.group(1))))
            return 9 + slot
        return None

    if scr != "planning_board":
        return None
    if act == "hold_econ" and not bd:
        return None

    did_xp = ("buy_xp" in act) or bool(bd.get("should_buy_xp"))
    xp_clicks = int(bd.get("xp_clicks") or 0)
    did_roll = ("reroll_" in act) or bool(bd.get("should_reroll"))
    floor_g = int(bd.get("interest_floor") or 0)
    gold = int(rec.get("gold") or 0)

    if did_xp and did_roll:
        return 8  # PUSH_AND_ROLL_10
    if did_xp:
        return 2 if xp_clicks >= 2 else 1  # PUSH_LEVEL vs BUY_XP_1
    if did_roll:
        if floor_g >= 45 or gold >= 52:
            return 3  # ROLL_50
        if floor_g >= 28:
            return 4  # ROLL_30
        if floor_g >= 18:
            return 5  # ROLL_20
        if floor_g >= 8:
            return 6  # ROLL_10
        return 7      # ROLL_ALL_IN
    return 0          # HOLD_ECON


def _encode_telemetry_obs(
    rec: Dict[str, Any],
    cat: Set19Catalog,
    enc_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a real telemetry JSON record into exact 636-dim obs + 12-dim legal action mask."""
    st_n, rd_n = _parse_stage(rec.get("stage"))
    hp = float(rec.get("hp") if rec.get("hp") is not None else 100.0)
    gold = float(rec.get("gold") if rec.get("gold") is not None else 0.0)
    lv = int(rec.get("level") if rec.get("level") is not None else 3)
    xp_need = float(rec.get("xp_needed") if rec.get("xp_needed") is not None else cat.xp_table.get(lv, 20))
    streak = float(rec.get("streak") or 0.0)
    ts_cur = float(rec.get("team_size") or lv)
    ts_max = max(1.0, float(rec.get("team_size_max") or lv))
    alive_cnt = float(rec.get("alive_count") or 8.0)
    is_aug = 1.0 if rec.get("screen") == "augment_choice" else 0.0
    is_pve = 1.0 if (st_n == 1 or rd_n == 7) else 0.0
    enc_s = re.sub(r"_\d+$", "", str(rec.get("encounter") or ""))
    enc_norm = enc_to_idx.get(enc_s, 0) / max(1.0, len(cat.encounter_pool_ids))
    augs = list(rec.get("held_augments") or [])
    n_units = max(1.0, float(len(cat.units)))
    n_traits = len(cat.traits)

    # 1. Global (32,)
    gvec = np.zeros(32, dtype=np.float32)
    gvec[0] = st_n / 8.0
    gvec[1] = rd_n / 7.0
    gvec[2] = max(0.0, hp) / 100.0
    gvec[3] = min(100.0, gold) / 100.0
    gvec[4] = min(5.0, float(int(gold) // 10)) / 10.0
    gvec[5] = lv / 10.0
    gvec[6] = min(84.0, xp_need) / 84.0
    gvec[7] = max(-6.0, min(6.0, streak)) / 6.0
    gvec[9] = min(1.0, ts_cur / ts_max)
    gvec[10] = ts_max / 11.0
    gvec[13] = alive_cnt / 8.0
    gvec[14] = 0.5
    gvec[15] = is_pve
    gvec[16] = is_aug
    gvec[17] = enc_norm
    gvec[19] = len(augs) / 3.0
    gvec[20] = 1.0 if any("pandora's items" in str(a).lower() for a in augs) else 0.0
    gvec[30] = 0.66
    gvec[31] = 1.0 if "scuttle" in enc_s.lower() else 0.0

    # 2 & 3. Board (28, 12) & Bench (9, 8) reconstructed from owned_counts (canonical English names)
    board_t = np.zeros((28, 12), dtype=np.float32)
    bench_t = np.zeros((9, 8), dtype=np.float32)
    owned = rec.get("owned_counts") or {}
    owned_units = []
    for uname, cnt in owned.items():
        ud = cat.unit_by_name.get(str(uname))
        if ud is None or int(cnt or 0) <= 0:
            continue
        star = 3 if int(cnt) >= 9 else (2 if int(cnt) >= 3 else 1)
        owned_units.append((star * 50 + ud.cost * 12, ud, star, int(cnt)))
    owned_units.sort(key=lambda x: -x[0])

    front_slots = [24, 23, 25, 22, 26, 21, 27, 17, 16, 18]
    back_slots = [6, 0, 5, 1, 4, 2, 3, 13, 7, 12]
    fi, bi_h, bench_i = 0, 0, 0
    for idx_u, (_sc, ud, star, _cnt) in enumerate(owned_units):
        s_i = max(0, min(3, star - 1))
        if idx_u < int(ts_max):
            if ud.is_melee and fi < len(front_slots):
                hx = front_slots[fi]
                fi += 1
            elif (not ud.is_melee) and bi_h < len(back_slots):
                hx = back_slots[bi_h]
                bi_h += 1
            else:
                hx = min(27, idx_u)
            board_t[hx, 0] = 1.0
            board_t[hx, 1] = (ud.uid + 1) / n_units
            board_t[hx, 2] = ud.cost / 7.0
            board_t[hx, 3] = star / 3.0
            board_t[hx, 4] = 1.0 if ud.is_tank else 0.0
            board_t[hx, 5] = 1.0 if ud.is_melee else 0.0
            board_t[hx, 6] = min(5000.0, ud.hp * cat.star_hp_mult[s_i]) / 5000.0
            board_t[hx, 7] = min(400.0, ud.ad_by_star[s_i] * ud.attack_speed) / 400.0
        elif bench_i < 9:
            bench_t[bench_i, 0] = 1.0
            bench_t[bench_i, 1] = (ud.uid + 1) / n_units
            bench_t[bench_i, 2] = ud.cost / 7.0
            bench_t[bench_i, 3] = star / 3.0
            bench_t[bench_i, 4] = 1.0 if ud.is_tank else 0.0
            bench_t[bench_i, 7] = cat.sell_value(ud.cost, star) / 44.0
            bench_i += 1

    # 4. Shop (5, 8)
    shop_t = np.zeros((5, 8), dtype=np.float32)
    for card in (rec.get("shop") or []):
        si = int(card.get("slot", -1))
        if not (0 <= si < 5) or card.get("bought"):
            continue
        ud = cat.unit_by_name.get(str(card.get("en_name") or ""))
        if ud is None:
            continue
        oc = int(owned.get(ud.en_name, 0))
        shop_t[si, 0] = 1.0
        shop_t[si, 1] = (ud.uid + 1) / n_units
        shop_t[si, 2] = ud.cost / 7.0
        shop_t[si, 3] = min(9, oc) / 9.0
        shop_t[si, 4] = 1.0 if gold >= ud.cost else 0.0
        shop_t[si, 5] = 1.0 if oc == 2 else 0.0
        shop_t[si, 6] = 1.0 if oc == 8 else 0.0

    # 5. Item bench (10, 5) — zero-padded when not logged on tick
    item_t = np.zeros((10, 5), dtype=np.float32)

    # 6. Active traits (50,)
    traits_v = np.zeros(n_traits, dtype=np.float32)
    for tr in (rec.get("active_traits") or []):
        td = cat.trait_by_name.get(str(tr.get("en_name") or ""))
        if td is not None and td.tid < n_traits:
            cnt = int(tr.get("count") or 0)
            pr = int(tr.get("prestige") or 0)
            traits_v[td.tid] = (pr + 0.1 * min(9, cnt)) / 5.0

    # 7. Opponents (7, 12) aligned 1:1 with `TFTSet19Env` (V9 rich scouting: 3*, 4-5c 2*, board power, Lv9/10)
    es = rec.get("enemy_scout") if isinstance(rec.get("enemy_scout"), dict) else {}
    # Estimate our own board power for relative opponent threat feature (col 11)
    my_pwr_o = 0.0
    if isinstance(rec.get("board_units"), list) and rec["board_units"]:
        for bu_m in rec["board_units"]:
            if not isinstance(bu_m, dict):
                continue
            ud_m = cat.unit_by_name.get(str(bu_m.get("en_name") or ""))
            c_m = ud_m.cost if ud_m is not None else int(bu_m.get("cost") or 1)
            st_m = int(bu_m.get("stars") or 1)
            my_pwr_o += c_m * (1.0 if st_m == 1 else (2.4 if st_m == 2 else 5.2)) * 4.0 + len(bu_m.get("items") or []) * 6.0
    if my_pwr_o < 10.0:
        my_pwr_o = max(10.0, float(es.get("my_threat") or 0.0), lv * 14.0)

    opp_t = np.zeros((7, 12), dtype=np.float32)
    for oi, pl_r in enumerate((es.get("players") or [])[:7]):
        if not isinstance(pl_r, dict):
            continue
        op_hp = float(pl_r.get("hp") if pl_r.get("hp") is not None else 50.0)
        op_units = [u for u in (pl_r.get("units") or []) if isinstance(u, dict)]
        op_board_n = int(pl_r.get("board_size") or len(op_units))
        op_lv = int(pl_r.get("level") or max(op_board_n, lv))
        op_streak = float(pl_r.get("streak") or 0.0)
        op_gold = float(pl_r.get("gold") or 0.0)
        op_items = int(pl_r.get("item_count") or sum(len(u.get("items") or []) for u in op_units))
        op_3s = int(pl_r.get("num_3star") or sum(1 for u in op_units if int(u.get("stars") or 1) >= 3))
        op_45_2s = int(
            pl_r.get("num_4_5cost_2star")
            or sum(
                1
                for u in op_units
                if (int(u.get("cost") or (cat.unit_by_name[u["en_name"]].cost if u.get("en_name") in cat.unit_by_name else 1)) >= 4)
                and int(u.get("stars") or 1) >= 2
            )
        )
        if pl_r.get("board_power") is not None:
            op_pwr = float(pl_r["board_power"])
        elif op_units and any("stars" in u for u in op_units):
            op_pwr = 0.0
            for u in op_units:
                ud_o = cat.unit_by_name.get(str(u.get("en_name") or ""))
                c_o = ud_o.cost if ud_o is not None else int(u.get("cost") or 1)
                st_o = int(u.get("stars") or 1)
                op_pwr += c_o * (1.0 if st_o == 1 else (2.4 if st_o == 2 else 5.2)) * 4.0 + len(u.get("items") or []) * 6.0
        else:
            # Fallback for older telemetry logs before V9 rich ram_players: use live RAM threat_score directly
            op_pwr = float(pl_r.get("threat_score") or 0.0)

        opp_t[oi, 0] = 1.0 if op_hp > 0 else 0.0
        opp_t[oi, 1] = max(0.0, op_hp) / 100.0
        opp_t[oi, 2] = op_lv / 10.0
        opp_t[oi, 3] = min(100.0, op_gold) / 100.0
        opp_t[oi, 4] = max(-6.0, min(6.0, op_streak)) / 6.0
        opp_t[oi, 5] = min(12.0, float(op_board_n)) / 10.0
        opp_t[oi, 6] = 0.0 if pl_r.get("possible_next_match") else 0.75
        opp_t[oi, 7] = min(15.0, float(op_items)) / 15.0
        opp_t[oi, 8] = min(5.0, float(op_3s)) / 5.0
        opp_t[oi, 9] = min(6.0, float(op_45_2s)) / 6.0
        opp_t[oi, 10] = min(1.5, op_pwr / 320.0)
        opp_t[oi, 11] = min(1.5, (op_pwr / my_pwr_o) * 0.5) + (0.25 if op_lv >= 9 else 0.0) + (0.25 if op_lv >= 10 else 0.0)

    obs = np.concatenate([
        gvec.ravel(), board_t.ravel(), bench_t.ravel(),
        shop_t.ravel(), item_t.ravel(), traits_v.ravel(), opp_t.ravel(),
    ]).astype(np.float32)

    # Exact legal hybrid action mask (12,)
    mask = np.zeros(len(HYBRID_ACTIONS), dtype=np.float32)
    if is_aug > 0.5:
        mask[9:12] = 1.0
    else:
        mask[0] = 1.0
        cost_lvl = int(math.ceil(xp_need / 4.0)) * 4 if xp_need > 0 else 0
        if lv < 10 and gold >= 4:
            mask[1] = 1.0
        if lv < 10 and cost_lvl > 0 and gold >= cost_lvl:
            mask[2] = 1.0
        if not (st_n == 1 or rd_n == 7):
            if gold >= 52:
                mask[3] = 1.0
            if gold >= 32:
                mask[4] = 1.0
            if gold >= 22:
                mask[5] = 1.0
            if gold >= 12:
                mask[6] = 1.0
            if gold >= 2:
                mask[7] = 1.0
            if lv < 10 and cost_lvl > 0 and gold >= cost_lvl + 12:
                mask[8] = 1.0
    return obs, mask


def build_real_dataset(
    log_dir: Path = LOG_DIR,
    out_path: Path = OUT_NPZ,
    gamma: float = 0.99,
) -> Dict[str, Any]:
    """Convert all completed real telemetry matches into `real_matches_dataset.npz` (obs_dim=636, en_US)."""
    cat = get_sim_catalog()
    enc_to_idx = {eid: i for i, eid in enumerate(cat.encounter_pool_ids)}

    obs_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    act_list: List[int] = []
    ret_list: List[float] = []
    pl_list: List[int] = []
    mid_list: List[int] = []

    matches_scanned = 0
    matches_used = 0
    pl_hist = {k: 0 for k in range(1, 9)}

    for p in sorted(log_dir.glob("smart_telemetry_*.jsonl")):
        matches_scanned += 1
        lines = [l for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        if len(lines) < 20:
            continue
        try:
            last = json.loads(lines[-1])
        except json.JSONDecodeError:
            continue
        pl = last.get("placement")
        if last.get("screen") != "match_summary" or not isinstance(pl, int) or not (1 <= pl <= 8):
            continue

        # Deduplicate to 1 decision per (stage, screen, action-change) so idle hold_econ spam doesn't dominate!
        ep_obs: List[np.ndarray] = []
        ep_masks: List[np.ndarray] = []
        ep_acts: List[int] = []
        last_sig: Tuple[Any, ...] = ()
        match_id = int(last.get("match_id") or 0)

        for raw_l in lines[:-1]:
            try:
                rec = json.loads(raw_l)
            except json.JSONDecodeError:
                continue
            act_id = _infer_hybrid_action(rec)
            if act_id is None:
                continue
            sig = (rec.get("stage"), rec.get("screen"), act_id, rec.get("gold"), rec.get("level"))
            if sig == last_sig:
                continue
            last_sig = sig
            obs, mask = _encode_telemetry_obs(rec, cat, enc_to_idx)
            # Ensure recorded real action is marked legal
            mask[act_id] = 1.0
            ep_obs.append(obs)
            ep_masks.append(mask)
            ep_acts.append(act_id)

        if len(ep_obs) < 5:
            continue
        matches_used += 1
        pl_hist[pl] += 1
        term_r = float(PLACEMENT_REWARD.get(pl, 0.0))
        n_ep = len(ep_obs)
        for i in range(n_ep):
            obs_list.append(ep_obs[i])
            mask_list.append(ep_masks[i])
            act_list.append(ep_acts[i])
            # Discounted terminal placement return
            ret_list.append(term_r * (gamma ** (n_ep - 1 - i)))
            pl_list.append(pl)
            mid_list.append(match_id)

    obs_arr = np.stack(obs_list).astype(np.float32) if obs_list else np.zeros((0, 664), dtype=np.float32)
    mask_arr = np.stack(mask_list).astype(np.float32) if mask_list else np.zeros((0, len(HYBRID_ACTIONS)), dtype=np.float32)
    act_arr = np.array(act_list, dtype=np.int64)
    ret_arr = np.array(ret_list, dtype=np.float32)
    pl_arr = np.array(pl_list, dtype=np.int32)
    mid_arr = np.array(mid_list, dtype=np.int64)

    np.savez_compressed(
        out_path,
        obs=obs_arr,
        masks=mask_arr,
        actions=act_arr,
        returns=ret_arr,
        placements=pl_arr,
        match_ids=mid_arr,
        action_names=np.array(HYBRID_ACTIONS),
    )
    return {
        "out_path": str(out_path),
        "matches_scanned": matches_scanned,
        "matches_used": matches_used,
        "num_transitions": int(len(act_arr)),
        "obs_dim": int(obs_arr.shape[1]) if obs_arr.ndim == 2 else 0,
        "placement_hist": pl_hist,
        "top4_matches": sum(pl_hist[k] for k in (1, 2, 3, 4)),
        "action_hist": {HYBRID_ACTIONS[i]: int(np.sum(act_arr == i)) for i in range(len(HYBRID_ACTIONS))},
    }


if __name__ == "__main__":
    summary = build_real_dataset()
    print(json.dumps(summary, indent=2))
