#!/usr/bin/env python3
"""
sim/gym_env.py — Gymnasium-compatible RL & Imitation Learning Environment for TFT Set 19.

Supports:
  - mode="hybrid" (12 actions: econ/level/roll + augment choices; full C++17 hex-grid combat)
  - mode="micro"  (56 granular actions: buy[0..4], reroll, buy_xp, sell_bench[0..8], deploy[0..8],
                   equip_item[0..9], consumable[0..9], pick/reroll augment, position/swap, end_turn)
  - Full structured observation dict (for Transformers/GNNs) AND flat float32 vector (for PPO/MLP)
  - Exact legal_action_mask() preventing all illegal moves
  - Multi-process parallel rollout helper (`run_parallel_episodes`) across CPU cores
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .catalog import Set19Catalog, get_sim_catalog
from .combat_wrapper import compute_active_traits
from .match_engine import (
    BENCH_SIZE,
    BOARD_COLS,
    BOARD_ROWS,
    ITEM_BENCH_MAX,
    PlayerState,
    SHOP_SIZE,
    TFTSet19MatchEngine,
)

# Terminal placement reward curve (V8 Top-1-First: +8.0 gap from 2nd to 1st drives Lv10/5c-2* cap plays!)
PLACEMENT_REWARD = {1: 15.0, 2: 7.0, 3: 3.5, 4: 1.5, 5: -1.5, 6: -3.5, 7: -6.0, 8: -10.0}

# Hybrid mode actions (12)
HYBRID_ACTIONS = (
    "HOLD_ECON",
    "BUY_XP_1",
    "PUSH_LEVEL",
    "ROLL_50",
    "ROLL_30",
    "ROLL_20",
    "ROLL_10",
    "ROLL_ALL_IN",
    "PUSH_AND_ROLL_10",
    "PICK_AUG_0",
    "PICK_AUG_1",
    "PICK_AUG_2",
)

# Micro mode actions (56)
MICRO_END_TURN = 0
MICRO_BUY_BASE = 1          # 1..5   (5 shop slots)
MICRO_REROLL = 6
MICRO_BUY_XP = 7
MICRO_SELL_BENCH_BASE = 8   # 8..16  (9 bench slots)
MICRO_DEPLOY_BASE = 17      # 17..25 (9 bench slots -> optimal hex or swap weakest)
MICRO_EQUIP_BASE = 26       # 26..35 (10 item slots -> best legal carry/tank)
MICRO_CONSUMABLE_BASE = 36  # 36..45 (10 item slots -> remover/duplicator/reforger)
MICRO_PICK_AUG_BASE = 46    # 46..48 (3 augment choices)
MICRO_REROLL_AUG_BASE = 49  # 49..51 (3 augment slot rerolls)
MICRO_AUTO_POSITION = 52
MICRO_SWAP_CORNERS = 53
MICRO_BENCH_WEAKEST = 54
MICRO_CRAFT_BEST_BIS = 55
MICRO_PICK_CAROUSEL_BASE = 56  # 56..64 (9 carousel offers)
MICRO_PICK_ANVIL_BASE = 65     # 65..68 (4 armory / anvil offers)
MICRO_NUM_ACTIONS = 69

# Factorized Full-Control Operation Heads (mode="full": 2-head `(op, arg)`)
FOP_END_TURN = 0
FOP_BUY_SHOP = 1          # arg: 0..4
FOP_REROLL = 2            # arg: 0
FOP_BUY_XP = 3            # arg: 0
FOP_SELL_BENCH = 4        # arg: 0..8
FOP_SELL_BOARD = 5        # arg: hex 0..27
FOP_DEPLOY_TO_HEX = 6     # arg: bench_idx * 28 + hex (0..251)
FOP_MOVE_BOARD_HEX = 7    # arg: src_hex * 28 + dst_hex (0..783)
FOP_BENCH_BOARD_HEX = 8   # arg: hex 0..27
FOP_EQUIP_TO_HEX = 9      # arg: item_idx * 28 + hex (0..279)
FOP_AUGMENT = 10          # arg: 0..2 pick, 3..5 reroll slot
FOP_PICK_CAROUSEL = 11    # arg: 0..8
FOP_PICK_ANVIL = 12       # arg: 0..3
NUM_FACTORIZED_OPS = 13


class TFTSet19Env:
    """Full-fidelity Set 19 RL environment with exact legal action masking & structured observations."""

    def __init__(
        self,
        mode: str = "hybrid",
        seed: Optional[int] = None,
        max_micro_steps_per_round: int = 24,
        opponent_styles: Optional[List[str]] = None,
        interactive_draft: Optional[bool] = None,
        catalog: Optional[Set19Catalog] = None,
    ) -> None:
        assert mode in ("hybrid", "micro", "full"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.cat = catalog or get_sim_catalog()
        self.engine = TFTSet19MatchEngine(catalog=self.cat, seed=seed)
        self.max_micro_steps = max_micro_steps_per_round
        self.opponent_styles = opponent_styles
        self.interactive_draft = (mode == "full") if interactive_draft is None else bool(interactive_draft)
        self.num_actions = len(HYBRID_ACTIONS) if mode == "hybrid" else (MICRO_NUM_ACTIONS if mode == "micro" else NUM_FACTORIZED_OPS)
        self._micro_steps_this_round = 0
        self._n_traits = len(self.cat.traits)
        self._n_units = max(1, len(self.cat.units))
        self._n_items = max(1, len(self.cat.items))
        self._enc_to_idx = {eid: i for i, eid in enumerate(self.cat.encounter_pool_ids)}

    @property
    def agent(self) -> PlayerState:
        return self.engine.players[0]

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.engine.reset(seed=seed, styles=self.opponent_styles)
        self._micro_steps_this_round = 0
        self._advance_auto_carousels()
        obs = self.get_full_obs_flat() if self.mode == "full" else self.get_obs_flat()
        info = self._make_info()
        return obs, info

    def _advance_auto_carousels(self) -> None:
        while not self.engine.done and self.engine.round_type == "carousel":
            if self.interactive_draft and self.agent.alive:
                if not self.agent.pending_carousel:
                    self.engine.prepare_interactive_carousel(interactive_pid=0)
                if self.agent.pending_carousel:
                    break
            else:
                self.engine.resolve_combat_and_advance()

    def _make_info(self, combat_res: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = self.agent
        info = {
            "stage": self.engine.stage_str(),
            "round_type": self.engine.round_type,
            "encounter": self.engine.encounter_id,
            "hp": p.hp,
            "gold": p.gold,
            "level": p.level,
            "placement": p.placement,
            "alive_count": sum(1 for x in self.engine.players if x.alive),
            "pending_carousel": bool(p.pending_carousel),
            "pending_anvil": len(p.pending_anvil_choices),
            "pending_augment": len(p.pending_augment_choices),
            "action_mask": self.legal_factorized_op_mask() if self.mode == "full" else self.legal_action_mask(),
            "combat": combat_res,
        }
        return info

    # ------------------------------------------------------------------
    # Structured Tensor & Flat Float32 Observation Builders (any seat pid 0..7)
    # ------------------------------------------------------------------
    def get_obs_dict(self, player: Optional[PlayerState] = None) -> Dict[str, np.ndarray]:
        p = player if player is not None else self.agent
        alive_ps = [x for x in self.engine.players if x.alive]
        hp_rank = 1 + sum(1 for x in alive_ps if x.hp > p.hp)
        xp_need = self.engine.xp_needed(p)
        max_ts = max(1, p.max_team_size(self.cat))
        used_ts = p.used_team_slots(self.cat)
        is_aug = 1.0 if p.pending_augment_choices else 0.0
        is_pve = 1.0 if (self.engine.stage == 1 or self.engine.rnd == 7) else 0.0
        enc_norm = self._enc_to_idx.get(self.engine.encounter_id, 0) / max(1.0, len(self.cat.encounter_pool_ids))

        # 1. Global scalar vector (32,)
        gvec = np.zeros(32, dtype=np.float32)
        gvec[0] = self.engine.stage / 8.0
        gvec[1] = self.engine.rnd / 7.0
        gvec[2] = max(0.0, p.hp) / 100.0
        gvec[3] = min(100.0, p.gold) / 100.0
        gvec[4] = min(p.interest_cap, p.gold // 10) / 10.0
        gvec[5] = p.level / 10.0
        gvec[6] = min(84.0, xp_need) / 84.0
        gvec[7] = max(-6.0, min(6.0, float(p.streak))) / 6.0
        gvec[8] = min(10.0, p.free_rerolls) / 10.0
        gvec[9] = used_ts / float(max_ts)
        gvec[10] = max_ts / 11.0
        gvec[11] = p.bench_count() / float(BENCH_SIZE)
        gvec[12] = len(p.item_bench) / float(ITEM_BENCH_MAX)
        gvec[13] = len(alive_ps) / 8.0
        gvec[14] = hp_rank / 8.0
        gvec[15] = is_pve
        gvec[16] = is_aug
        gvec[17] = enc_norm
        gvec[18] = float(p.last_combat_won)
        gvec[19] = len(p.augments) / 3.0
        gvec[20] = 1.0 if p.has_pandora_items else 0.0
        gvec[21] = p.combat_buffs.hp_pct
        gvec[22] = p.combat_buffs.ad_ap / 50.0
        gvec[23] = p.combat_buffs.as_pct
        gvec[24] = p.combat_buffs.dmg_amp
        gvec[25] = p.combat_buffs.omnivamp
        gvec[26] = 1.0 if p.combat_buffs.spell_crit else 0.0
        gvec[27] = p.total_wins / 30.0
        gvec[28] = p.total_losses / 30.0
        gvec[29] = self._micro_steps_this_round / max(1.0, float(self.max_micro_steps))
        # Augment tier indicator
        tier_map = {"Silver": 0.33, "Gold": 0.66, "Prismatic": 1.0}
        t_idx = 0 if self.engine.stage <= 2 else (1 if self.engine.stage == 3 else 2)
        gvec[30] = tier_map.get(self.engine.augment_tiers[t_idx], 0.66)
        gvec[31] = 1.0 if self.engine.encounter_id == "DA_19_ScuttleParty" else 0.0

        # 2. Board 4x7 tensor (28, 12)
        board_t = np.zeros((BOARD_ROWS * BOARD_COLS, 12), dtype=np.float32)
        for (r, c), bu in p.board.items():
            idx = r * BOARD_COLS + c
            ud = self.cat.units[bu.uid]
            s_i = max(0, min(3, bu.star - 1))
            board_t[idx, 0] = 1.0
            board_t[idx, 1] = (bu.uid + 1) / float(self._n_units)
            board_t[idx, 2] = ud.cost / 7.0
            board_t[idx, 3] = bu.star / 3.0
            board_t[idx, 4] = 1.0 if ud.is_tank else 0.0
            board_t[idx, 5] = 1.0 if ud.is_melee else 0.0
            board_t[idx, 6] = min(5000.0, ud.hp * self.cat.star_hp_mult[s_i]) / 5000.0
            board_t[idx, 7] = min(400.0, ud.ad_by_star[s_i] * ud.attack_speed) / 400.0
            board_t[idx, 8] = len(bu.items) / 3.0
            for k, iid in enumerate(bu.items[:3]):
                board_t[idx, 9 + k] = (iid + 1) / float(self._n_items)

        # 3. Bench tensor (9, 8)
        bench_t = np.zeros((BENCH_SIZE, 8), dtype=np.float32)
        for bi, bu in enumerate(p.bench):
            if bu is None:
                continue
            ud = self.cat.units[bu.uid]
            bench_t[bi, 0] = 1.0
            bench_t[bi, 1] = (bu.uid + 1) / float(self._n_units)
            bench_t[bi, 2] = ud.cost / 7.0
            bench_t[bi, 3] = bu.star / 3.0
            bench_t[bi, 4] = 1.0 if ud.is_tank else 0.0
            bench_t[bi, 5] = len(bu.items) / 3.0
            bench_t[bi, 6] = self.engine._comp_unit_priority(p, bu.uid) / 100.0
            bench_t[bi, 7] = self.cat.sell_value(ud.cost, bu.star) / 44.0

        # 4. Shop tensor (5, 8)
        owned_c = p.owned_copy_counts()
        shop_t = np.zeros((SHOP_SIZE, 8), dtype=np.float32)
        for si, uid in enumerate(p.shop):
            if uid < 0:
                continue
            ud = self.cat.units[uid]
            oc = owned_c.get(uid, 0)
            shop_t[si, 0] = 1.0
            shop_t[si, 1] = (uid + 1) / float(self._n_units)
            shop_t[si, 2] = ud.cost / 7.0
            shop_t[si, 3] = min(9, oc) / 9.0
            shop_t[si, 4] = 1.0 if p.gold >= ud.cost else 0.0
            shop_t[si, 5] = 1.0 if oc == 2 else 0.0
            shop_t[si, 6] = 1.0 if oc == 8 else 0.0
            shop_t[si, 7] = self.engine._comp_unit_priority(p, uid) / 100.0

        # 5. Item bench tensor (10, 5)
        item_t = np.zeros((ITEM_BENCH_MAX, 5), dtype=np.float32)
        for ii, iid in enumerate(p.item_bench[:ITEM_BENCH_MAX]):
            idef = self.cat.items[iid]
            item_t[ii, 0] = 1.0
            item_t[ii, 1] = (iid + 1) / float(self._n_items)
            item_t[ii, 2] = 1.0 if idef.category == "component" else 0.0
            item_t[ii, 3] = 1.0 if idef.category in ("craftable", "artifact", "emblem", "radiant") else 0.0
            item_t[ii, 4] = 1.0 if idef.category == "consumable" else 0.0

        # 6. Active traits vector (50,)
        traits_v = np.zeros(self._n_traits, dtype=np.float32)
        act_tr = compute_active_traits(list(p.board.values()), self.cat)
        for tname, (cnt, tier_i) in act_tr.items():
            td = self.cat.trait_by_name.get(tname)
            if td is not None and td.tid < self._n_traits:
                traits_v[td.tid] = (tier_i + 0.1 * min(9, cnt)) / 5.0

        # 7. Opponents scouting tensor (7, 12) — V9 adds 3* count, 4/5c 2* count, board power, & relative threat/Lv9-10 flag!
        def _est_board_pwr(pl_x: PlayerState) -> float:
            pw = 0.0
            for u_x in pl_x.board.values():
                c_x = self.cat.units[u_x.uid].cost
                pw += c_x * (1.0 if u_x.star == 1 else (2.4 if u_x.star == 2 else 5.2)) * 4.0 + len(u_x.items) * 6.0
            return pw

        my_pwr_o = max(10.0, _est_board_pwr(p))
        opp_t = np.zeros((7, 12), dtype=np.float32)
        oi = 0
        for op in self.engine.players:
            if op.pid == p.pid:
                continue
            op_pwr = _est_board_pwr(op)
            op_3s = sum(1 for u in op.board.values() if u.star >= 3)
            op_45_2s = sum(1 for u in op.board.values() if self.cat.units[u.uid].cost >= 4 and u.star >= 2)
            opp_t[oi, 0] = 1.0 if op.alive else 0.0
            opp_t[oi, 1] = max(0.0, op.hp) / 100.0
            opp_t[oi, 2] = op.level / 10.0
            opp_t[oi, 3] = min(100.0, op.gold) / 100.0
            opp_t[oi, 4] = max(-6.0, min(6.0, float(op.streak))) / 6.0
            opp_t[oi, 5] = len(op.board) / 10.0
            opp_t[oi, 6] = min(6.0, float(p.rounds_since_faced.get(op.pid, 5))) / 6.0
            opp_t[oi, 7] = sum(len(u.items) for u in op.board.values()) / 15.0
            opp_t[oi, 8] = min(5.0, float(op_3s)) / 5.0
            opp_t[oi, 9] = min(6.0, float(op_45_2s)) / 6.0
            opp_t[oi, 10] = min(1.5, op_pwr / 320.0)
            opp_t[oi, 11] = min(1.5, (op_pwr / my_pwr_o) * 0.5) + (0.25 if op.level >= 9 else 0.0) + (0.25 if op.level >= 10 else 0.0)
            oi += 1

        # 8. Buff hexes (28,) + Interactive Carousel offers (9, 5) + Anvil choices (4, 4)
        buff_hex_v = np.zeros(BOARD_ROWS * BOARD_COLS, dtype=np.float32)
        for (br, bc), bkind in p.buff_hexes.items():
            if 0 <= br < BOARD_ROWS and 0 <= bc < BOARD_COLS:
                buff_hex_v[br * BOARD_COLS + bc] = 1.0 if bkind == "spotlight" else 0.5

        carousel_t = np.zeros((9, 5), dtype=np.float32)
        if p.pending_carousel:
            for ci, (cuid, ciid) in enumerate(self.engine.carousel_offers[:9]):
                cud = self.cat.units[cuid]
                carousel_t[ci, 0] = 1.0
                carousel_t[ci, 1] = (cuid + 1) / float(self._n_units)
                carousel_t[ci, 2] = cud.cost / 7.0
                carousel_t[ci, 3] = (ciid + 1) / float(self._n_items) if ciid >= 0 else 0.0
                carousel_t[ci, 4] = self.engine._comp_unit_priority(p, cuid) / 100.0

        anvil_t = np.zeros((4, 4), dtype=np.float32)
        for ai, aiid in enumerate(p.pending_anvil_choices[:4]):
            ad_it = self.cat.items[aiid]
            anvil_t[ai, 0] = 1.0
            anvil_t[ai, 1] = (aiid + 1) / float(self._n_items)
            anvil_t[ai, 2] = 1.0 if ad_it.category == "component" else (0.5 if ad_it.category == "craftable" else 0.75)
            anvil_t[ai, 3] = 1.0 if ad_it.category == "artifact" else 0.0

        return {
            "global": gvec,
            "board": board_t,
            "bench": bench_t,
            "shop": shop_t,
            "items": item_t,
            "traits": traits_v,
            "opponents": opp_t,
            "buff_hexes": buff_hex_v,
            "carousel": carousel_t,
            "anvil": anvil_t,
        }

    def get_obs_flat(self, player: Optional[PlayerState] = None) -> np.ndarray:
        """Return canonical 636-dim core observation vector (compatible with real telemetry dataset)."""
        d = self.get_obs_dict(player=player)
        core_keys = ("global", "board", "bench", "shop", "items", "traits", "opponents")
        return np.concatenate([d[k].ravel() for k in core_keys]).astype(np.float32)

    def get_full_obs_flat(self, player: Optional[PlayerState] = None) -> np.ndarray:
        """Return extended 725-dim observation vector including buff_hexes, carousel offers & anvil offers."""
        d = self.get_obs_dict(player=player)
        return np.concatenate([v.ravel() for v in d.values()]).astype(np.float32)

    @property
    def obs_dim(self) -> int:
        # Core 664-dim (V9): 32 + 28*12(336) + 9*8(72) + 5*8(40) + 10*5(50) + n_traits(50) + 7*12(84)
        return 32 + 28 * 12 + 9 * 8 + 5 * 8 + 10 * 5 + self._n_traits + 7 * 12

    @property
    def full_obs_dim(self) -> int:
        # Core 636 + buff_hexes(28) + carousel(45) + anvil(16) = 725
        return self.obs_dim + 28 + 9 * 5 + 4 * 4

    # ------------------------------------------------------------------
    # Legal Action Masks & Step Execution
    # ------------------------------------------------------------------
    def legal_factorized_op_mask(self, player: Optional[PlayerState] = None) -> np.ndarray:
        """Legal high-level operation mask (13,) for 2-head factorized RL (`mode='full'`)."""
        p = player if player is not None else self.agent
        mask = np.zeros(NUM_FACTORIZED_OPS, dtype=np.float32)
        if p.pending_carousel and self.engine.carousel_offers:
            mask[FOP_PICK_CAROUSEL] = 1.0
            return mask
        if p.pending_augment_choices:
            mask[FOP_AUGMENT] = 1.0
            return mask
        if p.pending_anvil_choices:
            mask[FOP_PICK_ANVIL] = 1.0
            return mask
        mask[FOP_END_TURN] = 1.0
        if self._micro_steps_this_round >= self.max_micro_steps:
            return mask
        has_bench_room = p.first_empty_bench() >= 0
        for uid in p.shop:
            if uid >= 0 and p.gold >= self.cat.units[uid].cost:
                if has_bench_room or sum(1 for u in p.all_units() if u.uid == uid and u.star == 1) >= 2:
                    mask[FOP_BUY_SHOP] = 1.0
                    break
        if p.free_rerolls > 0 or p.gold >= 2:
            mask[FOP_REROLL] = 1.0
        if p.level < 10 and not p.has_march_of_progress and ((p.has_cruel_pact and p.hp > 6) or (not p.has_cruel_pact and p.gold >= 4)):
            mask[FOP_BUY_XP] = 1.0
        if p.bench_count() > 0:
            mask[FOP_SELL_BENCH] = 1.0
            mask[FOP_DEPLOY_TO_HEX] = 1.0
        if p.board:
            mask[FOP_SELL_BOARD] = 1.0
            mask[FOP_MOVE_BOARD_HEX] = 1.0
            if has_bench_room:
                mask[FOP_BENCH_BOARD_HEX] = 1.0
            if any(self.engine.can_equip_item(u, iid) for iid in p.item_bench for u in p.board.values()):
                mask[FOP_EQUIP_TO_HEX] = 1.0
        return mask

    def legal_factorized_arg_mask(self, op: int, player: Optional[PlayerState] = None) -> np.ndarray:
        """Return exact legal argument mask for a chosen factorized operation `op`."""
        p = player if player is not None else self.agent
        if op == FOP_BUY_SHOP:
            m = np.zeros(SHOP_SIZE, dtype=np.float32)
            has_br = p.first_empty_bench() >= 0
            for s, uid in enumerate(p.shop):
                if uid >= 0 and p.gold >= self.cat.units[uid].cost and (has_br or sum(1 for u in p.all_units() if u.uid == uid and u.star == 1) >= 2):
                    m[s] = 1.0
            return m
        if op == FOP_SELL_BENCH:
            return np.array([1.0 if p.bench[i] is not None else 0.0 for i in range(BENCH_SIZE)], dtype=np.float32)
        if op in (FOP_SELL_BOARD, FOP_BENCH_BOARD_HEX):
            m = np.zeros(28, dtype=np.float32)
            for (r, c) in p.board:
                m[r * BOARD_COLS + c] = 1.0
            return m
        if op == FOP_DEPLOY_TO_HEX:
            m = np.zeros(BENCH_SIZE * 28, dtype=np.float32)
            used_ts = p.used_team_slots(self.cat)
            max_ts = p.max_team_size(self.cat)
            for bi, bu in enumerate(p.bench):
                if bu is None:
                    continue
                new_ts = self.cat.units[bu.uid].team_slots
                for hx in range(28):
                    rc = (hx // BOARD_COLS, hx % BOARD_COLS)
                    ex = p.board.get(rc)
                    old_ts = self.cat.units[ex.uid].team_slots if ex is not None else 0
                    if used_ts - old_ts + new_ts <= max_ts:
                        m[bi * 28 + hx] = 1.0
            return m
        if op == FOP_MOVE_BOARD_HEX:
            m = np.zeros(28 * 28, dtype=np.float32)
            for (sr, sc) in p.board:
                sh = sr * BOARD_COLS + sc
                for dh in range(28):
                    if dh != sh:
                        m[sh * 28 + dh] = 1.0
            return m
        if op == FOP_EQUIP_TO_HEX:
            m = np.zeros(ITEM_BENCH_MAX * 28, dtype=np.float32)
            for ii, iid in enumerate(p.item_bench[:ITEM_BENCH_MAX]):
                for (r, c), bu in p.board.items():
                    if self.engine.can_equip_item(bu, iid):
                        m[ii * 28 + r * BOARD_COLS + c] = 1.0
            return m
        if op == FOP_AUGMENT:
            m = np.zeros(6, dtype=np.float32)
            for i in range(len(p.pending_augment_choices)):
                m[i] = 1.0
                if not p.augment_rerolls_used[i]:
                    m[3 + i] = 1.0
            return m
        if op == FOP_PICK_CAROUSEL:
            m = np.zeros(9, dtype=np.float32)
            for i in range(min(9, len(self.engine.carousel_offers))):
                m[i] = 1.0
            return m
        if op == FOP_PICK_ANVIL:
            m = np.zeros(4, dtype=np.float32)
            for i in range(min(4, len(p.pending_anvil_choices))):
                m[i] = 1.0
            return m
        return np.ones(1, dtype=np.float32)

    def step_factorized(self, op: int, arg: int = 0) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute a 2-head factorized action `(op, arg)` with exact hex/unit/carousel/anvil control!"""
        if self.engine.done:
            return self.get_full_obs_flat(), 0.0, True, False, self._make_info()
        p = self.agent
        prev_hp = p.hp
        prev_2stars = sum(1 for u in p.all_units() if u.star >= 2)
        combat_res: Optional[Dict[str, Any]] = None
        end_planning = False

        if op == FOP_PICK_CAROUSEL and p.pending_carousel:
            self.engine.action_pick_carousel(p, arg)
            self._advance_auto_carousels()
            return self.get_full_obs_flat(), 0.0, bool(self.engine.done), False, self._make_info()
        if op == FOP_AUGMENT and p.pending_augment_choices:
            if arg >= 3:
                self.engine.action_reroll_augment_slot(p, arg - 3)
            else:
                self.engine.action_pick_augment(p, arg)
            return self.get_full_obs_flat(), 0.0, False, False, self._make_info()
        if op == FOP_PICK_ANVIL and p.pending_anvil_choices:
            self.engine.action_pick_anvil(p, arg)
            return self.get_full_obs_flat(), 0.0, False, False, self._make_info()

        if op == FOP_END_TURN or self._micro_steps_this_round >= self.max_micro_steps:
            end_planning = True
        else:
            if op == FOP_BUY_SHOP:
                self.engine.action_buy_shop(p, arg)
            elif op == FOP_REROLL:
                self.engine.action_reroll(p)
            elif op == FOP_BUY_XP:
                self.engine.action_buy_xp(p)
            elif op == FOP_SELL_BENCH:
                self.engine.action_sell_bench(p, arg)
            elif op == FOP_SELL_BOARD:
                self.engine.action_sell_board(p, (arg // BOARD_COLS, arg % BOARD_COLS))
            elif op == FOP_DEPLOY_TO_HEX:
                bi, hx = arg // 28, arg % 28
                self.engine.action_deploy_or_swap(p, bi, (hx // BOARD_COLS, hx % BOARD_COLS))
            elif op == FOP_MOVE_BOARD_HEX:
                sh, dh = arg // 28, arg % 28
                self.engine.action_move_board(p, (sh // BOARD_COLS, sh % BOARD_COLS), (dh // BOARD_COLS, dh % BOARD_COLS))
            elif op == FOP_BENCH_BOARD_HEX:
                self.engine.action_bench_unit(p, (arg // BOARD_COLS, arg % BOARD_COLS))
            elif op == FOP_EQUIP_TO_HEX:
                ii, hx = arg // 28, arg % 28
                tu = p.board.get((hx // BOARD_COLS, hx % BOARD_COLS))
                if tu is not None:
                    self.engine.action_equip_item(p, ii, tu)
            self._micro_steps_this_round += 1
            if self._micro_steps_this_round >= self.max_micro_steps:
                end_planning = True

        reward = 0.0
        if end_planning:
            self._micro_steps_this_round = 0
            combat_res = self.engine.resolve_combat_and_advance()
            self._advance_auto_carousels()
            hp_lost = max(0, prev_hp - p.hp)
            reward -= 0.015 * hp_lost
            if p.last_combat_won > 0:
                reward += 0.15
            new_2stars = sum(1 for u in p.all_units() if u.star >= 2)
            if new_2stars > prev_2stars:
                reward += 0.08 * (new_2stars - prev_2stars)

        done = bool(self.engine.done or not p.alive)
        if done:
            if not self.engine.done:
                while not self.engine.done:
                    self.engine.resolve_combat_and_advance()
            pl = p.placement if 1 <= p.placement <= 8 else 8
            reward += PLACEMENT_REWARD.get(pl, -5.0)
        return self.get_full_obs_flat(), float(reward), done, False, self._make_info(combat_res)

    def legal_action_mask(self, player: Optional[PlayerState] = None) -> np.ndarray:
        p = player if player is not None else self.agent
        if self.mode == "full":
            return self.legal_factorized_op_mask(p)
        if self.mode == "hybrid":
            mask = np.zeros(len(HYBRID_ACTIONS), dtype=np.float32)
            if p.pending_augment_choices:
                for i in range(len(p.pending_augment_choices)):
                    mask[9 + i] = 1.0
                return mask
            mask[0] = 1.0  # HOLD_ECON
            is_pve = (self.engine.stage == 1 or self.engine.rnd == 7)
            xp_need = self.engine.xp_needed(p)
            cost_lvl = int(math.ceil(xp_need / 4.0)) * 4 if xp_need > 0 else 0
            can_xp = (p.level < 10 and not p.has_march_of_progress and ((p.has_cruel_pact and p.hp > 6) or (not p.has_cruel_pact and p.gold >= 4)))
            if can_xp:
                mask[1] = 1.0
            if can_xp and cost_lvl > 0 and (p.gold >= cost_lvl if not p.has_cruel_pact else p.hp > (cost_lvl // 4) * 6):
                mask[2] = 1.0
            if not is_pve:
                if p.gold >= 52 or p.free_rerolls > 0:
                    mask[3] = 1.0
                if p.gold >= 32:
                    mask[4] = 1.0
                if p.gold >= 22:
                    mask[5] = 1.0
                if p.gold >= 12:
                    mask[6] = 1.0
                if p.gold >= 2:
                    mask[7] = 1.0
                if p.level < 10 and cost_lvl > 0 and p.gold >= cost_lvl + 12:
                    mask[8] = 1.0
            return mask

        # Granular MICRO mode mask (69 actions, incl. interactive Carousel & Anvil when active!)
        mask = np.zeros(MICRO_NUM_ACTIONS, dtype=np.float32)
        if p.pending_carousel and self.engine.carousel_offers:
            for i in range(min(9, len(self.engine.carousel_offers))):
                mask[MICRO_PICK_CAROUSEL_BASE + i] = 1.0
            return mask
        if p.pending_augment_choices:
            for i in range(len(p.pending_augment_choices)):
                mask[MICRO_PICK_AUG_BASE + i] = 1.0
                if not p.augment_rerolls_used[i]:
                    mask[MICRO_REROLL_AUG_BASE + i] = 1.0
            return mask
        if p.pending_anvil_choices:
            for i in range(min(4, len(p.pending_anvil_choices))):
                mask[MICRO_PICK_ANVIL_BASE + i] = 1.0
            return mask

        mask[MICRO_END_TURN] = 1.0
        if self._micro_steps_this_round >= self.max_micro_steps:
            return mask

        # Shop buys
        has_bench_room = p.first_empty_bench() >= 0
        for s in range(SHOP_SIZE):
            uid = p.shop[s]
            if uid >= 0 and p.gold >= self.cat.units[uid].cost:
                if has_bench_room or sum(1 for u in p.all_units() if u.uid == uid and u.star == 1) >= 2:
                    mask[MICRO_BUY_BASE + s] = 1.0
        # Reroll & Buy XP
        if p.free_rerolls > 0 or p.gold >= 2:
            mask[MICRO_REROLL] = 1.0
        if p.level < 10 and not p.has_march_of_progress and ((p.has_cruel_pact and p.hp > 6) or (not p.has_cruel_pact and p.gold >= 4)):
            mask[MICRO_BUY_XP] = 1.0
        # Bench sell & deploy
        for bi in range(BENCH_SIZE):
            if p.bench[bi] is not None:
                mask[MICRO_SELL_BENCH_BASE + bi] = 1.0
                mask[MICRO_DEPLOY_BASE + bi] = 1.0
        # Item equip & consumable use
        board_vals = list(p.board.values())
        for ii, iid in enumerate(p.item_bench[:ITEM_BENCH_MAX]):
            idef = self.cat.items[iid]
            if idef.category == "consumable":
                if any(self.engine.can_equip_item(u, iid) for u in board_vals):
                    mask[MICRO_CONSUMABLE_BASE + ii] = 1.0
            elif any(self.engine.can_equip_item(u, iid) for u in board_vals):
                mask[MICRO_EQUIP_BASE + ii] = 1.0
        # Board helpers
        if p.board:
            mask[MICRO_AUTO_POSITION] = 1.0
            mask[MICRO_SWAP_CORNERS] = 1.0
            if has_bench_room:
                mask[MICRO_BENCH_WEAKEST] = 1.0
        if sum(1 for iid in p.item_bench if self.cat.items[iid].category == "component") >= 2 and p.board:
            mask[MICRO_CRAFT_BEST_BIS] = 1.0
        return mask

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.engine.done:
            return self.get_obs_flat(), 0.0, True, False, self._make_info()

        p = self.agent
        prev_hp = p.hp
        prev_2stars = sum(1 for u in p.all_units() if u.star >= 2)
        combat_res: Optional[Dict[str, Any]] = None
        end_planning = False

        if self.mode == "hybrid":
            if p.pending_augment_choices:
                slot = max(0, min(len(p.pending_augment_choices) - 1, action - 9))
                self.engine.action_pick_augment(p, slot)
                return self.get_obs_flat(), 0.05, False, False, self._make_info()
            self._apply_hybrid_action(p, action)
            end_planning = True
        else:
            if p.pending_carousel and self.engine.carousel_offers:
                self.engine.action_pick_carousel(p, max(0, action - MICRO_PICK_CAROUSEL_BASE))
                self._advance_auto_carousels()
                return self.get_obs_flat(), 0.0, bool(self.engine.done), False, self._make_info()
            if p.pending_augment_choices:
                if MICRO_REROLL_AUG_BASE <= action < MICRO_REROLL_AUG_BASE + 3:
                    self.engine.action_reroll_augment_slot(p, action - MICRO_REROLL_AUG_BASE)
                else:
                    slot = max(0, min(len(p.pending_augment_choices) - 1, action - MICRO_PICK_AUG_BASE))
                    self.engine.action_pick_augment(p, slot)
                return self.get_obs_flat(), 0.0, False, False, self._make_info()
            if p.pending_anvil_choices:
                slot_a = max(0, min(len(p.pending_anvil_choices) - 1, action - MICRO_PICK_ANVIL_BASE))
                self.engine.action_pick_anvil(p, slot_a)
                return self.get_obs_flat(), 0.0, False, False, self._make_info()

            if action == MICRO_END_TURN or self._micro_steps_this_round >= self.max_micro_steps:
                end_planning = True
            else:
                self._apply_micro_action(p, action)
                self._micro_steps_this_round += 1
                if self._micro_steps_this_round >= self.max_micro_steps:
                    end_planning = True

        reward = 0.0
        if end_planning:
            self._micro_steps_this_round = 0
            combat_res = self.engine.resolve_combat_and_advance()
            self._advance_auto_carousels()
            # Dense combat shaping
            hp_lost = max(0, prev_hp - p.hp)
            reward -= 0.015 * hp_lost
            if p.last_combat_won > 0:
                reward += 0.15
            new_2stars = sum(1 for u in p.all_units() if u.star >= 2)
            if new_2stars > prev_2stars:
                reward += 0.08 * (new_2stars - prev_2stars)

        done = bool(self.engine.done or not p.alive)
        if done:
            if not self.engine.done:
                # Finish remaining lobby rounds cleanly so exact placements settle
                while not self.engine.done:
                    self.engine.resolve_combat_and_advance()
            pl = p.placement if 1 <= p.placement <= 8 else 8
            reward += PLACEMENT_REWARD.get(pl, -5.0)

        return self.get_obs_flat(), float(reward), done, False, self._make_info(combat_res)

    def _apply_hybrid_action(self, p: PlayerState, act: int) -> None:
        # 0) Smart bench cleanup when bench fills so 3*-chase & 4-5c pair buys NEVER stall!
        def _clean_bench_if_full() -> None:
            if p.bench_count() < 7:
                return
            owned_c = p.owned_copy_counts()
            cands = []
            for bi, bu in enumerate(p.bench):
                if bu is None:
                    continue
                pr = self.engine._comp_unit_priority(p, bu.uid)
                oc = owned_c.get(bu.uid, 1)
                # Never sell active 3* chases (>=4 copies) or high-priority core pairs
                if oc >= 4 and pr >= 50.0:
                    continue
                if bu.star >= 2 and pr >= 60.0:
                    continue
                cands.append((pr + (25.0 if oc >= 2 else 0.0) + bu.star * 20.0, bi))
            cands.sort()
            for _, bi in cands[:2]:
                self.engine.action_sell_bench(p, bi)

        # 1) Buy priority cards from current shop (respecting 3* chase & pair upgrades!)
        def _buy(fl: int) -> None:
            _clean_bench_if_full()
            owned_c = p.owned_copy_counts()
            for s in range(SHOP_SIZE):
                uid = p.shop[s]
                if uid < 0:
                    continue
                ud = self.cat.units[uid]
                pr = self.engine._comp_unit_priority(p, uid)
                oc = owned_c.get(uid, 0)
                if oc >= 9:
                    continue
                want = (
                    pr >= 30.0
                    or (self.engine.stage <= 2 and ud.cost <= 2 and oc >= 1)
                    or (p.policy_style == "reroll_1c" and ud.cost == 1 and oc >= 1)
                    or (p.policy_style == "reroll_2c" and ud.cost == 2 and oc >= 1)
                )
                eff_fl = 0 if (pr >= 80.0 or oc in (2, 7, 8)) else fl
                if want and p.gold - ud.cost >= eff_fl:
                    if p.first_empty_bench() < 0:
                        _clean_bench_if_full()
                    if self.engine.action_buy_shop(p, s):
                        owned_c = p.owned_copy_counts()

        init_fl = min(50, (p.gold // 10) * 10) if act in (0, 1, 3) else 0
        _buy(init_fl)

        xp_need = self.engine.xp_needed(p)
        clicks_lvl = int(math.ceil(xp_need / 4.0)) if xp_need > 0 else 0

        def _roll(fl: int, max_r: int = 12) -> None:
            for _ in range(max_r):
                if p.free_rerolls > 0 or p.gold >= fl + 2:
                    if not self.engine.action_reroll(p):
                        break
                    _buy(fl)
                else:
                    break

        if act == 1:
            if p.gold >= 54:
                for _ in range(min(clicks_lvl, (p.gold - 50) // 4)):
                    self.engine.action_buy_xp(p)
            else:
                self.engine.action_buy_xp(p)
        elif act == 2:
            for _ in range(clicks_lvl):
                self.engine.action_buy_xp(p)
        elif act == 3:
            _roll(50, 10)
        elif act == 4:
            _roll(30, 12)
        elif act == 5:
            _roll(20, 14)
        elif act == 6:
            _roll(10, 15)
        elif act == 7:
            _roll(0, 18)
        elif act == 8:
            for _ in range(clicks_lvl):
                self.engine.action_buy_xp(p)
            _roll(10, 12)

        self.engine._auto_optimize_board_and_items(p)
        _clean_bench_if_full()

    def _apply_micro_action(self, p: PlayerState, act: int) -> None:
        if MICRO_BUY_BASE <= act < MICRO_BUY_BASE + SHOP_SIZE:
            self.engine.action_buy_shop(p, act - MICRO_BUY_BASE)
        elif act == MICRO_REROLL:
            self.engine.action_reroll(p)
        elif act == MICRO_BUY_XP:
            self.engine.action_buy_xp(p)
        elif MICRO_SELL_BENCH_BASE <= act < MICRO_SELL_BENCH_BASE + BENCH_SIZE:
            self.engine.action_sell_bench(p, act - MICRO_SELL_BENCH_BASE)
        elif MICRO_DEPLOY_BASE <= act < MICRO_DEPLOY_BASE + BENCH_SIZE:
            bi = act - MICRO_DEPLOY_BASE
            bu = p.bench[bi]
            if bu is not None:
                ud = self.cat.units[bu.uid]
                if p.used_team_slots(self.cat) + ud.team_slots <= p.max_team_size(self.cat):
                    rc = self.engine._find_default_hex(p, ud.is_melee)
                    if rc is not None:
                        self.engine.action_deploy_or_swap(p, bi, rc)
                elif p.board:
                    weak_rc = min(p.board.keys(), key=lambda k: (p.board[k].star, self.cat.units[p.board[k].uid].cost, len(p.board[k].items)))
                    self.engine.action_deploy_or_swap(p, bi, weak_rc)
        elif MICRO_EQUIP_BASE <= act < MICRO_EQUIP_BASE + ITEM_BENCH_MAX:
            ii = act - MICRO_EQUIP_BASE
            if ii < len(p.item_bench):
                iid = p.item_bench[ii]
                cands = sorted(p.board.values(), key=lambda u: -(self.engine._comp_unit_priority(p, u.uid) + u.star * 35))
                for tu in cands:
                    if self.engine.action_equip_item(p, ii, tu):
                        break
        elif MICRO_CONSUMABLE_BASE <= act < MICRO_CONSUMABLE_BASE + ITEM_BENCH_MAX:
            ii = act - MICRO_CONSUMABLE_BASE
            if ii < len(p.item_bench):
                iid = p.item_bench[ii]
                cands = sorted(p.board.values(), key=lambda u: -(self.engine._comp_unit_priority(p, u.uid) + u.star * 35))
                for tu in cands:
                    if self.engine.action_equip_item(p, ii, tu):
                        break
        elif act == MICRO_AUTO_POSITION:
            self.engine._auto_optimize_board_and_items(p)
        elif act == MICRO_SWAP_CORNERS:
            # Mirror left <-> right across column 3 for anti-assassin / corner dodging
            new_b = {}
            for (r, c), bu in p.board.items():
                nc = 6 - c
                bu.col = nc
                new_b[(r, nc)] = bu
            p.board = new_b
        elif act == MICRO_BENCH_WEAKEST and p.board:
            weak_rc = min(p.board.keys(), key=lambda k: (p.board[k].star, self.cat.units[p.board[k].uid].cost))
            self.engine.action_bench_unit(p, weak_rc)
        elif act == MICRO_CRAFT_BEST_BIS:
            self.engine._auto_optimize_board_and_items(p)


def _worker_rollout(args: Tuple[int, str, int]) -> Dict[str, Any]:
    seed, mode, n_eps = args
    env = TFTSet19Env(mode=mode, seed=seed)
    placements: List[int] = []
    final_stages: List[int] = []
    final_levels: List[int] = []
    total_steps = 0
    for ep in range(n_eps):
        obs, info = env.reset(seed=seed + ep * 1009)
        done = False
        while not done:
            mask = info["action_mask"]
            legal = np.flatnonzero(mask > 0.5)
            if mode == "hybrid" and len(legal) > 0:
                if env.agent.pending_augment_choices:
                    act = 9 + env.engine._heuristic_pick_augment(env.agent)
                else:
                    # Simple heuristic rollout for benchmarking
                    env.engine.run_heuristic_turn(env.agent)
                    act = 0
            else:
                act = int(legal[0]) if len(legal) > 0 else 0
            obs, _r, done, _tr, info = env.step(act)
            total_steps += 1
        placements.append(int(info["placement"] or 8))
        final_stages.append(env.engine.stage)
        final_levels.append(int(info["level"] or 1))
    return {
        "placements": placements,
        "final_stages": final_stages,
        "final_levels": final_levels,
        "total_steps": total_steps,
    }


def run_parallel_rollouts(num_matches: int = 100, mode: str = "hybrid", workers: int = 8, seed: int = 42) -> Dict[str, Any]:
    """Run full 8-player Set 19 hex-combat matches in parallel across CPU cores."""
    w = max(1, min(workers, num_matches))
    per_w = [num_matches // w + (1 if i < (num_matches % w) else 0) for i in range(w)]
    tasks = [(seed + i * 100000, mode, n_ep) for i, n_ep in enumerate(per_w) if n_ep > 0]
    all_pl: List[int] = []
    all_st: List[int] = []
    all_lv: List[int] = []
    tot_steps = 0
    if w == 1:
        res_list = [_worker_rollout(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=w) as ex:
            res_list = list(ex.map(_worker_rollout, tasks))
    for r in res_list:
        all_pl.extend(r["placements"])
        all_st.extend(r["final_stages"])
        all_lv.extend(r["final_levels"])
        tot_steps += r["total_steps"]
    return {
        "matches": len(all_pl),
        "total_steps": tot_steps,
        "avg_placement": round(sum(all_pl) / max(1, len(all_pl)), 3),
        "top4_rate": round(sum(1 for x in all_pl if x <= 4) / max(1, len(all_pl)), 3),
        "top1_rate": round(sum(1 for x in all_pl if x == 1) / max(1, len(all_pl)), 3),
        "avg_final_stage": round(sum(all_st) / max(1, len(all_st)), 2),
        "avg_final_level": round(sum(all_lv) / max(1, len(all_lv)), 2),
        "placement_hist": {k: all_pl.count(k) for k in range(1, 9)},
    }
