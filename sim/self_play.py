#!/usr/bin/env python3
"""
sim/self_play.py — 8-Player Multi-Agent Self-Play Rollout Engine for TFT Set 19.

Controls all 8 seats in `TFTSet19MatchEngine` simultaneously so a training loop can pit:
  - 8 copies of the current policy (pure self-play, 8x sample efficiency per match), OR
  - Mixed lobbies (e.g. 4 current policy + 2 historical checkpoint pool + 2 Challenger heuristic bots)

Returns per-seat discounted trajectories `(obs, mask, action, reward, done, return_g, placement)`
ready for MaskablePPO, V-trace / IMPALA, AlphaZero, or Decision Transformer training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import Set19Catalog, get_sim_catalog
from .gym_env import HYBRID_ACTIONS, PLACEMENT_REWARD, TFTSet19Env
from .match_engine import PlayerState

# Policy callable: (obs_636, legal_mask_12, player_state, env) -> action_int
SeatPolicyFn = Callable[[np.ndarray, np.ndarray, PlayerState, TFTSet19Env], int]


@dataclass
class SeatTrajectory:
    pid: int
    policy_tag: str
    obs: List[np.ndarray] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    placement: int = 8
    final_stage: int = 1
    final_level: int = 1

    def compute_returns(self, gamma: float = 0.99) -> np.ndarray:
        n = len(self.rewards)
        rets = np.zeros(n, dtype=np.float32)
        g = 0.0
        for i in range(n - 1, -1, -1):
            g = self.rewards[i] + gamma * g
            rets[i] = g
        return rets


def heuristic_hybrid_policy(
    obs: np.ndarray, mask: np.ndarray, p: PlayerState, env: TFTSet19Env
) -> int:
    """Calibrated Gold III / Challenger diversified lobby heuristic (reroll 3*, fast 9, fast 10 cap)."""
    if p.pending_augment_choices:
        return 9 + env.engine._heuristic_pick_augment(p)
    st, rn = env.engine.stage, env.engine.rnd
    ridx = st * 10 + rn
    style = p.policy_style
    xp_cost = int(np.ceil(env.engine.xp_needed(p) / 4.0)) * 4
    n_3s = sum(1 for u in p.board.values() if u.star >= 3)
    n_2s = sum(1 for u in p.board.values() if u.star >= 2)
    n_45_2s = sum(1 for u in p.board.values() if env.cat.units[u.uid].cost >= 4 and u.star >= 2)
    lv8_stabilized = (n_2s >= 4 and n_45_2s >= 1) or n_2s >= 5 or n_3s >= 1

    # 1) Reroll styles: strictly hold Lv 5/6 on Stage 3-4 & slow-roll ROLL_50 (act=3) to hit 2+ 3* carries!
    if style == "reroll_1c" and p.level <= 5 and st in (3, 4) and n_3s < 2 and p.hp > 20:
        if p.gold >= 52 and mask[3] > 0.5:
            return 3
        if st == 4 and rn >= 5 and p.gold >= 32 and mask[4] > 0.5:
            return 4
        return 0
    if style == "reroll_2c" and p.level <= 6 and st in (3, 4) and n_3s < 2 and p.hp > 20:
        if p.level < 6 and ridx >= 32 and mask[2] > 0.5 and p.gold - xp_cost >= 20:
            return 2
        if p.level == 6 and p.gold >= 52 and mask[3] > 0.5:
            return 3
        if p.level == 6 and st == 4 and rn >= 5 and p.gold >= 32 and mask[4] > 0.5:
            return 4
        return 0

    # 2) Stage 4-5+/5+ Lv 9 & Stage 5-5+/6+ Lv 10 endgame cap pushes (calibrated to real Gold III winners: 79% Lv9+, 35% Lv10!)
    if st >= 5 and p.level == 8 and lv8_stabilized:
        if mask[2] > 0.5 and p.gold - xp_cost >= (4 if (rn >= 2 or p.hp <= 35) else 10):
            return 2
        if p.gold >= 34 and mask[1] > 0.5:
            return 1
    if st >= 5 and p.level == 9 and (n_2s >= 5 or n_45_2s >= 2 or n_3s >= 1) and p.hp >= 22:
        if mask[2] > 0.5 and p.gold - xp_cost >= (2 if st >= 6 else 10):
            return 2
        if (st >= 6 or rn >= 4) and p.gold >= 36 and mask[1] > 0.5:
            return 1

    # 3) Contest-meta early Stage 4 Lv8 rolldown
    if style == "contest_meta" and st == 4 and rn in (1, 2) and p.level >= 7 and p.gold >= 22 and mask[6] > 0.5:
        return 6

    # 4) Standard leveling curve (Lv 4 at 2-1, Lv 5 at 2-5, Lv 6 at 3-2, Lv 7 at 3-5/4-1, Lv 8 at 4-2/4-5)
    lvl_rounds = (21, 23, 25, 31, 32, 35, 41, 42, 45) if style == "tempo" else (21, 25, 32, 41, 42, 45)
    if ridx in lvl_rounds and p.level < 8 and mask[2] > 0.5:
        reserve = 4 if (st <= 2 or p.hp <= 35) else (22 if (style == "fast9" and st <= 4 and p.hp > 50) else 10)
        if p.gold - xp_cost >= reserve:
            if ridx >= 42 and p.level == 7 and mask[8] > 0.5:
                return 8
            return 2

    # 5) Emergency survival all-in
    if p.hp <= 22 and st >= 4 and mask[7] > 0.5:
        return 7

    # 6) Lv 8 stabilization roll (STOP rolling once stabilized so econ builds for Lv 9!)
    if st == 4 and p.level == 8 and not lv8_stabilized and mask[6] > 0.5 and p.gold >= 14:
        return 6
    if st >= 5 and p.level == 8 and not lv8_stabilized and mask[6] > 0.5 and p.gold >= 14:
        return 6

    # 7) Lv 9/10 rolling vs saving for Lv 10
    if p.level == 9 and st >= 5:
        want_lv10 = (n_2s >= 6 or n_45_2s >= 2) and p.hp >= 26 and xp_cost <= p.gold + 32
        if want_lv10:
            if p.gold >= 54 and mask[1] > 0.5:
                return 1
            return 0
        if p.gold >= 22 and mask[5] > 0.5:
            return 5
    if p.level >= 10 and p.gold >= 12 and mask[6] > 0.5:
        return 6

    # 8) Excess econ above 50g -> pump XP toward Lv 9/10!
    if p.gold >= 54 and mask[1] > 0.5 and (p.level < 10):
        return 1
    if p.free_rerolls > 0 and mask[3] > 0.5:
        return 3
    return 0


class MultiAgentSelfPlayEnv:
    """Runs a complete 8-player Set 19 match collecting trajectories for all 8 seats simultaneously."""

    def __init__(self, catalog: Optional[Set19Catalog] = None, gamma: float = 0.99) -> None:
        self.cat = catalog or get_sim_catalog()
        self.gamma = gamma
        self.env = TFTSet19Env(mode="hybrid", interactive_draft=False, catalog=self.cat)

    def run_match(
        self,
        seat_policies: Sequence[Tuple[str, SeatPolicyFn]],
        seed: int = 42,
    ) -> List[SeatTrajectory]:
        """Run one full 8-player hex-combat match with per-seat policies and return all 8 trajectories."""
        assert len(seat_policies) == 8, f"Expected 8 seat policies, got {len(seat_policies)}"
        self.env.reset(seed=seed)
        eng = self.env.engine

        trajs = [SeatTrajectory(pid=i, policy_tag=seat_policies[i][0]) for i in range(8)]
        prev_hp = [100] * 8
        prev_2s = [0] * 8

        # Build bot_policies dict so engine executes all 8 seats cleanly during each round
        while not eng.done:
            if eng.round_type == "carousel":
                eng.resolve_combat_and_advance()
                continue

            alive_now = [p for p in eng.players if p.alive]
            step_recorded = [False] * 8

            # 1) Augment choices first (all alive players needing an augment)
            for p in alive_now:
                if p.pending_augment_choices:
                    obs = self.env.get_obs_flat(player=p)
                    mask = self.env.legal_action_mask(player=p)
                    act = int(seat_policies[p.pid][1](obs, mask, p, self.env))
                    if mask[act] < 0.5:
                        legal = np.flatnonzero(mask > 0.5)
                        act = int(legal[0]) if len(legal) > 0 else 9
                    trajs[p.pid].obs.append(obs)
                    trajs[p.pid].masks.append(mask)
                    trajs[p.pid].actions.append(act)
                    trajs[p.pid].rewards.append(0.0)
                    trajs[p.pid].dones.append(False)
                    eng.action_pick_augment(p, max(0, min(len(p.pending_augment_choices) - 1, act - 9)))
                if p.pending_anvil_choices:
                    eng.action_pick_anvil(p, eng._heuristic_pick_anvil(p))

            # 2) Planning action for all 8 alive seats
            for p in alive_now:
                obs = self.env.get_obs_flat(player=p)
                mask = self.env.legal_action_mask(player=p)
                act = int(seat_policies[p.pid][1](obs, mask, p, self.env))
                if act < 0 or act >= len(HYBRID_ACTIONS) or mask[act] < 0.5:
                    legal = np.flatnonzero(mask > 0.5)
                    act = int(legal[0]) if len(legal) > 0 else 0
                prev_hp[p.pid] = p.hp
                prev_2s[p.pid] = sum(1 for u in p.all_units() if u.star >= 2)
                trajs[p.pid].obs.append(obs)
                trajs[p.pid].masks.append(mask)
                trajs[p.pid].actions.append(act)
                step_recorded[p.pid] = True
                self.env._apply_hybrid_action(p, act)

            # 3) Resolve all hex combats (no-op bot_policies since all 8 seats already planned!)
            noop_policies = {pid: (lambda _p, _e: None) for pid in range(8)}
            eng.resolve_combat_and_advance(bot_policies=noop_policies)

            # 4) Assign dense step rewards + terminal placement rewards
            for p in eng.players:
                if not step_recorded[p.pid]:
                    continue
                hp_lost = max(0, prev_hp[p.pid] - p.hp)
                r_step = -0.015 * hp_lost + (0.15 if p.last_combat_won > 0 else 0.0)
                n2 = sum(1 for u in p.all_units() if u.star >= 2)
                if n2 > prev_2s[p.pid]:
                    r_step += 0.08 * (n2 - prev_2s[p.pid])
                is_done_p = bool(eng.done or not p.alive)
                if is_done_p:
                    pl = p.placement if 1 <= p.placement <= 8 else 8
                    r_step += PLACEMENT_REWARD.get(pl, -5.0)
                    trajs[p.pid].placement = pl
                    trajs[p.pid].final_stage = eng.stage
                    trajs[p.pid].final_level = p.level
                trajs[p.pid].rewards.append(float(r_step))
                trajs[p.pid].dones.append(is_done_p)

        for p in eng.players:
            if trajs[p.pid].placement == 8 and 1 <= p.placement <= 8:
                trajs[p.pid].placement = p.placement
            if trajs[p.pid].final_level == 1:
                trajs[p.pid].final_level = p.level
                trajs[p.pid].final_stage = eng.stage
        return trajs

    def collect_batch(
        self,
        seat_policies: Sequence[Tuple[str, SeatPolicyFn]],
        num_matches: int = 32,
        base_seed: int = 1000,
        only_tag: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Collect stacked NumPy training arrays across `num_matches` 8-player self-play matches."""
        obs_all: List[np.ndarray] = []
        masks_all: List[np.ndarray] = []
        acts_all: List[int] = []
        rets_all: List[np.ndarray] = []
        pls_all: List[int] = []

        for m in range(num_matches):
            trajs = self.run_match(seat_policies, seed=base_seed + m * 7919)
            for tr in trajs:
                if only_tag is not None and tr.policy_tag != only_tag:
                    continue
                if not tr.obs:
                    continue
                obs_all.extend(tr.obs)
                masks_all.extend(tr.masks)
                acts_all.extend(tr.actions)
                rets_all.append(tr.compute_returns(self.gamma))
                pls_all.extend([tr.placement] * len(tr.obs))

        return {
            "obs": np.stack(obs_all).astype(np.float32) if obs_all else np.zeros((0, self.env.obs_dim), dtype=np.float32),
            "masks": np.stack(masks_all).astype(np.float32) if masks_all else np.zeros((0, len(HYBRID_ACTIONS)), dtype=np.float32),
            "actions": np.array(acts_all, dtype=np.int64),
            "returns": np.concatenate(rets_all).astype(np.float32) if rets_all else np.zeros(0, dtype=np.float32),
            "placements": np.array(pls_all, dtype=np.int32),
        }
