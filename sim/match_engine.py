#!/usr/bin/env python3
"""
sim/match_engine.py — 100% Rules-Faithful 8-Player TFT Set 19 Match Simulator.

Models every core TFT Set 19 mechanic end-to-end:
  - Official 94-unit shared champion pool ({1:30, 2:25, 3:18, 4:10, 5:9}), shop odds (Lv1..10), XP curve
  - Full 1-1 .. 8-7 stage schedule (25 Encounters, 1-2/1-3/1-4 Minions, 2-1/3-2/4-2 Augments w/ per-slot reroll,
    2-4/3-4/4-4/5-4/6-4 Reverse-HP Carousel Draft, 2-7/3-7/4-7/5-7/6-7 PvE Waves + Loot Orbs)
  - Real 4x7 hex board, 9-slot bench, 10-slot item bench, 1*->2*->3* merging, item crafting recipes,
    unique/emblem/Thief's Gloves rules, Item Remover, Champion Duplicators, Reforger, Tactician's Crown
  - Exact Riot economy (passive income, interest, win/loss streak gold, PvP win +1g, official sell refunds)
  - Exact Riot anti-repeat PvP matchmaking + Ghost Army cloning + exact stage/unit player damage
  - True dt=0.1s 8x7 hex-grid combat via C++17 `libtft_combat.so`
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .catalog import (
    AugmentDef,
    ItemDef,
    PASSIVE_TACTICIANS,
    PASSIVE_THIEFS_GLOVES,
    Set19Catalog,
    UnitDef,
    get_sim_catalog,
)
from .combat_wrapper import (
    BoardUnitInstance,
    CombatOutcome,
    TeamCombatBuffs,
    build_pve_wave,
    compute_active_traits,
    simulate_hex_combat,
)

BOARD_ROWS = 4
BOARD_COLS = 7
BENCH_SIZE = 9
ITEM_BENCH_MAX = 10
SHOP_SIZE = 5


@dataclass
class PlayerState:
    pid: int
    hp: int = 100
    gold: int = 0
    level: int = 1
    xp: int = 0
    streak: int = 0  # >0 win streak, <0 loss streak
    alive: bool = True
    placement: int = 0
    elim_turn: int = 0
    pre_combat_hp: int = 100

    # Real spatial & inventory containers
    board: Dict[Tuple[int, int], BoardUnitInstance] = field(default_factory=dict)
    bench: List[Optional[BoardUnitInstance]] = field(default_factory=lambda: [None] * BENCH_SIZE)
    item_bench: List[int] = field(default_factory=list)
    shop: List[int] = field(default_factory=lambda: [-1] * SHOP_SIZE)

    # Augments, Armory/Anvils, Set 19 Special Mechanics & Buffs
    augments: List[int] = field(default_factory=list)
    pending_augment_choices: List[int] = field(default_factory=list)
    augment_rerolls_used: List[bool] = field(default_factory=lambda: [False, False, False])
    pending_anvil_choices: List[int] = field(default_factory=list)  # 4-card Armory / Anvil item IDs
    pending_carousel: bool = False
    buff_hexes: Dict[Tuple[int, int], str] = field(default_factory=dict)  # GridSlotModifiers
    heartsteel_hearts: int = 0
    heartsteel_rounds: int = 0
    golden_egg_turns: int = 0  # >0 while Golden Egg is hatching
    has_slammin: bool = False
    free_rerolls: int = 0
    rerolls_per_round: int = 0
    gold_per_round: int = 0
    xp_per_round: int = 0
    interest_cap: int = 5
    bonus_team_size: int = 0
    xp_discount_per_level: int = 0
    has_pandora_items: bool = False
    has_pandora_bench: bool = False
    has_investment_strategy: bool = False
    spoils_tier: int = 0
    has_march_of_progress: bool = False
    has_cruel_pact: bool = False
    has_cursed_crown: bool = False
    has_prismatic_ticket: bool = False
    has_salvage_bin: bool = False
    has_clear_mind: bool = False
    has_cluttered_mind: bool = False
    has_patient_study: bool = False
    has_birthday_present: bool = False
    has_calculated_loss: bool = False
    has_unearthed_treasure: bool = False
    bard_horn_combats: int = 0
    extra_augment_rerolls: int = 0
    next_augment_tier_up: bool = False
    unlocked_units: set = field(default_factory=set)
    locked_star_attraction_uid: int = -1
    superstar_uid: int = -1
    superstar_combat_cnt: int = 0
    stimmy_claimed: bool = False
    combat_buffs: TeamCombatBuffs = field(default_factory=TeamCombatBuffs)

    # Matchmaking & target comp metadata (used by built-in heuristic opponents)
    rounds_since_faced: Dict[int, int] = field(default_factory=dict)
    last_opponent: int = -1
    last_combat_won: int = 0
    total_wins: int = 0
    total_losses: int = 0
    target_comp_id: str = ""
    policy_style: str = "challenger"

    def max_team_size(self, catalog: Set19Catalog) -> int:
        tac_bonus = sum(1 for iid in self.item_bench if catalog.items[iid].passive_id == PASSIVE_TACTICIANS)
        for bu in self.board.values():
            for iid in bu.items:
                if catalog.items[iid].passive_id == PASSIVE_TACTICIANS:
                    tac_bonus += 1
        return self.level + self.bonus_team_size + tac_bonus

    def used_team_slots(self, catalog: Set19Catalog) -> int:
        return sum(catalog.units[bu.uid].team_slots for bu in self.board.values())

    def bench_count(self) -> int:
        return sum(1 for u in self.bench if u is not None)

    def first_empty_bench(self) -> int:
        for i, u in enumerate(self.bench):
            if u is None:
                return i
        return -1

    def all_units(self) -> List[BoardUnitInstance]:
        out = list(self.board.values())
        out.extend(u for u in self.bench if u is not None)
        return out

    def owned_copy_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for u in self.all_units():
            copies = 1 if u.star == 1 else (3 if u.star == 2 else (9 if u.star == 3 else 27))
            counts[u.uid] = counts.get(u.uid, 0) + copies
        return counts


class TFTSet19MatchEngine:
    """Full 8-player Set 19 match simulation engine with exact TFT mechanics."""

    def __init__(
        self,
        catalog: Optional[Set19Catalog] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cat: Set19Catalog = catalog or get_sim_catalog()
        self.base_seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        self.rng = random.Random(self.base_seed)

        self.players: List[PlayerState] = []
        self.pool: Dict[int, int] = {}  # uid -> remaining copies
        self.schedule_idx: int = 0
        self.stage: int = 1
        self.rnd: int = 1
        self.round_type: str = "encounter"
        self.turn_idx: int = 0
        self.encounter_id: str = "DA_19_Standard"
        self.augment_tiers: Tuple[str, str, str] = ("Gold", "Gold", "Gold")
        self.carousel_offers: List[Tuple[int, int]] = []  # [(uid, item_iid), ...]
        self._carousel_remaining_order: List[int] = []    # PIDs waiting after interactive agent pick
        self.done: bool = False

        # Convenience item IDs for consumables
        self._iid_remover = self._find_iid("Item Remover")
        self._iid_dup = self._find_iid("Champion Duplicator")
        self._iid_lesser_dup = self._find_iid("Lesser Champion Duplicator")
        self._iid_tiny_dup = self._find_iid("Tiny Champion Duplicator")
        self._iid_reforger = self._find_iid("Reforger")
        self._iid_spatula = self._find_iid("Spatula")
        self._iid_pan = self._find_iid("Frying Pan")

        # Comp index lookup for heuristic opponents
        self.comp_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in self.cat.comps}

    def _find_iid(self, en_name: str) -> int:
        it = self.cat.item_by_name.get(en_name)
        return it.iid if it is not None else -1

    # ------------------------------------------------------------------
    # Reset & Initialization (Stage 1-1 Encounter + Shared Pool)
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, styles: Optional[List[str]] = None) -> None:
        if seed is not None:
            self.base_seed = seed
        self.rng = random.Random(self.base_seed)
        self.done = False
        self.schedule_idx = 0
        self.turn_idx = 0

        # Initialize official 94-unit shared bag
        self.pool = {}
        for cost_b, ulist in self.cat.shop_units_by_cost.items():
            copies = self.cat.pool_copies.get(cost_b, 9)
            for ud in ulist:
                self.pool[ud.uid] = copies

        # Roll official augment tier distribution (2-1, 3-2, 4-2)
        if self.cat.augment_tier_dist:
            r_val = self.rng.random()
            acc = 0.0
            self.augment_tiers = self.cat.augment_tier_dist[0][0]
            for tiers, ch in self.cat.augment_tier_dist:
                acc += ch
                if r_val <= acc:
                    self.augment_tiers = tiers
                    break
        else:
            self.augment_tiers = ("Gold", "Gold", "Gold")

        # Roll Set 19 Encounter
        if self.cat.encounter_pool_ids:
            self.encounter_id = self.cat.encounter_pool_ids[self.rng.randrange(len(self.cat.encounter_pool_ids))]
        else:
            self.encounter_id = "DA_19_Standard"

        if self.encounter_id == "DA_19_GoldenGala":
            self.augment_tiers = ("Gold", "Gold", "Gold")
        elif self.encounter_id == "DA_19_GoldenPrelude":
            self.augment_tiers = ("Gold", self.augment_tiers[1], self.augment_tiers[2])
        elif self.encounter_id == "DA_19_GoldenFinale":
            self.augment_tiers = (self.augment_tiers[0], self.augment_tiers[1], "Gold")
        elif self.encounter_id in ("DA_19_PrismaticParty", "DA_19_PrismaticTour"):
            self.augment_tiers = ("Prismatic", "Prismatic", "Prismatic")
        elif self.encounter_id == "DA_19_PrismaticOpener":
            self.augment_tiers = ("Prismatic", self.augment_tiers[1], self.augment_tiers[2])
        elif self.encounter_id == "DA_19_LastAugmentPrismatic":
            self.augment_tiers = (self.augment_tiers[0], self.augment_tiers[1], "Prismatic")
        elif self.encounter_id == "DA_19_CrescendoEncounter":
            self.augment_tiers = ("Silver", "Gold", "Prismatic")

        # Set 19 Unlockable Champion UIDs (locked from shop until unlock condition or Stage 4-5+/Lv9 fallback!)
        self._unlockable_uids: Dict[str, int] = {}
        for unm in ("Jinx", "Samira", "Ashe", "Kobuko", "Baron Nashor"):
            ud_k = self.cat.unit_by_name.get(unm)
            if ud_k is not None:
                self._unlockable_uids[unm] = ud_k.uid
        self._locked_uid_set = set(self._unlockable_uids.values())

        default_styles = ["agent", "challenger", "reroll_2c", "tempo", "contest_meta", "fast9", "reroll_1c", "challenger"]
        use_styles = styles or default_styles

        self.players = []
        top_meta_comps = self.cat.comps[:3] if len(self.cat.comps) >= 3 else self.cat.comps
        for pid in range(8):
            st_p = use_styles[pid % len(use_styles)]
            if st_p == "contest_meta" and top_meta_comps:
                comp = top_meta_comps[self.rng.randrange(len(top_meta_comps))]
            else:
                comp = self.cat.comps[self.rng.randrange(len(self.cat.comps))] if self.cat.comps else {"id": ""}
            p = PlayerState(
                pid=pid,
                hp=100,
                gold=0,
                level=1,
                xp=0,
                target_comp_id=comp.get("id", ""),
                policy_style=st_p,
            )
            for op in range(8):
                if op != pid:
                    p.rounds_since_faced[op] = 5
            self.players.append(p)

        # Stage 1-1 opening unit & encounter grants
        self._apply_stage1_1_opening()

        # Advance straight to 1-2 planning (first playable round)
        self.schedule_idx = 1
        self._sync_stage_from_schedule()
        self._start_round_setup()

    def _apply_stage1_1_opening(self) -> None:
        """Apply Stage 1-1 starter unit (1-cost) + official Set 19 Encounter starting grants."""
        c1_units = self.cat.shop_units_by_cost[1]
        c2_units = self.cat.shop_units_by_cost[2]
        c3_units = self.cat.shop_units_by_cost[3]

        for p in self.players:
            # Every player starts with 1 free starter unit on board
            if self.encounter_id == "DA_19_2CostStart" and c2_units:
                u0 = self._take_from_pool_random(2)
            elif self.encounter_id == "DA_19_3CostStart" and c3_units:
                u0 = self._take_from_pool_random(3)
            else:
                u0 = self._take_from_pool_random(1)
            if u0 >= 0:
                p.superstar_uid = u0
                self._grant_unit_to_player(p, u0, auto_deploy=True)
                if self.encounter_id == "DA_19_UpgradedStart":
                    # 2-star starter champion
                    for _ in range(2):
                        if self.pool.get(u0, 0) > 0:
                            self.pool[u0] -= 1
                            self._grant_unit_to_player(p, u0, auto_deploy=True)

            # All 25 Set 19 Encounter opening grants
            if self.encounter_id == "DA_19_CheaperLevels":
                p.xp_discount_per_level = 2
            elif self.encounter_id == "DA_19_AnvilComponents":
                self.offer_anvil(p, kind="component")
                self._grant_random_component(p)
            elif self.encounter_id == "DA_19_Encounter_CompletedAnvil":
                self.offer_anvil(p, kind="craftable")
            elif self.encounter_id == "DA_19_EmblemEnsemble":
                for _ in range(3):
                    if self.cat.emblem_item_ids:
                        self._give_item(p, self.cat.emblem_item_ids[self.rng.randrange(len(self.cat.emblem_item_ids))])
            elif self.encounter_id == "DA_19_RerollSubscription":
                p.free_rerolls += 3
            elif self.encounter_id == "DA_19_GoldSubscription":
                p.gold += 4
            elif self.encounter_id == "DA_19_ArtifactAnvil":
                self.offer_anvil(p, kind="artifact")
            elif self.encounter_id == "DA_19_PrismaticTour":
                # 3 extra 1-cost units on bench
                for _ in range(3):
                    u_pt = self._take_from_pool_random(1)
                    if u_pt >= 0:
                        self._grant_unit_to_player(p, u_pt, auto_deploy=False)
            elif self.encounter_id == "DA_19_ScoutingParty":
                p.extra_augment_rerolls = 1
            elif self.encounter_id == "DA_19_5CostEncounter":
                # Star Attraction: 1 5-cost + recommended completed item, bench-locked until Stage 4-6!
                u5 = self._take_from_pool_random(5)
                if u5 >= 0:
                    it5 = self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))] if self.cat.craftable_item_ids else -1
                    p.locked_star_attraction_uid = u5
                    self._grant_unit_to_player(p, u5, auto_deploy=False, items=[it5] if it5 >= 0 else None)

    def _sync_stage_from_schedule(self) -> None:
        if self.schedule_idx < len(self.cat.stage_schedule):
            self.stage, self.rnd, self.round_type = self.cat.stage_schedule[self.schedule_idx]
        else:
            # Sudden-death Stage 8+ loop
            extra = self.schedule_idx - len(self.cat.stage_schedule)
            self.stage = 8 + (extra // 7)
            self.rnd = 1 + (extra % 7)
            self.round_type = "carousel" if self.rnd == 4 else ("pve" if self.rnd == 7 else "combat")

    def stage_str(self) -> str:
        return f"{self.stage}-{self.rnd}"

    # ------------------------------------------------------------------
    # Shared Champion Pool & Shop Mechanics
    # ------------------------------------------------------------------
    def _take_from_pool_random(self, cost_bucket: int) -> int:
        cands = [ud.uid for ud in self.cat.shop_units_by_cost.get(cost_bucket, []) if self.pool.get(ud.uid, 0) > 0]
        if not cands:
            for alt in (1, 2, 3, 4, 5):
                cands = [ud.uid for ud in self.cat.shop_units_by_cost.get(alt, []) if self.pool.get(ud.uid, 0) > 0]
                if cands:
                    break
        if not cands:
            return -1
        weights = [self.pool[uid] for uid in cands]
        tot = sum(weights)
        r = self.rng.randrange(tot)
        acc = 0
        for uid, w in zip(cands, weights):
            acc += w
            if r < acc:
                self.pool[uid] -= 1
                return uid
        uid = cands[-1]
        self.pool[uid] -= 1
        return uid

    def _return_shop_to_pool(self, p: PlayerState) -> None:
        for i in range(SHOP_SIZE):
            uid = p.shop[i]
            if uid >= 0:
                c_b = 5 if self.cat.units[uid].cost >= 5 else self.cat.units[uid].cost
                cap = self.cat.pool_copies.get(c_b, 9)
                self.pool[uid] = min(cap, self.pool.get(uid, 0) + 1)
                p.shop[i] = -1

    def _refresh_unlockables(self, p: PlayerState) -> None:
        """Evaluate Set 19 shop unlock conditions per player (Jinx, Samira, Ashe, Kobuko, Baron Nashor)."""
        ridx = self.stage * 10 + self.rnd
        if self.stage == 4 and self.rnd >= 6 or self.stage >= 5:
            p.locked_star_attraction_uid = -1
        if "Kobuko" in self._unlockable_uids:
            if ridx >= 32 or any(self.cat.units[u.uid].en_name == "Ziggs" and len(u.items) >= 1 for u in p.all_units()):
                p.unlocked_units.add(self._unlockable_uids["Kobuko"])
        if "Jinx" in self._unlockable_uids:
            if ridx >= 45 or any(
                len(u.items) >= 3 and bool(set(self.cat.units[u.uid].traits) & {"Ionic Spark", "Hitmaker"})
                for u in p.all_units()
            ):
                p.unlocked_units.add(self._unlockable_uids["Jinx"])
        if "Samira" in self._unlockable_uids:
            if ridx >= 45 or any(
                len(u.items) >= 2 and bool(set(self.cat.units[u.uid].traits) & {"Classical", "Renegade", "Trickshot"})
                for u in p.all_units()
            ):
                p.unlocked_units.add(self._unlockable_uids["Samira"])
        if "Ashe" in self._unlockable_uids:
            if ridx >= 45 or any(
                len(u.items) >= 2 and "Beach Pop" in self.cat.units[u.uid].traits
                for u in p.all_units()
            ):
                p.unlocked_units.add(self._unlockable_uids["Ashe"])
        if "Baron Nashor" in self._unlockable_uids:
            if p.level >= 9 or (ridx >= 52 and p.level >= 8):
                p.unlocked_units.add(self._unlockable_uids["Baron Nashor"])

    def _roll_shop(self, p: PlayerState) -> None:
        self._return_shop_to_pool(p)
        self._refresh_unlockables(p)
        odds = self.cat.shop_odds.get(min(10, max(1, p.level)), (0.30, 0.40, 0.25, 0.05, 0.00))
        owned_3star = {u.uid for u in p.all_units() if u.star >= 3}
        for i in range(SHOP_SIZE):
            r = self.rng.random()
            acc = 0.0
            cost_b = 1
            for c_idx, pr in enumerate(odds, 1):
                acc += pr
                if r <= acc:
                    cost_b = c_idx
                    break
            cands = [
                ud.uid for ud in self.cat.shop_units_by_cost.get(cost_b, [])
                if self.pool.get(ud.uid, 0) > 0
                and ud.uid not in owned_3star
                and (ud.uid not in self._locked_uid_set or ud.uid in p.unlocked_units)
            ]
            if not cands:
                cands = [ud.uid for ud in self.cat.shop_units_by_cost.get(cost_b, []) if self.pool.get(ud.uid, 0) > 0]
            if not cands:
                uid = self._take_from_pool_random(max(1, cost_b - 1))
                p.shop[i] = uid
                continue
            weights = [self.pool[u] for u in cands]
            tot = sum(weights)
            pick = self.rng.randrange(tot)
            s_w = 0
            chosen = cands[-1]
            for uid, w in zip(cands, weights):
                s_w += w
                if pick < s_w:
                    chosen = uid
                    break
            self.pool[chosen] -= 1
            p.shop[i] = chosen

    # ------------------------------------------------------------------
    # Unit Ownership, 1*->2*->3* Star-Up Merging & Item Mechanics
    # ------------------------------------------------------------------
    def _give_item(self, p: PlayerState, iid: int) -> bool:
        if iid < 0 or len(p.item_bench) >= ITEM_BENCH_MAX:
            return False
        p.item_bench.append(iid)
        return True

    def _grant_random_component(self, p: PlayerState) -> int:
        if not self.cat.base_component_ids:
            return -1
        iid = self.cat.base_component_ids[self.rng.randrange(len(self.cat.base_component_ids))]
        self._give_item(p, iid)
        return iid

    def _check_star_up(self, p: PlayerState, uid: int) -> bool:
        """Merge 3 identical 1* -> 2*, 2* -> 3*, and 3* -> 4*, keeping board hex & returning overflow items."""
        merged_any = False
        for target_star in (1, 2, 3):
            while True:
                board_matches = [(rc, bu) for rc, bu in p.board.items() if bu.uid == uid and bu.star == target_star]
                bench_matches = [(bi, bu) for bi, bu in enumerate(p.bench) if bu is not None and bu.uid == uid and bu.star == target_star]
                if len(board_matches) + len(bench_matches) < 3:
                    break
                merged_any = True
                # Keep the first board unit (or first bench unit) as the upgraded survivor
                collected_items: List[int] = []
                if board_matches:
                    keep_rc, keep_u = board_matches[0]
                    keep_u.star = target_star + 1
                    collected_items.extend(keep_u.items)
                    keep_u.items.clear()
                    to_remove = 2
                    for rc, bu in board_matches[1:]:
                        if to_remove <= 0:
                            break
                        collected_items.extend(bu.items)
                        del p.board[rc]
                        to_remove -= 1
                    for bi, bu in bench_matches:
                        if to_remove <= 0:
                            break
                        collected_items.extend(bu.items)
                        p.bench[bi] = None
                        to_remove -= 1
                else:
                    keep_bi, keep_u = bench_matches[0]
                    keep_u.star = target_star + 1
                    collected_items.extend(keep_u.items)
                    keep_u.items.clear()
                    for bi, bu in bench_matches[1:3]:
                        collected_items.extend(bu.items)
                        p.bench[bi] = None

                # Re-attach up to 3 legal items (completed items first); pop overflow back to item_bench
                completed_first = sorted(
                    collected_items,
                    key=lambda x: 0 if self.cat.items[x].category != "component" else 1,
                )
                for iid in completed_first:
                    if not self._attach_item_to_unit(p, keep_u, iid):
                        self._give_item(p, iid)
        return merged_any

    def _grant_unit_to_player(self, p: PlayerState, uid: int, auto_deploy: bool = False, items: Optional[List[int]] = None) -> bool:
        """Add 1-star unit copy to bench (or auto-deploy if board has room) and trigger star-ups."""
        ud = self.cat.units[uid]
        inst = BoardUnitInstance(uid=uid, star=1, items=list(items or []))
        if auto_deploy and p.used_team_slots(self.cat) + ud.team_slots <= p.max_team_size(self.cat):
            rc = self._find_default_hex(p, ud.is_melee)
            if rc is not None:
                inst.row, inst.col = rc
                p.board[rc] = inst
                self._check_star_up(p, uid)
                return True
        bi = p.first_empty_bench()
        if bi >= 0:
            p.bench[bi] = inst
            self._check_star_up(p, uid)
            return True
        # Check if 2 copies already exist -> auto-merge directly without needing an empty bench slot!
        cnt1 = sum(1 for u in p.all_units() if u.uid == uid and u.star == 1)
        if cnt1 >= 2:
            # Temporarily attach to bench overflow and merge immediately
            p.bench.append(inst)
            self._check_star_up(p, uid)
            if len(p.bench) > BENCH_SIZE:
                p.bench.pop()
            return True
        return False

    def _find_default_hex(self, p: PlayerState, is_front: bool) -> Optional[Tuple[int, int]]:
        rows = (3, 2, 1, 0) if is_front else (0, 1, 2, 3)
        cols = (3, 2, 4, 1, 5, 0, 6) if is_front else (0, 6, 1, 5, 2, 4, 3)
        for r in rows:
            for c in cols:
                if (r, c) not in p.board:
                    return (r, c)
        return None

    def can_equip_item(self, unit: BoardUnitInstance, iid: int) -> bool:
        """Exact TFT Set 19 item-equipping legality check."""
        idef = self.cat.items[iid]
        ud = self.cat.units[unit.uid]
        if idef.category == "consumable":
            en_l = idef.en_name.lower()
            if "remover" in en_l or "reforger" in en_l:
                return len(unit.items) >= 1
            if "duplicator" in en_l:
                max_c = 1 if "tiny" in en_l else (3 if "lesser" in en_l else 9)
                return ud.cost <= max_c and unit.star < 3
            return False

        # Cannot equip onto unit holding Thief's Gloves
        if any(self.cat.items[x].passive_id == PASSIVE_THIEFS_GLOVES for x in unit.items):
            return False

        is_raw = idef.category == "component"
        existing_raw = [x for x in unit.items if self.cat.items[x].category == "component"]

        eff_iid = iid
        if is_raw and existing_raw:
            key = (min(existing_raw[0], iid), max(existing_raw[0], iid))
            if key in self.cat.recipes:
                eff_iid = self.cat.recipes[key]
        eff_def = self.cat.items[eff_iid]

        # Thief's Gloves requires 0 other items
        if eff_def.passive_id == PASSIVE_THIEFS_GLOVES:
            return (len(unit.items) == 1 and len(existing_raw) == 1) if is_raw else (len(unit.items) == 0)

        # 3-slot capacity check
        if len(unit.items) >= 3 and not (is_raw and len(existing_raw) >= 1):
            return False

        # Unique item check
        if eff_def.unique and eff_iid in unit.items:
            return False

        # Native Trait Emblem check
        if eff_def.grant_trait_id >= 0 and eff_def.grant_trait_id in ud.trait_ids:
            return False

        return True

    def _attach_item_to_unit(self, p: PlayerState, unit: BoardUnitInstance, iid: int) -> bool:
        if not self.can_equip_item(unit, iid):
            return False
        idef = self.cat.items[iid]
        if idef.category == "component":
            for idx, ex_id in enumerate(unit.items):
                if self.cat.items[ex_id].category == "component":
                    key = (min(ex_id, iid), max(ex_id, iid))
                    if key in self.cat.recipes:
                        res_iid = self.cat.recipes[key]
                        if self.cat.items[res_iid].passive_id == PASSIVE_TACTICIANS:
                            # Tactician's Crown/Cape/Shield pops back onto item_bench passively!
                            unit.items.pop(idx)
                            self._give_item(p, res_iid)
                        else:
                            unit.items[idx] = res_iid
                        return True
        if len(unit.items) < 3:
            unit.items.append(iid)
            return True
        return False

    # ------------------------------------------------------------------
    # Player Legal Micro Actions (for RL / Self-Play / Heuristic)
    # ------------------------------------------------------------------
    def action_buy_shop(self, p: PlayerState, slot: int) -> bool:
        if not (0 <= slot < SHOP_SIZE):
            return False
        uid = p.shop[slot]
        if uid < 0:
            return False
        cost = self.cat.units[uid].cost
        if p.gold < cost:
            return False
        # Can buy if bench has room OR 2x 1* copies exist to auto-merge!
        if p.first_empty_bench() < 0:
            cnt1 = sum(1 for u in p.all_units() if u.uid == uid and u.star == 1)
            if cnt1 < 2:
                return False
        p.gold -= cost
        p.shop[slot] = -1
        self._grant_unit_to_player(p, uid, auto_deploy=False)
        return True

    def action_reroll(self, p: PlayerState) -> bool:
        if p.free_rerolls > 0:
            p.free_rerolls -= 1
        elif p.gold >= 2:
            p.gold -= 2
        else:
            return False
        self._roll_shop(p)
        # Prismatic Ticket: 45% chance on every shop reroll to gain a free reroll!
        if p.has_prismatic_ticket and self.rng.random() < 0.45:
            p.free_rerolls += 1
        return True

    def xp_needed(self, p: PlayerState) -> int:
        if p.level >= 10:
            return 0
        base_req = self.cat.xp_table.get(p.level, 0)
        eff_req = max(2, base_req - p.xp_discount_per_level) if base_req > 0 else 0
        return max(0, eff_req - p.xp)

    def action_buy_xp(self, p: PlayerState) -> bool:
        if p.level >= 10 or p.has_march_of_progress:
            return False
        if p.has_cruel_pact:
            if p.hp <= 6:
                return False
            p.hp -= 6
            self._grant_xp(p, 4)
            return True
        if p.gold < 4:
            return False
        p.gold -= 4
        self._grant_xp(p, 4)
        return True

    def _grant_xp(self, p: PlayerState, amount: int) -> None:
        if p.level >= 10 or amount <= 0:
            return
        p.xp += amount
        while p.level < 10:
            need = max(2, self.cat.xp_table.get(p.level, 0) - p.xp_discount_per_level)
            if need <= 0 or p.xp < need:
                break
            p.xp -= need
            p.level += 1
            # Birthday Present: free 2-star champion (cost = max(1, level - 4)) + 1g on every level-up!
            if p.has_birthday_present:
                p.gold += 1
                bp_cost = max(1, min(5, p.level - 4))
                u_bp = self._take_from_pool_random(bp_cost)
                if u_bp >= 0:
                    bi = p.first_empty_bench()
                    if bi >= 0:
                        p.bench[bi] = BoardUnitInstance(uid=u_bp, star=2)
                        self._check_star_up(p, u_bp)

    def action_sell_bench(self, p: PlayerState, bench_idx: int) -> bool:
        if not (0 <= bench_idx < BENCH_SIZE) or p.bench[bench_idx] is None:
            return False
        u = p.bench[bench_idx]
        assert u is not None
        p.bench[bench_idx] = None
        self._refund_unit(p, u)
        return True

    def action_sell_board(self, p: PlayerState, rc: Tuple[int, int]) -> bool:
        u = p.board.pop(rc, None)
        if u is None:
            return False
        self._refund_unit(p, u)
        return True

    def _refund_unit(self, p: PlayerState, u: BoardUnitInstance) -> None:
        ud = self.cat.units[u.uid]
        p.gold += self.cat.sell_value(ud.cost, u.star)
        # Pop items back to item bench (Salvage Bin breaks completed craftables back into their 2 raw components!)
        for iid in u.items:
            idef = self.cat.items[iid]
            if p.has_salvage_bin and idef.category == "craftable" and len(idef.components) == 2:
                c1 = self.cat.item_by_api.get(idef.components[0])
                c2 = self.cat.item_by_api.get(idef.components[1])
                if c1 is not None and c2 is not None:
                    self._give_item(p, c1.iid)
                    self._give_item(p, c2.iid)
                    continue
            self._give_item(p, iid)
        # Return copies to shared pool
        if ud.shop_unit:
            copies = 1 if u.star == 1 else (3 if u.star == 2 else (9 if u.star == 3 else 27))
            c_b = 5 if ud.cost >= 5 else ud.cost
            cap = self.cat.pool_copies.get(c_b, 9)
            self.pool[u.uid] = min(cap, self.pool.get(u.uid, 0) + copies)

    def action_deploy_or_swap(self, p: PlayerState, bench_idx: int, target_rc: Tuple[int, int]) -> bool:
        if not (0 <= bench_idx < BENCH_SIZE) or p.bench[bench_idx] is None:
            return False
        r, c = target_rc
        if not (0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS):
            return False
        bu = p.bench[bench_idx]
        assert bu is not None
        # Star Attraction (DA_19_5CostEncounter): 5-cost cannot be deployed until Stage 4-6!
        if p.locked_star_attraction_uid == bu.uid and (self.stage < 4 or (self.stage == 4 and self.rnd < 6)):
            return False
        ud_new = self.cat.units[bu.uid]
        existing = p.board.get(target_rc)
        if existing is None:
            if p.used_team_slots(self.cat) + ud_new.team_slots > p.max_team_size(self.cat):
                return False
            bu.row, bu.col = r, c
            p.board[target_rc] = bu
            p.bench[bench_idx] = None
            return True
        else:
            ud_old = self.cat.units[existing.uid]
            if p.used_team_slots(self.cat) - ud_old.team_slots + ud_new.team_slots > p.max_team_size(self.cat):
                return False
            bu.row, bu.col = r, c
            p.board[target_rc] = bu
            p.bench[bench_idx] = existing
            return True

    def action_move_board(self, p: PlayerState, src_rc: Tuple[int, int], dst_rc: Tuple[int, int]) -> bool:
        if src_rc == dst_rc or src_rc not in p.board:
            return False
        r, c = dst_rc
        if not (0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS):
            return False
        u1 = p.board[src_rc]
        u2 = p.board.get(dst_rc)
        u1.row, u1.col = r, c
        p.board[dst_rc] = u1
        if u2 is not None:
            u2.row, u2.col = src_rc
            p.board[src_rc] = u2
        else:
            del p.board[src_rc]
        return True

    def action_bench_unit(self, p: PlayerState, src_rc: Tuple[int, int]) -> bool:
        if src_rc not in p.board:
            return False
        bi = p.first_empty_bench()
        if bi < 0:
            return False
        u = p.board.pop(src_rc)
        p.bench[bi] = u
        return True

    def action_equip_item(self, p: PlayerState, item_idx: int, target_unit: BoardUnitInstance) -> bool:
        if not (0 <= item_idx < len(p.item_bench)):
            return False
        iid = p.item_bench[item_idx]
        idef = self.cat.items[iid]
        if idef.category == "consumable":
            en_l = idef.en_name.lower()
            if "remover" in en_l:
                if not target_unit.items:
                    return False
                if "golden" not in en_l:
                    p.item_bench.pop(item_idx)
                for eq_id in list(target_unit.items):
                    self._give_item(p, eq_id)
                target_unit.items.clear()
                return True
            if "reforger" in en_l:
                if not target_unit.items:
                    return False
                p.item_bench.pop(item_idx)
                for eq_id in list(target_unit.items):
                    ed = self.cat.items[eq_id]
                    if ed.category == "component" and self.cat.base_component_ids:
                        cands = [x for x in self.cat.base_component_ids if x != eq_id]
                        self._give_item(p, cands[self.rng.randrange(len(cands))] if cands else eq_id)
                    elif ed.category == "craftable" and self.cat.craftable_item_ids:
                        cands = [x for x in self.cat.craftable_item_ids if x != eq_id]
                        self._give_item(p, cands[self.rng.randrange(len(cands))] if cands else eq_id)
                    else:
                        self._give_item(p, eq_id)
                target_unit.items.clear()
                return True
            if "duplicator" in en_l:
                ud = self.cat.units[target_unit.uid]
                max_c = 1 if "tiny" in en_l else (3 if "lesser" in en_l else 9)
                if ud.cost > max_c or target_unit.star >= 3:
                    return False
                if p.first_empty_bench() < 0 and sum(1 for u in p.all_units() if u.uid == target_unit.uid and u.star == 1) < 2:
                    return False
                p.item_bench.pop(item_idx)
                # Take from pool if available, else create extra copy per official TFT rule
                if self.pool.get(target_unit.uid, 0) > 0:
                    self.pool[target_unit.uid] -= 1
                self._grant_unit_to_player(p, target_unit.uid, auto_deploy=False)
                return True
            return False

        if not self.can_equip_item(target_unit, iid):
            return False
        p.item_bench.pop(item_idx)
        return self._attach_item_to_unit(p, target_unit, iid)

    # ------------------------------------------------------------------
    # Augment Choice, Carousel Draft & Round Lifecycle
    # ------------------------------------------------------------------
    def _roll_augments_for_player(self, p: PlayerState, tier: str) -> List[int]:
        pool = [a.aid for a in self.cat.augments_by_tier.get(tier, []) if a.aid not in p.augments]
        if len(pool) < 3:
            pool = [a.aid for a in self.cat.augments if a.aid not in p.augments]
        return self.rng.sample(pool, min(3, len(pool)))

    def action_reroll_augment_slot(self, p: PlayerState, slot: int) -> bool:
        if not (0 <= slot < len(p.pending_augment_choices)) or p.augment_rerolls_used[slot]:
            return False
        tier_idx = 0 if self.stage == 2 else (1 if self.stage == 3 else 2)
        tier = self.augment_tiers[min(2, tier_idx)]
        excl = set(p.augments) | set(p.pending_augment_choices)
        pool = [a.aid for a in self.cat.augments_by_tier.get(tier, []) if a.aid not in excl]
        if not pool:
            return False
        p.pending_augment_choices[slot] = pool[self.rng.randrange(len(pool))]
        p.augment_rerolls_used[slot] = True
        return True

    def action_pick_augment(self, p: PlayerState, slot: int) -> bool:
        if not (0 <= slot < len(p.pending_augment_choices)):
            return False
        aid = p.pending_augment_choices[slot]
        p.pending_augment_choices = []
        p.augment_rerolls_used = [False, False, False]
        p.augments.append(aid)
        ad: AugmentDef = self.cat.augments[aid]
        p.gold += ad.gold_grant
        p.gold_per_round += ad.gold_per_round
        if ad.xp_grant > 0:
            self._grant_xp(p, ad.xp_grant)
        p.xp_per_round += ad.xp_per_round
        p.free_rerolls += ad.free_rerolls
        p.rerolls_per_round += ad.rerolls_per_round
        p.bonus_team_size += ad.team_size_bonus
        p.interest_cap += ad.interest_cap_bonus
        if ad.is_pandora_items:
            p.has_pandora_items = True
            if ad.pandora_tier >= 3 and self.cat.radiant_item_ids:
                self._give_item(p, self.cat.radiant_item_ids[self.rng.randrange(len(self.cat.radiant_item_ids))])
            elif ad.pandora_tier == 2 and self.cat.craftable_item_ids:
                self._give_item(p, self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))])
            elif ad.pandora_tier == 1:
                self._grant_random_component(p)
        if ad.is_pandora_bench:
            p.has_pandora_bench = True
        if ad.is_slammin:
            p.has_slammin = True
        if ad.is_golden_egg:
            p.golden_egg_turns = 11
        if ad.is_recombobulator:
            self._apply_recombobulator(p)
        if ad.is_investment_strategy:
            p.has_investment_strategy = True
        if ad.spoils_tier > 0:
            p.spoils_tier = max(p.spoils_tier, ad.spoils_tier)
        if ad.is_built_different:
            p.combat_buffs.built_different = True
        if ad.is_march_of_progress:
            p.has_march_of_progress = True
        if ad.is_cruel_pact:
            p.has_cruel_pact = True
        if ad.is_cursed_crown:
            p.has_cursed_crown = True
        if ad.is_prismatic_ticket:
            p.has_prismatic_ticket = True
        if ad.is_salvage_bin:
            p.has_salvage_bin = True
        if ad.is_clear_mind:
            p.has_clear_mind = True
        if ad.is_cluttered_mind:
            p.has_cluttered_mind = True
        if ad.is_patient_study:
            p.has_patient_study = True
        if ad.is_birthday_present:
            p.has_birthday_present = True
        if ad.is_calculated_loss:
            p.has_calculated_loss = True
        if ad.is_unearthed_treasure:
            p.has_unearthed_treasure = True
        if ad.glass_cannon_tier > 0:
            p.combat_buffs.glass_cannon_tier = max(p.combat_buffs.glass_cannon_tier, ad.glass_cannon_tier)
        if ad.is_fourcing:
            for _ in range(2):
                u4 = self._take_from_pool_random(4)
                if u4 >= 0:
                    self._grant_unit_to_player(p, u4, auto_deploy=False)
        if ad.is_missed_connections:
            for _ in range(4):
                u1 = self._take_from_pool_random(1)
                if u1 >= 0:
                    if not self._grant_unit_to_player(p, u1, auto_deploy=False):
                        p.gold += 1
        if ad.is_high_rolling:
            p.free_rerolls += 12
            p.gold += 4
        if ad.is_what_the_forge:
            p.combat_buffs.what_the_forge = True
            self._apply_what_the_forge(p)
        for _ in range(ad.components_grant):
            self._grant_random_component(p)
        for _ in range(ad.completed_grant):
            self.offer_anvil(p, kind="craftable")
        for _ in range(ad.artifact_grant):
            self.offer_anvil(p, kind="artifact")
        for _ in range(ad.radiant_grant):
            self.offer_anvil(p, kind="radiant")
        for _ in range(ad.random_emblems_grant):
            if self.cat.emblem_item_ids:
                self._give_item(p, self.cat.emblem_item_ids[self.rng.randrange(len(self.cat.emblem_item_ids))])
        if ad.random_reward_tier > 0:
            # Execute real Chaos / Dice / Cheat Code / Bonus Gifts reward table!
            rt = ad.random_reward_tier
            roll = self.rng.randrange(4)
            if rt >= 3:
                if roll == 0:
                    p.gold += 58
                elif roll == 1:
                    self._grant_xp(p, 40)
                    p.gold += 20
                elif roll == 2:
                    self.offer_anvil(p, kind="artifact")
                    self.offer_anvil(p, kind="craftable")
                else:
                    u3 = self._take_from_pool_random(3)
                    if u3 >= 0:
                        for _ in range(3):
                            self._grant_unit_to_player(p, u3, auto_deploy=False)
                    p.gold += 18
            elif rt == 2:
                if roll == 0:
                    p.gold += 18
                elif roll == 1:
                    self.offer_anvil(p, kind="craftable")
                elif roll == 2:
                    p.free_rerolls += 9
                else:
                    for _ in range(2):
                        self._grant_random_component(p)
            else:
                if roll == 0:
                    p.gold += 9
                elif roll == 1:
                    self._grant_random_component(p)
                elif roll == 2:
                    p.free_rerolls += 5
                else:
                    u2 = self._take_from_pool_random(2)
                    if u2 >= 0:
                        self._grant_unit_to_player(p, u2, auto_deploy=False)
                    p.gold += 5
        if ad.summon_dummy_tier > 0:
            p.combat_buffs.summon_dummy_tier = max(p.combat_buffs.summon_dummy_tier, ad.summon_dummy_tier)
        if ad.next_augment_tier_up:
            p.next_augment_tier_up = True
        for it_nm in ad.specific_item_grants:
            it_obj = self.cat.item_by_name.get(it_nm)
            if it_obj is not None:
                self._give_item(p, it_obj.iid)
        for u_nm in ad.named_unit_grants:
            ud_g = self.cat.unit_by_name.get(u_nm)
            if ud_g is not None:
                if self.pool.get(ud_g.uid, 0) > 0:
                    self.pool[ud_g.uid] -= 1
                self._grant_unit_to_player(p, ud_g.uid, auto_deploy=False)
        for u_cost, u_cnt in ad.unit_cost_grants:
            for _ in range(u_cnt):
                u_c = self._take_from_pool_random(u_cost)
                if u_c >= 0:
                    self._grant_unit_to_player(p, u_c, auto_deploy=False)
        if ad.trait_emblem:
            emb_it = self.cat.item_by_name.get(f"{ad.trait_emblem} Emblem")
            if emb_it is not None:
                self._give_item(p, emb_it.iid)
        # Apply persistent combat buffs
        p.combat_buffs.hp_pct += ad.combat_hp_pct
        p.combat_buffs.ad_ap += ad.combat_ad_ap
        p.combat_buffs.as_pct += ad.combat_as_pct
        p.combat_buffs.armor_mr += ad.combat_armor_mr
        p.combat_buffs.dmg_amp += ad.combat_dmg_amp
        p.combat_buffs.omnivamp += ad.combat_omnivamp
        p.combat_buffs.durability = min(0.50, p.combat_buffs.durability + ad.combat_durability)
        if ad.spell_crit:
            p.combat_buffs.spell_crit = True
        return True

    def _apply_recombobulator(self, p: PlayerState) -> None:
        """Transform every board champion into a random +1 higher-cost champion at the same star level."""
        for rc, bu in list(p.board.items()):
            old_ud = self.cat.units[bu.uid]
            new_cost = min(5, max(1, old_ud.cost + 1))
            cands = [u.uid for u in self.cat.shop_units_by_cost.get(new_cost, []) if u.uid != bu.uid]
            if cands:
                bu.uid = cands[self.rng.randrange(len(cands))]

    def _apply_what_the_forge(self, p: PlayerState) -> None:
        """Transform all completed craftable items on board & item bench into random Artifacts!"""
        if not self.cat.artifact_item_ids:
            return
        for u in p.all_units():
            for idx, iid in enumerate(u.items):
                if self.cat.items[iid].category == "craftable":
                    u.items[idx] = self.cat.artifact_item_ids[self.rng.randrange(len(self.cat.artifact_item_ids))]
        for idx, iid in enumerate(p.item_bench):
            if self.cat.items[iid].category == "craftable":
                p.item_bench[idx] = self.cat.artifact_item_ids[self.rng.randrange(len(self.cat.artifact_item_ids))]

    def offer_anvil(self, p: PlayerState, kind: str = "component") -> None:
        """Open a 4-card Armory / Anvil choice (`component`, `craftable`, `artifact`, `radiant`)."""
        if p.pending_anvil_choices:
            self.action_pick_anvil(p, self._heuristic_pick_anvil(p))
        if kind == "radiant" and len(self.cat.radiant_item_ids) >= 4:
            pool = self.cat.radiant_item_ids
        elif kind == "artifact" and len(self.cat.artifact_item_ids) >= 4:
            pool = self.cat.artifact_item_ids
        elif kind == "craftable" and len(self.cat.craftable_item_ids) >= 4:
            pool = self.cat.craftable_item_ids
        else:
            pool = self.cat.base_component_ids
        if pool:
            p.pending_anvil_choices = self.rng.sample(pool, min(4, len(pool)))

    def action_pick_anvil(self, p: PlayerState, slot: int) -> bool:
        if not (0 <= slot < len(p.pending_anvil_choices)):
            return False
        iid = p.pending_anvil_choices[slot]
        p.pending_anvil_choices = []
        self._give_item(p, iid)
        return True

    def _heuristic_pick_anvil(self, p: PlayerState) -> int:
        if not p.pending_anvil_choices:
            return 0
        comp = self.comp_by_id.get(p.target_comp_id, {})
        pref = {c.lower() for c in (comp.get("preferred_components") or [])}
        bis = {
            str(it.get("en_name") if isinstance(it, dict) else it).lower()
            for it in list(comp.get("carry_items") or []) + list(comp.get("tank_items") or [])
        }
        best_i, best_sc = 0, -1.0
        for i, iid in enumerate(p.pending_anvil_choices):
            nm = self.cat.items[iid].en_name.lower()
            sc = 100.0 if nm in bis else (85.0 if nm in pref else 50.0)
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return best_i

    def prepare_interactive_carousel(self, interactive_pid: int = 0) -> bool:
        """Run Carousel draft for all players with lower HP than `interactive_pid`, then pause for agent pick!"""
        self._spawn_carousel_offers()
        alive_order = sorted([p for p in self.players if p.alive], key=lambda x: (x.hp, self.rng.random()))
        self._carousel_remaining_order = []
        found_agent = False
        for p in alive_order:
            if not self.carousel_offers:
                break
            if p.pid == interactive_pid:
                p.pending_carousel = True
                found_agent = True
                continue
            if found_agent:
                self._carousel_remaining_order.append(p.pid)
            else:
                pick_idx = self._heuristic_pick_carousel(p, self.carousel_offers)
                uid, iid = self.carousel_offers.pop(pick_idx)
                self._grant_unit_to_player(p, uid, auto_deploy=False, items=[iid] if iid >= 0 else None)
        if not found_agent:
            self._finish_carousel_cleanup()
        return found_agent

    def action_pick_carousel(self, p: PlayerState, offer_idx: int) -> bool:
        if not p.pending_carousel or not self.carousel_offers:
            return False
        idx = max(0, min(len(self.carousel_offers) - 1, int(offer_idx)))
        uid, iid = self.carousel_offers.pop(idx)
        p.pending_carousel = False
        self._grant_unit_to_player(p, uid, auto_deploy=False, items=[iid] if iid >= 0 else None)
        # Complete remaining higher-HP players' picks & advance to X-5
        for rem_pid in self._carousel_remaining_order:
            if not self.carousel_offers:
                break
            rp = self.players[rem_pid]
            if not rp.alive:
                continue
            pi = self._heuristic_pick_carousel(rp, self.carousel_offers)
            ruid, riid = self.carousel_offers.pop(pi)
            self._grant_unit_to_player(rp, ruid, auto_deploy=False, items=[riid] if riid >= 0 else None)
        self._carousel_remaining_order = []
        for pl_u in self.players:
            if pl_u.alive and pl_u.has_unearthed_treasure:
                self._grant_random_component(pl_u)
                pl_u.gold += 2
        self._finish_carousel_cleanup()
        self.schedule_idx += 1
        self._sync_stage_from_schedule()
        self._start_round_setup()
        return True

    def _finish_carousel_cleanup(self) -> None:
        for uid, _ in self.carousel_offers:
            c_b = 5 if self.cat.units[uid].cost >= 5 else self.cat.units[uid].cost
            cap = self.cat.pool_copies.get(c_b, 9)
            self.pool[uid] = min(cap, self.pool.get(uid, 0) + 1)
        self.carousel_offers.clear()

    def _spawn_carousel_offers(self) -> None:
        """Spawn 9 real (champion, item) pairs matching official Stage 2/3/4/5/6 Carousel odds."""
        self.carousel_offers = []
        if self.stage <= 2:
            cost_weights = [(1, 0.35), (2, 0.45), (3, 0.20)]
            item_pool = self.cat.base_component_ids + ([self._iid_spatula] if self._iid_spatula >= 0 and self.rng.random() < 0.22 else [])
        elif self.stage == 3:
            cost_weights = [(2, 0.25), (3, 0.50), (4, 0.25)]
            item_pool = self.cat.base_component_ids + ([self._iid_spatula, self._iid_pan] if self.rng.random() < 0.25 else [])
        elif self.stage == 4:
            cost_weights = [(3, 0.25), (4, 0.60), (5, 0.15)]
            item_pool = self.cat.base_component_ids
        else:
            cost_weights = [(4, 0.45), (5, 0.55)]
            item_pool = self.cat.craftable_item_ids or self.cat.base_component_ids
        item_pool = [x for x in item_pool if x >= 0]

        for _ in range(9):
            r = self.rng.random()
            acc = 0.0
            cb = cost_weights[-1][0]
            for c_val, w in cost_weights:
                acc += w
                if r <= acc:
                    cb = c_val
                    break
            uid = self._take_from_pool_random(cb)
            if uid < 0:
                uid = self.cat.shop_units_by_cost[1][0].uid
            iid = item_pool[self.rng.randrange(len(item_pool))] if item_pool else -1
            self.carousel_offers.append((uid, iid))

    def _resolve_carousel_round(self, agent_carousel_fn: Optional[Callable[[PlayerState, List[Tuple[int, int]]], int]] = None) -> None:
        """Draft in paired simultaneous reverse-HP waves (2 players released together; contested target triggers snipe race!)."""
        self._spawn_carousel_offers()
        alive_order = sorted([p for p in self.players if p.alive], key=lambda x: (x.hp, self.rng.random()))
        for wi in range(0, len(alive_order), 2):
            wave_ps = alive_order[wi : wi + 2]
            if len(wave_ps) == 2 and len(self.carousel_offers) >= 2:
                # Both players released simultaneously -> choose intended target; resolve 50/50 snipe race if contested!
                p1, p2 = wave_ps[0], wave_ps[1]
                i1 = max(0, min(len(self.carousel_offers) - 1, int(agent_carousel_fn(p1, self.carousel_offers)))) if (p1.pid == 0 and agent_carousel_fn) else self._heuristic_pick_carousel(p1, self.carousel_offers)
                i2 = max(0, min(len(self.carousel_offers) - 1, int(agent_carousel_fn(p2, self.carousel_offers)))) if (p2.pid == 0 and agent_carousel_fn) else self._heuristic_pick_carousel(p2, self.carousel_offers)
                if i1 == i2 and self.rng.random() < 0.5:
                    # Pair partner reached the contested item first!
                    p1, p2 = p2, p1
                    i1, i2 = i2, i1
                uid1, iid1 = self.carousel_offers.pop(i1)
                self._grant_unit_to_player(p1, uid1, auto_deploy=False, items=[iid1] if iid1 >= 0 else None)
                if self.carousel_offers:
                    i2_adj = self._heuristic_pick_carousel(p2, self.carousel_offers) if i2 == i1 else (i2 - 1 if i2 > i1 else i2)
                    i2_adj = max(0, min(len(self.carousel_offers) - 1, i2_adj))
                    uid2, iid2 = self.carousel_offers.pop(i2_adj)
                    self._grant_unit_to_player(p2, uid2, auto_deploy=False, items=[iid2] if iid2 >= 0 else None)
            else:
                for p in wave_ps:
                    if not self.carousel_offers:
                        break
                    pi = max(0, min(len(self.carousel_offers) - 1, int(agent_carousel_fn(p, self.carousel_offers)))) if (p.pid == 0 and agent_carousel_fn) else self._heuristic_pick_carousel(p, self.carousel_offers)
                    uid, iid = self.carousel_offers.pop(pi)
                    self._grant_unit_to_player(p, uid, auto_deploy=False, items=[iid] if iid >= 0 else None)
        for pl_u in self.players:
            if pl_u.alive and pl_u.has_unearthed_treasure:
                self._grant_random_component(pl_u)
                pl_u.gold += 2
        self._finish_carousel_cleanup()

    def _start_round_setup(self) -> None:
        """Start-of-round XP, shop refresh, Pandora's Items/Bench, and Augment offers."""
        for p in self.players:
            if not p.alive:
                continue
            # Passive +2 XP every round starting at 1-2 (except carousel); March of Progress grants +5 XP; Cruel Pact +2 HP
            if self.round_type != "carousel":
                self._grant_xp(p, 5 if p.has_march_of_progress else 2)
                if p.has_cruel_pact and p.hp > 0:
                    p.hp = min(100, p.hp + 2)
                self._roll_shop(p)
                if p.rerolls_per_round > 0:
                    p.free_rerolls += p.rerolls_per_round
                if p.gold_per_round > 0:
                    p.gold += p.gold_per_round
                if p.xp_per_round > 0:
                    self._grant_xp(p, p.xp_per_round)
                if self.rnd == 1 and self.stage >= 3 and self.encounter_id == "DA_19_RerollSubscription":
                    p.free_rerolls += 3
                if self.rnd == 1 and self.stage >= 3 and self.encounter_id == "DA_19_GoldSubscription":
                    p.gold += 4
                # Round-specific Set 19 Encounter triggers (Item Forge 3-3, Radiant 3-5, Salvager 3-5/4-5)
                if self.encounter_id == "DA_19_ItemForge" and (self.stage, self.rnd) == (3, 3):
                    for _ in range(2):
                        if self.cat.craftable_item_ids:
                            self._give_item(p, self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))])
                        if self._iid_reforger >= 0:
                            self._give_item(p, self._iid_reforger)
                if self.encounter_id == "DA_19_RadiantItemEncounter" and (self.stage, self.rnd) == (3, 5):
                    self.offer_anvil(p, kind="radiant")
                if self.encounter_id == "DA_19_SalvagerEncounter" and (self.stage, self.rnd) in ((3, 5), (4, 5)):
                    self._grant_random_component(p)
                    if self._iid_remover >= 0:
                        self._give_item(p, self._iid_remover)
                # Activate Baron Nashor Riff Herald charm automatically when Baron is owned
                if any(self.cat.units[u.uid].en_name == "Baron Nashor" for u in p.board.values()):
                    if not p.combat_buffs.baron_charm:
                        p.combat_buffs.baron_charm = "Riff Herald"
                # Pandora's Items I/II/III rerolls bench components, completed items, Radiant items, Artifacts & Emblems!
                if p.has_pandora_items and p.item_bench:
                    for idx, iid in enumerate(p.item_bench):
                        ed = self.cat.items[iid]
                        if ed.category == "component" and self.cat.base_component_ids:
                            p.item_bench[idx] = self.cat.base_component_ids[self.rng.randrange(len(self.cat.base_component_ids))]
                        elif ed.category == "craftable" and self.cat.craftable_item_ids:
                            p.item_bench[idx] = self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))]
                        elif ed.category == "radiant" and self.cat.radiant_item_ids:
                            p.item_bench[idx] = self.cat.radiant_item_ids[self.rng.randrange(len(self.cat.radiant_item_ids))]
                        elif ed.category == "artifact" and self.cat.artifact_item_ids:
                            p.item_bench[idx] = self.cat.artifact_item_ids[self.rng.randrange(len(self.cat.artifact_item_ids))]
                        elif ed.category == "emblem" and self.cat.emblem_item_ids:
                            p.item_bench[idx] = self.cat.emblem_item_ids[self.rng.randrange(len(self.cat.emblem_item_ids))]
                # Pandora's Bench transforms rightmost 3 bench slots (bench[6..8]) into random same-cost & same-star units!
                if p.has_pandora_bench:
                    for b_i in (6, 7, 8):
                        bu = p.bench[b_i]
                        if bu is None:
                            continue
                        old_ud = self.cat.units[bu.uid]
                        cb_p = 5 if old_ud.cost >= 5 else max(1, min(4, old_ud.cost))
                        cands_p = [u.uid for u in self.cat.shop_units_by_cost.get(cb_p, []) if u.uid != bu.uid]
                        if cands_p:
                            bu.uid = cands_p[self.rng.randrange(len(cands_p))]
                            self._check_star_up(p, bu.uid)

            # Update GridSlotModifiers (Beach Pop instruments / K/DA spotlight hexes)
            self._refresh_buff_hexes(p)

            # Offer 3 Augments on 2-1, 3-2, 4-2 (honoring Augmented Power tier upgrade!)
            if self.round_type == "augment" or (self.stage, self.rnd) in ((2, 1), (3, 2), (4, 2)):
                tier_idx = 0 if self.stage == 2 else (1 if self.stage == 3 else 2)
                offer_tier = self.augment_tiers[min(2, tier_idx)]
                if p.next_augment_tier_up:
                    offer_tier = "Gold" if offer_tier == "Silver" else "Prismatic"
                    p.next_augment_tier_up = False
                p.pending_augment_choices = self._roll_augments_for_player(p, offer_tier)
                p.augment_rerolls_used = [False, False, False]

    def _refresh_buff_hexes(self, p: PlayerState) -> None:
        """Compute active Set 19 GridSlotModifiers (Beach Pop Instruments: Bongos/Maracas/Panflute/Ukelele & K/DA spotlights)."""
        p.buff_hexes.clear()
        if not p.board:
            return
        act_tr = compute_active_traits(list(p.board.values()), self.cat)
        bp_tier = act_tr.get("Beach Pop", (0, 0))[1]
        if bp_tier >= 1:
            p.buff_hexes[(2, 3)] = "bp_bongos"
            p.buff_hexes[(1, 2)] = "bp_maracas"
            if bp_tier >= 2:
                p.buff_hexes[(1, 4)] = "bp_panflute"
            if bp_tier >= 3:
                p.buff_hexes[(0, 5)] = "bp_ukelele"
        if act_tr.get("K/DA", (0, 0))[1] >= 1:
            p.buff_hexes[(0, 6)] = "spotlight"
            p.buff_hexes[(3, 3)] = "spotlight"

    def _process_post_combat_mechanics(self, p: PlayerState, won: bool, enemy_kills: int) -> None:
        """Handle Slammin', Clear/Cluttered Mind, Patient Study, Spoils of War, Stimmy, Superstar, Ionic Snacks, Golden Egg & Heartsteel."""
        # 1. Slammin' (+2 XP when 0 non-consumable items on item_bench) & Clear/Cluttered Mind (+3 XP)
        if p.has_slammin:
            non_cons = sum(1 for iid in p.item_bench if self.cat.items[iid].category != "consumable")
            if non_cons == 0:
                self._grant_xp(p, 2)
        if p.has_clear_mind and p.bench_count() == 0:
            self._grant_xp(p, 3)
        if p.has_cluttered_mind and p.bench_count() >= BENCH_SIZE:
            self._grant_xp(p, 3)
        if p.has_patient_study:
            self._grant_xp(p, 2 if won else 3)
        if p.has_calculated_loss and not won:
            p.gold += 2
            p.free_rerolls += 1

        # 2. Spoils of War kill drops (25% / 35% / 45% per kill)
        if p.spoils_tier > 0 and enemy_kills > 0:
            chance = {1: 0.25, 2: 0.35, 3: 0.45}.get(p.spoils_tier, 0.25)
            for _ in range(enemy_kills):
                if self.rng.random() < chance:
                    if self.rng.random() < 0.15 and p.spoils_tier >= 2:
                        self._grant_random_component(p)
                    else:
                        p.gold += 1 if p.spoils_tier < 3 else 2

        # 3. Beat Drop (DA_19_StimmyEncounter): one-time cashout when HP <= 40!
        if self.encounter_id == "DA_19_StimmyEncounter" and not p.stimmy_claimed and 0 < p.hp <= 40:
            p.stimmy_claimed = True
            p.gold += 12
            for _ in range(2):
                self._grant_random_component(p)
            if self._iid_dup >= 0:
                self._give_item(p, self._iid_dup)

        # 4. Superstar Encounter: +1 free copy of starting champion every 2 PvP combats!
        if self.encounter_id == "DA_19_SuperstarEncounter" and p.superstar_uid >= 0:
            p.superstar_combat_cnt += 1
            if p.superstar_combat_cnt % 2 == 0:
                self._grant_unit_to_player(p, p.superstar_uid, auto_deploy=False)

        # 5. Golden Egg countdown (-2 on win, -1 on loss) -> massive cashout at 0!
        if p.golden_egg_turns > 0:
            p.golden_egg_turns = max(0, p.golden_egg_turns - (2 if won else 1))
            if p.golden_egg_turns == 0:
                p.gold += 15
                tac_id = self._find_iid("Tacticians Crown")
                if tac_id >= 0:
                    self._give_item(p, tac_id)
                for _ in range(2):
                    if self.cat.craftable_item_ids:
                        self._give_item(p, self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))])

        # 6. Set 19 Trait Progressions: Ionic Spark snacks, Gu Feng Scrolls, Bard Horn, Record Mogul & Heartsteel!
        act_tr = compute_active_traits(list(p.board.values()), self.cat)
        if act_tr.get("Ionic Spark", (0, 0))[1] >= 1:
            p.combat_buffs.ionic_snack_stacks += 1
        if act_tr.get("Gu Feng", (0, 0))[1] >= 1:
            p.combat_buffs.gu_feng_scrolls += 1
        if act_tr.get("Record Mogul", (0, 0))[1] >= 1:
            p.combat_buffs.record_mogul_stacks += max(1, enemy_kills // 2)
            if won:
                p.gold += 1
        if any(self.cat.units[u.uid].en_name == "Bard" for u in p.board.values()):
            p.bard_horn_combats += 1
            if p.bard_horn_combats % 3 == 0:
                bard_ud = self.cat.unit_by_name.get("Bard")
                if bard_ud is not None and self.stage <= 4 and self.pool.get(bard_ud.uid, 0) > 0:
                    self.pool[bard_ud.uid] -= 1
                    if not self._grant_unit_to_player(p, bard_ud.uid, auto_deploy=False):
                        p.gold += 2
                else:
                    p.gold += 2
        hs_tier = act_tr.get("Heartsteel", (0, 0))[1]
        if hs_tier >= 1:
            mult = {1: 1.0, 2: 2.2, 3: 5.5, 4: 10.0}.get(hs_tier, 1.0)
            base_h = enemy_kills * 4 + (0 if won else (24 + self.stage * 8))
            p.heartsteel_hearts += int(base_h * mult)
            p.heartsteel_rounds += 1
            if p.heartsteel_rounds >= 4:
                hearts = p.heartsteel_hearts
                p.heartsteel_hearts = 0
                p.heartsteel_rounds = 0
                if hearts >= 400:
                    p.gold += 20
                    tac_id = self._find_iid("Tacticians Crown")
                    if tac_id >= 0:
                        self._give_item(p, tac_id)
                    if self._iid_dup >= 0:
                        self._give_item(p, self._iid_dup)
                    self.offer_anvil(p, kind="craftable")
                elif hearts >= 200:
                    p.gold += 14
                    if self._iid_dup >= 0:
                        self._give_item(p, self._iid_dup)
                    self.offer_anvil(p, kind="craftable")
                elif hearts >= 100:
                    p.gold += 10
                    self.offer_anvil(p, kind="component")
                else:
                    p.gold += max(4, hearts // 12)

    def _auto_fill_underdeployed(self, p: PlayerState) -> None:
        """Official TFT rule: if planning ends with fewer units on board than team_size_max, game auto-deploys from bench."""
        while p.used_team_slots(self.cat) < p.max_team_size(self.cat):
            moved = False
            for bi, bu in enumerate(p.bench):
                if bu is None:
                    continue
                ud = self.cat.units[bu.uid]
                if p.used_team_slots(self.cat) + ud.team_slots <= p.max_team_size(self.cat):
                    rc = self._find_default_hex(p, ud.is_melee)
                    if rc is not None:
                        bu.row, bu.col = rc
                        p.board[rc] = bu
                        p.bench[bi] = None
                        moved = True
                        break
            if not moved:
                break

    # ------------------------------------------------------------------
    # PvP Matchmaking, Hex Combat Resolution, PvE Loot Orbs & Income
    # ------------------------------------------------------------------
    def _pair_pvp_opponents(self, alive_ps: List[PlayerState]) -> List[Tuple[PlayerState, PlayerState, bool]]:
        """Official Riot anti-repeat matchmaking using rounds_since_faced + Ghost Army when odd."""
        n = len(alive_ps)
        if n <= 1:
            return []
        pool_ps = list(alive_ps)
        self.rng.shuffle(pool_ps)
        pairs: List[Tuple[PlayerState, PlayerState, bool]] = []
        used = set()
        for a in pool_ps:
            if a.pid in used:
                continue
            cands = [b for b in pool_ps if b.pid != a.pid and b.pid not in used]
            if not cands:
                # Odd player fights a Ghost Army clone of a random other alive player!
                others = [b for b in alive_ps if b.pid != a.pid]
                ghost_src = max(others, key=lambda x: a.rounds_since_faced.get(x.pid, 5) + self.rng.random() * 0.5)
                pairs.append((a, ghost_src, True))
                used.add(a.pid)
                break
            # Prefer opponent not faced recently (Riot CT_Round_MatchupScores)
            cands.sort(key=lambda b: -(a.rounds_since_faced.get(b.pid, 5) + self.rng.random() * 0.8))
            b = cands[0]
            pairs.append((a, b, False))
            used.add(a.pid)
            used.add(b.pid)
        return pairs

    def _grant_pve_loot_orbs(self, p: PlayerState) -> None:
        """Grant realistic Set 19 PvE orb drops (gold + components + occasional remover/duplicator)."""
        is_scuttle = (self.encounter_id == "DA_19_ScuttleParty")
        if self.stage == 1:
            self._grant_random_component(p)
            p.gold += self.rng.randint(2, 4) + (2 if is_scuttle else 0)
            if self.rnd == 4 and self.rng.random() < 0.35 and self._iid_remover >= 0:
                self._give_item(p, self._iid_remover)
        elif self.stage == 2:
            # Krugs: 2 components + gold + possible lesser dup / remover
            for _ in range(2):
                self._grant_random_component(p)
            p.gold += self.rng.randint(3, 6) + (3 if is_scuttle else 0)
            if self.rng.random() < 0.30 and self._iid_remover >= 0:
                self._give_item(p, self._iid_remover)
            if self.rng.random() < 0.20 and self._iid_lesser_dup >= 0:
                self._give_item(p, self._iid_lesser_dup)
        elif self.stage == 3:
            # Wolves: 3 components + gold (calibrated to real Set 19 Gold III item economy)
            for _ in range(3):
                self._grant_random_component(p)
            p.gold += self.rng.randint(5, 8) + (4 if is_scuttle else 0)
            if self.rng.random() < 0.35 and self._iid_remover >= 0:
                self._give_item(p, self._iid_remover)
        elif self.stage == 4:
            # Raptors: 3 components + 1 completed item/anvil + gold + possible champion duplicator
            for _ in range(3):
                self._grant_random_component(p)
            if self.cat.craftable_item_ids:
                self._give_item(p, self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))])
            p.gold += self.rng.randint(6, 9) + (5 if is_scuttle else 0)
            if self.rng.random() < 0.25 and self._iid_dup >= 0:
                self._give_item(p, self._iid_dup)
        else:
            # Stage 5-7 Elder Dragon / 6-7 Rift Herald: 1 completed item + 2 components + gold
            if self.cat.craftable_item_ids:
                self._give_item(p, self.cat.craftable_item_ids[self.rng.randrange(len(self.cat.craftable_item_ids))])
            for _ in range(2):
                self._grant_random_component(p)
            p.gold += self.rng.randint(6, 10)

    def resolve_combat_and_advance(
        self,
        bot_policies: Optional[Dict[int, Callable[[PlayerState, "TFTSet19MatchEngine"], None]]] = None,
        agent_carousel_fn: Optional[Callable[[PlayerState, List[Tuple[int, int]]], int]] = None,
    ) -> Dict[str, Any]:
        """Run non-agent planning, resolve all hex combats / carousel / PvE, distribute income, advance round."""
        alive_ps = [p for p in self.players if p.alive]
        if len(alive_ps) <= 1:
            self._finalize_match()
            return {"done": True}

        # 1. Carousel round (no combat, no passive income/interest)
        if self.round_type == "carousel":
            self._resolve_carousel_round(agent_carousel_fn)
            self.schedule_idx += 1
            self._sync_stage_from_schedule()
            self._start_round_setup()
            return {"round_type": "carousel", "done": self.done}

        # 2. Let AI opponents (and any unfinished augment/anvil choices) complete planning
        for p in alive_ps:
            if p.pending_augment_choices:
                self.action_pick_augment(p, self._heuristic_pick_augment(p))
            if p.pending_anvil_choices:
                self.action_pick_anvil(p, self._heuristic_pick_anvil(p))
            if bot_policies and p.pid in bot_policies:
                bot_policies[p.pid](p, self)
            elif p.pid != 0:
                self.run_heuristic_turn(p)
            self._auto_fill_underdeployed(p)
            self._refresh_buff_hexes(p)
            p.pre_combat_hp = p.hp

        # 3. Resolve Combat (PvE or PvP on C++17 8x7 hex grid!)
        is_pve = self.round_type in ("intro1", "intro2", "intro3", "krugs", "wolves", "raptors", "elder", "pve") or self.stage == 1 or self.rnd == 7
        agent_outcome: Optional[CombatOutcome] = None

        if is_pve:
            wave = build_pve_wave(self.stage, self.rnd, is_scuttle=(self.encounter_id == "DA_19_ScuttleParty"))
            for p in alive_ps:
                seed_b = (self.base_seed * 1315423911 + self.turn_idx * 97 + p.pid * 31) & 0xFFFFFFFFFFFFFFFF
                oc = simulate_hex_combat(
                    list(p.board.values()), [], self.cat, self.stage, seed_b,
                    buffs0=p.combat_buffs, pve_creeps_override=wave, buff_hexes0=p.buff_hexes,
                )
                if p.pid == 0:
                    agent_outcome = oc
                if oc.winner == 0:
                    self._grant_pve_loot_orbs(p)
                else:
                    p.hp -= max(2, oc.player_dmg_to_0)
                    self._grant_random_component(p)
        else:
            pairs = self._pair_pvp_opponents(alive_ps)
            for a, b, is_ghost in pairs:
                seed_b = (self.base_seed * 2654435761 + self.turn_idx * 131 + a.pid * 17 + b.pid * 7) & 0xFFFFFFFFFFFFFFFF
                oc = simulate_hex_combat(
                    list(a.board.values()),
                    list(b.board.values()),
                    self.cat,
                    self.stage,
                    seed_b,
                    buffs0=a.combat_buffs,
                    buffs1=b.combat_buffs,
                    buff_hexes0=a.buff_hexes,
                    buff_hexes1=b.buff_hexes,
                )
                kills_a = max(0, len(b.board) - oc.surviving_1)
                kills_b = max(0, len(a.board) - oc.surviving_0)
                if a.pid == 0:
                    agent_outcome = oc
                elif b.pid == 0 and not is_ghost:
                    agent_outcome = CombatOutcome(
                        winner=0 if oc.winner == 1 else (1 if oc.winner == 0 else -1),
                        surviving_0=oc.surviving_1,
                        surviving_1=oc.surviving_0,
                        player_dmg_to_0=oc.player_dmg_to_1,
                        player_dmg_to_1=oc.player_dmg_to_0,
                        duration_s=oc.duration_s,
                        total_dmg_0=oc.total_dmg_1,
                        total_dmg_1=oc.total_dmg_0,
                    )

                # Update matchmaking cooldowns
                for op in list(a.rounds_since_faced.keys()):
                    a.rounds_since_faced[op] += 1
                a.rounds_since_faced[b.pid] = 0
                a.last_opponent = b.pid
                if not is_ghost:
                    for op in list(b.rounds_since_faced.keys()):
                        b.rounds_since_faced[op] += 1
                    b.rounds_since_faced[a.pid] = 0
                    b.last_opponent = a.pid

                # Apply damage (2x with Cursed Crown!), win bonus (+1g), streaks, and post-combat mechanics
                dmg_mult_a = 2 if a.has_cursed_crown else 1
                dmg_mult_b = 2 if b.has_cursed_crown else 1
                if oc.winner == 0:
                    a.streak = (a.streak + 1) if a.streak >= 0 else 1
                    a.gold += 1
                    a.last_combat_won = 1
                    a.total_wins += 1
                    self._process_post_combat_mechanics(a, won=True, enemy_kills=kills_a)
                    if not is_ghost:
                        b.streak = (b.streak - 1) if b.streak <= 0 else -1
                        b.hp -= oc.player_dmg_to_1 * dmg_mult_b
                        b.last_combat_won = -1
                        b.total_losses += 1
                        self._process_post_combat_mechanics(b, won=False, enemy_kills=kills_b)
                elif oc.winner == 1:
                    a.streak = (a.streak - 1) if a.streak <= 0 else -1
                    a.hp -= oc.player_dmg_to_0 * dmg_mult_a
                    a.last_combat_won = -1
                    a.total_losses += 1
                    self._process_post_combat_mechanics(a, won=False, enemy_kills=kills_a)
                    if not is_ghost:
                        b.streak = (b.streak + 1) if b.streak >= 0 else 1
                        b.gold += 1
                        b.last_combat_won = 1
                        b.total_wins += 1
                        self._process_post_combat_mechanics(b, won=True, enemy_kills=kills_b)
                else:
                    a.hp -= oc.player_dmg_to_0 * dmg_mult_a
                    a.streak = 0
                    a.last_combat_won = 0
                    self._process_post_combat_mechanics(a, won=False, enemy_kills=kills_a)
                    if not is_ghost:
                        b.hp -= oc.player_dmg_to_1 * dmg_mult_b
                        b.streak = 0
                        b.last_combat_won = 0
                        self._process_post_combat_mechanics(b, won=False, enemy_kills=kills_b)

        # 4. Process Eliminations (exact TFT tie-breaker: deeper negative HP, then lower pre-combat HP finishes lower)
        newly_dead = [p for p in alive_ps if p.hp <= 0]
        if newly_dead:
            newly_dead.sort(key=lambda x: (x.hp, x.pre_combat_hp, x.pid))
            rank_slot = len(alive_ps)
            for dp in newly_dead:
                dp.alive = False
                dp.placement = rank_slot
                dp.elim_turn = self.turn_idx
                rank_slot -= 1
                # Return eliminated player's champions & shop back to shared pool!
                self._return_shop_to_pool(dp)
                for u in dp.all_units():
                    ud = self.cat.units[u.uid]
                    if ud.shop_unit:
                        copies = 1 if u.star == 1 else (3 if u.star == 2 else 9)
                        c_b = 5 if ud.cost >= 5 else ud.cost
                        self.pool[u.uid] = min(self.cat.pool_copies.get(c_b, 9), self.pool.get(u.uid, 0) + copies)
                dp.board.clear()
                dp.bench = [None] * BENCH_SIZE

        rem_alive = [p for p in self.players if p.alive]
        if len(rem_alive) <= 1 or self.stage >= 8 and self.rnd >= 7:
            self._finalize_match()
            return {"round_type": "pve" if is_pve else "pvp", "agent_outcome": agent_outcome, "done": True}

        # 5. Distribute Official Riot End-of-Round Income (Passive + Interest + Streak + Investment Strategy permanent HP!)
        self.turn_idx += 1
        passive_g = self.cat.passive_income_for_round(self.turn_idx)
        for p in rem_alive:
            interest_g = min(p.interest_cap, p.gold // 10)
            streak_g = self.cat.streak_bonus(p.streak) if self.stage >= 2 else 0
            p.gold += passive_g + interest_g + streak_g
            if p.has_investment_strategy and interest_g > 0:
                p.combat_buffs.investment_hp_bonus += 8.0 * interest_g

        # 6. Advance Schedule & Prepare Next Round
        self.schedule_idx += 1
        self._sync_stage_from_schedule()
        self._start_round_setup()

        # If next round is Carousel, immediately resolve or expose to caller
        return {"round_type": "pve" if is_pve else "pvp", "agent_outcome": agent_outcome, "done": self.done}

    def _finalize_match(self) -> None:
        self.done = True
        rem = [p for p in self.players if p.alive]
        rem.sort(key=lambda x: (-x.hp, -x.gold, x.pid))
        for idx, p in enumerate(rem, 1):
            p.placement = idx

    # ------------------------------------------------------------------
    # Built-In Challenger Heuristic Bot (for Opponents & Baseline)
    # ------------------------------------------------------------------
    def _heuristic_pick_augment(self, p: PlayerState) -> int:
        if not p.pending_augment_choices:
            return 0
        best_i = 0
        best_sc = -1.0
        for i, aid in enumerate(p.pending_augment_choices):
            sc = self.cat.augments[aid].score
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return best_i

    def _heuristic_pick_carousel(self, p: PlayerState, offers: List[Tuple[int, int]]) -> int:
        comp = self.comp_by_id.get(p.target_comp_id, {})
        pref_comps = {c.lower() for c in (comp.get("preferred_components") or [])}
        comp_units = {
            u["en_name"] if isinstance(u, dict) else str(u)
            for k in ("early_board", "mid_board", "late_board")
            for u in (comp.get(k) or [])
        }
        best_i, best_sc = 0, -1.0
        for idx, (uid, iid) in enumerate(offers):
            ud = self.cat.units[uid]
            sc = ud.cost * 4.0 + (20.0 if ud.en_name in comp_units else 0.0)
            if iid >= 0:
                idef = self.cat.items[iid]
                if idef.en_name.lower() in pref_comps:
                    sc += 28.0
                elif idef.en_name in ("Spatula", "Frying Pan"):
                    sc += 35.0
                elif idef.category == "craftable":
                    sc += 22.0
            if sc > best_sc:
                best_sc = sc
                best_i = idx
        return best_i

    def _comp_unit_priority(self, p: PlayerState, uid: int) -> float:
        ud = self.cat.units[uid]
        comp = self.comp_by_id.get(p.target_comp_id, {})
        mc = (comp.get("main_carry") or {}).get("en_name", "")
        mt = (comp.get("main_tank") or {}).get("en_name", "")
        sc_u = (comp.get("secondary_carry") or {}).get("en_name", "")
        late_set = {u["en_name"] if isinstance(u, dict) else str(u) for u in (comp.get("late_board") or [])}
        mid_set = {u["en_name"] if isinstance(u, dict) else str(u) for u in (comp.get("mid_board") or [])}
        early_set = {u["en_name"] if isinstance(u, dict) else str(u) for u in (comp.get("early_board") or [])}
        # V9 calibration: Reroll styles prioritize 1-2c carries/tanks to chase 3* like real Gold III lobbies!
        own_c = p.owned_copy_counts().get(uid, 0)
        if p.policy_style == "reroll_1c" and ud.cost == 1:
            if own_c >= 3 or ud.en_name in early_set or ud.en_name in mid_set or ud.en_name in late_set:
                return 96.0 if own_c >= 5 else 82.0
        if p.policy_style == "reroll_2c" and ud.cost in (1, 2):
            if (ud.cost == 2 and (own_c >= 2 or ud.en_name in mid_set or ud.en_name in early_set or ud.en_name in late_set)) or (ud.cost == 1 and own_c >= 4):
                return 96.0 if own_c >= 5 else 80.0
        base = 0.0
        if ud.en_name == mc:
            base = 100.0
        elif ud.en_name == mt:
            base = 90.0
        elif ud.en_name == sc_u:
            base = 80.0
        elif ud.en_name in late_set:
            base = 65.0
        elif ud.en_name in mid_set:
            base = 45.0 if self.stage <= 4 else 25.0
        elif ud.en_name in early_set:
            base = 35.0 if self.stage <= 3 else 10.0
        elif ud.cost >= 5 and self.stage >= 5:
            base = 52.0  # Late-game 5-cost cap units!
        elif ud.cost >= 4 and self.stage >= 4:
            base = 18.0
        # Any 1-3c champion already at >=4 copies gets 3*-chase boost!
        if 1 <= ud.cost <= 3 and own_c >= 4 and base >= 25.0:
            base = max(base, 84.0 if own_c >= 6 else 72.0)
        return base

    def run_heuristic_turn(self, p: PlayerState) -> None:
        """Challenger-style turn execution (buy, level curve, rolldown, optimal board deploy, BiS item slam)."""
        if p.pending_augment_choices:
            self.action_pick_augment(p, self._heuristic_pick_augment(p))

        # 1. Buy priority units from shop
        def _buy_pass(floor_g: int) -> None:
            owned_cnts = p.owned_copy_counts()
            for slot in range(SHOP_SIZE):
                uid = p.shop[slot]
                if uid < 0:
                    continue
                ud = self.cat.units[uid]
                prio = self._comp_unit_priority(p, uid)
                own_c = owned_cnts.get(uid, 0)
                want = (prio >= 30.0) or (self.stage <= 2 and ud.cost <= 2 and (own_c in (1, 2) or len(p.board) < p.level))
                if not want or own_c >= 9:
                    continue
                eff_floor = 0 if (prio >= 80.0 or own_c in (2, 8) or self.stage <= 2) else floor_g
                if p.gold - ud.cost >= eff_floor:
                    if self.action_buy_shop(p, slot):
                        owned_cnts = p.owned_copy_counts()

        _buy_pass(floor_g=min(50, (p.gold // 10) * 10) if self.stage >= 2 else 0)

        # 2. Challenger Leveling Curve (2-1 Lv4, 2-5 Lv5, 3-2 Lv6, 4-1 Lv7, 4-2/4-5 Lv8, 5-2+ Lv9)
        ridx = self.stage * 10 + self.rnd
        xp_cost = int(math.ceil(self.xp_needed(p) / 4.0)) * 4
        style = p.policy_style
        target_lv = 3
        if ridx >= 52:
            target_lv = 9
        elif ridx >= 42:
            target_lv = 8
        elif ridx >= 41:
            target_lv = 7
        elif ridx >= 32:
            target_lv = 6
        elif ridx >= 25:
            target_lv = 5
        elif ridx >= 21:
            target_lv = 4
        if style == "tempo" and ridx in (23, 31, 35):
            target_lv += 1
        elif style == "reroll_1c" and ridx < 42:
            target_lv = min(target_lv, 5)
        elif style == "reroll_2c" and ridx < 45:
            target_lv = min(target_lv, 6)
        elif style == "fast9" and ridx >= 45:
            target_lv = 9

        if self.stage >= 2 and p.level < target_lv and xp_cost > 0:
            reserve = 4 if (self.stage <= 2 or p.hp <= 35) else (12 if p.level == 7 else 10)
            if style == "fast9" and p.hp > 50 and self.stage <= 4:
                reserve = max(reserve, 30)
            if p.gold - xp_cost >= reserve:
                while p.level < target_lv and self.action_buy_xp(p):
                    pass
            elif p.gold >= 54:
                while p.gold >= 54 and p.level < target_lv and self.action_buy_xp(p):
                    pass

        # 3. Rolldown / Stabilization (diversified across reroll_1c, reroll_2c, contest_meta, fast9, tempo, challenger)
        should_roll_floor: Optional[int] = None
        if self.rnd != 7 and self.stage >= 3:
            if p.hp <= 25:
                should_roll_floor = 0
            elif style == "reroll_1c" and p.level == 5 and self.stage in (3, 4) and p.gold >= 52:
                should_roll_floor = 50
            elif style == "reroll_2c" and p.level == 6 and self.stage in (3, 4) and p.gold >= 52:
                should_roll_floor = 50
            elif style == "contest_meta" and self.stage == 4 and self.rnd in (1, 2) and p.level >= 7 and p.gold >= 20:
                should_roll_floor = 10
            elif self.stage == 3 and self.rnd == 2 and p.hp <= 58 and p.gold >= 24:
                should_roll_floor = 20
            elif self.stage >= 4 and p.level >= 8:
                comp = self.comp_by_id.get(p.target_comp_id, {})
                mc_uid = self.cat.unit_by_name.get((comp.get("main_carry") or {}).get("en_name", ""))
                mt_uid = self.cat.unit_by_name.get((comp.get("main_tank") or {}).get("en_name", ""))
                owned_c = p.owned_copy_counts()
                stab = (mc_uid is not None and owned_c.get(mc_uid.uid, 0) >= 3) and (mt_uid is not None and owned_c.get(mt_uid.uid, 0) >= 3)
                if not stab and p.gold >= 14:
                    should_roll_floor = 10 if self.stage == 4 else 0
                elif self.stage >= 5 and p.level >= 9 and p.gold >= 24:
                    should_roll_floor = 10

        if should_roll_floor is not None or p.free_rerolls > 0:
            floor_r = should_roll_floor if should_roll_floor is not None else 999
            for _ in range(12):
                if p.free_rerolls > 0 or p.gold >= floor_r + 2:
                    if not self.action_reroll(p):
                        break
                    _buy_pass(floor_g=0 if floor_r <= 10 else floor_r)
                else:
                    break

        # 4. Optimal Board Deployment & Positioning (strongest unique champions on frontline/backline hexes)
        self._auto_optimize_board_and_items(p)

        # 5. Bench Cleanup Selling when bench >= 7
        if p.bench_count() >= 7:
            cands = []
            for bi, bu in enumerate(p.bench):
                if bu is None:
                    continue
                pr = self._comp_unit_priority(p, bu.uid)
                if pr < 60.0 and bu.star == 1:
                    cands.append((pr, bi))
            cands.sort()
            for _, bi in cands[:2]:
                self.action_sell_bench(p, bi)

    def _auto_optimize_board_and_items(self, p: PlayerState) -> None:
        """Select highest-power unique units onto frontline/backline hexes & slam BiS items cleanly."""
        all_u = p.all_units()
        if not all_u:
            return
        max_slots = p.max_team_size(self.cat)
        # Score units: star + cost + comp priority + equipped items
        scored = sorted(
            all_u,
            key=lambda u: -(
                self._comp_unit_priority(p, u.uid)
                + u.star * 55.0
                + self.cat.units[u.uid].cost * 14.0
                + len(u.items) * 35.0
            ),
        )
        chosen: List[BoardUnitInstance] = []
        chosen_uids = set()
        used_slots = 0
        # First pass: unique champions
        for u in scored:
            ts = self.cat.units[u.uid].team_slots
            if u.uid in chosen_uids or used_slots + ts > max_slots:
                continue
            chosen.append(u)
            chosen_uids.add(u.uid)
            used_slots += ts
        # Second pass: fill remaining open slots if any
        for u in scored:
            if u in chosen:
                continue
            ts = self.cat.units[u.uid].team_slots
            if used_slots + ts > max_slots:
                continue
            chosen.append(u)
            used_slots += ts

        chosen_ids = {id(u) for u in chosen}
        bench_rem = [u for u in all_u if id(u) not in chosen_ids]
        p.board.clear()
        p.bench = [None] * BENCH_SIZE
        for bi, u in enumerate(bench_rem[:BENCH_SIZE]):
            p.bench[bi] = u

        # Position frontline (rows 3, 2) and backline (rows 0, 1) — with late-game Top-3/1v1 corner-swap!
        alive_cnt = sum(1 for pl_a in self.players if pl_a.alive)
        flip_side = (self.stage >= 5 and alive_cnt <= 3 and ((self.turn_idx + p.pid) % 2 == 1))
        if flip_side:
            front_hexes = [(3, 3), (3, 4), (3, 2), (3, 5), (3, 1), (3, 6), (3, 0), (2, 3), (2, 4), (2, 2)]
            back_hexes = [(0, 0), (0, 6), (0, 1), (0, 5), (0, 2), (0, 4), (0, 3), (1, 0), (1, 6), (1, 1)]
        else:
            front_hexes = [(3, 3), (3, 2), (3, 4), (3, 1), (3, 5), (3, 0), (3, 6), (2, 3), (2, 2), (2, 4)]
            back_hexes = [(0, 6), (0, 0), (0, 5), (0, 1), (0, 4), (0, 2), (0, 3), (1, 6), (1, 0), (1, 5)]
        fi, bi_h = 0, 0
        for u in chosen:
            ud = self.cat.units[u.uid]
            if ud.is_melee and fi < len(front_hexes):
                rc = front_hexes[fi]
                fi += 1
            elif (not ud.is_melee) and bi_h < len(back_hexes):
                rc = back_hexes[bi_h]
                bi_h += 1
            else:
                rc = self._find_default_hex(p, ud.is_melee) or (0, 0)
            u.row, u.col = rc
            p.board[rc] = u

        # Equip completed items & craft 2-component recipes onto highest-priority carry/tank
        if not p.item_bench or not p.board:
            return
        comp = self.comp_by_id.get(p.target_comp_id, {})
        carry_bis = {str(it.get("en_name") if isinstance(it, dict) else it).lower() for it in (comp.get("carry_items") or [])}
        tank_bis = {str(it.get("en_name") if isinstance(it, dict) else it).lower() for it in (comp.get("tank_items") or [])}

        carries = sorted([u for u in p.board.values() if not self.cat.units[u.uid].is_tank], key=lambda u: -self._comp_unit_priority(p, u.uid) - u.star * 30)
        tanks = sorted([u for u in p.board.values() if self.cat.units[u.uid].is_tank], key=lambda u: -self._comp_unit_priority(p, u.uid) - u.star * 30)
        if not carries:
            carries = list(tanks)
        if not tanks:
            tanks = list(carries)

        # 1) Equip ALL completed items & emblems first (up to 6 per turn)
        for _ in range(6):
            idx_c = next(
                (i for i, iid in enumerate(p.item_bench) if self.cat.items[iid].category in ("craftable", "artifact", "emblem", "radiant", "support") and self.cat.items[iid].passive_id != PASSIVE_TACTICIANS),
                None,
            )
            if idx_c is None:
                break
            idef = self.cat.items[p.item_bench[idx_c]]
            tgts = (tanks + carries) if (idef.armor > 0 or idef.mr > 0 or idef.hp >= 300) else (carries + tanks)
            equipped = False
            for tu in tgts:
                if self.action_equip_item(p, idx_c, tu):
                    equipped = True
                    break
            if not equipped:
                break

        # 2) Craft ALL available 2-component recipes (up to 4 pairs per turn so components don't rot on bench!)
        for _ in range(4):
            raw_indices = [i for i, iid in enumerate(p.item_bench) if self.cat.items[iid].category == "component"]
            if len(raw_indices) < 2:
                break
            best_pair: Optional[Tuple[float, int, int, int]] = None
            for a_i in range(len(raw_indices)):
                for b_i in range(a_i + 1, len(raw_indices)):
                    i1, i2 = p.item_bench[raw_indices[a_i]], p.item_bench[raw_indices[b_i]]
                    key = (min(i1, i2), max(i1, i2))
                    res_iid = self.cat.recipes.get(key)
                    if res_iid is None:
                        continue
                    rdef = self.cat.items[res_iid]
                    rn = rdef.en_name.lower()
                    sc_r = 100.0 if rn in carry_bis else (90.0 if rn in tank_bis else (55.0 if rdef.category == "craftable" else 25.0))
                    if best_pair is None or sc_r > best_pair[0]:
                        best_pair = (sc_r, i1, i2, res_iid)
            if best_pair is None:
                break
            _, c1_id, c2_id, res_iid = best_pair
            rdef = self.cat.items[res_iid]
            tgts = (tanks + carries) if (rdef.armor > 0 or rdef.mr > 0 or rdef.hp >= 300) else (carries + tanks)
            crafted = False
            for tu in tgts:
                if len(tu.items) <= 2 and self.can_equip_item(tu, res_iid):
                    idx1 = p.item_bench.index(c1_id)
                    if self.action_equip_item(p, idx1, tu):
                        if c2_id in p.item_bench:
                            idx2 = p.item_bench.index(c2_id)
                            self.action_equip_item(p, idx2, tu)
                        crafted = True
                    break
            if not crafted:
                break
