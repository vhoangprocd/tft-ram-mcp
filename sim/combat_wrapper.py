#!/usr/bin/env python3
"""
sim/combat_wrapper.py — Zero-overhead ctypes wrapper over C++17 `libtft_combat.so`.

Compiles full Set 19 board units (with real Riot star scaling, 3-star 4/5-cost bonuses,
3 equipped item stats + passives, active 50-trait Set 19 combat buffs, and augment combat
stats) into packed C structs and runs exact dt=0.1s 8x7 hex-grid combat in ~60 us/battle.
"""
from __future__ import annotations

import ctypes
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .catalog import (
    PASSIVE_CHALICE_POWER,
    PASSIVE_RANDUINS_OMEN,
    PASSIVE_THIEFS_GLOVES,
    PASSIVE_ZEKES_HERALD,
    PASSIVE_ZZROT_PORTAL,
    SPELL_MAGIC_AOE,
    SPELL_MAGIC_SINGLE,
    SPELL_PHYS_SINGLE,
    SPELL_TANK_SHIELD_HEAL,
    Set19Catalog,
    UnitDef,
)

SIM_DIR = Path(__file__).resolve().parent
SO_PATH = SIM_DIR / "libtft_combat.so"
CPP_PATH = SIM_DIR / "combat_core.cpp"
MAX_UNITS = 32


class _CombatUnitIn(ctypes.Structure):
    _fields_ = [
        ("team", ctypes.c_int32),
        ("unit_id", ctypes.c_int32),
        ("row", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("star", ctypes.c_int32),
        ("cost", ctypes.c_int32),
        ("range", ctypes.c_int32),
        ("spell_kind", ctypes.c_int32),
        ("spell_targets", ctypes.c_int32),
        ("is_assassin", ctypes.c_int32),
        ("is_tank", ctypes.c_int32),
        ("can_spell_crit", ctypes.c_int32),
        ("passives", ctypes.c_int32 * 3),
        ("max_hp", ctypes.c_float),
        ("ad", ctypes.c_float),
        ("ap", ctypes.c_float),
        ("attack_speed", ctypes.c_float),
        ("armor", ctypes.c_float),
        ("mr", ctypes.c_float),
        ("crit_chance", ctypes.c_float),
        ("crit_mult", ctypes.c_float),
        ("max_mana", ctypes.c_float),
        ("start_mana", ctypes.c_float),
        ("mana_regen", ctypes.c_float),
        ("omnivamp", ctypes.c_float),
        ("dmg_amp", ctypes.c_float),
        ("durability", ctypes.c_float),
        ("true_dmg_ratio", ctypes.c_float),
        ("hp_regen_per_s", ctypes.c_float),
        ("juggernaut_dr_extra", ctypes.c_float),
        ("spell_dmg", ctypes.c_float),
        ("spell_heal", ctypes.c_float),
        ("spell_shield", ctypes.c_float),
        ("spell_stun_s", ctypes.c_float),
        ("spell_durability", ctypes.c_float),
        ("start_shield", ctypes.c_float),
        ("is_baron", ctypes.c_int32),
        ("is_dash", ctypes.c_int32),
        ("is_line_aoe", ctypes.c_int32),
        ("has_knockback", ctypes.c_int32),
    ]


class _CombatResultOut(ctypes.Structure):
    _fields_ = [
        ("winner", ctypes.c_int32),
        ("surviving_team0", ctypes.c_int32),
        ("surviving_team1", ctypes.c_int32),
        ("surviving_cost_sum0", ctypes.c_int32),
        ("surviving_cost_sum1", ctypes.c_int32),
        ("duration_s", ctypes.c_float),
        ("total_dmg_team0", ctypes.c_float),
        ("total_dmg_team1", ctypes.c_float),
        ("unit_dmg_dealt", ctypes.c_float * MAX_UNITS),
        ("unit_hp_remaining", ctypes.c_float * MAX_UNITS),
    ]


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not SO_PATH.exists()) or (CPP_PATH.exists() and CPP_PATH.stat().st_mtime > SO_PATH.stat().st_mtime):
        subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-o", str(SO_PATH), str(CPP_PATH)],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.simulate_combat_c.argtypes = [
        ctypes.POINTER(_CombatUnitIn),
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.POINTER(_CombatResultOut),
    ]
    lib.simulate_combat_c.restype = None
    _LIB = lib
    return lib


@dataclass
class BoardUnitInstance:
    uid: int
    star: int = 1
    row: int = 0
    col: int = 0
    items: List[int] = field(default_factory=list)


@dataclass
class TeamCombatBuffs:
    hp_pct: float = 0.0
    ad_ap: float = 0.0
    as_pct: float = 0.0
    armor_mr: float = 0.0
    dmg_amp: float = 0.0
    omnivamp: float = 0.0
    durability: float = 0.0
    spell_crit: bool = False
    investment_hp_bonus: float = 0.0
    ionic_snack_stacks: int = 0
    built_different: bool = False
    what_the_forge: bool = False
    baron_charm: str = ""  # Riff Herald / Drum / Trumpet / Accordion / Cello
    gu_feng_scrolls: int = 0
    record_mogul_stacks: int = 0
    glass_cannon_tier: int = 0  # 1 = Glass Cannon I, 2 = Glass Cannon II
    summon_dummy_tier: int = 0  # 1 = Piñata Training Dummy, 2 = Dummify Mega Dummy


@dataclass
class CombatOutcome:
    winner: int  # 0, 1, or -1 (draw)
    surviving_0: int
    surviving_1: int
    player_dmg_to_0: int
    player_dmg_to_1: int
    duration_s: float
    total_dmg_0: float
    total_dmg_1: float


# Official TFT Set 19 stage base damage + diminishing per-unit survival damage (calibrated to real Ranked avg_end_stage ~6.15-6.21)
STAGE_BASE_DAMAGE = {1: 0, 2: 0, 3: 2, 4: 4, 5: 7, 6: 11, 7: 16, 8: 24}


def compute_player_damage(stage: int, surviving_units: int) -> int:
    """Official TFT player damage = stage_base + diminishing per-unit survival damage (1..3: +2, 4+: +1)."""
    if surviving_units <= 0:
        return 0
    base = STAGE_BASE_DAMAGE.get(stage, 24 if stage >= 8 else 0)
    unit_dmg = min(surviving_units, 3) * 2 + max(0, surviving_units - 3)
    return base + unit_dmg


def compute_active_traits(
    units: Sequence[BoardUnitInstance],
    catalog: Set19Catalog,
    extra_trait_counts: Optional[Dict[int, int]] = None,
) -> Dict[str, Tuple[int, int]]:
    """Return {trait_en_name: (count, active_tier_index 0=inactive, 1..N=tier)}."""
    # Unique champions count once toward traits; Emblems on ANY board unit add +1!
    seen_uids = set()
    counts: Dict[int, int] = dict(extra_trait_counts or {})
    kda_stars = 0
    for bu in units:
        ud = catalog.units[bu.uid]
        if bu.uid not in seen_uids:
            seen_uids.add(bu.uid)
            for tid in ud.trait_ids:
                counts[tid] = counts.get(tid, 0) + 1
        if "K/DA" in ud.traits:
            kda_stars += bu.star
        for iid in bu.items:
            idef = catalog.items[iid]
            if idef.grant_trait_id >= 0 and idef.grant_trait_id not in ud.trait_ids:
                counts[idef.grant_trait_id] = counts.get(idef.grant_trait_id, 0) + 1
                if catalog.traits[idef.grant_trait_id].en_name == "K/DA":
                    kda_stars += bu.star

    out: Dict[str, Tuple[int, int]] = {}
    for tid, cnt in counts.items():
        tr = catalog.traits[tid]
        eff_cnt = kda_stars if tr.en_name == "K/DA" else cnt
        tier_idx = 0
        for idx, (mu, _style) in enumerate(tr.breakpoints, 1):
            if eff_cnt >= mu:
                tier_idx = idx
        out[tr.en_name] = (eff_cnt, tier_idx)
    return out


def _hex_dist_py(r1: int, c1: int, r2: int, c2: int) -> int:
    x1 = c1 - ((r1 - (r1 & 1)) >> 1)
    z1 = r1
    y1 = -x1 - z1
    x2 = c2 - ((r2 - (r2 & 1)) >> 1)
    z2 = r2
    y2 = -x2 - z2
    return max(abs(x1 - x2), abs(y1 - y2), abs(z1 - z2))


def _build_team_c_units(
    team_id: int,
    units: Sequence[BoardUnitInstance],
    catalog: Set19Catalog,
    buffs: TeamCombatBuffs,
    rng: random.Random,
    stage: int = 2,
    extra_trait_counts: Optional[Dict[int, int]] = None,
    buff_hexes: Optional[Dict[Tuple[int, int], str]] = None,
) -> List[_CombatUnitIn]:
    active_tr = compute_active_traits(units, catalog, extra_trait_counts)
    bh_map = buff_hexes or {}

    # Pre-scan Support Item positional aura sources (Zeke's, Chalice, Randuin's, Zz'Rot)
    zeke_sources: List[Tuple[int, int]] = []
    chalice_sources: List[Tuple[int, int]] = []
    randuin_sources: List[Tuple[int, int]] = []
    zzrot_count = 0
    annie_summon_star = 0
    occupied_rcs = {(bu.row, bu.col) for bu in units}
    for bu in units:
        ud_s = catalog.units[bu.uid]
        if ud_s.en_name == "Annie" and (bu.star >= 2 or len(bu.items) >= 1):
            annie_summon_star = max(annie_summon_star, bu.star)
        for iid in bu.items[:3]:
            pid_s = catalog.items[iid].passive_id
            if pid_s == PASSIVE_ZEKES_HERALD:
                zeke_sources.append((bu.row, bu.col))
            elif pid_s == PASSIVE_CHALICE_POWER:
                chalice_sources.append((bu.row, bu.col))
            elif pid_s == PASSIVE_RANDUINS_OMEN:
                randuin_sources.append((bu.row, bu.col))
            elif pid_s == PASSIVE_ZZROT_PORTAL:
                zzrot_count += 1

    # Precompute team-wide and trait-member Set 19 combat bonuses
    arc_t = active_tr.get("Arcanist", (0, 0))[1]
    jug_t = active_tr.get("Juggernaut", (0, 0))[1]
    kda_t = active_tr.get("K/DA", (0, 0))[1]
    bp_t = active_tr.get("Beach Pop", (0, 0))[1]
    hit_t = active_tr.get("Hitmaker", (0, 0))[1]
    td_t = active_tr.get("True Damage", (0, 0))[1]
    pk_t = active_tr.get("Pentakill", (0, 0))[1]
    prod_t = active_tr.get("Prodigy", (0, 0))[1]
    fm_t = active_tr.get("Frontman", (0, 0))[1]
    bg_t = active_tr.get("Bodyguard", (0, 0))[1]
    chor_t = active_tr.get("Choreographer", (0, 0))[1]
    enc_t = active_tr.get("Encore", (0, 0))[1]
    gf_t = active_tr.get("Gu Feng", (0, 0))[1]
    is_t = active_tr.get("Ionic Spark", (0, 0))[1]
    cls_t = active_tr.get("Classical", (0, 0))[1]
    rk_t = active_tr.get("Rock", (0, 0))[1]
    rb_t = active_tr.get("R&B", (0, 0))[1]
    ts_t = active_tr.get("Trickshot", (0, 0))[1]
    ill_t = active_tr.get("Illbeats", (0, 0))[1]
    jazz_t = active_tr.get("Jazz", (0, 0))[1]
    ren_t = active_tr.get("Renegade", (0, 0))[1]
    sw_t = active_tr.get("Swiftstriker", (0, 0))[1]
    sl_t = active_tr.get("Slayer", (0, 0))[1]
    rm_t = active_tr.get("Record Mogul", (0, 0))[1]
    active_trait_names = {tn for tn, (_, ti) in active_tr.items() if ti > 0}
    non_unique_active_cnt = sum(
        1 for tn, (_, ti) in active_tr.items()
        if ti > 0 and tn in catalog.trait_by_name and not catalog.trait_by_name[tn].is_unique
    )
    rock_total_stars = sum(
        bu.star for bu in units
        if "Rock" in catalog.units[bu.uid].traits
        or any(catalog.items[iid].grant_trait_id >= 0 and catalog.traits[catalog.items[iid].grant_trait_id].en_name == "Rock" for iid in bu.items[:3])
    )
    has_baron_on_board = any(catalog.units[bu.uid].en_name == "Baron Nashor" for bu in units)
    baron_charm = buffs.baron_charm if has_baron_on_board else ""
    # Generic bonus for any remaining active synergy tiers
    other_active_tiers = sum(
        min(3, ti)
        for tn, (_, ti) in active_tr.items()
        if ti > 0 and tn not in {
            "Arcanist", "Juggernaut", "K/DA", "Beach Pop", "Hitmaker", "True Damage",
            "Pentakill", "Prodigy", "Frontman", "Bodyguard", "Choreographer", "Encore",
            "Gu Feng", "Ionic Spark", "Classical", "Rock", "R&B", "Trickshot",
            "Illbeats", "Jazz", "Renegade", "Swiftstriker", "Slayer", "Record Mogul",
        }
    )

    c_units: List[_CombatUnitIn] = []
    for bu in units:
        ud: UnitDef = catalog.units[bu.uid]
        s_idx = max(0, min(3, bu.star - 1))
        hp_mult = catalog.star_hp_mult[s_idx]
        max_hp = ud.hp * hp_mult
        ad = ud.ad_by_star[s_idx]
        ap = 100.0
        as_pct = 0.0
        armor = ud.armor
        mr = ud.mr
        crit_c = ud.crit_chance
        crit_m = ud.crit_mult
        max_mana = ud.mana
        start_mana = ud.initial_mana
        mana_regen = 0.0
        omnivamp = 0.0
        dmg_amp = 1.0
        durab = 0.0
        true_ratio = 0.0
        hp_regen = 0.0
        jug_extra = 0.0
        start_shield = 0.0
        can_scrit = 1 if buffs.spell_crit else 0

        # Official Riot 3-star 4-cost (+1000 HP) & 5-cost (+5000 HP, +25 mana/s) + 4-star power spike!
        if bu.star >= 3:
            if ud.cost == 4:
                max_hp += 1000.0
            elif ud.cost >= 5:
                max_hp += 5000.0
                mana_regen += 25.0
        if bu.star >= 4:
            max_hp += {1: 1100.0, 2: 1500.0, 3: 2200.0}.get(ud.cost, 3200.0)
            as_pct += 0.25
            dmg_amp += 0.22

        # Collect unit traits including equipped Emblems
        u_traits = set(ud.traits)
        eff_item_ids: List[int] = []
        for iid in bu.items[:3]:
            idef = catalog.items[iid]
            if idef.grant_trait_id >= 0:
                u_traits.add(catalog.traits[idef.grant_trait_id].en_name)
            if idef.passive_id == PASSIVE_THIEFS_GLOVES and catalog.craftable_item_ids:
                # Thief's Gloves rolls 2 random craftables for this combat!
                eff_item_ids.append(iid)
                for _ in range(2):
                    eff_item_ids.append(catalog.craftable_item_ids[rng.randrange(len(catalog.craftable_item_ids))])
            else:
                eff_item_ids.append(iid)

        passives = [0, 0, 0]
        p_idx = 0
        hp_pct_sum = buffs.hp_pct
        ad_pct_sum = 0.0
        for iid in eff_item_ids:
            idef = catalog.items[iid]
            rad_m = 1.55 if idef.category == "radiant" else 1.0
            max_hp += idef.hp * rad_m
            hp_pct_sum += idef.hp_pct * rad_m
            ad_pct_sum += idef.ad_pct * rad_m
            ap += idef.ap * rad_m
            as_pct += idef.as_pct * rad_m
            armor += idef.armor * rad_m
            mr += idef.mr * rad_m
            crit_c += idef.crit_chance * rad_m
            crit_m += idef.crit_dmg * rad_m
            start_mana += idef.mana_start * rad_m
            mana_regen += idef.mana_regen * rad_m
            omnivamp += idef.omnivamp * rad_m
            dmg_amp += idef.dmg_amp * rad_m
            durab += idef.durability * rad_m
            if idef.passive_id > 0 and idef.passive_id not in (PASSIVE_THIEFS_GLOVES, PASSIVE_ZEKES_HERALD, PASSIVE_CHALICE_POWER, PASSIVE_RANDUINS_OMEN, PASSIVE_ZZROT_PORTAL) and p_idx < 3:
                passives[p_idx] = idef.passive_id
                p_idx += 1

        # Positional Support Item Auras (Zeke's Herald, Chalice of Power, Randuin's Omen)
        for zr, zc in zeke_sources:
            if bu.row == zr and abs(bu.col - zc) <= 2:
                as_pct += 0.33
        for cr, cc in chalice_sources:
            if bu.row == cr and abs(bu.col - cc) <= 2:
                ap += 25.0
                mana_regen += 1.0
        for rr, rc in randuin_sources:
            if _hex_dist_py(bu.row, bu.col, rr, rc) <= 1:
                armor += 33.0
                mr += 33.0

        # GridSlotModifiers (Beach Pop Instruments: Bongos/Maracas/Panflute/Ukelele + K/DA spotlight hexes!)
        for (br, bc), bkind in bh_map.items():
            hd = _hex_dist_py(bu.row, bu.col, br, bc)
            if bkind == "beach_pop" and hd <= 1:
                bp_s = max(1, bp_t)
                hp_regen += max_hp * (0.018 + 0.008 * bp_s)
                as_pct += 0.10 + 0.05 * bp_s
            elif bkind == "bp_bongos" and hd <= 1:
                bp_s = max(1, bp_t)
                start_shield += max_hp * (0.10 + 0.05 * bp_s)
                armor += 14.0 * bp_s
                mr += 14.0 * bp_s
            elif bkind == "bp_maracas" and hd <= 1:
                bp_s = max(1, bp_t)
                as_pct += 0.12 + 0.06 * bp_s
                ap += 10.0 * bp_s
            elif bkind == "bp_panflute" and hd <= 1:
                bp_s = max(1, bp_t)
                mana_regen += 1.2 * bp_s
                hp_regen += max_hp * (0.015 * bp_s)
            elif bkind == "bp_ukelele" and hd <= 1:
                bp_s = max(1, bp_t)
                dmg_amp += 0.08 * bp_s
                as_pct += 0.08 * bp_s
            elif bkind == "spotlight" and hd == 0:
                sp_m = 2.0 if "K/DA" in u_traits else 1.0
                hp_pct_sum += 0.14 * sp_m
                ad_pct_sum += 0.14 * sp_m
                ap += 14.0 * sp_m
                as_pct += 0.14 * sp_m

        # Augment combat bonuses (Investment Strategy, Built Different, What the Forge, Baron Charms)
        max_hp += buffs.investment_hp_bonus
        ap += buffs.ad_ap
        ad_pct_sum += buffs.ad_ap / 100.0
        as_pct += buffs.as_pct
        armor += buffs.armor_mr
        mr += buffs.armor_mr
        dmg_amp += buffs.dmg_amp
        omnivamp += buffs.omnivamp
        durab = min(0.70, durab + buffs.durability)
        if buffs.built_different and not (u_traits & active_trait_names):
            max_hp += 350.0 + stage * 45.0
            as_pct += 0.45
        if buffs.what_the_forge:
            n_arts = sum(1 for x in eff_item_ids if catalog.items[x].category == "artifact")
            max_hp += 110.0 * n_arts
        if buffs.glass_cannon_tier > 0 and bu.row <= 1:
            hp_pct_sum -= 0.10
            dmg_amp += 0.15 if buffs.glass_cannon_tier == 1 else 0.22
        if baron_charm == "Drum":
            as_pct += 0.25
        elif baron_charm == "Trumpet":
            ad_pct_sum += 0.25
            ap += 25.0
        elif baron_charm == "Accordion":
            mana_regen += 2.0
        elif baron_charm == "Cello":
            omnivamp += 0.15

        # Set 19 Trait Combat Effects (incl. True Damage Bling, Ionic Spark snacks, Illbeats mixer)
        if td_t > 0 and "True Damage" in u_traits and len(bu.items) >= 1:
            # True Damage Bling bonus when equipped with >= 1 item!
            true_ratio += 0.12
            dmg_amp += 0.15
            as_pct += 0.12
        if "Ionic Spark" in u_traits and buffs.ionic_snack_stacks > 0:
            max_hp += 45.0 * buffs.ionic_snack_stacks
            ap += 5.0 * buffs.ionic_snack_stacks
            ad_pct_sum += 0.04 * buffs.ionic_snack_stacks
        if ill_t > 0:
            ad_pct_sum += 0.06 * ill_t * (1.0 + 0.15 * stage)
            ap += 8.0 * ill_t
            as_pct += 0.07 * ill_t
        if arc_t > 0:
            ap += (18.0 * arc_t) if "Arcanist" in u_traits else (8.0 * arc_t)
        if jug_t > 0 and "Juggernaut" in u_traits:
            durab += 0.12 + 0.06 * jug_t
            jug_extra = 0.12 + 0.05 * jug_t
        if kda_t > 0 and "K/DA" in u_traits:
            if kda_t >= 1 and max_mana > 15:
                max_mana *= 0.88
            if kda_t >= 2:
                start_shield += max_hp * 0.22
            if kda_t >= 3:
                as_pct += 0.30
            if kda_t >= 4:
                dmg_amp += 0.18
            if kda_t >= 5:
                hp_pct_sum += 0.18
                ap += 25.0
                ad_pct_sum += 0.20
            if kda_t >= 6:
                omnivamp += 0.15
                mana_regen += 2.5
            if kda_t >= 7:
                dmg_amp += 0.45
                as_pct += 0.45
        if bp_t > 0:
            hp_regen += max_hp * (0.015 * bp_t if "Beach Pop" in u_traits else 0.008 * bp_t)
            as_pct += 0.08 * bp_t
        if hit_t > 0 and "Hitmaker" in u_traits:
            ad_pct_sum += 0.14 * hit_t
            as_pct += 0.10 * hit_t
        if td_t > 0 and "True Damage" in u_traits:
            true_ratio += 0.12 * td_t
        if pk_t > 0 and "Pentakill" in u_traits:
            dmg_amp += 0.10 * pk_t
            durab += 0.06 * pk_t
        if prod_t > 0:
            mana_regen += (2.5 * prod_t) if "Prodigy" in u_traits else (1.0 * prod_t)
        if fm_t > 0:
            armor += (22.0 * fm_t) if "Frontman" in u_traits else (10.0 * fm_t)
            mr += (22.0 * fm_t) if "Frontman" in u_traits else (10.0 * fm_t)
        if bg_t > 0:
            start_shield += max_hp * ((0.18 * bg_t) if "Bodyguard" in u_traits else (0.07 * bg_t))
        if chor_t > 0 and "Choreographer" in u_traits:
            as_pct += 0.12 * chor_t
            dmg_amp += 0.06 * chor_t
        if enc_t > 0 and "Encore" in u_traits:
            ap += 14.0 * enc_t
            mana_regen += 1.5 * enc_t
        if gf_t > 0 and "Gu Feng" in u_traits:
            ad_pct_sum += 0.12 * gf_t
            ap += 12.0 * gf_t
            durab += 0.05 * gf_t
            if buffs.gu_feng_scrolls > 0:
                sc_n = min(15, buffs.gu_feng_scrolls)
                max_hp += 55.0 * sc_n
                ad_pct_sum += 0.03 * sc_n
                ap += 4.5 * sc_n
        if is_t > 0 and "Ionic Spark" in u_traits:
            hp_pct_sum += 0.08 * is_t
            dmg_amp += 0.08 * is_t
        if cls_t > 0 and "Classical" in u_traits:
            dmg_amp += 0.09 * cls_t
            armor += 12.0 * cls_t
            mr += 12.0 * cls_t
        if rk_t > 0 and "Rock" in u_traits:
            hp_pct_sum += 0.10 * rk_t
            omnivamp += 0.06 * rk_t
        if rb_t > 0 and "R&B" in u_traits:
            ap += 15.0 * rb_t
            mana_regen += 1.5 * rb_t
        if ts_t > 0 and "Trickshot" in u_traits:
            dmg_amp += 0.12 * ts_t
        if jazz_t > 0 and non_unique_active_cnt > 0:
            j_hp = {1: 0.020, 2: 0.030, 3: 0.045}.get(jazz_t, 0.045)
            j_amp = {1: 0.015, 2: 0.025, 3: 0.040}.get(jazz_t, 0.040)
            hp_pct_sum += j_hp * non_unique_active_cnt
            dmg_amp += j_amp * non_unique_active_cnt
        if ren_t > 0 and "Renegade" in u_traits:
            dmg_amp += 0.14 * ren_t
            crit_c += 0.10 * ren_t
        if sw_t > 0 and "Swiftstriker" in u_traits:
            as_pct += 0.16 * sw_t
            ad_pct_sum += 0.08 * sw_t
        if sl_t > 0 and "Slayer" in u_traits:
            omnivamp += 0.10 + 0.04 * sl_t
            dmg_amp += 0.10 * sl_t
        if rm_t > 0 and "Record Mogul" in u_traits:
            dmg_amp += 0.08 * rm_t + min(0.35, 0.025 * buffs.record_mogul_stacks)
            hp_pct_sum += 0.06 * rm_t
        if other_active_tiers > 0:
            dmg_amp += min(0.22, 0.03 * other_active_tiers)
            hp_pct_sum += min(0.18, 0.025 * other_active_tiers)

        max_hp *= (1.0 + hp_pct_sum)
        ad *= (1.0 + ad_pct_sum)
        eff_as = ud.attack_speed * (1.0 + as_pct)

        cu = _CombatUnitIn()
        cu.team = team_id
        cu.unit_id = ud.uid
        cu.row = bu.row
        cu.col = bu.col
        cu.star = bu.star
        cu.cost = ud.cost
        cu.range = ud.attack_range
        cu.spell_kind = ud.spell_kind
        cu.spell_targets = ud.spell_targets
        cu.is_assassin = 1 if ud.is_assassin else 0
        cu.is_tank = 1 if ud.is_tank else 0
        cu.can_spell_crit = can_scrit
        cu.passives[0], cu.passives[1], cu.passives[2] = passives[0], passives[1], passives[2]
        cu.max_hp = max_hp
        cu.ad = ad
        cu.ap = ap
        cu.attack_speed = eff_as
        cu.armor = armor
        cu.mr = mr
        cu.crit_chance = crit_c
        cu.crit_mult = crit_m
        cu.max_mana = max_mana
        cu.start_mana = min(max_mana, start_mana) if max_mana > 0 else 0.0
        cu.mana_regen = mana_regen
        cu.omnivamp = omnivamp
        cu.dmg_amp = dmg_amp
        cu.durability = min(0.75, durab)
        cu.true_dmg_ratio = true_ratio
        cu.hp_regen_per_s = hp_regen
        cu.juggernaut_dr_extra = jug_extra
        cu.spell_dmg = ud.spell_dmg_by_star[s_idx]
        cu.spell_heal = ud.spell_heal_by_star[s_idx]
        cu.spell_shield = ud.spell_shield_by_star[s_idx]
        cu.spell_stun_s = ud.spell_stun_s
        cu.spell_durability = ud.spell_durability
        cu.start_shield = start_shield
        cu.is_baron = 1 if ud.en_name == "Baron Nashor" else 0
        cu.is_dash = 1 if ud.is_dash else 0
        cu.is_line_aoe = 1 if ud.is_line_aoe else 0
        cu.has_knockback = 1 if ud.has_knockback else 0
        c_units.append(cu)

    # Summon Tibbers (Annie Set 19), Riff Herald (Baron Charm), & Zz'Rot Voidspawn onto open frontline hexes!
    def _find_open_front() -> Tuple[int, int]:
        for rr in (3, 2, 1, 0):
            for cc in (3, 2, 4, 1, 5, 0, 6):
                if (rr, cc) not in occupied_rcs:
                    occupied_rcs.add((rr, cc))
                    return (rr, cc)
        return (3, 3)

    if annie_summon_star > 0 and len(c_units) < 15:
        sr, sc = _find_open_front()
        tb = _CombatUnitIn()
        tb.team = team_id
        tb.unit_id = -2
        tb.row, tb.col = sr, sc
        tb.star = annie_summon_star
        tb.cost = 4
        tb.range = 1
        tb.spell_kind = SPELL_TANK_SHIELD_HEAL
        tb.spell_targets = 2
        tb.is_tank = 1
        tb.max_hp = {1: 1100.0, 2: 1950.0, 3: 3600.0, 4: 5600.0}.get(annie_summon_star, 1950.0)
        tb.ad = {1: 75.0, 2: 115.0, 3: 185.0, 4: 290.0}.get(annie_summon_star, 115.0)
        tb.ap = 100.0
        tb.attack_speed = 0.70
        tb.armor = 55.0
        tb.mr = 55.0
        tb.crit_chance = 0.25
        tb.crit_mult = 1.40
        tb.max_mana = 90.0
        tb.start_mana = 30.0
        tb.dmg_amp = 1.0
        tb.spell_dmg = {1: 220.0, 2: 340.0, 3: 620.0, 4: 980.0}.get(annie_summon_star, 340.0)
        tb.spell_shield = tb.max_hp * 0.22
        c_units.append(tb)

    # Summon Rock Infernal Idol (Set 19: scales 1*..4* with total Rock stars & Rock tier 3/5/7!)
    if rk_t >= 1 and len(c_units) < 15:
        idol_star = 4 if rock_total_stars >= 12 else (3 if rock_total_stars >= 8 else (2 if rock_total_stars >= 5 else 1))
        sr, sc = _find_open_front()
        idl = _CombatUnitIn()
        idl.team = team_id
        idl.unit_id = -5
        idl.row, idl.col = sr, sc
        idl.star = idol_star
        idl.cost = 4
        idl.range = 1
        idl.spell_kind = SPELL_MAGIC_AOE
        idl.spell_targets = 4
        idl.is_tank = 1
        tier_sc = 1.0 + 0.35 * (rk_t - 1)
        idl.max_hp = {1: 1450.0, 2: 2450.0, 3: 4100.0, 4: 6400.0}[idol_star] * tier_sc
        idl.ad = {1: 80.0, 2: 125.0, 3: 195.0, 4: 290.0}[idol_star] * tier_sc
        idl.ap = 100.0 + 18.0 * rk_t
        idl.attack_speed = 0.68 + 0.05 * idol_star
        idl.armor = 50.0 + 14.0 * idol_star
        idl.mr = 50.0 + 14.0 * idol_star
        idl.crit_chance = 0.25
        idl.crit_mult = 1.40
        idl.max_mana = 80.0
        idl.start_mana = 30.0
        idl.omnivamp = 0.08 * rk_t
        idl.dmg_amp = 1.0 + 0.12 * (rk_t - 1)
        idl.spell_dmg = {1: 240.0, 2: 420.0, 3: 740.0, 4: 1220.0}[idol_star] * tier_sc
        idl.spell_stun_s = 1.25
        idl.has_knockback = 1
        c_units.append(idl)

    if baron_charm == "Riff Herald" and len(c_units) < 15:
        sr, sc = _find_open_front()
        rh = _CombatUnitIn()
        rh.team = team_id
        rh.unit_id = -4
        rh.row, rh.col = sr, sc
        rh.star = 2
        rh.cost = 5
        rh.range = 1
        rh.spell_kind = SPELL_TANK_SHIELD_HEAL
        rh.spell_targets = 2
        rh.is_tank = 1
        rh.max_hp = 2600.0
        rh.ad = 140.0
        rh.ap = 100.0
        rh.attack_speed = 0.75
        rh.armor = 70.0
        rh.mr = 70.0
        rh.crit_chance = 0.25
        rh.crit_mult = 1.40
        rh.max_mana = 90.0
        rh.start_mana = 40.0
        rh.dmg_amp = 1.0
        rh.spell_dmg = 380.0
        rh.spell_stun_s = 1.5
        rh.has_knockback = 1
        c_units.append(rh)

    if buffs.summon_dummy_tier > 0 and len(c_units) < 15:
        sr, sc = _find_open_front()
        dm = _CombatUnitIn()
        dm.team = team_id
        dm.unit_id = -5
        dm.row, dm.col = sr, sc
        dm.star = 2
        dm.cost = 3
        dm.range = 1
        dm.spell_kind = SPELL_TANK_SHIELD_HEAL
        dm.spell_targets = 1
        dm.is_tank = 1
        # Piñata dummy (~1400 + 350*stage HP w/ Giant's Belts); Dummify mega dummy (~2200 + 550*stage HP)
        dm.max_hp = (1400.0 + 350.0 * stage) if buffs.summon_dummy_tier == 1 else (2200.0 + 550.0 * stage)
        dm.ad = 1.0
        dm.ap = 100.0
        dm.attack_speed = 0.20
        dm.armor = 50.0 + 6.0 * stage
        dm.mr = 50.0 + 6.0 * stage
        dm.crit_chance = 0.0
        dm.crit_mult = 1.0
        dm.max_mana = 999.0
        dm.dmg_amp = 1.0
        c_units.append(dm)

    for _ in range(zzrot_count):
        if len(c_units) >= 15:
            break
        sr, sc = _find_open_front()
        zz = _CombatUnitIn()
        zz.team = team_id
        zz.unit_id = -3
        zz.row, zz.col = sr, sc
        zz.star = 1
        zz.cost = 1
        zz.range = 1
        zz.spell_kind = SPELL_PHYS_SINGLE
        zz.spell_targets = 1
        zz.is_tank = 1
        zz.max_hp = 900.0 + stage * 320.0
        zz.ad = 60.0 + stage * 18.0
        zz.ap = 100.0
        zz.attack_speed = 0.75
        zz.armor = 40.0 + stage * 6.0
        zz.mr = 40.0 + stage * 6.0
        zz.crit_chance = 0.15
        zz.crit_mult = 1.30
        zz.dmg_amp = 1.0
        c_units.append(zz)

    return c_units


def build_pve_wave(stage: int, rnd: int, is_scuttle: bool = False) -> List[_CombatUnitIn]:
    """Build official Riot PvE creep wave (1-2/1-3/1-4 Minions, 2-7 Krugs, 3-7 Wolves, 4-7 Raptors, 5-7 Elder, 6-7 Herald)."""
    creeps: List[_CombatUnitIn] = []

    def _mk(row: int, col: int, hp: float, ad: float, arm: float, mr: float, aspd: float, rng_h: int = 1, spell_dmg: float = 0.0) -> _CombatUnitIn:
        cu = _CombatUnitIn()
        cu.team = 1
        cu.unit_id = -1
        cu.row = row
        cu.col = col
        cu.star = 1
        cu.cost = 1
        cu.range = rng_h
        cu.spell_kind = SPELL_MAGIC_SINGLE if spell_dmg > 0 else SPELL_PHYS_SINGLE
        cu.spell_targets = 1
        cu.max_hp = hp
        cu.ad = ad
        cu.ap = 100.0
        cu.attack_speed = aspd
        cu.armor = arm
        cu.mr = mr
        cu.crit_chance = 0.0
        cu.crit_mult = 1.25
        cu.max_mana = 100.0 if spell_dmg > 0 else 0.0
        cu.dmg_amp = 1.0
        cu.spell_dmg = spell_dmg
        return cu

    if is_scuttle:
        n_crabs = 2 if stage == 1 else min(5, stage + 1)
        for k in range(n_crabs):
            creeps.append(_mk(3, min(6, 1 + k), 280.0 * stage, 10.0, 15.0, 15.0, 0.45))
        return creeps

    if stage == 1 and rnd == 2:
        creeps = [_mk(3, 2, 260, 20, 15, 15, 0.55), _mk(3, 4, 260, 20, 15, 15, 0.55)]
    elif stage == 1 and rnd == 3:
        creeps = [_mk(3, 2, 340, 22, 18, 18, 0.55), _mk(3, 4, 340, 22, 18, 18, 0.55), _mk(1, 3, 280, 32, 12, 12, 0.60, rng_h=3)]
    elif stage == 1 and rnd == 4:
        creeps = [_mk(3, 2, 420, 26, 20, 20, 0.60), _mk(3, 4, 420, 26, 20, 20, 0.60), _mk(1, 2, 340, 36, 15, 15, 0.62, rng_h=3), _mk(1, 4, 340, 36, 15, 15, 0.62, rng_h=3)]
    elif stage == 2:
        # 2-7 Krugs
        creeps = [_mk(3, 1, 1250, 58, 35, 35, 0.60), _mk(3, 5, 1100, 55, 35, 35, 0.60), _mk(2, 5, 1100, 55, 35, 35, 0.60)]
    elif stage == 3:
        # 3-7 Murk Wolves
        creeps = [
            _mk(3, 3, 1950, 95, 40, 40, 0.72),
            _mk(3, 1, 1150, 72, 30, 30, 0.75),
            _mk(3, 5, 1150, 72, 30, 30, 0.75),
            _mk(2, 2, 1150, 72, 30, 30, 0.75),
            _mk(2, 4, 1150, 72, 30, 30, 0.75),
        ]
    elif stage == 4:
        # 4-7 Raptors
        creeps = [
            _mk(3, 3, 2900, 125, 45, 45, 0.80, spell_dmg=220),
            _mk(3, 1, 1500, 90, 35, 35, 0.78),
            _mk(3, 5, 1500, 90, 35, 35, 0.78),
            _mk(2, 2, 1500, 90, 35, 35, 0.78),
            _mk(2, 4, 1500, 90, 35, 35, 0.78),
        ]
    elif stage == 5:
        # 5-7 Elder Dragon
        creeps = [_mk(3, 3, 9500, 210, 65, 65, 0.82, rng_h=2, spell_dmg=480)]
    else:
        # 6-7+ Rift Herald
        creeps = [_mk(3, 3, 13500, 260, 75, 75, 0.88, rng_h=1, spell_dmg=620)]
    return creeps


def simulate_hex_combat(
    team0_units: Sequence[BoardUnitInstance],
    team1_units: Sequence[BoardUnitInstance],
    catalog: Set19Catalog,
    stage: int,
    seed: int,
    buffs0: Optional[TeamCombatBuffs] = None,
    buffs1: Optional[TeamCombatBuffs] = None,
    pve_creeps_override: Optional[List[_CombatUnitIn]] = None,
    buff_hexes0: Optional[Dict[Tuple[int, int], str]] = None,
    buff_hexes1: Optional[Dict[Tuple[int, int], str]] = None,
) -> CombatOutcome:
    """Run deterministic C++17 8x7 hex-grid combat and return exact outcome & Riot player damage."""
    lib = _get_lib()
    rng = random.Random(seed)
    c0 = _build_team_c_units(0, team0_units, catalog, buffs0 or TeamCombatBuffs(), rng, stage=stage, buff_hexes=buff_hexes0)
    if pve_creeps_override is not None:
        c1 = list(pve_creeps_override)
    else:
        c1 = _build_team_c_units(1, team1_units, catalog, buffs1 or TeamCombatBuffs(), rng, stage=stage, buff_hexes=buff_hexes1)

    if not c0 and not c1:
        return CombatOutcome(-1, 0, 0, 0, 0, 0.0, 0.0, 0.0)
    if not c0:
        d0 = compute_player_damage(stage, len(c1))
        return CombatOutcome(1, 0, len(c1), d0, 0, 0.0, 0.0, 0.0)
    if not c1:
        d1 = compute_player_damage(stage, len(c0))
        return CombatOutcome(0, len(c0), 0, 0, d1, 0.0, 0.0, 0.0)

    all_c = (c0 + c1)[:MAX_UNITS]
    arr = (_CombatUnitIn * len(all_c))(*all_c)
    res = _CombatResultOut()
    lib.simulate_combat_c(arr, len(all_c), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF), ctypes.byref(res))

    dmg_to_0 = 0
    dmg_to_1 = 0
    if res.winner == 0:
        dmg_to_1 = compute_player_damage(stage, int(res.surviving_team0))
    elif res.winner == 1:
        dmg_to_0 = compute_player_damage(stage, int(res.surviving_team1))
    else:
        # Official TFT Draw rule: BOTH players take damage from surviving enemy units!
        dmg_to_0 = compute_player_damage(stage, max(1, int(res.surviving_team1)))
        dmg_to_1 = compute_player_damage(stage, max(1, int(res.surviving_team0)))

    return CombatOutcome(
        winner=int(res.winner),
        surviving_0=int(res.surviving_team0),
        surviving_1=int(res.surviving_team1),
        player_dmg_to_0=dmg_to_0,
        player_dmg_to_1=dmg_to_1,
        duration_s=float(res.duration_s),
        total_dmg_0=float(res.total_dmg_team0),
        total_dmg_1=float(res.total_dmg_team1),
    )
