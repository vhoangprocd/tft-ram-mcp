#!/usr/bin/env python3
"""
sim/catalog.py — Complete data-driven Riot Set 19 Catalog for the Full-Fidelity Simulator.

Loads 100% real Set 19 data directly from:
  - data/set19_en_us.json              (126 units + ability attributeValues/Calcs, 50 traits, 372 augments)
  - data/items_clean.json              (176 items, recipes, statLines, tags, categories)
  - data/traits_clean.json             (50 traits + resolved descriptions)
  - data/augments_clean.json           (369 augments + rarities/rounds)
  - data/metatft/latest_TFTSet19_tables.json (official Riot curve tables: shopOdds, expPerLevel,
                                        shopPool, unitCost, starMultipliers, threeStarBonuses,
                                        passiveIncome, win/loss streaks, overtimeStats, stages,
                                        augmentTierDistribution, encounterPool, matchup scores)
  - strategy_set19.json                (meta comps, augment scores, encounter rules)
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SIM_DIR = Path(__file__).resolve().parent
TFT_DIR = SIM_DIR.parent
DATA_DIR = TFT_DIR / "data"
TABLES_PATH = DATA_DIR / "metatft" / "latest_TFTSet19_tables.json"
EN_JSON_PATH = DATA_DIR / "set19_en_us.json"
ITEMS_CLEAN_PATH = DATA_DIR / "items_clean.json"
TRAITS_CLEAN_PATH = DATA_DIR / "traits_clean.json"
AUGS_CLEAN_PATH = DATA_DIR / "augments_clean.json"
STRAT_PATH = TFT_DIR / "strategy_set19.json"

# Standard 8 base components + 2 emblem components
BASE_COMPONENTS = (
    "B.F. Sword",
    "Recurve Bow",
    "Needlessly Large Rod",
    "Tear Of The Goddess",
    "Chain Vest",
    "Negatron Cloak",
    "Giant's Belt",
    "Sparring Gloves",
)
SPECIAL_COMPONENTS = ("Spatula", "Frying Pan")

# Spell archetype flags for C++ combat kernel
SPELL_MAGIC_SINGLE = 0
SPELL_MAGIC_AOE = 1
SPELL_PHYS_SINGLE = 2
SPELL_PHYS_AOE = 3
SPELL_TANK_SHIELD_HEAL = 4
SPELL_SUPPORT_HEAL_BUFF = 5
SPELL_ASSASSIN_BURST = 6


@dataclass(frozen=True)
class UnitDef:
    uid: int
    api_name: str
    en_name: str
    cost: int
    shop_unit: bool
    team_slots: int
    hp: float
    armor: float
    mr: float
    ad_by_star: Tuple[float, float, float, float]
    attack_speed: float
    crit_chance: float
    crit_mult: float
    mana: float
    initial_mana: float
    attack_range: int
    traits: Tuple[str, ...]
    trait_ids: Tuple[int, ...]
    role: str
    is_tank: bool
    is_melee: bool
    is_caster: bool
    is_assassin: bool
    spell_kind: int
    spell_dmg_by_star: Tuple[float, float, float, float]
    spell_heal_by_star: Tuple[float, float, float, float]
    spell_shield_by_star: Tuple[float, float, float, float]
    spell_targets: int
    spell_stun_s: float
    spell_durability: float
    is_dash: bool = False
    is_line_aoe: bool = False
    has_knockback: bool = False


@dataclass(frozen=True)
class ItemDef:
    iid: int
    api_name: str
    en_name: str
    category: str  # component, craftable, emblem, artifact, radiant, support, consumable
    unique: bool
    components: Tuple[str, ...]
    # Parsed numeric stats
    hp: float = 0.0
    hp_pct: float = 0.0
    ad_pct: float = 0.0
    ap: float = 0.0
    as_pct: float = 0.0
    armor: float = 0.0
    mr: float = 0.0
    crit_chance: float = 0.0
    crit_dmg: float = 0.0
    mana_start: float = 0.0
    mana_regen: float = 0.0
    omnivamp: float = 0.0
    dmg_amp: float = 0.0
    durability: float = 0.0
    grant_trait_id: int = -1
    passive_id: int = 0


@dataclass(frozen=True)
class TraitDef:
    tid: int
    api_name: str
    en_name: str
    is_unique: bool
    breakpoints: Tuple[Tuple[int, int], ...]  # ((min_units, style), ...)


@dataclass(frozen=True)
class AugmentDef:
    aid: int
    api_name: str
    en_name: str
    tier: str  # Silver, Gold, Prismatic
    rounds: Tuple[str, ...]
    score: float
    # Parsed mechanical effects
    gold_grant: int = 0
    gold_per_round: int = 0
    xp_grant: int = 0
    xp_per_round: int = 0
    free_rerolls: int = 0
    rerolls_per_round: int = 0
    components_grant: int = 0
    completed_grant: int = 0
    artifact_grant: int = 0
    radiant_grant: int = 0
    random_emblems_grant: int = 0
    random_reward_tier: int = 0  # 1=Silver (Slightly Magic Roll/Cheat Code/Bonus Gifts), 2=Gold (Magic Roll/Cheat Code II), 3=Prismatic (Call To Chaos/Expected Unexpectedness)
    summon_dummy_tier: int = 0   # 1=Piñata dummy (+gold/rd), 2=Dummify mega-scaling dummy
    next_augment_tier_up: bool = False
    team_size_bonus: int = 0
    interest_cap_bonus: int = 0
    combat_hp_pct: float = 0.0
    combat_ad_ap: float = 0.0
    combat_as_pct: float = 0.0
    combat_armor_mr: float = 0.0
    combat_dmg_amp: float = 0.0
    combat_omnivamp: float = 0.0
    combat_durability: float = 0.0
    spell_crit: bool = False
    trait_emblem: str = ""
    specific_item_grants: Tuple[str, ...] = ()
    named_unit_grants: Tuple[str, ...] = ()
    unit_cost_grants: Tuple[Tuple[int, int], ...] = ()
    is_fallback_stub: bool = False
    is_pandora_items: bool = False
    is_pandora_bench: bool = False
    is_slammin: bool = False
    is_recombobulator: bool = False
    is_golden_egg: bool = False
    is_investment_strategy: bool = False
    spoils_tier: int = 0
    is_built_different: bool = False
    is_march_of_progress: bool = False
    is_cruel_pact: bool = False
    is_cursed_crown: bool = False
    is_prismatic_ticket: bool = False
    is_salvage_bin: bool = False
    is_what_the_forge: bool = False
    is_clear_mind: bool = False
    is_cluttered_mind: bool = False
    is_patient_study: bool = False
    is_birthday_present: bool = False
    pandora_tier: int = 0
    is_calculated_loss: bool = False
    is_fourcing: bool = False
    is_unearthed_treasure: bool = False
    glass_cannon_tier: int = 0
    is_missed_connections: bool = False
    is_high_rolling: bool = False


# Item passive IDs shared between Python catalog and C++ combat_core.cpp
PASSIVE_NONE = 0
PASSIVE_SHOJIN = 1          # +5 mana per auto
PASSIVE_BLUE_BUFF = 2       # -10 max mana + mana on takedown
PASSIVE_GUINSOO = 3         # +7% stacking AS/sec
PASSIVE_ARCHANGEL = 4       # +20 AP every 5s
PASSIVE_JEWELED_GAUNTLET = 5  # spell crit
PASSIVE_INFINITY_EDGE = 6   # spell crit
PASSIVE_GARGOYLE = 7        # +10 Armor/MR per enemy targeting holder
PASSIVE_WARMOG = 8          # +18% max HP
PASSIVE_SUNFIRE = 9         # 1% maxHP/s burn + 33% wound aura (2 hex)
PASSIVE_MORELLO = 10        # spell burn 1% maxHP/s + 33% wound
PASSIVE_RED_BUFF = 11       # auto burn + 33% wound + dmg amp
PASSIVE_VOID_STAFF = 12     # 30% MR shred on hit/cast
PASSIVE_LAST_WHISPER = 13   # 30% Armor sunder on phys dmg
PASSIVE_EVENSHROUD = 14     # 30% Armor sunder 2-hex aura + early resists
PASSIVE_IONIC_SPARK = 15    # 30% MR shred 2-hex aura + zap on cast
PASSIVE_BLOODTHIRSTER = 16  # 25% maxHP shield @ 40% HP
PASSIVE_EDGE_OF_NIGHT = 17  # untargetable 1.5s + cleanse @ 60% HP + AS
PASSIVE_TITANS_RESOLVE = 18 # +2% AD/AP per hit/taken up to 25 stacks + 20 resists at max
PASSIVE_NASHORS_TOOTH = 19  # +40% AS for 5s after cast
PASSIVE_HEXTECH_GUNBLADE = 20  # heal lowest HP ally
PASSIVE_DRAGONS_CLAW = 21   # 2.5% maxHP heal every 2s + 9% maxHP
PASSIVE_BRAMBLE_VEST = 22   # -25% crit dmg taken + AoE thorn every 2s
PASSIVE_PROTECTORS_VOW = 23 # 25% maxHP shield + 20 resists @ 40% HP
PASSIVE_STEADFAST_HEART = 24  # 15% Durability above 50% HP, 8% below
PASSIVE_CROWNGUARD = 25     # 25% maxHP shield 8s -> +25 AP
PASSIVE_ADAPTIVE_HELM = 26  # front: +40 Armor/MR; back: +15 AP + mana/3s
PASSIVE_QUICKSILVER = 27    # CC immune 15s + 3% AS/2s
PASSIVE_GIANT_SLAYER = 28   # +20% dmg amp vs >1750 maxHP
PASSIVE_STERAKS_GAGE = 29   # @60% HP gain +25% maxHP & +35% AD
PASSIVE_KRAKENS_FURY = 30   # +4% stacking AD per auto
PASSIVE_SPIRIT_VISAGE = 31  # 2.5% missing HP/s + 10% Durability
PASSIVE_THIEFS_GLOVES = 32  # rolls 2 random craftables at combat start
PASSIVE_TACTICIANS = 33     # +1 team size (passive)
PASSIVE_GUARD_BREAKER = 34  # +15% dmg amp after hitting shield
PASSIVE_HAND_OF_JUSTICE = 35  # +15 AD/AP + 12% omnivamp (doubled randomly)
# Artifacts (40..49) & Support Positional Auras (50..53)
PASSIVE_MANAZANE = 40          # +120 mana over 5s after 1st cast
PASSIVE_ZHONYAS = 41           # 2.5s invulnerable stasis @ 40% HP + cleanse
PASSIVE_FISHBONES = 42         # doubles attack range + random target attacks
PASSIVE_SNIPERS_FOCUS = 43     # +1 range + 9% dmg amp per hex distance
PASSIVE_HULLCRUSHER = 44       # +600 HP & +40 Armor/MR if no adjacent ally at start
PASSIVE_DEATHS_DEFIANCE = 45   # 50% dmg reduced/delayed + 25% omnivamp
PASSIVE_TRINITY_FORCE = 46     # +33% AD/AP/AS, +330 HP, +33 Armor/MR
PASSIVE_WITS_END = 47          # bonus magic dmg on hit + 35% magic heal
PASSIVE_LICH_BANE = 48         # bonus magic dmg on auto after cast
PASSIVE_MOGULS_MAIL = 49       # stacking Armor/MR/HP on damage taken
PASSIVE_ZEKES_HERALD = 50      # +33% AS to same-row allies within 2 hexes
PASSIVE_CHALICE_POWER = 51     # +25 AP & +1 mana/s to same-row allies within 2 hexes
PASSIVE_RANDUINS_OMEN = 52     # +33 Armor/MR to adjacent allies within 1 hex
PASSIVE_ZZROT_PORTAL = 53      # summons Voidspawn frontline tank at combat start
PASSIVE_ZEPHYR = 54            # banishes mirrored enemy for 5s at combat start
PASSIVE_SHROUD = 55            # mana reaves (+30% max mana) enemy column at combat start

ITEM_PASSIVE_BY_NAME: Dict[str, int] = {
    "spear of shojin": PASSIVE_SHOJIN,
    "blue buff": PASSIVE_BLUE_BUFF,
    "guinsoo's rageblade": PASSIVE_GUINSOO,
    "archangel's staff": PASSIVE_ARCHANGEL,
    "jeweled gauntlet": PASSIVE_JEWELED_GAUNTLET,
    "infinity edge": PASSIVE_INFINITY_EDGE,
    "gargoyle stoneplate": PASSIVE_GARGOYLE,
    "warmog's armor": PASSIVE_WARMOG,
    "sunfire cape": PASSIVE_SUNFIRE,
    "morellonomicon": PASSIVE_MORELLO,
    "red buff": PASSIVE_RED_BUFF,
    "void staff": PASSIVE_VOID_STAFF,
    "last whisper": PASSIVE_LAST_WHISPER,
    "evenshroud": PASSIVE_EVENSHROUD,
    "ionic spark": PASSIVE_IONIC_SPARK,
    "bloodthirster": PASSIVE_BLOODTHIRSTER,
    "edge of night": PASSIVE_EDGE_OF_NIGHT,
    "titan's resolve": PASSIVE_TITANS_RESOLVE,
    "nashor's tooth": PASSIVE_NASHORS_TOOTH,
    "hextech gunblade": PASSIVE_HEXTECH_GUNBLADE,
    "dragon's claw": PASSIVE_DRAGONS_CLAW,
    "bramble vest": PASSIVE_BRAMBLE_VEST,
    "protector's vow": PASSIVE_PROTECTORS_VOW,
    "steadfast heart": PASSIVE_STEADFAST_HEART,
    "crownguard": PASSIVE_CROWNGUARD,
    "adaptive helm": PASSIVE_ADAPTIVE_HELM,
    "quicksilver": PASSIVE_QUICKSILVER,
    "giant slayer": PASSIVE_GIANT_SLAYER,
    "sterak's gage": PASSIVE_STERAKS_GAGE,
    "kraken's fury": PASSIVE_KRAKENS_FURY,
    "spirit visage": PASSIVE_SPIRIT_VISAGE,
    "redemption": PASSIVE_SPIRIT_VISAGE,
    "thief's gloves": PASSIVE_THIEFS_GLOVES,
    "tactician's cape": PASSIVE_TACTICIANS,
    "tacticians crown": PASSIVE_TACTICIANS,
    "tacticians shield": PASSIVE_TACTICIANS,
    "guardbreaker": PASSIVE_GUARD_BREAKER,
    "striker's flail": PASSIVE_GUARD_BREAKER,
    "hand of justice": PASSIVE_HAND_OF_JUSTICE,
    "manazane": PASSIVE_MANAZANE,
    "zhonya's paradox": PASSIVE_ZHONYAS,
    "fishbones": PASSIVE_FISHBONES,
    "sniper's focus": PASSIVE_SNIPERS_FOCUS,
    "hullcrusher": PASSIVE_HULLCRUSHER,
    "death's defiance": PASSIVE_DEATHS_DEFIANCE,
    "trinity force": PASSIVE_TRINITY_FORCE,
    "wit's end": PASSIVE_WITS_END,
    "lich bane": PASSIVE_LICH_BANE,
    "mogul's mail": PASSIVE_MOGULS_MAIL,
    "zeke's herald": PASSIVE_ZEKES_HERALD,
    "chalice of power": PASSIVE_CHALICE_POWER,
    "randuin's omen": PASSIVE_RANDUINS_OMEN,
    "zz'rot portal": PASSIVE_ZZROT_PORTAL,
    "zephyr": PASSIVE_ZEPHYR,
    "shroud of stillness": PASSIVE_SHROUD,
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", (s or "").lower())


def _parse_stat_line(stat_line: str) -> Dict[str, float]:
    """Parse Riot resolved statLine strings like '18% AD 18% AP 1 ManaRegen' or '550 Health'."""
    out: Dict[str, float] = {}
    if not stat_line:
        return out
    patterns = [
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*(?:Max\s*)?Health", "hp_pct"),
        (r"([+-]?\d+(?:\.\d+)?)\s*Health", "hp"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*AD", "ad_pct"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*AP", "ap"),
        (r"([+-]?\d+(?:\.\d+)?)\s*AP\b", "ap"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*AS", "as_pct"),
        (r"([+-]?\d+(?:\.\d+)?)\s*Armor", "armor"),
        (r"([+-]?\d+(?:\.\d+)?)\s*MR\b", "mr"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*CritChance", "crit_chance"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*CritDamage", "crit_dmg"),
        (r"([+-]?\d+(?:\.\d+)?)\s*ManaRegen", "mana_regen"),
        (r"([+-]?\d+(?:\.\d+)?)\s*Mana\b", "mana_start"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*Omnivamp", "omnivamp"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*DamageAmp", "dmg_amp"),
        (r"([+-]?\d+(?:\.\d+)?)\s*%\s*Durability", "durability"),
    ]
    for pat, key in patterns:
        m = re.search(pat, stat_line, re.I)
        if m:
            val = float(m.group(1))
            if key in ("hp_pct", "ad_pct", "as_pct", "crit_chance", "crit_dmg", "omnivamp", "dmg_amp", "durability"):
                out[key] = out.get(key, 0.0) + (val / 100.0)
            else:
                out[key] = out.get(key, 0.0) + val
    return out


class Set19Catalog:
    """Complete immutable data catalog for the full-fidelity Set 19 simulator."""

    def __init__(self) -> None:
        self.tables = json.loads(TABLES_PATH.read_text(encoding="utf-8"))
        self.en_data = json.loads(EN_JSON_PATH.read_text(encoding="utf-8"))
        self.items_clean = json.loads(ITEMS_CLEAN_PATH.read_text(encoding="utf-8"))
        self.augs_clean = json.loads(AUGS_CLEAN_PATH.read_text(encoding="utf-8"))
        self.strategy = json.loads(STRAT_PATH.read_text(encoding="utf-8"))

        # 1. Official Riot curve tables
        self.xp_table: Dict[int, int] = self._load_xp_table()
        self.shop_odds: Dict[int, Tuple[float, float, float, float, float]] = self._load_shop_odds()
        self.pool_copies: Dict[int, int] = {
            int(k): int(v) for k, v in (self.tables.get("shopPool", {}).get("copiesByCost") or {1: 30, 2: 25, 3: 18, 4: 10, 5: 9}).items()
        }
        self.pool_copies.setdefault(7, 9)
        self.sell_values: Dict[int, Tuple[int, int, int, int]] = self._load_sell_values()
        self.star_hp_mult: Tuple[float, float, float, float] = self._load_star_hp_mult()
        self.passive_income: List[Tuple[int, int]] = [
            (int(r), int(g)) for r, g in (self.tables.get("passiveIncome", {}).get("IncomeBasedOnRoundIndex") or [[0, 0], [2, 2], [4, 3], [5, 4], [6, 5]])
        ]
        self.win_streak_gold: List[Tuple[int, int]] = [
            (int(c), int(g)) for c, g in (self.tables.get("winStreakIncome", {}).get("WinStreakCount") or [[1, 0], [2, 1], [4, 1], [5, 2], [6, 3]])
        ]
        self.loss_streak_gold: List[Tuple[int, int]] = [
            (int(c), int(g)) for c, g in (self.tables.get("lossStreakIncome", {}).get("LossStreakCount") or [[1, 0], [2, 1], [4, 1], [5, 2], [6, 3]])
        ]
        # Official Riot Set 19 stage schedule: list of (stage_num, round_num, round_type)
        self.stage_schedule: List[Tuple[int, int, str]] = self._load_stage_schedule()
        self.augment_tier_dist: List[Tuple[Tuple[str, str, str], float]] = [
            (tuple(row["tiers"]), float(row["chance"]))
            for row in (self.tables.get("augmentTierDistribution", {}).get("rows") or [])
            if len(row.get("tiers") or []) == 3
        ]
        self.encounters: Dict[str, Dict[str, Any]] = dict(self.strategy.get("encounters") or {})
        self.encounter_pool_ids: List[str] = list((self.tables.get("encounterPool", {}).get("entries") or {}).keys())

        # 2. Traits
        self.traits: List[TraitDef] = []
        self.trait_by_name: Dict[str, TraitDef] = {}
        self.trait_by_norm: Dict[str, TraitDef] = {}
        self._load_traits()

        # 3. Units (all 94 shop units + non-shop summons/unlockables)
        self.units: List[UnitDef] = []
        self.unit_by_name: Dict[str, UnitDef] = {}
        self.unit_by_api: Dict[str, UnitDef] = {}
        self.shop_units_by_cost: Dict[int, List[UnitDef]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        self._load_units()

        # 4. Items & exact recipes
        self.items: List[ItemDef] = []
        self.item_by_name: Dict[str, ItemDef] = {}
        self.item_by_norm: Dict[str, ItemDef] = {}
        self.item_by_api: Dict[str, ItemDef] = {}
        self.recipes: Dict[Tuple[int, int], int] = {}  # sorted (comp_iid1, comp_iid2) -> result_iid
        self.base_component_ids: List[int] = []
        self.craftable_item_ids: List[int] = []
        self.emblem_item_ids: List[int] = []
        self.artifact_item_ids: List[int] = []
        self.radiant_item_ids: List[int] = []
        self._load_items()

        # 5. Augments
        self.augments: List[AugmentDef] = []
        self.augment_by_name: Dict[str, AugmentDef] = {}
        self.augments_by_tier: Dict[str, List[AugmentDef]] = {"Silver": [], "Gold": [], "Prismatic": []}
        self._load_augments()

        # 6. Strategy comps for heuristic / self-play bot opponents
        self.comps: List[Dict[str, Any]] = list(self.strategy.get("comps") or [])

    def _load_xp_table(self) -> Dict[int, int]:
        xp = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 84, 10: 0}
        ep = (self.tables.get("expPerLevel") or {}).get("ExpBreakpoints") or []
        for lv, val in ep:
            lv_i = int(lv)
            if 1 <= lv_i <= 10 and int(val) > 0:
                xp[lv_i] = int(val)
        xp[10] = 0
        return xp

    def _load_shop_odds(self) -> Dict[int, Tuple[float, float, float, float, float]]:
        odds = {
            1: (1.00, 0.00, 0.00, 0.00, 0.00),
            2: (1.00, 0.00, 0.00, 0.00, 0.00),
            3: (0.75, 0.25, 0.00, 0.00, 0.00),
            4: (0.55, 0.30, 0.15, 0.00, 0.00),
            5: (0.45, 0.33, 0.20, 0.02, 0.00),
            6: (0.30, 0.40, 0.25, 0.05, 0.00),
            7: (0.16, 0.30, 0.43, 0.10, 0.01),
            8: (0.15, 0.20, 0.32, 0.30, 0.03),
            9: (0.10, 0.17, 0.25, 0.33, 0.15),
            10: (0.05, 0.10, 0.20, 0.40, 0.25),
        }
        so = self.tables.get("shopOdds") or {}
        if so:
            keys = ("OneCostOdds", "TwoCostOdds", "ThreeCostOdds", "FourCostOdds", "FiveCostOdds")
            by_c = {}
            for ci, k in enumerate(keys, 1):
                pts = {int(lv): float(v) for lv, v in (so.get(k) or [])}
                cur = 0.0
                d = {}
                for lv in range(1, 11):
                    if lv in pts:
                        cur = pts[lv]
                    d[lv] = cur
                by_c[ci] = d
            for lv in range(1, 11):
                vec = [by_c[c][lv] for c in (1, 2, 3, 4, 5)]
                s = sum(vec)
                if s > 0:
                    odds[lv] = tuple(v / s for v in vec)
        return odds

    def _load_sell_values(self) -> Dict[int, Tuple[int, int, int, int]]:
        default = {
            1: (1, 3, 9, 27),
            2: (2, 5, 17, 53),
            3: (3, 8, 26, 80),
            4: (4, 11, 35, 107),
            5: (5, 14, 44, 134),
            7: (7, 20, 62, 188),
        }
        uc = self.tables.get("unitCost") or {}
        name_map = {"OneCost": 1, "TwoCost": 2, "ThreeCost": 3, "FourCost": 4, "FiveCost": 5, "SevenCost": 7}
        for k, cost_i in name_map.items():
            rows = uc.get(k)
            if rows and len(rows) >= 3:
                vals = [int(v) for _, v in rows[:4]]
                while len(vals) < 4:
                    vals.append(vals[-1] * 3)
                default[cost_i] = tuple(vals[:4])  # type: ignore[assignment]
        return default

    def _load_star_hp_mult(self) -> Tuple[float, float, float, float]:
        rows = (self.tables.get("starMultipliers") or {}).get("Health") or [[1, 1.0], [2, 1.8], [3, 3.24], [4, 4.68]]
        vals = [float(v) for _, v in rows[:4]]
        while len(vals) < 4:
            vals.append(vals[-1] * 1.6)
        return (vals[0], vals[1], vals[2], vals[3])

    def _load_stage_schedule(self) -> List[Tuple[int, int, str]]:
        sched: List[Tuple[int, int, str]] = []
        for st_rec in (self.tables.get("stages") or []):
            sn = int(st_rec.get("stage") or 0)
            if sn <= 0:
                continue
            for r_rec in (st_rec.get("rounds") or []):
                rn = int(r_rec.get("round") or 0)
                rtype = str(r_rec.get("type") or "combat")
                if rn > 0:
                    sched.append((sn, rn, rtype))
        if not sched:
            sched = [(1, 1, "encounter"), (1, 2, "intro1"), (1, 3, "intro2"), (1, 4, "intro3")]
            for sn in range(2, 9):
                for rn in range(1, 8):
                    rt = "carousel" if rn == 4 else ("pve" if rn == 7 else ("augment" if (sn, rn) in ((2, 1), (3, 2), (4, 2)) else "combat"))
                    sched.append((sn, rn, rt))
        return sched

    def _load_traits(self) -> None:
        for tr in self.en_data.get("traits") or []:
            nm = (tr.get("name") or "").strip()
            if not nm or nm in self.trait_by_name:
                continue
            bps = []
            for ef in (tr.get("effects") or []):
                mu = int(ef.get("minUnits") or 0)
                st = int(ef.get("style") or 1)
                if mu > 0:
                    bps.append((mu, st))
            bps.sort(key=lambda x: x[0])
            if not bps:
                bps = [(2, 1), (4, 3), (6, 4)]
            is_uniq = len(bps) == 1 and bps[0][0] == 1 and bps[0][1] >= 4
            td = TraitDef(
                tid=len(self.traits),
                api_name=str(tr.get("apiName") or ""),
                en_name=nm,
                is_unique=is_uniq,
                breakpoints=tuple(bps),
            )
            self.traits.append(td)
            self.trait_by_name[nm] = td
            self.trait_by_norm[_norm(nm)] = td

    def _load_units(self) -> None:
        # Prefer shopUnit=True if duplicate names exist
        raw_units = sorted(
            self.en_data.get("units") or [],
            key=lambda u: (0 if u.get("shopUnit") else 1, int(u.get("cost") or 99), str(u.get("name") or "")),
        )
        for u in raw_units:
            nm = (u.get("name") or "").strip()
            st = u.get("stats") or {}
            if not nm or not st or not st.get("hp") or nm in self.unit_by_name:
                continue
            cost = int(u.get("cost") or 1)
            shop_u = bool(u.get("shopUnit"))
            if not shop_u and cost <= 0:
                continue
            hp = float(st.get("hp") or 650.0)
            armor = float(st.get("armor") or 30.0)
            mr = float(st.get("magicResist") or 30.0)
            dmg = float(st.get("damage") or 50.0)
            dbs = [float(x) for x in (st.get("damageByStar") or [dmg, dmg * 1.5, dmg * 2.25, dmg * 3.0]) if x is not None]
            while len(dbs) < 4:
                dbs.append(dbs[-1] * 1.5 if dbs else 50.0)
            atk_spd = max(0.35, float(st.get("attackSpeed") or 0.70))
            crit_c = float(st.get("critChance") or 0.25)
            crit_m = float(st.get("critMultiplier") or 1.40)
            mana = max(0.0, float(st.get("mana") or 70.0))
            init_mana = max(0.0, float(st.get("initialMana") or 0.0))
            rng = max(1, int(st.get("range") or 1))
            rtags = set(u.get("roleTags") or [])
            role = str(u.get("role") or "")
            is_tank = ("Role.Tank" in rtags) or ("Tank" in role) or (rng == 1 and armor >= 48 and "Assassin" not in role)
            is_melee = (rng <= 2) or is_tank
            is_caster = ("Role.Caster" in rtags) or ("Magic" in role)
            is_assassin = ("Role.Assassin" in rtags) or ("Assassin" in role)
            trs = tuple(str(t) for t in (u.get("traits") or []) if t in self.trait_by_name)
            tids = tuple(self.trait_by_name[t].tid for t in trs)
            team_slots = 2 if ("One Monster Band" in trs or nm == "Baron Nashor") else 1

            # Extract real Riot ability values by star level!
            ab = u.get("ability") or {}
            ab_desc = str(ab.get("desc") or "").lower()
            av = ab.get("attributeValues") or {}

            def _extract_attr(prefixes: Tuple[str, ...]) -> Tuple[float, float, float, float]:
                best = [0.0, 0.0, 0.0, 0.0]
                for k, vals in av.items():
                    if any(p in k for p in prefixes) and isinstance(vals, list) and vals:
                        v = [float(x or 0.0) for x in vals[:4]]
                        while len(v) < 4:
                            v.append(v[-1] * 1.5 if v else 0.0)
                        if v[0] > best[0] or (v[0] == best[0] and v[1] > best[1]):
                            best = v
                return (best[0], best[1], best[2], best[3])

            mag_v = _extract_attr(("MagicDamage",))
            phys_v = _extract_attr(("PhysicalDamage", "AttackDamage"))
            true_v = _extract_attr(("TrueDamage",))
            heal_v = _extract_attr(("HealthCalc", "Heal"))
            shld_v = _extract_attr(("ShieldCalc", "Shield"))
            dura_v = _extract_attr(("Durability",))

            # Normalize multi-hit spells (e.g. Mel 19/29 per missile x 6 missiles, Ahri foxfires, Xayah feathers)
            is_multi = any(w in ab_desc for w in ("missile", "feather", "fox-fire", "bolt", "wave", "volley", "barrage", "split between", "each deal", "per second"))
            is_aoe = any(w in ab_desc for w in ("all enemies", "within", "hexes", "cone", "line", "nearby enemies", "closest enemies", "radius", "area"))
            n_tgts = 3 if ("all enemies" in ab_desc or "closest enemies" in ab_desc) else (2 if is_aoe else 1)

            dmg_base = mag_v if mag_v[0] >= phys_v[0] else phys_v
            if true_v[0] > dmg_base[0]:
                dmg_base = true_v
            if is_multi and dmg_base[0] > 0 and dmg_base[0] < 95.0:
                # Multi-projectile spell: scale per-projectile damage to realistic total cast impact
                mult = 5.5 if ("missile" in ab_desc or "feather" in ab_desc) else 4.0
                dmg_base = tuple(x * mult for x in dmg_base)  # type: ignore[assignment]
            if dmg_base[0] <= 1.0 and not is_tank:
                # Fallback calibrated to cost tier when Riot calc is formula-only
                c_base = {1: 185.0, 2: 245.0, 3: 325.0, 4: 440.0, 5: 620.0, 7: 820.0}.get(cost, 240.0)
                dmg_base = (c_base, c_base * 1.52, c_base * 2.45, c_base * 3.6)

            if is_tank and (shld_v[0] > 50 or heal_v[0] > 50 or "shield" in ab_desc or "heal" in ab_desc or "durability" in ab_desc):
                skind = SPELL_TANK_SHIELD_HEAL
                if shld_v[0] < 50 and heal_v[0] < 50:
                    s0 = hp * 0.36
                    shld_v = (s0, s0 * 1.45, s0 * 2.20, s0 * 3.1)
            elif is_assassin:
                skind = SPELL_ASSASSIN_BURST
            elif phys_v[0] > mag_v[0] and not is_caster:
                skind = SPELL_PHYS_AOE if is_aoe else SPELL_PHYS_SINGLE
            elif ("heal" in ab_desc and "ally" in ab_desc) and dmg_base[0] < 180.0:
                skind = SPELL_SUPPORT_HEAL_BUFF
                if heal_v[0] < 50:
                    h0 = 220.0 + cost * 60.0
                    heal_v = (h0, h0 * 1.5, h0 * 2.4, h0 * 3.5)
            else:
                skind = SPELL_MAGIC_AOE if is_aoe else SPELL_MAGIC_SINGLE

            stun_s = 1.5 if ("stun" in ab_desc or "knock up" in ab_desc or "airborne" in ab_desc) else 0.0
            durab = max(0.0, min(0.55, (dura_v[0] - 1.0) if dura_v[0] > 1.0 else (dura_v[0] if 0.05 <= dura_v[0] <= 0.6 else 0.0)))
            is_dash = any(w in ab_desc for w in ("dash", "blink", "leap", "jump", "reposition", "flow state")) or nm in ("Ahri", "Akali", "Yasuo", "Yone", "Lucian", "Kai'Sa", "Katarina", "Qiyana", "Smeech", "Ekko")
            is_line_aoe = any(w in ab_desc for w in ("line", "beam", "cone", "laser", "pierc", "through enemies"))
            has_kb = any(w in ab_desc for w in ("knock back", "knockback", "push", "kick")) or nm in ("Lee Sin", "Poppy", "Tristana", "Janna")

            ud = UnitDef(
                uid=len(self.units),
                api_name=str(u.get("apiName") or ""),
                en_name=nm,
                cost=cost,
                shop_unit=shop_u,
                team_slots=team_slots,
                hp=hp,
                armor=armor,
                mr=mr,
                ad_by_star=(dbs[0], dbs[1], dbs[2], dbs[3]),
                attack_speed=atk_spd,
                crit_chance=crit_c,
                crit_mult=crit_m,
                mana=mana,
                initial_mana=init_mana,
                attack_range=rng,
                traits=trs,
                trait_ids=tids,
                role=role,
                is_tank=is_tank,
                is_melee=is_melee,
                is_caster=is_caster,
                is_assassin=is_assassin,
                spell_kind=skind,
                spell_dmg_by_star=dmg_base,
                spell_heal_by_star=heal_v,
                spell_shield_by_star=shld_v,
                spell_targets=n_tgts,
                spell_stun_s=stun_s,
                spell_durability=durab,
                is_dash=is_dash,
                is_line_aoe=is_line_aoe,
                has_knockback=has_kb,
            )
            self.units.append(ud)
            self.unit_by_name[nm] = ud
            self.unit_by_api[ud.api_name] = ud
            if shop_u:
                c_bucket = 5 if cost >= 5 else max(1, min(4, cost))
                self.shop_units_by_cost[c_bucket].append(ud)

    def _load_items(self) -> None:
        unique_names = {
            "blue buff", "infinity edge", "sunfire cape", "morellonomicon", "red buff",
            "evenshroud", "last whisper", "void staff", "edge of night", "steadfast heart",
            "protector's vow", "bramble vest", "dragon's claw", "ionic spark", "thief's gloves",
        }
        for it in self.items_clean:
            en = (it.get("en_name") or "").strip()
            if not en or en in self.item_by_name:
                continue
            cat = str(it.get("category") or "other")
            st_parsed = _parse_stat_line(str(it.get("statLine") or ""))
            en_l = en.lower()
            pid = ITEM_PASSIVE_BY_NAME.get(en_l, PASSIVE_NONE)
            if pid == PASSIVE_NONE:
                if "tactician" in en_l:
                    pid = PASSIVE_TACTICIANS
                elif "thief's gloves" in en_l or "rascal's gloves" in en_l:
                    pid = PASSIVE_THIEFS_GLOVES

            grant_tid = -1
            if cat == "emblem" or "emblem" in en_l:
                tr_p = en_l.replace("emblem", "").strip()
                tr_match = self.trait_by_norm.get(_norm(tr_p))
                if tr_match is not None:
                    grant_tid = tr_match.tid

            # Component base stats fallback if statLine was minimal
            if cat == "component":
                if "sword" in en_l and st_parsed.get("ad_pct", 0) == 0:
                    st_parsed["ad_pct"] = 0.10
                elif "bow" in en_l and st_parsed.get("as_pct", 0) == 0:
                    st_parsed["as_pct"] = 0.10
                elif "rod" in en_l and st_parsed.get("ap", 0) == 0:
                    st_parsed["ap"] = 10.0
                elif "tear" in en_l and st_parsed.get("mana_regen", 0) == 0:
                    st_parsed["mana_regen"] = 1.0
                elif "vest" in en_l and st_parsed.get("armor", 0) == 0:
                    st_parsed["armor"] = 20.0
                elif "cloak" in en_l and st_parsed.get("mr", 0) == 0:
                    st_parsed["mr"] = 20.0
                elif "belt" in en_l and st_parsed.get("hp", 0) == 0:
                    st_parsed["hp"] = 150.0
                elif "gloves" in en_l and st_parsed.get("crit_chance", 0) == 0:
                    st_parsed["crit_chance"] = 0.20

            raw_comp_apis = tuple(str(c) for c in (it.get("composition") or []) if c)
            idef = ItemDef(
                iid=len(self.items),
                api_name=str(it.get("apiName") or ""),
                en_name=en,
                category=cat,
                unique=bool(it.get("unique") or en_l in unique_names or grant_tid >= 0),
                components=raw_comp_apis,
                hp=st_parsed.get("hp", 0.0),
                hp_pct=st_parsed.get("hp_pct", 0.0),
                ad_pct=st_parsed.get("ad_pct", 0.0),
                ap=st_parsed.get("ap", 0.0),
                as_pct=st_parsed.get("as_pct", 0.0),
                armor=st_parsed.get("armor", 0.0),
                mr=st_parsed.get("mr", 0.0),
                crit_chance=st_parsed.get("crit_chance", 0.0),
                crit_dmg=st_parsed.get("crit_dmg", 0.0),
                mana_start=st_parsed.get("mana_start", 0.0),
                mana_regen=st_parsed.get("mana_regen", 0.0),
                omnivamp=st_parsed.get("omnivamp", 0.0),
                dmg_amp=st_parsed.get("dmg_amp", 0.0),
                durability=st_parsed.get("durability", 0.0),
                grant_trait_id=grant_tid,
                passive_id=pid,
            )
            self.items.append(idef)
            self.item_by_name[en] = idef
            self.item_by_norm[_norm(en)] = idef
            if idef.api_name:
                self.item_by_api[idef.api_name] = idef

        for bc in BASE_COMPONENTS:
            it_b = self.item_by_norm.get(_norm(bc))
            if it_b is not None:
                self.base_component_ids.append(it_b.iid)

        # Build exact (comp1_iid, comp2_iid) -> result_iid recipe table from English apiName `composition` + strategy recipes
        for it in self.items:
            if it.category == "craftable" and it.passive_id != PASSIVE_TACTICIANS:
                self.craftable_item_ids.append(it.iid)
            elif it.category == "emblem":
                self.emblem_item_ids.append(it.iid)
            elif it.category == "artifact":
                self.artifact_item_ids.append(it.iid)
            elif it.category == "radiant":
                self.radiant_item_ids.append(it.iid)
            if len(it.components) == 2:
                c1 = self.item_by_api.get(it.components[0]) or self.item_by_norm.get(_norm(it.components[0]))
                c2 = self.item_by_api.get(it.components[1]) or self.item_by_norm.get(_norm(it.components[1]))
                if c1 is not None and c2 is not None:
                    key = (min(c1.iid, c2.iid), max(c1.iid, c2.iid))
                    self.recipes[key] = it.iid
        # Also merge any recipes from strategy_set19.json["item_recipes"]
        for r_rec in (self.strategy.get("item_recipes") or {}).values():
            comps_r = r_rec.get("components") or []
            res_it = self.item_by_norm.get(_norm(str(r_rec.get("en_name") or "")))
            if len(comps_r) == 2 and res_it is not None:
                c1 = self.item_by_norm.get(_norm(comps_r[0]))
                c2 = self.item_by_norm.get(_norm(comps_r[1]))
                if c1 is not None and c2 is not None:
                    self.recipes.setdefault((min(c1.iid, c2.iid), max(c1.iid, c2.iid)), res_it.iid)

    def _load_augments(self) -> None:
        aug_scores = self.strategy.get("augment_scores") or {}
        en_aug_desc: Dict[str, str] = {}
        en_aug_rows: Dict[str, List[str]] = {}
        for ea in self.en_data.get("augments") or []:
            anm = (ea.get("name") or "").strip()
            if anm:
                raw_s = str(ea.get("desc") or "")
                en_aug_rows[anm.lower()] = [m.lower() for m in re.findall(r'row="([^"]+)"', raw_s)]
                raw_d = re.sub(r"<[^>]+>", " ", raw_s)
                en_aug_desc[anm.lower()] = re.sub(r"\s+", " ", raw_d).strip()

        # Precompute lookup sets for exact named items & champions in English augment descriptions
        known_items_l = sorted(
            [(it.en_name.lower(), it.en_name) for it in self.items if len(it.en_name) >= 5],
            key=lambda kv: -len(kv[0]),
        )
        known_units_l = sorted(
            [(u.en_name.lower(), u.en_name) for u in self.units if u.shop_unit and len(u.en_name) >= 3],
            key=lambda kv: -len(kv[0]),
        )
        trait_api_to_en = {t.api_name.lower(): t.en_name for t in self.traits if t.api_name}
        trait_api_to_en.update({t.en_name.lower(): t.en_name for t in self.traits})

        for a in self.augs_clean:
            en = (a.get("en_name") or "").strip()
            if not en or en in self.augment_by_name:
                continue
            rarity = str(a.get("rarity") or "Gold").capitalize()
            if rarity not in ("Silver", "Gold", "Prismatic"):
                rarity = "Gold"
            rds = tuple(str(r) for r in (a.get("rounds") or ["2-1", "3-2", "4-2"]))
            sc_entry = aug_scores.get(en)
            sc = float(sc_entry.get("score") if isinstance(sc_entry, dict) else (sc_entry or 74.0))
            en_l = en.lower()
            raw_desc_en = en_aug_desc.get(en_l, "")
            desc_l = (raw_desc_en + " " + en).lower()
            # Strip tier suffixes (_Silver/_Gold/_Prismatic) from curve-table row names so 'Armor_Gold' isn't misread as gold!
            row_tags = [re.sub(r"_(silver|gold|prismatic)\b", "", rt) for rt in en_aug_rows.get(en_l, [])]
            row_blob = " ".join(row_tags)

            tier_mult = 0.7 if rarity == "Silver" else (1.0 if rarity == "Gold" else 1.55)
            gold_g = 0
            gold_pr = 0
            xp_g = 0
            xp_pr = 0
            rr_g = 0
            rr_pr = 0
            comp_g = 0
            fin_g = 0
            art_g = 0
            rad_g = 0
            rand_emb_g = 0
            rand_rew_t = 0
            dummy_t = 0
            next_aug_up = False
            ts_bonus = 0
            int_cap = 0
            chp = 0.0
            cadap = 0.0
            cas = 0.0
            carm = 0.0
            camp = 0.0
            cvamp = 0.0
            cdur = 0.0
            scrit = False
            emb_tr = ""
            spec_items: List[str] = []
            named_units: List[str] = []
            cost_grants: List[Tuple[int, int]] = []
            parsed_any = False

            # 1. Trait Emblems (by name, desc, or associatedTraits) & Random Emblem augments
            if any(k in en_l for k in ("branching out", "spreading roots", "backline blueprint", "frontline foundation", "trait ladder")):
                rand_emb_g = 2 if "spreading roots" in en_l else 1
                if "backline blueprint" in en_l:
                    cost_grants.append((3, 1))
                elif "frontline foundation" in en_l:
                    cost_grants.append((1, 3))  # 2-star 1-cost tank
                elif "trait ladder" in en_l:
                    gold_pr = max(gold_pr, 2)
                parsed_any = True
            elif "crest" in en_l or "circlet" in en_l or "crown" in en_l or "emblem" in desc_l:
                for tr in self.traits:
                    if tr.en_name.lower() in desc_l:
                        emb_tr = tr.en_name
                        parsed_any = True
                        break
                if not emb_tr:
                    for at in (a.get("associatedTraits") or []):
                        t_hit = trait_api_to_en.get(str(at).lower())
                        if t_hit:
                            emb_tr = t_hit
                            parsed_any = True
                            break
                if not emb_tr and "random emblem" in desc_l:
                    rand_emb_g = 1
                    parsed_any = True

            # 1b. Dedicated Set 19 special augments (Chaos/Dice/Cheat/Dummy/Augmented Power/Pyramid/Delivery/Cooking Pot)
            if "augmented power" in en_l:
                next_aug_up = True
                parsed_any = True
            if any(k in en_l for k in ("call to chaos", "expected unexpectedness", "magic roll", "cheat code", "bonus gifts")):
                rand_rew_t = 3 if rarity == "Prismatic" else (2 if rarity == "Gold" else 1)
                if "expected unexpectedness" in en_l or "cheat code" in en_l or "bonus gifts" in en_l:
                    gold_pr = max(gold_pr, 1 if rarity == "Silver" else (2 if rarity == "Gold" else 3))
                parsed_any = True
            if "piñata" in en_l or "pinata" in en_l:
                dummy_t = 1
                gold_pr = max(gold_pr, 2)
                parsed_any = True
            elif "dummify" in en_l:
                dummy_t = 2
                cost_grants.append((3, 1))
                parsed_any = True
            if "pyramid scheme" in en_l or "good for something" in en_l:
                gold_pr = max(gold_pr, 1)
                gold_g = max(gold_g, 2)
                parsed_any = True
            if "champ delivery" in en_l or "champion airdrop" in en_l or "booster box" in en_l:
                if "booster box" in en_l:
                    cost_grants.append((4, 2))
                    cost_grants.append((3, 2))
                    gold_pr = max(gold_pr, 2)
                elif "champion airdrop" in en_l:
                    cost_grants.append((3, 2))
                    gold_pr = max(gold_pr, 1)
                else:
                    cost_grants.append((2, 3))
                parsed_any = True
            if "cooking pot" in en_l:
                spec_items.append("Frying Pan")
                chp += 0.12
                parsed_any = True
            if "boxing lessons" in en_l:
                chp += 0.12
                parsed_any = True
            if "stats on stats" in en_l:
                chp += 0.09 * tier_mult
                cadap += 11.0 * tier_mult
                cas += 0.09 * tier_mult
                carm += 12.0 * tier_mult
                parsed_any = True
            if "electrocharge" in en_l:
                carm += 12.0 * tier_mult
                camp += 0.11 * tier_mult
                parsed_any = True

            # 2. Team size / Tactician's Crown (ignore esports flavor footer "Lore & Legends Tactician's Crown")
            if any(k in desc_l for k in ("gain a tactician's crown", "gain a tactician’s crown", "new recruit", "cursed crown", "+1 max team size", "max team size")):
                ts_bonus = 2 if "cursed crown" in en_l else 1
                parsed_any = True

            # 3. Economy (instant gold, per-round gold, interest cap)
            if "hedge fund" in en_l:
                gold_g = int(20 * tier_mult)
                int_cap = 5
                parsed_any = True
            elif "rich get richer" in en_l:
                gold_g = 12
                int_cap = 2
                parsed_any = True
            elif "royalties" in en_l:
                gold_g = 8
                gold_pr = 2
                parsed_any = True
            elif "kingslayer" in en_l:
                gold_pr = 1
                parsed_any = True
            elif any(k in desc_l for k in ("every round", "each round", "each player combat", "after winning player combat")) and ("gold" in desc_l or "coin" in row_blob):
                gold_pr = 1 if rarity == "Silver" else (2 if rarity == "Gold" else 3)
                parsed_any = True
            if (
                any(k in desc_l for k in ("gain gold", "gain  gold", "gold.", "gold,", "raining gold", "windfall", "spoils", "advanced loan", "interest"))
                or any(rt in ("gold", "numgold", "instantgold", "goldamount", "goldtogrant", "initialgold", "numcoins", "goldinstantbasic", "goldinstantplus") for rt in row_tags)
            ):
                if gold_g == 0:
                    gold_g = int(10 * tier_mult) if ("advanced loan" not in en_l) else (24 if rarity == "Gold" else 32)
                parsed_any = True

            # 4. XP & Leveling (instant XP + per-round XP)
            if any(k in en_l for k in ("late game scaling", "time skip", "epoch", "patient study", "level up", "cluttered", "clear mind", "bundle o' shrooms")):
                if "late game scaling" in en_l:
                    xp_pr = 3
                    chp += 0.08
                    cas += 0.12
                elif "time skip" in en_l:
                    xp_g = 28
                elif "bundle o' shrooms" in en_l:
                    xp_g = 6
                    rr_g = 4
                else:
                    xp_g = int(10 * tier_mult)
                    rr_g = 3 if "epoch" in en_l else 0
                parsed_any = True
            elif ("gain xp" in desc_l or "bonus xp" in desc_l or "xp" in row_tags or "xpgain" in row_blob):
                if any(k in desc_l for k in ("every round", "each round", "start of player combat", "after each")):
                    xp_pr = max(xp_pr, 2 if rarity == "Silver" else (3 if rarity == "Gold" else 5))
                else:
                    xp_g = max(xp_g, int(10 * tier_mult))
                parsed_any = True

            # 5. Rerolls (instant + per-round)
            if any(k in en_l for k in ("trade sector", "prismatic ticket", "commerce", "patience is a virtue", "crafted crafting")):
                rr_pr = max(rr_pr, 1 if rarity != "Prismatic" else 2)
                if "patience is a virtue" in en_l:
                    rr_g = max(rr_g, 2)
                parsed_any = True
            elif "reroll" in desc_l or "reroll" in row_blob:
                if any(k in desc_l for k in ("each round", "every round", "whenever")):
                    rr_pr = max(rr_pr, 1 if rarity != "Prismatic" else 2)
                else:
                    rr_g = max(rr_g, int(6 * tier_mult))
                parsed_any = True

            # 6. Artifacts, Radiant, Specific Items, Anvils, Components & Consumables
            if "artifact" in desc_l or "portable forge" in en_l or "all that shimmers" in en_l or "living forge" in en_l:
                art_g = 1 if rarity != "Prismatic" else 2
                parsed_any = True
            if "radiant" in desc_l:
                rad_g = 1
                parsed_any = True
            if "completed item anvil" in desc_l or "lucky item chest" in desc_l or "completed item" in desc_l:
                fin_g = max(fin_g, 1 if rarity != "Prismatic" else 2)
                parsed_any = True
            if any(k in desc_l for k in ("component anvil", "random component", "copy of that component", "components", "grab bag", "buried treasures", "replication")):
                comp_g = max(comp_g, 1 if rarity == "Silver" else (2 if rarity == "Gold" else 3))
                parsed_any = True
            if "magnetic remover" in desc_l:
                spec_items.append("Magnetic Remover")
                parsed_any = True
            if "lesser champion duplicator" in desc_l:
                spec_items.append("Lesser Champion Duplicator")
                parsed_any = True
            elif "champion duplicator" in desc_l:
                spec_items.append("Champion Duplicator")
                parsed_any = True
            if "reforger" in desc_l:
                spec_items.append("Reforger")
                parsed_any = True
            if "thief's gloves" in desc_l or "thief’s gloves" in desc_l or "band of thieves" in en_l:
                spec_items.append("Thief's Gloves")
                parsed_any = True
            for it_l, it_en in known_items_l:
                if it_en in spec_items or it_en in ("Spatula", "Frying Pan", "Magnetic Remover", "Reforger", "Champion Duplicator", "Lesser Champion Duplicator", "Thief's Gloves"):
                    continue
                if f"gain a {it_l}" in desc_l or f"gain an {it_l}" in desc_l or f"gain {it_l}" in desc_l or en_l == it_l:
                    spec_items.append(it_en)
                    parsed_any = True
                    if len(spec_items) >= 3:
                        break
            if "random tank item" in desc_l or "random completed" in desc_l:
                fin_g = max(fin_g, 1)
                parsed_any = True

            # 7. Champion grants (exact named units like "Gain a Lillia and a Neeko" or cost-tier grants like "Duo Queue")
            if "duo queue" in en_l:
                cost_grants.append((5, 2))
                comp_g = max(comp_g, 2)
                parsed_any = True
            elif "star of the show" in en_l:
                cost_grants.append((3, 1))
                parsed_any = True
            elif "slice of life" in en_l:
                cost_grants.append((2, 2))
                parsed_any = True
            else:
                for c_num in (5, 4, 3, 2, 1):
                    if f"{c_num}-cost champion" in desc_l or f"{c_num}-cost unit" in desc_l:
                        cnt_c = 2 if (f"2 random {c_num}-cost" in desc_l or f"two {c_num}-cost" in desc_l) else 1
                        cost_grants.append((c_num, cnt_c))
                        parsed_any = True
                        break
            if "gain a " in desc_l or "gain an " in desc_l:
                for u_l, u_en in known_units_l:
                    if re.search(rf"\bgain (?:a|an|two|2) {re.escape(u_l)}\b", desc_l) or re.search(rf"\band (?:a|an) {re.escape(u_l)}\b", desc_l):
                        named_units.append(u_en)
                        parsed_any = True
                        if len(named_units) >= 3:
                            break

            # 8. Specific Combat Stat Profiles parsed from real English description & TFTCurveTable rows
            if "jeweled lotus" in en_l or "critically strike" in desc_l or "critical strike" in desc_l:
                scrit = True
                cadap += 10.0 * tier_mult
                parsed_any = True
            if "omnivamp" in desc_l or "celestial blessing" in en_l or "harmacist" in en_l or "healing orbs" in en_l or "vampiric" in en_l or "heals" in desc_l or "heal " in desc_l:
                cvamp += 0.11 * tier_mult
                if "the drop" in en_l:
                    chp += 0.08 * tier_mult
                    camp += 0.10 * tier_mult
                parsed_any = True
            if "damage amp" in desc_l or "ascension" in en_l or "damageamp" in row_blob or "true damage" in desc_l or "bonus damage" in desc_l or "it's me, baby" in en_l:
                camp += 0.10 * tier_mult
                parsed_any = True
            if "attack speed" in desc_l or "attackspeed" in row_blob or "it's me, baby" in en_l:
                cas += 0.12 * tier_mult
                parsed_any = True
            if "attack damage" in desc_l or "ability power" in desc_l or "adap" in row_blob or "soul awakening" in en_l or "early learnings" in en_l or "hold the line" in en_l or "submit to the pit" in en_l:
                cadap += 14.0 * tier_mult
                parsed_any = True
            if "max health" in desc_l or "gaining health" in desc_l or "bonus health" in desc_l or "giant and mighty" in en_l or "health" in row_tags or "bonushealth" in row_blob:
                chp += (0.18 if "giant and mighty" in en_l else 0.11) * tier_mult
                parsed_any = True
            if "armor" in desc_l or "magic resist" in desc_l or "resists" in row_blob or "shield" in desc_l:
                carm += 16.0 * tier_mult
                parsed_any = True
            if "durability" in desc_l or "reduce damage" in desc_l or "strange duet" in en_l:
                cdur += 0.08 * tier_mult
                parsed_any = True
            if "stun" in desc_l or "arcane viktor" in en_l:
                camp += 0.09 * tier_mult
                carm += 10.0 * tier_mult
                parsed_any = True
            if "mana" in desc_l and ("mana" in row_blob or "spend mana" in desc_l or "additional mana" in desc_l or "mana regen" in desc_l):
                cadap += 10.0 * tier_mult
                cas += 0.08 * tier_mult
                parsed_any = True
            if any(k in en_l for k in ("cybernetic", "tons of stats", "unified", "stand united", "group hug", "verticality")):
                if chp == 0.0:
                    chp += 0.08 * tier_mult
                if cadap == 0.0:
                    cadap += 10.0 * tier_mult
                if cas == 0.0:
                    cas += 0.08 * tier_mult
                if carm == 0.0:
                    carm += 12.0 * tier_mult
                if camp == 0.0:
                    camp += 0.05 * tier_mult
                parsed_any = True

            # Cap single-augment combat stat totals to realistic TFT Set 19 ranges
            chp = min(0.28, chp)
            cadap = min(30.0, cadap)
            cas = min(0.28, cas)
            carm = min(32.0, carm)
            camp = min(0.24, camp)
            cvamp = min(0.22, cvamp)
            cdur = min(0.18, cdur)

            # Check custom rule flags
            sp_tier = 0
            if "spoils of war" in en_l:
                sp_tier = 3 if ("iii" in en_l or rarity == "Prismatic") else (2 if ("ii" in en_l or rarity == "Gold") else 1)
            pan_tier = 0
            if "pandora's items" in en_l:
                pan_tier = 3 if ("iii" in en_l or rarity == "Prismatic") else (2 if ("ii" in en_l or rarity == "Gold") else 1)
            gc_tier = 0
            if "glass cannon" in en_l:
                gc_tier = 2 if ("ii" in en_l or rarity in ("Gold", "Prismatic")) else 1

            has_custom_flag = any([
                "pandora's items" in en_l,
                "pandora's bench" in en_l,
                "slammin" in en_l,
                "recombobulator" in en_l,
                "golden egg" in en_l,
                "investment strategy" in en_l,
                sp_tier > 0,
                "built different" in en_l,
                "march of progress" in en_l,
                "cruel pact" in en_l,
                "cursed crown" in en_l,
                "prismatic ticket" in en_l,
                "salvage bin" in en_l,
                "what the forge" in en_l,
                "clear mind" in en_l,
                "cluttered mind" in en_l,
                "patient study" in en_l,
                "birthday present" in en_l or "birthday reunion" in en_l,
                "calculated loss" in en_l,
                "fourcing" in en_l or "four-cost" in en_l,
                "unearthed treasure" in en_l,
                gc_tier > 0,
                "missed connections" in en_l,
                "high rolling" in en_l,
            ])

            # Last-resort fallback ONLY when neither custom rule nor English description parser matched anything
            is_fb = False
            if not parsed_any and not has_custom_flag:
                is_fb = True
                chp += 0.06 * tier_mult
                cadap += 8.0 * tier_mult
                cas += 0.06 * tier_mult
                carm += 8.0 * tier_mult
                camp += 0.04 * tier_mult

            ad = AugmentDef(
                aid=len(self.augments),
                api_name=str(a.get("apiName") or ""),
                en_name=en,
                tier=rarity,
                rounds=rds,
                score=sc,
                gold_grant=gold_g,
                gold_per_round=gold_pr,
                xp_grant=xp_g,
                xp_per_round=xp_pr,
                free_rerolls=rr_g,
                rerolls_per_round=rr_pr,
                components_grant=comp_g,
                completed_grant=fin_g,
                artifact_grant=art_g,
                radiant_grant=rad_g,
                random_emblems_grant=rand_emb_g,
                random_reward_tier=rand_rew_t,
                summon_dummy_tier=dummy_t,
                next_augment_tier_up=next_aug_up,
                team_size_bonus=(2 if "cursed crown" in en_l else ts_bonus),
                interest_cap_bonus=int_cap,
                combat_hp_pct=chp,
                combat_ad_ap=cadap,
                combat_as_pct=cas,
                combat_armor_mr=carm,
                combat_dmg_amp=camp,
                combat_omnivamp=cvamp,
                combat_durability=cdur,
                spell_crit=scrit,
                trait_emblem=emb_tr,
                specific_item_grants=tuple(spec_items),
                named_unit_grants=tuple(named_units),
                unit_cost_grants=tuple(cost_grants),
                is_fallback_stub=is_fb,
                is_pandora_items="pandora's items" in en_l,
                is_pandora_bench="pandora's bench" in en_l,
                is_slammin="slammin" in en_l,
                is_recombobulator="recombobulator" in en_l,
                is_golden_egg="golden egg" in en_l,
                is_investment_strategy="investment strategy" in en_l,
                spoils_tier=sp_tier,
                is_built_different="built different" in en_l,
                is_march_of_progress="march of progress" in en_l,
                is_cruel_pact="cruel pact" in en_l,
                is_cursed_crown="cursed crown" in en_l,
                is_prismatic_ticket="prismatic ticket" in en_l,
                is_salvage_bin="salvage bin" in en_l,
                is_what_the_forge="what the forge" in en_l,
                is_clear_mind="clear mind" in en_l,
                is_cluttered_mind="cluttered mind" in en_l,
                is_patient_study="patient study" in en_l,
                is_birthday_present=("birthday present" in en_l or "birthday reunion" in en_l),
                pandora_tier=pan_tier,
                is_calculated_loss="calculated loss" in en_l,
                is_fourcing=("fourcing" in en_l or "four-cost" in en_l),
                is_unearthed_treasure="unearthed treasure" in en_l,
                glass_cannon_tier=gc_tier,
                is_missed_connections="missed connections" in en_l,
                is_high_rolling="high rolling" in en_l,
            )
            self.augments.append(ad)
            self.augment_by_name[en] = ad
            self.augments_by_tier[rarity].append(ad)

    def passive_income_for_round(self, turn_idx: int) -> int:
        val = 5
        for r_idx, g in self.passive_income:
            if turn_idx >= r_idx:
                val = g
        return val

    def streak_bonus(self, streak: int) -> int:
        if streak == 0:
            return 0
        table = self.win_streak_gold if streak > 0 else self.loss_streak_gold
        abs_s = abs(streak)
        if abs_s >= 6:
            return 3
        if abs_s >= 5:
            return 2
        if abs_s >= 2:
            return 1
        return 0

    def sell_value(self, cost: int, stars: int) -> int:
        c = 7 if cost >= 7 else (5 if cost >= 5 else max(1, min(4, cost)))
        s_idx = max(0, min(3, stars - 1))
        return self.sell_values[c][s_idx]

    def export_english_training_bundle(self, out_path: Optional[Path] = None) -> Path:
        """Export a 100% pure English (en_US) Set 19 training reference bundle with zero Vietnamese strings."""
        target = out_path or (SIM_DIR / "data_en_set19.json")
        en_item_desc = {
            (it.get("name") or "").strip().lower(): re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(it.get("desc") or ""))).strip()
            for it in (self.en_data.get("items") or [])
            if it.get("name")
        }
        en_aug_desc = {
            (a.get("name") or "").strip().lower(): re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(a.get("desc") or ""))).strip()
            for a in (self.en_data.get("augments") or [])
            if a.get("name")
        }
        en_trait_desc = {
            (tr.get("name") or "").strip().lower(): re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(tr.get("desc") or ""))).strip()
            for tr in (self.en_data.get("traits") or [])
            if tr.get("name")
        }
        en_unit_ab = {
            (u.get("name") or "").strip().lower(): {
                "ability_name": str((u.get("ability") or {}).get("name") or ""),
                "ability_desc": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str((u.get("ability") or {}).get("desc") or ""))).strip(),
            }
            for u in (self.en_data.get("units") or [])
            if u.get("name") and u.get("shopUnit")
        }

        bundle = {
            "locale": "en_US",
            "set": "TFTSet19",
            "tables": {
                "xp_table": self.xp_table,
                "shop_odds": {str(k): list(v) for k, v in self.shop_odds.items()},
                "pool_copies": self.pool_copies,
                "sell_values": {str(k): list(v) for k, v in self.sell_values.items()},
                "star_hp_mult": list(self.star_hp_mult),
                "passive_income": self.passive_income,
                "win_streak_gold": self.win_streak_gold,
                "loss_streak_gold": self.loss_streak_gold,
                "stage_schedule": self.stage_schedule,
                "augment_tier_dist": [[list(tiers), ch] for tiers, ch in self.augment_tier_dist],
            },
            "units": [
                {
                    "uid": u.uid,
                    "apiName": u.api_name,
                    "en_name": u.en_name,
                    "cost": u.cost,
                    "shop_unit": u.shop_unit,
                    "team_slots": u.team_slots,
                    "traits": list(u.traits),
                    "role": u.role,
                    "stats": {
                        "hp": u.hp,
                        "armor": u.armor,
                        "mr": u.mr,
                        "ad_by_star": list(u.ad_by_star),
                        "attack_speed": u.attack_speed,
                        "crit_chance": u.crit_chance,
                        "crit_mult": u.crit_mult,
                        "mana": u.mana,
                        "initial_mana": u.initial_mana,
                        "range": u.attack_range,
                    },
                    "spell": {
                        "kind": u.spell_kind,
                        "dmg_by_star": list(u.spell_dmg_by_star),
                        "heal_by_star": list(u.spell_heal_by_star),
                        "shield_by_star": list(u.spell_shield_by_star),
                        "targets": u.spell_targets,
                        "stun_s": u.spell_stun_s,
                        "durability": u.spell_durability,
                        **(en_unit_ab.get(u.en_name.lower()) or {}),
                    },
                }
                for u in self.units
            ],
            "traits": [
                {
                    "tid": tr.tid,
                    "apiName": tr.api_name,
                    "en_name": tr.en_name,
                    "is_unique": tr.is_unique,
                    "breakpoints": [list(bp) for bp in tr.breakpoints],
                    "desc_en": en_trait_desc.get(tr.en_name.lower(), ""),
                }
                for tr in self.traits
            ],
            "items": [
                {
                    "iid": it.iid,
                    "apiName": it.api_name,
                    "en_name": it.en_name,
                    "category": it.category,
                    "unique": it.unique,
                    "components": list(it.components),
                    "passive_id": it.passive_id,
                    "grant_trait_id": it.grant_trait_id,
                    "stats": {
                        "hp": it.hp, "hp_pct": it.hp_pct, "ad_pct": it.ad_pct, "ap": it.ap,
                        "as_pct": it.as_pct, "armor": it.armor, "mr": it.mr,
                        "crit_chance": it.crit_chance, "crit_dmg": it.crit_dmg,
                        "mana_start": it.mana_start, "mana_regen": it.mana_regen,
                        "omnivamp": it.omnivamp, "dmg_amp": it.dmg_amp, "durability": it.durability,
                    },
                    "desc_en": en_item_desc.get(it.en_name.lower(), ""),
                }
                for it in self.items
            ],
            "recipes": {f"{k[0]}+{k[1]}": v for k, v in self.recipes.items()},
            "augments": [
                {
                    "aid": a.aid,
                    "apiName": a.api_name,
                    "en_name": a.en_name,
                    "tier": a.tier,
                    "rounds": list(a.rounds),
                    "score": a.score,
                    "desc_en": en_aug_desc.get(a.en_name.lower(), ""),
                }
                for a in self.augments
            ],
            "encounters": [
                {
                    "id": ek,
                    "en_name": str(ev.get("en_name") or ek),
                    "tempo_bias": str(ev.get("tempo_bias") or "normal"),
                    "notes": str(ev.get("notes") or ""),
                }
                for ek, ev in self.encounters.items()
                if isinstance(ev, dict)
            ],
        }
        target.write_text(json.dumps(bundle, indent=2, ensure_ascii=True), encoding="utf-8")
        return target


_CATALOG_SINGLETON: Optional[Set19Catalog] = None


def get_sim_catalog() -> Set19Catalog:
    global _CATALOG_SINGLETON
    if _CATALOG_SINGLETON is None:
        _CATALOG_SINGLETON = Set19Catalog()
    return _CATALOG_SINGLETON
