#!/usr/bin/env python3
"""
build_full_strategy.py — Generate complete, 100% data-verified Set 19 strategy_set19.json.

Populates:
  - 16 full Set 19 Meta Comps covering all major origins/classes (validated against champions_clean & traits_clean)
  - All 372/372 Augments in augment_scores (0 missing; enriched with rarity, tier, category, traits, rounds)
  - unit_bis for all 45 playable 4-cost, 5-cost, and 7-cost champions (derived from real role/range/mana/stats)
  - All 25/25 Encounters & 10/10 Charms strategy branches
  - Real empirical_priors computed from valid (1..8) local match logs & learned_weights.json
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
STRAT_PATH = BASE / "strategy_set19.json"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    champs = load_json(DATA / "champions_clean.json")
    traits = load_json(DATA / "traits_clean.json")
    items = load_json(DATA / "items_clean.json")
    augs = load_json(DATA / "augments_clean.json")
    enc_data = load_json(DATA / "encounters_charms_armory.json")
    old_strat = load_json(STRAT_PATH)

    # Trait lookup: apiName / vi / en -> en_name, apiName
    trait_by_any: Dict[str, Dict[str, Any]] = {}
    for t in traits:
        for k in (t.get("apiName"), t.get("name"), t.get("en_name")):
            if k:
                trait_by_any[k.strip().lower()] = t

    def tr_en(k: str) -> str:
        t = trait_by_any.get(k.strip().lower())
        return t["en_name"] if t else k

    def tr_api(k: str) -> str:
        t = trait_by_any.get(k.strip().lower())
        return t["apiName"] if t else k

    # Champion lookup (prefer DA_* playable over TFT19_* copies)
    champ_by_api: Dict[str, Dict[str, Any]] = {}
    champ_by_en: Dict[str, Dict[str, Any]] = {}
    for c in sorted(champs, key=lambda x: (0 if (x.get("apiName") or "").startswith("DA_") else 1)):
        api = c.get("apiName") or ""
        en = c.get("en_name") or ""
        if api:
            champ_by_api[api] = c
        if en and en not in champ_by_en and c.get("cost") in (1, 2, 3, 4, 5, 7) and c.get("traits"):
            champ_by_en[en] = c

    def unit_obj(name_or_api: str) -> Dict[str, Any]:
        c = champ_by_api.get(name_or_api) or champ_by_en.get(name_or_api)
        if not c:
            raise ValueError(f"Unknown champion: {name_or_api!r}")
        st = c.get("stats") or {}
        return {
            "en_name": c["en_name"],
            "apiName": c["apiName"],
            "cost": int(c["cost"]),
            "role": (c.get("role") or "").replace("DA_Role_", ""),
            "range": int(st.get("range") or 1),
            "traits": [tr_en(t) for t in (c.get("traits") or [])],
        }

    # Item lookup by en_name
    item_by_en = {it["en_name"]: it for it in items if it.get("en_name")}

    def item_objs(names: List[str]) -> List[Dict[str, str]]:
        out = []
        for nm in names:
            if nm not in item_by_en:
                raise ValueError(f"Unknown item in strategy: {nm!r}")
            out.append({"en_name": nm, "apiName": item_by_en[nm]["apiName"]})
        return out

    def make_comp(
        cid: str,
        name: str,
        archetype: str,
        tempo: str,
        pref_comps: List[str],
        core_trait_targets: List[Tuple[str, int]],
        early_names: List[str],
        mid_names: List[str],
        late_names: List[str],
        main_carry_nm: str,
        sec_carry_nm: str,
        main_tank_nm: str,
        carry_items: List[str],
        sec_items: List[str],
        tank_items: List[str],
        tier: str = "A",
        notes: str = "",
    ) -> Dict[str, Any]:
        return {
            "id": cid,
            "name": name,
            "tier": tier,
            "archetype": archetype,
            "tempo_profile": tempo,
            "preferred_components": [x["en_name"] for x in item_objs(pref_comps)],
            "core_traits": [
                {"en_name": tr_en(tn), "apiName": tr_api(tn), "target": tgt}
                for tn, tgt in core_trait_targets
            ],
            "early_units": [unit_obj(u) for u in early_names],
            "mid_units": [unit_obj(u) for u in mid_names],
            "late_units": [unit_obj(u) for u in late_names],
            "main_carry": unit_obj(main_carry_nm),
            "secondary_carry": unit_obj(sec_carry_nm),
            "main_tank": unit_obj(main_tank_nm),
            "carry_items": item_objs(carry_items),
            "secondary_items": item_objs(sec_items),
            "tank_items": item_objs(tank_items),
            "notes": notes,
        }

    # -----------------------------------------------------------------------
    # 1. Full 16 Set 19 Meta Comps (4 existing + 12 new Set 19 comps)
    # -----------------------------------------------------------------------
    existing_comps = [
        c for c in (old_strat.get("comps") or [])
        if isinstance(c, dict) and not str(c.get("id") or "").startswith("metatft_")
    ]
    existing_ids = {c["id"] for c in existing_comps}
    late_overrides = {
        # R&D #231: Replace Graves (Renegade/AD) with Taric (Beach Pop + Juggernaut) & Vi (5c Juggernaut)
        # so Zac ALWAYS activates 2 Juggernaut (DR + heal) at Lv 8 instead of stranding Zac at 1/2 Juggernaut (#102 5-1..5-6)!
        "beach_pop_arcanist_ap": ["Mel", "Zac", "Taliyah", "Rell", "Vladimir", "Yuumi", "Thresh", "Swain", "Syndra", "Zoe", "Taric", "Vi"],
        "rock_trickshot_ad": ["Vayne", "Locke", "Pyke", "Swain", "Camille", "Twisted Fate", "Kai'Sa", "Zeri", "Nunu & Willump", "Shyvana"],
        "pentakill_juggernaut_bruiser": ["Kayle", "Yorick", "Mordekaiser", "Viego", "Karthus", "Olaf", "Gnar", "Rell", "Mel", "Vi"],
        "heartsteel_legendary_flex": ["Aphelios", "Alune", "Dr. Mundo", "Leona", "K'Sante", "Wukong", "Janna", "Yone", "Lee Sin", "Miss Fortune"],
    }
    mid_overrides = {
        "beach_pop_arcanist_ap": ["Swain", "Syndra", "Ashe", "Taric", "Ekko"],
    }
    core_trait_overrides = {
        "pentakill_juggernaut_bruiser": [("Pentakill", 7), ("R&B", 2), ("Juggernaut", 2), ("Arcanist", 2), ("Beat Master", 1)],
    }
    for c in existing_comps:
        c.setdefault("tier", "S" if c["id"] in ("beach_pop_arcanist_ap", "heartsteel_legendary_flex") else "A")
        if c["id"] in late_overrides:
            c["late_units"] = [unit_obj(u) for u in late_overrides[c["id"]]]
        if c["id"] in mid_overrides:
            c["mid_units"] = [unit_obj(u) for u in mid_overrides[c["id"]]]
        if c["id"] in core_trait_overrides:
            c["core_traits"] = [
                {"en_name": tr_en(tn), "apiName": tr_api(tn), "target": tgt}
                for tn, tgt in core_trait_overrides[c["id"]]
            ]

    new_comp_specs = [
        make_comp(
            "kda_choreographer_ahri",
            "K/DA Choreographer Ahri AP",
            "ap_caster",
            "fast_8",
            ["Tear Of The Goddess", "Needlessly Large Rod", "Sparring Gloves", "Chain Vest", "Giant's Belt"],
            [("K/DA", 7), ("Choreographer", 3), ("Bodyguard", 2), ("Trickshot", 2)],
            ["Lillia", "Neeko", "Gragas", "Evelynn", "Seraphine"],
            ["Kai'Sa", "Syndra", "Renata Glasc", "Ekko"],
            ["Ahri", "Leona", "DA_AkaliKDA19", "Rakan", "Kai'Sa", "Evelynn", "Lillia", "Neeko", "Gragas", "Nidalee", "Twisted Fate"],
            "Ahri", "DA_AkaliKDA19", "Leona",
            ["Blue Buff", "Jeweled Gauntlet", "Hextech Gunblade"],
            ["Hand Of Justice", "Infinity Edge", "Titan's Resolve"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Dragon's Claw"],
            tier="S",
            notes="K/DA spotlight positioning + Ahri 30-mana Blue Buff spam + K/DA Akali backline dive.",
        ),
        make_comp(
            "ionic_spark_jinx_carry",
            "Ionic Spark Hitmaker Jinx & Gwen",
            "ad_ap_hybrid",
            "fast_8",
            ["B.F. Sword", "Recurve Bow", "Chain Vest", "Negatron Cloak", "Needlessly Large Rod"],
            [("Ionic Spark", 7), ("Hitmaker", 2), ("Frontman", 2), ("Slayer", 2)],
            ["Elise", "Yunara", "Annie", "Lux"],
            ["Briar", "Tibbers", "Lux", "Senna", "Swain"],
            ["Jinx", "Shyvana", "Gwen", "Aurora", "Briar", "Tibbers", "Annie", "Lux", "Yunara", "Miss Fortune", "Nunu & Willump", "Yone"],
            "Jinx", "Gwen", "Shyvana",
            ["Guinsoo's Rageblade", "Infinity Edge", "Last Whisper"],
            ["Hand Of Justice", "Jeweled Gauntlet", "Hextech Gunblade"],
            ["Warmog's Armor", "Gargoyle Stoneplate", "Ionic Spark"],
            tier="A",
            notes="Vertical 7 Ionic Spark scaling Encore/stats; Jinx primary AD + Gwen/Aurora secondary AP.",
        ),
        make_comp(
            "true_damage_akali_yasuo",
            "True Damage Slayer Akali & Yasuo",
            "melee_fighter",
            "fast_8",
            ["B.F. Sword", "Sparring Gloves", "Chain Vest", "Negatron Cloak", "Tear Of The Goddess"],
            [("True Damage", 5), ("Slayer", 4), ("Juggernaut", 2), ("Prodigy", 2)],
            ["Kennen", "Qiyana", "Kayn", "Olaf"],
            ["Senna", "Ekko", "Viego", "Yone"],
            ["DA_Akali_TrueDamage19", "Yasuo", "Ekko", "Senna", "Qiyana", "Kennen", "Yone", "Viego", "Smeech", "Vi", "Alune"],
            "DA_Akali_TrueDamage19", "Yasuo", "Ekko",
            ["Hand Of Justice", "Bloodthirster", "Titan's Resolve"],
            ["Infinity Edge", "Edge of Night", "Sterak's Gage"],
            ["Sunfire Cape", "Evenshroud", "Protector's Vow"],
            tier="S",
            notes="True Damage Freestyle Akali + Yasuo/Yone Slayer omnivamp frontline; Ekko absorbs damage.",
        ),
        make_comp(
            "classical_jhin_vladimir",
            "Classical Encore Jhin & Vladimir",
            "ad_ap_flex",
            "fast_8",
            ["B.F. Sword", "Sparring Gloves", "Needlessly Large Rod", "Giant's Belt", "Chain Vest"],
            [("Classical", 6), ("Encore", 2), ("Frontman", 2), ("Arcanist", 2)],
            ["Katarina", "Nasus", "Renata Glasc", "Samira", "Varus"],
            ["Thresh", "Swain", "Ekko", "Lulu"],
            ["Jhin", "Vladimir", "Thresh", "Renata Glasc", "Samira", "Nasus", "Swain", "Yuumi", "Taliyah"],
            "Jhin", "Vladimir", "Thresh",
            ["Infinity Edge", "Giant Slayer", "Deathblade"],
            ["Hextech Gunblade", "Archangel's Staff", "Jeweled Gauntlet"],
            ["Warmog's Armor", "Gargoyle Stoneplate", "Redemption" if "Redemption" in item_by_en else "Spirit Visage"],
            tier="A",
            notes="6 Classical armor/MR/scaling; Jhin 4-shot AD burst + Vladimir sustain + Thresh frontline stun.",
        ),
        make_comp(
            "gufeng_xayah_leesin",
            "Gu Feng Hitmaker Xayah & Lee Sin",
            "ad_caster",
            "fast_9",
            ["B.F. Sword", "Tear Of The Goddess", "Sparring Gloves", "Chain Vest", "Giant's Belt"],
            [("Gu Feng", 4), ("Hitmaker", 2), ("Prodigy", 2), ("Bodyguard", 2)],
            ["Tristana", "Jax", "Lillia", "Nasus"],
            ["Senna", "Alune", "Ekko", "Leona"],
            ["Xayah", "Wukong", "Lee Sin", "Janna", "Miss Fortune", "Alune", "Leona", "K'Sante", "Jax"],
            "Xayah", "Lee Sin", "Wukong",
            ["Spear of Shojin", "Infinity Edge", "Last Whisper"],
            ["Bloodthirster", "Sterak's Gage", "Titan's Resolve"],
            ["Warmog's Armor", "Protector's Vow", "Dragon's Claw"],
            tier="S",
            notes="Gu Feng 4 stat aura + Xayah Hitmaker AoE + Lee Sin/Wukong frontline.",
        ),
        make_comp(
            "illbeats_draven_yuumi",
            "Illbeats Encore Draven & Yuumi",
            "ad_ap_reroll",
            "reroll_7",
            ["B.F. Sword", "Recurve Bow", "Tear Of The Goddess", "Needlessly Large Rod", "Chain Vest"],
            [("Illbeats", 4), ("Encore", 2), ("Juggernaut", 4), ("Trickshot", 2)],
            ["Illaoi", "Taric", "Ashe", "Zoe"],
            ["Draven", "Braum", "Lucian", "Swain", "Amumu"],
            ["Draven", "Yuumi", "Braum", "Illaoi", "Taliyah", "Zac", "Vi", "Yorick", "Vayne"],
            "Draven", "Yuumi", "Braum",
            ["Guinsoo's Rageblade", "Infinity Edge", "Last Whisper"],
            ["Blue Buff", "Jeweled Gauntlet", "Hextech Gunblade"],
            ["Warmog's Armor", "Gargoyle Stoneplate", "Bramble Vest"],
            tier="A",
            notes="Roll at Lv7 for Draven 3* + Braum 3*, cap with Yuumi + Taliyah Encore & Zac Juggernaut.",
        ),
        make_comp(
            "hyperpop_teemo_tristana",
            "Hyperpop Reroll Tristana Ziggs Kobuko & Teemo",
            "flex",
            "reroll_6",
            ["Recurve Bow", "Tear Of The Goddess", "B.F. Sword", "Needlessly Large Rod", "Chain Vest", "Negatron Cloak"],
            [("Hyperpop", 5), ("Frontman", 2), ("Hitmaker", 2), ("Arcanist", 2)],
            ["Kobuko", "Ziggs", "Lulu", "Tristana"],
            ["Galio", "Bard", "Lucian", "Swain"],
            ["Tristana", "Ziggs", "Kobuko", "Lulu", "Teemo", "Galio", "Bard", "Lucian", "Nunu & Willump"],
            "Tristana", "Ziggs", "Kobuko",
            ["Spear of Shojin", "Infinity Edge", "Giant Slayer"],
            ["Guinsoo's Rageblade", "Archangel's Staff", "Jeweled Gauntlet"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Spirit Visage"],
            tier="A",
            notes="R&D #221: True Top-1 Hyperpop reroll_6 (3* Tristana/Ziggs/Kobuko/Lulu -> 900 Hype Teemo unlock + Galio/Bard/Lucian Jazz splash; no locked Jinx trap).",
        ),
        make_comp(
            "jazz_smeech_bard_reroll",
            "Jazz Slayer Smeech & Miss Fortune",
            "melee_fighter",
            "fast_9",
            ["B.F. Sword", "Chain Vest", "Negatron Cloak", "Sparring Gloves", "Recurve Bow"],
            [("Jazz", 4), ("Slayer", 4), ("Hitmaker", 2), ("Swiftstriker", 2)],
            ["Olaf", "Kayn", "Ashe", "Camille"],
            ["Bard", "Galio", "Lucian", "Viego"],
            ["Smeech", "Miss Fortune", "Galio", "Bard", "Lucian", "Yasuo", "Yone", "Viego", "Zeri"],
            "Smeech", "Miss Fortune", "Galio",
            ["Bloodthirster", "Titan's Resolve", "Sterak's Gage"],
            ["Spear of Shojin", "Infinity Edge", "Last Whisper"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Sunfire Cape"],
            tier="S",
            notes="Jazz multi-trait bonus stacking + 7-cost Smeech assassin/slayer cleanup.",
        ),
        make_comp(
            "boyband_rakan_choreographer",
            "Boy Band Choreographer Rakan & Nidalee",
            "ap_assassin",
            "fast_9",
            ["Sparring Gloves", "Needlessly Large Rod", "Tear Of The Goddess", "B.F. Sword", "Chain Vest"],
            [("Choreographer", 5), ("Beach Pop", 3), ("Boy Band", 1), ("Mariachi", 1)],
            ["Renata Glasc", "Lulu", "Katarina", "Lillia"],
            ["Syndra", "Viego", "Ahri", "Ekko"],
            ["Rakan", "Nidalee", "Ahri", "Garen", "Syndra", "Taliyah", "Zac", "Yuumi", "Vi"],
            "Rakan", "Nidalee", "Garen",
            ["Hand Of Justice", "Jeweled Gauntlet", "Edge of Night"],
            ["Spear of Shojin", "Jeweled Gauntlet", "Hextech Gunblade"],
            ["Warmog's Armor", "Bramble Vest", "Dragon's Claw"],
            tier="S",
            notes="High-cap Lv9 Choreographer board anchored by 7-cost Rakan + 5-cost Nidalee + Garen.",
        ),
        make_comp(
            "producer_sona_collab_flex",
            "Prismatic 7-Cost Producer Sona & Baron",
            "legendary_flex",
            "fast_9",
            ["Tear Of The Goddess", "Recurve Bow", "Needlessly Large Rod", "B.F. Sword", "Giant's Belt"],
            [("Producer", 1), ("One Monster Band", 1), ("Record Mogul", 1), ("Prodigy", 2)],
            ["Zoe", "Taric", "Lillia", "Kennen"],
            ["Alune", "Ekko", "Leona", "Malzahar", "Alistar"],
            ["Sona", "Baron Nashor", "Rakan", "Smeech", "Dr. Mundo", "Janna", "Alune", "Rell", "Vladimir"],
            "Sona", "Baron Nashor", "Dr. Mundo",
            ["Spear of Shojin", "Guinsoo's Rageblade", "Rabadon's Deathcap"],
            ["Bloodthirster", "Sterak's Gage", "Titan's Resolve"],
            ["Warmog's Armor", "Dragon's Claw", "Gargoyle Stoneplate"],
            tier="S",
            notes="Ultra-capped Lv9/10 Prismatic Tour 7-cost & 5-cost board.",
        ),
        make_comp(
            "8bit_hitmaker_missfortune",
            "8-Bit Hitmaker Miss Fortune & Xayah",
            "ad_caster",
            "fast_8",
            ["B.F. Sword", "Sparring Gloves", "Recurve Bow", "Chain Vest", "Giant's Belt"],
            [("8-Bit", 1), ("Hitmaker", 4), ("Encore", 2), ("Bodyguard", 2)],
            ["Tristana", "Lucian", "Jax", "Nasus"],
            ["Senna", "Jinx", "Galio", "Leona"],
            ["Miss Fortune", "Xayah", "Jinx", "Lucian", "Taliyah", "Galio", "Leona", "K'Sante", "Wukong"],
            "Miss Fortune", "Xayah", "Leona",
            ["Spear of Shojin", "Infinity Edge", "Giant Slayer"],
            ["Last Whisper", "Guinsoo's Rageblade", "Deathblade"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Evenshroud"],
            tier="A",
            notes="4 Hitmaker backline AD damage stacking 8-Bit high-score cashouts.",
        ),
        make_comp(
            "edm_juggernaut_vi_jax",
            "EDM Juggernaut Vi & Kayle",
            "melee_fighter",
            "fast_8",
            ["B.F. Sword", "Recurve Bow", "Chain Vest", "Giant's Belt", "Negatron Cloak"],
            [("EDM", 2), ("Juggernaut", 4), ("Swiftstriker", 3), ("Bodyguard", 2)],
            ["Jax", "Olaf", "Taric", "Yunara"],
            ["Braum", "Ekko", "Locke", "Kayle"],
            ["Vi", "Jax", "Yorick", "Zac", "Kayle", "Locke", "Zeri", "Braum", "Leona"],
            "Vi", "Kayle", "Yorick",
            ["Bloodthirster", "Sterak's Gage", "Titan's Resolve"],
            ["Guinsoo's Rageblade", "Hextech Gunblade", "Archangel's Staff"],
            ["Warmog's Armor", "Sunfire Cape", "Dragon's Claw"],
            tier="A",
            notes="EDM Vi + Jax frequency sync with 4 Juggernaut DR and Kayle/Zeri Swiftstriker DPS.",
        ),
        make_comp(
            "slayer_yone_yasuo_carry",
            "6 Slayer Heartsteel Yone & Yasuo",
            "ad_melee",
            "fast_8",
            ["B.F. Sword", "Chain Vest", "Sparring Gloves", "Recurve Bow", "Negatron Cloak"],
            [("Slayer", 6), ("Heartsteel", 3), ("Bodyguard", 2), ("Manager", 2)],
            ["Kayn", "Katarina", "Camille", "Lillia", "Qiyana"],
            ["Briar", "Viego", "K'Sante", "Amumu", "Ekko"],
            ["Yone", "Yasuo", "Leona", "Dr. Mundo", "Viego", "Briar", "K'Sante", "Camille", "Kayn", "Smeech"],
            "Yone", "Yasuo", "Leona",
            ["Bloodthirster", "Titan's Resolve", "Edge of Night"],
            ["Hand Of Justice", "Titan's Resolve", "Infinity Edge"],
            ["Warmog's Armor", "Gargoyle Stoneplate", "Evenshroud"],
            tier="S",
            notes="Modeled on Ranked Top-1 lobby leaders Levi & Mew Nef: 6 Slayer AS/Omnivamp + 3 Heartsteel Bias Selector on Yone + 2 Bodyguard + 2 Manager + Mundo Record Contract, zero 5-cost unlock lock.",
        ),
        make_comp(
            "swiftstriker_kayle_jazz",
            "Swiftstriker Jazz Kayle & Mel",
            "ap_caster",
            "fast_8",
            ["Recurve Bow", "Needlessly Large Rod", "Giant's Belt", "Chain Vest", "Tear Of The Goddess"],
            [("Swiftstriker", 3), ("Jazz", 3), ("Pentakill", 3), ("Rock", 3), ("Frontman", 2)],
            ["Olaf", "Gnar", "Ziggs", "Kennen"],
            ["Bard", "Galio", "Swain", "Viego"],
            ["Kayle", "Mel", "Yorick", "Locke", "Smeech", "Bard", "Galio", "Swain", "Olaf"],
            "Kayle", "Mel", "Yorick",
            ["Guinsoo's Rageblade", "Jeweled Gauntlet", "Striker's Flail"],
            ["Spear of Shojin", "Morellonomicon", "Void Staff"],
            ["Gargoyle Stoneplate", "Spirit Visage", "Warmog's Armor"],
            tier="S",
            notes="MetaTFT #1 Set 19 comp (avg 4.26, 62k games): Lv8 Kayle Swiftstriker carry + Yorick/Swain/Galio frontline + Mel/Locke/Smeech Jazz cap.",
        ),
        make_comp(
            "juggernaut_ashe_beachpop",
            "Beach Pop Juggernaut Ashe Reroll",
            "ad_reroll",
            "reroll_6",
            ["Recurve Bow", "B.F. Sword", "Giant's Belt", "Needlessly Large Rod", "Tear Of The Goddess"],
            [("Juggernaut", 4), ("Beach Pop", 3), ("Swiftstriker", 2), ("Arcanist", 2)],
            ["Taric", "Ziggs", "Ashe", "Annie"],
            ["Lulu", "Syndra", "Braum", "Ekko"],
            ["Ashe", "Annie", "Lulu", "Syndra", "Taric", "Yorick", "Zac", "Ziggs"],
            "Ashe", "Lulu", "Annie",
            ["Deathblade", "Infinity Edge", "Last Whisper"],
            ["Archangel's Staff", "Blue Buff", "Spear of Shojin"],
            ["Crownguard", "Gargoyle Stoneplate", "Warmog's Armor"],
            tier="S",
            notes="MetaTFT #2 Set 19 comp (avg 4.27, 21k games): Lv6 slow-roll Ashe 3* + Annie 3* + Lulu 3* behind 4 Juggernaut & Beach Pop instruments.",
        ),
        make_comp(
            "bodyguard_jax_reroll",
            "6 Bodyguard EDM Jax Reroll",
            "melee_reroll",
            "reroll_6",
            ["B.F. Sword", "Tear Of The Goddess", "Chain Vest", "Recurve Bow", "Giant's Belt"],
            [("Bodyguard", 6), ("EDM", 2), ("K/DA", 2), ("Juggernaut", 2)],
            ["Kennen", "Lillia", "Jax", "Nasus"],
            ["Seraphine", "K'Sante", "Ekko", "Olaf"],
            ["Jax", "Seraphine", "Leona", "K'Sante", "Nasus", "Lillia", "Kennen", "Vi"],
            "Jax", "Seraphine", "Leona",
            ["Bloodthirster", "Spear of Shojin", "Titan's Resolve"],
            ["Morellonomicon", "Spear of Shojin", "Void Staff"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Spirit Visage"],
            tier="S",
            notes="MetaTFT #3 Set 19 comp (avg 4.27, 48k games): Lv6 slow-roll Jax 3* + Seraphine 3* inside 6 Bodyguard shield wall, cap with Leona + Vi EDM.",
        ),
        make_comp(
            "renegade_qiyana_reroll",
            "Renegade True Damage Qiyana Reroll",
            "ad_melee_reroll",
            "reroll_6",
            ["B.F. Sword", "Sparring Gloves", "Chain Vest", "Tear Of The Goddess", "Giant's Belt"],
            [("Renegade", 3), ("True Damage", 3), ("Juggernaut", 2), ("Bodyguard", 2)],
            ["Kennen", "Qiyana", "Gragas", "Kayn"],
            ["Ekko", "Evelynn", "K'Sante", "Senna"],
            ["Qiyana", "Graves", "Ekko", "Evelynn", "Gragas", "K'Sante", "Kennen", "Yasuo"],
            "Qiyana", "Graves", "Ekko",
            ["Deathblade", "Edge of Night", "Hand Of Justice"],
            ["Infinity Edge", "Last Whisper", "Striker's Flail"],
            ["Gargoyle Stoneplate", "Warmog's Armor", "Spirit Visage"],
            tier="S",
            notes="MetaTFT S-tier Lv6 reroll (avg 4.37, 45k games): Qiyana 3* assassin burst with True Damage Bling + Graves/Evelynn Renegade + Ekko frontline.",
        ),
        make_comp(
            "renegade_aurora_alistar",
            "Country Renegade Aurora & Locke",
            "ap_caster",
            "fast_8",
            ["Chain Vest", "Tear Of The Goddess", "Needlessly Large Rod", "Sparring Gloves", "Giant's Belt"],
            [("Rock", 3), ("Renegade", 2), ("Jazz", 2), ("Swiftstriker", 2), ("Frontman", 2)],
            ["Olaf", "Varus", "Ziggs", "Camille"],
            ["Swain", "Galio", "Bard", "Ekko"],
            ["Aurora", "Locke", "Alistar", "Mel", "Pyke", "Swain", "Galio", "Bard"],
            "Aurora", "Locke", "Alistar",
            ["Jeweled Gauntlet", "Spear of Shojin", "Striker's Flail"],
            ["Hand Of Justice", "Jeweled Gauntlet", "Edge of Night"],
            ["Protector's Vow", "Gargoyle Stoneplate", "Warmog's Armor"],
            tier="S",
            notes="MetaTFT S-tier Lv8 push (avg 4.39, 52k games): Protector's Vow Alistar Country frontline + Aurora AP carry + Locke/Pyke Renegade & Mel flex.",
        ),
    ]

    new_by_id = {nc["id"]: nc for nc in new_comp_specs}
    all_comps = [new_by_id.get(c["id"], c) for c in existing_comps]
    seen_ids = {c["id"] for c in all_comps}
    for nc in new_comp_specs:
        if nc["id"] not in seen_ids:
            all_comps.append(nc)
            seen_ids.add(nc["id"])

    # -----------------------------------------------------------------------
    # 1b. Load Live MetaTFT Set 19 Datasets (1.08M+ games) if present
    # -----------------------------------------------------------------------
    METATFT_DIR = DATA / "metatft"
    item_by_api = {it["apiName"]: it for it in items if it.get("apiName")}
    aug_by_api = {a["apiName"]: a for a in augs if a.get("apiName")}
    mt_aug_tier_by_api: Dict[str, str] = {}
    mt_aug_tier_by_en: Dict[str, str] = {}
    mt_comp_clusters: Dict[str, Dict[str, Any]] = {}
    mt_comp_augs: Dict[str, List[Tuple[str, str]]] = {}
    mt_first_carousel: Dict[str, List[str]] = {}
    mt_unit_items: Dict[str, Dict[str, Any]] = {}
    mt_positions_raw: List[Dict[str, Any]] = []
    mt_item_stats_raw: List[Dict[str, Any]] = []

    if METATFT_DIR.exists():
        p_at = METATFT_DIR / "augments_tiers.json"
        if p_at.exists():
            at_doc = load_json(p_at)
            for tier_grp in (((at_doc.get("content") or {}).get("content") or {}).get("tierList") or []):
                tlbl = str(tier_grp.get("label") or "").strip().upper()
                if tlbl not in ("S", "A", "B", "C", "D"):
                    continue
                for entry in (tier_grp.get("content") or []):
                    aid = str(entry.get("id") or "")
                    if aid:
                        mt_aug_tier_by_api[aid] = tlbl
                        if aid in aug_by_api and aug_by_api[aid].get("en_name"):
                            mt_aug_tier_by_en[aug_by_api[aid]["en_name"].strip()] = tlbl

        p_cd = METATFT_DIR / "comps_data.json"
        if p_cd.exists():
            cd_res = load_json(p_cd).get("results") or {}
            cd_details = (cd_res.get("data") or {}).get("cluster_details") or {}
            cd_games = cd_res.get("games") or {}
            for cid_m, det in cd_details.items():
                g_arr = cd_games.get(str(cid_m)) or []
                g0 = g_arr[0] if g_arr else {}
                u_apis = {x.strip() for x in str(det.get("units_string") or "").split(",") if x.strip()}
                mt_comp_clusters[str(cid_m)] = {
                    "cluster_id": str(cid_m),
                    "units": u_apis,
                    "avg": float(g0.get("avg") or 4.5),
                    "count": int(g0.get("count") or 0),
                }

        p_cat = METATFT_DIR / "comp_augment_tiers.json"
        if p_cat.exists():
            cat_res = load_json(p_cat).get("results") or {}
            for cid_m, rec in cat_res.items():
                lst = []
                for ae in (rec.get("augments") or []):
                    aid = str(ae.get("id") or "")
                    atier = str(ae.get("tier") or "B").upper()
                    if aid in aug_by_api and aug_by_api[aid].get("en_name"):
                        lst.append((aug_by_api[aid]["en_name"].strip(), atier))
                mt_comp_augs[str(cid_m)] = lst

        p_fc = METATFT_DIR / "first_carousel.json"
        if p_fc.exists():
            fc_res = load_json(p_fc).get("results") or {}
            for cid_m, rows_fc in fc_res.items():
                comps_fc = []
                for rfc in (rows_fc or []):
                    it_api = str(rfc.get("items") or "")
                    if "Component_" in it_api and it_api in item_by_api:
                        en_c = item_by_api[it_api]["en_name"]
                        if en_c not in comps_fc:
                            comps_fc.append(en_c)
                mt_first_carousel[str(cid_m)] = comps_fc[:5]

        p_ui = METATFT_DIR / "unit_items_processed.json"
        if p_ui.exists():
            mt_unit_items = (load_json(p_ui).get("units") or {})

        p_pos = METATFT_DIR / "positions.json"
        if p_pos.exists():
            mt_positions_raw = list(load_json(p_pos).get("positions") or [])

        p_ist = METATFT_DIR / "items_stats.json"
        if p_ist.exists():
            mt_item_stats_raw = list(load_json(p_ist).get("results") or [])

    # -----------------------------------------------------------------------
    # 2. All 367 / 367 Augments Scored (MetaTFT Challenger Tiers + Trap Floor)
    # -----------------------------------------------------------------------
    old_aug_scores = dict(old_strat.get("augment_scores") or {})
    new_aug_scores: Dict[str, Any] = {}
    METATFT_AUG_TIER_SCORE = {"S": 93.0, "A": 84.0, "B": 75.0, "C": 65.0, "D": 54.0}

    def infer_aug_category(tags: List[str], desc: str, traits_l: List[str]) -> str:
        tstr = " ".join(tags).lower()
        dl = desc.lower()
        if traits_l or "crest" in dl or "crown" in dl or "ấn" in dl:
            return "trait"
        if "economic" in tstr or any(w in dl for w in ("vàng", "lượt đổi", "xp", "kinh nghiệm", "lợi tức")):
            return "econ"
        if "grantsitems" in tstr or any(w in dl for w in ("trang bị", "gói trang bị", "tạo tác", "ánh sáng", "búa rèn")):
            return "item"
        if any(w in dl for w in ("reroll", "1 vàng", "2 vàng", "3 vàng", "sao chép")):
            return "reroll"
        return "combat"

    def infer_aug_score(a: Dict[str, Any]) -> float:
        rarity = (a.get("rarity") or "Gold").strip()
        tags = a.get("tags") or []
        desc = a.get("desc") or ""
        dl = desc.lower()
        t_list = [tr_en(t) for t in (a.get("associatedTraits") or [])]

        base = {"Silver": 71.0, "Gold": 76.0, "Prismatic": 81.0}.get(rarity, 74.0)
        # Positive universal signals
        if t_list:
            base += 4.0  # Trait crest / crown / synergy augments
        if any(w in dl for w in ("vương miện", "xẻng vàng", "chảo vàng", "số lượng tướng tối đa", "+1")):
            base += 6.0
        if any(w in dl for w in ("trang bị hoàn chỉnh", "ánh sáng", "tạo tác", "gói trang bị")):
            base += 5.5
        if any(w in dl for w in ("lượt đổi miễn phí", "xp", "vàng", "kinh nghiệm")):
            base += 4.5
        if any(w in dl for w in ("hút máu", "chống chịu", "lá chắn", "hồi máu", "sát thương", "tốc độ đánh", "chí mạng")):
            base += 3.5
        if "RandomAugment" in " ".join(tags):
            base -= 3.0  # High variance blind boxes slightly lower floor
        if "ExcludeTockers" in " ".join(tags) and "tái tạo" in dl:
            base -= 2.0
        return round(max(58.0, min(97.0, base)), 1)

    trap_aug_score_overrides = {
        "Going Long": 48.0,
        "Cluttered Mind": 54.0,
        "Clear Mind": 52.0,
        "What The Forge": 50.0,
        "Cruel Pact": 45.0,
        "Cursed Crown": 48.0,
        "NO SCOUT NO PIVOT": 40.0,
        "Recombobulator": 42.0,
        "Solo Leveling": 42.0,
        "Hard Bargain": 52.0,
        "Build A Bud": 62.0,
        "Axe Crescendo": 55.0,
        "Bite Marks": 55.0,
        "Dancin' n' Prancin'": 55.0,
        "He's Electric": 55.0,
        "Lifeguard on Duty": 55.0,
        "Punch Line": 55.0,
        "Tibbers! I Can't See the Stage": 56.0,
    }
    for a in augs:
        en = (a.get("en_name") or "").strip()
        if not en:
            continue
        rarity = a.get("rarity") or "Gold"
        assoc_traits = [tr_en(t) for t in (a.get("associatedTraits") or [])]
        cat = infer_aug_category(a.get("tags") or [], a.get("desc") or "", assoc_traits)
        existing = old_aug_scores.get(en)
        api_a = str(a.get("apiName") or "")
        mt_tier = mt_aug_tier_by_api.get(api_a) or mt_aug_tier_by_en.get(en)
        if en in trap_aug_score_overrides:
            sc = trap_aug_score_overrides[en]
        elif mt_tier in METATFT_AUG_TIER_SCORE:
            rar_adj = 1.5 if rarity == "Prismatic" else (0.5 if rarity == "Gold" else 0.0)
            sc = round(min(97.0, METATFT_AUG_TIER_SCORE[mt_tier] + rar_adj), 1)
        elif isinstance(existing, dict):
            sc = float(existing.get("score") or infer_aug_score(a))
            cat = existing.get("category") or cat
        elif isinstance(existing, (int, float)):
            sc = float(existing)
        else:
            sc = infer_aug_score(a)
        tier = mt_tier if (mt_tier and en not in trap_aug_score_overrides) else (
            "S" if sc >= 86 else ("A" if sc >= 78 else ("B" if sc >= 69 else "C"))
        )
        new_aug_scores[en] = {
            "score": sc,
            "tier": tier,
            "metatft_tier": mt_tier,
            "rarity": rarity,
            "category": cat,
            "traits": assoc_traits,
            "rounds": list(a.get("rounds") or []),
            "apiName": a.get("apiName"),
        }

    # -----------------------------------------------------------------------
    # 3. Complete BiS Item Table for ALL 45 Playable 4/5/7-Cost Champions
    # -----------------------------------------------------------------------
    # Start with handcrafted overrides from all 16 comps + exact specialist units,
    # then fill every remaining 4/5/7-cost from real role/range/mana stats.
    unit_bis: Dict[str, Dict[str, Any]] = {}
    special_bis_overrides: Dict[str, Tuple[str, List[str], List[str]]] = {
        "DA_Jhin19": ("ad", ["Infinity Edge", "Giant Slayer", "Deathblade"], ["Last Whisper", "Guardbreaker" if "Guardbreaker" in item_by_en else "Striker's Flail"]),
        "DA_Smeech19": ("fighter", ["Bloodthirster", "Titan's Resolve", "Sterak's Gage"], ["Hand Of Justice", "Edge of Night"]),
        "DA_Sona19": ("ap", ["Spear of Shojin", "Guinsoo's Rageblade", "Rabadon's Deathcap"], ["Archangel's Staff", "Hextech Gunblade"]),
        "DA_Locke19": ("ap_fighter", ["Hand Of Justice", "Jeweled Gauntlet", "Edge of Night"], ["Bloodthirster", "Crownguard"]),
        "DA_BaronNashor19": ("fighter", ["Bloodthirster", "Sterak's Gage", "Titan's Resolve"], ["Warmog's Armor", "Hand Of Justice"]),
        "DA_Rakan19": ("ap_fighter", ["Hand Of Justice", "Jeweled Gauntlet", "Edge of Night"], ["Ionic Spark", "Crownguard"]),
        "DA_AkaliKDA19": ("ad_fighter", ["Hand Of Justice", "Infinity Edge", "Titan's Resolve"], ["Bloodthirster", "Edge of Night"]),
        "DA_Akali_TrueDamage19": ("fighter", ["Hand Of Justice", "Bloodthirster", "Titan's Resolve"], ["Edge of Night", "Jeweled Gauntlet"]),
        "DA_Aphelios19": ("ad", ["Guinsoo's Rageblade", "Infinity Edge", "Last Whisper"], ["Giant Slayer", "Spear of Shojin"]),
        "DA_TwistedFate19": ("ap", ["Guinsoo's Rageblade", "Statikk Shiv" if "Statikk Shiv" in item_by_en else "Void Staff", "Jeweled Gauntlet"], ["Spear of Shojin", "Hextech Gunblade"]),
        "DA_Kayle19": ("ap", ["Guinsoo's Rageblade", "Hextech Gunblade", "Archangel's Staff"], ["Jeweled Gauntlet", "Giant Slayer"]),
        "DA_Vayne19": ("ad", ["Guinsoo's Rageblade", "Infinity Edge", "Last Whisper"], ["Giant Slayer", "Deathblade"]),
        "DA_Mel19": ("ap", ["Blue Buff", "Jeweled Gauntlet", "Rabadon's Deathcap"], ["Hextech Gunblade", "Nashor's Tooth"]),
        "DA_19_Ahri": ("ap", ["Blue Buff", "Jeweled Gauntlet", "Hextech Gunblade"], ["Rabadon's Deathcap", "Nashor's Tooth"]),
        "DA_Yuumi19": ("ap", ["Blue Buff", "Jeweled Gauntlet", "Hextech Gunblade"], ["Archangel's Staff", "Void Staff"]),
        "DA_Taliyah19": ("ap", ["Blue Buff", "Jeweled Gauntlet", "Rabadon's Deathcap"], ["Hextech Gunblade", "Void Staff"]),
        "DA_Zeri19": ("ad_ap", ["Spear of Shojin", "Guinsoo's Rageblade", "Jeweled Gauntlet"], ["Infinity Edge", "Giant Slayer"]),
        "DA_Nunu19": ("tank", ["Warmog's Armor", "Dragon's Claw", "Sunfire Cape"], ["Ionic Spark", "Bramble Vest"]),
        "DA_Alistar19": ("tank", ["Warmog's Armor", "Gargoyle Stoneplate", "Dragon's Claw"], ["Sunfire Cape", "Bramble Vest"]),
        "DA_Zac19": ("tank", ["Warmog's Armor", "Gargoyle Stoneplate", "Sunfire Cape"], ["Dragon's Claw", "Protector's Vow"]),
        "DA_DrMundo19": ("tank", ["Warmog's Armor", "Dragon's Claw", "Gargoyle Stoneplate"], ["Bramble Vest", "Spirit Visage"]),
        "DA_Leona19": ("tank", ["Gargoyle Stoneplate", "Warmog's Armor", "Dragon's Claw"], ["Bramble Vest", "Protector's Vow"]),
        "DA_Thresh19": ("tank", ["Warmog's Armor", "Gargoyle Stoneplate", "Protector's Vow"], ["Dragon's Claw", "Sunfire Cape"]),
        "DA_Yorick19": ("tank", ["Warmog's Armor", "Sunfire Cape", "Gargoyle Stoneplate"], ["Bloodthirster", "Titan's Resolve"]),
        "DA_Wukong19": ("tank", ["Warmog's Armor", "Protector's Vow", "Dragon's Claw"], ["Gargoyle Stoneplate", "Evenshroud"]),
        "DA_Shyvana19": ("tank", ["Warmog's Armor", "Gargoyle Stoneplate", "Ionic Spark"], ["Dragon's Claw", "Sunfire Cape"]),
        "DA_Rell19": ("tank", ["Gargoyle Stoneplate", "Warmog's Armor", "Crownguard"], ["Dragon's Claw", "Bramble Vest"]),
        "DA_Garen19": ("tank", ["Warmog's Armor", "Bramble Vest", "Dragon's Claw"], ["Bloodthirster", "Sterak's Gage"]),
    }

    # -----------------------------------------------------------------------
    # 3. Complete BiS Item Table for ALL 95 Playable Set 19 Champions (1..7c)
    #    Powered by live MetaTFT unit_items_processed.json (1.08M games) + role fallback!
    # -----------------------------------------------------------------------
    SKIP_BIS_APIS = {"DA_ThiefsGloves", "DA_TacticiansCrown", "DA_TacticiansCape", "DA_TacticiansShield"}
    craftable_item_apis = {
        it["apiName"]
        for it in items
        if it.get("apiName")
        and it.get("en_name")
        and len(it.get("composition") or []) == 2
        and "emblem" not in str(it.get("en_name") or "").lower()
        and it["apiName"] not in SKIP_BIS_APIS
    }

    for c in champs:
        api = c.get("apiName") or ""
        if not (api.startswith("DA_") and c.get("traits") and c.get("cost") in (1, 2, 3, 4, 5, 7)):
            continue
        role = (c.get("role") or "").replace("DA_Role_", "")
        st = c.get("stats") or {}
        rng = int(st.get("range") or 1)
        max_mana = int(st.get("mana") or 60)

        # Fallback role/mana BiS
        if api in special_bis_overrides:
            rtag, fb_bis, fb_alts = special_bis_overrides[api]
        elif "Tank" in role:
            rtag = "tank"
            fb_bis = ["Warmog's Armor", "Gargoyle Stoneplate", "Dragon's Claw"]
            fb_alts = ["Bramble Vest", "Sunfire Cape", "Protector's Vow"]
        elif "Fighter" in role or "Assassin" in role or rng <= 2:
            rtag = "fighter"
            fb_bis = ["Bloodthirster", "Titan's Resolve", "Sterak's Gage"]
            fb_alts = ["Hand Of Justice", "Edge of Night", "Quicksilver"]
        elif "Attack" in role:
            rtag = "ad"
            fb_bis = ["Spear of Shojin" if max_mana >= 60 else "Infinity Edge", "Last Whisper", "Guinsoo's Rageblade"]
            fb_alts = ["Giant Slayer", "Deathblade", "Striker's Flail"]
        else:
            rtag = "ap"
            mana_item = "Blue Buff" if max_mana <= 45 else "Spear of Shojin"
            fb_bis = [mana_item, "Jeweled Gauntlet", "Hextech Gunblade"]
            fb_alts = ["Rabadon's Deathcap", "Archangel's Staff", "Void Staff"]

        mt_u = mt_unit_items.get(api)
        mt_craft_en: List[str] = []
        if isinstance(mt_u, dict) and int(mt_u.get("count") or 0) >= 300:
            for it_e in (mt_u.get("items") or []):
                it_a = str(it_e.get("itemName") or "")
                if it_a in craftable_item_apis and it_a in item_by_api:
                    en_i = item_by_api[it_a]["en_name"]
                    if en_i not in mt_craft_en:
                        mt_craft_en.append(en_i)
        if len(mt_craft_en) >= 3:
            bis = mt_craft_en[:3]
            alts = mt_craft_en[3:7] or [x for x in (fb_bis + fb_alts) if x not in bis][:4]
        else:
            bis = list(mt_craft_en) + [x for x in fb_bis if x not in mt_craft_en]
            bis = bis[:3]
            alts = [x for x in (fb_bis + fb_alts) if x not in bis][:4]

        rec: Dict[str, Any] = {
            "apiName": api,
            "en_name": c["en_name"],
            "cost": int(c["cost"]),
            "role": role,
            "role_tag": rtag,
            "bis_items": [x["en_name"] for x in item_objs(bis)],
            "alt_items": [x["en_name"] for x in item_objs(alts)],
        }
        if isinstance(mt_u, dict) and int(mt_u.get("count") or 0) > 0:
            rec["metatft_avg"] = round(float(mt_u.get("avg") or 4.5), 3)
            rec["metatft_pick"] = round(float(mt_u.get("pick") or 0.0), 4)
            rec["metatft_count"] = int(mt_u.get("count") or 0)
        unit_bis[api] = rec
        # Index by en_name too (prefer primary DA_ if duplicate like Akali)
        if c["en_name"] not in unit_bis:
            unit_bis[c["en_name"]] = rec

    # -----------------------------------------------------------------------
    # 3b. Set 19 Optimal Board Hex Positioning (MetaTFT positions.json)
    #     Strictly filtered to Set 19 champions (drops all DA_18_* Set 18 rows!)
    #     Cell mapping: cell_N (1..28) -> row=(N-1)//7 (0=back..3=front), col=(N-1)%7 (0=left..6=right)
    # -----------------------------------------------------------------------
    pos_by_unit_api: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pr in mt_positions_raw:
        u_api = str(pr.get("unit") or "")
        if u_api not in champ_by_api:
            continue
        pstr = str(pr.get("position") or "")
        if not pstr.startswith("cell_"):
            continue
        try:
            cnum = int(pstr.split("_", 1)[1])
        except ValueError:
            continue
        if not (1 <= cnum <= 28):
            continue
        pos_by_unit_api[u_api].append(
            {
                "row": (cnum - 1) // 7,
                "col": (cnum - 1) % 7,
                "cell": cnum,
                "win_rate": float(pr.get("win_rate") or 0.5),
                "count": int(pr.get("count") or 0),
            }
        )

    unit_positions: Dict[str, Dict[str, Any]] = {}
    for u_api, cells_u in pos_by_unit_api.items():
        tot_cnt = sum(x["count"] for x in cells_u)
        if tot_cnt <= 0:
            continue
        min_cell_cnt = max(400, int(tot_cnt * 0.015))
        valid_cells = [x for x in cells_u if x["count"] >= min_cell_cnt] or cells_u
        # Bayesian-smoothed winrate (prior 0.50 with weight 3000) + slight popularity anchor
        for x in valid_cells:
            x["score"] = round((x["win_rate"] * x["count"] + 0.50 * 3000.0) / (x["count"] + 3000.0), 5)
        valid_cells.sort(key=lambda x: (-x["score"], -x["count"]))
        top_hexes = [
            {"row": x["row"], "col": x["col"], "win_rate": round(x["win_rate"], 4), "count": x["count"]}
            for x in valid_cells[:6]
        ]
        c_obj_p = champ_by_api[u_api]
        prec = {
            "apiName": u_api,
            "en_name": c_obj_p["en_name"],
            "best_row": top_hexes[0]["row"],
            "best_col": top_hexes[0]["col"],
            "total_count": tot_cnt,
            "top_hexes": top_hexes,
        }
        unit_positions[u_api] = prec
        if c_obj_p["en_name"] not in unit_positions:
            unit_positions[c_obj_p["en_name"]] = prec

    # -----------------------------------------------------------------------
    # 3c. Set 19 Item Strength Stats (MetaTFT items_stats.json, Set 19 only)
    # -----------------------------------------------------------------------
    item_stats: Dict[str, Dict[str, Any]] = {}
    for ir in mt_item_stats_raw:
        i_api = str(ir.get("itemName") or "")
        if i_api not in item_by_api:
            continue
        places = ir.get("places") or []
        if len(places) != 8:
            continue
        tot_p = sum(int(v) for v in places)
        if tot_p < 200:
            continue
        avg_pl = sum((idx_p + 1) * int(v) for idx_p, v in enumerate(places)) / tot_p
        en_i = item_by_api[i_api]["en_name"]
        item_stats[en_i] = {
            "apiName": i_api,
            "en_name": en_i,
            "avg_placement": round(avg_pl, 3),
            "top4_rate": round(sum(int(v) for v in places[:4]) / tot_p, 4),
            "win_rate": round(int(places[0]) / tot_p, 4),
            "count": tot_p,
        }

    # -----------------------------------------------------------------------
    # 4. All 25/25 Encounters & 10/10 Charms Strategy Branches
    # -----------------------------------------------------------------------
    ENCOUNTER_RULES: Dict[str, Dict[str, Any]] = {
        "DA_19_5CostEncounter": {"tempo_bias": "fast_9", "econ_delta": 0, "notes": "1 5-cost deployed at 4-6; build around 5-cost trait/items."},
        "DA_19_GoldenGala": {"tempo_bias": "normal", "prismatic_lobby": False, "notes": "All augments Gold; value Gold S-tier trait/econ augments."},
        "DA_19_PrismaticParty": {"tempo_bias": "fast_9", "prismatic_lobby": True, "notes": "All augments Prismatic; high-cap comps & Level Up/econ spike."},
        "DA_19_AnvilComponents": {"tempo_bias": "normal", "extra_items": 2, "notes": "2 component anvils early -> slam BiS carry/tank items immediately."},
        "DA_19_CheaperLevels": {"tempo_bias": "fast_9", "xp_discount": 2, "notes": "Levels cost -2 XP; push Lv8/Lv9 aggressively for 5/7-cost flex."},
        "DA_19_Encounter_CompletedAnvil": {"tempo_bias": "normal", "extra_items": 1, "notes": "1 completed item anvil -> lock carry direction early."},
        "DA_19_CrescendoEncounter": {"tempo_bias": "fast_8", "notes": "Silver -> Gold -> Prismatic augments; save reroll for 4-2 Prismatic."},
        "DA_19_EmblemEnsemble": {"tempo_bias": "vertical", "emblems_start": 3, "notes": "3 random emblems -> hard-pivot to vertical comp matching emblems."},
        "DA_19_GoldenFinale": {"tempo_bias": "normal", "notes": "Final augment Gold."},
        "DA_19_GoldenPrelude": {"tempo_bias": "normal", "notes": "First augment Gold."},
        "DA_19_GoldSubscription": {"tempo_bias": "fast_9", "econ_bonus": 1, "notes": "Extra gold each stage -> greedy 50g econ & fast Lv8/9."},
        "DA_19_ItemForge": {"tempo_bias": "normal", "extra_items": 2, "notes": "2 random completed items + 2 Reforgers."},
        "DA_19_LastAugmentPrismatic": {"tempo_bias": "fast_8", "notes": "Final augment Prismatic; stabilize HP before 4-2 spike."},
        "DA_19_PrismaticOpener": {"tempo_bias": "fast_8", "notes": "First augment Prismatic -> prioritize high-impact 2-1 opener."},
        "DA_19_PrismaticTour": {"tempo_bias": "fast_9", "prismatic_lobby": True, "notes": "All Prismatic + 3 1-cost Prismatic Tour units."},
        "DA_19_RadiantItemEncounter": {"tempo_bias": "normal", "extra_items": 1, "notes": "Lucky Radiant Chest -> save best carry/tank slot for Radiant."},
        "DA_19_RerollSubscription": {"tempo_bias": "reroll", "free_rerolls": 1, "notes": "Free shop rerolls each stage -> favor reroll / pair upgrades."},
        "DA_19_SalvagerEncounter": {"tempo_bias": "normal", "extra_items": 1, "notes": "Salvager scissors + component after carousels; slam early for winstreak."},
        "DA_19_ScoutingParty": {"tempo_bias": "normal", "notes": "+1 augment reroll -> fish aggressively for S-tier augments."},
        "DA_19_ScuttleParty": {"tempo_bias": "fast_9", "econ_bonus": 2, "extra_items": 2, "notes": "Loot-rich crab PvE -> fast-9 legendary/7-cost flex."},
        "DA_19_StimmyEncounter": {"tempo_bias": "fast_8", "notes": "Cashout at 40 HP -> don't panic-roll at 45 HP; wait to collect cashout."},
        "DA_19_SuperstarEncounter": {"tempo_bias": "reroll", "notes": "Extra copy of starting champion every 2 combats -> easy 3* carry/tank."},
        "DA_19_UpgradedStart": {"tempo_bias": "winstreak", "notes": "2* starter -> push Lv4 at 2-1 and slam items for early winstreak."},
        "DA_19_2CostStart": {"tempo_bias": "winstreak", "notes": "Start with 2-cost unit -> flex around its traits."},
        "DA_19_3CostStart": {"tempo_bias": "winstreak", "notes": "Start with 3-cost unit -> build early board around it."},
    }

    encounters_map: Dict[str, Any] = {}
    for e in enc_data.get("encounters") or []:
        api = e["apiName"]
        rule = ENCOUNTER_RULES.get(api, {"tempo_bias": "normal", "notes": ""})
        encounters_map[api] = {
            "apiName": api,
            "en_name": e.get("en_name"),
            "name": e.get("name"),
            "desc": e.get("desc"),
            **rule,
        }

    # Baron Nashor One Monster Band instrument charms (priority: Riff Herald / Drum for frontline tankiness, Accordion / Trumpet / Cello for team aura)
    CHARM_PRIORITY = {
        "Riff Herald": (95, "frontline_summon", "Strongest standalone board summon + frontline disruption."),
        "Drum": (90, "attack_speed_aura", "Team AS/combat buff for Baron & backline carries."),
        "Trumpet": (85, "ad_ap_aura", "Team offensive stats."),
        "Accordion": (82, "mana_ap_aura", "Team casting utility."),
        "Cello": (80, "sustain_utility", "Utility/sustain instrument."),
    }
    charms_map: Dict[str, Any] = {}
    for c in enc_data.get("charms") or []:
        api = c["apiName"]
        en = (c.get("en_name") or "").strip()
        prio, role_eff, note = CHARM_PRIORITY.get(en, (75, "utility", ""))
        charms_map[api] = {
            "apiName": api,
            "en_name": en,
            "name": c.get("name"),
            "desc": c.get("desc"),
            "priority": prio,
            "effect": role_eff,
            "notes": note,
        }

    # -----------------------------------------------------------------------
    # 5. Real Empirical Priors (from dataset/learned_weights.json + valid logs)
    # -----------------------------------------------------------------------
    comp_pls: Dict[str, List[int]] = defaultdict(list)
    aug_pls: Dict[str, List[int]] = defaultdict(list)
    verified_path = BASE / "logs" / "verified_placements.json"
    verified_map = load_json(verified_path) if verified_path.exists() else {}
    for p in sorted((BASE / "logs").glob("smart_telemetry_*.jsonl")):
        mid = p.stem.replace("smart_telemetry_", "")
        lines = [ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            continue
        recs = []
        for ln in lines:
            try:
                recs.append(json.loads(ln))
            except Exception:
                pass
        if not recs:
            continue
        pl = verified_map.get(mid)
        if not (isinstance(pl, int) and 1 <= pl <= 8):
            pl = next((r.get("placement") for r in reversed(recs) if isinstance(r.get("placement"), int) and 1 <= r["placement"] <= 8), None)
        if not (isinstance(pl, int) and 1 <= pl <= 8):
            continue
        last = recs[-1]
        cid = last.get("target_comp")
        if cid:
            comp_pls[cid].append(pl)
        for ag in (last.get("held_augments") or []):
            aug_pls[ag].append(pl)

    learned_path = BASE / "dataset" / "learned_weights.json"
    learned_w = load_json(learned_path) if learned_path.exists() else {}
    empirical_priors = {
        "source": "local_verified_matches_only",
        "comps": {
            cid: {
                "matches": len(pls),
                "avg_placement": round(sum(pls) / len(pls), 2),
                "top4_rate": round(sum(1 for x in pls if x <= 4) / len(pls), 3),
                "win_rate": round(sum(1 for x in pls if x == 1) / len(pls), 3),
                "placements": pls,
            }
            for cid, pls in sorted(comp_pls.items())
        },
        "augments": {
            ag: {
                "matches": len(pls),
                "avg_placement": round(sum(pls) / len(pls), 2),
            }
            for ag, pls in sorted(aug_pls.items())
        },
        "learned_weights": learned_w,
    }

    # Normalize positioning_style, secondary_items, preferred_augments, & attach live MetaTFT cluster stats across ALL comps!
    CANONICAL_METATFT_CLUSTERS = {
        "classical_jhin_vladimir": "430000",
        "kda_choreographer_ahri": "430001",
        "rock_trickshot_ad": "430002",
        "slayer_yone_yasuo_carry": "430004",
        "illbeats_draven_yuumi": "430005",
        "swiftstriker_kayle_jazz": "430008",
        "bodyguard_jax_reroll": "430010",
        "hyperpop_teemo_tristana": "430012",
        "juggernaut_ashe_beachpop": "430015",
        "gufeng_xayah_leesin": "430022",
        "pentakill_juggernaut_bruiser": "430025",
        "ionic_spark_jinx_carry": "430028",
        "renegade_qiyana_reroll": "430037",
        "8bit_hitmaker_missfortune": "430040",
        "renegade_aurora_alistar": "430044",
    }
    item_api_by_en = {it.get("en_name"): it.get("apiName") for it in items if it.get("en_name") and it.get("apiName")}
    for cobj in all_comps:
        mc_rng = int((cobj.get("main_carry") or {}).get("range") or 4)
        if not cobj.get("positioning_style"):
            cobj["positioning_style"] = "front_row_tank" if mc_rng <= 2 else "back_corner_carry"
        if not cobj.get("secondary_items"):
            sc_api = (cobj.get("secondary_carry") or {}).get("apiName") or ""
            ub_sc = unit_bis.get(sc_api) or {}
            if ub_sc.get("bis_items"):
                cobj["secondary_items"] = [
                    {"en_name": inm, "apiName": item_api_by_en.get(inm, "")}
                    for inm in ub_sc["bis_items"][:3]
                ]
        # Match best MetaTFT cluster (pinned canonical flagship cluster or high-sample Jaccard + popularity)
        pinned_cid = CANONICAL_METATFT_CLUSTERS.get(cobj["id"])
        best_cl = mt_comp_clusters.get(pinned_cid) if pinned_cid else None
        if best_cl is None:
            late_apis_c = {u.get("apiName") for u in (cobj.get("late_units") or []) if u.get("apiName")}
            mc_api_c = (cobj.get("main_carry") or {}).get("apiName") or ""
            for min_n in (5000, 1500):
                best_cl_sc = 0.0
                for cl_rec in mt_comp_clusters.values():
                    if cl_rec["count"] < min_n or not cl_rec["units"]:
                        continue
                    ov = len(late_apis_c & cl_rec["units"])
                    jacc = ov / max(1, len(late_apis_c | cl_rec["units"])) + 0.08 * math.log10(max(100, cl_rec["count"]))
                    if mc_api_c and mc_api_c in cl_rec["units"]:
                        jacc += 0.28
                    if ov >= 4 and jacc > best_cl_sc:
                        best_cl_sc = jacc
                        best_cl = cl_rec
                if best_cl is not None:
                    break
        if best_cl is not None:
            cobj["metatft_cluster"] = best_cl["cluster_id"]
            cobj["metatft_avg"] = round(best_cl["avg"], 3)
            cobj["metatft_games"] = best_cl["count"]
            # Calibrate tier smoothly from real 1.08M-game MetaTFT avg placement
            if best_cl["avg"] <= 4.38 and best_cl["count"] >= 10000:
                cobj["tier"] = "S"
            elif best_cl["avg"] <= 4.52 and best_cl["count"] >= 10000 and cobj.get("tier") == "B":
                cobj["tier"] = "A"
            elif best_cl["avg"] > 4.68 and best_cl["count"] >= 10000 and cobj.get("tier") == "S":
                cobj["tier"] = "A"
            # Merge MetaTFT first-carousel top components
            fc_list = mt_first_carousel.get(best_cl["cluster_id"]) or []
            if fc_list:
                cur_pc = list(cobj.get("preferred_components") or [])
                for c_fc in fc_list[:3]:
                    if c_fc not in cur_pc:
                        cur_pc.append(c_fc)
                cobj["preferred_components"] = cur_pc[:6]

        if not cobj.get("preferred_augments"):
            ct_apis = {t.get("apiName") for t in (cobj.get("core_traits") or []) if t.get("apiName")}
            matched_t_augs = []
            for ag in augs:
                a_en = (ag.get("en_name") or "").strip()
                if a_en and (set(ag.get("associatedTraits") or []) & ct_apis) and a_en not in matched_t_augs:
                    matched_t_augs.append(a_en)
            arch_low = str(cobj.get("archetype") or "").lower()
            univ = ["Pandora's Items III", "Pandora's Items", "Tons of Stats!", "Exclusive Customization", "Ascension", "Group Hug II"]
            if "ap" in arch_low or "flex" in arch_low:
                univ = ["Jeweled Lotus II", "Jeweled Lotus III"] + univ
            cobj["preferred_augments"] = (matched_t_augs + [u for u in univ if u not in matched_t_augs])[:16]
        # Prepend MetaTFT S/A comp-specific augments into preferred_augments (excluding trap overrides!)
        if best_cl is not None:
            cl_augs = [
                anm for anm, atier in (mt_comp_augs.get(best_cl["cluster_id"]) or [])
                if atier in ("S", "A") and anm not in trap_aug_score_overrides
            ]
            if cl_augs:
                cur_pa = list(cobj.get("preferred_augments") or [])
                cobj["preferred_augments"] = list(dict.fromkeys(cl_augs + cur_pa))[:20]

    out = {
        "set": old_strat.get("set", "Set19"),
        "set_name": old_strat.get("set_name", "Prismatic Tour"),
        "version": old_strat.get("version", "19.1"),
        "generated_from": str(DATA),
        "metatft_integrated": bool(mt_comp_clusters),
        "comps": all_comps,
        "augment_scores": new_aug_scores,
        "augment_keyword_scores": old_strat.get("augment_keyword_scores", {}),
        "unit_bis": unit_bis,
        "unit_positions": unit_positions,
        "item_stats": item_stats,
        "encounters": encounters_map,
        "charms": charms_map,
        "empirical_priors": empirical_priors,
        "item_recipes": old_strat.get("item_recipes", {}),
        "component_aliases": old_strat.get("component_aliases", {}),
    }
    tmp_strat = STRAT_PATH.with_suffix(".json.tmp")
    tmp_strat.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_strat.replace(STRAT_PATH)
    print(
        f"[build_full_strategy] OK: comps={len(all_comps)}, "
        f"augment_scores={len(new_aug_scores)}/{len({a['en_name'] for a in augs if a.get('en_name')})} (metatft={len(mt_aug_tier_by_api)}), "
        f"unit_bis={len([k for k in unit_bis if k.startswith('DA_') or k.startswith('TFT')])}/95, "
        f"unit_positions={len([k for k in unit_positions if k.startswith('DA_')])}, "
        f"item_stats={len(item_stats)}, "
        f"encounters={len(encounters_map)}, charms={len(charms_map)}, "
        f"empirical_comps={len(empirical_priors['comps'])}"
    )


if __name__ == "__main__":
    main()
