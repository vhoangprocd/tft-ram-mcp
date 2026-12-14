#!/usr/bin/env python3
"""
sync_metatft.py — Sync live MetaTFT Set 19 statistics from data/metatft/
directly into strategy_set19.json (and hookable from build_full_strategy.py).

Syncs:
  1. 63 MetaTFT comps (comps_data.json + comp_builds.json + comp_augment_tiers.json)
     formatted to match strategy_set19.json & brain.py schema.
  2. 95-unit BIS items (unit_items_processed.json) into unit_bis (keyed by apiName & en_name).
  3. Unit positioning stats (positions.json) into unit_positions (cell_1..cell_28, win_rate, count).
  4. Augment tier scores (augments_tiers.json) into augment_scores.
  5. Item stats (items_stats.json) into item_stats.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
META_DIR = DATA / "metatft"
STRAT_PATH = BASE / "strategy_set19.json"

TIER_TO_SCORE = {
    "S": 92.0,
    "A": 83.0,
    "B": 74.0,
    "C": 65.0,
    "D": 56.0,
    "F": 48.0,
}

LEVELLING_TO_TEMPO = {
    "Fast 9": "fast_9",
    "Fast 8": "fast_8",
    "Level 7": "reroll_7",
    "Level 6": "reroll_6",
    "Level 5": "reroll_5",
    "Standard": "standard",
}


def _norm_key(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^DA_(?:19_)?", "", s)
    s = re.sub(r"19$", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_lookups() -> Dict[str, Any]:
    champs = _load_json(DATA / "champions_clean.json")
    items = _load_json(DATA / "items_clean.json")
    traits = _load_json(DATA / "traits_clean.json")
    augs = _load_json(DATA / "augments_clean.json")

    champ_by_api: Dict[str, Dict[str, Any]] = {}
    champ_by_norm: Dict[str, Dict[str, Any]] = {}
    for c in sorted(champs, key=lambda x: (0 if (x.get("apiName") or "").startswith("DA_") else 1)):
        api = c.get("apiName") or ""
        en = c.get("en_name") or ""
        if api:
            champ_by_api[api] = c
            champ_by_norm.setdefault(_norm_key(api), c)
        if en and c.get("cost") in (1, 2, 3, 4, 5, 7) and c.get("traits"):
            champ_by_norm.setdefault(_norm_key(en), c)

    item_by_api: Dict[str, Dict[str, Any]] = {}
    item_by_norm: Dict[str, Dict[str, Any]] = {}
    for it in items:
        api = it.get("apiName") or ""
        en = it.get("en_name") or ""
        if api:
            item_by_api[api] = it
            item_by_norm.setdefault(_norm_key(api), it)
        if en:
            item_by_norm.setdefault(_norm_key(en), it)

    trait_by_api: Dict[str, Dict[str, Any]] = {}
    trait_by_norm: Dict[str, Dict[str, Any]] = {}
    for t in traits:
        api = t.get("apiName") or ""
        en = t.get("en_name") or ""
        if api:
            trait_by_api[api] = t
            trait_by_norm.setdefault(_norm_key(api), t)
        if en:
            trait_by_norm.setdefault(_norm_key(en), t)

    aug_by_api: Dict[str, Dict[str, Any]] = {}
    aug_by_norm: Dict[str, Dict[str, Any]] = {}
    for a in augs:
        api = a.get("apiName") or ""
        en = a.get("en_name") or ""
        if api:
            aug_by_api[api] = a
            aug_by_norm.setdefault(_norm_key(api), a)
        if en:
            aug_by_norm.setdefault(_norm_key(en), a)

    return {
        "champ_by_api": champ_by_api,
        "champ_by_norm": champ_by_norm,
        "item_by_api": item_by_api,
        "item_by_norm": item_by_norm,
        "trait_by_api": trait_by_api,
        "trait_by_norm": trait_by_norm,
        "aug_by_api": aug_by_api,
        "aug_by_norm": aug_by_norm,
    }


def _resolve_champ(key: str, lk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return lk["champ_by_api"].get(key) or lk["champ_by_norm"].get(_norm_key(key))


def _resolve_item(key: str, lk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return lk["item_by_api"].get(key) or lk["item_by_norm"].get(_norm_key(key))


def _resolve_trait(key: str, lk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return lk["trait_by_api"].get(key) or lk["trait_by_norm"].get(_norm_key(key))


def _resolve_aug(key: str, lk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return lk["aug_by_api"].get(key) or lk["aug_by_norm"].get(_norm_key(key))


def _is_full_item(it: Optional[Dict[str, Any]], api_name: str) -> bool:
    if not it:
        return "Component_" not in api_name
    cat = (it.get("category") or "").lower()
    if cat == "component" or "Component_" in (it.get("apiName") or ""):
        return False
    return True


def _item_obj(it: Optional[Dict[str, Any]], api_name: str, lk: Dict[str, Any]) -> Dict[str, Any]:
    if not it:
        return {"en_name": api_name, "apiName": api_name, "components": [], "component_api_names": []}
    comp_apis = list(it.get("composition") or [])
    comp_names = []
    for capi in comp_apis:
        cit = _resolve_item(capi, lk)
        comp_names.append(cit["en_name"] if cit else capi)
    return {
        "en_name": it.get("en_name") or api_name,
        "apiName": it.get("apiName") or api_name,
        "components": comp_names,
        "component_api_names": comp_apis,
    }


def _unit_entry(c: Dict[str, Any]) -> Dict[str, Any]:
    st = c.get("stats") or {}
    return {
        "en_name": c["en_name"],
        "apiName": c["apiName"],
        "cost": c.get("cost", 1),
        "role": c.get("role") or "",
        "range": st.get("range", 1),
        "traits": list(c.get("traits") or []),
    }


def _role_tag(role: str) -> str:
    r = (role or "").lower()
    if "tank" in r:
        return "tank"
    if "magic" in r or "caster" in r:
        return "ap"
    if "attack" in r or "marksman" in r or "fighter" in r or "assassin" in r:
        return "ad"
    return "flex"


def sync_augment_scores(strat: Dict[str, Any], lk: Dict[str, Any]) -> int:
    path = META_DIR / "augments_tiers.json"
    if not path.exists():
        return 0
    raw = _load_json(path)
    tier_list = ((raw.get("content") or {}).get("content") or {}).get("tierList") or []
    scores = strat.setdefault("augment_scores", {})
    updated = 0
    for bucket in tier_list:
        tier_name = str(bucket.get("name") or bucket.get("tier") or "B").strip().upper()
        tier_letter = tier_name[0] if tier_name else "B"
        base_score = TIER_TO_SCORE.get(tier_letter, 72.0)
        items = bucket.get("content") or []
        n = max(1, len(items))
        for idx, entry in enumerate(items):
            aug_id = entry.get("id") or ""
            aug = _resolve_aug(aug_id, lk)
            if not aug:
                continue
            en_name = aug["en_name"]
            rank_adj = round(2.0 - (4.0 * idx / max(1, n - 1)), 2) if n > 1 else 0.0
            new_score = round(base_score + rank_adj, 2)
            prev = scores.get(en_name)
            if isinstance(prev, dict):
                prev["score"] = new_score
                prev["tier"] = tier_letter
                prev["metatft_tier"] = tier_letter
                prev["apiName"] = aug.get("apiName") or prev.get("apiName")
            else:
                scores[en_name] = {
                    "score": new_score,
                    "tier": tier_letter,
                    "metatft_tier": tier_letter,
                    "rarity": aug.get("rarity") or "Gold",
                    "category": "combat",
                    "traits": list(aug.get("traits") or []),
                    "rounds": [],
                    "apiName": aug.get("apiName") or aug_id,
                }
            updated += 1
    return updated


def sync_unit_bis(strat: Dict[str, Any], lk: Dict[str, Any]) -> int:
    path = META_DIR / "unit_items_processed.json"
    if not path.exists():
        return 0
    raw = _load_json(path)
    units = raw.get("units") or {}
    unit_bis = strat.setdefault("unit_bis", {})
    updated = 0
    for u_api, u_data in units.items():
        c = _resolve_champ(u_api, lk)
        en_name = c["en_name"] if c else u_api
        api_name = c["apiName"] if c else u_api
        cost = c.get("cost", 1) if c else 1
        role = (c.get("role") or "") if c else ""
        full_items: List[str] = []
        for it_entry in (u_data.get("items") or []):
            i_api = it_entry.get("itemName") or ""
            it = _resolve_item(i_api, lk)
            if not _is_full_item(it, i_api):
                continue
            i_name = it["en_name"] if it else i_api
            if i_name not in full_items:
                full_items.append(i_name)
        if not full_items:
            continue
        rec = {
            "apiName": api_name,
            "en_name": en_name,
            "cost": cost,
            "role": role,
            "role_tag": _role_tag(role),
            "bis_items": full_items[:3],
            "alt_items": full_items[3:6],
            "metatft_stats": {
                "avg": u_data.get("avg"),
                "pick": u_data.get("pick"),
                "count": u_data.get("count"),
            },
        }
        unit_bis[api_name] = rec
        unit_bis[en_name] = rec
        if u_api != api_name:
            unit_bis[u_api] = rec
        updated += 1
    return updated


def sync_unit_positions(strat: Dict[str, Any], lk: Dict[str, Any]) -> int:
    path = META_DIR / "positions.json"
    if not path.exists():
        return 0
    raw = _load_json(path)
    rows = raw.get("positions") or []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        u = r.get("unit") or ""
        if "19" not in u and not _resolve_champ(u, lk):
            continue
        pos = r.get("position") or ""
        if not pos.startswith("cell_"):
            continue
        try:
            cell_idx = int(pos.split("_")[1])
        except ValueError:
            continue
        zero = max(0, cell_idx - 1)
        grouped[u].append({
            "cell": pos,
            "cell_num": cell_idx,
            "row": zero // 7,
            "col": zero % 7,
            "win_rate": round(float(r.get("win_rate") or 0.0), 4),
            "count": int(r.get("count") or 0),
        })

    out: Dict[str, Any] = {}
    for u_api, entries in grouped.items():
        valid = [e for e in entries if e["count"] >= 50] or entries
        valid.sort(key=lambda e: (e["win_rate"], e["count"]), reverse=True)
        top = valid[:5]
        c = _resolve_champ(u_api, lk)
        en_name = c["en_name"] if c else u_api
        api_name = c["apiName"] if c else u_api
        rec = {
            "apiName": api_name,
            "en_name": en_name,
            "best_cell": top[0]["cell"],
            "best_row": top[0]["row"],
            "best_col": top[0]["col"],
            "best_win_rate": top[0]["win_rate"],
            "top_cells": top,
        }
        out[api_name] = rec
        out[en_name] = rec
        if u_api != api_name:
            out[u_api] = rec

    strat["unit_positions"] = out
    return len(grouped)


def _avg_to_tier(avg: float) -> str:
    if avg <= 4.10:
        return "S"
    if avg <= 4.35:
        return "A"
    if avg <= 4.65:
        return "B"
    return "C"


def sync_comps(strat: Dict[str, Any], lk: Dict[str, Any]) -> Tuple[int, int]:
    cd_path = META_DIR / "comps_data.json"
    if not cd_path.exists():
        return (0, 0)
    cd_raw = _load_json(cd_path)
    clusters = ((cd_raw.get("results") or {}).get("data") or {}).get("cluster_details") or {}

    cb_path = META_DIR / "comp_builds.json"
    comp_builds = (_load_json(cb_path).get("results") or {}) if cb_path.exists() else {}

    cat_path = META_DIR / "comp_augment_tiers.json"
    comp_augs_raw = (_load_json(cat_path).get("results") or {}) if cat_path.exists() else {}

    base_comps = [c for c in (strat.get("comps") or []) if not str(c.get("id") or "").startswith("metatft_")]

    meta_comps: List[Dict[str, Any]] = []
    sorted_clusters = sorted(
        clusters.items(),
        key=lambda kv: ((kv[1].get("overall") or {}).get("count") or 0),
        reverse=True,
    )

    for cid, cdata in sorted_clusters:
        overall = cdata.get("overall") or {}
        avg = float(overall.get("avg") or 4.5)
        count = int(overall.get("count") or 0)
        if count < 100:
            continue

        core_traits: List[Dict[str, Any]] = []
        for ts in (cdata.get("traits_string") or "").split(","):
            ts = ts.strip()
            if not ts:
                continue
            m = re.match(r"^(.*)_(\d+)$", ts)
            t_api = m.group(1) if m else ts
            target = int(m.group(2)) if m else 1
            t_obj = _resolve_trait(t_api, lk)
            core_traits.append({
                "en_name": t_obj["en_name"] if t_obj else t_api,
                "apiName": t_obj["apiName"] if t_obj else t_api,
                "target": target,
            })

        early_units, mid_units, late_units = [], [], []
        all_units: List[Dict[str, Any]] = []
        for us in (cdata.get("units_string") or "").split(","):
            us = us.strip()
            if not us:
                continue
            c_obj = _resolve_champ(us, lk)
            if not c_obj:
                continue
            ue = _unit_entry(c_obj)
            all_units.append(ue)
            cost = ue["cost"]
            if cost <= 2:
                early_units.append(ue)
            elif cost == 3:
                mid_units.append(ue)
            else:
                late_units.append(ue)

        if not all_units:
            continue

        builds = (comp_builds.get(str(cid)) or {}).get("builds") or cdata.get("builds") or []
        carries: List[Tuple[Dict[str, Any], List[str]]] = []
        tanks: List[Tuple[Dict[str, Any], List[str]]] = []
        for b in builds:
            u_obj = _resolve_champ(b.get("unit") or "", lk)
            if not u_obj:
                continue
            b_items = [x for x in (b.get("buildName") or []) if x]
            rtag = _role_tag(u_obj.get("role") or "")
            if rtag == "tank":
                tanks.append((u_obj, b_items))
            else:
                carries.append((u_obj, b_items))

        if not carries:
            cand = sorted(all_units, key=lambda u: (u["cost"], u["range"]), reverse=True)
            c0 = _resolve_champ(cand[0]["apiName"], lk)
            if c0:
                carries.append((c0, []))
        if not tanks:
            tank_cand = [u for u in all_units if _role_tag(u["role"]) == "tank"] or sorted(all_units, key=lambda u: u["range"])
            t0 = _resolve_champ(tank_cand[0]["apiName"], lk)
            if t0:
                tanks.append((t0, []))

        mc_obj, mc_items_api = carries[0]
        sc_obj, sc_items_api = carries[1] if len(carries) > 1 else (carries[0] if len(carries) == 1 else (None, []))
        mt_obj, mt_items_api = tanks[0]

        def _make_item_list(apis: List[str]) -> List[Dict[str, Any]]:
            res = []
            seen = set()
            for a in apis:
                it = _resolve_item(a, lk)
                if not _is_full_item(it, a):
                    continue
                key = it["en_name"] if it else a
                if key not in seen:
                    seen.add(key)
                    res.append(_item_obj(it, a, lk))
            return res

        carry_items = _make_item_list(mc_items_api)
        tank_items = _make_item_list(mt_items_api)
        sec_items = [{"en_name": x["en_name"], "apiName": x["apiName"]} for x in _make_item_list(sc_items_api)[:3]]

        comp_counter: Counter = Counter()
        for it_dict in carry_items + tank_items:
            for cname in it_dict.get("components") or []:
                comp_counter[cname] += 1
        pref_components = [k for k, _ in comp_counter.most_common(5)]

        name_parts = []
        for np_item in (cdata.get("name") or [])[:3]:
            raw_n = np_item.get("name") or ""
            if np_item.get("type") == "trait":
                to = _resolve_trait(raw_n, lk)
                name_parts.append(to["en_name"] if to else raw_n)
            else:
                co = _resolve_champ(raw_n, lk)
                name_parts.append(co["en_name"] if co else raw_n)
        comp_name = " ".join(dict.fromkeys(name_parts)) or f"MetaTFT Cluster {cid}"

        pref_augs: List[str] = []
        c_aug_data = comp_augs_raw.get(str(cid))
        if isinstance(c_aug_data, list):
            for ae in c_aug_data[:10]:
                ao = _resolve_aug(ae.get("augment") or ae.get("name") or "", lk)
                if ao and ao["en_name"] not in pref_augs:
                    pref_augs.append(ao["en_name"])

        levelling = str(cdata.get("levelling") or "Standard")
        tempo = LEVELLING_TO_TEMPO.get(levelling, "standard")
        mc_role = _role_tag(mc_obj.get("role") or "")
        archetype = "ap_caster" if mc_role == "ap" else ("ad_carry" if mc_role == "ad" else "bruiser_flex")
        if tempo.startswith("reroll"):
            archetype = "reroll"

        pos_style = "back_corner_carry" if (mc_obj.get("stats") or {}).get("range", 1) >= 3 else "frontline_carry"

        meta_comps.append({
            "id": f"metatft_{cid}",
            "name": f"[MetaTFT] {comp_name}",
            "archetype": archetype,
            "tempo_profile": tempo,
            "preferred_components": pref_components,
            "core_traits": core_traits,
            "early_units": early_units,
            "mid_units": mid_units,
            "late_units": late_units,
            "main_carry": {"en_name": mc_obj["en_name"], "apiName": mc_obj["apiName"], "cost": mc_obj.get("cost", 4)},
            "secondary_carry": {"en_name": sc_obj["en_name"], "apiName": sc_obj["apiName"], "cost": sc_obj.get("cost", 4)} if sc_obj else None,
            "main_tank": {"en_name": mt_obj["en_name"], "apiName": mt_obj["apiName"], "cost": mt_obj.get("cost", 4)},
            "carry_items": carry_items,
            "tank_items": tank_items,
            "secondary_items": sec_items,
            "positioning_style": pos_style,
            "preferred_augments": pref_augs,
            "tier": _avg_to_tier(avg),
            "notes": f"MetaTFT cluster {cid} | avg={avg:.2f} | games={count:,} | {levelling}",
            "metatft_stats": {
                "cluster": cid,
                "avg": avg,
                "count": count,
                "levelling": levelling,
                "diff_pick": cdata.get("diff_pick"),
                "diff_place": cdata.get("diff_place"),
            },
        })

    strat["comps"] = base_comps + meta_comps
    return (len(base_comps), len(meta_comps))


def sync_item_stats(strat: Dict[str, Any], lk: Dict[str, Any]) -> int:
    path = META_DIR / "items_stats.json"
    if not path.exists():
        return 0
    raw = _load_json(path)
    results = raw.get("results") or []
    out: Dict[str, Any] = {}
    for r in results:
        i_api = r.get("itemName") or ""
        places = r.get("places") or []
        total = sum(places)
        if total <= 0:
            continue
        avg = round(sum((idx + 1) * cnt for idx, cnt in enumerate(places)) / total, 4)
        top4_rate = round(sum(places[:4]) / total, 4)
        win_rate = round(places[0] / total, 4)
        it = _resolve_item(i_api, lk)
        en_name = it["en_name"] if it else i_api
        rec = {
            "apiName": it["apiName"] if it else i_api,
            "en_name": en_name,
            "games": total,
            "avg": avg,
            "top4_rate": top4_rate,
            "win_rate": win_rate,
        }
        out[en_name] = rec
        out[rec["apiName"]] = rec
    strat["item_stats"] = out
    return len(results)


def sync_all(strat: Optional[Dict[str, Any]] = None, save: bool = True) -> Dict[str, Any]:
    if strat is None:
        strat = _load_json(STRAT_PATH)
    lk = _build_lookups()
    n_augs = sync_augment_scores(strat, lk)
    n_bis = sync_unit_bis(strat, lk)
    n_pos = sync_unit_positions(strat, lk)
    n_base, n_meta = sync_comps(strat, lk)
    n_items = sync_item_stats(strat, lk)
    strat["metatft_sync"] = {
        "source": "data/metatft",
        "augments_updated": n_augs,
        "unit_bis_units": n_bis,
        "unit_positions_units": n_pos,
        "base_comps": n_base,
        "metatft_comps": n_meta,
        "item_stats_entries": n_items,
    }
    if save:
        STRAT_PATH.write_text(json.dumps(strat, indent=2, ensure_ascii=False), encoding="utf-8")
    return strat["metatft_sync"]


if __name__ == "__main__":
    summary = sync_all(save=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
