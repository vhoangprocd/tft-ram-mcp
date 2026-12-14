#!/usr/bin/env python3
"""
Parse and format TFT Set 19 (Prismatic Tour) data into clean JSON and Markdown files.
Resolves <TFTCurveTable .../> placeholders using curveValues / curveTable.
"""

import json
import re
from pathlib import Path

DATA_DIR = Path("data")
OUT_MD = Path("SET19_REFERENCE.md")

CURVE_TAG_RE = re.compile(r"<TFTCurveTable\b([^>]*)/?>", re.IGNORECASE)
ATTR_TAG_RE = re.compile(r"<TFTAttribute\b([^>]*)/?>", re.IGNORECASE)
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
RUNTIME_BRACE_RE = re.compile(r"\{[A-Za-z0-9_.]+?\}")
HTML_TAG_RE = re.compile(r"<[^>]+>")

DDRAGON_EXTRA_CONSUMABLES = {
    "DA_Consumable_ChampionDuplicator": ("Champion Duplicator", "Use on a champion to create a 1-star copy on your bench."),
    "DA_Consumable_LesserChampionDuplicator": ("Lesser Champion Duplicator", "Use on a 3-cost or lower champion to create a 1-star copy on your bench."),
    "TFT_Consumable_ChampionDuplicator_I": ("Tiny Champion Duplicator", "Use on a 1-cost or 2-cost champion to create a 1-star copy on your bench."),
    "DA_Consumable_ItemRemover": ("Item Remover", "Use on a champion to unequip all items onto your item bench."),
    "DA_Consumable_GoldenItemRemover": ("Golden Item Remover", "Reusable Item Remover: unequip all items on a champion."),
    "DA_Reforger": ("Reforger", "Use on a champion to unequip and reforge all items into random items of the same tier."),
    "DA_IonicSpark19_GreaterEncore": ("Greater Encore", "Ionic Spark consumable bonus."),
    "DA_IonicSpark19_LesserEncore": ("Lesser Encore", "Ionic Spark consumable bonus."),
    "DA_IonicSpark19_LargeAPConsumable": ("Large Mix-O", "Ionic Spark AP consumable."),
    "DA_IonicSpark19_LargeASConsumable": ("Large Shark Chip", "Ionic Spark AS consumable."),
    "DA_IonicSpark19_LargeCritConsumable": ("Large Purritos Bag", "Ionic Spark Crit consumable."),
    "DA_IonicSpark19_LargeHPConsumable": ("Large Shredded Celery", "Ionic Spark Health consumable."),
    "DA_IonicSpark19_SmallADConsumable": ("Indomitable Charm", "Ionic Spark AD consumable."),
    "DA_IonicSpark19_SmallAPConsumable": ("Fervor Charm", "Ionic Spark AP consumable."),
    "DA_IonicSpark19_SmallASConsumable": ("Abundance Charm", "Ionic Spark AS consumable."),
    "DA_IonicSpark19_SmallCritConsumable": ("Lucky Charm", "Ionic Spark Crit consumable."),
    "DA_IonicSpark19_SmallHPConsumable": ("Jubilant Charm", "Ionic Spark Health consumable."),
}


def format_num(val) -> str:
    if isinstance(val, (int, float)):
        if float(val).is_integer():
            return str(int(val))
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def resolve_curve_val(row_name: str, attrs: dict, curve_vals: dict, curve_table: dict) -> str:
    # Look up case-insensitively in curveValues then curveTable
    lookup = {}
    for src in (curve_vals or {}, curve_table or {}):
        for k, v in src.items():
            lookup.setdefault(k.lower(), v)

    pts = lookup.get(row_name.lower())
    if not pts:
        return f"[{row_name}]"

    # pts is usually [[level, value], ...]
    fmt = attrs.get("format", "").lower()
    col_str = attrs.get("column", "")
    if col_str.isdigit():
        cidx = int(col_str)
        picked = [pt for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 2 and int(pt[0]) == cidx]
        if picked:
            pts = picked
    values = []
    for pt in pts:
        v = pt[1] if isinstance(pt, (list, tuple)) and len(pt) >= 2 else pt
        if not isinstance(v, (int, float)):
            values.append(str(v))
            continue
        if fmt in ("percent", "p"):
            values.append(f"{format_num(v * 100)}%")
        elif fmt == "percentminusone":
            values.append(f"{format_num((v - 1.0) * 100)}%")
        elif fmt == "percentplusone":
            values.append(f"{format_num((v + 1.0) * 100)}%")
        else:
            values.append(format_num(v))

    # Deduplicate if all star levels equal
    if len(set(values)) == 1:
        val_str = values[0]
    else:
        val_str = "/".join(values)

    if attrs.get("type", "").lower() == "stat":
        icon = attrs.get("icon", "").split(".")[-1]
        return f"{val_str} {icon}".strip()
    return val_str


def clean_text(text: str, curve_vals: dict = None, curve_table: dict = None) -> str:
    if not text:
        return ""

    def repl_curve(m):
        attrs = dict(ATTR_RE.findall(m.group(1)))
        row = attrs.get("row", "")
        if not row:
            # Fallback to single curve row if present, else omit cleanly
            for src in (curve_vals or {}, curve_table or {}):
                if len(src) == 1:
                    row = next(iter(src.keys()))
                    break
        if not row:
            return ""
        return resolve_curve_val(row, attrs, curve_vals, curve_table)

    def repl_attr(m):
        attrs = dict(ATTR_RE.findall(m.group(1)))
        fb = attrs.get("fallbackRow", "")
        if fb:
            return resolve_curve_val(fb, attrs, curve_vals, curve_table)
        return ""

    s = RUNTIME_BRACE_RE.sub("", text)
    s = CURVE_TAG_RE.sub(repl_curve, s)
    s = ATTR_TAG_RE.sub(repl_attr, s)
    s = s.replace("<br>", "\n").replace("<br/>", "\n").replace("\r\n", "\n")
    s = HTML_TAG_RE.sub("", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def classify_item(item: dict) -> str:
    tags = set(item.get("tags") or item.get("itemTags") or [])
    api = item.get("apiName", "")
    if "Item.Equippable.Item.Component" in tags or api.startswith("DA_Component_"):
        return "component"
    if "Item.Equippable.Item.Radiant" in tags or api.endswith("_Radiant"):
        return "radiant"
    if "Item.Equippable.Item.Artifact" in tags:
        return "artifact"
    if "Item.Equippable.Item.Support" in tags:
        return "support"
    if "Item.Equippable.Item.Emblem" in tags or "Emblem" in api:
        return "emblem"
    if "Item.Equippable.Item.Craftable" in tags or item.get("composition"):
        return "craftable"
    return "other"


def main():
    vi = json.load(open(DATA_DIR / "set19_vi_vn.json", encoding="utf-8"))

    # Map component apiName -> Vietnamese name
    item_name_map = {it["apiName"]: it.get("name") or it["apiName"] for it in vi["items"]}

    items_clean = []
    for it in vi["items"]:
        cv = it.get("curveValues") or {}
        ct = it.get("curveTable") or {}
        comp = it.get("composition") or []
        items_clean.append({
            "apiName": it["apiName"],
            "name": it.get("name") or "",
            "en_name": it.get("en_name") or "",
            "category": classify_item(it),
            "unique": bool(it.get("unique")),
            "composition": comp,
            "composition_names": [item_name_map.get(c, c) for c in comp],
            "statLine": clean_text(it.get("statLine") or "", cv, ct),
            "desc": clean_text(it.get("desc") or "", cv, ct),
            "associatedTraits": it.get("associatedTraits") or [],
            "tags": it.get("tags") or [],
            "upgrade": it.get("upgrade"),
            "icon": it.get("icon"),
        })

    # Merge consumables / special items from ddragon_vi_VN/tft-item.json
    dd_item_path = DATA_DIR / "ddragon_vi_VN" / "tft-item.json"
    if dd_item_path.exists():
        dd_items = json.loads(dd_item_path.read_text(encoding="utf-8")).get("data", {})
        existing_apis = {x["apiName"] for x in items_clean}
        for api, dd_it in dd_items.items():
            if api in existing_apis:
                continue
            en_nm, desc_en = DDRAGON_EXTRA_CONSUMABLES.get(api, (dd_it.get("name") or api, ""))
            items_clean.append({
                "apiName": api,
                "name": dd_it.get("name") or en_nm,
                "en_name": en_nm,
                "category": "consumable",
                "unique": False,
                "composition": [],
                "composition_names": [],
                "statLine": "",
                "desc": desc_en,
                "associatedTraits": [],
                "tags": ["Item.Consumable"],
                "upgrade": None,
                "icon": (dd_it.get("image") or {}).get("full"),
            })

    champions_clean = []
    for u in vi["units"]:
        ab = u.get("ability") or {}
        cv = ab.get("curveValues") or {}
        ct = ab.get("curveTable") or {}
        champions_clean.append({
            "apiName": u.get("apiName"),
            "name": u.get("name") or "",
            "en_name": u.get("en_name") or "",
            "cost": u.get("cost"),
            "traits": u.get("traits") or [],
            "role": u.get("role"),
            "stats": u.get("stats") or {},
            "ability_name": ab.get("name") or "",
            "ability_desc": clean_text(ab.get("desc") or "", cv, ct),
            "icon": u.get("squareIcon") or u.get("tileIcon") or u.get("icon"),
        })

    traits_clean = []
    for t in vi["traits"]:
        cv = t.get("curveValues") or {}
        ct = t.get("curveTable") or {}
        clean_effects = []
        for eff in (t.get("effects") or []):
            eff_copy = dict(eff)
            if eff_copy.get("desc"):
                eff_copy["desc"] = clean_text(eff_copy["desc"], cv, ct)
            clean_effects.append(eff_copy)
        traits_clean.append({
            "apiName": t.get("apiName"),
            "name": t.get("name") or "",
            "en_name": t.get("en_name") or "",
            "type": t.get("type"),
            "desc": clean_text(t.get("desc") or "", cv, ct),
            "effects": clean_effects,
            "units": t.get("units") or [],
            "icon": t.get("icon"),
        })

    augments_clean = []
    for a in vi["augments"]:
        cv = a.get("curveValues") or {}
        ct = a.get("curveTable") or {}
        augments_clean.append({
            "apiName": a.get("apiName"),
            "name": a.get("name") or "",
            "en_name": a.get("en_name") or "",
            "rarity": a.get("rarity"),
            "rounds": a.get("rounds") or [],
            "desc": clean_text(a.get("desc") or "", cv, ct),
            "associatedTraits": a.get("associatedTraits") or [],
            "tags": a.get("tags") or [],
            "icon": a.get("icon"),
        })

    misc = {
        "_metadata": vi.get("_metadata"),
        "encounters": [
            {
                "apiName": e.get("apiName"),
                "name": e.get("name"),
                "en_name": e.get("en_name"),
                "desc": clean_text(e.get("desc") or "", e.get("curveValues"), {}),
                "tags": e.get("tags") or [],
            }
            for e in vi.get("encounters", [])
        ],
        "charms": [
            {
                "apiName": c.get("apiName"),
                "name": clean_text(c.get("name") or ""),
                "en_name": clean_text(c.get("en_name") or ""),
                "desc": clean_text(c.get("desc") or "", c.get("curveValues"), c.get("curveTable")),
                "cost": c.get("cost"),
            }
            for c in vi.get("charms", [])
        ],
        "armory_items": [
            {
                "apiName": m.get("apiName"),
                "name": m.get("name"),
                "en_name": m.get("en_name"),
                "desc": clean_text(m.get("desc") or "", m.get("curveValues"), m.get("curveTable")),
            }
            for m in vi.get("armory_items", [])
        ],
        "roles": vi.get("roleData") or vi.get("roles") or {},
    }

    (DATA_DIR / "items_clean.json").write_text(json.dumps(items_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "champions_clean.json").write_text(json.dumps(champions_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "traits_clean.json").write_text(json.dumps(traits_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "augments_clean.json").write_text(json.dumps(augments_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "encounters_charms_armory.json").write_text(json.dumps(misc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown reference
    lines = [
        "# TFT Set 19 (Prismatic Tour / 19.1) — Dữ liệu đầy đủ",
        "",
        f"- **Số lượng Trang bị:** {len(items_clean)}",
        f"- **Số lượng Tướng/Đơn vị:** {len(champions_clean)}",
        f"- **Số lượng Tộc/Hệ:** {len(traits_clean)}",
        f"- **Số lượng Lõi Nâng Cấp:** {len(augments_clean)}",
        f"- **Số lượng Kỳ Ngộ (Encounters):** {len(misc['encounters'])}",
        "",
    ]

    cat_titles = [
        ("component", "1. Trang bị thành phần (Components)"),
        ("craftable", "2. Trang bị ghép (Craftable Items)"),
        ("emblem", "3. Ấn Tộc/Hệ (Emblems)"),
        ("artifact", "4. Trang bị Tạo Tác (Artifacts)"),
        ("support", "5. Trang bị Hỗ Trợ (Support Items)"),
        ("radiant", "6. Trang bị Ánh Sáng (Radiant Items)"),
        ("consumable", "7. Vật phẩm tiêu thụ & Sự kiện (Consumables)"),
        ("other", "8. Vật phẩm / Trang bị khác"),
    ]
    for cat, title in cat_titles:
        subset = [x for x in items_clean if x["category"] == cat and x["name"]]
        if not subset:
            continue
        lines.append(f"## {title} ({len(subset)})\n")
        for it in sorted(subset, key=lambda x: x["name"]):
            recipe = f" — Ghép từ: **{' + '.join(it['composition_names'])}**" if it["composition_names"] else ""
            stat = f" | Chỉ số: `{it['statLine']}`" if it["statLine"] else ""
            desc = it["desc"].replace("\n", " ")
            lines.append(f"- **{it['name']}** (*{it['en_name']}*){recipe}{stat}\n  - {desc}")
        lines.append("")

    # Playable champions grouped by cost
    playable = [c for c in champions_clean if c["cost"] and 1 <= c["cost"] <= 7 and c["traits"]]
    lines.append(f"## 9. Danh sách Tướng Set 19 ({len(playable)} tướng)\n")
    for cost in sorted({c["cost"] for c in playable}):
        group = sorted([c for c in playable if c["cost"] == cost], key=lambda x: x["name"])
        lines.append(f"### Tướng {cost} vàng ({len(group)})\n")
        for c in group:
            traits = ", ".join(c["traits"])
            st = c["stats"]
            hp = st.get("hp", "?")
            mana = f"{st.get('initialMana', 0)}/{st.get('mana', 0)}"
            ad = st.get("damage", "?")
            rng = st.get("range", "?")
            ab_desc = c["ability_desc"].replace("\n", " ")
            lines.append(
                f"- **{c['name']}** (*{c['en_name']}*) — [{traits}] | HP: `{hp}`, AD: `{ad}`, Mana: `{mana}`, Tầm: `{rng}`\n"
                f"  - **Kỹ năng ({c['ability_name']}):** {ab_desc}"
            )
        lines.append("")

    # Traits
    lines.append(f"## 10. Tộc & Hệ Set 19 ({len(traits_clean)})\n")
    for t in sorted([x for x in traits_clean if x["name"]], key=lambda x: x["name"]):
        bps = "/".join(str(e.get("minUnits")) for e in t["effects"] if e.get("minUnits"))
        bp_str = f" ({bps})" if bps else ""
        desc = t["desc"].replace("\n", " ")
        lines.append(f"- **{t['name']}** (*{t['en_name']}*){bp_str}: {desc}")
    lines.append("")

    # Encounters
    lines.append(f"## 11. Kỳ Ngộ (Encounters) ({len(misc['encounters'])})\n")
    for e in misc["encounters"]:
        if e["name"]:
            lines.append(f"- **{e['name']}** (*{e['en_name']}*): {e['desc'].replace(chr(10), ' ')}")
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported clean JSONs + {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
