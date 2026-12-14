#!/usr/bin/env python3
"""
Challenger-tier TFT Set 19 (Prismatic Tour) Strategy Engine (`TFTBrain`).

Loads `strategy_set19.json` together with structured Set 19
static data in `data/` and produces deterministic,
JSON-serializable decisions for:
  - Comp selection & contest-aware pivoting (`select_comp`)
  - Shop buying, interest discipline, leveling curve & rolldowns (`plan_shop_actions`)
  - Stage- and comp-aware Augment selection with OCR fuzzy matching (`choose_augment`)
  - Frontline/backline hex positioning & corner-swap counters (`plan_positioning`)
  - Craftable item recipe lookup (`lookup_item_recipe`, `recommend_item_craft`)
"""

from __future__ import annotations

import difflib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_STRATEGY_PATH = DEFAULT_BASE_DIR / "strategy_set19.json"
DEFAULT_DATA_DIR = DEFAULT_BASE_DIR / "data"
DEFAULT_UI_COORDS_PATH = (DEFAULT_BASE_DIR / "config" / "ui_coordinates.json") if (DEFAULT_BASE_DIR / "config" / "ui_coordinates.json").exists() else (DEFAULT_BASE_DIR / "ui_coordinates.json")

# Default 2340x1080 landscape board coordinates (UE5 TFTGrid camera-calibrated)
DEFAULT_FRONT_ROW_XY: List[List[int]] = [
    [822, 618], [962, 618], [1101, 618], [1240, 618], [1380, 618], [1519, 618], [1659, 618],
]
DEFAULT_BACK_ROW_XY: List[List[int]] = [
    [791, 820], [943, 820], [1095, 820], [1247, 820], [1399, 820], [1550, 820], [1702, 820],
]

# Standard TFT XP thresholds per level (XP required to reach next level)
LEVEL_XP_COST = {
    2: 2,
    3: 6,
    4: 10,
    5: 20,
    6: 36,
    7: 48,
    8: 76,
    9: 84,
}

# Set 19 Beach Pop raw effects array has [0] in export; real active breakpoints
TRAIT_BREAKPOINT_OVERRIDES = {
    "DA_OceanSong19": [3, 5, 7],
    "Beach Pop": [3, 5, 7],
}

# Greedy/delayed augments penalized when HP is low or at Stage 4-2
DELAYED_ECON_AUGMENTS = {
    "The Golden Egg",
    "Hedge Fund",
    "Patient Study",
    "Late Game Specialist",
    "Capital Gains",
    "Capital Gains II",
    "Clear Mind",
    "Cluttered Mind",
    "World Tour",
    "Calculated Loss",
    "Going Long",
    "Advanced Loan",
    "Advanced Loan+",
    "Hard Bargain",
    "Cursed Crown",
    "Worth the Wait",
    "Worth the Wait II",
    "NO SCOUT NO PIVOT",
    "Recombobulator",
}

# Immediate high-impact combat/survival augments boosted when HP is low
SURVIVAL_COMBAT_AUGMENTS = {
    "Celestial Blessing",
    "Celestial Blessing II",
    "Celestial Blessing III",
    "Healing Orbs",
    "Healing Orbs II",
    "Radiant Relics",
    "Giant and Mighty",
    "TONS of Stats!",
    "Tons of Stats!",
    "Jeweled Lotus",
    "Jeweled Lotus II",
    "Frontline Foundation",
    "Backline Blueprint",
    "Hold the Line",
    "Know Your Enemy",
    "Ascension",
    "Cybernetic Implants",
    "Cybernetic Uplink",
    "Big Grab Bag",
    "Portable Forge",
    "Good FOURtune",
}


def _norm(text: Optional[str]) -> str:
    """Normalize text for deterministic matching (lowercase alphanumeric + single spaces)."""
    if not text:
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9+/&\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_ocr(text: Optional[str]) -> str:
    """OCR-tolerant normalization fixing common character confusions (1/l, 0/o, |/l)."""
    s = _norm(text)
    if not s:
        return ""
    # Replace digits embedded inside alphabetic words (e.g., Leve1 -> level, G0ld -> gold)
    s = re.sub(r"(?<=[a-z])1(?=[a-z]|$)", "l", s)
    s = re.sub(r"(?<=[a-z])0(?=[a-z]|$)", "o", s)
    s = re.sub(r"(?<=[a-z])5(?=[a-z]|$)", "s", s)
    return s


def parse_stage(stage: Optional[str], level: Optional[int] = None) -> Tuple[int, int]:
    """Parse stage string like '4-2' or 'Stage 3-2' into (stage_num, round_num)."""
    if stage:
        m = re.search(r"(\d+)\s*[-–:]\s*(\d+)", str(stage))
        if m:
            return int(m.group(1)), int(m.group(2))
        m_single = re.search(r"(\d+)", str(stage))
        if m_single:
            return int(m_single.group(1)), 1
    # Infer rough stage from player level if OCR missed stage
    if level is not None:
        if level <= 3:
            return (1, 3)
        if level == 4:
            return (2, 2)
        if level == 5:
            return (2, 5)
        if level == 6:
            return (3, 2)
        if level == 7:
            return (4, 1)
        if level == 8:
            return (4, 3)
        return (5, 2)
    return (2, 1)


def _interest_bracket(gold: int, max_cap: int = 50) -> int:
    """Current TFT interest tier in gold (0, 10, ..., max_cap; 100 with Hedge Fund)."""
    if gold < 10:
        return 0
    return min(max_cap, (gold // 10) * 10)


class TFTBrain:
    """Deterministic Challenger-tier TFT Set 19 strategy & decision engine."""

    def __init__(
        self,
        strategy_path: str | Path = DEFAULT_STRATEGY_PATH,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        ui_coords_path: str | Path = DEFAULT_UI_COORDS_PATH,
    ) -> None:
        self.strategy_path = Path(strategy_path)
        self.data_dir = Path(data_dir)
        self.ui_coords_path = Path(ui_coords_path)

        self.strategy: Dict[str, Any] = json.loads(self.strategy_path.read_text(encoding="utf-8"))
        self.champions_raw: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "champions_clean.json").read_text(encoding="utf-8")
        )
        self.traits_raw: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "traits_clean.json").read_text(encoding="utf-8")
        )
        self.items_raw: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "items_clean.json").read_text(encoding="utf-8")
        )
        self.augments_raw: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "augments_clean.json").read_text(encoding="utf-8")
        )

        self.ui_coords: Dict[str, Any] = {}
        if self.ui_coords_path.exists():
            try:
                self.ui_coords = json.loads(self.ui_coords_path.read_text(encoding="utf-8"))
            except Exception:
                self.ui_coords = {}

        # Optional empirical self-learning priors built by dataset_builder.py
        self.learned_weights: Dict[str, Any] = {
            "comp_bonuses": {},
            "augment_bonuses": {},
            "champion_win_bonuses": {},
        }
        lw_path = DEFAULT_BASE_DIR / "dataset" / "learned_weights.json"
        if lw_path.exists():
            try:
                lw = json.loads(lw_path.read_text(encoding="utf-8"))
                if isinstance(lw, dict):
                    self.learned_weights["comp_bonuses"] = dict(lw.get("comp_bonuses") or {})
                    self.learned_weights["augment_bonuses"] = dict(lw.get("augment_bonuses") or {})
                    self.learned_weights["champion_win_bonuses"] = dict(lw.get("champion_win_bonuses") or {})
            except Exception:
                pass

        self._build_indices()

    def _build_indices(self) -> None:
        # 1. Trait indices
        self.trait_by_api: Dict[str, Dict[str, Any]] = {}
        self.trait_by_norm: Dict[str, Dict[str, Any]] = {}
        self.trait_breakpoints: Dict[str, List[int]] = {}

        for t in self.traits_raw:
            api = t.get("apiName") or ""
            en = t.get("en_name") or ""
            vi = t.get("name") or ""
            self.trait_by_api[api] = t
            for key in (api, en, vi):
                nk = _norm(key)
                if nk:
                    self.trait_by_norm[nk] = t
            bps = sorted({int(e["minUnits"]) for e in t.get("effects", []) if e.get("minUnits", 0) > 0})
            if api in TRAIT_BREAKPOINT_OVERRIDES:
                bps = TRAIT_BREAKPOINT_OVERRIDES[api]
            elif en in TRAIT_BREAKPOINT_OVERRIDES:
                bps = TRAIT_BREAKPOINT_OVERRIDES[en]
            self.trait_breakpoints[api] = bps or [1]
            if en:
                self.trait_breakpoints[en] = bps or [1]

        # 2. Champion indices (prefer playable DA_*19 units over summon/duplicate variants)
        self.champ_by_api: Dict[str, Dict[str, Any]] = {}
        self.champ_by_norm: Dict[str, Dict[str, Any]] = {}
        self.playable_champs: List[Dict[str, Any]] = []

        # Sort so DA_* entries take priority over TFT19_* form duplicates
        def _champ_prio(c: Dict[str, Any]) -> Tuple[int, int]:
            api = c.get("apiName") or ""
            is_da = 0 if api.startswith("DA_") else 1
            has_traits = 0 if c.get("traits") else 1
            return (has_traits, is_da)

        for c in sorted(self.champions_raw, key=_champ_prio):
            api = c.get("apiName") or ""
            en = c.get("en_name") or ""
            vi = c.get("name") or ""
            en_traits = [self._trait_en_name(tr) for tr in c.get("traits", [])]
            rec = {
                "apiName": api,
                "en_name": en,
                "name": vi,
                "cost": int(c.get("cost") or 0),
                "role": (c.get("role") or "").replace("DA_Role_", ""),
                "range": int((c.get("stats") or {}).get("range") or 1),
                "traits": en_traits,
                "trait_apis": [self._trait_api_name(tr) for tr in c.get("traits", [])],
            }
            self.champ_by_api[api] = rec
            if rec["cost"] in (1, 2, 3, 4, 5, 7) and rec["traits"] and api.startswith("DA_"):
                self.playable_champs.append(rec)
            for key in (api, en, vi):
                nk = _norm(key)
                if nk and nk not in self.champ_by_norm:
                    self.champ_by_norm[nk] = rec

        self._playable_champ_norms = [(_norm(c["en_name"]), c) for c in self.playable_champs if c["en_name"]]

        # 3. Comp indices
        self.comps: List[Dict[str, Any]] = list(self.strategy.get("comps", []))
        self.comp_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in self.comps}
        self.comp_unit_sets: Dict[str, Dict[str, set]] = {}
        self.comp_trait_sets: Dict[str, set] = {}

        for comp in self.comps:
            cid = comp["id"]
            early = {u["en_name"] for u in comp.get("early_units", [])}
            mid = {u["en_name"] for u in comp.get("mid_units", [])}
            late = {u["en_name"] for u in comp.get("late_units", [])}
            all_u = early | mid | late
            for ref_key in ("main_carry", "secondary_carry", "main_tank"):
                ref = comp.get(ref_key)
                if isinstance(ref, dict) and ref.get("en_name"):
                    all_u.add(ref["en_name"])
            self.comp_unit_sets[cid] = {
                "early": early,
                "mid": mid,
                "late": late,
                "all": all_u,
                "main_carry": {comp["main_carry"]["en_name"]},
                "secondary_carry": {comp["secondary_carry"]["en_name"]},
                "main_tank": {comp["main_tank"]["en_name"]},
            }
            self.comp_trait_sets[cid] = {t["en_name"] for t in comp.get("core_traits", [])}

        # 4. Items & recipes indices
        self.item_recipes: Dict[str, Dict[str, Any]] = self.strategy.get("item_recipes", {})
        self.component_aliases: Dict[str, str] = {
            _norm(k): v for k, v in self.strategy.get("component_aliases", {}).items()
        }
        for it in self.items_raw:
            if it.get("category") == "component":
                en = it.get("en_name") or ""
                for alias in (en, it.get("name"), it.get("apiName")):
                    na = _norm(alias)
                    if na:
                        self.component_aliases[na] = en

        self.item_by_norm: Dict[str, Dict[str, Any]] = {}
        self.unique_items_low: set = {
            "blue buff",
            "infinity edge",
            "sunfire cape",
            "morellonomicon",
            "red buff",
            "evenshroud",
            "last whisper",
            "void staff",
            "edge of night",
            "steadfast heart",
            "protector's vow",
            "bramble vest",
            "dragon's claw",
            "ionic spark",
            "thief's gloves",
        }
        for it in self.items_raw:
            en_l = str(it.get("en_name") or "").strip().lower()
            if en_l and (it.get("unique") or it.get("category") == "emblem" or "emblem" in en_l):
                self.unique_items_low.add(en_l)
            for alias in (it.get("en_name"), it.get("name"), it.get("apiName")):
                na = _norm(alias)
                if na and na not in self.item_by_norm:
                    self.item_by_norm[na] = it

        # 5. Augment indices (supports both rich dict metadata and bare float scores)
        self.augment_meta: Dict[str, Dict[str, Any]] = {}
        self.augment_scores: Dict[str, float] = {}
        for k, v in self.strategy.get("augment_scores", {}).items():
            if isinstance(v, dict):
                self.augment_scores[k] = float(v.get("score") or 72.0)
                self.augment_meta[k] = dict(v)
            else:
                self.augment_scores[k] = float(v)
        self.augment_scores_norm: Dict[str, Tuple[str, float]] = {
            _norm(k): (k, float(v)) for k, v in self.augment_scores.items()
        }
        self.augment_keyword_scores: Dict[str, float] = {
            _norm(k): float(v) for k, v in self.strategy.get("augment_keyword_scores", {}).items()
        }

        # 6. Full 95-unit MetaTFT unit_bis, unit_positions, item_stats, Encounters, Charms, & Empirical Priors
        self.unit_bis: Dict[str, Dict[str, Any]] = dict(self.strategy.get("unit_bis") or {})
        self.unit_bis_norm: Dict[str, Dict[str, Any]] = {
            _norm(k): v for k, v in self.unit_bis.items() if isinstance(v, dict)
        }
        self.unit_positions: Dict[str, Dict[str, Any]] = dict(self.strategy.get("unit_positions") or {})
        self.unit_positions_norm: Dict[str, Dict[str, Any]] = {
            _norm(k): v for k, v in self.unit_positions.items() if isinstance(v, dict)
        }
        self.item_stats: Dict[str, Dict[str, Any]] = dict(self.strategy.get("item_stats") or {})
        self.item_stats_norm: Dict[str, Dict[str, Any]] = {
            _norm(k): v for k, v in self.item_stats.items() if isinstance(v, dict)
        }
        # 6b. Colab-trained MaskablePPO Policy+Value Network (~0.4 ms pure-NumPy inference, zero GPU dep)
        self.rl_advisor: Any = None
        try:
            from rl.rl_advisor import TFTRLAdvisor
            _adv = TFTRLAdvisor()
            if _adv.ready:
                self.rl_advisor = _adv
        except Exception:
            self.rl_advisor = None
        # 6b2. 636-dim Hex-Sim Policy+Value+Placement Network (`sim/models/tft_sim_policy_v1.npz`, <0.6 ms pure NumPy)
        self.sim_advisor: Any = None
        try:
            from sim.sim_advisor import TFTSimPolicyAdvisor
            _sadv = TFTSimPolicyAdvisor()
            if _sadv.ready:
                self.sim_advisor = _sadv
        except Exception:
            self.sim_advisor = None
        # 6c. All-Data MetaTFT 1.08M-game Neural Suite (Board-Cap NN + Item-Build NN + Per-Comp Augment Synergies)
        self.all_data_advisor: Any = None
        try:
            from rl.all_data_advisor import AllDataAdvisor
            self.all_data_advisor = AllDataAdvisor()
        except Exception:
            self.all_data_advisor = None
        self.encounters: Dict[str, Dict[str, Any]] = dict(self.strategy.get("encounters") or {})
        self.encounter_by_norm: Dict[str, Dict[str, Any]] = {}
        for ek, ev in self.encounters.items():
            if isinstance(ev, dict):
                for alias in (ek, ev.get("en_name"), ev.get("name")):
                    na = _norm(alias)
                    if na:
                        self.encounter_by_norm[na] = ev
        self.charms: Dict[str, Dict[str, Any]] = dict(self.strategy.get("charms") or {})
        self.empirical_priors: Dict[str, Any] = dict(self.strategy.get("empirical_priors") or {})
        self.aug_by_norm: Dict[str, Dict[str, Any]] = {}
        self.aug_entries: List[Tuple[str, str, Dict[str, Any]]] = []
        for a in self.augments_raw:
            en = a.get("en_name") or ""
            vi = a.get("name") or ""
            api = a.get("apiName") or ""
            nen = _norm(en)
            if nen:
                self.aug_by_norm[nen] = a
                self.aug_entries.append((nen, _norm_ocr(en), a))
            for alt in (vi, api):
                nalt = _norm(alt)
                if nalt and nalt not in self.aug_by_norm:
                    self.aug_by_norm[nalt] = a

    # ------------------------------------------------------------------
    # Resolution Helpers
    # ------------------------------------------------------------------

    def _trait_en_name(self, raw: Optional[str]) -> str:
        if not raw:
            return ""
        if raw in self.trait_by_api:
            return self.trait_by_api[raw].get("en_name") or raw
        t = self.trait_by_norm.get(_norm(raw))
        return (t.get("en_name") or raw) if t else str(raw)

    def _trait_api_name(self, raw: Optional[str]) -> str:
        if not raw:
            return ""
        if raw in self.trait_by_api:
            return raw
        t = self.trait_by_norm.get(_norm(raw))
        return (t.get("apiName") or raw) if t else str(raw)

    def get_unit_bis(self, en_name: Optional[str] = None, api_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if api_name and api_name in self.unit_bis:
            return self.unit_bis[api_name]
        if en_name:
            if en_name in self.unit_bis:
                return self.unit_bis[en_name]
            rec = self.unit_bis_norm.get(_norm(en_name))
            if rec:
                return rec
        return None

    def get_unit_position_rec(self, en_name: Optional[str] = None, api_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if api_name and api_name in self.unit_positions:
            return self.unit_positions[api_name]
        if en_name:
            if en_name in self.unit_positions:
                return self.unit_positions[en_name]
            rec = self.unit_positions_norm.get(_norm(en_name))
            if rec:
                return rec
        return None

    def wants_backrow_pos(self, en_name: Optional[str] = None, api_name: Optional[str] = None) -> bool:
        """True ONLY if a ranged unit (range >= 2) strongly prefers row 0; never trap melee fighters/assassins on row 0."""
        prec = self.get_unit_position_rec(en_name=en_name, api_name=api_name)
        if not prec or int(prec.get("total_count") or 0) < 50000:
            return False
        crec = self.resolve_champion(en_name=en_name, api_name=api_name) or {}
        role_s = str(crec.get("role") or "")
        rng_i = int(crec.get("range") or 1)
        if rng_i <= 1 or any(k in role_s for k in ("Tank", "Fighter", "Assassin")):
            return False
        return int(prec.get("best_row", 3)) == 0

    def get_preferred_hexes(
        self,
        en_name: Optional[str] = None,
        api_name: Optional[str] = None,
        carry_side: str = "right",
    ) -> List[Tuple[int, int]]:
        """Return MetaTFT winrate-ranked (row, col) hexes mirrored horizontally to match live enemy_scout carry_side."""
        prec = self.get_unit_position_rec(en_name=en_name, api_name=api_name)
        if not prec:
            return []
        top_hexes = prec.get("top_hexes") or []
        if not top_hexes:
            return []
        best_col = int(prec.get("best_col", 3))
        want_right = str(carry_side or "right").lower().strip() != "left"
        # Mirror horizontally if MetaTFT default side opposes our live carry_side (keep center col=3 unchanged)
        should_mirror = (want_right and best_col <= 2) or ((not want_right) and best_col >= 4)
        out: List[Tuple[int, int]] = []
        seen: set = set()
        for h in top_hexes:
            r = int(h.get("row", 0))
            c = int(h.get("col", 3))
            if should_mirror:
                c = 6 - c
            if 0 <= r <= 3 and 0 <= c <= 6 and (r, c) not in seen:
                seen.add((r, c))
                out.append((r, c))
        return out

    def get_encounter_rule(self, encounter_name: Optional[str]) -> Optional[Dict[str, Any]]:
        if not encounter_name:
            return None
        cleaned = re.sub(r"_\d+$", "", str(encounter_name).strip())
        if cleaned in self.encounters:
            return self.encounters[cleaned]
        if encounter_name in self.encounters:
            return self.encounters[encounter_name]
        return self.encounter_by_norm.get(_norm(cleaned)) or self.encounter_by_norm.get(_norm(encounter_name))

    def can_unit_accept_item(self, unit_en_name: str, current_items: List[str], item_name: str) -> bool:
        """Return True iff equipping `item_name` onto `unit_en_name` is legal in TFT (prevents 'Item not valid on target')."""
        uname = (unit_en_name or "").strip()
        iname = (item_name or "").strip()
        if not uname or "anvil" in uname.lower():
            return False
        crec = self.resolve_champion(en_name=uname)
        if crec is None:
            return False
        if not iname:
            return len(current_items or []) < 3

        base_raws = (
            "b.f. sword", "recurve bow", "needlessly large rod", "tear of the goddess",
            "chain vest", "negatron cloak", "giant's belt", "sparring gloves",
            "spatula", "frying pan",
        )
        thief_kws = ("thief's gloves", "rascal's gloves", "accomplice's gloves", "blacksmith's gloves")
        ilow = iname.lower()
        cur = [str(x).strip() for x in (current_items or []) if x and str(x).strip() and str(x) != "None"]
        cur_lows = [x.lower() for x in cur]
        utraits = [str(t).lower() for t in (crec.get("traits") or [])]

        item_rec = self.item_by_norm.get(_norm(iname)) or {}
        api_low = str(item_rec.get("apiName") or "").lower()
        cat_low = str(item_rec.get("category") or "").lower()

        # 1. Trait-restricted & special consumables
        if "salvager" in ilow or "scroll of the beast" in ilow or "dangerousitem" in api_low or "prismaticquestitem" in api_low:
            return False
        if "bias selector" in ilow or "heartsteel19_selector" in api_low:
            return ("heartsteel" in utraits) or any("heartsteel emblem" in cl for cl in cur_lows)
        if "record contract" in ilow or "mundounique_contract" in api_low:
            return uname != "Dr. Mundo"
        if "bard's horn" in ilow or "bard19_uniqueitem" in api_low:
            return uname == "Bard" and len(cur) < 3
        if ("heavenscale" in api_low or "gufeng" in api_low) and "emblem" not in ilow:
            return ("gu feng" in utraits) or any("gu feng emblem" in cl for cl in cur_lows)
        if "ionicspark19_" in api_low and "emblem" not in ilow and "emblem" not in api_low:
            if not (("ionic spark" in utraits) or any("ionic spark emblem" in cl for cl in cur_lows)):
                return False
            # DA_MustBeOnISChamp3C: small snacks / lesser encore require 1, 2 or 3-cost Ionic Spark champion
            if "small" in api_low or "lesserencore" in api_low or "3c" in api_low:
                return int(crec.get("cost") or 1) <= 3
            return True
        if "remover" in ilow or "reforger" in ilow:
            return len(cur) >= 1
        if "masterwork" in ilow:
            return any(
                not any(ck in cl for ck in base_raws)
                and "emblem" not in cl
                and "radiant" not in cl
                for cl in cur_lows
            )
        if "duplicator" in ilow:
            ucost = int(crec.get("cost") or 1)
            # Verified via UE5 DA_Toast_Item_WrongCost1 ("Use on a 1-cost champion!") & DA_Toast_Item_WrongCost3
            max_c = 1 if "tiny" in ilow else (3 if "lesser" in ilow else 9)
            return ucost <= max_c

        # 2. Units already wearing Thief's Gloves have all 3 slots locked
        if any(any(tk in cl for tk in thief_kws) for cl in cur_lows):
            return False
        if "lucky item chest" in ilow:
            return len(cur) < 3
        if cat_low == "consumable":
            return True

        is_raw = any(ck == ilow or ck in ilow for ck in base_raws)
        existing_raw = [x for x in cur if any(ck in x.lower() for ck in base_raws)]

        # 3. Effective item after potential component fusion on target unit
        eff_low = ilow
        if is_raw and existing_raw:
            fused = self.lookup_item_recipe(existing_raw[0], iname)
            if fused and fused.get("en_name"):
                eff_low = str(fused["en_name"]).lower()

        # 4. Thief's Gloves requires 0 other items on the champion
        if any(tk in eff_low for tk in thief_kws):
            if is_raw:
                return len(cur) == 1 and len(existing_raw) == 1
            return len(cur) == 0

        # 5. 3-slot capacity rule (3 completed = full; 2 completed + 1 raw can ONLY accept a raw component)
        if len(cur) >= 3 and not (is_raw and len(existing_raw) >= 1):
            return False

        # 6. Unique item & duplicate Emblem check (including Radiant + base unique conflict)
        eff_base_low = eff_low[8:].strip() if eff_low.startswith("radiant ") else eff_low
        cur_base_lows = [cl[8:].strip() if cl.startswith("radiant ") else cl for cl in cur_lows]
        if (eff_low in self.unique_items_low or eff_base_low in self.unique_items_low or "emblem" in eff_low) and (
            eff_low in cur_lows or eff_base_low in cur_base_lows
        ):
            return False

        # 7. Native Trait Emblem check (cannot equip <Trait> Emblem onto a unit that already has <Trait>)
        if uname == "Akali" and any(k in eff_low for k in ("true damage emblem", "k/da emblem", "kda emblem")):
            return False
        if "emblem" in eff_low:
            tr_prefix = eff_low.replace("emblem", "").strip()
            if any(tr_prefix and (tr_prefix == ut or tr_prefix in ut) for ut in utraits):
                return False

        return True

    def choose_baron_charm(self, choices: List[str]) -> Dict[str, Any]:
        """Select highest-priority Baron Nashor One Monster Band instrument charm."""
        best_idx = 0
        best_prio = -1.0
        best_name = choices[0] if choices else "Riff Herald"
        for idx, raw in enumerate(choices):
            nr = _norm(raw)
            prio = 70.0
            for c_rec in self.charms.values():
                if _norm(c_rec.get("en_name")) in nr or _norm(c_rec.get("name")) in nr or _norm(c_rec.get("apiName")) == nr:
                    prio = float(c_rec.get("priority") or 75.0)
                    break
            if prio > best_prio:
                best_prio = prio
                best_idx = idx
                best_name = str(raw)
        return {"slot_index": best_idx, "matched_name": best_name, "priority": best_prio}

    def resolve_champion(
        self,
        name: Optional[str] = None,
        en_name: Optional[str] = None,
        api_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve any shop/board unit identifier into canonical champion record."""
        if api_name and api_name in self.champ_by_api:
            return self.champ_by_api[api_name]
        for candidate in (en_name, name, api_name):
            nk = _norm(candidate)
            if nk and nk in self.champ_by_norm:
                return self.champ_by_norm[nk]
        # Fuzzy OCR fallback on playable Set 19 champions
        for candidate in (en_name, name):
            nc = _norm_ocr(candidate)
            if not nc or len(nc) < 2:
                continue
            best_rec = None
            best_ratio = 0.0
            for pn, rec in self._playable_champ_norms:
                ratio = difflib.SequenceMatcher(None, nc, pn).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_rec = rec
            if best_rec is not None and best_ratio >= 0.78:
                return best_rec
        return None

    def _normalize_owned_counts(self, state: Dict[str, Any]) -> Dict[str, int]:
        """Merge `owned_counts` (+ optional `board_units`/`bench_units`) keyed by canonical en_name."""
        counts: Dict[str, int] = {}
        raw_owned = state.get("owned_counts") or {}
        if isinstance(raw_owned, dict):
            for k, v in raw_owned.items():
                try:
                    cnt = int(v)
                except (TypeError, ValueError):
                    continue
                if cnt <= 0:
                    continue
                rec = self.resolve_champion(en_name=k, name=k, api_name=k)
                cname = rec["en_name"] if rec else str(k)
                counts[cname] = max(counts.get(cname, 0), cnt)

        # Optionally incorporate explicit board_units / bench_units lists if owned_counts wasn't populated
        if not counts:
            for key in ("board_units", "bench_units"):
                for item in state.get(key) or []:
                    if isinstance(item, str):
                        rec = self.resolve_champion(en_name=item, name=item, api_name=item)
                        cname = rec["en_name"] if rec else item
                        counts[cname] = counts.get(cname, 0) + 1
                    elif isinstance(item, dict):
                        rec = self.resolve_champion(
                            name=item.get("name"),
                            en_name=item.get("en_name"),
                            api_name=item.get("apiName"),
                        )
                        cname = rec["en_name"] if rec else str(item.get("en_name") or item.get("name") or "")
                        if cname:
                            stars = int(item.get("stars") or 1)
                            copies = 1 if stars == 1 else (3 if stars == 2 else 9)
                            counts[cname] = counts.get(cname, 0) + copies
        return counts

    def _normalize_active_traits(self, state: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
        """Parse `active_traits` into {en_name: {count, target}}."""
        result: Dict[str, Dict[str, int]] = {}
        raw = state.get("active_traits") or []
        if isinstance(raw, dict):
            for k, v in raw.items():
                en = self._trait_en_name(k)
                cnt = int(v) if isinstance(v, (int, float)) else int(v.get("count", 0))
                bps = self.trait_breakpoints.get(en, [2, 4, 6])
                tgt = next((b for b in bps if b > cnt), bps[-1])
                result[en] = {"count": cnt, "target": tgt}
        elif isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                en = self._trait_en_name(entry.get("en_name") or entry.get("name") or entry.get("apiName"))
                if not en:
                    continue
                cnt = int(entry.get("count") or 0)
                tgt = entry.get("target")
                if tgt is None:
                    bps = self.trait_breakpoints.get(en, [2, 4, 6])
                    tgt = next((b for b in bps if b > cnt), bps[-1])
                result[en] = {"count": cnt, "target": int(tgt)}
        return result

    def _extract_scout_data(self, state: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Extract contested trait counts and contested unit counts from scouting state."""
        trait_contest: Dict[str, int] = {}
        unit_contest: Dict[str, int] = {}

        def _ingest_traits(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    en = self._trait_en_name(k)
                    try:
                        n = int(v)
                    except (TypeError, ValueError):
                        n = 1
                    trait_contest[en] = max(trait_contest.get(en, 0), n)
            elif isinstance(obj, list):
                for x in obj:
                    if isinstance(x, str):
                        en = self._trait_en_name(x)
                        trait_contest[en] = trait_contest.get(en, 0) + 1
                    elif isinstance(x, dict):
                        en = self._trait_en_name(x.get("en_name") or x.get("name"))
                        if en:
                            trait_contest[en] = trait_contest.get(en, 0) + int(x.get("players") or x.get("count") or 1)

        def _ingest_units(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    rec = self.resolve_champion(en_name=k, name=k, api_name=k)
                    cname = rec["en_name"] if rec else str(k)
                    try:
                        n = int(v)
                    except (TypeError, ValueError):
                        n = 1
                    unit_contest[cname] = max(unit_contest.get(cname, 0), n)
            elif isinstance(obj, list):
                for x in obj:
                    if isinstance(x, str):
                        rec = self.resolve_champion(en_name=x, name=x, api_name=x)
                        cname = rec["en_name"] if rec else x
                        unit_contest[cname] = unit_contest.get(cname, 0) + 1
                    elif isinstance(x, dict):
                        rec = self.resolve_champion(
                            name=x.get("name"), en_name=x.get("en_name"), api_name=x.get("apiName")
                        )
                        cname = rec["en_name"] if rec else str(x.get("en_name") or x.get("name") or "")
                        if cname:
                            unit_contest[cname] = unit_contest.get(cname, 0) + int(x.get("count") or 1)

        _ingest_traits(state.get("scout_traits"))
        _ingest_units(state.get("enemy_units"))

        enemy_scout = state.get("enemy_scout")
        if isinstance(enemy_scout, dict):
            has_st_top = bool(enemy_scout.get("scout_traits") or enemy_scout.get("contested_traits") or enemy_scout.get("traits"))
            has_eu_top = bool(enemy_scout.get("enemy_units") or enemy_scout.get("contested_units") or enemy_scout.get("units"))
            _ingest_traits(enemy_scout.get("scout_traits") or enemy_scout.get("contested_traits") or enemy_scout.get("traits"))
            _ingest_units(enemy_scout.get("enemy_units") or enemy_scout.get("contested_units") or enemy_scout.get("units"))
            # Support per-player list under enemy_scout["players"] ONLY when aggregate dicts weren't already populated
            if not has_st_top or not has_eu_top:
                for p in enemy_scout.get("players") or []:
                    if isinstance(p, dict):
                        if not has_st_top:
                            _ingest_traits(p.get("traits"))
                        if not has_eu_top:
                            _ingest_units(p.get("units"))

        return trait_contest, unit_contest

    # ------------------------------------------------------------------
    # 1. Comp Selection (`select_comp`)
    # ------------------------------------------------------------------

    def select_comp(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Select or lock the highest-EV Set 19 comp given board, traits, items, augments & scouting."""
        stage_num, round_num = parse_stage(state.get("stage"), state.get("level"))
        round_idx = stage_num * 10 + round_num

        owned = self._normalize_owned_counts(state)
        active_traits = self._normalize_active_traits(state)
        trait_contest, unit_contest = self._extract_scout_data(state)

        held_items = [str(x) for x in (state.get("items") or []) if x]
        for u_grp_sc in (state.get("board_units") or [], state.get("bench_units") or []):
            for u_obj_sc in u_grp_sc:
                if isinstance(u_obj_sc, dict):
                    for eq_i in (u_obj_sc.get("items") or []):
                        if eq_i:
                            held_items.append(str(eq_i))
        held_components = [str(x) for x in (state.get("components") or [])]
        held_augments = [str(x) for x in (state.get("augments") or [])]
        locked_id = state.get("locked_comp") or state.get("current_comp") or state.get("target_comp")

        # Normalize held components to canonical English component names
        norm_comps: List[str] = []
        for raw_c in held_components:
            canon = self.component_aliases.get(_norm(raw_c))
            if canon:
                norm_comps.append(canon)
        norm_items = {_norm(it) for it in held_items}
        norm_augs = {_norm(a) for a in held_augments}

        rankings: List[Dict[str, Any]] = []
        for comp in self.comps:
            cid = comp["id"]
            usets = self.comp_unit_sets[cid]
            core_traits = comp.get("core_traits", [])

            # --- A) Owned unit score ---
            unit_score = 0.0
            comp_tp_sc = str(comp.get("tempo_profile") or "").lower()
            is_r6_comp_sc = ("reroll_6" in comp_tp_sc) or ("reroll_5" in comp_tp_sc)
            has_carry_2star = owned.get(comp["main_carry"]["en_name"], 0) >= 3
            for uname, cnt in owned.items():
                star_mult = 1.0 if cnt == 1 else (1.7 if cnt == 2 else 2.6)
                if uname in usets["main_carry"]:
                    # R&D #195: Don't let 1-2 copies of a 2-cost reroll carry dominate Stage 2-3 ahead of 4/5c Fast-8/9 comps!
                    mc_w = 14.0 if (is_r6_comp_sc and cnt < 3 and stage_num <= 3) else 24.0
                    unit_score += mc_w * star_mult
                elif uname in usets["main_tank"]:
                    unit_score += 18.0 * star_mult
                elif uname in usets["secondary_carry"]:
                    unit_score += 16.0 * star_mult
                elif uname in usets["late"]:
                    _u_c_sc = int((self.resolve_champion(en_name=uname) or {}).get("cost") or 3)
                    late_w = 8.5 if (is_r6_comp_sc and not has_carry_2star and _u_c_sc <= 2 and stage_num <= 4) else 13.0
                    unit_score += late_w * star_mult
                elif uname in usets["mid"]:
                    unit_score += (9.0 if stage_num <= 3 else 6.0) * star_mult
                elif uname in usets["early"]:
                    unit_score += (7.5 if stage_num <= 2 else (4.5 if stage_num == 3 else 2.0)) * star_mult

            # --- B) Active trait score ---
            trait_score = 0.0
            for idx, ct in enumerate(core_traits):
                ten = ct["en_name"]
                if ten in active_traits:
                    ac = active_traits[ten]["count"]
                    weight = 5.5 if idx == 0 else (4.0 if idx == 1 else 2.8)
                    trait_score += min(ac, ct["target"]) * weight
                    if ac >= ct["target"]:
                        trait_score += 6.0

            # --- C) Item & component affinity ---
            item_score = 0.0
            pref_comps = set(comp.get("preferred_components", []))
            for c_en in norm_comps:
                if c_en in pref_comps:
                    item_score += 4.5
            carry_item_norms = {_norm(it["en_name"]) for it in comp.get("carry_items", [])}
            sec_item_norms = {_norm(it["en_name"]) for it in comp.get("secondary_items", []) if isinstance(it, dict) and it.get("en_name")}
            tank_item_norms = {_norm(it["en_name"]) for it in comp.get("tank_items", [])}
            ct_target_by_norm = {_norm(t["en_name"]): int(t.get("target") or 2) for t in core_traits if t.get("en_name")}
            comp_tr_norms = {_norm(t) for t in self.comp_trait_sets[cid]}
            for raw_it_sc in held_items:
                nit = _norm(raw_it_sc)
                raw_low = raw_it_sc.lower()
                if "emblem" in raw_low:
                    emb_tr_n = _norm(raw_low.replace("emblem", "").strip())
                    emb_tgt = ct_target_by_norm.get(emb_tr_n, 0)
                    if emb_tgt >= 4:
                        item_score += 40.0 if stage_num <= 2 else 30.0
                    elif emb_tgt == 3:
                        item_score += 26.0
                    elif emb_tr_n and emb_tr_n in comp_tr_norms:
                        item_score += 14.0
                elif nit in carry_item_norms:
                    item_score += 9.0
                elif nit in sec_item_norms:
                    item_score += 6.5
                elif nit in tank_item_norms:
                    item_score += 5.0

            # --- D) Chosen augment affinity (scaled by core_traits vertical depth) ---
            aug_score = 0.0
            pref_aug_norms = {_norm(a) for a in comp.get("preferred_augments", [])}
            ct_meta_by_en = {
                ct["en_name"]: (idx_ct, int(ct.get("target") or 2))
                for idx_ct, ct in enumerate(core_traits)
                if ct.get("en_name")
            }
            for na in norm_augs:
                aug_rec = self.aug_by_norm.get(na)
                assoc = {self._trait_en_name(t) for t in aug_rec.get("associatedTraits", [])} if aug_rec else set()
                matched_tr = assoc & self.comp_trait_sets[cid]
                has_assoc_match = bool(matched_tr)
                is_deep_vertical = False
                is_mid_vertical = False
                for mtr in matched_tr:
                    ct_idx_m, ct_tgt_m = ct_meta_by_en.get(mtr, (99, 1))
                    if ct_tgt_m >= 4 or (ct_idx_m == 0 and ct_tgt_m >= 2):
                        is_deep_vertical = True
                    elif ct_tgt_m == 3:
                        is_mid_vertical = True
                if has_assoc_match and any(k in na for k in ("crown", "circlet")):
                    # Scale Prismatic Trait Crown/Circlet by vertical depth so 2-piece splashes never tie primary verticals!
                    if is_deep_vertical:
                        aug_score += 46.0
                    elif is_mid_vertical:
                        aug_score += 30.0
                    else:
                        aug_score += 14.0
                elif has_assoc_match and "crest" in na:
                    if is_deep_vertical:
                        aug_score += 34.0
                    elif is_mid_vertical:
                        aug_score += 22.0
                    else:
                        aug_score += 10.0
                elif na in pref_aug_norms:
                    aug_score += 24.0 if is_deep_vertical else 22.0
                elif has_assoc_match:
                    if is_deep_vertical:
                        aug_score += 18.0
                    elif is_mid_vertical:
                        aug_score += 14.0
                    else:
                        aug_score += 8.0

            # R&D #253: General Trait Emblem affinity (held in bag OR equipped on board/bench, e.g. Emblem Ensemble!)
            _all_emblem_names: List[str] = []
            for _it_raw in (state.get("items") or []):
                if "emblem" in str(_it_raw).lower():
                    _all_emblem_names.append(str(_it_raw))
            for _ug_emb in (state.get("board_units") or [], state.get("bench_units") or []):
                for _u_emb in _ug_emb:
                    if isinstance(_u_emb, dict):
                        for _it_u in (_u_emb.get("items") or []):
                            if "emblem" in str(_it_u).lower():
                                _all_emblem_names.append(str(_it_u))
            for _emb_raw in _all_emblem_names:
                _emb_trait_raw = re.sub(r"\s*emblem\s*$", "", _emb_raw, flags=re.IGNORECASE).strip()
                _emb_en = self._trait_en_name(_emb_trait_raw)
                if _emb_en and _emb_en in self.comp_trait_sets[cid]:
                    _ct_idx_e, _ct_tgt_e = ct_meta_by_en.get(_emb_en, (99, 1))
                    if _ct_tgt_e >= 4 or (_ct_idx_e == 0 and _ct_tgt_e >= 2):
                        aug_score += 20.0
                    elif _ct_tgt_e == 3:
                        aug_score += 14.0
                    else:
                        aug_score += 7.0

            # --- E) Contested penalty from scouting ---
            contested_penalty = 0.0
            primary_trait = core_traits[0]["en_name"] if core_traits else ""
            secondary_trait = core_traits[1]["en_name"] if len(core_traits) > 1 else ""
            primary_contest = trait_contest.get(primary_trait, 0)
            secondary_contest = trait_contest.get(secondary_trait, 0)
            carry_contest = unit_contest.get(comp["main_carry"]["en_name"], 0)
            tank_contest = unit_contest.get(comp["main_tank"]["en_name"], 0)

            if primary_contest >= 2:
                contested_penalty += 14.0 + (primary_contest - 2) * 8.0
            elif primary_contest == 1:
                contested_penalty += 4.0

            if secondary_contest >= 2:
                contested_penalty += 6.0

            if carry_contest >= 3:
                contested_penalty += 16.0
            elif carry_contest >= 1:
                contested_penalty += carry_contest * 4.5

            if tank_contest >= 3:
                contested_penalty += 8.0
            elif tank_contest >= 1:
                contested_penalty += tank_contest * 2.0

            # If we already hit 2* main carry or committed via Trait Crown augment, discount contest penalty
            if has_carry_2star or aug_score >= 18.0:
                contested_penalty *= 0.4

            # --- F) Hysteresis / Lock bonus ONLY once we actually hold real units/augments for this comp ---
            lock_bonus = 0.0
            hp = state.get("hp")
            gold = state.get("gold")
            carry_cost = int(comp["main_carry"].get("cost") or 4)
            carry_owned = owned.get(comp["main_carry"]["en_name"], 0)
            sec_cost_sc = int(comp["secondary_carry"].get("cost") or 4)
            sec_owned_sc = owned.get(comp["secondary_carry"]["en_name"], 0)
            tank_cost_sc = int(comp["main_tank"].get("cost") or 4)
            tank_owned_sc = owned.get(comp["main_tank"]["en_name"], 0)
            # R&D #195 + #224: Bailout Pivot Valve — if we are healthy/rich at 3-2..4-2 on a reroll_6 comp
            # WITHOUT real carry copies, pivot to Fast-8/9. For multi-unit <=2c reroll comps (e.g. Hyperpop
            # with Ziggs 2* + Kobuko 2* + Tristana + Lulu = 7+ core copies in #99 3-2..3-5), count low-cost
            # secondary/tank core copies so gold oscillating around 35g NEVER flickers to an empty Fast-8 comp!
            r6_low_core_sum = (
                (carry_owned if carry_cost <= 2 else 0)
                + (sec_owned_sc if sec_cost_sc <= 2 else 0)
                + (tank_owned_sc if tank_cost_sc <= 2 else 0)
            )
            r6_multi_core_online = (
                (sec_cost_sc <= 2 or tank_cost_sc <= 2)
                and r6_low_core_sum >= 6
                and max(carry_owned, sec_owned_sc if sec_cost_sc <= 2 else 0) >= 3
            )
            r6_high_hp_bailout = (
                is_r6_comp_sc
                and not r6_multi_core_online
                and aug_score < 18.0
                and 32 <= round_idx <= 45
                and (
                    (carry_owned < 4 and (hp is None or int(hp) >= 65) and (gold or 0) >= 35)
                    or (round_idx >= 35 and carry_owned <= 2 and (hp is None or int(hp) >= 45))
                )
            )
            if locked_id and locked_id == cid and not r6_high_hp_bailout and (unit_score >= 22.0 or aug_score >= 15.0):
                if stage_num <= 2:
                    lock_bonus = 6.0
                elif stage_num == 3:
                    lock_bonus = 14.0
                else:
                    lock_bonus = 24.0

            # Slight tempo tie-breaker + Encounter bias + Tier prior
            tempo_bonus = 0.0
            if r6_high_hp_bailout:
                # Overcome low-cost early/late unit_score inflation (~75-85 pts) so healthy openers with <4 reroll carry copies actually pivot to Fast-8/9!
                tempo_bonus -= 85.0 if (carry_owned < 4 and (hp is None or int(hp) >= 65) and (gold or 0) >= 35) else 72.0
            elif is_r6_comp_sc and 32 <= round_idx <= 42 and carry_owned >= 5:
                tempo_bonus += 10.0
            elif (
                stage_num >= 3
                and ("fast_8" in comp_tp_sc or "fast_9" in comp_tp_sc)
                and carry_cost >= 4
                and hp is not None
                and int(hp) >= 70
                and (gold or 0) >= 35
            ):
                # Reward high-HP/high-econ early winners with Fast-8/9 Lv9-10 Top-1 ceiling (87% of lobby winners hit Lv9-10!)
                tempo_bonus += 9.0
            if cid == "heartsteel_legendary_flex" and hp is not None and hp >= 75 and (gold or 0) >= 40 and stage_num >= 3:
                tempo_bonus += 5.0
            comp_tier = str(comp.get("tier") or "A").upper()
            if comp_tier == "S":
                tempo_bonus += 3.0
            elif comp_tier == "B":
                tempo_bonus -= 2.0
            # Live MetaTFT 1.08M-game patch-strength prior (R&D #138):
            # Modest upside (+6) so lobby contest checks remain decisive, but real downside (-14) against
            # 4.66-5.23 Avg patch traps (true_damage_akali 4.79, heartsteel 5.10, boyband_rakan 5.23)!
            mt_avg = comp.get("metatft_avg")
            mt_games = int(comp.get("metatft_games") or 0)
            if mt_avg is not None and mt_games >= 2000:
                delta_mt = 4.50 - float(mt_avg)
                if delta_mt >= 0.0:
                    tempo_bonus += min(6.0, delta_mt * 20.0)
                else:
                    tempo_bonus += max(-14.0, delta_mt * 28.0)

            # R&D #153 Data-Driven Bayesian Real Ranked + MetaTFT Lv9 Ceiling + Patch Trend Prior
            if self.all_data_advisor is not None and getattr(self.all_data_advisor, "priors_ready", False):
                dp_rec = self.all_data_advisor.get_comp_data_prior(cid)
                if dp_rec is not None:
                    tempo_bonus += float(dp_rec.get("total_prior_bonus") or 0.0)

            # Gate 7-cost & 5-cost main-carry comps: NEVER force Sona/Rakan/Smeech at Lv6-7 or bleeding HP!
            cur_lv = int(state.get("level") or (stage_num + 2))
            if carry_cost >= 7 and carry_owned == 0:
                if cur_lv < 8 or (hp is not None and int(hp) < 65) or ((gold or 0) < 40 and cur_lv < 9):
                    tempo_bonus -= 48.0
            elif carry_cost == 5 and carry_owned == 0 and cur_lv < 8 and (hp is not None and int(hp) < 50):
                owns_4cost_bridge = any(
                    owned.get(u["en_name"], 0) > 0 for u in comp.get("late_units", []) if int(u.get("cost") or 0) == 4
                )
                if not owns_4cost_bridge:
                    tempo_bonus -= 18.0

            # R&D #153 Unlock-Gate Condition Guard (Stage 1-3, carry not yet owned, no trait crown/aug lock):
            # Never blind-force Set 19 unlockable-carry comps (Ashe / Jinx / Akali) without their unlock enablers!
            if stage_num <= 3 and carry_owned == 0 and aug_score < 18.0 and locked_id != cid:
                if cid == "juggernaut_ashe_beachpop":
                    has_bp_unit = any(
                        owned.get(u_bp, 0) > 0 for u_bp in ("Taric", "Syndra", "Zoe", "Lulu", "Zac", "Taliyah")
                    )
                    n_items_total = len(state.get("items") or []) + len(state.get("components") or [])
                    for _ug in (state.get("board_units") or [], state.get("bench_units") or []):
                        for _uu in _ug:
                            if isinstance(_uu, dict):
                                n_items_total += len(_uu.get("items") or [])
                    if not has_bp_unit or n_items_total < 2:
                        tempo_bonus -= 12.0
                elif cid == "ionic_spark_jinx_carry":
                    ionic_owned = sum(
                        1 for u_is in ("Annie", "Aurora", "Elise", "Gwen", "Lillia", "Neeko", "Kennen", "Tristana")
                        if owned.get(u_is, 0) > 0
                    )
                    if ionic_owned < 2:
                        tempo_bonus -= 10.0
                elif cid == "true_damage_akali_yasuo":
                    td_owned = sum(
                        1 for u_td in ("Ekko", "Senna", "Yasuo", "Qiyana", "Kennen")
                        if owned.get(u_td, 0) > 0
                    )
                    if td_owned < 2:
                        tempo_bonus -= 10.0

            # R&D #171: `bodyguard_jax_reroll` relies on Seraphine (`DA_Seraphine19_Indie`, unlock: 4 rerolls BEFORE 2-4!)
            # as its sole ranged carry & free-unit economy engine (MetaTFT 3.45 avg w/ Seraphine vs 0/3 Top 4 without her!).
            # After 2-4 without Seraphine, she is PERMANENTLY LOCKED — pivot off to K/DA / Renegade / Slayer unless >=6 Jax!
            if cid == "bodyguard_jax_reroll" and owned.get("Seraphine", 0) == 0 and aug_score < 18.0:
                if round_idx >= 24 and owned.get("Jax", 0) < 6:
                    tempo_bonus -= 58.0
                elif stage_num <= 2 and owned.get("Jax", 0) < 3 and locked_id != cid:
                    tempo_bonus -= 16.0

            # R&D #206A: 7 Pentakill Mordekaiser (modeled on 15-winstreak 100-HP Top 1 'muốn ăn gà rán' & Top 2 'Tứn'):
            # Unlocking Kayle (4 unique Pentakill @ Lv7) + Mordekaiser (9 unique Pentakill star levels) is hugely dominant
            # when holding Pentakill Emblem (enables 7 Pentakill at Lv7/8!) or early 2* Pentakill star momentum!
            if cid == "pentakill_juggernaut_bruiser":
                _pk_units_set = {"Olaf", "Gnar", "Karthus", "Viego", "Kayle", "Yorick", "Mordekaiser"}
                _pk_stars = sum(
                    (3 if owned.get(u_pk, 0) >= 9 else (2 if owned.get(u_pk, 0) >= 3 else (1 if owned.get(u_pk, 0) >= 1 else 0)))
                    for u_pk in _pk_units_set
                )
                _has_pk_emblem = any("pentakill emblem" in str(x).lower() for x in (state.get("items") or [])) or any(
                    "pentakill emblem" in str(it_e).lower()
                    for _ug_e in (state.get("board_units") or [], state.get("bench_units") or [])
                    for _u_e in _ug_e if isinstance(_u_e, dict)
                    for it_e in (_u_e.get("items") or [])
                )
                if _has_pk_emblem:
                    tempo_bonus += 18.0
                    _pk_stars += 1
                if owned.get("Mordekaiser", 0) >= 1:
                    tempo_bonus += 14.0
                elif stage_num <= 4 and _pk_stars >= 7:
                    tempo_bonus += 12.0
                elif stage_num <= 3 and _pk_stars >= 5:
                    tempo_bonus += 8.0

            enc_rule = self.get_encounter_rule(state.get("encounter"))
            if enc_rule:
                tb = enc_rule.get("tempo_bias")
                comp_tp = str(comp.get("tempo_profile") or "")
                if enc_rule.get("xp_discount") or tb == "fast_9":
                    if "fast_8" in comp_tp or "fast_9" in comp_tp or "legendary" in cid:
                        tempo_bonus += 7.5
                    elif ("reroll_5" in comp_tp or "reroll_6" in comp_tp) and locked_id != cid and max((owned.get(mc, 0) for mc in usets["main_carry"]), default=0) < 6:
                        tempo_bonus -= 5.5
                elif tb == "reroll" and ("reroll" in comp_tp):
                    tempo_bonus += 5.5
                elif tb == "vertical" and any(ct["target"] >= 5 for ct in core_traits):
                    tempo_bonus += 4.5
                enc_api_cur = str(enc_rule.get("apiName") or "")
                if enc_api_cur == "DA_19_5CostEncounter" and stage_num <= 4:
                    for u_own_nm, u_own_cnt in owned.items():
                        if u_own_cnt > 0 and int((self.resolve_champion(en_name=u_own_nm) or {}).get("cost") or 0) == 5:
                            if u_own_nm in (usets["main_carry"] | usets["secondary_carry"] | usets["main_tank"]):
                                tempo_bonus += 16.0
                            elif u_own_nm in usets["late"]:
                                tempo_bonus += 10.0
                elif enc_api_cur == "DA_19_SuperstarEncounter":
                    st_champ = str(state.get("starting_champion") or "")
                    if st_champ and st_champ in usets["all"]:
                        tempo_bonus += 16.0 if (st_champ in usets["late"] or st_champ in (usets["main_carry"] | usets["secondary_carry"] | usets["main_tank"])) else 11.0

            # Empirical self-learning bonus from prior matches (bounded [-4, +4])
            emp_comp_bonus = float(self.learned_weights["comp_bonuses"].get(cid, 0.0))

            # Deterministic micro tie-breaker (zero-signal clean default order)
            total = round(
                unit_score + trait_score + item_score + aug_score + lock_bonus + tempo_bonus + emp_comp_bonus - contested_penalty,
                2,
            )

            if contested_penalty >= 22.0:
                c_level = "heavy"
            elif contested_penalty >= 12.0:
                c_level = "contested"
            elif contested_penalty >= 4.0:
                c_level = "light"
            else:
                c_level = "uncontested"

            rankings.append(
                {
                    "comp_id": cid,
                    "comp_name": comp["name"],
                    "archetype": comp.get("archetype", ""),
                    "positioning_style": comp.get("positioning_style", "back_corner_carry"),
                    "score": total,
                    "unit_score": round(unit_score, 2),
                    "trait_score": round(trait_score, 2),
                    "item_score": round(item_score, 2),
                    "augment_score": round(aug_score, 2),
                    "lock_bonus": round(lock_bonus, 2),
                    "contested_penalty": round(contested_penalty, 2),
                    "contested_level": c_level,
                    "main_carry": comp["main_carry"]["en_name"],
                    "main_tank": comp["main_tank"]["en_name"],
                }
            )

        rankings.sort(key=lambda r: (-r["score"], r["comp_id"]))
        best = rankings[0]
        locked = bool(
            (round_idx >= 35 and best["score"] >= 28.0)
            or (round_idx >= 41)
            or best["augment_score"] >= 18.0
        )

        reasons: List[str] = []
        if best["unit_score"] > 0:
            reasons.append(f"units={best['unit_score']}")
        if best["trait_score"] > 0:
            reasons.append(f"traits={best['trait_score']}")
        if best["item_score"] > 0:
            reasons.append(f"items={best['item_score']}")
        if best["augment_score"] > 0:
            reasons.append(f"augments={best['augment_score']}")
        if best["contested_penalty"] > 0:
            reasons.append(f"contest=-{best['contested_penalty']}")
        if not reasons:
            reasons.append("flex_default_opener")

        return {
            "comp_id": best["comp_id"],
            "comp_name": best["comp_name"],
            "archetype": best["archetype"],
            "positioning_style": best["positioning_style"],
            "score": best["score"],
            "locked": locked,
            "contested_level": best["contested_level"],
            "main_carry": best["main_carry"],
            "main_tank": best["main_tank"],
            "reason": f"Selected {best['comp_name']} ({', '.join(reasons)})",
            "ranking": rankings,
        }

    # ------------------------------------------------------------------
    # 2. Shop, Interest, Level Curve & Rolldown (`plan_shop_actions`)
    # ------------------------------------------------------------------

    def _target_level_for_stage(self, stage_num: int, round_num: int, tempo_profile: str = "fast_8") -> int:
        round_idx = stage_num * 10 + round_num
        if round_idx < 21:
            return 3
        if round_idx < 25:
            return 4
        if round_idx < 32:
            return 5
        if round_idx < 41:
            return 6
        if round_idx < 42:
            return 7
        if round_idx < 52:
            return 8
        return 9

    def _extract_boss_profile(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """R&D #186: Extract Lobby Boss damage/heal/tank profile & 4-5c deny targets (or infer from enemy_scout)."""
        es = state.get("enemy_scout") if isinstance(state.get("enemy_scout"), dict) else {}
        bp = state.get("boss_profile") or es.get("boss_profile")
        if isinstance(bp, dict) and bp.get("dmg_type"):
            return bp
        players = es.get("players") if isinstance(es.get("players"), list) else []
        if not players:
            return {"dmg_type": "mixed", "heavy_heal": False, "heavy_tank": False, "deny_targets": {}}
        b0 = players[0] if isinstance(players[0], dict) else {}
        ap_w, ad_w = 0.0, 0.0
        for u_b in (b0.get("units") or []):
            rec_b = self.resolve_champion(en_name=u_b.get("en_name")) or {}
            role_b = str(rec_b.get("role") or "")
            w_b = float(int(rec_b.get("cost") or 1))
            if "Magic" in role_b and "Tank" not in role_b:
                ap_w += w_b
            elif "Attack" in role_b and "Tank" not in role_b:
                ad_w += w_b
        dmg_type = "magic" if ap_w > ad_w * 1.35 else ("physical" if ad_w > ap_w * 1.35 else "mixed")
        deny_targets: Dict[str, Dict[str, Any]] = {}
        for pl in players[:2]:
            if not isinstance(pl, dict):
                continue
            for u_b in (pl.get("units") or []):
                un_b = str(u_b.get("en_name") or "")
                rec_b = self.resolve_champion(en_name=un_b)
                if not rec_b:
                    continue
                c_b = int(rec_b.get("cost") or 0)
                if c_b in (4, 5) and un_b not in deny_targets and len(deny_targets) < 4:
                    deny_targets[un_b] = {"cost": c_b, "stars": int(u_b.get("stars", 1) or 1), "owner": str(pl.get("name") or "")}
        return {"name": str(b0.get("name") or ""), "dmg_type": dmg_type, "heavy_heal": False, "heavy_tank": False, "deny_targets": deny_targets}

    def _score_shop_card(
        self,
        card: Dict[str, Any],
        comp: Dict[str, Any],
        owned: Dict[str, int],
        active_traits: Dict[str, Dict[str, int]],
        shop_name_counts: Dict[str, int],
        stage_num: int,
        round_num: int,
        bench_full: bool,
        frontline_count: int,
        backline_count: int,
        eff_level: int = 4,
        under_fielded_exact: bool = False,
        has_exact_team_size: bool = False,
        hp: Optional[int] = None,
        bench_count: int = 0,
        superstar_unit: str = "",
        has_star_power: bool = False,
        board_unit_names: Optional[Set[str]] = None,
        deny_targets: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        slot = int(card.get("slot", 0))
        if card.get("bought"):
            return {
                "slot": slot,
                "en_name": card.get("en_name") or card.get("name") or "",
                "apiName": card.get("apiName") or "",
                "cost": int(card.get("cost") or 0),
                "score": -100.0,
                "priority": "skip",
                "may_break_interest": False,
                "reasons": ["already_bought"],
            }

        rec = self.resolve_champion(
            name=card.get("name"),
            en_name=card.get("en_name"),
            api_name=card.get("apiName"),
        )
        en_name = rec["en_name"] if rec else str(card.get("en_name") or card.get("name") or "")
        api_name = rec["apiName"] if rec else str(card.get("apiName") or "")
        cost = int(card.get("cost") if card.get("cost") is not None else (rec["cost"] if rec else 1))
        traits = rec["traits"] if rec else []
        rng = rec["range"] if rec else 1
        role = rec["role"] if rec else ""

        cid = comp["id"]
        usets = self.comp_unit_sets[cid]
        core_trait_names = self.comp_trait_sets[cid]
        owned_cnt = owned.get(en_name, 0)
        in_shop_cnt = shop_name_counts.get(en_name, 1)

        in_comp_main = en_name in (usets["main_carry"] | usets["secondary_carry"] | usets["main_tank"])
        in_comp_late = en_name in usets["late"]
        in_comp_mid = en_name in usets["mid"]
        in_comp_early = en_name in usets["early"]
        in_comp_any = en_name in usets["all"]

        # Board staffing check: never fight 3v7 with 50g in the bank!
        # R&D #222C: In Stage 4+, if board is already full (not under_fielded_exact, e.g. fielding 2x Kobuko 2*
        # at 8/8 on Hyperpop reroll in #98 5-2), do NOT mark under_fielded=True and trigger buy-sell ping-pong
        # on random off-comp 1* units!
        unique_owned = len(owned)
        comp_units_owned = sum(1 for u in owned if u in usets["all"])
        under_fielded = (under_fielded_exact and bench_count == 0) or (
            unique_owned < eff_level and (stage_num <= 3 or under_fielded_exact)
        )
        critical_hp = hp is not None and hp <= 25

        # Check whether buying this card auto-merges into 2* (1st or 2nd) or 3*
        completes_2star = owned_cnt == 2
        completes_2nd_2star = owned_cnt == 5
        completes_3star = owned_cnt == 8
        auto_merges_from_shop = completes_2star or completes_2nd_2star or completes_3star
        forms_pair = owned_cnt in (1, 4, 7)
        shop_pair = owned_cnt == 0 and in_shop_cnt >= 2

        reasons: List[str] = []
        score = 0.0
        may_break_interest = False

        # Bench-full guard: only allow auto-merging buys (2*, 2nd 2*, or 3* completion)
        if bench_full and not auto_merges_from_shop:
            return {
                "slot": slot,
                "en_name": en_name,
                "apiName": api_name,
                "cost": cost,
                "score": -50.0,
                "priority": "skip",
                "may_break_interest": False,
                "reasons": ["bench_full_no_merge"],
            }

        # Already 2-star (owned >= 3): do NOT waste gold on 4th copies unless:
        # 1) Reroll comp chasing 3* on main_carry / secondary_carry / main_tank (slow-roll above 50g!), OR
        # 2) Stage 5+ 4-cost core carry/tank 3* win-condition (ONLY once Lv9 is reached or 5c main_carry isn't blocked, and NEVER fall through to +34..+48 must_buy!), OR
        # 3) Already at 7+ copies of any comp unit!
        if owned_cnt >= 3 and owned_cnt < 9:
            comp_tempo_3s = str(comp.get("tempo_profile") or "").lower()
            is_reroll_comp = "reroll" in comp_tempo_3s
            mc_rec_3s = comp.get("main_carry") or {}
            mc_cost_3s = int(mc_rec_3s.get("cost") or 4)
            mc_name_3s = str(mc_rec_3s.get("en_name") or "")
            mt_rec_3s = comp.get("main_tank") or {}
            mt_cost_3s = int(mt_rec_3s.get("cost") or 4)
            mt_name_3s = str(mt_rec_3s.get("en_name") or "")
            waiting_on_5c_lv9 = (
                not is_reroll_comp
                and eff_level <= 8
                and (
                    owned.get(mc_name_3s, 0) < 3
                    or (mt_cost_3s <= 4 and owned.get(mt_name_3s, 0) < 3)
                    or ("fast_9" in comp_tempo_3s)
                    or (hp is not None and hp <= 42)
                )
            )
            has_unupgraded_comp_5c = any(
                1 <= owned.get(u5, 0) < 3 and int((self.resolve_champion(en_name=u5) or {}).get("cost") or 0) >= 5
                for u5 in usets["late"]
            )
            # R&D #228A: On reroll comps at critical HP (Stage 5+, HP<=25) or when main_carry is 1-2 copies
            # from 3* (7/9 or 8/9) at Stage 5+ or HP<=42, NEVER burn 3g+ buying 4th/5th copies (owned<6) of non-carry
            # 2* units (e.g. Ekko #4/#5 in #101 5-2/5-3 while Qiyana was 8/9 at 7 HP)!
            _mc_own_3s = owned.get(mc_name_3s, 0)
            _reroll_3s_blocked = (
                is_reroll_comp
                and en_name != mc_name_3s
                and owned_cnt < 6
                and (
                    (stage_num >= 5 and hp is not None and hp <= 25)
                    or (_mc_own_3s in (7, 8) and (stage_num >= 5 or (hp is not None and hp <= 42)))
                )
            )
            chasing_3star = (
                # R&D #174A: On reroll comps, auto-chase 3* ONLY on 1-3 cost reroll cores (not 4-cost secondary carries like Graves!)
                (is_reroll_comp and in_comp_main and cost <= 3 and stage_num >= 3 and not _reroll_3s_blocked)
                or (bool(superstar_unit) and en_name == superstar_unit)
                or (
                    in_comp_main
                    and cost in (3, 4)
                    and (
                        owned_cnt >= 6
                        or (owned_cnt == 5 and (eff_level >= 9 or (not waiting_on_5c_lv9 and (hp is None or hp >= 38))))
                        or (
                            cost == 3
                            and stage_num >= 5
                            and eff_level >= 8
                            and not waiting_on_5c_lv9
                            and not has_unupgraded_comp_5c
                        )
                        or (
                            cost == 4
                            and stage_num >= 5
                            and eff_level >= 9
                            and (hp is None or hp >= 40)
                            and not waiting_on_5c_lv9
                            and not has_unupgraded_comp_5c
                        )
                    )
                )
                or (owned_cnt >= 7 and in_comp_any)
            )
            if not chasing_3star:
                return {
                    "slot": slot,
                    "en_name": en_name,
                    "apiName": api_name,
                    "cost": cost,
                    "owned": owned_cnt,
                    "score": -25.0,
                    "priority": "skip",
                    "may_break_interest": False,
                    "reasons": ["already_2star_save_econ"],
                }
            if completes_3star:
                c3_score = 54.0
                c3_prio = "must_buy"
                c3_break = True
            elif owned_cnt >= 6:
                c3_score = 32.0
                c3_prio = "buy"
                c3_break = True
            elif owned_cnt == 5 or is_reroll_comp:
                # R&D #219: On a reroll comp, NEVER pass over a free shop copy of main_carry (cost <= 3,
                # owned 3..5) to save 1g interest (fixed #97 3-7 skipping Qiyana #4 at 51g)!
                _is_reroll_mc_c3 = bool(is_reroll_comp and en_name in usets["main_carry"] and cost <= 3)
                c3_score = 32.0 if _is_reroll_mc_c3 else 24.0
                c3_prio = "buy"
                c3_break = _is_reroll_mc_c3
            else:
                c3_score = 17.5
                c3_prio = "flex_if_free_interest"
                c3_break = False
            return {
                "slot": slot,
                "en_name": en_name,
                "apiName": api_name,
                "cost": cost,
                "owned": owned_cnt,
                "score": c3_score,
                "priority": c3_prio,
                "may_break_interest": c3_break,
                "reasons": ["chase_3star_wincon"],
            }
        elif owned_cnt >= 9:
            return {
                "slot": slot,
                "en_name": en_name,
                "apiName": api_name,
                "cost": cost,
                "owned": owned_cnt,
                "score": -50.0,
                "priority": "skip",
                "may_break_interest": False,
                "reasons": ["already_3star"],
            }

        # 1) Comp membership base score
        if en_name in usets["main_carry"]:
            score += 48.0 if critical_hp else 42.0
            may_break_interest = True
            reasons.append("main_carry")
        elif en_name in usets["main_tank"]:
            score += 42.0 if critical_hp else 36.0
            may_break_interest = True
            reasons.append("main_tank")
        elif en_name in usets["secondary_carry"]:
            score += 38.0 if critical_hp else 34.0
            may_break_interest = True
            reasons.append("secondary_carry")
        elif in_comp_late:
            primary_ct_late = str((comp["core_traits"][0] if comp.get("core_traits") else {}).get("en_name") or "")
            mc_rec_l = comp.get("main_carry") or {}
            mt_rec_l = comp.get("main_tank") or {}
            mc_unupgraded = owned.get(str(mc_rec_l.get("en_name") or ""), 0) < 3 and int(mc_rec_l.get("cost") or 4) <= 4
            mt_unupgraded = owned.get(str(mt_rec_l.get("en_name") or ""), 0) < 3 and int(mt_rec_l.get("cost") or 4) <= 4
            late_owned_cnt = sum(1 for u_l in usets["late"] if owned.get(u_l, 0) > 0)
            unfielded_overflow_late = (not board_unit_names) or (en_name not in board_unit_names)
            if (
                stage_num >= 5
                and eff_level <= 8
                and not under_fielded
                and cost <= 4
                and primary_ct_late not in traits
                and (
                    (owned_cnt == 0 and late_owned_cnt >= eff_level and (mc_unupgraded or mt_unupgraded))
                    or (owned_cnt <= 1 and not completes_2star and late_owned_cnt >= eff_level + 1 and unfielded_overflow_late)
                )
            ):
                return {
                    "slot": slot,
                    "en_name": en_name,
                    "apiName": api_name,
                    "cost": cost,
                    "owned": owned_cnt,
                    "score": -10.0,
                    "priority": "skip",
                    "may_break_interest": False,
                    "reasons": ["lv8_full_late_focus_core_2star"],
                }
            score += 34.0 if critical_hp else 29.0
            may_break_interest = True
            reasons.append("comp_late_unit")
        elif in_comp_mid:
            mid_late_owned_cnt = sum(1 for u_l in usets["late"] if owned.get(u_l, 0) > 0)
            unfielded_mid_merge = (
                mid_late_owned_cnt >= eff_level
                and bench_count < 8
                and ((not board_unit_names) or (en_name not in board_unit_names))
            )
            mc_u_mid = comp.get("main_carry") or {}
            mt_u_mid = comp.get("main_tank") or {}
            core_4c_unup_mid = (
                (owned.get(str(mc_u_mid.get("en_name") or ""), 0) < 3 and int(mc_u_mid.get("cost") or 4) <= 4)
                or (owned.get(str(mt_u_mid.get("en_name") or ""), 0) < 3 and int(mt_u_mid.get("cost") or 4) <= 4)
            )
            mid_fills_missing_core_trait = any(
                tr in core_trait_names
                and (
                    tr not in active_traits
                    or int(active_traits[tr].get("prestige") or 0) <= 0
                    or (int(active_traits[tr].get("count") or 0) + 1 == int(active_traits[tr].get("target") or 99))
                )
                for tr in traits
            )
            if (
                stage_num >= 4
                and not under_fielded
                and (
                    (
                        stage_num >= 5
                        and eff_level >= 8
                        and (not completes_2star or unfielded_mid_merge)
                        and (
                            "reroll" not in str(comp.get("tempo_profile") or "").lower()
                            or (
                                bool(board_unit_names)
                                and en_name not in board_unit_names
                                and owned_cnt < 3
                                and en_name not in (
                                    str((comp.get("main_carry") or {}).get("en_name") or ""),
                                    str((comp.get("main_tank") or {}).get("en_name") or ""),
                                    str((comp.get("secondary_carry") or {}).get("en_name") or ""),
                                )
                            )
                        )
                    )
                    or (
                        mid_late_owned_cnt >= eff_level
                        and bool(board_unit_names)
                        and en_name not in board_unit_names
                        and (
                            "reroll" in str(comp.get("tempo_profile") or "").lower()
                            or owned_cnt == 0
                            or stage_num >= 5
                        )
                    )
                    or (
                        # R&D #210A + #216B: At Stage 4+ Lv8+ on non-reroll comps, never burn roll fuel
                        # buying 0-owned non-late mid_units that don't fill an inactive/breakpoint core trait
                        # (e.g. Ekko in K/DA at #95 4-2), OR pairing disposable mid_units (Ekko/Syndra)
                        # while core 4c carry/tank is still < 2*!
                        eff_level >= 8
                        and "reroll" not in str(comp.get("tempo_profile") or "").lower()
                        and (
                            (
                                owned_cnt == 0
                                and (
                                    (hp is not None and hp <= 38)
                                    or mid_late_owned_cnt >= eff_level - 1
                                    or not mid_fills_missing_core_trait
                                )
                            )
                            or (
                                owned_cnt == 1
                                and not completes_2star
                                and (
                                    (bool(board_unit_names) and en_name not in board_unit_names)
                                    or core_4c_unup_mid
                                )
                            )
                        )
                    )
                )
            ):
                return {
                    "slot": slot,
                    "en_name": en_name,
                    "apiName": api_name,
                    "cost": cost,
                    "owned": owned_cnt,
                    "score": -12.0,
                    "priority": "skip",
                    "may_break_interest": False,
                    "reasons": ["stage4plus_skip_unfielded_nonlate_mid"],
                }
            score += 26.0 if stage_num <= 4 else 18.0
            if stage_num <= 4 and (
                completes_2star
                or forms_pair
                or shop_pair
                or owned_cnt == 0
                or under_fielded
                or comp_units_owned < 5
            ):
                may_break_interest = True
            reasons.append("comp_mid_unit")
        elif in_comp_early:
            if stage_num == 1:
                score += 24.0
                may_break_interest = True
            elif stage_num == 2:
                score += 20.0
                if under_fielded or completes_2star or forms_pair or shop_pair or owned_cnt == 0:
                    may_break_interest = True
            elif stage_num == 3:
                score += 16.0
                if under_fielded or completes_2star or forms_pair or shop_pair:
                    may_break_interest = True
            else:
                # Stage 4+: skip pure early-only 1-2 cost filler (e.g. 0-owned Olaf in TD) unless under-fielded,
                # completing a 2* upgrade (frees bench space!), or pairing an already-held vertical trait carrier (target >= 6)!
                primary_ct = comp["core_traits"][0] if comp.get("core_traits") else {}
                is_prismatic_vertical_piece = any(
                    tr in active_traits
                    and int(active_traits[tr].get("target") or 0) >= 9
                    and int(active_traits[tr].get("count") or 0) >= int(active_traits[tr].get("target") or 10) - 2
                    and owned_cnt == 0
                    for tr in traits
                )
                is_vertical_carrier = (
                    int(primary_ct.get("target") or 0) >= 6
                    and primary_ct.get("en_name") in traits
                    and owned_cnt in (1, 2)
                ) or is_prismatic_vertical_piece
                cid_cur = comp["id"]
                needs_unlock_piece = (
                    (cid_cur == "heartsteel_legendary_flex" and owned.get("Alune", 0) == 0 and owned_cnt == 0 and bool(set(traits) & {"Heartsteel", "Prodigy"}))
                    or (cid_cur == "beach_pop_arcanist_ap" and owned.get("Zac", 0) == 0 and owned_cnt == 0 and bool(set(traits) & {"Beach Pop", "Juggernaut"}))
                    or (cid_cur == "pentakill_juggernaut_bruiser" and (owned.get("Kayle", 0) == 0 or owned.get("Mordekaiser", 0) == 0) and owned_cnt < 3 and "Pentakill" in traits)
                    or (cid_cur == "kda_choreographer_ahri" and (owned.get("Akali", 0) == 0 or has_star_power) and owned_cnt < 3 and "K/DA" in traits)
                    or (cid_cur in ("true_damage_akali_yasuo", "slayer_yone_yasuo_carry") and owned.get("Yasuo", 0) == 0 and owned_cnt < 3 and bool(set(traits) & {"True Damage", "Slayer"}))
                    or (cid_cur == "rock_trickshot_ad" and owned.get("Vayne", 0) == 0 and owned_cnt < 3 and bool(set(traits) & {"Rock", "Trickshot"}))
                )
                if (
                    cost <= 2
                    and not in_comp_late
                    and not in_comp_mid
                    and not under_fielded
                    and not completes_2star
                    and not is_vertical_carrier
                    and not needs_unlock_piece
                ):
                    return {
                        "slot": slot,
                        "en_name": en_name,
                        "apiName": api_name,
                        "cost": cost,
                        "owned": owned_cnt,
                        "score": -15.0,
                        "priority": "skip",
                        "may_break_interest": False,
                        "reasons": ["stage4_skip_early_filler"],
                    }
                if is_prismatic_vertical_piece:
                    score += 38.0
                    may_break_interest = True
                    reasons.append("prismatic_vertical_cap_piece")
                elif needs_unlock_piece:
                    score += 22.0
                    # R&D #206B: Fast-track Pentakill 9-star Mordekaiser / 4-unique Kayle unlock pairs (Olaf/Gnar/Karthus/Viego)
                    if cid_cur == "pentakill_juggernaut_bruiser" and (completes_2star or owned_cnt == 0):
                        may_break_interest = True
                    reasons.append("set19_unlock_quest_piece")
                else:
                    score += 14.0 if (under_fielded or completes_2star or is_vertical_carrier) else 4.0
                if under_fielded:
                    may_break_interest = True
            reasons.append("comp_early_unit")

        # 2) Upgrade / Pair bonus
        if completes_2star:
            if in_comp_any or stage_num <= 2:
                score += 35.0
                may_break_interest = True
                reasons.append("2star_upgrade")
            elif stage_num == 3 and cost <= 3:
                score += 18.0
                may_break_interest = under_fielded
                reasons.append("midgame_2star_flex")
            else:
                score += 10.0 if under_fielded else 2.0
                reasons.append("offcomp_late_2star_low")
        elif forms_pair:
            if in_comp_any:
                score += 18.0
                if under_fielded or stage_num == 1 or cost >= 4:
                    may_break_interest = True
                reasons.append("comp_pair")
            elif stage_num == 1:
                score += 18.0
                may_break_interest = True
                reasons.append("stage1_pair")
            elif (stage_num <= 2 and cost <= 2) or (stage_num <= 3 and cost <= 3 and under_fielded):
                score += 12.0
                reasons.append("early_mid_pair")
        elif shop_pair and stage_num <= 3:
            if in_shop_cnt >= 3 and stage_num <= 2 and cost <= 2:
                # Instant 3-of-a-kind 2-star in a single early shop!
                score += 44.0
                may_break_interest = True
                reasons.append("instant_shop_2star")
            elif in_comp_any:
                score += 18.0
                may_break_interest = True
                reasons.append("comp_shop_pair")
            elif stage_num == 1 and cost <= 2:
                score += 16.0
                may_break_interest = True
                reasons.append("stage1_shop_pair")
            elif under_fielded and ((stage_num <= 2 and cost <= 2) or (stage_num == 3 and cost in (2, 3))):
                score += 15.0
                may_break_interest = True
                reasons.append("underfielded_shop_pair")

        # 3) Trait activation & comp trait synergy
        shared_core = [t for t in traits if t in core_trait_names]
        if shared_core and not in_comp_any:
            primary_ct_br = str((comp["core_traits"][0] if comp.get("core_traits") else {}).get("en_name") or "")
            allow_early_bridge = (
                stage_num == 1
                or under_fielded
                or (
                    stage_num == 2
                    and (
                        comp_units_owned < 3
                        or primary_ct_br in traits
                        or owned_cnt > 0
                        or (cost == 1 and shop_pair)
                        or in_shop_cnt >= 3
                    )
                )
                or (
                    stage_num == 3
                    and owned_cnt > 0
                    and (completes_2star or (primary_ct_br in traits and comp_units_owned < 4))
                )
            )
            if allow_early_bridge:
                score += 12.0 * len(shared_core)
                if under_fielded or shop_pair:
                    score += 8.0
                    may_break_interest = True
                reasons.append(f"core_trait_bridge({','.join(shared_core)})")
            elif cost >= 5 and (
                under_fielded
                or completes_2star
                or (eff_level >= 9 and (forms_pair or bench_count <= 6))
                or (forms_pair and bench_count <= 5)
            ):
                if under_fielded or completes_2star or eff_level >= 9:
                    score += 18.0 * len(shared_core)
                else:
                    score += 15.5
                if under_fielded or completes_2star:
                    may_break_interest = True
                reasons.append(f"late_5c_trait_flex({','.join(shared_core)})")
            elif cost == 4 and (under_fielded or completes_2star):
                score += 16.0 * len(shared_core)
                may_break_interest = True
                reasons.append(f"underfielded_4c_trait_flex({','.join(shared_core)})")
            elif under_fielded and cost >= 3:
                score += 14.0
                may_break_interest = True
                reasons.append(f"underfielded_trait_bridge({','.join(shared_core)})")

        if under_fielded and owned_cnt == 0 and stage_num >= 4 and cost >= 4 and not in_comp_any and not shared_core:
            # Never fight 8v9 after pushing Lv8/Lv9: allow a 4/5-cost unit to temporarily fill an empty board slot! (R&D #136)
            score += 18.0 if cost >= 5 else 15.0
            may_break_interest = True
            reasons.append(f"underfielded_{cost}c_slot_fill")
        elif (
            cost >= 5
            and not in_comp_any
            and not shared_core
            and stage_num >= 5
            and (eff_level >= 9 or (eff_level == 8 and (hp is None or hp >= 35)))
            and en_name in (
                "Wukong", "Janna", "Teemo", "Xayah", "Zeri", "Sona",
                "Dr. Mundo", "Pyke", "Vi", "Bard", "Yuumi", "Mordekaiser", "Vayne", "Rakan",
            )
        ):
            # R&D #195: Lv 9-10 Top-1 5-Cost Cap Splash (87% of lobby Top 1s hit Lv9-10 averaging 2.4 five-costs!)
            if completes_2star:
                score += 36.0
                may_break_interest = True
                reasons.append("lv9_5c_2star_cap")
            elif (forms_pair or shop_pair) and bench_count <= 7:
                score += 30.0
                if eff_level >= 9:
                    may_break_interest = True
                reasons.append("lv9_5c_pair_cap")
            elif eff_level >= 9 and bench_count <= 5:
                score += 26.0
                reasons.append("lv9_5c_splash_cap")

        if owned_cnt == 0:
            for tr in traits:
                if tr in active_traits:
                    ac = active_traits[tr]["count"]
                    tgt = active_traits[tr]["target"]
                    if ac + 1 == tgt:
                        if in_comp_any or (tr in core_trait_names and (stage_num <= 2 or under_fielded or shop_pair or cost >= 4)):
                            bonus = 12.0
                        elif stage_num <= 2 or under_fielded or shop_pair or cost >= 4:
                            bonus = 6.0 if stage_num <= 3 else 3.0
                        else:
                            bonus = 0.0
                        if bonus > 0.0:
                            score += bonus
                            reasons.append(f"activates_{tr}_{tgt}")

        # 4) Under-fielded board emergency filler (prevent fighting 4v7 with 40+ gold!)
        if under_fielded and stage_num >= 2:
            is_front = rng == 1 or ("Tank" in role) or ("Fighter" in role)
            if in_comp_any or shared_core:
                score += 10.0
                may_break_interest = True
                reasons.append("underfielded_comp_need")
            elif cost >= 3 and (is_front and frontline_count < max(2, eff_level // 2)):
                score += 20.0
                may_break_interest = True
                reasons.append("underfielded_frontline_tank")
            elif cost >= 4:
                score += 22.0
                may_break_interest = True
                reasons.append("underfielded_4cost_tempo")

        # 5) Stage 1 strong opener balance (frontline + backline)
        if stage_num == 1 and cost <= 2:
            is_front = rng == 1 or ("Tank" in role) or ("Fighter" in role)
            is_back = rng >= 3 or ("Marksman" in role) or ("Caster" in role)
            # Check if unit belongs to ANY of our 4 Set 19 meta comps
            in_any_meta = any(en_name in self.comp_unit_sets[c["id"]]["all"] for c in self.comps)
            if in_any_meta and not in_comp_any:
                score += 12.0
                reasons.append("stage1_meta_flex")
            if is_front and (frontline_count == 0 or (frontline_count < 2 and (in_any_meta or forms_pair or shop_pair))):
                score += 10.0
                reasons.append("need_frontline")
            elif is_back and (backline_count == 0 or (backline_count < 2 and (in_any_meta or forms_pair or shop_pair))):
                score += 10.0
                reasons.append("need_backline")
            if cost == 1:
                score += 4.0

        # 5) Late-game off-comp 5/7-cost legendary splash cap (exact Set 19 5c/7c utility & frontline legends!)
        s_tier_5costs = {
            "Nunu & Willump", "Dr. Mundo", "Rell", "Janna", "Vladimir", "Taliyah",
            "Gwen", "Lee Sin", "Twisted Fate", "Vi", "Mordekaiser",
            "Sona", "Rakan", "Baron Nashor", "Smeech",
        }
        unique_5c_traits = {
            "Record Mogul", "Disco", "Beat Master", "Windblessed", "Melodic Heart",
            "Tango", "Hype Man", "Mariachi", "Goth", "Producer", "Boy Band", "One Monster Band",
        }
        completes_board_trait = any(
            (tr in active_traits and active_traits[tr]["count"] + 1 == active_traits[tr]["target"])
            for tr in traits
        )
        activates_any_trait = completes_board_trait or any(
            tr in ("Frontman", "Manager", "Jazz", "Prodigy", "Illbeats")
            or tr in unique_5c_traits
            for tr in traits
        )
        late_owned_5c = sum(1 for u_l in usets["late"] if owned.get(u_l, 0) > 0)
        can_park_pure_splash = under_fielded or (eff_level >= 9 and bench_count <= 4 and late_owned_5c < eff_level)
        is_splash_5cost = False
        if stage_num >= 4 and eff_level >= 8 and cost >= 5 and not in_comp_any:
            if completes_2star:
                score += 38.0
                may_break_interest = True
                is_splash_5cost = True
                reasons.append("late_5cost_2star_upgrade")
            elif forms_pair and (eff_level >= 9 or under_fielded or bench_count <= 4):
                score += 28.0 if (eff_level >= 9 or under_fielded) else 18.0
                may_break_interest = bool(eff_level >= 9 or under_fielded)
                is_splash_5cost = True
                reasons.append("late_5cost_pair_upgrade")
            elif (shared_core or (en_name in s_tier_5costs and completes_board_trait)) and (under_fielded or (eff_level >= 9 and can_park_pure_splash)):
                score += 26.0 if stage_num >= 5 else 24.0
                is_splash_5cost = True
                reasons.append("late_5cost_trait_cap")
            elif en_name in s_tier_5costs and activates_any_trait and can_park_pure_splash:
                score += 26.0 if stage_num >= 5 else 24.0
                is_splash_5cost = True
                reasons.append("late_5cost_unique_cap")
            elif stage_num >= 5 and en_name in s_tier_5costs and owned_cnt == 0 and can_park_pure_splash:
                score += 23.0
                is_splash_5cost = True
                reasons.append("stage5_stier_5cost_splash")

        # 5b) In-Distribution MetaTFT Lv9 Cap Top-1 Piece Bonus (mined from 7,433 real Lv8-Lv10 boards!)
        if (
            self.all_data_advisor is not None
            and getattr(self.all_data_advisor, "board_ready", False)
            and stage_num >= 5
            and eff_level >= 8
            and cost >= 5
            and not in_comp_any
            and bench_count <= 5
        ):
            cap_rec = self.all_data_advisor.get_comp_lv9_cap_bonus(comp["id"], en_name)
            if cap_rec is not None and (eff_level >= 9 or under_fielded or completes_2star or cap_rec["p9"] >= 0.25):
                lift_c = max(0.0, cap_rec["base9"] - cap_rec["avg"])
                cap_bon = min(22.0, 10.0 + cap_rec["p9"] * 12.0 + lift_c * 10.0)
                score += cap_bon
                is_splash_5cost = True
                if completes_2star or eff_level >= 9:
                    may_break_interest = True
                reasons.append(f"metatft_lv9_cap(avg={cap_rec['avg']:.2f},p9={cap_rec['p9']:.0%})")

        # 5c) R&D #153 MetaTFT `comp_options.json` Lv8/Lv9 Flex Variant Bonus (4/5/7-cost proven flex units)
        if (
            self.all_data_advisor is not None
            and getattr(self.all_data_advisor, "priors_ready", False)
            and stage_num >= 4
            and eff_level >= 8
            and cost >= 4
            and not in_comp_any
            and not is_splash_5cost
            and bench_count <= 5
            and (hp is None or hp >= 25 or completes_2star or under_fielded)
        ):
            flex_rec = self.all_data_advisor.get_comp_flex_variant_unit(comp["id"], en_name)
            if flex_rec is not None:
                d8 = float(flex_rec.get("delta8") or 0.0)
                d9 = float(flex_rec.get("delta9") or 0.0)
                p8 = float(flex_rec.get("p8") or 0.0)
                p9 = float(flex_rec.get("p9") or 0.0)
                emb_r = float(flex_rec.get("emblem_rate") or 0.0)
                best_d = max(d8, d9)
                # R&D #216A: Guard against high-emblem-rate (>45%) or near-zero-delta MetaTFT cluster
                # artifacts (e.g. Garen/Yone with emblem_rate=0.80+, delta8=0.002 in K/DA at #95 4-2)
                # that waste Lv8 roll budget only to be sold immediately by bench cleanup!
                mc_fx = comp.get("main_carry") or {}
                mt_fx = comp.get("main_tank") or {}
                core_4c_unup_fx = (
                    (owned.get(str(mc_fx.get("en_name") or ""), 0) < 3 and int(mc_fx.get("cost") or 4) <= 4)
                    or (owned.get(str(mt_fx.get("en_name") or ""), 0) < 3 and int(mt_fx.get("cost") or 4) <= 4)
                )
                emblem_gated_flex = emb_r >= 0.45
                # R&D #233A: Restrict strong_lv8_flex strictly to eff_level == 8 so Lv 9 NEVER buys units
                # with negative delta9 (e.g. Ahri d8=+0.23, d9=-0.09 in Slayer at #103 6-1 -> buy-sell ping-pong)!
                strong_lv8_flex = (
                    not emblem_gated_flex
                    and eff_level == 8
                    and (
                        (cost >= 5 and p8 >= 0.20 and d8 >= 0.05)
                        or (
                            d8 >= 0.08
                            and (under_fielded or completes_board_trait or completes_2star)
                            and (under_fielded or cost >= 5 or not core_4c_unup_fx)
                        )
                    )
                )
                strong_lv9_flex = (
                    not emblem_gated_flex
                    and eff_level >= 9
                    and (d9 >= 0.08 or (p9 >= 0.15 and d9 >= 0.03))
                )
                if strong_lv8_flex or strong_lv9_flex or (not emblem_gated_flex and completes_2star and best_d >= 0.08):
                    flex_bon = min(24.0, 10.0 + max(0.0, best_d) * 20.0 + max(p8, p9) * 10.0)
                    score += flex_bon
                    is_splash_5cost = True
                    if completes_2star or under_fielded or (eff_level >= 9 and best_d >= 0.10):
                        may_break_interest = True
                    reasons.append(f"metatft_flex_var(d={best_d:+.2f},p8={p8:.0%})")

        # 5d) R&D #186: Stage 5+ Boss Hate-Drafting (hold 1 copy of Lobby Boss's 4-5c carry/tank with spare gold/bench)
        is_boss_deny = False
        if (
            stage_num >= 5
            and eff_level >= 8
            and not in_comp_any
            and not is_splash_5cost
            and owned_cnt == 0
            and cost in (4, 5)
            and bench_count <= 5
            and (hp is None or hp >= 25)
            and deny_targets
            and en_name in deny_targets
        ):
            score += 24.0
            is_boss_deny = True
            reasons.append(f"deny_boss_{en_name}")

        # 6) Off-comp penalty after Stage 1 to prevent econ waste
        if stage_num >= 2 and not in_comp_any and not shared_core and not completes_2star and not is_splash_5cost and not is_boss_deny:
            score -= 10.0
            reasons.append("off_comp_skip")

        # 7) Small empirical combat-victory bonus from TFT.log match history (bounded [0, +2.5])
        emp_u = float(self.learned_weights["champion_win_bonuses"].get(en_name, 0.0))
        if emp_u > 0.0 and (in_comp_any or shared_core or stage_num <= 2):
            score += emp_u
            reasons.append(f"emp_win_+{emp_u:.1f}")

        # Priority classification
        if is_boss_deny:
            priority = "deny_boss"
        elif score >= 36.0:
            priority = "must_buy"
        elif score >= 20.0:
            priority = "buy"
        elif score >= 14.0 and stage_num == 1:
            priority = "buy"
        elif score >= 15.0:
            priority = "flex_if_free_interest"
        else:
            priority = "skip"

        return {
            "slot": slot,
            "en_name": en_name,
            "apiName": api_name,
            "cost": cost,
            "owned": owned_cnt,
            "score": round(score, 2),
            "priority": priority,
            "may_break_interest": may_break_interest,
            "reasons": reasons or ["low_value"],
        }

    def plan_shop_actions(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Plan shop purchases, XP clicks, and rerolls using Challenger TFT tempo & econ rules."""
        stage_num, round_num = parse_stage(state.get("stage"), state.get("level"))
        round_idx = stage_num * 10 + round_num
        stage_str = f"{stage_num}-{round_num}"

        gold: Optional[int] = int(state["gold"]) if state.get("gold") is not None else None
        level: Optional[int] = int(state["level"]) if state.get("level") is not None else None
        xp_needed: Optional[int] = int(state["xp_needed"]) if state.get("xp_needed") is not None else None
        hp: Optional[int] = int(state["hp"]) if state.get("hp") is not None else None
        # Note: UE5 raw `streak` is unsigned magnitude; prefer signed `win_streak` (+win / -loss).
        win_streak: int = int(state.get("win_streak") or 0)
        loss_streak: int = max(0, -win_streak)
        streak: int = max(0, win_streak)
        team_size: int = int(state.get("team_size") or 0)
        team_size_max: int = int(state.get("team_size_max") or 0)
        under_fielded_exact = team_size_max > 0 and team_size < team_size_max
        bench_full = bool(state.get("bench_full", False))

        comp_choice = self.select_comp(state)
        comp = self.comp_by_id[comp_choice["comp_id"]]
        owned = self._normalize_owned_counts(state)
        active_traits = self._normalize_active_traits(state)
        shop = list(state.get("shop") or [])

        # Estimate current frontline / backline counts for Stage 1 opener balancing
        frontline_count = 0
        backline_count = 0
        for uname, cnt in owned.items():
            rec = self.resolve_champion(en_name=uname)
            if rec:
                if rec["range"] == 1 or "Tank" in rec["role"] or "Fighter" in rec["role"]:
                    frontline_count += 1
                else:
                    backline_count += 1

        # Count duplicates appearing together inside current shop
        shop_name_counts: Dict[str, int] = {}
        for card in shop:
            if card.get("bought"):
                continue
            rec = self.resolve_champion(
                name=card.get("name"), en_name=card.get("en_name"), api_name=card.get("apiName")
            )
            cname = rec["en_name"] if rec else str(card.get("en_name") or card.get("name") or "")
            if cname:
                shop_name_counts[cname] = shop_name_counts.get(cname, 0) + 1

        eff_level_pre = level if level is not None else self._target_level_for_stage(stage_num, round_num)
        raw_bench_count = len(state.get("bench_units") or [])
        if bench_full and raw_bench_count < 9:
            raw_bench_count = 9
        # If ANY card in this shop auto-merges (owned in 2, 5, 8) and we can afford it, score non-merging cards
        # normally so dynamic bench simulation below can buy them right after the merge frees bench slots!
        shop_has_affordable_merge = any(
            owned.get(cname, 0) in (2, 5, 8)
            and (gold is None or int((self.resolve_champion(en_name=cname) or {}).get("cost") or 1) <= gold)
            for cname in shop_name_counts
        )

        enc_rule_pre = self.get_encounter_rule(state.get("encounter")) or {}
        superstar_nm = str(state.get("starting_champion") or "") if str(enc_rule_pre.get("apiName") or "") == "DA_19_SuperstarEncounter" else ""
        has_star_pwr_pre = any("star power" in str(a).lower() for a in (state.get("augments") or state.get("held_augments") or []) if a)
        board_unit_names = {
            str(u_b.get("en_name") or "")
            for u_b in (state.get("board_units") or [])
            if isinstance(u_b, dict) and not u_b.get("immovable") and u_b.get("en_name")
        }
        # Score all shop cards
        boss_prof_shop = self._extract_boss_profile(state)
        boss_deny_set_shop = set((boss_prof_shop.get("deny_targets") or {}).keys()) if stage_num >= 5 else set()
        scored_cards: List[Dict[str, Any]] = []
        for idx, card in enumerate(shop):
            c = dict(card)
            if "slot" not in c:
                c["slot"] = idx
            scored_cards.append(
                self._score_shop_card(
                    card=c,
                    comp=comp,
                    owned=owned,
                    active_traits=active_traits,
                    shop_name_counts=shop_name_counts,
                    stage_num=stage_num,
                    round_num=round_num,
                    bench_full=(bench_full and not shop_has_affordable_merge),
                    frontline_count=frontline_count,
                    backline_count=backline_count,
                    eff_level=eff_level_pre,
                    under_fielded_exact=under_fielded_exact,
                    has_exact_team_size=(team_size_max > 0),
                    hp=hp,
                    bench_count=raw_bench_count,
                    superstar_unit=superstar_nm,
                    has_star_power=has_star_pwr_pre,
                    board_unit_names=board_unit_names,
                    deny_targets=boss_deny_set_shop,
                )
            )

        # Determine if currently in a rolldown / emergency window
        emergency_low_hp = hp is not None and hp < 35
        very_low_hp_reroll = hp is not None and hp < 40
        eff_level = level if level is not None else self._target_level_for_stage(stage_num, round_num)
        target_level = self._target_level_for_stage(stage_num, round_num, comp.get("tempo_profile", "fast_8"))
        carry_name = comp["main_carry"]["en_name"]
        carry_cost = int(comp["main_carry"].get("cost") or 4)
        sec_name = comp["secondary_carry"]["en_name"]
        sec_cost = int(comp["secondary_carry"].get("cost") or 4)
        tank_name = comp["main_tank"]["en_name"]
        tank_cost = int(comp["main_tank"].get("cost") or 4)

        def _has_4c_late_carry_2s(own_map: Dict[str, int]) -> bool:
            return any(
                int(u.get("cost") or 0) == 4
                and own_map.get(u["en_name"], 0) >= 3
                and "Tank" not in str(u.get("role") or "")
                for u in (comp.get("late_units") or [])
            )

        def _is_lvl_stabilized(own_map: Dict[str, int], lv_chk: int) -> Tuple[bool, bool, bool]:
            c_2s = own_map.get(carry_name, 0) >= 3
            t_2s = own_map.get(tank_name, 0) >= 3
            if comp["id"] == "gufeng_xayah_leesin" and not t_2s and own_map.get("Wukong", 0) == 0 and own_map.get("Leona", 0) >= 3:
                # Wukong unlocks after 25,000 ally damage with Xayah; Leona 2* stabilizes frontline until Wukong unlocks
                t_2s = True
            if lv_chk <= 8:
                _has_alt_high_tank_2s = any(
                    int(u.get("cost") or 0) >= 4
                    and own_map.get(u["en_name"], 0) >= 3
                    and ("Tank" in str(u.get("role") or "") or int(u.get("range") or 4) == 1)
                    for u in (comp.get("mid_units") or []) + (comp.get("late_units") or [])
                )
                t_ok = (t_2s or (tank_cost == 4 and _has_alt_high_tank_2s)) if tank_cost <= 4 else (
                    own_map.get(tank_name, 0) >= 1
                    or any(
                        int(u.get("cost") or 0) in (3, 4) and own_map.get(u["en_name"], 0) >= 3
                        for u in (comp.get("mid_units") or []) + (comp.get("late_units") or [])
                        if "Tank" in str(u.get("role") or "") or int(u.get("range") or 4) == 1
                    )
                )
                # R&D #184 + #202: Never donkey-roll 50-96g at Lv8 chasing a 3%-odds / quest-locked 5-cost main carry
                # (e.g. Teemo/Jinx in #83 where 48 rolls at Lv8 burned 96g while already holding 6-8 two-stars!).
                # Stabilize & push Lv9 (10% 5-cost odds) when >=4 two-stars at HP>=50 OR >=5 two-stars + tank 2* at HP>=35!
                _two_star_cnt_stab = sum(1 for _cnt_s in own_map.values() if _cnt_s >= 3)
                if carry_cost >= 5 and (
                    (_two_star_cnt_stab >= 4 and (hp is None or hp >= 50))
                    or (_two_star_cnt_stab >= 5 and t_ok and (hp is None or hp >= 35))
                    or (_two_star_cnt_stab >= 6 and t_ok)
                ):
                    return True, True, True
                _has_any_5c_2s = any(
                    cnt_5 >= 3 and int((self.resolve_champion(en_name=nm_5) or {}).get("cost") or 0) >= 5
                    for nm_5, cnt_5 in own_map.items()
                )
                _has_3c_plus_3s = any(
                    cnt_3s >= 9 and int((self.resolve_champion(en_name=nm_3s) or {}).get("cost") or 0) >= 3
                    for nm_3s, cnt_3s in own_map.items()
                )
                # R&D #240: On healthy stacked Lv8 boards (HP>=50, >=4 two-stars), hitting a 4/5c secondary carry 2*,
                # a 5c 2*, or a 3c+ 3* carry stabilizes Lv8 so we rebuild econ & push Lv9 (33% 4c / 15% 5c odds)
                # instead of donkey-rolling to 10g every round chasing one unhit 4c (e.g. #113 4-5 Locke 2* + Bard 3* + Galio 2* at 68 HP).
                _alt_4c_carry_ok = (
                    carry_cost == 4
                    and (hp is None or hp >= 50)
                    and _two_star_cnt_stab >= 4
                    and (
                        (sec_cost >= 4 and own_map.get(sec_name, 0) >= 3)
                        or _has_any_5c_2s
                        or _has_3c_plus_3s
                    )
                )
                # Never drain 80g rolling for a 2* 5-cost/7-cost at Lv8 (3% odds)! Stabilize on 1* 5c OR any 2* 4c/5c carry -> push Lv9!
                c_ok = (c_2s or _alt_4c_carry_ok) if carry_cost <= 4 else (
                    own_map.get(carry_name, 0) >= 1
                    or _has_any_5c_2s
                    or (sec_cost <= 4 and own_map.get(sec_name, 0) >= 3)
                    or _has_4c_late_carry_2s(own_map)
                )
                return c_ok, t_ok, (c_ok and t_ok)
            return c_2s, t_2s, (c_2s and t_2s)

        carry_2star, tank_2star, board_stabilized = _is_lvl_stabilized(owned, eff_level)

        held_augs_early = [str(a).lower() for a in (state.get("augments") or state.get("held_augments") or []) if a]
        if 21 <= round_idx <= 23 and any("time skip" in a for a in held_augs_early):
            return {
                "target_comp": comp["id"],
                "using_free_reroll": False,
                "target_comp_name": comp["name"],
                "stage": stage_str,
                "target_level": target_level,
                "buy_slots": [],
                "should_buy_xp": False,
                "xp_clicks": 0,
                "should_reroll": False,
                "interest_floor": _interest_bracket(gold, 50) if gold is not None else 0,
                "gold_after_actions": gold,
                "board_stabilized": bool(board_stabilized),
                "reason": f"stage={stage_str}; comp={comp['id']}; time_skip_shop_disabled_2_1_to_2_3; buy=[]",
                "scores": scored_cards,
            }

        in_rolldown_window = bool(
            emergency_low_hp
            or (stage_num >= 6 and eff_level >= 8)
            or (round_idx >= 42 and eff_level >= 8 and not board_stabilized)
            or (round_idx == 51 and eff_level >= 8 and not board_stabilized)
            or (round_idx == 32 and hp is not None and hp < 55)
        )

        # --- Select buy_slots in descending score order with interest discipline ---
        buy_slots: List[int] = []
        sim_gold = gold
        sim_owned = dict(owned)
        # Preserve enough gold at 2-1 for Lv4 click (4g) when gold >= 6 (or >= 4 with an early 2* upgrade & >= 4 units)
        has_early_2star = any(c >= 3 for c in owned.values())
        can_push_21_lv4 = (
            round_idx == 21
            and eff_level < 4
            and gold is not None
            and (gold >= 6 or (gold >= 4 and has_early_2star and len(owned) >= 4))
        )
        reserve_for_21_xp = 4 if can_push_21_lv4 else 0

        unaffordable_must_buy = False
        shop_lock_targets: List[str] = []
        _comp_sets_cur = self.comp_unit_sets.get(comp["id"], {})
        _lock_core_set = set(_comp_sets_cur.get("core") or set())
        _lock_all_set = set(_comp_sets_cur.get("all") or set())
        sim_bench = raw_bench_count
        merge_first_slots: List[int] = []
        regular_buy_slots: List[int] = []
        # Evaluate auto-merging cards first when bench is crowded (>= 8) so freed slots unlock follow-up buys in the same shop!
        ordered_entries = sorted(
            scored_cards,
            key=lambda x: (
                0 if (raw_bench_count >= 8 and owned.get(x["en_name"], 0) in (2, 5, 8)) else 1,
                -x["score"],
                x["cost"],
                x["slot"],
            ),
        )
        for entry in ordered_entries:
            if entry["priority"] == "skip":
                continue
            # R&D #186: Never let boss hate-drafting break interest or delay leveling — buy ONLY with spare gold!
            if entry["priority"] == "deny_boss":
                if sim_gold is None or sim_bench >= 6 or (sim_gold - entry["cost"]) < (8 if (stage_num >= 6 and eff_level >= 9) else 20):
                    continue
                if _interest_bracket(sim_gold) > _interest_bracket(sim_gold - entry["cost"]):
                    continue
            cost = entry["cost"]
            cname = entry["en_name"]
            # Dynamic update if buying two copies of the same unit in one shop!
            cur_owned = sim_owned.get(cname, 0)
            if cur_owned >= 9:
                continue
            if cur_owned >= 3 and owned.get(cname, 0) < 3:
                # Earlier slot in this exact shop ALREADY completed 2*! Never buy a 4th copy off stale 2*-upgrade score unless reroll core!
                is_reroll_core_dup = (
                    ("reroll" in str(comp.get("tempo_profile") or "").lower())
                    and cost <= 3
                    and (cname in (carry_name, sec_name, tank_name))
                )
                if not is_reroll_core_dup:
                    continue
            dynamic_upgrade = cur_owned in (2, 5, 8)
            dynamic_pair = cur_owned in (1, 4, 7)
            if sim_bench >= 9 and not dynamic_upgrade:
                continue

            if sim_gold is not None:
                if cost > sim_gold:
                    if entry["priority"] == "must_buy" or (dynamic_upgrade and cost >= 3):
                        unaffordable_must_buy = True
                    # R&D #178: High-value unaffordable hit worth locking shop via Server_ShopLock
                    _is_key_unit = cname in (carry_name, sec_name, tank_name)
                    _lock_worthy = (
                        (cur_owned == 8 and (cname in _lock_all_set or _is_key_unit))
                        or (cur_owned == 2 and ((cost >= 4 and cname in _lock_all_set) or (_is_key_unit and cost >= 2)))
                        or (cost >= 5 and (_is_key_unit or cname in _lock_core_set) and cur_owned < 3)
                        or (cost == 4 and cname == carry_name and cur_owned == 0 and stage_num >= 3)
                    )
                    if _lock_worthy and cname not in shop_lock_targets:
                        shop_lock_targets.append(cname)
                    continue
                before_bracket = _interest_bracket(sim_gold)
                after_gold = sim_gold - cost
                after_bracket = _interest_bracket(after_gold)
                breaks_interest = (before_bracket >= 10) and (after_bracket < before_bracket)

                # At Stage 2-1, don't spend away the 4g needed to level to 4 unless buying a 2* upgrade
                if reserve_for_21_xp > 0 and after_gold < reserve_for_21_xp and not dynamic_upgrade:
                    continue

                if breaks_interest:
                    allow_break = (
                        stage_num == 1
                        or emergency_low_hp
                        or in_rolldown_window
                        or dynamic_upgrade
                        or entry["may_break_interest"]
                        or (dynamic_pair and entry["priority"] in ("must_buy", "buy"))
                    )
                    # Extra protection: in Stage 2-2..3-7, don't break 10g+ interest for a mere 1-2 cost non-upgrade!
                    # R&D #215: NEVER skip a 1-2 cost reroll comp's own main_carry (e.g. Qiyana in #94 2-7 at 21g —
                    # skipping 1 copy of a 3*-chase carry costs ~10g in rerolls later just to save 1g interest!).
                    is_reroll_main_carry_buy = (
                        cname == carry_name
                        and "reroll" in str(comp.get("tempo_profile") or "").lower()
                    )
                    if (
                        allow_break
                        and 22 <= round_idx <= 37
                        and not emergency_low_hp
                        and not under_fielded_exact
                        and not dynamic_upgrade
                        and not is_reroll_main_carry_buy
                        and cost <= 2
                        and before_bracket >= 10
                    ):
                        allow_break = False
                    if not allow_break:
                        continue
                else:
                    # Does not break interest! Still skip low-value flex unless it helps
                    if entry["priority"] == "flex_if_free_interest" and stage_num >= 4:
                        continue

                sim_gold = after_gold
                sim_owned[cname] = cur_owned + 1
                if cur_owned == 2:
                    sim_bench = max(0, sim_bench - 2)
                    merge_first_slots.append(entry["slot"])
                elif cur_owned == 5:
                    sim_bench = max(0, sim_bench - 1)
                    merge_first_slots.append(entry["slot"])
                elif cur_owned == 8:
                    sim_bench = max(0, sim_bench - 3)
                    merge_first_slots.append(entry["slot"])
                else:
                    sim_bench += 1
                    regular_buy_slots.append(entry["slot"])
            else:
                # Unknown gold: only buy clearly positive priority slots
                if entry["priority"] in ("must_buy", "buy"):
                    sim_owned[cname] = cur_owned + 1
                    if cur_owned in (2, 5, 8):
                        sim_bench = max(0, sim_bench - (1 if cur_owned == 5 else 2))
                        merge_first_slots.append(entry["slot"])
                    else:
                        sim_bench += 1
                        regular_buy_slots.append(entry["slot"])

        if raw_bench_count >= 8 and merge_first_slots:
            buy_slots = sorted(merge_first_slots) + sorted(regular_buy_slots)
        else:
            buy_slots = sorted(merge_first_slots + regular_buy_slots)

        # R&D #170: Never fight down a full unit (e.g. 5/6 after leveling to Lv6 with 42g) when bench is empty!
        # Buying a 1* temp fill unit costs 0g net upon resale (100% refund) and preserves winstreak + HP.
        empty_slot_fill_tag: Optional[str] = None
        if under_fielded_exact and raw_bench_count == 0 and not buy_slots and stage_num >= 2 and round_num != 7:
            fill_cands: List[Tuple[int, float, int, Dict[str, Any]]] = []
            cur_brk_fill = _interest_bracket(sim_gold) if sim_gold is not None else 0
            for entry in scored_cards:
                if entry.get("bought"):
                    continue
                cname_f = entry["en_name"]
                cost_f = int(entry.get("cost") or 0)
                if not cname_f or cost_f <= 0 or sim_owned.get(cname_f, 0) >= 9:
                    continue
                if sim_gold is not None and cost_f > sim_gold:
                    continue
                breaks_f = 1 if (sim_gold is not None and cur_brk_fill >= 10 and _interest_bracket(sim_gold - cost_f) < cur_brk_fill) else 0
                # Prefer not breaking interest (e.g. 2g unit at 42g -> 40g!), then highest score, then lowest cost
                fill_cands.append((breaks_f, -float(entry.get("score") or 0.0), cost_f, entry))
            if fill_cands:
                fill_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]["slot"]))
                best_f = fill_cands[0][3]
                # Allow breaking interest only if cost <= 2 or HP <= 55 or stage >= 4 (still better than fighting 5v6/8v9!)
                if fill_cands[0][0] == 0 or int(best_f["cost"]) <= 2 or stage_num >= 4 or (hp is not None and hp <= 55):
                    buy_slots = [best_f["slot"]]
                    if sim_gold is not None:
                        sim_gold -= int(best_f["cost"])
                    sim_owned[best_f["en_name"]] = sim_owned.get(best_f["en_name"], 0) + 1
                    sim_bench += 1
                    empty_slot_fill_tag = f"fill_empty_slot_{best_f['en_name']}"

        # Re-evaluate board stability after planned buys
        carry_2star_after, tank_2star_after, board_stabilized_after = _is_lvl_stabilized(sim_owned, eff_level)

        # Count comp pairs held (for Stage 3-2 / Lv6-7-8 pair rolldown trigger)
        comp_all = self.comp_unit_sets[comp["id"]]["all"]
        num_comp_pairs = sum(1 for u, c in sim_owned.items() if c == 2 and u in comp_all)
        num_any_pairs = sum(1 for c in sim_owned.values() if c == 2)

        # --- Leveling Curve & XP Clicks ---
        should_buy_xp = False
        xp_clicks = 0
        reason_parts: List[str] = [f"stage={stage_str}", f"comp={comp['id']}"]
        if empty_slot_fill_tag:
            reason_parts.append(empty_slot_fill_tag)
        held_augs_low = [str(a).lower() for a in (state.get("augments") or state.get("held_augments") or []) if a]
        has_level_up_aug = any("level up" in a for a in held_augs_low)
        has_upward_mobility = any("upward mobility" in a for a in held_augs_low)
        has_late_game_spec = any("late game specialist" in a for a in held_augs_low)
        has_max_build = any("max build" in a for a in held_augs_low)
        has_hedge_fund = any("hedge fund" in a for a in held_augs_low)
        has_invested_aug = any("invested" in a for a in held_augs_low)
        has_investment_strat = any("investment strategy" in a for a in held_augs_low)
        has_investment_strat_ii = any("investment strategy ii" in a for a in held_augs_low)
        max_interest_cap = 100 if has_hedge_fund else (70 if (has_invested_aug or has_investment_strat_ii) else 50)
        econ_pump_floor = 100 if has_hedge_fund else (80 if has_invested_aug else (70 if has_investment_strat_ii else 50))
        protect_interest_hp = has_investment_strat and (hp is None or hp >= 52)
        xp_per_click = 6.0 if has_level_up_aug else 4.0
        gold_per_xp = 3 if has_upward_mobility else 4

        def _clicks_needed_to_next() -> int:
            if xp_needed is not None and xp_needed > 0:
                return int(math.ceil(xp_needed / xp_per_click))
            if level is not None and level in LEVEL_XP_COST:
                # Conservative default when xp_needed wasn't read from HUD
                return 1 if level <= 4 else 2
            return 1

        comp_tempo_str = str(comp.get("tempo_profile") or "fast_8").lower()
        is_fast8_9_comp = ("fast_8" in comp_tempo_str) or ("fast_9" in comp_tempo_str)
        saving_for_lv8 = False

        if stage_num == 1:
            # Stage 1: never buy XP, build pairs & econ
            should_buy_xp = False
            xp_clicks = 0
        elif sim_gold is None:
            # Gold unknown: only tap XP once at canonical tempo checkpoints if below target level
            if level is not None and level < target_level and round_idx in (21, 25, 32, 41, 42, 45, 52):
                should_buy_xp = True
                xp_clicks = 1
                reason_parts.append(f"checkpoint_lv{target_level}_unknown_gold")
        else:
            # Gold known: enforce exact Challenger level curve + interest discipline
            clicks_next = _clicks_needed_to_next()
            cost_to_level = clicks_next * gold_per_xp
            enc_rule = self.get_encounter_rule(state.get("encounter")) or {}
            enc_fast_discount = 4 if (enc_rule.get("xp_discount") or enc_rule.get("econ_bonus") or enc_rule.get("extra_gold")) else 0

            if round_idx == 21 and eff_level < 4:
                # Lv4 @ 2-1 whenever >= 6g (or >= 4g with an early 2* & 4th unit ready) to win-streak Stage 2 & save 15+ HP!
                if ((gold or 0) >= 6 or (has_early_2star and len(sim_owned) >= 4)) and sim_gold >= 4:
                    should_buy_xp = True
                    xp_clicks = min(clicks_next, sim_gold // 4, 1)
                    reason_parts.append("tempo_lv4_at_2-1")
            elif 22 <= round_idx <= 24 and eff_level < 4:
                if sim_gold >= cost_to_level and (sim_gold - cost_to_level >= 10 or (gold or 0) >= 8 and cost_to_level <= 4):
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("catchup_lv4")
            elif 23 <= round_idx <= 24 and eff_level == 4 and streak >= 3 and sim_gold - cost_to_level >= 12:
                # Win-streak tempo Lv5 @ 2-3 to protect 4+ win streak snowball!
                should_buy_xp = True
                xp_clicks = clicks_next
                reason_parts.append("winstreak_tempo_lv5")
            elif 25 <= round_idx <= 31 and eff_level < 5:
                # Lv5 @ 2-5
                min_after = 10 if sim_gold >= cost_to_level + 10 else (0 if round_idx == 25 and sim_gold >= cost_to_level + 4 else 10)
                if sim_gold - cost_to_level >= min_after:
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("tempo_lv5_at_2-5")
                elif sim_gold >= 54:
                    xp_clicks = (sim_gold - 50) // 4
                    should_buy_xp = xp_clicks > 0
                    reason_parts.append("excess_above_50g_xp")
            elif round_idx == 31 and eff_level == 5 and streak >= 3 and sim_gold - cost_to_level >= 24:
                # Win-streak tempo Lv6 @ 3-1
                should_buy_xp = True
                xp_clicks = clicks_next
                reason_parts.append("winstreak_tempo_lv6_3-1")
            elif 32 <= round_idx <= 37 and eff_level < 6:
                # Lv6 @ 3-2: always hit Lv6 on 3-2 when keeping >= 6-10g (or catchup immediately at 3-3+ to unlock 3/4-cost odds!)
                floor = 0 if emergency_low_hp else (4 if (eff_level <= 4 or round_idx >= 33 or (hp is not None and hp < 60)) else max(6, 10 - enc_fast_discount))
                if sim_gold - cost_to_level >= floor:
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("tempo_lv6_at_3-2")
                elif sim_gold >= 54:
                    xp_clicks = (sim_gold - 50) // 4
                    should_buy_xp = xp_clicks > 0
                    reason_parts.append("pump_xp_above_50g")
            elif 32 <= round_idx <= 34 and eff_level == 6 and is_fast8_9_comp and (
                sim_gold >= econ_pump_floor + gold_per_xp
                or (round_idx >= 33 and sim_gold - cost_to_level >= 40)
            ):
                # High-econ Stage 3-2..3-4 (e.g. Time Skip / Gold Subscription): pump excess >50g toward Lv7 instead of burning below 50g at Lv6!
                if round_idx >= 33 and sim_gold - cost_to_level >= 40:
                    xp_clicks = clicks_next
                    should_buy_xp = True
                    reason_parts.append("early_econ_tempo_lv7")
                else:
                    xp_clicks = min(clicks_next, (sim_gold - econ_pump_floor) // gold_per_xp)
                    should_buy_xp = xp_clicks > 0
                    if should_buy_xp:
                        reason_parts.append("econ_pump_toward_lv7_early")
            elif 35 <= round_idx <= 37 and eff_level == 6:
                # 2-cost reroll comps (Ashe, Jax, Qiyana): HOLD Lv6 (40% 2-cost odds!) to slow-roll 3* carry!
                is_reroll6_hold_s3 = (
                    "reroll_6" in comp_tempo_str
                    and sim_owned.get(carry_name, 0) < 9
                    and (hp is None or hp > 30)
                )
                # R&D #249: Only push Lv7 at 3-5/3-6 when win-streaking (floor 22g), rich bank (>=32g left), or critical HP<=34!
                # Never dump 28g at 3-5 down to 23g on a loss streak (destroyed #120 Stage 4 econ -> missed 4-2 Lv8!).
                lv7_35_floor = 22 if streak >= 2 else 32
                can_push_35_pvp = (
                    not is_reroll6_hold_s3
                    and round_idx in (35, 36)
                    and (
                        (sim_gold - cost_to_level >= lv7_35_floor and not protect_interest_hp)
                        or (hp is not None and hp <= 34 and sim_gold - cost_to_level >= 10)
                    )
                )
                if is_reroll6_hold_s3:
                    should_buy_xp = False
                    xp_clicks = 0
                    reason_parts.append("reroll6_hold_lv6_for_3star")
                elif can_push_35_pvp:
                    xp_clicks = clicks_next
                    should_buy_xp = True
                    reason_parts.append("tempo_lv7_at_3-5" if (sim_gold - cost_to_level >= lv7_35_floor) else "critical_lv7_before_rolldown")
                elif sim_gold >= econ_pump_floor + gold_per_xp:
                    xp_clicks = min(clicks_next, (sim_gold - econ_pump_floor) // gold_per_xp)
                    should_buy_xp = xp_clicks > 0
                    if should_buy_xp:
                        reason_parts.append("econ_pump_toward_lv7")
            elif round_idx == 41 and eff_level < 7:
                is_reroll6_hold_41 = (
                    "reroll_6" in comp_tempo_str
                    and eff_level == 6
                    and sim_owned.get(carry_name, 0) < 9
                    and (hp is None or hp > 30)
                )
                if is_reroll6_hold_41:
                    should_buy_xp = False
                    xp_clicks = 0
                    reason_parts.append("reroll6_hold_lv6_for_3star")
                else:
                    # Lv7 @ 4-1: never stay stuck at Lv6 in Stage 4!
                    floor = 0 if (emergency_low_hp or (hp is not None and hp < 50)) else 10
                    if sim_gold - cost_to_level >= floor:
                        should_buy_xp = True
                        xp_clicks = clicks_next
                        reason_parts.append("tempo_lv7_at_4-1")
                    elif sim_gold >= 54:
                        xp_clicks = (sim_gold - 50) // 4
                        should_buy_xp = xp_clicks > 0
                        reason_parts.append("pump_xp_above_50g")
            elif round_idx == 41 and eff_level == 7 and (hp is not None and hp <= 42) and (sim_gold - cost_to_level >= 14):
                # Bleeding HP at 4-1 WITH a big bank (e.g. 53g @ Lv7 31 HP): push Lv8 FIRST before rolling so we get 8th slot + 22% 4-cost odds!
                xp_clicks = clicks_next
                should_buy_xp = True
                reason_parts.append("low_hp_fast_lv8_at_4-1_before_rolldown")
            elif round_idx in (36, 37, 41) and eff_level == 7 and (
                sim_gold >= econ_pump_floor + gold_per_xp
            ):
                # R&D #250: Strictly preserve 50g interest at 3-6..4-1 — only pump excess XP above econ_pump_floor
                # (breaking 40g interest at 4-1 in #120 cost interest and STILL missed 4-2 Lv8!).
                xp_clicks = min(clicks_next, (sim_gold - econ_pump_floor) // gold_per_xp)
                should_buy_xp = xp_clicks > 0
                if should_buy_xp:
                    reason_parts.append("lv7_pump_excess_above_50g_for_lv8")
            elif 42 <= round_idx <= 47 and eff_level < 8:
                # Fast-8 @ 4-2 / 4-5! Keep >= 16-20g for rolldown!
                # CRITICAL: when HP <= 25 at Lv7, NEVER dump all gold into XP leaving 0g to roll!
                if eff_level < 7:
                    # R&D #176: When a reroll_6 carry is ALREADY 7-8/9 (1-2 copies from 3*!), NEVER dump 16g into Lv7 XP
                    # at low HP (<=30) and dilute 2-cost odds 40%->30%! Hold Lv6 and roll to finish 3* FIRST!
                    is_reroll6_hold_s4 = (
                        "reroll_6" in comp_tempo_str
                        and eff_level == 6
                        and 4 <= sim_owned.get(carry_name, 0) < 9
                        and (
                            (round_idx <= 45 and (hp is None or hp > 30))
                            or (
                                round_idx <= 46
                                and (
                                    sim_owned.get(carry_name, 0) in (7, 8)
                                    or (sim_owned.get(carry_name, 0) >= 6 and (hp is None or hp >= 45))
                                )
                            )
                        )
                    )
                    if is_reroll6_hold_s4:
                        should_buy_xp = False
                        xp_clicks = 0
                        reason_parts.append("reroll6_hold_lv6_for_3star")
                    else:
                        # Catch up to Lv7 IMMEDIATELY — never die at Lv6 with 24g unspent!
                        floor = 0 if (emergency_low_hp or (hp is not None and hp < 55)) else 8
                        if sim_gold - cost_to_level >= floor:
                            should_buy_xp = True
                            xp_clicks = clicks_next
                            reason_parts.append("catchup_lv7_stage4")
                        elif sim_gold >= 8:
                            should_buy_xp = True
                            xp_clicks = min(clicks_next, sim_gold // 4)
                            reason_parts.append("urgent_pump_lv7_stage4")
                else:
                    is_reroll7_hold = ("reroll_7" in comp_tempo_str) and (sim_owned.get(carry_name, 0) < 9) and (hp is None or hp > 28)
                    critical_low_hp = hp is not None and hp <= 25
                    if is_reroll7_hold:
                        # 3-cost reroll comp (e.g. Illbeats Draven): stay at Lv7 (35% 3c odds) to slow-roll 3* carry!
                        should_buy_xp = False
                        xp_clicks = 0
                        reason_parts.append("reroll7_hold_lv7_for_3star")
                    elif critical_low_hp:
                        # At <=25 HP, if we ALREADY own >=8 unique units (e.g. a 2* 8th unit waiting on bench!),
                        # hitting Lv8 immediately adds an 8th unit to the board + doubles 4-cost odds (10% -> 22%)!
                        has_8th_ready_crit = len(sim_owned) >= 8 and sum(1 for c in sim_owned.values() if c >= 3) >= 4
                        crit_lv8_reserve = 0 if has_8th_ready_crit else 16
                        if (sim_gold - cost_to_level >= crit_lv8_reserve) or (cost_to_level <= 8 and sim_gold >= cost_to_level):
                            should_buy_xp = True
                            xp_clicks = clicks_next
                            reason_parts.append(f"critical_safe_lv8_at_{stage_str}")
                    else:
                        if (
                            round_idx == 42
                            and not carry_2star_after
                            and not tank_2star_after
                            and (
                                (
                                    hp is not None
                                    and hp <= 38
                                    and sim_owned.get(carry_name, 0) == 0
                                    and sim_owned.get(tank_name, 0) == 0
                                    and cost_to_level >= 16
                                )
                                or (
                                    # R&D #210C + #213: At 4-2 with >=24g XP cost and 0 core 2*, never dump the bank into
                                    # Lv8 leaving <14g roll fuel when (a) 0 carry & 0 tank and <8 unique units (#89 4-2), OR
                                    # (b) heavily un-upgraded board (<=2 two-stars, HP>=40) like #92 4-2 (45g->7g, 0 rolls at 4-2/4-3)!
                                    cost_to_level >= 24
                                    and (
                                        (sim_owned.get(carry_name, 0) == 0 and sim_owned.get(tank_name, 0) == 0 and len(sim_owned) < 8)
                                        or (sum(1 for _c2 in sim_owned.values() if _c2 >= 3) <= 2 and (hp is None or hp >= 40))
                                    )
                                )
                            )
                        ):
                            rolldown_reserve = 14
                        else:
                            # R&D #251: At 4-2/4-3 with unstabilized board & HP > 32, require real roll fuel (>=16g)
                            # so we never dump 44g into Lv8 leaving 10g & 0 rolls (as in #120 4-3!).
                            # At 4-5/4-6 with HP <= 36 or round_idx >= 46, allow 0g reserve so we NEVER deadlock at Lv7 on 4-6 with 52g (#119)!
                            if round_idx >= 46 or (round_idx >= 45 and hp is not None and hp <= 36):
                                rolldown_reserve = 0
                            elif round_idx in (42, 43) and not board_stabilized_after and (hp is None or hp > 32):
                                rolldown_reserve = max(14, 18 - enc_fast_discount)
                            else:
                                rolldown_reserve = max(4, (6 if round_idx == 42 else (8 if round_idx == 43 else 4)) - enc_fast_discount)
                        # R&D #118: Stage-4 Lv8 push with >= 3 unfinished comp pairs must keep real roll fuel (>= 20g)!
                        # Matches #21/#23/#25 hit Lv8 at 4-2/4-3 with 8-15g and 5 open pairs, then bled 30-40 HP through Stage 4;
                        # Top-1 match #40 instead held ~40g at Lv7 and went Lv8 later with gold to roll.
                        if (
                            round_idx in (42, 43)
                            and num_comp_pairs >= 3
                            and not board_stabilized_after
                            and hp is not None
                            and 40 < hp <= 80
                        ):
                            rolldown_reserve = max(rolldown_reserve, 20)
                        if sim_gold - cost_to_level >= rolldown_reserve:
                            should_buy_xp = True
                            xp_clicks = clicks_next
                            reason_parts.append(f"push_lv8_at_{stage_str}")
                        else:
                            if is_fast8_9_comp and (hp is None or hp > 18):
                                saving_for_lv8 = True
                            # R&D #203: Never burn <50g interest on partial XP that grants 0 combat power this round
                            # (in #84 4-2: pre_pump_lv8_next_round burned 45g->33g, losing +1g interest and missing Lv8 at 4-3 by 1g!).
                            # Only pump XP surplus above econ_pump_floor (50g / Hedge Fund cap).
                            if sim_gold >= econ_pump_floor + gold_per_xp:
                                xp_clicks = min(max(1, clicks_next - 1), (sim_gold - econ_pump_floor) // gold_per_xp)
                                should_buy_xp = xp_clicks > 0
                                reason_parts.append("save_50g_xp_for_lv8")
            elif round_idx >= 51 and eff_level < 8:
                # Hit Lv8 in Stage 5 immediately when affordable; if stuck at Lv7 with >=5 2*s on EITHER a Fast-8/9 comp
                # OR a reroll comp that already hit 3* (>=9) / moved on (<=5) with no 7-8 copy chase (R&D #166),
                # escape the Lv7 0g-rolldown trap by pumping XP / saving 1 round to complete Lv8!
                num_2s_lv7_s5 = sum(1 for c in sim_owned.values() if c >= 3)
                reroll_done_or_moved_on = (
                    not is_fast8_9_comp
                    and (sim_owned.get(carry_name, 0) >= 9 or sim_owned.get(carry_name, 0) <= 5)
                    and not any(cnt in (7, 8) for cnt in sim_owned.values())
                )
                escape_lv7_trap = (
                    (is_fast8_9_comp or reroll_done_or_moved_on)
                    and eff_level == 7
                    and num_2s_lv7_s5 >= 5
                    and (len(sim_owned) >= 8 or (reroll_done_or_moved_on and num_2s_lv7_s5 >= 5))
                    and sim_owned.get(carry_name, 0) != 2
                    and (hp is None or hp > 14)
                )
                # R&D #168: If a reroll comp at Lv7 in Stage 5 is 1-2 copies from 3* carry (7-8 real copies!),
                # roll at Lv7 to finish 3* FIRST instead of dumping 44g into Lv8 (diluting 2/3-cost odds & leaving 0g!).
                reroll_carry_chase_3star_s5 = (
                    not is_fast8_9_comp
                    and eff_level == 7
                    and sim_owned.get(carry_name, 0) in (7, 8)
                )
                if reroll_carry_chase_3star_s5:
                    should_buy_xp = False
                    xp_clicks = 0
                    reason_parts.append(f"hold_lv7_finish_3star_{carry_name}_{sim_owned.get(carry_name, 0)}of9")
                elif sim_gold >= cost_to_level:
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("complete_lv8_stage5")
                elif escape_lv7_trap:
                    # R&D #198A: Never break <50g interest on partial XP that CANNOT level us up this round
                    # (0 immediate combat power + destroys +3..4g interest, as in #82 at 5-1: 38g->2g at 46/60 XP!).
                    # Setting saving_for_lv8=True already stops Lv7 rolling; only pump surplus above 50g.
                    saving_for_lv8 = True
                    if sim_gold >= 50 + gold_per_xp:
                        should_buy_xp = True
                        xp_clicks = min(clicks_next, (sim_gold - 50) // gold_per_xp)
                        reason_parts.append("pump_50g_lv8_stage5")
                    else:
                        reason_parts.append("save_interest_lv8_stage5")
                elif sim_gold >= 54:
                    should_buy_xp = True
                    xp_clicks = min(clicks_next, (sim_gold - 50) // 4)
                    reason_parts.append("pump_50g_lv8_stage5")
            elif round_idx >= 45 and eff_level == 8:
                # Lv8 -> Lv9 Top-1 Cap: once board is full-stabilized OR semi-stabilized (1 core 2* + other core >=1* + no pending core pair + >=5 2*s at HP >= 45),
                # pump excess >50g in Stage 4-5..5-1 and push Lv9 at 5-1+ to cap with 5-costs + 9th trait slot!
                num_2s_cur = sum(1 for c in sim_owned.values() if c >= 3)
                core_pair_lv8 = (
                    (sim_owned.get(carry_name, 0) == 2 and carry_cost <= 4)
                    or (sim_owned.get(tank_name, 0) == 2 and tank_cost <= 4)
                    or (carry_cost >= 5 and sec_cost <= 4 and sim_owned.get(sec_name, 0) == 2)
                )
                carry_present_lv8 = (sim_owned.get(carry_name, 0) >= 1) or (
                    carry_cost >= 5 and (sim_owned.get(sec_name, 0) >= 1 or carry_2star_after)
                )
                tank_present_lv8 = (sim_owned.get(tank_name, 0) >= 1) or (tank_cost >= 5 and tank_2star_after)
                semi_stabilized_lv8 = (
                    board_stabilized_after
                    or (
                        carry_2star_after
                        and tank_present_lv8
                        and not core_pair_lv8
                        and num_2s_cur >= 4
                        and hp is not None
                        and hp >= (28 if (has_late_game_spec or has_max_build or round_idx >= 52) else 34)
                    )
                    or (
                        (carry_2star_after or tank_2star_after)
                        and carry_present_lv8
                        and tank_present_lv8
                        and not core_pair_lv8
                        and num_2s_cur >= 5
                        and hp is not None
                        and hp >= (36 if (has_late_game_spec or has_max_build) else 40)
                    )
                )
                if has_late_game_spec and semi_stabilized_lv8 and sim_gold >= cost_to_level:
                    # Late Game Specialist immediately refunds +27g upon reaching Level 9 -> push Lv9 immediately even in Stage 4-5..4-7!
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("late_game_specialist_lv9_cashout")
                elif round_idx >= 51 and semi_stabilized_lv8:
                    has_ready_9th_unit = (len(sim_owned) >= 9 and num_2s_cur >= 6)
                    # R&D #205A: If semi_stabilized_lv8 with a ready 9th 2* unit on bench in Stage 5-3+
                    # (e.g. #85 5-5: 55g vs 44g XP at 46 HP!), don't miss Lv9 by 1g for 12g reserve and bleed -15 HP!
                    lv9_reserve = (
                        0
                        if (
                            has_late_game_spec
                            or has_max_build
                            or (board_stabilized_after and has_ready_9th_unit)
                            or (has_ready_9th_unit and round_idx >= 53 and hp is not None and hp <= 50)
                        )
                        else (4 if (has_ready_9th_unit and round_idx >= 53) else (8 if board_stabilized_after else 12))
                    )
                    if sim_gold - cost_to_level >= lv9_reserve:
                        should_buy_xp = True
                        xp_clicks = clicks_next
                        reason_parts.append("push_lv9_cap_5costs")
                    elif sim_gold >= econ_pump_floor + gold_per_xp:
                        xp_clicks = min(clicks_next, (sim_gold - econ_pump_floor) // gold_per_xp)
                        should_buy_xp = xp_clicks > 0
                        reason_parts.append("econ_pump_lv9")
                elif (
                    round_idx >= 55
                    and "reroll_6" not in comp_tempo_str
                    and "reroll_7" not in comp_tempo_str
                    and clicks_next > 0
                    and sim_gold - cost_to_level >= 6
                ):
                    # R&D #239: Strict Mathematical Dominance at Stage 5-5+ Lv8 -> Lv9!
                    # Set 19 Lv9 shop odds strictly dominate Lv8 for BOTH 4-cost (33% > 30%) and 5-cost (15% > 3%)
                    # AND add a 9th board unit. Whenever gold >= cost_to_lv9 + 12, push Lv9 FIRST then roll at Lv9!
                    should_buy_xp = True
                    xp_clicks = clicks_next
                    reason_parts.append("push_lv9_strict_odds_dominance")
                elif round_idx < 51 and semi_stabilized_lv8 and sim_gold >= econ_pump_floor + gold_per_xp:
                    xp_clicks = min(clicks_next, (sim_gold - econ_pump_floor) // gold_per_xp)
                    should_buy_xp = xp_clicks > 0
                    reason_parts.append("stabilized_pump_lv9")
            elif round_idx >= 55 and eff_level == 9:
                # Lv9 -> Lv10 Ultimate Top-1 Cap (modeled on Top-1 lobby winners DragonLunae & nva20057):
                # When all 3 cores (main_carry, main_tank, sec_carry) are 2*, >=7 total 2*s, HP >= 42,
                # and no immediate 5c pair or 7-8 copy 3* chase -> bank 50g and push Level 10 (10th board unit + 25% 5c odds)!
                num_2s_lv9 = sum(1 for c in sim_owned.values() if c >= 3)
                has_5c_pair = any(
                    cnt == 2 and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) >= 5
                    for un, cnt in sim_owned.items()
                )
                near_3star = any(cnt in (7, 8) for cnt in sim_owned.values())
                capped_lv9_for_lv10 = (
                    board_stabilized_after
                    and sim_owned.get(sec_name, 0) >= 3
                    and num_2s_lv9 >= 7
                    and hp is not None
                    and hp >= 42
                    and not has_5c_pair
                    and not near_3star
                )
                if capped_lv9_for_lv10:
                    lv10_res = 0 if len(sim_owned) >= 10 else 4
                    if sim_gold - cost_to_level >= lv10_res:
                        should_buy_xp = True
                        xp_clicks = clicks_next
                        reason_parts.append("push_lv10_top1_cap")
                    elif sim_gold >= 54:
                        xp_clicks = min(clicks_next, (sim_gold - 50) // 4)
                        should_buy_xp = xp_clicks > 0
                        reason_parts.append("econ_pump_lv10_cap")

        gold_after_xp = (sim_gold - xp_clicks * gold_per_xp) if sim_gold is not None else None
        # Predict level after XP clicks
        level_after_xp = eff_level
        if should_buy_xp and xp_needed is not None and xp_clicks * int(xp_per_click) >= xp_needed:
            level_after_xp = eff_level + 1
        elif should_buy_xp and xp_needed is None and level is not None and level < target_level:
            level_after_xp = min(target_level, eff_level + 1)
        if gold_after_xp is not None and has_late_game_spec and eff_level == 8 and level_after_xp >= 9:
            gold_after_xp += 27

        # --- Reroll Decision Logic ---
        should_reroll = False
        interest_floor = _interest_bracket(gold_after_xp, max_interest_cap) if gold_after_xp is not None else 0
        is_pve_round = (stage_num == 1) or (round_num == 7)
        num_2stars = sum(1 for c in sim_owned.values() if c >= 3)

        if gold_after_xp is None or gold_after_xp < 2 or is_pve_round:
            # NEVER waste gold rerolling on PvE creep rounds (2-7, 3-7, 4-7, 5-7)!
            should_reroll = False
        elif round_idx < 32:
            # Strict rule: NEVER waste gold rerolling before Stage 3-2 unless emergency HP < 40
            if very_low_hp_reroll and num_2stars < 2 and gold_after_xp >= 12:
                should_reroll = True
                reason_parts.append("emergency_early_hp_reroll")
            else:
                should_reroll = False
        elif 32 <= round_idx <= 36:
            # Stage 3 PvP: actively stabilize when bleeding (hp <= 55 or 4+ loss streak) with <2 two-stars!
            # Stop rolling at Lv6 once >= 3 two-star units are hit so we still hit Lv7/Lv8 cleanly.
            if (hp is not None and hp < 28) and gold_after_xp >= 4:
                should_reroll = True
                interest_floor = 0
                reason_parts.append("critical_hp_stage3_rolldown")
            elif (
                (hp is not None and hp <= 55 and num_2stars < 2)
                or (emergency_low_hp and num_2stars < 3)
                or (loss_streak >= 4 and hp is not None and hp <= 62 and num_2stars < 2)
            ) and gold_after_xp >= 12:
                should_reroll = True
                interest_floor = 10
                reason_parts.append("stage3_stabilize_to_10g")
            elif (
                (very_low_hp_reroll and num_2stars < 3)
                or (
                    hp is not None
                    and hp <= (52 if is_fast8_9_comp else 65)
                    and num_2stars < 3
                    and (num_comp_pairs >= 1 or num_any_pairs >= 2)
                )
                or (loss_streak >= (5 if is_fast8_9_comp else 4) and (hp is None or hp <= 58) and num_2stars < 3)
            ) and gold_after_xp >= 22:
                should_reroll = True
                interest_floor = 20
                reason_parts.append("stage3_pair_stabilize_to_20g")
            elif (
                "reroll_6" in comp_tempo_str
                and level_after_xp == 6
                and sim_owned.get(carry_name, 0) < 9
                and gold_after_xp >= 52
            ):
                should_reroll = True
                interest_floor = 50
                reason_parts.append("reroll6_slowroll_above_50g")
            elif (
                level_after_xp >= 6
                and num_2stars < 3
                and (num_comp_pairs >= 2 or num_any_pairs >= 3)
                and (
                    not is_fast8_9_comp
                    or (hp is not None and hp <= 70)
                    or loss_streak >= 3
                    or (num_comp_pairs >= 3 and (hp is None or hp < 85) and streak < 3)
                )
            ):
                if is_fast8_9_comp and (hp is None or hp >= 75) and loss_streak < 3:
                    roll_floor = max(30, min(econ_pump_floor, _interest_bracket(gold_after_xp, max_interest_cap)))
                else:
                    roll_floor = 20 if (hp is not None and hp < 60) else 30
                if gold_after_xp >= roll_floor + 2:
                    should_reroll = True
                    interest_floor = roll_floor
                    reason_parts.append(f"lv6_pair_stabilize_above_{roll_floor}g")
        elif round_idx == 41:
            # Stage 4-1: on Fast-8/Fast-9 comps, NEVER burn below 20g at Lv7 (10% 4-cost odds) unless critical HP <= 22!
            comp_tempo = str(comp.get("tempo_profile") or "fast_8").lower()
            is_fast8_9 = ("fast_8" in comp_tempo) or ("fast_9" in comp_tempo)
            if (hp is not None and hp <= 22) and gold_after_xp >= 4:
                should_reroll = True
                interest_floor = 0
                reason_parts.append("critical_4-1_all_in")
            elif "reroll_6" in comp_tempo and level_after_xp == 6 and sim_owned.get(carry_name, 0) < 9:
                r6_floor = 30 if sim_owned.get(carry_name, 0) >= 6 else 50
                if gold_after_xp >= r6_floor + 2:
                    should_reroll = True
                    interest_floor = r6_floor
                    reason_parts.append(f"reroll6_slowroll_above_{r6_floor}g")
            elif not is_fast8_9 and (hp is not None and hp <= 38) and gold_after_xp >= 12:
                should_reroll = True
                interest_floor = 10
                reason_parts.append("reroll_comp_4-1_stabilize")
            elif (
                (hp is not None and hp <= 50)
                and level_after_xp >= 7
                and (num_comp_pairs >= 1 or num_2stars < 3)
                and gold_after_xp >= 22
                and not (is_fast8_9 and hp >= 36 and num_2stars >= 4 and gold_after_xp >= 34)
            ):
                should_reroll = True
                interest_floor = 20
                reason_parts.append("lv7_bleeding_pair_roll_above_20g")
        elif 42 <= round_idx <= 51:
            # Stage 4-2..5-1: Lv8 rolldown to ~20g (or 10g/0g if HP <= 40) until 4-cost 2* carry & tank!
            # R&D #210B: At 4-5+ Lv8 with HP<=40, 0 core 2* (both carry & tank 1*), and >=2 open comp pairs
            # (e.g. #89 4-5 at 35HP sitting on 11g with Kayle/Mel/Viego pairs!), send to 0g instead of taking -14 HP!
            urgent_s4_pair_allin = (
                round_idx >= 45
                and level_after_xp >= 8
                and hp is not None
                and hp <= 40
                and not carry_2star_after
                and not tank_2star_after
                and num_comp_pairs >= 2
            )
            # R&D #212B: Never trigger 0g Lv8 donkey-roll (e.g. #91 5-1: 14 empty rolls at 24HP with 8/8 2*s
            # and 0 pairs!) when board is already stabilized with >=6 two-stars, 0 open pairs, and no 3* chase!
            lv8_maxed_no_pairs_s45 = (
                level_after_xp == 8
                and board_stabilized_after
                and num_2stars >= 6
                and num_comp_pairs == 0
                and not any(cnt in (6, 7, 8) for cnt in sim_owned.values())
            )
            if (
                ((hp is not None and hp <= 30) or urgent_s4_pair_allin)
                and not lv8_maxed_no_pairs_s45
                and not (saving_for_lv8 and level_after_xp == 7 and hp > 14)
                and gold_after_xp >= 2
            ):
                should_reroll = True
                interest_floor = 0
                reason_parts.append("emergency_hp_rolldown_to_0")
            elif saving_for_lv8 and level_after_xp == 7:
                # Never burn the Lv8 bank rolling at Lv7 (10% 4-cost odds) when 1 round away from Lv8!
                should_reroll = False
                interest_floor = max(interest_floor, min(50, _interest_bracket(gold_after_xp or 0)))
                reason_parts.append("hold_bank_for_lv8_next_round")
            elif (
                "reroll_6" in comp_tempo_str
                and level_after_xp == 6
                and sim_owned.get(carry_name, 0) < 9
                and (
                    round_idx <= 45
                    or (
                        round_idx == 46
                        and (
                            sim_owned.get(carry_name, 0) in (7, 8)
                            or (sim_owned.get(carry_name, 0) >= 6 and (hp is None or hp >= 45))
                        )
                    )
                )
            ):
                # R&D #159: At 4-2+ on Lv6 reroll comps, never sit on 50g bleeding at 49 HP —
                # roll to 10g when 7+ copies or HP<=42, 20g when 6+ copies or HP<=55, else 30g!
                r6_own_c = sim_owned.get(carry_name, 0)
                if round_idx >= 42:
                    r6_s4_floor = 10 if (r6_own_c >= 7 or (hp is not None and hp <= 42)) else (20 if (r6_own_c >= 6 or (hp is not None and hp <= 55)) else 30)
                else:
                    r6_s4_floor = 20 if (r6_own_c >= 7 or (hp is not None and hp <= 48)) else (30 if r6_own_c >= 6 else 50)
                if gold_after_xp >= r6_s4_floor + 2:
                    should_reroll = True
                    interest_floor = r6_s4_floor
                    reason_parts.append(f"reroll6_stage4_roll_above_{r6_s4_floor}g")
            elif (hp is not None and hp <= 45) and not board_stabilized_after and gold_after_xp >= 12:
                should_reroll = True
                interest_floor = 10
                reason_parts.append("low_hp_stage4_rolldown_to_10g")
            elif level_after_xp >= 8 and not board_stabilized_after:
                # Semi-stabilized Lv8 check: if 1 core (carry or tank) is already 2*, the other is fielded (>=1*),
                # we have >= 5 two-stars total, and HP >= 48 -> STOP draining gold at Lv8 and bank 50g for Lv9 Top-1 cap!
                core_pair_econ = (
                    (sim_owned.get(carry_name, 0) == 2 and carry_cost <= 4)
                    or (sim_owned.get(tank_name, 0) == 2 and tank_cost <= 4)
                    or (carry_cost >= 5 and sec_cost <= 4 and sim_owned.get(sec_name, 0) == 2)
                )
                carry_present_econ = (sim_owned.get(carry_name, 0) >= 1) or (
                    carry_cost >= 5 and (sim_owned.get(sec_name, 0) >= 1 or carry_2star_after)
                )
                tank_present_econ = (sim_owned.get(tank_name, 0) >= 1) or (tank_cost >= 5 and tank_2star_after)
                semi_stab_econ = (
                    (round_idx >= 43 if (has_late_game_spec or has_max_build or carry_cost >= 5) else round_idx >= 45)
                    and (carry_2star_after or tank_2star_after)
                    and carry_present_econ
                    and tank_present_econ
                    and not core_pair_econ
                    and num_2stars >= (4 if ((has_late_game_spec or has_max_build) and carry_cost >= 5) else 5)
                    and hp is not None
                    and hp >= (45 if (has_late_game_spec or has_max_build) else 48)
                )
                if semi_stab_econ:
                    should_reroll = False
                    interest_floor = min(50, _interest_bracket(gold_after_xp or 0))
                    reason_parts.append("lv8_semi_stabilized_save_for_lv9")
                else:
                    # Roll down to 10g when ZERO core carry/tank 2* is hit yet (don't sit at 19g with a 1-cost board!),
                    # or 20g once at least one of main_carry / main_tank is already 2*.
                    # For Gu Feng (gufeng_xayah_leesin), once Xayah is fielded (>=1*) at healthy HP >= 54 with >= 4 2*s,
                    # preserve >= 30g interest while Wukong (25k ally dmg) & Janna (25 interest with Xayah!) unlock!
                    if (
                        comp["id"] == "gufeng_xayah_leesin"
                        and sim_owned.get("Xayah", 0) >= 1
                        and (hp is None or hp >= 54)
                        and num_2stars >= 4
                        and not core_pair_econ
                    ):
                        roll_floor = 30
                    else:
                        roll_floor = 20 if (carry_2star_after or tank_2star_after) else 10
                    if gold_after_xp >= roll_floor + 2:
                        should_reroll = True
                        interest_floor = roll_floor
                        reason_parts.append(f"lv8_rolldown_to_{roll_floor}g_for_4cost_2star")
            elif level_after_xp >= 8 and board_stabilized_after and gold_after_xp >= 52 and round_idx < 51:
                # Stabilized at Lv8: hold 50g for Lv9!
                should_reroll = False
                interest_floor = 50
                reason_parts.append("lv8_stabilized_econ_for_lv9")
            elif level_after_xp == 7 and not should_buy_xp and "reroll_7" in comp_tempo_str and sim_owned.get(carry_name, 0) < 9:
                # R&D #208: Mirror R&D #190 3* closer for reroll_7 in Stage 4-5+: when holding 7-8/9 carry copies
                # (e.g. #87 4-5: 7/9 Draven + 3 tank pairs at 30g/55 HP), roll down to 20g (10g at 8/9 or HP<=42)
                # to finish 3* carry immediately instead of waiting to 50g and bleeding Stage 4-5 HP!
                r7_own_c = sim_owned.get(carry_name, 0)
                if round_idx >= 45 and r7_own_c >= 7:
                    r7_floor = 10 if (r7_own_c >= 8 or (hp is not None and hp <= 42)) else 20
                else:
                    r7_floor = 50 if (hp is None or hp >= 45) else (30 if hp >= 32 else 10)
                if gold_after_xp >= r7_floor + 2:
                    should_reroll = True
                    interest_floor = r7_floor
                    reason_parts.append(f"reroll7_slowroll_above_{r7_floor}g")
            elif level_after_xp == 7 and not should_buy_xp and (
                (
                    not (("fast_8" in str(comp.get("tempo_profile") or "fast_8").lower()) or ("fast_9" in str(comp.get("tempo_profile") or "").lower()))
                    and hp is not None
                    and hp < 58
                )
                or (hp is not None and hp <= 36)
                or (not board_stabilized_after and under_fielded_exact)
            ) and gold_after_xp >= 22:
                should_reroll = True
                interest_floor = 20
                reason_parts.append("lv7_stabilize_rolldown")
        else:
            # Stage 5-2+: Lv9 cap rolldown for 5-costs, or aggressive Lv8 completion (never die at 5-3 holding 21g with a 1* carry pair!)
            core_pair_waiting = (
                (sim_owned.get(carry_name, 0) == 2 and carry_cost <= 4)
                or (sim_owned.get(tank_name, 0) == 2 and tank_cost <= 4)
                or (carry_cost >= 5 and sec_cost <= 4 and sim_owned.get(sec_name, 0) == 2)
            )
            carry_present_s5 = (sim_owned.get(carry_name, 0) >= 1) or (
                carry_cost >= 5 and (sim_owned.get(sec_name, 0) >= 1 or carry_2star_after)
            )
            tank_present_s5 = (sim_owned.get(tank_name, 0) >= 1) or (tank_cost >= 5 and tank_2star_after)
            semi_stab_stage5 = (
                (carry_2star_after or tank_2star_after)
                and carry_present_s5
                and tank_present_s5
                and not core_pair_waiting
                and num_2stars >= 5
                and hp is not None
                and hp >= (42 if (has_late_game_spec or has_max_build) else 45)
            )
            lv8_capped_units = sum(
                1
                for un, cnt in sim_owned.items()
                if (
                    cnt >= 3
                    and (un in comp_all or int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) >= 4)
                )
                or (
                    cnt >= 1
                    and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) >= 5
                    and (un in comp_all or cnt >= 2 or un in board_unit_names)
                )
            )
            board_1to4c_maxed = (
                not any(
                    sim_owned.get(un, 0) < 3
                    and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) <= 4
                    for un in board_unit_names
                )
                if len(board_unit_names) >= 7
                else (
                    lv8_capped_units >= 8
                    or not any(
                        un in self.comp_unit_sets[comp["id"]]["late"]
                        and 1 <= cnt < 3
                        and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) <= 4
                        for un, cnt in sim_owned.items()
                    )
                )
            )
            has_lowhp_5c_pair = any(
                cnt == 2
                and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) >= 5
                and (hp is not None and hp <= 30)
                for un, cnt in sim_owned.items()
            )
            _lv9_xp_cost_m = _clicks_needed_to_next() * gold_per_xp if level_after_xp == 8 else 999
            lv8_board_maxed_need_lv9 = (
                level_after_xp == 8
                and board_stabilized_after
                and num_2stars >= 6
                and lv8_capped_units >= 8
                and board_1to4c_maxed
                and not core_pair_waiting
                and not has_lowhp_5c_pair
                and not any(cnt in (6, 7, 8) for cnt in sim_owned.values())
                # R&D #243: Never burn 44g rolling 22x at Lv8 on a 100% 2* 1-4c board with ZERO pairs
                # (e.g. #115 5-3: 12 HP, 47g, 52g to Lv9, 7/8 units 2*, 0 pairs -> chasing 3%-odds Akali)!
                # When Lv9 is reachable within 1 round (<= +12g), hold for Lv9 instead of dead Lv8 donkey-rolls!
                and (
                    hp is None
                    or hp >= 20
                    or (carry_cost >= 5 and num_comp_pairs == 0)
                    or (num_comp_pairs == 0 and _lv9_xp_cost_m <= (gold_after_xp or 0) + 12)
                )
            )
            if saving_for_lv8 and level_after_xp == 7 and (hp is None or hp > 14):
                should_reroll = False
                interest_floor = min(50, _interest_bracket(gold_after_xp or 0, max_interest_cap))
                reason_parts.append("hold_for_lv8_escape_stage5")
            elif lv8_board_maxed_need_lv9 and not should_buy_xp:
                should_reroll = False
                interest_floor = min(50, _interest_bracket(gold_after_xp or 0, max_interest_cap))
                reason_parts.append("lv8_maxed_2stars_hold_for_lv9")
            elif (
                level_after_xp == 7
                and not is_fast8_9_comp
                and sim_owned.get(carry_name, 0) in (6, 7, 8)
                and not should_buy_xp
            ):
                # R&D #168 + #173: Close the Stage 5 Lv7 6-copy dead zone (6 was neither <=5 escape nor 7-8 chase -> AFK hold_econ!).
                if sim_owned.get(carry_name, 0) in (7, 8):
                    roll_floor = 0 if (hp is not None and hp <= 28) else 10
                else:
                    roll_floor = 10 if (hp is not None and hp <= 36) else (20 if (hp is not None and hp <= 58) else 30)
                if gold_after_xp is not None and gold_after_xp >= roll_floor + 2:
                    should_reroll = True
                    interest_floor = roll_floor
                    reason_parts.append(f"lv7_stage5_finish_3star_{carry_name}_{sim_owned.get(carry_name, 0)}of9_to_{roll_floor}g")
            elif (emergency_low_hp or (hp is not None and hp <= 36 and not board_stabilized_after)) and gold_after_xp >= 2:
                should_reroll = True
                interest_floor = 0
                reason_parts.append("emergency_stage5_all_in")
            elif level_after_xp >= 9:
                has_5c_pair_roll = any(
                    cnt == 2 and int((self.resolve_champion(en_name=un) or {}).get("cost") or 0) >= 5
                    for un, cnt in sim_owned.items()
                )
                has_unupgraded_comp_5c_lv9 = any(
                    1 <= sim_owned.get(u5, 0) < 3
                    and int((self.resolve_champion(en_name=u5) or {}).get("cost") or 0) >= 5
                    and (not board_unit_names or u5 in board_unit_names)
                    for u5 in self.comp_unit_sets[comp["id"]]["late"]
                )
                lv10_xp_cost = _clicks_needed_to_next() * gold_per_xp
                # R&D #214: Scale Stage 6+ Lv10 reachability buffer by HP (in #93 6-1: 74 HP, 41g, 56g XP needed
                # missed the old +12g cap by 3g and burned 41g rolling on a maxed 2* board instead of hitting Lv10 at 6-3!).
                lv10_buf = (
                    (30 if (hp is not None and hp >= 60) else (20 if (hp is not None and hp >= 45) else 12))
                    if stage_num >= 6
                    else 28
                )
                lv10_reachable = lv10_xp_cost <= (gold_after_xp or 0) + lv10_buf
                near_3star_roll = any(cnt in (7, 8) for cnt in sim_owned.values())
                save_for_lv10 = (
                    level_after_xp == 9
                    and round_idx >= 55
                    and lv10_reachable
                    and board_stabilized_after
                    and sim_owned.get(sec_name, 0) >= 3
                    and num_2stars >= 7
                    and hp is not None
                    and hp >= 42
                    and not has_5c_pair_roll
                    and not has_unupgraded_comp_5c_lv9
                    and not near_3star_roll
                )
                if save_for_lv10:
                    should_reroll = False
                    interest_floor = min(50, _interest_bracket(gold_after_xp or 0))
                    reason_parts.append("lv9_capped_save_for_lv10")
                else:
                    empty_slot_lv9 = sum(1 for c_u in sim_owned.values() if c_u > 0) < level_after_xp
                    if empty_slot_lv9 and not buy_slots and gold_after_xp >= 6:
                        roll_floor = 4
                        should_reroll = True
                        interest_floor = roll_floor
                        reason_parts.append("fill_empty_lv9_slot_roll")
                    else:
                        roll_floor = 0 if (stage_num >= 6 or (hp is not None and hp < 42)) else (10 if not board_stabilized_after else 20)
                        if gold_after_xp >= roll_floor + 2:
                            should_reroll = True
                            interest_floor = roll_floor
                            reason_parts.append(f"lv{level_after_xp}_5cost_cap_roll_above_{roll_floor}g")
            elif level_after_xp == 8 and not board_stabilized_after and not should_buy_xp:
                if semi_stab_stage5:
                    should_reroll = False
                    interest_floor = min(50, _interest_bracket(gold_after_xp or 0))
                    reason_parts.append("lv8_stage5_healthy_save_for_lv9")
                else:
                    roll_floor = (
                        10
                        if (
                            (hp is not None and hp <= 48)
                            or not (carry_2star_after or tank_2star_after)
                            or core_pair_waiting
                        )
                        else 20
                    )
                    if gold_after_xp >= roll_floor + 2:
                        should_reroll = True
                        interest_floor = roll_floor
                        reason_parts.append(f"lv8_stage5_finish_core_to_{roll_floor}g")
            elif (
                level_after_xp == 8
                and board_stabilized_after
                and not lv8_board_maxed_need_lv9
                and not should_buy_xp
                and (
                    (hp is not None and hp <= 46 and (core_pair_waiting or sim_owned.get(sec_name, 0) == 2))
                    or (hp is not None and hp <= 38 and sum(1 for u, c in sim_owned.items() if c == 2 and u in comp_all) >= 2)
                )
            ):
                # R&D #139: Stop bleeding -16/-17 HP/round at Stage 5 Lv8 when sitting on 45-50g with live core/comp pairs!
                roll_floor = 20 if (hp is None or hp > 34) else 10
                if gold_after_xp >= roll_floor + 2:
                    should_reroll = True
                    interest_floor = roll_floor
                    reason_parts.append(f"lv8_stage5_pair_stabilize_to_{roll_floor}g")

        # Hybrid Colab-Trained RL V4 Policy + Value Network — Phase 2 Model-First Macro Controller (~0.4 ms pure NumPy)
        # R&D #140: Observe TRUE pre-XP state (eff_level, sim_gold) matching Colab training distribution,
        # and grant RL V4 primary macro control on Stage 3-7 PvP rounds under 4 hard safety guardrails.
        rl_advice: Optional[Dict[str, Any]] = None
        if self.rl_advisor is not None and sim_gold is not None and hp is not None:
            try:
                es_dict = state.get("enemy_scout") if isinstance(state.get("enemy_scout"), dict) else {}
                ep_players = es_dict.get("players") if isinstance(es_dict.get("players"), list) else []
                alive_cnt_rl = int(state.get("alive_count") or (len(ep_players) + 1 if ep_players else 8))
                eq_items_cnt = sum(
                    len(u_b.get("items") or [])
                    for u_b in (state.get("board_units") or [])
                    if isinstance(u_b, dict)
                )
                comp_items_est = max(1.0, float(eq_items_cnt) + len(state.get("items") or []) * 0.5)
                contested_rl = 0
                if isinstance(comp_choice, dict):
                    c_lv_str = str(comp_choice.get("contested_level") or "")
                    contested_rl = 3 if c_lv_str == "heavy" else (2 if c_lv_str == "contested" else (1 if c_lv_str == "light" else 0))
                rl_obs, rl_mask = self.rl_advisor.build_obs_and_mask(
                    stage_num=stage_num,
                    round_num=round_num,
                    level=eff_level,
                    xp_needed=int(xp_needed or 0),
                    gold=int(sim_gold),
                    hp=int(hp),
                    win_streak=win_streak,
                    alive_count=alive_cnt_rl,
                    comp=comp,
                    comp_unit_sets=self.comp_unit_sets[comp["id"]],
                    owned=sim_owned,
                    completed_items=comp_items_est,
                    contested_count=contested_rl,
                    free_rerolls=int(state.get("free_rerolls") or 0),
                    bench_count=raw_bench_count,
                    enemy_players=ep_players,
                    gold_per_xp=gold_per_xp,
                )
                rl_advice = self.rl_advisor.advise(rl_obs, rl_mask)
            except Exception:
                rl_advice = None

        # Dual-Model Ensemble: 636-dim Hex-Sim Policy (`Sim V1`, cv_s4_t4_auc=0.954) alongside 40-dim `RL V7`
        sim_advice: Optional[Dict[str, Any]] = None
        if self.sim_advisor is not None and sim_gold is not None and hp is not None:
            try:
                _es_s = state.get("enemy_scout") if isinstance(state.get("enemy_scout"), dict) else {}
                _ep_s = _es_s.get("players") if isinstance(_es_s.get("players"), list) else []
                _alive_s = int(state.get("alive_count") or (len(_ep_s) + 1 if _ep_s else 8))
                sim_advice = self.sim_advisor.advise_from_live_state(
                    state,
                    stage_str=f"{stage_num}-{round_num}",
                    level=eff_level,
                    xp_needed=int(xp_needed or 0),
                    gold=int(sim_gold),
                    hp=int(hp),
                    streak=win_streak,
                    alive_count=_alive_s,
                    owned_counts=sim_owned,
                )
            except Exception:
                sim_advice = None

        if sim_advice is not None:
            sim_epl = float(sim_advice.get("expected_placement") or 4.5)
            sim_probs_raw = sim_advice.get("probs") or {}
            sim_cap_lbl = str(sim_advice.get("endgame_cap") or "")
            sim_cap_probs = sim_advice.get("endgame_cap_probs") or {}
            if rl_advice is not None:
                rl_epl_raw = float(rl_advice.get("expected_placement") or 4.5)
                rl_probs_raw = rl_advice.get("probs") or {}
                rl_advice["rl_v7_epl"] = round(rl_epl_raw, 3)
                rl_advice["sim_v1_epl"] = round(sim_epl, 3)
                rl_advice["sim_v1_action"] = str(sim_advice.get("action_name") or "")
                rl_advice["sim_v1_conf"] = round(float(sim_advice.get("confidence") or 0.0), 3)
                if sim_cap_lbl:
                    rl_advice["endgame_cap"] = sim_cap_lbl
                    rl_advice["endgame_cap_probs"] = sim_cap_probs
                # V9 Ensemble: 55% RL-V9 (unseen S4 MAE=1.232, Sim Avg=3.185/T4=74%) + 45% Sim V3 664-dim (opponent-aware)
                rl_advice["expected_placement"] = round(0.55 * rl_epl_raw + 0.45 * sim_epl, 4)
                _shared_keys = (
                    "HOLD_ECON", "BUY_XP_1", "PUSH_LEVEL",
                    "ROLL_50", "ROLL_30", "ROLL_20", "ROLL_10", "ROLL_ALL_IN",
                    "PUSH_AND_ROLL_10",
                )
                _blended: Dict[str, float] = {}
                _bsum = 0.0
                for _ak in _shared_keys:
                    _pv = 0.65 * float(rl_probs_raw.get(_ak, 0.0)) + 0.35 * float(sim_probs_raw.get(_ak, 0.0))
                    _blended[_ak] = _pv
                    _bsum += _pv
                if _bsum > 1e-6:
                    for _ak in _shared_keys:
                        _blended[_ak] /= _bsum
                    rl_advice["probs"] = _blended
                    _best_a = max(_shared_keys, key=lambda k: _blended[k])
                    rl_advice["action_name"] = _best_a
                    rl_advice["confidence"] = round(_blended[_best_a], 4)
                rl_advice["ensemble"] = "rl_v9+sim_v3_664"
            else:
                rl_advice = dict(sim_advice)
                rl_advice["ensemble"] = "sim_v3_only"

        # R&D #254: Phase-2 Real Macro Control for Dual-Model Ensemble (`RL-V9 40-dim` + `Sim V3 664-dim + cap_head`)!
        # Toggle `RL_V9_PHASE2_CONTROL = False` to revert instantaneously to heuristic-primary mode.
        # RL-V9 + Sim V3 actively drives Stage 3-6 macro econ/level/roll decisions (including overriding heuristic!)
        # under 4 hard safety guardrails: (1) survival invariant HP<=20, (2) reroll_6/7 comp protection,
        # (3) no 0g-roll Lv8 or loss-streak 3-1 econ suicide, (4) mandatory catch-up levels (3-2 Lv6, 4-1 Lv7, 4-6 Lv8).
        RL_V9_PHASE2_CONTROL = True
        if (
            rl_advice is not None
            and stage_num >= 3
            and not is_pve_round
            and not unaffordable_must_buy
            and sim_gold is not None
            and hp is not None
        ):
            rl_epl = float(rl_advice.get("expected_placement") or 4.5)
            rl_probs = rl_advice.get("probs") or {}
            p_hold = float(rl_probs.get("HOLD_ECON", 0.0))
            p_xp1 = float(rl_probs.get("BUY_XP_1", 0.0))
            p_push_only = float(rl_probs.get("PUSH_LEVEL", 0.0))
            p_push_roll = float(rl_probs.get("PUSH_AND_ROLL_10", 0.0))
            p_push = p_push_only + p_push_roll
            roll_floor_map = {"ROLL_50": 50, "ROLL_30": 30, "ROLL_20": 20, "ROLL_10": 10, "ROLL_ALL_IN": 0}
            p_roll = sum(float(rl_probs.get(k, 0.0)) for k in roll_floor_map)
            best_roll_key = max(roll_floor_map.keys(), key=lambda k: float(rl_probs.get(k, 0.0)))
            best_roll_floor = roll_floor_map[best_roll_key]
            fam_rank = sorted(
                [("hold", p_hold), ("xp1", p_xp1), ("push", p_push), ("roll", p_roll)],
                key=lambda kv: kv[1],
                reverse=True,
            )
            top_fam, top_fam_p = fam_rank[0]
            rl_advice["top_family"] = f"{top_fam}:{top_fam_p:.2f}"
            cap_lbl_cur = str(rl_advice.get("endgame_cap") or "")
            cap_probs_cur = rl_advice.get("endgame_cap_probs") or {}
            p_cap_push = float(cap_probs_cur.get("CAP_PUSH_LV9_10", 0.0))

            clicks_rl_p = _clicks_needed_to_next()
            cost_rl_p = clicks_rl_p * gold_per_xp
            is_reroll_hold_adv = (
                ("reroll_6" in comp_tempo_str and eff_level == 6 and 1 <= sim_owned.get(carry_name, 0) < 9 and hp > 30)
                or ("reroll_7" in comp_tempo_str and eff_level == 7 and 1 <= sim_owned.get(carry_name, 0) < 9 and hp > 30)
            )
            must_catchup_level = (
                (round_idx >= 32 and eff_level < 6)
                or (round_idx >= 41 and eff_level < 7 and not is_reroll_hold_adv)
                or (round_idx >= 46 and eff_level < 8 and not is_reroll_hold_adv)
            )
            lv8_maxed_no_pairs_rl = (
                eff_level == 8
                and board_stabilized_after
                and num_2stars >= 6
                and num_comp_pairs == 0
                and not any(cnt in (6, 7, 8) for cnt in sim_owned.values())
            )
            rl_control_tag = "heuristic_fallback"

            # Guardrail 1 — Hard Survival Invariant: NEVER die at Stage 5+ with HP <= 20 sitting on >= 4g!
            if stage_num >= 5 and hp <= 20 and not should_buy_xp and not should_reroll:
                if eff_level == 8 and clicks_rl_p > 0 and sim_gold >= cost_rl_p:
                    should_buy_xp = True
                    xp_clicks = clicks_rl_p
                    gold_after_xp = sim_gold - cost_rl_p
                    level_after_xp = eff_level + 1
                    should_reroll = gold_after_xp >= 4
                    interest_floor = 0
                    reason_parts.append("survival_lv9_push_never_die_rich")
                    rl_control_tag = "survival_override"
                elif gold_after_xp is not None and gold_after_xp >= 4:
                    should_reroll = True
                    interest_floor = 0
                    reason_parts.append("survival_allin_never_die_rich")
                    rl_control_tag = "survival_override"
            elif RL_V9_PHASE2_CONTROL and top_fam_p >= 0.45:
                # Stage 5-6 Sim V3 Endgame Cap Boost: push Lv9/10 when cap_head calls CAP_PUSH_LV9_10 on stabilized Lv8/9!
                if (
                    stage_num >= 5
                    and eff_level in (8, 9)
                    and board_stabilized_after
                    and cap_lbl_cur == "CAP_PUSH_LV9_10"
                    and p_cap_push >= 0.45
                    and clicks_rl_p > 0
                    and sim_gold >= cost_rl_p + (4 if (hp <= 30 or stage_num >= 6) else 10)
                ):
                    should_buy_xp = True
                    xp_clicks = clicks_rl_p
                    gold_after_xp = sim_gold - cost_rl_p
                    level_after_xp = eff_level + 1
                    should_reroll = gold_after_xp >= 12 and (stage_num >= 6 or hp <= 34)
                    interest_floor = 10 if should_reroll else _interest_bracket(gold_after_xp, max_interest_cap)
                    reason_parts.append(f"rl_v9_p2_cap_push_lv{level_after_xp}(pcap={p_cap_push:.2f},Epl={rl_epl:.1f})")
                    rl_control_tag = "rl_v9_p2_cap_push"
                elif top_fam == "push" and not is_reroll_hold_adv and clicks_rl_p > 0 and eff_level < 10:
                    # RL-V9 + Sim V3 commands PUSH_LEVEL / PUSH_AND_ROLL_10!
                    if eff_level <= 5:
                        min_post_g = 12 if (round_idx >= 32 or streak >= 2) else 28
                    elif eff_level == 6:
                        min_post_g = 16 if (round_idx >= 41 or streak >= 2) else 28
                    elif eff_level == 7:
                        min_post_g = 0 if (round_idx >= 46 or hp <= 34) else (12 if p_push_roll > p_push_only else 14)
                    else:
                        min_post_g = 0 if hp <= 30 else 8
                    if sim_gold >= cost_rl_p + min_post_g:
                        should_buy_xp = True
                        xp_clicks = clicks_rl_p
                        gold_after_xp = sim_gold - cost_rl_p
                        level_after_xp = eff_level + 1
                        if p_push_roll > p_push_only and gold_after_xp >= 12:
                            should_reroll = True
                            interest_floor = 10
                            reason_parts.append(f"rl_v9_p2_push_roll_lv{level_after_xp}(p={p_push:.2f},Epl={rl_epl:.1f})")
                            rl_control_tag = "rl_v9_p2_push_roll"
                        else:
                            should_reroll = False
                            interest_floor = _interest_bracket(gold_after_xp, max_interest_cap)
                            reason_parts.append(f"rl_v9_p2_push_lv{level_after_xp}(p={p_push:.2f},Epl={rl_epl:.1f})")
                            rl_control_tag = "rl_v9_p2_push"
                elif top_fam == "xp1" and not is_reroll_hold_adv and clicks_rl_p > 0 and eff_level < 10:
                    # RL-V9 + Sim V3 commands BUY_XP_1: spend surplus above 50g (or finish level if 1 click away & >=30g)
                    if sim_gold >= max(54, econ_pump_floor + gold_per_xp):
                        should_buy_xp = True
                        xp_clicks = min(clicks_rl_p, (sim_gold - econ_pump_floor) // gold_per_xp)
                        gold_after_xp = sim_gold - xp_clicks * gold_per_xp
                        if xp_clicks >= clicks_rl_p:
                            level_after_xp = eff_level + 1
                        should_reroll = False
                        interest_floor = _interest_bracket(gold_after_xp, max_interest_cap)
                        reason_parts.append(f"rl_v9_p2_xp1_lv{eff_level}(px={p_xp1:.2f},Epl={rl_epl:.1f})")
                        rl_control_tag = "rl_v9_p2_xp1"
                    elif clicks_rl_p == 1 and sim_gold >= 34 and (eff_level < 8 or board_stabilized_after):
                        should_buy_xp = True
                        xp_clicks = 1
                        gold_after_xp = sim_gold - gold_per_xp
                        level_after_xp = eff_level + 1
                        should_reroll = False
                        interest_floor = _interest_bracket(gold_after_xp, max_interest_cap)
                        reason_parts.append(f"rl_v9_p2_xp1_finish_lv{level_after_xp}(px={p_xp1:.2f})")
                        rl_control_tag = "rl_v9_p2_xp1"
                elif top_fam == "roll" and not must_catchup_level and not lv8_maxed_no_pairs_rl:
                    # R&D #268: Respect Lv8 bank on healthy Fast-8/9 Lv7 boards (AND NEVER burn banked non-expiring
                    # free rerolls from RerollSubscription/Epoch at Lv7 10% 4-cost odds when HP>=42, like #127 4-1 at 90 HP!)
                    _free_rr_rl = int(state.get("free_rerolls") or 0)
                    _has_exp_rr_rl = any(("trade sector" in a or "patience is a virtue" in a) for a in held_augs_low)
                    block_lv7_fast8_roll = (
                        is_fast8_9_comp
                        and eff_level == 7
                        and (
                            (stage_num == 4 and hp > 50 and round_num <= 4)
                            or (stage_num == 4 and hp > 38 and best_roll_floor < 50 and cost_rl_p <= sim_gold + 16)
                            or (_free_rr_rl >= 2 and not _has_exp_rr_rl and hp >= 42)
                        )
                    )
                    # R&D #256: On healthy Stage 5+ Lv8 boards with main carry ALREADY 2* and >=5 two-stars (like #121 5-3:
                    # 54 HP, Ahri 2* + 6/8 2*s!), NEVER donkey-roll down to 3g at Lv8 — bank for Lv9 (or clamp floor >=20g if holding a live core pair)!
                    has_live_core_pair_rl = (
                        (sim_owned.get(carry_name, 0) == 2 and carry_cost <= 4)
                        or (sim_owned.get(tank_name, 0) == 2 and tank_cost <= 4)
                    )
                    block_lv8_s5_donkey_for_lv9 = (
                        eff_level == 8
                        and stage_num >= 5
                        and "reroll_6" not in comp_tempo_str
                        and "reroll_7" not in comp_tempo_str
                        and hp > 26
                        and carry_2star_after
                        and (tank_2star_after or num_2stars >= 5)
                        and not has_live_core_pair_rl
                        and not any(cnt in (7, 8) for cnt in sim_owned.values())
                    )
                    if not block_lv7_fast8_roll and not block_lv8_s5_donkey_for_lv9:
                        eff_rl_fl = 0 if (hp <= 22 or (stage_num >= 6 and eff_level >= 9)) else best_roll_floor
                        if eff_level == 8 and stage_num >= 5 and hp > 28 and carry_2star_after and num_2stars >= 4:
                            eff_rl_fl = max(eff_rl_fl, 24)
                        if sim_gold >= eff_rl_fl + 2:
                            should_buy_xp = False
                            xp_clicks = 0
                            gold_after_xp = sim_gold
                            level_after_xp = eff_level
                            should_reroll = True
                            interest_floor = eff_rl_fl
                            reason_parts.append(f"rl_v9_p2_{best_roll_key.lower()}(pr={p_roll:.2f},Epl={rl_epl:.1f})")
                            rl_control_tag = "rl_v9_p2_roll"
                    elif block_lv8_s5_donkey_for_lv9:
                        should_reroll = False
                        interest_floor = _interest_bracket(sim_gold, max_interest_cap)
                        reason_parts.append(f"rl_v9_p2_lv8_save_for_lv9(hp={hp},2s={num_2stars})")
                        rl_control_tag = "rl_v9_p2_hold"
                elif top_fam == "hold" and p_hold >= 0.52:
                    # RL-V9 + Sim V3 commands HOLD_ECON — actively overrides premature heuristic XP/roll to protect interest!
                    # R&D #259: Never freeze a 4-2 Lv8 rolldown at 20g with 0 upgraded 4-cost carries (like #122 4-2),
                    # nor freeze Stage 4-5+ Lv8 with >=2 live core pairs on bench while main carry is still 1*!
                    _late_set_rl = {u["en_name"] for u in (comp.get("late_units") or [])}
                    _live_core_pairs_rl = sum(
                        1 for _un_p, _uc_p in sim_owned.items()
                        if _uc_p == 2 and _un_p in _late_set_rl
                    )
                    _block_lv8_42_hold = (
                        eff_level == 8
                        and not board_stabilized_after
                        and not carry_2star_after
                        and (
                            hp <= 55
                            or (round_idx == 42 and sim_gold >= 14)
                            or (round_idx >= 45 and _live_core_pairs_rl >= 2 and sim_gold >= 10)
                        )
                    )
                    # R&D #264: At Lv9+ (Stage 5-6+) with HP <= 38 and a live 5-cost pair on bench (e.g. Vi + Taric pairs in #123 5-6),
                    # never freeze on 19g for +1g interest when Lv10 is out of reach — roll for that huge 5-cost 2* spike!
                    _has_live_5c_pair_rl = any(
                        _uc_5 == 2 and int((self.resolve_champion(en_name=_un_5) or {}).get("cost") or 0) >= 5
                        for _un_5, _uc_5 in sim_owned.items()
                    )
                    _block_lv9_5c_pair_hold = (
                        eff_level >= 9
                        and round_idx >= 55
                        and hp <= 38
                        and _has_live_5c_pair_rl
                        and sim_gold >= 10
                        and (eff_level >= 10 or cost_rl_p > sim_gold + 20)
                    )
                    allow_hold_override = (
                        hp > 28
                        and not must_catchup_level
                        and not _block_lv8_42_hold
                        and not _block_lv9_5c_pair_hold
                        and not (stage_num >= 5 and hp <= 42 and not board_stabilized_after)
                    )
                    if allow_hold_override:
                        should_buy_xp = False
                        xp_clicks = 0
                        gold_after_xp = sim_gold
                        level_after_xp = eff_level
                        should_reroll = False
                        interest_floor = _interest_bracket(sim_gold, max_interest_cap)
                        reason_parts.append(f"rl_v9_p2_hold(ph={p_hold:.2f},Epl={rl_epl:.1f})")
                        rl_control_tag = "rl_v9_p2_hold"

            rl_advice["rl_control"] = rl_control_tag
        elif rl_advice is not None:
            rl_advice["rl_control"] = "heuristic_fallback"

        free_rerolls = int(state.get("free_rerolls") or 0)
        using_free_reroll = False
        # R&D #156: Trade Sector & Patience Is A Virtue grant per-round/non-stacking free rerolls — NEVER bank them!
        has_expiring_free_reroll = any(
            ("trade sector" in a or "patience is a virtue" in a) for a in held_augs_low
        )
        # R&D #142: Bank non-expiring free rerolls (Epoch / Reroll Subscription / Rolling For Days)
        # until the comp's real odds spike level: Lv8 for Fast-8/9, Lv7 for reroll_7, Lv6 for reroll_6!
        spike_lv_for_free = (
            8 if (is_fast8_9_comp and carry_cost >= 4)
            else (7 if ("reroll_7" in comp_tempo_str or carry_cost == 3)
            else (6 if ("reroll_6" in comp_tempo_str or carry_cost == 2) else 5))
        )
        # R&D #252: Keep banking non-expiring free rerolls (High Rolling / Epoch) for Lv8 down to HP > 34
        # (in #119 4-2, HP=42 <= 48 dumped all 9 free rerolls at Lv7 10% odds instead of Lv8 22% odds!)
        bank_hp_min = 34 if spike_lv_for_free >= 8 else (44 if spike_lv_for_free == 7 else 50)
        bank_free_rerolls_for_spike = (
            not has_expiring_free_reroll
            and level_after_xp < spike_lv_for_free
            and (hp is None or hp > bank_hp_min)
            and loss_streak < 4
            and (num_2stars >= 1 or round_idx < 31)
        )
        if not should_reroll and not is_pve_round and free_rerolls > 0 and not unaffordable_must_buy:
            if bank_free_rerolls_for_spike:
                reason_parts.append(f"bank_free_rerolls_x{free_rerolls}_for_lv{spike_lv_for_free}")
            else:
                min_buy_bank = 4 if stage_num >= 4 else 3
                if gold_after_xp is not None and gold_after_xp >= min_buy_bank:
                    should_reroll = True
                    using_free_reroll = True
                    interest_floor = _interest_bracket(gold_after_xp, max_interest_cap)
                    reason_parts.append(f"free_reroll_x{free_rerolls}")

        # Hard invariants:
        # 1) Never roll over an unaffordable must_buy upgrade currently sitting in shop!
        # 2) In Stage 4+ on 4/5-cost comps, never roll down to 0-2g (<5g pre-roll) where you can't afford a 3-5 cost unit!
        # 3) R&D #143: Never burn gold rolling for a Set 19 item-unlock carry (Ashe/Jinx) that is STILL LOCKED (0% shop odds!) while HP > 35!
        min_post_roll_buy_gold = 3 if (stage_num >= 4 and carry_cost >= 4) else 0
        _carry_locked_final = False
        _bu_fin = [u_b for u_b in (state.get("board_units") or []) if isinstance(u_b, dict)]
        if _bu_fin and sim_owned.get(carry_name, 0) == 0 and (hp is None or hp > 35):
            if carry_name == "Ashe":
                _carry_locked_final = not any(
                    "Beach Pop" in set((self.resolve_champion(en_name=str(u_b.get("en_name") or "")) or {}).get("traits") or [])
                    and len(u_b.get("items") or []) >= 2
                    for u_b in _bu_fin
                )
            elif carry_name == "Jinx":
                _carry_locked_final = (level_after_xp < 7) or not any(
                    bool({"Ionic Spark", "Hitmaker"} & set((self.resolve_champion(en_name=str(u_b.get("en_name") or "")) or {}).get("traits") or []))
                    and len(u_b.get("items") or []) >= 3
                    for u_b in _bu_fin
                )
        if should_reroll and unaffordable_must_buy:
            should_reroll = False
            using_free_reroll = False
            reason_parts.append("hold_shop_for_unaffordable_must_buy")
        elif should_reroll and not using_free_reroll and _carry_locked_final:
            should_reroll = False
            reason_parts.append(f"block_roll_locked_{carry_name}")
        elif should_reroll and not using_free_reroll and gold_after_xp is not None and gold_after_xp < max(interest_floor + 2, 2 + min_post_roll_buy_gold):
            should_reroll = False

        should_lock_shop = bool(
            stage_num >= 2
            and not is_pve_round
            and shop_lock_targets
            and not should_reroll
            and not should_buy_xp
        )
        if should_lock_shop:
            reason_parts.append(f"lock_shop[{','.join(shop_lock_targets[:2])}]")

        if buy_slots:
            bought_names = [next(s["en_name"] for s in scored_cards if s["slot"] == sl) for sl in buy_slots]
            reason_parts.append(f"buy=[{', '.join(bought_names)}]")
        else:
            reason_parts.append("buy=[]")

        return {
            "target_comp": comp["id"],
            "using_free_reroll": using_free_reroll,
            "target_comp_name": comp["name"],
            "stage": stage_str,
            "target_level": target_level,
            "buy_slots": buy_slots,
            "should_buy_xp": bool(should_buy_xp),
            "xp_clicks": int(xp_clicks),
            "should_reroll": bool(should_reroll),
            "should_lock_shop": bool(should_lock_shop),
            "shop_lock_targets": shop_lock_targets,
            "interest_floor": int(interest_floor),
            "gold_after_actions": (gold_after_xp - (0 if using_free_reroll else (2 if should_reroll else 0))) if gold_after_xp is not None else None,
            "board_stabilized": bool(board_stabilized_after),
            "rl_advice": rl_advice,
            "sim_advice": sim_advice,
            "reason": "; ".join(reason_parts),
            "scores": scored_cards,
        }

    # ------------------------------------------------------------------
    # 3. Augment Choice (`choose_augment`)
    # ------------------------------------------------------------------

    def _classify_augment(self, aug_rec: Optional[Dict[str, Any]], matched_name: str) -> str:
        """Return canonical augment category: 'trait', 'econ', 'item', or 'combat'."""
        if aug_rec:
            tags = set(aug_rec.get("tags") or [])
            if "Augment.Category.Trait" in tags or "Augment.Category.GrantsEmblem" in tags or aug_rec.get("associatedTraits"):
                return "trait"
            if "Augment.Category.Economic" in tags or "Augment.Category.Reroll" in tags:
                return "econ"
            if "Augment.Category.GrantsItems" in tags or "Augment.Category.GrantsItems.UniqueItem" in tags:
                return "item"
            # Infer from name/description when tags are empty
            desc_l = (aug_rec.get("desc") or "").lower()
            name_l = matched_name.lower()
            if any(k in name_l for k in ("crown", "circlet", "prismatic tour", "emblem", "branching", "trait tree")):
                return "trait"
            if any(k in name_l for k in ("gold", "xp", "level up", "hedge fund", "invested", "investment", "pandora's bench", "pandoras bench", "time skip", "cluttered mind", "clear mind", "loan", "spoon", "study", "epoch", "growth", "shopping", "birthday", "reroll", "trade sector")):
                return "econ"
            if any(k in name_l for k in ("anvil", "forge", "grab bag", "pandora", "gloves", "radiant", "relic", "overflow", "smith", "buffet", "salvage", "item")):
                return "item"
            if "vàng" in desc_l and "kinh nghiệm" in desc_l:
                return "econ"
            return "combat"
        nl = matched_name.lower()
        if any(k in nl for k in ("crown", "circlet", "prismatic tour", "emblem")):
            return "trait"
        if any(k in nl for k in ("level up", "hedge fund", "gold", "xp", "invested", "investment", "pandora's bench", "pandoras bench", "time skip", "cluttered mind", "clear mind", "epoch", "study", "spoon", "reroll", "trade sector")):
            return "econ"
        if any(k in nl for k in ("forge", "anvil", "grab bag", "radiant", "item", "gloves", "pandora")):
            return "item"
        return "combat"

    def _match_augment(self, raw_title: str) -> Tuple[str, Optional[Dict[str, Any]], float]:
        """Match OCR augment title to Set 19 augment record using exact + fuzzy OCR matching."""
        n_raw = _norm(raw_title)
        n_ocr = _norm_ocr(raw_title)
        if not n_raw:
            return ("", None, 0.0)

        # 1. Exact normalized match
        if n_raw in self.aug_by_norm:
            rec = self.aug_by_norm[n_raw]
            return (rec["en_name"], rec, 1.0)
        if n_ocr in self.aug_by_norm:
            rec = self.aug_by_norm[n_ocr]
            return (rec["en_name"], rec, 0.98)

        # 2. Exact strategy score table match
        if n_raw in self.augment_scores_norm:
            en_name, _ = self.augment_scores_norm[n_raw]
            return (en_name, self.aug_by_norm.get(_norm(en_name)), 0.99)

        # 3. Fuzzy match against all 372 Set 19 augments (character + token overlap)
        raw_tokens = set(n_ocr.split())
        best_score = 0.0
        best_rec: Optional[Dict[str, Any]] = None
        for nen, nocr, rec in self.aug_entries:
            seq = max(
                difflib.SequenceMatcher(None, n_raw, nen).ratio(),
                difflib.SequenceMatcher(None, n_ocr, nocr).ratio(),
            )
            # Token containment bonus for truncated OCR titles
            aug_tokens = set(nocr.split())
            tok_overlap = (len(raw_tokens & aug_tokens) / max(len(raw_tokens), len(aug_tokens), 1))
            # Handle trailing '+' distinctions carefully (e.g. Epoch vs Epoch+)
            plus_pen = 0.03 if (raw_title.count("+") != rec["en_name"].count("+")) else 0.0
            combined = (0.78 * seq + 0.22 * tok_overlap) - plus_pen
            if combined > best_score:
                best_score = combined
                best_rec = rec

        if best_rec is not None and best_score >= 0.62:
            return (best_rec["en_name"], best_rec, round(best_score, 3))
        return (raw_title.strip(), None, round(best_score, 3))

    def choose_augment(self, choices: List[str], state: Dict[str, Any]) -> Dict[str, Any]:
        """Score OCR-read augment titles against Set 19 data, stage tempo, HP, and active comp."""
        if not choices:
            return {
                "slot_index": 1,
                "matched_name": "",
                "raw_choice": "",
                "score": 0.0,
                "category": "unknown",
                "rarity": "Unknown",
                "reason": "empty_choices_default_center",
                "candidates": [],
            }

        stage_num, round_num = parse_stage(state.get("stage"), state.get("level"))
        round_idx = stage_num * 10 + round_num
        hp: Optional[int] = int(state["hp"]) if state.get("hp") is not None else None

        comp_choice = self.select_comp(state)
        comp = self.comp_by_id[comp_choice["comp_id"]]
        comp_pref_augs = {_norm(a) for a in comp.get("preferred_augments", [])}
        comp_core_traits = self.comp_trait_sets[comp["id"]]
        all_meta_traits = set().union(*self.comp_trait_sets.values())
        active_traits = set(self._normalize_active_traits(state).keys())
        truly_active_traits: set = set()
        raw_at_list = state.get("active_traits")
        if isinstance(raw_at_list, list):
            for t_obj in raw_at_list:
                if isinstance(t_obj, dict):
                    t_en = self._trait_en_name(t_obj.get("en_name") or t_obj.get("name"))
                    if not t_en:
                        continue
                    if "prestige" in t_obj:
                        if int(t_obj.get("prestige") or 0) >= 1:
                            truly_active_traits.add(t_en)
                    elif int(t_obj.get("count") or 0) >= max(2, int(t_obj.get("next_tier") or t_obj.get("target") or 2)):
                        truly_active_traits.add(t_en)
        else:
            truly_active_traits = set(active_traits)

        held_prev_augs = [str(a) for a in (state.get("held_augments") or state.get("augments") or []) if a]
        held_noncombat_cnt = sum(
            1
            for ha in held_prev_augs
            if "pandoras bench" in _norm(ha) or self._classify_augment(self.aug_by_norm.get(_norm(ha)), ha) == "econ"
        )
        candidates: List[Dict[str, Any]] = []
        for idx, raw_title in enumerate(choices):
            matched_name, aug_rec, conf = self._match_augment(str(raw_title or ""))
            category = self._classify_augment(aug_rec, matched_name)
            rarity = (aug_rec.get("rarity") or "Gold") if aug_rec else "Unknown"

            # Base EV score from strategy_set19.json
            reasons: List[str] = []
            if matched_name in self.augment_scores:
                base = self.augment_scores[matched_name]
                reasons.append(f"base={base:.0f}")
            else:
                # Keyword fallback
                n_check = _norm_ocr(matched_name or raw_title)
                kw_hits = [val for kw, val in self.augment_keyword_scores.items() if kw in n_check]
                if kw_hits:
                    base = max(kw_hits)
                    reasons.append(f"kw_base={base:.0f}")
                else:
                    # Rarity fallback
                    base = 82.0 if rarity == "Prismatic" else (74.0 if rarity == "Gold" else 68.0)
                    reasons.append(f"rarity_base={base:.0f}")

            score = base

            # Stage weighting: 2-1 favors Econ/Trait/Item; 3-2 & 4-2 favor Combat/Synergy
            if round_idx <= 21:
                if category == "econ":
                    score += 11.0
                    reasons.append("2-1_econ_+11")
                elif category == "trait":
                    score += 9.0
                    reasons.append("2-1_trait_+9")
                elif category == "item":
                    score += 6.0
                    reasons.append("2-1_item_+6")
                else:
                    score -= 2.0
            elif round_idx <= 32:
                if category == "combat":
                    score += 8.0
                    reasons.append("3-2_combat_+8")
                elif category == "trait":
                    score += 7.0
                    reasons.append("3-2_trait_+7")
                elif category == "item":
                    score += 5.0
                    reasons.append("3-2_item_+5")
                elif category == "econ":
                    score -= 4.0
                    reasons.append("3-2_econ_-4")
                if held_noncombat_cnt >= 1 and (category == "econ" or "pandoras bench" in _norm(matched_name)):
                    pen_nc = 18.0 if (hp is not None and hp <= 76) else 12.0
                    score -= pen_nc
                    reasons.append(f"avoid_double_noncombat_-{int(pen_nc)}")
            else:
                # Stage 4-2+: prioritize Combat, Synergy, and immediate Item power over greedy Econ
                if category == "combat":
                    score += 13.0
                    reasons.append("4-2_combat_+13")
                elif category == "trait":
                    score += 9.0
                    reasons.append("4-2_trait_+9")
                elif category == "item":
                    score += 7.0
                    reasons.append("4-2_item_+7")
                elif category == "econ":
                    # Immediate burst econ like Good FOURtune / Gain 28 Gold is strong at 4-2,
                    # especially when behind Lv8 tempo with low gold on a Fast-8/Fast-9 comp (R&D #129).
                    if matched_name in ("Good FOURtune", "Gain 28 Gold", "Invested++", "Raining Gold+", "Windfall++", "Hedge Fund++"):
                        gold_aug = int(state.get("gold") or 0)
                        lvl_aug = int(state.get("level") or 7)
                        tp_aug = str(comp.get("tempo_profile") or comp.get("playstyle") or "fast_8").lower()
                        is_f89_aug = ("fast_8" in tp_aug) or ("fast_9" in tp_aug) or ("fast8" in tp_aug) or ("fast9" in tp_aug)
                        if is_f89_aug and lvl_aug <= 7 and gold_aug < 34:
                            bon_42 = 18.0 if held_noncombat_cnt == 0 else 12.0
                            score += bon_42
                            reasons.append(f"4-2_crisis_instant_econ_+{int(bon_42)}")
                        elif is_f89_aug and lvl_aug <= 7 and gold_aug < 44:
                            score += 9.0
                            reasons.append("4-2_tempo_instant_econ_+9")
                        else:
                            score += 2.0
                            reasons.append("4-2_instant_econ_+2")
                    else:
                        score -= 14.0
                        reasons.append("4-2_slow_econ_-14")
                if held_noncombat_cnt >= 1 and "pandoras bench" in _norm(matched_name):
                    score -= 18.0
                    reasons.append("4-2_avoid_double_noncombat_-18")

            # Comp synergy & encounter weighting
            assoc_traits = (
                {self._trait_en_name(t) for t in aug_rec.get("associatedTraits", [])}
                if aug_rec
                else set(self.augment_meta.get(matched_name, {}).get("traits") or [])
            )
            if _norm(matched_name) in comp_pref_augs:
                score += 13.0
                reasons.append("comp_preferred_+13")
            elif assoc_traits & comp_core_traits:
                score += 11.0
                reasons.append("comp_trait_match_+11")
            elif assoc_traits & truly_active_traits:
                score += 7.0
                reasons.append("active_trait_match_+7")
            elif assoc_traits:
                owned_map_aug = self._normalize_owned_counts(state)
                owns_assoc_unit = any(
                    cnt_u > 0 and bool(set((self.resolve_champion(en_name=unm) or {}).get("traits") or []) & assoc_traits)
                    for unm, cnt_u in owned_map_aug.items()
                )
                is_emblem_aug = any(k in matched_name.lower() for k in ("crest", "crown", "circlet", "emblem", "tour"))
                if owns_assoc_unit:
                    score += 5.0
                    reasons.append("owned_trait_unit_+5")
                elif round_idx <= 21 and is_emblem_aug and (assoc_traits & all_meta_traits):
                    # At 2-1, only pivot into an unowned Trait Crest/Crown if we aren't already sitting on a huge upgraded opener
                    best_unit_sc = float((comp_choice.get("ranking") or [{}])[0].get("unit_score") or 0.0)
                    if best_unit_sc >= 34.0:
                        score -= 5.0
                        reasons.append("2-1_strong_other_opener_-5")
                    else:
                        score += 4.0
                        reasons.append("2-1_emblem_direction_+4")
                elif round_idx <= 21:
                    # Non-emblem trait combat augment with ZERO units of that trait owned -> avoid cold pivot over S-tier econ/combat!
                    score -= 5.0
                    reasons.append("2-1_unowned_trait_-5")
                elif round_idx >= 32:
                    # Off-comp trait augment at 3-2 / 4-2 is dead!
                    score -= 16.0
                    reasons.append("off_comp_trait_-16")

            if self.all_data_advisor is not None:
                c_aug_bon = float(self.all_data_advisor.get_comp_augment_bonus(comp["id"], matched_name))
                if abs(c_aug_bon) >= 0.5:
                    score += c_aug_bon
                    reasons.append(f"metatft_comp_aug_{c_aug_bon:+.0f}")

            enc_rule = self.get_encounter_rule(state.get("encounter"))
            if enc_rule:
                if enc_rule.get("xp_discount") and category == "econ":
                    score += 4.0
                    reasons.append("enc_cheaper_lv_econ_+4")
                elif enc_rule.get("prismatic_lobby") and category in ("combat", "trait"):
                    score += 3.0
                    reasons.append("enc_prismatic_cap_+3")

            # Front-row vs Back-row positional combat augment matching (Submit to the Pit vs Glass Cannon / Hold the Line)
            mc_rng_aug = int((comp.get("main_carry") or {}).get("range") or 4)
            sc_rng_aug = int((comp.get("secondary_carry") or {}).get("range") or 4)
            mn_low_aug = (matched_name or "").lower()
            if "submit to the pit" in mn_low_aug:
                if mc_rng_aug <= 2:
                    score += 6.0
                    reasons.append("melee_pit_carry_+6")
                elif sc_rng_aug >= 3:
                    score -= 18.0
                    reasons.append("ranged_carries_outside_pit_-18")
            elif "glass cannon" in mn_low_aug:
                if mc_rng_aug >= 3:
                    score += 5.0
                    reasons.append("backrow_ranged_amp_+5")
                else:
                    score -= 20.0
                    reasons.append("melee_carry_no_backrow_-20")
            elif "hold the line" in mn_low_aug:
                if mc_rng_aug >= 3:
                    score += 5.0
                    reasons.append("backline_hold_the_line_+5")
                elif sc_rng_aug <= 2:
                    score -= 15.0
                    reasons.append("all_melee_no_backline_-15")
            elif "boxing lessons" in mn_low_aug and mc_rng_aug <= 2:
                score += 4.0
                reasons.append("frontline_swarm_+4")

            # AD vs AP damage archetype affinity (prevent picking Focused Fire on pure AP Arcanist, etc.)
            archetype = str(comp.get("archetype") or "").lower()
            desc_low = str((aug_rec or {}).get("desc") or "").lower()
            has_ad_kw = any(k in desc_low for k in ("sức mạnh công kích", "sát thương vật lý", "kiếm b.f", "kiếm tử thần"))
            has_ap_kw = any(k in desc_low for k in ("sức mạnh phép thuật", "mũ phù thủy", "quyền trượng thiên thần", "hồi năng lượng", "hồi phục năng lượng", "tiêu tốn", "tiêu hao"))
            is_pure_ad_aug = has_ad_kw and not has_ap_kw and "smpt" not in desc_low
            is_pure_ap_aug = has_ap_kw and not has_ad_kw and "smck" not in desc_low

            if archetype in ("ap_caster", "ap_assassin"):
                if is_pure_ad_aug:
                    score -= 18.0
                    reasons.append("ad_aug_on_ap_comp_-18")
                elif is_pure_ap_aug:
                    score += 5.0
                    reasons.append("ap_aug_synergy_+5")
            elif archetype in ("ad_marksman", "ad_caster"):
                carry_shojin = any(
                    "shojin" in str(it.get("en_name") if isinstance(it, dict) else it).lower()
                    for it in comp.get("carry_items", [])[:3]
                )
                if is_pure_ap_aug and not (carry_shojin and ("năng lượng" in desc_low and "phép thuật" not in desc_low)):
                    score -= 16.0
                    reasons.append("ap_aug_on_ad_comp_-16")
                elif is_pure_ad_aug:
                    score += 5.0
                    reasons.append("ad_aug_synergy_+5")

            # HP safety adjustments
            if hp is not None and hp < 45:
                if matched_name in DELAYED_ECON_AUGMENTS:
                    score -= 20.0
                    reasons.append("low_hp_greedy_pen_-20")
                elif matched_name in SURVIVAL_COMBAT_AUGMENTS or category == "combat":
                    score += 7.0
                    reasons.append("low_hp_survival_+7")

            # Empirical prior from past match outcomes (bounded [-4, +4])
            emp_aug = float(self.learned_weights["augment_bonuses"].get(matched_name, 0.0))
            if abs(emp_aug) >= 0.25:
                score += emp_aug
                reasons.append(f"emp_{emp_aug:+.1f}")

            final_score = round(max(0.0, min(100.0, score)), 2)
            candidates.append(
                {
                    "slot_index": idx,
                    "raw_choice": str(raw_title),
                    "matched_name": matched_name,
                    "match_confidence": conf,
                    "rarity": rarity,
                    "category": category,
                    "score": final_score,
                    "reasons": reasons,
                }
            )

        best = max(candidates, key=lambda c: (c["score"], -c["slot_index"]))
        # R&D #262: Strictly non-negative-EV Augment Reroll!
        # Always PROTECT best["slot_index"] when best["score"] >= 80.0 (only reroll the OTHER 2 slots < 88.0),
        # and only reroll all 3 slots if even the best augment is poor (< 76.0)!
        reroll_slots: List[int] = []
        if best["score"] < 93.0:
            for c_rr in sorted(candidates, key=lambda c: (c["score"], c["slot_index"])):
                is_best_slot = (c_rr["slot_index"] == best["slot_index"])
                if is_best_slot and best["score"] >= 76.0:
                    continue
                if c_rr["score"] < 85.0 or (not is_best_slot and c_rr["score"] < 88.0):
                    reroll_slots.append(c_rr["slot_index"])
        return {
            "slot_index": best["slot_index"],
            "matched_name": best["matched_name"],
            "raw_choice": best["raw_choice"],
            "score": best["score"],
            "category": best["category"],
            "rarity": best["rarity"],
            "comp_id": comp["id"],
            "reroll_slots": reroll_slots,
            "reason": f"Picked [{best['slot_index']}] {best['matched_name']} ({best['category']}, score={best['score']}): {', '.join(best['reasons'])}",
            "candidates": candidates,
        }

    # ------------------------------------------------------------------
    # 4. Positioning & Counter-Scouting (`plan_positioning`)
    # ------------------------------------------------------------------

    def plan_positioning(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend frontline tank hexes, backline carry corner hexes, and enemy-side corner swaps."""
        comp_choice = self.select_comp(state)
        comp = self.comp_by_id[comp_choice["comp_id"]]
        style = comp.get("positioning_style", "back_corner_carry")

        enemy_scout_obj = state.get("enemy_scout") or {}
        enemy_side = (
            state.get("enemy_side")
            or enemy_scout_obj.get("enemy_side")
            or "left"
        )
        enemy_side = "right" if str(enemy_side).lower().strip() == "right" else "left"

        # R&D #162: Precision counter-positioning using Crossed-Swords / No-Repeat next-opponent column maps!
        # `danger_cols[0..6]` = 180-deg-flipped threat pressure (divers, 7-costs, carries) from ONLY our possible next opponents.
        # `backline_cols[0..6]` = 180-deg-flipped enemy backline carry density from ONLY our possible next opponents.
        danger_cols = enemy_scout_obj.get("danger_cols")
        backline_cols = enemy_scout_obj.get("backline_cols")
        focus_col_raw = enemy_scout_obj.get("focus_target_col")
        focus_target_col = int(focus_col_raw) if isinstance(focus_col_raw, int) and 0 <= focus_col_raw <= 6 else None
        focus_target_unit = enemy_scout_obj.get("focus_target_unit")
        augs_pos_low = [str(a).lower() for a in (state.get("augments") or state.get("held_augments") or []) if a]
        has_its_me_baby = any("it's me, baby" in a for a in augs_pos_low)
        mc_rng_pos = int(comp["main_carry"].get("range") or 4)
        if has_its_me_baby and mc_rng_pos >= 3:
            safe_carry_side = "right"
        elif mc_rng_pos <= 2:
            # R&D #180: Melee/fighter carries collapse directly onto the enemy's #1 proven DPS carry column!
            if focus_target_col is not None and focus_target_col != 3:
                safe_carry_side = "right" if focus_target_col >= 4 else "left"
            elif isinstance(backline_cols, list) and len(backline_cols) == 7:
                bl_left = float(backline_cols[0]) * 1.2 + float(backline_cols[1]) + float(backline_cols[2]) * 0.7
                bl_right = float(backline_cols[6]) * 1.2 + float(backline_cols[5]) + float(backline_cols[4]) * 0.7
                safe_carry_side = "left" if bl_left >= bl_right else "right"
            else:
                safe_carry_side = enemy_side
        else:
            # Ranged carries dodge the corner with higher next-opponent diver/AoE danger!
            if isinstance(danger_cols, list) and len(danger_cols) == 7:
                d_left = float(danger_cols[0]) * 1.3 + float(danger_cols[1]) * 0.9 + float(danger_cols[2]) * 0.5
                d_right = float(danger_cols[6]) * 1.3 + float(danger_cols[5]) * 0.9 + float(danger_cols[4]) * 0.5
                safe_carry_side = "right" if d_left >= d_right else "left"
            else:
                safe_carry_side = "right" if enemy_side == "left" else "left"
        current_carry_side = state.get("current_carry_side")
        should_swap_corners = bool(
            (current_carry_side is None)
            or (str(current_carry_side).lower().strip() != safe_carry_side)
        )

        in_game_ui = self.ui_coords.get("in_game", {})
        front_xy = in_game_ui.get("board_row3_front_mid") or DEFAULT_FRONT_ROW_XY
        back_xy = in_game_ui.get("board_row4_backline") or DEFAULT_BACK_ROW_XY

        # Logical 4x7 grid: row 0 = frontline (maps to front_xy on 2-row visible mobile view), row 3 = backline (back_xy)
        main_carry = comp["main_carry"]["en_name"]
        sec_carry = comp["secondary_carry"]["en_name"]
        main_tank = comp["main_tank"]["en_name"]

        # Gather additional comp frontline/backline unit names for clean recommendations
        all_comp_units = comp.get("late_units", []) + comp.get("mid_units", []) + comp.get("early_units", [])
        extra_tanks = [
            u["en_name"]
            for u in all_comp_units
            if u["en_name"] not in (main_tank, main_carry, sec_carry)
            and (u.get("range", 1) == 1 or "Tank" in u.get("role", "") or "Fighter" in u.get("role", ""))
        ]
        extra_back = [
            u["en_name"]
            for u in all_comp_units
            if u["en_name"] not in (main_tank, main_carry, sec_carry)
            and u["en_name"] not in extra_tanks
        ]

        if safe_carry_side == "right":
            # Enemy threat clustered LEFT in combat -> put main carry far RIGHT corner (col 6)
            # AND anchor main_tank directly in front of main_carry (cols 5, 4, 6, 3) to block wrap-arounds & focus fire!
            if style == "front_row_tank":
                front_cols = [5, 4, 3, 6, 2]
                front_roles = [
                    ("main_tank", main_tank),
                    ("secondary_bruiser", sec_carry),
                    ("off_tank_1", extra_tanks[0] if len(extra_tanks) > 0 else "Frontline_1"),
                    ("off_tank_2", extra_tanks[1] if len(extra_tanks) > 1 else "Frontline_2"),
                    ("flank_fighter", extra_tanks[2] if len(extra_tanks) > 2 else "Frontline_3"),
                ]
                back_cols = [6, 5, 0]
                back_roles = [
                    ("main_carry", main_carry),
                    ("backline_support_1", extra_back[0] if len(extra_back) > 0 else "Backline_1"),
                    ("bait_corner", extra_back[1] if len(extra_back) > 1 else "Backline_2"),
                ]
            else:
                front_cols = [5, 4, 6, 3]
                front_roles = [
                    ("main_tank", main_tank),
                    ("off_tank_1", extra_tanks[0] if len(extra_tanks) > 0 else "Frontline_1"),
                    ("off_tank_2", extra_tanks[1] if len(extra_tanks) > 1 else "Frontline_2"),
                    ("off_tank_3", extra_tanks[2] if len(extra_tanks) > 2 else "Frontline_3"),
                ]
                # Keep Twisted Fate adjacent to Vayne (Tango partner); otherwise split secondary carry or shield corner
                sec_col = 5 if comp["id"] == "rock_trickshot_ad" else 0
                back_cols = [6, sec_col, 4, 1]
                back_roles = [
                    ("main_carry", main_carry),
                    ("secondary_carry", sec_carry),
                    ("backline_support_1", extra_back[0] if len(extra_back) > 0 else "Backline_1"),
                    ("bait_corner", extra_back[1] if len(extra_back) > 1 else "Backline_2"),
                ]
            swap_swipe = {"from": back_xy[0], "to": back_xy[6]}
        else:
            # Enemy threat clustered RIGHT in combat -> put main carry far LEFT corner (col 0)
            # AND anchor main_tank directly in front of main_carry (cols 1, 2, 0, 3) to shield & focus fire!
            if style == "front_row_tank":
                front_cols = [1, 2, 3, 0, 4]
                front_roles = [
                    ("main_tank", main_tank),
                    ("secondary_bruiser", sec_carry),
                    ("off_tank_1", extra_tanks[0] if len(extra_tanks) > 0 else "Frontline_1"),
                    ("off_tank_2", extra_tanks[1] if len(extra_tanks) > 1 else "Frontline_2"),
                    ("flank_fighter", extra_tanks[2] if len(extra_tanks) > 2 else "Frontline_3"),
                ]
                back_cols = [0, 1, 6]
                back_roles = [
                    ("main_carry", main_carry),
                    ("backline_support_1", extra_back[0] if len(extra_back) > 0 else "Backline_1"),
                    ("bait_corner", extra_back[1] if len(extra_back) > 1 else "Backline_2"),
                ]
            else:
                front_cols = [1, 2, 0, 3]
                front_roles = [
                    ("main_tank", main_tank),
                    ("off_tank_1", extra_tanks[0] if len(extra_tanks) > 0 else "Frontline_1"),
                    ("off_tank_2", extra_tanks[1] if len(extra_tanks) > 1 else "Frontline_2"),
                    ("off_tank_3", extra_tanks[2] if len(extra_tanks) > 2 else "Frontline_3"),
                ]
                sec_col = 1 if comp["id"] == "rock_trickshot_ad" else 6
                back_cols = [0, sec_col, 2, 5]
                back_roles = [
                    ("main_carry", main_carry),
                    ("secondary_carry", sec_carry),
                    ("backline_support_1", extra_back[0] if len(extra_back) > 0 else "Backline_1"),
                    ("bait_corner", extra_back[1] if len(extra_back) > 1 else "Backline_2"),
                ]
            swap_swipe = {"from": back_xy[6], "to": back_xy[0]}

        frontline_hexes = [
            {
                "role": role_lbl,
                "unit": uname,
                "hex": [0, col],
                "screen_xy": list(front_xy[col]),
            }
            for (role_lbl, uname), col in zip(front_roles, front_cols)
        ]
        backline_hexes = [
            {
                "role": role_lbl,
                "unit": uname,
                "hex": [3, col],
                "screen_xy": list(back_xy[col]),
            }
            for (role_lbl, uname), col in zip(back_roles, back_cols)
        ]

        special_notes_map = {
            "beach_pop_arcanist_ap": "Place Beach Pop instruments adjacent to Mel, Taliyah, and Zac for AS + mana regen.",
            "rock_trickshot_ad": "Keep Twisted Fate adjacent to Vayne in the safe back corner for Tango Attack Speed buff.",
            "pentakill_juggernaut_bruiser": "Line Yorick, Mordekaiser, Vi, and Viego across row 0 facing enemy cluster; isolate Kayle in opposite back corner.",
            "heartsteel_legendary_flex": "Put Aphelios on Manager spotlight hex when safe, or opposite corner from enemy threats behind Dr. Mundo & Leona.",
        }

        return {
            "comp_id": comp["id"],
            "comp_name": comp["name"],
            "positioning_style": style,
            "enemy_side": enemy_side,
            "carry_side": safe_carry_side,
            "focus_target_col": focus_target_col,
            "focus_target_unit": focus_target_unit,
            "should_swap_corners": should_swap_corners,
            "swap_swipe": swap_swipe if should_swap_corners else None,
            "frontline_hexes": frontline_hexes,
            "backline_hexes": backline_hexes,
            "special_notes": special_notes_map.get(comp["id"], ""),
            "reason": (
                f"Enemy biased {enemy_side} -> anchor {main_tank} on {enemy_side}-center frontline "
                f"and position {main_carry} on {safe_carry_side} back corner ({style})."
            ),
        }

    # ------------------------------------------------------------------
    # 5. Item Recipe Lookup & Slam Recommendation
    # ------------------------------------------------------------------

    def lookup_item_recipe(self, comp1: str, comp2: str) -> Optional[Dict[str, Any]]:
        """Look up craftable Set 19 item & role tag from any two component names/aliases."""
        c1 = self.component_aliases.get(_norm(comp1), comp1)
        c2 = self.component_aliases.get(_norm(comp2), comp2)
        key = " + ".join(sorted([c1, c2]))
        return self.item_recipes.get(key)

    def has_pandoras_items(self, state: Dict[str, Any]) -> bool:
        """Return True if player holds Pandora's Items (I/II/III/+) so bench items reroll into BiS."""
        augs = list(state.get("augments") or []) + list(state.get("held_augments") or [])
        for a in augs:
            na = _norm(str(a)).replace(" ", "")
            if "pandorasitems" in na or "pandoraitems" in na or "hoppandora" in na:
                return True
        return False

    def recommend_item_craft(self, components: List[str], state: Dict[str, Any]) -> Dict[str, Any]:
        """Given held component names, recommend the highest-value item slam for the active comp & live 4/5/7-cost units."""
        explicit_cid = state.get("comp_id")
        if explicit_cid and explicit_cid in self.comp_by_id:
            comp = self.comp_by_id[explicit_cid]
        else:
            comp_choice = self.select_comp(state)
            comp = self.comp_by_id[comp_choice["comp_id"]]
        carry_bis = [it["en_name"] if isinstance(it, dict) else str(it) for it in comp.get("carry_items", [])]
        sec_bis = [it["en_name"] if isinstance(it, dict) else str(it) for it in comp.get("secondary_items", [])]
        tank_bis = [it["en_name"] if isinstance(it, dict) else str(it) for it in comp.get("tank_items", [])]
        pandora_active = self.has_pandoras_items(state)
        hp_val = state.get("hp")
        stage_num_ic, round_num_ic = parse_stage(state.get("stage"), state.get("level"))
        pandora_hp_floor = 18 if round_num_ic == 7 else 26
        strict_pandora_bis = pandora_active and (hp_val is None or int(hp_val) >= pandora_hp_floor)
        has_jeweled_lotus = any("jeweled lotus" in _norm(str(a)) for a in (state.get("held_augments") or []))
        arch = str(comp.get("archetype") or "").lower()
        mc_role_ic = str((comp.get("main_carry") or {}).get("role") or "").lower()
        sc_role_ic = str((comp.get("secondary_carry") or {}).get("role") or "").lower()
        is_pure_ap = (
            (("ap" in arch) and ("ad" not in arch) and ("flex" not in arch))
            or (mc_role_ic.startswith("magic") and (not sc_role_ic or sc_role_ic.startswith("magic")))
        )
        is_pure_ad = (
            (("ad" in arch) and ("ap" not in arch) and ("flex" not in arch))
            or (mc_role_ic.startswith("attack") and (not sc_role_ic or sc_role_ic.startswith("attack")))
        )
        comp_all_units = (self.comp_unit_sets.get(comp["id"]) or {}).get("all", set())
        comp_traits_low = {str(t.get("en_name") or "").lower() for t in comp.get("core_traits", []) if t.get("en_name")}
        unit_trait_counts: Dict[str, int] = {}
        for u_nm in comp_all_units:
            c_rec = self.resolve_champion(en_name=u_nm) or {}
            for tr_u in (c_rec.get("traits") or []):
                tk = str(tr_u).lower()
                unit_trait_counts[tk] = unit_trait_counts.get(tk, 0) + 1
        secondary_traits_low = {tr_k for tr_k, cnt_k in unit_trait_counts.items() if cnt_k >= 2}

        pure_ad_slams = {
            "Last Whisper",
            "Deathblade",
            "Kraken's Fury",
            "Infinity Edge",
            "Sterak's Gage",
            "Runaan's Hurricane",
        }
        pure_ap_slams = {
            "Rabadon's Deathcap",
            "Archangel's Staff",
            "Void Staff",
            "Blue Buff",
            "Jeweled Gauntlet",
        }

        # Also inspect live 4/5/7-cost champions on board (or in-comp on bench) against full unit_bis table
        # AND track already-equipped completed items for Anti-Heal / Shred / Sunder & non-stacking duplicate checks!
        core_3_names_ic = {
            comp["main_carry"]["en_name"],
            comp["secondary_carry"]["en_name"],
            comp["main_tank"]["en_name"],
        }
        equipped_all_low: set[str] = set()
        equipped_by_unit_low: Dict[str, set[str]] = {}
        item_count_by_unit: Dict[str, int] = {}
        stars_by_unit: Dict[str, int] = {}
        live_carry_bis: List[Tuple[str, List[str]]] = []
        live_tank_bis: List[Tuple[str, List[str]]] = []
        for is_board, u_group in ((True, list(state.get("board_units") or [])), (False, list(state.get("bench_units") or []))):
            for u in u_group:
                if not isinstance(u, dict):
                    continue
                u_nm_raw = str(u.get("en_name") or "")
                u_items_list = [x for x in (u.get("items") or []) if x]
                if u_nm_raw:
                    item_count_by_unit[u_nm_raw] = max(item_count_by_unit.get(u_nm_raw, 0), len(u_items_list))
                    if is_board:
                        stars_by_unit[u_nm_raw] = max(stars_by_unit.get(u_nm_raw, 0), int(u.get("stars") or 1))
                for eq_it in u_items_list:
                    eq_s = str(eq_it or "").strip().lower()
                    if eq_s:
                        equipped_all_low.add(eq_s)
                        if u_nm_raw:
                            equipped_by_unit_low.setdefault(u_nm_raw, set()).add(eq_s)
                if len(u_items_list) >= 3:
                    continue
                ub = self.get_unit_bis(en_name=u.get("en_name"), api_name=u.get("apiName"))
                if not ub:
                    continue
                u_en = ub["en_name"]
                if u_en in core_3_names_ic:
                    continue
                if not is_board and comp_all_units and u_en not in comp_all_units:
                    continue
                u_rec_ic = self.resolve_champion(en_name=u_en, api_name=u.get("apiName")) or {}
                u_cost_ic = int(u.get("cost") or u_rec_ic.get("cost") or 1)
                u_stars_ic = int(u.get("stars") or 1)
                # Never let a 3-cost trait bot (e.g. Kai'Sa 1*) or 1* 4-cost filler hijack crafting ahead of main_carry / main_tank / sec_carry!
                if u_cost_ic < 4 or (u_cost_ic == 4 and u_stars_ic < 2):
                    continue
                if ub.get("role_tag") == "tank":
                    live_tank_bis.append((u_en, list(ub.get("bis_items") or [])))
                else:
                    bis_filtered = [
                        it_nm
                        for it_nm in (ub.get("bis_items") or [])
                        if not (is_pure_ap and it_nm in pure_ad_slams)
                        and not (is_pure_ad and it_nm in pure_ap_slams)
                    ]
                    if bis_filtered:
                        live_carry_bis.append((u_en, bis_filtered))

        antiheal_kws = ("sunfire", "morello", "red buff")
        mr_shred_kws = ("ionic spark", "void staff", "statikk")
        armor_sunder_kws = ("last whisper", "evenshroud")
        non_stack_kws = (
            "infinity edge", "jeweled gauntlet", "blue buff", "sunfire", "morello",
            "red buff", "ionic spark", "evenshroud", "last whisper", "void staff",
            "spear of shojin", "guinsoo's rageblade", "adaptive helm", "hextech gunblade", "bloodthirster",
            "edge of night", "quicksilver",
        )
        has_antiheal = any(any(k in eq for k in antiheal_kws) for eq in equipped_all_low)
        has_mr_shred = any(any(k in eq for k in mr_shred_kws) for eq in equipped_all_low)
        has_armor_sunder = any(any(k in eq for k in armor_sunder_kws) for eq in equipped_all_low)

        mc_full_ic = item_count_by_unit.get(comp["main_carry"]["en_name"], 0) >= 3
        mt_full_ic = item_count_by_unit.get(comp["main_tank"]["en_name"], 0) >= 3
        sc_full_ic = item_count_by_unit.get(comp["secondary_carry"]["en_name"], 0) >= 3

        best_craft: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for i in range(len(components)):
            for j in range(i + 1, len(components)):
                rec = self.lookup_item_recipe(components[i], components[j])
                if not rec:
                    continue
                en = rec["en_name"]
                en_low = en.lower()
                sc = 10.0
                target_unit = comp["main_carry"]["en_name"]
                if "tactician" in en_low:
                    # Spatula/Frying Pan pairs -> Tactician's Crown / Cape / Shield (+1 Team Size!)
                    sc = 105.0
                    target_unit = comp["main_tank"]["en_name"]
                elif "emblem" in en_low or rec.get("category") == "emblem":
                    tr_nm = en_low.replace("emblem", "").strip()
                    if any(tr_nm and (tr_nm in ct or ct in tr_nm) for ct in comp_traits_low):
                        sc = 99.0
                        target_unit = comp["main_tank"]["en_name"]
                    elif any(tr_nm and (tr_nm in st_tr or st_tr in tr_nm) for st_tr in secondary_traits_low):
                        sc = 86.0
                        target_unit = comp["main_tank"]["en_name"]
                    else:
                        # Never waste Spatula / Frying Pan crafting an off-comp Emblem!
                        sc = 5.0
                elif en in carry_bis and not (mc_full_ic and en not in sec_bis):
                    rank = carry_bis.index(en)
                    sc = 100.0 - rank * 6.0
                    # R&D #206C: Never route melee bruiser items (BT/Titan/Sterak) onto a ranged main_carry (e.g. Kayle)
                    # when secondary_carry is a melee hyper-carry (e.g. Mordekaiser in 7 Pentakill)!
                    _mc_rng_ic = int((self.resolve_champion(en_name=comp["main_carry"]["en_name"]) or {}).get("range") or 4)
                    _sc_rng_ic = int((self.resolve_champion(en_name=comp["secondary_carry"]["en_name"]) or {}).get("range") or 4)
                    _melee_bruiser_its = {"Bloodthirster", "Titan's Resolve", "Sterak's Gage", "Hand of Justice", "Edge of Night", "Quicksilver"}
                    if en in _melee_bruiser_its and _mc_rng_ic >= 3 and _sc_rng_ic <= 2 and not sc_full_ic:
                        target_unit = comp["secondary_carry"]["en_name"]
                    else:
                        target_unit = comp["secondary_carry"]["en_name"] if mc_full_ic else comp["main_carry"]["en_name"]
                elif en in tank_bis and not (mt_full_ic and not (mc_full_ic and sc_full_ic)):
                    rank = tank_bis.index(en)
                    sc = 88.0 - rank * 5.0
                    target_unit = comp["main_tank"]["en_name"]
                elif en in sec_bis and not (sc_full_ic and not (mc_full_ic and mt_full_ic)):
                    rank = sec_bis.index(en)
                    sc = (92.0 if mc_full_ic else 86.0) - rank * 4.5
                    # R&D #198B: Always finish 3 items on main_carry BEFORE feeding same-archetype damage items
                    # to a lower-star secondary_carry (or any secondary_carry on a <=3-cost reroll carry comp)!
                    # Fixes #82 3-1 where Graves 1* stole Infinity Edge while Qiyana 2*->3* sat on 2 items all game.
                    # R&D #206C guard: never redirect melee bruiser items onto a ranged main_carry (e.g. Mordekaiser -> Kayle).
                    mc_en_sb = comp["main_carry"]["en_name"]
                    sc_en_sb = comp["secondary_carry"]["en_name"]
                    _mc_rng_sb = int((self.resolve_champion(en_name=mc_en_sb) or {}).get("range") or 4)
                    _sc_rng_sb = int((self.resolve_champion(en_name=sc_en_sb) or {}).get("range") or 4)
                    _melee_only_sb = en in {"Bloodthirster", "Titan's Resolve", "Sterak's Gage", "Hand of Justice", "Edge of Night", "Quicksilver"} and _mc_rng_sb >= 3 and _sc_rng_sb <= 2
                    same_dmg_fam_sb = (
                        not _melee_only_sb
                        and (
                            (mc_role_ic.startswith("attack") and sc_role_ic.startswith("attack") and en not in pure_ap_slams)
                            or (mc_role_ic.startswith("magic") and sc_role_ic.startswith("magic") and en not in pure_ad_slams)
                        )
                    )
                    mc_has_dup_sb = any(k in en_low for k in non_stack_kws) and any(
                        en_low in eq_m for eq_m in equipped_by_unit_low.get(mc_en_sb, set())
                    )
                    mc_cost_sb = int(comp["main_carry"].get("cost") or 4)
                    mc_st_sb = stars_by_unit.get(mc_en_sb, 0)
                    sc_st_sb = stars_by_unit.get(sc_en_sb, 0)
                    if (
                        not mc_full_ic
                        and same_dmg_fam_sb
                        and not mc_has_dup_sb
                        and "thief" not in en_low
                        and mc_st_sb >= 1
                        and (mc_st_sb > sc_st_sb or (mc_cost_sb <= 3 and mc_st_sb >= sc_st_sb))
                    ):
                        target_unit = mc_en_sb
                    else:
                        target_unit = sc_en_sb
                elif any(en in ub_list for _, ub_list in live_carry_bis):
                    base_live_c = 90.0 if (mc_full_ic and mt_full_ic) else (74.0 if strict_pandora_bis else 83.0)
                    for uname_b, ub_list in live_carry_bis:
                        if en in ub_list:
                            sc = max(sc, base_live_c - ub_list.index(en) * 4.0)
                            target_unit = uname_b
                            break
                elif any(en in ub_list for _, ub_list in live_tank_bis):
                    base_live_t = 86.0 if mt_full_ic else (73.0 if strict_pandora_bis else 81.0)
                    for uname_b, ub_list in live_tank_bis:
                        if en in ub_list:
                            sc = max(sc, base_live_t - ub_list.index(en) * 4.0)
                            target_unit = uname_b
                            break
                elif en in carry_bis:
                    rank = carry_bis.index(en)
                    sc = 78.0 - rank * 5.0
                    target_unit = comp["secondary_carry"]["en_name"]
                elif en in tank_bis:
                    rank = tank_bis.index(en)
                    sc = 74.0 - rank * 4.5
                    target_unit = comp["main_tank"]["en_name"]
                elif en in ("Giant Slayer", "Striker's Flail") and is_pure_ap and not strict_pandora_bis:
                    # R&D #230: Giant Slayer (+AD/+AP/+AS/+DmgAmp) & Striker's Flail are universal hybrid damage-amp
                    # slams, NOT pure-AD dead items! Never leave 4 offensive components rotting on bench at Stage 4+
                    # in an AP comp (e.g. #102 4-2 holding Sword+Sword+Bow+Gloves with 0 carry items!).
                    sc = 64.0 if (stage_num_ic >= 4 or len(components) >= 4) else 50.0
                    target_unit = comp["secondary_carry"]["en_name"] if mc_full_ic else comp["main_carry"]["en_name"]
                elif is_pure_ap and (en in pure_ad_slams or rec["role_tag"] == "ad_carry"):
                    # Never waste Bow/Gloves/Sword on pure AD slams (Last Whisper / Kraken's Fury / IE) in an AP comp
                    sc = 15.0
                    target_unit = comp["secondary_carry"]["en_name"]
                elif is_pure_ad and (en in pure_ap_slams or rec["role_tag"] == "ap_carry"):
                    # Never waste Rod/Tear/Gloves on pure AP slams (Rabadon / Void Staff / JG) in an AD comp
                    sc = 15.0
                    target_unit = comp["secondary_carry"]["en_name"]
                elif "thief" in en_low:
                    sc = 25.0 if strict_pandora_bis else (76.0 if stage_num_ic >= 4 else (62.0 if stage_num_ic >= 3 else 42.0))
                    target_unit = comp["secondary_carry"]["en_name"]
                elif "quicksilver" in en_low:
                    mc_melee = int(comp["main_carry"].get("range") or 4) <= 2 or int(comp["secondary_carry"].get("range") or 4) <= 2
                    sc = 30.0 if strict_pandora_bis else (64.0 if mc_melee else 46.0)
                    target_unit = comp["main_carry"]["en_name"] if int(comp["main_carry"].get("range") or 4) <= 2 else comp["secondary_carry"]["en_name"]
                elif rec["role_tag"] == "tank":
                    sc = 35.0 if strict_pandora_bis else 50.0
                    target_unit = comp["main_tank"]["en_name"]
                elif rec["role_tag"] in ("ap_carry", "ad_carry"):
                    sc = 30.0 if strict_pandora_bis else 45.0
                    target_unit = comp["secondary_carry"]["en_name"]

                # Challenger Team Utility Rules:
                # 1) Prioritize 1st Anti-Heal & 1st Shred/Sunder in Stage 3+; penalize duplicate team utility!
                if any(k in en_low for k in antiheal_kws):
                    if has_antiheal:
                        sc -= 26.0
                    elif stage_num_ic >= 3 and not (is_pure_ap and "red buff" in en_low) and not (is_pure_ad and "morello" in en_low):
                        sc = max(sc, 83.0)
                        if "sunfire" in en_low:
                            target_unit = comp["main_tank"]["en_name"]
                if any(k in en_low for k in mr_shred_kws):
                    if has_mr_shred:
                        sc -= 24.0
                    elif stage_num_ic >= 3 and not is_pure_ad:
                        sc = max(sc, 84.0)
                        if "ionic spark" in en_low:
                            target_unit = comp["main_tank"]["en_name"]
                if any(k in en_low for k in armor_sunder_kws):
                    if has_armor_sunder:
                        sc -= 24.0
                    elif stage_num_ic >= 3 and not is_pure_ap:
                        sc = max(sc, 84.0)
                        if "evenshroud" in en_low:
                            target_unit = comp["main_tank"]["en_name"]

                # 2) Avoid duplicate non-stacking passives (e.g. 2nd Infinity Edge / Blue Buff on the same carry,
                # including when an early item carrier already holds one for a main_carry not yet on board!)
                if any(k in en_low for k in non_stack_kws):
                    tgt_on_board = any(str(u_b.get("en_name") or "") == target_unit for u_b in (state.get("board_units") or []) if isinstance(u_b, dict))
                    tgt_held = equipped_by_unit_low.get(target_unit, set()) if tgt_on_board else equipped_all_low
                    if any(en_low == h or any(k in en_low and k in h for k in non_stack_kws) for h in tgt_held):
                        sec_nm = comp["secondary_carry"]["en_name"]
                        sec_held = equipped_by_unit_low.get(sec_nm, set())
                        if target_unit != sec_nm and en in [it["en_name"] if isinstance(it, dict) else str(it) for it in comp.get("secondary_items", [])] and not any(en_low == h for h in sec_held):
                            target_unit = sec_nm
                            sc -= 8.0
                        else:
                            sc -= 28.0

                # 3) Jeweled Lotus redundancy: abilities already crit, so prioritize raw AP/AD/AS/Amp over JG / IE!
                if has_jeweled_lotus and ("jeweled gauntlet" in en_low or "infinity edge" in en_low):
                    sc -= 16.0

                # 3b) R&D #186: Counter-Itemization vs Lobby Boss (Stage 4+ AP/AD/Heal/Tank adaptation)
                if stage_num_ic >= 4:
                    bp_ic = self._extract_boss_profile(state)
                    b_dt = str(bp_ic.get("dmg_type") or "mixed")
                    if b_dt == "magic":
                        if "dragon's claw" in en_low:
                            sc += 12.0
                            target_unit = comp["main_tank"]["en_name"]
                        elif any(k in en_low for k in ("adaptive helm", "spirit visage", "ionic spark", "quicksilver")):
                            sc += 6.5
                        elif "bramble vest" in en_low:
                            sc -= 4.5
                    elif b_dt == "physical":
                        if "bramble vest" in en_low:
                            sc += 11.5
                            target_unit = comp["main_tank"]["en_name"]
                        elif any(k in en_low for k in ("protector's vow", "steadfast heart", "edge of night")):
                            sc += 6.5
                        elif "dragon's claw" in en_low:
                            sc -= 4.5
                    if bp_ic.get("heavy_heal") and not has_antiheal and any(k in en_low for k in antiheal_kws):
                        sc += 9.5
                    if bp_ic.get("heavy_tank"):
                        if any(k in en_low for k in ("giant slayer", "guardbreaker", "striker's flail")):
                            sc += 7.0
                        elif (not is_pure_ad and not has_mr_shred and any(k in en_low for k in mr_shred_kws)) or (
                            not is_pure_ap and not has_armor_sunder and any(k in en_low for k in armor_sunder_kws)
                        ):
                            sc += 8.5
                # Live UE5 Combat HP/Mana Diagnostic: boost tank item priority when frontline melts early!
                cdiag = state.get("combat_diag") or {}
                if cdiag.get("frontline_collapse") and any(
                    tk in en_low for tk in ("warmog", "gargoyle", "bramble", "dragon's claw", "steadfast", "protector's vow", "redemption", "spirit visage", "crownguard")
                ):
                    sc += 6.5

                # 4) R&D #140: All-Data MetaTFT proven item build delta (13,109 real builds, count >= 80, zero OOD hallucination)
                if self.all_data_advisor is not None and self.all_data_advisor.item_ready and target_unit:
                    eff_v = self.all_data_advisor.get_proven_item_eff(target_unit, en)
                    if eff_v is not None:
                        sc += max(-6.0, min(10.0, -eff_v * 14.0))

                # 5) R&D #173: In Stage 5+ (or Stage 4 low HP <= 40), NEVER hoard 2 craftable combat components
                # on the item bench (e.g. Belt + Rod -> Morellonomicon) when not holding for Pandora's BiS!
                hp_ic = state.get("hp")
                if (
                    not strict_pandora_bis
                    and "emblem" not in en_low
                    and "tactician" not in en_low
                    and (stage_num_ic >= 5 or (stage_num_ic >= 4 and hp_ic is not None and int(hp_ic) <= 40))
                ):
                    sc = max(sc, 48.0 if (not has_antiheal and any(k in en_low for k in antiheal_kws)) else 46.0)

                if sc > best_score:
                    best_score = sc
                    best_craft = {
                        "item_en_name": en,
                        "item_apiName": rec["apiName"],
                        "components": rec["components"],
                        "role_tag": rec["role_tag"],
                        "target_unit": target_unit,
                        "score": round(sc, 2),
                    }

        # Under Pandora's Items (when HP >= 38), hold mediocre crafts (< 80) so bench rolls into top BiS!
        if strict_pandora_bis and best_craft is not None and best_craft["score"] < 80.0:
            best_craft = None

        return {
            "comp_id": comp["id"],
            "pandora_hold": strict_pandora_bis,
            "recommended_craft": best_craft,
        }

    def choose_anvil_item(self, choices: List[str], state: Dict[str, Any]) -> Dict[str, Any]:
        """Score Component / Completed / Radiant / Artifact / Support Anvil options against active comp BiS & archetype."""
        if not choices:
            return {"slot_index": 1, "matched_name": "", "score": 0.0, "reason": "empty_anvil_default_slot1"}

        explicit_cid = state.get("comp_id") or state.get("locked_comp") or state.get("current_comp")
        if explicit_cid and explicit_cid in self.comp_by_id:
            comp = self.comp_by_id[explicit_cid]
        else:
            comp_choice = self.select_comp(state)
            comp = self.comp_by_id[comp_choice["comp_id"]]
        core_trait_targets = {
            _norm(str(t.get("en_name") or "")).replace(" ", ""): int(t.get("target") or 0)
            for t in (comp.get("core_traits") or [])
            if _norm(str(t.get("en_name") or "")).replace(" ", "")
        }
        prim_trait_low = max(core_trait_targets.items(), key=lambda kv: kv[1])[0] if core_trait_targets else ""
        pref_components = [c for c in comp.get("preferred_components", [])]
        carry_bis = [it["en_name"] for it in comp.get("carry_items", [])]
        sec_bis = [it["en_name"] for it in comp.get("secondary_items", [])]
        tank_bis = [it["en_name"] for it in comp.get("tank_items", [])]

        mc_name = (comp.get("main_carry") or {}).get("en_name", "")
        sc_name = (comp.get("secondary_carry") or {}).get("en_name", "")
        mt_name = (comp.get("main_tank") or {}).get("en_name", "")
        unit_bis_map = self.strategy.get("unit_bis") or {}
        mc_ub_rec = unit_bis_map.get(mc_name) or {}
        sc_ub_rec = unit_bis_map.get(sc_name) or {}
        mt_ub_rec = unit_bis_map.get(mt_name) or {}
        mc_ub = set((mc_ub_rec.get("bis_items") or []) + (mc_ub_rec.get("alt_items") or [])[:2])
        sc_ub = set((sc_ub_rec.get("bis_items") or []) + (sc_ub_rec.get("alt_items") or [])[:2])
        mt_ub = set((mt_ub_rec.get("bis_items") or []) + (mt_ub_rec.get("alt_items") or [])[:2])

        arch_up = str(comp.get("archetype") or "").upper()
        ap_bis_markers = {"Jeweled Gauntlet", "Archangel's Staff", "Rabadon's Deathcap", "Blue Buff", "Morellonomicon", "Nashor's Tooth", "Void Staff"}
        ad_bis_markers = {"Infinity Edge", "Last Whisper", "Deathblade", "Guinsoo's Rageblade", "Kraken's Fury", "Red Buff"}
        is_ap_comp = ("AP" in arch_up and "AD" not in arch_up) or bool(set(carry_bis) & ap_bis_markers)
        is_ad_comp = ("AD" in arch_up) or bool(set(carry_bis) & ad_bis_markers)
        mc_rng = int((self.resolve_champion(en_name=mc_name) or {}).get("range") or 4)
        sc_rng = int((self.resolve_champion(en_name=sc_name) or {}).get("range") or 4)
        has_melee_carry = (mc_rng <= 2) or (sc_rng <= 2)

        ap_caster_pool = {
            "Adaptive Helm", "Spear of Shojin", "Blue Buff", "Jeweled Gauntlet", "Rabadon's Deathcap",
            "Archangel's Staff", "Nashor's Tooth", "Morellonomicon", "Void Staff", "Hextech Gunblade",
            "Crownguard", "Statikk Shiv", "Manazane", "Blighting Jewel", "Dawncore", "Zhonya's Paradox",
            "Lich Bane", "Luden's Tempest", "Horizon Focus", "Seeker's Armguard", "Eternal Pact",
        }
        ad_carry_pool = {
            "Infinity Edge", "Last Whisper", "Giant Slayer", "Guinsoo's Rageblade", "Red Buff",
            "Deathblade", "Kraken's Fury", "Striker's Flail", "Spear of Shojin", "Fishbones",
            "Flickerblades", "Sniper's Focus", "Gold Collector", "Gambler's Blade", "Rapid Firecannon",
            "Infinity Force", "Wit's End", "Cappa Juice",
        }
        tank_pool = {
            "Warmog's Armor", "Bramble Vest", "Dragon's Claw", "Gargoyle Stoneplate", "Steadfast Heart",
            "Protector's Vow", "Spirit Visage", "Sunfire Cape", "Evenshroud", "Ionic Spark",
            "Aegis of Dawn", "Aegis of Dusk", "Mogul's Mail", "The Indomitable", "Lightshield Crest",
            "Hullcrusher", "Forbidden Idol", "Talisman of Ascension", "Void Gauntlet",
            "Randuin's Omen", "Zz'Rot Portal", "Chalice of Power", "Zeke's Herald",
        }
        melee_fighter_pool = {
            "Bloodthirster", "Titan's Resolve", "Sterak's Gage", "Edge of Night", "Hand of Justice",
            "Quicksilver", "Death's Defiance", "Silvermere Dawn", "Mittens", "Hellfire Hatchet",
            "Titanic Hydra",
        }

        held_open = [str(x) for x in (state.get("items") or state.get("components") or []) if x]
        base_craft = (self.recommend_item_craft(held_open, dict(state, comp_id=comp["id"])) or {}).get("recommended_craft") if len(held_open) >= 2 else None
        base_craft_sc = float(base_craft.get("score") or 0.0) if base_craft else 0.0

        st_num_anv, _ = parse_stage(state.get("stage"), state.get("level"))
        hp_anv = state.get("hp")
        owned_anv = self._normalize_owned_counts(state)
        need_td_akali_unlock = (
            comp["id"] == "true_damage_akali_yasuo"
            and owned_anv.get("Akali", 0) == 0
            and (hp_anv is None or int(hp_anv) >= 30)
        )
        stack_bling_ok = need_td_akali_unlock or ((st_num_anv <= 4) and (hp_anv is None or int(hp_anv) >= 58))
        eq_all_anv: List[str] = [str(x).lower() for x in held_open]
        mc_eq_anv: List[str] = []
        mt_eq_anv: List[str] = []
        sc_eq_anv: List[str] = []
        any_4c_carry_hungry_anv = False
        for u_grp_a in (state.get("board_units") or [], state.get("bench_units") or []):
            for u_a in u_grp_a:
                if isinstance(u_a, dict):
                    u_its_a = [str(it).lower() for it in (u_a.get("items") or []) if it]
                    eq_all_anv.extend(u_its_a)
                    un_a = str(u_a.get("en_name") or "")
                    if un_a == mc_name:
                        mc_eq_anv.extend(u_its_a)
                    elif un_a == mt_name:
                        mt_eq_anv.extend(u_its_a)
                    elif un_a == sc_name:
                        sc_eq_anv.extend(u_its_a)
                    rec_a = self.resolve_champion(en_name=un_a) or {}
                    if int(rec_a.get("cost") or 0) >= 4 and "Tank" not in str(rec_a.get("role") or "") and len(u_its_a) < 3:
                        any_4c_carry_hungry_anv = True
        mc_full_anv = len(mc_eq_anv) >= 3
        mt_full_anv = len(mt_eq_anv) >= 3
        sc_full_anv = len(sc_eq_anv) >= 3
        _tank_pool_low_anv = {t.lower() for t in tank_pool} | {t.lower() for t in tank_bis}
        _dmg_pool_low_anv = {t.lower() for t in (ap_caster_pool | ad_carry_pool | melee_fighter_pool)}
        n_tank_items_anv = 0
        n_dmg_items_anv = 0
        for u_b_a in (state.get("board_units") or []):
            if not isinstance(u_b_a, dict):
                continue
            for it_b_a in (u_b_a.get("items") or []):
                it_l_a = str(it_b_a or "").strip().lower()
                if it_l_a.startswith("radiant "):
                    it_l_a = it_l_a[8:].strip()
                if it_l_a in _tank_pool_low_anv:
                    n_tank_items_anv += 1
                elif it_l_a in _dmg_pool_low_anv:
                    n_dmg_items_anv += 1
        anv_has_antiheal = any(any(k in e for k in ("sunfire", "morello", "red buff")) for e in eq_all_anv)
        anv_has_shred = any(any(k in e for k in ("ionic spark", "void staff", "statikk")) for e in eq_all_anv)
        anv_has_sunder = any(any(k in e for k in ("last whisper", "evenshroud")) for e in eq_all_anv)

        candidates: List[Dict[str, Any]] = []
        for idx, raw_name in enumerate(choices):
            name_str = str(raw_name or "").strip()
            name_low_anv = name_str.lower()
            canon_comp = self.component_aliases.get(_norm(name_str), name_str)
            item_rec = self.item_by_norm.get(_norm(name_str)) or self.item_by_norm.get(_norm(canon_comp))
            en = (item_rec.get("en_name") if item_rec else canon_comp) or name_str
            base_en = (
                en[8:].strip()
                if en.lower().startswith("radiant ")
                else ("Crownguard" if en == "Prismatic Crownguard" else en)
            )

            sc = 40.0
            reason = "default"
            if "keep on rising" in name_low_anv or "tiếp tục vươn lên" in name_low_anv:
                sc = 92.0 if stack_bling_ok else 52.0
                reason = "bling_stack_healthy" if stack_bling_ok else "bling_too_risky_to_greed"
                candidates.append({"slot_index": idx, "matched_name": en, "score": sc, "reason": reason})
                continue
            if "convert bling" in name_low_anv or "chuyển hóa hào nhoáng" in name_low_anv:
                sc = 60.0 if stack_bling_ok else 96.0
                reason = "bling_early_small_cashout" if stack_bling_ok else "bling_cashout_now"
                candidates.append({"slot_index": idx, "matched_name": en, "score": sc, "reason": reason})
                continue
            if "scroll of heavenly prayer" in name_low_anv or "heavenlyprayer" in str((item_rec or {}).get("apiName") or "").lower():
                sc = 96.5
                reason = "gufeng_heavenly_prayer_scroll"
                candidates.append({"slot_index": idx, "matched_name": en, "score": sc, "reason": reason})
                continue
            if "scroll of the beast" in name_low_anv or "heavenscale19_dangerousitem" in str((item_rec or {}).get("apiName") or "").lower():
                sc = 15.0
                reason = "gufeng_beast_scroll_instant_death_risk"
                candidates.append({"slot_index": idx, "matched_name": en, "score": sc, "reason": reason})
                continue
            is_radiant_ver = en.lower().startswith("radiant ") or en == "Prismatic Crownguard"
            base_low_chk = base_en.lower()
            if any(k in base_low_chk for k in ("tactician's crown", "tactician's cape", "tactician's shield")):
                sc = 104.0
                reason = "tactician_team_size"
            elif base_low_chk in ("spatula", "frying pan"):
                sc = 91.0 if (core_trait_targets and max(core_trait_targets.values()) >= 5) else 86.0
                reason = "spatula_pan_emblem_craft"
            elif base_low_chk.endswith(" emblem"):
                emb_trait_raw = base_low_chk[:-7].strip()
                emb_trait = _norm(emb_trait_raw).replace(" ", "")
                if emb_trait and emb_trait == prim_trait_low:
                    sc = 99.0
                    reason = f"primary_trait_emblem[{emb_trait_raw}]"
                elif emb_trait in core_trait_targets:
                    sc = 88.5
                    reason = f"core_trait_emblem[{emb_trait_raw}]"
                else:
                    sc = 34.0
                    reason = f"off_comp_emblem[{emb_trait_raw}]"
            elif base_en in carry_bis:
                sc = max(91.5, 100.0 - carry_bis.index(base_en) * 2.0)
                reason = "carry_bis"
            elif base_en in mc_ub:
                sc = 94.5
                reason = "main_carry_unit_bis"
            elif base_en in tank_bis:
                sc = max(87.5, 93.0 - tank_bis.index(base_en) * 1.5)
                reason = "tank_bis"
            elif base_en in sec_bis:
                sc = max(86.5, 90.0 - sec_bis.index(base_en) * 1.5)
                reason = "secondary_bis"
            elif base_en in mt_ub:
                sc = 89.5
                reason = "main_tank_unit_bis"
            elif base_en in sc_ub:
                sc = 87.5
                reason = "sec_carry_unit_bis"
            elif en in pref_components:
                sc = 84.0 - pref_components.index(en) * 3.5
                reason = "preferred_component"
            elif item_rec and item_rec.get("category") == "component":
                sc = 62.0
                reason = "generic_component"
            elif base_en in melee_fighter_pool and has_melee_carry:
                sc = 91.0 if base_en in ("Death's Defiance", "Silvermere Dawn", "Infinity Force") else 86.5
                reason = "melee_carry_archetype_fit"
            elif base_en in ap_caster_pool and is_ap_comp:
                sc = 90.5 if base_en in ("Dawncore", "Manazane", "Blighting Jewel", "Zhonya's Paradox") else 86.0
                reason = "ap_carry_archetype_fit"
            elif base_en in ad_carry_pool and is_ad_comp:
                sc = 90.5 if base_en in ("Flickerblades", "Fishbones", "Sniper's Focus", "Infinity Force") else 86.0
                reason = "ad_carry_archetype_fit"
            elif base_en in tank_pool:
                t_art_bon = 4.0 if base_en in ("Mogul's Mail", "Lightshield Crest", "Aegis of Dawn", "Aegis of Dusk", "Void Gauntlet") else 0.0
                sc = 84.5 + t_art_bon + (1.5 if (base_en == "Ionic Spark" and is_ap_comp) or (base_en == "Evenshroud" and is_ad_comp) else 0.0)
                reason = "frontline_tank_fit"
            elif "thief's gloves" in base_en.lower() or "lucky item chest" in base_en.lower():
                sc = 80.0
                reason = "flex_gloves_value"
            # Bounded MetaTFT Set 19 item strength tie-breaker ([-3.0, +4.5] when high sample >= 2000)
            mt_ist = self.item_stats.get(en) or self.item_stats.get(base_en) or self.item_stats_norm.get(_norm(base_en))
            if isinstance(mt_ist, dict) and int(mt_ist.get("count") or 0) >= 2000 and "off_comp_emblem" not in reason:
                sc += max(-3.0, min(4.5, (4.50 - float(mt_ist.get("avg_placement") or 4.5)) * 10.0))
            elif base_en in ("Giant Slayer", "Guinsoo's Rageblade", "Red Buff", "Spear of Shojin", "Hextech Gunblade"):
                sc = 76.0
                reason = "flex_carry_item"
            elif base_en in melee_fighter_pool and not has_melee_carry:
                sc = 58.0
                reason = "off_role_melee_item"
            elif base_en in ap_caster_pool or base_en in ad_carry_pool:
                sc = 56.0
                reason = "off_archetype_carry_item"
            elif item_rec:
                sc = 68.0
                reason = "generic_completed_item"

            if is_radiant_ver and sc >= 75.0:
                sc += 5.5
                reason += "_radiant"

            # R&D #186: Counter-Itemization bonus on Anvil/Armory choices (Stage 4+) against Lobby Boss
            if st_num_anv >= 4 and "off_comp_emblem" not in reason:
                bp_anv = self._extract_boss_profile(state)
                b_dt_a = str(bp_anv.get("dmg_type") or "mixed")
                bl_a = base_en.lower()
                if b_dt_a == "magic":
                    if "dragon's claw" in bl_a or "aegis of dusk" in bl_a:
                        sc += 10.0
                        reason += "_counter_boss_ap"
                    elif "bramble vest" in bl_a:
                        sc -= 4.0
                elif b_dt_a == "physical":
                    if "bramble vest" in bl_a or "aegis of dawn" in bl_a:
                        sc += 9.5
                        reason += "_counter_boss_ad"
                    elif "dragon's claw" in bl_a:
                        sc -= 4.0
                if bp_anv.get("heavy_tank") and any(k in bl_a for k in ("giant slayer", "guardbreaker", "striker's flail", "blighting jewel")):
                    sc += 6.5
                    reason += "_counter_boss_tank"

            # Role-saturation shift: once main_carry (3/3) or main_tank (3/3) is full, prioritize hungry secondary carry / frontline!
            if mc_full_anv and reason in ("carry_bis", "main_carry_unit_bis") and base_en not in sec_bis and base_en not in sc_ub:
                sc -= 16.0
                reason += "_mc_full_shift"
            elif mt_full_anv and (not (mc_full_anv and sc_full_anv) or any_4c_carry_hungry_anv) and reason in ("tank_bis", "main_tank_unit_bis", "frontline_tank_fit"):
                sc -= 13.0
                reason += "_mt_full_shift"

            # Dynamic completion check: if picking this component pairs with an open held component to craft a BiS item immediately, boost it!
            is_comp_choice = bool((item_rec and item_rec.get("category") == "component") or en in self.component_aliases.values())
            if is_comp_choice and held_open:
                sim_craft = (self.recommend_item_craft(held_open + [en], dict(state, comp_id=comp["id"])) or {}).get("recommended_craft")
                if sim_craft and float(sim_craft.get("score") or 0.0) > max(68.0, base_craft_sc + 1.0):
                    csc = float(sim_craft["score"])
                    cname = sim_craft.get("item_en_name", "")
                    # R&D #198C: Never let Thief's Gloves (cannot equip on 1-2 item main_carry!) hijack
                    # Component Anvil completion priority while main_carry still has < 3 items!
                    if "thief's gloves" in cname.lower() and not mc_full_anv:
                        pass
                    elif csc >= 85.0:
                        boost_sc = 96.0 + min(3.8, (csc - 85.0) * 0.25)
                        if boost_sc > sc:
                            sc = boost_sc
                            reason = f"completes_bis[{cname}]"
                    elif csc >= 72.0:
                        boost_sc = 89.0 + min(4.0, (csc - 72.0) * 0.3)
                        if boost_sc > sc:
                            sc = boost_sc
                            reason = f"completes_item[{cname}]"

            # Penalize duplicate non-stacking team utility or duplicate mana/crit item already equipped on main_carry
            if not is_comp_choice:
                base_low_a = base_en.lower()
                if (
                    (anv_has_antiheal and any(k in base_low_a for k in ("sunfire", "morello", "red buff")))
                    or (anv_has_shred and any(k in base_low_a for k in ("ionic spark", "void staff", "statikk")))
                    or (anv_has_sunder and any(k in base_low_a for k in ("last whisper", "evenshroud")))
                ):
                    sc -= 22.0
                    reason += "_dup_utility"
                elif any(k in base_low_a for k in ("spear of shojin", "guinsoo's rageblade", "blue buff", "adaptive helm", "infinity edge", "jeweled gauntlet")) and any(
                    base_low_a in m_it for m_it in mc_eq_anv
                ):
                    sc -= 16.0
                    reason += "_mc_already_holds"
                # R&D #205B: Prioritize 1st Anti-Heal in Stage 4+ when team has none, and avoid picking a 3rd copy
                # of the exact same damage item already equipped 2x on board (fixes #85 6-1: 3rd Giant Slayer over 1st Red Buff!).
                if (
                    st_num_anv >= 4
                    and not anv_has_antiheal
                    and any(k in base_low_a for k in ("red buff", "morellonomicon", "sunfire cape"))
                    and "_dup_utility" not in reason
                    and "off_comp_emblem" not in reason
                ):
                    sc += 11.0
                    reason += "_first_antiheal"
                if base_low_a in _dmg_pool_low_anv and sum(1 for e_it in eq_all_anv if base_low_a in e_it) >= 2:
                    sc -= 14.0
                    reason += "_already_2x_equipped"

            # R&D #200: Frontline Tank Starvation Guard — in Stage 3+, if frontline has 0 tank items while
            # carries already hold >= 2 damage items (e.g. #83 4-3: 4 dmg items, 0 tank items -> picked IE over Spirit Visage!),
            # strongly prioritize a real non-duplicate tank item so frontline doesn't evaporate in 3 seconds!
            if (
                not is_comp_choice
                and st_num_anv >= 3
                and "_dup_utility" not in reason
                and any(k in reason for k in ("tank_bis", "main_tank_unit_bis", "frontline_tank_fit"))
            ):
                if len(mt_eq_anv) == 0 and n_tank_items_anv == 0 and n_dmg_items_anv >= 2:
                    sc += 10.0
                    reason += "_frontline_starved"
                elif st_num_anv >= 4 and len(mt_eq_anv) <= 1 and n_tank_items_anv <= 1 and n_dmg_items_anv >= 4:
                    sc += 5.5
                    reason += "_need_tank_balance"

            # In-Distribution MetaTFT Proven Item-Build Bonus (13,109 real builds, count >= 80, zero OOD hallucination!)
            if (
                not is_comp_choice
                and self.all_data_advisor is not None
                and getattr(self.all_data_advisor, "item_ready", False)
            ):
                best_eff_it: Optional[float] = None
                for tgt_nm_a, tgt_full_a in (
                    (mc_name, mc_full_anv),
                    (sc_name, sc_full_anv),
                    (mt_name, mt_full_anv),
                ):
                    if not tgt_nm_a or tgt_full_a:
                        continue
                    eff_v = self.all_data_advisor.get_proven_item_eff(tgt_nm_a, base_en)
                    if eff_v is not None and (best_eff_it is None or eff_v < best_eff_it):
                        best_eff_it = eff_v
                if best_eff_it is not None:
                    it_bon = max(-6.0, min(10.0, -best_eff_it * 14.0))
                    sc += it_bon
                    reason += f"_meta_it({best_eff_it:+.2f})"

            # R&D #153 MetaTFT `first_carousel.json` Per-Comp Carousel & Anvil Item/Component Bonus
            # Applies cleanly to BOTH carousel picks (`smart_autoplay.py:5991`) and early component/completed anvils!
            if (
                "off_comp_emblem" not in reason
                and self.all_data_advisor is not None
                and getattr(self.all_data_advisor, "priors_ready", False)
            ):
                fc_bon, fc_rec = self.all_data_advisor.get_carousel_item_bonus(comp["id"], base_en)
                if fc_rec is None and en != base_en:
                    fc_bon, fc_rec = self.all_data_advisor.get_carousel_item_bonus(comp["id"], en)
                if fc_rec is not None and abs(fc_bon) >= 0.25:
                    # Slightly stronger weight on early carousel/component picks (Stage 1-3), gentler late-game
                    fc_scale = 1.0 if st_num_anv <= 3 else 0.65
                    adj_fc = round(fc_bon * fc_scale, 2)
                    sc += adj_fc
                    reason += f"_fc_meta({adj_fc:+.1f})"

            candidates.append({"slot_index": idx, "matched_name": en, "score": round(sc, 2), "reason": reason})

        best = max(candidates, key=lambda c: (c["score"], -c["slot_index"]))
        return {
            "slot_index": best["slot_index"],
            "matched_name": best["matched_name"],
            "score": best["score"],
            "comp_id": comp["id"],
            "reason": f"Anvil picked [{best['slot_index']}] {best['matched_name']} ({best['reason']}, score={best['score']})",
            "candidates": candidates,
        }


if __name__ == "__main__":
    brain = TFTBrain()
    sample = brain.plan_shop_actions(
        {
            "stage": "2-1",
            "gold": 10,
            "level": 3,
            "xp_needed": 4,
            "hp": 100,
            "shop": [
                {"slot": 0, "en_name": "Zoe", "cost": 1, "bought": False},
                {"slot": 1, "en_name": "Taric", "cost": 1, "bought": False},
                {"slot": 2, "en_name": "Kennen", "cost": 1, "bought": False},
                {"slot": 3, "en_name": "Kobuko", "cost": 1, "bought": False},
                {"slot": 4, "en_name": "Lillia", "cost": 1, "bought": False},
            ],
            "active_traits": [{"name": "Beach Pop", "count": 2, "target": 3}],
            "owned_counts": {"Zoe": 1, "Taric": 1},
            "bench_full": False,
            "enemy_scout": {"enemy_side": "left"},
        }
    )
    print(json.dumps(sample, indent=2))
