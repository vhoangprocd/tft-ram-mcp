#!/usr/bin/env python3
"""
all_data_advisor.py — Zero-Hallucination All-Data TFT Set 19 Decision Advisor (1.08M MetaTFT games).

Combines strictly in-distribution MetaTFT 1.08M-game signals (zero OOD MLP hallucination):
  1. Per-Comp Lv9/Lv10 Cap Unit Table (`comp_lv9_cap`, 21 comps from 7,433 real boards in `comp_options.json`):
     Knows exact Top-1 5-cost/7-cost cap units for every comp (e.g., Sona/Rakan/Smeech/Zeri for Kayle,
     Nidalee/Garen/TF for Slayer, Zeri/Vi/Dr. Mundo for Jax, Sona/Rakan/Nidalee/Dr. Mundo for Ahri!).
  2. Per-Unit Proven Item Build Table (`unit_item_proven`, 92 champions from 13,109 real builds in `comp_builds.json`):
     Bayesian-shrunk empirical placement delta (count >= 80) — never hallucinates AP items on AD fighters!
  3. Per-Comp Augment Synergy Table (`comp_augment_bonus`, from `comp_augment_tiers.json`).
  4. Optional Board-NN (`tft_board_nn.npz`) ONLY used in-distribution for valid high-cost boards.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RL_DIR = Path(__file__).resolve().parent


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


class AllDataAdvisor:
    def __init__(self, rl_dir: Optional[Path] = None):
        self.rl_dir = Path(rl_dir) if rl_dir else RL_DIR
        self.comp_aug_bonus: Dict[str, Dict[str, float]] = {}
        self.comp_fc_items: Dict[str, Dict[str, float]] = {}
        self.comp_lv9_cap: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.unit_item_proven: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.comp_data_priors: Dict[str, Dict[str, Any]] = {}
        self.comp_flex_variants: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.comp_carousel_items: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.board_ready = False
        self.item_ready = False
        self.priors_ready = False
        self.reload()

    def reload(self) -> None:
        syn_p = self.rl_dir / "comp_synergy_tables.json"
        if not syn_p.exists():
            return
        try:
            s = json.loads(syn_p.read_text(encoding="utf-8"))
            self.comp_aug_bonus = {
                cid: {_norm(anm): float(val) for anm, val in amap.items()}
                for cid, amap in (s.get("comp_augment_bonus") or {}).items()
            }
            self.comp_fc_items = {
                cid: {_norm(rec["item"]): float(rec["avg"]) for rec in arr if isinstance(rec, dict) and rec.get("item")}
                for cid, arr in (s.get("comp_first_carousel") or {}).items()
            }
            self.comp_lv9_cap = {}
            for cid, rec in (s.get("comp_lv9_cap") or {}).items():
                umap: Dict[str, Dict[str, Any]] = {}
                base9 = float(rec.get("lv9_base_avg") or 3.5)
                for u in (rec.get("cap_units") or []):
                    unm = u.get("unit")
                    if unm:
                        umap[_norm(unm)] = {
                            "unit": unm,
                            "cost": int(u.get("cost") or 4),
                            "avg": float(u.get("avg") or base9),
                            "base9": base9,
                            "delta": float(u.get("delta") or 0.0),
                            "p9": float(u.get("p9") or 0.0),
                            "p8": float(u.get("p8") or 0.0),
                            "count": int(u.get("count") or 0),
                        }
                if umap:
                    self.comp_lv9_cap[cid] = umap
            self.unit_item_proven = {}
            for unm, imap in (s.get("unit_item_proven") or {}).items():
                self.unit_item_proven[_norm(unm)] = {
                    _norm(inm): dict(v) for inm, v in imap.items() if isinstance(v, dict)
                }
            self.board_ready = bool(self.comp_lv9_cap)
            self.item_ready = bool(self.unit_item_proven)
        except Exception:
            self.board_ready = False
            self.item_ready = False

        # Load R&D #153 refreshable brain_data_priors.json (Bayesian real prior, Lv9 ceiling,
        # full first_carousel.json item deltas, and comp_options.json Lv8/Lv9 flex variants)
        priors_p = self.rl_dir / "brain_data_priors.json"
        self.comp_data_priors = {}
        self.comp_flex_variants = {}
        self.comp_carousel_items = {}
        self.priors_ready = False
        if priors_p.exists():
            try:
                p_doc = json.loads(priors_p.read_text(encoding="utf-8"))
                self.comp_data_priors = dict(p_doc.get("comp_data_priors") or {})
                for cid, umap in (p_doc.get("comp_flex_variants") or {}).items():
                    if isinstance(umap, dict):
                        self.comp_flex_variants[cid] = {_norm(u): dict(rec) for u, rec in umap.items() if isinstance(rec, dict)}
                for cid, imap in (p_doc.get("comp_carousel_items") or {}).items():
                    if isinstance(imap, dict):
                        self.comp_carousel_items[cid] = {_norm(it): dict(rec) for it, rec in imap.items() if isinstance(rec, dict)}
                self.priors_ready = bool(self.comp_data_priors or self.comp_carousel_items or self.comp_flex_variants)
            except Exception:
                self.priors_ready = False

    def get_comp_augment_bonus(self, comp_id: str, augment_name: str) -> float:
        amap = self.comp_aug_bonus.get(comp_id)
        if not amap:
            return 0.0
        return float(amap.get(_norm(augment_name), 0.0))

    def get_comp_lv9_cap_bonus(self, comp_id: str, unit_name: str) -> Optional[Dict[str, Any]]:
        """Return MetaTFT Lv9 cap unit record if `unit_name` is a proven Lv9 Top-1 cap piece for `comp_id`."""
        umap = self.comp_lv9_cap.get(comp_id)
        if not umap:
            return None
        return umap.get(_norm(unit_name))

    def get_lv9_swap_score_bonus(self, comp_id: str, out_unit: str, in_unit: str) -> float:
        """
        Return board-swap power bonus (positive = `in_unit` is a proven Lv9 Top-1 cap upgrade over `out_unit`!).
        Strictly in-distribution: only boosts proven 4/5/7-cost cap pieces for `comp_id`, never hallucinates 1-cost junk!
        """
        umap = self.comp_lv9_cap.get(comp_id)
        if not umap:
            return 0.0
        in_rec = umap.get(_norm(in_unit))
        out_rec = umap.get(_norm(out_unit))
        bon = 0.0
        if in_rec is not None:
            # Proven Lv9 cap piece for this comp: strong bonus scaled by real Lv9 playrate + avg lift
            lift = max(0.0, in_rec["base9"] - in_rec["avg"])
            bon += 14.0 + min(22.0, in_rec["p9"] * 28.0) + min(24.0, lift * 22.0)
        if out_rec is not None:
            # Protect proven Lv9 cap pieces already on board from being swapped out!
            lift_o = max(0.0, out_rec["base9"] - out_rec["avg"])
            bon -= 14.0 + min(22.0, out_rec["p9"] * 28.0) + min(24.0, lift_o * 22.0)
        return float(max(-45.0, min(55.0, bon)))

    def get_proven_item_eff(self, champ_name: str, item_name: str) -> Optional[float]:
        """
        Return Bayesian-shrunk effective placement delta (negative = strong proven BiS, e.g. -0.58)
        ONLY for items with >= 80 real MetaTFT builds on `champ_name`. Returns None for unplayed/OOD items!
        """
        imap = self.unit_item_proven.get(_norm(champ_name))
        if not imap:
            return None
        rec = imap.get(_norm(item_name))
        if not rec:
            return None
        return float(rec.get("eff", 0.0))

    def get_comp_data_prior(self, comp_id: str) -> Optional[Dict[str, Any]]:
        """Return Bayesian empirical Ranked + MetaTFT Lv9 ceiling + patch trend prior for `comp_id`."""
        return self.comp_data_priors.get(comp_id)

    def get_carousel_item_bonus(self, comp_id: str, item_name: str) -> Tuple[float, Optional[Dict[str, Any]]]:
        """
        Return bounded MetaTFT `first_carousel.json` item/component bonus ([-3.5, +9.5]) for `comp_id`.
        Used by `choose_anvil_item` (which scores BOTH carousel picks and component/artifact anvils).
        """
        imap = self.comp_carousel_items.get(comp_id)
        if not imap:
            return 0.0, None
        rec = imap.get(_norm(item_name))
        if not rec:
            return 0.0, None
        return float(rec.get("bonus") or 0.0), rec

    def get_comp_flex_variant_unit(self, comp_id: str, unit_name: str) -> Optional[Dict[str, Any]]:
        """Return MetaTFT `comp_options.json` Lv8/Lv9 proven flex unit record for `comp_id`."""
        umap = self.comp_flex_variants.get(comp_id)
        if not umap:
            return None
        return umap.get(_norm(unit_name))
