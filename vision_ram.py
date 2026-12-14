#!/usr/bin/env python3
"""
100% RAM-only screen vision & OCR parser for TFT Mobile VN
(`com.riotgames.league.teamfighttacticsvn`, 2340x1080 landscape, English UI).

Strict invariants:
- NEVER writes any PNG/BMP/JPG/image file to the Android device or host disk.
- Captures raw RGBA via `adb -s <serial> exec-out screencap` with
  `stdin=subprocess.DEVNULL` and explicit timeout.
- Keeps all frames and crops strictly in memory (`bytes`, `PIL.Image`, `io.BytesIO`)
  piped directly to `/usr/bin/tesseract stdin stdout`.
- Fuzzy-matches OCR results against Set 19 data (`champions_clean.json`,
  `traits_clean.json`, `augments_clean.json`).
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import struct
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

DEFAULT_SERIAL = os.environ.get("TFT_ADB_SERIAL", "")
EXPECTED_W = 2340
EXPECTED_H = 1080
TESSERACT_BIN = "/usr/bin/tesseract"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UI_COORDS_PATH = (BASE_DIR / "config" / "ui_coordinates.json") if (BASE_DIR / "config" / "ui_coordinates.json").exists() else (BASE_DIR / "ui_coordinates.json")

# Avoid OpenMP thread oversubscription when running parallel crop OCR.
_TESS_ENV = dict(os.environ, OMP_THREAD_LIMIT="1")

# Calibrated 2340x1080 crop boxes (x1, y1, x2, y2) — live-verified on Set 19!
OCR_CROPS: dict[str, Any] = {
    "stage": (850, 0, 1080, 52),
    "timer": (1340, 0, 1585, 52),
    "gold": (2210, 942, 2296, 996),
    "level": (268, 996, 318, 1038),
    "level_fallback": (110, 810, 460, 1055),
    "xp_text": (150, 832, 260, 872),
    "shop_name_bars": [
        (795, 348, 1030, 392),
        (1103, 348, 1338, 392),
        (1411, 348, 1646, 392),
        (1719, 348, 1954, 392),
        (2027, 348, 2262, 392),
    ],
    "shop_card_portraits": [
        (805, 165, 1065, 342),
        (1113, 165, 1373, 342),
        (1421, 165, 1681, 342),
        (1729, 165, 1989, 342),
        (2037, 165, 2297, 342),
    ],
    "active_traits": (180, 140, 390, 620),
    "scoreboard": (2080, 135, 2335, 770),
    "augment_cards": [
        (560, 480, 960, 700),
        (1060, 480, 1460, 700),
        (1560, 480, 1960, 700),
    ],
    "lobby_top_left_header": (150, 20, 650, 110),
    "lobby_bottom_right_button": (1720, 820, 2240, 1000),
    "dialog_center_box": (720, 340, 1620, 740),
    "match_found_accept_box": (960, 740, 1380, 860),
}

SCOREBOARD_YS = [175, 255, 335, 415, 495, 575, 655, 735]

# Fallback button coordinates calibrated for 2340x1080 landscape.
DEFAULT_BUTTONS = {
    "ok": [1170, 600],
    "accept": [1170, 795],
    "start": [1985, 875],
    "play": [1960, 920],
    "normal_mode": [950, 380],
    "exit_now": [1170, 678],
    "continue": [1170, 930],
    "play_again": [1985, 875],
}

# Known player-name hints for self-row identification on scoreboard.
SELF_NAME_HINTS = ("peachy", "knifepup", "doughcat")

# Shared thread pool for fast parallel Tesseract calls.
_OCR_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tft_ocr")


# ---------------------------------------------------------------------------
# Set 19 Reference Catalog & Fuzzy Matching
# ---------------------------------------------------------------------------

def _strip_accents(text: str) -> str:
    folded = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", folded) if not unicodedata.combining(ch))


def _norm_alnum(text: str, keep_digits: bool = False) -> str:
    pattern = r"[^a-z0-9]" if keep_digits else r"[^a-z]"
    return re.sub(pattern, "", _strip_accents(text).lower())


def _norm_words(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9'&+\-\s]", " ", _strip_accents(text))
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _ocr_digit_to_letter(text: str) -> str:
    return (
        text.replace("0", "o")
        .replace("1", "i")
        .replace("5", "s")
        .replace("|", "l")
    )


def _edit_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Combine difflib ratio with Levenshtein ratio for robust short-word matching.
    seq_r = difflib.SequenceMatcher(None, a, b).ratio()
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    lev_r = 1.0 - (prev[lb] / max(la, lb))
    return 0.5 * (seq_r + lev_r)


class Set19Catalog:
    """In-memory index of Set 19 champions, traits, and augments."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.champions: list[dict[str, Any]] = []
        self.champ_by_key: dict[str, dict[str, Any]] = {}
        self.by_api: dict[str, dict[str, Any]] = {}
        self.champ_word_tokens: dict[str, dict[str, Any]] = {}

        self.traits: list[dict[str, Any]] = []
        self.trait_by_key: dict[str, dict[str, Any]] = {}

        self.augments: list[dict[str, Any]] = []
        self.augment_by_key: dict[str, dict[str, Any]] = {}

        self.items: list[dict[str, Any]] = []
        self.item_by_key: dict[str, dict[str, Any]] = {}

        self._load()

    def _load(self) -> None:
        # 1) Champions
        champs_path = self.data_dir / "champions_clean.json"
        if champs_path.exists():
            raw_champs = json.loads(champs_path.read_text(encoding="utf-8"))
            dedup: dict[str, dict[str, Any]] = {}
            for item in raw_champs:
                en = (item.get("en_name") or "").strip()
                cost = item.get("cost") or 0
                traits = item.get("traits") or []
                api = item.get("apiName") or ""
                if not en or cost < 1 or not traits:
                    continue
                key = _norm_alnum(en)
                if not key:
                    continue
                entry = {
                    "en_name": en,
                    "apiName": api,
                    "cost": int(cost),
                    "traits": list(traits),
                    "key": key,
                    "norm": _norm_words(en),
                }
                # Prefer primary DA_* Set 19 definitions over transform copies.
                existing = dedup.get(key)
                if existing is None or (
                    api.startswith("DA_") and not existing["apiName"].startswith("DA_")
                ):
                    dedup[key] = entry
            self.champions = sorted(dedup.values(), key=lambda c: c["en_name"])
            for c in self.champions:
                self.champ_by_key[c["key"]] = c
                if c["apiName"]:
                    self.by_api[c["apiName"]] = c
                # Unique distinctive word tokens for multi-word champions
                # (e.g. "mundo" -> Dr. Mundo, "nunu" -> Nunu & Willump).
                parts = [p for p in re.split(r"[^a-z]+", c["en_name"].lower()) if len(p) >= 4]
                if len(parts) >= 2:
                    for tok in parts:
                        if tok not in self.champ_word_tokens:
                            self.champ_word_tokens[tok] = c

        # 2) Traits
        traits_path = self.data_dir / "traits_clean.json"
        if traits_path.exists():
            raw_traits = json.loads(traits_path.read_text(encoding="utf-8"))
            seen_t: set[str] = set()
            for item in raw_traits:
                en = (item.get("en_name") or "").strip()
                if not en:
                    continue
                key = _norm_alnum(en, keep_digits=True)
                if not key or key in seen_t:
                    continue
                seen_t.add(key)
                bps = sorted(
                    {
                        int(e["minUnits"])
                        for e in (item.get("effects") or [])
                        if isinstance(e.get("minUnits"), (int, float)) and e["minUnits"] > 0
                    }
                )
                entry = {
                    "en_name": en,
                    "apiName": item.get("apiName") or "",
                    "breakpoints": bps,
                    "key": key,
                    "norm": _norm_words(en),
                }
                self.traits.append(entry)
                self.trait_by_key[key] = entry
                vi_t = _norm_alnum((item.get("name") or "").strip(), keep_digits=True)
                if vi_t and vi_t not in self.trait_by_key:
                    self.trait_by_key[vi_t] = entry

        # 3) Augments
        augs_path = self.data_dir / "augments_clean.json"
        if augs_path.exists():
            raw_augs = json.loads(augs_path.read_text(encoding="utf-8"))
            seen_a: set[str] = set()
            for item in raw_augs:
                en = (item.get("en_name") or "").strip()
                if not en:
                    continue
                # Preserve trailing '+' markers in the deduplication key.
                plus_suffix = "+" * (len(en) - len(en.rstrip("+")))
                key = _norm_alnum(en, keep_digits=True) + plus_suffix
                if not key or key in seen_a:
                    continue
                seen_a.add(key)
                entry = {
                    "en_name": en,
                    "apiName": item.get("apiName") or "",
                    "rarity": item.get("rarity") or "",
                    "rounds": list(item.get("rounds") or []),
                    "key": key,
                    "norm": _norm_words(en),
                }
                self.augments.append(entry)
                self.augment_by_key[key] = entry
                vi_raw = (item.get("name") or "").strip()
                if vi_raw:
                    vi_plus = "+" * (len(vi_raw) - len(vi_raw.rstrip("+")))
                    vi_a = _norm_alnum(vi_raw, keep_digits=True) + vi_plus
                    if vi_a and vi_a not in self.augment_by_key:
                        self.augment_by_key[vi_a] = entry

        # 4) Items (for 4-card Component / Completed Item Anvils)
        items_path = self.data_dir / "items_clean.json"
        if items_path.exists():
            raw_items = json.loads(items_path.read_text(encoding="utf-8"))
            seen_i: set[str] = set()
            for item in raw_items:
                en = (item.get("en_name") or "").strip()
                if not en:
                    continue
                key = _norm_alnum(en, keep_digits=True)
                if not key or key in seen_i:
                    continue
                seen_i.add(key)
                entry = {
                    "en_name": en,
                    "apiName": item.get("apiName") or "",
                    "category": item.get("category") or "",
                    "key": key,
                }
                self.items.append(entry)
                self.item_by_key[key] = entry
                for alt_nm in (item.get("name"), item.get("apiName")):
                    alt_k = _norm_alnum((alt_nm or "").strip(), keep_digits=True)
                    if alt_k and alt_k not in self.item_by_key:
                        self.item_by_key[alt_k] = entry

    def match_champion(
        self, raw_text: str, ocr_cost: Optional[int] = None
    ) -> Optional[dict[str, Any]]:
        if not raw_text:
            return None
        # Strip leading/trailing noise and separate trailing gold cost digit if present.
        cleaned = re.sub(r"[|_~`^•©®™\[\]{}<>]", " ", raw_text).strip()
        m_cost = re.search(r"(?:^|\s)([1-7])\s*$", cleaned)
        if m_cost:
            if ocr_cost is None:
                ocr_cost = int(m_cost.group(1))
            cleaned = cleaned[: m_cost.start()].strip()
        # Strip leading stray non-letter artifacts and trailing non-alnum punctuation
        # (preserving embedded/trailing OCR digits like 'V1' or 'K5ante' after m_cost stripped standalone cost).
        cleaned = re.sub(r"^[^A-Za-z]+", "", cleaned)
        cleaned = re.sub(r"[^A-Za-z0-9'\.\s&\-]+$", "", cleaned).strip()
        if not cleaned:
            return None

        key_raw = _norm_alnum(cleaned)
        key_ocr = _norm_alnum(_ocr_digit_to_letter(cleaned))
        candidates_keys = [k for k in (key_raw, key_ocr) if k]
        if not candidates_keys:
            return None

        # 1) Exact match
        for k in candidates_keys:
            if k in self.champ_by_key:
                c = self.champ_by_key[k]
                return {
                    "en_name": c["en_name"],
                    "apiName": c["apiName"],
                    "cost": c["cost"],
                    "score": 1.0,
                }

        # Guard ultra-short strings (length <= 2) against noisy false matches.
        best_key = max(candidates_keys, key=len)
        if len(best_key) <= 2:
            if best_key in ("vi", "vl"):
                c = self.champ_by_key.get("vi")
                if c:
                    return {
                        "en_name": c["en_name"],
                        "apiName": c["apiName"],
                        "cost": c["cost"],
                        "score": 0.92,
                    }
            return None

        # 2) Multi-word token match (e.g. "Nunu" -> "Nunu & Willump")
        words = [w for w in re.split(r"[^a-z]+", _ocr_digit_to_letter(cleaned.lower())) if len(w) >= 4]
        for w_tok in words:
            if w_tok in self.champ_word_tokens:
                c = self.champ_word_tokens[w_tok]
                return {
                    "en_name": c["en_name"],
                    "apiName": c["apiName"],
                    "cost": c["cost"],
                    "score": 0.88,
                }

        # 3) Fuzzy match across all champions
        best_champ: Optional[dict[str, Any]] = None
        best_score = 0.0
        for c in self.champions:
            ck = c["key"]
            if len(ck) <= 2:
                continue  # Don't fuzzy-match random 3-char noise onto "Vi"
            s = max(_edit_similarity(k, ck) for k in candidates_keys)
            # Also check prefix containment for long multi-word names cut off by shop bar
            if len(best_key) >= 4 and ck.startswith(best_key):
                s = max(s, 0.85)
            # Small tie-breaker when cost matches
            if ocr_cost is not None and c["cost"] == ocr_cost:
                s += 0.03
            if s > best_score:
                best_score = s
                best_champ = c

        min_thresh = 0.72 if len(best_key) <= 3 else (0.62 if len(best_key) <= 5 else 0.58)
        if best_champ is not None and best_score >= min_thresh:
            return {
                "en_name": best_champ["en_name"],
                "apiName": best_champ["apiName"],
                "cost": best_champ["cost"],
                "score": round(min(1.0, best_score), 3),
            }
        return None

    def match_trait(self, raw_text: str) -> Optional[dict[str, Any]]:
        if not raw_text:
            return None
        cleaned = re.sub(r"[^A-Za-z0-9&/\-\s]", " ", raw_text).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            return None

        key = _norm_alnum(cleaned, keep_digits=True)
        if not key or len(key) < 2:
            return None

        # Common OCR aliases for punctuated Set 19 traits
        aliases = {
            "8bit": "8bit",
            "bbit": "8bit",
            "8b1t": "8bit",
            "kda": "kda",
            "k0a": "kda",
            "rb": "rb",
            "r8b": "rb",
            "r88": "rb",
            "edm": "edm",
            "emo": "emo",
        }
        mapped = aliases.get(key, key)
        if mapped in self.trait_by_key:
            t = self.trait_by_key[mapped]
            return {
                "en_name": t["en_name"],
                "apiName": t["apiName"],
                "breakpoints": t["breakpoints"],
                "score": 1.0,
            }

        # Ignore pure numbers / very short noise
        alpha_only = _norm_alnum(cleaned, keep_digits=False)
        if len(alpha_only) < 3:
            return None

        best_trait: Optional[dict[str, Any]] = None
        best_score = 0.0
        for t in self.traits:
            s = _edit_similarity(key, t["key"])
            if len(key) >= 5 and (key in t["key"] or t["key"] in key):
                s = max(s, 0.84)
            if s > best_score:
                best_score = s
                best_trait = t

        thresh = 0.74 if len(key) <= 4 else 0.62
        if best_trait is not None and best_score >= thresh:
            return {
                "en_name": best_trait["en_name"],
                "apiName": best_trait["apiName"],
                "breakpoints": best_trait["breakpoints"],
                "score": round(min(1.0, best_score), 3),
            }
        return None

    def match_augment(self, raw_text: str) -> Optional[dict[str, Any]]:
        if not raw_text:
            return None
        lines = [ln.strip() for ln in raw_text.splitlines() if len(ln.strip()) >= 3]
        if not lines:
            return None

        # Build candidate title strings from top lines (handles 1-line and 2-line titles).
        candidates: list[str] = []
        top = lines[:4]
        for i in range(len(top)):
            candidates.append(top[i])
            if i + 1 < len(top):
                candidates.append(f"{top[i]} {top[i + 1]}")
        # Also include full cleaned string if short
        joined = " ".join(top)
        if len(joined) <= 48:
            candidates.append(joined)

        best_aug: Optional[dict[str, Any]] = None
        best_score = 0.0

        for cand in candidates:
            norm_c = _norm_words(cand)
            plus_suffix = "+" * (len(norm_c) - len(norm_c.rstrip("+")))
            key_c = _norm_alnum(norm_c, keep_digits=True) + plus_suffix
            if len(key_c) < 4:
                continue

            if key_c in self.augment_by_key:
                a = self.augment_by_key[key_c]
                return {
                    "en_name": a["en_name"],
                    "apiName": a["apiName"],
                    "rarity": a["rarity"],
                    "score": 1.0,
                }

            for a in self.augments:
                s = _edit_similarity(key_c, a["key"])
                # Bonus for exact full-title containment inside noisy line
                if len(a["key"]) >= 7 and a["key"] in key_c:
                    s = max(s, 0.90)
                if s > best_score:
                    best_score = s
                    best_aug = a

        if best_aug is not None and best_score >= 0.62:
            return {
                "en_name": best_aug["en_name"],
                "apiName": best_aug["apiName"],
                "rarity": best_aug["rarity"],
                "score": round(min(1.0, best_score), 3),
            }
        return None

    def match_item(self, raw_text: str) -> Optional[dict[str, Any]]:
        if not raw_text:
            return None
        lines = [ln.strip() for ln in raw_text.splitlines() if len(ln.strip()) >= 3]
        if not lines:
            return None
        candidates: list[str] = []
        top = lines[:3]
        for i in range(len(top)):
            candidates.append(top[i])
            if i + 1 < len(top):
                candidates.append(f"{top[i]} {top[i + 1]}")
        best_it: Optional[dict[str, Any]] = None
        best_score = 0.0
        for cand in candidates:
            key_c = _norm_alnum(_norm_words(cand), keep_digits=True)
            if len(key_c) < 4:
                continue
            if key_c in self.item_by_key:
                it = self.item_by_key[key_c]
                return {"en_name": it["en_name"], "apiName": it["apiName"], "category": it["category"], "score": 1.0}
            for it in self.items:
                s = _edit_similarity(key_c, it["key"])
                if len(it["key"]) >= 7 and it["key"] in key_c:
                    s = max(s, 0.90)
                if s > best_score:
                    best_score = s
                    best_it = it
        if best_it is not None and best_score >= 0.64:
            return {
                "en_name": best_it["en_name"],
                "apiName": best_it["apiName"],
                "category": best_it["category"],
                "score": round(min(1.0, best_score), 3),
            }
        return None


_CATALOG: Optional[Set19Catalog] = None


def get_catalog() -> Set19Catalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = Set19Catalog()
    return _CATALOG


# ---------------------------------------------------------------------------
# RAM-only Screen Capture & Low-level Pixel Probes
# ---------------------------------------------------------------------------

def grab_frame_ram(
    serial: str = DEFAULT_SERIAL, timeout: int = 10
) -> tuple[Optional[Image.Image], Optional[bytes], int, int]:
    """
    Capture raw RGBA frame via `adb -s <serial> exec-out screencap` strictly in RAM.
    Returns `(PIL.Image RGB, raw_rgba_bytes, width, height)` or `(None, None, 0, 0)`.
    """
    try:
        proc = subprocess.run(
            ["adb", "-s", serial, "exec-out", "screencap"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
        )
    except Exception:
        return None, None, 0, 0

    raw = proc.stdout
    if proc.returncode != 0 or len(raw) < 16:
        return None, None, 0, 0

    w, h, _fmt = struct.unpack("<III", raw[:12])
    expected = w * h * 4
    if w <= 0 or h <= 0 or len(raw) < expected + 12:
        return None, None, 0, 0

    offset = len(raw) - expected
    buf = raw[offset:]
    try:
        img = Image.frombytes("RGBA", (w, h), buf).convert("RGB")
    except Exception:
        return None, None, 0, 0
    return img, buf, w, h


def px(buf: bytes, w: int, x: int, y: int) -> tuple[int, int, int]:
    h = len(buf) // (w * 4) if w > 0 else 0
    if w <= 0 or h <= 0:
        return (0, 0, 0)
    xc = max(0, min(w - 1, x))
    yc = max(0, min(h - 1, y))
    i = (yc * w + xc) * 4
    return (buf[i], buf[i + 1], buf[i + 2])


def is_gold(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r > 110 and g > 80 and b < 75 and (r - b) > 50


def is_bright_cyan(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r < 65 and g > 135 and b > 165


def is_lobby_cyan(rgb: tuple[int, int, int]) -> bool:
    """
    Matches the animated cyan/blue gradient on TFT Mobile's START / PLAY / ACCEPT
    buttons (including dark-blue and white-cyan shimmer frames) while rejecting
    arena water `(65, 130, 142)`.
    """
    r, g, b = rgb
    if is_bright_cyan(rgb):
        return True
    if r < 70 and g > 80 and b > 155 and (b - r) > 95:
        return True
    if r < 130 and g > 180 and b > 205 and (b - r) > 80:
        return True
    return False


def _is_dark_blue_return_home(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return b > r + 10 and max(rgb) < 105 and b >= 35


def _find_gold_confirm_button(
    buf: bytes, w: int, h: int
) -> Optional[list[int]]:
    """
    Detect TFT Mobile's centered gold-bordered checkmark confirm button
    (used on modal popups like 'You have declined ready check...' where no
    'OK' letters exist, typically spanning x=1045..1295, y=560..640).
    """
    if w < 1400 or h < 800:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
    roi = arr[520:720, 1050:1290].astype(np.int16)
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    # Horizontal golden border rows: warm gold pixels across most of the button width.
    gold_mask = (r > 125) & (g > 90) & (b < 135) & ((r - b) > 38)
    row_frac = gold_mask.mean(axis=1)
    border_rows = np.where(row_frac >= 0.60)[0]
    if len(border_rows) < 2:
        return None
    y_top = int(border_rows[0]) + 520
    y_bot = int(border_rows[-1]) + 520
    span = y_bot - y_top
    if 45 <= span <= 125:
        cy = (y_top + y_bot) // 2
        # Verify button interior is darker than its golden border.
        interior = arr[y_top + 10 : y_bot - 10, 1080:1260].mean()
        if interior < 120:
            return [1170, cy]
    return None


# ---------------------------------------------------------------------------
# In-RAM Tesseract OCR Engine
# ---------------------------------------------------------------------------

def _clamp_box(img: Image.Image, box: tuple[int, int, int, int]) -> Optional[tuple[int, int, int, int]]:
    x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    x1 = max(0, min(img.width, x1))
    y1 = max(0, min(img.height, y1))
    x2 = max(0, min(img.width, x2))
    y2 = max(0, min(img.height, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (x1, y1, x2, y2)


def _prep_crop(
    crop: Image.Image,
    upscale: float = 2,
    invert: bool = False,
    threshold: Optional[int] = None,
    pad: int = 8,
) -> Image.Image:
    im = crop
    if threshold is not None:
        gray = im.convert("L")
        arr = np.asarray(gray)
        if invert:
            # Bright text (>= threshold) -> black (0) on white (255)
            bw = np.where(arr >= threshold, 0, 255).astype(np.uint8)
        else:
            # Dark text (< threshold) -> black (0) on white (255)
            bw = np.where(arr < threshold, 0, 255).astype(np.uint8)
        im = Image.fromarray(bw, mode="L")
        pad_fill: Any = 255
    elif invert:
        im = ImageOps.invert(im.convert("L"))
        pad_fill = 255
    else:
        im = im.convert("L")
        pad_fill = int(np.median(np.asarray(im)))

    if upscale and upscale != 1:
        nw = max(2, int(round(im.width * upscale)))
        nh = max(2, int(round(im.height * upscale)))
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)

    if pad > 0:
        im = ImageOps.expand(im, border=pad, fill=pad_fill)
    return im


def _run_tesseract_ram(
    im: Image.Image,
    psm: int = 7,
    whitelist: Optional[str] = None,
    tsv: bool = False,
    timeout: int = 8,
) -> str:
    bio = io.BytesIO()
    im.save(bio, format="BMP")
    cmd = [TESSERACT_BIN, "stdin", "stdout", "--psm", str(psm)]
    if whitelist:
        cmd.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
    if tsv:
        cmd.append("tsv")
    try:
        proc = subprocess.run(
            cmd,
            input=bio.getvalue(),
            capture_output=True,
            timeout=timeout,
            env=_TESS_ENV,
        )
    except Exception:
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.decode("utf-8", errors="replace")


def ocr_crop(
    img: Image.Image,
    box: tuple[int, int, int, int],
    psm: int = 7,
    whitelist: Optional[str] = None,
    upscale: float = 2,
    invert: bool = False,
    threshold: Optional[int] = None,
) -> str:
    """Fast 100% RAM-only Tesseract OCR on a cropped `(x1, y1, x2, y2)` region."""
    clamped = _clamp_box(img, box)
    if clamped is None:
        return ""
    crop = img.crop(clamped)
    prepped = _prep_crop(crop, upscale=upscale, invert=invert, threshold=threshold, pad=8)
    out = _run_tesseract_ram(prepped, psm=psm, whitelist=whitelist, tsv=False, timeout=8)
    return out.strip()


def _parse_tsv_words(
    tsv_text: str,
    offset_x: int = 0,
    offset_y: int = 0,
    scale: float = 1.0,
    pad: int = 0,
    min_conf: float = 0.0,
) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    inv_scale = 1.0 / scale if scale and scale > 0 else 1.0
    lines = tsv_text.splitlines()
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        if not text:
            continue
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if conf < min_conf:
            continue
        try:
            rx = int(parts[6]) - pad
            ry = int(parts[7]) - pad
            rw = int(parts[8])
            rh = int(parts[9])
        except ValueError:
            continue
        x = int(round(rx * inv_scale)) + offset_x
        y = int(round(ry * inv_scale)) + offset_y
        bw = max(1, int(round(rw * inv_scale)))
        bh = max(1, int(round(rh * inv_scale)))
        words.append(
            {
                "text": text,
                "x": x,
                "y": y,
                "w": bw,
                "h": bh,
                "cx": x + bw // 2,
                "cy": y + bh // 2,
                "conf": round(conf, 1),
            }
        )
    return words


def ocr_crop_tsv(
    img: Image.Image,
    box: tuple[int, int, int, int],
    psm: int = 11,
    upscale: float = 2,
    invert: bool = True,
    threshold: Optional[int] = None,
    min_conf: float = 25.0,
) -> list[dict[str, Any]]:
    """Run in-RAM TSV OCR on a crop and map coordinates back to full-frame space."""
    clamped = _clamp_box(img, box)
    if clamped is None:
        return []
    pad = 8
    crop = img.crop(clamped)
    prepped = _prep_crop(crop, upscale=upscale, invert=invert, threshold=threshold, pad=pad)
    tsv_out = _run_tesseract_ram(prepped, psm=psm, tsv=True, timeout=8)
    return _parse_tsv_words(
        tsv_out,
        offset_x=clamped[0],
        offset_y=clamped[1],
        scale=float(upscale),
        pad=pad,
        min_conf=min_conf,
    )


def ocr_full_tsv(
    img: Image.Image,
    psm: int = 11,
    invert: bool = True,
    min_conf: float = 25.0,
) -> list[dict[str, Any]]:
    """
    Run in-RAM full-screen TSV OCR returning
    `[{text, x, y, w, h, cx, cy, conf}]`.

    Defaults to inverted grayscale (`invert=True`), which is ~2.5x faster (~0.55s)
    and dramatically more accurate on TFT Mobile's dark-slate/cyan UI with bright
    white/gold lettering.
    """
    im = ImageOps.invert(img.convert("L")) if invert else img
    tsv_out = _run_tesseract_ram(im, psm=psm, tsv=True, timeout=15)
    return _parse_tsv_words(tsv_out, offset_x=0, offset_y=0, scale=1.0, pad=0, min_conf=min_conf)


# ---------------------------------------------------------------------------
# In-Game Field Parsers (Stage, Timer, Gold, Level, XP, Shop, Traits, Scoreboard)
# ---------------------------------------------------------------------------

def _parse_stage(img: Image.Image) -> Optional[str]:
    box = OCR_CROPS["stage"]
    raw = ocr_crop(img, box, psm=7, whitelist="0123456789-", upscale=2, invert=True)
    m = re.search(r"([1-8])\s*[-]\s*([1-7])", raw)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    # Fallback sparse TSV (handles top-bar icons adjacent to 2-2 when shop opens)
    words = ocr_crop_tsv(img, box, psm=11, upscale=2, invert=True, min_conf=15.0)
    joined = " ".join(wd["text"] for wd in words)
    m2 = re.search(r"([1-8])\s*[-–—:/.\s]\s*([1-7])", joined)
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}"
    raw3 = ocr_crop(img, box, psm=6, upscale=2, invert=True, threshold=155)
    m3 = re.search(r"([1-8])\s*[-–—:/.\s]\s*([1-7])", raw3)
    if m3:
        return f"{m3.group(1)}-{m3.group(2)}"
    return None


def _parse_timer(img: Image.Image) -> Optional[int]:
    box = OCR_CROPS["timer"]
    raw = ocr_crop(img, box, psm=7, whitelist="0123456789", upscale=2, invert=True)
    nums = re.findall(r"\d+", raw)
    for n in nums:
        val = int(n)
        if 0 <= val <= 99:
            return val
    raw2 = ocr_crop(img, box, psm=7, whitelist="0123456789", upscale=2, invert=True, threshold=165)
    for n in re.findall(r"\d+", raw2):
        val = int(n)
        if 0 <= val <= 99:
            return val
    return None


def _ocr_white_text(
    img: Image.Image,
    box: tuple[int, int, int, int],
    psm: int = 7,
    whitelist: Optional[str] = None,
    upscale: float = 3,
    min_channel: int = 160,
) -> str:
    clamped = _clamp_box(img, box)
    if clamped is None:
        return ""
    crop_arr = np.asarray(img.crop(clamped))
    white_mask = crop_arr.min(axis=2) >= min_channel
    bw = np.where(white_mask, 0, 255).astype(np.uint8)
    im = Image.fromarray(bw, mode="L")
    if upscale and upscale != 1:
        im = im.resize(
            (max(2, int(round(im.width * upscale))), max(2, int(round(im.height * upscale)))),
            Image.Resampling.BILINEAR,
        )
    im = ImageOps.expand(im, border=10, fill=255)
    return _run_tesseract_ram(im, psm=psm, whitelist=whitelist, tsv=False, timeout=8).strip()


def _parse_gold(img: Image.Image) -> Optional[int]:
    box = OCR_CROPS["gold"]
    # Live-calibrated: gold digits sit at (2210..2296, 942..996) right of the yellow coin icon.
    # Pure white digits have high Blue channel (B >= 160), whereas any residual yellow coin edge has B < 120.
    raw_w = _ocr_white_text(img, box, psm=7, whitelist="0123456789", upscale=3, min_channel=160)
    for n in re.findall(r"\d+", raw_w):
        val = int(n)
        if 0 <= val <= 250:
            return val
    raw_gray = ocr_crop(img, box, psm=7, whitelist="0123456789", upscale=3, invert=True)
    for n in re.findall(r"\d+", raw_gray):
        val = int(n)
        if 0 <= val <= 250:
            return val
    raw_thr = ocr_crop(img, box, psm=7, whitelist="0123456789", upscale=3, invert=True, threshold=165)
    for n in re.findall(r"\d+", raw_thr):
        val = int(n)
        if 0 <= val <= 250:
            return val
    return None


def _parse_level(img: Image.Image) -> Optional[int]:
    box = OCR_CROPS["level"]
    # Live-calibrated: level badge digit sits at (268..318, 996..1038) — 96.9% conf!
    for thr in (145, 165):
        for psm in (7, 10):
            raw_w = _ocr_white_text(img, box, psm=psm, whitelist="0123456789", upscale=3, min_channel=thr)
            for n in re.findall(r"\d+", raw_w):
                val = int(n)
                if 1 <= val <= 11:
                    return val

    raw = ocr_crop(
        img,
        box,
        psm=8,
        whitelist="0123456789",
        upscale=3,
        invert=True,
        threshold=165,
    )
    for n in re.findall(r"\d+", raw):
        val = int(n)
        if 1 <= val <= 11:
            return val

    # Fallback wider Buy XP badge region: look specifically for `Lv. N`
    raw_fb = ocr_crop(img, OCR_CROPS["level_fallback"], psm=6, upscale=2, invert=True)
    m = re.search(r"(?:lv|lvl|level)\.?\s*(\d{1,2})", raw_fb, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 11:
            return val
    return None


def _parse_xp_text(img: Image.Image) -> Optional[str]:
    box = OCR_CROPS["xp_text"]
    # Live-calibrated: XP ratio (e.g. '30/36') sits at (150..260, 832..872) — 96.1% conf!
    for thr in (145, 165):
        raw_w = _ocr_white_text(img, box, psm=7, whitelist="0123456789/", upscale=3, min_channel=thr)
        m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", raw_w)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b >= 2 and a <= b + 4:
                return f"{a}/{b}"
    raw = ocr_crop(img, box, psm=7, whitelist="0123456789/", upscale=2, invert=True)
    m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", raw)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b >= 2 and a <= b + 4:
            return f"{a}/{b}"
    raw2 = ocr_crop(img, box, psm=7, whitelist="0123456789/", upscale=2, invert=True, threshold=155)
    m2 = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", raw2)
    if m2:
        a, b = int(m2.group(1)), int(m2.group(2))
        if b >= 2 and a <= b + 4:
            return f"{a}/{b}"
    return None


def _parse_shop_slot(img: Image.Image, slot_idx: int) -> dict[str, Any]:
    name_box = OCR_CROPS["shop_name_bars"][slot_idx]
    clamped = _clamp_box(img, name_box)
    if clamped is None:
        return {
            "slot": slot_idx,
            "raw_text": "",
            "en_name": None,
            "apiName": None,
            "cost": None,
            "bought": True,
        }

    crop_rgb = img.crop(clamped)
    arr = np.asarray(crop_rgb, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bright_ratio = float((lum > 155.0).mean())
    max_lum = float(lum.max()) if lum.size else 0.0

    # Empty / already-bought shop slot has no bright white champion lettering.
    if bright_ratio < 0.003 and max_lum < 165.0:
        return {
            "slot": slot_idx,
            "raw_text": "",
            "en_name": None,
            "apiName": None,
            "cost": None,
            "bought": True,
        }

    catalog = get_catalog()
    raw = ocr_crop(img, clamped, psm=7, upscale=2, invert=True)
    match = catalog.match_champion(raw)
    if match is None:
        # High-contrast white-text extraction handles gold/purple/blue cost-bar tints.
        raw_thr = ocr_crop(img, clamped, psm=7, upscale=2, invert=True, threshold=165)
        match_thr = catalog.match_champion(raw_thr)
        if match_thr is not None:
            raw = raw_thr
            match = match_thr
        elif not raw and raw_thr:
            raw = raw_thr

    alpha_len = len(_norm_alnum(raw))
    bought = (match is None) and (alpha_len < 2) and (bright_ratio < 0.015)

    # Extract trailing cost digit if champion name didn't fuzzy-match.
    ocr_cost = None
    m_cost = re.search(r"(?:^|\s)([1-7])\s*$", raw)
    if m_cost:
        ocr_cost = int(m_cost.group(1))

    return {
        "slot": slot_idx,
        "raw_text": raw,
        "en_name": match["en_name"] if match else None,
        "apiName": match["apiName"] if match else None,
        "cost": match["cost"] if match else ocr_cost,
        "bought": bought,
    }


def _cluster_words_by_row(
    words: list[dict[str, Any]], y_tol: int = 24
) -> list[list[dict[str, Any]]]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w["cy"], w["x"]))
    rows: list[list[dict[str, Any]]] = []
    for w in ordered:
        if not rows:
            rows.append([w])
            continue
        row_cy = sum(item["cy"] for item in rows[-1]) / len(rows[-1])
        if abs(w["cy"] - row_cy) <= y_tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    for r in rows:
        r.sort(key=lambda item: item["x"])
    return rows


def parse_active_traits(
    img: Image.Image, box: tuple[int, int, int, int] = OCR_CROPS["active_traits"]
) -> list[dict[str, Any]]:
    """OCR the left trait sidebar and match against `traits_clean.json`."""
    # Pure-white text isolation first (strips bright orange/pink arena sky behind trait pills!),
    # falling back to inverted grayscale if needed.
    words = _ocr_white_text_tsv(img, box, psm=11, upscale=2, min_channel=155, min_conf=18.0)
    if len(words) < 2:
        words_inv = ocr_crop_tsv(img, box, psm=11, upscale=2, invert=True, min_conf=20.0)
        if len(words_inv) > len(words):
            words = words_inv
    if not words:
        return []

    catalog = get_catalog()
    rows = _cluster_words_by_row(words, y_tol=22)
    traits_out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for r in rows:
        row_text = " ".join(w["text"] for w in r)
        # Check for breakpoint ladder line (e.g. "2/4/6" or "1 / 3 / 5") directly
        # beneath the previous matched trait row.
        bp_nums = re.findall(r"\d+", row_text)
        alpha_chars = _norm_alnum(row_text)
        if not alpha_chars and bp_nums and traits_out:
            last = traits_out[-1]
            # Parse ratio like "2/4" or ladder "2/4/6"
            vals = [int(v) for v in bp_nums if 1 <= int(v) <= 12]
            if "/" in row_text and len(vals) == 2 and last["count"] is None:
                last["count"] = vals[0]
                last["target"] = vals[1]
            elif vals and last["target"] is None:
                c_val = last["count"] or 1
                higher = [v for v in vals if v >= c_val]
                last["target"] = higher[0] if higher else vals[-1]
            continue

        # Separate numeric count / ratio tokens from trait name tokens.
        count_val: Optional[int] = None
        target_val: Optional[int] = None
        name_parts: list[str] = []
        for tok in r:
            t = tok["text"].strip()
            m_ratio = re.fullmatch(r"(\d{1,2})\s*/\s*(\d{1,2})", t)
            if m_ratio:
                a, b = int(m_ratio.group(1)), int(m_ratio.group(2))
                if 1 <= a <= 12 and 1 <= b <= 12:
                    count_val, target_val = a, b
                    continue
            if re.fullmatch(r"\d{1,2}", t):
                v = int(t)
                if 1 <= v <= 12 and count_val is None and not name_parts:
                    count_val = v
                    continue
            name_parts.append(t)

        cand_name = " ".join(name_parts).strip() or row_text
        match = catalog.match_trait(cand_name)
        matched_via_full = False
        if match is None and name_parts:
            # Also try full row text in case of "8-Bit" where leading "8" was split.
            match = catalog.match_trait(row_text)
            matched_via_full = match is not None
        if match is None:
            continue

        en = match["en_name"]
        if en in seen:
            continue
        seen.add(en)

        if matched_via_full and en == "8-Bit" and count_val == 8:
            count_val = None

        bps = match.get("breakpoints") or []
        if count_val is None:
            # Look for a small digit anywhere on the same row
            for v_str in re.findall(r"\b(\d{1,2})\b", row_text):
                v = int(v_str)
                if 1 <= v <= 12 and not (en == "8-Bit" and v == 8):
                    count_val = v
                    break
        if target_val is None and bps:
            if count_val is None:
                target_val = bps[0]
            else:
                next_bps = [bp for bp in bps if bp >= count_val]
                target_val = next_bps[0] if next_bps else bps[-1]

        traits_out.append(
            {
                "name": en,
                "apiName": match["apiName"],
                "count": count_val,
                "target": target_val,
            }
        )

    return traits_out


def _detect_self_scoreboard_slot(buf: bytes, w: int, h: int) -> Optional[int]:
    """Detect the golden highlight ring around the local player's scoreboard slot (80px bands)."""
    if w < 2340 or h < 800:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
    scores: list[int] = []
    for slot_idx in range(8):
        y1 = max(0, 130 + slot_idx * 80)
        y2 = min(h, y1 + 80)
        patch = arr[y1:y2, 2090:2335].astype(np.int16)
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        gold_px = int(((r > 185) & (g > 145) & (b < 95) & ((r - b) > 95)).sum())
        scores.append(gold_px)
    if not scores:
        return None
    best_idx = int(np.argmax(scores))
    med = float(np.median(scores))
    if scores[best_idx] >= 40 and scores[best_idx] > max(med * 1.8, med + 25):
        return best_idx
    return None


def _ocr_white_text_tsv(
    img: Image.Image,
    box: tuple[int, int, int, int],
    psm: int = 11,
    upscale: float = 2,
    min_channel: int = 150,
    min_conf: float = 15.0,
) -> list[dict[str, Any]]:
    """
    Isolate bright neutral/white text (`min(R, G, B) >= min_channel`) so colorful
    UI borders (e.g. gold self-highlight ring, green/red HP bars) disappear cleanly.
    """
    clamped = _clamp_box(img, box)
    if clamped is None:
        return []
    pad = 8
    crop_arr = np.asarray(img.crop(clamped))
    white_mask = crop_arr.min(axis=2) >= min_channel
    bw = np.where(white_mask, 0, 255).astype(np.uint8)
    im = Image.fromarray(bw, mode="L")
    if upscale and upscale != 1:
        im = im.resize(
            (max(2, int(round(im.width * upscale))), max(2, int(round(im.height * upscale)))),
            Image.Resampling.BILINEAR,
        )
    im = ImageOps.expand(im, border=pad, fill=255)
    tsv_out = _run_tesseract_ram(im, psm=psm, tsv=True, timeout=8)
    return _parse_tsv_words(
        tsv_out,
        offset_x=clamped[0],
        offset_y=clamped[1],
        scale=float(upscale),
        pad=pad,
        min_conf=min_conf,
    )


def parse_scoreboard(
    img: Image.Image, buf: Optional[bytes] = None, w: int = EXPECTED_W, h: int = EXPECTED_H
) -> tuple[list[dict[str, Any]], Optional[int], int]:
    """
    OCR the right HP/rank strip `(2080, 135, 2335, 770)` using live-calibrated 80px bands:
    Slot `i` (`0..7`): name at `y ~ 142 + i*80`, HP directly below at `y ~ 180 + i*80`,
    band `[130 + i*80, 210 + i*80)`.
    Returns `(scoreboard_rows, self_hp, alive_count)`.
    """
    words = _ocr_white_text_tsv(
        img, OCR_CROPS["scoreboard"], psm=11, upscale=2, min_channel=145, min_conf=15.0
    )
    if len(words) < 2:
        words = ocr_crop_tsv(
            img, OCR_CROPS["scoreboard"], psm=11, upscale=2, invert=True, min_conf=15.0
        )
    buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(8)}
    for wd in words:
        slot = int((wd["cy"] - 130) // 80)
        if 0 <= slot < 8:
            buckets[slot].append(wd)

    gold_self_slot = _detect_self_scoreboard_slot(buf, w, h) if buf is not None else None
    rows: list[dict[str, Any]] = []
    self_hp: Optional[int] = None
    self_hp_from_name: Optional[int] = None

    for slot, sy in enumerate(SCOREBOARD_YS):
        toks = sorted(buckets[slot], key=lambda item: (item["cy"] // 25, item["x"]))
        if not toks:
            continue
        band_top = 130 + slot * 80
        hp_val: Optional[int] = None
        hp_score = -1.0
        name_parts: list[str] = []
        for t in toks:
            txt = t["text"].strip()
            # HP digits sit in the lower half of each 80px band (`cy >= band_top + 35`) and x in 2170..2255
            in_hp_zone = (t["cy"] >= band_top + 32) and (2155 <= t["cx"] <= 2260)
            m_hp = re.fullmatch(r"(\d{1,3})", txt)
            if m_hp:
                v = int(m_hp.group(1))
                if 0 <= v <= 130:
                    sc = float(t["conf"]) + (50.0 if in_hp_zone else 0.0)
                    if sc >= hp_score:
                        hp_val = v
                        hp_score = sc
                        continue
            m_hp2 = re.fullmatch(r"[^0-9A-Za-z]*(\d{1,3})[^0-9A-Za-z]*", txt)
            if m_hp2 and len(re.sub(r"[^A-Za-z]", "", txt)) == 0:
                v = int(m_hp2.group(1))
                if 0 <= v <= 130:
                    sc = float(t["conf"]) + (45.0 if in_hp_zone else 0.0)
                    if sc >= hp_score:
                        hp_val = v
                        hp_score = sc
                        continue
            # Only accumulate name tokens from the upper half (or alphabetic tokens)
            if re.search(r"[A-Za-z]", txt):
                name_parts.append(txt)

        name = " ".join(name_parts).strip()
        row = {
            "slot": slot,
            "y": sy,
            "hp": hp_val,
            "name": name,
        }
        rows.append(row)

        low_name = name.lower()
        if any(hint in low_name for hint in SELF_NAME_HINTS):
            if hp_val is not None:
                self_hp_from_name = hp_val
        elif gold_self_slot is not None and slot == gold_self_slot:
            if hp_val is not None:
                self_hp = hp_val

    # Prefer explicit name-matched self HP over golden-ring heuristic (avoids gold avatar false positives)
    if self_hp_from_name is not None:
        self_hp = self_hp_from_name

    alive_count = sum(1 for r in rows if r["hp"] is not None and r["hp"] > 0)
    return rows, self_hp, alive_count


def parse_augments(img: Image.Image) -> list[dict[str, Any]]:
    """OCR the 3 augment choice cards in parallel and match against `augments_clean.json`."""
    boxes = OCR_CROPS["augment_cards"]
    catalog = get_catalog()

    def _one(idx: int) -> dict[str, Any]:
        box = boxes[idx]
        # Inset slightly so metallic silver/gold/prismatic card borders don't confuse PSM 6.
        inner = (box[0] + 10, box[1] + 10, box[2] - 10, box[3] - 10)
        raw = ocr_crop(img, inner, psm=6, upscale=2, invert=True)
        match = catalog.match_augment(raw)
        if match is None:
            # Fallback: isolate white title lettering with sparse-text TSV (ignores colored borders & icons).
            words = _ocr_white_text_tsv(img, box, psm=11, upscale=2, min_channel=155, min_conf=20.0)
            if words:
                rows = _cluster_words_by_row(words, y_tol=26)
                raw2 = "\n".join(" ".join(w["text"] for w in r) for r in rows)
                match2 = catalog.match_augment(raw2)
                if match2 is not None or not raw:
                    raw, match = raw2, match2
        if match is None:
            raw3 = ocr_crop(img, inner, psm=11, upscale=2, invert=True, threshold=160)
            match3 = catalog.match_augment(raw3)
            if match3 is not None:
                raw, match = raw3, match3
        cx = (box[0] + box[2]) // 2
        cy = (box[1] + box[3]) // 2
        return {
            "slot": idx,
            "center": [cx, cy],
            "raw_text": raw,
            "en_name": match["en_name"] if match else None,
            "apiName": match["apiName"] if match else None,
            "rarity": match["rarity"] if match else None,
            "score": match["score"] if match else 0.0,
        }

    futs = [_OCR_POOL.submit(_one, i) for i in range(len(boxes))]
    return [f.result() for f in futs]


ANVIL_CARD_BOXES = [
    (360, 420, 740, 680),   # center [550, 550]
    (770, 420, 1150, 680),  # center [960, 550]
    (1190, 420, 1570, 680), # center [1380, 550]
    (1600, 420, 1980, 680), # center [1790, 550]
]


def parse_item_anvil(img: Image.Image) -> list[dict[str, Any]]:
    """OCR 4-card Component / Completed Item Anvils (x centers [550, 960, 1380, 1790])."""
    catalog = get_catalog()

    def _one(idx: int) -> dict[str, Any]:
        box = ANVIL_CARD_BOXES[idx]
        words = _ocr_white_text_tsv(img, box, psm=11, upscale=2, min_channel=155, min_conf=18.0)
        if words:
            rows = _cluster_words_by_row(words, y_tol=26)
            raw = "\n".join(" ".join(w["text"] for w in r) for r in rows)
        else:
            raw = ocr_crop(img, box, psm=6, upscale=2, invert=True)
        match = catalog.match_item(raw)
        if match is None:
            raw2 = ocr_crop(img, box, psm=6, upscale=2, invert=True)
            match2 = catalog.match_item(raw2)
            if match2 is not None or not raw:
                raw, match = raw2, match2
        cx = (box[0] + box[2]) // 2
        cy = (box[1] + box[3]) // 2
        return {
            "slot": idx,
            "center": [cx, cy],
            "raw_text": raw,
            "en_name": match["en_name"] if match else None,
            "apiName": match["apiName"] if match else None,
            "category": match["category"] if match else None,
            "score": match["score"] if match else 0.0,
        }

    futs = [_OCR_POOL.submit(_one, i) for i in range(len(ANVIL_CARD_BOXES))]
    return [f.result() for f in futs]


# ---------------------------------------------------------------------------
# Overlay / Modal / Lobby / Post-game Button & Placement Extraction
# ---------------------------------------------------------------------------

def _group_phrases(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group horizontally adjacent TSV tokens into multi-word phrases with merged boxes."""
    if not words:
        return []
    rows = _cluster_words_by_row(words, y_tol=26)
    phrases: list[dict[str, Any]] = []
    for r in rows:
        cur = [r[0]]
        for wd in r[1:]:
            prev = cur[-1]
            gap = wd["x"] - (prev["x"] + prev["w"])
            if -10 <= gap <= 65:
                cur.append(wd)
            else:
                phrases.append(_merge_tokens(cur))
                cur = [wd]
        phrases.append(_merge_tokens(cur))
    return phrases


def _merge_tokens(toks: list[dict[str, Any]]) -> dict[str, Any]:
    x1 = min(t["x"] for t in toks)
    y1 = min(t["y"] for t in toks)
    x2 = max(t["x"] + t["w"] for t in toks)
    y2 = max(t["y"] + t["h"] for t in toks)
    return {
        "text": " ".join(t["text"] for t in toks),
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "cx": (x1 + x2) // 2,
        "cy": (y1 + y2) // 2,
        "conf": round(sum(t["conf"] for t in toks) / len(toks), 1),
    }


def _extract_buttons_and_placement(
    words: list[dict[str, Any]],
    buf: Optional[bytes] = None,
    w: int = EXPECTED_W,
    h: int = EXPECTED_H,
) -> tuple[dict[str, list[int]], Optional[int]]:
    buttons: dict[str, list[int]] = {}
    placement: Optional[int] = None
    placement_score = -1

    phrases = _group_phrases(words)
    all_items = phrases + words

    for item in all_items:
        up = re.sub(r"[^A-Z0-9!'\s]", " ", item["text"].upper()).strip()
        up_clean = re.sub(r"\s+", " ", up)
        if not up_clean:
            continue

        # Multi-word buttons first (more specific)
        if "PLAY AGAIN" in up_clean and "play_again" not in buttons:
            buttons["play_again"] = [item["cx"], item["cy"]]
        elif "EXIT NOW" in up_clean and "exit_now" not in buttons:
            buttons["exit_now"] = [item["cx"], item["cy"]]
        elif "FIND MATCH" in up_clean and "start" not in buttons:
            buttons["start"] = [item["cx"], item["cy"]]

        # Single-word buttons
        if re.search(r"\bACCEPT!?\b", up_clean) and "accept" not in buttons:
            buttons["accept"] = [item["cx"], item["cy"]]
        if re.search(r"\bCONTINUE\b", up_clean) and "continue" not in buttons:
            buttons["continue"] = [item["cx"], item["cy"]]
        if re.search(r"\bSTART\b", up_clean) and item["x"] > 1400 and item["y"] > 700:
            buttons.setdefault("start", [item["cx"], item["cy"]])
        if (
            re.fullmatch(r"PLAY!?", up_clean)
            and "PLAY AGAIN" not in up_clean
            and item["x"] > 1400
            and item["y"] > 700
        ):
            buttons.setdefault("play", [item["cx"], item["cy"]])
        if re.fullmatch(r"(OK|CONFIRM|CLOSE)", up_clean) and item["y"] > 450:
            buttons.setdefault("ok", [item["cx"], item["cy"]])
        if re.fullmatch(r"EXIT", up_clean) and item["y"] > 450 and "exit_now" not in buttons:
            buttons["exit_now"] = [item["cx"], item["cy"]]

        # Placement extraction: 1ST..8TH
        m_ord = re.search(r"\b([1-8])(ST|ND|RD|TH)\b", up_clean)
        if m_ord:
            rank = int(m_ord.group(1))
            # Prefer larger / more confident / centered placement headers
            score = int(item["h"]) * 2 + int(item["conf"])
            if score > placement_score:
                placement = rank
                placement_score = score

    # Detect gold checkmark confirm button if no literal 'OK' word was found
    if "ok" not in buttons and buf is not None:
        gold_btn = _find_gold_confirm_button(buf, w, h)
        if gold_btn is not None:
            buttons["ok"] = gold_btn

    return buttons, placement


# ---------------------------------------------------------------------------
# Scouting: Enemy Board Density + Enemy Traits
# ---------------------------------------------------------------------------

def measure_enemy_board(
    img: Image.Image, buf: bytes, w: int = EXPECTED_W
) -> dict[str, Any]:
    """
    Measure enemy unit/HP-bar density on left vs right halves (plus front/back
    quadrants) and OCR the enemy's left trait sidebar in RAM.
    """
    h = len(buf) // (w * 4) if w > 0 else 0
    if w < 1700 or h < 800:
        return {
            "enemy_side": "balanced",
            "left_energy": 0,
            "right_energy": 0,
            "quadrants": {"left_front": 0, "left_back": 0, "right_front": 0, "right_back": 0},
            "enemy_traits": [],
        }

    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]

    def _energy(x1: int, y1: int, x2: int, y2: int) -> int:
        # Step 8px in both axes for fine yet sub-millisecond density sampling.
        sub = arr[y1:y2:8, x1:x2:8].astype(np.int16)
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        # Health bars (green/red) & mana bars (bright cyan/blue)
        hp_green = (g > 140) & (r < 120) & ((g - r) > 35)
        hp_red = (r > 175) & (g < 85) & (b < 85) & ((r - g) > 95)
        mana_blue = (b > 170) & (g > 105) & (r < 85) & ((b - r) > 95)
        return int((hp_green | hp_red | mana_blue).sum())

    lf = _energy(650, 340, 1130, 560)
    lb = _energy(650, 560, 1130, 780)
    rf = _energy(1210, 340, 1690, 560)
    rb = _energy(1210, 560, 1690, 780)
    left_energy = lf + lb
    right_energy = rf + rb

    if left_energy == 0 and right_energy == 0:
        side = "balanced"
    elif abs(left_energy - right_energy) <= max(2, int(0.1 * max(left_energy, right_energy))):
        side = "balanced"
    elif left_energy > right_energy:
        side = "left"
    else:
        side = "right"

    enemy_traits = parse_active_traits(img)
    return {
        "enemy_side": side,
        "left_energy": left_energy,
        "right_energy": right_energy,
        "quadrants": {
            "left_front": lf,
            "left_back": lb,
            "right_front": rf,
            "right_back": rb,
        },
        "enemy_traits": enemy_traits,
    }


# ---------------------------------------------------------------------------
# Unified Screen Classifier & Full State Parser
# ---------------------------------------------------------------------------

def _parse_ingame_parallel(
    img: Image.Image, buf: bytes, w: int, h: int, parse_shop: bool
) -> dict[str, Any]:
    """Run all in-game crop OCR jobs concurrently in <= 0.6s."""
    fut_stage = _OCR_POOL.submit(_parse_stage, img)
    fut_timer = _OCR_POOL.submit(_parse_timer, img)
    fut_gold = _OCR_POOL.submit(_parse_gold, img)
    fut_level = _OCR_POOL.submit(_parse_level, img)
    fut_xp = _OCR_POOL.submit(_parse_xp_text, img)
    fut_traits = _OCR_POOL.submit(parse_active_traits, img)
    fut_board = _OCR_POOL.submit(parse_scoreboard, img, buf, w, h)
    fut_shop = (
        [_OCR_POOL.submit(_parse_shop_slot, img, i) for i in range(5)]
        if parse_shop
        else []
    )

    scoreboard, self_hp, alive_count = fut_board.result()
    return {
        "stage": fut_stage.result(),
        "timer": fut_timer.result(),
        "gold": fut_gold.result(),
        "level": fut_level.result(),
        "xp_text": fut_xp.result(),
        "shop": [f.result() for f in fut_shop] if parse_shop else [],
        "active_traits": fut_traits.result(),
        "scoreboard": scoreboard,
        "self_hp": self_hp,
        "alive_count": alive_count,
    }


def classify_and_parse(
    img: Image.Image,
    buf: bytes,
    w: int,
    h: int,
    full_ocr_on_overlay: bool = True,
    skip_shop_ocr: bool = False,
) -> dict[str, Any]:
    """
    Classify the current TFT Mobile screen and parse all relevant structured fields
    in RAM.

    Returns a dictionary containing:
      - screen: normal_lobby | home_lobby | dialog_popup | match_found | loading |
                planning_board | away_combat | augment_choice | carousel |
                eliminated_modal | post_game | unknown
      - probes: {bag, gear, play_c, play_l, play_r, accept_c}
      - shop_open: bool
      - stage, timer, gold, level, xp_text, shop, active_traits, scoreboard,
        self_hp, alive_count (populated in-game)
      - buttons: dict of clickable `[x, y]` centers
      - placement: int (1..8) or None
      - augments: list of 3 augment dicts when on `augment_choice`
      - ocr_summary: concise list of high-confidence overlay tokens (when overlay OCR ran)
    """
    t_start = time.perf_counter()

    bag_rgb = px(buf, w, 2200, 920)
    gear_rgb = px(buf, w, 2045, 60)
    play_l = px(buf, w, 1850, 875)
    play_c = px(buf, w, 1985, 875)
    play_r = px(buf, w, 2120, 875)
    accept_l = px(buf, w, 1070, 795)
    accept_c = px(buf, w, 1170, 795)
    accept_r = px(buf, w, 1270, 795)

    bag_is_gold = is_gold(bag_rgb)
    shop_open = bool(bag_is_gold and (max(gear_rgb) < 100))

    result: dict[str, Any] = {
        "screen": "unknown",
        "probes": {
            "bag": list(bag_rgb),
            "gear": list(gear_rgb),
            "play_c": list(play_c),
            "play_l": list(play_l),
            "play_r": list(play_r),
            "accept_c": list(accept_c),
        },
        "shop_open": shop_open,
        "stage": None,
        "timer": None,
        "gold": None,
        "level": None,
        "xp_text": None,
        "shop": [],
        "active_traits": [],
        "scoreboard": [],
        "self_hp": None,
        "alive_count": 0,
        "buttons": {},
        "placement": None,
        "augments": [],
        "parse_ms": 0.0,
    }

    if img is None or buf is None or w != EXPECTED_W or h != EXPECTED_H:
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # ------------------------------------------------------------------
    # 1) Active Home / Planning Board (`is_gold(bag)`)
    # ------------------------------------------------------------------
    if bag_is_gold:
        result["screen"] = "planning_board"
        parsed = _parse_ingame_parallel(img, buf, w, h, parse_shop=(shop_open and not skip_shop_ocr))
        result.update(parsed)
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # ------------------------------------------------------------------
    # 2) Away Combat / Scouting (`min(gear) > 100` and bag not gold)
    # ------------------------------------------------------------------
    if min(gear_rgb) > 100:
        parsed = _parse_ingame_parallel(img, buf, w, h, parse_shop=False)
        result.update(parsed)
        st = parsed.get("stage") or ""
        # Detect Carousel when stage is 1-1 or X-4, no dark-blue return-home icon,
        # and no Buy XP badge (level/xp absent).
        if (
            (st == "1-1" or re.fullmatch(r"[2-7]-4", st))
            and not _is_dark_blue_return_home(bag_rgb)
            and parsed.get("level") is None
            and parsed.get("xp_text") is None
        ):
            result["screen"] = "carousel"
        else:
            result["screen"] = "away_combat"
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # ------------------------------------------------------------------
    # 3) Fast Match-Found Cyan Probe (`ACCEPT!` at [1170, 795])
    # ------------------------------------------------------------------
    accept_cyan_hits = sum(1 for c in (accept_l, accept_c, accept_r) if is_lobby_cyan(c))
    if accept_cyan_hits >= 2:
        accept_txt = ocr_crop(img, OCR_CROPS["match_found_accept_box"], psm=7, upscale=2, invert=True)
        if "ACCEPT" in accept_txt.upper() or not full_ocr_on_overlay:
            result["screen"] = "match_found"
            result["buttons"]["accept"] = list(DEFAULT_BUTTONS["accept"])
            result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            return result

    # ------------------------------------------------------------------
    # 4) Fast Lobby Header Check when bottom-right button is bright cyan
    #    (Distinguishes `normal_lobby` vs `home_lobby` in ~0.18s without
    #     needing full-screen TSV!)
    # ------------------------------------------------------------------
    play_cyan_hits = sum(1 for c in (play_l, play_c, play_r) if is_lobby_cyan(c))
    if play_cyan_hits >= 2:
        fut_hdr = _OCR_POOL.submit(
            ocr_crop, img, OCR_CROPS["lobby_top_left_header"], 6, None, 2, True, None
        )
        fut_btn = _OCR_POOL.submit(
            ocr_crop, img, OCR_CROPS["lobby_bottom_right_button"], 6, None, 1, True, None
        )
        hdr_up = fut_hdr.result().upper()
        btn_up = fut_btn.result().upper()
        if any(k in hdr_up for k in ("NORMAL", "RANKED", "DOUBLE UP", "HYPER", "TOCKER")):
            # Verify no modal gold confirm popup is covering the center.
            if _find_gold_confirm_button(buf, w, h) is None:
                result["screen"] = "normal_lobby"
                result["buttons"]["start"] = list(DEFAULT_BUTTONS["start"])
                result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                return result
        if "PLAY" in btn_up and "PLAY AGAIN" not in btn_up and "NORMAL" not in hdr_up:
            result["screen"] = "home_lobby"
            result["buttons"]["play"] = list(DEFAULT_BUTTONS["play"])
            result["buttons"]["normal_mode"] = list(DEFAULT_BUTTONS["normal_mode"])
            result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            return result

    # ------------------------------------------------------------------
    # 5) Dark / Loading quick check before full OCR
    # ------------------------------------------------------------------
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
    mean_lum = float(arr[::16, ::16].mean())
    if not full_ocr_on_overlay:
        if mean_lum < 18.0:
            result["screen"] = "loading"
        elif _find_gold_confirm_button(buf, w, h) is not None:
            result["screen"] = "dialog_popup"
            result["buttons"]["ok"] = _find_gold_confirm_button(buf, w, h)
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # ------------------------------------------------------------------
    # 6) Full-screen RAM TSV OCR for Overlays, Modals, Post-game, Lobbies
    # ------------------------------------------------------------------
    words = ocr_full_tsv(img, psm=11, invert=True, min_conf=25.0)
    full_text = " ".join(wd["text"] for wd in words)
    full_up = full_text.upper()
    buttons, placement = _extract_buttons_and_placement(words, buf=buf, w=w, h=h)
    result["buttons"] = buttons
    result["placement"] = placement
    result["ocr_summary"] = [wd["text"] for wd in words if wd["conf"] >= 55.0][:40]

    # 6a) Dialog popup (checked BEFORE normal_lobby because popups render over the lobby!)
    dialog_phrases = (
        "DECLINED READY CHECK",
        "RETURNED TO THE LOBBY",
        "RECONNECT",
        "DISCONNECTED",
        "CONNECTION ERROR",
        "FAILED TO",
        "MAINTENANCE",
        "QUEUE DODGE",
        "PENALTY",
        "ARE YOU SURE",
        "COULD NOT",
        "SERVER ERROR",
    )
    has_gold_ok = _find_gold_confirm_button(buf, w, h) is not None
    if any(p in full_up for p in dialog_phrases) or (
        has_gold_ok and ("LOBBY" in full_up or "ERROR" in full_up or "READY" in full_up or "DECLINED" in full_up)
    ):
        result["screen"] = "dialog_popup"
        result["buttons"].setdefault("ok", list(DEFAULT_BUTTONS["ok"]))
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6b) Match Found
    if "ACCEPT" in full_up or "MATCH FOUND" in full_up:
        result["screen"] = "match_found"
        result["buttons"].setdefault("accept", list(DEFAULT_BUTTONS["accept"]))
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6c) Eliminated Modal (including live-calibrated desaturated "YOU FINISHED XTH PLACE / EXIT NOW")
    desaturated_bg = all(
        (max(c) - min(c)) <= 12
        for c in (play_l, play_c, play_r)
    )
    if (
        "EXIT NOW" in full_up
        or "ELIMINATED" in full_up
        or "FINISHED" in full_up
        or "KEEP WATCHING" in full_up
        or ("SPECTATE" in full_up and "EXIT" in full_up)
        or desaturated_bg
    ):
        modal_words = ocr_crop_tsv(img, (850, 340, 1500, 860), psm=11, upscale=2, invert=True, min_conf=15.0)
        modal_up = " ".join(wd["text"] for wd in modal_words).upper()
        if any(k in modal_up for k in ("EXIT NOW", "FINISHED", "KEEP WATCHING", "ELIMINATED", "PLACE")) or (
            "EXIT NOW" in full_up or "ELIMINATED" in full_up
        ):
            m_btns, m_pl = _extract_buttons_and_placement(modal_words, buf=buf, w=w, h=h)
            if m_pl is not None:
                result["placement"] = m_pl
            result["buttons"].update(m_btns)
            result["screen"] = "eliminated_modal"
            result["buttons"].setdefault("exit_now", list(DEFAULT_BUTTONS["exit_now"]))
            result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            return result

    # 6d) Post-game Summary (live-calibrated: "8TH PLACE", "GAMEID", "NORMAL", gold bottom-right button!)
    postgame_hits = sum(
        1
        for k in ("PLAY AGAIN", "CONTINUE", "VICTORY", "DEFEAT", "MATCH SUMMARY", "DAMAGE DEALT", "GAMEID")
        if k in full_up
    )
    is_postgame_place = (placement is not None) and (
        "PLACE" in full_up or "GAMEID" in full_up or "PLAY" in full_up or "CONTINUE" in full_up or "NORMAL" in full_up
    )
    if postgame_hits >= 1 or is_postgame_place:
        # Guard against home_lobby false match on words like "RANKED"
        if "TOUR" not in full_up and "LOADOUTS" not in full_up and "MATCH HISTORY" not in full_up:
            result["screen"] = "post_game"
            if "continue" not in result["buttons"] and "play_again" not in result["buttons"]:
                result["buttons"]["play_again"] = list(DEFAULT_BUTTONS["play_again"])
                result["buttons"]["continue"] = list(DEFAULT_BUTTONS["continue"])
            result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            return result

    # 6e) Augment Choice / 4-Card Item Anvil (MUST run BEFORE loading check!)
    augment_signals = ("CHOOSE ONE", "SELECT AN AUGMENT", "AUGMENT", "CHOOSE AN", "PRISMATIC", "ARMORY", "ANVIL", "COMPONENT", "ITEM")
    has_augment_cue = any(k in full_up for k in augment_signals)
    lobby_blockers = ("NORMAL", "LOADOUTS", "STORE", "LEADERBOARD", "MATCH HISTORY", "NEXT REWARD", "TOCKER")
    if has_augment_cue or (
        not any(b in full_up for b in lobby_blockers)
        and "LOADING" not in full_up
        and mean_lum >= 20.0
        and len(words) >= 6
    ):
        aug_cards = parse_augments(img)
        matched_augs = [a for a in aug_cards if a["en_name"] is not None]
        if len(matched_augs) >= 2 or (has_augment_cue and len(matched_augs) >= 1):
            result["screen"] = "augment_choice"
            result["augments"] = aug_cards
            for a in aug_cards:
                result["buttons"][f"augment_{a['slot']}"] = a["center"]
            result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            return result
        # Check 4-card Item / Component Anvil (x centers ≈ [550, 960, 1380, 1790] — never tap dead gap [1170, 520]!)
        if has_augment_cue or any(k in full_up for k in ("ANVIL", "ARMORY", "CHOOSE ONE", "COMPONENT")):
            anvil_cards = parse_item_anvil(img)
            matched_items = [c for c in anvil_cards if c["en_name"] is not None]
            if len(matched_items) >= 2 or any(k in full_up for k in ("ANVIL", "ARMORY", "COMPONENT")):
                result["screen"] = "item_anvil"
                result["anvil_items"] = anvil_cards
                for c in anvil_cards:
                    result["buttons"][f"anvil_{c['slot']}"] = c["center"]
                result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                return result
            if has_augment_cue:
                result["screen"] = "augment_choice"
                result["augments"] = aug_cards
                for a in aug_cards:
                    result["buttons"][f"augment_{a['slot']}"] = a["center"]
                result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                return result

    # 6f) Loading Screen (guard against in-game overlays containing '%' numbers)
    pct_count = len(re.findall(r"\b\d{1,3}%", full_text))
    has_stage_marker = bool(re.search(r"\b[1-8]-[1-7]\b", full_text))
    if "LOADING" in full_up or mean_lum < 18.0 or (pct_count >= 4 and not has_stage_marker):
        result["screen"] = "loading"
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6g) Carousel
    if "CAROUSEL" in full_up or "SHARED DRAFT" in full_up:
        result["screen"] = "carousel"
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6h) Home Lobby
    home_markers = (
        "TOUR",
        "COLLECTION",
        "STORE",
        "LOADOUTS",
        "LEADERBOARD",
        "BATTLEPASS",
        "TOCKER",
        "TRIALS",
        "FEEDBACK",
        "MISSIONS",
    )
    home_score = sum(1 for m in home_markers if m in full_up)
    if home_score >= 2 or ("play" in buttons and "NORMAL" not in full_up):
        result["screen"] = "home_lobby"
        result["buttons"].setdefault("play", list(DEFAULT_BUTTONS["play"]))
        result["buttons"].setdefault("normal_mode", list(DEFAULT_BUTTONS["normal_mode"]))
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6i) Normal Lobby
    top_left_normal = any(
        wd["text"].upper() in ("NORMAL", "RANKED") and wd["x"] < 500 and wd["y"] < 130
        for wd in words
    )
    if top_left_normal or ("NEXT" in full_up and "REWARD" in full_up) or "start" in buttons:
        result["screen"] = "normal_lobby"
        result["buttons"].setdefault("start", list(DEFAULT_BUTTONS["start"]))
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    # 6j) Standalone generic OK/Confirm popup fallback
    if "ok" in buttons:
        result["screen"] = "dialog_popup"
        result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result

    result["parse_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return result


# ---------------------------------------------------------------------------
# CLI Inspection & Benchmark Utility (100% RAM-only)
# ---------------------------------------------------------------------------

def detect_loot_orbs_ram(
    buf: bytes,
    w: int = EXPECTED_W,
    h: int = EXPECTED_H,
    max_orbs: int = 5,
) -> List[Tuple[int, int]]:
    """
    Fast 100% RAM-only detector for uncollected Blue (`?`) and Gold PvE loot orbs
    inside the playable arena floor (`x=460..1920, y=380..830`). Returns up to
    `max_orbs` cluster centroid `(cx, cy)` coordinates to walk the Little Legend onto.
    Writes zero files to disk.
    """
    if not buf or w != EXPECTED_W or h != EXPECTED_H:
        return []
    step = 6
    pts: List[Tuple[int, int]] = []
    for y in range(380, 830, step):
        row_off = y * w
        for x in range(460, 1920, step):
            idx = (row_off + x) * 4
            r = buf[idx]
            g = buf[idx + 1]
            b = buf[idx + 2]
            # Glowing cyan/blue `?` orb OR bright golden loot orb (excludes green HP bars & dark floor)
            is_blue_orb = (b >= 200 and g >= 145 and r <= 105 and (b - r) >= 105)
            is_gold_orb = (r >= 228 and g >= 182 and b <= 85 and (r - b) >= 145)
            if is_blue_orb or is_gold_orb:
                pts.append((x, y))
    if len(pts) < 8:
        return []

    # Greedy radius clustering (merge points within 90px into orb blobs)
    clusters: List[Dict[str, float]] = []
    for px_x, px_y in pts:
        matched = False
        for cl in clusters:
            cx = cl["sx"] / cl["n"]
            cy = cl["sy"] / cl["n"]
            if abs(px_x - cx) <= 90 and abs(px_y - cy) <= 90:
                cl["sx"] += px_x
                cl["sy"] += px_y
                cl["n"] += 1
                matched = True
                break
        if not matched:
            clusters.append({"sx": float(px_x), "sy": float(px_y), "n": 1.0})

    # Keep substantial orb clusters (>= 8 sampled pixels -> ~280+ raw pixels), largest first
    clusters = [c for c in clusters if c["n"] >= 8]
    clusters.sort(key=lambda c: -c["n"])
    out: List[Tuple[int, int]] = []
    for cl in clusters[:max_orbs]:
        cx = max(480, min(1900, int(round(cl["sx"] / cl["n"]))))
        cy = max(400, min(810, int(round(cl["sy"] / cl["n"]))))
        out.append((cx, cy))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RAM-only TFT Mobile vision & OCR inspector (writes zero image files)."
    )
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="ADB device serial")
    parser.add_argument(
        "--no-overlay-ocr",
        action="store_true",
        help="Disable full-screen TSV OCR on overlays for fast probe mode",
    )
    parser.add_argument(
        "--scout",
        action="store_true",
        help="Also run measure_enemy_board() on the captured frame",
    )
    parser.add_argument(
        "--dump-tsv",
        action="store_true",
        help="Print raw full-screen TSV words (conf >= 40)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    img, buf, w, h = grab_frame_ram(args.serial)
    t_grab = (time.perf_counter() - t0) * 1000.0
    if img is None or buf is None:
        print(json.dumps({"error": "grab_frame_ram failed", "grab_ms": round(t_grab, 1)}))
        return 1

    res = classify_and_parse(img, buf, w, h, full_ocr_on_overlay=not args.no_overlay_ocr)
    res["grab_ms"] = round(t_grab, 1)
    res["total_ms"] = round(t_grab + res["parse_ms"], 1)

    if args.scout:
        res["enemy_board"] = measure_enemy_board(img, buf, w)

    if args.dump_tsv:
        res["tsv_words"] = ocr_full_tsv(img, psm=11, invert=True, min_conf=40.0)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
