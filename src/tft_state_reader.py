#!/usr/bin/env python3
"""
tft_state_reader.py — Persistent daemon UE5 memory state reader (zero-OCR).

Runs `/data/local/tmp/tft_state daemon` over a persistent `adb shell` pipe so
each tick reads live UE5 ViewModels + TFTArmy Board/Bench units in ~10-25ms
(instead of spawning a new adb process each tick).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG = os.environ.get("TFT_PACKAGE", "com.riotgames.league.teamfighttacticsvn")
LOCAL_BIN = Path(os.environ.get("TFT_STATE_BIN", str(REPO_ROOT / "native" / "tft_state")))
OFFSETS_JSON = Path(os.environ.get("TFT_OFFSETS_JSON", str(REPO_ROOT / "native" / "offsets.json")))
DEVICE_BIN = "/data/local/tmp/tft_state"


def detect_adb_serial(explicit: Optional[str] = None) -> str:
    """Return explicit serial, TFT_ADB_SERIAL env var, or first online ADB device."""
    if explicit:
        return explicit
    env_serial = os.environ.get("TFT_ADB_SERIAL", "").strip()
    if env_serial:
        return env_serial
    try:
        out = subprocess.check_output(
            ["adb", "devices"],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        for line in out.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                return parts[0]
    except Exception:
        pass
    return ""

AUGMENT_CENTERS = [[760, 590], [1260, 590], [1760, 590]]
ANVIL_CENTERS_4 = [[945, 270], [1255, 270], [1565, 270], [1870, 270]]
ANVIL_CENTERS_3 = [[1255, 270], [1565, 270], [1870, 270]]
ANVIL_CENTERS_2 = [[1255, 270], [1565, 270]]


def world_to_screen(
    pos: Optional[list[float]],
    cam: Optional[dict[str, Any]],
    w: int = 2340,
    h: int = 1080,
    z_bias: float = 0.0,
) -> Optional[list[int]]:
    """Project UE5 3D world coords -> 2340x1080 screen XY using MaintainYFOV (16:9 baseline)."""
    if not pos or len(pos) < 3 or not cam:
        return None
    loc = cam.get("loc")
    rot = cam.get("rot")
    fov = float(cam.get("fov") or 0.0)
    if not loc or not rot or fov <= 10.0 or fov >= 170.0:
        return None
    pitch, yaw, roll = math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2])
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    sr, cr = math.sin(roll), math.cos(roll)
    fwd = (cp * cy, cp * sy, sp)
    right = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp)
    up = (-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp)
    dx = float(pos[0]) - float(loc[0])
    dy = float(pos[1]) - float(loc[1])
    dz = (float(pos[2]) + z_bias) - float(loc[2])
    vx = dx * right[0] + dy * right[1] + dz * right[2]
    vy = dx * up[0] + dy * up[1] + dz * up[2]
    vz = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
    if vz < 1.0:
        return None
    focal = ((h * (16.0 / 9.0)) / 2.0) / math.tan(math.radians(fov / 2.0))
    sx = int(round((w / 2.0) + vx * focal / vz))
    sy_px = int(round((h / 2.0) - vy * focal / vz))
    if -400 <= sx <= w + 400 and -300 <= sy_px <= h + 300:
        return [max(10, min(w - 10, sx)), max(10, min(h - 10, sy_px))]
    return None


def _load_offsets() -> tuple[str, str]:
    if OFFSETS_JSON.exists():
        try:
            d = json.loads(OFFSETS_JSON.read_text(encoding="utf-8"))
            fn = d.get("fnamepool")
            gu = d.get("guobjectarray")
            if fn and gu:
                return str(fn), str(gu)
        except Exception:
            pass
    return "0xba54c80", "0xbaa8a60"


class TFTMemoryReader:
    """Fast persistent-daemon external memory reader."""

    def __init__(self, serial: Optional[str] = None) -> None:
        self.serial = detect_adb_serial(serial)
        self._bin_ready = False
        self._proc: Optional[subprocess.Popen] = None

    def _adb_cmd(self, *args: str) -> list[str]:
        if self.serial:
            return ["adb", "-s", self.serial, *args]
        return ["adb", *args]

    def _exec(self, cmd: str, timeout: int = 8) -> str:
        try:
            proc = subprocess.run(
                self._adb_cmd("exec-out", cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
            )
            return proc.stdout or ""
        except Exception:
            return ""

    def ensure_binary(self) -> bool:
        if self._bin_ready:
            return True
        chk = self._exec(f"[ -x {DEVICE_BIN} ] && echo OK", timeout=5).strip()
        if chk == "OK":
            self._bin_ready = True
            return True
        if not LOCAL_BIN.exists():
            return False
        try:
            subprocess.run(
                self._adb_cmd("push", str(LOCAL_BIN), DEVICE_BIN),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
            self._exec(f"chmod +x {DEVICE_BIN}", timeout=5)
            self._bin_ready = True
            return True
        except Exception:
            return False

    def _ensure_daemon(self) -> Optional[subprocess.Popen]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self.ensure_binary():
            return None
        fn_off, gu_off = _load_offsets()
        try:
            self._proc = subprocess.Popen(
                self._adb_cmd("shell", f"{DEVICE_BIN} daemon --offsets {fn_off} {gu_off}"),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return self._proc
        except Exception:
            self._proc = None
            return None

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def read_raw(self, rescan: bool = False) -> Optional[dict[str, Any]]:
        cmd = "rescan\n" if rescan else "read\n"
        for attempt in range(2):
            proc = self._ensure_daemon()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None
            try:
                proc.stdin.write(cmd)
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise EOFError("daemon EOF")
                data = json.loads(line.strip())
                if "error" in data:
                    return None
                return data
            except Exception:
                self.close()
                if attempt == 1:
                    return None
        return None

    def parse_state(self, catalog: Any = None, rescan: bool = False) -> Optional[dict[str, Any]]:
        """Return a `vision_ram.classify_and_parse()`-compatible dict directly from RAM."""
        t0 = time.perf_counter()
        raw = self.read_raw(rescan=rescan)
        if not raw:
            return None

        raw_stage = int(raw.get("stage", 0) or 0)
        raw_round = int(raw.get("round", 0) or 0)
        if not rescan and (
            raw_stage > 9
            or raw_round > 8
            or (raw_stage <= 0 and int(raw.get("lobby_state", -1)) in (4, 5) and not raw.get("is_viewing_lobby") and not raw.get("in_matchmaking"))
            or (1 <= raw_stage <= 9 and int(raw.get("team_size", 0) or 0) > 0 and not (raw.get("units") or []))
        ):
            rescanned = self.read_raw(rescan=True)
            if rescanned:
                raw = rescanned
                raw_stage = int(raw.get("stage", 0) or 0)
                raw_round = int(raw.get("round", 0) or 0)
        stage_n = raw_stage if (1 <= raw_stage <= 9 and 1 <= raw_round <= 8) else 0
        round_n = raw_round if stage_n > 0 else 0
        stage_str = f"{stage_n}-{round_n}" if stage_n > 0 else None
        gold = raw.get("gold", -1)
        gold = int(gold) if isinstance(gold, int) and gold >= 0 else None
        level = raw.get("level", -1)
        level = int(level) if isinstance(level, int) and level > 0 else None
        xp = int(raw.get("xp", 0) or 0)
        xp_max = int(raw.get("xp_max", 0) or 0)
        xp_text = f"{xp}/{xp_max}" if xp_max > 0 else None
        hp = raw.get("hp", -1)
        hp = int(hp) if isinstance(hp, int) and hp >= 0 else None
        raw_standing = int(raw.get("standing", 0) or 0)
        standing = raw_standing if 1 <= raw_standing <= 8 else 0

        aug_raw = raw.get("augments") or []
        in_mm = bool(raw.get("in_matchmaking"))
        mm_state = int(raw.get("matchmaking_state", -1))
        lobby_state = int(raw.get("lobby_state", -1))
        viewing_lobby = bool(raw.get("is_viewing_lobby"))
        level_loading = bool(raw.get("level_loading"))
        is_complete = bool(raw.get("is_game_complete"))
        shop_visible = bool(raw.get("shop_visible"))
        shop_open = bool(raw.get("shop_open"))
        carousel_vis = bool(raw.get("carousel_visible"))
        armory_vis = bool(raw.get("armory_visible"))
        armory_open = bool(raw.get("armory_open"))
        dlg = raw.get("dialog") or {}
        dlg_active = bool(dlg.get("active"))

        # ETFTLobbyState: 0=EndOfGameInterstitial, 1=EndOfGameSummary, 2=Frontend,
        # 3=Hub, 4=InGame, 5=Matchmaking, 6=Reconnect, 7=SoloMode, 8=SocialMode
        if dlg_active:
            screen = "dialog_popup"
        elif level_loading:
            screen = "loading"
        elif in_mm and mm_state in (2, 3):
            screen = "match_found"
        elif stage_n <= 0 and lobby_state in (0, 1):
            screen = "post_game"
        elif stage_n <= 0 and (lobby_state in (2, 3)):
            screen = "home_lobby"
        elif stage_n <= 0 and lobby_state == 5 and not viewing_lobby and not in_mm:
            screen = "loading"
        elif stage_n <= 0 and (lobby_state in (5, 7, 8) or viewing_lobby):
            screen = "normal_lobby"
        elif 1 <= standing <= 8 and is_complete and raw.get("has_eog_summary"):
            screen = "post_game"
        elif 1 <= standing <= 8 and not viewing_lobby:
            screen = "eliminated_modal"
        elif len(aug_raw) >= 2 and not raw.get("augment_locked"):
            screen = "augment_choice"
        elif stage_n > 0 and armory_vis:
            screen = "item_anvil"
        elif stage_n > 0:
            if carousel_vis and not shop_visible and (
                (stage_n == 1 and round_n == 1) or round_n == 4
            ):
                screen = "carousel"
            else:
                screen = "planning_board"
        else:
            screen = "home_lobby" if lobby_state in (2, 3) else ("normal_lobby" if viewing_lobby else "unknown")

        # Shop slots
        shop_out: list[dict[str, Any]] = []
        raw_shop = raw.get("shop") or []
        for idx in range(5):
            item = raw_shop[idx] if idx < len(raw_shop) else {}
            cname = (item.get("name") or "").strip()
            bought = (not cname) or bool(item.get("blocked", False))
            en_name = None
            api_name = None
            cost = None
            if cname:
                if catalog is not None:
                    m = catalog.match_champion(cname)
                    if m:
                        en_name = m["en_name"]
                        api_name = m["apiName"]
                        cost = m.get("cost")
                if en_name is None:
                    en_name = cname
                    cost = int(item.get("rarity", 1) or 1)
            sx = float(item.get("x", 0.0) or 0.0)
            sy = float(item.get("y", 0.0) or 0.0)
            shop_out.append({
                "slot": idx,
                "raw_text": cname,
                "en_name": en_name,
                "apiName": api_name,
                "cost": cost,
                "bought": bought,
                "can_buy": bool(item.get("can_buy", False)),
                "center": [int(round(sx)), int(round(sy))] if sx > 100 and sy > 50 else None,
            })

        # Augment choices
        aug_out: list[dict[str, Any]] = []
        for i, a in enumerate(aug_raw[:3]):
            aname = (a.get("name") or "").strip()
            m = catalog.match_augment(aname) if (catalog is not None and aname) else None
            cx, cy = AUGMENT_CENTERS[i] if i < len(AUGMENT_CENTERS) else [1260, 590]
            aug_out.append({
                "slot": i,
                "center": [cx, cy],
                "raw_text": aname,
                "en_name": m["en_name"] if m else (aname or None),
                "apiName": m["apiName"] if m else None,
                "rarity": m["rarity"] if m else None,
                "score": m["score"] if m else 0.0,
            })

        # Armory / Item Anvil choices (live-calibrated 2340x1080 top-bar coordinates!)
        raw_armory = (raw.get("armory") or [])[:4]
        anvil_centers = (
            ANVIL_CENTERS_2 if len(raw_armory) == 2 else (ANVIL_CENTERS_3 if len(raw_armory) == 3 else ANVIL_CENTERS_4)
        )
        anvil_out: list[dict[str, Any]] = []
        for i, a in enumerate(raw_armory):
            aname = (a.get("name") or "").strip()
            cx, cy = anvil_centers[i] if i < len(anvil_centers) else [1255, 270]
            anvil_out.append({
                "slot": i,
                "center": [cx, cy],
                "raw_text": aname,
                "en_name": aname or None,
            })

        # Active Traits
        traits_out: list[dict[str, Any]] = []
        for t in (raw.get("traits") or []):
            tname = (t.get("name") or "").strip()
            if not tname:
                continue
            traits_out.append({
                "en_name": tname,
                "count": int(t.get("units", 0) or 0),
                "prestige": int(t.get("prestige", 0) or 0),
                "next_tier": int(t.get("next_tier", 0) or 0),
            })

        cam = raw.get("camera") if isinstance(raw.get("camera"), dict) else None

        # Canonicalize item names / DA_* apiNames / T_UI_Icon_* / VI FText without fuzzy mis-mapping
        def _canon_item_name(raw_nm: str) -> str:
            nm = (raw_nm or "").strip()
            if not nm or catalog is None:
                return nm
            cand = nm
            for pfx in ("T_UI_Icon_", "T_Icon_", "Icon_"):
                if cand.startswith(pfx):
                    cand = cand[len(pfx):]
                    break
            for q in (nm, cand):
                it_rec = catalog.match_item(q)
                if it_rec and float(it_rec.get("score") or 0.0) >= 0.92:
                    return it_rec.get("en_name") or nm
            return nm

        NON_CHAMP_DATA_KWS = (
            "oceansong19_", "demonvision", "infernalidol", "trainingdummy", "targetdummy",
            "goldenegg", "magicegg", "bluegolem", "thetower", "anvil",
            "baronnashor19_accord", "baronnashor19_banjo", "baronnashor19_drum",
            "baronnashor19_riftherald", "baronnashor19_trumpet",
            "baronnashor_accord", "baronnashor_drum", "baronnashor_riftherald", "baronnashor_trumpet",
        )

        def _resolve_unit_data(dname: str) -> tuple[Optional[str], Optional[str], Optional[int], list[str], str]:
            dn = (dname or "").strip()
            short = dn.removeprefix("DA_")
            while short and short[-1].isdigit():
                short = short[:-1]
            api_nm: Optional[str] = dn if dn.startswith("DA_") else None
            if not dn or catalog is None:
                return (short or None), api_nm, None, [], short
            dlow = dn.lower()
            if any(kw in dlow for kw in NON_CHAMP_DATA_KWS):
                return (short or None), api_nm, None, [], short
            stem = dn
            for pfx in ("DA_", "TFT19_", "TFT_"):
                if stem.startswith(pfx):
                    stem = stem[len(pfx):]
                    break
            cands: list[str] = []
            for q in (
                short,
                stem,
                stem.split("19_")[0],
                short.removesuffix("KDA"),
                short.removesuffix("RisingStar"),
                short.removesuffix("Indie"),
                short.removesuffix("Superstar"),
                stem.split("_")[0],
            ):
                qc = q.strip("_")
                while qc and qc[-1].isdigit():
                    qc = qc[:-1]
                if qc and qc not in cands:
                    cands.append(qc)
            for qc in cands:
                rec = catalog.champ_by_key.get(qc.lower()) or catalog.match_champion(qc)
                if rec and float(rec.get("score", 1.0) or 1.0) >= 0.86:
                    return (
                        rec.get("en_name") or short or None,
                        rec.get("apiName") or api_nm,
                        rec.get("cost"),
                        list(rec.get("traits") or []),
                        short,
                    )
            return (short or None), api_nm, None, [], short

        # Board & Bench Units (compute exact row/col from deterministic TFTArmyActor slot)
        units_out: list[dict[str, Any]] = []
        for u in (raw.get("units") or []):
            loc = int(u.get("loc", 0) or 0)
            slot = int(u.get("slot", -1))
            if loc == 1 and 0 <= slot < 28:
                row, col = slot // 7, slot % 7
            elif loc == 2 and 0 <= slot < 12:
                row, col = -1, slot
            else:
                row, col = -1, -1
            data_name = (u.get("data") or "").strip()
            en_name, api_name, _ucost, _utraits, _short = _resolve_unit_data(data_name)
            upos = u.get("pos")
            units_out.append({
                "location": "board" if loc == 1 else ("bench" if loc == 2 else "other"),
                "slot": slot,
                "row": row,
                "col": col,
                "actor": u.get("actor"),
                "pos": upos,
                "screen_xy": world_to_screen(upos, cam, z_bias=40.0),
                "stars": int(u.get("stars", 1) or 1),
                "hp": round(float(u["hp"]), 1) if u.get("hp") is not None else None,
                "max_hp": round(float(u["max_hp"]), 1) if u.get("max_hp") is not None else None,
                "shield": round(float(u["shield"]), 1) if u.get("shield") is not None else None,
                "mana": round(float(u["mana"]), 1) if u.get("mana") is not None else None,
                "max_mana": round(float(u["max_mana"]), 1) if u.get("max_mana") is not None else None,
                "items": [_canon_item_name(str(x)) for x in (u.get("items") or []) if x and str(x) != "None"],
                "apiName": api_name,
                "en_name": en_name,
                "data": data_name,
            })

        # Grid slots (world + live screen projection)
        board_slots_out: list[dict[str, Any]] = []
        for s in (raw.get("board_slots") or []):
            idx_s = int(s.get("slot", -1))
            spos = s.get("pos")
            board_slots_out.append({
                "slot": idx_s,
                "row": idx_s // 7 if idx_s >= 0 else -1,
                "col": idx_s % 7 if idx_s >= 0 else -1,
                "pos": spos,
                "screen_xy": world_to_screen(spos, cam, z_bias=20.0),
            })
        bench_slots_out: list[dict[str, Any]] = []
        for s in (raw.get("bench_slots") or []):
            idx_s = int(s.get("slot", -1))
            spos = s.get("pos")
            bench_slots_out.append({
                "slot": idx_s,
                "pos": spos,
                "screen_xy": world_to_screen(spos, cam, z_bias=25.0),
            })

        items_canon: list[str] = [
            _canon_item_name(str(x))
            for x in (raw.get("items") or [])
            if x and str(x).strip()
        ]

        # Unequipped Item Actors (2x5 safe drawer layout fallback + actor pointers for RPC)
        item_actors_out: list[dict[str, Any]] = []
        _item_xs = [185, 282]
        _item_ys = [205, 310, 415, 520, 625]
        for it in (raw.get("item_actors") or []):
            islot = int(it.get("slot", 0) or 0)
            ipos = it.get("pos")
            scr = world_to_screen(ipos, cam) if (ipos and (abs(ipos[0]) > 1.0 or abs(ipos[1]) > 1.0)) else None
            if scr is None and 0 <= islot < 10:
                scr = [_item_xs[islot % 2], _item_ys[islot // 2]]
            raw_inm = (it.get("name") or "").strip()
            item_actors_out.append({
                "slot": islot,
                "actor": it.get("actor"),
                "name": _canon_item_name(raw_inm),
                "raw_name": raw_inm,
                "pos": ipos,
                "screen_xy": scr,
            })

        # Active Orbs / Burst Gold Coins / Loot Actors (every Class TFTLoot subclass)
        loots_out: list[dict[str, Any]] = []
        for lt in (raw.get("loots") or []):
            lpos = lt.get("pos")
            loots_out.append({
                "actor": lt.get("actor"),
                "kind": (lt.get("kind") or "").strip(),
                "pos": lpos,
                "screen_xy": world_to_screen(lpos, cam, z_bias=20.0),
            })

        # Carousel Units
        carousel_out: list[dict[str, Any]] = []
        for cu in (raw.get("carousel_units") or []):
            dname = (cu.get("data") or "").strip()
            en_name, _capi, cost, _ctraits, short = _resolve_unit_data(dname)
            cpos = cu.get("pos")
            carousel_out.append({
                "actor": cu.get("actor"),
                "claimed": bool(cu.get("claimed", False)),
                "data": dname,
                "en_name": en_name or short or None,
                "cost": cost,
                "items": [_canon_item_name(str(x)) for x in (cu.get("items") or []) if x and str(x) != "None"],
                "pos": cpos,
                "screen_xy": world_to_screen(cpos, cam, z_bias=35.0),
            })

        # Scoreboard (including zero-tap enemy board units!)
        sb_raw = raw.get("scoreboard") or []
        sb_out: list[dict[str, Any]] = []
        alive_cnt = 0
        for p in sb_raw:
            php = int(p.get("hp", 0) or 0)
            if php > 0:
                alive_cnt += 1
            bunits_out: list[dict[str, Any]] = []
            for bu in (p.get("board_units") or []):
                bslot = int(bu.get("slot", -1))
                dname = (bu.get("data") or "").strip()
                en_name, _bapi, _bcost, traits_u, short = _resolve_unit_data(dname)
                bunits_out.append({
                    "slot": bslot,
                    "row": bslot // 7 if 0 <= bslot < 28 else -1,
                    "col": bslot % 7 if 0 <= bslot < 28 else -1,
                    "stars": int(bu.get("stars", 1) or 1),
                    "hp": round(float(bu["hp"]), 1) if bu.get("hp") is not None else None,
                    "max_hp": round(float(bu["max_hp"]), 1) if bu.get("max_hp") is not None else None,
                    "shield": round(float(bu["shield"]), 1) if bu.get("shield") is not None else None,
                    "mana": round(float(bu["mana"]), 1) if bu.get("mana") is not None else None,
                    "max_mana": round(float(bu["max_mana"]), 1) if bu.get("max_mana") is not None else None,
                    "items": [_canon_item_name(str(x)) for x in (bu.get("items") or []) if x and str(x) != "None"],
                    "data": dname,
                    "en_name": en_name or short or None,
                    "traits": traits_u,
                })
            bench_units_out: list[dict[str, Any]] = []
            for bcu in (p.get("bench_units") or []):
                bcslot = int(bcu.get("slot", -1))
                dname = (bcu.get("data") or "").strip()
                en_name, _bapi, _bcost, traits_u, short = _resolve_unit_data(dname)
                bench_units_out.append({
                    "slot": bcslot,
                    "stars": int(bcu.get("stars", 1) or 1),
                    "items": [_canon_item_name(str(x)) for x in (bcu.get("items") or []) if x and str(x) != "None"],
                    "data": dname,
                    "en_name": en_name or short or None,
                    "traits": traits_u,
                })
            cstatus_i = int(p.get("combat_status", 0) or 0)
            sb_out.append({
                "name": (p.get("name") or "").strip(),
                "hp": php,
                "level": int(p.get("level", 0) or 0),
                "streak": int(p.get("streak", 0) or 0),
                "is_local": bool(p.get("is_local", False)),
                "combat_status": cstatus_i,
                "possible_next_match": (cstatus_i == 4),  # ETFTPlayerCombatStatus::PossibleNextMatch (Crossed Swords)
                "bench_size": int(p.get("bench_size", 0) or 0),
                "board_size": int(p.get("board_size", 0) or 0),
                "board_units": bunits_out,
                "bench_units": bench_units_out,
            })

        # Combat Recap (TFTCombatRecapViewModel: per-unit damage/blocked/healed/shielded for local & opponent)
        def _parse_recap_army(army_raw: Any) -> Optional[dict[str, Any]]:
            if not isinstance(army_raw, dict):
                return None
            units_r: list[dict[str, Any]] = []
            for ru in (army_raw.get("units") or []):
                if not isinstance(ru, dict):
                    continue
                rname = str(ru.get("name") or "").strip()
                ricon = str(ru.get("icon") or "").strip()
                en_r: Optional[str] = None
                if rname and catalog is not None:
                    m_r = catalog.match_champion(rname)
                    if m_r and float(m_r.get("score", 1.0) or 1.0) >= 0.85:
                        en_r = m_r.get("en_name")
                if not en_r and ricon:
                    m_ico = re.search(r"T_\d+_([A-Za-z0-9]+?)_", ricon)
                    if m_ico:
                        en_r, _, _, _, _ = _resolve_unit_data(m_ico.group(1))
                en_r = en_r or rname or ricon or None
                dm = max(0, int(ru.get("dmg_magic", 0) or 0))
                dp = max(0, int(ru.get("dmg_phys", 0) or 0))
                dt = max(0, int(ru.get("dmg_true", 0) or 0))
                bm = max(0, int(ru.get("blk_magic", 0) or 0))
                bp = max(0, int(ru.get("blk_phys", 0) or 0))
                hl = max(0, int(ru.get("healed", 0) or 0))
                sh = max(0, int(ru.get("shielded", 0) or 0))
                rk = int(ru.get("rank", 0) or 0)
                units_r.append({
                    "en_name": en_r,
                    "name": rname,
                    "stars": int(ru.get("stars", 1) or 1),
                    "dmg_magic": dm,
                    "dmg_phys": dp,
                    "dmg_true": dt,
                    "dmg_total": dm + dp + dt,
                    "blk_magic": bm,
                    "blk_phys": bp,
                    "blk_total": bm + bp,
                    "healed": hl,
                    "shielded": sh,
                    "rank": rk,
                })
            units_r.sort(key=lambda x: (-x["dmg_total"], x["rank"]))
            return {
                "name": str(army_raw.get("name") or "").strip(),
                "level": int(army_raw.get("level", 0) or 0),
                "hp": int(army_raw.get("hp", 0) or 0),
                "combat_status": int(army_raw.get("combat_status", 0) or 0),
                "total_dmg": sum(x["dmg_total"] for x in units_r),
                "units": units_r,
            }

        cr_raw = raw.get("combat_recap") if isinstance(raw.get("combat_recap"), dict) else None
        combat_recap_out: Optional[dict[str, Any]] = None
        if cr_raw is not None:
            loc_cr = _parse_recap_army(cr_raw.get("local"))
            opp_cr = _parse_recap_army(cr_raw.get("opponent"))
            if loc_cr or opp_cr:
                combat_recap_out = {
                    "vis": bool(cr_raw.get("vis", False)),
                    "local": loc_cr,
                    "opponent": opp_cr,
                }

        # Live In-Game Error / Notification Toasts (TFTToastsViewModel + TFTToastSubsystem)
        TOAST_MESSAGES: dict[str, tuple[str, bool]] = {
            "DA_Toast_Item_Invalid": ("Item not valid on target. Check item description to equip appropriately.", True),
            "DA_AlreadyHasTrait": ("Champion already has that trait!", True),
            "DA_Toast_Item_BoardOnly": ("Item must be equipped to a champion on the board.", True),
            "DA_Toast_Item_CannotUseInCombat": ("Cannot be used on champions in combat.", True),
            "DA_Toast_Item_BenchFull": ("Your bench is full! Sell or move a champion.", True),
            "DA_Toast_Item_BenchFull_Orb": ("Loot contains more items than your bench can allow.", True),
            "DA_Toast_Item_Overflowed": ("You have too many items on your bench! Combine or equip some to see the rest.", True),
            "DA_Toast_Item_WrongCost1": ("Use on a 1-cost champion!", True),
            "DA_Toast_Item_WrongCost3": ("Use on a 1, 2 or 3-cost champion!", True),
            "DA_MustBeOnISChamp": ("Use that on an Ionic Spark champion.", True),
            "DA_MustBeOnISChamp3C": ("Use on a 1, 2 or 3-cost Ionic Spark champion.", True),
            "DA_MustBeOnHeavenscale": ("Use that on a Gu Feng champion.", True),
            "DA_Bard19_UniqueItem_MustBeOnBard": ("This item can only be equipped to Bard.", True),
            "DA_Bard19_UniqueItem_PlanningOnly": ("This item can only be equipped during the planning phase.", True),
            "DA_DrMundo19_UniqueTrait_ContratItem_IsMundoToast": ("MUNDO HAS NO TALENT! NO CONTRACT", True),
            "DA_DrMundo19_UniqueTrait_ContratItem_AlreadyContractedToast": ("This champion is already under contract.", True),
            "DA_Heartsteel19_SelectorMustBeOnHeartsteelChamp": ("Use the Bias selector on a Heartsteel champion.", True),
            "DA_Heartsteel19_SelectorToast_ThatChampionIsAlreadyBiased": ("This champion is already your Bias.", True),
            "DA_MasterworkUpgrade_Toast_NoValidItemsToUpgrade": ("This champion has no upgradeable items.", True),
            "DA_ItemRemover_Toast_NoValidItemsToRemove": ("Use that on a champion with at least 1 item.", True),
            "DA_CannotBeBrokenApart": ("That item cannot be broken apart.", True),
            "DA_Toast_Item_NoReforge": ("That item cannot be reforged.", True),
            "DA_Toast_Item_CannotSell": ("That unit cannot be sold.", True),
            "DA_Toast_Army_NoTeamCapacity": ("You can't exceed the maximum team size. To increase your team size, buy XP!", True),
            "DA_Toast_Army_NoTeamCapacitySwap": ("This unit requires extra team slots!", True),
            "DA_Toast_Frontend_ErrorLoading": ("COULDN'T LOAD CONTENT: Something happened on our end, try again later", True),
            "DA_IonicSpark19_Breadcrumb_CannotSign": ("invalid signer! Place a new champion in the fansign hex!", True),
        }
        toast_raw = raw.get("toast") if isinstance(raw.get("toast"), dict) else {}
        t_last_id = re.sub(r"_\d+$", "", str(toast_raw.get("last_id") or "").strip())
        t_active = bool(toast_raw.get("active", False))
        t_hdr = str(toast_raw.get("header") or "").strip()
        t_body = str(toast_raw.get("body") or "").strip()
        known_msg, known_err = TOAST_MESSAGES.get(t_last_id, ("", False))
        eff_msg = t_body or known_msg
        is_err_toast = bool(
            known_err
            or any(
                kw in eff_msg.lower()
                for kw in ("not valid", "cannot", "can't", "bench is full", "too many items", "already has", "use on a", "use that on", "no valid", "no upgradeable")
            )
        )
        toast_out = {
            "active": t_active,
            "style": int(toast_raw.get("style", 0) or 0),
            "header": t_hdr,
            "body": t_body,
            "last_id": t_last_id,
            "last_pkg": str(toast_raw.get("last_pkg") or "").strip(),
            "last_owner": str(toast_raw.get("last_owner") or "0x0"),
            "resolved_message": eff_msg,
            "is_error": is_err_toast if (t_active or t_last_id) else False,
        }

        parse_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "screen": screen,
            "source": "memory",
            "probes": {},
            "shop_open": shop_open,
            "shop_visible": shop_visible,
            "shop_locked": bool(raw.get("shop_locked", False)),
            "can_buy_xp": bool(raw.get("can_buy_xp", False)),
            "can_reroll": bool(raw.get("can_reroll", False)),
            "stage": stage_str,
            "timer": int(round(float(raw.get("timer_remaining", 0.0) or 0.0))),
            "gold": gold,
            "level": level,
            "xp_text": xp_text,
            "team_size": int(raw.get("team_size", 0) or 0),
            "team_size_max": int(raw.get("team_size_max", 0) or 0),
            "streak": int(raw.get("streak", 0) or 0),
            "shop": shop_out,
            "units": units_out,
            "board_grid": raw.get("board_grid"),
            "bench_grid": raw.get("bench_grid"),
            "board_slots": board_slots_out,
            "bench_slots": bench_slots_out,
            "buff_slots": list(raw.get("buff_slots") or []),
            "encounter": raw.get("encounter") or None,
            "active_traits": traits_out,
            "items": items_canon,
            "item_actors": item_actors_out,
            "loots": loots_out,
            "carousel_units": carousel_out,
            "carousel_state": raw.get("carousel_state") if isinstance(raw.get("carousel_state"), dict) else None,
            "camera": cam,
            "scoreboard": sb_out,
            "combat_recap": combat_recap_out,
            "self_hp": hp,
            "alive_count": alive_cnt if sb_out else (8 if stage_n > 0 else 0),
            "buttons": {},
            "placement": standing if standing > 0 else None,
            "is_game_complete": bool(is_complete),
            "augments": aug_out,
            "anvil_items": anvil_out,
            "armory_visible": armory_vis,
            "armory_open": armory_open,
            "dialog": dlg if dlg_active else None,
            "lobby_state": lobby_state,
            "combat_status": int(raw.get("combat_status", 0) or 0),
            "in_matchmaking": in_mm,
            "matchmaking_state": mm_state,
            "toast": toast_out,
            "parse_ms": parse_ms,
        }


if __name__ == "__main__":
    rdr = TFTMemoryReader()
    try:
        st = rdr.parse_state(catalog=None)
        print(json.dumps(st, indent=2, ensure_ascii=False))
    finally:
        rdr.close()
