#!/usr/bin/env python3
"""
Intelligent RAM-only TFT Mobile (VN) AI Pilot & Training Data Collector.

Combines:
- `vision_ram.py`: 100% RAM-only RGBA capture + parallel Tesseract OCR (0 image files).
- `brain.py` + `strategy_set19.json`: Challenger Set 19 decision engine.
- `ui_coordinates.json`: calibrated 2340x1080 coordinates & OCR crop boxes.
- Incremental device `TFT.log` synchronization (phases, purchases, combat victories).
- Battery & thermal safety guards (`temp >= 46°C` or `battery <= 12%` unplugged).

Logs rich decision telemetry into `logs/smart_telemetry_<match_id>.jsonl`
and filtered Unreal logs into `logs/tftlog_<match_id>.log`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import py_compile
import random
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import vision_ram
from brain import TFTBrain, parse_stage, _norm as _brain_norm
try:
    from device_guard import DeviceGuard
except Exception:
    DeviceGuard = None  # type: ignore
try:
    from native.tft_state_reader import TFTMemoryReader
except Exception:
    TFTMemoryReader = None  # type: ignore

DEFAULT_SERIAL = vision_ram.DEFAULT_SERIAL
LOG_DIR = BASE_DIR / "logs"
PID_FILE = LOG_DIR / "smart_autoplay.pid"
UI_COORDS_PATH = (BASE_DIR / "config" / "ui_coordinates.json") if (BASE_DIR / "config" / "ui_coordinates.json").exists() else (BASE_DIR / "ui_coordinates.json")

DEVICE_TFT_LOG = (
    "/sdcard/Android/data/com.riotgames.league.teamfighttacticsvn/"
    "files/UnrealGame/TFT/TFT/Saved/Logs/TFT.log"
)
TFT_LOG_FILTER = (
    r"Phase\[|Carousel|AugmentChoice|Unit\.Purchase|UnitCombatVictory|Encounter|"
    r"EndOfGame|GameOver|Placement|PostGame|Scoreboard|EOG|TFT_Set19|DA_[A-Za-z0-9_]+"
)

PHASE_RE = re.compile(r"Phase\[ETFTPhaseType::(\w+)\]")
PURCHASE_RE = re.compile(r"Audio\.Event\.VO\.Unit\.Purchase\] Actor\[[^\]]+\{(DA_[A-Za-z0-9_]+)\}")
VICTORY_RE = re.compile(r"UnitCombatVictory\] Actor\[[^\]]+\{(DA_[A-Za-z0-9_]+)\}")
ENCOUNTER_VO_RE = re.compile(r"MS_VO_([A-Za-z0-9_]+?)19?_Encounter")
ENCOUNTER_DA_RE = re.compile(r"\b(DA_19_[A-Za-z0-9_]+)\b")

ENCOUNTER_CHAMP_MAP: Dict[str, str] = {
    "akalikda": "DA_19_PrismaticOpener",
    "akali": "DA_19_PrismaticOpener",
    "janna": "DA_19_CheaperLevels",
    "illaoi": "DA_19_GoldSubscription",
    "teemo": "DA_19_RerollSubscription",
    "mel": "DA_19_GoldenGala",
    "rakan": "DA_19_PrismaticParty",
    "jinx": "DA_19_AnvilComponents",
    "ekko": "DA_19_Encounter_CompletedAnvil",
    "malzahar": "DA_19_CrescendoEncounter",
    "smeech": "DA_19_EmblemEnsemble",
    "rell": "DA_19_GoldenFinale",
    "ahri": "DA_19_GoldenPrelude",
    "nunu": "DA_19_LastAugmentPrismatic",
    "gwen": "DA_19_SalvagerEncounter",
    "braum": "DA_19_StimmyEncounter",
    "kobuko": "DA_19_UpgradedStart",
}

PVE_STAGES = {"1-2", "1-3", "1-4", "2-7", "3-7", "4-7", "5-7", "6-7"}
POST_PVE_STAGES = {"1-3", "1-4", "2-1", "3-1", "4-1", "5-1", "6-1"}
SCOUT_ROUNDS = {"2-3", "2-6", "3-3", "3-6", "4-3", "4-6", "5-2", "5-5", "6-1", "6-4"}
ITEM_SLAM_ROUNDS = {
    "2-1", "2-3", "2-5", "3-1", "3-3", "3-5",
    "4-1", "4-2", "4-5", "4-7", "5-1", "5-3", "5-5", "6-1", "6-3",
}
CARRY_SLAM_ROUNDS = {"2-1", "3-1", "4-2", "4-7", "5-3", "6-1"}

STOP_REQUESTED = False


def _handle_sig(_signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


# ---------------------------------------------------------------------------
# Safe ADB Shell & Hardware Guard Helpers (always stdin=DEVNULL + timeout)
# ---------------------------------------------------------------------------

def adb_shell(serial: str, cmd: str, capture: bool = False, timeout: int = 10) -> str:
    try:
        proc = subprocess.run(
            ["adb", "-s", serial, "shell", cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=capture,
            timeout=timeout,
        )
        return proc.stdout if capture else ""
    except Exception:
        return ""


# MIUI 14 / Android 13 full-screen edge-gesture safety margins (2340x1080 landscape).
# Starting a swipe/drag at x<165 or x>2175 triggers Android System Back Gesture;
# y>1010 hits the bottom Home pill; y<65 hits notification shade pull-down.
SAFE_SWIPE_X_MIN = 165
SAFE_SWIPE_X_MAX = 2175
SAFE_SWIPE_Y_MIN = 65
SAFE_SWIPE_Y_MAX = 1010


class TFTRPCClient:
    """
    Persistent client for `/data/local/tmp/tft_rpc daemon` talking to the
    in-process UE5 GameThread bridge (via anonymous RpcRing + process_vm_writev).
    Enforces discreet human-like pacing between RPC calls to avoid server-side
    CommandThrottled bursts.
    """

    def __init__(self, serial: str) -> None:
        self.serial = serial
        self._proc: Optional[subprocess.Popen] = None
        self._available: Optional[bool] = None
        self._last_probe_ts: float = 0.0
        self._last_rpc_ts: float = 0.0
        self._last_move_tact_ts: float = 0.0
        self._timer_hint: Optional[int] = None
        self._xp_burst_count: int = 0
        self.stats: Dict[str, Any] = {"ok": 0, "err": 0, "last_err": None, "last_err_ts": 0.0, "last_cmd": None}
        self.recent_errors: List[Dict[str, Any]] = []
        self._unsupported_ops: set[str] = set()

    def _log_err(self, cmd: str, err: str, resp: Any = None) -> None:
        ts = round(time.time(), 3)
        self.stats["err"] += 1
        self.stats["last_err"] = err
        self.stats["last_err_ts"] = ts
        self.stats["last_cmd"] = cmd
        rec = {"ts": ts, "cmd": cmd, "err": err, "resp": resp}
        self.recent_errors.append(rec)
        if len(self.recent_errors) > 20:
            self.recent_errors = self.recent_errors[-20:]
        print(f"[rpc][ERR] cmd='{cmd}' -> {err}", flush=True)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "tft_rpc_errors.log", "a", encoding="utf-8") as ef:
                ef.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def drain_errors(self) -> List[Dict[str, Any]]:
        errs = list(self.recent_errors)
        self.recent_errors.clear()
        return errs

    def _ensure(self) -> Optional[subprocess.Popen]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        try:
            chk = subprocess.run(
                ["adb", "-s", self.serial, "exec-out", "[ -x /data/local/tmp/tft_rpc ] && echo OK"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            )
            if (chk.stdout or "").strip() != "OK":
                self._log_err("ensure", f"binary_missing_or_unexec: {(chk.stdout or '').strip()}")
                return None
            self._proc = subprocess.Popen(
                ["adb", "-s", self.serial, "shell", "su -c '/data/local/tmp/tft_rpc daemon'"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return self._proc
        except Exception as exc:
            self._log_err("ensure", f"popen_exc: {exc}")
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

    def set_timer_hint(self, timer: Optional[int]) -> None:
        self._timer_hint = int(timer) if isinstance(timer, (int, float)) else None

    def _pace(self, verb: str = "", min_gap: float = 0.30, max_gap: float = 0.55) -> None:
        """Human-like action-aware pacing with triangular reaction jitter & natural timer urgency (R&D #135)."""
        t_rem = self._timer_hint
        urgency = 0.65 if (t_rem is not None and t_rem <= 7) else (0.85 if (t_rem is not None and t_rem <= 13) else 1.0)
        # Per-action human timing profiles: (low_s, high_s, apply_urgency)
        profiles = {
            "augment_select": (1.60, 3.10, False),
            "augment_reroll": (0.75, 1.45, False),
            "armory_pick": (1.10, 2.25, False),
            "armory_select": (1.10, 2.25, False),
            "armory_reroll": (0.70, 1.35, False),
            "armory_take_all": (0.85, 1.60, False),
            "custom_trait_btn": (0.45, 0.85, True),
            "match_accept": (1.20, 2.70, False),
            "match_start": (0.85, 1.75, False),
            "dialog_primary": (0.80, 1.65, False),
            "leave_eliminated": (0.90, 1.80, False),
            "leave_eog": (0.90, 1.80, False),
            "shop_roll": (0.46, 0.92, True),
            "shop_buy": (0.30, 0.56, True),
            "shop_exp": (0.24, 0.44, True),
            "shop_lock": (0.28, 0.52, True),
            "shop_sell": (0.34, 0.62, True),
            "move_actor": (0.42, 0.78, True),
            "drag_drop": (0.45, 0.82, True),
            "equip_item": (0.48, 0.88, True),
            "combine_items": (0.48, 0.88, True),
            "scout_player": (0.35, 0.65, True),
            "move_tactician": (0.22, 0.42, False),
        }
        lo, hi, use_urg = profiles.get(verb, (min_gap, max_gap, True))
        if use_urg:
            lo *= urgency
            hi *= urgency
        mode = lo + (hi - lo) * 0.38
        target_gap = random.triangular(lo, hi, mode)
        if verb == "shop_exp":
            self._xp_burst_count += 1
            if self._xp_burst_count % 4 == 0:
                target_gap += random.uniform(0.18, 0.36) * urgency
        else:
            self._xp_burst_count = 0
        now = time.time()
        dt = now - self._last_rpc_ts
        if dt < target_gap:
            time.sleep(target_gap - dt)
        self._last_rpc_ts = time.time()

    def call(self, cmd: str, pace: bool = True) -> Optional[Dict[str, Any]]:
        verb = (cmd.strip().split() or [""])[0]
        if verb and verb in self._unsupported_ops:
            return None
        if pace:
            self._pace(verb)
        for attempt in range(2):
            proc = self._ensure()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None
            try:
                proc.stdin.write(cmd.rstrip("\n") + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise EOFError("tft_rpc EOF")
                res = json.loads(line.strip())
                if isinstance(res, dict) and res.get("ok"):
                    self.stats["ok"] += 1
                    self.stats["last_cmd"] = cmd
                else:
                    err_msg = str(res.get("err") if isinstance(res, dict) else "invalid_resp")
                    if err_msg == "unknown_cmd" and verb:
                        # Cache unsupported RPC verb on older device bridge binary so we don't spam errors
                        self._unsupported_ops.add(verb)
                    else:
                        self._log_err(cmd, err_msg, res)
                    if err_msg in ("bridge_not_ready", "gamethread_timeout") and cmd != "ping":
                        self._available = False
                        self._last_probe_ts = time.time()
                return res
            except Exception as exc:
                self.close()
                if attempt == 1:
                    self._log_err(cmd, f"io_exc: {exc}")
                    return None
        return None

    def is_ready(self) -> bool:
        now = time.time()
        if self._available is not None and (now - self._last_probe_ts) < (30.0 if self._available else 15.0):
            return self._available
        prev = self._available
        self._last_probe_ts = now
        res = self.call("ping", pace=False)
        self._available = bool(res and res.get("ok") and res.get("cmd") not in (None, "0x0"))
        if self._available and not prev:
            print(
                f"[rpc] UE5 GameThread bridge READY: pid={res.get('pid')} "
                f"cmd={res.get('cmd')} tact={res.get('tactician')}",
                flush=True,
            )
        elif not self._available and res and res.get("ok") and res.get("cmd") in (None, "0x0"):
            self._log_err("ping", "cmd_subsystem_null", res)
        return self._available

    def move_actor(self, actor: str, grid: str, slot: int) -> bool:
        if not actor or not grid or grid == "0x0":
            return False
        res = self.call(f"move_actor {actor} {grid} {int(slot)}")
        return bool(res and res.get("ok"))

    def drag_drop(self, dragged_actor: str, dropped_actor: str) -> bool:
        if not dragged_actor or not dropped_actor or dragged_actor == dropped_actor:
            return False
        res = self.call(f"drag_drop {dragged_actor} {dropped_actor}")
        return bool(res and res.get("ok"))

    def equip_item(self, item_actor: str, champ_actor: str) -> bool:
        if not item_actor or not champ_actor:
            return False
        res = self.call(f"equip_item {item_actor} {champ_actor}")
        return bool(res and res.get("ok"))

    def combine_items(self, item1_actor: str, item2_actor: str) -> bool:
        if not item1_actor or not item2_actor:
            return False
        res = self.call(f"combine_items {item1_actor} {item2_actor}")
        return bool(res and res.get("ok"))

    def move_tactician(
        self,
        x: float,
        y: float,
        z: float,
        min_interval_s: float = 0.55,
        jitter: float = 10.0,
    ) -> bool:
        now = time.time()
        if (now - self._last_move_tact_ts) < min_interval_s:
            return False
        jx = float(x) + (random.uniform(-jitter, jitter) if jitter > 0 else 0.0)
        jy = float(y) + (random.uniform(-jitter, jitter) if jitter > 0 else 0.0)
        res = self.call(f"move_tactician {jx:.1f} {jy:.1f} {float(z):.1f} 1")
        if res and res.get("ok"):
            self._last_move_tact_ts = time.time()
            return True
        return False

    def shop_buy(self, slot: int) -> bool:
        res = self.call(f"shop_buy {int(slot)}", pace=True)
        return bool(res and res.get("ok"))

    def shop_sell(self, actor: str) -> bool:
        if not actor:
            return False
        res = self.call(f"shop_sell {actor}", pace=True)
        return bool(res and res.get("ok"))

    def shop_roll(self) -> bool:
        res = self.call("shop_roll", pace=True)
        return bool(res and res.get("ok"))

    def shop_exp(self) -> bool:
        res = self.call("shop_exp", pace=True)
        return bool(res and res.get("ok"))

    def shop_lock(self, locked: bool = True) -> bool:
        res = self.call(f"shop_lock {1 if locked else 0}", pace=True)
        return bool(res and res.get("ok"))

    def augment_select(self, idx: int) -> bool:
        res = self.call(f"augment_select {int(idx)}", pace=True)
        return bool(res and res.get("ok"))

    def augment_reroll(self, idx: int) -> bool:
        res = self.call(f"augment_reroll {int(idx)}", pace=True)
        return bool(res and res.get("ok"))

    def armory_reroll(self) -> bool:
        res = self.call("armory_reroll", pace=True)
        return bool(res and res.get("ok"))

    def armory_take_all(self, armory_id: int = 0) -> bool:
        res = self.call(f"armory_take_all {int(armory_id)}", pace=True)
        return bool(res and res.get("ok"))

    def custom_trait_btn(self, trait_actor: str) -> bool:
        res = self.call(f"custom_trait_btn {trait_actor}", pace=True)
        return bool(res and res.get("ok"))

    def scout_player(self, player_id: int, direction: int = 1) -> bool:
        res = self.call(f"scout_player {int(player_id)} {int(direction)}", pace=True)
        return bool(res and res.get("ok"))

    def armory_pick(self, idx: int, armory_id: int = 0) -> bool:
        if "armory_pick" not in self._unsupported_ops:
            res = self.call(f"armory_pick {int(idx)}", pace=True)
            if res and res.get("ok"):
                return True
        res2 = self.call(f"armory_select {int(armory_id)} {int(idx)}", pace=True)
        return bool(res2 and res2.get("ok"))

    def match_accept(self) -> bool:
        res = self.call("match_accept", pace=True)
        return bool(res and res.get("ok"))

    def match_start(self) -> bool:
        res = self.call("match_start", pace=True)
        return bool(res and res.get("ok"))

    def dialog_primary(self) -> bool:
        res = self.call("dialog_primary", pace=True)
        return bool(res and res.get("ok"))

    def leave_eliminated(self) -> bool:
        res = self.call("leave_eliminated", pace=True)
        return bool(res and res.get("ok"))

    def leave_eog(self) -> bool:
        res = self.call("leave_eog", pace=True)
        return bool(res and res.get("ok"))


class PersistentADBInput:
    """
    Persistent root evdev touch daemon (`/data/local/tmp/touchctl daemon`) over
    `adb -s <serial> shell` for <1ms hardware-level touch events (zero
    `app_process` spawn, zero `FLAG_INJECTED`, zero Vanguard interaction).
    Automatically falls back to `input tap` / `input swipe` if `touchctl`
    is unavailable.
    """

    def __init__(self, serial: str) -> None:
        self.serial = serial
        self._proc: Optional[subprocess.Popen] = None
        self._evdev_mode = False

    def _probe_touchctl(self) -> bool:
        try:
            proc = subprocess.run(
                ["adb", "-s", self.serial, "exec-out", "[ -x /data/local/tmp/touchctl ] && /data/local/tmp/touchctl probe"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            )
            return "dev=/dev/input/" in (proc.stdout or "")
        except Exception:
            return False

    def _ensure(self) -> Optional[subprocess.Popen]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._evdev_mode = self._probe_touchctl()
        argv = (
            ["adb", "-s", self.serial, "shell", "/data/local/tmp/touchctl daemon"]
            if self._evdev_mode
            else ["adb", "-s", self.serial, "shell"]
        )
        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return self._proc
        except Exception:
            self._proc = None
            return None

    def send(self, cmd_line: str) -> bool:
        proc = self._ensure()
        if proc is None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(cmd_line.rstrip("\n") + "\n")
            proc.stdin.flush()
            return True
        except Exception:
            self.close()
            # One automatic retry after reconnect
            proc = self._ensure()
            if proc is None or proc.stdin is None:
                return False
            try:
                proc.stdin.write(cmd_line.rstrip("\n") + "\n")
                proc.stdin.flush()
                return True
            except Exception:
                self.close()
                return False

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


_ADB_INPUT_POOL: Dict[str, PersistentADBInput] = {}


def _get_adb_input(serial: str) -> PersistentADBInput:
    inst = _ADB_INPUT_POOL.get(serial)
    if inst is None:
        inst = PersistentADBInput(serial)
        _ADB_INPUT_POOL[serial] = inst
    return inst


def close_adb_inputs() -> None:
    for inst in list(_ADB_INPUT_POOL.values()):
        inst.close()
    _ADB_INPUT_POOL.clear()


def tap(serial: str, x: int, y: int) -> None:
    inst = _get_adb_input(serial)
    inst._ensure()
    cmd = f"tap {int(x)} {int(y)}" if inst._evdev_mode else f"input tap {int(x)} {int(y)}"
    if not inst.send(cmd):
        adb_shell(serial, f"input tap {int(x)} {int(y)}", timeout=8)


def swipe(serial: str, x1: int, y1: int, x2: int, y2: int, ms: int = 170) -> bool:
    """
    Fast edge-gesture-safe swipe helper (kernel evdev `touchctl` when available,
    else `input swipe` via persistent shell). Refuses any swipe starting inside
    MIUI/Android edge gesture zones!
    """
    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
    if (
        ix1 < SAFE_SWIPE_X_MIN
        or ix1 > SAFE_SWIPE_X_MAX
        or iy1 < SAFE_SWIPE_Y_MIN
        or iy1 > SAFE_SWIPE_Y_MAX
    ):
        print(
            f"[smart][GUARD] Blocked unsafe edge-gesture swipe from ({ix1},{iy1}) -> ({ix2},{iy2})",
            flush=True,
        )
        return False
    inst = _get_adb_input(serial)
    inst._ensure()
    cmd = (
        f"swipe {ix1} {iy1} {ix2} {iy2} {int(ms)}"
        if inst._evdev_mode
        else f"input swipe {ix1} {iy1} {ix2} {iy2} {int(ms)}"
    )
    if inst.send(cmd):
        # Let device-side swipe complete before next queued input command
        time.sleep(max(0.08, (int(ms) / 1000.0) + 0.04))
    else:
        adb_shell(serial, f"input swipe {ix1} {iy1} {ix2} {iy2} {int(ms)}", timeout=8)
    return True


def tap_chain(serial: str, points: List[Tuple[int, int]], delay_s: float = 0.08) -> None:
    if not points:
        return
    inst = _get_adb_input(serial)
    inst._ensure()
    if inst._evdev_mode:
        for idx_p, (x, y) in enumerate(points):
            if not inst.send(f"tap {int(x)} {int(y)}"):
                adb_shell(serial, f"input tap {int(x)} {int(y)}", timeout=8)
            if idx_p + 1 < len(points):
                time.sleep(max(0.06, delay_s))
        time.sleep(0.08)
        return
    cmds = [f"input tap {int(x)} {int(y)}" for x, y in points]
    joined = f" && sleep {delay_s:.2f} && ".join(cmds)
    if not inst.send(joined):
        adb_shell(serial, joined, timeout=max(10, int(len(points) * 1.5) + 5))
    # Pace host loop so device-side chained taps finish before next state read/reroll
    time.sleep(min(2.4, max(0.25, len(points) * (delay_s + 0.16))))


def get_battery_health(serial: str) -> Dict[str, Any]:
    # IMPORTANT: NEVER run `dumpsys battery reset`! Device uses `/data/adb/service.d/10_hide_charging.sh`
    # (`dumpsys battery unplug; dumpsys battery set status 3`) to hide USB/AC charging at Framework level.
    # Always read real hardware battery state directly from kernel sysfs via root first!
    info: Dict[str, Any] = {"level": 100, "temp_c": 30.0, "charging": False}
    sysfs_out = adb_shell(
        serial,
        "su -c 'cat /sys/class/power_supply/battery/capacity /sys/class/power_supply/battery/temp /sys/class/power_supply/battery/status 2>/dev/null'",
        capture=True,
        timeout=6,
    )
    s_lines = [ln.strip() for ln in sysfs_out.splitlines() if ln.strip()]
    if len(s_lines) >= 3:
        try:
            info["level"] = int(s_lines[0])
        except ValueError:
            pass
        try:
            info["temp_c"] = round(int(s_lines[1]) / 10.0, 1)
        except ValueError:
            pass
        st_low = s_lines[2].lower()
        if st_low in ("charging", "full"):
            info["charging"] = True
        return info

    out = adb_shell(serial, "dumpsys battery", capture=True, timeout=6)
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("level:"):
            try:
                info["level"] = int(line.split(":")[1].strip())
            except ValueError:
                pass
        elif line.startswith("temperature:"):
            try:
                info["temp_c"] = round(int(line.split(":")[1].strip()) / 10.0, 1)
            except ValueError:
                pass
        elif (
            line.startswith("AC powered: true")
            or line.startswith("USB powered: true")
            or line.startswith("Wireless powered: true")
            or line == "status: 2"
        ):
            info["charging"] = True
    return info


# ---------------------------------------------------------------------------
# PID Lock
# ---------------------------------------------------------------------------

def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_pid_lock() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid() and _is_pid_alive(old_pid):
                cmdline = Path(f"/proc/{old_pid}/cmdline").read_text(errors="ignore")
                if "smart_autoplay.py" in cmdline:
                    print(
                        f"[smart] Another smart_autoplay.py is already running (pid={old_pid}). Exiting.",
                        flush=True,
                    )
                    return False
        except Exception:
            pass
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_pid_lock() -> None:
    try:
        if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_FILE.unlink()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Incremental Device TFT.log Tracker
# ---------------------------------------------------------------------------

class TFTLogTracker:
    """Reads ONLY new TFT.log lines produced since this match started."""

    def __init__(self, serial: str, out_path: Path, device_log_path: str = DEVICE_TFT_LOG) -> None:
        self.serial = serial
        self.out_path = out_path
        self.device_log_path = device_log_path
        self.last_line = self._get_device_line_count()
        self.lines_saved = 0
        self.current_phase: Optional[str] = None  # "planning" | "combat" | None
        self.purchases_api: Counter = Counter()
        self.victories_api: Counter = Counter()
        self.total_victories = 0
        self.saw_augment = False
        self.saw_carousel = False
        self.detected_encounter: Optional[str] = None

    def _get_device_line_count(self) -> int:
        out = adb_shell(
            self.serial,
            f"wc -l < {self.device_log_path} 2>/dev/null || echo 0",
            capture=True,
            timeout=6,
        ).strip()
        try:
            return int(out.split()[0])
        except Exception:
            return 0

    def sync(self) -> Dict[str, Any]:
        cur_lines = self._get_device_line_count()
        if cur_lines <= 0:
            return {"new_lines": 0, "new_purchases": [], "new_victories": [], "phase": self.current_phase}

        if cur_lines < self.last_line:
            # App restarted and rotated TFT.log
            self.last_line = 0

        if cur_lines == self.last_line:
            return {"new_lines": 0, "new_purchases": [], "new_victories": [], "phase": self.current_phase}

        start_line = self.last_line + 1
        cmd = (
            f"tail -n +{start_line} {self.device_log_path} 2>/dev/null "
            f"| grep -E '{TFT_LOG_FILTER}' | tail -n 600"
        )
        out = adb_shell(self.serial, cmd, capture=True, timeout=10)
        self.last_line = cur_lines

        new_purchases: List[str] = []
        new_victories: List[str] = []
        matched_lines = [ln for ln in out.splitlines() if ln.strip()]

        if matched_lines:
            with open(self.out_path, "a", encoding="utf-8") as f:
                for ln in matched_lines:
                    f.write(ln + "\n")
            self.lines_saved += len(matched_lines)

        for ln in matched_lines:
            m_phase = PHASE_RE.search(ln)
            if m_phase:
                p = m_phase.group(1)
                # Verified on live timestamps:
                # PlanningDeparture = leaving planning -> entering combat!
                # CombatDeparture / DraftDeparture = entering planning!
                if p == "PlanningDeparture":
                    self.current_phase = "combat"
                elif p in ("CombatDeparture", "DraftDeparture"):
                    self.current_phase = "planning"

            m_pur = PURCHASE_RE.search(ln)
            if m_pur:
                api = m_pur.group(1)
                self.purchases_api[api] += 1
                new_purchases.append(api)

            m_vic = VICTORY_RE.search(ln)
            if m_vic:
                api = m_vic.group(1)
                self.victories_api[api] += 1
                self.total_victories += 1
                new_victories.append(api)

            if "WB_AugmentChoice" in ln:
                self.saw_augment = True
            if "WB_Carousel_FG" in ln:
                self.saw_carousel = True
            if self.detected_encounter is None:
                m_eda = ENCOUNTER_DA_RE.search(ln)
                if m_eda:
                    self.detected_encounter = m_eda.group(1)
                else:
                    m_evo = ENCOUNTER_VO_RE.search(ln)
                    if m_evo:
                        ckey = m_evo.group(1).lower().replace("_", "")
                        for k_pref, enc_api in ENCOUNTER_CHAMP_MAP.items():
                            if ckey.startswith(k_pref):
                                self.detected_encounter = enc_api
                                break

        return {
            "new_lines": len(matched_lines),
            "new_purchases": new_purchases,
            "new_victories": new_victories,
            "phase": self.current_phase,
        }


# ---------------------------------------------------------------------------
# Placement Extraction & Match History Verification (100% RAM-only)
# ---------------------------------------------------------------------------

def extract_placement_from_frame(img: Any) -> Optional[int]:
    """Targeted RAM OCR fallback on top/center banners for 1ST..8TH placement."""
    if img is None:
        return None
    boxes = [
        (600, 80, 1740, 460),
        (150, 80, 780, 320),
        (700, 260, 1640, 620),
    ]
    for box in boxes:
        raw = vision_ram.ocr_crop(img, box, psm=6, upscale=2, invert=True)
        m = re.search(r"\b([1-8])\s*(ST|ND|RD|TH)\b", raw.upper())
        if m:
            return int(m.group(1))
        raw2 = vision_ram.ocr_crop(img, box, psm=11, upscale=2, invert=True, threshold=160)
        m2 = re.search(r"\b([1-8])\s*(ST|ND|RD|TH)\b", raw2.upper())
        if m2:
            return int(m2.group(1))
    return None


def verify_placement_via_match_history(
    serial: str, ui_coords: Dict[str, Any], return_to_normal: bool = True
) -> Tuple[Optional[int], str]:
    """
    Open Profile -> Match History via `[216, 66]`, read Row 1 placement via RAM OCR,
    then navigate cleanly back out. Writes zero image files.
    """
    lobby_ui = ui_coords.get("lobby_and_onboarding", {})
    crops = ui_coords.get("ocr_crops", {})
    back_pt = lobby_ui.get("back_button_top_left", [240, 60])
    avatar_pt = lobby_ui.get("home_profile_avatar", [216, 66])
    play_pt = lobby_ui.get("home_play_button", [1960, 920])
    normal_pt = lobby_ui.get("home_normal_mode_card", [950, 380])
    row1_box = tuple(crops.get("match_history_row1_placement", [215, 160, 295, 205]))
    meta_box = tuple(crops.get("match_history_row1_meta", [150, 120, 700, 240]))

    # Step 1: Ensure we are on home_lobby first (if on normal_lobby, tap back)
    img, buf, w, h = vision_ram.grab_frame_ram(serial)
    if img is not None and buf is not None:
        st = vision_ram.classify_and_parse(img, buf, w, h)
        if st["screen"] == "dialog_popup":
            ok_pt = st["buttons"].get("ok", lobby_ui.get("dialog_confirm_checkmark", [1170, 600]))
            tap(serial, ok_pt[0], ok_pt[1])
            time.sleep(1.5)
            img, buf, w, h = vision_ram.grab_frame_ram(serial)
            st = vision_ram.classify_and_parse(img, buf, w, h) if img is not None else st
        if st["screen"] == "normal_lobby":
            tap(serial, back_pt[0], back_pt[1])
            time.sleep(2.2)

    # Step 2: Open profile / match history
    tap(serial, avatar_pt[0], avatar_pt[1])
    time.sleep(2.5)

    placement: Optional[int] = None
    meta_raw = ""
    img, buf, w, h = vision_ram.grab_frame_ram(serial)
    if img is not None:
        raw_p = vision_ram.ocr_crop(img, row1_box, psm=7, upscale=3, invert=True)
        meta_raw = vision_ram.ocr_crop(img, meta_box, psm=6, upscale=2, invert=True)
        for cand in (raw_p, meta_raw):
            m = re.search(r"\b([1-8])\s*(ST|ND|RD|TH)\b", cand.upper())
            if m:
                placement = int(m.group(1))
                break
        if placement is None:
            raw_p2 = vision_ram.ocr_crop(img, row1_box, psm=7, upscale=3, invert=True, threshold=150)
            m2 = re.search(r"\b([1-8])\s*(ST|ND|RD|TH)\b", raw_p2.upper())
            if m2:
                placement = int(m2.group(1))
        if placement is None:
            # Broader scan of top match history strip
            words = vision_ram.ocr_crop_tsv(img, (120, 120, 600, 280), psm=11, upscale=2, invert=True)
            joined = " ".join(wd["text"] for wd in words).upper()
            m3 = re.search(r"\b([1-8])\s*(ST|ND|RD|TH)\b", joined)
            if m3:
                placement = int(m3.group(1))
            if not meta_raw:
                meta_raw = joined

    # Step 3: Return to home lobby (and optionally Normal lobby)
    tap(serial, back_pt[0], back_pt[1])
    time.sleep(2.0)

    if return_to_normal:
        img2, buf2, w2, h2 = vision_ram.grab_frame_ram(serial)
        if img2 is not None and buf2 is not None:
            st2 = vision_ram.classify_and_parse(img2, buf2, w2, h2)
            if st2["screen"] == "home_lobby":
                tap(serial, play_pt[0], play_pt[1])
                time.sleep(1.8)
                tap(serial, normal_pt[0], normal_pt[1])
                time.sleep(1.5)
                # Confirm if mode picker requires bottom-right confirm tap
                img3, buf3, w3, h3 = vision_ram.grab_frame_ram(serial)
                if img3 is not None and buf3 is not None:
                    st3 = vision_ram.classify_and_parse(img3, buf3, w3, h3)
                    if st3["screen"] not in ("normal_lobby", "home_lobby"):
                        tap(serial, play_pt[0], play_pt[1])
                        time.sleep(1.5)

    return placement, meta_raw.replace("\n", " ").strip()


# ---------------------------------------------------------------------------
# Smart Match Session Controller
# ---------------------------------------------------------------------------

def _parse_xp_needed(xp_text: Optional[str]) -> Optional[int]:
    if not xp_text:
        return None
    m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", xp_text)
    if not m:
        return None
    cur, req = int(m.group(1)), int(m.group(2))
    return max(0, req - cur)


def _is_frontline_unit(brain: TFTBrain, en_name: Optional[str]) -> bool:
    if not en_name:
        return True
    rec = brain.resolve_champion(en_name=en_name)
    if not rec:
        return True
    role = rec.get("role", "")
    rng = int(rec.get("range", 1))
    return rng == 1 or ("Tank" in role) or ("Fighter" in role)


class SmartMatchPilot:
    """Full-lifecycle autonomous TFT Set 19 player for a single match."""

    def __init__(
        self,
        serial: str,
        brain: TFTBrain,
        ui_coords: Dict[str, Any],
        dry_run: bool = False,
        use_memory: bool = True,
        queue_mode: str = "normal",
        spectate_on_elim: bool = True,
    ) -> None:
        if DeviceGuard is not None:
            try:
                from device_guard import resolve_adb_serial
                resolved_s = resolve_adb_serial(serial)
                if resolved_s and resolved_s != serial:
                    print(f"[smart] Auto-resolved ADB serial '{serial}' -> '{resolved_s}' (WiFi/USB)", flush=True)
                    serial = resolved_s
            except Exception:
                pass
        self.serial = serial
        self.brain = brain
        self._init_hot_reload()
        self.ui = ui_coords
        self.lobby_ui = ui_coords.get("lobby_and_onboarding", {})
        self.game_ui = ui_coords.get("in_game", {})
        self.dry_run = dry_run
        self.queue_mode = "ranked" if str(queue_mode).lower() == "ranked" else "normal"
        self.spectate_on_elim = bool(spectate_on_elim)
        self._spectate_start_ts: Optional[float] = None
        self._spectate_last_stage: Optional[str] = None
        self._last_spectate_alive: List[Dict[str, Any]] = []
        self._winner_logged: bool = False
        self._ranked_verified_lobby = False
        self.use_memory = bool(use_memory and TFTMemoryReader is not None)
        self.mem_reader = TFTMemoryReader(serial) if self.use_memory else None
        self.rpc = TFTRPCClient(serial) if not dry_run else None
        self.guard = DeviceGuard(serial) if DeviceGuard is not None else None

        self.match_id = int(time.time())
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.telemetry_path = LOG_DIR / f"smart_telemetry_{self.match_id}.jsonl"
        self.tftlog_path = LOG_DIR / f"tftlog_{self.match_id}.log"
        self.tf = open(self.telemetry_path, "a", encoding="utf-8")

        device_log = (
            ui_coords.get("tft_log_signals", {}).get("device_log_path") or DEVICE_TFT_LOG
        )
        self.log_tracker = TFTLogTracker(serial, self.tftlog_path, device_log)

        # Match lifecycle tracking
        self.match_start = time.time()
        self.tick = 0
        self.planning_ticks = 0
        self.in_game_seen = False
        self.queue_entered = False
        self.queue_entered_ts = 0.0
        self.queue_poll_count = 0
        self.lobby_post_streak = 0
        self.unknown_streak = 0
        self.carousel_step = 0
        self.portrait_streak = 0
        self.placement: Optional[int] = None

        # Sticky parsed HUD state + 2-frame spike smoothing buffers
        self.stage: Optional[str] = None
        self.last_stage_seen: Optional[str] = None
        self._pending_stage: Optional[str] = None
        self.last_shop_open_stage: Optional[str] = None
        self.timer: Optional[int] = None
        self.gold: Optional[int] = None
        self._pending_gold: Optional[int] = None
        self.level: Optional[int] = None
        self._pending_level: Optional[int] = None
        self.xp_text: Optional[str] = None
        self.xp_needed: Optional[int] = None
        self.hp: Optional[int] = 100
        self._pending_hp: Optional[int] = None
        self.alive_count: int = 8
        self.team_size: int = 0
        self.team_size_max: int = 0
        self.bench_size_mem: Optional[int] = None
        self.streak: int = 0
        self.win_streak: int = 0  # signed: >0 win streak, <0 loss streak
        self._round_start_hp: Optional[int] = None
        self._last_pvp_stage: Optional[str] = None
        self._pvp_start_hp: Optional[int] = None
        self._pvp_scored: bool = False
        self.combat_status: int = 0
        self.held_items: List[str] = []
        self._prev_unit_inst_counts: Counter = Counter()
        self._prev_champ_star_lists: Dict[str, List[int]] = {}
        self._actor_stars: Dict[str, int] = {}
        self._inferred_stars: Dict[str, int] = {}
        self._sold_names_since_sync: set = set()
        self._mem_units_synced: bool = False
        self._last_source: str = "memory" if self.use_memory else "ocr"
        self._armory_pick_attempt: int = 0
        self.last_active_traits: List[Dict[str, Any]] = []
        self.last_scoreboard: List[Dict[str, Any]] = []
        self._latest_combat_recap: Optional[Dict[str, Any]] = None
        self._latest_combat_recap_stage: Optional[str] = None
        self._logged_recap_stages: set = set()
        self._last_logged_recap_sig: Optional[Tuple[int, int, str]] = None
        self._opp_recap_dps_by_player: Dict[str, Dict[str, int]] = {}
        self._opp_recap_profile_by_player: Dict[str, Dict[str, int]] = {}
        self.board_grid_ptr: Optional[str] = None
        self.bench_grid_ptr: Optional[str] = None
        self.board_slots_live: Dict[int, Dict[str, Any]] = {}
        self.bench_slots_live: Dict[int, Dict[str, Any]] = {}
        self.buff_slots_live: List[Dict[str, Any]] = []
        self.current_encounter: Optional[str] = None
        self.item_actors_live: List[Dict[str, Any]] = []
        self.bench_anvils_live: List[Dict[str, Any]] = []
        self._carousel_ring: Optional[Tuple[float, float, float, float]] = None
        self._carousel_ring_stage: Optional[str] = None
        self._carousel_prev_pos: Dict[str, Tuple[float, float, float]] = {}
        self._carousel_stationary_ticks: Counter = Counter()
        self._carousel_angle_prev: Dict[str, Tuple[float, float]] = {}
        self._carousel_omega: float = 0.0
        self.loots_live: List[Dict[str, Any]] = []
        self.carousel_units_live: List[Dict[str, Any]] = []
        self._last_carousel_target_ts: float = 0.0

        # Strategic memory
        self.current_comp: Optional[str] = None
        self.starting_champion: Optional[str] = None
        self._vladimir_unlock_staged: bool = False
        self.held_augments: List[str] = []
        self.free_rerolls_est: int = 0
        self.augment_stages_picked: set = set()
        self._aug_settle_waits: int = 0
        self.tap_counts: Counter = Counter()  # canonical en_name -> bought via tap
        self.log_counts: Counter = Counter()  # canonical en_name -> confirmed via TFT.log
        self.owned_counts: Dict[str, int] = {}

        # Virtual bench & board tracking (9 bench slots, deployed hex assignments)
        self.bench_slots: List[Optional[Dict[str, Any]]] = [None] * 9
        self.board_grid: List[List[Optional[Dict[str, Any]]]] = [[None] * 7 for _ in range(4)]
        self.board_front_assigned: List[Optional[str]] = [None] * 7
        self.board_back_assigned: List[Optional[str]] = [None] * 7
        self.current_carry_side: str = "right"
        self.enemy_scout_summary: Dict[str, Any] = {
            "enemy_side": "left",
            "scout_traits": {},
            "players": [],
            "last_scout_stage": None,
        }
        # R&D #162: Crossed-Swords (`ETFTPlayerCombatStatus::PossibleNextMatch == 4`) + TFT Matchmaking No-Repeat Pool
        self._matchup_recent_opponents: List[str] = []
        self._matchup_prev_possible: set[str] = set()
        self._matchup_last_alive_set: set[str] = set()
        self._matchup_last_stage: Optional[str] = None

        # Per-round action flags & selective shop OCR cache
        self.rerolls_this_round = 0
        self.fill_attempts_this_round = 0
        self.sell_attempts_this_round = 0
        self.board_optimized_this_round = False
        self._failed_board_ops_this_round: set = set()
        self.maintained_this_round = False
        self._round_reaction_paused = False
        self.scouted_this_round = False
        self._late_scouted_this_round = False
        self._final_scouted_this_round = False
        self._last_1v1_hp: Optional[int] = None
        self._1v1_forced_flip_side: Optional[str] = None
        self.orbs_swept_this_round = False
        self.orb_pickup_attempts_this_round = 0
        self.items_slammed_this_round = False
        self._invalid_item_targets_this_round: set = set()
        self._toast_baseline_set: bool = False
        self._last_seen_toast_key: Tuple[str, str, str] = ("", "", "")
        self.game_errors_this_match: List[Dict[str, Any]] = []
        self._pending_tick_toasts: List[Dict[str, Any]] = []
        self.new_buys_pending_deploy = False
        self._just_bought_this_tick: set = set()
        self.last_augment_ts = 0.0
        self._last_aug_sig: Tuple[str, ...] = ()
        self._aug_retry_streak: int = 0
        self._cached_shop: List[Dict[str, Any]] = []
        self._cached_shop_stage: Optional[str] = None
        self._shop_dirty: bool = True
        self._tapped_slots_this_shop: set = set()
        self._shop_version: int = 0

        # Telemetry & OCR diagnostics
        self.battery = get_battery_health(serial)
        self.last_batt_ts = time.time()
        self.ocr_obs = {
            "planning_frames": 0,
            "stage_ok": 0,
            "gold_ok": 0,
            "level_ok": 0,
            "hp_ok": 0,
            "shop_slots_total": 0,
            "shop_slots_matched": 0,
            "traits_nonempty": 0,
        }

        # Pre-fetch UI coordinates
        self.shop_bag = self.game_ui.get("shop_toggle_bag", [2245, 965])
        self.buy_xp_pt = self.game_ui.get("buy_xp", [195, 955])
        self.reroll_pt = self.game_ui.get("reroll", [2200, 710])
        self.shop_xs = self.game_ui.get("shop_cards_x", [940, 1250, 1560, 1865, 2170])
        self.shop_y = self.game_ui.get("shop_cards_y", 285)
        self.bench_xs = self.game_ui.get("bench_x", [557, 718, 867, 1018, 1166, 1313, 1463, 1613, 1775])
        self.bench_y = self.game_ui.get("bench_y", 935)
        self.board_rows_xy = self.game_ui.get("board_rows_xy") or [
            [[768, 785], [930, 785], [1092, 785], [1254, 785], [1416, 785], [1578, 785], [1740, 785]],
            [[701, 690], [857, 690], [1013, 690], [1169, 690], [1325, 690], [1481, 690], [1637, 690]],
            [[794, 595], [944, 595], [1094, 595], [1244, 595], [1394, 595], [1544, 595], [1694, 595]],
            [[737, 510], [881, 510], [1025, 510], [1169, 510], [1313, 510], [1457, 510], [1601, 510]],
        ]
        # Filter out any item bench slot inside MIUI edge gesture zone (x < 165);
        # fall back to live-verified 2x5 safe drawer coords (x=185/282) when ui_coordinates.json is empty.
        raw_items = self.game_ui.get("item_bench_slots", [])
        self.item_slots = [
            pt for pt in raw_items
            if isinstance(pt, (list, tuple)) and len(pt) == 2 and SAFE_SWIPE_X_MIN <= pt[0] <= SAFE_SWIPE_X_MAX
        ]
        if not self.item_slots:
            self.item_slots = [
                [185, 205], [282, 205],
                [185, 310], [282, 310],
                [185, 415], [282, 415],
                [185, 520], [282, 520],
                [185, 625], [282, 625],
            ]
        self.orb_points = self.game_ui.get(
            "orb_sweep_points",
            [[660, 480], [1260, 470], [1760, 520], [1700, 730], [1100, 730], [660, 700]],
        )
        self.scoreboard_x = self.game_ui.get("scoreboard_slots_x", 2285)
        self.scoreboard_ys = self.game_ui.get("scoreboard_slots_y", [220, 290, 360, 430, 500, 570, 640, 710])

    def close(self) -> None:
        try:
            if self.rpc is not None:
                self.rpc.close()
        except Exception:
            pass
        try:
            if self.mem_reader is not None:
                self.mem_reader.close()
        except Exception:
            pass
        try:
            self.log_tracker.sync()
        except Exception:
            pass
        try:
            self.tf.close()
        except Exception:
            pass

    def _rpc_ready(self) -> bool:
        return bool(not self.dry_run and self.rpc is not None and self.rpc.is_ready())

    def _board_rc_xy(self, row: int, col: int) -> List[int]:
        r = max(0, min(3, int(row)))
        c = max(0, min(6, int(col)))
        slot = r * 7 + c
        live = self.board_slots_live.get(slot)
        if live and live.get("screen_xy"):
            return list(live["screen_xy"])
        return list(self.board_rows_xy[r][c])

    def _bench_slot_xy(self, slot: int) -> List[int]:
        s = max(0, min(8, int(slot)))
        live = self.bench_slots_live.get(s)
        if live and live.get("screen_xy"):
            sx = int(live["screen_xy"][0])
            # UE5 bench slot z=14.1 projects onto the floor tile (y~965); lift -32px to champion torso (~933)
            # so bench deploys & sells latch 100% on the 1st drag!
            sy = max(918, min(self.bench_y, int(live["screen_xy"][1]) - 32))
            return [max(SAFE_SWIPE_X_MIN, min(SAFE_SWIPE_X_MAX, sx)), max(SAFE_SWIPE_Y_MIN, min(SAFE_SWIPE_Y_MAX, sy))]
        return [self.bench_xs[s], self.bench_y]

    def _move_unit_op(
        self,
        unit: Optional[Dict[str, Any]],
        src_xy: List[int],
        dst_loc: str,
        dst_slot: int,
        dst_xy: List[int],
        ms: int = 260,
        dst_unit: Optional[Dict[str, Any]] = None,
        force_swipe: bool = False,
    ) -> bool:
        """Move/swap unit via UE5 Server_DragDropActor (occupied swap) or Server_MoveActor (empty slot), with touch swipe fallback."""
        actor = unit.get("actor") if unit else None
        dst_actor = dst_unit.get("actor") if dst_unit else None
        grid_ptr = self.board_grid_ptr if dst_loc == "board" else self.bench_grid_ptr
        if not force_swipe and self._rpc_ready() and actor and self.rpc is not None:
            if dst_actor and dst_actor != actor:
                src_r = int(unit.get("row", -1)) if unit else -1
                src_c = int(unit.get("col", -1)) if unit else -1
                dst_r = int(dst_unit.get("row", -1)) if dst_unit else -1
                # R&D #137: Board-to-board swap via 3-step empty-hex Server_MoveActor triangle swap
                # (100% reliable pure RPC; avoids Server_DragDropActor silent no-ops on two fielded units!)
                if (
                    dst_loc == "board"
                    and grid_ptr
                    and grid_ptr != "0x0"
                    and 0 <= src_r < 4
                    and 0 <= src_c < 7
                    and 0 <= dst_r < 4
                ):
                    src_slot_b = src_r * 7 + src_c
                    empty_slot_b = next(
                        (
                            er * 7 + ec
                            for er in (1, 2, 0, 3)
                            for ec in (3, 2, 4, 1, 5, 0, 6)
                            if self.board_grid[er][ec] is None
                            and (er * 7 + ec) not in (src_slot_b, int(dst_slot))
                        ),
                        None,
                    )
                    if empty_slot_b is not None:
                        if self.rpc.move_actor(dst_actor, grid_ptr, empty_slot_b):
                            if self.rpc.move_actor(actor, grid_ptr, int(dst_slot)):
                                self.rpc.move_actor(dst_actor, grid_ptr, src_slot_b)
                                return True
                # R&D #137b: Bench-to-board swap via 2-step empty-bench Server_MoveActor (eliminates touch force_swipe!)
                elif (
                    dst_loc == "board"
                    and grid_ptr
                    and grid_ptr != "0x0"
                    and self.bench_grid_ptr
                    and self.bench_grid_ptr != "0x0"
                    and src_r == -1
                    and 0 <= dst_r < 4
                ):
                    empty_bench_i = next(
                        (bi for bi, bu in enumerate(self.bench_slots) if bu is None),
                        None,
                    )
                    if empty_bench_i is not None:
                        if self.rpc.move_actor(dst_actor, self.bench_grid_ptr, empty_bench_i):
                            if self.rpc.move_actor(actor, grid_ptr, int(dst_slot)):
                                return True
                            # Rollback board unit if deploy failed (e.g., combat just started)
                            self.rpc.move_actor(dst_actor, grid_ptr, int(dst_slot))
                            return False
                if self.rpc.drag_drop(actor, dst_actor):
                    return True
            if grid_ptr and grid_ptr != "0x0":
                if self.rpc.move_actor(actor, grid_ptr, dst_slot):
                    return True
        self._set_shop_open(False)
        if unit and unit.get("row", -1) == -1 and 0 <= int(unit.get("slot", -1)) < 9:
            actual_src = self._bench_slot_xy(int(unit["slot"]))
        elif unit and unit.get("screen_xy") and 400 <= int(unit["screen_xy"][1]) <= 940:
            actual_src = [int(unit["screen_xy"][0]), max(450, int(unit["screen_xy"][1]) - 18)]
        else:
            actual_src = list(src_xy)
        sx = max(SAFE_SWIPE_X_MIN, min(SAFE_SWIPE_X_MAX, int(actual_src[0])))
        sy = max(SAFE_SWIPE_Y_MIN, min(SAFE_SWIPE_Y_MAX, int(actual_src[1])))
        return swipe(self.serial, sx, sy, int(dst_xy[0]), int(dst_xy[1]), ms=ms)

    def _sell_bench_op(self, bench_idx: int, unit: Optional[Dict[str, Any]], y_offset: int = 0) -> bool:
        """
        Sell bench unit via internal UE5 Server_ShopSell RPC first (zero drag-and-drop!),
        falling back to calibrated WB_SellChamp_Left_Mobile [195, 940] swipe.
        """
        actor = unit.get("actor") if unit else None
        if self._rpc_ready() and actor and self.rpc is not None:
            if self.rpc.shop_sell(actor):
                return True
        if self._set_shop_open(False):
            bxy = self._bench_slot_xy(bench_idx)
            sy = max(895, min(945, int(bxy[1]) + int(y_offset)))
            ok = swipe(self.serial, bxy[0], sy, 195, 940, ms=420)
            time.sleep(0.26)
            return ok
        return False

    def _equip_item_op(
        self,
        item_actor: Optional[str],
        item_slot: int,
        item_xy: Optional[List[int]],
        target_unit: Optional[Dict[str, Any]],
        target_xy: List[int],
    ) -> bool:
        """Equip/combine item onto unit via internal UE5 Server_EquipItem RPC first, else live touch drag."""
        champ_actor = target_unit.get("actor") if target_unit else None
        if self._rpc_ready() and item_actor and champ_actor and self.rpc is not None:
            if self.rpc.equip_item(item_actor, champ_actor):
                return True
        src = item_xy or (list(self.item_slots[item_slot]) if 0 <= item_slot < len(self.item_slots) else None)
        if not src:
            return False
        dst = list(target_unit["screen_xy"]) if (target_unit and target_unit.get("screen_xy")) else list(target_xy)
        return swipe(self.serial, int(src[0]), int(src[1]), int(dst[0]), int(dst[1]), ms=260)

    def _set_shop_open(self, want_open: bool) -> bool:
        """Verified shop open/close helper using live UE5 memory (NEVER blind-toggles!)."""
        if self.dry_run:
            return want_open
        if self.mem_reader is not None and self._last_source == "memory":
            for _attempt in range(2):
                raw = self.mem_reader.read_raw()
                if not raw:
                    break
                cur_open = bool(raw.get("shop_open", False))
                if cur_open == want_open:
                    return True
                # Never toggle shop_bag if armory overlay is currently open (it toggles armory instead!)
                if raw.get("armory_visible"):
                    return False
                tap(self.serial, self.shop_bag[0], self.shop_bag[1])
                time.sleep(0.28)
            raw_end = self.mem_reader.read_raw()
            return bool(raw_end and bool(raw_end.get("shop_open", False)) == want_open)
        tap(self.serial, self.shop_bag[0], self.shop_bag[1])
        time.sleep(0.32)
        return True

    def _in_planning_phase(self) -> bool:
        """Trust real-time UE5 combat_status==0 in memory mode; ignore stale TFT.log phase."""
        if self._last_source == "memory":
            return self.combat_status == 0
        return self.log_tracker.current_phase != "combat"

    def _sync_units_from_memory(self, units: List[Dict[str, Any]]) -> None:
        """Reconcile 4-row board grid, bench slots, per-actor star levels, and exact owned_counts with live RAM."""
        if not units:
            return
        new_bench: List[Optional[Dict[str, Any]]] = [None] * 9
        new_grid: List[List[Optional[Dict[str, Any]]]] = [[None] * 7 for _ in range(4)]
        new_front: List[Optional[str]] = [None] * 7
        new_back: List[Optional[str]] = [None] * 7
        inst_counts: Counter = Counter()

        SUMMON_KWS = ("idol", "dummy", "golem", "turret", "totem", "clone", "minion", "crab", "demonvision", "oceansong")
        STAR_TO_COPIES = {1: 1, 2: 3, 3: 9}

        # R&D #168: Track exact per-actor star levels from live RAM (TFTHealthBarsViewModel)
        # + monotonic actor-pointer cache (flicker-proof across combat/transition ticks),
        # so multi-2* holdings (2*+2*=6, 2*+2*+1*=7, 2*+2*+1*+1*=8) are counted EXACTLY
        # instead of undercounted by 2 copies (3 + cnt - 1), and 1* bench copies are NEVER
        # falsely stamped 2* when iterated before a 2* board copy.
        actor_stars_cache: Dict[str, int] = getattr(self, "_actor_stars", {})
        self._actor_stars = actor_stars_cache
        prev_star_lists: Dict[str, List[int]] = getattr(self, "_prev_champ_star_lists", {})
        self._prev_champ_star_lists = prev_star_lists

        parsed_units: List[Dict[str, Any]] = []
        new_anvils: List[Dict[str, Any]] = []
        active_actor_keys: set = set()
        per_champ_entries: Dict[str, List[Dict[str, Any]]] = {}

        for u in units:
            en_name = (u.get("en_name") or "").strip()
            if not en_name:
                continue
            loc = u.get("location")
            slot = int(u.get("slot", -1))
            if "anvil" in en_name.lower() or "anvil" in str(u.get("data") or "").lower():
                if loc == "bench" and u.get("actor"):
                    new_anvils.append({
                        "en_name": en_name,
                        "slot": slot,
                        "actor": u.get("actor"),
                        "screen_xy": u.get("screen_xy"),
                    })
                continue
            raw_api = u.get("apiName") or u.get("data")
            rec = self.brain.resolve_champion(en_name=en_name, api_name=raw_api)
            is_summon = (rec is None) or any(kw in en_name.lower() for kw in SUMMON_KWS)
            mem_star = min(3, max(1, int(u.get("stars", 1) or 1)))
            actor_key = str(u.get("actor") or "")
            if actor_key:
                active_actor_keys.add(actor_key)
                eff_star = max(int(actor_stars_cache.get(actor_key, 1)), mem_star)
                actor_stars_cache[actor_key] = eff_star
            else:
                eff_star = mem_star

            item = {
                "raw": u,
                "en_name": en_name,
                "raw_api": raw_api,
                "rec": rec,
                "is_summon": is_summon,
                "loc": loc,
                "slot": slot,
                "actor_key": actor_key,
                "stars": eff_star,
            }
            parsed_units.append(item)
            if not is_summon:
                inst_counts[en_name] += 1
                per_champ_entries.setdefault(en_name, []).append(item)

        # Prune vanished actor pointers (sold or consumed in 3-of-a-kind merges)
        for old_ak in list(actor_stars_cache.keys()):
            if old_ak not in active_actor_keys:
                actor_stars_cache.pop(old_ak, None)

        sold_recent = set(getattr(self, "_sold_names_since_sync", set()))
        self._sold_names_since_sync.clear()
        just_bought = set(getattr(self, "_just_bought_this_tick", set()))

        # Merge-lag & missing-healthbar fallback: ONLY promote when RAM hasn't updated mem_star yet
        for uname, entries in per_champ_entries.items():
            cur_n = len(entries)
            prev_n = self._prev_unit_inst_counts.get(uname, 0)
            prev_s_list = prev_star_lists.get(uname, [])
            cur_s_list = [e["stars"] for e in entries]
            prev_1s = sum(1 for s in prev_s_list if s == 1)
            prev_2s = sum(1 for s in prev_s_list if s == 2)
            prev_3s = sum(1 for s in prev_s_list if s >= 3)
            cur_1s = sum(1 for s in cur_s_list if s == 1)
            cur_2s = sum(1 for s in cur_s_list if s == 2)
            cur_3s = sum(1 for s in cur_s_list if s >= 3)
            prev_copies = sum(STAR_TO_COPIES.get(s, 1) for s in prev_s_list)
            tracked_copies = max(self.tap_counts.get(uname, 0), self.log_counts.get(uname, 0), prev_copies)

            # Prefer board actor first, then bench actor when picking which actor merged
            ordered_entries = sorted(entries, key=lambda e: (0 if e["loc"] == "board" else 1, e["slot"]))

            if prev_n > 0 and cur_n < prev_n and uname not in sold_recent:
                if prev_2s >= 2 and cur_2s < prev_2s and cur_3s == prev_3s and tracked_copies >= 7:
                    # 2*+2*+... merged into 3* but healthbar star hasn't refreshed yet
                    target_e = next((e for e in ordered_entries if e["stars"] < 3), ordered_entries[0])
                    target_e["stars"] = 3
                    if target_e["actor_key"]:
                        actor_stars_cache[target_e["actor_key"]] = 3
                elif (
                    prev_1s >= 2
                    and cur_1s < prev_1s
                    and cur_2s == prev_2s
                    and cur_3s == prev_3s
                    and (prev_1s - cur_1s >= 2 or uname in just_bought or cur_n == prev_n - 1)
                ):
                    # 3x 1* merged into a new 2* (even when another 2* already exists!) but mem_star lagged 1 tick
                    cand_1s = [e for e in ordered_entries if e["stars"] == 1]
                    if cand_1s:
                        cand_1s[0]["stars"] = 2
                        if cand_1s[0]["actor_key"]:
                            actor_stars_cache[cand_1s[0]["actor_key"]] = 2

            # Legacy fallback ONLY if NO live actor has star > 1 (e.g. HealthBarsViewModel temporarily absent)
            cur_max_s = max(e["stars"] for e in entries)
            inf_s = int(self._inferred_stars.get(uname, 1))
            if cur_max_s == 1:
                if tracked_copies >= 9 and cur_n <= 2:
                    inf_s = max(inf_s, 3)
                elif tracked_copies >= 3 and cur_n <= 2 and uname not in sold_recent and prev_n >= 2 and cur_n < prev_n:
                    inf_s = max(inf_s, 2)
                if inf_s > 1:
                    ordered_entries[0]["stars"] = min(3, inf_s)
                    if ordered_entries[0]["actor_key"]:
                        actor_stars_cache[ordered_entries[0]["actor_key"]] = ordered_entries[0]["stars"]

            self._inferred_stars[uname] = max(e["stars"] for e in entries)
            prev_star_lists[uname] = [e["stars"] for e in entries]

        for uname in list(set(self._inferred_stars.keys()) | set(self.tap_counts.keys()) | set(self.log_counts.keys()) | set(prev_star_lists.keys())):
            if inst_counts.get(uname, 0) == 0:
                self._inferred_stars.pop(uname, None)
                self.tap_counts.pop(uname, None)
                self.log_counts.pop(uname, None)
                prev_star_lists.pop(uname, None)
        self._prev_unit_inst_counts = Counter(inst_counts)

        # Exact copy count = sum over EVERY live actor's real star copies (1*->1, 2*->3, 3*->9)!
        live_copies: Counter = Counter()
        for uname, entries in per_champ_entries.items():
            live_copies[uname] = sum(STAR_TO_COPIES.get(int(e["stars"]), 1) for e in entries)

        for item in parsed_units:
            u = item["raw"]
            en_name = item["en_name"]
            loc = item["loc"]
            slot = item["slot"]
            row = int(u.get("row", -1))
            col = int(u.get("col", -1))
            # Derive exact (row, col) from board slot 0..27 when row/col not provided!
            # Verified live: row=0 is BACKLINE (y=760), row=2 is FRONT-MID (y=630), row=3 is FRONTLINE (y=540).
            if loc == "board" and (not (0 <= row < 4 and 0 <= col < 7)) and 0 <= slot < 28:
                row = slot // 7
                col = slot % 7
            stars = int(item["stars"])
            raw_api = item["raw_api"]
            rec = item["rec"]
            is_summon = item["is_summon"]
            cost = int(rec.get("cost", 1)) if rec else 1
            role_group = "front" if _is_frontline_unit(self.brain, en_name) else "back"
            unit_entry = {
                "en_name": en_name,
                "apiName": raw_api,
                "cost": cost,
                "role_group": role_group,
                "stars": stars,
                "hp": u.get("hp"),
                "max_hp": u.get("max_hp"),
                "shield": u.get("shield"),
                "mana": u.get("mana"),
                "max_mana": u.get("max_mana"),
                "immovable": is_summon,
                "slot": slot,
                "row": row,
                "col": col,
                "actor": u.get("actor"),
                "pos": u.get("pos"),
                "screen_xy": u.get("screen_xy"),
                "items": list(u.get("items") or []),
                "ts": round(time.time(), 1),
            }
            if loc == "bench" and 0 <= slot < 9:
                new_bench[slot] = unit_entry
            elif loc == "board" and 0 <= row < 4 and 0 <= col < 7:
                new_grid[row][col] = unit_entry
                if row >= 2:
                    if new_front[col] is None:
                        new_front[col] = en_name
                else:
                    if new_back[col] is None:
                        new_back[col] = en_name

        self.bench_slots = new_bench
        self.bench_anvils_live = new_anvils
        self.board_grid = new_grid
        self.board_front_assigned = new_front
        self.board_back_assigned = new_back
        self.owned_counts = dict(live_copies)
        if self.starting_champion is None and str(self.stage or "") in ("1-1", "1-2") and len(live_copies) == 1:
            self.starting_champion = next(iter(live_copies.keys()))
        self._mem_units_synced = True

    def _recompute_owned_counts(self) -> None:
        if self._mem_units_synced:
            return
        merged: Dict[str, int] = {}
        all_names = set(self.tap_counts.keys()) | set(self.log_counts.keys())
        for name in all_names:
            cnt = max(self.tap_counts.get(name, 0), self.log_counts.get(name, 0))
            if cnt > 0:
                merged[name] = cnt
        self.owned_counts = merged

    def _sync_tft_log(self) -> Dict[str, Any]:
        res = self.log_tracker.sync()
        for api in res["new_purchases"]:
            rec = self.brain.resolve_champion(api_name=api)
            cname = rec["en_name"] if rec else api
            self.log_counts[cname] += 1
        if res["new_purchases"]:
            self._recompute_owned_counts()
        return res

    def _on_new_round(self, new_stage: str) -> None:
        if not getattr(self, "_reconnect_state_checked", False):
            self._reconnect_state_checked = True
            st_n_chk, rd_n_chk = parse_stage(new_stage)
            rd_idx_chk = st_n_chk * 10 + rd_n_chk
            expected_augs = 3 if rd_idx_chk >= 43 else (2 if rd_idx_chk >= 33 else (1 if rd_idx_chk >= 22 else 0))
            if rd_idx_chk >= 22 and len(self.held_augments) < expected_augs:
                try:
                    cur_tp = str(getattr(self, "telemetry_path", ""))
                    prior_files = sorted(
                        (p for p in LOG_DIR.glob("smart_telemetry_*.jsonl") if str(p) != cur_tp and (time.time() - p.stat().st_mtime) < 2700),
                        key=lambda p: p.stat().st_mtime,
                    )
                    recovered_augs: List[str] = []
                    recovered_owned: Dict[str, int] = {}
                    recovered_comp: Optional[str] = None
                    for pf in prior_files[-3:]:
                        tail_lns = pf.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
                        for raw_l in reversed(tail_lns):
                            if not raw_l.strip():
                                continue
                            rec_p = json.loads(raw_l)
                            if rec_p.get("placement") is not None:
                                recovered_augs.clear()
                                recovered_owned.clear()
                                recovered_comp = None
                                break
                            pst, prd = parse_stage(rec_p.get("stage"))
                            if 11 <= (pst * 10 + prd) <= rd_idx_chk:
                                for ag in (rec_p.get("held_augments") or []):
                                    if ag and ag not in recovered_augs:
                                        recovered_augs.append(str(ag))
                                if rec_p.get("encounter") and not self.current_encounter:
                                    self.current_encounter = str(rec_p["encounter"])
                                if isinstance(rec_p.get("owned_counts"), dict):
                                    recovered_owned = {str(k): int(v) for k, v in rec_p["owned_counts"].items() if int(v or 0) >= 3}
                                if rec_p.get("target_comp"):
                                    recovered_comp = str(rec_p["target_comp"])
                                break
                    for ag in self.held_augments:
                        if ag and ag not in recovered_augs:
                            recovered_augs.append(ag)
                    if recovered_owned:
                        for u_rec_nm, u_rec_cnt in recovered_owned.items():
                            star_rec = 3 if u_rec_cnt >= 9 else 2
                            self._inferred_stars[u_rec_nm] = max(self._inferred_stars.get(u_rec_nm, 1), star_rec)
                            self.tap_counts[u_rec_nm] = max(self.tap_counts.get(u_rec_nm, 0), u_rec_cnt)
                    if recovered_comp and not self.current_comp:
                        self.current_comp = recovered_comp
                    if (recovered_augs and recovered_augs != self.held_augments) or recovered_owned:
                        if recovered_augs:
                            self.held_augments = recovered_augs
                        print(
                            f"[smart] Recovered mid-match state: augs={self.held_augments} enc={self.current_encounter} 2*+={list(recovered_owned.keys())}",
                            flush=True,
                        )
                except Exception:
                    pass
        prev_stage_seen = self.last_stage_seen
        self.last_stage_seen = new_stage
        self._aug_settle_waits = 0
        if prev_stage_seen != new_stage:
            if any("trade sector" in a.lower() for a in self.held_augments):
                self.free_rerolls_est += 1
            if str(new_stage).endswith("-1") and any("reroll.exe" in a.lower() for a in self.held_augments):
                self.free_rerolls_est += 2
            if str(new_stage).endswith("-1") and new_stage != "1-1" and any("epoch" in a.lower() for a in self.held_augments):
                self.free_rerolls_est += 3
            if str(new_stage).endswith("-1") and new_stage != "1-1" and "rerollsubscription" in str(self.current_encounter or self.log_tracker.detected_encounter or "").lower():
                self.free_rerolls_est += 3
        if any("commerce core" in a.lower() for a in self.held_augments):
            self.free_rerolls_est = max(self.free_rerolls_est, 3)
        if any("invested" in a.lower() for a in self.held_augments) and self.gold is not None and self.gold >= 60:
            self.free_rerolls_est = max(self.free_rerolls_est, min(3, (self.gold - 50) // 10))
        if prev_stage_seen and not str(prev_stage_seen).startswith("1-") and not str(prev_stage_seen).endswith("-7"):
            if any("keeping tempo" in a.lower() for a in self.held_augments) and self.win_streak > 0:
                self.free_rerolls_est = max(self.free_rerolls_est, 1)
            if any("calculated loss" in a.lower() for a in self.held_augments) and self.win_streak < 0:
                self.free_rerolls_est = max(self.free_rerolls_est, 1)
        self.rerolls_this_round = 0
        self.fill_attempts_this_round = 0
        self.sell_attempts_this_round = 0
        self.board_optimized_this_round = False
        self._failed_board_ops_this_round = set()
        self.maintained_this_round = False
        self._round_reaction_paused = False
        self.scouted_this_round = False
        self._late_scouted_this_round = False
        self._final_scouted_this_round = False
        self.orbs_swept_this_round = False
        self.orb_pickup_attempts_this_round = 0
        self.items_slammed_this_round = False
        self._invalid_item_targets_this_round = set()
        self._shop_dirty = True
        self._cached_shop = []
        self._tapped_slots_this_shop = set()
        self._shop_version += 1

    def _update_stage_smoothed(self, raw_stage: Optional[str]) -> bool:
        """Monotonic + 2-frame jump filter so single-frame OCR glitches never revert or skip stages."""
        if not raw_stage:
            return False
        s_new, r_new = parse_stage(raw_stage)
        new_idx = s_new * 10 + r_new
        if self.stage is None:
            self.stage = raw_stage
            self._pending_stage = None
            self._on_new_round(raw_stage)
            return True

        s_cur, r_cur = parse_stage(self.stage)
        cur_idx = s_cur * 10 + r_cur
        if new_idx == cur_idx:
            self._pending_stage = None
            return False

        # Never jump backwards in stage (e.g. 3-5 -> 2-3 glitch)
        if new_idx < cur_idx:
            return False

        # Allow normal forward progression (same stage or next stage, <= +11 e.g. 2-7 -> 3-1 or 3-5 -> 3-6)
        if (new_idx - cur_idx) <= 11:
            self.stage = raw_stage
            self._pending_stage = None
            self._on_new_round(raw_stage)
            return True

        # Larger forward jump (> 1 stage): require 2 consecutive identical frames
        if self._pending_stage == raw_stage:
            self.stage = raw_stage
            self._pending_stage = None
            self._on_new_round(raw_stage)
            return True
        self._pending_stage = raw_stage
        return False

    def _update_level_smoothed(self, raw_level: Optional[int]) -> None:
        """Monotonic non-decreasing level filter (+1 accepted immediately, larger jump needs 2 frames)."""
        if raw_level is None:
            return
        lv = int(raw_level)
        if not (1 <= lv <= 10):
            return
        if self.level is None:
            self.level = lv
            self._pending_level = None
            return
        if lv < self.level:
            # Level cannot decrease in TFT
            return
        if lv == self.level or lv == self.level + 1:
            self.level = lv
            self._pending_level = None
            return
        # Jump >= +2 levels in 1 tick: require 2 consecutive matching readings
        if self._pending_level == lv:
            self.level = lv
            self._pending_level = None
        else:
            self._pending_level = lv

    def _update_gold_smoothed(self, raw_gold: Optional[int], round_changed: bool) -> None:
        """Spike-filtered gold update (suppresses single-frame 30 -> 54 OCR spikes)."""
        if raw_gold is None:
            return
        g = int(raw_gold)
        if not (0 <= g <= 250):
            return
        if self.gold is None or round_changed:
            self.gold = g
            self._pending_gold = None
            return
        if abs(g - self.gold) <= 22:
            self.gold = g
            self._pending_gold = None
            return
        # Large sudden same-round gold jump: confirm on 2 consecutive ticks
        if self._pending_gold is not None and abs(g - self._pending_gold) <= 4:
            self.gold = g
            self._pending_gold = None
        else:
            self._pending_gold = g

    def _update_hp_smoothed(self, raw_hp: Optional[int]) -> None:
        """Guard against 1-frame HP OCR glitches both downward (90 -> 3) AND upward (59 -> 100)."""
        if raw_hp is None:
            return
        hp = int(raw_hp)
        if not (0 <= hp <= 130):
            return
        if self.hp is None:
            self.hp = hp
            self._pending_hp = None
            return
        # Normal HP progression: slight decrease (0..-32) or small heal (<= +10)
        if (self.hp - 32) <= hp <= (self.hp + 10):
            self.hp = hp
            self._pending_hp = None
            return
        # Sudden drop > 32 HP OR sudden jump > +10 HP: require 2 consecutive matching frames
        if self._pending_hp is not None and abs(hp - self._pending_hp) <= 5:
            self.hp = hp
            self._pending_hp = None
        else:
            self._pending_hp = hp

    def _record_bench_purchase(self, en_name: str, cost: int) -> None:
        self.tap_counts[en_name] += 1
        self._recompute_owned_counts()
        total = self.owned_counts.get(en_name, 1)

        # Collapse 1* copies on bench when upgrading to 2* (total == 3) or 3* (total == 9)
        if total in (3, 9):
            removed = 0
            for idx, item in enumerate(self.bench_slots):
                if item and item["en_name"] == en_name:
                    self.bench_slots[idx] = None
                    removed += 1
                    if removed >= 2:
                        break
            # If unit isn't already on board, place upgraded copy in first empty slot
            on_board = (en_name in self.board_front_assigned) or (en_name in self.board_back_assigned)
            if not on_board:
                self._insert_bench_unit(en_name, cost, stars=2 if total == 3 else 3)
            return

        self._insert_bench_unit(en_name, cost, stars=1)

    def _insert_bench_unit(self, en_name: str, cost: int, stars: int = 1) -> None:
        role_group = "front" if _is_frontline_unit(self.brain, en_name) else "back"
        entry = {
            "en_name": en_name,
            "cost": cost,
            "role_group": role_group,
            "stars": stars,
            "ts": round(time.time(), 1),
        }
        for i in range(9):
            if self.bench_slots[i] is None:
                self.bench_slots[i] = entry
                return
        # Fallback overwrite last slot if bench tracker drifted
        self.bench_slots[8] = entry

    def _is_bench_full(self) -> bool:
        # Note: UE5 scoreboard `bench_size` is bench slot capacity (always 9), NOT occupied count.
        return sum(1 for x in self.bench_slots if x is not None) >= 9

    def _build_brain_state(self, shop: List[Dict[str, Any]], active_traits: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Clean shop entries: if neither en_name nor raw_text exists, treat slot as already bought
        clean_shop = []
        for card in shop:
            c = dict(card)
            if not c.get("en_name") and not (c.get("raw_text") or "").strip():
                c["bought"] = True
            clean_shop.append(c)

        # Stage/level safe default during opening 2 minutes if OCR missed both on frame 1
        eff_stage = self.stage
        eff_level = self.level
        if eff_stage is None and eff_level is None and (time.time() - self.match_start) < 150:
            eff_stage = "1-2"
            eff_level = 2

        board_units_flat = [dict(u) for row in self.board_grid for u in row if u is not None]
        bench_units_flat = [dict(u) for u in self.bench_slots if u is not None]

        return {
            "stage": eff_stage,
            "gold": self.gold,
            "level": eff_level,
            "xp_needed": self.xp_needed,
            "hp": self.hp,
            "streak": self.streak,
            "win_streak": self.win_streak,
            "team_size": self.team_size,
            "team_size_max": self.team_size_max,
            "shop": clean_shop,
            "active_traits": active_traits if active_traits else self.last_active_traits,
            "owned_counts": dict(self.owned_counts),
            "board_units": board_units_flat,
            "bench_units": bench_units_flat,
            "buff_slots": list(self.buff_slots_live),
            "augments": list(self.held_augments),
            "items": list(self.held_items),
            "components": list(self.held_items),
            "locked_comp": self.current_comp,
            "bench_full": self._is_bench_full(),
            "enemy_scout": self.enemy_scout_summary,
            "combat_diag": dict(getattr(self, "_recent_combat_diag", {}) or {}),
            "current_carry_side": self.current_carry_side,
            "encounter": self.current_encounter or self.log_tracker.detected_encounter,
            "starting_champion": self.starting_champion,
            "free_rerolls": self.free_rerolls_est,
        }

    def _observe_game_toast(
        self,
        toast_info: Optional[Dict[str, Any]],
        context: str = "tick",
        item_name: str = "",
        target_unit: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Inspect live UE5 TFTToastsViewModel / TFTToastSubsystem state, log new game errors, and self-correct."""
        if not isinstance(toast_info, dict):
            return None
        tid = str(toast_info.get("last_id") or "").strip()
        towner = str(toast_info.get("last_owner") or "0x0").strip()
        tactive = bool(toast_info.get("active", False))
        thdr = str(toast_info.get("header") or "").strip()
        tbody = str(toast_info.get("body") or "").strip()
        tmsg = str(toast_info.get("resolved_message") or tbody or "").strip()
        is_err = bool(toast_info.get("is_error", False))
        cur_key = (tid, towner, tbody if tactive else "")

        if not self._toast_baseline_set:
            self._toast_baseline_set = True
            self._last_seen_toast_key = cur_key
            if not tactive:
                return None

        if not tactive and (tid, towner) == (self._last_seen_toast_key[0], self._last_seen_toast_key[1]):
            return None
        if tactive and cur_key == self._last_seen_toast_key:
            return None
        self._last_seen_toast_key = cur_key
        if not tid and not tmsg:
            return None

        evt = {
            "ts": round(time.time(), 3),
            "match_id": self.match_id,
            "stage": self.stage,
            "context": context,
            "id": tid,
            "active": tactive,
            "is_error": is_err,
            "header": thdr,
            "message": tmsg,
            "owner": towner,
        }
        self._pending_tick_toasts.append(evt)
        if is_err:
            self.game_errors_this_match.append(evt)
            try:
                with (LOG_DIR / "tft_game_errors.log").open("a", encoding="utf-8") as gf:
                    gf.write(json.dumps(evt, ensure_ascii=False) + "\n")
            except Exception:
                pass
            print(
                f"[toast][ERR] st={self.stage} ctx={context} id={tid or 'active_toast'} msg='{tmsg}'",
                flush=True,
            )
            # Closed-loop reactive self-correction from live UE5 error toast
            if item_name and target_unit and any(
                k in tid
                for k in (
                    "Item_Invalid", "AlreadyHasTrait", "MustBeOn", "WrongCost",
                    "NoValidItems", "CannotBeBrokenApart", "NoReforge",
                )
            ):
                self._invalid_item_targets_this_round.add((item_name.lower().strip(), target_unit))
            if item_name and "BoardOnly" in tid:
                self._invalid_item_targets_this_round.add((item_name.lower().strip(), "__bench__"))
            if "CannotUseInCombat" in tid or "PlanningOnly" in tid:
                self.combat_status = max(1, self.combat_status)
            if "Overflowed" in tid or "BenchFull_Orb" in tid:
                self.items_slammed_this_round = False
        return evt

    def _log_tick(
        self,
        screen: str,
        action: str,
        parsed: Dict[str, Any],
        brain_decision: Optional[Dict[str, Any]] = None,
        augment_decision: Optional[Dict[str, Any]] = None,
        enemy_scout: Optional[Dict[str, Any]] = None,
        positioning: Optional[Dict[str, Any]] = None,
        grab_ms: float = 0.0,
    ) -> None:
        compact_shop = [
            {
                "slot": c.get("slot"),
                "en_name": c.get("en_name"),
                "apiName": c.get("apiName"),
                "cost": c.get("cost"),
                "bought": bool(c.get("bought")),
                "raw_text": c.get("raw_text", ""),
            }
            for c in (parsed.get("shop") or [])
        ]
        compact_decision = None
        if brain_decision:
            compact_decision = {
                "target_comp": brain_decision.get("target_comp"),
                "target_level": brain_decision.get("target_level"),
                "buy_slots": brain_decision.get("buy_slots"),
                "should_buy_xp": brain_decision.get("should_buy_xp"),
                "xp_clicks": brain_decision.get("xp_clicks"),
                "should_reroll": brain_decision.get("should_reroll"),
                "should_lock_shop": brain_decision.get("should_lock_shop"),
                "interest_floor": brain_decision.get("interest_floor"),
                "gold_after_actions": brain_decision.get("gold_after_actions"),
                "board_stabilized": brain_decision.get("board_stabilized"),
                "rl_advice": brain_decision.get("rl_advice"),
                "reason": brain_decision.get("reason"),
            }

        # R&D #149: Rich ML Telemetry V2 — board_units (exact hexes + stars + items), bench_units, held_items,
        # free_rerolls, per-round combat_result (win/loss + hp_delta), and stage-start lobby_top_boards snapshot!
        compact_board: List[Dict[str, Any]] = []
        for r_t in range(4):
            for c_t in range(7):
                u_t = self.board_grid[r_t][c_t]
                if u_t is not None:
                    compact_board.append(
                        {
                            "en_name": u_t.get("en_name"),
                            "stars": int(u_t.get("stars") or 1),
                            "cost": int(u_t.get("cost") or 1),
                            "row": r_t,
                            "col": c_t,
                            "hp": u_t.get("hp"),
                            "max_hp": u_t.get("max_hp"),
                            "shield": u_t.get("shield"),
                            "mana": u_t.get("mana"),
                            "max_mana": u_t.get("max_mana"),
                            "items": [str(it) for it in (u_t.get("items") or []) if it],
                        }
                    )
        compact_bench: List[Dict[str, Any]] = []
        for b_t, bu_t in enumerate(self.bench_slots):
            if bu_t is not None:
                compact_bench.append(
                    {
                        "slot": b_t,
                        "en_name": bu_t.get("en_name"),
                        "stars": int(bu_t.get("stars") or 1),
                        "cost": int(bu_t.get("cost") or 1),
                        "items": [str(it) for it in (bu_t.get("items") or []) if it],
                    }
                )

        # Track per-round combat_result (win/loss + hp_delta) and capture lobby_top_boards once per stage (or match end)
        combat_result = None
        lobby_top_boards = None
        cur_st_log = str(self.stage or "")
        prev_st_log = getattr(self, "_telem_last_stage", None)
        prev_hp_log = getattr(self, "_telem_last_stage_hp", None)
        live_cr = parsed.get("combat_recap") if isinstance(parsed.get("combat_recap"), dict) else None
        is_new_stage_log = bool(cur_st_log and cur_st_log != prev_st_log)
        if is_new_stage_log:
            if prev_st_log and isinstance(prev_hp_log, int) and isinstance(self.hp, int):
                prev_is_pve_or_car = str(prev_st_log).startswith("1-") or str(prev_st_log).endswith(("-4", "-7"))
                if not prev_is_pve_or_car:
                    _cr_loc_hp = ((live_cr.get("local") or {}).get("hp") if isinstance(live_cr, dict) else None)
                    _cr_opp_cs = int(((live_cr.get("opponent") or {}).get("combat_status") or 0) if isinstance(live_cr, dict) else 0)
                    _is_elim_loss = bool(
                        (screen == "eliminated_modal" and self._spectate_start_ts is None)
                        or (isinstance(_cr_loc_hp, int) and _cr_loc_hp <= 0)
                    )
                    if _is_elim_loss:
                        _eff_hp_end = int(_cr_loc_hp) if (isinstance(_cr_loc_hp, int) and _cr_loc_hp <= 0) else 0
                        hp_d = _eff_hp_end - int(prev_hp_log)
                        _out_res = "loss"
                    else:
                        hp_d = int(self.hp) - int(prev_hp_log)
                        _out_res = "loss" if (hp_d < 0 or _cr_opp_cs == 1) else "win"
                    combat_result = {
                        "prev_stage": prev_st_log,
                        "outcome": _out_res,
                        "hp_delta": hp_d,
                        "streak_after": self.streak,
                    }
            self._telem_last_stage = cur_st_log
            self._telem_last_stage_hp = self.hp
        elif isinstance(self.hp, int) and prev_hp_log is None and cur_st_log:
            self._telem_last_stage = cur_st_log
            self._telem_last_stage_hp = self.hp

        # R&D #177: Per-Unit Combat Damage Recap (TFTCombatRecapViewModel: local + opponent)
        combat_recap_logged = None
        if live_cr:
            _loc_d = int(((live_cr.get("local") or {}).get("total_dmg") or 0))
            _opp_d = int(((live_cr.get("opponent") or {}).get("total_dmg") or 0))
            if _loc_d > 0 or _opp_d > 0:
                self._latest_combat_recap = live_cr
                self._latest_combat_recap_stage = cur_st_log or self._latest_combat_recap_stage
            _opp_obj = live_cr.get("opponent") or {}
            _opp_pname = str(_opp_obj.get("name") or "").strip()
            if _opp_pname and _opp_d > 0:
                _dps_map = {
                    str(u_cr.get("en_name") or u_cr.get("name") or ""): int(u_cr.get("dmg_total") or 0)
                    for u_cr in (_opp_obj.get("units") or [])
                    if isinstance(u_cr, dict) and (u_cr.get("en_name") or u_cr.get("name"))
                }
                if _dps_map:
                    self._opp_recap_dps_by_player[_opp_pname] = _dps_map
                _opp_us = [u_cr for u_cr in (_opp_obj.get("units") or []) if isinstance(u_cr, dict)]
                if _opp_us:
                    self._opp_recap_profile_by_player[_opp_pname] = {
                        "dmg_magic": sum(int(u_cr.get("dmg_magic") or 0) for u_cr in _opp_us),
                        "dmg_phys": sum(int(u_cr.get("dmg_phys") or 0) for u_cr in _opp_us),
                        "dmg_true": sum(int(u_cr.get("dmg_true") or 0) for u_cr in _opp_us),
                        "healed": sum(int(u_cr.get("healed") or 0) for u_cr in _opp_us),
                        "blk_total": sum(int(u_cr.get("blk_total") or 0) for u_cr in _opp_us),
                    }

        _recap_trigger = (
            (is_new_stage_log and bool(prev_st_log) and not str(prev_st_log).endswith("-4") and str(prev_st_log) != "1-1")
            or (screen in ("match_summary", "eliminated_modal") and self._spectate_start_ts is None)
        )
        if _recap_trigger:
            _recap_st = str(prev_st_log if is_new_stage_log else (cur_st_log or self._latest_combat_recap_stage or ""))
            _cand_cr = None
            if live_cr and (
                int(((live_cr.get("local") or {}).get("total_dmg") or 0)) > 0
                or int(((live_cr.get("opponent") or {}).get("total_dmg") or 0)) > 0
            ):
                _cand_cr = live_cr
            elif self._latest_combat_recap:
                _cand_cr = self._latest_combat_recap
            if _cand_cr and _recap_st and _recap_st not in self._logged_recap_stages:
                _loc_cr = _cand_cr.get("local") or {}
                _opp_cr = _cand_cr.get("opponent") or {}
                _loc_tot = int(_loc_cr.get("total_dmg") or 0)
                _opp_tot = int(_opp_cr.get("total_dmg") or 0)
                _opp_nm = str(_opp_cr.get("name") or "")
                _sig = (_loc_tot, _opp_tot, _opp_nm)
                if (_loc_tot > 0 or _opp_tot > 0) and _sig != self._last_logged_recap_sig:
                    self._logged_recap_stages.add(_recap_st)
                    self._last_logged_recap_sig = _sig
                    _loc_cs = int(_loc_cr.get("combat_status") or 0)
                    _opp_cs = int(_opp_cr.get("combat_status") or 0)
                    _loc_hp_cr = _loc_cr.get("hp")
                    _forced_loss = bool(
                        (isinstance(_loc_hp_cr, int) and _loc_hp_cr <= 0)
                        or _opp_cs == 1
                        or (screen == "eliminated_modal" and self._spectate_start_ts is None)
                    )
                    if _forced_loss:
                        _out_cr = "loss"
                    elif isinstance(combat_result, dict):
                        _out_cr = combat_result.get("outcome")
                    else:
                        _out_cr = "win" if _loc_cs == 1 else ("loss" if _loc_cs == 2 else None)
                    _hp_d_cr = combat_result.get("hp_delta") if isinstance(combat_result, dict) else None
                    if _forced_loss and isinstance(_loc_hp_cr, int) and _loc_hp_cr <= 0 and isinstance(prev_hp_log, int):
                        _hp_d_cr = int(_loc_hp_cr) - int(prev_hp_log)
                    combat_recap_logged = {
                        "stage": _recap_st,
                        "outcome": _out_cr,
                        "hp_delta": _hp_d_cr,
                        "local": _loc_cr,
                        "opponent": _opp_cr,
                    }
                    try:
                        _cr_file_rec = {
                            "match_id": self.match_id,
                            "ts": round(time.time(), 3),
                            "stage": _recap_st,
                            "comp": self.current_comp,
                            "level": self.level,
                            "hp": self.hp,
                            "outcome": _out_cr,
                            "hp_delta": combat_recap_logged["hp_delta"],
                            "local": _loc_cr,
                            "opponent": _opp_cr,
                        }
                        with (LOG_DIR / "combat_recap_history.jsonl").open("a", encoding="utf-8") as cf:
                            cf.write(json.dumps(_cr_file_rec, ensure_ascii=False) + "\n")
                    except Exception:
                        pass
                    _my_top = ", ".join(
                        f"{u.get('en_name') or u.get('name')}{u.get('stars', 1)}*={u.get('dmg_total', 0)}"
                        for u in (_loc_cr.get("units") or [])[:4]
                    )
                    _op_top = ", ".join(
                        f"{u.get('en_name') or u.get('name')}{u.get('stars', 1)}*={u.get('dmg_total', 0)}"
                        for u in (_opp_cr.get("units") or [])[:3]
                    )
                    print(
                        f"[recap] st={_recap_st} {str(_out_cr or '?').upper()} vs {_opp_nm or 'PvE'} "
                        f"| my({_loc_tot}): [{_my_top}] | opp({_opp_tot}): [{_op_top}]",
                        flush=True,
                    )

        if (is_new_stage_log or screen in ("match_summary", "eliminated_modal")) and self.last_scoreboard:
            alive_sb = [
                sb_r for sb_r in self.last_scoreboard
                if isinstance(sb_r, dict) and not sb_r.get("is_local") and (sb_r.get("board_units") or [])
            ]
            alive_sb.sort(key=lambda r_sb: -(int(r_sb.get("hp") or 0)))
            max_sb_save = 8 if screen == "eliminated_modal" else 2
            lobby_top_boards = [
                {
                    "name": sb_r.get("name"),
                    "hp": sb_r.get("hp"),
                    "level": sb_r.get("level"),
                    "streak": sb_r.get("streak"),
                    "units": [
                        {
                            "en_name": u_sb.get("en_name"),
                            "stars": int(u_sb.get("stars") or 1),
                            "row": u_sb.get("row"),
                            "col": u_sb.get("col"),
                            "hp": u_sb.get("hp"),
                            "max_hp": u_sb.get("max_hp"),
                            "shield": u_sb.get("shield"),
                            "mana": u_sb.get("mana"),
                            "max_mana": u_sb.get("max_mana"),
                            "traits": list(u_sb.get("traits") or []),
                            "items": [str(x) for x in (u_sb.get("items") or []) if x],
                        }
                        for u_sb in (sb_r.get("board_units") or [])[:11]
                        if isinstance(u_sb, dict) and u_sb.get("en_name")
                    ],
                }
                for sb_r in alive_sb[:max_sb_save]
            ]

        rec = {
            "match_id": self.match_id,
            "queue_mode": self.queue_mode,
            "ts": round(time.time(), 3),
            "elapsed_s": round(time.time() - self.match_start, 2),
            "tick": self.tick,
            "planning_tick": self.planning_ticks,
            "source": parsed.get("source", self._last_source),
            "screen": screen,
            "shop_open": bool(parsed.get("shop_open", False)),
            "shop_locked": bool(parsed.get("shop_locked", False)),
            "armory_visible": bool(parsed.get("armory_visible", False)),
            "phase": (
                ("combat" if self.combat_status != 0 else "planning")
                if parsed.get("source", self._last_source) == "memory"
                else self.log_tracker.current_phase
            ),
            "encounter": self.current_encounter or self.log_tracker.detected_encounter,
            "stage": self.stage,
            "stage_ocr": parsed.get("stage"),
            "timer": parsed.get("timer"),
            "gold": self.gold,
            "gold_ocr": parsed.get("gold"),
            "level": self.level,
            "level_ocr": parsed.get("level"),
            "xp_text": parsed.get("xp_text"),
            "xp_needed": self.xp_needed,
            "hp": self.hp,
            "hp_ocr": parsed.get("self_hp"),
            "team_size": self.team_size,
            "team_size_max": self.team_size_max,
            "streak": self.streak,
            "alive_count": self.alive_count,
            "free_rerolls": int(self.free_rerolls_est or 0),
            "shop": compact_shop,
            "active_traits": parsed.get("active_traits") or [],
            "owned_counts": dict(self.owned_counts),
            "board_units": compact_board,
            "bench_units": compact_bench,
            "held_items": [str(x) for x in self.held_items if x],
            "held_augments": list(self.held_augments),
            "target_comp": self.current_comp,
            "brain_decision": compact_decision,
            "augment_decision": augment_decision,
            "enemy_scout": enemy_scout,
            "lobby_top_boards": lobby_top_boards,
            "combat_result": combat_result,
            "combat_recap": combat_recap_logged,
            "positioning": positioning,
            "action": action,
            "placement": self.placement,
            "probes": parsed.get("probes") or {},
            "ocr_summary": parsed.get("ocr_summary") or [],
            "grab_ms": round(grab_ms, 1),
            "parse_ms": parsed.get("parse_ms", 0.0),
            "rpc": (
                {
                    "ready": bool(self.rpc._available),
                    "ok": self.rpc.stats["ok"],
                    "err": self.rpc.stats["err"],
                    "last_err": self.rpc.stats["last_err"],
                    "errors": self.rpc.drain_errors(),
                }
                if self.rpc is not None
                else None
            ),
            "game_toasts": list(self._pending_tick_toasts),
            "game_errors_total": len(self.game_errors_this_match),
            "battery": self.battery,
        }
        self._pending_tick_toasts.clear()
        self.tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.tf.flush()

    def _collect_loot_orbs(
        self,
        stage_str: str,
        stage_num: int,
        round_num: int,
        awaiting_augment_popup: bool,
        actions: List[str],
    ) -> bool:
        """R&D #265: Collect live UE5 loot orbs & gold coins BEFORE shop buys, XP, rerolls, & item crafting.

        Refreshes gold, held_items, item_actors, board/bench units, traits, and scoreboard directly from RAM
        immediately after pickup so select_comp, buy_slots, XP leveling, and item slams all use post-orb state!
        """
        if self.dry_run:
            return False
        has_live_mem_orbs = bool(
            self._last_source == "memory"
            and self.loots_live
            and self.orb_pickup_attempts_this_round < 5
        )
        need_orbs = (
            not awaiting_augment_popup
            and self._in_planning_phase()
            and (
                has_live_mem_orbs
                or (
                    not self.orbs_swept_this_round
                    and self._last_source != "memory"
                    and (
                        stage_str in POST_PVE_STAGES
                        or (stage_str in PVE_STAGES and stage_num == 1)
                        or (stage_num >= 2 and round_num in (2, 5, 6))
                    )
                )
            )
        )
        if not need_orbs:
            return False

        picked_any = False
        if self._last_source == "memory" and self.loots_live:
            self.orb_pickup_attempts_this_round += 1
            total_collected_walk = 0
            cur_xy_w = [79800.0, 0.0]
            # Up to 2 chained sub-passes so `?` orbs that burst into scattered BP_GoldCoin_C coins are swept immediately!
            # Guard: on a 9/9 full bench, ONLY collect BP_GoldCoin_C coins and skip champion `?` orbs so bench clears first!
            for sub_pass in range(2):
                if not self.loots_live:
                    break
                bench_full_orb = self._is_bench_full()
                # Auto-clear 1 junk 1* bench slot right before orb pickup to eliminate DA_Toast_Item_BenchFull!
                has_non_coin_orb = any("Coin" not in str(lt.get("kind") or "") for lt in self.loots_live[:16])
                if bench_full_orb and has_non_coin_orb:
                    comp_id_orb = self.current_comp or ""
                    comp_rec_orb = self.brain.comp_by_id.get(comp_id_orb, {})
                    comp_all_orb = (self.brain.comp_unit_sets.get(comp_id_orb) or {}).get("all", set())
                    core_orb = {
                        (comp_rec_orb.get("main_carry") or {}).get("en_name", ""),
                        (comp_rec_orb.get("main_tank") or {}).get("en_name", ""),
                        (comp_rec_orb.get("secondary_carry") or {}).get("en_name", ""),
                    }
                    sell_cand_orb: Optional[Tuple[int, int, Dict[str, Any]]] = None
                    for bi_o, bu_o in enumerate(self.bench_slots):
                        if bu_o is None or bu_o.get("immovable"):
                            continue
                        u_nm_o = str(bu_o.get("en_name") or "")
                        u_st_o = int(bu_o.get("stars") or 1)
                        u_cost_o = int(bu_o.get("cost") or 1)
                        if u_st_o >= 2 or u_cost_o >= 4 or u_nm_o in core_orb or (bu_o.get("items") or []):
                            continue
                        in_comp_o = u_nm_o in comp_all_orb
                        is_pair_o = (self.owned_counts.get(u_nm_o, 0) % 3) == 2
                        # Prefer selling off-comp 1* non-pair units first (never sell pairs or high-cost carries)
                        if in_comp_o and is_pair_o:
                            continue
                        prio_sell = (0 if not in_comp_o else 50) + (20 if is_pair_o else 0) + u_cost_o * 5
                        if sell_cand_orb is None or prio_sell < sell_cand_orb[0]:
                            sell_cand_orb = (prio_sell, bi_o, bu_o)
                    if sell_cand_orb is not None:
                        _, s_bi, s_bu = sell_cand_orb
                        if self._sell_bench_op(s_bi, s_bu):
                            self.bench_slots[s_bi] = None
                            bench_full_orb = self._is_bench_full()
                            actions.append(f"orb_clear_bench[{s_bu.get('en_name')}]")
                            time.sleep(0.18)
                rem_loots = [
                    dict(lt)
                    for lt in self.loots_live[:16]
                    if (not bench_full_orb) or ("Coin" in str(lt.get("kind") or ""))
                ]
                if not rem_loots:
                    # Defer non-coin orbs until Step 2b clears bench space!
                    self.orb_pickup_attempts_this_round = max(0, self.orb_pickup_attempts_this_round - 1)
                    break
                ordered_loots: List[Dict[str, Any]] = []
                while rem_loots:
                    rem_loots.sort(
                        key=lambda item_l: (
                            ((item_l.get("pos") or cur_xy_w)[0] - cur_xy_w[0]) ** 2
                            + ((item_l.get("pos") or cur_xy_w)[1] - cur_xy_w[1]) ** 2
                        )
                    )
                    nxt_l = rem_loots.pop(0)
                    if nxt_l.get("pos") and len(nxt_l["pos"]) >= 2:
                        cur_xy_w = [float(nxt_l["pos"][0]), float(nxt_l["pos"][1])]
                    ordered_loots.append(nxt_l)

                prev_pos_w: Optional[List[float]] = None
                had_non_coin_orb = False
                aborted_walk = False
                for lt in ordered_loots[:14]:
                    if self.mem_reader is not None:
                        d_chk = self.mem_reader.read_raw()
                        if d_chk and (
                            d_chk.get("augments")
                            or d_chk.get("armory_visible")
                            or int(d_chk.get("combat_status", 0) or 0) != 0
                            or (
                                stage_str not in PVE_STAGES
                                and isinstance(d_chk.get("timer"), (int, float))
                                and 0 < float(d_chk.get("timer")) <= 5.0
                            )
                        ):
                            aborted_walk = True
                            break
                    lkind = str(lt.get("kind") or "")
                    is_coin = "Coin" in lkind
                    if not is_coin:
                        had_non_coin_orb = True
                    lpos = lt.get("pos")
                    lxy = lt.get("screen_xy")
                    # R&D #255: Faster orb-walk cadence (12 Raptors orbs in ~5-6s instead of 14s!)
                    walk_wait = 0.30 if is_coin else 0.52
                    if lpos and len(lpos) >= 2:
                        if prev_pos_w is not None:
                            dist_w = ((float(lpos[0]) - prev_pos_w[0]) ** 2 + (float(lpos[1]) - prev_pos_w[1]) ** 2) ** 0.5
                            if is_coin:
                                walk_wait = min(0.55, max(0.24, dist_w / 1700.0))
                            else:
                                walk_wait = min(0.82, max(0.42, dist_w / 1450.0))
                        else:
                            walk_wait = 0.42 if is_coin else 0.62
                        prev_pos_w = [float(lpos[0]), float(lpos[1])]
                    if self._rpc_ready() and lpos and len(lpos) >= 3 and self.rpc is not None:
                        self.rpc.move_tactician(lpos[0], lpos[1], lpos[2], min_interval_s=0.22 if is_coin else 0.30)
                        time.sleep(walk_wait)
                        picked_any = True
                        total_collected_walk += 1
                    elif lxy:
                        self._set_shop_open(False)
                        tap(self.serial, lxy[0], lxy[1])
                        time.sleep(max(0.40 if is_coin else 0.60, walk_wait))
                        picked_any = True
                        total_collected_walk += 1

                if self.mem_reader is not None:
                    if had_non_coin_orb and not aborted_walk:
                        # Allow 0.22s for burst BP_GoldCoin_C actors from popped `?` orbs to spawn in PersistentLevel!
                        time.sleep(0.22)
                    post_loot_st = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                    if post_loot_st:
                        orb_toast = self._observe_game_toast(post_loot_st.get("toast"), context="pickup_orbs")
                        self.loots_live = list(post_loot_st.get("loots") or [])
                        if isinstance(post_loot_st.get("gold"), int) and post_loot_st["gold"] >= 0:
                            self.gold = int(post_loot_st["gold"])
                        if post_loot_st.get("level") is not None:
                            self.level = int(post_loot_st["level"])
                        if post_loot_st.get("xp_text"):
                            self.xp_text = post_loot_st["xp_text"]
                            self.xp_needed = _parse_xp_needed(self.xp_text)
                        if post_loot_st.get("timer") is not None:
                            self.timer = post_loot_st["timer"]
                        if post_loot_st.get("team_size") is not None:
                            self.team_size = int(post_loot_st.get("team_size", 0) or 0)
                        if post_loot_st.get("team_size_max") is not None:
                            self.team_size_max = int(post_loot_st.get("team_size_max", 0) or 0)
                        if post_loot_st.get("items") is not None:
                            self.held_items = [str(x) for x in post_loot_st["items"] if x]
                            self.item_actors_live = list(post_loot_st.get("item_actors") or [])
                        if post_loot_st.get("units"):
                            self._sync_units_from_memory(post_loot_st["units"])
                        if post_loot_st.get("active_traits"):
                            self.last_active_traits = post_loot_st["active_traits"]
                        if post_loot_st.get("scoreboard"):
                            self.last_scoreboard = post_loot_st["scoreboard"]
                            local_row_l = next((r for r in post_loot_st["scoreboard"] if r.get("is_local")), None)
                            if local_row_l is not None and local_row_l.get("bench_size") is not None:
                                self.bench_size_mem = int(local_row_l["bench_size"])
                        if (orb_toast and "BenchFull" in str(orb_toast.get("id") or "")) or self._is_bench_full():
                            # Stop walking into full bench so Step 2b sells immediately, then sweep remaining orbs next tick!
                            aborted_walk = True
                            self.orb_pickup_attempts_this_round = max(0, self.orb_pickup_attempts_this_round - 1)
                if aborted_walk or not self.loots_live:
                    break

            if picked_any:
                self.items_slammed_this_round = False
                self.board_optimized_this_round = False
                actions.append(f"pickup_orbs_{total_collected_walk}")
            self.orbs_swept_this_round = (not self.loots_live) or (self.orb_pickup_attempts_this_round >= 5)

        # RAM-only pixel orb scan strictly for OCR fallback mode (in memory mode, tft_state scans BP_*Orb_C / TFTLoot directly!)
        if not picked_any and self._last_source != "memory":
            self._set_shop_open(False)
            _, buf_orb, w_orb, h_orb = vision_ram.grab_frame_ram(self.serial)
            orb_pts = vision_ram.detect_loot_orbs_ram(buf_orb, w_orb, h_orb, max_orbs=5) if buf_orb else []
            walk_pts: List[List[int]] = [[cx, cy] for cx, cy in orb_pts]
            if stage_str in POST_PVE_STAGES and len(walk_pts) < 2:
                walk_pts.extend([list(p) for p in self.orb_points])
            elif not walk_pts and (stage_str in PVE_STAGES and stage_num == 1):
                walk_pts.extend([list(p) for p in self.orb_points[:3]])
            if walk_pts:
                for ox, oy in walk_pts[:6]:
                    tap(self.serial, ox, oy)
                    time.sleep(0.95)
                picked_any = True
                actions.append(f"sweep_orbs_{len(orb_pts)}c" if orb_pts else "sweep_orbs")
            self.orbs_swept_this_round = True
        return picked_any

    def _deploy_and_maintain_board(
        self, brain_state: Dict[str, Any], actions: List[str]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Close shop, sweep remaining orbs, deploy bench units onto positioned hexes, slam items, and scout."""
        if self.dry_run:
            return None, None

        stage_str = self.stage or "1-2"
        stage_num, round_num = parse_stage(stage_str, self.level)
        eff_level = self.level or min(9, max(3, stage_num + 2))
        pos_plan = self.brain.plan_positioning(brain_state)
        front_hexes = [h["screen_xy"] for h in pos_plan["frontline_hexes"]]
        back_hexes = [h["screen_xy"] for h in pos_plan["backline_hexes"]]
        pos_log: Dict[str, Any] = {
            "comp_id": pos_plan["comp_id"],
            "carry_side": pos_plan["carry_side"],
            "frontline_top": front_hexes[0] if front_hexes else [1020, 630],
            "backline_top": back_hexes[0] if back_hexes else [1680, 760],
            "deployed": [],
            "swapped": False,
        }

        # Ensure shop is verified CLOSED to access full board, orbs, item bench, and scouting!
        self._set_shop_open(False)

        # 0) While shop is closed, skip slow OCR capture if UE5 memory already gave traits & scoreboard!
        if self._last_source != "memory" or not self.last_active_traits:
            img_cl, buf_cl, w_cl, h_cl = vision_ram.grab_frame_ram(self.serial)
            if img_cl is not None and buf_cl is not None and w_cl == vision_ram.EXPECTED_W:
                sb_rows, sb_hp, sb_alive = vision_ram.parse_scoreboard(img_cl, buf_cl, w_cl, h_cl)
                tr_cl = vision_ram.parse_active_traits(img_cl)
                if sb_hp is not None and self._last_source != "memory":
                    self._update_hp_smoothed(sb_hp)
                    self.ocr_obs["hp_ok"] += 1
                if sb_alive and self._last_source != "memory":
                    self.alive_count = sb_alive
                if sb_rows and self._last_source != "memory":
                    self.last_scoreboard = sb_rows
                if tr_cl:
                    self.last_active_traits = tr_cl
                    self.ocr_obs["traits_nonempty"] += 1

        # 1) Secondary Loot-Orb Sweep (handles any deferred orbs after bench clears or newly spawned mid-round orbs)
        aug_grace_sec = 42 if self._last_source == "memory" else 25
        awaiting_augment_popup = (
            stage_str in ("2-1", "3-2", "4-2")
            and stage_str not in self.augment_stages_picked
            and self.timer is not None
            and self.timer >= aug_grace_sec
        )
        self._collect_loot_orbs(stage_str, stage_num, round_num, awaiting_augment_popup, actions)

        # 2) Ground-Truth Board Optimizer & Role-Aware Deployment (only during Planning phase!)
        if self._in_planning_phase() and (not self.board_optimized_this_round or self.new_buys_pending_deploy or (self.team_size_max > 0 and self.team_size < self.team_size_max)):
            def _units_sig() -> Optional[Tuple[Tuple[int, int, str], ...]]:
                if self.mem_reader is None or self._last_source != "memory":
                    return None
                rw = self.mem_reader.read_raw()
                if not rw:
                    return None
                return tuple(sorted((int(u.get("loc", 0)), int(u.get("slot", -1)), str(u.get("data", ""))) for u in (rw.get("units") or [])))
            comp_rec = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
            main_carry = (comp_rec.get("main_carry") or {}).get("en_name", "")
            sec_carry = (comp_rec.get("secondary_carry") or {}).get("en_name", "")
            main_tank = (comp_rec.get("main_tank") or {}).get("en_name", "")
            usets = self.brain.comp_unit_sets.get(pos_plan["comp_id"], {})
            comp_late = usets.get("late", set())
            comp_mid = usets.get("mid", set())
            comp_all = usets.get("all", set())
            comp_core_traits = self.brain.comp_trait_sets.get(pos_plan["comp_id"], set())
            core_target_map = {
                str(ct.get("en_name") or ""): int(ct.get("target") or 1)
                for ct in (comp_rec.get("core_traits") or [])
                if ct.get("en_name")
            }
            _best_ct = max((comp_rec.get("core_traits") or [{}]), key=lambda ct: int(ct.get("target") or 0)) if comp_rec.get("core_traits") else {}
            primary_core_trait = str(_best_ct.get("en_name") or "")
            primary_core_target = int(_best_ct.get("target") or 0)
            has_verticality_aug = any("verticality" in str(a).lower() for a in self.held_augments)
            has_big_solo_aug = any("big solo" in str(a).lower() for a in self.held_augments)
            held_aug_traits: set = set()
            for h_aug in self.held_augments:
                h_low = str(h_aug or "").lower()
                if any(k in h_low for k in ("crest", "crown", "circlet", "emblem")):
                    continue
                a_rec_h = self.brain.aug_by_norm.get(_brain_norm(str(h_aug)))
                if a_rec_h:
                    for tr_h in (a_rec_h.get("associatedTraits") or []):
                        held_aug_traits.add(self.brain._trait_en_name(tr_h))
            if has_big_solo_aug and primary_core_trait == "Heartsteel":
                primary_core_target = max(primary_core_target, 5)
                core_target_map["Heartsteel"] = max(core_target_map.get("Heartsteel", 3), 5)

            def _resolve_comp_unit(nm_chk: str, api_hint: Optional[str] = None) -> Dict[str, Any]:
                eff_api = api_hint
                if not eff_api and nm_chk == "Akali":
                    eff_api = "DA_Akali_TrueDamage19" if pos_plan["comp_id"] == "true_damage_akali_yasuo" else "DA_AkaliKDA19"
                return self.brain.resolve_champion(en_name=nm_chk, api_name=eff_api) or {}

            def _has_primary_trait(nm_chk: str) -> bool:
                if not primary_core_trait:
                    return False
                cr = _resolve_comp_unit(nm_chk)
                return primary_core_trait in set(cr.get("traits") or [])

            unique_5c_traits_board = {
                "Record Mogul", "Disco", "Beat Master", "Windblessed", "Melodic Heart",
                "Tango", "Hype Man", "Mariachi", "Goth", "Producer", "Boy Band", "One Monster Band",
            }

            def _unit_power(u: Dict[str, Any]) -> int:
                nm = u["en_name"]
                items_n = min(3, len(u.get("items") or []))
                champ_rec_u = _resolve_comp_unit(nm, u.get("apiName"))
                u_traits = set(champ_rec_u.get("traits") or [])
                # R&D #242A: Count equipped Trait Emblems (e.g. K/DA Emblem on Ekko 2* in #115 4-6) as live traits
                # and strongly protect >=3-cost or >=2* in-comp Emblem holders from being benched for weaker 1* units!
                _has_incomp_emblem = False
                for _it_u in (u.get("items") or []):
                    _it_ul = str(_it_u or "").lower()
                    if "emblem" in _it_ul:
                        _emb_tr = _it_ul.replace("emblem", "").strip()
                        for _ct_u in comp_core_traits:
                            if _emb_tr and (_emb_tr in _ct_u.lower() or _ct_u.lower() in _emb_tr):
                                u_traits.add(_ct_u)
                                _has_incomp_emblem = True
                core_trait_hits = len(u_traits & comp_core_traits)
                has_primary_trait = bool(primary_core_trait and primary_core_trait in u_traits)
                is_late_offcomp_lowcost = (
                    nm not in comp_all
                    and u["cost"] <= 2
                    and (
                        (((stage_num == 2 and round_num >= 5) or stage_num >= 3) and u["stars"] == 1)
                        or (((stage_num == 4 and round_num >= 5) or stage_num >= 5) and u["stars"] < 3)
                    )
                )
                sc = u["cost"] * 12 + (55 if u["stars"] == 2 else (140 if u["stars"] >= 3 else 0))
                # Strongly protect itemized units, EXCEPT Stage 4-5+ off-comp 1-2c 2* Emblem/item holders
                # (benching them triggers immediate bench sale + free item/Emblem recovery onto 4/5-cost units!)
                if not is_late_offcomp_lowcost:
                    sc += items_n * 45
                    if _has_incomp_emblem:
                        sc += 85
                aug_trait_bonus = 24 if bool(u_traits & held_aug_traits) else 0
                trait_syn_bonus = min(20, core_trait_hits * 10) + (22 if (stage_num >= 4 and has_primary_trait) else 0) + aug_trait_bonus
                if nm == main_carry:
                    sc += 95 + trait_syn_bonus
                elif nm == main_tank:
                    sc += 85 + trait_syn_bonus
                elif nm == sec_carry:
                    sc += 76 + trait_syn_bonus
                elif nm in comp_late:
                    sc += (66 if stage_num >= 4 else 42) + trait_syn_bonus
                elif nm in comp_mid:
                    sc += 26 + min(12, core_trait_hits * 6)
                elif nm in comp_all:
                    sc += (12 if stage_num <= 3 else -10) + min(8, core_trait_hits * 4)
                elif stage_num >= 4 and u["cost"] >= 5:
                    # Stage 4+ S-tier 5/7-cost legendary splash outranks unitemized low-cost filler without breaking core late synergies!
                    has_valuable_splash = bool(core_trait_hits > 0 or (u_traits & unique_5c_traits_board))
                    sc += (38 if u["stars"] >= 2 else 18) + (12 if has_valuable_splash else 0)
                elif stage_num >= 4 and u["cost"] <= 2 and (items_n == 0 or is_late_offcomp_lowcost):
                    # Stage 4+: aggressively phase out off-comp 1-2 cost 2* filler (e.g. Qiyana 2*, Graves 2*)!
                    sc -= 45
                elif stage_num == 3 and u["cost"] == 1 and items_n == 0:
                    sc -= 15
                # Set 19 active board-presence unlock drivers (Xayah -> Wukong/Janna/Lee Sin; 12 K/DA stars -> K/DA Akali; 5 BP/Jugg -> Zac)
                if pos_plan["comp_id"] == "gufeng_xayah_leesin" and nm == "Xayah":
                    sc += 42
                elif pos_plan["comp_id"] == "kda_choreographer_ahri" and self.owned_counts.get("Akali", 0) == 0 and "K/DA" in u_traits:
                    sc += 26
                elif pos_plan["comp_id"] == "beach_pop_arcanist_ap" and self.owned_counts.get("Zac", 0) == 0 and bool(u_traits & {"Beach Pop", "Juggernaut"}):
                    sc += 26
                elif pos_plan["comp_id"] == "pentakill_juggernaut_bruiser" and self.owned_counts.get("Mordekaiser", 0) == 0 and "Pentakill" in u_traits:
                    sc += 26
                return sc

            swipes_done = 0
            if self._mem_units_synced:
                # --- A) Exact ground-truth board/bench optimization from UE5 memory ---
                board_list: List[Tuple[int, int, Dict[str, Any]]] = []
                for r_i in range(4):
                    for c_i in range(7):
                        u_cell = self.board_grid[r_i][c_i]
                        # Exclude immovable non-champion summons (e.g. InfernalIdol, TargetDummy)
                        # so opt_board NEVER tries to swap bench carries onto an immovable totem!
                        if u_cell is not None and not u_cell.get("immovable"):
                            board_list.append((r_i, c_i, u_cell))
                board_names = {u["en_name"] for _, _, u in board_list}
                front_on_board = sum(1 for _, _, u in board_list if u["role_group"] == "front")
                max_slots = self.team_size_max if self.team_size_max > 0 else eff_level
                cur_slots = len(board_list)

                valid_buff_rcs: List[Tuple[int, int]] = []
                if any("it's me, baby" in str(a).lower() for a in self.held_augments):
                    valid_buff_rcs.append((0, 6))
                if any("find your center" in str(a).lower() for a in self.held_augments):
                    valid_buff_rcs.append((3, 3))
                for bs in self.buff_slots_live:
                    if not isinstance(bs, dict):
                        continue
                    sidx = int(bs.get("slot", -1))
                    mod_low = str(bs.get("mod") or "").lower()
                    if 0 <= sidx < 28 and not any(bad in mod_low for bad in ("debuff", "hazard", "trap", "curse")):
                        rc_b = (sidx // 7, sidx % 7)
                        if rc_b not in valid_buff_rcs:
                            valid_buff_rcs.append(rc_b)

                def _pick_empty_hex(is_front: bool, en_name: Optional[str] = None) -> Optional[Tuple[int, int]]:
                    # 1) Prioritize special buff hexes (K/DA spotlight, Beach Pop stage, encounter/augment modifiers)
                    for rr, cc in valid_buff_rcs:
                        if self.board_grid[rr][cc] is None and ((is_front and rr >= 2) or (not is_front and rr <= 1)):
                            return (rr, cc)
                    # 2) Use MetaTFT Set 19 winrate-ranked hexes (mirrored to live enemy_scout carry_side!)
                    carry_side_cur = str(pos_plan.get("carry_side") or "right")
                    if en_name:
                        allow_back_pref = self.brain.wants_backrow_pos(en_name=en_name)
                        for rr, cc in self.brain.get_preferred_hexes(en_name=en_name, carry_side=carry_side_cur):
                            if self.board_grid[rr][cc] is None and (
                                (is_front and (rr >= 2 or allow_back_pref))
                                or (not is_front and rr <= 1)
                            ):
                                return (rr, cc)
                    pref_rows = [3, 2, 1, 0] if is_front else [0, 1, 2, 3]
                    carry_right = (carry_side_cur != "left")
                    pref_cols = (
                        ([5, 4, 3, 6, 2, 1, 0] if carry_right else [1, 2, 3, 0, 4, 5, 6])
                        if is_front
                        else ([6, 5, 0, 4, 1, 3, 2] if carry_right else [0, 1, 6, 2, 5, 3, 4])
                    )
                    for rr in pref_rows:
                        for cc in pref_cols:
                            if self.board_grid[rr][cc] is None:
                                return (rr, cc)
                    return None

                # A0) Deploy any 0-slot Set 19 Beach Pop placeable instruments sitting on bench onto inner empower hexes!
                INSTRUMENT_APIS = ("bongos", "maracas", "panflute", "rainstick", "steeldrum", "ukelele")
                for b_inst_i, b_inst in enumerate(self.bench_slots):
                    if b_inst is None or swipes_done >= 4:
                        continue
                    api_inst = str(b_inst.get("apiName") or "").lower()
                    nm_inst = str(b_inst.get("en_name") or "").lower()
                    if any(k in api_inst or k in nm_inst for k in INSTRUMENT_APIS):
                        dst_inst_rc = next(
                            ((rr, cc) for rr, cc in ((1, 1), (1, 5), (2, 2), (2, 4), (1, 3), (2, 3)) if self.board_grid[rr][cc] is None),
                            None,
                        )
                        if dst_inst_rc is not None:
                            ir, ic = dst_inst_rc
                            ixy = self._board_rc_xy(ir, ic)
                            if self._move_unit_op(b_inst, self._bench_slot_xy(b_inst_i), "board", ir * 7 + ic, ixy):
                                time.sleep(0.18)
                                self.board_grid[ir][ic] = b_inst
                                self.bench_slots[b_inst_i] = None
                                swipes_done += 1
                                actions.append(f"deploy_instrument[{b_inst['en_name']}]")

                # A0) R&D #152: Carousel / Loot Board Overflow Auto-Rescue (cur_slots > max_slots, e.g. 8/7 with 9/9 full bench!)
                # Prevents Riot's server from auto-selling our 4/5-cost carousel pick (like Yone in match#62 4-5!) at combat start!
                while cur_slots > max_slots and self._mem_units_synced and swipes_done < max_pos_ops:
                    free_b_ov = next((bi for bi, bu in enumerate(self.bench_slots) if bu is None), None)
                    if free_b_ov is None:
                        sell_cands_ov = []
                        for bi, bu in enumerate(self.bench_slots):
                            if bu is None or bu.get("immovable"):
                                continue
                            bnm = bu["en_name"]
                            if bnm in (main_carry, main_tank, sec_carry):
                                continue
                            sprio = (
                                (0 if bnm not in comp_all else 20)
                                + int(bu.get("stars") or 1) * 40
                                + int(bu.get("cost") or 1) * 5
                                + (25 if self.owned_counts.get(bnm, 1) >= 2 else 0)
                                + (50 if (bu.get("items") or []) else 0)
                            )
                            sell_cands_ov.append((sprio, bi, bu))
                        sell_cands_ov.sort(key=lambda x: x[0])
                        if sell_cands_ov and self._rpc_ready() and self.rpc is not None and sell_cands_ov[0][2].get("actor"):
                            _, s_bi, s_bu = sell_cands_ov[0]
                            if self.rpc.shop_sell(s_bu["actor"]):
                                time.sleep(0.20)
                                self.bench_slots[s_bi] = None
                                free_b_ov = s_bi
                                actions.append(f"overflow_sell_bench[{s_bu['en_name']}]")
                        if free_b_ov is None:
                            break
                    ov_board_cands = []
                    for r_o in range(4):
                        for c_o in range(7):
                            u_o = self.board_grid[r_o][c_o]
                            if u_o is None or u_o.get("immovable"):
                                continue
                            opwr = (
                                _unit_power(u_o)
                                + (200 if u_o["en_name"] == main_carry else (120 if u_o["en_name"] in (main_tank, sec_carry) else 0))
                                + len(u_o.get("items") or []) * 45
                            )
                            ov_board_cands.append((opwr, r_o, c_o, u_o))
                    if not ov_board_cands:
                        break
                    ov_board_cands.sort(key=lambda x: x[0])
                    _, or_i, oc_i, ou_i = ov_board_cands[0]
                    oxy = list(ou_i["screen_xy"]) if ou_i.get("screen_xy") else self._board_rc_xy(or_i, oc_i)
                    if self._move_unit_op(ou_i, oxy, "bench", free_b_ov, self._bench_slot_xy(free_b_ov)):
                        time.sleep(0.20)
                        self.board_grid[or_i][oc_i] = None
                        self.bench_slots[free_b_ov] = ou_i
                        board_names = {
                            self.board_grid[rr][cc]["en_name"]
                            for rr in range(4)
                            for cc in range(7)
                            if self.board_grid[rr][cc] is not None
                        }
                        cur_slots -= 1
                        swipes_done += 1
                        actions.append(f"overflow_bench[{ou_i['en_name']}]")
                    else:
                        break

                # A0) R&D #236: Same-champion higher-star upgrade swap! If a strictly higher-star copy of an
                # already-fielded champion sits on bench (e.g. Bard 3* on bench while Bard 1* is fielded in #106 4-3
                # from Bard's Horn/FOURcing, or a 2* orb/Birthday Reunion copy while 1* is on board), swap it in FIRST!
                for b_i_up, b_u_up in enumerate(list(self.bench_slots)):
                    if swipes_done >= 2 or b_u_up is None or b_u_up.get("immovable"):
                        continue
                    b_st_up = int(b_u_up.get("stars") or 1)
                    if b_st_up < 2:
                        continue
                    match_bd = next(
                        (
                            (r_i, c_i, bd_u)
                            for r_i, c_i, bd_u in board_list
                            if bd_u["en_name"] == b_u_up["en_name"]
                            and not bd_u.get("immovable")
                            and int(bd_u.get("stars") or 1) < b_st_up
                            and (
                                len(bd_u.get("items") or []) == 0
                                or b_st_up >= 3
                                or len(b_u_up.get("items") or []) >= len(bd_u.get("items") or [])
                            )
                        ),
                        None,
                    )
                    if match_bd is not None:
                        r_up, c_up, bd_up = match_bd
                        bxy_up = self._bench_slot_xy(b_i_up)
                        tx_up, ty_up = self._board_rc_xy(r_up, c_up)
                        dst_slot_up = r_up * 7 + c_up
                        sig_before_up = _units_sig()
                        self._move_unit_op(
                            b_u_up, bxy_up, "board", dst_slot_up, [tx_up, ty_up],
                            ms=260, dst_unit=bd_up,
                        )
                        time.sleep(0.18)
                        sig_after_up = _units_sig()
                        if sig_before_up is None or sig_after_up is None or sig_after_up != sig_before_up:
                            self.board_grid[r_up][c_up] = b_u_up
                            self.bench_slots[b_i_up] = bd_up
                            board_list = [(rr, cc, b_u_up if (rr == r_up and cc == c_up) else uu) for rr, cc, uu in board_list]
                            pos_log["deployed"].append({"unit": b_u_up["en_name"], "from_bench": b_i_up, "star_upgrade_swap": True, "to": [tx_up, ty_up]})
                            swipes_done += 1

                # A1) Fill open board slots & swap stronger bench units onto weak board units
                cur_primary_cnt = sum(1 for nm_b in board_names if _has_primary_trait(nm_b))
                # R&D #174B: Use live UE5 `next_tier` breakpoints so high vertical tiers beyond core_traits default
                # (e.g., 4/5 -> 5/5 True Damage via Senna 2* over K'Sante 2* sitting on dead odd 3/4 Bodyguard!) are rewarded!
                live_trait_next: Dict[str, Tuple[int, int, int]] = {}
                for _lt in (self.last_active_traits or []):
                    if isinstance(_lt, dict) and _lt.get("en_name"):
                        _lcnt = int(_lt.get("count") or 0)
                        _lnxt = int(_lt.get("next_tier") or 0)
                        _lpre = int(_lt.get("prestige") or 0)
                        if _lcnt > 0:
                            live_trait_next[str(_lt["en_name"])] = (_lcnt, _lnxt, _lpre)

                def _bench_synergy_bonus(bu_chk: Dict[str, Any], bnames: set, prim_cnt: int) -> int:
                    un_c = bu_chk["en_name"]
                    bon = 0
                    if bu_chk["role_group"] == "front" and front_on_board < min(2, max_slots // 2):
                        bon += 35
                    prim_bp_awarded = False
                    if _has_primary_trait(un_c) and un_c not in bnames:
                        hits_hs_bias_bp = (primary_core_trait == "Heartsteel" and (prim_cnt + 1) in (3, 5))
                        if (primary_core_target >= 3 and prim_cnt + 1 == primary_core_target) or hits_hs_bias_bp:
                            bon += 72
                            prim_bp_awarded = True
                        elif primary_core_target >= 3 and prim_cnt < primary_core_target:
                            bon += 36
                        if has_verticality_aug or (has_big_solo_aug and primary_core_trait == "Heartsteel"):
                            bon += 22
                    # Reward completing secondary core_traits breakpoints (e.g., Mel completing 2 R&B + 2 Arcanist over 5c Vi 3/4 Juggernaut!)
                    if un_c not in bnames:
                        u_trs_s = set((_resolve_comp_unit(un_c, bu_chk.get("apiName")).get("traits") or []))
                        sec_hits = [t for t in u_trs_s if t != primary_core_trait and core_target_map.get(t, 0) >= 2]
                        sec_bp_awarded: set = set()
                        if sec_hits:
                            tr_cnts_now: Counter = Counter()
                            for bnm_s in bnames:
                                for tr_s in (_resolve_comp_unit(bnm_s).get("traits") or []):
                                    tr_cnts_now[tr_s] += 1
                            for t_sec in sec_hits:
                                if tr_cnts_now[t_sec] + 1 == core_target_map[t_sec]:
                                    bon += 32
                                    sec_bp_awarded.add(t_sec)
                        # R&D #174B: Also reward live UE5 `next_tier` vertical breakpoints (e.g. 4/5 -> 5/5 True Damage!)
                        for t_live in u_trs_s:
                            if (t_live == primary_core_trait and prim_bp_awarded) or t_live in sec_bp_awarded:
                                continue
                            lt_info = live_trait_next.get(t_live)
                            if lt_info is not None:
                                l_cnt, l_nxt, _l_pre = lt_info
                                if l_nxt >= 7 and l_cnt + 1 == l_nxt:
                                    bon += 140
                                elif l_nxt >= 5 and l_cnt + 1 == l_nxt:
                                    bon += 58
                                elif l_nxt >= 3 and l_cnt + 1 == l_nxt and t_live in core_target_map:
                                    bon += 32
                    return bon

                bench_scored: List[Tuple[int, int, Dict[str, Any]]] = []
                is_star_attraction_locked = (
                    "5costencounter" in str(self.current_encounter or self.log_tracker.detected_encounter or "").lower()
                    and (stage_num < 4 or (stage_num == 4 and round_num < 6))
                )
                for b_i, b_u in enumerate(self.bench_slots):
                    if b_u is None or b_u.get("immovable") or "sell us for xp" in str(b_u.get("en_name") or "").lower():
                        continue
                    if is_star_attraction_locked and int(b_u.get("cost") or 1) >= 5:
                        continue
                    # Leave off-comp 1* non-pair carousel/orb item-carriers (cost <= 5) on bench so Step 2b sells them and recovers the item!
                    if (
                        stage_num >= 2
                        and cur_slots >= max_slots
                        and b_u["en_name"] not in comp_all
                        and b_u.get("stars", 1) == 1
                        and int(b_u.get("cost") or 1) <= 5
                        and bool(b_u.get("items"))
                        and self.owned_counts.get(b_u["en_name"], 1) < 2
                    ):
                        continue
                    pwr = _unit_power(b_u) + _bench_synergy_bonus(b_u, board_names, cur_primary_cnt)
                    if b_u["en_name"] in board_names:
                        pwr -= 150
                    bench_scored.append((pwr, b_i, b_u))
                bench_scored.sort(key=lambda x: -x[0])

                swapped_in_this_pass: set = set()
                swapped_out_this_pass: set = set()
                for _init_b_pwr, b_idx, b_item in bench_scored:
                    if swipes_done >= 2:
                        break
                    uname = b_item["en_name"]
                    if uname in swapped_out_this_pass:
                        continue
                    cur_primary_cnt = sum(1 for nm_b in board_names if _has_primary_trait(nm_b))
                    b_pwr = _unit_power(b_item) + _bench_synergy_bonus(b_item, board_names, cur_primary_cnt)
                    b_has_prim_cur = _has_primary_trait(uname)
                    is_front = b_item["role_group"] == "front"
                    min_front_guard = 3 if max_slots >= 7 else (2 if max_slots >= 5 else 1)
                    if is_front and front_on_board < min_front_guard and (int(b_item.get("stars") or 1) >= 2 or int(b_item.get("cost") or 1) >= 4):
                        b_pwr += 28
                    bxy = self._bench_slot_xy(b_idx)
                    if cur_slots < max_slots:
                        if uname in board_names and stage_num >= 3:
                            continue
                        op_key_dep = ("deploy", b_idx, uname)
                        if op_key_dep in self._failed_board_ops_this_round:
                            continue
                        empty_rc = _pick_empty_hex(is_front, en_name=uname)
                        if empty_rc is not None:
                            tx, ty = self._board_rc_xy(empty_rc[0], empty_rc[1])
                            dst_slot = empty_rc[0] * 7 + empty_rc[1]
                            sig_before = _units_sig()
                            self._move_unit_op(b_item, bxy, "board", dst_slot, [tx, ty], ms=260)
                            time.sleep(0.18)
                            sig_after = _units_sig()
                            if sig_before is not None and sig_after is not None and sig_after == sig_before:
                                # R&D #246: Record undeployable bench phantom (e.g. Bard 3* in #117 5-3) and CONTINUE
                                # to deploy the next eligible bench unit (e.g. Aphelios 1* into Lv9 slot 9!) instead of breaking!
                                self._failed_board_ops_this_round.add(op_key_dep)
                                continue
                            self.board_grid[empty_rc[0]][empty_rc[1]] = b_item
                            self.bench_slots[b_idx] = None
                            board_list.append((empty_rc[0], empty_rc[1], b_item))
                            board_names.add(uname)
                            cur_slots += 1
                            if is_front:
                                front_on_board += 1
                            pos_log["deployed"].append({"unit": uname, "from_bench": b_idx, "to": [tx, ty]})
                            swipes_done += 1
                    else:
                        if uname in board_names:
                            continue
                        board_name_counts = Counter(u["en_name"] for _, _, u in board_list)
                        board_trait_totals: Counter = Counter()
                        for bnm_t in board_names:
                            for tr_b in (_resolve_comp_unit(bnm_t).get("traits") or []):
                                board_trait_totals[tr_b] += 1
                        for _, _, bu_eq in board_list:
                            for it_eq in (bu_eq.get("items") or []):
                                if "emblem" in str(it_eq).lower():
                                    emb_tr = vision_ram._norm_alnum(str(it_eq).lower().replace("emblem", ""), keep_digits=True)
                                    for ct_k in core_target_map:
                                        if vision_ram._norm_alnum(ct_k, keep_digits=True) == emb_tr:
                                            board_trait_totals[ct_k] += 1
                        b_u_traits = set((self.brain.resolve_champion(en_name=uname) or {}).get("traits") or [])
                        board_kda_stars = sum(
                            int(u_k.get("stars") or 1)
                            for _, _, u_k in board_list
                            if "K/DA" in set((_resolve_comp_unit(u_k["en_name"], u_k.get("apiName")).get("traits") or []))
                        )
                        weakest = None
                        weakest_pwr = 10**9
                        for r_i, c_i, bd_u in board_list:
                            if bd_u["en_name"] in swapped_in_this_pass:
                                continue
                            wp = _unit_power(bd_u)
                            # Heavily penalize duplicate same-name copies on board (2nd copy adds 0 trait stacks & must swap out before unique 2* units!)
                            if board_name_counts[bd_u["en_name"]] > 1 and not (bd_u.get("items") or []):
                                wp -= 150
                            # Stage 4-5+: if an unitemized 1-2c <3* filler's core_traits are ALL already satisfied without it
                            # (e.g. Emblem over-cap or redundant Bodyguard/Hitmaker), let 4/5-cost legends replace it!
                            # Note: Set 19 K/DA scales by total fielded K/DA star levels (3/5/7/10/13/15/21*), NOT unique unit count 7!
                            if (
                                ((stage_num == 4 and round_num >= 5) or stage_num >= 5)
                                and not has_verticality_aug
                                and int(b_item.get("cost") or 1) >= 4
                                and int(bd_u.get("cost") or 9) <= 2
                                and int(bd_u.get("stars") or 1) < 3
                                and not (bd_u.get("items") or [])
                                and bd_u["en_name"] not in (main_carry, main_tank, sec_carry)
                            ):
                                bd_core_trs = set((self.brain.resolve_champion(en_name=bd_u["en_name"]) or {}).get("traits") or []) & set(core_target_map.keys())
                                kda_after_swap = board_kda_stars - (int(bd_u.get("stars") or 1) if "K/DA" in bd_core_trs else 0) + (int(b_item.get("stars") or 1) if "K/DA" in b_u_traits else 0)
                                if all(
                                    (kda_after_swap >= 15)
                                    if ctr == "K/DA"
                                    else ((board_trait_totals[ctr] - 1 + (1 if ctr in b_u_traits else 0)) >= core_target_map[ctr])
                                    for ctr in bd_core_trs
                                ):
                                    wp -= 65
                            # Protect unique primary vertical trait carriers from being swapped out for non-primary filler,
                            # AND symmetrically pull in the final unique piece that completes a >=5 primary vertical breakpoint (e.g. 6/7 -> 7/7 Ionic Spark)!
                            if _has_primary_trait(bd_u["en_name"]) and not b_has_prim_cur and board_name_counts[bd_u["en_name"]] == 1:
                                holds_hs_bias_bp = (primary_core_trait == "Heartsteel" and cur_primary_cnt in (3, 5))
                                _lt_prim_p = live_trait_next.get(primary_core_trait)
                                _near_7_prim = bool(_lt_prim_p is not None and _lt_prim_p[1] >= 7 and _lt_prim_p[0] >= _lt_prim_p[1] - 1)
                                if (primary_core_target >= 3 and cur_primary_cnt == primary_core_target) or holds_hs_bias_bp or _near_7_prim:
                                    # R&D #258: Strongly protect active >=6 vertical breakpoints (e.g. 6/6 Slayer prestige=4 in #122 4-5)
                                    # so an unitemized 1* non-vertical tank (Leona 1*) never kicks the 6th vertical unit (Katarina 1*) off board!
                                    wp += (165 if (_near_7_prim or primary_core_target >= 6) else 95)
                                elif primary_core_target >= 3 and cur_primary_cnt < primary_core_target:
                                    wp += 40
                                if has_verticality_aug or (has_big_solo_aug and primary_core_trait == "Heartsteel"):
                                    wp += 22
                            elif (
                                b_has_prim_cur
                                and uname not in board_names
                                and not _has_primary_trait(bd_u["en_name"])
                                and primary_core_target >= 5
                                and cur_primary_cnt + 1 == primary_core_target
                                and bd_u["en_name"] not in (main_carry, main_tank, sec_carry)
                            ):
                                wp -= (105 if has_verticality_aug else 85)
                            # Symmetrically protect unique units holding secondary core_traits breakpoints (prevents Mel <-> Vi ping-pong!)
                            if board_name_counts[bd_u["en_name"]] == 1:
                                bd_sec_trs = set((_resolve_comp_unit(bd_u["en_name"], bd_u.get("apiName")).get("traits") or []))
                                breaks_any_core_bp = False
                                for ctr_s in bd_sec_trs:
                                    if (
                                        ctr_s != primary_core_trait
                                        and core_target_map.get(ctr_s, 0) >= 2
                                        and ctr_s not in b_u_traits
                                        and board_trait_totals[ctr_s] == core_target_map[ctr_s]
                                    ):
                                        wp += 32
                                        breaks_any_core_bp = True
                                # R&D #174B: If bench unit completes a live >=5 vertical tier (e.g. 4/5 -> 5/5 True Damage)
                                # and this unitemized board unit is NOT holding any active breakpoint (e.g. dead odd 3/4 Bodyguard),
                                # lower wp so the vertical gold breakpoint activates cleanly!
                                b_hits_7plus_live_bp = any(
                                    live_trait_next.get(tr_g) is not None
                                    and live_trait_next[tr_g][1] >= 7
                                    and live_trait_next[tr_g][0] + 1 == live_trait_next[tr_g][1]
                                    and tr_g not in bd_sec_trs
                                    for tr_g in b_u_traits
                                )
                                b_hits_gold_live_bp = b_hits_7plus_live_bp or any(
                                    live_trait_next.get(tr_g) is not None
                                    and live_trait_next[tr_g][1] >= 5
                                    and live_trait_next[tr_g][0] + 1 == live_trait_next[tr_g][1]
                                    and tr_g not in bd_sec_trs
                                    for tr_g in b_u_traits
                                )
                                _bd_its_218 = [str(x).lower() for x in (bd_u.get("items") or []) if x]
                                _bd_only_tg_218 = bool(_bd_its_218) and any("thief" in x for x in _bd_its_218)
                                if (
                                    b_hits_gold_live_bp
                                    and (not breaks_any_core_bp or b_hits_7plus_live_bp)
                                    and (not _bd_its_218 or (b_hits_7plus_live_bp and _bd_only_tg_218 and not breaks_any_core_bp))
                                    and bd_u["en_name"] not in (main_carry, main_tank, sec_carry)
                                    and not (_has_primary_trait(bd_u["en_name"]) and not b_has_prim_cur)
                                ):
                                    wp -= (145 if b_hits_7plus_live_bp else 45)
                            # R&D #201: Protect frontline density! Never bench a tank for a ranged unit when already down to
                            # <= 1 tank (early) or <= 3 tanks on Lv7+ boards (fixes #83 4-5 benching Garen 2* for MF 1*).
                            if bd_u["role_group"] == "front" and front_on_board <= min_front_guard and not is_front:
                                wp += (45 if front_on_board <= 1 else (38 if int(bd_u.get("stars") or 1) >= 2 and int(bd_u.get("cost") or 1) >= 3 else 24))
                            # In-Distribution MetaTFT Lv9 Cap Piece Optimizer (mined from 7,433 real boards!)
                            ada_opt = getattr(self.brain, "all_data_advisor", None)
                            if (
                                ada_opt is not None
                                and getattr(ada_opt, "board_ready", False)
                                and stage_num >= 5
                                and len(board_names) >= 8
                                and uname not in board_names
                                and bd_u["en_name"] not in (main_carry, main_tank)
                            ):
                                cap_sw_bon = ada_opt.get_lv9_swap_score_bonus(self.current_comp or "", bd_u["en_name"], uname)
                                if abs(cap_sw_bon) >= 1.0:
                                    wp -= cap_sw_bon
                            if wp < weakest_pwr:
                                weakest_pwr = wp
                                weakest = (r_i, c_i, bd_u)
                        swap_margin = (
                            12
                            if self._mem_units_synced
                            else (
                                18
                                if (
                                    weakest is not None
                                    and (uname in comp_all or (stage_num >= 4 and b_item.get("cost", 1) >= 5))
                                    and weakest[2]["en_name"] not in comp_all
                                )
                                else 35
                            )
                        )
                        if weakest is not None and b_pwr >= weakest_pwr + swap_margin:
                            wr, wc, wu = weakest
                            op_key = ("swap", b_idx, wr, wc)
                            if op_key in self._failed_board_ops_this_round:
                                continue
                            tx, ty = self._board_rc_xy(wr, wc)
                            dst_slot = wr * 7 + wc
                            sig_before = _units_sig()
                            sold_weakest_direct = False
                            if (
                                (stage_num >= 4 or (stage_num >= 3 and int(wu.get("stars") or 1) == 1))
                                and wu["en_name"] not in comp_all
                                and int(wu.get("cost") or 9) <= 2
                                and int(wu.get("stars") or 1) < 3
                                and int(self.owned_counts.get(wu["en_name"], 1)) < 4
                                and self._rpc_ready()
                                and wu.get("actor")
                                and self.rpc is not None
                            ):
                                if self.rpc.shop_sell(wu["actor"]):
                                    time.sleep(0.18)
                                    sold_weakest_direct = True
                                    self._sold_names_since_sync.add(wu["en_name"])
                                    _ws_copies = 9 if int(wu.get("stars") or 1) >= 3 else (3 if int(wu.get("stars") or 1) == 2 else 1)
                                    self.tap_counts[wu["en_name"]] = max(0, self.tap_counts.get(wu["en_name"], 0) - _ws_copies)
                                    self.log_counts[wu["en_name"]] = max(0, self.log_counts.get(wu["en_name"], 0) - _ws_copies)
                                    self._move_unit_op(b_item, bxy, "board", dst_slot, [tx, ty], ms=260)
                                    time.sleep(0.18)
                            if not sold_weakest_direct:
                                self._move_unit_op(b_item, bxy, "board", dst_slot, [tx, ty], ms=260, dst_unit=wu)
                                time.sleep(0.18)
                            sig_after = _units_sig()
                            if sig_before is not None and sig_after is not None and sig_after == sig_before:
                                # RPC drag_drop / move_actor onto occupied hex rejected -> retry immediately with direct touch swipe!
                                self._move_unit_op(b_item, bxy, "board", dst_slot, [tx, ty], ms=280, dst_unit=wu, force_swipe=True)
                                time.sleep(0.22)
                                sig_after = _units_sig()
                            if sig_before is not None and sig_after is not None and sig_after == sig_before:
                                self._failed_board_ops_this_round.add(op_key)
                                continue
                            self.board_grid[wr][wc] = b_item
                            self.bench_slots[b_idx] = None if sold_weakest_direct else wu
                            if sold_weakest_direct and bool(wu.get("items")) and self.mem_reader is not None:
                                st_sw = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                                if st_sw:
                                    self.held_items = [str(x) for x in (st_sw.get("items") or []) if x]
                                    self.item_actors_live = list(st_sw.get("item_actors") or [])
                            board_list = [(r_i, c_i, u) for r_i, c_i, u in board_list if not (r_i == wr and c_i == wc)]
                            board_list.append((wr, wc, b_item))
                            board_names.discard(wu["en_name"])
                            board_names.add(uname)
                            swapped_out_this_pass.add(wu["en_name"])
                            swapped_in_this_pass.add(uname)
                            if is_front and wu["role_group"] != "front":
                                front_on_board += 1
                            elif not is_front and wu["role_group"] == "front":
                                front_on_board -= 1
                            pos_log["deployed"].append({"unit": uname, "swapped_out": wu["en_name"], "to": [tx, ty]})
                            swipes_done += 1

                # A2) Fix misplaced board units immediately (even on the same round a ranged carry swapped onto a front hex!)
                max_pos_ops = 5 if self._rpc_ready() else 2
                if swipes_done < max_pos_ops and cur_slots > 0:
                    bad_back_in_front = sorted(
                        [(r_i, c_i, u) for r_i, c_i, u in board_list if u["role_group"] == "back" and r_i >= 2],
                        key=lambda x: 0 if x[2]["en_name"] == main_carry else 1,
                    )
                    bad_front_in_back = sorted(
                        [
                            (r_i, c_i, u)
                            for r_i, c_i, u in board_list
                            if u["role_group"] == "front"
                            and r_i <= 1
                            and not self.brain.wants_backrow_pos(en_name=u.get("en_name"))
                        ],
                        key=lambda x: 0 if x[2]["en_name"] == main_tank else 1,
                    )
                    while bad_back_in_front and bad_front_in_back and swipes_done < max_pos_ops:
                        r1, c1, u1 = bad_back_in_front.pop(0)
                        r2, c2, u2 = bad_front_in_back.pop(0)
                        x1, y1 = self._board_rc_xy(r1, c1)
                        x2, y2 = self._board_rc_xy(r2, c2)
                        self._move_unit_op(u1, [x1, y1], "board", r2 * 7 + c2, [x2, y2], ms=260, dst_unit=u2)
                        time.sleep(0.14)
                        self.board_grid[r1][c1] = u2
                        self.board_grid[r2][c2] = u1
                        pos_log["deployed"].append({"reposition_swap": [u1["en_name"], u2["en_name"]]})
                        swipes_done += 1
                    for r1, c1, u1 in bad_back_in_front:
                        if swipes_done >= max_pos_ops:
                            break
                        empty_back = _pick_empty_hex(is_front=False, en_name=u1.get("en_name"))
                        if empty_back is not None and empty_back[0] <= 1:
                            x1, y1 = self._board_rc_xy(r1, c1)
                            x2, y2 = self._board_rc_xy(empty_back[0], empty_back[1])
                            self._move_unit_op(u1, [x1, y1], "board", empty_back[0] * 7 + empty_back[1], [x2, y2], ms=260)
                            time.sleep(0.14)
                            self.board_grid[r1][c1] = None
                            self.board_grid[empty_back[0]][empty_back[1]] = u1
                            pos_log["deployed"].append({"move_back": u1["en_name"], "to": [x2, y2]})
                            swipes_done += 1
                    for r1, c1, u1 in bad_front_in_back:
                        if swipes_done >= max_pos_ops:
                            break
                        empty_front = _pick_empty_hex(is_front=True, en_name=u1.get("en_name"))
                        if empty_front is not None and empty_front[0] >= 2:
                            x1, y1 = self._board_rc_xy(r1, c1)
                            x2, y2 = self._board_rc_xy(empty_front[0], empty_front[1])
                            self._move_unit_op(u1, [x1, y1], "board", empty_front[0] * 7 + empty_front[1], [x2, y2], ms=260)
                            time.sleep(0.14)
                            self.board_grid[r1][c1] = None
                            self.board_grid[empty_front[0]][empty_front[1]] = u1
                            pos_log["deployed"].append({"move_front": u1["en_name"], "to": [x2, y2]})
                            swipes_done += 1

                    # A2b) Carry-Protection Formation Pass (R&D #132):
                    # - Ranged main carry -> anchor in safe back corner (0,6)/(0,0) + adjacent backline pocket + frontline shield wall on carry side.
                    # - Melee main carry (Jax/Yone/Yasuo/Akali/Viego) -> push pure tanks to row 3 to absorb opening aggro & tuck carry into row 2 pocket (or row 0 wrap)!
                    is_vlad_unlock_pending = (
                        pos_plan["comp_id"] == "classical_jhin_vladimir"
                        and stage_num >= 4
                        and (self.level or 7) >= 8
                        and self.owned_counts.get("Vladimir", 0) == 0
                        and not self._vladimir_unlock_staged
                    )
                    if swipes_done < max_pos_ops and cur_slots >= 3 and not is_vlad_unlock_pending:
                        buff_set_p = set(valid_buff_rcs)
                        carry_side_p = str(pos_plan.get("carry_side") or "right")
                        carry_right_p = (carry_side_p != "left")
                        mc_rng_p = int((self.brain.resolve_champion(en_name=main_carry) or {}).get("range") or 4)
                        mc_backwrap_p = self.brain.wants_backrow_pos(en_name=main_carry)

                        def _find_on_grid(en_t: Optional[str]) -> Optional[Tuple[int, int, Dict[str, Any]]]:
                            if not en_t:
                                return None
                            best_f = None
                            for rr_f in range(4):
                                for cc_f in range(7):
                                    uc_f = self.board_grid[rr_f][cc_f]
                                    if uc_f is not None and not uc_f.get("immovable") and uc_f.get("en_name") == en_t:
                                        if best_f is None or int(uc_f.get("stars") or 1) > int(best_f[2].get("stars") or 1):
                                            best_f = (rr_f, cc_f, uc_f)
                            return best_f

                        def _do_grid_move(sr_m: int, sc_m: int, dr_m: int, dc_m: int, tag_m: str) -> bool:
                            nonlocal swipes_done
                            if swipes_done >= max_pos_ops or (sr_m == dr_m and sc_m == dc_m):
                                return False
                            src_u = self.board_grid[sr_m][sc_m]
                            dst_u = self.board_grid[dr_m][dc_m]
                            if src_u is None or src_u.get("immovable") or (dst_u is not None and dst_u.get("immovable")):
                                return False
                            x1_m, y1_m = self._board_rc_xy(sr_m, sc_m)
                            x2_m, y2_m = self._board_rc_xy(dr_m, dc_m)
                            ok_m = False
                            if dst_u is not None and self._rpc_ready():
                                # R&D #191B: UE5 Server_MoveActor rejects occupied board hexes; execute an atomic 3-hop empty-hex swap!
                                tmp_rc = next(
                                    (
                                        (rr_t, cc_t)
                                        for rr_t in range(4)
                                        for cc_t in range(7)
                                        if self.board_grid[rr_t][cc_t] is None
                                    ),
                                    None,
                                )
                                if tmp_rc is not None:
                                    tx_e, ty_e = self._board_rc_xy(tmp_rc[0], tmp_rc[1])
                                    ok1 = self._move_unit_op(dst_u, [x2_m, y2_m], "board", tmp_rc[0] * 7 + tmp_rc[1], [tx_e, ty_e], ms=180)
                                    time.sleep(0.08)
                                    if ok1:
                                        ok2 = self._move_unit_op(src_u, [x1_m, y1_m], "board", dr_m * 7 + dc_m, [x2_m, y2_m], ms=180)
                                        time.sleep(0.08)
                                        ok3 = self._move_unit_op(dst_u, [tx_e, ty_e], "board", sr_m * 7 + sc_m, [x1_m, y1_m], ms=180)
                                        ok_m = bool(ok2 and ok3)
                            if not ok_m:
                                ok_m = self._move_unit_op(src_u, [x1_m, y1_m], "board", dr_m * 7 + dc_m, [x2_m, y2_m], ms=240, dst_unit=dst_u)
                            if not ok_m:
                                return False
                            time.sleep(0.14)
                            self.board_grid[sr_m][sc_m] = dst_u
                            self.board_grid[dr_m][dc_m] = src_u
                            src_u["row"], src_u["col"], src_u["slot"] = dr_m, dc_m, dr_m * 7 + dc_m
                            if dst_u is not None:
                                dst_u["row"], dst_u["col"], dst_u["slot"] = sr_m, sc_m, sr_m * 7 + sc_m
                            pos_log["deployed"].append({tag_m: src_u["en_name"], "to": [dr_m, dc_m]})
                            swipes_done += 1
                            return True

                        mc_cell = _find_on_grid(main_carry)
                        # R&D #182: If late-game main_carry (e.g. 5-cost Teemo/Jhin) isn't on board yet,
                        # protect our strongest active itemized/starred carry on board (e.g. Ziggs 2* w/ Shojin+JG)!
                        eff_carry_name = main_carry
                        if mc_cell is None:
                            _want_back_mc = (mc_rng_p >= 3)
                            _cand_carries = []
                            for _rc in range(4):
                                for _cc in range(7):
                                    _uc = self.board_grid[_rc][_cc]
                                    if _uc is None or _uc.get("immovable"):
                                        continue
                                    _u_is_back = (_uc.get("role_group") == "back")
                                    if _u_is_back != _want_back_mc:
                                        continue
                                    _u_sc = len(_uc.get("items") or []) * 25 + int(_uc.get("stars") or 1) * 10 + int(_uc.get("cost") or 1) * 3
                                    _cand_carries.append((_u_sc, _rc, _cc, _uc))
                            if _cand_carries:
                                _cand_carries.sort(key=lambda x: -x[0])
                                _, _brc, _bcc, _buc = _cand_carries[0]
                                mc_cell = (_brc, _bcc, _buc)
                                eff_carry_name = str(_buc.get("en_name") or main_carry)
                        mt_cell = _find_on_grid(main_tank)
                        front_cols_p = [5, 4, 3, 6, 2, 1, 0] if carry_right_p else [1, 2, 3, 0, 4, 5, 6]

                        if mc_rng_p >= 3:
                            # 1) Ranged Active Carry -> lock into safe back corner (0,6) or (0,0)
                            tgt_corner_c = 6 if carry_right_p else 0
                            if mc_cell is not None and (mc_cell[0], mc_cell[1]) != (0, tgt_corner_c) and (mc_cell[0], mc_cell[1]) not in buff_set_p:
                                _do_grid_move(mc_cell[0], mc_cell[1], 0, tgt_corner_c, "protect_ranged_carry_corner")
                                mc_cell = _find_on_grid(eff_carry_name)
                            # 2) Adjacent backline bodyguard shield at (0,5) or (0,1)
                            shield_c = 5 if carry_right_p else 1
                            if swipes_done < max_pos_ops and mc_cell is not None and self.board_grid[0][shield_c] is None:
                                helper_back = next(
                                    (
                                        (rr_h, cc_h, self.board_grid[rr_h][cc_h])
                                        for rr_h in (1, 0)
                                        for cc_h in range(7)
                                        if self.board_grid[rr_h][cc_h] is not None
                                        and not self.board_grid[rr_h][cc_h].get("immovable")
                                        and self.board_grid[rr_h][cc_h]["role_group"] == "back"
                                        and self.board_grid[rr_h][cc_h]["en_name"] != eff_carry_name
                                        and (rr_h, cc_h) not in buff_set_p
                                        and (rr_h, cc_h) != (0, 6 - tgt_corner_c)
                                    ),
                                    None,
                                )
                                if helper_back is not None:
                                    _do_grid_move(helper_back[0], helper_back[1], 0, shield_c, "protect_carry_pocket_guard")
                            # 2b) R&D #182: Pull any remaining exposed row-1 ranged units back to row 0 (safe backline)!
                            if swipes_done < max_pos_ops:
                                back_cols_p = [5, 4, 3, 2, 1, 0] if carry_right_p else [1, 2, 3, 4, 5, 6]
                                for cc_r1 in range(7):
                                    if swipes_done >= max_pos_ops:
                                        break
                                    u_r1 = self.board_grid[1][cc_r1]
                                    if (
                                        u_r1 is not None
                                        and not u_r1.get("immovable")
                                        and u_r1["role_group"] == "back"
                                        and (1, cc_r1) not in buff_set_p
                                    ):
                                        open_r0 = next((c0 for c0 in back_cols_p if self.board_grid[0][c0] is None), None)
                                        if open_r0 is not None:
                                            _do_grid_move(1, cc_r1, 0, open_r0, "pull_exposed_ranged_to_row0")
                            # 3) R&D #267: Anchor Effective Main Tank (main_tank, or strongest itemized/starred frontline tank if main_tank not fielded yet!)
                            # directly on row 3 in front of carry side so carry NEVER sits opposite our 2-item tank (fixes #126 3-6..4-5)!
                            mt_cell = _find_on_grid(main_tank)
                            eff_tank_name = main_tank
                            if mt_cell is None:
                                _cand_tanks_rg = []
                                for _rt in range(4):
                                    for _ct in range(7):
                                        _ut = self.board_grid[_rt][_ct]
                                        if _ut is None or _ut.get("immovable") or _ut["en_name"] == eff_carry_name:
                                            continue
                                        if _ut.get("role_group") != "front":
                                            continue
                                        _ut_role = str((self.brain.resolve_champion(en_name=_ut["en_name"]) or {}).get("role") or "")
                                        if "Assassin" in _ut_role:
                                            continue
                                        _tsc = (
                                            len(_ut.get("items") or []) * 35
                                            + (25 if "Tank" in _ut_role else 0)
                                            + int(_ut.get("stars") or 1) * 15
                                            + int(_ut.get("cost") or 1) * 4
                                        )
                                        _cand_tanks_rg.append((_tsc, _rt, _ct, _ut))
                                if _cand_tanks_rg:
                                    _cand_tanks_rg.sort(key=lambda x: -x[0])
                                    _, _brt, _bct, _but = _cand_tanks_rg[0]
                                    mt_cell = (_brt, _bct, _but)
                                    eff_tank_name = str(_but.get("en_name") or main_tank)
                            if swipes_done < max_pos_ops and mt_cell is not None and (mt_cell[0], mt_cell[1]) not in buff_set_p:
                                mt_r, mt_c, _ = mt_cell
                                mt_wrong = (mt_r < 3) or (carry_right_p and mt_c < 3) or (not carry_right_p and mt_c > 3)
                                if mt_wrong:
                                    tgt_mt_c = 5 if carry_right_p else 1
                                    occ_mt = self.board_grid[3][tgt_mt_c]
                                    if occ_mt is not None and occ_mt["en_name"] == eff_carry_name:
                                        tgt_mt_c = 4 if carry_right_p else 2
                                    _do_grid_move(mt_r, mt_c, 3, tgt_mt_c, "anchor_tank_shield_carry")
                            # 4) R&D #182: Promote other row-2 frontline tanks (e.g. Sett, Annie) up to row 3 to form a real frontline wall!
                            if swipes_done < max_pos_ops:
                                r2_tanks_rg = [
                                    (2, cc_t, self.board_grid[2][cc_t])
                                    for cc_t in range(7)
                                    if self.board_grid[2][cc_t] is not None
                                    and not self.board_grid[2][cc_t].get("immovable")
                                    and self.board_grid[2][cc_t]["role_group"] == "front"
                                    and self.board_grid[2][cc_t]["en_name"] != eff_carry_name
                                    and (2, cc_t) not in buff_set_p
                                ]
                                for tr_t, tc_t, _tu_t in r2_tanks_rg:
                                    if swipes_done >= max_pos_ops:
                                        break
                                    open_r3 = next((cc_o for cc_o in front_cols_p if self.board_grid[3][cc_o] is None), None)
                                    if open_r3 is not None:
                                        _do_grid_move(tr_t, tc_t, 3, open_r3, "promote_ranged_comp_tank_row3")
                            # 5) R&D #267: Anti-Wrap Compact Frontline Wall — close wide 2-hex gaps on row 3!
                            # Pull stranded far-side non-assassin frontline tanks (e.g. Lillia at (3,0) when carry is at (0,6) in #126 4-6!)
                            # tightly into contiguous carry-side shield hexes [5,4,3,6,2] (or [1,2,3,0,4]) so Yone/Jax cannot wrap through empty gaps!
                            if swipes_done < max_pos_ops:
                                wall_cols_rg = [5, 4, 3, 6, 2] if carry_right_p else [1, 2, 3, 0, 4]
                                far_cols_rg = [0, 1] if carry_right_p else [6, 5]
                                for fc_w in far_cols_rg:
                                    if swipes_done >= max_pos_ops:
                                        break
                                    u_far = self.board_grid[3][fc_w]
                                    if (
                                        u_far is None
                                        or u_far.get("immovable")
                                        or u_far["role_group"] != "front"
                                        or u_far["en_name"] in (eff_carry_name, eff_tank_name)
                                        or (3, fc_w) in buff_set_p
                                    ):
                                        continue
                                    u_far_role = str((self.brain.resolve_champion(en_name=u_far["en_name"]) or {}).get("role") or "")
                                    if "Assassin" in u_far_role:
                                        continue
                                    open_wall_c = next((wc for wc in wall_cols_rg if self.board_grid[3][wc] is None), None)
                                    if open_wall_c is not None:
                                        _do_grid_move(3, fc_w, 3, open_wall_c, "seal_frontline_anti_wrap_wall")
                        else:
                            # Melee Main Carry (Jax, Yone, Yasuo, Akali, Viego, Qiyana...):
                            # R&D #257: Compute melee_carry_targets (main + melee secondary carry) FIRST so
                            # promote_tank_row3_shield NEVER promotes a melee secondary carry (e.g. Yasuo) to row 3
                            # only for focus_sec_melee_row2_pocket to pull it right back to row 2 (22x ping-pong in #122 4-2)!
                            _comp_pos = self.brain.comp_by_id.get(str(pos_plan.get("comp_id") or ""), {})
                            sec_carry_p = str((_comp_pos.get("secondary_carry") or {}).get("en_name") or "")
                            sec_rng_p = int((self.brain.resolve_champion(en_name=sec_carry_p) or {}).get("range") or 4) if sec_carry_p else 4
                            melee_carry_targets = [main_carry]
                            if sec_carry_p and sec_carry_p != main_carry and sec_rng_p <= 2:
                                melee_carry_targets.append(sec_carry_p)
                            melee_carry_set = set(melee_carry_targets)
                            # 1) Push pure tanks (non-melee-carry frontline) from row 2 up to row 3 so tanks eat opening burst & CC!
                            r3_tanks = [
                                (3, cc_t, self.board_grid[3][cc_t])
                                for cc_t in range(7)
                                if self.board_grid[3][cc_t] is not None
                                and not self.board_grid[3][cc_t].get("immovable")
                                and self.board_grid[3][cc_t]["en_name"] not in melee_carry_set
                            ]
                            if swipes_done < max_pos_ops:
                                r2_tanks = sorted(
                                    [
                                        (2, cc_t, self.board_grid[2][cc_t])
                                        for cc_t in range(7)
                                        if self.board_grid[2][cc_t] is not None
                                        and not self.board_grid[2][cc_t].get("immovable")
                                        and self.board_grid[2][cc_t]["role_group"] == "front"
                                        and self.board_grid[2][cc_t]["en_name"] not in melee_carry_set
                                        and (2, cc_t) not in buff_set_p
                                    ],
                                    key=lambda x: 0 if x[2]["en_name"] == main_tank else 1,
                                )
                                for tr_t, tc_t, tu_t in r2_tanks:
                                    if swipes_done >= max_pos_ops:
                                        break
                                    open_r3 = next((cc_o for cc_o in front_cols_p if self.board_grid[3][cc_o] is None), None)
                                    if open_r3 is not None:
                                        if _do_grid_move(tr_t, tc_t, 3, open_r3, "promote_tank_row3_shield"):
                                            r3_tanks.append((3, open_r3, tu_t))
                            # 2) Anchor Main Tank directly on row 3 carry side (col 5/4 or 1/2)
                            mt_cell = _find_on_grid(main_tank)
                            if swipes_done < max_pos_ops and mt_cell is not None and mt_cell[2]["en_name"] not in melee_carry_set and (mt_cell[0], mt_cell[1]) not in buff_set_p:
                                mt_r, mt_c, _ = mt_cell
                                mt_wrong = (mt_r < 3) or (carry_right_p and mt_c < 3) or (not carry_right_p and mt_c > 3)
                                if mt_wrong:
                                    tgt_mt_c = 4 if carry_right_p else 2
                                    occ_mt = self.board_grid[3][tgt_mt_c]
                                    if occ_mt is not None and occ_mt["en_name"] in melee_carry_set:
                                        tgt_mt_c = 5 if carry_right_p else 1
                                    _do_grid_move(mt_r, mt_c, 3, tgt_mt_c, "anchor_tank_front_of_melee_carry")
                            # 3) R&D #180: Collapse melee main & secondary carries into row 2 target-flank pocket aimed at enemy #1 DPS!
                            # Never leave melee carries stranded on row 0/1 behind our own frontline wall!
                            focus_col_p = pos_plan.get("focus_target_col")
                            if isinstance(focus_col_p, int) and 0 <= focus_col_p <= 6 and focus_col_p != 3:
                                pocket_cols = (
                                    [focus_col_p, max(0, focus_col_p - 1), min(6, focus_col_p + 1), 4 if focus_col_p >= 4 else 2, 3]
                                )
                                pocket_cols = list(dict.fromkeys(pocket_cols))
                            else:
                                pocket_cols = [5, 6, 4, 3] if carry_right_p else [1, 0, 2, 3]
                            non_carry_front_cnt = sum(
                                1
                                for cc_f in range(7)
                                if self.board_grid[3][cc_f] is not None
                                and not self.board_grid[3][cc_f].get("immovable")
                                and self.board_grid[3][cc_f]["en_name"] not in melee_carry_set
                            )
                            for m_idx, m_name in enumerate(melee_carry_targets):
                                mc_cell = _find_on_grid(m_name)
                                if (
                                    swipes_done < max_pos_ops
                                    and mc_cell is not None
                                    and non_carry_front_cnt >= 2
                                    and (mc_cell[0], mc_cell[1]) not in buff_set_p
                                ):
                                    mc_r, mc_c, _ = mc_cell
                                    wrong_flank_m = (carry_right_p and mc_c < 3) or (not carry_right_p and mc_c > 3)
                                    # Move melee carry out of trapped row 0/1, exposed row 3, or wrong flank into row 2 target pocket!
                                    if mc_r <= 1 or mc_r == 3 or (mc_r == 2 and wrong_flank_m):
                                        tgt_p_c = next(
                                            (
                                                pc for pc in pocket_cols
                                                if self.board_grid[2][pc] is None
                                                or (
                                                    self.board_grid[2][pc]["en_name"] not in melee_carry_targets
                                                    and self.board_grid[2][pc]["role_group"] == "front"
                                                )
                                            ),
                                            pocket_cols[min(m_idx, len(pocket_cols) - 1)],
                                        )
                                        _do_grid_move(
                                            mc_r,
                                            mc_c,
                                            2,
                                            tgt_p_c,
                                            "focus_melee_carry_row2_pocket" if m_idx == 0 else "focus_sec_melee_row2_pocket",
                                        )
                            # 4) R&D #180: Collapse far-flank melee fighters (row 0/1/3 on opposite edge) onto focus flank!
                            if swipes_done < max_pos_ops and non_carry_front_cnt >= 3:
                                opp_edge_cols = (0, 1) if carry_right_p else (6, 5)
                                tgt_front_cols = [6, 5, 4, 3] if carry_right_p else [0, 1, 2, 3]
                                for oe_c in opp_edge_cols:
                                    if swipes_done >= max_pos_ops:
                                        break
                                    u_oe = self.board_grid[3][oe_c]
                                    if (
                                        u_oe is not None
                                        and not u_oe.get("immovable")
                                        and u_oe["en_name"] not in melee_carry_targets
                                        and (3, oe_c) not in buff_set_p
                                    ):
                                        open_fc = next((fc for fc in tgt_front_cols if self.board_grid[3][fc] is None), None)
                                        if open_fc is not None:
                                            _do_grid_move(3, oe_c, 3, open_fc, "collapse_frontline_focus_flank")

                    # Set 19 Vladimir 1-combat unlock ("Only 1 champion in the 2 front rows of the battlefield"):
                    if (
                        pos_plan["comp_id"] == "classical_jhin_vladimir"
                        and stage_num >= 4
                        and (self.level or 7) >= 8
                        and self.owned_counts.get("Vladimir", 0) == 0
                        and not self._vladimir_unlock_staged
                    ):
                        front_r23 = sorted(
                            [
                                (rr, cc, self.board_grid[rr][cc])
                                for rr in (2, 3)
                                for cc in range(7)
                                if self.board_grid[rr][cc] is not None and not self.board_grid[rr][cc].get("immovable")
                            ],
                            key=lambda x: (0 if x[2]["en_name"] == main_tank else 1, -_unit_power(x[2])),
                        )
                        if len(front_r23) == 1:
                            self._vladimir_unlock_staged = True
                        elif len(front_r23) > 1:
                            moved_all_extra = True
                            for fr_r, fr_c, fr_u in front_r23[1:]:
                                dst_r1 = next(
                                    (
                                        (rr_b, cc_b)
                                        for rr_b in (1, 0)
                                        for cc_b in (3, 2, 4, 1, 5, 0, 6)
                                        if self.board_grid[rr_b][cc_b] is None
                                    ),
                                    None,
                                )
                                if dst_r1 is None:
                                    moved_all_extra = False
                                    break
                                x1, y1 = self._board_rc_xy(fr_r, fr_c)
                                x2, y2 = self._board_rc_xy(dst_r1[0], dst_r1[1])
                                self._move_unit_op(fr_u, [x1, y1], "board", dst_r1[0] * 7 + dst_r1[1], [x2, y2], ms=260)
                                time.sleep(0.14)
                                self.board_grid[fr_r][fr_c] = None
                                self.board_grid[dst_r1[0]][dst_r1[1]] = fr_u
                                pos_log["deployed"].append({"vladimir_unlock_step_back": fr_u["en_name"], "to_row": dst_r1[0]})
                                swipes_done += 1
                            if moved_all_extra:
                                self._vladimir_unlock_staged = True

                    # Move main_carry / main_tank onto live special buff hexes (GridSlotModifiers) matching their actual range!
                    if valid_buff_rcs and swipes_done < max_pos_ops:
                        buff_set = set(valid_buff_rcs)
                        mc_rng_live = int((self.brain.resolve_champion(en_name=main_carry) or {}).get("range") or 4)
                        sc_rng_live = int((self.brain.resolve_champion(en_name=sec_carry) or {}).get("range") or 4)
                        mc_want_front = mc_rng_live <= 2
                        sc_want_front = sc_rng_live <= 2
                        for want_name, want_front in ((main_carry, mc_want_front), (sec_carry, sc_want_front), (main_tank, True)):
                            if not want_name or swipes_done >= max_pos_ops:
                                continue
                            src_cell = next(
                                (
                                    (rr, cc, self.board_grid[rr][cc])
                                    for rr in range(4)
                                    for cc in range(7)
                                    if self.board_grid[rr][cc] is not None
                                    and self.board_grid[rr][cc]["en_name"] == want_name
                                    and (rr, cc) not in buff_set
                                ),
                                None,
                            )
                            if src_cell is None:
                                continue
                            sr, sc_col, su = src_cell
                            su_pwr = _unit_power(su)
                            for br, bc in valid_buff_rcs:
                                if (want_front and br < 2) or (not want_front and br > 1):
                                    continue
                                occ = self.board_grid[br][bc]
                                if occ is not None and (_unit_power(occ) >= su_pwr or occ["en_name"] in (main_carry, main_tank)):
                                    continue
                                x1, y1 = self._board_rc_xy(sr, sc_col)
                                x2, y2 = self._board_rc_xy(br, bc)
                                self._move_unit_op(su, [x1, y1], "board", br * 7 + bc, [x2, y2], ms=260, dst_unit=occ)
                                time.sleep(0.14)
                                self.board_grid[sr][sc_col] = occ
                                self.board_grid[br][bc] = su
                                pos_log["deployed"].append({"buff_hex_move": su["en_name"], "slot": br * 7 + bc})
                                swipes_done += 1
                                break

                if swipes_done > 0:
                    actions.append(f"opt_board_{swipes_done}")
                self.board_optimized_this_round = True
            else:
                # --- B) Legacy OCR fallback deployment ---
                deployed_front = sum(1 for u in self.board_front_assigned if u is not None)
                deployed_back = sum(1 for u in self.board_back_assigned if u is not None)
                total_deployed = deployed_front + deployed_back
                bench_candidates: List[Tuple[int, int, Dict[str, Any]]] = []
                for idx, item in enumerate(self.bench_slots):
                    if item is None:
                        continue
                    bench_candidates.append((_unit_power(item), idx, item))
                bench_candidates.sort(key=lambda x: -x[0])
                for prio, b_idx, item in bench_candidates:
                    if swipes_done >= 4:
                        break
                    uname = item["en_name"]
                    bx = self.bench_xs[b_idx]
                    is_front = item["role_group"] == "front"
                    target_xy: Optional[List[int]] = None
                    if total_deployed < eff_level:
                        if is_front and front_hexes:
                            slot_i = next((k for k in range(len(front_hexes)) if self.board_front_assigned[k] is None), 0)
                            target_xy = front_hexes[slot_i]
                            self.board_front_assigned[slot_i] = uname
                            deployed_front += 1
                        elif back_hexes:
                            slot_i = next((k for k in range(len(back_hexes)) if self.board_back_assigned[k] is None), 0)
                            target_xy = back_hexes[slot_i]
                            self.board_back_assigned[slot_i] = uname
                            deployed_back += 1
                        total_deployed += 1
                    if target_xy is not None:
                        dst_slot = (0 if is_front else 2) * 7 + (slot_i if 'slot_i' in locals() else 3)
                        self._move_unit_op(item, self._bench_slot_xy(b_idx), "board", dst_slot, target_xy, ms=175)
                        time.sleep(0.10)
                        self.bench_slots[b_idx] = None
                        pos_log["deployed"].append({"unit": uname, "from_bench": b_idx, "to": target_xy})
                        swipes_done += 1
                if swipes_done > 0:
                    actions.append(f"deploy_{swipes_done}")

            # Fallback under-deployed fill ONLY when genuinely under-deployed (or legacy OCR early rounds).
            # Prefer unique non-duplicate bench units first and sync board_grid/team_size immediately so it never loops!
            live_board_cnt = sum(
                1
                for r_b in range(4)
                for c_b in range(7)
                if self.board_grid[r_b][c_b] is not None and not self.board_grid[r_b][c_b].get("immovable")
            )
            eff_team_sz = max(self.team_size, live_board_cnt) if self._mem_units_synced else self.team_size
            under_deployed = self.team_size_max > 0 and eff_team_sz < self.team_size_max
            if swipes_done == 0 and (under_deployed or (not self._mem_units_synced and not self.maintained_this_round and stage_num <= 2)):
                if self._mem_units_synced:
                    empty_rc_list = [
                        (r_e, c_e)
                        for r_e in (3, 2, 0, 1)
                        for c_e in (3, 2, 4, 1, 5, 0, 6)
                        if self.board_grid[r_e][c_e] is None
                    ]
                    on_board_now = {
                        self.board_grid[r_b][c_b]["en_name"]
                        for r_b in range(4)
                        for c_b in range(7)
                        if self.board_grid[r_b][c_b] is not None and not self.board_grid[r_b][c_b].get("immovable")
                    }
                    cand_b_indices = sorted(
                        [bi for bi, bu in enumerate(self.bench_slots) if bu is not None],
                        key=lambda bi: (1 if self.bench_slots[bi]["en_name"] in on_board_now else 0, -_unit_power(self.bench_slots[bi])),
                    )
                else:
                    empty_rc_list = [(2, 3), (0, 6), (2, 4)]
                    on_board_now = set()
                    cand_b_indices = list(range(min(5, len(self.bench_xs))))
                filled_any = False
                for b_idx in cand_b_indices:
                    if not empty_rc_list or (self.team_size_max > 0 and eff_team_sz >= self.team_size_max):
                        break
                    b_unit = self.bench_slots[b_idx] if self._mem_units_synced else None
                    if self._mem_units_synced and b_unit is None:
                        continue
                    r_e, c_e = empty_rc_list.pop(0)
                    target_xy = self._board_rc_xy(r_e, c_e)
                    if self._move_unit_op(b_unit, self._bench_slot_xy(b_idx), "board", r_e * 7 + c_e, target_xy, ms=260):
                        filled_any = True
                        eff_team_sz += 1
                        if self._mem_units_synced and b_unit is not None:
                            self.board_grid[r_e][c_e] = b_unit
                            self.bench_slots[b_idx] = None
                            on_board_now.add(b_unit["en_name"])
                    time.sleep(0.16)
                    if under_deployed and self.mem_reader is not None:
                        chk = self.mem_reader.read_raw()
                        if chk:
                            self.team_size = int(chk.get("team_size", self.team_size) or self.team_size)
                            eff_team_sz = max(eff_team_sz, self.team_size)
                            if eff_team_sz >= int(chk.get("team_size_max", 0) or 0) > 0:
                                break
                if filled_any:
                    actions.append("deploy_fill_board" if under_deployed else "deploy_early_fallback")
                self.board_optimized_this_round = True

            if pos_log.get("deployed"):
                # A new core/carry unit may have just entered the board mid-rolldown after tick-1 slamming -> re-arm Step 3 transfer/slam!
                self.items_slammed_this_round = False
            self.new_buys_pending_deploy = False

        # 2b) Smart Ground-Truth Bench Selling — ONLY during planning on home board!
        bench_occ = sum(1 for x in self.bench_slots if x is not None)
        comp_rec_sell = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
        usets_sell = self.brain.comp_unit_sets.get(pos_plan["comp_id"], {})
        comp_all_set_pre = usets_sell.get("all", set())
        comp_late_set_pre = usets_sell.get("late", set())
        is_reroll_comp_sell = "reroll" in str(comp_rec_sell.get("tempo_profile") or "").lower()
        core_protected_pre = {
            (comp_rec_sell.get("main_carry") or {}).get("en_name", ""),
            (comp_rec_sell.get("main_tank") or {}).get("en_name", ""),
            (comp_rec_sell.get("secondary_carry") or {}).get("en_name", ""),
        }
        if self.starting_champion and "superstar" in str(self.current_encounter or self.log_tracker.detected_encounter or "").lower():
            core_protected_pre.add(self.starting_champion)

        _best_ct_sell = max((comp_rec_sell.get("core_traits") or [{}]), key=lambda ct: int(ct.get("target") or 0)) if comp_rec_sell.get("core_traits") else {}
        prim_trait_sell = str(_best_ct_sell.get("en_name") or "")
        prim_target_sell = int(_best_ct_sell.get("target") or 0)
        board_names_sell = {
            self.board_grid[r][c]["en_name"]
            for r in range(4) for c in range(7)
            if self.board_grid[r][c] is not None and not self.board_grid[r][c].get("immovable")
        }
        board_prim_cnt_sell = sum(
            1 for bn in board_names_sell
            if prim_trait_sell and prim_trait_sell in set((self.brain.resolve_champion(en_name=bn) or {}).get("traits") or [])
        )

        held_aug_traits_sell: set = set()
        for h_aug_s in self.held_augments:
            a_rec_s = self.brain.aug_by_norm.get(_brain_norm(str(h_aug_s)))
            if a_rec_s:
                for tr_s in (a_rec_s.get("associatedTraits") or []):
                    held_aug_traits_sell.add(self.brain._trait_en_name(tr_s))

        board_late_or_5c_cnt = sum(
            1
            for bn in board_names_sell
            if bn in comp_late_set_pre or int((self.brain.resolve_champion(en_name=bn) or {}).get("cost") or 0) >= 5
        )

        def _is_obsolete_stage5_bench_warmer(it: Optional[Dict[str, Any]]) -> bool:
            if it is None or stage_num < 5 or is_reroll_comp_sell:
                return False
            nm_b = it["en_name"]
            if nm_b in comp_late_set_pre or nm_b in core_protected_pre or nm_b in self._just_bought_this_tick:
                return False
            if set((self.brain.resolve_champion(en_name=nm_b) or {}).get("traits") or []) & held_aug_traits_sell:
                return False
            if it.get("stars", 1) >= 3 or self.owned_counts.get(nm_b, 1) >= 7:
                return False
            if (
                prim_trait_sell
                and prim_target_sell >= 3
                and board_prim_cnt_sell < prim_target_sell
                and nm_b not in board_names_sell
                and prim_trait_sell in set((self.brain.resolve_champion(en_name=nm_b) or {}).get("traits") or [])
            ):
                return False
            c_b = int(it.get("cost") or 9)
            if (self.level is not None and self.level >= 8) and c_b <= 3 and nm_b not in board_names_sell and board_late_or_5c_cnt >= 7:
                return True
            if (self.level is not None and self.level < 8) and not is_reroll_comp_sell and bench_occ >= 4 and c_b <= 2:
                return True
            if bench_occ >= 7 and c_b <= 2:
                return True
            if bench_occ >= 8 and c_b <= 3 and (self.level is not None and self.level >= 8):
                return True
            return False

        comp_owned_unique_sell = sum(1 for u_k, cnt_k in self.owned_counts.items() if cnt_k > 0 and u_k in comp_all_set_pre)
        stage32_comp_locked = (stage_num >= 4) or (stage_num == 3 and round_num >= 2 and comp_owned_unique_sell >= 4)
        gold_gap_to_10 = (
            (10 - (self.gold % 10))
            if (self.gold is not None and 1 <= self.gold <= 49 and (self.gold % 10) != 0)
            else 99
        )
        endgame_allin_sell = (
            self.hp is not None
            and self.gold is not None
            and (
                (stage_num >= 4 and self.hp <= 18 and self.gold < 10)
                or (stage_num >= 5 and self.hp <= 30 and self.gold < 8)
                or (
                    stage_num >= 6
                    and self.alive_count is not None
                    and self.alive_count <= 3
                    and self.hp <= 25
                    and self.gold < 12
                )
            )
        )
        has_endgame_highcost_pair = any(
            int(cnt_p) == 2 and int((self.brain.resolve_champion(en_name=un_p) or {}).get("cost") or 0) >= 5
            for un_p, cnt_p in self.owned_counts.items()
        )
        boss_prof_sell = (self.enemy_scout_summary.get("boss_profile") or {}) if isinstance(self.enemy_scout_summary, dict) else {}
        boss_deny_sell_set = (
            set((boss_prof_sell.get("deny_targets") or {}).keys())
            if (stage_num >= 5 and bench_occ <= 6 and not endgame_allin_sell)
            else set()
        )
        max_econ_sell_cost = 5 if ((self.level is not None and self.level <= 8) or endgame_allin_sell) else 4
        offcomp_single_bench_gold = sum(
            (int(it.get("cost") or 1) * 3 - (1 if int(it.get("cost") or 1) >= 2 else 0))
            if it.get("stars", 1) >= 2
            else int(it.get("cost") or 1)
            for it in self.bench_slots
            if it is not None
            and it["en_name"] not in self._just_bought_this_tick
            and it["en_name"] not in boss_deny_sell_set
            and not (set((self.brain.resolve_champion(en_name=it["en_name"]) or {}).get("traits") or []) & held_aug_traits_sell)
            and (
                (
                    it.get("stars", 1) == 1
                    and int(it.get("cost") or 1) <= max_econ_sell_cost
                    and it["en_name"] not in comp_all_set_pre
                    and self.owned_counts.get(it["en_name"], 1) < 2
                )
                or (
                    stage32_comp_locked
                    and it.get("stars", 1) == 2
                    and int(it.get("cost") or 9) <= 2
                    and it["en_name"] not in comp_all_set_pre
                )
                or (
                    # R&D #158 + #218B: At <=18 HP (Stage 4+) or <=30 HP (Stage 5+) with <10g, liquidate idle non-late
                    # off-board 1-3c 2* bench warmers (e.g., Syndra 2*, Ekko 2*, Braum 2* = +24g roll fuel!),
                    # but NEVER sell comp_late_set_pre vertical 2* pieces (e.g. Viego 2* in 7 Pentakill at #96 5-5)!
                    endgame_allin_sell
                    and it.get("stars", 1) == 2
                    and int(it.get("cost") or 9) <= 3
                    and it["en_name"] not in board_names_sell
                    and it["en_name"] not in core_protected_pre
                    and it["en_name"] not in comp_late_set_pre
                    and not bool(it.get("items"))
                )
                or (
                    # R&D #228B: Last-stand all-in (Stage 5+, HP<=18): liquidate dead 4th/5th 1* copies (not main_carry,
                    # owned 4..5, already 2* on board) AND lone unfielded 5c bench warmers at Lv<=7 (e.g. Ekko x2 + Kennen + Yasuo
                    # = +13g = 6.5 extra rolls for Qiyana 8/9 in #101 5-3 at 7 HP)!
                    endgame_allin_sell
                    and stage_num >= 5
                    and self.hp is not None
                    and self.hp <= 18
                    and it.get("stars", 1) == 1
                    and not bool(it.get("items"))
                    and (
                        (
                            it["en_name"] != (comp_rec_sell.get("main_carry") or {}).get("en_name", "")
                            and it["en_name"] in board_names_sell
                            and self.owned_counts.get(it["en_name"], 1) in (4, 5)
                            and int(it.get("cost") or 9) <= 4
                        )
                        or (
                            (self.level or 0) <= 7
                            and int(it.get("cost") or 1) >= 5
                            and it["en_name"] not in board_names_sell
                            and self.owned_counts.get(it["en_name"], 1) < 2
                        )
                    )
                )
                or (
                    stage_num >= 3
                    and not is_reroll_comp_sell
                    and it.get("stars", 1) == 1
                    and (
                        (
                            it["en_name"] not in core_protected_pre
                            and (
                                (int(it.get("cost") or 9) <= 2 and self.owned_counts.get(it["en_name"], 1) in (4, 5))
                                or (stage_num >= 4 and int(it.get("cost") or 9) <= 4 and self.owned_counts.get(it["en_name"], 1) in (4, 5))
                            )
                        )
                        or (
                            stage_num >= 5
                            and (self.level == 8 or endgame_allin_sell)
                            and int(it.get("cost") or 9) == 4
                            and it["en_name"] in board_names_sell
                            and self.owned_counts.get(it["en_name"], 1) == 4
                        )
                    )
                )
            )
        )
        star_attr_lock_sell = (
            "5costencounter" in str(self.current_encounter or self.log_tracker.detected_encounter or "").lower()
            and (stage_num < 4 or (stage_num == 4 and round_num < 6))
        )
        has_trapped_carousel_item = (
            stage_num >= 2
            and any(
                it is not None
                and it.get("stars", 1) == 1
                and bool(it.get("items"))
                and not (star_attr_lock_sell and int(it.get("cost") or 1) >= 5)
                and it["en_name"] not in comp_all_set_pre
                and self.owned_counts.get(it["en_name"], 1) < 2
                and it["en_name"] not in self._just_bought_this_tick
                for it in self.bench_slots
            )
        )
        has_stage4_offcomp_bench = (
            stage32_comp_locked
            and (
                (stage_num >= 4 and offcomp_single_bench_gold > 0)
                or any(
                    it is not None
                    and (
                        (
                            it["en_name"] not in comp_all_set_pre
                            and it["en_name"] not in boss_deny_sell_set
                            and not (set((self.brain.resolve_champion(en_name=it["en_name"]) or {}).get("traits") or []) & held_aug_traits_sell)
                            and ((stage_num >= 4 and it.get("stars", 1) == 1) or int(it.get("cost") or 9) <= 2)
                            and it["en_name"] not in self._just_bought_this_tick
                        )
                        or _is_obsolete_stage5_bench_warmer(it)
                    )
                    for it in self.bench_slots
                )
            )
        )
        # Emergency Core-Upgrade Shop Deficit Sell: if a 2* (or 3*) core / 4c+ late upgrade (or missing 4/5c core at <=38 HP)
        # is sitting RIGHT IN THE LIVE SHOP and we are 1..6g short, sell expendable non-core bench warmers immediately to buy it!
        core_shop_deficit = 99
        core_shop_target_nm = ""
        if self.gold is not None and stage_num >= 3:
            for sc_chk in (brain_state.get("shop") or []):
                if sc_chk.get("bought"):
                    continue
                sc_nm_c = str(sc_chk.get("en_name") or "")
                sc_cost_c = int(sc_chk.get("cost") or 0)
                if not sc_nm_c or sc_cost_c <= self.gold or (sc_cost_c - self.gold) > 6:
                    continue
                sc_own_c = int(self.owned_counts.get(sc_nm_c, 0))
                # R&D #233B: Also treat any fielded 4/5/7-cost on board at 2/3 copies (e.g. Dr. Mundo 1*
                # on board in #103 6-6 1v1 at 17 HP, 4g short by 1g) as an urgent core merge so we liquidate
                # 1 idle bench unit immediately and field the 2* 5-cost NOW instead of locking and dying!
                is_urgent_core_merge = (
                    (sc_own_c in (2, 8) and (sc_nm_c in core_protected_pre or (sc_nm_c in comp_late_set_pre and sc_cost_c >= 4)))
                    or (sc_own_c == 2 and sc_cost_c >= 4 and sc_nm_c in board_names_sell)
                    or (stage_num >= 4 and (self.hp is not None and self.hp <= 38) and sc_own_c == 0 and sc_cost_c >= 4 and sc_nm_c in core_protected_pre)
                )
                if is_urgent_core_merge and (sc_cost_c - self.gold) < core_shop_deficit:
                    core_shop_deficit = sc_cost_c - self.gold
                    core_shop_target_nm = sc_nm_c

        expendable_core_deficit_gold = 0
        if 1 <= core_shop_deficit <= 6:
            expendable_core_deficit_gold = sum(
                (int(it.get("cost") or 1) * 3 - (1 if int(it.get("cost") or 1) >= 2 else 0))
                if it.get("stars", 1) >= 2
                else int(it.get("cost") or 1)
                for it in self.bench_slots
                if it is not None
                and it["en_name"] not in core_protected_pre
                and it["en_name"] != core_shop_target_nm
                and it["en_name"] not in self._just_bought_this_tick
                and it.get("stars", 1) < 3
                and self.owned_counts.get(it["en_name"], 1) < 6
                and (
                    it["en_name"] not in comp_all_set_pre
                    or (not is_reroll_comp_sell and it.get("stars", 1) == 1 and self.owned_counts.get(it["en_name"], 1) == 4)
                    or (stage_num >= 4 and it["en_name"] not in comp_late_set_pre and it.get("stars", 1) == 1)
                )
            )
        lv4_21_deficit = (
            (4 - self.gold)
            if (
                stage_num == 2
                and round_num == 1
                and self.level == 3
                and self.gold is not None
                and 1 <= self.gold <= 3
                and any(cnt >= 3 for cnt in self.owned_counts.values())
                and len(self.owned_counts) >= 4
            )
            else 99
        )
        emerg_roll_fuel_gap = (
            min(offcomp_single_bench_gold, 10)
            if (
                stage_num >= 4
                and self.hp is not None
                and self.hp <= 34
                and self.gold is not None
                and self.gold < 8
                and offcomp_single_bench_gold >= 2
            )
            else 99
        )
        econ_target_gap = (
            gold_gap_to_10
            if (1 <= gold_gap_to_10 <= 9 and offcomp_single_bench_gold >= gold_gap_to_10)
            else (
                lv4_21_deficit
                if (1 <= lv4_21_deficit <= 3 and offcomp_single_bench_gold >= lv4_21_deficit)
                else (emerg_roll_fuel_gap if 2 <= emerg_roll_fuel_gap <= 10 else 99)
            )
        )
        need_core_deficit_sell = (1 <= core_shop_deficit <= 6 and expendable_core_deficit_gold >= core_shop_deficit)
        need_econ_sell = (
            2 <= stage_num <= 6
            and 1 <= econ_target_gap <= 10
            and offcomp_single_bench_gold >= econ_target_gap
        )
        has_meep_bench = any(
            it is not None and "sell us for xp" in str(it.get("en_name") or "").lower()
            for it in self.bench_slots
        )
        need_space_sell = (
            has_meep_bench
            or has_trapped_carousel_item
            or has_stage4_offcomp_bench
            or (bench_occ >= 8)
            or (stage_num == 3 and bench_occ >= 7)
            or (stage_num >= 4 and bench_occ >= 5)
        )
        has_pandoras_bench = any("pandoras bench" in _brain_norm(str(a)) for a in self.held_augments)
        # R&D #170: Never sell our last bench fill unit on the exact tick we buy XP / level up or while board has an empty slot!
        board_real_cnt_sell = sum(
            1 for r in range(4) for c in range(7)
            if self.board_grid[r][c] is not None and not self.board_grid[r][c].get("immovable")
        )
        just_bought_xp_sell = any(str(a).startswith("buy_xp") for a in actions)
        cap_expected_sell = max(int(self.team_size_max or 0), int(self.level or 0)) + (1 if just_bought_xp_sell else 0)
        protect_last_fill_unit = (
            not has_meep_bench
            and not has_trapped_carousel_item
            and not need_core_deficit_sell
            and cap_expected_sell > 0
            and board_real_cnt_sell < cap_expected_sell
            and bench_occ <= (cap_expected_sell - board_real_cnt_sell)
        )
        max_sell_attempts_round = 3 if (need_core_deficit_sell or (stage_num >= 5 and has_stage4_offcomp_bench)) else 2
        if self._in_planning_phase() and not protect_last_fill_unit and self.sell_attempts_this_round < max_sell_attempts_round and (need_core_deficit_sell or need_space_sell or need_econ_sell):
            comp_rec = comp_rec_sell
            core_protected = {
                (comp_rec.get("main_carry") or {}).get("en_name", ""),
                (comp_rec.get("main_tank") or {}).get("en_name", ""),
                (comp_rec.get("secondary_carry") or {}).get("en_name", ""),
            }
            comp_all_set = set(comp_all_set_pre)
            # R&D #204: Sync Stage 4+ Lv8+ MetaTFT flex-variant units (brain.py:1856) into comp_all_set
            # when not in endgame_allin_sell / bench<8 so Step 2b NEVER buy-sell ping-pongs flex 4-costs (e.g. Yorick 3x in #84, Mel in #83)!
            _ada_sell = getattr(self.brain, "all_data_advisor", None)
            if (
                _ada_sell is not None
                and getattr(_ada_sell, "priors_ready", False)
                and stage_num >= 4
                and (self.level or 0) >= 8
                and bench_occ < 8
                and not endgame_allin_sell
                and self.current_comp
            ):
                for _bi_f in self.bench_slots:
                    if _bi_f is None or int(_bi_f.get("cost") or 1) < 4:
                        continue
                    _fnm = _bi_f["en_name"]
                    if _fnm in comp_all_set:
                        continue
                    _frec = _ada_sell.get_comp_flex_variant_unit(self.current_comp, _fnm)
                    if _frec is not None:
                        _d8 = float(_frec.get("delta8") or 0.0)
                        _d9 = float(_frec.get("delta9") or 0.0)
                        _p8 = float(_frec.get("p8") or 0.0)
                        _p9 = float(_frec.get("p9") or 0.0)
                        if (_p8 >= 0.20 and _d8 >= -0.02) or ((self.level or 0) >= 9 and (_d9 >= 0.08 or (_p9 >= 0.15 and _d9 >= 0.0))):
                            comp_all_set.add(_fnm)
            shop_blocked_highcost_late = (
                bench_occ >= 9
                and any(
                    not sc.get("bought")
                    and ((sc.get("en_name") or "") in comp_late_set_pre or (sc.get("en_name") or "") in core_protected)
                    and int(sc.get("cost") or 0) >= 4
                    and int(self.owned_counts.get(sc.get("en_name") or "", 0)) not in (2, 5, 8)
                    and (self.gold is None or self.gold >= int(sc.get("cost") or 4))
                    for sc in (brain_state.get("shop") or [])
                )
            )
            sell_candidates = []
            for idx, item in enumerate(self.bench_slots):
                if item is None:
                    continue
                uname = item["en_name"]
                in_comp = uname in comp_all_set
                obsolete_warmer = _is_obsolete_stage5_bench_warmer(item)
                allow_stage4_2star_sell = (
                    (
                        stage32_comp_locked
                        and not in_comp
                        and item.get("cost", 9) <= 2
                        and not (set((self.brain.resolve_champion(en_name=uname) or {}).get("traits") or []) & held_aug_traits_sell)
                    )
                    or (
                        endgame_allin_sell
                        and item.get("stars", 1) == 2
                        and int(item.get("cost") or 9) <= 3
                        and uname not in board_names_sell
                        and uname not in core_protected
                        and uname not in comp_late_set_pre
                        and not bool(item.get("items"))
                    )
                    or obsolete_warmer
                )
                _last_stand_sell_u = (
                    endgame_allin_sell
                    and stage_num >= 5
                    and self.hp is not None
                    and self.hp <= 18
                    and item["stars"] == 1
                    and not bool(item.get("items"))
                    and (
                        (
                            uname != (comp_rec.get("main_carry") or {}).get("en_name", "")
                            and uname in board_names_sell
                            and int(self.owned_counts.get(uname, 1)) in (4, 5)
                            and int(item.get("cost") or 9) <= 4
                        )
                        or (
                            (self.level or 0) <= 7
                            and int(item.get("cost") or 1) >= 5
                            and uname not in board_names_sell
                            and int(self.owned_counts.get(uname, 1)) < 2
                        )
                    )
                )
                is_lv8_lone_4th_core = (
                    _last_stand_sell_u
                    or (
                        stage_num >= 5
                        and not is_reroll_comp_sell
                        and (self.level == 8 or endgame_allin_sell)
                        and item["stars"] == 1
                        and int(item.get("cost") or 9) in ((3, 4) if (endgame_allin_sell and has_endgame_highcost_pair) else (4,))
                        and uname in core_protected
                        and uname in board_names_sell
                        and int(self.owned_counts.get(uname, 1)) in ((4, 5) if (endgame_allin_sell and has_endgame_highcost_pair) else (4,))
                        and (
                            need_econ_sell
                            or endgame_allin_sell
                            or bench_occ >= 7
                            or (self.gold is not None and self.xp_needed is not None and self.gold < self.xp_needed <= self.gold + 12)
                        )
                    )
                )
                if (item["stars"] >= 2 and not allow_stage4_2star_sell) or (uname in core_protected and not is_lv8_lone_4th_core) or uname in self._just_bought_this_tick:
                    continue
                if (
                    has_pandoras_bench
                    and idx in (6, 7, 8)
                    and not in_comp
                    and int(item.get("cost") or 1) >= (3 if stage_num >= 4 else 2)
                    and bench_occ <= 8
                    and not need_core_deficit_sell
                    and not need_econ_sell
                    and not bool(item.get("items"))
                ):
                    # Keep 3-5c off-comp fodder in Pandora's Bench slots 6..8 so they reroll for FREE next round!
                    continue
                if (
                    stage_num >= 4
                    and int(item.get("cost") or 1) >= 5
                    and bench_occ < 8
                    and not bool(item.get("items"))
                    and not _last_stand_sell_u
                    and (
                        in_comp
                        or (self.level is not None and self.level >= 9 and not (endgame_allin_sell and int(self.owned_counts.get(uname, 1)) < 2))
                        or (int(self.owned_counts.get(uname, 1)) >= 2 and not need_econ_sell and (self.hp is None or self.hp > 25))
                    )
                ):
                    # Keep 5/7-cost legendary splash units on bench once Lv9+ (or in-comp) unless bench is full!
                    continue
                own_cnt_u = int(self.owned_counts.get(uname, 1))
                is_pair = ((own_cnt_u % 3) == 2) or (own_cnt_u >= 6)
                is_lone_4th_copy = (
                    _last_stand_sell_u
                    or (
                        own_cnt_u in (4, 5)
                        and item["stars"] == 1
                        and not is_reroll_comp_sell
                        and (int(item.get("cost") or 9) <= 2 or stage_num >= 4)
                    )
                )
                if need_core_deficit_sell and uname != core_shop_target_nm and own_cnt_u < 6:
                    icost_cd = int(item.get("cost") or 1)
                    if not in_comp and not is_pair and item["stars"] == 1:
                        sell_candidates.append((-10 - icost_cd, idx, item))
                    elif is_lone_4th_copy:
                        sell_candidates.append((-5 + icost_cd, idx, item))
                    elif not in_comp:
                        sell_candidates.append((2 + icost_cd, idx, item))
                    elif stage_num >= 4 and uname not in comp_late_set_pre and item["stars"] == 1:
                        sell_candidates.append((12 + (5 if is_pair else 0) + icost_cd, idx, item))
                elif need_econ_sell and not need_space_sell:
                    # Sell non-pair off-comp 1* singles, Stage-4 off-comp 1-2c 2*, or spare 4th/5th 1* copies (1-4c non-core) for interest or low-HP roll fuel!
                    if not in_comp and not is_pair and item["stars"] == 1:
                        sell_candidates.append((-int(item.get("cost") or 1), idx, item))
                    elif allow_stage4_2star_sell and (not in_comp or endgame_allin_sell):
                        sell_candidates.append((2 - int(item.get("cost") or 1), idx, item))
                    elif is_lone_4th_copy and stage_num >= 3:
                        sell_candidates.append((5 - int(item.get("cost") or 1), idx, item))
                else:
                    # Space / carousel-item / Stage-4 liquidation priority:
                    # -100: off-comp 1* non-pair holding carousel/orb items (recover item immediately, cost <= 5!)
                    # 0..4: off-comp 1* non-pair (cost <= 4)
                    # 10..: off-comp 1* pair or Stage-4 off-comp 1-2c 2* filler (cost <= 4)
                    # 16..: lone 4th 1* copy (owned==4) of non-reroll comp unit when bench>=6 in Stage 3+
                    # 20..: low-cost comp 1* non-pair when bench>=8
                    # 25..: Stage 5+ obsolete early/mid (non-late_units) 1-3c 2* bench warmers when bench>=7/8
                    # 32..: Emergency 1-slot break of non-late 1-3c 1* pair ONLY when 9/9 bench blocks a 4/5/7c core/late unit in live shop!
                    # 40..: 5/7-cost off-comp single ONLY when bench>=9 and no 1-4c candidate exists (never sell 5c pair!)
                    icost = int(item.get("cost") or 1)
                    if "sell us for xp" in uname.lower():
                        sell_candidates.append((-200, idx, item))
                    elif star_attr_lock_sell and icost >= 5:
                        continue
                    elif not in_comp and not is_pair and item["stars"] == 1 and bool(item.get("items")) and icost <= 5:
                        sell_candidates.append((-100 - icost, idx, item))
                    elif icost >= 5:
                        if (
                            not in_comp
                            and not is_pair
                            and item["stars"] == 1
                            and (bench_occ >= 9 or endgame_allin_sell or ((self.level is not None and self.level <= 8) and (need_econ_sell or bench_occ >= 7)))
                        ):
                            sell_candidates.append((40 + icost, idx, item))
                    elif is_lv8_lone_4th_core:
                        sell_candidates.append((28 + icost, idx, item))
                    elif not in_comp and not is_pair and item["stars"] == 1:
                        prio_c = -icost if stage_num >= 4 else icost
                        sell_candidates.append((prio_c, idx, item))
                    elif not in_comp and (bench_occ >= 7 or stage32_comp_locked or (stage_num >= 3 and round_num >= 5) or stage_num >= 4):
                        sell_candidates.append((10 - icost if stage_num >= 4 else 10 + icost, idx, item))
                    elif is_lone_4th_copy and (
                        (stage_num >= 5 and icost <= 2)
                        or (stage_num >= 4 and (uname not in comp_late_set_pre or need_econ_sell or bench_occ >= 6))
                        or (stage_num == 3 and (need_econ_sell or bench_occ >= 6) and uname not in comp_late_set_pre)
                    ):
                        sell_candidates.append((16 + icost, idx, item))
                    elif bench_occ >= 8 and not is_pair and icost <= 2 and item["stars"] == 1 and (uname not in comp_late_set_pre or bench_occ >= 9):
                        sell_candidates.append((20 + icost, idx, item))
                    elif obsolete_warmer:
                        sell_candidates.append((25 + icost, idx, item))
                    elif endgame_allin_sell and allow_stage4_2star_sell:
                        sell_candidates.append((22 - icost, idx, item))
                    elif shop_blocked_highcost_late and item["stars"] == 1 and icost <= 3 and uname not in comp_late_set_pre and own_cnt_u < 6:
                        sell_candidates.append((32 + icost, idx, item))
            sell_candidates.sort(key=lambda x: x[0])
            if need_core_deficit_sell:
                sold_entries = []
                gained_g = 0
                for _prio, s_idx, s_item in sell_candidates:
                    if gained_g >= core_shop_deficit or len(sold_entries) >= 4:
                        break
                    sold_entries.append((s_idx, s_item))
                    sc_val = int(s_item.get("cost") or 1)
                    gained_g += (sc_val * 3 - (1 if sc_val >= 2 else 0)) if s_item.get("stars", 1) >= 2 else sc_val
            elif need_econ_sell and not need_space_sell:
                sold_entries = []
                gained_g = 0
                for _prio, s_idx, s_item in sell_candidates:
                    if gained_g >= econ_target_gap or len(sold_entries) >= 6:
                        break
                    sold_entries.append((s_idx, s_item))
                    sc_val_e = int(s_item.get("cost") or 1)
                    gained_g += (sc_val_e * 3 - (1 if sc_val_e >= 2 else 0)) if s_item.get("stars", 1) >= 2 else sc_val_e
            else:
                if sell_candidates and sell_candidates[0][0] >= 30:
                    max_sells = 1
                else:
                    max_sells = 4 if (stage_num >= 4 or bench_occ >= 8) else 2
                # R&D #199: Don't bundle in-comp units (prio >= 20, e.g. Lulu in #83 2-7) into the same
                # batch once off-comp sells (prio < 20) already free bench below 8 slots!
                sold_entries = []
                rem_bench = bench_occ
                for _prio, s_idx, s_item in sell_candidates:
                    if len(sold_entries) >= max_sells:
                        break
                    if _prio >= 20 and sold_entries and rem_bench < 8:
                        break
                    sold_entries.append((s_idx, s_item))
                    rem_bench -= 1
            if not sold_entries and bench_occ >= 9:
                # All 9 bench slots hold genuinely protected core/3* units -> unblock rerolling for auto-merges!
                self.sell_attempts_this_round = 2
            if sold_entries:
                self.sell_attempts_this_round += 1
                actually_sold: List[str] = []
                # Live-verified: WB_SellChamp_Left_Mobile [195, 940] requires shop CLOSED!
                if not self._set_shop_open(False):
                    sold_entries = []
                for s_idx, s_item in sold_entries:
                    uname = s_item["en_name"]
                    before_n = None
                    if self.mem_reader is not None and self._last_source == "memory":
                        rb = self.mem_reader.read_raw()
                        if rb:
                            before_n = sum(1 for u in (rb.get("units") or []) if u.get("loc") == 2)
                    self._sell_bench_op(s_idx, s_item, y_offset=0)
                    time.sleep(0.22)
                    sold_ok = False
                    if before_n is not None and self.mem_reader is not None:
                        ra = self.mem_reader.read_raw()
                        after_n = sum(1 for u in (ra.get("units") or []) if u.get("loc") == 2) if ra else before_n
                        if after_n < before_n:
                            sold_ok = True
                        else:
                            # One immediate torso-height retry (-15px -> y~918) if 1st swipe clipped low!
                            self._sell_bench_op(s_idx, s_item, y_offset=-15)
                            time.sleep(0.22)
                            ra = self.mem_reader.read_raw()
                            after_n = sum(1 for u in (ra.get("units") or []) if u.get("loc") == 2) if ra else before_n
                            sold_ok = after_n < before_n
                        if sold_ok:
                            actually_sold.append(uname)
                            self._sold_names_since_sync.add(uname)
                            _sc_copies = 9 if int(s_item.get("stars") or 1) >= 3 else (3 if int(s_item.get("stars") or 1) == 2 else 1)
                            self.tap_counts[uname] = max(0, self.tap_counts.get(uname, 0) - _sc_copies)
                            self.log_counts[uname] = max(0, self.log_counts.get(uname, 0) - _sc_copies)
                            self.bench_slots[s_idx] = None
                            if ra and isinstance(ra.get("gold"), int) and ra["gold"] >= 0:
                                self.gold = int(ra["gold"])
                    else:
                        actually_sold.append(uname)
                        self.bench_slots[s_idx] = None
                if actually_sold:
                    actions.append(f"sell[{','.join(actually_sold)}]")
                    if (
                        self.mem_reader is not None
                        and self._last_source == "memory"
                        and any(bool(si.get("items")) for _, si in sold_entries)
                    ):
                        st_ps = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                        if st_ps:
                            self.held_items = [str(x) for x in (st_ps.get("items") or []) if x]
                            self.item_actors_live = list(st_ps.get("item_actors") or [])
                            if st_ps.get("units"):
                                self._sync_units_from_memory(st_ps["units"])
                        self.items_slammed_this_round = False

        # 2b_pandora) Pandora's Bench Slot 6..8 Shuffler:
        # Rescue in-comp units OUT of rightmost slots 6..8 (into 0..5), and feed off-comp units INTO slots 6..8 for free rerolls!
        if (
            has_pandoras_bench
            and self._last_source == "memory"
            and self._mem_units_synced
            and self._in_planning_phase()
            and not awaiting_augment_popup
        ):
            pb_moves = 0
            # 1) Rescue in-comp units sitting in rightmost transform slots 6, 7, 8
            for r_idx in (6, 7, 8):
                if pb_moves >= 2:
                    break
                ru = self.bench_slots[r_idx]
                if ru is None:
                    continue
                r_nm = ru["en_name"]
                if r_nm in comp_all_set_pre or r_nm in core_protected_pre:
                    # Prefer empty slot in 0..5 first, else off-comp unit in 0..5!
                    dst_pb = next((si for si in range(6) if self.bench_slots[si] is None), None)
                    if dst_pb is None:
                        dst_pb = next(
                            (
                                si for si in range(6)
                                if self.bench_slots[si] is not None
                                and self.bench_slots[si]["en_name"] not in comp_all_set_pre
                                and self.bench_slots[si]["en_name"] not in core_protected_pre
                            ),
                            None,
                        )
                    if dst_pb is not None:
                        du = self.bench_slots[dst_pb]
                        if self._move_unit_op(ru, self._bench_slot_xy(r_idx), "bench", dst_pb, self._bench_slot_xy(dst_pb), dst_unit=du):
                            time.sleep(0.18)
                            self.bench_slots[dst_pb], self.bench_slots[r_idx] = ru, du
                            pb_moves += 1
                            actions.append(f"pandora_rescue[{r_nm}:{r_idx}->{dst_pb}]")
            # 2) Feed off-comp 2-5c fodder from 0..5 into empty Pandora slots 6, 7, 8
            min_pb_cost = 3 if stage_num >= 4 else 2
            for r_idx in (6, 7, 8):
                if pb_moves >= 2:
                    break
                if self.bench_slots[r_idx] is not None:
                    continue
                fodder_cands = [
                    (int(self.bench_slots[si].get("cost") or 1), si)
                    for si in range(6)
                    if self.bench_slots[si] is not None
                    and self.bench_slots[si]["en_name"] not in comp_all_set_pre
                    and self.bench_slots[si]["en_name"] not in core_protected_pre
                    and int(self.bench_slots[si].get("cost") or 1) >= min_pb_cost
                    and not bool(self.bench_slots[si].get("items"))
                ]
                if fodder_cands:
                    fodder_cands.sort(reverse=True)
                    src_pb = fodder_cands[0][1]
                    fu = self.bench_slots[src_pb]
                    if self._move_unit_op(fu, self._bench_slot_xy(src_pb), "bench", r_idx, self._bench_slot_xy(r_idx)):
                        time.sleep(0.18)
                        self.bench_slots[r_idx], self.bench_slots[src_pb] = fu, None
                        pb_moves += 1
                        actions.append(f"pandora_feed[{fu['en_name']}:{src_pb}->{r_idx}]")

        # 2c) Auto-open any Component / Completed / Artifact Anvil sitting on bench via Server_ShopSell!
        if (
            self._last_source == "memory"
            and self.bench_anvils_live
            and not awaiting_augment_popup
            and self._in_planning_phase()
            and self._rpc_ready()
            and self.rpc is not None
        ):
            anv = self.bench_anvils_live[0]
            if anv.get("actor") and self.rpc.shop_sell(anv["actor"]):
                time.sleep(0.20)
                self.bench_anvils_live.pop(0)
                actions.append(f"open_anvil[{anv['en_name']}]")
                # Return immediately so main loop picks the Armory Choice popup on the very next tick!
                return pos_log, None

        # 3) Real Ground-Truth BiS Item Crafting & Safe Slamming (2x5 slots x=185/282 >= 165!)
        SKIP_ITEM_KWS = (
            "remover", "reforger", "duplicator", "masterwork", "horn", "tactician", "spatula",
            "frying pan", "chảo rán", "selector", "contract", "anvil",
            "salvager", "scroll of the beast", "prismatic quest",
        )
        TANK_ITEM_KWS = (
            "chain vest", "negatron", "giant's belt", "warmog", "gargoyle", "bramble",
            "dragon's claw", "sunfire", "redemption", "protector", "steadfast", "evenshroud",
            "crownguard", "ionic spark", "spirit visage", "randuin", "locket",
            "aegis", "obsidian", "knight", "virtue", "vow", "shroud", "zephyr",
            "moonstone", "hullcrusher", "mogul's mail", "indomitable", "forbidden idol",
            "talisman of ascension", "lightshield", "zz'rot", "void gauntlet",
        )
        MELEE_FIGHTER_KWS = (
            "titan", "sterak", "bloodthirster", "hand of justice", "edge of night", "quicksilver",
            "death's defiance", "silvermere", "mittens", "hellfire hatchet", "titanic hydra",
        )
        PURE_AD_ITEM_KWS = ("infinity edge", "deathblade", "last whisper", "runaan", "kraken")
        PURE_AP_ITEM_KWS = ("rabadon", "jeweled gauntlet", "archangel", "morellonomicon", "void staff", "statikk")
        BASE_COMP_KWS = (
            "b.f. sword", "recurve bow", "needlessly large rod", "tear of the goddess",
            "chain vest", "negatron cloak", "giant's belt", "sparring gloves",
        )
        equippable_indices = [
            (i, nm)
            for i, nm in enumerate(self.held_items[: len(self.item_slots)])
            if not any(kw in nm.lower() for kw in SKIP_ITEM_KWS)
        ]
        has_completed_item = any(
            not any(comp_kw in nm.lower() for comp_kw in BASE_COMP_KWS)
            for _, nm in equippable_indices
        )
        has_remover_in_bag = any("remover" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
        has_duplicator_in_bag = any("duplicator" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
        has_masterwork_in_bag = any("masterwork" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
        slammin_active = any("slammin" in str(a).lower() for a in self.held_augments)
        pandora_hp_floor_sa = 18 if round_num == 7 else 26
        pandora_hold = (not slammin_active) and self.brain.has_pandoras_items(brain_state) and (self.hp is None or self.hp >= pandora_hp_floor_sa)

        # Detect Stage 3+ bench-trapped items OR Stage 4+ board holder -> 4/5-cost carry/tank transfer
        can_transfer_holder = False
        can_rescue_bench_items = False
        if self._last_source == "memory" and self._mem_units_synced and stage_num >= 3:
            comp_rec_pre = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
            mc_pre = (comp_rec_pre.get("main_carry") or {}).get("en_name", "")
            sc_pre = (comp_rec_pre.get("secondary_carry") or {}).get("en_name", "")
            mt_pre = (comp_rec_pre.get("main_tank") or {}).get("en_name", "")
            comp_all_pre = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("all", set())
            comp_late_pre = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("late", set())
            board_has_open_item_slot = False
            ranged_hungry_lists_pre: List[Tuple[str, List[str]]] = []
            melee_hungry_lists_pre: List[Tuple[str, List[str]]] = []
            tank_hungry_lists_pre: List[Tuple[str, List[str]]] = []
            holders_pre: List[List[str]] = []
            max_holder_cost = 3 if has_remover_in_bag else 2

            def _can_xfer_item_to_target(item_raw: str, tgt_uname: str, tgt_items: List[str]) -> bool:
                if not self.brain.can_unit_accept_item(tgt_uname, tgt_items, item_raw):
                    return False
                il_chk = item_raw.lower()
                tgt_role_x = str((self.brain.resolve_champion(en_name=tgt_uname) or {}).get("role") or "")
                if any(k in il_chk for k in PURE_AD_ITEM_KWS) and "Magic" in tgt_role_x:
                    return False
                if any(k in il_chk for k in PURE_AP_ITEM_KWS) and "Attack" in tgt_role_x:
                    return False
                if ("infinity edge" in il_chk or "jeweled gauntlet" in il_chk) and any(
                    ("infinity edge" in str(x).lower() or "jeweled gauntlet" in str(x).lower()) for x in tgt_items
                ):
                    return False
                for dup_kw in ("spear of shojin", "guinsoo's rageblade", "adaptive helm", "hextech gunblade", "bloodthirster", "edge of night", "quicksilver"):
                    if dup_kw in il_chk and any(dup_kw in str(x).lower() for x in tgt_items):
                        return False
                return True

            for r_i in range(4):
                for c_i in range(7):
                    uc = self.board_grid[r_i][c_i]
                    if not uc or uc.get("immovable"):
                        continue
                    uitems = [str(x) for x in (uc.get("items") or []) if x]
                    if len(uitems) < 3:
                        board_has_open_item_slot = True
                    if stage_num >= 4 or (stage_num == 3 and has_remover_in_bag):
                        uc_role_pre = str((self.brain.resolve_champion(en_name=uc["en_name"]) or {}).get("role") or "")
                        if (
                            (
                                (uc["en_name"] == mc_pre and (uc.get("cost", 0) >= 4 or uc.get("stars", 1) >= 2))
                                or (
                                    stage_num >= 4
                                    and uc.get("cost", 0) >= 4
                                    and (
                                        (uc["en_name"] == sc_pre and uc.get("stars", 1) >= 2)
                                        or (uc["en_name"] in comp_late_pre and uc.get("stars", 1) >= 2 and "Tank" not in uc_role_pre)
                                    )
                                )
                            )
                            and len(uitems) < 3
                        ):
                            if uc.get("role_group") == "front":
                                melee_hungry_lists_pre.append((uc["en_name"], uitems))
                            else:
                                ranged_hungry_lists_pre.append((uc["en_name"], uitems))
                        elif (uc["en_name"] == mt_pre and (uc.get("cost", 0) >= 4 or uc.get("stars", 1) >= 2)) and len(uitems) < 3:
                            tank_hungry_lists_pre.append((uc["en_name"], uitems))
                        elif (
                            uc.get("cost", 9) <= max_holder_cost
                            and uc.get("stars", 1) < 3
                            and uc["en_name"] not in (mc_pre, sc_pre, mt_pre)
                            and len(uitems) >= (1 if has_remover_in_bag else 2)
                        ):
                            has_bench_copy = any(b and b.get("en_name") == uc["en_name"] for b in self.bench_slots)
                            if has_remover_in_bag or has_bench_copy:
                                holders_pre.append(uitems)
            ranged_carry_hungry_pre = bool(ranged_hungry_lists_pre)
            melee_carry_hungry_pre = bool(melee_hungry_lists_pre)
            tank_hungry_pre = bool(tank_hungry_lists_pre)
            holder_ready = any(
                ("emblem" not in ir.lower())
                and not any(ck == ir.lower() or ck in ir.lower() for ck in BASE_COMP_KWS)
                and "thief" not in ir.lower()
                and (
                    (any(kw in ir.lower() for kw in TANK_ITEM_KWS) and any(_can_xfer_item_to_target(ir, tun, tl) for tun, tl in tank_hungry_lists_pre))
                    or (not any(kw in ir.lower() for kw in TANK_ITEM_KWS) and any(_can_xfer_item_to_target(ir, mun, ml) for mun, ml in melee_hungry_lists_pre))
                    or (
                        not any(kw in ir.lower() for kw in TANK_ITEM_KWS)
                        and not any(kw in ir.lower() for kw in MELEE_FIGHTER_KWS)
                        and any(_can_xfer_item_to_target(ir, run, rl) for run, rl in ranged_hungry_lists_pre)
                    )
                )
                for h_its in holders_pre
                for ir in h_its
            )
            if board_has_open_item_slot:
                for bu in self.bench_slots:
                    if not bu or not (bu.get("items") or []):
                        continue
                    if has_remover_in_bag:
                        can_rescue_bench_items = True
                        break
                    if (
                        stage_num >= 4
                        and bu["en_name"] not in comp_all_pre
                        and bu["en_name"] not in (mc_pre, sc_pre, mt_pre)
                        and bu.get("cost", 9) <= 3
                        and bu.get("stars", 1) <= 2
                    ):
                        can_rescue_bench_items = True
                        break
            carry_hungry_pre = ranged_carry_hungry_pre or melee_carry_hungry_pre
            can_transfer_holder = ((carry_hungry_pre or tank_hungry_pre) and holder_ready) or can_rescue_bench_items

        # Active Champion Duplicator / Lesser / Tiny Champion Duplicator execution via Server_EquipItem
        # Note: owned_n in (2, 5, 8) auto-merges into 2* / 3* and FREES bench slots even on a 9/9 full bench!
        if (
            self._last_source == "memory"
            and self._mem_units_synced
            and has_duplicator_in_bag
            and not awaiting_augment_popup
            and self._in_planning_phase()
        ):
            comp_rec_dup = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
            mc_dup = (comp_rec_dup.get("main_carry") or {}).get("en_name", "")
            sc_dup = (comp_rec_dup.get("secondary_carry") or {}).get("en_name", "")
            mt_dup = (comp_rec_dup.get("main_tank") or {}).get("en_name", "")
            comp_all_dup = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("all", set())
            live_u_targets: List[Tuple[Dict[str, Any], List[int]]] = []
            for r_i in range(4):
                for c_i in range(7):
                    uc = self.board_grid[r_i][c_i]
                    if uc is not None and not uc.get("immovable"):
                        uxy = list(uc["screen_xy"]) if uc.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                        live_u_targets.append((uc, uxy))
            for b_i, bu in enumerate(self.bench_slots):
                if bu is not None and not bu.get("immovable"):
                    bxy = list(bu["screen_xy"]) if bu.get("screen_xy") else self._bench_slot_xy(b_i)
                    live_u_targets.append((bu, bxy))

            for d_slot, d_name in list(enumerate(self.held_items[: len(self.item_slots)])):
                d_low = d_name.lower()
                if "duplicator" not in d_low:
                    continue
                # Verified via UE5 DA_Toast_Item_WrongCost1 ("Use on a 1-cost champion!")
                max_dup_cost = 1 if "tiny" in d_low else (3 if "lesser" in d_low else 9)
                # R&D #211 + #222B: Count usable duplicators currently in bag so 2x Lesser (Heroic Grab Bag),
                # Tiny + Lesser (on 1-costs like Kobuko/Ziggs at 7/9 in #98 5-2!), or 2x Full Duplicators can cleanly
                # 2-step a 1->3 (2*) or 7->9 (3*) core spike instead of sitting idle!
                tiny_dup_cnt = sum(
                    1 for _dn in self.held_items if "tiny" in str(_dn).lower() and "duplicator" in str(_dn).lower()
                )
                lesser_dup_cnt = sum(
                    1 for _dn in self.held_items if "lesser" in str(_dn).lower() and "duplicator" in str(_dn).lower()
                )
                full_dup_cnt = sum(
                    1
                    for _dn in self.held_items
                    if "duplicator" in str(_dn).lower()
                    and "lesser" not in str(_dn).lower()
                    and "tiny" not in str(_dn).lower()
                )
                one_cost_dup_cnt = tiny_dup_cnt + lesser_dup_cnt
                bench_is_full_dup = self._is_bench_full()
                best_dup: Optional[Tuple[int, Dict[str, Any], List[int]]] = None
                for u_cand, u_xy in live_u_targets:
                    uname = u_cand["en_name"]
                    ucost = int(u_cand.get("cost") or 1)
                    if ucost > max_dup_cost or int(u_cand.get("stars") or 1) >= 3:
                        continue
                    owned_n = int(self.owned_counts.get(uname, 0))
                    if bench_is_full_dup and owned_n not in (2, 5, 8):
                        continue
                    is_core = uname in (mc_dup, mt_dup, sc_dup)
                    in_comp = is_core or (uname in comp_all_dup)
                    prio = 0
                    if max_dup_cost >= 9:
                        # Full Champion Duplicator: 4/5/7-cost 3* finisher, core 3* finisher, or Stage 4+ / low-HP 4/5-cost core 2* spike
                        if ucost >= 4 and owned_n >= 8:
                            prio = 200 + ucost * 5
                        elif ucost == 3 and is_core and owned_n == 8:
                            prio = 175
                        elif ucost >= 4 and is_core and owned_n == 2 and (stage_num >= 4 or ucost >= 5 or (self.hp is not None and self.hp <= 35)):
                            prio = 150 + (15 if uname == mc_dup else 8) + ucost * 2
                        elif ucost >= 4 and is_core and owned_n == 1 and full_dup_cnt >= 2 and not bench_is_full_dup and (stage_num >= 5 or (stage_num >= 4 and (ucost >= 5 or (self.hp is not None and self.hp <= 40)))):
                            prio = 132 + (10 if uname == mc_dup else 5) + ucost * 2
                        elif ucost >= 4 and owned_n == 2 and self.hp is not None and self.hp <= 20:
                            prio = 120 + ucost
                    elif max_dup_cost == 3:
                        # Lesser Champion Duplicator (<= 3 cost): 3* finisher or comp core 2* spike
                        if in_comp and owned_n == 8:
                            prio = 180 + ucost * 4
                        elif is_core and owned_n == 2 and ucost >= 2:
                            prio = 140 + ucost * 4
                        elif in_comp and ucost == 3 and owned_n == 7 and lesser_dup_cnt >= 2 and not bench_is_full_dup:
                            prio = 135 + (6 if is_core else 0)
                        elif in_comp and ucost == 3 and owned_n == 2 and (stage_num >= 3 or (self.hp is not None and self.hp <= 45)):
                            prio = 125
                        elif (
                            in_comp
                            and ucost == 3
                            and owned_n == 1
                            and lesser_dup_cnt >= 2
                            and stage_num >= 3
                            and not bench_is_full_dup
                            and (is_core or len(u_cand.get("items") or []) >= 2 or (stage_num >= 4 and self.hp is not None and self.hp <= 45))
                        ):
                            # R&D #248: Never burn BOTH Lesser Duplicators at 3-1 (87 HP) on an unitemized non-core 3-cost (Ekko in #120)!
                            prio = 112 + (8 if (u_cand.get("items") or []) else 0) + (6 if is_core else 0)
                        elif in_comp and stage_num >= 4 and owned_n in (2, 7):
                            prio = 105 + owned_n
                    else:
                        # Tiny Champion Duplicator (1-cost only): 3* finisher, 2-step 7->9 with Tiny+Lesser, or immediate 2* tempo
                        if in_comp and owned_n == 8:
                            prio = 170 + ucost * 4
                        elif in_comp and owned_n == 7 and one_cost_dup_cnt >= 2 and not bench_is_full_dup and (is_core or stage_num >= 4):
                            prio = 158 + (10 if is_core else 0)
                        elif owned_n == 2 and (in_comp or stage_num <= 2):
                            prio = 130 + (15 if in_comp else 0) + ucost * 3
                    if prio > 0 and (best_dup is None or prio > best_dup[0]):
                        best_dup = (prio, u_cand, u_xy)

                if best_dup is not None:
                    _, tgt_u, tgt_xy = best_dup
                    d_actor = None
                    d_xy = None
                    for ia in self.item_actors_live:
                        if ia.get("slot") == d_slot and ia.get("actor"):
                            d_actor, d_xy = ia.get("actor"), ia.get("screen_xy")
                            break
                    if d_actor is None:
                        for ia in self.item_actors_live:
                            if ia.get("actor") and (d_low in (ia.get("name") or "").lower() or d_low in (ia.get("raw_name") or "").lower()):
                                d_actor, d_xy = ia.get("actor"), ia.get("screen_xy")
                                break
                    if self._equip_item_op(d_actor, d_slot, d_xy, tgt_u, tgt_xy):
                        time.sleep(0.30)
                        self.tap_counts[tgt_u["en_name"]] += 1
                        self._recompute_owned_counts()
                        if self.mem_reader is not None:
                            st_dup = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_dup:
                                self.held_items = [str(x) for x in (st_dup.get("items") or []) if x]
                                self.item_actors_live = list(st_dup.get("item_actors") or [])
                                if st_dup.get("units"):
                                    self._sync_units_from_memory(st_dup["units"])
                        # R&D #266: Re-arm board optimization immediately after Duplicator upgrade so a freshly
                        # created 2*/3* on bench NEVER stays benched for combat!
                        self.board_optimized_this_round = False
                        self.new_buys_pending_deploy = True
                        actions.append(f"use_dup[{tgt_u['en_name']}]")
                        break

        # Active Masterwork Upgrade execution: hold for core carry/tank (or Stage 4+ / low-HP itemized board carry) so we never waste Radiant upgrade on a Stage 2 1-cost holder!
        if (
            self._last_source == "memory"
            and self._mem_units_synced
            and has_masterwork_in_bag
            and not awaiting_augment_popup
            and self._in_planning_phase()
        ):
            mw_slot = next((i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "masterwork" in nm.lower()), None)
            if mw_slot is not None:
                comp_rec_mw = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                mc_mw = (comp_rec_mw.get("main_carry") or {}).get("en_name", "")
                sc_mw = (comp_rec_mw.get("secondary_carry") or {}).get("en_name", "")
                mt_mw = (comp_rec_mw.get("main_tank") or {}).get("en_name", "")
                best_mw: Optional[Tuple[int, Dict[str, Any], List[int]]] = None
                for r_i in range(4):
                    for c_i in range(7):
                        uc = self.board_grid[r_i][c_i]
                        if uc is None or uc.get("immovable"):
                            continue
                        unm = uc["en_name"]
                        uits = [str(x) for x in (uc.get("items") or []) if x]
                        if not self.brain.can_unit_accept_item(unm, uits, "Masterwork Upgrade"):
                            continue
                        has_real_combat_item = any(
                            not any(ck in it.lower() for ck in BASE_COMP_KWS)
                            and "emblem" not in it.lower()
                            and "radiant" not in it.lower()
                            and "thief" not in it.lower()
                            for it in uits
                        )
                        if not has_real_combat_item:
                            continue
                        mw_prio = 0
                        if unm == mc_mw:
                            mw_prio = 300 + uc.get("stars", 1) * 20
                        elif unm == sc_mw and (uc.get("cost", 1) >= 4 or stage_num >= 4):
                            mw_prio = 240 + uc.get("stars", 1) * 20
                        elif unm == mt_mw and (uc.get("cost", 1) >= 3 or stage_num >= 4):
                            mw_prio = 210 + uc.get("stars", 1) * 20
                        elif (stage_num >= 5 or (self.hp is not None and self.hp <= 30)) and uc.get("cost", 1) >= 4:
                            mw_prio = 150 + uc.get("cost", 1) * 10 + uc.get("stars", 1) * 15
                        if mw_prio > 0:
                            uxy = list(uc["screen_xy"]) if uc.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                            if best_mw is None or mw_prio > best_mw[0]:
                                best_mw = (mw_prio, uc, uxy)
                if best_mw is not None:
                    _, mw_u, mw_uxy = best_mw
                    mw_actor, mw_xy = None, None
                    for ia in self.item_actors_live:
                        if ia.get("actor") and "masterwork" in (str(ia.get("name") or "") + " " + str(ia.get("raw_name") or "")).lower():
                            mw_actor, mw_xy = ia.get("actor"), ia.get("screen_xy")
                            break
                    if mw_actor is None:
                        for ia in self.item_actors_live:
                            if ia.get("slot") == mw_slot and ia.get("actor"):
                                mw_actor, mw_xy = ia.get("actor"), ia.get("screen_xy")
                                break
                    if self._equip_item_op(mw_actor, mw_slot, mw_xy, mw_u, mw_uxy):
                        time.sleep(0.28)
                        if self.mem_reader is not None:
                            st_mw = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_mw:
                                self.held_items = [str(x) for x in (st_mw.get("items") or []) if x]
                                self.item_actors_live = list(st_mw.get("item_actors") or [])
                                if st_mw.get("units"):
                                    self._sync_units_from_memory(st_mw["units"])
                        actions.append(f"use_masterwork[{mw_u['en_name']}]")

        # 3a2) Smart Reforger (fix mismatched AP/AD completed items or off-comp emblems; never reforge 2+ BiS carries!)
        has_reforger_in_bag = any("reforger" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
        if (
            self._last_source == "memory"
            and self._mem_units_synced
            and has_reforger_in_bag
            and not pandora_hold
            and not awaiting_augment_popup
            and self._in_planning_phase()
        ):
            rf_slot = next((i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "reforger" in nm.lower()), None)
            if rf_slot is not None:
                comp_rec_rf = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                arch_rf = str(comp_rec_rf.get("archetype") or "").lower()
                comp_traits_rf = {str(t.get("en_name") or "").lower() for t in (comp_rec_rf.get("core_traits") or []) if isinstance(t, dict)}
                best_rf: Optional[Tuple[int, Dict[str, Any], List[int]]] = None
                for r_i in range(4):
                    for c_i in range(7):
                        uc = self.board_grid[r_i][c_i]
                        if uc is None or uc.get("immovable"):
                            continue
                        uits = [str(x) for x in (uc.get("items") or []) if x]
                        if not uits or not self.brain.can_unit_accept_item(uc["en_name"], uits, "Reforger"):
                            continue
                        # Never reforge units with >=2 items unless ALL items are dead/mismatched; ideal target has 1 bad item!
                        bad_cnt = 0
                        good_cnt = 0
                        for it_r in uits:
                            il = it_r.lower()
                            if any(ck in il for ck in BASE_COMP_KWS) or "radiant" in il or "tactician" in il:
                                good_cnt += 1
                                continue
                            if "emblem" in il:
                                tr_part = il.replace("emblem", "").strip()
                                if tr_part and not any(tr_part in ct or ct in tr_part for ct in comp_traits_rf):
                                    bad_cnt += 1
                                else:
                                    good_cnt += 1
                            elif arch_rf in ("ap_caster", "ap_assassin") and any(ak in il for ak in PURE_AD_ITEM_KWS):
                                bad_cnt += 1
                            elif arch_rf in (
                                "ad_marksman", "ad_caster", "ad_melee", "ad_melee_reroll",
                                "ad_reroll", "melee_fighter", "melee_bruiser", "melee_reroll",
                            ) and any(pk in il for pk in PURE_AP_ITEM_KWS):
                                bad_cnt += 1
                            else:
                                good_cnt += 1
                        if bad_cnt >= 1 and good_cnt == 0:
                            prio_rf = bad_cnt * 100 + (30 if stage_num >= 4 else 10)
                            uxy = list(uc["screen_xy"]) if uc.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                            if best_rf is None or prio_rf > best_rf[0]:
                                best_rf = (prio_rf, uc, uxy)
                if best_rf is not None:
                    _, rf_u, rf_uxy = best_rf
                    rf_actor, rf_xy = None, None
                    for ia in self.item_actors_live:
                        if ia.get("actor") and "reforger" in (str(ia.get("name") or "") + " " + str(ia.get("raw_name") or "")).lower():
                            rf_actor, rf_xy = ia.get("actor"), ia.get("screen_xy")
                            break
                    if rf_actor is None:
                        for ia in self.item_actors_live:
                            if ia.get("slot") == rf_slot and ia.get("actor"):
                                rf_actor, rf_xy = ia.get("actor"), ia.get("screen_xy")
                                break
                    if self._equip_item_op(rf_actor, rf_slot, rf_xy, rf_u, rf_uxy):
                        time.sleep(0.28)
                        if self.mem_reader is not None:
                            st_rf = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_rf:
                                self.held_items = [str(x) for x in (st_rf.get("items") or []) if x]
                                self.item_actors_live = list(st_rf.get("item_actors") or [])
                                if st_rf.get("units"):
                                    self._sync_units_from_memory(st_rf["units"])
                        actions.append(f"use_reforger[{rf_u['en_name']}]")

        # 3a3) R&D #261: Smart Scroll of The Beast (DA_Heavenscale19_DangerousItem):
        # WARNING: Grants instant XP equal to % HP, BUT if you lose consecutive combats The Beast INSTANTLY KILLS YOU (8th)!
        # Only equip when genuinely stomping (HP >= 72, win streak >= 3, Lv 7-8) onto a flex/support unit with <3 items!
        has_scroll_beast = any("scroll of the beast" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
        if (
            self._last_source == "memory"
            and self._mem_units_synced
            and has_scroll_beast
            and not awaiting_augment_popup
            and self._in_planning_phase()
            and (self.hp or 0) >= 72
            and (self.streak or 0) >= 3
            and 7 <= (self.level or 0) < 9
        ):
            sb_slot = next((i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "scroll of the beast" in nm.lower()), None)
            sb_u = next(
                (
                    self.board_grid[r][c]
                    for r in range(4)
                    for c in range(7)
                    if self.board_grid[r][c] is not None
                    and not self.board_grid[r][c].get("immovable")
                    and self.board_grid[r][c]["en_name"] not in (main_carry, main_tank)
                    and len(self.board_grid[r][c].get("items") or []) < 3
                ),
                None,
            )
            if sb_slot is not None and sb_u is not None:
                sb_actor, sb_xy = None, None
                for ia in self.item_actors_live:
                    if ia.get("actor") and "scroll" in (str(ia.get("name") or "") + " " + str(ia.get("raw_name") or "")).lower():
                        sb_actor, sb_xy = ia.get("actor"), ia.get("screen_xy")
                        break
                sb_uxy = list(sb_u["screen_xy"]) if sb_u.get("screen_xy") else self._board_rc_xy(int(sb_u.get("row", 0)), int(sb_u.get("col", 0)))
                if self._equip_item_op(sb_actor, sb_slot, sb_xy, sb_u, sb_uxy):
                    time.sleep(0.28)
                    actions.append(f"use_scroll_beast[{sb_u['en_name']}]")

        # Active Set 19 Trait Consumables: Heartsteel Bias Selector #1/#2, Dr. Mundo's Record Contract, & Bard's Horn!
        has_trait_consumable = any(
            ("bias selector" in nm.lower() or "record contract" in nm.lower() or "bard's horn" in nm.lower())
            for nm in self.held_items[: len(self.item_slots)]
        )
        if (
            self._last_source == "memory"
            and self._mem_units_synced
            and has_trait_consumable
            and not awaiting_augment_popup
            and self._in_planning_phase()
        ):
            if getattr(self, "_tc_stage", None) != stage_str:
                self._tc_stage = stage_str
                self._tc_tried: set = set()
            comp_rec_tc = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
            mc_tc = (comp_rec_tc.get("main_carry") or {}).get("en_name", "")
            sc_tc = (comp_rec_tc.get("secondary_carry") or {}).get("en_name", "")
            mt_tc = (comp_rec_tc.get("main_tank") or {}).get("en_name", "")
            for tc_slot, tc_name in list(enumerate(self.held_items[: len(self.item_slots)])):
                tc_low = tc_name.lower()
                if not ("bias selector" in tc_low or "record contract" in tc_low or "bard's horn" in tc_low):
                    continue
                if tc_name in self._tc_tried:
                    continue
                self._tc_tried.add(tc_name)
                tc_cands: List[Tuple[int, Dict[str, Any], List[int]]] = []
                for r_i in range(4):
                    for c_i in range(7):
                        uc_t = self.board_grid[r_i][c_i]
                        if uc_t is None or uc_t.get("immovable"):
                            continue
                        un_t = uc_t["en_name"]
                        its_t = [str(x) for x in (uc_t.get("items") or []) if x]
                        if not self.brain.can_unit_accept_item(un_t, its_t, tc_name):
                            continue
                        crec_t = self.brain.resolve_champion(en_name=un_t) or {}
                        is_tank_role_t = "Tank" in str(crec_t.get("role") or "")
                        if "record contract" in tc_low and is_tank_role_t:
                            # Never waste Dr. Mundo's Record Contract (% Damage Amp + HP on kills) on a pure Tank!
                            continue
                        sc_t = int(uc_t.get("cost") or 1) * 15 + int(uc_t.get("stars") or 1) * 50 + len(its_t) * 45
                        if un_t == mc_tc:
                            sc_t += 120
                        elif un_t == sc_tc:
                            sc_t += 90
                        elif un_t == mt_tc:
                            sc_t += (65 if "bias selector" in tc_low else -50)
                        elif uc_t.get("role_group") != "front" and "record contract" in tc_low:
                            sc_t += 45
                        txy_t = list(uc_t["screen_xy"]) if uc_t.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                        tc_cands.append((sc_t, uc_t, txy_t))
                tc_cands.sort(key=lambda x: -x[0])
                if not tc_cands:
                    continue
                tc_actor, tc_xy = None, None
                for ia in self.item_actors_live:
                    if ia.get("actor") and tc_low in (str(ia.get("name") or "") + " " + str(ia.get("raw_name") or "")).lower():
                        tc_actor, tc_xy = ia.get("actor"), ia.get("screen_xy")
                        break
                if tc_actor is None:
                    for ia in self.item_actors_live:
                        if ia.get("slot") == tc_slot and ia.get("actor"):
                            tc_actor, tc_xy = ia.get("actor"), ia.get("screen_xy")
                            break
                if "bias selector" in tc_low:
                    # Bias Selector #1/#2 are persistent re-selectable tokens (they remain in held_items after selection!).
                    # Equip ONCE onto the #1 (or #2 distinct) strongest Heartsteel champion without overwriting!
                    if not hasattr(self, "_active_bias_targets"):
                        self._active_bias_targets = {}
                    b_key = "bias2" if "#2" in tc_low else "bias1"
                    if b_key == "bias2":
                        b1_nm = self._active_bias_targets.get("bias1")
                        filtered_b2 = [c for c in tc_cands if c[1]["en_name"] != b1_nm]
                        if not filtered_b2:
                            continue
                        chosen_tc_u, chosen_tc_xy = filtered_b2[0][1], filtered_b2[0][2]
                    else:
                        chosen_tc_u, chosen_tc_xy = tc_cands[0][1], tc_cands[0][2]
                    if self._active_bias_targets.get(b_key) != chosen_tc_u["en_name"]:
                        if self._equip_item_op(tc_actor, tc_slot, tc_xy, chosen_tc_u, chosen_tc_xy):
                            time.sleep(0.24)
                            self._active_bias_targets[b_key] = chosen_tc_u["en_name"]
                            actions.append(f"use_{b_key}[{chosen_tc_u['en_name']}]")
                elif "bard's horn" in tc_low:
                    # R&D #225: Equip Bard's signature Horn of the Traveler directly onto Bard!
                    chosen_bh_u, chosen_bh_xy = tc_cands[0][1], tc_cands[0][2]
                    if self._equip_item_op(tc_actor, tc_slot, tc_xy, chosen_bh_u, chosen_bh_xy):
                        time.sleep(0.24)
                        if self.mem_reader is not None:
                            st_bh = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_bh:
                                self.held_items = [str(x) for x in (st_bh.get("items") or []) if x]
                                self.item_actors_live = list(st_bh.get("item_actors") or [])
                                if st_bh.get("units"):
                                    self._sync_units_from_memory(st_bh["units"])
                        actions.append(f"equip_bards_horn[{chosen_bh_u['en_name']}]")
                else:
                    if not hasattr(self, "_contracted_units"):
                        self._contracted_units = set()
                    uncontracted_tc = [c for c in tc_cands if c[1]["en_name"] not in self._contracted_units]
                    for _, tgt_tc_u, tgt_tc_xy in uncontracted_tc[:4]:
                        before_tc_n = len(self.held_items)
                        if self._equip_item_op(tc_actor, tc_slot, tc_xy, tgt_tc_u, tgt_tc_xy):
                            time.sleep(0.26)
                            if self.mem_reader is not None:
                                st_tc = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                                if st_tc:
                                    self.held_items = [str(x) for x in (st_tc.get("items") or []) if x]
                                    self.item_actors_live = list(st_tc.get("item_actors") or [])
                                    if st_tc.get("units"):
                                        self._sync_units_from_memory(st_tc["units"])
                            if len(self.held_items) < before_tc_n:
                                self._contracted_units.add(tgt_tc_u["en_name"])
                                actions.append(f"sign_contract[{tgt_tc_u['en_name']}]")
                                break
                            else:
                                # Already contracted (or rejected) -> skip this ally on subsequent attempts!
                                self._contracted_units.add(tgt_tc_u["en_name"])

        if has_duplicator_in_bag or has_masterwork_in_bag or has_trait_consumable:
            # Recompute equippable_indices / has_remover_in_bag after potential duplicator/masterwork consumption
            equippable_indices = [
                (i, nm)
                for i, nm in enumerate(self.held_items[: len(self.item_slots)])
                if not any(kw in nm.lower() for kw in SKIP_ITEM_KWS)
            ]
            has_completed_item = any(
                not any(comp_kw in nm.lower() for comp_kw in BASE_COMP_KWS)
                for _, nm in equippable_indices
            )
            has_remover_in_bag = any("remover" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])

        spat_pan_cnt = sum(
            1
            for nm in self.held_items[: len(self.item_slots)]
            if any(sk in nm.lower() for sk in ("spatula", "frying pan", "chảo rán"))
        )
        need_items = (
            (bool(self.item_slots) or bool(self.item_actors_live) or can_transfer_holder)
            and stage_num >= 2
            and not awaiting_augment_popup
            and not self.items_slammed_this_round
            and self._in_planning_phase()
            and (
                (self._last_source == "memory" and ((len(equippable_indices) + spat_pan_cnt) >= (1 if slammin_active else 2) or has_completed_item or can_transfer_holder))
                or (self._last_source != "memory" and stage_str in ITEM_SLAM_ROUNDS)
            )
        )
        if need_items and front_hexes and back_hexes:
            # Build ranked live Carry & Tank candidate lists from board_grid (preserving unit actor + live screen_xy!)
            carry_targets: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
            fighter_targets: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
            tank_targets: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
            board_units_meta: List[Tuple[int, Dict[str, Any], List[int]]] = []
            if self._mem_units_synced:
                comp_rec = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                comp_late_it = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("late", set())
                main_carry = (comp_rec.get("main_carry") or {}).get("en_name", "")
                sec_carry = (comp_rec.get("secondary_carry") or {}).get("en_name", "")
                main_tank = (comp_rec.get("main_tank") or {}).get("en_name", "")
                c_scored: List[Tuple[int, Dict[str, Any], List[int]]] = []
                f_scored: List[Tuple[int, Dict[str, Any], List[int]]] = []
                t_scored: List[Tuple[int, Dict[str, Any], List[int]]] = []
                # R&D #143: Detect whether Set 19 item-unlock carry (Ashe/Jinx) is already satisfied on board
                _ashe_need_unlock = (
                    (main_carry == "Ashe" or pos_plan["comp_id"] in ("beach_pop_arcanist_ap", "juggernaut_ashe_beachpop"))
                    and self.owned_counts.get("Ashe", 0) == 0
                    and not any(
                        "Beach Pop" in set((self.brain.resolve_champion(en_name=uc0["en_name"]) or {}).get("traits") or [])
                        and len(uc0.get("items") or []) >= 2
                        for r0 in range(4) for c0 in range(7)
                        for uc0 in ([self.board_grid[r0][c0]] if self.board_grid[r0][c0] is not None else [])
                    )
                )
                _jinx_need_unlock = (
                    (main_carry == "Jinx" or pos_plan["comp_id"] == "ionic_spark_jinx_carry")
                    and self.owned_counts.get("Jinx", 0) == 0
                    and not any(
                        bool({"Ionic Spark", "Hitmaker"} & set((self.brain.resolve_champion(en_name=uc0["en_name"]) or {}).get("traits") or []))
                        and len(uc0.get("items") or []) >= 3
                        for r0 in range(4) for c0 in range(7)
                        for uc0 in ([self.board_grid[r0][c0]] if self.board_grid[r0][c0] is not None else [])
                    )
                )
                for r_i in range(4):
                    for c_i in range(7):
                        u_cell = self.board_grid[r_i][c_i]
                        if u_cell is None or u_cell.get("immovable"):
                            continue
                        xy = list(u_cell["screen_xy"]) if u_cell.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                        base_sc = u_cell["cost"] * 10 + u_cell["stars"] * 30
                        if len(u_cell.get("items") or []) >= 3:
                            base_sc -= 250
                        board_units_meta.append((base_sc, u_cell, xy))
                        unm = u_cell["en_name"]
                        urole = str((self.brain.resolve_champion(en_name=unm) or {}).get("role") or "")
                        u_trs_all = set((self.brain.resolve_champion(en_name=unm) or {}).get("traits") or [])
                        n_it_u = len(u_cell.get("items") or [])
                        is_melee_carry = (u_cell["role_group"] == "front") and (
                            unm in (main_carry, sec_carry) or "Fighter" in urole or "Assassin" in urole
                        )
                        if u_cell["role_group"] == "back" or unm in (main_carry, sec_carry):
                            csc = base_sc + (110 if unm == main_carry else (65 if unm == sec_carry else (45 if unm in comp_late_it else 0)))
                            # Set 19 item-holder unlock rules (Jinx: 3 items on Ionic/Hitmaker; Kobuko: 1 item on 2* Ziggs; Samira: 2 items on Classical/Renegade/Trickshot; Ashe: 2 items on Beach Pop)
                            if _jinx_need_unlock and bool({"Ionic Spark", "Hitmaker"} & u_trs_all) and n_it_u < 3:
                                csc += 90 + 85 * n_it_u
                            elif pos_plan["comp_id"] == "hyperpop_teemo_tristana" and unm == "Ziggs" and n_it_u == 0 and self.owned_counts.get("Kobuko", 0) == 0:
                                csc += 75
                            elif pos_plan["comp_id"] == "classical_jhin_vladimir" and self.owned_counts.get("Samira", 0) == 0 and bool(u_trs_all & {"Classical", "Renegade", "Trickshot"}) and n_it_u < 2:
                                csc += 80 + 60 * n_it_u
                            elif _ashe_need_unlock and "Beach Pop" in u_trs_all and n_it_u < 2:
                                csc += 180 + 80 * n_it_u
                            c_scored.append((csc, u_cell, xy))
                        if u_cell["role_group"] == "front":
                            fsc = base_sc + (120 if unm == main_carry else (85 if unm == sec_carry else ((50 if unm in comp_late_it else 35) if is_melee_carry else 10)))
                            if pos_plan["comp_id"] == "classical_jhin_vladimir" and self.owned_counts.get("Samira", 0) == 0:
                                if bool(u_trs_all & {"Classical", "Renegade", "Trickshot"}) and n_it_u < 2:
                                    fsc += 80 + 60 * n_it_u
                            elif _jinx_need_unlock and bool({"Ionic Spark", "Hitmaker"} & u_trs_all) and n_it_u < 3:
                                fsc += 90 + 85 * n_it_u
                            elif _ashe_need_unlock and "Beach Pop" in u_trs_all and n_it_u < 2:
                                fsc += 180 + 80 * n_it_u
                            f_scored.append((fsc, u_cell, xy))
                            tsc = base_sc + (110 if unm == main_tank else (-45 if unm in (main_carry, sec_carry) else (25 if (unm in comp_late_it and "Tank" in urole) else 0)))
                            # Set 19 Tibbers, Jinx & Ashe unlock rules
                            if pos_plan["comp_id"] == "ionic_spark_jinx_carry":
                                if unm == "Annie" and u_cell["stars"] >= 2 and n_it_u == 0 and self.owned_counts.get("Tibbers", 0) == 0:
                                    tsc += 55
                                elif _jinx_need_unlock and bool({"Ionic Spark", "Hitmaker"} & u_trs_all) and n_it_u < 3:
                                    tsc += 90 + 85 * n_it_u
                            elif _ashe_need_unlock and "Beach Pop" in u_trs_all and n_it_u < 2:
                                tsc += 160 + 80 * n_it_u
                            t_scored.append((tsc, u_cell, xy))
                        # R&D #229: NEVER inject backline ranged Beach Pop units (Zoe/Syndra/Yunara) into tank_targets!
                        # Backline Beach Pop already gets +180 in c_scored for offensive/AP/AD items to unlock Ashe,
                        # whereas pure frontline tank items (Ionic Spark/Gargoyle/Sunfire, e.g. #102 2-1 Ionic Spark -> Zoe)
                        # MUST stay on frontline tanks so auras (2-hex shred/burn) and armor/MR actually function!
                c_scored.sort(key=lambda x: -x[0])
                f_scored.sort(key=lambda x: -x[0])
                t_scored.sort(key=lambda x: -x[0])
                carry_targets = [(u, xy) for _, u, xy in c_scored]
                fighter_targets = [(u, xy) for _, u, xy in f_scored]
                tank_targets = [(u, xy) for _, u, xy in t_scored]
            if not carry_targets:
                carry_targets = fighter_targets or ([(None, back_hexes[0])] + ([(None, front_hexes[0])] if front_hexes else []))
            if not tank_targets:
                tank_targets = [(None, front_hexes[0])] + ([(None, back_hexes[0])] if back_hexes else [])
            if not fighter_targets:
                fighter_targets = tank_targets

            def _find_live_item_actor(slot_i: int, iname: str) -> Tuple[Optional[str], Optional[List[int]]]:
                for ia in self.item_actors_live:
                    if ia.get("slot") == slot_i and ia.get("actor"):
                        return ia.get("actor"), ia.get("screen_xy")
                ilow = iname.lower()
                for ia in self.item_actors_live:
                    if ia.get("actor") and ilow and (
                        ilow in (ia.get("name") or "").lower()
                        or ilow in (ia.get("raw_name") or "").lower()
                    ):
                        return ia.get("actor"), ia.get("screen_xy")
                return None, None

            def _live_unit_items(u_cand: Optional[Dict[str, Any]]) -> List[str]:
                if not u_cand:
                    return []
                ur, uc_col = int(u_cand.get("row", -1)), int(u_cand.get("col", -1))
                if 0 <= ur < 4 and 0 <= uc_col < 7 and self.board_grid[ur][uc_col] is not None:
                    return list(self.board_grid[ur][uc_col].get("items") or [])
                return list(u_cand.get("items") or [])

            def _try_equip_slot(slot_i: int, candidate_targets: List[Tuple[Optional[Dict[str, Any]], List[int]]], iname: str = "") -> bool:
                """Equip item via internal UE5 Server_EquipItem RPC first, else live screen_xy drag (strictly pre-validated to prevent 'Item not valid on target')."""
                if slot_i < 0 or slot_i >= len(self.item_slots):
                    return False
                eff_iname = iname or (self.held_items[slot_i] if slot_i < len(self.held_items) else "")
                i_actor, i_xy = _find_live_item_actor(slot_i, eff_iname)
                valid_cands: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
                for dst_u, dst_xy in candidate_targets:
                    if self._mem_units_synced:
                        if dst_u is None or dst_u.get("immovable"):
                            continue
                        if (eff_iname.lower().strip(), dst_u["en_name"]) in self._invalid_item_targets_this_round:
                            continue
                        if not self.brain.can_unit_accept_item(dst_u["en_name"], _live_unit_items(dst_u), eff_iname):
                            continue
                    valid_cands.append((dst_u, dst_xy))
                if not valid_cands:
                    return False
                eff_low_eq = eff_iname.lower().strip()
                STRICT_NO_DUP_KWS = (
                    "spear of shojin", "guinsoo's rageblade", "adaptive helm",
                    "hextech gunblade", "bloodthirster", "edge of night",
                    "quicksilver", "statikk shiv", "nashor's tooth",
                )
                # R&D #194: Stackable stat items (Deathblade, Rabadon, Warmog, Gargoyle, DClaw, Titan, etc.)
                # MUST NOT demote our primary carry/tank (e.g. Ashe 3* [IE, DB]) behind a wrong-role unit (Syndra MagicCaster)!
                STACKABLE_STAT_KWS = (
                    "deathblade", "rabadon's deathcap", "archangel's staff", "giant slayer",
                    "titan's resolve", "kraken's fury", "hand of justice", "striker's flail",
                    "warmog's armor", "gargoyle stoneplate", "dragon's claw", "bramble vest",
                    "steadfast heart", "crownguard", "protector's vow", "spirit visage", "sterak's gage",
                )
                if self._mem_units_synced and eff_low_eq and not any(ck in eff_low_eq for ck in BASE_COMP_KWS):
                    no_dup_cands = [
                        (du, dxy) for (du, dxy) in valid_cands
                        if du is None or eff_low_eq not in [str(x).lower().strip() for x in _live_unit_items(du)]
                    ]
                    if any(nk in eff_low_eq for nk in STRICT_NO_DUP_KWS):
                        valid_cands = no_dup_cands
                    elif not any(sk in eff_low_eq for sk in STACKABLE_STAT_KWS):
                        dup_cands = [
                            (du, dxy) for (du, dxy) in valid_cands
                            if du is not None and eff_low_eq in [str(x).lower().strip() for x in _live_unit_items(du)]
                        ]
                        valid_cands = no_dup_cands + dup_cands
                    if not valid_cands:
                        return False
                for dst_unit, dst_xy in valid_cands[:3]:
                    before_raw = self.mem_reader.read_raw() if self.mem_reader else None
                    before_it = len((before_raw or {}).get("items") or []) if before_raw else None
                    if self._last_source == "memory" and before_it is None:
                        return False
                    if not self._equip_item_op(i_actor, slot_i, i_xy, dst_unit, dst_xy):
                        return False
                    time.sleep(0.16)
                    if before_it is not None and self.mem_reader is not None:
                        after_st = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                        if not after_st or after_st.get("screen") == "unknown":
                            return False
                        self._observe_game_toast(
                            after_st.get("toast"),
                            context=f"equip:{eff_iname}->{dst_unit['en_name'] if dst_unit else 'hex'}",
                            item_name=eff_iname,
                            target_unit=(dst_unit["en_name"] if dst_unit else ""),
                        )
                        after_it = len(after_st.get("items") or [])
                        if after_it < before_it:
                            self.held_items = [str(x) for x in (after_st.get("items") or []) if x]
                            self.item_actors_live = list(after_st.get("item_actors") or [])
                            if after_st.get("units"):
                                self._sync_units_from_memory(after_st["units"])
                            return True
                    else:
                        return True
                return False

            slammed_names = []
            if self._last_source == "memory" and (equippable_indices or can_transfer_holder):
                comp_rec_cur = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                mc_cur = (comp_rec_cur.get("main_carry") or {}).get("en_name", "")
                sc_cur = (comp_rec_cur.get("secondary_carry") or {}).get("en_name", "")
                mt_cur = (comp_rec_cur.get("main_tank") or {}).get("en_name", "")
                comp_bis_low = {
                    str(it.get("en_name") if isinstance(it, dict) else it).lower()
                    for it in list(comp_rec_cur.get("carry_items") or []) + list(comp_rec_cur.get("tank_items") or [])
                }

                # 3.0) STAGE 3+ BENCH ITEM RESCUE & STAGE 4+ BOARD HOLDER TRANSFER
                if can_transfer_holder and self._mem_units_synced:
                    comp_all_cur = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("all", set())
                    comp_late_cur = (self.brain.comp_unit_sets.get(pos_plan["comp_id"]) or {}).get("late", set())
                    transferred = False

                    # 3.0a) First rescue dead items trapped on benched units (e.g. Emblem / tank item on benched filler)
                    # R&D #247: Exclude unremovable Set 19 unique trait items (e.g. Bard's Horn of the Traveler) so we never loop Magnetic Remover on Bard!
                    bench_holders: List[Tuple[int, int, Dict[str, Any], List[int]]] = []
                    for b_i, bu in enumerate(self.bench_slots):
                        if not bu or not (bu.get("items") or []):
                            continue
                        b_items = [
                            str(x) for x in (bu.get("items") or [])
                            if x and "bard's horn" not in str(x).lower() and "horn of the traveler" not in str(x).lower()
                        ]
                        if not b_items:
                            continue
                        b_offcomp = bu["en_name"] not in comp_all_cur and bu["en_name"] not in (mc_cur, sc_cur, mt_cur)
                        if has_remover_in_bag or (stage_num >= 4 and b_offcomp and bu.get("cost", 9) <= 3 and bu.get("stars", 1) <= 2):
                            b_prio = len(b_items) * 10 + (5 if b_offcomp else 0) + (8 if any("emblem" in x.lower() for x in b_items) else 0)
                            b_xy = list(bu["screen_xy"]) if bu.get("screen_xy") else self._bench_slot_xy(b_i)
                            bench_holders.append((b_prio, b_i, bu, b_xy))
                    bench_holders.sort(key=lambda x: -x[0])
                    if bench_holders:
                        _, b_idx_h, b_hu, b_hxy = bench_holders[0]
                        rem_idx_b = next(
                            (i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "remover" in nm.lower()),
                            None,
                        )
                        if rem_idx_b is not None:
                            r_name_b = self.held_items[rem_idx_b]
                            r_actor_b, r_xy_b = _find_live_item_actor(rem_idx_b, r_name_b)
                            if self._equip_item_op(r_actor_b, rem_idx_b, r_xy_b, b_hu, b_hxy):
                                time.sleep(0.30)
                                transferred = True
                                actions.append(f"remover_bench[{b_hu['en_name']}]")
                        elif self._rpc_ready() and b_hu.get("actor") and self.rpc is not None:
                            if self.rpc.shop_sell(b_hu["actor"]):
                                time.sleep(0.16)
                                self.bench_slots[b_idx_h] = None
                                transferred = True
                                actions.append(f"sell_bench_holder[{b_hu['en_name']}]")
                        if transferred and self.mem_reader is not None:
                            st_ref_b = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_ref_b:
                                self.held_items = [str(x) for x in (st_ref_b.get("items") or []) if x]
                                self.item_actors_live = list(st_ref_b.get("item_actors") or [])
                                if st_ref_b.get("units"):
                                    self._sync_units_from_memory(st_ref_b["units"])
                            has_remover_in_bag = any("remover" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
                            transferred = False

                    # 3.0b) Pop items off 1-3 cost non-core board holder ONLY when a matching hungry 4/5-cost core is on board!
                    holder_cell: Optional[Tuple[int, int, Dict[str, Any], List[int]]] = None
                    max_h_cost = 3 if has_remover_in_bag else 2
                    mc_on_board_now = any(
                        self.board_grid[rr][cc] is not None and self.board_grid[rr][cc]["en_name"] == mc_cur
                        for rr in range(4) for cc in range(7)
                    )
                    ranged_hungry_lists: List[Tuple[str, List[str]]] = []
                    melee_hungry_lists: List[Tuple[str, List[str]]] = []
                    if stage_num >= 4 or (stage_num == 3 and has_remover_in_bag):
                        for rr in range(4):
                            for cc in range(7):
                                ucc = self.board_grid[rr][cc]
                                ucc_role = str((self.brain.resolve_champion(en_name=ucc["en_name"]) or {}).get("role") or "") if ucc is not None else ""
                                if (
                                    ucc is not None
                                    and (
                                        (ucc["en_name"] == mc_cur and (ucc.get("cost", 0) >= 4 or ucc.get("stars", 1) >= 2))
                                        or (
                                            stage_num >= 4
                                            and ucc.get("cost", 0) >= 4
                                            and (
                                                (
                                                    ucc["en_name"] == sc_cur
                                                    and (
                                                        not mc_on_board_now
                                                        or ucc.get("stars", 1) >= 2
                                                        or (has_remover_in_bag and ucc.get("cost", 0) >= 5)
                                                    )
                                                )
                                                or (ucc["en_name"] in comp_late_cur and ucc.get("stars", 1) >= 2 and "Tank" not in ucc_role)
                                            )
                                        )
                                    )
                                    and len(ucc.get("items") or []) < 3
                                ):
                                    cur_its_c = [str(x) for x in (ucc.get("items") or []) if x]
                                    if ucc.get("role_group") == "front":
                                        melee_hungry_lists.append((ucc["en_name"], cur_its_c))
                                    else:
                                        ranged_hungry_lists.append((ucc["en_name"], cur_its_c))
                    ranged_carry_hungry = bool(ranged_hungry_lists)
                    melee_carry_hungry = bool(melee_hungry_lists)
                    carry_core_hungry = ranged_carry_hungry or melee_carry_hungry
                    tank_hungry_lists: List[Tuple[str, List[str]]] = []
                    if stage_num >= 4 or (stage_num == 3 and has_remover_in_bag):
                        for rr in range(4):
                            for cc in range(7):
                                uct = self.board_grid[rr][cc]
                                if (
                                    uct is not None
                                    and (uct.get("cost", 0) >= 4 or uct.get("stars", 1) >= 2)
                                    and uct["en_name"] == mt_cur
                                    and len(uct.get("items") or []) < 3
                                ):
                                    tank_hungry_lists.append((uct["en_name"], [str(x) for x in (uct.get("items") or []) if x]))
                    tank_core_hungry = bool(tank_hungry_lists)

                    def _can_xfer_now(item_raw: str, tgt_uname: str, tgt_items: List[str]) -> bool:
                        if not self.brain.can_unit_accept_item(tgt_uname, tgt_items, item_raw):
                            return False
                        il_c = item_raw.lower().strip()
                        tgt_role_n = str((self.brain.resolve_champion(en_name=tgt_uname) or {}).get("role") or "")
                        if any(k in il_c for k in PURE_AD_ITEM_KWS) and "Magic" in tgt_role_n:
                            return False
                        if any(k in il_c for k in PURE_AP_ITEM_KWS) and "Attack" in tgt_role_n:
                            return False
                        if ("infinity edge" in il_c or "jeweled gauntlet" in il_c) and any(
                            ("infinity edge" in str(x).lower() or "jeweled gauntlet" in str(x).lower()) for x in tgt_items
                        ):
                            return False
                        # Never pop an item off a holder for a target that already holds a copy (otherwise no_dup_cands routes it back to the holder!)
                        if any(il_c == str(x).lower().strip() for x in tgt_items):
                            return False
                        for dup_kw in ("spear of shojin", "guinsoo's rageblade", "adaptive helm", "hextech gunblade", "bloodthirster", "edge of night", "quicksilver"):
                            if dup_kw in il_c and any(dup_kw in str(x).lower() for x in tgt_items):
                                return False
                        return True

                    has_salvager_in_bag = any("salvager" in nm.lower() for nm in self.held_items[: max(len(self.item_slots), 10)])
                    if carry_core_hungry or tank_core_hungry:
                        for r_i in range(4):
                            for c_i in range(7):
                                uc = self.board_grid[r_i][c_i]
                                if not (
                                    uc
                                    and uc.get("cost", 9) <= max_h_cost
                                    and uc.get("stars", 1) < 3
                                    and uc["en_name"] not in (mc_cur, sc_cur, mt_cur)
                                    and len(uc.get("items") or []) >= (1 if (has_remover_in_bag or (has_salvager_in_bag and uc.get("cost", 9) <= 2)) else 2)
                                ):
                                    continue
                                u_its_raw = [
                                    str(x) for x in (uc.get("items") or [])
                                    if x and "bard's horn" not in str(x).lower() and "horn of the traveler" not in str(x).lower()
                                ]
                                if not u_its_raw:
                                    continue
                                # NEVER pop a holder wearing Thief's/Rascal's/Accomplice's/Blacksmith's Gloves:
                                # UE5 lists the 2 temporary rolled items inside uc["items"], which vanish on removal and leave only Thief's Gloves!
                                if any(
                                    any(gk in ir.lower() for gk in ("thief's gloves", "rascal's gloves", "accomplice's gloves", "blacksmith's gloves"))
                                    for ir in u_its_raw
                                ):
                                    continue
                                has_useful_transfer = any(
                                    ("emblem" not in ir.lower())
                                    and not any(ck == ir.lower() or ck in ir.lower() for ck in BASE_COMP_KWS)
                                    and "thief" not in ir.lower()
                                    and (
                                        (any(kw in ir.lower() for kw in TANK_ITEM_KWS) and any(_can_xfer_now(ir, tun, tl) for tun, tl in tank_hungry_lists))
                                        or (not any(kw in ir.lower() for kw in TANK_ITEM_KWS) and any(_can_xfer_now(ir, mun, ml) for mun, ml in melee_hungry_lists))
                                        or (
                                            not any(kw in ir.lower() for kw in TANK_ITEM_KWS)
                                            and not any(kw in ir.lower() for kw in MELEE_FIGHTER_KWS)
                                            and any(_can_xfer_now(ir, run, rl) for run, rl in ranged_hungry_lists)
                                        )
                                    )
                                    for ir in u_its_raw
                                )
                                if not has_useful_transfer:
                                    continue
                                h_xy = list(uc["screen_xy"]) if uc.get("screen_xy") else self._board_rc_xy(r_i, c_i)
                                # R&D #244: Prefer stripping Radiant/Artifact bundles & off-comp temp holders FIRST
                                # (e.g. #116 4-5: Karthus 1* [Radiant Adaptive Helm, Rabadon, JG] over in-comp Zoe 1* [Morello, Nashor, Rabadon]!).
                                def _holder_xfer_score(u_h: Dict[str, Any]) -> int:
                                    _its_h = [str(x) for x in (u_h.get("items") or []) if x]
                                    _sc_h = len(_its_h) * 20
                                    if u_h.get("en_name") not in comp_late_it:
                                        _sc_h += 15
                                    for _ir_h in _its_h:
                                        _irl_h = _ir_h.lower()
                                        if "radiant" in _irl_h:
                                            _sc_h += 100
                                        elif str((self.brain.item_by_norm.get(_brain_norm(_ir_h)) or {}).get("category") or "").lower() == "artifact":
                                            _sc_h += 50
                                        if _irl_h in comp_bis_low:
                                            _sc_h += 5
                                    return _sc_h
                                if holder_cell is None or _holder_xfer_score(uc) > _holder_xfer_score(holder_cell[2]):
                                    holder_cell = (r_i, c_i, uc, h_xy)
                    if holder_cell is not None:
                        hr, hc, hu, hxy = holder_cell
                        xfer_dst = mc_cur if (carry_core_hungry and mc_on_board_now) else (sc_cur if carry_core_hungry else mt_cur)
                        transferred = False
                        rem_idx = next(
                            (i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "remover" in nm.lower()),
                            None,
                        )
                        if rem_idx is not None:
                            r_name = self.held_items[rem_idx]
                            r_actor, r_xy = _find_live_item_actor(rem_idx, r_name)
                            if self._equip_item_op(r_actor, rem_idx, r_xy, hu, hxy):
                                time.sleep(0.28)
                                transferred = True
                                actions.append(f"remover_transfer[{hu['en_name']}->{xfer_dst}]")
                        else:
                            salv_idx = next(
                                (i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if "salvager" in nm.lower()),
                                None,
                            )
                            spare_b_idx = next(
                                (bi for bi, bu in enumerate(self.bench_slots) if bu and bu.get("en_name") == hu["en_name"]),
                                None,
                            )
                            if spare_b_idx is not None and self._rpc_ready() and hu.get("actor") and self.rpc is not None:
                                spare_u = self.bench_slots[spare_b_idx]
                                if self.rpc.shop_sell(hu["actor"]):
                                    time.sleep(0.24)
                                    dst_slot = hr * 7 + hc
                                    self._move_unit_op(spare_u, self._bench_slot_xy(spare_b_idx), "board", dst_slot, hxy)
                                    time.sleep(0.24)
                                    self.bench_slots[spare_b_idx] = None
                                    transferred = True
                                    actions.append(f"sell_transfer[{hu['en_name']}->{mc_cur}]")
                            elif (
                                salv_idx is not None
                                and stage_num >= 4
                                and int(hu.get("cost") or 9) <= 2
                                and len([x for x in self.held_items if x]) <= 7
                            ):
                                s_name = self.held_items[salv_idx]
                                s_actor, s_xy = _find_live_item_actor(salv_idx, s_name)
                                if self._equip_item_op(s_actor, salv_idx, s_xy, hu, hxy):
                                    time.sleep(0.28)
                                    transferred = True
                                    actions.append(f"salvager_transfer[{hu['en_name']}->{xfer_dst}]")
                        if transferred and self.mem_reader is not None:
                            st_ref = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if st_ref:
                                self.held_items = [str(x) for x in (st_ref.get("items") or []) if x]
                                self.item_actors_live = list(st_ref.get("item_actors") or [])
                                if st_ref.get("units"):
                                    self._sync_units_from_memory(st_ref["units"])

                def _route_targets_for(iname: str) -> List[Tuple[Optional[Dict[str, Any]], List[int]]]:
                    ilow = iname.lower()
                    irec_meta = self.brain.item_by_norm.get(re.sub(r"[^a-z0-9+]", "", ilow)) or {}
                    api_meta_low = str(irec_meta.get("apiName") or "").lower()
                    if ("heavenscale" in api_meta_low or "gufeng" in api_meta_low) and "emblem" not in ilow:
                        gf_cands = [
                            (sc + (300 if len(u_cell.get("items") or []) <= 1 else 0), u_cell, xy)
                            for sc, u_cell, xy in board_units_meta
                            if (
                                "gu feng" in [str(t).lower() for t in ((self.brain.resolve_champion(en_name=u_cell["en_name"]) or {}).get("traits") or [])]
                                or any("gu feng emblem" in str(eq_i).lower() for eq_i in (u_cell.get("items") or []))
                            )
                            and len(u_cell.get("items") or []) < 3
                        ]
                        gf_cands.sort(key=lambda x: -x[0])
                        return [(u, xy) for _, u, xy in gf_cands]
                    if "ionicspark19_" in api_meta_low and "emblem" not in ilow and "emblem" not in api_meta_low:
                        is_cands = [
                            (sc, u_cell, xy)
                            for sc, u_cell, xy in board_units_meta
                            if "ionic spark" in [str(t).lower() for t in ((self.brain.resolve_champion(en_name=u_cell["en_name"]) or {}).get("traits") or [])]
                        ]
                        is_cands.sort(key=lambda x: -x[0])
                        return [(u, xy) for _, u, xy in is_cands]
                    if "lucky item chest" in ilow:
                        # Lucky Item Chest opens an armory of 4 tailored BiS items for the target champion -> use on main_carry first!
                        return carry_targets + fighter_targets + tank_targets
                    if "thief" in ilow:
                        # Thief's Gloves MUST go onto a 0-item unit, preferring strong secondary/support 2* or 4/5-cost units (never main_carry/main_tank)!
                        tg_cands = [
                            (sc - (1000 if u_cell["en_name"] == mc_cur else (600 if u_cell["en_name"] == mt_cur else 0)), u_cell, xy)
                            for sc, u_cell, xy in board_units_meta
                            if len(u_cell.get("items") or []) == 0
                        ]
                        tg_cands.sort(key=lambda x: -x[0])
                        return [(u, xy) for _, u, xy in tg_cands]
                    if "emblem" in ilow:
                        trait_prefix = ilow.replace("emblem", "").strip()
                        _tank_emb_kws = ("juggernaut", "bruiser", "bodyguard", "frontman", "vanguard", "warden", "bastion")
                        _ap_emb_kws = ("arcanist", "encore", "choreographer")
                        _ad_emb_kws = ("trickshot", "hitmaker", "swiftstriker", "slayer", "renegade")
                        _is_tank_emb = any(k in trait_prefix for k in _tank_emb_kws)
                        _is_ap_emb = any(k in trait_prefix for k in _ap_emb_kws)
                        _is_ad_emb = any(k in trait_prefix for k in _ad_emb_kws)
                        _comp_late_e = self.brain.comp_unit_sets.get(pos_plan["comp_id"], {}).get("late", set())
                        emb_cands: List[Tuple[int, Dict[str, Any], List[int]]] = []
                        for sc, u_cell, xy in board_units_meta:
                            crec = self.brain.resolve_champion(en_name=u_cell["en_name"]) or {}
                            utraits = [t.lower() for t in (crec.get("traits") or [])]
                            if not any(trait_prefix and trait_prefix in ut for ut in utraits):
                                # Keep 3 real combat item slots free on main_carry, main_tank, & secondary_carry whenever any support unit can hold the Emblem!
                                # R&D #226: Prefer comp_late units (avoid gluing Emblems onto off-comp temp units like Syndra in #100 4-1)
                                # and role-match tank/AP/AD Emblems (e.g. Juggernaut Emblem -> frontline tank Illaoi, not backline Syndra).
                                urole_e = str(crec.get("role") or "")
                                is_front_e = (u_cell.get("role_group") == "front") or ("Tank" in urole_e) or ("Fighter" in urole_e)
                                role_bon_e = 0
                                if _is_tank_emb:
                                    role_bon_e = 120 if is_front_e else -80
                                elif _is_ap_emb:
                                    role_bon_e = 80 if (("Magic" in urole_e or "Hybrid" in urole_e) and "Tank" not in urole_e) else 0
                                elif _is_ad_emb:
                                    role_bon_e = 80 if (("Attack" in urole_e or "Hybrid" in urole_e) and "Tank" not in urole_e) else 0
                                late_bon_e = 140 if u_cell["en_name"] in _comp_late_e else 0
                                emb_prio = sc + role_bon_e + late_bon_e - (
                                    1000
                                    if u_cell["en_name"] == mc_cur
                                    else (650 if u_cell["en_name"] == mt_cur else (550 if u_cell["en_name"] == sc_cur else 0))
                                )
                                emb_cands.append((emb_prio, u_cell, xy))
                        emb_cands.sort(key=lambda x: -x[0])
                        return [(u, xy) for _, u, xy in emb_cands]
                    # R&D #144 + #223 + #241: Bypass AD/AP/tank role split when actively unlocking Ashe (2 items on Beach Pop)
                    # or Jinx (3 items on Ionic Spark/Hitmaker), BUT enforce symmetric role safety:
                    # - Never slam pure frontline tank items (e.g. Gargoyle in #99 2-1) onto a backline caster!
                    # - Never slam pure backline carry/mana items (e.g. Spear of Shojin onto Renekton 1* in #114 3-1) onto a frontline tank!
                    _is_pure_tank_it_u = any(kw in ilow for kw in TANK_ITEM_KWS)
                    _is_pure_carry_it_u = (
                        any(kw in ilow for kw in PURE_AP_ITEM_KWS)
                        or any(kw in ilow for kw in PURE_AD_ITEM_KWS)
                        or any(kw in ilow for kw in ("shojin", "blue buff", "guinsoo", "red buff", "morello", "nashor", "giant slayer", "kraken", "striker", "gunblade"))
                    )
                    if _ashe_need_unlock and not any(
                        "Beach Pop" in set((self.brain.resolve_champion(en_name=uc_chk["en_name"]) or {}).get("traits") or [])
                        and len(_live_unit_items(uc_chk)) >= 2
                        for _, uc_chk, _ in board_units_meta
                    ):
                        bp_unlock = [
                            (len(_live_unit_items(u_cell)) * 200 + sc, u_cell, xy)
                            for sc, u_cell, xy in board_units_meta
                            if "Beach Pop" in set((self.brain.resolve_champion(en_name=u_cell["en_name"]) or {}).get("traits") or [])
                            and len(_live_unit_items(u_cell)) < 2
                            and (not _is_pure_tank_it_u or u_cell.get("role_group") == "front")
                            and (not _is_pure_carry_it_u or u_cell.get("role_group") == "back")
                        ]
                        if bp_unlock:
                            bp_unlock.sort(key=lambda x: -x[0])
                            bp_first = [(u, xy) for _, u, xy in bp_unlock]
                            rest_u = [(u, xy) for _, u, xy in board_units_meta if (u, xy) not in bp_first]
                            return bp_first + rest_u
                    if _jinx_need_unlock and not any(
                        bool({"Ionic Spark", "Hitmaker"} & set((self.brain.resolve_champion(en_name=uc_chk["en_name"]) or {}).get("traits") or []))
                        and len(_live_unit_items(uc_chk)) >= 3
                        for _, uc_chk, _ in board_units_meta
                    ):
                        jx_unlock = [
                            (len(_live_unit_items(u_cell)) * 200 + sc, u_cell, xy)
                            for sc, u_cell, xy in board_units_meta
                            if bool({"Ionic Spark", "Hitmaker"} & set((self.brain.resolve_champion(en_name=u_cell["en_name"]) or {}).get("traits") or []))
                            and len(_live_unit_items(u_cell)) < 3
                            and (not _is_pure_tank_it_u or u_cell.get("role_group") == "front")
                            and (not _is_pure_carry_it_u or u_cell.get("role_group") == "back")
                        ]
                        if jx_unlock:
                            jx_unlock.sort(key=lambda x: -x[0])
                            jx_first = [(u, xy) for _, u, xy in jx_unlock]
                            rest_u = [(u, xy) for _, u, xy in board_units_meta if (u, xy) not in jx_first]
                            return jx_first + rest_u
                    if any(kw in ilow for kw in MELEE_FIGHTER_KWS):
                        return fighter_targets + carry_targets + tank_targets
                    if any(kw in ilow for kw in TANK_ITEM_KWS):
                        return tank_targets + fighter_targets + carry_targets
                    base_off_tgts = carry_targets + [t for t in fighter_targets if t not in carry_targets]
                    if any(kw in ilow for kw in PURE_AD_ITEM_KWS) or any(kw in ilow for kw in PURE_AP_ITEM_KWS):
                        want_attack = any(kw in ilow for kw in PURE_AD_ITEM_KWS)
                        matched_off: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
                        fallback_off: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
                        last_resort_off: List[Tuple[Optional[Dict[str, Any]], List[int]]] = []
                        for u_o, xy_o in base_off_tgts:
                            if u_o is None:
                                fallback_off.append((u_o, xy_o))
                                continue
                            # R&D #234: Read live items (not stale board_units_meta) so same-tick slams see IE/JG
                            # immediately, and demote crit-dup (IE+JG) or wrong-archetype main_carry (JG on AD Xayah
                            # in #105 3-2) behind other open units & tanks!
                            u_its_o = [str(x).lower() for x in _live_unit_items(u_o) if x]
                            has_crit_dup = ("infinity edge" in ilow or "jeweled gauntlet" in ilow) and any(
                                ("infinity edge" in x or "jeweled gauntlet" in x) for x in u_its_o
                            )
                            urole_o = str((self.brain.resolve_champion(en_name=u_o["en_name"]) or {}).get("role") or "")
                            # R&D #207: Never route pure offensive carry items (JG/Rabadon/IE/Deathblade) onto
                            # frontline Tanks ("MagicTank"/"AttackTank", e.g. Illaoi in #87 3-1) ahead of carries/hybrids!
                            is_tank_role_o = ("Tank" in urole_o) and (u_o["en_name"] not in (mc_cur, sc_cur))
                            role_matches_dmg = (
                                ("Attack" in urole_o or "Hybrid" in urole_o)
                                if want_attack
                                else ("Magic" in urole_o or "Hybrid" in urole_o)
                            )
                            role_ok = (not is_tank_role_o) and role_matches_dmg
                            if role_ok and not has_crit_dup:
                                matched_off.append((u_o, xy_o))
                            elif has_crit_dup or (u_o["en_name"] == mc_cur and not role_matches_dmg):
                                last_resort_off.append((u_o, xy_o))
                            else:
                                fallback_off.append((u_o, xy_o))
                        return matched_off + fallback_off + tank_targets + last_resort_off
                    return carry_targets + fighter_targets + tank_targets

                def _is_pandora_keep_special(nm_chk: str) -> bool:
                    # R&D #192 + #232: Under Pandora's Items, keep S/A-tier alt_items from Stage 4+ (or HP<=60),
                    # AND for Pandora's Items III Radiant items, NEVER blindly slam an off-archetype Radiant item
                    # at Stage 2-4 with healthy HP (e.g. Radiant Nashor's Tooth in pure-AD Slayer at #103 2-1 100 HP)
                    # — let Pandora's Items III reroll it into a true comp BiS/alt Radiant carry or tank item!
                    _nm_low_p = nm_chk.strip().lower()
                    _comp_p = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                    if "radiant" in _nm_low_p:
                        if stage_num >= 4 and (self.hp is not None and self.hp <= 45):
                            return True
                        _base_rad_p = _nm_low_p.replace("radiant ", "").strip()
                        if _base_rad_p in comp_bis_low:
                            return True
                        for _rk_p in ("main_carry", "main_tank", "secondary_carry"):
                            _un_p = str((_comp_p.get(_rk_p) or {}).get("en_name") or "")
                            _ub_p = self.brain.get_unit_bis(en_name=_un_p) if _un_p else None
                            if _ub_p and any(
                                _base_rad_p == str(x).strip().lower()
                                for x in (list(_ub_p.get("bis_items") or []) + list(_ub_p.get("alt_items") or []))
                            ):
                                return True
                        anv_rad = self.brain.choose_anvil_item([nm_chk], dict(brain_state, comp_id=pos_plan["comp_id"]))
                        return float(anv_rad.get("score") or 0.0) >= 88.0
                    if stage_num >= 4 or (self.hp is not None and self.hp <= 60):
                        for _rk_p in ("main_carry", "main_tank", "secondary_carry"):
                            _un_p = str((_comp_p.get(_rk_p) or {}).get("en_name") or "")
                            _ub_p = self.brain.get_unit_bis(en_name=_un_p) if _un_p else None
                            if _ub_p and any(_nm_low_p == str(x).strip().lower() for x in (_ub_p.get("alt_items") or [])):
                                return True
                    irec_p = self.brain.item_by_norm.get(_brain_norm(nm_chk)) or {}
                    api_p = str(irec_p.get("apiName") or "").lower()
                    cat_p = str(irec_p.get("category") or "").lower()
                    if "artifact" in api_p or cat_p in ("artifact", "support"):
                        anv_ev = self.brain.choose_anvil_item([nm_chk], dict(brain_state, comp_id=pos_plan["comp_id"]))
                        return float(anv_ev.get("score") or 0.0) >= 82.0
                    return False

                # 3a) COMPLETED ITEMS & EMBLEMS STRICTLY FIRST! (Under Pandora's Items before Stage 5, skip off-comp non-BiS completed/Radiant items & off-comp Emblems so Pandora rerolls them!)
                _comp_emb_traits_low = {
                    str(t.get("en_name") if isinstance(t, dict) else t).lower()
                    for t in (
                        list((self.brain.comp_by_id.get(pos_plan["comp_id"], {}) or {}).get("core_traits") or [])
                        + list((self.brain.comp_by_id.get(pos_plan["comp_id"], {}) or {}).get("secondary_traits") or [])
                    )
                    if t
                }
                def _is_incomp_emblem_nm(nm_e: str) -> bool:
                    _nl_e = nm_e.lower()
                    if "emblem" not in _nl_e:
                        return False
                    _tr_e = _nl_e.replace("emblem", "").strip()
                    return bool(_tr_e and any(_tr_e in ct or ct in _tr_e for ct in _comp_emb_traits_low))
                failed_completed_names: set[str] = set()
                for _step in range(3):
                    cur_completed = [
                        (i, nm)
                        for i, nm in enumerate(self.held_items[: len(self.item_slots)])
                        if nm not in failed_completed_names
                        and not any(kw in nm.lower() for kw in SKIP_ITEM_KWS)
                        and not any(ck in nm.lower() for ck in BASE_COMP_KWS)
                        and (
                            not pandora_hold
                            or (stage_num >= 5 and ("emblem" not in nm.lower() or _is_incomp_emblem_nm(nm) or stage_num >= 6 or (self.hp is not None and self.hp <= 15)))
                            or nm.lower() in comp_bis_low
                            or _is_incomp_emblem_nm(nm)
                            or "thief" in nm.lower()
                            or _is_pandora_keep_special(nm)
                        )
                    ]
                    if not cur_completed:
                        break
                    equipped_one = False
                    # R&D #220: Equip highest-tier completed items FIRST (Radiant > Artifact/Emblem > comp BiS > regular),
                    # breaking ties by highest slot index, so Radiant items (e.g. Radiant Striker's Flail from Masterwork
                    # Upgrade in #97 5-2) ALWAYS land on main_carry BEFORE lesser transferred items fill its 3rd slot!
                    def _completed_equip_prio(pair_c: Tuple[int, str]) -> Tuple[int, int]:
                        _si_c, _nm_c = pair_c
                        _nl_c = _nm_c.lower()
                        _ir_c = self.brain.item_by_norm.get(_brain_norm(_nm_c)) or {}
                        _api_c = str(_ir_c.get("apiName") or "").lower()
                        _cat_c = str(_ir_c.get("category") or "").lower()
                        if "radiant" in _nl_c or "radiant" in _api_c:
                            _tier_c = 4
                        elif "emblem" in _nl_c or "artifact" in _api_c or _cat_c in ("artifact", "radiant"):
                            _tier_c = 3
                        elif _nl_c in comp_bis_low:
                            _tier_c = 2
                        else:
                            _tier_c = 1
                        return (_tier_c, _si_c)
                    for slot_i, iname in sorted(cur_completed, key=_completed_equip_prio, reverse=True):
                        if _try_equip_slot(slot_i, _route_targets_for(iname), iname):
                            slammed_names.append(iname)
                            equipped_one = True
                            break
                        failed_completed_names.add(iname)
                    if not equipped_one:
                        break

                # 3a-2) R&D #217: On-Unit BiS Component Fusion! If main_carry / main_tank / secondary_carry
                # already holds a loose raw component (e.g. Ahri 2* with [JG, Tear, GS] from Slammin'+ or Carousel),
                # fuse a matching bench component directly onto them to complete a BiS/alt 3rd item (e.g. Spear of Shojin)
                # BEFORE 3b consumes that component onto a lower-priority unit!
                _comp_f217 = self.brain.comp_by_id.get(pos_plan["comp_id"], {})
                for _fuse_iter in range(max(0, 3 - len(slammed_names))):
                    _best_fuse = None
                    _best_fuse_sc = -1.0
                    _core_order_f = [(mc_cur, 12.0), (mt_cur, 8.0), (sc_cur, 4.0)]
                    for _u_prio_nm, _u_prio_bon in _core_order_f:
                        if not _u_prio_nm:
                            continue
                        _u_cands_f = [
                            (u_c, xy_c)
                            for _, u_c, xy_c in sorted(board_units_meta, key=lambda x: -x[0])
                            if u_c["en_name"] == _u_prio_nm
                        ]
                        if not _u_cands_f:
                            continue
                        _u_cell_f, _u_xy_f = _u_cands_f[0]
                        _u_its_f = _live_unit_items(_u_cell_f)
                        _u_raws_f = [
                            str(it_r) for it_r in _u_its_f
                            if any(ck in str(it_r).lower() for ck in BASE_COMP_KWS)
                        ]
                        if not _u_raws_f:
                            continue
                        _ub_f = self.brain.get_unit_bis(en_name=_u_prio_nm) or {}
                        _bis_f = [str(x).strip().lower() for x in (_ub_f.get("bis_items") or [])]
                        _alt_f = [str(x).strip().lower() for x in (_ub_f.get("alt_items") or [])]
                        _urole_f = str((self.brain.resolve_champion(en_name=_u_prio_nm) or {}).get("role") or "")
                        for _si_f, _bnm_f in enumerate(self.held_items[: len(self.item_slots)]):
                            _bnm_low_f = _bnm_f.lower()
                            if any(kw in _bnm_low_f for kw in SKIP_ITEM_KWS):
                                continue
                            if not any(ck in _bnm_low_f for ck in BASE_COMP_KWS):
                                continue
                            _fused_rec = self.brain.lookup_item_recipe(_u_raws_f[0], _bnm_f)
                            if not (_fused_rec and _fused_rec.get("en_name")):
                                continue
                            _fen_f = str(_fused_rec["en_name"])
                            _fen_low_f = _fen_f.lower()
                            if not self.brain.can_unit_accept_item(_u_prio_nm, _u_its_f, _bnm_f):
                                continue
                            # Role-mismatch guard (never fuse pure AD onto Magic carry or pure AP onto Attack carry)
                            if (any(k in _fen_low_f for k in PURE_AP_ITEM_KWS) and "Attack" in _urole_f) or (
                                any(k in _fen_low_f for k in PURE_AD_ITEM_KWS) and "Magic" in _urole_f
                            ):
                                continue
                            _fsc = -1.0
                            if _fen_low_f in _bis_f:
                                _fsc = 100.0 - _bis_f.index(_fen_low_f) * 4.0 + _u_prio_bon
                            elif _fen_low_f in _alt_f and (not pandora_hold or stage_num >= 4):
                                _fsc = 82.0 - _alt_f.index(_fen_low_f) * 3.0 + _u_prio_bon
                            elif _fen_low_f in comp_bis_low and not pandora_hold:
                                _fsc = 74.0 + _u_prio_bon
                            if _fsc > _best_fuse_sc:
                                _best_fuse_sc = _fsc
                                _best_fuse = (_si_f, _bnm_f, _fen_f, _u_cell_f, _u_xy_f)
                    if _best_fuse is None:
                        break
                    _si_f, _bnm_f, _fen_f, _u_cell_f, _u_xy_f = _best_fuse
                    if _try_equip_slot(_si_f, [(_u_cell_f, _u_xy_f)], _bnm_f):
                        slammed_names.append(_fen_f)
                    else:
                        break

                # 3b) BiS Component / Emblem / Tactician Recipe Crafting SECOND (`brain.recommend_item_craft`)
                # Loop up to 3 crafts per round so multiple ready BiS items (e.g. Blue Buff + Hextech Gunblade under Pandora's Items II) are ALL crafted before round start!
                for _craft_iter in range(max(0, 3 - len(slammed_names))):
                    live_items = list(self.held_items)
                    live_board_for_craft = [
                        self.board_grid[rr][cc]
                        for rr in range(4)
                        for cc in range(7)
                        if self.board_grid[rr][cc] is not None and not self.board_grid[rr][cc].get("immovable")
                    ]
                    craft_state = dict(brain_state, comp_id=pos_plan["comp_id"], board_units=live_board_for_craft)
                    craft_rec = (self.brain.recommend_item_craft(live_items, craft_state) or {}).get("recommended_craft")
                    if not (craft_rec and craft_rec.get("score", 0) >= 45.0 and len(craft_rec.get("components") or []) == 2):
                        break
                    prev_slammed_cnt = len(slammed_names)
                    c1_name, c2_name = craft_rec["components"][0], craft_rec["components"][1]
                    craft_en = str(craft_rec.get("item_en_name") or "")
                    role_tag = str(craft_rec.get("role_tag") or "")
                    tgt_uname = str(craft_rec.get("target_unit") or "")
                    # R&D #172: Also bypass generic `specific_tgts` when actively unlocking Ashe (2 items on Beach Pop)
                    # or Jinx (3 items on Ionic Spark/Hitmaker) so crafted items stack on the unlock holder (e.g. Taric, not Annie)!
                    if "emblem" in craft_en.lower() or "thief" in craft_en.lower() or _ashe_need_unlock or _jinx_need_unlock:
                        craft_targets = _route_targets_for(craft_en)
                    else:
                        # R&D #197: Don't force a pure AP craft onto an Attack-role unit (e.g. Rabadon -> Graves over Evelynn 2*)
                        # or a pure AD craft onto a Magic-role unit via `specific_tgts`!
                        _tgt_role_c = str((self.brain.resolve_champion(en_name=tgt_uname) or {}).get("role") or "")
                        _craft_low_c = craft_en.lower()
                        _tgt_role_mismatch = (
                            (any(k in _craft_low_c for k in PURE_AP_ITEM_KWS) and "Attack" in _tgt_role_c)
                            or (any(k in _craft_low_c for k in PURE_AD_ITEM_KWS) and "Magic" in _tgt_role_c)
                        )
                        specific_tgts = [] if _tgt_role_mismatch else [
                            (u_cell, xy)
                            for _, u_cell, xy in sorted(board_units_meta, key=lambda x: -x[0])
                            if u_cell["en_name"] == tgt_uname and len(_live_unit_items(u_cell)) < 3
                        ]
                        base_tgts = _route_targets_for(craft_en) if craft_en else ((tank_targets + carry_targets) if role_tag == "tank" else (carry_targets + tank_targets))
                        craft_targets = specific_tgts + [t for t in base_tgts if t not in specific_tgts]
                    combined_on_bench = False
                    if self._rpc_ready() and self.rpc is not None:
                        # Combine component pair directly on item bench first via Server_CombineItems so they NEVER split across 2 units or mis-fuse with an open component on a unit!
                        c1_low, c2_low = c1_name.lower(), c2_name.lower()
                        a1 = next(
                            (
                                ia.get("actor")
                                for ia in self.item_actors_live
                                if ia.get("actor") and (c1_low in str(ia.get("name") or "").lower() or c1_low in str(ia.get("raw_name") or "").lower())
                            ),
                            None,
                        )
                        a2 = next(
                            (
                                ia.get("actor")
                                for ia in self.item_actors_live
                                if ia.get("actor") and ia.get("actor") != a1 and (c2_low in str(ia.get("name") or "").lower() or c2_low in str(ia.get("raw_name") or "").lower())
                            ),
                            None,
                        )
                        if a1 and a2 and self.rpc.combine_items(a1, a2):
                            time.sleep(0.24)
                            if self.mem_reader is not None:
                                st_cb = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                                if st_cb:
                                    self.held_items = [str(x) for x in (st_cb.get("items") or []) if x]
                                    self.item_actors_live = list(st_cb.get("item_actors") or [])
                            cb_slot = next(
                                (
                                    i for i, nm in enumerate(self.held_items[: len(self.item_slots)])
                                    if craft_en.lower() == nm.lower() or (craft_en and craft_en.lower() in nm.lower())
                                ),
                                None,
                            )
                            if cb_slot is not None:
                                combined_on_bench = True
                                if any("crafted crafting" in a.lower() for a in self.held_augments):
                                    self.free_rerolls_est += 2
                                if "tactician" in craft_en.lower():
                                    slammed_names.append(craft_en)
                                elif _try_equip_slot(cb_slot, craft_targets, craft_en):
                                    slammed_names.append(craft_en)
                    if not combined_on_bench:
                        clean_single_tgts = [
                            (u_t, xy_t)
                            for u_t, xy_t in craft_targets
                            if u_t is None or (
                                len(_live_unit_items(u_t)) < (1 if "thief" in craft_en.lower() else 3)
                                and not any(any(ck in str(it_e).lower() for ck in BASE_COMP_KWS) for it_e in _live_unit_items(u_t))
                                and self.brain.can_unit_accept_item(u_t["en_name"], _live_unit_items(u_t), craft_en)
                            )
                        ]
                        locked_tgt = [clean_single_tgts[0]] if clean_single_tgts else (craft_targets[:1] if "thief" in craft_en.lower() else craft_targets)
                        crafted_parts = 0
                        for req_comp in (c1_name, c2_name):
                            req_low = req_comp.lower()
                            idx_match = next(
                                (i for i, nm in enumerate(self.held_items[: len(self.item_slots)]) if req_low in nm.lower() or nm.lower() in req_low),
                                None,
                            )
                            if idx_match is not None and _try_equip_slot(idx_match, locked_tgt, req_comp):
                                crafted_parts += 1
                        if crafted_parts > 0:
                            slammed_names.append(craft_en if crafted_parts == 2 else c1_name)
                            if crafted_parts == 2 and any("crafted crafting" in a.lower() for a in self.held_augments):
                                self.free_rerolls_est += 2
                    if len(slammed_names) <= prev_slammed_cnt:
                        break

                # 3c) Remaining solo components THIRD — hold raw components through Stage 4-5 (Carousels & Raptors/Dragon drop pairing items!)
                # unless Slammin' is active, Stage 6+ endgame, or last-breath emergency HP (<= 16 in Stage 2-4, <= 26 in Stage 5); never brick a core unit's 3rd slot!
                solo_emerg_hp = 16 if stage_num <= 4 else 26
                if not pandora_hold and (slammin_active or stage_num >= 6 or (self.hp is not None and self.hp <= solo_emerg_hp)):
                    for _step in range(max(0, 3 - len(slammed_names))):
                        cur_solo = [
                            (i, nm)
                            for i, nm in enumerate(self.held_items[: len(self.item_slots)])
                            if not any(kw in nm.lower() for kw in SKIP_ITEM_KWS)
                        ]
                        if not cur_solo:
                            break
                        slot_i, iname = cur_solo[-1]
                        solo_tgts = _route_targets_for(iname)
                        if not (self.hp is not None and self.hp <= 18):
                            # Don't brick main_carry / secondary_carry / main_tank's 3rd item slot with a lone raw component
                            # (unless they already carry a raw component so dropping this component fuses & finishes the item!)
                            non_core3 = [
                                (u, xy) for (u, xy) in solo_tgts
                                if not (
                                    u
                                    and u.get("en_name") in (mc_cur, sc_cur, mt_cur)
                                    and len(_live_unit_items(u)) >= 2
                                    and not any(any(ck in str(it_r).lower() for ck in BASE_COMP_KWS) for it_r in _live_unit_items(u))
                                )
                            ]
                            if non_core3:
                                solo_tgts = non_core3
                        if _try_equip_slot(slot_i, solo_tgts, iname):
                            slammed_names.append(iname)
                        else:
                            break

                self.items_slammed_this_round = True
                if slammed_names:
                    actions.append(f"slam[{','.join(slammed_names[:3])}]")
            else:
                if len(self.item_slots) >= 2:
                    _try_equip_slot(0, carry_targets)
                    time.sleep(0.15)
                    _try_equip_slot(1, tank_targets)
                    time.sleep(0.15)
                self.items_slammed_this_round = True
                actions.append("slam_items_fallback")

        # 4) Enemy Scouting & Counter-Positioning:
        #    - Early/mid-round baseline positioning (safe against disconnects/lag)
        #    - R&D #165 Pass 1 (`timer 4..8s`, Stage 3+ PvP): re-scout after late-rolling opponents finish!
        #    - R&D #165 Pass 2 (`timer 2..3s`, Top 3 / 1v1): final last-second corner-swap counter (<0.4s via RPC)!
        scout_report: Optional[Dict[str, Any]] = None
        is_mem_scout = self._last_source == "memory"
        is_pvp_round_sc = (stage_num >= 2 and round_num not in (4, 7))
        # R&D #175: Skip late rescouts & unnecessary corner swaps when all remaining possible-next opponents are clearly weaker than our board!
        skip_weak_late = bool(
            self.enemy_scout_summary.get("last_scout_stage") == stage_str
            and self.enemy_scout_summary.get("weak_next_pool")
            and (self.alive_count is None or self.alive_count > 2)
            and (self.hp is None or self.hp > 20)
        )
        want_late_rescout_p1 = (
            is_mem_scout
            and is_pvp_round_sc
            and not skip_weak_late
            and stage_num >= 3
            and self.scouted_this_round
            and not self._late_scouted_this_round
            and self.timer is not None
            and 4 <= self.timer <= 8
        )
        want_final_rescout_p2 = (
            is_mem_scout
            and is_pvp_round_sc
            and not skip_weak_late
            and self.scouted_this_round
            and not self._final_scouted_this_round
            and self.alive_count is not None
            and self.alive_count <= 3
            and self.timer is not None
            and 2 <= self.timer <= 3
        )
        want_late_rescout = want_late_rescout_p1 or want_final_rescout_p2
        should_scout = (
            stage_num >= 2
            and self._in_planning_phase()
            and (
                want_late_rescout
                or (
                    not self.scouted_this_round
                    and (
                        is_mem_scout
                        or (
                            (stage_str in SCOUT_ROUNDS or (self.enemy_scout_summary.get("last_scout_stage") is None and stage_num >= 2 and round_num >= 3))
                            and (self.timer is None or self.timer >= 10)
                        )
                    )
                )
            )
        )
        if should_scout:
            scout_report = self._scout_top_enemies(stage_str)
            self.scouted_this_round = True
            if want_late_rescout_p1:
                self._late_scouted_this_round = True
            if want_final_rescout_p2:
                self._final_scouted_this_round = True
            if scout_report:
                self.enemy_scout_summary = scout_report
                _msrc = scout_report.get("matchup_source")
                _np_cnt = len(scout_report.get("possible_opponents") or [])
                is_weak_pool_now = bool(scout_report.get("weak_next_pool")) and (self.alive_count is None or self.alive_count > 2)
                if is_weak_pool_now:
                    actions.append(
                        f"scout_skip_weak[{_msrc or _np_cnt},my={float(scout_report.get('my_threat') or 0):.0f}>top={float(scout_report.get('top_pool_threat') or 0):.0f}]"
                    )
                elif _msrc and _np_cnt > 0:
                    _mrk = scout_report.get("my_rank")
                    _trk = scout_report.get("focus_opponent_rank")
                    _rk_tag = f",r{_mrk}->#{_trk}" if (_mrk and _trk) else ""
                    actions.append(f"scout_{scout_report['enemy_side']}_{_np_cnt}next[{_msrc}{_rk_tag}]/{len(scout_report['players'])}p")
                else:
                    actions.append(f"scout_{scout_report['enemy_side']}_{len(scout_report['players'])}p")
                # Re-plan positioning with fresh enemy_scout and execute corner swap if recommended!
                brain_state["enemy_scout"] = scout_report
                brain_state["current_carry_side"] = self.current_carry_side
                new_pos = self.brain.plan_positioning(brain_state)
                if is_weak_pool_now:
                    # Keep optimal default formation intact when only weak opponents remain in our possible-next pool!
                    new_pos["should_swap_corners"] = False
                # R&D #133: 1v1 Adaptive Flip-on-Loss — if we just LOST a 1v1 PvP round standing on the same side,
                # force-flip carry + main tank to the opposite side instead of losing 3x in a row to identical aggro!
                if (
                    self.alive_count == 2
                    and stage_num >= 5
                    and round_num not in (4, 7)
                    and not want_late_rescout
                ):
                    if self._last_1v1_hp is not None and self.hp is not None:
                        if self.hp < self._last_1v1_hp:
                            self._1v1_forced_flip_side = "left" if (self.current_carry_side or "right") == "right" else "right"
                            actions.append(f"1v1_adapt_flip_{self._1v1_forced_flip_side}")
                        else:
                            self._1v1_forced_flip_side = self.current_carry_side or "right"
                    self._last_1v1_hp = self.hp
                if self.alive_count == 2 and self._1v1_forced_flip_side in ("left", "right"):
                    new_pos["carry_side"] = self._1v1_forced_flip_side
                    if str(self.current_carry_side or "right") != self._1v1_forced_flip_side:
                        new_pos["should_swap_corners"] = True
                        if not new_pos.get("swap_swipe"):
                            src_c_fb = 6 if (self.current_carry_side or "right") == "right" else 0
                            dst_c_fb = 0 if src_c_fb == 6 else 6
                            new_pos["swap_swipe"] = {
                                "from": self._board_rc_xy(0, src_c_fb),
                                "to": self._board_rc_xy(0, dst_c_fb),
                            }
                if new_pos.get("should_swap_corners") and new_pos.get("swap_swipe"):
                    sw = new_pos["swap_swipe"]
                    new_side_sw = str(new_pos.get("carry_side") or ("left" if self.current_carry_side == "right" else "right"))
                    comp_sw = self.brain.comp_by_id.get(self.current_comp or "") or {}
                    mc_sw_name = (comp_sw.get("main_carry") or {}).get("en_name")
                    mt_sw_name = (comp_sw.get("main_tank") or {}).get("en_name")

                    def _find_board_unit(target_en: Optional[str]) -> Optional[Tuple[int, int, Dict[str, Any]]]:
                        if not target_en:
                            return None
                        best_u = None
                        for rr in range(4):
                            for cc in range(7):
                                u_c = self.board_grid[rr][cc]
                                if u_c and u_c.get("en_name") == target_en:
                                    if best_u is None or int(u_c.get("stars") or 1) > int(best_u[2].get("stars") or 1):
                                        best_u = (rr, cc, u_c)
                        return best_u

                    def _mirror_unit_if_needed(u_pos: Optional[Tuple[int, int, Dict[str, Any]]], want_side: str) -> bool:
                        if not u_pos:
                            return False
                        rr, cc, u_obj = u_pos
                        if cc == 3:
                            return False
                        wrong_side = (want_side == "right" and cc < 3) or (want_side == "left" and cc > 3)
                        if not wrong_side:
                            return False
                        dst_c = 6 - cc
                        dst_u = self.board_grid[rr][dst_c]
                        src_xy_m = self._board_rc_xy(rr, cc)
                        dst_xy_m = self._board_rc_xy(rr, dst_c)
                        if self._move_unit_op(u_obj, src_xy_m, "board", rr * 7 + dst_c, dst_xy_m, ms=220, dst_unit=dst_u):
                            self.board_grid[rr][cc], self.board_grid[rr][dst_c] = dst_u, u_obj
                            if u_obj:
                                u_obj["row"], u_obj["col"], u_obj["slot"] = rr, dst_c, rr * 7 + dst_c
                            if dst_u:
                                dst_u["row"], dst_u["col"], dst_u["slot"] = rr, cc, rr * 7 + cc
                            return True
                        return False

                    # Mirror actual Main Carry (whether corner ranged or offset melee/MetaTFT hex) + fallback to corner unit
                    mc_found = _find_board_unit(mc_sw_name)
                    moved_any = _mirror_unit_if_needed(mc_found, new_side_sw)
                    if not moved_any:
                        src_col = 6 if self.current_carry_side == "right" else 0
                        dst_col = 0 if self.current_carry_side == "right" else 6
                        corner_u = self.board_grid[0][src_col]
                        if corner_u is not None:
                            dst_u0 = self.board_grid[0][dst_col]
                            dst_xy = self._board_rc_xy(0, dst_col)
                            if self._move_unit_op(corner_u, sw["from"], "board", dst_col, dst_xy, ms=220, dst_unit=dst_u0):
                                self.board_grid[0][src_col], self.board_grid[0][dst_col] = dst_u0, corner_u
                                moved_any = True
                    # R&D #267: Whenever carry swaps corners, ALWAYS mirror effective main tank (main_tank OR strongest itemized frontline tank)
                    # onto the same side as carry (not only Top-3!) so our carry is never left unshielded on the opposite flank!
                    mt_found = _find_board_unit(mt_sw_name)
                    if mt_found is None:
                        _best_et = None
                        for _rr_et in (3, 2):
                            for _cc_et in range(7):
                                _u_et = self.board_grid[_rr_et][_cc_et]
                                if _u_et and not _u_et.get("immovable") and _u_et.get("role_group") == "front" and _u_et.get("en_name") != mc_sw_name:
                                    _r_et = str((self.brain.resolve_champion(en_name=_u_et.get("en_name")) or {}).get("role") or "")
                                    if "Assassin" in _r_et:
                                        continue
                                    _sc_et = len(_u_et.get("items") or []) * 30 + int(_u_et.get("stars") or 1) * 12
                                    if _best_et is None or _sc_et > _best_et[0]:
                                        _best_et = (_sc_et, (_rr_et, _cc_et, _u_et))
                        if _best_et is not None:
                            mt_found = _best_et[1]
                    if mt_found and (not mc_found or (mt_found[0], mt_found[1]) != (mc_found[0], mc_found[1])):
                        if _mirror_unit_if_needed(mt_found, new_side_sw):
                            actions.append(f"mirror_tank_{new_side_sw}")
                    if moved_any:
                        time.sleep(0.15)
                        self.current_carry_side = new_side_sw
                        pos_log["carry_side"] = self.current_carry_side
                        pos_log["swapped"] = True
                        actions.append(f"swap_carry_{self.current_carry_side}")

                # R&D #266: Align Zephyr (true 180-deg mirror (er, ec)) & Shroud (col 6-ec) AFTER live Enemy Scouting!
                # Runs on BOTH initial round scout AND late 2-8s rescouts so Zephyr/Shroud target THIS round's live hexes!
                if self._mem_units_synced and self._in_planning_phase() and isinstance(scout_report, dict) and (scout_report.get("players") or []):
                    comp_zs = self.brain.comp_by_id.get(self.current_comp or "") or {}
                    mc_zs = str((comp_zs.get("main_carry") or {}).get("en_name") or "")
                    sc_zs = str((comp_zs.get("secondary_carry") or {}).get("en_name") or "")
                    es_players_zs = scout_report.get("players") or []
                    focus_nm_zs = str(scout_report.get("focus_opponent") or scout_report.get("top_threat_opponent") or "")
                    tgt_pl_zs = next(
                        (p_z for p_z in es_players_zs if str(p_z.get("name") or "") == focus_nm_zs and (p_z.get("units") or [])),
                        next((p_z for p_z in es_players_zs if p_z.get("possible_next_match") and (p_z.get("units") or [])), None),
                    )
                    if tgt_pl_zs is not None:
                        e_units_zs = [
                            u_z for u_z in (tgt_pl_zs.get("units") or [])
                            if isinstance(u_z, dict) and 0 <= int(u_z.get("row", -1)) < 4 and 0 <= int(u_z.get("col", -1)) < 7
                        ]
                        if e_units_zs:
                            z_holder: Optional[Tuple[int, int, Dict[str, Any]]] = None
                            for rr_z in range(4):
                                for cc_z in range(7):
                                    uz = self.board_grid[rr_z][cc_z]
                                    if (
                                        uz is not None
                                        and not uz.get("immovable")
                                        and uz["en_name"] not in (mc_zs, sc_zs)
                                        and any("zephyr" in str(it_z).lower() for it_z in (uz.get("items") or []))
                                    ):
                                        z_holder = (rr_z, cc_z, uz)
                                        break
                                if z_holder is not None:
                                    break
                            if z_holder is not None:
                                best_eu_z = max(
                                    e_units_zs,
                                    key=lambda eu: (
                                        int(eu.get("cost") or 1) * int(eu.get("stars") or 1) * 3.0
                                        + len(eu.get("items") or []) * 5.0
                                        + (float(eu.get("max_hp") or 0.0) / 800.0)
                                    ),
                                )
                                mr_z = max(0, min(3, int(best_eu_z["row"])))
                                mc_z = max(0, min(6, int(best_eu_z["col"])))
                                zr, zc, zu = z_holder
                                if (zr, zc) != (mr_z, mc_z):
                                    occ_z = self.board_grid[mr_z][mc_z]
                                    if occ_z is None or (not occ_z.get("immovable") and occ_z["en_name"] not in (mc_zs, sc_zs)):
                                        x1, y1 = self._board_rc_xy(zr, zc)
                                        x2, y2 = self._board_rc_xy(mr_z, mc_z)
                                        if self._move_unit_op(zu, [x1, y1], "board", mr_z * 7 + mc_z, [x2, y2], ms=220, dst_unit=occ_z):
                                            time.sleep(0.12)
                                            self.board_grid[zr][zc] = occ_z
                                            self.board_grid[mr_z][mc_z] = zu
                                            pos_log["deployed"].append({"zephyr_snipe": zu["en_name"], "target": best_eu_z.get("en_name"), "to": [mr_z, mc_z]})
                                            actions.append(f"zephyr_snipe[{zu['en_name']}->{best_eu_z.get('en_name')}]")
                            sh_holder: Optional[Tuple[int, int, Dict[str, Any]]] = None
                            for rr_s in range(4):
                                for cc_s in range(7):
                                    us = self.board_grid[rr_s][cc_s]
                                    if (
                                        us is not None
                                        and not us.get("immovable")
                                        and us["en_name"] not in (mc_zs, sc_zs)
                                        and any("shroud" in str(it_s).lower() for it_s in (us.get("items") or []))
                                    ):
                                        sh_holder = (rr_s, cc_s, us)
                                        break
                                if sh_holder is not None:
                                    break
                            if sh_holder is not None:
                                col_w_s = [0.0] * 7
                                for eu in e_units_zs:
                                    ec_i = int(eu["col"])
                                    col_w_s[ec_i] += 1.0 + len(eu.get("items") or []) * 0.8 + (1.2 if float(eu.get("max_mana") or 0.0) >= 40.0 else 0.0)
                                best_ec = int(max(range(7), key=lambda c_i: col_w_s[c_i]))
                                mirror_col_s = 6 - best_ec
                                sr_s, sc_s, su_s = sh_holder
                                if sc_s != mirror_col_s:
                                    dst_r_s = sr_s if self.board_grid[sr_s][mirror_col_s] is None else (3 if su_s.get("role_group") == "front" else 0)
                                    occ_s = self.board_grid[dst_r_s][mirror_col_s]
                                    if occ_s is None or (not occ_s.get("immovable") and occ_s["en_name"] not in (mc_zs, sc_zs)):
                                        x1, y1 = self._board_rc_xy(sr_s, sc_s)
                                        x2, y2 = self._board_rc_xy(dst_r_s, mirror_col_s)
                                        if self._move_unit_op(su_s, [x1, y1], "board", dst_r_s * 7 + mirror_col_s, [x2, y2], ms=220, dst_unit=occ_s):
                                            time.sleep(0.12)
                                            self.board_grid[sr_s][sc_s] = occ_s
                                            self.board_grid[dst_r_s][mirror_col_s] = su_s
                                            pos_log["deployed"].append({"shroud_align": su_s["en_name"], "col": mirror_col_s})
                                            actions.append(f"shroud_align[{su_s['en_name']}:c{mirror_col_s}]")

        self.maintained_this_round = True

        # In OCR mode reopen shop to read cards; in memory mode keep shop CLOSED cleanly!
        if self._last_source != "memory":
            self._set_shop_open(True)

        return pos_log, scout_report

    def _resolve_possible_next_opponents(
        self,
        stage_str: str,
        alive_enemies: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        R&D #162: Identify the exact set of opponents we can face next round by fusing:
          1. Riot UE5 Crossed-Swords flag (`combat_status == 4`, `ETFTPlayerCombatStatus::PossibleNextMatch`)
          2. Official TFT Matchmaking No-Repeat Rule (resets on any player death; otherwise excludes the last
             `max(0, alive_total - 4)` opponents for `alive_total >= 5`, or last `1` for `alive_total in (3, 4)`).
        Also automatically deduces who we just fought whenever a player drops out of `PossibleNextMatch` (`4 -> 0`)!
        """
        if not alive_enemies:
            return [], "none"

        s_num_m, r_num_m = parse_stage(stage_str, self.level)
        is_pve_or_caro = (r_num_m in (4, 7)) or (s_num_m <= 1)
        alive_names = {str(r.get("name") or "") for r in alive_enemies if r.get("name")}

        # Official TFT rule: ANY player elimination resets the matchmaking no-repeat queue!
        if self._matchup_last_alive_set and (
            len(alive_names) < len(self._matchup_last_alive_set)
            or bool(self._matchup_last_alive_set - alive_names)
        ):
            self._matchup_recent_opponents.clear()
            self._matchup_prev_possible.clear()
        self._matchup_last_alive_set = set(alive_names)

        # Read Riot UE5 Crossed-Swords flag (ETFTPlayerCombatStatus::PossibleNextMatch == 4)
        sword_enemies = [
            r for r in alive_enemies
            if bool(r.get("possible_next_match")) or int(r.get("combat_status", 0) or 0) == 4
        ]
        sword_names = {str(r.get("name") or "") for r in sword_enemies if r.get("name")}

        # Deduce the exact opponent we just fought on each new PvP planning stage
        if not is_pve_or_caro and sword_names and stage_str != self._matchup_last_stage:
            just_fought: Optional[str] = None
            if self._matchup_prev_possible:
                dropped = (self._matchup_prev_possible & alive_names) - sword_names
                if len(dropped) == 1:
                    just_fought = next(iter(dropped))
            elif len(alive_names - sword_names) == 1:
                # First round after 2-1 (or after elimination reset): 1 opponent excluded -> that's who we just fought!
                just_fought = next(iter(alive_names - sword_names))
            if just_fought:
                if not self._matchup_recent_opponents or self._matchup_recent_opponents[-1] != just_fought:
                    self._matchup_recent_opponents.append(just_fought)
                    if len(self._matchup_recent_opponents) > 7:
                        self._matchup_recent_opponents = self._matchup_recent_opponents[-7:]
            self._matchup_prev_possible = set(sword_names)
            self._matchup_last_stage = stage_str

        # 1) 1v1 Finals -> exact single opponent!
        if len(alive_enemies) == 1:
            return list(alive_enemies), "1v1"

        # 2) Ground-Truth Riot Server Crossed-Swords pool (`combat_status == 4`)
        if sword_enemies:
            return sword_enemies, f"swords_{len(sword_enemies)}"

        # 3) Official TFT No-Repeat Rule fallback (e.g., early planning tick while cstatus is still 1/2/3)
        alive_total = len(alive_enemies) + 1
        if alive_total >= 5:
            excl_k = max(1, alive_total - 4)  # 8->4, 7->3, 6->2, 5->1
        elif alive_total in (3, 4):
            excl_k = 1
        else:
            excl_k = 0
        if excl_k > 0 and self._matchup_recent_opponents:
            blocked = set(self._matchup_recent_opponents[-excl_k:])
            filtered = [r for r in alive_enemies if str(r.get("name") or "") not in blocked]
            if filtered:
                return filtered, f"norepeat_{len(filtered)}"

        # 4) Fallback before first PvP exclusion (e.g., Stage 2-1): top 4 healthiest enemies
        return alive_enemies[:4], "top4"

    def _scout_top_enemies(self, stage_str: str) -> Optional[Dict[str, Any]]:
        """Read all alive opponents directly from UE5 RAM, narrowing counter-positioning to Crossed-Swords / No-Repeat next opponents!"""
        if self._last_source == "memory" and self.last_scoreboard:
            ram_players: List[Dict[str, Any]] = []
            trait_contest_ram: Counter = Counter()
            unit_contest_ram: Counter = Counter()
            total_left_ram = 0.0
            total_right_ram = 0.0
            danger_cols = [0.0] * 7
            backline_cols = [0.0] * 7
            alive_enemies = [
                r for r in self.last_scoreboard
                if not r.get("is_local")
                and (r.get("hp") is None or int(r.get("hp") or 0) > 0)
                and r.get("board_units")
            ]
            scout_summon_kws = ("idol", "dummy", "golem", "turret", "totem", "clone", "minion", "crab", "demonvision", "oceansong")
            _cost_pow = {1: 1.5, 2: 3.0, 3: 5.0, 4: 8.5, 5: 13.0}
            _star_mult = {1: 1.0, 2: 1.75, 3: 3.1, 4: 4.5}
            _raw_comp_items = {
                "b.f. sword", "recurve bow", "needlessly large rod", "tear of the goddess",
                "chain vest", "negatron cloak", "giant's belt", "sparring gloves",
                "spatula", "frying pan",
            }

            def _unit_threat_val(c_val: int, st_val: int, it_list: Any) -> float:
                base_v = 18.0 if c_val >= 7 else _cost_pow.get(c_val, 1.5)
                s_mult = _star_mult.get(max(1, min(4, int(st_val or 1))), 1.0)
                it_v = 0.0
                for raw_it in (it_list or []):
                    il = str(raw_it or "").strip().lower()
                    if not il or il == "none":
                        continue
                    if il in _raw_comp_items or "component_" in il:
                        it_v += 2.0
                    elif any(k in il for k in ("radiant", "artifact", "mogul", "lightshield", "emblem", "tactician", "zhonya", "deathfire", "sniper's focus", "prowler")):
                        it_v += 7.5
                    else:
                        it_v += 5.5
                return base_v * s_mult + it_v

            def _calc_enemy_threat(r_obj: Dict[str, Any]) -> float:
                """R&D #185: Real board-strength threat score (level + unit cost*star + equipped items + streak + HP)."""
                lv_e = int(r_obj.get("level") or 0)
                hp_e = int(r_obj.get("hp") or 0)
                st_e = abs(int(r_obj.get("streak") or 0))
                cs_e = int(r_obj.get("combat_status") or 0)
                board_val = 0.0
                for bu_t in (r_obj.get("board_units") or []):
                    un_t = bu_t.get("en_name")
                    if not un_t or any(kw in str(un_t).lower() for kw in scout_summon_kws):
                        continue
                    rec_t = self.brain.resolve_champion(en_name=un_t)
                    if rec_t is None:
                        continue
                    c_t = int(rec_t.get("cost") or 1)
                    st_t = int(bu_t.get("stars", 1) or 1)
                    board_val += _unit_threat_val(c_t, st_t, bu_t.get("items"))
                # CachedStreakCount is unsigned magnitude -> use combat_status (1=Won, 2=Lost) when available
                streak_term = (min(st_e, 6) * 4.5) if cs_e == 1 else ((-min(st_e, 5) * 1.5) if cs_e == 2 else 0.0)
                return round(lv_e * 10.0 + board_val + streak_term + hp_e * 0.35, 2)

            threat_by_name: Dict[str, float] = {
                str(r.get("name") or ""): _calc_enemy_threat(r)
                for r in alive_enemies
                if r.get("name")
            }
            alive_enemies.sort(key=lambda r: -threat_by_name.get(str(r.get("name") or ""), float(r.get("hp") or 0)))
            next_pool, pool_src = self._resolve_possible_next_opponents(stage_str, alive_enemies)
            next_pool_sorted = sorted(
                next_pool,
                key=lambda r: -threat_by_name.get(str(r.get("name") or ""), float(r.get("hp") or 0)),
            )
            next_pool_names = {str(r.get("name") or "") for r in next_pool_sorted if r.get("name")}
            top_pool_name = str(next_pool_sorted[0].get("name") or "") if next_pool_sorted else ""
            sec_pool_name = str(next_pool_sorted[1].get("name") or "") if len(next_pool_sorted) > 1 else ""
            top_pool_threat = threat_by_name.get(top_pool_name, 0.0)
            sec_pool_threat = threat_by_name.get(sec_pool_name, 0.0)
            top_pool_hp = int((next_pool_sorted[0].get("hp") or 0)) if next_pool_sorted else 0

            # R&D #175: Compute our own symmetric board-strength threat (level + board value + HP, no asymmetric streak bias
            # since `combat_status==4` masks opponent win/loss sign during planning) so we skip unnecessary counter-swaps
            # whenever strong lobby threats were already fought and only clearly weaker opponents remain in next_pool!
            my_lv_t = int(self.level or 0)
            my_hp_t = int(self.hp or 0)
            my_board_val = 0.0
            for _mr in range(4):
                for _mc in range(7):
                    _mu = self.board_grid[_mr][_mc]
                    if _mu is None or _mu.get("immovable"):
                        continue
                    _mrec = self.brain.resolve_champion(en_name=_mu.get("en_name"))
                    if _mrec is None:
                        continue
                    _mc_cost = int(_mrec.get("cost") or 1)
                    _mc_stars = int(_mu.get("stars", 1) or 1)
                    my_board_val += _unit_threat_val(_mc_cost, _mc_stars, _mu.get("items"))
            my_threat = round(my_lv_t * 10.0 + my_board_val + my_hp_t * 0.35, 2)

            # R&D #193: Winnable-Rival Scout Priority — focus counter-positioning on opponents 1-2 ranks ABOVE us
            # with realistic high win-probability instead of warping our board around unreachable outliers too far ahead!
            all_strength_ranked = sorted(
                [("__LOCAL__", my_threat)] + [(nm_r, th_r) for nm_r, th_r in threat_by_name.items()],
                key=lambda x: -x[1],
            )
            rank_by_name: Dict[str, int] = {nm_r: (i_r + 1) for i_r, (nm_r, _) in enumerate(all_strength_ranked)}
            my_rank = rank_by_name.get("__LOCAL__", len(all_strength_ranked))
            scout_weight_by_name: Dict[str, float] = {}
            if len(next_pool_sorted) == 1:
                scout_weight_by_name[top_pool_name] = 2.5
            elif len(alive_enemies) <= 2:
                # Top-3 / 1v1 endgame: every remaining opponent is a direct podium rival
                for idx_np, r_np in enumerate(next_pool_sorted):
                    nm_np = str(r_np.get("name") or "")
                    th_np = threat_by_name.get(nm_np, 0.0)
                    rel_np = (th_np - my_threat) / max(my_threat, 60.0)
                    scout_weight_by_name[nm_np] = 2.1 if (idx_np == 0 and rel_np <= 0.45) else (1.7 if rel_np <= 0.45 else 1.2)
            else:
                for r_np in next_pool_sorted:
                    nm_np = str(r_np.get("name") or "")
                    th_np = threat_by_name.get(nm_np, 0.0)
                    hp_np = int(r_np.get("hp") or 0)
                    opp_rk = rank_by_name.get(nm_np, my_rank)
                    ranks_above = my_rank - opp_rk  # >0 means opponent is ranked above us
                    rel_gap = (th_np - my_threat) / max(my_threat, 60.0)
                    if my_rank == 1:
                        # Defending #1: prioritize #2 and #3 threats closely chasing us
                        if opp_rk == 2 and rel_gap >= -0.25:
                            w_np = 2.2
                        elif opp_rk == 3 and rel_gap >= -0.22:
                            w_np = 1.5
                        else:
                            w_np = 0.50
                    elif 1 <= ranks_above <= 2:
                        # Prime target: 1-2 ranks above us! Full priority when winnable, downweight only if huge highroll outlier
                        if rel_gap <= 0.38:
                            w_np = 2.4 if ranks_above == 1 else 2.15
                        elif rel_gap <= 0.48:
                            w_np = 1.25
                        else:
                            w_np = 0.45
                    elif ranks_above >= 3 or rel_gap > 0.45:
                        # Too far ahead (unreachable outlier): do NOT warp positioning around them!
                        w_np = 0.40
                    elif ranks_above == -1 and rel_gap >= -0.18:
                        # Neck-and-neck rival right below us (high-value swing match!)
                        w_np = 1.55
                    else:
                        # Clearly weaker opponent: low counter priority
                        w_np = 0.35 if (hp_np <= 10 and th_np < my_threat - 15.0) else 0.48
                    scout_weight_by_name[nm_np] = w_np
                # Fallback if every opponent in next_pool is an unreachable outlier (> my_threat, all low weight):
                # target the CLOSEST (most beatable) rival in next_pool rather than the strongest unreachable one!
                if next_pool_sorted and all(w_v <= 0.55 for w_v in scout_weight_by_name.values()):
                    above_cands = [
                        (threat_by_name.get(str(r_np.get("name") or ""), 0.0) - my_threat, str(r_np.get("name") or ""))
                        for r_np in next_pool_sorted
                        if threat_by_name.get(str(r_np.get("name") or ""), 0.0) >= my_threat - 10.0
                    ]
                    if above_cands:
                        above_cands.sort(key=lambda x: x[0])
                        scout_weight_by_name[above_cands[0][1]] = 1.85

            primary_scout_target = top_pool_name
            if next_pool_sorted:
                primary_scout_target = max(
                    (str(r_np.get("name") or "") for r_np in next_pool_sorted),
                    key=lambda nm_k: (
                        scout_weight_by_name.get(nm_k, 0.5),
                        -abs(threat_by_name.get(nm_k, 0.0) - (my_threat + 12.0)),
                    ),
                )

            lobby_boss_name = str(alive_enemies[0].get("name") or "") if alive_enemies else ""
            sc_st_num, _sc_rd_num = parse_stage(stage_str, self.level)
            weak_margin = 36.0 if (top_pool_name and top_pool_name == lobby_boss_name) else 24.0
            # R&D #180/#185: Never skip positioning in Stage 5+ vs a strong (>=165 star+item threat) or exact 1-opponent (swords_1) matchup!
            late_serious_opp = bool(sc_st_num >= 5 and (top_pool_threat >= 165.0 or len(next_pool_sorted) == 1))
            weak_next_pool = bool(
                next_pool_sorted
                and len(alive_enemies) >= 2
                and not late_serious_opp
                and my_threat > 0.0
                and top_pool_threat < my_threat - weak_margin
                and my_hp_t > 20
            )
            focus_target_unit: Optional[str] = None
            focus_target_col: Optional[int] = None
            focus_target_dmg: int = 0
            focus_best_score: float = -1.0

            for idx_e, row in enumerate(alive_enemies):
                l_cnt = 0.0
                r_cnt = 0.0
                p_danger_cols = [0.0] * 7
                p_back_cols = [0.0] * 7
                t_counts: Counter = Counter()
                p_units: List[Dict[str, Any]] = []
                diver_names = {
                    "Kayn", "Viego", "Akali", "Katarina", "Yasuo", "Yone",
                    "Evelynn", "Qiyana", "Pyke", "Smeech", "Lee Sin", "Briar",
                }
                pname_e_pre = str(row.get("name") or "")
                opp_dps_map = self._opp_recap_dps_by_player.get(pname_e_pre) or {}
                for bu in row.get("board_units") or []:
                    col = int(bu.get("col", -1))
                    brow = int(bu.get("row", -1))
                    u_en = bu.get("en_name")
                    if not u_en or self.brain.resolve_champion(en_name=u_en) is None or any(kw in str(u_en).lower() for kw in scout_summon_kws):
                        continue
                    # CRITICAL: Enemy home-board col (0..6) rotates 180 deg in combat -> lands at (6 - col) facing us!
                    if 0 <= col <= 6:
                        combat_col = 6 - col
                        u_rec_sc = self.brain.resolve_champion(en_name=u_en) or {}
                        u_cost_sc = int(u_rec_sc.get("cost") or 1)
                        u_stars_sc = int(bu.get("stars", 1) or 1)
                        u_items_cnt = len(bu.get("items") or [])
                        u_recap_dmg = int(opp_dps_map.get(u_en, 0) or 0)
                        dps_boost = min(5.0, u_recap_dmg / 600.0) if u_recap_dmg > 0 else (u_items_cnt * 0.9 + (u_stars_sc - 1) * 0.7)
                        w_threat = (3.0 if (u_cost_sc >= 7 or u_en == "Baron Nashor") else (2.4 if u_en in diver_names else (2.0 if (brow == 0 and u_cost_sc >= 3) else (1.5 if brow == 0 else 1.0)))) + dps_boost * 0.6
                        p_danger_cols[combat_col] += w_threat
                        if brow <= 1:
                            p_back_cols[combat_col] += (2.5 if u_cost_sc >= 4 else 1.2) + dps_boost
                        if pname_e_pre == primary_scout_target:
                            is_pure_tank = "Tank" in str(u_rec_sc.get("role") or "")
                            cand_focus_sc = (
                                (float(u_recap_dmg) / 100.0 + 10.0)
                                if u_recap_dmg > 0
                                else (u_items_cnt * 4.5 + u_cost_sc * u_stars_sc * 1.4 + (3.0 if brow <= 1 else 0.0) - (5.0 if is_pure_tank else 0.0))
                            )
                            if cand_focus_sc > focus_best_score:
                                focus_best_score = cand_focus_sc
                                focus_target_unit = u_en
                                focus_target_col = combat_col
                                focus_target_dmg = u_recap_dmg
                        if 0 <= combat_col <= 2:
                            l_cnt += w_threat
                        elif 4 <= combat_col <= 6:
                            r_cnt += w_threat
                    for tr in bu.get("traits") or []:
                        t_counts[tr] += 1
                    if u_en:
                        u_rec_p = self.brain.resolve_champion(en_name=u_en) or {}
                        u_cost_p = int(u_rec_p.get("cost") or 1)
                        u_stars_p = int(bu.get("stars", 1) or 1)
                        u_items_p = [str(it_x) for it_x in (bu.get("items") or []) if it_x]
                        unit_contest_ram[u_en] += 1
                        p_units.append(
                            {
                                "en_name": u_en,
                                "cost": u_cost_p,
                                "stars": u_stars_p,
                                "hp": bu.get("hp"),
                                "max_hp": bu.get("max_hp"),
                                "shield": bu.get("shield"),
                                "mana": bu.get("mana"),
                                "max_mana": bu.get("max_mana"),
                                "items": u_items_p,
                                "row": int(bu.get("row", -1)),
                                "col": col,
                                "slot": int(bu.get("slot", -1)),
                            }
                        )
                for tn in t_counts:
                    trait_contest_ram[tn] += 1

                pname_e = str(row.get("name") or "")
                cur_threat = threat_by_name.get(pname_e, 0.0)
                is_possible_next = (pname_e in next_pool_names) if next_pool_names else (idx_e < 4)
                if is_possible_next:
                    boss_mult = float(scout_weight_by_name.get(pname_e, 0.85))
                    total_left_ram += l_cnt * boss_mult
                    total_right_ram += r_cnt * boss_mult
                    for ci in range(7):
                        danger_cols[ci] += p_danger_cols[ci] * boss_mult
                        backline_cols[ci] += p_back_cols[ci] * boss_mult

                side = "left" if l_cnt >= r_cnt else "right"
                e_lv = int(row.get("level", 0) or 0)
                e_streak = int(row.get("streak", 0) or 0)
                e_3s = sum(1 for u_p in p_units if int(u_p.get("stars", 1)) >= 3)
                e_45_2s = sum(1 for u_p in p_units if int(u_p.get("cost", 1)) >= 4 and int(u_p.get("stars", 1)) >= 2)
                e_item_cnt = sum(len(u_p.get("items") or []) for u_p in p_units)
                e_board_pwr = round(
                    sum(
                        int(u_p.get("cost", 1))
                        * (1.0 if int(u_p.get("stars", 1)) == 1 else (2.4 if int(u_p.get("stars", 1)) == 2 else 5.2))
                        * 4.0
                        + len(u_p.get("items") or []) * 6.0
                        for u_p in p_units
                    ),
                    2,
                )
                # Enemy Bench X-Ray (`eloc == 2`): track exact shared-pool copies & 3* hate-draft bench hoarding!
                p_bench_units: List[Dict[str, Any]] = []
                for bcu in row.get("bench_units") or []:
                    bu_en = bcu.get("en_name")
                    if not bu_en or self.brain.resolve_champion(en_name=bu_en) is None or any(kw in str(bu_en).lower() for kw in scout_summon_kws):
                        continue
                    bu_rec = self.brain.resolve_champion(en_name=bu_en) or {}
                    bu_cost = int(bu_rec.get("cost") or 1)
                    bu_stars = int(bcu.get("stars", 1) or 1)
                    unit_contest_ram[bu_en] += (9 if bu_stars >= 3 else (3 if bu_stars == 2 else 1))
                    p_bench_units.append({
                        "en_name": bu_en,
                        "cost": bu_cost,
                        "stars": bu_stars,
                        "slot": int(bcu.get("slot", -1)),
                    })

                ram_players.append(
                    {
                        "name": row.get("name"),
                        "hp": row.get("hp"),
                        "level": e_lv,
                        "streak": e_streak,
                        "board_size": len(p_units),
                        "item_count": e_item_cnt,
                        "num_3star": e_3s,
                        "num_4_5cost_2star": e_45_2s,
                        "board_power": e_board_pwr,
                        "is_lv9_10": (2 if e_lv >= 10 else (1 if e_lv >= 9 else 0)),
                        "threat_score": cur_threat,
                        "combat_status": int(row.get("combat_status", 0) or 0),
                        "possible_next_match": is_possible_next,
                        "enemy_side": side,
                        "left_energy": round(l_cnt, 2),
                        "right_energy": round(r_cnt, 2),
                        "traits": [k for k, _ in t_counts.most_common(6)],
                        "units": p_units,
                        "bench_units": p_bench_units,
                    }
                )
            if ram_players:
                agg_side = "left" if total_left_ram >= total_right_ram else "right"
                # R&D #186: Build Lobby Boss Profile (damage type, healing, heavy tank, & 4-5c hate-draft deny targets)
                boss_profile: Optional[Dict[str, Any]] = None
                if alive_enemies:
                    # R&D #193: Counter-itemization targets the strongest REACHABLE rival (1-2 ranks above us when #1 is an unreachable outlier >45% ahead)
                    b0 = alive_enemies[0]
                    b0_th_chk = threat_by_name.get(str(b0.get("name") or ""), 0.0)
                    if my_rank >= 4 and my_threat > 0 and b0_th_chk > my_threat * 1.45:
                        near_rivals = [
                            r_nr for r_nr in alive_enemies
                            if 1 <= (my_rank - rank_by_name.get(str(r_nr.get("name") or ""), my_rank)) <= 2
                        ]
                        if near_rivals:
                            b0 = near_rivals[0]
                    b0_name = str(b0.get("name") or "")
                    b0_recap = self._opp_recap_profile_by_player.get(b0_name) or {}
                    bm = int(b0_recap.get("dmg_magic") or 0)
                    bp = int(b0_recap.get("dmg_phys") or 0)
                    bh = int(b0_recap.get("healed") or 0)
                    bblk = int(b0_recap.get("blk_total") or 0)
                    if bm + bp >= 1500:
                        b_dmg_type = "magic" if bm >= 0.58 * (bm + bp) else ("physical" if bp >= 0.58 * (bm + bp) else "mixed")
                    else:
                        ap_w, ad_w = 0.0, 0.0
                        for bu_b in (b0.get("board_units") or []):
                            rec_b = self.brain.resolve_champion(en_name=bu_b.get("en_name")) or {}
                            role_b = str(rec_b.get("role") or "")
                            w_b = float(int(rec_b.get("cost") or 1) * int(bu_b.get("stars", 1) or 1) + len(bu_b.get("items") or []) * 2)
                            if "Magic" in role_b and "Tank" not in role_b:
                                ap_w += w_b
                            elif "Attack" in role_b and "Tank" not in role_b:
                                ad_w += w_b
                        b_dmg_type = "magic" if ap_w > ad_w * 1.35 else ("physical" if ad_w > ap_w * 1.35 else "mixed")
                    b_heavy_heal = bool(
                        bh >= 2200
                        or any(
                            any(hk in str(it_b).lower() for hk in ("bloodthirster", "gunblade", "hand of justice", "redemption", "spirit visage"))
                            for bu_b in (b0.get("board_units") or [])
                            for it_b in (bu_b.get("items") or [])
                        )
                    )
                    b_max_unit_hp = max(
                        (float(bu_b.get("max_hp") or 0.0) for bu_b in (b0.get("board_units") or [])),
                        default=0.0,
                    )
                    b_heavy_tank = bool(
                        bblk >= 5000
                        or b_max_unit_hp >= 2700.0
                        or any(
                            (float(bu_b.get("max_hp") or 0.0) + float(bu_b.get("shield") or 0.0)) >= 3100.0
                            or (
                                int(bu_b.get("stars", 1) or 1) >= 2
                                and len(bu_b.get("items") or []) >= 2
                                and "Tank" in str((self.brain.resolve_champion(en_name=bu_b.get("en_name")) or {}).get("role") or "")
                            )
                            for bu_b in (b0.get("board_units") or [])
                        )
                    )
                    deny_targets: Dict[str, Dict[str, Any]] = {}
                    # Combine enemy board + bench copies across ALL alive rivals to catch 4c/5c 3* hoarders early!
                    for b_cand in alive_enemies:
                        bc_nm = str(b_cand.get("name") or "")
                        cp_counts: Counter = Counter()
                        max_star_by_u: Dict[str, int] = {}
                        max_it_by_u: Dict[str, int] = {}
                        for bu_b in list(b_cand.get("board_units") or []) + list(b_cand.get("bench_units") or []):
                            u_en_b = str(bu_b.get("en_name") or "")
                            if not u_en_b:
                                continue
                            st_b = int(bu_b.get("stars", 1) or 1)
                            cp_counts[u_en_b] += (9 if st_b >= 3 else (3 if st_b == 2 else 1))
                            max_star_by_u[u_en_b] = max(max_star_by_u.get(u_en_b, 1), st_b)
                            max_it_by_u[u_en_b] = max(max_it_by_u.get(u_en_b, 0), len(bu_b.get("items") or []))
                        for u_en_b, tot_cp in cp_counts.items():
                            rec_b = self.brain.resolve_champion(en_name=u_en_b)
                            if not rec_b:
                                continue
                            c_b = int(rec_b.get("cost") or 0)
                            st_b = max_star_by_u.get(u_en_b, 1)
                            it_cnt_b = max_it_by_u.get(u_en_b, 0)
                            is_3s_hoard = (c_b >= 4 and tot_cp >= 4)
                            is_top2_carry = (b_cand in alive_enemies[:2]) and ((c_b == 4 and (st_b >= 2 or it_cnt_b >= 2)) or (c_b == 5 and (st_b >= 1 or it_cnt_b >= 1)))
                            if is_3s_hoard or is_top2_carry:
                                prev_d = deny_targets.get(u_en_b)
                                if (prev_d is None and len(deny_targets) < 5) or (prev_d is not None and tot_cp > int(prev_d.get("total_copies", 0))):
                                    deny_targets[u_en_b] = {
                                        "cost": c_b,
                                        "stars": st_b,
                                        "items": it_cnt_b,
                                        "total_copies": tot_cp,
                                        "threat_3star": is_3s_hoard,
                                        "owner": bc_nm,
                                    }
                    boss_profile = {
                        "name": b0_name,
                        "threat": round(threat_by_name.get(b0_name, 0.0), 1),
                        "dmg_type": b_dmg_type,
                        "heavy_heal": b_heavy_heal,
                        "heavy_tank": b_heavy_tank,
                        "max_enemy_hp": round(b_max_unit_hp, 1),
                        "deny_targets": deny_targets,
                    }
                return {
                    "enemy_side": agg_side,
                    "left_energy": round(total_left_ram, 2),
                    "right_energy": round(total_right_ram, 2),
                    "danger_cols": [round(x, 2) for x in danger_cols],
                    "backline_cols": [round(x, 2) for x in backline_cols],
                    "possible_opponents": [str(r.get("name") or "") for r in next_pool_sorted],
                    "top_threat_opponent": top_pool_name,
                    "top_pool_threat": round(top_pool_threat, 2),
                    "focus_opponent": primary_scout_target,
                    "focus_opponent_rank": rank_by_name.get(primary_scout_target),
                    "my_rank": my_rank,
                    "boss_profile": boss_profile,
                    "focus_target_unit": focus_target_unit,
                    "focus_target_col": focus_target_col,
                    "focus_target_dmg": focus_target_dmg,
                    "my_threat": my_threat,
                    "weak_next_pool": weak_next_pool,
                    "recent_opponents": list(self._matchup_recent_opponents[-4:]),
                    "matchup_source": pool_src,
                    "scout_traits": dict(trait_contest_ram),
                    "enemy_units": dict(unit_contest_ram),
                    "players": ram_players,
                    "last_scout_stage": stage_str,
                    "source": "memory_zero_tap",
                }

        # Fallback: tap top 3 surviving opponents on scoreboard, measure board side & traits, return home.
        # Choose top non-self alive slots from scoreboard (default top 3 slots y=220,290,360,430)
        target_ys: List[int] = []
        if self.last_scoreboard:
            for idx_sb, row in enumerate(self.last_scoreboard):
                if row.get("is_local"):
                    continue
                low_name = (row.get("name") or "").lower()
                if any(h in low_name for h in vision_ram.SELF_NAME_HINTS):
                    continue
                hp_val = row.get("hp")
                if hp_val is not None and hp_val <= 0:
                    continue
                ry = row.get("y")
                if ry is None and idx_sb < len(self.scoreboard_ys):
                    ry = self.scoreboard_ys[idx_sb]
                if ry is not None:
                    target_ys.append(int(ry))
                if len(target_ys) >= 3:
                    break
        if len(target_ys) < 3:
            for sy in self.scoreboard_ys[:4]:
                if sy not in target_ys:
                    target_ys.append(sy)
                if len(target_ys) >= 3:
                    break

        trait_contest: Counter = Counter()
        total_left = 0
        total_right = 0
        players: List[Dict[str, Any]] = []

        for sy in target_ys:
            tap(self.serial, self.scoreboard_x, sy)
            time.sleep(0.48)
            img, buf, w, h = vision_ram.grab_frame_ram(self.serial)
            if img is None or buf is None or w != vision_ram.EXPECTED_W:
                continue
            # Skip if accidentally tapped own board (bag still gold)
            if vision_ram.is_gold(vision_ram.px(buf, w, self.shop_bag[0], self.shop_bag[1])):
                continue
            eb = vision_ram.measure_enemy_board(img, buf, w)
            total_left += eb["left_energy"]
            total_right += eb["right_energy"]
            t_names = [t["name"] for t in eb.get("enemy_traits", []) if t.get("name")]
            for tn in set(t_names):
                trait_contest[tn] += 1
            players.append(
                {
                    "y": sy,
                    "enemy_side": eb["enemy_side"],
                    "left_energy": eb["left_energy"],
                    "right_energy": eb["right_energy"],
                    "traits": t_names[:6],
                }
            )

        # Return to home board
        tap(self.serial, self.shop_bag[0], self.shop_bag[1])
        time.sleep(0.38)

        if not players:
            return None

        if total_left == 0 and total_right == 0:
            agg_side = "left"
        elif total_left >= total_right:
            agg_side = "left"
        else:
            agg_side = "right"

        return {
            "enemy_side": agg_side,
            "left_energy": total_left,
            "right_energy": total_right,
            "scout_traits": dict(trait_contest),
            "players": players,
            "last_scout_stage": stage_str,
        }

    def _init_hot_reload(self) -> None:
        """Initialize file-mtime watcher for zero-downtime live hot-reload of brain & RL priors."""
        self._hot_reload_files: Dict[str, Path] = {
            "brain.py": BASE_DIR / "brain.py",
            "smart_autoplay.py": BASE_DIR / "smart_autoplay.py",
            "native/tft_state_reader.py": BASE_DIR / "native" / "tft_state_reader.py",
            "rl/set19_combat_stats.py": BASE_DIR / "rl" / "set19_combat_stats.py",
            "rl/all_data_advisor.py": BASE_DIR / "rl" / "all_data_advisor.py",
            "rl/rl_advisor.py": BASE_DIR / "rl" / "rl_advisor.py",
            "rl/brain_data_priors.json": BASE_DIR / "rl" / "brain_data_priors.json",
            "rl/comp_synergy_tables.json": BASE_DIR / "rl" / "comp_synergy_tables.json",
            "rl/tft_rl_policy.npz": BASE_DIR / "rl" / "tft_rl_policy.npz",
            "sim/sim_advisor.py": BASE_DIR / "sim" / "sim_advisor.py",
            "sim/models/tft_sim_policy_v1.npz": BASE_DIR / "sim" / "models" / "tft_sim_policy_v1.npz",
            "strategy_set19.json": BASE_DIR / "strategy_set19.json",
        }
        self._hot_reload_mtimes: Dict[str, int] = self._snapshot_hot_reload_mtimes()
        self._hot_reload_last_check: float = time.time()
        self._hot_reload_failed_sig: Optional[Tuple[Tuple[str, int], ...]] = None
        self._hot_reload_count: int = 0

    def _snapshot_hot_reload_mtimes(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for key, path in self._hot_reload_files.items():
            try:
                out[key] = path.stat().st_mtime_ns if path.exists() else 0
            except Exception:
                out[key] = 0
        return out

    def _maybe_hot_reload(self, screen: str, phase: Optional[str], timer: Optional[int]) -> bool:
        """
        Safely hot-reload modified brain/RL code & data during idle/spare-time windows:
          - Combat phase (`phase == 'combat'`)
          - Lobby / queueing / loading / post-game screens
          - Planning phase ONLY when plenty of time remains (`timer >= 12`)
        Never reloads during carousel, armory, augment select, or last <12s of planning.
        Syntax-checks modified `.py` files first and rolls back cleanly on any error.
        """
        now = time.time()
        if now - self._hot_reload_last_check < 2.0:
            return False
        self._hot_reload_last_check = now

        cur = self._snapshot_hot_reload_mtimes()
        changed = [k for k, mt in cur.items() if mt != self._hot_reload_mtimes.get(k, 0)]
        if not changed:
            return False

        # Safe idle window check ("lựa lúc thừa thời gian")
        safe_window = (
            screen in ("lobby_home", "queueing", "loading", "post_game", "match_summary")
            or (screen == "planning_board" and phase == "combat")
            or (screen == "planning_board" and phase == "planning" and timer is not None and int(timer) >= 12)
        )
        if not safe_window:
            return False

        # Brief 0.4s debounce so multi-file edits finish writing before reload
        max_mt_s = max(cur[k] for k in changed) / 1e9
        if now - max_mt_s < 0.4:
            return False

        fail_sig = tuple((k, cur[k]) for k in sorted(changed))
        if self._hot_reload_failed_sig == fail_sig:
            return False

        t0 = time.perf_counter()
        try:
            # 1. Pre-compile every modified Python file before touching live modules
            for k in changed:
                if k.endswith(".py"):
                    p = self._hot_reload_files[k]
                    if p.exists():
                        py_compile.compile(str(p), doraise=True)

            # 2. Reload Python modules in strict dependency order
            py_changed = {k for k in changed if k.endswith(".py")}
            mod_order = [
                ("rl/set19_combat_stats.py", ("rl.set19_combat_stats", "set19_combat_stats")),
                ("rl/all_data_advisor.py", ("rl.all_data_advisor", "all_data_advisor")),
                ("rl/rl_advisor.py", ("rl.rl_advisor", "rl_advisor")),
                ("sim/sim_advisor.py", ("sim.sim_advisor", "sim_advisor")),
            ]
            for file_key, mod_names in mod_order:
                if file_key in py_changed:
                    for mn in mod_names:
                        if mn in sys.modules:
                            importlib.reload(sys.modules[mn])

            brain_mod = sys.modules.get("brain")
            if brain_mod is None:
                import brain as brain_mod  # type: ignore
            if "brain.py" in py_changed or any(k.startswith(("rl/", "sim/")) for k in py_changed):
                brain_mod = importlib.reload(brain_mod)
                globals()["TFTBrain"] = brain_mod.TFTBrain
                globals()["parse_stage"] = brain_mod.parse_stage
                globals()["_brain_norm"] = brain_mod._norm

            # 2b. R&D #183: Live hot-reload native/tft_state_reader.py methods onto active mem_reader
            if "native/tft_state_reader.py" in py_changed:
                for _mn in ("native.tft_state_reader", "tft_state_reader"):
                    if _mn in sys.modules:
                        _rmod = importlib.reload(sys.modules[_mn])
                        if self.mem_reader is not None and hasattr(_rmod, "TFTMemoryReader"):
                            for _an, _av in vars(_rmod.TFTMemoryReader).items():
                                if callable(_av) and _an not in ("__init__", "close"):
                                    setattr(type(self.mem_reader), _an, _av)

            # 2c. R&D #183: Live in-process method hot-reload for smart_autoplay.py itself!
            # Rebinds positioning/scouting/item/logging methods onto SmartAutoplay without losing match state.
            if "smart_autoplay.py" in py_changed:
                import importlib.util as _ilu
                _spec = _ilu.spec_from_file_location("_smart_autoplay_hot", str(BASE_DIR / "smart_autoplay.py"))
                if _spec is not None and _spec.loader is not None:
                    _hot_mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_hot_mod)
                    _hot_cls = getattr(_hot_mod, type(self).__name__, None)
                    if _hot_cls is not None:
                        _skip_m = {"__init__", "run_single_match", "_init_hot_reload", "_snapshot_hot_reload_mtimes", "_maybe_hot_reload"}
                        for _an, _av in vars(_hot_cls).items():
                            if callable(_av) and _an not in _skip_m and not _an.startswith("__"):
                                setattr(type(self), _an, _av)
                    _hot_rpc = getattr(_hot_mod, type(self.rpc).__name__, None) if self.rpc is not None else None
                    if _hot_rpc is not None and self.rpc is not None:
                        for _an, _av in vars(_hot_rpc).items():
                            if callable(_av) and _an not in ("__init__", "close") and not _an.startswith("__"):
                                setattr(type(self.rpc), _an, _av)

            # 3. Atomically construct fresh TFTBrain (reloads strategy/priors/NPZ cleanly)
            if any(k not in ("smart_autoplay.py", "native/tft_state_reader.py") for k in changed):
                new_brain = brain_mod.TFTBrain()
                self.brain = new_brain
            self._hot_reload_mtimes = cur
            self._hot_reload_failed_sig = None
            self._hot_reload_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[smart][HOT-RELOAD #{self._hot_reload_count}] Applied live in {dt_ms:.0f}ms "
                f"(screen={screen}, phase={phase}, timer={timer}): changed={changed}",
                flush=True,
            )
            return True
        except Exception as exc:
            self._hot_reload_failed_sig = fail_sig
            print(f"[smart][HOT-RELOAD] Skipped (kept live brain intact): {exc}", flush=True)
            return False

    def run_single_match(self, max_minutes: int = 55) -> Dict[str, Any]:
        """Run until one full TFT match completes (or safety/timeout stops it)."""
        deadline = time.time() + max_minutes * 60
        if self.guard is not None and not self.dry_run:
            self.guard.ensure_ready()
        print(
            f"[smart] Starting match_id={self.match_id} serial={self.serial} "
            f"mode={'memory' if self.use_memory else 'ocr'} "
            f"batt={self.battery['level']}% temp={self.battery['temp_c']}C "
            f"log_baseline={self.log_tracker.last_line}",
            flush=True,
        )

        exit_reason = "completed"
        while not STOP_REQUESTED and time.time() < deadline:
            self.tick += 1

            # Hardware safety check every ~45 seconds
            if time.time() - self.last_batt_ts >= 45.0:
                self.battery = get_battery_health(self.serial)
                self.last_batt_ts = time.time()
                if self.battery["temp_c"] >= 46.0:
                    print(f"[smart] THERMAL GUARD ({self.battery['temp_c']}C >= 46C). Stopping.", flush=True)
                    self._log_tick("safety_pause", "thermal_stop", {})
                    exit_reason = "thermal_guard"
                    break
                if self.battery["level"] <= 12 and not self.battery["charging"]:
                    print(f"[smart] LOW BATTERY GUARD ({self.battery['level']}% unplugged). Stopping.", flush=True)
                    self._log_tick("safety_pause", "low_battery_stop", {})
                    exit_reason = "battery_guard"
                    break

            # Primary path: zero-OCR UE5 memory reader (falls back to RAM OCR if unavailable)
            img = None
            buf = None
            w = 0
            h = 0
            grab_ms = 0.0
            parsed = None
            if self.mem_reader is not None:
                parsed = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                if parsed is not None and parsed.get("screen") == "unknown":
                    parsed = None

            if parsed is None:
                # Fallback: grab frame strictly in RAM and run OCR
                t0 = time.perf_counter()
                img, buf, w, h = vision_ram.grab_frame_ram(self.serial)
                grab_ms = (time.perf_counter() - t0) * 1000.0
                if img is None or buf is None or w != vision_ram.EXPECTED_W or h != vision_ram.EXPECTED_H:
                    self.portrait_streak += 1
                    if self.portrait_streak >= 3 and not self.dry_run:
                        print(
                            f"[smart][WATCHDOG] Non-landscape frame ({w}x{h}) x{self.portrait_streak} -> bringing TFT to foreground!",
                            flush=True,
                        )
                        if self.guard is not None:
                            self.guard.bring_to_front()
                        else:
                            adb_shell(
                                self.serial,
                                "monkey -p com.riotgames.league.teamfighttacticsvn -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1",
                                timeout=8,
                            )
                        self.portrait_streak = 0
                        time.sleep(4.0)
                    else:
                        time.sleep(2.0)
                    continue
                self.portrait_streak = 0

                # While actively queuing, fast-poll 2/3 ticks so we catch ACCEPT! within <1s
                full_ocr = True
                if self.queue_entered and not self.in_game_seen:
                    self.queue_poll_count += 1
                    full_ocr = (self.queue_poll_count % 3 == 0)

                # Selective shop OCR: skip re-OCRing all 5 shop cards when unchanged in same round
                can_skip_shop = (
                    self.in_game_seen
                    and not self._shop_dirty
                    and bool(self._cached_shop)
                    and self._cached_shop_stage == self.stage
                )
                parsed = vision_ram.classify_and_parse(
                    img, buf, w, h, full_ocr_on_overlay=full_ocr, skip_shop_ocr=can_skip_shop
                )
                # If stage changed while skipping shop OCR, immediately re-parse the new round's shop!
                if (
                    can_skip_shop
                    and parsed["screen"] == "planning_board"
                    and parsed["shop_open"]
                    and parsed.get("stage")
                    and parsed["stage"] != self._cached_shop_stage
                ):
                    parsed = vision_ram.classify_and_parse(
                        img, buf, w, h, full_ocr_on_overlay=full_ocr, skip_shop_ocr=False
                    )
                    self._shop_dirty = True
                elif can_skip_shop and parsed["screen"] == "planning_board" and parsed["shop_open"]:
                    parsed["shop"] = list(self._cached_shop)
            else:
                self.portrait_streak = 0
            self._last_source = parsed.get("source", "ocr")
            if parsed.get("encounter"):
                self.current_encounter = str(parsed["encounter"])
            if parsed.get("buff_slots") is not None:
                self.buff_slots_live = list(parsed.get("buff_slots") or [])
            screen = parsed["screen"]
            self._observe_game_toast(parsed.get("toast"), context=f"screen:{screen}")
            _hr_phase = (
                ("combat" if int(parsed.get("combat_status") or self.combat_status or 0) != 0 else "planning")
                if parsed.get("source", self._last_source) == "memory"
                else self.log_tracker.current_phase
            )
            self._maybe_hot_reload(screen, _hr_phase, parsed.get("timer"))

            if self.dry_run:
                self._log_tick(screen, "dry_run_inspect", parsed, grab_ms=grab_ms)
                print(
                    f"[smart][dry-run] screen={screen} shop_open={parsed['shop_open']} "
                    f"stage={parsed['stage']} gold={parsed['gold']} lv={parsed['level']} "
                    f"grab={grab_ms:.0f}ms parse={parsed['parse_ms']:.0f}ms",
                    flush=True,
                )
                exit_reason = "dry_run"
                break

            # ----------------------------------------------------------------
            # 1) Dialog popup (e.g. declined ready check / reconnect / notice)
            # ----------------------------------------------------------------
            if screen == "dialog_popup":
                ok_pt = parsed["buttons"].get("ok") or self.lobby_ui.get("dialog_confirm_checkmark", [1170, 600])
                dlg_info = parsed.get("dialog") or {}
                dlg_msg = dlg_info.get("header") or dlg_info.get("description") or ""
                used_rpc_dlg = bool((self.tick % 2 == 1) and self._rpc_ready() and self.rpc is not None and self.rpc.dialog_primary())
                if not used_rpc_dlg:
                    tap(self.serial, ok_pt[0], ok_pt[1])
                self._log_tick(screen, "rpc_dialog_ok" if used_rpc_dlg else f"tap_dialog_ok_{ok_pt[0]}_{ok_pt[1]}", parsed, grab_ms=grab_ms)
                print(f"[smart] Dismissed dialog_popup ({'rpc' if used_rpc_dlg else ok_pt}) ({dlg_msg[:60]})", flush=True)
                self.unknown_streak = 0
                time.sleep(1.8)
                continue

            # ----------------------------------------------------------------
            # 2) Match Found -> ACCEPT immediately!
            # ----------------------------------------------------------------
            if screen == "match_found":
                acc_pt = parsed["buttons"].get("accept") or self.lobby_ui.get("match_found_accept", [1170, 795])
                used_rpc_acc = bool((self.tick % 2 == 1) and self._rpc_ready() and self.rpc is not None and self.rpc.match_accept())
                if not used_rpc_acc:
                    tap(self.serial, acc_pt[0], acc_pt[1])
                self._log_tick(screen, "rpc_accept" if used_rpc_acc else "tap_accept", parsed, grab_ms=grab_ms)
                print(f"[smart] MATCH FOUND -> {'RPC' if used_rpc_acc else 'tapped'} ACCEPT!", flush=True)
                self.queue_entered = True
                self.lobby_post_streak = 0
                self.unknown_streak = 0
                time.sleep(3.0)
                continue

            # ----------------------------------------------------------------
            # 3) Home Lobby -> PLAY -> Normal (or match finished!)
            # ----------------------------------------------------------------
            if screen == "home_lobby":
                if self.in_game_seen:
                    self.lobby_post_streak += 1
                    self._log_tick(screen, f"post_match_home_{self.lobby_post_streak}", parsed, grab_ms=grab_ms)
                    if self.lobby_post_streak >= 2:
                        print("[smart] Returned to home_lobby after match -> match completed!", flush=True)
                        break
                    time.sleep(2.0)
                    continue

                play_pt = parsed["buttons"].get("play") or self.lobby_ui.get("home_play_button", [1960, 920])
                mode_pt = (
                    self.lobby_ui.get("home_ranked_mode_card", [1273, 420])
                    if self.queue_mode == "ranked"
                    else self.lobby_ui.get("home_normal_mode_card", [950, 380])
                )
                tap(self.serial, play_pt[0], play_pt[1])
                time.sleep(1.8)
                tap(self.serial, mode_pt[0], mode_pt[1])
                time.sleep(1.8)
                self._ranked_verified_lobby = False
                self._log_tick(screen, f"tap_play_then_{self.queue_mode}", parsed, grab_ms=grab_ms)
                print(f"[smart] Home lobby -> tapped PLAY -> {self.queue_mode.upper()} at {mode_pt}", flush=True)
                self.unknown_streak = 0
                time.sleep(1.5)
                continue

            # ----------------------------------------------------------------
            # 4) Pre-game Lobby (Normal / Ranked) -> Verify queue mode -> START!
            # ----------------------------------------------------------------
            if screen == "normal_lobby":
                if self.in_game_seen:
                    self.lobby_post_streak += 1
                    self._log_tick(screen, f"post_match_lobby_{self.lobby_post_streak}", parsed, grab_ms=grab_ms)
                    if self.lobby_post_streak >= 2:
                        print("[smart] Returned to lobby after match -> match completed!", flush=True)
                        break
                    time.sleep(2.0)
                    continue

                ocr_joined = " ".join(parsed.get("ocr_summary") or []).upper()
                if parsed.get("in_matchmaking") or any(k in ocr_joined for k in ("FINDING", "ESTIMATED", "IN QUEUE")):
                    self.queue_entered = True
                    self._log_tick(screen, "already_in_queue_wait", parsed, grab_ms=grab_ms)
                    time.sleep(1.5)
                    continue

                # When --queue ranked, verify top-left lobby header reads RANKED before tapping START!
                if self.queue_mode == "ranked" and not self._ranked_verified_lobby:
                    img_lb, _, w_lb, _ = vision_ram.grab_frame_ram(self.serial)
                    if img_lb is not None and w_lb == vision_ram.EXPECTED_W:
                        hdr_box = tuple(self.ui.get("ocr_crops", {}).get("lobby_top_left_header", [150, 20, 650, 110]))
                        hdr_txt = vision_ram.ocr_crop(img_lb, hdr_box, psm=6, upscale=2, invert=True).upper()
                        if "RANKED" in hdr_txt:
                            self._ranked_verified_lobby = True
                            print(f"[smart] Verified RANKED lobby header ('{hdr_txt.strip()}')!", flush=True)
                        elif "NORMAL" in hdr_txt:
                            back_pt = self.lobby_ui.get("back_button_top_left", [240, 60])
                            tap(self.serial, back_pt[0], back_pt[1])
                            self._log_tick(screen, "switch_from_normal_to_ranked", parsed, grab_ms=grab_ms)
                            print(f"[smart] Lobby header is NORMAL ('{hdr_txt.strip()}') -> tapping back {back_pt} to switch to RANKED!", flush=True)
                            time.sleep(2.0)
                            continue
                        else:
                            # Dismiss any one-time Ranked info overlay by tapping right margin [1960, 480]
                            tap(self.serial, 1960, 480)
                            self._log_tick(screen, "dismiss_ranked_info_overlay", parsed, grab_ms=grab_ms)
                            time.sleep(1.2)
                            continue

                if not self.queue_entered or (time.time() - self.queue_entered_ts) >= 20.0:
                    start_pt = parsed["buttons"].get("start") or self.lobby_ui.get("normal_start_button", [1985, 875])
                    # Always tap physical START button (TFTMatchmakingViewModel::StartMatchmaking is a client VM stub!)
                    used_rpc_start = False
                    tap(self.serial, start_pt[0], start_pt[1])
                    self.queue_entered = True
                    self.queue_entered_ts = time.time()
                    self.queue_poll_count = 0
                    self._log_tick(screen, f"{'rpc' if used_rpc_start else 'tap'}_start_{self.queue_mode}_queue", parsed, grab_ms=grab_ms)
                    print(f"[smart] {self.queue_mode.upper()} lobby -> {'RPC' if used_rpc_start else 'tapped'} START", flush=True)
                    time.sleep(2.5)
                else:
                    self._log_tick(screen, "wait_queue_transition", parsed, grab_ms=grab_ms)
                    time.sleep(1.5)
                continue

            self.lobby_post_streak = 0

            # ----------------------------------------------------------------
            # 5) Loading Screen
            # ----------------------------------------------------------------
            if screen == "loading":
                self._log_tick(screen, "wait_loading", parsed, grab_ms=grab_ms)
                self.unknown_streak = 0
                time.sleep(3.0)
                continue

            # ----------------------------------------------------------------
            # 6) Eliminated Modal -> R&D #150: Spectate until lobby finishes to collect Top 1-2 winner data!
            # ----------------------------------------------------------------
            if screen == "eliminated_modal":
                self.in_game_seen = True
                self.unknown_streak = 0
                pl = parsed.get("placement") or (extract_placement_from_frame(img) if img is not None else None)
                # R&D #169: Lock true elimination placement once spectate starts; never overwrite with torn-down alive=0/spectated values!
                if isinstance(pl, int) and 1 <= pl <= 8 and (self.placement is None or self._spectate_start_ts is None):
                    self.placement = pl
                if parsed.get("stage"):
                    self.stage = parsed["stage"]
                if isinstance(parsed.get("alive_count"), int):
                    self.alive_count = parsed["alive_count"]
                if parsed.get("scoreboard"):
                    self.last_scoreboard = parsed["scoreboard"]

                is_game_done = bool(parsed.get("is_game_complete", False))
                alive_now = int(self.alive_count) if isinstance(self.alive_count, int) else 2
                # Snapshot surviving opponents sorted by HP
                alive_opps = [
                    {
                        "name": sb_r.get("name"),
                        "hp": int(sb_r.get("hp") or 0),
                        "level": int(sb_r.get("level") or 0),
                        "streak": int(sb_r.get("streak") or 0),
                        "units": [
                            {
                                "en_name": u_sb.get("en_name"),
                                "stars": int(u_sb.get("stars") or 1),
                                "row": u_sb.get("row"),
                                "col": u_sb.get("col"),
                                "traits": list(u_sb.get("traits") or []),
                                "items": [str(x) for x in (u_sb.get("items") or []) if x],
                            }
                            for u_sb in (sb_r.get("board_units") or [])[:11]
                            if isinstance(u_sb, dict) and u_sb.get("en_name")
                        ],
                    }
                    for sb_r in (self.last_scoreboard or [])
                    if isinstance(sb_r, dict) and not sb_r.get("is_local") and int(sb_r.get("hp") or 0) > 0
                ]
                alive_opps.sort(key=lambda r_o: -r_o["hp"])
                if alive_opps:
                    self._last_spectate_alive = alive_opps

                spectate_elapsed = (time.time() - self._spectate_start_ts) if self._spectate_start_ts is not None else 0.0
                keep_spectating = (
                    self.spectate_on_elim
                    and (self.placement is None or self.placement >= 2)
                    and not is_game_done
                    and alive_now > 1
                    and spectate_elapsed < 1200.0
                )
                if keep_spectating:
                    if self._spectate_start_ts is None:
                        self._spectate_start_ts = time.time()
                        print(
                            f"[smart] ELIMINATED (placement={self.placement}, st={self.stage}, alive={alive_now}) "
                            f"-> SPECTATE MODE: staying in match to collect Top 1-2 lobby data!",
                            flush=True,
                        )
                    cur_sp_st = str(self.stage or "")
                    if cur_sp_st != self._spectate_last_stage:
                        self._spectate_last_stage = cur_sp_st
                        snap_rec = {
                            "match_id": self.match_id,
                            "ts": round(time.time(), 3),
                            "my_placement": self.placement,
                            "my_comp": self.current_comp,
                            "stage": cur_sp_st,
                            "alive_count": alive_now,
                            "players": alive_opps,
                        }
                        try:
                            with (LOG_DIR / "spectate_lobby_history.jsonl").open("a", encoding="utf-8") as sf:
                                sf.write(json.dumps(snap_rec, ensure_ascii=False) + "\n")
                        except Exception:
                            pass
                        top_str = ", ".join(
                            f"{p['name'] or '?'}(Lv{p['level']},{p['hp']}HP,{len(p['units'])}u)"
                            for p in alive_opps[:3]
                        )
                        print(
                            f"[spectate] st={cur_sp_st} alive={alive_now} my_pl={self.placement} | leaders: {top_str}",
                            flush=True,
                        )
                    self._log_tick(screen, f"spectate_collect_st={cur_sp_st}_alive={alive_now}_pl={self.placement}", parsed, grab_ms=grab_ms)
                    time.sleep(3.5)
                    continue

                # Match finished (alive <= 1 or is_game_complete or safety timeout) -> save final Top 1-2 winners & exit!
                if not self._winner_logged and self._last_spectate_alive:
                    self._winner_logged = True
                    win_rec = {
                        "match_id": self.match_id,
                        "ts": round(time.time(), 3),
                        "my_placement": self.placement,
                        "my_comp": self.current_comp,
                        "final_stage": self.stage,
                        "alive_at_end": alive_now,
                        "top_players": self._last_spectate_alive[:4],
                    }
                    try:
                        with (LOG_DIR / "lobby_winners.jsonl").open("a", encoding="utf-8") as wf:
                            wf.write(json.dumps(win_rec, ensure_ascii=False) + "\n")
                    except Exception:
                        pass
                    print(
                        f"[spectate] MATCH FINISHED (st={self.stage}, alive={alive_now}) -> saved Top 1-2 winners to lobby_winners.jsonl!",
                        flush=True,
                    )

                exit_pt = parsed["buttons"].get("exit_now") or self.game_ui.get("exit_now_eliminated", [1170, 678])
                used_rpc_elim = bool((self.tick % 2 == 1) and self._rpc_ready() and self.rpc is not None and self.rpc.leave_eliminated())
                if not used_rpc_elim:
                    tap(self.serial, exit_pt[0], exit_pt[1])
                self._log_tick(screen, f"{'rpc' if used_rpc_elim else 'tap'}_exit_now_pl={self.placement}", parsed, grab_ms=grab_ms)
                print(
                    f"[smart] ELIMINATED MODAL (placement={self.placement}) -> {'RPC' if used_rpc_elim else 'tapped'} EXIT NOW",
                    flush=True,
                )
                time.sleep(2.5)
                continue

            # ----------------------------------------------------------------
            # 7) Post-game Summary -> capture placement BEFORE continuing!
            # ----------------------------------------------------------------
            if screen == "post_game":
                self.in_game_seen = True
                self.unknown_streak = 0
                if not self._winner_logged and self._last_spectate_alive:
                    self._winner_logged = True
                    win_rec = {
                        "match_id": self.match_id,
                        "ts": round(time.time(), 3),
                        "my_placement": self.placement,
                        "my_comp": self.current_comp,
                        "final_stage": self.stage,
                        "alive_at_end": self.alive_count,
                        "top_players": self._last_spectate_alive[:4],
                    }
                    try:
                        with (LOG_DIR / "lobby_winners.jsonl").open("a", encoding="utf-8") as wf:
                            wf.write(json.dumps(win_rec, ensure_ascii=False) + "\n")
                    except Exception:
                        pass
                self._postgame_attempts = getattr(self, "_postgame_attempts", 0) + 1
                pl = parsed.get("placement") or (extract_placement_from_frame(img) if img is not None else None)
                # R&D #169: Lock true elimination placement once spectate starts; never overwrite with torn-down alive=0/spectated values!
                if isinstance(pl, int) and 1 <= pl <= 8 and (self.placement is None or self._spectate_start_ts is None):
                    self.placement = pl
                right_pt = self.game_ui.get("post_game_continue_right", [1985, 875])
                center_pts = [[1170, 988], self.game_ui.get("post_game_continue_center", [1170, 930])]
                btn_pt = (
                    parsed["buttons"].get("play_again")
                    or parsed["buttons"].get("continue")
                    or (center_pts[(self._postgame_attempts // 2) % len(center_pts)] if (self._postgame_attempts >= 3 and self._postgame_attempts % 2 == 1) else right_pt)
                )
                used_rpc_eog = bool((self._postgame_attempts % 3 == 1) and self._rpc_ready() and self.rpc is not None and self.rpc.leave_eog())
                if not used_rpc_eog:
                    tap(self.serial, btn_pt[0], btn_pt[1])
                self._log_tick(screen, f"{'rpc' if used_rpc_eog else 'tap'}_postgame_pl={self.placement}", parsed, grab_ms=grab_ms)
                print(
                    f"[smart] POST-GAME (placement={self.placement}, try={self._postgame_attempts}) -> {'RPC' if used_rpc_eog else 'tapped'} {btn_pt}",
                    flush=True,
                )
                time.sleep(2.5)
                continue

            # ----------------------------------------------------------------
            # 8) Augment Choice (read 3 titles, run TFTBrain.choose_augment!)
            # ----------------------------------------------------------------
            if screen == "augment_choice":
                self.in_game_seen = True
                self.unknown_streak = 0
                raw_aug_st = parsed.get("stage")
                if raw_aug_st:
                    if parsed.get("source") == "memory":
                        if raw_aug_st != self.stage:
                            self.stage = raw_aug_st
                            self._on_new_round(raw_aug_st)
                    else:
                        self._update_stage_smoothed(raw_aug_st)
                aug_cards = parsed.get("augments") or (vision_ram.parse_augments(img) if img is not None else [])
                titles = [(a.get("en_name") or a.get("raw_text") or "").strip() for a in aug_cards]
                brain_state = self._build_brain_state([], self.last_active_traits)
                aug_dec = self.brain.choose_augment(titles, brain_state)

                # Smart Augment Reroll: fish for S-tier (>=82) by rerolling weak slots (max 1 reroll per slot per stage!)
                reroll_stage_key = str(self.stage or "aug")
                if not hasattr(self, "_aug_rerolled_slots_by_stage"):
                    self._aug_rerolled_slots_by_stage: Dict[str, set] = {}
                used_rr_slots = self._aug_rerolled_slots_by_stage.setdefault(reroll_stage_key, set())
                pend_rr = [
                    s_r for s_r in (aug_dec.get("reroll_slots") or [])
                    if 0 <= int(s_r) < min(3, len(aug_cards)) and int(s_r) not in used_rr_slots
                ]
                if pend_rr and self._aug_retry_streak < 2 and self._rpc_ready() and self.rpc is not None:
                    r_slot = int(pend_rr[0])
                    # R&D #263: NEVER fall back to touch-tapping (rr_x, 825) for augment reroll!
                    # Live proof (#123 4-2): tapping y=825 on Mi 10S SELECTED the worst augment ('Armed and Generous')
                    # instead of rerolling it! Only reroll when UE5 RPC Server_AugmentChoiceReroll actually succeeds;
                    # if RPC returns False (e.g. old bridge .so before reboot), fall through and pick the BEST augment!
                    used_rpc_rr = bool(self.rpc.augment_reroll(r_slot))
                    if used_rpc_rr:
                        used_rr_slots.add(r_slot)
                        self._log_tick(
                            screen,
                            f"reroll_augment_{r_slot}_{titles[r_slot] if r_slot < len(titles) else ''}",
                            parsed,
                            augment_decision={"reroll_slot": r_slot, "via": "rpc", "choices": titles},
                            grab_ms=grab_ms,
                        )
                        print(
                            f"[smart] AUGMENT REROLL [{self.stage}]: slot [{r_slot}] '{titles[r_slot] if r_slot < len(titles) else ''}' "
                            f"(best={aug_dec.get('score')}, via=rpc)",
                            flush=True,
                        )
                        time.sleep(1.1)
                        continue

                slot_idx = int(aug_dec.get("slot_index", 1))
                fallback_centers = [
                    self.game_ui.get("augment_left", [650, 520]),
                    self.game_ui.get("augment_or_anvil_center", [1170, 520]),
                    self.game_ui.get("augment_right", [1690, 520]),
                ]
                tap_pt = (
                    aug_cards[slot_idx]["center"]
                    if 0 <= slot_idx < len(aug_cards) and aug_cards[slot_idx].get("center")
                    else fallback_centers[slot_idx % 3]
                )
                aug_sig = tuple(titles)
                if aug_sig and aug_sig == self._last_aug_sig:
                    self._aug_retry_streak += 1
                else:
                    self._last_aug_sig = aug_sig
                    self._aug_retry_streak = 0

                if not (self._rpc_ready() and self.rpc is not None and self.rpc.augment_select(slot_idx)):
                    if self._aug_retry_streak >= 2 and self._aug_retry_streak % 2 == 0:
                        # Minimized Augment overlay icon sits on bottom-right toggle [2245, 965] first!
                        reopen_pts = [self.shop_bag, [1170, 960], [2245, 830], [1170, 880]]
                        rp = reopen_pts[(self._aug_retry_streak // 2 - 1) % len(reopen_pts)]
                        tap(self.serial, rp[0], rp[1])
                        time.sleep(0.50)
                    ty_pick = 530 if (self._aug_retry_streak % 2 == 1) else tap_pt[1]
                    tap(self.serial, tap_pt[0], ty_pick)

                if self.stage:
                    self.augment_stages_picked.add(self.stage)
                chosen_name = aug_dec.get("matched_name") or ""
                if chosen_name and chosen_name not in self.held_augments and (time.time() - self.last_augment_ts) > 8.0:
                    self.held_augments.append(chosen_name)
                    ch_low = chosen_name.lower()
                    if "commerce core" in ch_low:
                        self.free_rerolls_est += 16
                    elif "max build" in ch_low:
                        self.free_rerolls_est += 10 + (3 if (self.level or 0) >= 9 else 0)
                    elif "rolling for days" in ch_low:
                        self.free_rerolls_est += 10
                    elif "4/4 time" in ch_low:
                        self.free_rerolls_est += 4
                    elif "3/4 time" in ch_low:
                        self.free_rerolls_est += 3
                    elif "epoch" in ch_low:
                        self.free_rerolls_est += 3
                    elif "prismatic tour+" in ch_low:
                        self.free_rerolls_est += 6
                    elif "patience is a virtue" in ch_low or "recombobulator" in ch_low:
                        self.free_rerolls_est += 2
                    elif "reroll.exe" in ch_low:
                        self.free_rerolls_est += 2
                    elif "epic rolldown" in ch_low and (self.level or 0) >= 8:
                        self.free_rerolls_est += 20
                    self.last_augment_ts = time.time()

                aug_payload = {
                    "choices": [
                        {
                            "slot": a.get("slot"),
                            "en_name": a.get("en_name"),
                            "raw_text": a.get("raw_text"),
                            "rarity": a.get("rarity"),
                        }
                        for a in aug_cards
                    ],
                    "chosen_slot": slot_idx,
                    "chosen_name": chosen_name,
                    "score": aug_dec.get("score"),
                    "category": aug_dec.get("category"),
                    "reason": aug_dec.get("reason"),
                }
                self._log_tick(
                    screen,
                    f"pick_augment_{slot_idx}_{chosen_name}",
                    parsed,
                    augment_decision=aug_payload,
                    grab_ms=grab_ms,
                )
                print(
                    f"[smart] AUGMENT [{self.stage}]: {titles} -> picked [{slot_idx}] "
                    f"'{chosen_name}' (score={aug_dec.get('score')})",
                    flush=True,
                )
                self.items_slammed_this_round = False
                # R&D #257: Clear transient deploy failures caused while the augment modal was blocking moves (fixes #122 4-2 stuck at 7/8)!
                self._failed_board_ops_this_round.clear()
                self.board_optimized_this_round = False
                time.sleep(2.0)
                continue

            # ----------------------------------------------------------------
            # 8b) Top-Bar Armory / Item / Component Anvil (x=[945, 1255, 1565, 1870], y=270)
            # ----------------------------------------------------------------
            if screen == "item_anvil":
                self.in_game_seen = True
                self.unknown_streak = 0

                # Prefer exact UE5 memory armory items when populated (zero OCR!), else RAM OCR top-bar & center
                anvil_cards: List[Dict[str, Any]] = [
                    c for c in (parsed.get("anvil_items") or []) if (c.get("en_name") or c.get("raw_text"))
                ]
                if not anvil_cards:
                    top_boxes = [
                        (795, 220, 1095, 330),
                        (1105, 220, 1405, 330),
                        (1415, 220, 1715, 330),
                        (1725, 220, 2025, 330),
                    ]
                    top_centers = [[945, 270], [1255, 270], [1565, 270], [1870, 270]]
                    frame_img = img
                    if frame_img is None:
                        frame_img, _, fw, _ = vision_ram.grab_frame_ram(self.serial)
                        if fw != vision_ram.EXPECTED_W:
                            frame_img = None
                    if frame_img is not None:
                        cat = vision_ram.get_catalog()
                        for idx_a, box in enumerate(top_boxes):
                            raw_txt = vision_ram.ocr_crop(frame_img, box, psm=6, upscale=2, invert=True).strip()
                            matched = cat.match_item(raw_txt) if raw_txt else None
                            if matched or len(raw_txt) >= 3:
                                anvil_cards.append({
                                    "slot": idx_a,
                                    "center": top_centers[idx_a],
                                    "raw_text": raw_txt,
                                    "en_name": matched["en_name"] if matched else raw_txt,
                                    "apiName": matched["apiName"] if matched else None,
                                })
                        # Also check 4-card center Anvil layout if top bar returned no matched items
                        if not any(c.get("apiName") for c in anvil_cards):
                            center_cards = vision_ram.parse_item_anvil(frame_img)
                            matched_center = [c for c in center_cards if c.get("apiName")]
                            if matched_center:
                                anvil_cards = matched_center

                names = [(c.get("en_name") or c.get("raw_text") or "").strip() for c in anvil_cards]
                brain_state = self._build_brain_state([], self.last_active_traits)
                if anvil_cards:
                    charm_kws = ("riff herald", "drum", "trumpet", "accordion", "cello", "baron")
                    is_baron_charm_armory = any(any(ck in nm_a.lower() for ck in charm_kws) for nm_a in names)
                    if is_baron_charm_armory:
                        charm_dec = self.brain.choose_baron_charm(names)
                        pick_idx = int(charm_dec.get("slot_index", 0))
                        anvil_dec = {
                            "slot_index": pick_idx,
                            "matched_name": charm_dec.get("matched_name") or names[pick_idx],
                            "reason": f"baron_charm:{charm_dec.get('reason', '')}",
                        }
                    else:
                        anvil_dec = self.brain.choose_anvil_item(names, brain_state)
                        pick_idx = int(anvil_dec.get("slot_index", 0))
                        # Optional Armory Reroll via UE5 RPC when all offered items are poor (<62) and not yet rerolled!
                        arm_sig_rr = f"{self.stage}:{getattr(self, '_cur_armory_base_id', 0)}"
                        if (
                            float(anvil_dec.get("score") or 99.0) < 62.0
                            and self._armory_pick_attempt == 0
                            and arm_sig_rr != getattr(self, "_last_armory_reroll_sig", "")
                            and self._rpc_ready()
                            and self.rpc is not None
                            and self.rpc.armory_reroll()
                        ):
                            self._last_armory_reroll_sig = arm_sig_rr
                            print(f"[smart] ARMORY REROLL [{self.stage}]: weak choices {names} (best={anvil_dec.get('score')})", flush=True)
                            time.sleep(0.85)
                            continue
                    chosen_card = anvil_cards[pick_idx] if 0 <= pick_idx < len(anvil_cards) else anvil_cards[0]
                    tap_pt = list(chosen_card["center"])
                    matched_label = anvil_dec.get("matched_name") or chosen_card.get("en_name") or ""
                else:
                    # Alternate top-bar safe centers (3/4-card Armory) & center 4-card Anvil safe card [960, 520]
                    safe_pts = [[1255, 270], [1565, 270], [960, 520], [1870, 270]]
                    pick_idx = self._armory_pick_attempt % len(safe_pts)
                    tap_pt = list(safe_pts[pick_idx])
                    anvil_dec = {"slot_index": pick_idx, "matched_name": "fallback_armory"}
                    matched_label = "fallback_armory"
                if self._armory_pick_attempt == 0:
                    self._cur_armory_base_id = getattr(self, "_armory_seq_counter", 0)
                    self._armory_seq_counter = self._cur_armory_base_id + 1
                self._armory_pick_attempt += 1
                # R&D #222A: Sweep armory_id across attempts 1..6 (UE5 armory_id can jump +1..+4 after
                # encounters/multi-anvils, which caused #98 5-1 to miss RPC and loop 22 touch taps!).
                # If Armory stays visible past attempt 3, also run touch fallback alongside swept RPC.
                used_rpc_armory = False
                if self._armory_pick_attempt <= 6 and self._rpc_ready() and self.rpc is not None:
                    try_aid = getattr(self, "_cur_armory_base_id", 0) + (self._armory_pick_attempt - 1)
                    used_rpc_armory = bool(self.rpc.armory_pick(pick_idx, armory_id=try_aid))
                    if used_rpc_armory and self._armory_pick_attempt >= 4:
                        # After 3 RPC attempts without closing, also allow touch fallback below in same tick
                        used_rpc_armory = False
                if not used_rpc_armory:
                    if parsed.get("source") == "memory" and parsed.get("armory_visible") and not parsed.get("armory_open"):
                        # Armory was minimized! Open it FIRST before tapping card center!
                        reopen_pt = self.shop_bag if (self._armory_pick_attempt % 2 == 1) else [2245, 965]
                        tap(self.serial, reopen_pt[0], reopen_pt[1])
                        print(f"[smart] ARMORY [{self.stage}] minimized -> tapped {reopen_pt} to reopen", flush=True)
                        time.sleep(0.55)
                    # Alternate center-modal Y (520) / shifted top-bar X for 2, 3, or 4-card layouts if first touch didn't close
                    if self._armory_pick_attempt >= 4 and len(anvil_cards) == 2:
                        two_card_alts = (
                            [[1255, 270], [1565, 270]]
                            if (self._armory_pick_attempt % 3 == 1)
                            else ([[1565, 270], [1870, 270]] if (self._armory_pick_attempt % 3 == 2) else [[960, 520], [1380, 520]])
                        )
                        if 0 <= pick_idx < 2:
                            tap_pt = list(two_card_alts[pick_idx])
                    elif self._armory_pick_attempt >= 4 and (self._armory_pick_attempt % 2 == 0) and len(anvil_cards) in (3, 4):
                        center_4 = [[655, 520], [998, 520], [1342, 520], [1685, 520]]
                        center_3 = [[760, 520], [1170, 520], [1580, 520]]
                        alt_arr = center_3 if len(anvil_cards) == 3 else center_4
                        if 0 <= pick_idx < len(alt_arr):
                            tap_pt = list(alt_arr[pick_idx])
                    tap(self.serial, tap_pt[0], tap_pt[1])
                self._log_tick(
                    screen,
                    f"{'rpc' if used_rpc_armory else 'pick'}_armory_{pick_idx}_{matched_label}",
                    parsed,
                    augment_decision={"type": "item_anvil", "choices": names, **anvil_dec},
                    grab_ms=grab_ms,
                )
                print(
                    f"[smart] ARMORY/ANVIL [{self.stage}]: {names} -> {'RPC' if used_rpc_armory else 'picked'} '{matched_label}' (slot={pick_idx})",
                    flush=True,
                )
                self.items_slammed_this_round = False
                time.sleep(1.0)
                continue

            # ----------------------------------------------------------------
            # 9) Carousel (Shared Draft) -> Collision-free Outer-Rim Ambush + BiS Item Targeting!
            # ----------------------------------------------------------------
            if screen == "carousel":
                self.in_game_seen = True
                self.unknown_streak = 0
                if parsed.get("stage"):
                    self.stage = parsed["stage"]
                c_state = parsed.get("carousel_state") if isinstance(parsed.get("carousel_state"), dict) else {}
                # 1) Stop immediately once UE5 TFTCarouselParticipation confirms our pick is secured!
                if c_state.get("picked"):
                    self._log_tick(screen, "carousel_picked_done", parsed, grab_ms=grab_ms)
                    time.sleep(1.0)
                    continue

                c_units = parsed.get("carousel_units") or []
                act_tag = "carousel_wait"
                sleep_s = 0.20
                if self.stage != self._carousel_ring_stage:
                    self._carousel_ring = None
                    self._carousel_ring_stage = self.stage
                    self._carousel_prev_pos.clear()
                    self._carousel_stationary_ticks.clear()
                    self._carousel_angle_prev.clear()
                    self._carousel_omega = 0.0
                    self._carousel_final_phase = False

                unclaimed_pos = [
                    cu["pos"]
                    for cu in c_units
                    if not cu.get("claimed") and cu.get("pos") and len(cu["pos"]) >= 3
                ]
                valid_pos = unclaimed_pos or [cu["pos"] for cu in c_units if cu.get("pos") and len(cu["pos"]) >= 3]
                if len(valid_pos) >= 3 and self._carousel_ring is None:
                    cx0 = sum(p[0] for p in valid_pos) / len(valid_pos)
                    cy0 = sum(p[1] for p in valid_pos) / len(valid_pos)
                    cz0 = sum(p[2] for p in valid_pos) / len(valid_pos)
                    radii0 = sorted(math.hypot(p[0] - cx0, p[1] - cy0) for p in valid_pos)
                    r_ring0 = max(240.0, radii0[len(radii0) // 2])
                    self._carousel_ring = (cx0, cy0, r_ring0, cz0)

                # 2) Exact UE5 `claimed` exclusion + live ring angular velocity (`omega` rad/s) estimation
                now_c_ts = time.time()
                avail_units: List[Dict[str, Any]] = []
                omega_samples: List[float] = []
                for cu in c_units:
                    if cu.get("claimed"):
                        continue
                    act_id = str(cu.get("actor") or cu.get("en_name") or "")
                    p3 = cu.get("pos")
                    if p3 and len(p3) >= 3:
                        px, py = float(p3[0]), float(p3[1])
                        if self._carousel_ring is not None:
                            rcx, rcy, rr, _ = self._carousel_ring
                            d_center = math.hypot(px - rcx, py - rcy)
                            if not (rr * 0.55 <= d_center <= rr * 1.38):
                                continue
                            ang = math.atan2(py - rcy, px - rcx)
                            if act_id in self._carousel_angle_prev:
                                p_ang, p_ts = self._carousel_angle_prev[act_id]
                                dt_a = now_c_ts - p_ts
                                if 0.06 <= dt_a <= 1.4:
                                    d_ang = math.atan2(math.sin(ang - p_ang), math.cos(ang - p_ang))
                                    w_est = d_ang / dt_a
                                    if 0.08 <= abs(w_est) <= 1.8:
                                        omega_samples.append(w_est)
                            if act_id not in self._carousel_angle_prev or (now_c_ts - self._carousel_angle_prev[act_id][1]) >= 0.06:
                                self._carousel_angle_prev[act_id] = (ang, now_c_ts)
                        else:
                            if act_id in self._carousel_prev_pos:
                                ox, oy, ots = self._carousel_prev_pos[act_id]
                                if (now_c_ts - ots) >= 0.25:
                                    if math.hypot(px - ox, py - oy) < 6.0:
                                        self._carousel_stationary_ticks[act_id] += 1
                                    else:
                                        self._carousel_stationary_ticks[act_id] = 0
                                    self._carousel_prev_pos[act_id] = (px, py, now_c_ts)
                            else:
                                self._carousel_prev_pos[act_id] = (px, py, now_c_ts)
                            if self._carousel_stationary_ticks[act_id] >= 2:
                                continue
                    avail_units.append(cu)
                if omega_samples:
                    omega_samples.sort()
                    w_med = omega_samples[len(omega_samples) // 2]
                    self._carousel_omega = w_med if abs(self._carousel_omega) < 0.05 else (0.55 * w_med + 0.45 * self._carousel_omega)
                if avail_units:
                    c_units = avail_units

                tact_pos = c_state.get("tactician_pos")
                has_live_me = bool(isinstance(tact_pos, (list, tuple)) and len(tact_pos) >= 3)
                released = bool(c_state.get("released", True))

                def _true_skirt_eta(ux_p: float, uy_p: float, mx_p: float, my_p: float) -> float:
                    if self._carousel_ring is None:
                        return math.hypot(ux_p - mx_p, uy_p - my_p) / 530.0
                    rcx, rcy, rr, _ = self._carousel_ring
                    th_m = math.atan2(my_p - rcy, mx_p - rcx)
                    th_u = math.atan2(uy_p - rcy, ux_p - rcx)
                    w_me = 530.0 / max(240.0, 1.36 * rr)
                    gap_ccw = (th_u - th_m) % (2.0 * math.pi)
                    gap_cw = (th_m - th_u) % (2.0 * math.pi)
                    t_ccw = gap_ccw / max(0.12, w_me - self._carousel_omega)
                    t_cw = gap_cw / max(0.12, w_me + self._carousel_omega)
                    return min(t_ccw, t_cw) + 0.35

                def _predict_lead(ux_p: float, uy_p: float, mx_p: float, my_p: float) -> Tuple[float, float, float, float]:
                    if self._carousel_ring is None:
                        eta0 = max(0.05, min(1.2, math.hypot(ux_p - mx_p, uy_p - my_p) / 530.0))
                        return ux_p, uy_p, eta0, 0.0
                    rcx, rcy, rr, _ = self._carousel_ring
                    r_u = max(180.0, math.hypot(ux_p - rcx, uy_p - rcy))
                    th_0 = math.atan2(uy_p - rcy, ux_p - rcx)
                    t1 = max(0.05, min(1.15, math.hypot(ux_p - mx_p, uy_p - my_p) / 530.0))
                    th_1 = th_0 + self._carousel_omega * t1
                    lx1, ly1 = rcx + r_u * math.cos(th_1), rcy + r_u * math.sin(th_1)
                    t2 = max(0.05, min(1.15, math.hypot(lx1 - mx_p, ly1 - my_p) / 530.0))
                    th_lead = th_0 + self._carousel_omega * t2
                    r_aim = r_u * 0.96
                    return rcx + r_aim * math.cos(th_lead), rcy + r_aim * math.sin(th_lead), t2, th_lead

                # 3) Score unpicked candidates (BiS item + core unit + proximity ETA tie-breaker so close copies get sniped immediately!)
                chosen_cu = None
                scored_cus: List[Tuple[float, Dict[str, Any]]] = []
                if c_units:
                    comp_rec_c = self.brain.comp_by_id.get(self.current_comp or "", {})
                    usets_c = self.brain.comp_unit_sets.get(self.current_comp or "", {})
                    comp_set = usets_c.get("all", set())
                    core_names_c = {
                        (comp_rec_c.get("main_carry") or {}).get("en_name", ""),
                        (comp_rec_c.get("main_tank") or {}).get("en_name", ""),
                        (comp_rec_c.get("secondary_carry") or {}).get("en_name", ""),
                    } - {""}
                    uniq_c_items = list(
                        dict.fromkeys(
                            str(raw_it)
                            for cu in c_units
                            for raw_it in (cu.get("items") or [])
                            if raw_it
                        )
                    )
                    c_item_sc_map: Dict[str, Dict[str, Any]] = {}
                    if uniq_c_items:
                        c_brain_st = self._build_brain_state(
                            parsed.get("shop") or [],
                            parsed.get("active_traits") or [],
                        )
                        c_eval = self.brain.choose_anvil_item(uniq_c_items, c_brain_st)
                        for cand_c in (c_eval.get("candidates") or []):
                            sidx_c = int(cand_c.get("slot_index", -1))
                            if 0 <= sidx_c < len(uniq_c_items):
                                c_item_sc_map[uniq_c_items[sidx_c]] = cand_c
                    for cu in c_units:
                        u_en = cu.get("en_name") or ""
                        u_cost_c = int(cu.get("cost") or 1)
                        sc = float(u_cost_c) * 4.5
                        own_n = int(self.owned_counts.get(u_en, 0))
                        if u_en in core_names_c:
                            if own_n in (2, 5, 8):
                                sc += 44.0
                            elif own_n == 0 and u_cost_c >= 4:
                                sc += 34.0
                            else:
                                sc += 26.0
                        elif u_en in comp_set:
                            sc += 28.0 if own_n in (2, 5, 8) else 13.0
                        for raw_it in (cu.get("items") or []):
                            cand_it = c_item_sc_map.get(str(raw_it))
                            if cand_it is not None:
                                it_bsc = float(cand_it.get("score") or 60.0)
                                it_rsn = str(cand_it.get("reason") or "")
                                if "off_comp_emblem" in it_rsn:
                                    sc -= 18.0
                                elif it_bsc >= 102.0:
                                    sc += 58.0
                                elif it_bsc >= 95.0:
                                    sc += 46.0 + min(8.0, (it_bsc - 95.0) * 1.0)
                                elif it_bsc >= 84.0:
                                    sc += 31.0 + (it_bsc - 84.0) * 1.35
                                elif it_bsc >= 68.0:
                                    sc += 16.0 + (it_bsc - 68.0) * 0.9
                                elif it_bsc >= 50.0:
                                    sc += 6.0 + (it_bsc - 50.0) * 0.55
                            else:
                                sc += 7.0
                        if has_live_me and cu.get("pos") and len(cu["pos"]) >= 2:
                            eta_c = _true_skirt_eta(float(cu["pos"][0]), float(cu["pos"][1]), float(tact_pos[0]), float(tact_pos[1]))
                            sc += max(0.0, 7.5 - eta_c * 2.2)
                        scored_cus.append((sc, cu))
                    scored_cus.sort(key=lambda x: -x[0])
                    chosen_cu = scored_cus[0][1]

                # 4) 360-degree Shortest-Intercept Snipe & Optimal CW/CCW Skirt Routing (~6 Hz tracking, 72/72 collision-free!)
                if chosen_cu and chosen_cu.get("pos") and self._rpc_ready() and self.rpc is not None:
                    cpos = chosen_cu["pos"]
                    tx, ty, tz = float(cpos[0]), float(cpos[1]), float(cpos[2])
                    if self._carousel_ring is not None and has_live_me:
                        cx, cy, r_ring, cz = self._carousel_ring
                        mx, my = float(tact_pos[0]), float(tact_pos[1])
                        cur_timer = parsed.get("timer")
                        if isinstance(cur_timer, int) and cur_timer >= 8:
                            self._carousel_final_phase = True
                        urgent_end = bool(getattr(self, "_carousel_final_phase", False)) and isinstance(cur_timer, int) and 0 < cur_timer <= 2
                        if urgent_end:
                            near_best = next(
                                (
                                    ocu for _sc, ocu in scored_cus
                                    if ocu.get("pos") and math.hypot(float(ocu["pos"][0]) - mx, float(ocu["pos"][1]) - my) <= 580.0
                                ),
                                chosen_cu,
                            )
                            chosen_cu = near_best
                            tx, ty, tz = float(chosen_cu["pos"][0]), float(chosen_cu["pos"][1]), float(chosen_cu["pos"][2])

                        lead_x, lead_y, t_lead, th_lead = _predict_lead(tx, ty, mx, my)
                        if not released:
                            # Pre-lean against the inner wall of our prison barrier facing P_lead so we burst out at t=0.00s!
                            if self.rpc.move_tactician(lead_x, lead_y, tz, min_interval_s=0.42, jitter=4.0):
                                act_tag = f"carousel_prelean_{chosen_cu.get('en_name')}"
                            sleep_s = 0.15
                        else:
                            th_me = math.atan2(my - cy, mx - cx)
                            r_me = math.hypot(mx - cx, my - cy)
                            d_th = math.atan2(math.sin(th_lead - th_me), math.cos(th_lead - th_me))
                            # Dive radially inward ONLY once aligned within +-39 deg (|d_th| <= 0.68) AND time-parametric path is clear!
                            dive_clear = abs(d_th) <= 0.68
                            if dive_clear:
                                for ocu in c_units:
                                    if ocu is chosen_cu or not ocu.get("pos") or len(ocu["pos"]) < 2:
                                        continue
                                    ox0, oy0 = float(ocu["pos"][0]), float(ocu["pos"][1])
                                    ro = max(180.0, math.hypot(ox0 - cx, oy0 - cy))
                                    tho = math.atan2(oy0 - cy, ox0 - cx)
                                    for frac in (0.20, 0.45, 0.70, 0.95):
                                        px_f = mx + (lead_x - mx) * frac
                                        py_f = my + (lead_y - my) * frac
                                        ak = tho + self._carousel_omega * (frac * t_lead)
                                        if math.hypot(px_f - (cx + ro * math.cos(ak)), py_f - (cy + ro * math.sin(ak))) < 112.0:
                                            dive_clear = False
                                            break
                                    if not dive_clear:
                                        break

                            if dive_clear or urgent_end:
                                if self.rpc.move_tactician(lead_x, lead_y, tz, min_interval_s=0.15, jitter=3.5):
                                    act_tag = f"carousel_snipe_{chosen_cu.get('en_name')}"
                                sleep_s = 0.14
                            else:
                                # Pick optimal CW vs CCW direction around safe outer skirt (1.36*R) minimizing true intercept time!
                                r_skirt = r_ring * 1.36
                                w_me = 530.0 / max(240.0, r_skirt)
                                th_u_now = math.atan2(ty - cy, tx - cx)
                                gap_ccw = (th_u_now - th_me) % (2.0 * math.pi)
                                gap_cw = (th_me - th_u_now) % (2.0 * math.pi)
                                t_ccw = gap_ccw / max(0.12, w_me - self._carousel_omega)
                                t_cw = gap_cw / max(0.12, w_me + self._carousel_omega)
                                step_dir = 1.0 if t_ccw <= t_cw else -1.0
                                th_step = th_me + (0.25 if r_me < 1.22 * r_ring else 0.58) * step_dir
                                sx = cx + r_skirt * math.cos(th_step)
                                sy = cy + r_skirt * math.sin(th_step)
                                if self.rpc.move_tactician(sx, sy, cz, min_interval_s=0.16, jitter=4.5):
                                    act_tag = f"carousel_skirt_{chosen_cu.get('en_name')}"
                                sleep_s = 0.14
                    elif self._carousel_ring is not None:
                        cx, cy, r_ring, cz = self._carousel_ring
                        cam = parsed.get("camera") or {}
                        cam_loc = cam.get("loc") if isinstance(cam, dict) else None
                        vx, vy = ((cam_loc[0] - cx, cam_loc[1] - cy) if (cam_loc and len(cam_loc) >= 2 and math.hypot(cam_loc[0] - cx, cam_loc[1] - cy) > 50.0) else (0.0, 1.0))
                        vlen = max(1e-6, math.hypot(vx, vy))
                        ux, uy = vx / vlen, vy / vlen
                        wx, wy = cx + ux * (r_ring * 1.38), cy + uy * (r_ring * 1.38)
                        lead_x, lead_y, _, _ = _predict_lead(tx, ty, wx, wy)
                        cos_ang = ((lead_x - cx) * ux + (lead_y - cy) * uy) / max(1e-6, math.hypot(lead_x - cx, lead_y - cy))
                        if cos_ang >= 0.65:
                            if self.rpc.move_tactician(lead_x, lead_y, tz, min_interval_s=0.18, jitter=4.0):
                                act_tag = f"carousel_snipe_{chosen_cu.get('en_name')}"
                            sleep_s = 0.16
                        else:
                            if self.rpc.move_tactician(wx, wy, cz, min_interval_s=0.45, jitter=6.0):
                                act_tag = f"carousel_ambush_{chosen_cu.get('en_name')}"
                            sleep_s = 0.22
                    else:
                        if self.rpc.move_tactician(tx, ty, tz, min_interval_s=0.25, jitter=5.0):
                            act_tag = f"carousel_rpc_{chosen_cu.get('en_name')}"
                        sleep_s = 0.22
                elif chosen_cu and chosen_cu.get("screen_xy"):
                    pt = chosen_cu["screen_xy"]
                    if int(pt[1]) >= 470:
                        tap(self.serial, pt[0], pt[1])
                        act_tag = f"carousel_live_{chosen_cu.get('en_name')}_{pt[0]}_{pt[1]}"
                    else:
                        tap(self.serial, 1170, 720)
                        act_tag = f"carousel_wait_front_{chosen_cu.get('en_name')}"
                    sleep_s = 0.35
                else:
                    carousel_pts = [
                        [1170, 700],
                        [1040, 680],
                        [1300, 680],
                        [1170, 540],
                    ]
                    pt = carousel_pts[self.carousel_step % len(carousel_pts)]
                    self.carousel_step += 1
                    tap(self.serial, pt[0], pt[1])
                    act_tag = f"carousel_walk_{pt[0]}_{pt[1]}"
                    sleep_s = 0.80
                self._log_tick(screen, act_tag, parsed, grab_ms=grab_ms)
                time.sleep(sleep_s)
                continue

            # ----------------------------------------------------------------
            # 10) Away Combat OR Home Board with Shop Closed (`bag=[25,38,50]`, `min(gear)>100`)
            # ----------------------------------------------------------------
            if screen == "away_combat":
                self.in_game_seen = True
                self.unknown_streak = 0
                round_changed = self._update_stage_smoothed(parsed.get("stage"))
                self._update_level_smoothed(parsed.get("level"))
                self._update_gold_smoothed(parsed.get("gold"), round_changed)
                if parsed.get("xp_text"):
                    self.xp_text = parsed["xp_text"]
                    self.xp_needed = _parse_xp_needed(self.xp_text)
                self._update_hp_smoothed(parsed.get("self_hp"))
                if parsed.get("alive_count"):
                    self.alive_count = parsed["alive_count"]
                if parsed.get("active_traits"):
                    self.last_active_traits = parsed["active_traits"]
                if parsed.get("scoreboard"):
                    self.last_scoreboard = parsed["scoreboard"]
                if parsed.get("source") != "memory" and (self.tick % 2 == 0 or round_changed):
                    self._sync_tft_log()

                # On TFT Mobile, when shop is CLOSED on home board, `bag` is dark slate [25,38,50]
                # (not gold!) while `gold_ocr` IS visible! Reopen shop whenever we are in planning
                # OR on a new stage we haven't opened the shop for yet (fixes 1-3 / 2-7 / 3-1 stall!).
                need_open_shop = (
                    parsed.get("gold") is not None
                    and (
                        self.log_tracker.current_phase == "planning"
                        or (self.stage is not None and self.stage != self.last_shop_open_stage)
                    )
                )
                if need_open_shop:
                    tap(self.serial, self.shop_bag[0], self.shop_bag[1])
                    self._log_tick(screen, "reopen_shop_from_closed_board", parsed, grab_ms=grab_ms)
                    time.sleep(0.55)
                    continue

                self._log_tick(screen, "wait_away_combat", parsed, grab_ms=grab_ms)
                time.sleep(2.5)
                continue

            # ----------------------------------------------------------------
            # 11) Active Home / Planning Board (Core Decision Loop!)
            # ----------------------------------------------------------------
            if screen == "planning_board":
                if parsed.get("stage") and parsed.get("level") is not None:
                    self.in_game_seen = True
                self.unknown_streak = 0
                self.planning_ticks += 1
                actions: List[str] = []

                # In OCR mode, shop must be open to read cards. In mode=memory, UE5 reads
                # shop[0..4]/gold/level/hp EVEN WITH SHOP CLOSED — so keep shop closed until we
                # actually need to buy, buy XP, or reroll!
                if parsed.get("source") != "memory" and not parsed["shop_open"]:
                    tap(self.serial, self.shop_bag[0], self.shop_bag[1])
                    actions.append("open_shop")
                    time.sleep(0.35)
                    t_re = time.perf_counter()
                    img2, buf2, w2, h2 = vision_ram.grab_frame_ram(self.serial)
                    if img2 is not None and buf2 is not None and w2 == vision_ram.EXPECTED_W:
                        grab_ms += (time.perf_counter() - t_re) * 1000.0
                        parsed = vision_ram.classify_and_parse(img2, buf2, w2, h2)
                    if parsed["screen"] != "planning_board":
                        self._log_tick(parsed["screen"], "+".join(actions) + "+screen_changed", parsed, grab_ms=grab_ms)
                        time.sleep(1.0)
                        continue

                # Track OCR reliability stats
                self.ocr_obs["planning_frames"] += 1
                if parsed.get("stage"):
                    self.ocr_obs["stage_ok"] += 1
                if parsed.get("gold") is not None:
                    self.ocr_obs["gold_ok"] += 1
                if parsed.get("level") is not None:
                    self.ocr_obs["level_ok"] += 1
                if parsed.get("self_hp") is not None:
                    self.ocr_obs["hp_ok"] += 1
                if parsed.get("active_traits"):
                    self.ocr_obs["traits_nonempty"] += 1
                for slot_c in parsed.get("shop") or []:
                    if not slot_c.get("bought"):
                        self.ocr_obs["shop_slots_total"] += 1
                        if slot_c.get("en_name"):
                            self.ocr_obs["shop_slots_matched"] += 1

                # Update sticky HUD state: trust exact UE5 memory directly, smooth OCR only
                is_mem = parsed.get("source") == "memory"
                if is_mem:
                    raw_st = parsed.get("stage")
                    round_changed = bool(raw_st and raw_st != self.stage)
                    if raw_st:
                        self.stage = raw_st
                        if round_changed:
                            self._on_new_round(raw_st)
                    # On Augment rounds (2-1, 3-2, 4-2), UE5 updates `stage` ~1-1.5s before `vm_augments` latches.
                    # Wait briefly (up to 3 ticks) before running shop buys/XP/rerolls so we never fire blocked rolls into the opening Augment modal!
                    enc_low_aug = str(parsed.get("encounter") or self.current_encounter or self.log_tracker.detected_encounter or "").lower()
                    if (
                        self.stage in ("2-1", "3-2", "4-2")
                        and self.stage not in self.augment_stages_picked
                        and self._aug_settle_waits < 3
                        and "noaugments" not in enc_low_aug
                        and "crescendo" not in enc_low_aug
                        and int(parsed.get("combat_status", 0) or 0) == 0
                    ):
                        self._aug_settle_waits += 1
                        time.sleep(0.55)
                        re_aug = self.mem_reader.parse_state(catalog=vision_ram.get_catalog()) if self.mem_reader is not None else None
                        if re_aug and re_aug.get("screen") == "augment_choice":
                            continue
                    if parsed["shop_open"] and self.stage is not None:
                        self.last_shop_open_stage = self.stage
                    self.timer = parsed.get("timer")
                    if parsed.get("gold") is not None:
                        self.gold = int(parsed["gold"])
                    if parsed.get("level") is not None:
                        self.level = int(parsed["level"])
                    if parsed.get("xp_text"):
                        self.xp_text = parsed["xp_text"]
                        self.xp_needed = _parse_xp_needed(self.xp_text)
                    if parsed.get("self_hp") is not None:
                        new_hp = int(parsed["self_hp"])
                        raw_mag = int(parsed.get("streak", 0) or 0)
                        is_pvp_st = bool(
                            raw_st
                            and raw_st not in PVE_STAGES
                            and not str(raw_st).endswith("-4")
                            and not str(raw_st).startswith("1-")
                        )
                        if is_pvp_st and raw_st == self._last_pvp_stage and not self._pvp_scored and self._pvp_start_hp is not None:
                            if new_hp < self._pvp_start_hp:
                                self.win_streak = -max(1, raw_mag or 1)
                                self._pvp_scored = True
                        if self._last_pvp_stage and raw_st and raw_st != self._last_pvp_stage and not self._pvp_scored and self._pvp_start_hp is not None:
                            if new_hp < self._pvp_start_hp:
                                self.win_streak = -max(1, raw_mag or 1)
                            else:
                                self.win_streak = max(1, raw_mag or 1)
                            self._pvp_scored = True
                        if is_pvp_st and raw_st != self._last_pvp_stage:
                            self._last_pvp_stage = raw_st
                            self._pvp_start_hp = new_hp
                            self._pvp_scored = False
                        if raw_mag > 0 and self.win_streak != 0:
                            self.win_streak = (-1 if self.win_streak < 0 else 1) * raw_mag
                        if round_changed or self._round_start_hp is None:
                            self._round_start_hp = new_hp
                        self.hp = new_hp
                    self.team_size = int(parsed.get("team_size", 0) or 0)
                    self.team_size_max = int(parsed.get("team_size_max", 0) or 0)
                    self.streak = int(parsed.get("streak", 0) or 0)
                    self.combat_status = int(parsed.get("combat_status", 0) or 0)
                    if parsed.get("items") is not None:
                        self.held_items = [str(x) for x in parsed.get("items") if x]
                    if parsed.get("board_grid"):
                        self.board_grid_ptr = parsed.get("board_grid")
                    if parsed.get("bench_grid"):
                        self.bench_grid_ptr = parsed.get("bench_grid")
                    if parsed.get("board_slots"):
                        self.board_slots_live = {int(s["slot"]): s for s in parsed["board_slots"] if "slot" in s}
                    if parsed.get("bench_slots"):
                        self.bench_slots_live = {int(s["slot"]): s for s in parsed["bench_slots"] if "slot" in s}
                    if parsed.get("buff_slots") is not None:
                        self.buff_slots_live = list(parsed.get("buff_slots") or [])
                    if parsed.get("encounter"):
                        self.current_encounter = str(parsed["encounter"])
                    if parsed.get("item_actors") is not None:
                        self.item_actors_live = list(parsed.get("item_actors") or [])
                    if parsed.get("loots") is not None:
                        self.loots_live = list(parsed.get("loots") or [])
                    if parsed.get("carousel_units") is not None:
                        self.carousel_units_live = list(parsed.get("carousel_units") or [])
                    if parsed.get("units"):
                        self._sync_units_from_memory(parsed["units"])
                    if parsed.get("scoreboard"):
                        self.last_scoreboard = parsed["scoreboard"]
                        local_row = next((r for r in parsed["scoreboard"] if r.get("is_local")), None)
                        if local_row is not None and local_row.get("bench_size") is not None:
                            self.bench_size_mem = int(local_row["bench_size"])
                    if parsed.get("alive_count"):
                        self.alive_count = int(parsed["alive_count"])
                else:
                    round_changed = self._update_stage_smoothed(parsed.get("stage"))
                    if parsed["shop_open"] and self.stage is not None:
                        self.last_shop_open_stage = self.stage
                    self.timer = parsed.get("timer")
                    self._update_gold_smoothed(parsed.get("gold"), round_changed)
                    self._update_level_smoothed(parsed.get("level"))
                    if parsed.get("xp_text"):
                        self.xp_text = parsed["xp_text"]
                        self.xp_needed = _parse_xp_needed(self.xp_text)
                    if not parsed["shop_open"]:
                        self._update_hp_smoothed(parsed.get("self_hp"))
                        if parsed.get("alive_count"):
                            self.alive_count = int(parsed["alive_count"])
                        if parsed.get("scoreboard"):
                            self.last_scoreboard = parsed["scoreboard"]
                if parsed.get("active_traits"):
                    self.last_active_traits = parsed["active_traits"]

                # Sync TFT.log mid-match ONLY in OCR fallback mode; in memory mode tft_state already provides 100% live RAM state (sync TFT.log once on match exit).
                if not is_mem and (self.planning_ticks % 2 == 1 or not self.maintained_this_round):
                    self._sync_tft_log()

                # Cache freshly OCR'd shop cards for selective skip on unchanged ticks
                if parsed["shop_open"] and parsed.get("shop"):
                    self._cached_shop = list(parsed["shop"])
                    self._cached_shop_stage = self.stage
                    self._shop_dirty = False

                # R&D #265: Pre-Shop Orb Sweep — collect loot orbs FIRST before select_comp, shop buys, XP, rerolls, & item slams!
                # Ensures we always see real post-orb gold, free champions, & components/anvils before spending gold or filling bench.
                if self._in_planning_phase() and not self.dry_run:
                    _st_pre_o = self.stage or "1-2"
                    _snum_pre_o, _rnum_pre_o = parse_stage(_st_pre_o, self.level)
                    _aug_grace_pre = 42 if is_mem else 25
                    _await_aug_pre = (
                        _st_pre_o in ("2-1", "3-2", "4-2")
                        and _st_pre_o not in self.augment_stages_picked
                        and self.timer is not None
                        and self.timer >= _aug_grace_pre
                    )
                    if self._collect_loot_orbs(_st_pre_o, _snum_pre_o, _rnum_pre_o, _await_aug_pre, actions):
                        # If orb pickup popped an armory/augment modal, yield immediately to handle it cleanly next tick!
                        if is_mem and self.mem_reader is not None:
                            _d_post_o = self.mem_reader.read_raw()
                            if _d_post_o and (_d_post_o.get("augments") or _d_post_o.get("armory_visible")):
                                self._log_tick(screen, "+".join(actions), parsed, grab_ms=grab_ms)
                                time.sleep(0.35)
                                continue
                    # R&D #266: Open bench Component/Completed/Artifact Anvils IMMEDIATELY after orb pickup
                    # (BEFORE select_comp, shop buys, XP, rerolls, & item crafting!) so we see the real
                    # Emblem/Artifact/Component from the anvil before spending gold or slamming items!
                    if (
                        is_mem
                        and self.bench_anvils_live
                        and not _await_aug_pre
                        and self._rpc_ready()
                        and self.rpc is not None
                    ):
                        _anv_pre = self.bench_anvils_live[0]
                        if _anv_pre.get("actor") and self.rpc.shop_sell(_anv_pre["actor"]):
                            time.sleep(0.20)
                            self.bench_anvils_live.pop(0)
                            actions.append(f"open_anvil[{_anv_pre['en_name']}]")
                            self._log_tick(screen, "+".join(actions), parsed, grab_ms=grab_ms)
                            continue

                # Run TFTBrain decision engine
                shop_cards = parsed.get("shop") or []
                brain_state = self._build_brain_state(shop_cards, self.last_active_traits or parsed.get("active_traits") or [])
                decision = self.brain.plan_shop_actions(brain_state)
                self.current_comp = decision["target_comp"]

                # A) Execute selected shop buys (open shop on-demand in memory mode!)
                # Guard against double-counting a failed tap on the exact same (shop_version, slot, unit)
                buy_slots = [int(s) for s in (decision.get("buy_slots") or []) if 0 <= int(s) < 5]
                valid_buy_slots: List[int] = []
                if buy_slots and (parsed["shop_open"] or is_mem):
                    for s in buy_slots:
                        card = next((c for c in shop_cards if c.get("slot") == s), None)
                        cname = (card.get("en_name") if card else None) or f"slot{s}"
                        ccost = int((card.get("cost") if card and card.get("cost") is not None else 1))
                        sig = (self._shop_version, s, cname)
                        if sig in self._tapped_slots_this_shop:
                            continue
                        if self.gold is not None and self.gold < ccost:
                            continue
                        valid_buy_slots.append(s)

                # Pre-compute whether we also need shop open for XP or reroll
                xp_clicks_plan = int(decision.get("xp_clicks") or 0)
                can_xp_plan = bool(parsed.get("can_buy_xp", True)) if is_mem else True
                want_xp_now = bool(decision.get("should_buy_xp") and xp_clicks_plan > 0 and can_xp_plan and (self.gold is None or self.gold >= 4))
                in_home_combat_pre = not self._in_planning_phase()
                emergency_pre = self.hp is not None and self.hp <= 28
                stabilize_pre = self.hp is not None and self.hp <= 55
                roll_floor_plan = max(0, int(decision.get("interest_floor") or 0))
                excess_rolls_pre = max(0, (int(self.gold) - roll_floor_plan) // 2) if self.gold is not None else 0
                # R&D #235: Never die at <=28 HP sitting on unspent gold (e.g. #105 6-1 dying at 11 HP with 16g
                # unspent because rerolls_this_round hit 15 before orb/sell gold arrived!); emergency cap = 30 rolls.
                max_rolls_pre = max(
                    30 if emergency_pre else (12 if (self.level is not None and self.level >= 8) else (10 if stabilize_pre else 6)),
                    min(24, self.rerolls_this_round + excess_rolls_pre),
                )
                can_roll_pre = bool(parsed.get("can_reroll", True)) if is_mem else True
                if is_mem and can_roll_pre and self.gold is not None and self.gold < 2:
                    self.free_rerolls_est = max(self.free_rerolls_est, 1)
                bench_used_pre = sum(1 for x in self.bench_slots if x is not None)
                # Hard guard: NEVER burn gold rolling on a 9/9 full bench (would roll right past Ahri/Swain/Mel!)
                # unless we have >= 2 live merge-ready stacks (2, 5, or 8 copies) that can auto-merge from shop!
                live_pairs_cnt = sum(1 for cnt in self.owned_counts.values() if cnt in (2, 5, 8))
                bench_needs_sell_first = (
                    bench_used_pre >= 9
                    and not in_home_combat_pre
                    and (self.sell_attempts_this_round < 2 or live_pairs_cnt < 2)
                )
                using_free_roll_now = bool(decision.get("using_free_reroll") and self.free_rerolls_est > 0)
                want_roll_now = bool(
                    decision.get("should_reroll")
                    and can_roll_pre
                    and not bench_needs_sell_first
                    and not in_home_combat_pre
                    and self.rerolls_this_round < max_rolls_pre
                    and (
                        self.gold is None
                        or (using_free_roll_now and self.gold >= 3)
                        or self.gold >= max(2, roll_floor_plan + 2)
                    )
                )

                if self.rpc is not None:
                    self.rpc.set_timer_hint(self.timer)
                # Natural human reaction pause at the very start of a new planning round when timer is generous
                if (
                    not getattr(self, "_round_reaction_paused", False)
                    and self._in_planning_phase()
                    and (self.timer is None or self.timer >= 15)
                    and (valid_buy_slots or want_xp_now or want_roll_now)
                ):
                    self._round_reaction_paused = True
                    time.sleep(random.triangular(0.65, 1.45, 0.95))
                # In memory mode: if UE5 RPC bridge is ready, shop actions run directly via ProcessEvent
                # without needing to toggle shop UI; otherwise open shop on-demand!
                use_rpc_now = self._rpc_ready() and is_mem
                shop_is_open_now = bool(parsed["shop_open"])
                if is_mem and not use_rpc_now:
                    if valid_buy_slots or want_xp_now or want_roll_now:
                        if not shop_is_open_now:
                            shop_is_open_now = self._set_shop_open(True)
                    elif shop_is_open_now:
                        self._set_shop_open(False)
                        shop_is_open_now = False

                self._just_bought_this_tick = set()
                buy_failed_this_tick = False
                if (shop_is_open_now or use_rpc_now) and valid_buy_slots:
                    # R&D #266: Pre-Buy 9/9 Bench Free-Up! If bench is 9/9 full and a shop buy won't auto-merge,
                    # sell 1 off-comp 1* non-pair unitemized bench unit BEFORE shop_buy so 4/5-cost carries buy cleanly on tick 1!
                    if is_mem and self._mem_units_synced and self._is_bench_full() and self._in_planning_phase():
                        _needs_slot_buy = any(
                            (self.owned_counts.get(str((next((c for c in shop_cards if c.get("slot") == _bs), None) or {}).get("en_name") or ""), 0) % 3) != 2
                            for _bs in valid_buy_slots
                        )
                        if _needs_slot_buy:
                            _cid_pb = self.current_comp or ""
                            _call_pb = (self.brain.comp_unit_sets.get(_cid_pb) or {}).get("all", set())
                            _crec_pb = self.brain.comp_by_id.get(_cid_pb, {})
                            _core_pb = {
                                (_crec_pb.get("main_carry") or {}).get("en_name", ""),
                                (_crec_pb.get("main_tank") or {}).get("en_name", ""),
                                (_crec_pb.get("secondary_carry") or {}).get("en_name", ""),
                            }
                            _cand_pb: Optional[Tuple[int, int, Dict[str, Any]]] = None
                            for _bi_p, _bu_p in enumerate(self.bench_slots):
                                if _bu_p is None or _bu_p.get("immovable") or (_bu_p.get("items") or []):
                                    continue
                                _un_p = str(_bu_p.get("en_name") or "")
                                _st_p = int(_bu_p.get("stars") or 1)
                                _cs_p = int(_bu_p.get("cost") or 1)
                                if _st_p >= 2 or _cs_p >= 4 or _un_p in _core_pb or _un_p in _call_pb or (self.owned_counts.get(_un_p, 0) % 3) == 2:
                                    continue
                                if _cand_pb is None or _cs_p < _cand_pb[0]:
                                    _cand_pb = (_cs_p, _bi_p, _bu_p)
                            if _cand_pb is not None:
                                _, _sbi_p, _sbu_p = _cand_pb
                                if self._sell_bench_op(_sbi_p, _sbu_p):
                                    self.bench_slots[_sbi_p] = None
                                    self._recompute_owned_counts()
                                    if isinstance(self.gold, int):
                                        self.gold += int(_sbu_p.get("cost") or 1)
                                    actions.append(f"pre_buy_clear[{_sbu_p.get('en_name')}]")
                                    time.sleep(0.14)
                    if valid_buy_slots:
                        if use_rpc_now and self.rpc is not None:
                            for s in valid_buy_slots:
                                self.rpc.shop_buy(s)
                        else:
                            buy_pts = [(self.shop_xs[s], self.shop_y) for s in valid_buy_slots]
                            tap_chain(self.serial, buy_pts, delay_s=0.12)

                        # In mode=memory, verify which slots were ACTUALLY bought so animation/lag never
                        # permanently blacklists an unbought card or hallucinates bench units!
                        post_shop_empty: Optional[set] = None
                        post_buy_state: Optional[Dict[str, Any]] = None
                        if is_mem and self.mem_reader is not None:
                            time.sleep(0.18)
                            post_buy_state = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                            if post_buy_state and isinstance(post_buy_state.get("shop"), list):
                                post_shop_empty = {
                                    int(sc.get("slot", -1))
                                    for sc in post_buy_state["shop"]
                                    if sc.get("bought") or not (sc.get("en_name") or "").strip()
                                }
                                if not all(s in post_shop_empty for s in valid_buy_slots):
                                    # Extra 140ms settle poll for Wi-Fi ADB / round-start replication before marking retry
                                    time.sleep(0.14)
                                    post_buy_state2 = self.mem_reader.parse_state(catalog=vision_ram.get_catalog())
                                    if post_buy_state2 and isinstance(post_buy_state2.get("shop"), list):
                                        post_buy_state = post_buy_state2
                                        post_shop_empty = {
                                            int(sc.get("slot", -1))
                                            for sc in post_buy_state["shop"]
                                            if sc.get("bought") or not (sc.get("en_name") or "").strip()
                                        }
                                if isinstance(post_buy_state.get("gold"), int) and post_buy_state["gold"] >= 0:
                                    self.gold = int(post_buy_state["gold"])
                                if post_buy_state.get("team_size") is not None:
                                    self.team_size = int(post_buy_state.get("team_size") or 0)

                        bought_labels = []
                        for s in valid_buy_slots:
                            card = next((c for c in shop_cards if c.get("slot") == s), None)
                            cname = (card.get("en_name") if card else None) or f"slot{s}"
                            ccost = int((card.get("cost") if card and card.get("cost") is not None else 1))
                            if post_shop_empty is not None and s not in post_shop_empty:
                                # Tap did not register (e.g. shop slide-in animation) -> leave retryable!
                                continue
                            self._tapped_slots_this_shop.add((self._shop_version, s, cname))
                            if card and card.get("en_name"):
                                self._record_bench_purchase(card["en_name"], ccost)
                                self._just_bought_this_tick.add(card["en_name"])
                            if post_shop_empty is None and self.gold is not None:
                                self.gold = max(0, self.gold - ccost)
                            bought_labels.append(cname)
                        if bought_labels:
                            if post_buy_state and post_buy_state.get("units"):
                                # Immediately attach real UE5 actor pointers to newly bought units for same-tick Server_MoveActor deploy!
                                self._sync_units_from_memory(post_buy_state["units"])
                            self.new_buys_pending_deploy = True
                            self._shop_dirty = True
                            actions.append(f"buy[{','.join(bought_labels)}]")
                        else:
                            buy_failed_this_tick = True
                            actions.append("buy_retry_next_tick")

                # B) Execute Buy XP clicks (allow up to 22 fast RPC clicks to finish Lv8->Lv9/Lv10 in a single tick; NEVER roll mid-leveling!)
                raw_xp_wanted = int(decision.get("xp_clicks") or 0)
                xp_clicks = raw_xp_wanted
                can_xp = bool(parsed.get("can_buy_xp", True)) if is_mem else True
                xp_cost_each = 3 if any("upward mobility" in str(a).lower() for a in self.held_augments) else 4
                still_mid_leveling = False
                if decision.get("should_buy_xp") and xp_clicks > 0 and can_xp and self._in_planning_phase():
                    max_cap = 1 if self.gold is None else (22 if use_rpc_now else 4)
                    xp_clicks = min(xp_clicks, max_cap)
                    if self.gold is not None:
                        xp_clicks = min(xp_clicks, self.gold // xp_cost_each)
                    still_mid_leveling = xp_clicks < raw_xp_wanted
                    if xp_clicks > 0:
                        if use_rpc_now and self.rpc is not None:
                            for _ in range(xp_clicks):
                                self.rpc.shop_exp()
                        else:
                            tap_chain(
                                self.serial,
                                [(self.buy_xp_pt[0], self.buy_xp_pt[1])] * xp_clicks,
                                delay_s=0.12,
                            )
                        if self.gold is not None:
                            self.gold = max(0, self.gold - xp_clicks * xp_cost_each)
                        xp_per_c = 6 if any("level up" in str(a).lower() for a in self.held_augments) else 4
                        if self.xp_needed is not None and xp_clicks * xp_per_c >= self.xp_needed:
                            next_lv_est = int((self.level or 5) + 1)
                            # R&D #209: Level-up opens a new board slot mid-round! Immediately unlock board
                            # optimization and refresh team_size_max so opt_board deploys our strongest unique
                            # unit in the SAME tick instead of letting TFT auto-deploy bench[0] (e.g. dup Viego 1* at #88 5-1).
                            self.level = max(int(self.level or 1), next_lv_est)
                            self.team_size_max = max(int(self.team_size_max or 0), self.level)
                            self.board_optimized_this_round = False
                            self.fill_attempts_this_round = 0
                            if use_rpc_now and self.mem_reader is not None:
                                time.sleep(0.15)
                                lv_chk = self.mem_reader.read_raw()
                                if lv_chk:
                                    lv_live = int(lv_chk.get("level") or 0)
                                    tsm_live = int(lv_chk.get("team_size_max") or 0)
                                    if lv_live > self.level:
                                        self.level = lv_live
                                    if tsm_live > 0:
                                        self.team_size_max = max(self.team_size_max, tsm_live)
                            if any("upward mobility" in str(a).lower() for a in self.held_augments):
                                self.free_rerolls_est += 2
                            if any("shopping spree" in str(a).lower() for a in self.held_augments):
                                self.free_rerolls_est += int((self.level or 5) + 2)
                            if next_lv_est == 8 and any("epic rolldown" in str(a).lower() for a in self.held_augments):
                                self.free_rerolls_est += 20
                            if next_lv_est == 9 and any("max build" in str(a).lower() for a in self.held_augments):
                                self.free_rerolls_est += 3
                        actions.append(f"buy_xp_x{xp_clicks}")

                # C) Execute Reroll (fast-cycle immediately to read the refreshed shop!)
                # Gate non-emergency rerolls on planning phase AND wait until XP leveling finishes (never roll at Lv7 mid-Lv8 push!).
                in_home_combat = not self._in_planning_phase()
                # Live Combat HP/Mana Diagnostics (frontline collapse detection from TFTHealthBarViewModel!)
                if in_home_combat and is_mem and self._mem_units_synced:
                    front_us = [self.board_grid[r][c] for r in (2, 3) for c in range(7) if self.board_grid[r][c] is not None and not self.board_grid[r][c].get("immovable")]
                    back_us = [self.board_grid[r][c] for r in (0, 1) for c in range(7) if self.board_grid[r][c] is not None and not self.board_grid[r][c].get("immovable")]
                    if front_us and back_us and all(u.get("max_hp") for u in front_us):
                        dead_front = sum(1 for u in front_us if float(u.get("hp") or 0.0) <= 0.1)
                        healthy_back = [u for u in back_us if float(u.get("max_hp") or 0.0) > 0 and (float(u.get("hp") or 0.0) / float(u["max_hp"])) >= 0.45]
                        if dead_front >= max(1, len(front_us) - 1) and len(healthy_back) >= 1:
                            self._recent_combat_diag = {
                                "stage": self.stage,
                                "frontline_collapse": True,
                                "dead_front": dead_front,
                                "total_front": len(front_us),
                            }
                # In-Combat Interest Lock: if gold is 9/19/29/39/49 during combat, sell 1 junk 1* off-comp bench unit for +1g interest!
                if (
                    in_home_combat
                    and is_mem
                    and self._mem_units_synced
                    and isinstance(self.gold, int)
                    and 9 <= self.gold < 50
                    and (self.gold % 10) == 9
                    and not any("cluttered mind" in str(a).lower() for a in self.held_augments)
                ):
                    comp_id_ic = self.current_comp or ""
                    comp_all_ic = (self.brain.comp_unit_sets.get(comp_id_ic) or {}).get("all", set())
                    best_ic_sell: Optional[Tuple[int, int, Dict[str, Any]]] = None
                    for bi_c, bu_c in enumerate(self.bench_slots):
                        if bu_c is None or bu_c.get("immovable") or (bu_c.get("items") or []):
                            continue
                        nm_c = str(bu_c.get("en_name") or "")
                        st_c = int(bu_c.get("stars") or 1)
                        cost_c = int(bu_c.get("cost") or 1)
                        if st_c >= 2 or cost_c >= 4 or nm_c in comp_all_ic or (self.owned_counts.get(nm_c, 0) % 3) == 2:
                            continue
                        if best_ic_sell is None or cost_c < best_ic_sell[0]:
                            best_ic_sell = (cost_c, bi_c, bu_c)
                    if best_ic_sell is not None:
                        _, s_bic, s_buc = best_ic_sell
                        if self._sell_bench_op(s_bic, s_buc):
                            self.bench_slots[s_bic] = None
                            self.gold = int(self.gold) + int(s_buc.get("cost") or 1)
                            actions.append(f"combat_interest_sell[{s_buc.get('en_name')}->g{self.gold}]")
                emergency_now = self.hp is not None and self.hp <= 28
                stabilize_now = self.hp is not None and self.hp <= 55
                excess_rolls_now = max(0, (int(self.gold) - roll_floor_plan) // 2) if self.gold is not None else 0
                # R&D #235: Match emergency cap = 30 rolls & count remaining excess_rolls relative to rerolls_this_round.
                max_rolls_round = max(
                    30 if emergency_now else (12 if (self.level is not None and self.level >= 8) else (10 if stabilize_now else 6)),
                    min(24, self.rerolls_this_round + excess_rolls_now),
                )
                can_roll = bool(parsed.get("can_reroll", True)) if is_mem else True
                # R&D #255: Fast-Finish Pre-Combat Guard — NEVER miss equipping items / deploying units before combat!
                # 1) On post-PvE / orb-drop rounds, sweep PvE orbs & open bench anvils FIRST (unlocks extra gold + items early!)
                # 2) Once planning timer <= 7-9s with pending items/anvils/deploy, PAUSE rerolling immediately so
                #    `_deploy_and_maintain_board` deploys units, transfers holder items, and slams ALL items cleanly by tmr=5-7s!
                has_unclaimed_orbs_or_anvils = (
                    is_mem
                    and not in_home_combat
                    and (
                        (bool(self.loots_live) and self.orb_pickup_attempts_this_round < 2 and (self.timer is None or self.timer >= 11))
                        or bool(self.bench_anvils_live)
                    )
                )
                has_pending_equip_or_deploy = (
                    (not self.items_slammed_this_round and (len(self.held_items) >= 1 or bool(self.bench_anvils_live)))
                    or self.new_buys_pending_deploy
                    or (self.team_size_max > 0 and self.team_size < self.team_size_max)
                )
                item_deadline_sec = 9 if (len(self.held_items) >= 2 or bool(self.bench_anvils_live)) else 7
                defer_roll_for_precombat_finish = (
                    has_unclaimed_orbs_or_anvils
                    or (
                        self.timer is not None
                        and self.timer <= item_deadline_sec
                        and has_pending_equip_or_deploy
                    )
                )
                did_reroll = False
                if (
                    (shop_is_open_now or use_rpc_now)
                    and decision.get("should_reroll")
                    and not still_mid_leveling
                    and not defer_roll_for_precombat_finish
                    and can_roll
                    and not buy_failed_this_tick
                    and not bench_needs_sell_first
                    and not in_home_combat
                    and (not is_mem or self.rerolls_this_round == 0 or any(c.get("en_name") or c.get("raw_text") for c in shop_cards))
                    and self.rerolls_this_round < max_rolls_round
                    and (
                        self.gold is None
                        or (using_free_roll_now and self.gold >= 3)
                        or self.gold >= max(2, roll_floor_plan + 2)
                    )
                ):
                    gold_before_roll = self.gold
                    pre_roll_ids = tuple(str(c.get("apiName") or c.get("en_name") or "") for c in shop_cards)
                    if use_rpc_now and self.rpc is not None:
                        self.rpc.shop_roll()
                    else:
                        tap(self.serial, self.reroll_pt[0], self.reroll_pt[1])
                    roll_confirmed = True
                    if use_rpc_now and self.mem_reader is not None:
                        time.sleep(0.10)
                        ra_rl = self.mem_reader.read_raw()
                        if ra_rl and isinstance(ra_rl.get("gold"), int) and ra_rl["gold"] >= 0:
                            new_g_rl = int(ra_rl["gold"])
                            post_roll_ids = tuple(str((s or {}).get("id") or "") for s in (ra_rl.get("shop") or []))
                            if (
                                gold_before_roll is not None
                                and new_g_rl == gold_before_roll
                                and len(post_roll_ids) == len(pre_roll_ids)
                                and post_roll_ids == pre_roll_ids
                            ):
                                roll_confirmed = False
                            else:
                                self.gold = new_g_rl
                                if gold_before_roll is not None and self.gold < gold_before_roll:
                                    self.free_rerolls_est = 0
                                elif self.free_rerolls_est > 0:
                                    self.free_rerolls_est -= 1
                        elif self.gold is not None and not using_free_roll_now:
                            self.gold = max(0, self.gold - 2)
                    elif self.gold is not None:
                        if using_free_roll_now and self.free_rerolls_est > 0:
                            self.free_rerolls_est -= 1
                        else:
                            self.gold = max(0, self.gold - 2)
                    if roll_confirmed:
                        self.rerolls_this_round += 1
                        did_reroll = True
                        self._shop_dirty = True
                        self._tapped_slots_this_shop = set()
                        self._shop_version += 1
                        actions.append(f"reroll_{self.rerolls_this_round}")

                # C2) R&D #178: Auto Shop Lock / Unlock via Server_ShopLock RPC
                if use_rpc_now and self.rpc is not None and not did_reroll:
                    shop_locked_now = bool(parsed.get("shop_locked", False))
                    want_lock_shop = bool(decision.get("should_lock_shop", False))
                    if want_lock_shop and not shop_locked_now:
                        if self.rpc.shop_lock(True):
                            lock_tgts = list(decision.get("shop_lock_targets") or [])
                            tag_lk = ",".join(lock_tgts[:2]) or "core"
                            actions.append(f"rpc_shop_lock[{tag_lk}]")
                            print(
                                f"[smart] SHOP LOCKED via RPC ({self.stage}, g={self.gold}): targets={lock_tgts}",
                                flush=True,
                            )
                    elif (not want_lock_shop) and shop_locked_now and not valid_buy_slots:
                        if self.rpc.shop_lock(False):
                            actions.append("rpc_shop_unlock")

                pos_log: Optional[Dict[str, Any]] = None
                scout_report: Optional[Dict[str, Any]] = None

                # D) Periodic Board Maintenance (Deploy + Items + Orbs + Scouting)
                # Flush bench even mid-rolldown if >= 6 slots filled so bench_full never locks out 4-cost carries!
                bench_used = sum(1 for x in self.bench_slots if x is not None)
                stage_now = self.stage or "1-2"
                s_num_now, r_num_now = parse_stage(stage_now, self.level)
                orbs_due = (
                    (
                        is_mem
                        and bool(self.loots_live)
                        and self.orb_pickup_attempts_this_round < 5
                        and not in_home_combat
                    )
                    or (
                        not is_mem
                        and not self.orbs_swept_this_round
                        and (stage_now in PVE_STAGES or stage_now in POST_PVE_STAGES)
                    )
                )
                items_due = (
                    (is_mem and bool(self.bench_anvils_live) and not in_home_combat)
                    or (
                        (bool(self.item_slots) or bool(self.item_actors_live))
                        and s_num_now >= 2
                        and not self.items_slammed_this_round
                        and not in_home_combat
                        and (
                            (is_mem and len(self.held_items) >= 1)
                            or stage_now in ITEM_SLAM_ROUNDS
                        )
                    )
                )
                is_pvp_now_outer = (s_num_now >= 2 and r_num_now not in (4, 7))
                want_late_rescout_outer = (
                    is_mem
                    and is_pvp_now_outer
                    and self.scouted_this_round
                    and self.timer is not None
                    and (
                        (s_num_now >= 3 and not self._late_scouted_this_round and 4 <= self.timer <= 8)
                        or (self.alive_count is not None and self.alive_count <= 3 and not self._final_scouted_this_round and 2 <= self.timer <= 3)
                    )
                )
                scout_due = (
                    s_num_now >= 2
                    and self._in_planning_phase()
                    and (
                        want_late_rescout_outer
                        or (
                            not self.scouted_this_round
                            and (
                                is_mem
                                or (
                                    (stage_now in SCOUT_ROUNDS or (self.enemy_scout_summary.get("last_scout_stage") is None and r_num_now >= 3))
                                    and (self.timer is None or self.timer >= 10)
                                )
                            )
                        )
                    )
                )
                under_deployed_now = (
                    self.team_size_max > 0
                    and self.team_size < self.team_size_max
                    and self._in_planning_phase()
                    and (self.new_buys_pending_deploy or self.fill_attempts_this_round < 2)
                )
                if under_deployed_now and not self.new_buys_pending_deploy:
                    self.fill_attempts_this_round += 1
                gold_gap_outer = (
                    (10 - (self.gold % 10))
                    if (self.gold is not None and 1 <= self.gold <= 49 and (self.gold % 10) != 0)
                    else 99
                )
                comp_all_outer = (self.brain.comp_unit_sets.get(self.current_comp or "") or {}).get("all", set())
                max_econ_outer = 5 if (self.level is not None and self.level <= 8) else 4
                comp_rec_outer = self.brain.comp_by_id.get(self.current_comp or "", {})
                core_outer = {
                    (comp_rec_outer.get("main_carry") or {}).get("en_name", ""),
                    (comp_rec_outer.get("main_tank") or {}).get("en_name", ""),
                    (comp_rec_outer.get("secondary_carry") or {}).get("en_name", ""),
                }
                is_reroll_outer = "reroll" in str(comp_rec_outer.get("tempo_profile") or "").lower()
                offcomp_bench_gold_outer = sum(
                    (int(b.get("cost") or 1) * 3 - (1 if int(b.get("cost") or 1) >= 2 else 0))
                    if b.get("stars", 1) >= 2
                    else int(b.get("cost") or 1)
                    for b in self.bench_slots
                    if b is not None
                    and b.get("en_name") not in self._just_bought_this_tick
                    and (
                        (
                            b.get("stars", 1) == 1
                            and int(b.get("cost") or 1) <= max_econ_outer
                            and b.get("en_name") not in comp_all_outer
                            and self.owned_counts.get(b.get("en_name") or "", 1) < 2
                        )
                        or (
                            s_num_now >= 3
                            and b.get("stars", 1) == 2
                            and int(b.get("cost") or 9) <= 2
                            and b.get("en_name") not in comp_all_outer
                        )
                        or (
                            s_num_now >= 3
                            and not is_reroll_outer
                            and b.get("stars", 1) == 1
                            and b.get("en_name") not in core_outer
                            and (
                                (int(b.get("cost") or 9) <= 2 and self.owned_counts.get(b.get("en_name") or "", 1) in (4, 5))
                                or (s_num_now >= 4 and int(b.get("cost") or 9) <= 4 and self.owned_counts.get(b.get("en_name") or "", 1) in (4, 5))
                            )
                        )
                    )
                )
                comp_late_outer = (self.brain.comp_unit_sets.get(self.current_comp or "") or {}).get("late", set())
                core_deficit_sell_due = (
                    not in_home_combat
                    and s_num_now >= 3
                    and self.gold is not None
                    and self.sell_attempts_this_round < 3
                    and any(
                        not sc_o.get("bought")
                        and 1 <= (int(sc_o.get("cost") or 0) - self.gold) <= 6
                        and (
                            (
                                int(self.owned_counts.get(sc_o.get("en_name") or "", 0)) in (2, 8)
                                and ((sc_o.get("en_name") or "") in core_outer or ((sc_o.get("en_name") or "") in comp_late_outer and int(sc_o.get("cost") or 0) >= 4))
                            )
                            or (
                                s_num_now >= 4
                                and (self.hp is not None and self.hp <= 38)
                                and int(self.owned_counts.get(sc_o.get("en_name") or "", 0)) == 0
                                and int(sc_o.get("cost") or 0) >= 4
                                and (sc_o.get("en_name") or "") in core_outer
                            )
                        )
                        for sc_o in shop_cards
                    )
                )
                lv4_21_gap_outer = (
                    (4 - self.gold)
                    if (
                        self.stage == "2-1"
                        and self.level == 3
                        and self.gold is not None
                        and 1 <= self.gold <= 3
                        and any(cnt >= 3 for cnt in self.owned_counts.values())
                        and len(self.owned_counts) >= 4
                    )
                    else 99
                )
                econ_sell_due = (
                    not in_home_combat
                    and 2 <= s_num_now <= 6
                    and (
                        (1 <= gold_gap_outer <= 9 and offcomp_bench_gold_outer >= gold_gap_outer)
                        or (1 <= lv4_21_gap_outer <= 3 and offcomp_bench_gold_outer >= lv4_21_gap_outer)
                        or (s_num_now >= 4 and self.hp is not None and self.hp <= 34 and self.gold is not None and self.gold < 8 and offcomp_bench_gold_outer >= 2)
                    )
                    and self.sell_attempts_this_round < 2
                )
                need_maintain = (not in_home_combat and bench_used >= 6 and self.sell_attempts_this_round < 2) or under_deployed_now or (
                    (not did_reroll)
                    and (
                        not self.maintained_this_round
                        or self.new_buys_pending_deploy
                        or orbs_due
                        or items_due
                        or scout_due
                        or econ_sell_due
                        or core_deficit_sell_due
                    )
                )
                if need_maintain:
                    # Update brain_state with post-purchase owned counts before positioning
                    brain_state["owned_counts"] = dict(self.owned_counts)
                    pos_log, scout_report = self._deploy_and_maintain_board(brain_state, actions)
                elif is_mem and not did_reroll and shop_is_open_now:
                    # Done shopping for this tick -> close shop so arena/combat stays 100% unobstructed!
                    self._set_shop_open(False)

                if not actions:
                    actions.append("hold_econ")

                self._log_tick(
                    screen,
                    "+".join(actions),
                    parsed,
                    brain_decision=decision,
                    enemy_scout=scout_report,
                    positioning=pos_log,
                    grab_ms=grab_ms,
                )

                if self.planning_ticks <= 6 or self.planning_ticks % 4 == 0 or did_reroll:
                    shop_str = ",".join(
                        (c.get("en_name") or ("-" if c.get("bought") else f"?({c.get('raw_text','')})"))
                        for c in shop_cards
                    )
                    print(
                        f"[smart] {int(time.time() - self.match_start):4d}s | st={self.stage} "
                        f"g={self.gold} lv={self.level} hp={self.hp} comp={self.current_comp} "
                        f"| shop=[{shop_str}] | act={'+'.join(actions)}",
                        flush=True,
                    )

                if did_reroll:
                    t_rem_lp = self.timer
                    urg_lp = 0.55 if (t_rem_lp is not None and t_rem_lp <= 11) else (0.78 if (t_rem_lp is not None and t_rem_lp <= 16) else 1.0)
                    time.sleep(random.triangular(0.30, 0.62, 0.44) * urg_lp)
                else:
                    # R&D #155 + #255: Fast-finish active ticks (0.35-0.65s) + instant combat-end wakeup (<=1.05s)
                    # while keeping safe human-like 1.4-5.2s idle sleep ONLY during mid-combat or finished hold_econ!
                    t_rem_lp = self.timer
                    live_phase_lp = (
                        ("combat" if int(parsed.get("combat_status") or self.combat_status or 0) != 0 else "planning")
                        if parsed.get("source", self._last_source) == "memory"
                        else self.log_tracker.current_phase
                    )
                    is_combat_idle = (live_phase_lp == "combat")
                    is_pure_idle = (actions == ["hold_econ"])
                    is_pve_now_lp = (self.stage or "") in PVE_STAGES
                    if is_combat_idle:
                        if is_pve_now_lp or (t_rem_lp is None or t_rem_lp <= 6):
                            idle_s = random.uniform(0.65, 1.05)
                        else:
                            idle_s = min(random.triangular(2.2, 5.2, 3.6), max(0.8, float(t_rem_lp) - 4.0))
                    elif not is_pure_idle:
                        # Active planning work just happened (orbs/anvils/buys/items): cycle fast to finish well before combat!
                        idle_s = random.uniform(0.35, 0.65)
                    elif is_pure_idle and (t_rem_lp is None or t_rem_lp >= 12):
                        idle_s = random.triangular(1.4, 4.8, 2.6)
                        if t_rem_lp is not None:
                            idle_s = min(idle_s, max(0.8, float(t_rem_lp) - 6.0))
                    elif t_rem_lp is not None and t_rem_lp < 12:
                        idle_s = random.uniform(0.8, 1.5)
                    else:
                        idle_s = random.uniform(0.9, 1.8)
                    time.sleep(idle_s)
                continue

            # ----------------------------------------------------------------
            # 12) Unknown / Transition / Uncaught Modal Safety Handler
            # ----------------------------------------------------------------
            self.unknown_streak += 1
            if self.queue_entered and not self.in_game_seen:
                self._log_tick(screen, f"queue_or_load_wait_{self.unknown_streak}", parsed, grab_ms=grab_ms)
                # If stuck >25 ticks before match, check if mode-select screen needs a tap
                if self.unknown_streak >= 25 and self.unknown_streak % 8 == 0:
                    ocr_up = " ".join(parsed.get("ocr_summary") or []).upper()
                    if "NORMAL" in ocr_up:
                        n_pt = self.lobby_ui.get("home_normal_mode_card", [950, 380])
                        tap(self.serial, n_pt[0], n_pt[1])
                time.sleep(1.5)
                continue

            action = f"unknown_wait_{self.unknown_streak}"
            if self.in_game_seen and self.unknown_streak >= 3:
                ocr_up = " ".join(parsed.get("ocr_summary") or []).upper()
                if "EXIT" in ocr_up:
                    pl = parsed.get("placement") or (extract_placement_from_frame(img) if img is not None else None)
                    if isinstance(pl, int) and 1 <= pl <= 8:
                        self.placement = pl
                    e_pt = self.game_ui.get("exit_now_eliminated", [1050, 680])
                    tap(self.serial, e_pt[0], e_pt[1])
                    action = "unknown_tap_exit"
                elif "CONTINUE" in ocr_up or "PLAY AGAIN" in ocr_up:
                    pl = parsed.get("placement") or (extract_placement_from_frame(img) if img is not None else None)
                    if isinstance(pl, int) and 1 <= pl <= 8:
                        self.placement = pl
                    c_pt = self.game_ui.get("post_game_continue_center", [1170, 930])
                    tap(self.serial, c_pt[0], c_pt[1])
                    action = "unknown_tap_continue"
                else:
                    # Could be a 4-card Item Anvil or 3-card Armory -> tap [960, 550] (hits Card 2 on 4-card Anvil,
                    # avoiding dead gap [1170, 520]!) alternating with [1260, 560] (3-card center)!
                    tap_anvil_pt = [960, 550] if (self.unknown_streak % 2 == 1) else [1260, 560]
                    tap(self.serial, tap_anvil_pt[0], tap_anvil_pt[1])
                    action = f"unknown_tap_anvil_{tap_anvil_pt[0]}"
                    if self.unknown_streak >= 7:
                        ok_pt = self.lobby_ui.get("dialog_confirm_checkmark", [1170, 600])
                        tap(self.serial, ok_pt[0], ok_pt[1])
                        time.sleep(0.3)
                        c_pt = self.game_ui.get("post_game_continue_center", [1170, 930])
                        tap(self.serial, c_pt[0], c_pt[1])
                        action += "+fallback_exit"
            elif not self.in_game_seen and self.unknown_streak >= 5:
                # Possibly on Game Mode Select screen after clicking PLAY
                ocr_up = " ".join(parsed.get("ocr_summary") or []).upper()
                if "NORMAL" in ocr_up:
                    n_pt = self.lobby_ui.get("home_normal_mode_card", [950, 380])
                    tap(self.serial, n_pt[0], n_pt[1])
                    time.sleep(0.8)
                    p_pt = self.lobby_ui.get("home_play_button", [1960, 920])
                    tap(self.serial, p_pt[0], p_pt[1])
                    action = "unknown_select_normal_mode"

            self._log_tick(screen, action, parsed, grab_ms=grab_ms)
            time.sleep(2.2)

        if STOP_REQUESTED:
            exit_reason = "signal_stop"
        elif time.time() >= deadline:
            exit_reason = "timeout"

        # Final TFT.log sync
        self._sync_tft_log()
        duration_s = round(time.time() - self.match_start, 1)

        # If placement wasn't caught on post-game screen, verify via Match History RAM OCR!
        match_history_meta = ""
        if self.in_game_seen and self.placement is None and not self.dry_run and exit_reason == "completed":
            print("[smart] Placement not captured on post-game -> checking Match History via RAM OCR...", flush=True)
            pl_hist, match_history_meta = verify_placement_via_match_history(
                self.serial, self.ui, return_to_normal=True
            )
            if pl_hist is not None:
                self.placement = pl_hist
                print(
                    f"[smart] Confirmed placement from Match History: {self.placement} (meta='{match_history_meta}')",
                    flush=True,
                )

        # Compute OCR diagnostics summary
        pf = max(1, self.ocr_obs["planning_frames"])
        st_tot = max(1, self.ocr_obs["shop_slots_total"])
        ocr_rates = {
            "planning_frames": self.ocr_obs["planning_frames"],
            "stage_pct": round(100.0 * self.ocr_obs["stage_ok"] / pf, 1),
            "gold_pct": round(100.0 * self.ocr_obs["gold_ok"] / pf, 1),
            "level_pct": round(100.0 * self.ocr_obs["level_ok"] / pf, 1),
            "hp_pct": round(100.0 * self.ocr_obs["hp_ok"] / pf, 1),
            "shop_match_pct": round(100.0 * self.ocr_obs["shop_slots_matched"] / st_tot, 1),
            "traits_pct": round(100.0 * self.ocr_obs["traits_nonempty"] / pf, 1),
        }

        summary = {
            "match_id": self.match_id,
            "queue_mode": self.queue_mode,
            "exit_reason": exit_reason,
            "placement": self.placement,
            "duration_s": duration_s,
            "final_stage": self.stage,
            "final_level": self.level,
            "final_gold": self.gold,
            "final_hp": self.hp,
            "final_comp": self.current_comp,
            "held_augments": self.held_augments,
            "owned_counts": self.owned_counts,
            "combat_victories": self.log_tracker.total_victories,
            "tftlog_lines": self.log_tracker.lines_saved,
            "planning_ticks": self.planning_ticks,
            "total_ticks": self.tick,
            "ocr_rates": ocr_rates,
            "match_history_meta": match_history_meta,
            "telemetry_path": str(self.telemetry_path),
            "tftlog_path": str(self.tftlog_path),
            "battery": get_battery_health(self.serial),
        }

        # Write final match_summary sentinel record to telemetry JSONL
        summary_rec = {
            "match_id": self.match_id,
            "queue_mode": self.queue_mode,
            "ts": round(time.time(), 3),
            "elapsed_s": duration_s,
            "tick": self.tick,
            "screen": "match_summary",
            "action": f"match_end_{exit_reason}_pl={self.placement}",
            "placement": self.placement,
            "stage": self.stage,
            "level": self.level,
            "gold": self.gold,
            "hp": self.hp,
            "target_comp": self.current_comp,
            "held_augments": self.held_augments,
            "owned_counts": self.owned_counts,
            "summary": summary,
            "battery": summary["battery"],
        }
        self.tf.write(json.dumps(summary_rec, ensure_ascii=False) + "\n")
        self.tf.flush()

        print(f"[smart] MATCH SUMMARY: {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Intelligent RAM-only TFT Mobile AI pilot (`vision_ram` + `TFTBrain`)."
    )
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="ADB device serial")
    parser.add_argument(
        "--single-match",
        action="store_true",
        help="Run exactly one complete match, confirm placement, and exit cleanly.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=1,
        help="Maximum number of matches to play (overridden to 1 by --single-match).",
    )
    parser.add_argument(
        "--max-minutes",
        type=int,
        default=55,
        help="Maximum runtime in minutes per match.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect one frame in RAM without tapping the device.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable UE5 root memory reader and use pure RAM OCR instead.",
    )
    parser.add_argument(
        "--queue",
        choices=("normal", "ranked"),
        default="normal",
        help="Queue mode to enter from lobby (normal or ranked).",
    )
    parser.add_argument(
        "--no-spectate-on-elim",
        action="store_true",
        help="Exit immediately on elimination instead of staying to spectate and collect Top 1-2 lobby winner data.",
    )
    args = parser.parse_args()

    if not acquire_pid_lock():
        return 1

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        ui_coords = json.loads(UI_COORDS_PATH.read_text(encoding="utf-8"))
        brain = TFTBrain()
        total_matches = 1 if (args.single_match or args.dry_run) else max(1, args.max_matches)
        results: List[Dict[str, Any]] = []

        for m_idx in range(total_matches):
            if STOP_REQUESTED:
                break
            pilot = SmartMatchPilot(
                serial=args.serial,
                brain=brain,
                ui_coords=ui_coords,
                dry_run=args.dry_run,
                use_memory=not args.no_memory,
                queue_mode=args.queue,
                spectate_on_elim=not args.no_spectate_on_elim,
            )
            try:
                res = pilot.run_single_match(max_minutes=args.max_minutes)
                results.append(res)
            finally:
                pilot.close()

            if res.get("exit_reason") in ("thermal_guard", "battery_guard", "signal_stop"):
                break
            if res.get("placement") == 1:
                print("[smart] ACHIEVED TOP 1! Stopping cleanly to celebrate!", flush=True)
                break
            if m_idx + 1 < total_matches:
                time.sleep(3.0)

        return 0
    finally:
        close_adb_inputs()
        release_pid_lock()


if __name__ == "__main__":
    raise SystemExit(main())
