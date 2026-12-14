#!/usr/bin/env python3
"""
RAM-only TFT Mobile (VN) auto-player & AI training data collector over ADB.

- Reads raw RGBA frames directly from `adb exec-out screencap` into RAM (zero PNG/image files written).
- Logs structured JSONL state-action-probe telemetry into `logs/`.
- Pulls filtered Unreal Engine `TFT.log` events (phases, purchases, victories, augments, carousels)
  for synchronized training datasets.
- Supports single-match mode (default) or `--auto-queue` continuous match looping.
- Includes battery/thermal safety guard for long unattended runs.
"""

import argparse
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SERIAL = os.environ.get("TFT_ADB_SERIAL", "")
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
PID_FILE = LOG_DIR / "autoplay.pid"
DEVICE_TFT_LOG = (
    "/sdcard/Android/data/com.riotgames.league.teamfighttacticsvn/"
    "files/UnrealGame/TFT/TFT/Saved/Logs/TFT.log"
)
TFT_LOG_FILTER = (
    r"Phase\[|Carousel|AugmentChoice|Unit\.Purchase|UnitCombatVictory|"
    r"EndOfGame|GameOver|Placement|PostGame|Scoreboard|EOG|TFT_Set19|DA_[A-Za-z0-9_]+"
)

BENCH_XS = [610, 750, 890, 1030, 1170, 1310, 1450, 1590, 1730]
BOARD_HEXES = [
    (1020, 630),
    (1340, 630),
    (860, 630),
    (1500, 630),
    (820, 760),
    (1170, 760),
    (1510, 760),
    (990, 760),
    (1340, 760),
]
SHOP_XS = [860, 1170, 1480, 1790, 2100]
SCOREBOARD_X = 2285
SCOREBOARD_YS = [220, 290, 360, 430, 500, 570, 640, 710]

STOP_REQUESTED = False


def _handle_sig(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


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


def grab_frame_ram(serial: str):
    try:
        proc = subprocess.run(
            ["adb", "-s", serial, "exec-out", "screencap"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
        )
    except Exception:
        return None, 0, 0
    if len(proc.stdout) < 16:
        return None, 0, 0
    w, h, _ = struct.unpack("<III", proc.stdout[:12])
    expected = w * h * 4
    if len(proc.stdout) < expected + 12:
        return None, 0, 0
    offset = len(proc.stdout) - expected
    return proc.stdout[offset:], w, h


def get_battery_health(serial: str) -> dict:
    out = adb_shell(serial, "dumpsys battery", capture=True, timeout=6)
    info = {"level": 100, "temp_c": 30.0, "charging": False}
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
        elif line.startswith("AC powered: true") or line.startswith("USB powered: true"):
            info["charging"] = True
    return info


def sync_device_tft_log(serial: str, out_path: Path) -> int:
    cmd = f"grep -E '{TFT_LOG_FILTER}' {DEVICE_TFT_LOG} 2>/dev/null | tail -n 800"
    out = adb_shell(serial, cmd, capture=True, timeout=10)
    if out:
        out_path.write_text(out, encoding="utf-8", errors="replace")
        return len(out.splitlines())
    return 0


def px(buf: bytes, w: int, x: int, y: int):
    i = (y * w + x) * 4
    return buf[i], buf[i + 1], buf[i + 2]


def is_gold(rgb) -> bool:
    r, g, b = rgb
    return r > 110 and g > 80 and b < 75 and (r - b) > 50


def is_bright_cyan(rgb) -> bool:
    r, g, b = rgb
    return r < 65 and g > 135 and b > 165


def is_lobby_start_screen(buf: bytes, w: int) -> bool:
    pts = [px(buf, w, 1850, 875), px(buf, w, 1985, 875), px(buf, w, 2120, 875)]
    return all(is_bright_cyan(c) for c in pts) and not is_gold(px(buf, w, 2200, 920))


def is_match_found_screen(buf: bytes, w: int) -> bool:
    # ACCEPT! button is cyan at [1170, 795] (and flanking [1070, 795], [1270, 795])
    pts = [px(buf, w, 1070, 795), px(buf, w, 1170, 795), px(buf, w, 1270, 795)]
    return sum(1 for c in pts if is_bright_cyan(c)) >= 2 and not is_gold(px(buf, w, 2200, 920))


def sample_board_density(buf: bytes, w: int):
    """Compare visual unit/healthbar density on left vs right half of enemy board."""
    left_energy = 0
    right_energy = 0
    for y in range(380, 780, 40):
        for x in range(650, 1130, 60):
            r, g, b = px(buf, w, x, y)
            if (g > 140 and r < 120) or (r > 180 and g < 80 and b < 80):
                left_energy += 1
        for x in range(1210, 1690, 60):
            r, g, b = px(buf, w, x, y)
            if (g > 140 and r < 120) or (r > 180 and g < 80 and b < 80):
                right_energy += 1
    side = "left" if left_energy >= right_energy else "right"
    return side, left_energy, right_energy


def tap(serial: str, x: int, y: int) -> None:
    adb_shell(serial, f"input tap {x} {y}")


def swipe(serial: str, x1: int, y1: int, x2: int, y2: int, ms: int = 190) -> None:
    adb_shell(serial, f"input swipe {x1} {y1} {x2} {y2} {ms}")


def scout_top_enemy(serial: str, slot_idx: int):
    """Tap an enemy slot on right scoreboard, read board bias in RAM, then return home."""
    y = SCOREBOARD_YS[slot_idx % 4]
    tap(serial, SCOREBOARD_X, y)
    time.sleep(0.45)
    buf, w, h = grab_frame_ram(serial)
    info = None
    if buf is not None and w == 2340 and h == 1080:
        side, le, re_ = sample_board_density(buf, w)
        info = {"slot": slot_idx % 4, "y": y, "enemy_side": side, "left": le, "right": re_}
    tap(serial, 2200, 920)
    time.sleep(0.25)
    return info


def is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_pid_lock() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text().strip())
            if old_pid != os.getpid() and is_pid_alive(old_pid):
                # Double check cmdline mentions autoplay.py
                cmdline = Path(f"/proc/{old_pid}/cmdline").read_text(errors="ignore")
                if "autoplay.py" in cmdline:
                    print(f"[tft] Another autoplay.py is already running (pid={old_pid}). Exiting.", flush=True)
                    return False
        except Exception:
            pass
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_pid_lock() -> None:
    try:
        if PID_FILE.exists() and PID_FILE.read_text().strip() == str(os.getpid()):
            PID_FILE.unlink()
    except Exception:
        pass


def run_match_loop(serial: str, max_minutes: int, auto_queue: bool, max_matches: int) -> int:
    if not acquire_pid_lock():
        return 0

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    overall_start = time.time()
    max_duration = max_minutes * 60
    matches_completed = 0

    def open_match_files():
        mid = int(time.time())
        tpath = LOG_DIR / f"telemetry_{mid}.jsonl"
        lpath = LOG_DIR / f"tftlog_{mid}.log"
        return mid, tpath, lpath, open(tpath, "a", encoding="utf-8")

    match_id, telemetry_path, tftlog_path, tf = open_match_files()
    match_start = time.time()
    round_tick = 0
    in_game_seen = False
    lobby_streak = 0
    overlay_streak = 0
    queue_wait_ticks = 0
    battery = get_battery_health(serial)

    def log_step(state: str, action: str, probes: dict) -> None:
        rec = {
            "match_id": match_id,
            "ts": round(time.time(), 3),
            "elapsed_s": round(time.time() - match_start, 2),
            "tick": round_tick,
            "state": state,
            "action": action,
            "probes": probes,
            "battery": battery,
        }
        tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tf.flush()

    print(
        f"[tft] Started serial={serial} auto_queue={auto_queue} max_minutes={max_minutes} "
        f"match_id={match_id} batt={battery['level']}% temp={battery['temp_c']}C",
        flush=True,
    )

    try:
        loop_count = 0
        while not STOP_REQUESTED and (time.time() - overall_start) < max_duration:
            loop_count += 1
            if loop_count % 25 == 0:
                battery = get_battery_health(serial)
                if battery["temp_c"] >= 46.0:
                    print(f"[tft] Thermal guard triggered ({battery['temp_c']}C >= 46C). Pausing cleanly.", flush=True)
                    log_step("safety_pause", "thermal_stop", {})
                    break
                if battery["level"] <= 12 and not battery["charging"]:
                    print(f"[tft] Low battery guard triggered ({battery['level']}% unplugged). Stopping cleanly.", flush=True)
                    log_step("safety_pause", "low_battery_stop", {})
                    break

            buf, w, h = grab_frame_ram(serial)
            if buf is None:
                time.sleep(3)
                continue

            if w != 2340 or h != 1080:
                time.sleep(3)
                continue

            bag_rgb = px(buf, w, 2200, 920)
            gear_rgb = px(buf, w, 2045, 60)
            card1_bar = px(buf, w, 860, 315)
            card3_bar = px(buf, w, 1480, 315)
            probes = {
                "bag": list(bag_rgb),
                "gear": list(gear_rgb),
                "card1_bar": list(card1_bar),
                "card3_bar": list(card3_bar),
                "play_c": list(px(buf, w, 1985, 875)),
            }

            # 1) Match Found popup (ACCEPT!)
            if is_match_found_screen(buf, w):
                tap(serial, 1170, 795)
                log_step("match_found", "tap_accept", probes)
                print("[tft] Match found -> tapped ACCEPT!", flush=True)
                queue_wait_ticks = 0
                lobby_streak = 0
                time.sleep(5)
                continue

            # 2) Normal Queue Lobby (START button bright cyan)
            if is_lobby_start_screen(buf, w):
                lobby_streak += 1
                if in_game_seen and lobby_streak >= 2:
                    elapsed = int(time.time() - match_start)
                    lines_saved = sync_device_tft_log(serial, tftlog_path)
                    log_step("lobby_post_match", f"match_finished_log_lines_{lines_saved}", probes)
                    matches_completed += 1
                    print(
                        f"[tft] Match {match_id} finished after {elapsed}s "
                        f"(ticks={round_tick}, tftlog_lines={lines_saved}, total_matches={matches_completed})",
                        flush=True,
                    )
                    if not auto_queue or (max_matches > 0 and matches_completed >= max_matches):
                        return 0
                    # Rotate telemetry files for next match
                    tf.close()
                    match_id, telemetry_path, tftlog_path, tf = open_match_files()
                    match_start = time.time()
                    round_tick = 0
                    in_game_seen = False
                    lobby_streak = 0
                    overlay_streak = 0

                if auto_queue and lobby_streak >= 2:
                    tap(serial, 1985, 875)
                    log_step("lobby_normal", "tap_start_queue", probes)
                    print(f"[tft] Lobby START tapped for match_id={match_id}", flush=True)
                    queue_wait_ticks = 1
                    lobby_streak = 0
                    time.sleep(3)
                    continue

                log_step("lobby_normal", f"wait_{lobby_streak}", probes)
                time.sleep(3)
                continue

            lobby_streak = 0

            # 3) Active Board / Planning phase (gold shop bag at [2200, 920])
            if is_gold(bag_rgb):
                in_game_seen = True
                overlay_streak = 0
                queue_wait_ticks = 0

                # Verified calibration: when Shop is OPEN, gear [2045, 60] is dimmed (max < 100)
                shop_open = max(gear_rgb) < 100
                actions = []
                if not shop_open:
                    tap(serial, 2200, 920)
                    actions.append("open_shop")
                    time.sleep(0.35)

                cmds = [f"input tap {sx} 240" for sx in SHOP_XS]
                actions.append("buy_shop_5")
                if round_tick % 2 == 0:
                    cmds.append("input tap 205 920")
                    actions.append("buy_xp")
                adb_shell(serial, " && sleep 0.08 && ".join(cmds))

                if round_tick % 3 == 1:
                    tap(serial, 2200, 920)  # close shop
                    time.sleep(0.3)

                    slot_grp = (round_tick // 3) % 2
                    for k in range(3):
                        bx = BENCH_XS[(slot_grp * 3 + k) % 6]
                        hx, hy = BOARD_HEXES[(slot_grp * 3 + k) % len(BOARD_HEXES)]
                        swipe(serial, bx, 945, hx, hy, 180)
                        time.sleep(0.08)

                    swipe(serial, 105, 440, 1170, 760, 180)
                    time.sleep(0.08)
                    swipe(serial, 105, 520, 1020, 630, 180)

                    tap(serial, 620, 510)
                    time.sleep(0.35)
                    tap(serial, 1170, 480)
                    time.sleep(0.35)
                    tap(serial, 1550, 510)
                    time.sleep(0.2)

                    tap(serial, 2200, 920)  # reopen shop
                    actions.append("deploy_items_orbs")

                if round_tick % 5 == 4:
                    tap(serial, 2200, 710)
                    actions.append("reroll")

                if round_tick % 4 == 2:
                    tap(serial, 2200, 920)  # close shop before scouting
                    time.sleep(0.25)
                    scout_info = scout_top_enemy(serial, round_tick // 4)
                    if scout_info:
                        actions.append(f"scout_{scout_info['enemy_side']}")
                        if scout_info["enemy_side"] == "left":
                            swipe(serial, 650, 760, 1680, 760, 180)
                        else:
                            swipe(serial, 1680, 760, 650, 760, 180)
                        probes["scout"] = scout_info
                    tap(serial, 2200, 920)  # reopen shop

                log_step("planning_board", "+".join(actions), probes)
                round_tick += 1
                if round_tick % 10 == 0:
                    sync_device_tft_log(serial, tftlog_path)
                    elapsed = int(time.time() - match_start)
                    print(f"[tft] match={match_id} {elapsed}s | planning_ticks={round_tick}", flush=True)
                time.sleep(5)

            # 4) Away combat or scouting (gear icon bright, bag is dark blue return-home icon)
            elif min(gear_rgb) > 100:
                in_game_seen = True
                overlay_streak = 0
                log_step("away_combat_or_scouting", "wait", probes)
                time.sleep(4)

            # 5) Dimmed overlay: Augment / Anvil / Carousel / Loading / Queue / Post-game
            else:
                if queue_wait_ticks > 0 and not in_game_seen:
                    queue_wait_ticks += 1
                    log_step("queuing_or_loading", "wait", probes)
                    time.sleep(2.5)
                    continue

                overlay_streak += 1
                if overlay_streak % 5 == 0:
                    elapsed = int(time.time() - match_start)
                    print(f"[tft] match={match_id} {elapsed}s | overlay_streak={overlay_streak}", flush=True)

                tap(serial, 1170, 520)
                action = "tap_center_overlay"
                time.sleep(0.3)
                if overlay_streak >= 4:
                    tap(serial, 1050, 680)   # EXIT NOW if eliminated
                    time.sleep(0.3)
                    tap(serial, 1170, 930)   # CONTINUE / OK
                    time.sleep(0.3)
                    tap(serial, 1960, 900)   # PLAY AGAIN / CONTINUE
                    action += "+postgame_exit"
                log_step("dimmed_overlay", action, probes)
                time.sleep(4)

        sync_device_tft_log(serial, tftlog_path)
        print("[tft] Autoplay loop exited cleanly.", flush=True)
        return 0
    finally:
        try:
            sync_device_tft_log(serial, tftlog_path)
        except Exception:
            pass
        tf.close()
        release_pid_lock()


def main():
    parser = argparse.ArgumentParser(description="RAM-only TFT Mobile auto-player & telemetry logger")
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="ADB device serial")
    parser.add_argument("--max-minutes", type=int, default=45, help="Max runtime in minutes")
    parser.add_argument("--auto-queue", action="store_true", help="Automatically queue next matches from Normal lobby")
    parser.add_argument("--max-matches", type=int, default=0, help="Stop after N completed matches (0 = unlimited)")
    args = parser.parse_args()
    raise SystemExit(run_match_loop(args.serial, args.max_minutes, args.auto_queue, args.max_matches))


if __name__ == "__main__":
    main()
