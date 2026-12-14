#!/usr/bin/env python3
"""
device_guard.py — Zero-touch device & app lifecycle guard for the TFT smart pilot.

Supports rooted Android devices via KernelSU/Magisk (with a
plain-`adb shell` fallback so it also degrades gracefully on non-root devices)
so the pilot NEVER needs a human touching the phone:

  * wake the display + dismiss the keyguard,
  * pin `screen_off_timeout` / `stay_on_while_plugged_in` (screen never dies),
  * bring a backgrounded game to the front,
  * root force-stop + relaunch (`su 0` first) to escape the "Choncc" lobby
    desync or any app crash — no manual taps, no MIUI auto-start dialogs,
  * verify the game activity has focus before the pilot starts playing.

All ADB calls use `stdin=DEVNULL` + `timeout` to avoid the Windows `adb.exe`
stdin-hang pitfall documented in GAME_KNOWLEDGE_AND_PLAYBOOK.md §1.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

PKG = "com.riotgames.league.teamfighttacticsvn"
ACTIVITY = "com.epicgames.unreal.GameActivity"
_WIFI_CACHE_FILE = Path(__file__).resolve().parent / "logs" / ".last_wifi_adb"


def resolve_adb_serial(requested_serial: str = "") -> str:
    requested_serial = requested_serial or os.environ.get("TFT_ADB_SERIAL", "").strip()
    """Resolve `requested_serial` across USB and WiFi ADB (`<ip>:5555`), auto-reconnecting cached WiFi IP if needed."""
    def _online_devices() -> List[str]:
        try:
            proc = subprocess.run(
                ["adb", "devices"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            devs: List[str] = []
            for ln in (proc.stdout or "").splitlines()[1:]:
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[1] == "device":
                    devs.append(parts[0])
            return devs
        except Exception:
            return []

    devs = _online_devices()
    if requested_serial and requested_serial in devs:
        # Also opportunistically cache wlan0 IP:5555 if persist.adb.tcp.port is active
        return requested_serial

    # If no device is online yet, try auto-reconnecting last cached WiFi ADB endpoint
    if not devs and _WIFI_CACHE_FILE.exists():
        try:
            cached_ep = _WIFI_CACHE_FILE.read_text(encoding="utf-8").strip()
            if ":" in cached_ep:
                subprocess.run(
                    ["adb", "connect", cached_ep],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                devs = _online_devices()
        except Exception:
            pass

    if requested_serial and requested_serial in devs:
        return requested_serial

    for cand in devs:
        try:
            p = subprocess.run(
                ["adb", "-s", cand, "shell", "getprop ro.serialno"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            )
            hw_ser = (p.stdout or "").strip()
            if not requested_serial or hw_ser == requested_serial or len(devs) == 1:
                if ":" in cand:
                    try:
                        _WIFI_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                        _WIFI_CACHE_FILE.write_text(cand + "\n", encoding="utf-8")
                    except Exception:
                        pass
                return cand
        except Exception:
            continue
    return requested_serial

# Unlock swipe: bottom-center of the screen, well inside MIUI safe box.
_UNSWIPE = "input swipe 1170 950 1170 350 300"
_SCREEN_OFF_TIMEOUT_MAX = "2147483647"  # ~24.8 days (max int32)


def _adb_run(
    serial: str,
    cmd: str,
    timeout: int = 10,
    privileged: bool = False,
    root_ok: bool = False,
    adbd_root: bool = False,
) -> str:
    """Run one device shell command; uses direct shell if adbd is already uid=0."""
    try:
        if privileged and root_ok and not adbd_root:
            argv = ["adb", "-s", serial, "shell", f"su -mm -c {chr(34)}{cmd}{chr(34)}"]
        else:
            argv = ["adb", "-s", serial, "shell", cmd]
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return proc.stdout or ""
    except Exception:
        return ""


class DeviceGuard:
    """Root-assisted (KernelSU / adbd-root) device/app lifecycle guard."""

    def __init__(
        self,
        serial: str,
        pkg: str = PKG,
        activity: str = ACTIVITY,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.serial = resolve_adb_serial(serial)
        self.pkg = pkg
        self.activity = activity
        self.log = log or (lambda msg: print(msg, flush=True))
        self.adbd_root = self._probe_adbd_root()
        self.root_ok = self.adbd_root or self._probe_root()
        self.always_on_applied = False

    # ------------------------------------------------------------------
    # Primitive checks
    # ------------------------------------------------------------------

    def _probe_adbd_root(self) -> bool:
        out = _adb_run(self.serial, "id", timeout=5).strip()
        return out.startswith("uid=0")

    def _probe_root(self) -> bool:
        out = _adb_run(self.serial, "su -c id", timeout=5).strip()
        return out.startswith("uid=0")

    def is_screen_on(self) -> bool:
        out = _adb_run(self.serial, "dumpsys power | grep -m1 mWakefulness=", timeout=8)
        return ("Awake" in out) or ("Awakening" in out)

    def is_keyguard_showing(self) -> bool:
        out = _adb_run(self.serial, "dumpsys window | grep -m1 isKeyguardShowing=", timeout=8)
        return "true" in out

    def app_running(self) -> bool:
        out = _adb_run(self.serial, f"pidof {self.pkg}", timeout=8)
        return bool(out.strip())

    def app_focused(self) -> bool:
        out = _adb_run(self.serial, "dumpsys window | grep -m1 mCurrentFocus", timeout=8)
        return self.pkg in out

    # ------------------------------------------------------------------
    # Screen power / keyguard / always-on
    # ------------------------------------------------------------------

    def wake_and_unlock(self, attempts: int = 2) -> bool:
        """Ensure the display is awake and the keyguard is dismissed."""
        if not self.is_screen_on():
            _adb_run(self.serial, "input keyevent 224", timeout=6)
            time.sleep(0.8)
        if self.is_keyguard_showing():
            _adb_run(self.serial, "wm dismiss-keyguard", timeout=6)
            time.sleep(0.5)
        if not self.is_keyguard_showing():
            return True
        self.log("[guard] keyguard showing -> auto-unlock swipe")
        for _ in range(attempts):
            _adb_run(self.serial, "input keyevent 224; input swipe 540 1800 540 600 300; " + _UNSWIPE, timeout=6)
            time.sleep(1.2)
            if not self.is_keyguard_showing():
                return True
        self.log("[guard] WARN: keyguard still up (PIN/pattern lock?) — manual unlock needed")
        return False

    def apply_always_on(self) -> None:
        """Pin the screen so it never auto-locks mid-run (idempotent)."""
        if self.always_on_applied:
            return
        _adb_run(
            self.serial,
            f"settings put system screen_off_timeout {_SCREEN_OFF_TIMEOUT_MAX}",
            timeout=8,
        )
        _adb_run(
            self.serial,
            "settings put global stay_on_while_plugged_in 7",
            timeout=8,
        )
        got = _adb_run(self.serial, "settings get system screen_off_timeout", timeout=8).strip()
        self.always_on_applied = got == _SCREEN_OFF_TIMEOUT_MAX
        self.apply_dark_and_silent()
        self.log(f"[guard] always-on + dark/no-vibrate pinned (screen_off_timeout={got}, root={self.root_ok})")

    def apply_dark_and_silent(self) -> None:
        """Turn AMOLED backlight completely black (0 nits, bind-mounted /dev/null so MIUI never re-lights it) + Total Silence DND."""
        _adb_run(self.serial, "cmd notification set_dnd on", timeout=6)
        _adb_run(self.serial, f"appops set {self.pkg} VIBRATE ignore", timeout=6)
        _adb_run(self.serial, "appops set com.android.systemui VIBRATE ignore", timeout=6)
        _adb_run(self.serial, "settings put system vibrate_on 0", timeout=6)
        _adb_run(self.serial, "settings put system haptic_feedback_enabled 0", timeout=6)
        _adb_run(self.serial, "settings put system vibrate_when_ringing 0", timeout=6)
        _adb_run(self.serial, "settings put system notification_vibration_intensity 0", timeout=6)
        _adb_run(self.serial, "settings put system haptic_feedback_intensity 0", timeout=6)
        _adb_run(self.serial, "settings put system ring_vibration_intensity 0", timeout=6)
        _adb_run(self.serial, "settings put system screen_brightness_mode 0", timeout=6)
        _adb_run(self.serial, "settings put system screen_brightness 0", timeout=6)
        if self.root_ok and self.is_screen_on():
            _adb_run(
                self.serial,
                "BL=$(readlink -f /sys/class/backlight/panel0-backlight/brightness 2>/dev/null || echo /sys/class/backlight/panel0-backlight/brightness); "
                "umount \"$BL\" 2>/dev/null || true; "
                "chown root:root \"$BL\" 2>/dev/null || true; "
                "chmod 0644 \"$BL\" 2>/dev/null || true; "
                "echo 0 > \"$BL\" 2>/dev/null || true; "
                "chmod 0444 \"$BL\" 2>/dev/null || true; "
                "touch /dev/.bl_zero 2>/dev/null && chmod 0444 /dev/.bl_zero 2>/dev/null && mount -o bind /dev/.bl_zero \"$BL\" 2>/dev/null || true",
                timeout=6,
                privileged=True,
                root_ok=self.root_ok,
                adbd_root=self.adbd_root,
            )

    def restore_screen_and_haptics(self, brightness: int = 120) -> None:
        """Unbind /dev/.bl_zero and restore normal AMOLED backlight, DND off, & vibration when human takes over."""
        if self.root_ok:
            _adb_run(
                self.serial,
                f"BL=$(readlink -f /sys/class/backlight/panel0-backlight/brightness 2>/dev/null || echo /sys/class/backlight/panel0-backlight/brightness); "
                f"umount \"$BL\" 2>/dev/null || true; "
                f"chown system:system \"$BL\" 2>/dev/null || true; "
                f"chmod 0664 \"$BL\" 2>/dev/null; "
                f"echo {int(brightness)} > \"$BL\" 2>/dev/null",
                timeout=6,
                privileged=True,
                root_ok=self.root_ok,
                adbd_root=self.adbd_root,
            )
        _adb_run(self.serial, "cmd notification set_dnd off", timeout=6)
        _adb_run(self.serial, f"settings put system screen_brightness {int(brightness)}", timeout=6)
        _adb_run(self.serial, "settings put system screen_brightness_mode 1", timeout=6)
        _adb_run(self.serial, "settings put system vibrate_on 1", timeout=6)
        _adb_run(self.serial, "settings put system haptic_feedback_enabled 1", timeout=6)
        _adb_run(self.serial, "settings put system notification_vibration_intensity 2", timeout=6)
        _adb_run(self.serial, "settings put system haptic_feedback_intensity 2", timeout=6)
        _adb_run(self.serial, "settings put system ring_vibration_intensity 2", timeout=6)
        _adb_run(self.serial, "appops set com.android.systemui VIBRATE allow", timeout=6)
        _adb_run(self.serial, f"appops set {self.pkg} VIBRATE allow", timeout=6)
        self.log(f"[guard] restored screen brightness={brightness} + DND=off + vibration=allow")

    # ------------------------------------------------------------------
    # App lifecycle (root force-stop / relaunch, plain-shell fallback)
    # ------------------------------------------------------------------

    def force_stop(self) -> None:
        """Root `am force-stop` (reliable even against MIUI background restrictions)."""
        _adb_run(self.serial, f"am force-stop {self.pkg}", timeout=10, privileged=True, root_ok=self.root_ok, adbd_root=self.adbd_root)
        time.sleep(2.0)
        if self.app_running():
            _adb_run(self.serial, f"am force-stop {self.pkg}", timeout=10, privileged=True, root_ok=self.root_ok, adbd_root=self.adbd_root)
            time.sleep(1.5)

    def bring_to_front(self) -> bool:
        """Launch/foreground the game. Tries plain shell first, then root.

        Order: monkey (no root) -> monkey (root, bypasses MIUI auto-start)
              -> am start activity (no root) -> am start activity (root).
        """
        if self.app_focused():
            return True
        candidates: List[Tuple[str, bool]] = [
            (f"monkey -p {self.pkg} -c android.intent.category.LAUNCHER 1", False),
            (f"monkey -p {self.pkg} -c android.intent.category.LAUNCHER 1", True),
            (f"am start -n {self.pkg}/{self.activity}", False),
            (f"am start -n {self.pkg}/{self.activity}", True),
        ]
        for cmd, priv in candidates:
            if priv and not self.root_ok:
                continue
            _adb_run(self.serial, cmd, timeout=15, privileged=priv, root_ok=self.root_ok, adbd_root=self.adbd_root)
            time.sleep(4.0)
            if self.app_focused():
                self.log(f"[guard] game focused via: {cmd[:60]}{' (root)' if priv else ''}")
                return True
        return False

    def restart_app(self) -> bool:
        """Full root-assisted app restart: force-stop + relaunch + focus."""
        self.log("[guard] root force-stop + relaunch game ...")
        self.force_stop()
        return self.bring_to_front()

    def wait_for_focus(self, timeout_s: int = 90, poll_s: float = 2.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.app_focused():
                return True
            time.sleep(poll_s)
        return self.app_focused()

    # ------------------------------------------------------------------
    # Preflight orchestrator
    # ------------------------------------------------------------------

    def ensure_ready(self) -> Dict[str, Any]:
        """Zero-touch preflight: screen on, unlocked, always-on, game focused.

        Returns a status dict; `app_ready` is False only when the game could
        not be focused after a full root restart attempt.
        """
        # CRITICAL: Always wake & unlock BEFORE bind-mounting /dev/.bl_zero onto panel0-backlight!
        # Pressing KEYCODE_WAKEUP while panel0-backlight/brightness is bind-mounted read-only triggers
        # a display-driver crash / hard reboot on Mi 10S after fresh boot!
        unlocked = self.wake_and_unlock()
        self.apply_always_on()
        self.apply_dark_and_silent()
        app_ok = self.app_running() and self.app_focused()
        if not app_ok:
            if not self.app_focused():
                app_ok = self.bring_to_front()
            else:
                # Running but stuck in background -> restart to be safe
                app_ok = self.restart_app()
            if app_ok:
                app_ok = self.wait_for_focus(90)
        status = {
            "root": self.root_ok,
            "screen_on": self.is_screen_on(),
            "unlocked": unlocked,
            "app_ready": bool(app_ok),
        }
        self.log(f"[guard] preflight {status}")
        return status


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Zero-touch device/app guard (standalone).")
    parser.add_argument("--serial", default=os.environ.get("TFT_ADB_SERIAL", ""))
    parser.add_argument("--restore-screen", action="store_true", help="Restore normal screen brightness & vibration.")
    args = parser.parse_args()
    guard = DeviceGuard(args.serial)
    if args.restore_screen:
        guard.restore_screen_and_haptics()
    else:
        print(json.dumps(guard.ensure_ready(), indent=2))
