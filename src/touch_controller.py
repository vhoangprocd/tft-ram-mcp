#!/usr/bin/env python3
"""
touch_controller.py — External non-hook Android touch controller.

Uses `/data/local/tmp/touchctl daemon` (kernel evdev multi-touch) when available
for low-latency (~10ms) taps/swipes, and falls back to `adb shell input`.
Zero game hooking or process injection.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from .tft_state_reader import detect_adb_serial

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_TOUCHCTL = Path(os.environ.get("TFT_TOUCHCTL_BIN", str(REPO_ROOT / "native" / "touchctl")))
DEVICE_TOUCHCTL = "/data/local/tmp/touchctl"
DEFAULT_UI_CONFIG = Path(os.environ.get("TFT_UI_CONFIG", str(REPO_ROOT / "config" / "ui_coordinates.json")))


class TouchController:
    """External evdev/ADB touch controller with gesture safe-box clamping."""

    def __init__(self, serial: Optional[str] = None, ui_config_path: Path = DEFAULT_UI_CONFIG) -> None:
        self.serial = detect_adb_serial(serial)
        self.ui_config_path = ui_config_path
        self.ui_config: dict[str, Any] = self._load_ui_config()
        self._evdev_checked = False
        self._evdev_available = False
        self._proc: Optional[subprocess.Popen] = None

    def _load_ui_config(self) -> dict[str, Any]:
        if self.ui_config_path.exists():
            try:
                return json.loads(self.ui_config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _adb_cmd(self, *args: str) -> list[str]:
        if self.serial:
            return ["adb", "-s", self.serial, *args]
        return ["adb", *args]

    def _exec(self, cmd: str, timeout: int = 6) -> str:
        try:
            res = subprocess.run(
                self._adb_cmd("exec-out", cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
            )
            return res.stdout or ""
        except Exception:
            return ""

    def ensure_evdev(self) -> bool:
        if self._evdev_checked:
            return self._evdev_available
        self._evdev_checked = True
        chk = self._exec(f"[ -x {DEVICE_TOUCHCTL} ] && echo OK", timeout=5).strip()
        if chk != "OK" and LOCAL_TOUCHCTL.exists():
            try:
                subprocess.run(
                    self._adb_cmd("push", str(LOCAL_TOUCHCTL), DEVICE_TOUCHCTL),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=True,
                )
                self._exec(f"chmod +x {DEVICE_TOUCHCTL}", timeout=5)
                chk = self._exec(f"[ -x {DEVICE_TOUCHCTL} ] && echo OK", timeout=5).strip()
            except Exception:
                chk = ""
        self._evdev_available = chk == "OK"
        return self._evdev_available

    def _ensure_daemon(self) -> Optional[subprocess.Popen]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self.ensure_evdev():
            return None
        try:
            self._proc = subprocess.Popen(
                self._adb_cmd("shell", f"su -c '{DEVICE_TOUCHCTL} daemon' || {DEVICE_TOUCHCTL} daemon"),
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

    def clamp_swipe_start(self, x: int, y: int) -> tuple[int, int]:
        """Clamp swipe start point inside Android gesture safe box to avoid accidental Back/Home."""
        box = (self.ui_config.get("in_game") or {}).get("android_gesture_safe_box") or {}
        x_min = int(box.get("x_min", 165))
        x_max = int(box.get("x_max", 2175))
        y_min = int(box.get("y_min", 65))
        y_max = int(box.get("y_max", 1010))
        return max(x_min, min(x_max, int(x))), max(y_min, min(y_max, int(y)))

    def tap(self, x: int, y: int) -> dict[str, Any]:
        ix, iy = int(x), int(y)
        proc = self._ensure_daemon()
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.write(f"tap {ix} {iy}\n")
                proc.stdin.flush()
                return {"ok": True, "backend": "evdev", "action": "tap", "x": ix, "y": iy}
            except Exception:
                self.close()
        subprocess.run(
            self._adb_cmd("shell", "input", "tap", str(ix), str(iy)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6,
            check=True,
        )
        return {"ok": True, "backend": "adb_input", "action": "tap", "x": ix, "y": iy}

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 240, clamp_start: bool = True) -> dict[str, Any]:
        sx, sy = self.clamp_swipe_start(x1, y1) if clamp_start else (int(x1), int(y1))
        ex, ey = int(x2), int(y2)
        dur = max(30, min(2000, int(duration_ms)))
        proc = self._ensure_daemon()
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.write(f"swipe {sx} {sy} {ex} {ey} {dur}\n")
                proc.stdin.flush()
                return {
                    "ok": True,
                    "backend": "evdev",
                    "action": "swipe",
                    "from": [sx, sy],
                    "to": [ex, ey],
                    "duration_ms": dur,
                }
            except Exception:
                self.close()
        subprocess.run(
            self._adb_cmd("shell", "input", "swipe", str(sx), str(sy), str(ex), str(ey), str(dur)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
            check=True,
        )
        return {
            "ok": True,
            "backend": "adb_input",
            "action": "swipe",
            "from": [sx, sy],
            "to": [ex, ey],
            "duration_ms": dur,
        }

    def resolve_slot_xy(self, slot_spec: str) -> tuple[int, int]:
        """Resolve symbolic slot like 'bench:0', 'board:0,3', 'shop:2', or 'x,y'."""
        in_game = self.ui_config.get("in_game") or {}
        spec = slot_spec.strip().lower()
        if spec.startswith("bench:"):
            idx = int(spec.split(":", 1)[1])
            xs = in_game.get("bench_x") or [607, 747, 887, 1027, 1166, 1306, 1446, 1585, 1725]
            by = int(in_game.get("bench_y", 950))
            if not (0 <= idx < len(xs)):
                raise ValueError(f"bench slot out of range 0..{len(xs)-1}: {idx}")
            return int(xs[idx]), by
        if spec.startswith("board:"):
            rc = spec.split(":", 1)[1].split(",")
            if len(rc) != 2:
                raise ValueError("board slot must be 'board:row,col' (row 0..3, col 0..6)")
            row, col = int(rc[0]), int(rc[1])
            rows = in_game.get("board_rows_xy") or []
            if not (0 <= row < len(rows) and 0 <= col < len(rows[row])):
                raise ValueError(f"board hex out of range: row={row}, col={col}")
            pt = rows[row][col]
            return int(pt[0]), int(pt[1])
        if spec.startswith("shop:"):
            idx = int(spec.split(":", 1)[1])
            xs = in_game.get("shop_cards_x") or [940, 1250, 1560, 1865, 2170]
            sy = int(in_game.get("shop_cards_y", 285))
            if not (0 <= idx < len(xs)):
                raise ValueError(f"shop slot out of range 0..{len(xs)-1}: {idx}")
            return int(xs[idx]), sy
        if "," in spec:
            px, py = spec.split(",", 1)
            return int(float(px)), int(float(py))
        raise ValueError(f"Unsupported slot format '{slot_spec}'. Use bench:0..8, board:r,c, shop:0..4, or x,y.")
