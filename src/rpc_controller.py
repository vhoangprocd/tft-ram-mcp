"""
src/rpc_controller.py — Persistent ADB client for the Zygisk UE5 GameThread RPC bridge (`tft_rpc`).

Requires the optional Zygisk module (`native/tft_bridge`) installed via KernelSU/Magisk
and the `tft_rpc` ARM64 binary pushed to `/data/local/tmp/tft_rpc`.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from src.tft_state_reader import detect_adb_serial

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RPC_BIN = Path(
    os.environ.get("TFT_RPC_BIN", str(REPO_ROOT / "native" / "tft_bridge" / "tft_rpc"))
)
DEVICE_RPC_BIN = "/data/local/tmp/tft_rpc"


class TFTRpcController:
    """Persistent `tft_rpc daemon` wrapper over `adb shell`."""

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
        if self._exec(f"test -x {DEVICE_RPC_BIN} && echo OK", timeout=4).strip() == "OK":
            self._bin_ready = True
            return True
        if not LOCAL_RPC_BIN.exists():
            return False
        try:
            subprocess.run(
                self._adb_cmd("push", str(LOCAL_RPC_BIN), DEVICE_RPC_BIN),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
            self._exec(f"chmod 755 {DEVICE_RPC_BIN}", timeout=4)
            self._bin_ready = True
            return True
        except Exception:
            return False

    def _ensure_daemon(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        if not self.ensure_binary():
            return False
        try:
            self._proc = subprocess.Popen(
                self._adb_cmd("shell", f"su -c '{DEVICE_RPC_BIN} daemon'"),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return True
        except Exception:
            self._proc = None
            return False

    def call(self, command: str) -> dict[str, Any]:
        cmd = (command or "").strip()
        if not cmd:
            raise ValueError("RPC command must not be empty.")
        if not self._ensure_daemon():
            return {"ok": False, "error": "tft_rpc binary not available on device (build native/tft_bridge first)"}
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(cmd + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                self.close()
                return {"ok": False, "error": "tft_rpc daemon closed pipe"}
            out = line.strip()
            return {"ok": out.startswith("OK") or out.startswith("{"), "command": cmd, "response": out}
        except Exception as exc:
            self.close()
            return {"ok": False, "command": cmd, "error": str(exc)}

    def ping(self) -> dict[str, Any]:
        return self.call("ping")

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("quit\n")
                    self._proc.stdin.flush()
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
