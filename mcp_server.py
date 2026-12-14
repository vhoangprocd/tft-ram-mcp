#!/usr/bin/env python3
"""
mcp_server.py — Zero-dependency Model Context Protocol (MCP) stdio server for
TFT Mobile RAM State Inspection, External Input Control, and Optional Zygisk UE5 RPC Hook.

Architecture:
- Read game state directly from UE5 RAM via `process_vm_readv` (`native/tft_state.c`)
  over a persistent ADB daemon (~10-25ms/tick, zero OCR).
- Optional in-RAM framebuffer pixel probing (`adb exec-out screencap`, zero disk I/O).
- External touch control via `evdev` (`native/touchctl.c`) or `adb shell input`.
- Optional Zygisk GameThread `ProcessEvent` RPC hook (`native/tft_bridge/` + `tft_rpc`)
  for zero-drag direct actions (`shop_buy`, `shop_roll`, `equip_item`, `move_actor`, etc.).
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ram_screencap import probe_pixels_ram
from src.tft_state_reader import (
    ANVIL_CENTERS_2,
    ANVIL_CENTERS_3,
    ANVIL_CENTERS_4,
    AUGMENT_CENTERS,
    DEVICE_BIN,
    OFFSETS_JSON,
    PKG,
    TFTMemoryReader,
    _load_offsets,
    detect_adb_serial,
    world_to_screen,
)
from src.rpc_controller import DEVICE_RPC_BIN, TFTRpcController
from src.touch_controller import DEFAULT_UI_CONFIG, DEVICE_TOUCHCTL, TouchController

SERVER_NAME = "tft-ram-mcp"
SERVER_VERSION = "2.0.0"
PROTOCOL_VERSION = "2024-11-05"

_reader: Optional[TFTMemoryReader] = None
_touch: Optional[TouchController] = None
_rpc: Optional[TFTRpcController] = None


def get_reader(serial: Optional[str] = None) -> TFTMemoryReader:
    global _reader
    resolved = detect_adb_serial(serial)
    if _reader is None or (resolved and _reader.serial != resolved):
        if _reader is not None:
            _reader.close()
        _reader = TFTMemoryReader(serial=resolved or None)
    return _reader


def get_touch(serial: Optional[str] = None) -> TouchController:
    global _touch
    resolved = detect_adb_serial(serial)
    if _touch is None or (resolved and _touch.serial != resolved):
        if _touch is not None:
            _touch.close()
        _touch = TouchController(serial=resolved or None)
    return _touch


def get_rpc(serial: Optional[str] = None) -> TFTRpcController:
    global _rpc
    resolved = detect_adb_serial(serial)
    if _rpc is None or (resolved and _rpc.serial != resolved):
        if _rpc is not None:
            _rpc.close()
        _rpc = TFTRpcController(serial=resolved or None)
    return _rpc


def _cleanup() -> None:
    if _reader is not None:
        _reader.close()
    if _touch is not None:
        _touch.close()
    if _rpc is not None:
        _rpc.close()


atexit.register(_cleanup)


TOOLS: list[dict[str, Any]] = [
    {
        "name": "tft_device_status",
        "description": "Check ADB device connection, TFT process PID, libUnreal.so base, tft_state/touchctl availability, and UE5 offsets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "serial": {"type": "string", "description": "Optional ADB device serial (defaults to TFT_ADB_SERIAL or auto-detect)."}
            },
        },
    },
    {
        "name": "tft_get_state",
        "description": "Read full live TFT Mobile game state directly from UE5 RAM via process_vm_readv (zero hooks, ~10-25ms).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rescan": {"type": "boolean", "description": "Force full GUObjectArray pointer rescan (use after match transition).", "default": False},
                "raw": {"type": "boolean", "description": "Return raw JSON emitted by tft_state daemon instead of normalized parsed state.", "default": False},
                "serial": {"type": "string", "description": "Optional ADB device serial."},
            },
        },
    },
    {
        "name": "tft_get_summary",
        "description": "Read a compact, token-efficient summary of the live RAM state (screen, stage, gold, level, HP, shop, units, items, augments, traits, loot orbs).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rescan": {"type": "boolean", "default": False},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_world_to_screen",
        "description": "Project a 3D UE5 world coordinate [x, y, z] to 2D screen [x, y] using the current live camera matrix read from RAM.",
        "inputSchema": {
            "type": "object",
            "required": ["pos"],
            "properties": {
                "pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "3D UE5 world coordinates [x, y, z].",
                },
                "width": {"type": "integer", "default": 2340},
                "height": {"type": "integer", "default": 1080},
                "z_bias": {"type": "number", "default": 0.0},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_tap",
        "description": "Send an external touch tap at screen coordinates (x, y) via evdev touchctl daemon or adb input (no game hook).",
        "inputSchema": {
            "type": "object",
            "required": ["x", "y"],
            "properties": {
                "x": {"type": "integer", "description": "Screen X coordinate."},
                "y": {"type": "integer", "description": "Screen Y coordinate."},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_swipe",
        "description": "Send an external touch drag/swipe from (x1, y1) to (x2, y2) over duration_ms via evdev or adb input (edge-gesture safe).",
        "inputSchema": {
            "type": "object",
            "required": ["x1", "y1", "x2", "y2"],
            "properties": {
                "x1": {"type": "integer"},
                "y1": {"type": "integer"},
                "x2": {"type": "integer"},
                "y2": {"type": "integer"},
                "duration_ms": {"type": "integer", "default": 240},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_buy_shop",
        "description": "Buy a champion from shop slot 0..4 via external touch.",
        "inputSchema": {
            "type": "object",
            "required": ["slot"],
            "properties": {
                "slot": {"type": "integer", "minimum": 0, "maximum": 4, "description": "Shop slot index (0-4)."},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_reroll",
        "description": "Reroll the shop via external touch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_buy_xp",
        "description": "Buy XP via external touch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_move_unit",
        "description": "Drag a champion between symbolic slots ('bench:0..8', 'board:row,col', or 'x,y') via external touch.",
        "inputSchema": {
            "type": "object",
            "required": ["src", "dst"],
            "properties": {
                "src": {"type": "string", "description": "Source slot: 'bench:0'..'bench:8', 'board:0,0'..'board:3,6', or 'x,y'."},
                "dst": {"type": "string", "description": "Destination slot: 'bench:0'..'bench:8', 'board:0,0'..'board:3,6', or 'x,y'."},
                "duration_ms": {"type": "integer", "default": 260},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_pick_choice",
        "description": "Pick an Augment (kind='augment', index=0..2) or Armory/Anvil item (kind='armory', index=0..3) via external touch.",
        "inputSchema": {
            "type": "object",
            "required": ["kind", "index"],
            "properties": {
                "kind": {"type": "string", "enum": ["augment", "armory"]},
                "index": {"type": "integer", "minimum": 0, "maximum": 3},
                "total_choices": {"type": "integer", "minimum": 2, "maximum": 4, "default": 4, "description": "For armory/anvil: number of visible choices (2, 3, or 4)."},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_collect_orbs",
        "description": "Read live loot orb positions from RAM (projected 3D->2D) and tap each orb to collect it via external touch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_orbs": {"type": "integer", "minimum": 1, "maximum": 12, "default": 6},
                "delay_ms": {"type": "integer", "minimum": 100, "maximum": 2000, "default": 650},
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_ram_pixel_probe",
        "description": "Capture raw Android framebuffer directly in RAM (zero disk writes) and sample RGB values at given [x, y] coordinates.",
        "inputSchema": {
            "type": "object",
            "required": ["points"],
            "properties": {
                "points": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "description": "List of [x, y] pixel coordinates to sample in RAM.",
                },
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_rpc_status",
        "description": "Ping the optional Zygisk UE5 GameThread RPC bridge (`native/tft_bridge` + `tft_rpc`) to verify hook liveness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "serial": {"type": "string"},
            },
        },
    },
    {
        "name": "tft_rpc_call",
        "description": "Execute a direct UE5 GameThread RPC command via `tft_rpc` (e.g. `shop_buy 0`, `shop_roll`, `shop_exp`, `augment_select 1`, `armory_pick 0`, `equip_item <item_ptr> <unit_ptr>`, `move_actor <unit_ptr> <slot_ptr> 0`, `move_tactician <x> <y> <z> 1`, `match_accept`, `match_start`).",
        "inputSchema": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": "RPC command line sent to `tft_rpc daemon`."},
                "serial": {"type": "string"},
            },
        },
    },
]


RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "tft://state/live",
        "name": "Live TFT RAM State",
        "description": "Live parsed TFT Mobile game state read from UE5 RAM via process_vm_readv.",
        "mimeType": "application/json",
    },
    {
        "uri": "tft://config/ui-coordinates",
        "name": "UI Coordinates Map",
        "description": "2340x1080 landscape UI coordinate map for external touch control.",
        "mimeType": "application/json",
    },
    {
        "uri": "tft://config/offsets",
        "name": "UE5 Offsets",
        "description": "Current FNamePool and GUObjectArray offsets for libUnreal.so.",
        "mimeType": "application/json",
    },
]


def _compact_summary(st: dict[str, Any]) -> dict[str, Any]:
    return {
        "screen": st.get("screen"),
        "stage": st.get("stage"),
        "timer": st.get("timer"),
        "gold": st.get("gold"),
        "level": st.get("level"),
        "xp": st.get("xp_text"),
        "hp": st.get("self_hp"),
        "placement": st.get("placement"),
        "alive_count": st.get("alive_count"),
        "team_size": f"{st.get('team_size', 0)}/{st.get('team_size_max', 0)}",
        "streak": st.get("streak"),
        "shop_open": st.get("shop_open"),
        "shop": [
            {"slot": s.get("slot"), "name": s.get("name"), "cost": s.get("cost"), "sold": s.get("sold")}
            for s in (st.get("shop") or [])
        ],
        "board_units": [
            {"name": u.get("name"), "stars": u.get("stars"), "xy": u.get("xy"), "items": u.get("items")}
            for u in (st.get("units") or [])
            if u.get("zone") == "board"
        ],
        "bench_units": [
            {"name": u.get("name"), "stars": u.get("stars"), "xy": u.get("xy"), "items": u.get("items")}
            for u in (st.get("units") or [])
            if u.get("zone") == "bench"
        ],
        "items": st.get("items") or [],
        "active_traits": st.get("active_traits") or [],
        "augments": st.get("augments") or [],
        "anvil_items": st.get("anvil_items") or [],
        "loots": st.get("loots") or [],
        "toast": st.get("toast") if (st.get("toast") or {}).get("active") else None,
        "parse_ms": st.get("parse_ms"),
    }


def _handle_tool(name: str, args: dict[str, Any]) -> Any:
    serial = args.get("serial") or None

    if name == "tft_device_status":
        dev = detect_adb_serial(serial)
        adb_prefix = ["adb", "-s", dev] if dev else ["adb"]
        fn_off, gu_off = _load_offsets()
        info: dict[str, Any] = {
            "serial": dev or None,
            "package": PKG,
            "offsets": {"fnamepool": fn_off, "guobjectarray": gu_off},
            "tft_state_on_device": False,
            "touchctl_on_device": False,
            "tft_rpc_on_device": False,
            "tft_pid": None,
            "libunreal_base": None,
        }
        if not dev:
            info["error"] = "No online ADB device detected. Connect a rooted Android device or set TFT_ADB_SERIAL."
            return info
        probe_cmd = (
            f"echo BIN_STATE=$([ -x {DEVICE_BIN} ] && echo 1 || echo 0); "
            f"echo BIN_TOUCH=$([ -x {DEVICE_TOUCHCTL} ] && echo 1 || echo 0); "
            f"echo BIN_RPC=$([ -x {DEVICE_RPC_BIN} ] && echo 1 || echo 0); "
            f"P=$(pidof {PKG} 2>/dev/null | awk '{{print $1}}'); echo PID=$P; "
            f"if [ -n \"$P\" ]; then B=$(grep -m1 libUnreal.so /proc/$P/maps 2>/dev/null | cut -d- -f1); echo BASE=$B; fi"
        )
        out = subprocess.check_output(
            [*adb_prefix, "exec-out", probe_cmd],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=6,
        )
        for line in out.splitlines():
            if line.startswith("BIN_STATE="):
                info["tft_state_on_device"] = line.endswith("1")
            elif line.startswith("BIN_TOUCH="):
                info["touchctl_on_device"] = line.endswith("1")
            elif line.startswith("BIN_RPC="):
                info["tft_rpc_on_device"] = line.endswith("1")
            elif line.startswith("PID="):
                val = line.split("=", 1)[1].strip()
                info["tft_pid"] = int(val) if val.isdigit() else None
            elif line.startswith("BASE="):
                val = line.split("=", 1)[1].strip()
                info["libunreal_base"] = f"0x{val}" if val else None
        return info

    if name == "tft_get_state":
        rdr = get_reader(serial)
        rescan = bool(args.get("rescan", False))
        if args.get("raw", False):
            data = rdr.read_raw(rescan=rescan)
        else:
            data = rdr.parse_state(catalog=None, rescan=rescan)
        if data is None:
            raise RuntimeError("Failed to read TFT RAM state. Verify ADB connection, root access, tft_state binary, and that TFT Mobile is running.")
        return data

    if name == "tft_get_summary":
        rdr = get_reader(serial)
        st = rdr.parse_state(catalog=None, rescan=bool(args.get("rescan", False)))
        if st is None:
            raise RuntimeError("Failed to read TFT RAM state.")
        return _compact_summary(st)

    if name == "tft_world_to_screen":
        rdr = get_reader(serial)
        st = rdr.parse_state(catalog=None, rescan=False)
        if st is None or not st.get("camera"):
            raise RuntimeError("Live camera matrix unavailable in RAM (is TFT in-game?).")
        xy = world_to_screen(
            args["pos"],
            st["camera"],
            w=int(args.get("width", 2340)),
            h=int(args.get("height", 1080)),
            z_bias=float(args.get("z_bias", 0.0)),
        )
        return {"pos": args["pos"], "xy": xy, "camera": st["camera"]}

    if name == "tft_tap":
        tc = get_touch(serial)
        return tc.tap(int(args["x"]), int(args["y"]))

    if name == "tft_swipe":
        tc = get_touch(serial)
        return tc.swipe(
            int(args["x1"]),
            int(args["y1"]),
            int(args["x2"]),
            int(args["y2"]),
            duration_ms=int(args.get("duration_ms", 240)),
        )

    if name == "tft_buy_shop":
        tc = get_touch(serial)
        x, y = tc.resolve_slot_xy(f"shop:{int(args['slot'])}")
        res = tc.tap(x, y)
        res["slot"] = int(args["slot"])
        return res

    if name == "tft_reroll":
        tc = get_touch(serial)
        pt = (tc.ui_config.get("in_game") or {}).get("reroll") or [2200, 710]
        return tc.tap(int(pt[0]), int(pt[1]))

    if name == "tft_buy_xp":
        tc = get_touch(serial)
        pt = (tc.ui_config.get("in_game") or {}).get("buy_xp") or [195, 955]
        return tc.tap(int(pt[0]), int(pt[1]))

    if name == "tft_move_unit":
        tc = get_touch(serial)
        x1, y1 = tc.resolve_slot_xy(str(args["src"]))
        x2, y2 = tc.resolve_slot_xy(str(args["dst"]))
        res = tc.swipe(x1, y1, x2, y2, duration_ms=int(args.get("duration_ms", 260)))
        res["src"] = args["src"]
        res["dst"] = args["dst"]
        return res

    if name == "tft_pick_choice":
        tc = get_touch(serial)
        kind = str(args["kind"])
        idx = int(args["index"])
        if kind == "augment":
            if not (0 <= idx < len(AUGMENT_CENTERS)):
                raise ValueError(f"augment index must be 0..{len(AUGMENT_CENTERS)-1}")
            pt = AUGMENT_CENTERS[idx]
        else:
            total = int(args.get("total_choices", 4))
            centers = ANVIL_CENTERS_2 if total == 2 else (ANVIL_CENTERS_3 if total == 3 else ANVIL_CENTERS_4)
            if not (0 <= idx < len(centers)):
                raise ValueError(f"armory index must be 0..{len(centers)-1}")
            pt = centers[idx]
        res = tc.tap(int(pt[0]), int(pt[1]))
        res["kind"] = kind
        res["index"] = idx
        return res

    if name == "tft_collect_orbs":
        rdr = get_reader(serial)
        tc = get_touch(serial)
        st = rdr.parse_state(catalog=None, rescan=False)
        if st is None:
            raise RuntimeError("Failed to read RAM state for loot orbs.")
        loots = st.get("loots") or []
        max_orbs = int(args.get("max_orbs", 6))
        delay_s = max(0.1, float(args.get("delay_ms", 650)) / 1000.0)
        tapped: list[dict[str, Any]] = []
        for orb in loots[:max_orbs]:
            xy = orb.get("xy")
            if xy and len(xy) == 2:
                res = tc.tap(int(xy[0]), int(xy[1]))
                tapped.append({"orb": orb, "tap": res})
                time.sleep(delay_s)
        return {"found_orbs": len(loots), "tapped": tapped}

    if name == "tft_ram_pixel_probe":
        return probe_pixels_ram(args["points"], serial=serial)

    if name == "tft_rpc_status":
        return get_rpc(serial).ping()

    if name == "tft_rpc_call":
        return get_rpc(serial).call(str(args["command"]))

    raise KeyError(f"Unknown tool: {name}")


def _handle_resource_read(uri: str) -> str:
    if uri == "tft://state/live":
        st = get_reader().parse_state(catalog=None, rescan=False)
        return json.dumps(st or {"error": "unavailable"}, indent=2, ensure_ascii=False)
    if uri == "tft://config/ui-coordinates":
        return DEFAULT_UI_CONFIG.read_text(encoding="utf-8")
    if uri == "tft://config/offsets":
        return OFFSETS_JSON.read_text(encoding="utf-8")
    raise KeyError(f"Unknown resource URI: {uri}")


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> Optional[dict[str, Any]]:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no id and require no response
    if method == "notifications/initialized" or req_id is None:
        return None

    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result_obj = _handle_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result_obj, indent=2, ensure_ascii=False),
                            }
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": RESOURCES}}

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            text = _handle_resource_read(uri)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text,
                        }
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _send(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
