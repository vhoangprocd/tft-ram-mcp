#!/usr/bin/env python3
"""
ram_screencap.py — Zero-disk-I/O Android framebuffer capture directly in RAM.

Streams raw RGBA pixels from `adb exec-out screencap` into memory without writing
any image files to phone storage or host disk.
"""

from __future__ import annotations

import struct
import subprocess
from typing import Any, Optional

from .tft_state_reader import detect_adb_serial


def capture_raw_ram(serial: Optional[str] = None, timeout: int = 8) -> dict[str, Any]:
    """Capture raw RGBA framebuffer in RAM and return metadata + raw pixel buffer."""
    dev = detect_adb_serial(serial)
    cmd = ["adb", "-s", dev, "exec-out", "screencap"] if dev else ["adb", "exec-out", "screencap"]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    buf = proc.stdout
    if len(buf) < 16:
        raise RuntimeError(f"screencap returned too few bytes ({len(buf)}): {proc.stderr.decode(errors='ignore')}")
    width, height, fmt = struct.unpack_from("<III", buf, 0)
    expected_pixels = width * height * 4
    header_size = len(buf) - expected_pixels
    if header_size not in (12, 16):
        raise RuntimeError(f"Unexpected screencap header size={header_size} for {width}x{height} fmt={fmt}")
    return {
        "width": width,
        "height": height,
        "format": fmt,
        "header_size": header_size,
        "bytes": len(buf),
        "pixels": memoryview(buf)[header_size:],
    }


def probe_pixels_ram(points: list[list[int]], serial: Optional[str] = None) -> dict[str, Any]:
    """Sample RGB values at one or more [x, y] coordinates directly in RAM."""
    frame = capture_raw_ram(serial=serial)
    w, h = frame["width"], frame["height"]
    px = frame["pixels"]
    samples: list[dict[str, Any]] = []
    for pt in points:
        x, y = int(pt[0]), int(pt[1])
        if 0 <= x < w and 0 <= y < h:
            off = (y * w + x) * 4
            r, g, b, a = px[off], px[off + 1], px[off + 2], px[off + 3]
            samples.append({
                "x": x,
                "y": y,
                "rgb": [r, g, b],
                "rgba": [r, g, b, a],
                "hex": f"#{r:02x}{g:02x}{b:02x}",
            })
        else:
            samples.append({"x": x, "y": y, "error": f"out_of_bounds ({w}x{h})"})
    return {
        "width": w,
        "height": h,
        "format": frame["format"],
        "total_bytes": frame["bytes"],
        "samples": samples,
    }
