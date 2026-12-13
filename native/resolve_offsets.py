#!/usr/bin/env python3
"""
resolve_offsets.py — Automatically locate `FNamePool` and `GUObjectArray` VAs in
any `libUnreal.so` binary and write `native/offsets.json`.

Uses the exact ARM64 code patterns verified on TFT Mobile:
  1. FNamePool: xref to `"ByteProperty"` -> `FName::StaticInit` -> caller of
     `FNamePool::FNamePool(void)` passing `ADRP + ADD` singleton VA.
  2. GUObjectArray: xref to UTF-16LE `"Maximum number of UObjects"` ->
     `FUObjectArray::AllocateUObjectIndex` -> prologue `ADRP + ADD` VA.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Optional

from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM

import os
DEFAULT_SO = Path(__file__).resolve().parent / "libs" / "libUnreal.so"
OUT_JSON = Path(__file__).resolve().parent / "offsets.json"


def _parse_text_seg(data: bytes) -> tuple[int, int, int]:
    e_phoff = struct.unpack_from("<Q", data, 0x20)[0]
    e_phentsize = struct.unpack_from("<H", data, 0x36)[0]
    e_phnum = struct.unpack_from("<H", data, 0x38)[0]
    best = (0, 0, 0)
    for i in range(e_phnum):
        p_type, p_flags, p_off, p_va, _, p_fsz, _, _ = struct.unpack_from(
            "<IIQQQQQQ", data, e_phoff + i * e_phentsize
        )
        if p_type == 1 and (p_flags & 1) and p_fsz > best[2]:
            best = (p_va, p_off, p_fsz)
    return best


def _find_adrp_add_xrefs(
    code: bytes, text_va: int, target_va: int, limit: int = 8
) -> list[int]:
    target_page = target_va & ~0xFFF
    target_lo = target_va & 0xFFF
    hits: list[int] = []
    n = len(code) // 4
    for i in range(n - 1):
        insn = struct.unpack_from("<I", code, i * 4)[0]
        if (insn & 0x9F000000) != 0x90000000:
            continue
        pc = text_va + i * 4
        rd = insn & 0x1F
        immlo = (insn >> 29) & 3
        immhi = (insn >> 5) & 0x7FFFF
        imm = (immhi << 2) | immlo
        if imm & (1 << 20):
            imm -= 1 << 21
        page = (pc & ~0xFFF) + (imm << 12)
        if page != target_page:
            continue
        for j in range(1, min(7, n - i)):
            ins2 = struct.unpack_from("<I", code, (i + j) * 4)[0]
            if (ins2 & 0xFFC00000) == 0x91000000:
                rn = (ins2 >> 5) & 0x1F
                imm12 = (ins2 >> 10) & 0xFFF
                if rn == rd and imm12 == target_lo:
                    hits.append(pc)
                    if len(hits) >= limit:
                        return hits
    return hits


def _extract_adrp_adds(code_slice: bytes, va_start: int) -> list[tuple[int, int]]:
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    insns = list(md.disasm(code_slice, va_start))
    out: list[tuple[int, int]] = []
    for i, ins in enumerate(insns):
        if ins.mnemonic == "adrp":
            parts = ins.op_str.split(",")
            reg = parts[0].strip()
            page = int(parts[1].strip().lstrip("#"), 16)
            for j in range(i + 1, min(i + 5, len(insns))):
                nins = insns[j]
                if nins.mnemonic == "add" and f", {reg}," in nins.op_str:
                    imm = int(nins.op_str.split(",")[-1].strip().lstrip("#"), 16)
                    out.append((ins.address, page + imm))
                    break
    return out


def resolve(so_path: Path = DEFAULT_SO) -> dict[str, str]:
    data = so_path.read_bytes()
    text_va, text_off, text_sz = _parse_text_seg(data)
    text_delta = text_va - text_off
    code = data[text_off : text_off + text_sz]

    # 1) Resolve FNamePool
    bp_off = data.find(b"ByteProperty\x00")
    assert bp_off != -1, "ByteProperty not found"
    xrefs = _find_adrp_add_xrefs(code, text_va, bp_off, limit=4)
    assert xrefs, "No xref to ByteProperty"
    fn_va = None
    # FName::StaticInit prologue calls FNamePool singleton initializer ~0x200 bytes earlier
    probe_va = xrefs[0] - 0x300
    for addr, target in _extract_adrp_adds(
        data[probe_va - text_delta : probe_va - text_delta + 0x200], probe_va
    ):
        if target > text_va + text_sz:
            fn_va = target
    assert fn_va is not None, "FNamePool VA not resolved"

    # 2) Resolve GUObjectArray
    max_obj_off = data.find("Maximum number of UObjects".encode("utf-16le"))
    assert max_obj_off != -1, "Maximum number of UObjects not found"
    uxrefs = _find_adrp_add_xrefs(code, text_va, max_obj_off, limit=4)
    assert uxrefs, "No xref to Maximum number of UObjects"
    gu_va = None
    uprobe = uxrefs[0] - 0x450
    for addr, target in _extract_adrp_adds(
        data[uprobe - text_delta : uprobe - text_delta + 0x200], uprobe
    ):
        if target > text_va + text_sz:
            gu_va = target
            break
    assert gu_va is not None, "GUObjectArray VA not resolved"

    return {
        "so_size": str(len(data)),
        "fnamepool": hex(fn_va),
        "guobjectarray": hex(gu_va),
    }


EXPECTED_SCHEMA = {
    "TFTStageViewModel": {"StageNumber": "0x158", "RoundNumber": "0x15c"},
    "TFTPlayerViewModel": {"Experience": "0x14c", "Gold": "0x158", "Level": "0x160"},
    "TFTScoreboardViewModel": {"Armies": "0x140", "LocalArmy": "0x160"},
    "TFTShopViewModel": {"ShopItems": "0x2d0"},
    "TFTArmy": {"BenchSize": "0x740", "BoardSize": "0x744", "Actors": "0x788"},
    "TFTHealthBarViewModel": {"Level": "0x1ec", "Items": "0x1f8"},
}


def verify_schema(serial: Optional[str] = None) -> bool:
    """Verify hardcoded UClass field offsets against the running game via uobj_scan."""
    import subprocess
    serial = serial or os.environ.get("TFT_ADB_SERIAL", "")
    adb_prefix = ["adb", "-s", serial] if serial else ["adb"]
    cls_names = " ".join(EXPECTED_SCHEMA.keys())
    cmd = (
        'P=$(pidof com.riotgames.league.teamfighttacticsvn); P=${P%% *}; '
        'B=0x$(grep -m1 libUnreal.so /proc/$P/maps | cut -d- -f1); '
        f'for c in {cls_names}; do '
        '  A=$(/data/local/tmp/uobj_scan $P $B scan $c 2>/dev/null | awk -v k="name=${c}_0" "/cls=Class / && index(\\$0,k){print \\$2; exit}"); '
        '  [ -n "$A" ] && /data/local/tmp/uobj_scan $P $B class $A; '
        'done'
    )
    out = subprocess.check_output(
        [*adb_prefix, "exec-out", cmd],
        stdin=subprocess.DEVNULL, text=True, timeout=20,
    )
    ok = True
    cur_cls = None
    found: dict[str, dict[str, str]] = {}
    for line in out.splitlines():
        if line.startswith("=== Class "):
            cur_cls = line.split()[2]
            found.setdefault(cur_cls, {})
        elif cur_cls and line.strip().startswith("+0x"):
            parts = line.split()
            off = parts[0].lstrip("+")
            pname = parts[3]
            found[cur_cls][pname] = off
    for cname, fields in EXPECTED_SCHEMA.items():
        for fname, exp in fields.items():
            got = found.get(cname, {}).get(fname)
            if got != exp:
                print(f"[SCHEMA MISMATCH] {cname}.{fname}: expected {exp}, got {got}")
                ok = False
    if ok:
        print("[schema] All UClass offsets verified against live process.")
    return ok


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_verify = "--verify" in sys.argv[1:]
    do_schema = "--verify-schema" in sys.argv[1:]
    so = Path(args[0]) if args else DEFAULT_SO
    res = resolve(so)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    if do_schema:
        if not verify_schema():
            return 1
    if do_verify:
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "src" / "tft_state_reader.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
