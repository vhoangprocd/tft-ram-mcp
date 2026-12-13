# tft-ram-mcp — TFT Mobile RAM State & External Control MCP Server

**Model Context Protocol (MCP)** server cho **Đấu Trường Chân Lý Mobile (TFT Mobile / UE5)** hoạt động hoàn toàn theo cơ chế **đọc RAM ngoài tiến trình (read-only) + điều khiển cảm ứng ngoài (`evdev`/ADB)** — **KHÔNG hook hàm, KHÔNG inject thư viện, KHÔNG Zygisk**.

## Kiến trúc

```mermaid
flowchart LR
    AI["AI Agent / MCP Client<br/>(Claude / Antigravity / OpenCode / Cursor)"] -->|"JSON-RPC 2.0 (stdio)"| MCP["mcp_server.py"]
    MCP -->|"ADB persistent pipe (~10-25ms)"| STATE["native/tft_state<br/>(process_vm_readv ONLY)"]
    MCP -->|"ADB persistent pipe (~10ms)"| TOUCH["native/touchctl<br/>(Linux evdev / adb input)"]
    MCP -->|"adb exec-out screencap (in-RAM)"| FB["src/ram_screencap.py"]
    STATE -.->|"Read-only UE5 ViewModels"| GAME["TFT Mobile Process"]
    TOUCH -.->|"Hardware touch events"| INPUT["/dev/input/event*"]
```

### Nguyên tắc thiết kế (Zero-Hook / RAM-Only)

1. **Read-Only UE5 RAM Reader (`native/tft_state.c` + `src/tft_state_reader.py`)**:
   - Chỉ dùng syscall `process_vm_readv` để đọc `FNamePool`, `GUObjectArray`, và các UE5 ViewModels / Actors trực tiếp từ RAM.
   - Chạy ở chế độ `daemon` qua pipe `adb shell` (~10–25ms mỗi lần đọc), không OCR, không ghi file ảnh ra bộ nhớ.
   - Trích xuất: `screen`, `stage`, `timer`, `gold`, `level`, `xp`, `self_hp`, `placement`, `shop`, `units` (kèm tọa độ màn hình 2D chiếu từ 3D camera matrix), `board_slots`, `bench_slots`, `items`, `active_traits`, `augments`, `anvil_items`, `loots` (hộp báu vật kèm tọa độ 2D), `carousel_units`, `scoreboard`, `combat_recap`, `toast`.
2. **In-RAM Framebuffer Probe (`src/ram_screencap.py`)**:
   - Đọc luồng pixel RGBA thô từ `adb exec-out screencap` trực tiếp trên RAM (không ghi PNG/file tạm) để dò màu pixel khi cần.
3. **External Input Controller (`native/touchctl.c` + `src/touch_controller.py`)**:
   - Gửi thao tác `tap`/`swipe` qua `evdev` multi-touch (`touchctl daemon`) hoặc tự động fallback sang `adb shell input`.
   - Có vùng bảo vệ `android_gesture_safe_box` tránh kéo nhầm cử chỉ Back/Home của Android.
4. **Pure Python Stdlib MCP Server (`mcp_server.py`)**:
   - Không cần cài thêm thư viện Python bên thứ ba (chạy ngay với Python 3.10+).
   - Hỗ trợ chuẩn MCP `2024-11-05` qua `stdio` (`tools/list`, `tools/call`, `resources/list`, `resources/read`).

## Danh sách MCP Tools

| Tool | Mô tả |
|---|---|
| `tft_device_status` | Kiểm tra thiết bị ADB, PID game, base `libUnreal.so`, trạng thái binary `tft_state`/`touchctl` và offsets. |
| `tft_get_state` | Đọc toàn bộ trạng thái trận đấu trực tiếp từ RAM (`rescan`, `raw`). |
| `tft_get_summary` | Bản tóm tắt gọn nhẹ tối ưu token cho LLM (stage, gold, HP, level, shop, board/bench, items, augments, traits, orbs). |
| `tft_world_to_screen` | Chiếu tọa độ 3D UE5 `[x, y, z]` sang tọa độ màn hình 2D `[x, y]` bằng camera matrix hiện tại trong RAM. |
| `tft_tap` | Chạm vào tọa độ `(x, y)` qua `evdev` / `adb input`. |
| `tft_swipe` | Kéo/thả từ `(x1, y1)` đến `(x2, y2)` trong `duration_ms` (có safe-box). |
| `tft_buy_shop` | Mua tướng ở ô shop `0..4`. |
| `tft_reroll` | Roll lại cửa hàng. |
| `tft_buy_xp` | Mua kinh nghiệm (XP). |
| `tft_move_unit` | Di chuyển tướng theo slot ký hiệu (`bench:0..8`, `board:row,col`) hoặc tọa độ `x,y`. |
| `tft_pick_choice` | Chọn Lõi nâng cấp (`kind="augment"`, `0..2`) hoặc Đe/Armory (`kind="armory"`, `0..3`). |
| `tft_collect_orbs` | Đọc vị trí hộp báu vật từ RAM (chiếu 3D->2D) và tự chạm để nhặt. |
| `tft_ram_pixel_probe` | Chụp framebuffer trực tiếp trên RAM và lấy mã màu RGB tại danh sách tọa độ `[x, y]`. |

### MCP Resources

- `tft://state/live` — Snapshot JSON trạng thái game trực tiếp từ RAM.
- `tft://config/ui-coordinates` — Bản đồ tọa độ UI `2340x1080`.
- `tft://config/offsets` — Offset `FNamePool` / `GUObjectArray` hiện tại.

## Cài đặt & Build

### 1. Build binary ARM64 (Android NDK)

Cần Android NDK (`aarch64-linux-android*-clang`) và thiết bị Android đã root bật ADB:

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
chmod +x native/build.sh
./native/build.sh
```

Script sẽ build 2 binary sạch (không hook):
- `native/tft_state`
- `native/touchctl`

Đẩy lên thiết bị (hoặc để `mcp_server.py` tự động `adb push` lần đầu):

```bash
adb push native/tft_state /data/local/tmp/tft_state
adb push native/touchctl /data/local/tmp/touchctl
adb shell chmod +x /data/local/tmp/tft_state /data/local/tmp/touchctl
```

### 2. Cập nhật Offset sau khi game update (tùy chọn)

Khi `libUnreal.so` cập nhật phiên bản mới, chạy script static resolver (cần `capstone`: `pip install capstone`):

```bash
python3 native/resolve_offsets.py /path/to/libUnreal.so
```

Script tự động tìm `FNamePool` và `GUObjectArray` và ghi vào `native/offsets.json`.

### 3. Kết nối với MCP Client (Claude Desktop / Antigravity / OpenCode / Cursor)

Thêm cấu hình sau vào file MCP config của client (xem mẫu trong `examples/`):

```json
{
  "mcpServers": {
    "tft-ram": {
      "command": "python3",
      "args": ["/path/to/tft-ram-mcp/mcp_server.py"],
      "env": {
        "TFT_ADB_SERIAL": ""
      }
    }
  }
}
```

> Để trống `TFT_ADB_SERIAL` nếu muốn tự động chọn thiết bị ADB online đầu tiên. Có thể đặt `TFT_PACKAGE` nếu dùng bản TFT Global (`com.riotgames.league.teamfighttactics`).

## Ghi chú

- Kho mã nguồn này chỉ chứa phần **đọc RAM bên ngoài (`process_vm_readv`)**, **chụp framebuffer trên RAM**, và **điều khiển cảm ứng ngoài (`evdev`/ADB)** — hoàn toàn không chứa bất kỳ mã hook hàm, Zygisk, hay inject tiến trình nào.
- Tọa độ mẫu trong `config/ui_coordinates.json` được canh cho màn hình ngang `2340x1080`; bạn có thể điều chỉnh lại cho tỷ lệ màn hình thiết bị của mình.

## License

MIT
