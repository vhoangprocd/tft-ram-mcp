# tft-ram-mcp — TFT Mobile MCP Server, UE5 RAM/Hook Bridge & Set 19 v10 Autoplay Stack

Bộ công cụ đầy đủ cho **Đấu Trường Chân Lý Mobile (TFT Mobile / UE5)** gồm:

1. **MCP Server (`mcp_server.py`)**: chuẩn MCP `2024-11-05` qua `stdio` hỗ trợ cả **đọc RAM ngoài tiến trình (`process_vm_readv`) + điều khiển cảm ứng ngoài (`evdev`/ADB)** lẫn **Zygisk UE5 GameThread RPC Hook** tùy chọn.
2. **UE5 Native RAM Reader & Zygisk RPC Hook (`native/`)**:
   - `native/tft_state.c` + `src/tft_state_reader.py`: đọc trực tiếp `FNamePool`, `GUObjectArray`, ViewModels/Actors từ RAM (~10–25ms/tick, hỗ trợ HP/Shield/Mana live & scoreboard bench/board).
   - `native/touchctl.c` + `src/touch_controller.py`: cảm ứng `evdev` đa điểm + safe-box chống vuốt nhầm cạnh màn hình.
   - `native/tft_bridge/` (`tft_bridge.cpp`, `tft_rpc.c`, `zygisk.hpp`, `module/`): Zygisk module hook `ProcessEvent` trên GameThread của UE5, cho phép gọi trực tiếp các lệnh game (`shop_buy`, `shop_roll`, `shop_exp`, `equip_item`, `move_actor`, `augment_select`, `armory_pick`, `move_tactician`, `match_accept`, ...).
3. **Full Set 19 AI Autoplay Engine & v10 Trained Models**:
   - `smart_autoplay.py` + `brain.py` + `device_guard.py` + `vision_ram.py` + `run_ranked_top1_loop.sh`.
   - `rl/` + `sim/`: các bộ cố vấn neural và mô phỏng giao tranh hex 8x7 (`sim/combat_core.cpp`).
   - **Bộ trọng số v10 đi kèm sẵn** (không kèm dataset huấn luyện hay log cá nhân):
     - `rl/tft_rl_policy.npz` (v10 RL policy)
     - `rl/tft_board_nn.npz` (v5 board evaluator trong bundle v10)
     - `rl/tft_item_nn.npz` (v5 item evaluator trong bundle v10)
     - `sim/models/tft_sim_policy_v1.npz` (v4 hex-sim policy 664-dim trong bundle v10)
     - `rl/unified_colab_v10_report.json` (báo cáo metric tổng hợp v10)

## Kiến trúc

```mermaid
flowchart LR
    AI["AI Agent / MCP Client"] -->|"JSON-RPC 2.0 (stdio)"| MCP["mcp_server.py"]
    PILOT["smart_autoplay.py + brain.py<br/>(v10 RL / Board / Item / Sim NN)"] --> STATE
    PILOT --> TOUCH
    PILOT --> RPC
    MCP --> STATE["native/tft_state<br/>(process_vm_readv)"]
    MCP --> TOUCH["native/touchctl<br/>(evdev / adb input)"]
    MCP --> RPC["native/tft_bridge/tft_rpc<br/>(Zygisk GameThread RPC)"]
    MCP --> FB["src/ram_screencap.py"]
    STATE -.->|"Read-only RAM"| GAME["TFT Mobile (UE5)"]
    RPC -.->|"Optional Zygisk Hook"| GAME
    TOUCH -.->|"Hardware Touch"| INPUT["/dev/input/event*"]
```

## Cài đặt & Build

### 1. Cài đặt Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Build binary ARM64 (Android NDK)

Cần Android NDK (`aarch64-linux-android*-clang`) và thiết bị Android đã root bật ADB:

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk

# Build RAM reader (tft_state) + touch controller (touchctl)
chmod +x native/build.sh
./native/build.sh

# Build Zygisk UE5 RPC hook (TFT-UE5-Bridge-v1.0.zip + tft_rpc)
chmod +x native/tft_bridge/build.sh
./native/tft_bridge/build.sh
```

Đẩy binary lên thiết bị và cài module Zygisk (qua KernelSU / Magisk):

```bash
adb push native/tft_state /data/local/tmp/tft_state
adb push native/touchctl /data/local/tmp/touchctl
adb push native/tft_bridge/tft_rpc /data/local/tmp/tft_rpc
adb shell chmod +x /data/local/tmp/tft_state /data/local/tmp/touchctl /data/local/tmp/tft_rpc
# Flash native/tft_bridge/dist/TFT-UE5-Bridge-v1.0.zip trong KernelSU / Magisk Manager và reboot
```

### 3. Build C++ Hex-Combat Simulator (tùy chọn cho `sim/`)

```bash
g++ -O3 -std=c++17 -shared -fPIC -o sim/libtft_combat.so sim/combat_core.cpp
```

### 4. Cập nhật UE5 Offset sau khi game update

```bash
pip install capstone
python3 native/resolve_offsets.py /path/to/libUnreal.so
```

## Chạy MCP Server

Cấu hình vào MCP client (Claude Desktop / Antigravity / OpenCode / Cursor):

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

### Danh sách MCP Tools

| Tool | Mô tả |
|---|---|
| `tft_device_status` | Kiểm tra thiết bị ADB, PID game, base `libUnreal.so`, trạng thái `tft_state`/`touchctl`/`tft_rpc` và offsets. |
| `tft_get_state` | Đọc toàn bộ trạng thái trận đấu trực tiếp từ UE5 RAM (`rescan`, `raw`). |
| `tft_get_summary` | Bản tóm tắt gọn nhẹ tối ưu token cho LLM. |
| `tft_world_to_screen` | Chiếu tọa độ 3D UE5 `[x, y, z]` sang tọa độ màn hình 2D `[x, y]`. |
| `tft_tap` / `tft_swipe` | Điều khiển cảm ứng ngoài qua `evdev` / `adb input`. |
| `tft_buy_shop` / `tft_reroll` / `tft_buy_xp` | Mua tướng, roll shop, mua XP. |
| `tft_move_unit` | Di chuyển tướng giữa `bench:0..8` và `board:row,col`. |
| `tft_pick_choice` | Chọn Lõi nâng cấp (`augment`) hoặc Đe/Armory (`armory`). |
| `tft_collect_orbs` | Đọc vị trí hộp báu vật từ RAM và chạm để nhặt. |
| `tft_ram_pixel_probe` | Chụp framebuffer trên RAM và lấy màu RGB. |
| `tft_rpc_status` | Ping Zygisk UE5 GameThread RPC bridge (`tft_rpc`). |
| `tft_rpc_call` | Gọi trực tiếp lệnh RPC trên GameThread (`shop_buy`, `shop_roll`, `equip_item`, `move_actor`, `augment_select`, `armory_pick`, `move_tactician`, ...). |

## Chạy Full Autoplay (Set 19 + v10 Models)

```bash
# Chạy 1 trận đơn lẻ (tự nhận thiết bị ADB hoặc chỉ định qua TFT_ADB_SERIAL)
export TFT_ADB_SERIAL=""
python3 smart_autoplay.py

# Hoặc chạy vòng lặp tự động đánh ranked + tự phục hồi ADB/pin
chmod +x run_ranked_top1_loop.sh
./run_ranked_top1_loop.sh
```

> Đặt `TFT_PACKAGE=com.riotgames.league.teamfighttactics` nếu dùng bản TFT Global thay vì bản VN.

## Lưu ý quyền riêng tư & dữ liệu

- Repo này **chỉ bao gồm mã nguồn, dữ liệu tham chiếu tĩnh của Set 19 cần để chạy, và trọng số mô hình v10 đã huấn luyện**.
- Toàn bộ dataset huấn luyện (`dataset/`, `*_dataset.npz`), log trận đấu / telemetry (`logs/`), và thông tin thiết bị cá nhân đều được loại trừ.

## License

MIT
