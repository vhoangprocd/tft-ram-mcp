// tft_bridge.cpp — Ultra-stealth Zygisk GameThread RPC bridge for TFT UE5 (libUnreal.so).
//
// Stealth design:
//  1. Allocates 1 anonymous rw-p page (RpcRing) in postAppSpecialize and passes its
//     address once via Zygisk companion -> /data/adb/modules/tft_ue5_bridge/.ring (0600).
//  2. Waits for libUnreal.so + TFTGameViewportClient, clones ONLY the heap FViewportClient
//     vtable (+0x28) slot 5 (Draw), then the init thread EXITS IMMEDIATELY.
//  3. During gameplay: ZERO extra threads, ZERO listening sockets, ZERO open fds,
//     ZERO .text/.data.rel.ro writes, ZERO filesystem touches.
//  4. External root client (tft_rpc) talks via process_vm_readv / process_vm_writev
//     (TracerPid == 0) and calls execute_job_on_gamethread() via UObject::ProcessEvent.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "zygisk.hpp"

namespace {

static constexpr uint64_t kRingMagic = 0x54465452494e4731ULL; // "TFTRING1"
static constexpr uint64_t kCompMagic = 0x544654434f4d5031ULL; // "TFTCOMP1"
static constexpr uint8_t  kCompAck   = 0x4f; // 'O'
static constexpr uint8_t  kCompErr   = 0x45; // 'E'

struct alignas(64) RpcRing {
    uint64_t magic;
    int32_t  pid;
    uint32_t ready;
    volatile uint64_t seq;
    volatile uint64_t ack;
    volatile uint64_t ticks;
    char cmd[512];
    char resp[512];
};
static_assert(sizeof(RpcRing) <= 4096);

struct CompanionMsg {
    uint64_t magic;
    int32_t  pid;
    uint32_t pad;
    uint64_t start_ticks;
    uint64_t ring_addr;
};

template <size_t N>
static inline void xor_decode(char (&dst)[N], const uint8_t (&enc)[N], uint8_t key) {
    const volatile uint8_t *p = enc;
    volatile uint8_t k = key;
    for (size_t i = 0; i < N; i++) dst[i] = static_cast<char>(p[i] ^ k);
    dst[N - 1] = '\0';
}

static bool write_all(int fd, const void *buf, size_t n) {
    const auto *p = static_cast<const uint8_t *>(buf);
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

static bool read_all(int fd, void *buf, size_t n) {
    auto *p = static_cast<uint8_t *>(buf);
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

static uint64_t read_proc_start_ticks() {
    // XOR "/proc/self/stat" (key 0x61)
    static constexpr uint8_t kStatEnc[] = {
        '/'^0x61,'p'^0x61,'r'^0x61,'o'^0x61,'c'^0x61,'/'^0x61,'s'^0x61,'e'^0x61,
        'l'^0x61,'f'^0x61,'/'^0x61,'s'^0x61,'t'^0x61,'a'^0x61,'t'^0x61, 0x61
    };
    char path[sizeof(kStatEnc)];
    xor_decode(path, kStatEnc, 0x61);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    memset(path, 0, sizeof(path));
    if (fd < 0) return 0;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    char *p = strrchr(buf, ')');
    if (!p) return 0;
    p++;
    for (int f = 3; f <= 22; f++) {
        while (*p == ' ') p++;
        if (!*p) return 0;
        char *e = p;
        while (*e && *e != ' ') e++;
        if (f == 22) {
            *e = '\0';
            return strtoull(p, nullptr, 10);
        }
        p = e;
    }
    return 0;
}

// Companion runs as root in zygiskd; writes .ring file inside /data/adb/modules/tft_ue5_bridge/
static void companion_handler(int sock) {
    CompanionMsg msg{};
    if (!read_all(sock, &msg, sizeof(msg))) return;
    uint8_t status = kCompErr;
    if (msg.magic == kCompMagic && msg.pid > 0 && msg.ring_addr >= 0x1000000000ULL) {
        // XOR "/data/adb/modules/tft_ue5_bridge/.ring.tmp" (key 0x55)
        static constexpr uint8_t kTmpEnc[] = {
            '/'^0x55,'d'^0x55,'a'^0x55,'t'^0x55,'a'^0x55,'/'^0x55,'a'^0x55,'d'^0x55,
            'b'^0x55,'/'^0x55,'m'^0x55,'o'^0x55,'d'^0x55,'u'^0x55,'l'^0x55,'e'^0x55,
            's'^0x55,'/'^0x55,'t'^0x55,'f'^0x55,'t'^0x55,'_'^0x55,'u'^0x55,'e'^0x55,
            '5'^0x55,'_'^0x55,'b'^0x55,'r'^0x55,'i'^0x55,'d'^0x55,'g'^0x55,'e'^0x55,
            '/'^0x55,'.'^0x55,'r'^0x55,'i'^0x55,'n'^0x55,'g'^0x55,'.'^0x55,'t'^0x55,
            'm'^0x55,'p'^0x55, 0x55
        };
        // XOR "/data/adb/modules/tft_ue5_bridge/.ring" (key 0x56)
        static constexpr uint8_t kFinEnc[] = {
            '/'^0x56,'d'^0x56,'a'^0x56,'t'^0x56,'a'^0x56,'/'^0x56,'a'^0x56,'d'^0x56,
            'b'^0x56,'/'^0x56,'m'^0x56,'o'^0x56,'d'^0x56,'u'^0x56,'l'^0x56,'e'^0x56,
            's'^0x56,'/'^0x56,'t'^0x56,'f'^0x56,'t'^0x56,'_'^0x56,'u'^0x56,'e'^0x56,
            '5'^0x56,'_'^0x56,'b'^0x56,'r'^0x56,'i'^0x56,'d'^0x56,'g'^0x56,'e'^0x56,
            '/'^0x56,'.'^0x56,'r'^0x56,'i'^0x56,'n'^0x56,'g'^0x56, 0x56
        };
        char tmp[sizeof(kTmpEnc)], fin[sizeof(kFinEnc)];
        xor_decode(tmp, kTmpEnc, 0x55);
        xor_decode(fin, kFinEnc, 0x56);
        int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd >= 0) {
            char line[128];
            int len = snprintf(line, sizeof(line), "%d %llu 0x%llx\n",
                               msg.pid,
                               static_cast<unsigned long long>(msg.start_ticks),
                               static_cast<unsigned long long>(msg.ring_addr));
            if (len > 0 && write_all(fd, line, static_cast<size_t>(len))) {
                fsync(fd);
                close(fd);
                chmod(tmp, 0600);
                if (rename(tmp, fin) == 0) status = kCompAck;
                else unlink(tmp);
            } else {
                close(fd);
                unlink(tmp);
            }
        }
        memset(tmp, 0, sizeof(tmp));
        memset(fin, 0, sizeof(fin));
    }
    (void)send(sock, &status, 1, MSG_NOSIGNAL);
}

// Default offsets (overridable by /data/adb/modules/tft_ue5_bridge/offsets.cfg via companion or optional)
static uint64_t g_fnamepool_off = 0xba54c80ULL;
static uint64_t g_guobj_off = 0xbaa8a60ULL;
static uint64_t g_processevent_off = 0x02da3144ULL;

static RpcRing *g_ring = nullptr;
static uint64_t g_lib_base = 0;
static uint64_t g_gvc = 0;
static uint64_t *g_fvc_vt_copy = nullptr;
static void (*g_orig_draw)(void *, void *, void *) = nullptr;

static constexpr uint32_t CHUNK_SIZE = 65536u;
static constexpr uint32_t ITEM_SIZE = 24u;
static constexpr uint32_t UOBJECT_PROCESSEVENT_VOFF = 0x268u;

static inline bool valid_ptr(uint64_t p) {
    return p >= 0x1000000000ULL && p < 0x8000000000ULL && ((p & 3ULL) == 0);
}

static bool resolve_fname(uint32_t id, char *out, size_t out_sz) {
    if (!g_lib_base || out_sz == 0) return false;
    uint32_t bidx = id >> 16;
    uint32_t off = (id & 0xFFFFu) * 2u;
    if (bidx >= 4096u) { out[0] = '\0'; return false; }
    uint64_t blk = *reinterpret_cast<volatile uint64_t *>(g_lib_base + g_fnamepool_off + 0x40ULL + bidx * 8ULL);
    if (!valid_ptr(blk) || off + 2 > 0x20000u) { out[0] = '\0'; return false; }
    uint16_t hdr = *reinterpret_cast<volatile uint16_t *>(blk + off);
    uint32_t len = hdr >> 6;
    if (len == 0 || off + 2 + len > 0x20000u) { out[0] = '\0'; return false; }
    size_t copy = len < out_sz - 1 ? len : out_sz - 1;
    memcpy(out, reinterpret_cast<const void *>(blk + off + 2), copy);
    out[copy] = '\0';
    return true;
}

static uint32_t guobj_num_elements() {
    if (!g_lib_base) return 0;
    return *reinterpret_cast<volatile uint32_t *>(g_lib_base + g_guobj_off + 0x24ULL);
}

static uint64_t guobj_get(uint32_t idx) {
    if (!g_lib_base) return 0;
    uint64_t objs_ptr = *reinterpret_cast<volatile uint64_t *>(g_lib_base + g_guobj_off + 0x10ULL);
    uint32_t num_el = *reinterpret_cast<volatile uint32_t *>(g_lib_base + g_guobj_off + 0x24ULL);
    uint32_t num_chk = *reinterpret_cast<volatile uint32_t *>(g_lib_base + g_guobj_off + 0x2cULL);
    if (!valid_ptr(objs_ptr) || idx >= num_el) return 0;
    uint32_t c = idx / CHUNK_SIZE;
    uint32_t i = idx % CHUNK_SIZE;
    if (c >= num_chk) return 0;
    uint64_t chk = *reinterpret_cast<volatile uint64_t *>(objs_ptr + static_cast<uint64_t>(c) * 8ULL);
    if (!valid_ptr(chk)) return 0;
    uint64_t obj = *reinterpret_cast<volatile uint64_t *>(chk + static_cast<uint64_t>(i) * ITEM_SIZE + 8ULL);
    return valid_ptr(obj) ? obj : 0;
}

static bool valid_uobj(uint64_t obj) {
    if (!valid_ptr(obj)) return false;
    uint32_t flags = *reinterpret_cast<volatile uint32_t *>(obj + 8ULL);
    if (flags & 0x40000000u) return false; // Garbage
    int32_t idx = *reinterpret_cast<volatile int32_t *>(obj + 0x0cULL);
    if (idx < 0) return false;
    return guobj_get(static_cast<uint32_t>(idx)) == obj;
}

static void get_uobj_name(uint64_t obj, char *out, size_t sz) {
    out[0] = '\0';
    if (!valid_ptr(obj)) return;
    uint32_t fid = *reinterpret_cast<volatile uint32_t *>(obj + 0x18ULL);
    resolve_fname(fid, out, sz);
}

static void get_uobj_class_name(uint64_t obj, char *out, size_t sz) {
    out[0] = '\0';
    if (!valid_ptr(obj)) return;
    uint64_t cls = *reinterpret_cast<volatile uint64_t *>(obj + 0x10ULL);
    if (valid_ptr(cls)) get_uobj_name(cls, out, sz);
}

struct CachedUE5 {
    uint64_t world = 0;
    uint64_t pc = 0;
    uint64_t ps = 0;
    uint64_t priv = 0;
    uint64_t cmd_sub = 0;
    uint64_t tact_sub = 0;

    uint64_t cls_cmd_sub = 0;
    uint64_t cls_tact_sub = 0;
    uint64_t cls_vm_armory_choices = 0;
    uint64_t cls_vm_armory_choice = 0;
    uint64_t cls_vm_mm = 0;
    uint64_t cls_vm_dlg = 0;
    uint64_t cls_vm_pdlg = 0;
    uint64_t cls_vm_elim = 0;
    uint64_t cls_vm_lobby = 0;

    uint64_t fn_get_cmd_sub = 0;
    uint64_t fn_get_ctrl_tact = 0;
    uint64_t fn_move_actor = 0;
    uint64_t fn_field_actor = 0;
    uint64_t fn_drag_drop = 0;
    uint64_t fn_equip_item = 0;
    uint64_t fn_combine_items = 0;
    uint64_t fn_swap_items = 0;
    uint64_t fn_move_tactician = 0;
    uint64_t fn_interact = 0;
    uint64_t fn_shop_purchase = 0;
    uint64_t fn_shop_sell = 0;
    uint64_t fn_shop_roll = 0;
    uint64_t fn_shop_exp = 0;
    uint64_t fn_shop_lock = 0;
    uint64_t fn_aug_select = 0;
    uint64_t fn_aug_reroll = 0;
    uint64_t fn_armory_select = 0;
    uint64_t fn_armory_reroll = 0;
    uint64_t fn_armory_take_all = 0;
    uint64_t fn_custom_trait_btn = 0;
    uint64_t fn_scout_player = 0;
    uint64_t fn_armory_choice_select = 0;
    uint64_t fn_mm_accept = 0;
    uint64_t fn_mm_start = 0;
    uint64_t fn_dlg_prim = 0;
    uint64_t fn_pdlg_prim = 0;
    uint64_t fn_elim_leave = 0;
    uint64_t fn_lobby_leave_eog = 0;
};

static CachedUE5 g_ue;

using ProcessEventFn = void (*)(void *, void *, void *);

static ProcessEventFn get_process_event(uint64_t obj) {
    if (valid_ptr(obj)) {
        uint64_t vt = *reinterpret_cast<volatile uint64_t *>(obj);
        if (valid_ptr(vt)) {
            uint64_t fn = *reinterpret_cast<volatile uint64_t *>(vt + UOBJECT_PROCESSEVENT_VOFF);
            if (valid_ptr(fn)) return reinterpret_cast<ProcessEventFn>(fn);
        }
    }
    return reinterpret_cast<ProcessEventFn>(g_lib_base + g_processevent_off);
}

static uint64_t find_ufunction(uint64_t uclass, const char *fn_name) {
    if (!valid_ptr(uclass)) return 0;
    uint64_t child = *reinterpret_cast<volatile uint64_t *>(uclass + 0x48ULL);
    char nm[128];
    int steps = 0;
    while (valid_ptr(child) && steps++ < 512) {
        get_uobj_name(child, nm, sizeof(nm));
        if (strcmp(nm, fn_name) == 0) return child;
        child = *reinterpret_cast<volatile uint64_t *>(child + 0x28ULL);
    }
    return 0;
}

static void refresh_ue_classes_if_needed() {
    if (valid_uobj(g_ue.cls_cmd_sub) && valid_uobj(g_ue.fn_move_actor) &&
        valid_uobj(g_ue.cls_tact_sub) && valid_uobj(g_ue.fn_get_ctrl_tact) &&
        valid_uobj(g_ue.cls_vm_mm) && valid_uobj(g_ue.fn_mm_accept)) {
        return;
    }
    uint32_t n = guobj_num_elements();
    char nm[128], cnm[64];
    for (uint32_t i = 0; i < n; i++) {
        uint64_t obj = guobj_get(i);
        if (!obj) continue;
        uint64_t cls = *reinterpret_cast<volatile uint64_t *>(obj + 0x10ULL);
        if (!valid_ptr(cls)) continue;
        get_uobj_name(obj, nm, sizeof(nm));
        if (nm[0] != 'T' || nm[1] != 'F' || nm[2] != 'T') continue;
        get_uobj_name(cls, cnm, sizeof(cnm));
        if (strcmp(cnm, "Class") != 0) continue;
        if (strcmp(nm, "TFTCommandSubsystem") == 0) g_ue.cls_cmd_sub = obj;
        else if (strcmp(nm, "TFTTacticianSubsystem") == 0) g_ue.cls_tact_sub = obj;
        else if (strcmp(nm, "TFTArmoryChoicesViewModel") == 0) g_ue.cls_vm_armory_choices = obj;
        else if (strcmp(nm, "TFTArmoryChoiceViewModel") == 0) g_ue.cls_vm_armory_choice = obj;
        else if (strcmp(nm, "TFTMatchmakingViewModel") == 0) g_ue.cls_vm_mm = obj;
        else if (strcmp(nm, "TFTDialogViewModel") == 0) g_ue.cls_vm_dlg = obj;
        else if (strcmp(nm, "TFTPopupBaseDialogViewModel") == 0) g_ue.cls_vm_pdlg = obj;
        else if (strcmp(nm, "TFTEliminationViewModel") == 0) g_ue.cls_vm_elim = obj;
        else if (strcmp(nm, "TFTLobbyViewModel") == 0) g_ue.cls_vm_lobby = obj;
        if (g_ue.cls_cmd_sub && g_ue.cls_tact_sub && g_ue.cls_vm_armory_choices &&
            g_ue.cls_vm_armory_choice && g_ue.cls_vm_mm && g_ue.cls_vm_dlg &&
            g_ue.cls_vm_pdlg && g_ue.cls_vm_elim && g_ue.cls_vm_lobby) break;
    }
    if (valid_uobj(g_ue.cls_cmd_sub)) {
        g_ue.fn_get_cmd_sub    = find_ufunction(g_ue.cls_cmd_sub, "GetCommandSubsystem");
        g_ue.fn_move_actor     = find_ufunction(g_ue.cls_cmd_sub, "Server_MoveActor");
        g_ue.fn_field_actor    = find_ufunction(g_ue.cls_cmd_sub, "Server_FieldActor");
        g_ue.fn_drag_drop      = find_ufunction(g_ue.cls_cmd_sub, "Server_DragDrop");
        g_ue.fn_equip_item     = find_ufunction(g_ue.cls_cmd_sub, "Server_EquipItem");
        g_ue.fn_combine_items  = find_ufunction(g_ue.cls_cmd_sub, "Server_CombineItems");
        g_ue.fn_swap_items     = find_ufunction(g_ue.cls_cmd_sub, "Server_SwapItems");
        g_ue.fn_move_tactician = find_ufunction(g_ue.cls_cmd_sub, "Server_MoveTactician");
        g_ue.fn_interact       = find_ufunction(g_ue.cls_cmd_sub, "Server_Interact");
        g_ue.fn_shop_purchase  = find_ufunction(g_ue.cls_cmd_sub, "Server_ShopPurchase");
        g_ue.fn_shop_sell      = find_ufunction(g_ue.cls_cmd_sub, "Server_ShopSell");
        g_ue.fn_shop_roll      = find_ufunction(g_ue.cls_cmd_sub, "Server_ShopRoll");
        g_ue.fn_shop_exp       = find_ufunction(g_ue.cls_cmd_sub, "Server_ShopExp");
        g_ue.fn_shop_lock      = find_ufunction(g_ue.cls_cmd_sub, "Server_ShopLock");
        g_ue.fn_aug_select       = find_ufunction(g_ue.cls_cmd_sub, "Server_AugmentChoiceSelect");
        g_ue.fn_aug_reroll       = find_ufunction(g_ue.cls_cmd_sub, "Server_AugmentChoiceReroll");
        g_ue.fn_armory_select    = find_ufunction(g_ue.cls_cmd_sub, "Server_ArmoryChoiceSelect");
        g_ue.fn_armory_reroll    = find_ufunction(g_ue.cls_cmd_sub, "Server_ArmoryReroll");
        g_ue.fn_armory_take_all  = find_ufunction(g_ue.cls_cmd_sub, "Server_ArmoryTakeAll");
        g_ue.fn_custom_trait_btn = find_ufunction(g_ue.cls_cmd_sub, "Server_CustomTraitButtonClicked");
        g_ue.fn_scout_player     = find_ufunction(g_ue.cls_cmd_sub, "Server_ScoutPlayer");
    }
    if (valid_uobj(g_ue.cls_tact_sub)) {
        g_ue.fn_get_ctrl_tact = find_ufunction(g_ue.cls_tact_sub, "GetControlledTactician");
    }
    if (valid_uobj(g_ue.cls_vm_armory_choice)) g_ue.fn_armory_choice_select = find_ufunction(g_ue.cls_vm_armory_choice, "Select");
    if (valid_uobj(g_ue.cls_vm_mm)) {
        g_ue.fn_mm_accept = find_ufunction(g_ue.cls_vm_mm, "AcceptMatch");
        g_ue.fn_mm_start  = find_ufunction(g_ue.cls_vm_mm, "StartMatchmaking");
    }
    if (valid_uobj(g_ue.cls_vm_dlg))   g_ue.fn_dlg_prim  = find_ufunction(g_ue.cls_vm_dlg, "SelectPrimaryOption");
    if (valid_uobj(g_ue.cls_vm_pdlg))  g_ue.fn_pdlg_prim = find_ufunction(g_ue.cls_vm_pdlg, "SelectPrimaryOption");
    if (valid_uobj(g_ue.cls_vm_elim))  g_ue.fn_elim_leave = find_ufunction(g_ue.cls_vm_elim, "LeaveGame");
    if (valid_uobj(g_ue.cls_vm_lobby)) g_ue.fn_lobby_leave_eog = find_ufunction(g_ue.cls_vm_lobby, "LeaveEndOfGame");
}

static uint64_t find_live_vm_instance(uint64_t uclass) {
    if (!valid_uobj(uclass)) return 0;
    uint32_t n = guobj_num_elements();
    char nm[96];
    for (uint32_t i = n; i > 0; i--) {
        uint64_t obj = guobj_get(i - 1);
        if (!obj) continue;
        if (*reinterpret_cast<volatile uint64_t *>(obj + 0x10ULL) != uclass) continue;
        uint32_t flags = *reinterpret_cast<volatile uint32_t *>(obj + 8ULL);
        if (flags & 0x40000000u) continue;
        get_uobj_name(obj, nm, sizeof(nm));
        if (strncmp(nm, "Default__", 9) == 0) continue;
        return obj;
    }
    return 0;
}

static void refresh_live_context() {
    refresh_ue_classes_if_needed();
    if (!valid_uobj(g_gvc)) return;
    uint64_t world = *reinterpret_cast<volatile uint64_t *>(g_gvc + 0x70ULL);
    uint64_t gi = *reinterpret_cast<volatile uint64_t *>(g_gvc + 0x78ULL);
    if (!valid_ptr(gi)) return;
    uint64_t lp_arr = *reinterpret_cast<volatile uint64_t *>(gi + 0x38ULL);
    int32_t lp_num = *reinterpret_cast<volatile int32_t *>(gi + 0x40ULL);
    if (!valid_ptr(lp_arr) || lp_num <= 0) return;
    uint64_t lp0 = *reinterpret_cast<volatile uint64_t *>(lp_arr);
    if (!valid_uobj(lp0)) return;
    uint64_t pc = *reinterpret_cast<volatile uint64_t *>(lp0 + 0x30ULL);
    uint64_t ps = valid_uobj(pc) ? *reinterpret_cast<volatile uint64_t *>(pc + 0x430ULL) : 0;
    uint64_t priv = valid_uobj(ps) ? *reinterpret_cast<volatile uint64_t *>(ps + 0x508ULL) : 0;

    g_ue.world = valid_uobj(world) ? world : 0;
    g_ue.pc = valid_uobj(pc) ? pc : 0;
    g_ue.ps = valid_uobj(ps) ? ps : 0;
    g_ue.priv = valid_uobj(priv) ? priv : 0;

    if (!valid_uobj(g_ue.cmd_sub) ||
        (valid_ptr(g_ue.priv) && *reinterpret_cast<volatile uint64_t *>(g_ue.cmd_sub + 0x20ULL) != g_ue.priv)) {
        g_ue.cmd_sub = 0;
        if (valid_uobj(g_ue.ps) && valid_uobj(g_ue.cls_cmd_sub) && valid_uobj(g_ue.fn_get_cmd_sub)) {
            uint64_t cdo = *reinterpret_cast<volatile uint64_t *>(g_ue.cls_cmd_sub + 0x110ULL);
            if (valid_uobj(cdo)) {
                struct { uint64_t player; uint64_t ret; } parms{ g_ue.ps, 0 };
                get_process_event(cdo)(reinterpret_cast<void *>(cdo), reinterpret_cast<void *>(g_ue.fn_get_cmd_sub), &parms);
                if (valid_uobj(parms.ret)) g_ue.cmd_sub = parms.ret;
            }
        }
        if (!valid_uobj(g_ue.cmd_sub) && valid_uobj(g_ue.priv)) {
            uint64_t arr = *reinterpret_cast<volatile uint64_t *>(g_ue.priv + 0x58ULL);
            int32_t cnt = *reinterpret_cast<volatile int32_t *>(g_ue.priv + 0x60ULL);
            if (valid_ptr(arr) && cnt > 0 && cnt < 64) {
                for (int32_t i = 0; i < cnt; i++) {
                    uint64_t sub = *reinterpret_cast<volatile uint64_t *>(arr + i * 8ULL);
                    if (valid_uobj(sub) && *reinterpret_cast<volatile uint64_t *>(sub + 0x10ULL) == g_ue.cls_cmd_sub) {
                        g_ue.cmd_sub = sub;
                        break;
                    }
                }
            }
        }
    }

    if (!valid_uobj(g_ue.tact_sub) ||
        (valid_ptr(g_ue.world) && *reinterpret_cast<volatile uint64_t *>(g_ue.tact_sub + 0x20ULL) != g_ue.world)) {
        g_ue.tact_sub = 0;
        if (valid_uobj(g_ue.cls_tact_sub) && valid_uobj(g_ue.world)) {
            uint32_t n = guobj_num_elements();
            for (uint32_t i = n; i > 0; i--) {
                uint64_t obj = guobj_get(i - 1);
                if (!obj) continue;
                if (*reinterpret_cast<volatile uint64_t *>(obj + 0x10ULL) == g_ue.cls_tact_sub &&
                    *reinterpret_cast<volatile uint64_t *>(obj + 0x20ULL) == g_ue.world) {
                    g_ue.tact_sub = obj;
                    break;
                }
            }
        }
    }
}

static uint64_t get_local_tactician() {
    if (!valid_uobj(g_ue.tact_sub) || !valid_uobj(g_ue.fn_get_ctrl_tact) || !valid_uobj(g_ue.ps))
        return 0;
    struct { uint64_t player; uint64_t ret; } parms{ g_ue.ps, 0 };
    get_process_event(g_ue.tact_sub)(reinterpret_cast<void *>(g_ue.tact_sub), reinterpret_cast<void *>(g_ue.fn_get_ctrl_tact), &parms);
    return valid_uobj(parms.ret) ? parms.ret : 0;
}

static void execute_job_on_gamethread(const char *cmd, char *resp, size_t resp_sz) {
    refresh_live_context();

    if (strcmp(cmd, "ping") == 0) {
        uint64_t tact = get_local_tactician();
        snprintf(resp, resp_sz,
                 "{\"ok\":true,\"pid\":%d,\"ticks\":%llu,\"world\":\"0x%llx\","
                 "\"pc\":\"0x%llx\",\"ps\":\"0x%llx\",\"cmd\":\"0x%llx\",\"tactician\":\"0x%llx\"}",
                 static_cast<int>(getpid()),
                 static_cast<unsigned long long>(g_ring ? g_ring->ticks : 0),
                 static_cast<unsigned long long>(g_ue.world),
                 static_cast<unsigned long long>(g_ue.pc),
                 static_cast<unsigned long long>(g_ue.ps),
                 static_cast<unsigned long long>(g_ue.cmd_sub),
                 static_cast<unsigned long long>(tact));
        return;
    }

    int vm_idx = 0;
    if (sscanf(cmd, "armory_pick %d", &vm_idx) == 1) {
        uint64_t vm = find_live_vm_instance(g_ue.cls_vm_armory_choices);
        if (!valid_uobj(vm) || !valid_uobj(g_ue.fn_armory_choice_select)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_armory_vm\"}");
            return;
        }
        uint64_t arr_ptr = *reinterpret_cast<volatile uint64_t *>(vm + 0x1d0ULL);
        int32_t arr_num = *reinterpret_cast<volatile int32_t *>(vm + 0x1d8ULL);
        if (!valid_ptr(arr_ptr) || vm_idx < 0 || vm_idx >= arr_num || arr_num > 8) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_armory_idx\"}");
            return;
        }
        uint64_t choice_vm = *reinterpret_cast<volatile uint64_t *>(arr_ptr + static_cast<uint64_t>(vm_idx) * 8ULL);
        if (!valid_uobj(choice_vm)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_choice_vm\"}");
            return;
        }
        uint64_t dummy = 0;
        get_process_event(choice_vm)(reinterpret_cast<void *>(choice_vm), reinterpret_cast<void *>(g_ue.fn_armory_choice_select), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"armory_pick\",\"idx\":%d}", vm_idx);
        return;
    }
    if (strcmp(cmd, "match_accept") == 0) {
        uint64_t vm = find_live_vm_instance(g_ue.cls_vm_mm);
        if (!valid_uobj(vm) || !valid_uobj(g_ue.fn_mm_accept)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_mm_vm\"}");
            return;
        }
        uint64_t dummy = 0;
        get_process_event(vm)(reinterpret_cast<void *>(vm), reinterpret_cast<void *>(g_ue.fn_mm_accept), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"match_accept\"}");
        return;
    }
    if (strcmp(cmd, "match_start") == 0) {
        uint64_t vm = find_live_vm_instance(g_ue.cls_vm_mm);
        if (!valid_uobj(vm) || !valid_uobj(g_ue.fn_mm_start)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_mm_vm\"}");
            return;
        }
        uint64_t dummy = 0;
        get_process_event(vm)(reinterpret_cast<void *>(vm), reinterpret_cast<void *>(g_ue.fn_mm_start), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"match_start\"}");
        return;
    }
    if (strcmp(cmd, "dialog_primary") == 0) {
        uint64_t d1 = find_live_vm_instance(g_ue.cls_vm_dlg);
        if (valid_uobj(d1) && (*reinterpret_cast<volatile uint8_t *>(d1 + 0x1b0ULL) & 1) && valid_uobj(g_ue.fn_dlg_prim)) {
            uint64_t dummy = 0;
            get_process_event(d1)(reinterpret_cast<void *>(d1), reinterpret_cast<void *>(g_ue.fn_dlg_prim), &dummy);
            snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"dialog_primary\",\"src\":\"dlg\"}");
            return;
        }
        uint64_t d2 = find_live_vm_instance(g_ue.cls_vm_pdlg);
        if (valid_uobj(d2) && (*reinterpret_cast<volatile uint8_t *>(d2 + 0x1b0ULL) & 1) && valid_uobj(g_ue.fn_pdlg_prim)) {
            uint64_t dummy = 0;
            get_process_event(d2)(reinterpret_cast<void *>(d2), reinterpret_cast<void *>(g_ue.fn_pdlg_prim), &dummy);
            snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"dialog_primary\",\"src\":\"pdlg\"}");
            return;
        }
        snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_active_dialog\"}");
        return;
    }
    if (strcmp(cmd, "leave_eliminated") == 0) {
        uint64_t vm = find_live_vm_instance(g_ue.cls_vm_elim);
        if (!valid_uobj(vm) || !valid_uobj(g_ue.fn_elim_leave)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_elim_vm\"}");
            return;
        }
        uint64_t dummy = 0;
        get_process_event(vm)(reinterpret_cast<void *>(vm), reinterpret_cast<void *>(g_ue.fn_elim_leave), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"leave_eliminated\"}");
        return;
    }
    if (strcmp(cmd, "leave_eog") == 0) {
        uint64_t vm = find_live_vm_instance(g_ue.cls_vm_lobby);
        if (!valid_uobj(vm) || !valid_uobj(g_ue.fn_lobby_leave_eog)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_lobby_vm\"}");
            return;
        }
        uint64_t dummy = 0;
        get_process_event(vm)(reinterpret_cast<void *>(vm), reinterpret_cast<void *>(g_ue.fn_lobby_leave_eog), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"leave_eog\"}");
        return;
    }

    if (!valid_uobj(g_ue.cmd_sub)) {
        snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_cmd_sub\"}");
        return;
    }
    // Check TFTCommandSubsystem bEnabled (+0x460) before sending RPC so we never call during disabled state
    uint8_t cmd_enabled = *reinterpret_cast<volatile uint8_t *>(g_ue.cmd_sub + 0x460ULL);
    if (!cmd_enabled) {
        snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"cmd_disabled\"}");
        return;
    }

    ProcessEventFn pe = get_process_event(g_ue.cmd_sub);
    unsigned long long a1 = 0, a2 = 0;
    int32_t i1 = 0, i2 = 0;
    double x = 0.0, y = 0.0, z = 0.0;

    if (sscanf(cmd, "move_actor %llx %llx %d", &a1, &a2, &i1) == 3) {
        if (!valid_uobj(a1) || !valid_uobj(a2) || !valid_uobj(g_ue.fn_move_actor)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_move_actor_args\"}");
            return;
        }
        struct { uint64_t actor; uint64_t grid; int32_t slot; uint32_t pad; } p{ (uint64_t)a1, (uint64_t)a2, i1, 0 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_move_actor), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"move_actor\",\"slot\":%d}", i1);
        return;
    }
    if (sscanf(cmd, "field_actor %llx", &a1) == 1) {
        if (!valid_uobj(a1) || !valid_uobj(g_ue.fn_field_actor)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_field_actor_args\"}");
            return;
        }
        struct { uint64_t actor; } p{ (uint64_t)a1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_field_actor), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"field_actor\"}");
        return;
    }
    if (sscanf(cmd, "drag_drop %llx %llx", &a1, &a2) == 2) {
        if (!valid_uobj(a1) || !valid_uobj(a2) || !valid_uobj(g_ue.fn_drag_drop)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_drag_drop_args\"}");
            return;
        }
        struct { uint64_t dragged; uint64_t dropped; } p{ (uint64_t)a1, (uint64_t)a2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_drag_drop), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"drag_drop\"}");
        return;
    }
    if (sscanf(cmd, "equip_item %llx %llx", &a1, &a2) == 2) {
        if (!valid_uobj(a1) || !valid_uobj(a2) || !valid_uobj(g_ue.fn_equip_item)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_equip_item_args\"}");
            return;
        }
        struct { uint64_t item; uint64_t actor; } p{ (uint64_t)a1, (uint64_t)a2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_equip_item), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"equip_item\"}");
        return;
    }
    if (sscanf(cmd, "combine_items %llx %llx", &a1, &a2) == 2) {
        if (!valid_uobj(a1) || !valid_uobj(a2) || !valid_uobj(g_ue.fn_combine_items)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_combine_items_args\"}");
            return;
        }
        struct { uint64_t item1; uint64_t item2; } p{ (uint64_t)a1, (uint64_t)a2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_combine_items), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"combine_items\"}");
        return;
    }
    if (sscanf(cmd, "swap_items %llx %llx", &a1, &a2) == 2) {
        if (!valid_uobj(a1) || !valid_uobj(a2) || !valid_uobj(g_ue.fn_swap_items)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_swap_items_args\"}");
            return;
        }
        struct { uint64_t item1; uint64_t item2; } p{ (uint64_t)a1, (uint64_t)a2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_swap_items), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"swap_items\"}");
        return;
    }
    int force_flag = 1;
    if (sscanf(cmd, "move_tactician %lf %lf %lf %d", &x, &y, &z, &force_flag) >= 3) {
        uint64_t tact = get_local_tactician();
        if (!valid_uobj(tact) || !valid_uobj(g_ue.fn_move_tactician)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_tactician_or_fn\"}");
            return;
        }
        struct __attribute__((packed)) {
            uint64_t tactician;
            double ox, oy, oz;
            double dx, dy, dz;
            uint8_t bForce;
            uint8_t pad[7];
        } p{};
        p.tactician = tact;
        p.ox = x; p.oy = y; p.oz = z + 500.0;
        p.dx = 0.0; p.dy = 0.0; p.dz = -1.0;
        p.bForce = force_flag ? 1 : 0;
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_move_tactician), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"move_tactician\",\"x\":%.1f,\"y\":%.1f,\"z\":%.1f}", x, y, z);
        return;
    }
    if (sscanf(cmd, "interact %llx %lf %lf %lf", &a1, &x, &y, &z) == 4) {
        if (!valid_uobj(a1) || !valid_uobj(g_ue.fn_interact)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_interact_args\"}");
            return;
        }
        struct __attribute__((packed)) {
            uint64_t actor;
            double lx, ly, lz;
            uint64_t tag;
        } p{};
        p.actor = (uint64_t)a1; p.lx = x; p.ly = y; p.lz = z; p.tag = 0;
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_interact), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"interact\"}");
        return;
    }
    if (sscanf(cmd, "shop_buy %d", &i1) == 1) {
        if (!valid_uobj(g_ue.fn_shop_purchase)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_shop_purchase\"}");
            return;
        }
        struct { int32_t idx; } p{ i1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_shop_purchase), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"shop_buy\",\"idx\":%d}", i1);
        return;
    }
    if (sscanf(cmd, "shop_sell %llx", &a1) == 1) {
        if (!valid_uobj(a1) || !valid_uobj(g_ue.fn_shop_sell)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"bad_shop_sell_args\"}");
            return;
        }
        struct { uint64_t actor; } p{ (uint64_t)a1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_shop_sell), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"shop_sell\"}");
        return;
    }
    if (strcmp(cmd, "shop_roll") == 0) {
        if (!valid_uobj(g_ue.fn_shop_roll)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_shop_roll\"}");
            return;
        }
        uint64_t dummy = 0;
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_shop_roll), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"shop_roll\"}");
        return;
    }
    if (strcmp(cmd, "shop_exp") == 0) {
        if (!valid_uobj(g_ue.fn_shop_exp)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_shop_exp\"}");
            return;
        }
        uint64_t dummy = 0;
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_shop_exp), &dummy);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"shop_exp\"}");
        return;
    }
    if (sscanf(cmd, "shop_lock %d", &i1) == 1) {
        if (!valid_uobj(g_ue.fn_shop_lock)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_shop_lock\"}");
            return;
        }
        struct { uint8_t bInLocked; uint8_t pad[7]; } p{ static_cast<uint8_t>(i1 ? 1 : 0), {0, 0, 0, 0, 0, 0, 0} };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_shop_lock), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"shop_lock\",\"locked\":%s}", i1 ? "true" : "false");
        return;
    }
    if (sscanf(cmd, "augment_select %d", &i1) == 1) {
        if (!valid_uobj(g_ue.fn_aug_select)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_aug_select\"}");
            return;
        }
        struct { int32_t idx; } p{ i1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_aug_select), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"augment_select\",\"idx\":%d}", i1);
        return;
    }
    if (sscanf(cmd, "augment_reroll %d", &i1) == 1) {
        if (!valid_uobj(g_ue.fn_aug_reroll)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_aug_reroll\"}");
            return;
        }
        struct { int32_t idx; } p{ i1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_aug_reroll), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"augment_reroll\",\"idx\":%d}", i1);
        return;
    }
    if (strcmp(cmd, "armory_reroll") == 0) {
        if (!valid_uobj(g_ue.fn_armory_reroll)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_armory_reroll\"}");
            return;
        }
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_armory_reroll), nullptr);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"armory_reroll\"}");
        return;
    }
    if (sscanf(cmd, "armory_take_all %d", &i1) == 1) {
        if (!valid_uobj(g_ue.fn_armory_take_all)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_armory_take_all\"}");
            return;
        }
        struct { int32_t armory_id; } p{ i1 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_armory_take_all), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"armory_take_all\",\"id\":%d}", i1);
        return;
    }
    unsigned long long ta = 0;
    if (sscanf(cmd, "custom_trait_btn %llx", &ta) == 1) {
        if (!valid_uobj(g_ue.fn_custom_trait_btn) || !valid_ptr(static_cast<uint64_t>(ta))) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_custom_trait_btn\"}");
            return;
        }
        struct { uint64_t trait_actor; } p{ static_cast<uint64_t>(ta) };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_custom_trait_btn), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"custom_trait_btn\"}");
        return;
    }
    if (sscanf(cmd, "armory_select %d %d", &i1, &i2) == 2) {
        if (!valid_uobj(g_ue.fn_armory_select)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_armory_select\"}");
            return;
        }
        struct { int32_t armory_id; int32_t idx; } p{ i1, i2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_armory_select), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"armory_select\",\"id\":%d,\"idx\":%d}", i1, i2);
        return;
    }
    if (sscanf(cmd, "scout_player %d %d", &i1, &i2) >= 1) {
        if (!valid_uobj(g_ue.fn_scout_player)) {
            snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"no_fn_scout_player\"}");
            return;
        }
        struct __attribute__((packed)) { int32_t pid; uint8_t bIssued; uint8_t pad[3]; int32_t dir; } p{ i1, 1, {0,0,0}, i2 };
        pe(reinterpret_cast<void *>(g_ue.cmd_sub), reinterpret_cast<void *>(g_ue.fn_scout_player), &p);
        snprintf(resp, resp_sz, "{\"ok\":true,\"op\":\"scout_player\",\"pid\":%d}", i1);
        return;
    }

    snprintf(resp, resp_sz, "{\"ok\":false,\"err\":\"unknown_cmd\"}");
}

static void hook_fvc_draw(void *fvc_this, void *viewport, void *canvas) {
    if (g_ring) {
        __atomic_fetch_add(&g_ring->ticks, 1ULL, __ATOMIC_RELAXED);
        uint64_t seq = __atomic_load_n(&g_ring->seq, __ATOMIC_ACQUIRE);
        uint64_t ack = g_ring->ack;
        if (seq != ack) {
            char local_cmd[512];
            memcpy(local_cmd, g_ring->cmd, sizeof(local_cmd));
            local_cmd[sizeof(local_cmd) - 1] = '\0';
            execute_job_on_gamethread(local_cmd, g_ring->resp, sizeof(g_ring->resp));
            __atomic_store_n(&g_ring->ack, seq, __ATOMIC_RELEASE);
        }
    }
    if (g_orig_draw) {
        g_orig_draw(fvc_this, viewport, canvas);
    }
}

static int find_libunreal_cb(struct dl_phdr_info *info, size_t, void *) {
    if (!info->dlpi_name) return 0;
    // XOR "libUnreal.so" (key 0x37)
    static constexpr uint8_t kLibEnc[] = {
        'l'^0x37,'i'^0x37,'b'^0x37,'U'^0x37,'n'^0x37,'r'^0x37,
        'e'^0x37,'a'^0x37,'l'^0x37,'.'^0x37,'s'^0x37,'o'^0x37, 0x37
    };
    char target[sizeof(kLibEnc)];
    xor_decode(target, kLibEnc, 0x37);
    const char *hit = strstr(info->dlpi_name, target);
    memset(target, 0, sizeof(target));
    if (hit) {
        g_lib_base = static_cast<uint64_t>(info->dlpi_addr);
        return 1;
    }
    return 0;
}

static bool install_gvc_hook() {
    uint32_t n = guobj_num_elements();
    if (n < 50000) return false;
    char nm[96], cnm[64];
    uint64_t found_gvc = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t obj = guobj_get(i);
        if (!obj) continue;
        get_uobj_class_name(obj, cnm, sizeof(cnm));
        if (strcmp(cnm, "TFTGameViewportClient") != 0) continue;
        get_uobj_name(obj, nm, sizeof(nm));
        if (strncmp(nm, "Default__", 9) == 0) continue;
        found_gvc = obj;
        break;
    }
    if (!valid_uobj(found_gvc)) return false;

    uint64_t fvc_vt = *reinterpret_cast<volatile uint64_t *>(found_gvc + 0x28ULL);
    if (!valid_ptr(fvc_vt)) return false;
    if (fvc_vt == reinterpret_cast<uint64_t>(g_fvc_vt_copy)) {
        g_gvc = found_gvc;
        return true;
    }

    if (!g_fvc_vt_copy) {
        g_fvc_vt_copy = static_cast<uint64_t *>(calloc(64, sizeof(uint64_t)));
    }
    memcpy(g_fvc_vt_copy, reinterpret_cast<const void *>(fvc_vt), 64 * sizeof(uint64_t));
    g_orig_draw = reinterpret_cast<void (*)(void *, void *, void *)>(g_fvc_vt_copy[5]);
    g_fvc_vt_copy[5] = reinterpret_cast<uint64_t>(&hook_fvc_draw);
    __sync_synchronize();
    *reinterpret_cast<volatile uint64_t *>(found_gvc + 0x28ULL) = reinterpret_cast<uint64_t>(g_fvc_vt_copy);
    g_gvc = found_gvc;
    return true;
}

// One-shot init thread: binds GameViewportClient heap vtable hook and EXITS (zero persistent threads!).
static void *init_thread(void *) {
    while (!g_lib_base) {
        dl_iterate_phdr(find_libunreal_cb, nullptr);
        if (!g_lib_base) usleep(150000);
    }
    while (!install_gvc_hook()) {
        usleep(150000);
    }
    if (g_ring) {
        __atomic_store_n(&g_ring->ready, 1u, __ATOMIC_RELEASE);
    }
    return nullptr;
}

class TftBridgeModule final : public zygisk::ModuleBase {
public:
    void onLoad(zygisk::Api *api, JNIEnv *env) override {
        api_ = api;
        env_ = env;
    }

    void preAppSpecialize(zygisk::AppSpecializeArgs *args) override {
        target_ = false;
        if (env_ && args && args->nice_name) {
            const char *name = env_->GetStringUTFChars(args->nice_name, nullptr);
            if (name) {
                // XOR "com.riotgames.league.teamfighttacticsvn" (key 0x2a)
                static constexpr uint8_t kPkgEnc[] = {
                    'c'^0x2a,'o'^0x2a,'m'^0x2a,'.'^0x2a,'r'^0x2a,'i'^0x2a,'o'^0x2a,'t'^0x2a,
                    'g'^0x2a,'a'^0x2a,'m'^0x2a,'e'^0x2a,'s'^0x2a,'.'^0x2a,'l'^0x2a,'e'^0x2a,
                    'a'^0x2a,'g'^0x2a,'u'^0x2a,'e'^0x2a,'.'^0x2a,'t'^0x2a,'e'^0x2a,'a'^0x2a,
                    'm'^0x2a,'f'^0x2a,'i'^0x2a,'g'^0x2a,'h'^0x2a,'t'^0x2a,'t'^0x2a,'a'^0x2a,
                    'c'^0x2a,'t'^0x2a,'i'^0x2a,'c'^0x2a,'s'^0x2a,'v'^0x2a,'n'^0x2a, 0x2a
                };
                char pkg[sizeof(kPkgEnc)];
                xor_decode(pkg, kPkgEnc, 0x2a);
                target_ = (strcmp(name, pkg) == 0);
                memset(pkg, 0, sizeof(pkg));
                env_->ReleaseStringUTFChars(args->nice_name, name);
            }
        }
        if (target_) {
            void *mem = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem != MAP_FAILED) {
                g_ring = static_cast<RpcRing *>(mem);
                memset(g_ring, 0, sizeof(RpcRing));
                g_ring->magic = kRingMagic;
                g_ring->pid = static_cast<int32_t>(getpid());

                if (api_) {
                    int cfd = api_->connectCompanion();
                    if (cfd >= 0) {
                        CompanionMsg msg{ kCompMagic, g_ring->pid, 0, read_proc_start_ticks(), reinterpret_cast<uint64_t>(g_ring) };
                        if (write_all(cfd, &msg, sizeof(msg))) {
                            pollfd pfd{ cfd, POLLIN, 0 };
                            if (poll(&pfd, 1, 1500) == 1) {
                                uint8_t ack = 0;
                                (void)read_all(cfd, &ack, 1);
                            }
                        }
                        close(cfd);
                    }
                }
            }
        } else if (api_) {
            api_->setOption(zygisk::DLCLOSE_MODULE_LIBRARY);
        }
    }

    void preServerSpecialize(zygisk::ServerSpecializeArgs *) override {
        target_ = false;
        if (api_) api_->setOption(zygisk::DLCLOSE_MODULE_LIBRARY);
    }

    void postAppSpecialize(const zygisk::AppSpecializeArgs *) override {
        if (!target_) return;
        pthread_t tid;
        if (pthread_create(&tid, nullptr, init_thread, nullptr) == 0) {
            pthread_detach(tid);
        }
    }

private:
    zygisk::Api *api_ = nullptr;
    JNIEnv *env_ = nullptr;
    bool target_ = false;
};

} // namespace

REGISTER_ZYGISK_MODULE(TftBridgeModule)
REGISTER_ZYGISK_COMPANION(companion_handler)
