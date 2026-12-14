// tft_state.c — Ultra-fast (<5ms in daemon mode) 100% external read-only TFT Mobile UE5 state reader.
// Uses process_vm_readv ONLY (zero injection, zero Vanguard/Pso userfaultfd hooks).
//
// Build:
//   aarch64-linux-android34-clang -O2 -o tft_state tft_state.c
// Usage:
//   tft_state <pid> <libUnreal_base_hex> [--rescan] [--offsets FNAME_HEX GUOBJ_HEX]
//   tft_state daemon [--offsets FNAME_HEX GUOBJ_HEX]
//     (in daemon mode, reads lines: "read", "rescan", or "<pid> <base_hex> [rescan]")
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <ctype.h>
#include <sys/uio.h>

#define DEFAULT_FNAMEPOOL_OFF 0xba54c80ULL
#define FNAMEPOOL_BLK_OFF     0x40ULL
#define DEFAULT_GUOBJ_OFF     0xbaa8a60ULL
#define CHUNK_SIZE            65536u
#define ITEM_SIZE             24u
#define MAX_BLOCKS            4096u
#define BATCH                 256u
#define UOBJ_HDR_SZ           0x28u
#define CACHE_PATH            "/data/local/tmp/tft_state_cache.bin"
#define CACHE_MAGIC           0x5446543au
#define PKG_NAME              "com.riotgames.league.teamfighttacticsvn"

typedef struct {
    uint32_t magic;
    int32_t  pid;
    uint64_t base;
    uint64_t vm_stage;
    uint64_t vm_players;
    uint64_t vm_scoreboard;
    uint64_t vm_shop;
    uint64_t vm_augments;
    uint64_t vm_armory;
    uint64_t vm_carousel;
    uint64_t vm_lobby;
    uint64_t vm_matchmaking;
    uint64_t vm_elimination;
    uint64_t vm_traits;
    uint64_t vm_items;
    uint64_t vm_dialog;
    uint64_t vm_popup_dialog;
    uint64_t vm_healthbars;
    uint64_t vm_gvc;
    uint64_t sub_loot_world;
    uint64_t sub_loot_player;
    uint64_t sub_carousel;
    uint64_t sub_arena;
    uint64_t sub_encounter;
    uint64_t vm_toasts;
    uint64_t sub_toast;
    uint64_t vm_combat_recap;
    uint64_t cls_tftloot;
} VMCache;

static uint64_t g_fnamepool_off = DEFAULT_FNAMEPOOL_OFF;
static uint64_t g_guobj_off     = DEFAULT_GUOBJ_OFF;

static pid_t target_pid = -1;
static uint64_t target_base = 0;
static uint64_t fname_blocks[MAX_BLOCKS];
static uint8_t *block_cache[MAX_BLOCKS];
static uint64_t g_chk_ptrs[128];
static uint32_t g_num_chk = 0;
static uint32_t g_num_el  = 0;

static int valid_ptr(uint64_t p) {
    return p >= 0x1000000000ULL && p < 0x8000000000ULL;
}

static void reset_fname_cache(void) {
    for (uint32_t i = 0; i < MAX_BLOCKS; i++) {
        if ((uintptr_t)block_cache[i] > 1) free(block_cache[i]);
        block_cache[i] = NULL;
    }
    memset(fname_blocks, 0, sizeof(fname_blocks));
}

static ssize_t vm_read(uint64_t addr, void *buf, size_t len) {
    if (!valid_ptr(addr) || len == 0 || target_pid <= 0) return -1;
    struct iovec local = { .iov_base = buf, .iov_len = len };
    struct iovec remote = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    return process_vm_readv(target_pid, &local, 1, &remote, 1, 0);
}

static uint64_t resolve_weak_obj(uint32_t obj_idx) {
    if (obj_idx == 0 || obj_idx >= g_num_el) return 0;
    uint32_t c = obj_idx / CHUNK_SIZE;
    uint32_t i = obj_idx % CHUNK_SIZE;
    if (c >= g_num_chk || !valid_ptr(g_chk_ptrs[c])) return 0;
    uint64_t obj = 0;
    if (vm_read(g_chk_ptrs[c] + (uint64_t)i * ITEM_SIZE + 8, &obj, 8) != 8) return 0;
    return valid_ptr(obj) ? obj : 0;
}

static void refresh_guobj_chunks(uint64_t base) {
    uint8_t gu[0x40];
    if (vm_read(base + g_guobj_off, gu, sizeof(gu)) != sizeof(gu)) return;
    uint64_t objs_ptr = *(uint64_t *)(gu + 0x10);
    g_num_el  = *(uint32_t *)(gu + 0x24);
    g_num_chk = *(uint32_t *)(gu + 0x2c);
    if (g_num_chk > 128) g_num_chk = 128;
    if (valid_ptr(objs_ptr) && g_num_chk > 0) {
        vm_read(objs_ptr, g_chk_ptrs, g_num_chk * sizeof(uint64_t));
    }
}

static const char *resolve_fname(uint32_t id, char *out, size_t out_sz) {
    uint32_t bidx = id >> 16;
    uint32_t off  = (id & 0xFFFFu) * 2u;
    if (bidx >= MAX_BLOCKS || !fname_blocks[bidx]) { out[0] = '\0'; return out; }
    if (!block_cache[bidx]) {
        block_cache[bidx] = malloc(0x20000);
        if (!block_cache[bidx] || vm_read(fname_blocks[bidx], block_cache[bidx], 0x20000) <= 0) {
            free(block_cache[bidx]);
            block_cache[bidx] = (uint8_t *)1;
        }
    }
    if ((uintptr_t)block_cache[bidx] <= 1 || off + 2 > 0x20000) { out[0] = '\0'; return out; }
    uint16_t hdr = *(uint16_t *)(block_cache[bidx] + off);
    uint32_t len = hdr >> 6;
    if (len == 0 || off + 2 + len > 0x20000) { out[0] = '\0'; return out; }
    size_t copy = len < out_sz - 1 ? len : out_sz - 1;
    memcpy(out, block_cache[bidx] + off + 2, copy);
    out[copy] = '\0';
    return out;
}

static void init_fnames(uint64_t base) {
    reset_fname_cache();
    vm_read(base + g_fnamepool_off + FNAMEPOOL_BLK_OFF, fname_blocks, 512 * sizeof(uint64_t));
}

// Read equipped TFTItemData FNames directly from TFTCharacter->ItemHolderComponent (+0x6b8) -> Items.Items (+0x2a8)
static int read_unit_equipped_items(uint64_t actor, char out_items[3][64]) {
    if (!valid_ptr(actor)) return 0;
    uint64_t ihc = 0;
    if (vm_read(actor + 0x6b8, &ihc, 8) != 8 || !valid_ptr(ihc)) return 0;
    uint8_t arr[16];
    if (vm_read(ihc + 0x2a8, arr, sizeof(arr)) != sizeof(arr)) return 0;
    uint64_t data_ptr = *(uint64_t *)(arr + 0);
    uint32_t num = *(uint32_t *)(arr + 8);
    if (!valid_ptr(data_ptr) || num == 0 || num > 8) return 0;
    uint8_t ebuf[8 * 0x80];
    if (vm_read(data_ptr, ebuf, (size_t)num * 0x80) != (ssize_t)(num * 0x80)) return 0;
    int cnt = 0;
    for (uint32_t i = 0; i < num && cnt < 3; i++) {
        uint32_t widx = *(uint32_t *)(ebuf + i * 0x80 + 0x010);
        uint64_t item_act = resolve_weak_obj(widx);
        if (!valid_ptr(item_act)) continue;
        uint64_t idata = 0;
        if (vm_read(item_act + 0x588, &idata, 8) != 8 || !valid_ptr(idata)) {
            vm_read(item_act + 0x5b8, &idata, 8);
        }
        if (!valid_ptr(idata)) continue;
        uint32_t fid = 0;
        if (vm_read(idata + 0x18, &fid, 4) != 4 || fid == 0) continue;
        char inm[64] = {0};
        resolve_fname(fid, inm, sizeof(inm));
        if (!inm[0] || strcmp(inm, "None") == 0) continue;
        snprintf(out_items[cnt++], 64, "%s", inm);
    }
    return cnt;
}

static int find_tft_pid_and_base(pid_t *out_pid, uint64_t *out_base) {
    DIR *d = opendir("/proc");
    if (!d) return -1;
    struct dirent *de;
    pid_t found = -1;
    while ((de = readdir(d)) != NULL) {
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        char path[96], cmd[256];
        snprintf(path, sizeof(path), "/proc/%s/cmdline", de->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        size_t n = fread(cmd, 1, sizeof(cmd) - 1, f);
        fclose(f);
        cmd[n] = '\0';
        if (strcmp(cmd, PKG_NAME) == 0) {
            found = (pid_t)atoi(de->d_name);
            break;
        }
    }
    closedir(d);
    if (found <= 0) return -1;

    char mpath[96], line[512];
    snprintf(mpath, sizeof(mpath), "/proc/%d/maps", (int)found);
    FILE *mf = fopen(mpath, "r");
    if (!mf) return -1;
    uint64_t base = 0;
    while (fgets(line, sizeof(line), mf)) {
        if (strstr(line, "libUnreal.so")) {
            base = strtoull(line, NULL, 16);
            break;
        }
    }
    fclose(mf);
    if (!base) return -1;
    *out_pid = found;
    *out_base = base;
    return 0;
}

static int read_fstring_at(uint64_t fstr_addr, char *out, size_t out_sz) {
    uint8_t raw[16];
    if (vm_read(fstr_addr, raw, 16) != 16) return 0;
    uint64_t data = *(uint64_t *)(raw + 0);
    uint32_t num  = *(uint32_t *)(raw + 8);
    uint32_t cap  = *(uint32_t *)(raw + 12);
    if (!valid_ptr(data) || num < 2 || num > 256 || cap < num || cap > 1024) return 0;
    uint16_t u16[256];
    if (vm_read(data, u16, (size_t)num * 2) != (ssize_t)(num * 2)) return 0;
    size_t j = 0;
    for (uint32_t i = 0; i < num && u16[i] != 0 && j + 1 < out_sz; i++) {
        uint16_t ch = u16[i];
        if (ch < 0x80) {
            out[j++] = (char)ch;
        } else if (ch < 0x800 && j + 2 < out_sz) {
            out[j++] = (char)(0xC0 | (ch >> 6));
            out[j++] = (char)(0x80 | (ch & 0x3F));
        } else if (j + 3 < out_sz) {
            out[j++] = (char)(0xE0 | (ch >> 12));
            out[j++] = (char)(0x80 | ((ch >> 6) & 0x3F));
            out[j++] = (char)(0x80 | (ch & 0x3F));
        }
    }
    out[j] = '\0';
    return j > 0;
}

static void read_ftext(uint64_t ftext_ptr_val, char *out, size_t out_sz) {
    out[0] = '\0';
    if (!valid_ptr(ftext_ptr_val)) return;
    static const uint32_t offs[] = { 0x20, 0x28, 0x30, 0x18 };
    for (size_t i = 0; i < sizeof(offs)/sizeof(offs[0]); i++) {
        if (read_fstring_at(ftext_ptr_val + offs[i], out, out_sz)) return;
    }
}

static void print_json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c >= 0x20) putchar(c);
    }
    putchar('"');
}

static int read_actor_pos(uint64_t actor, double out_xyz[3]) {
    if (!valid_ptr(actor)) return 0;
    uint64_t root = 0;
    if (vm_read(actor + 0x278, &root, 8) != 8 || !valid_ptr(root)) return 0;
    if (vm_read(root + 0x210, out_xyz, 24) != 24) return 0;
    // Sanity check finite coordinates
    for (int i = 0; i < 3; i++) {
        if (out_xyz[i] != out_xyz[i] || out_xyz[i] < -1e8 || out_xyz[i] > 1e8) return 0;
    }
    return 1;
}

static void emit_grid_slots(const char *label, uint64_t grid_ptr, int max_slots) {
    printf(",\"%s\":[", label);
    if (valid_ptr(grid_ptr)) {
        uint8_t gb[0x10];
        if (vm_read(grid_ptr + 0x6a8, gb, sizeof(gb)) == sizeof(gb)) {
            uint64_t sptr = *(uint64_t *)(gb + 0);
            uint32_t snum = *(uint32_t *)(gb + 8);
            if (valid_ptr(sptr) && snum > 0 && snum <= 64) {
                uint32_t take = snum < (uint32_t)max_slots ? snum : (uint32_t)max_slots;
                uint64_t slots[64];
                if (vm_read(sptr, slots, take * 8) == (ssize_t)(take * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < take; i++) {
                        double pos[3] = {0, 0, 0};
                        if (!read_actor_pos(slots[i], pos)) continue;
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"slot\":%u,\"pos\":[%.1f,%.1f,%.1f]}", i, pos[0], pos[1], pos[2]);
                    }
                }
            }
        }
    }
    putchar(']');
}

static int verify_vm_class(uint64_t obj, const char *expected_cls) {
    if (!valid_ptr(obj)) return 0;
    uint8_t u[0x28];
    if (vm_read(obj, u, sizeof(u)) != sizeof(u)) return 0;
    uint64_t cls = *(uint64_t *)(u + 0x10);
    if (!valid_ptr(cls)) return 0;
    uint8_t cu[0x20];
    if (vm_read(cls, cu, sizeof(cu)) != sizeof(cu)) return 0;
    char cname[128];
    resolve_fname(*(uint32_t *)(cu + 0x18), cname, sizeof(cname));
    return strcmp(cname, expected_cls) == 0;
}

static int load_cache(VMCache *c, int32_t pid, uint64_t base) {
    FILE *f = fopen(CACHE_PATH, "rb");
    if (!f) return 0;
    size_t n = fread(c, sizeof(*c), 1, f);
    fclose(f);
    if (n != 1 || c->magic != CACHE_MAGIC || c->pid != pid || c->base != base) return 0;
    if (c->vm_lobby && !verify_vm_class(c->vm_lobby, "TFTLobbyViewModel")) return 0;
    if (c->vm_shop && !verify_vm_class(c->vm_shop, "TFTShopViewModel")) return 0;
    return 1;
}

static void save_cache(const VMCache *c) {
    FILE *f = fopen(CACHE_PATH, "wb");
    if (!f) return;
    fwrite(c, sizeof(*c), 1, f);
    fclose(f);
}

static void discover_vms_range(VMCache *out, int32_t pid, uint64_t base, uint32_t start_chunk) {
    if (start_chunk == 0) {
        memset(out, 0, sizeof(*out));
        out->magic = CACHE_MAGIC;
        out->pid = pid;
        out->base = base;
    }

    uint8_t gu[0x40];
    if (vm_read(base + g_guobj_off, gu, sizeof(gu)) != sizeof(gu)) return;
    uint64_t objs_ptr = *(uint64_t *)(gu + 0x10);
    uint32_t num_el   = *(uint32_t *)(gu + 0x24);
    uint32_t num_chk  = *(uint32_t *)(gu + 0x2c);
    if (!valid_ptr(objs_ptr) || num_chk == 0 || num_chk > 128) return;
    g_num_el = num_el;
    g_num_chk = num_chk;

    uint64_t *chk_ptrs = calloc(num_chk, sizeof(uint64_t));
    if (vm_read(objs_ptr, chk_ptrs, num_chk * sizeof(uint64_t)) <= 0) { free(chk_ptrs); return; }
    memcpy(g_chk_ptrs, chk_ptrs, num_chk * sizeof(uint64_t));

    uint8_t *chk_buf = malloc(CHUNK_SIZE * ITEM_SIZE);
    uint8_t *hdr_buf = malloc(BATCH * UOBJ_HDR_SZ);
    struct iovec local_iov[BATCH], remote_iov[BATCH];
    uint64_t batch_uobj[BATCH];
    char name_buf[128], cls_buf[128];

    if (start_chunk >= num_chk) start_chunk = 0;
    for (uint32_t c = start_chunk; c < num_chk; c++) {
        if (!valid_ptr(chk_ptrs[c])) continue;
        uint32_t count = CHUNK_SIZE;
        if ((c + 1) * CHUNK_SIZE > num_el) {
            if (num_el <= c * CHUNK_SIZE) break;
            count = num_el - c * CHUNK_SIZE;
        }
        if (vm_read(chk_ptrs[c], chk_buf, (size_t)count * ITEM_SIZE) <= 0) continue;

        uint32_t b = 0;
        for (uint32_t i = 0; i <= count; i++) {
            if (i < count) {
                uint64_t uobj = *(uint64_t *)(chk_buf + i * ITEM_SIZE + 8);
                if (valid_ptr(uobj)) {
                    local_iov[b].iov_base = hdr_buf + b * UOBJ_HDR_SZ;
                    local_iov[b].iov_len  = UOBJ_HDR_SZ;
                    remote_iov[b].iov_base = (void *)(uintptr_t)uobj;
                    remote_iov[b].iov_len  = UOBJ_HDR_SZ;
                    batch_uobj[b] = uobj;
                    b++;
                }
            }
            if (b == BATCH || (i == count && b > 0)) {
                ssize_t got = process_vm_readv(target_pid, local_iov, b, remote_iov, b, 0);
                if (got > 0) {
                    uint32_t n_ok = (uint32_t)(got / UOBJ_HDR_SZ);
                    for (uint32_t k = 0; k < n_ok; k++) {
                        uint8_t *u = hdr_buf + k * UOBJ_HDR_SZ;
                        uint32_t fid = *(uint32_t *)(u + 0x18);
                        resolve_fname(fid, name_buf, sizeof(name_buf));
                        if (strncmp(name_buf, "TFT", 3) != 0) continue;
                        if (strncmp(name_buf, "Default__", 9) == 0) continue;
                        if (strcmp(name_buf, "TFTLoot") == 0) {
                            uint64_t cptr_l = *(uint64_t *)(u + 0x10);
                            uint8_t cu_l[0x20];
                            if (valid_ptr(cptr_l) && vm_read(cptr_l, cu_l, sizeof(cu_l)) == sizeof(cu_l)) {
                                resolve_fname(*(uint32_t *)(cu_l + 0x18), cls_buf, sizeof(cls_buf));
                                if (strcmp(cls_buf, "Class") == 0) out->cls_tftloot = batch_uobj[k];
                            }
                            continue;
                        }
                        if (!strstr(name_buf, "ViewModel") &&
                            !strstr(name_buf, "GameViewportClient") &&
                            !strstr(name_buf, "LootSubsystem") &&
                            !strstr(name_buf, "CarouselSubsystem") &&
                            !strstr(name_buf, "ArenaSubsystem") &&
                            !strstr(name_buf, "EncounterSubsystem") &&
                            !strstr(name_buf, "ToastSubsystem")) continue;
                        uint64_t cls_ptr = *(uint64_t *)(u + 0x10);
                        if (!valid_ptr(cls_ptr)) continue;
                        uint8_t cu[0x20];
                        if (vm_read(cls_ptr, cu, sizeof(cu)) != sizeof(cu)) continue;
                        resolve_fname(*(uint32_t *)(cu + 0x18), cls_buf, sizeof(cls_buf));
                        uint64_t addr = batch_uobj[k];
                        if (strcmp(cls_buf, "TFTStageViewModel") == 0) out->vm_stage = addr;
                        else if (strcmp(cls_buf, "TFTPlayersViewModel") == 0) out->vm_players = addr;
                        else if (strcmp(cls_buf, "TFTScoreboardViewModel") == 0) out->vm_scoreboard = addr;
                        else if (strcmp(cls_buf, "TFTShopViewModel") == 0) out->vm_shop = addr;
                        else if (strcmp(cls_buf, "TFTAugmentChoicesViewModel") == 0) out->vm_augments = addr;
                        else if (strcmp(cls_buf, "TFTArmoryChoicesViewModel") == 0) out->vm_armory = addr;
                        else if (strcmp(cls_buf, "TFTCarouselViewModel") == 0) out->vm_carousel = addr;
                        else if (strcmp(cls_buf, "TFTLobbyViewModel") == 0) out->vm_lobby = addr;
                        else if (strcmp(cls_buf, "TFTMatchmakingViewModel") == 0) out->vm_matchmaking = addr;
                        else if (strcmp(cls_buf, "TFTEliminationViewModel") == 0) out->vm_elimination = addr;
                        else if (strcmp(cls_buf, "TFTTraitsViewModel") == 0) out->vm_traits = addr;
                        else if (strcmp(cls_buf, "TFTArmyItemsViewModel") == 0) out->vm_items = addr;
                        else if (strcmp(cls_buf, "TFTDialogViewModel") == 0) out->vm_dialog = addr;
                        else if (strcmp(cls_buf, "TFTPopupBaseDialogViewModel") == 0) out->vm_popup_dialog = addr;
                        else if (strcmp(cls_buf, "TFTHealthBarsViewModel") == 0) out->vm_healthbars = addr;
                        else if (strcmp(cls_buf, "TFTGameViewportClient") == 0) out->vm_gvc = addr;
                        else if (strcmp(cls_buf, "TFTCarouselSubsystem") == 0) out->sub_carousel = addr;
                        else if (strcmp(cls_buf, "TFTArenaSubsystem") == 0) out->sub_arena = addr;
                        else if (strcmp(cls_buf, "TFTEncounterSubsystem") == 0) out->sub_encounter = addr;
                        else if (strcmp(cls_buf, "TFTToastsViewModel") == 0) out->vm_toasts = addr;
                        else if (strcmp(cls_buf, "TFTToastSubsystem") == 0) out->sub_toast = addr;
                        else if (strcmp(cls_buf, "TFTCombatRecapViewModel") == 0) out->vm_combat_recap = addr;
                        else if (strcmp(cls_buf, "TFTLootSubsystem") == 0) {
                            // PrivatePlayerState outer -> player loot subsystem; World outer -> world loot subsystem
                            if (strstr(name_buf, "_2147")) out->sub_loot_world = addr;
                            else out->sub_loot_player = addr;
                        }
                    }
                }
                b = 0;
            }
        }
    }
    free(chk_buf);
    free(hdr_buf);
    free(chk_ptrs);
    save_cache(out);
}

static void discover_vms(VMCache *out, int32_t pid, uint64_t base) {
    discover_vms_range(out, pid, base, 0);
}

static void emit_recap_army(uint64_t army_vm) {
    if (!valid_ptr(army_vm)) {
        printf("null");
        return;
    }
    uint8_t ab[0x1c0];
    if (vm_read(army_vm, ab, sizeof(ab)) != sizeof(ab)) {
        printf("null");
        return;
    }
    char pname[128] = {0};
    read_ftext(*(uint64_t *)(ab + 0x148), pname, sizeof(pname));
    int32_t plv = *(int32_t *)(ab + 0x158);
    int cstatus = (int)ab[0x188];
    int32_t php = *(int32_t *)(ab + 0x1b0);
    uint64_t arr_ptr = *(uint64_t *)(ab + 0x190);
    uint32_t arr_num = *(uint32_t *)(ab + 0x198);
    printf("{\"name\":");
    print_json_str(pname);
    printf(",\"level\":%d,\"hp\":%d,\"combat_status\":%d,\"units\":[", plv, php, cstatus);
    if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 24) {
        uint64_t actors[24];
        if (vm_read(arr_ptr, actors, (size_t)arr_num * 8) == (ssize_t)(arr_num * 8)) {
            int first = 1;
            for (uint32_t i = 0; i < arr_num; i++) {
                uint8_t u[0x2c8];
                if (!valid_ptr(actors[i]) || vm_read(actors[i], u, sizeof(u)) != sizeof(u)) continue;
                char uname[128] = {0}, icon[96] = {0};
                read_ftext(*(uint64_t *)(u + 0x260), uname, sizeof(uname));
                resolve_fname(*(uint32_t *)(u + 0x280), icon, sizeof(icon));
                if (!icon[0] || strcmp(icon, "None") == 0) {
                    icon[0] = '\0';
                    resolve_fname(*(uint32_t *)(u + 0x278), icon, sizeof(icon));
                    if (strcmp(icon, "None") == 0) icon[0] = '\0';
                }
                if (!uname[0] && !icon[0]) continue;
                int stars = (int)u[0x298];
                if (stars < 1 || stars > 4) stars = 1;
                int32_t dmg_m = *(int32_t *)(u + 0x29c);
                int32_t dmg_p = *(int32_t *)(u + 0x2a0);
                int32_t dmg_t = *(int32_t *)(u + 0x2a4);
                int32_t blk_m = *(int32_t *)(u + 0x2a8);
                int32_t blk_p = *(int32_t *)(u + 0x2ac);
                int32_t heal  = *(int32_t *)(u + 0x2b0);
                int32_t shld  = *(int32_t *)(u + 0x2b4);
                int32_t rank  = *(int32_t *)(u + 0x2b8);
                if (!first) putchar(',');
                first = 0;
                printf("{\"name\":");
                print_json_str(uname);
                printf(",\"icon\":");
                print_json_str(icon);
                printf(",\"stars\":%d,\"dmg_magic\":%d,\"dmg_phys\":%d,\"dmg_true\":%d,\"blk_magic\":%d,\"blk_phys\":%d,\"healed\":%d,\"shielded\":%d,\"rank\":%d}",
                       stars, dmg_m, dmg_p, dmg_t, blk_m, blk_p, heal, shld, rank);
            }
        }
    }
    printf("]}");
}

static void emit_state_json(VMCache *vm, int cached) {
    // Read Stage
    int32_t stage_num = 0, round_num = 0;
    double start_t = 0, end_t = 0, cur_t = 0, progress = 0;
    int is_timed = 0, is_overtime = 0, is_game_complete = 0;
    if (valid_ptr(vm->vm_stage)) {
        uint8_t b[0x1c0];
        if (vm_read(vm->vm_stage, b, sizeof(b)) == sizeof(b)) {
            stage_num = *(int32_t *)(b + 0x158);
            round_num = *(int32_t *)(b + 0x15c);
            is_timed  = b[0x160] & 1;
            start_t   = *(double *)(b + 0x168);
            end_t     = *(double *)(b + 0x170);
            cur_t     = *(double *)(b + 0x178);
            progress  = *(double *)(b + 0x180);
            is_overtime = b[0x188] & 1;
            is_game_complete = b[0x1b0] & 1;
        }
    }

    // Read LocalPlayer (Gold, Level, XP, TeamSize)
    int32_t gold = -1, level = -1, xp = 0, xp_max = 0, xp_cost = 4, reroll_cost = 2;
    int32_t streak = 0, team_size = 0, team_size_max = 0;
    if (valid_ptr(vm->vm_players)) {
        uint64_t lp = 0;
        if (vm_read(vm->vm_players + 0x158, &lp, 8) == 8 && valid_ptr(lp)) {
            uint8_t b[0x190];
            if (vm_read(lp, b, sizeof(b)) == sizeof(b)) {
                xp = *(int32_t *)(b + 0x14c);
                xp_max = *(int32_t *)(b + 0x150);
                xp_cost = *(int32_t *)(b + 0x154);
                gold = *(int32_t *)(b + 0x158);
                level = *(int32_t *)(b + 0x160);
                reroll_cost = *(int32_t *)(b + 0x178);
                streak = *(int32_t *)(b + 0x180);
                team_size = *(int32_t *)(b + 0x188);
                team_size_max = *(int32_t *)(b + 0x18c);
            }
        }
    }

    // Read LocalArmy Health + Army pointer
    int32_t hp = -1, hp_max = 100, combat_status = 0;
    uint64_t local_army_ptr = 0;
    if (valid_ptr(vm->vm_scoreboard)) {
        uint64_t la = 0;
        if (vm_read(vm->vm_scoreboard + 0x160, &la, 8) == 8 && valid_ptr(la)) {
            uint8_t b[0x210];
            if (vm_read(la, b, sizeof(b)) == sizeof(b)) {
                local_army_ptr = *(uint64_t *)(b + 0x178);
                hp = *(int32_t *)(b + 0x1e4);
                hp_max = *(int32_t *)(b + 0x1e8);
                combat_status = b[0x208];
            }
        }
    }

    // Read Lobby & Matchmaking & Elimination & Carousel & Armory
    int lobby_state = -1, play_btn_state = -1, is_viewing_lobby = 0, level_loading = 0;
    int has_eog_summary = 0, has_eog_interstitial = 0;
    if (valid_ptr(vm->vm_lobby)) {
        uint8_t b[0x2b8];
        if (vm_read(vm->vm_lobby, b, sizeof(b)) == sizeof(b)) {
            level_loading = b[0x200] & 1;
            has_eog_interstitial = b[0x201] & 1;
            has_eog_summary = b[0x202] & 1;
            play_btn_state = b[0x205];
            lobby_state = b[0x280];
            is_viewing_lobby = b[0x2b7] & 1;
        }
    }

    int in_mm = 0, mm_state = -1, afk_cd = 0;
    if (valid_ptr(vm->vm_matchmaking)) {
        uint8_t b[0x190];
        if (vm_read(vm->vm_matchmaking, b, sizeof(b)) == sizeof(b)) {
            afk_cd = *(int32_t *)(b + 0x140);
            in_mm = b[0x178] & 1;
            mm_state = b[0x189];
        }
    }

    int32_t standing = 0;
    if (valid_ptr(vm->vm_elimination)) {
        vm_read(vm->vm_elimination + 0x170, &standing, 4);
    }

    int carousel_vis = 0;
    if (valid_ptr(vm->vm_carousel)) {
        uint8_t v = 0;
        if (vm_read(vm->vm_carousel + 0x170, &v, 1) == 1) carousel_vis = v & 1;
    }

    int armory_vis = 0, armory_open = 0;
    if (valid_ptr(vm->vm_armory)) {
        uint8_t b[4];
        if (vm_read(vm->vm_armory + 0x1f0, b, 4) == 4) {
            armory_vis = b[0] & 1;
            armory_open = b[2] & 1;
        }
    }

    // Dialog / Popup ViewModels
    char dlg_hdr[128] = {0}, dlg_desc[256] = {0}, dlg_prim[64] = {0};
    int dlg_active = 0;
    uint64_t dlg_cands[2] = { vm->vm_dialog, vm->vm_popup_dialog };
    for (int di = 0; di < 2; di++) {
        if (!valid_ptr(dlg_cands[di])) continue;
        uint8_t db[0x1b8];
        if (vm_read(dlg_cands[di], db, sizeof(db)) != sizeof(db)) continue;
        char h[128] = {0}, dsc[256] = {0}, pr[64] = {0};
        read_ftext(*(uint64_t *)(db + 0x180), h, sizeof(h));
        read_ftext(*(uint64_t *)(db + 0x170), dsc, sizeof(dsc));
        read_ftext(*(uint64_t *)(db + 0x190), pr, sizeof(pr));
        if ((h[0] || dsc[0]) && (db[0x1b0] & 1)) {
            dlg_active = 1;
            snprintf(dlg_hdr, sizeof(dlg_hdr), "%s", h);
            snprintf(dlg_desc, sizeof(dlg_desc), "%s", dsc);
            snprintf(dlg_prim, sizeof(dlg_prim), "%s", pr);
            break;
        }
    }

    printf("{");
    printf("\"pid\":%d,\"cached\":%s,", (int)target_pid, cached ? "true" : "false");
    printf("\"stage\":%d,\"round\":%d,\"timer_remaining\":%.2f,\"progress\":%.4f,\"is_timed\":%s,\"is_overtime\":%s,\"is_game_complete\":%s,",
           stage_num, round_num, (end_t > cur_t ? end_t - cur_t : 0.0), progress,
           is_timed ? "true" : "false", is_overtime ? "true" : "false", is_game_complete ? "true" : "false");
    printf("\"gold\":%d,\"level\":%d,\"xp\":%d,\"xp_max\":%d,\"xp_cost\":%d,\"reroll_cost\":%d,\"streak\":%d,\"team_size\":%d,\"team_size_max\":%d,",
           gold, level, xp, xp_max, xp_cost, reroll_cost, streak, team_size, team_size_max);
    printf("\"hp\":%d,\"hp_max\":%d,\"combat_status\":%d,\"standing\":%d,",
           hp, hp_max, combat_status, standing);
    printf("\"lobby_state\":%d,\"play_button_state\":%d,\"is_viewing_lobby\":%s,\"level_loading\":%s,\"has_eog_summary\":%s,\"has_eog_interstitial\":%s,",
           lobby_state, play_btn_state, is_viewing_lobby ? "true" : "false",
           level_loading ? "true" : "false", has_eog_summary ? "true" : "false",
           has_eog_interstitial ? "true" : "false");
    printf("\"in_matchmaking\":%s,\"matchmaking_state\":%d,\"afk_countdown\":%d,",
           in_mm ? "true" : "false", mm_state, afk_cd);
    printf("\"carousel_visible\":%s,\"armory_visible\":%s,\"armory_open\":%s,",
           carousel_vis ? "true" : "false", armory_vis ? "true" : "false", armory_open ? "true" : "false");
    printf("\"dialog\":{\"active\":%s,\"header\":", dlg_active ? "true" : "false");
    print_json_str(dlg_hdr);
    printf(",\"description\":");
    print_json_str(dlg_desc);
    printf(",\"primary\":");
    print_json_str(dlg_prim);
    printf("},");

    // Shop
    int can_buy_xp = 0, can_reroll = 0, shop_vis = 0, shop_open = 0, shop_locked = 0;
    printf("\"shop\":[");
    if (valid_ptr(vm->vm_shop)) {
        uint8_t sb[0x2e0];
        if (vm_read(vm->vm_shop, sb, sizeof(sb)) == sizeof(sb)) {
            can_buy_xp = sb[0x140] & 1;
            can_reroll = sb[0x141] & 1;
            shop_vis   = sb[0x142] & 1;
            shop_open  = sb[0x148] & 1;
            shop_locked = sb[0x149] & 1;
            uint64_t arr_ptr = *(uint64_t *)(sb + 0x2d0);
            uint32_t arr_num = *(uint32_t *)(sb + 0x2d8);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 10) {
                uint64_t items[10];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t ib[0x290];
                        if (!valid_ptr(items[i]) || vm_read(items[i], ib, sizeof(ib)) != sizeof(ib)) continue;
                        int32_t sidx = *(int32_t *)(ib + 0x144);
                        double sx = *(double *)(ib + 0x148);
                        double sy = *(double *)(ib + 0x150);
                        int can_buy = ib[0x158] & 1;
                        int blocked = ib[0x280] & 1;
                        int rarity  = ib[0x218];
                        char cname[128];
                        read_ftext(*(uint64_t *)(ib + 0x1a0), cname, sizeof(cname));
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"index\":%d,\"name\":", sidx);
                        print_json_str(cname);
                        printf(",\"can_buy\":%s,\"blocked\":%s,\"rarity\":%d,\"x\":%.1f,\"y\":%.1f}",
                               can_buy ? "true" : "false", blocked ? "true" : "false", rarity, sx, sy);
                    }
                }
            }
        }
    }
    printf("],\"can_buy_xp\":%s,\"can_reroll\":%s,\"shop_visible\":%s,\"shop_open\":%s,\"shop_locked\":%s,",
           can_buy_xp ? "true" : "false", can_reroll ? "true" : "false",
           shop_vis ? "true" : "false", shop_open ? "true" : "false", shop_locked ? "true" : "false");

    // Augments
    int aug_locked = 0, aug_sel = -1;
    printf("\"augments\":[");
    if (valid_ptr(vm->vm_augments)) {
        uint8_t ab[0x178];
        if (vm_read(vm->vm_augments, ab, sizeof(ab)) == sizeof(ab)) {
            uint64_t arr_ptr = *(uint64_t *)(ab + 0x158);
            uint32_t arr_num = *(uint32_t *)(ab + 0x160);
            aug_locked = ab[0x168] & 1;
            aug_sel    = *(int32_t *)(ab + 0x16c);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 6) {
                uint64_t items[6];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t cb[0x1a0];
                        if (!valid_ptr(items[i]) || vm_read(items[i], cb, sizeof(cb)) != sizeof(cb)) continue;
                        char aname[128];
                        read_ftext(*(uint64_t *)(cb + 0x178), aname, sizeof(aname));
                        int32_t rerolls = *(int32_t *)(cb + 0x190);
                        int32_t cidx = *(int32_t *)(cb + 0x194);
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"index\":%d,\"name\":", cidx);
                        print_json_str(aname);
                        printf(",\"rerolls\":%d}", rerolls);
                    }
                }
            }
        }
    }
    printf("],\"augment_locked\":%s,\"augment_selected\":%d,",
           aug_locked ? "true" : "false", aug_sel);

    // Armory choices
    printf("\"armory\":[");
    if (valid_ptr(vm->vm_armory) && armory_vis) {
        uint8_t arb[0x1e0];
        if (vm_read(vm->vm_armory, arb, sizeof(arb)) == sizeof(arb)) {
            uint64_t arr_ptr = *(uint64_t *)(arb + 0x1d0);
            uint32_t arr_num = *(uint32_t *)(arb + 0x1d8);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 8) {
                uint64_t items[8];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t cb[0x260];
                        if (!valid_ptr(items[i]) || vm_read(items[i], cb, sizeof(cb)) != sizeof(cb)) continue;
                        char aname[128];
                        read_ftext(*(uint64_t *)(cb + 0x1a8), aname, sizeof(aname));
                        int32_t cidx = *(int32_t *)(cb + 0x258);
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"index\":%d,\"name\":", cidx);
                        print_json_str(aname);
                        putchar('}');
                    }
                }
            }
        }
    }

    // Active Traits
    printf("],\"traits\":[");
    if (valid_ptr(vm->vm_traits)) {
        uint8_t tb[0x170];
        if (vm_read(vm->vm_traits, tb, sizeof(tb)) == sizeof(tb)) {
            uint64_t arr_ptr = *(uint64_t *)(tb + 0x158);
            uint32_t arr_num = *(uint32_t *)(tb + 0x160);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 48) {
                uint64_t items[48];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t tv[0x19c];
                        if (!valid_ptr(items[i]) || vm_read(items[i], tv, sizeof(tv)) != sizeof(tv)) continue;
                        char tname[128];
                        read_ftext(*(uint64_t *)(tv + 0x140), tname, sizeof(tname));
                        int32_t units = *(int32_t *)(tv + 0x180);
                        int prestige = tv[0x184];
                        int32_t next_tier = *(int32_t *)(tv + 0x194);
                        if (!tname[0] && units <= 0) continue;
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"name\":");
                        print_json_str(tname);
                        printf(",\"units\":%d,\"prestige\":%d,\"next_tier\":%d}", units, prestige, next_tier);
                    }
                }
            }
        }
    }

    // Items
    printf("],\"items\":[");
    if (valid_ptr(vm->vm_items)) {
        uint8_t ib[0x178];
        if (vm_read(vm->vm_items, ib, sizeof(ib)) == sizeof(ib)) {
            uint64_t arr_ptr = *(uint64_t *)(ib + 0x150);
            uint32_t arr_num = *(uint32_t *)(ib + 0x158);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 32) {
                uint64_t items[32];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t iv[0x170];
                        if (!valid_ptr(items[i]) || vm_read(items[i], iv, sizeof(iv)) != sizeof(iv)) continue;
                        char iname[128];
                        read_ftext(*(uint64_t *)(iv + 0x160), iname, sizeof(iname));
                        if (!iname[0]) continue;
                        if (!first) putchar(',');
                        first = 0;
                        print_json_str(iname);
                    }
                }
            }
        }
    }

    // Build actor -> (stars, hp/max_hp/shield/mana/max_mana, equipped items) lookup from TFTHealthBarsViewModel
    typedef struct {
        uint64_t actor;
        int32_t  stars;
        float    hp;
        float    max_hp;
        float    mana;
        float    max_mana;
        float    shield;
        char     items[3][64];
        int      n_items;
    } HBInfo;
    HBInfo hb_map[256];
    int hb_cnt = 0;
    if (valid_ptr(vm->vm_healthbars)) {
        uint8_t hbh[0x158];
        if (vm_read(vm->vm_healthbars, hbh, sizeof(hbh)) == sizeof(hbh)) {
            uint64_t arr_ptr = *(uint64_t *)(hbh + 0x140);
            uint32_t arr_num = *(uint32_t *)(hbh + 0x148);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 256) {
                uint64_t bars[256];
                if (vm_read(arr_ptr, bars, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    for (uint32_t i = 0; i < arr_num && hb_cnt < 256; i++) {
                        uint8_t hb[0x210];
                        if (!valid_ptr(bars[i]) || vm_read(bars[i], hb, sizeof(hb)) != sizeof(hb)) continue;
                        uint32_t sc_idx = *(uint32_t *)(hb + 0x140);
                        uint64_t sc_ptr = resolve_weak_obj(sc_idx);
                        if (!valid_ptr(sc_ptr)) continue;
                        uint64_t owner_actor = 0;
                        if (vm_read(sc_ptr + 0x20, &owner_actor, 8) != 8 || !valid_ptr(owner_actor)) continue;
                        int32_t stars = *(int32_t *)(hb + 0x1ec);
                        if (stars < 1 || stars > 4) stars = 1;
                        float cur_hp   = *(float *)(hb + 0x1b8);
                        float max_hp   = *(float *)(hb + 0x1bc);
                        float cur_mana = *(float *)(hb + 0x1c0);
                        float max_mana = *(float *)(hb + 0x1c4);
                        float shield   = *(float *)(hb + 0x1e0);
                        if (!(cur_hp >= 0.0f && cur_hp < 1e7f)) cur_hp = 0.0f;
                        if (!(max_hp >= 0.0f && max_hp < 1e7f)) max_hp = 0.0f;
                        if (!(cur_mana >= 0.0f && cur_mana < 1e5f)) cur_mana = 0.0f;
                        if (!(max_mana >= 0.0f && max_mana < 1e5f)) max_mana = 0.0f;
                        if (!(shield >= 0.0f && shield < 1e7f)) shield = 0.0f;
                        HBInfo *entry = &hb_map[hb_cnt++];
                        entry->actor = owner_actor;
                        entry->stars = stars;
                        entry->hp = cur_hp;
                        entry->max_hp = max_hp;
                        entry->mana = cur_mana;
                        entry->max_mana = max_mana;
                        entry->shield = shield;
                        entry->n_items = 0;
                        uint64_t iarr = *(uint64_t *)(hb + 0x1f8);
                        uint32_t inum = *(uint32_t *)(hb + 0x200);
                        if (valid_ptr(iarr) && inum > 0 && inum <= 3) {
                            uint64_t iobjs[3];
                            if (vm_read(iarr, iobjs, inum * 8) == (ssize_t)(inum * 8)) {
                                for (uint32_t j = 0; j < inum; j++) {
                                    uint8_t iiv[0x168];
                                    if (!valid_ptr(iobjs[j]) || vm_read(iobjs[j], iiv, sizeof(iiv)) != sizeof(iiv)) continue;
                                    // TSoftObjectPtr at +0x140: WeakPtr(+0x0), PackageName(+0x08 -> +0x148), AssetName(+0x10 -> +0x150)
                                    char an[64] = {0};
                                    resolve_fname(*(uint32_t *)(iiv + 0x150), an, sizeof(an));
                                    if (!an[0] || strcmp(an, "None") == 0) {
                                        an[0] = '\0';
                                        resolve_fname(*(uint32_t *)(iiv + 0x148), an, sizeof(an));
                                    }
                                    if (an[0] && strcmp(an, "None") != 0) {
                                        snprintf(entry->items[entry->n_items++], 64, "%s", an);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Local Army Units (Board & Bench from TFTArmy.Actors at +0x8b0)
    printf("],\"units\":[");
    if (valid_ptr(local_army_ptr)) {
        uint8_t ab[16];
        if (vm_read(local_army_ptr + 0x8b0, ab, sizeof(ab)) == sizeof(ab)) {
            uint64_t arr_ptr = *(uint64_t *)(ab + 0);
            uint32_t arr_num = *(uint32_t *)(ab + 8);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 48) {
                uint8_t *ebuf = malloc((size_t)arr_num * 0xa8);
                if (ebuf && vm_read(arr_ptr, ebuf, (size_t)arr_num * 0xa8) == (ssize_t)(arr_num * 0xa8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t *e = ebuf + i * 0xa8;
                        uint64_t actor = *(uint64_t *)(e + 0x10);
                        uint8_t loc = e[0x18];
                        int32_t slot = *(int32_t *)(e + 0x1c);
                        if (!valid_ptr(actor) || (loc != 1 && loc != 2)) continue;
                        uint8_t act_buf[0x6c0];
                        if (vm_read(actor, act_buf, sizeof(act_buf)) != sizeof(act_buf)) continue;
                        char aname[128] = {0}, cname[128] = {0}, dname[128] = {0};
                        resolve_fname(*(uint32_t *)(act_buf + 0x18), aname, sizeof(aname));
                        uint64_t cls = *(uint64_t *)(act_buf + 0x10);
                        if (valid_ptr(cls)) {
                            uint8_t cu[0x20];
                            if (vm_read(cls, cu, sizeof(cu)) == sizeof(cu))
                                resolve_fname(*(uint32_t *)(cu + 0x18), cname, sizeof(cname));
                        }
                        uint64_t adata = *(uint64_t *)(act_buf + 0x588); // ClientLastValidActorData
                        if (valid_ptr(adata)) {
                            uint8_t du[0x20];
                            if (vm_read(adata, du, sizeof(du)) == sizeof(du))
                                resolve_fname(*(uint32_t *)(du + 0x18), dname, sizeof(dname));
                        }
                        int32_t stack_num = *(int32_t *)(act_buf + 0x568);
                        int32_t stars = 1;
                        HBInfo *found_hb = NULL;
                        for (int h = 0; h < hb_cnt; h++) {
                            if (hb_map[h].actor == actor) {
                                found_hb = &hb_map[h];
                                stars = hb_map[h].stars;
                                break;
                            }
                        }
                        if (!first) putchar(',');
                        first = 0;
                        double upos[3] = {0, 0, 0};
                        int has_pos = read_actor_pos(actor, upos);
                        printf("{\"loc\":%u,\"slot\":%d,\"actor\":\"0x%llx\",\"stars\":%d,\"stack\":%d,",
                               (unsigned)loc, slot, (unsigned long long)actor, stars, stack_num);
                        if (found_hb && found_hb->max_hp > 0.0f) {
                            printf("\"hp\":%.1f,\"max_hp\":%.1f,\"shield\":%.1f,\"mana\":%.1f,\"max_mana\":%.1f,",
                                   found_hb->hp, found_hb->max_hp, found_hb->shield, found_hb->mana, found_hb->max_mana);
                        }
                        if (has_pos) {
                            printf("\"pos\":[%.1f,%.1f,%.1f],", upos[0], upos[1], upos[2]);
                        }
                        printf("\"cls\":");
                        print_json_str(cname);
                        printf(",\"data\":");
                        print_json_str(dname);
                        printf(",\"name\":");
                        print_json_str(aname);
                        printf(",\"items\":[");
                        char eq_items[3][64];
                        int n_eq = read_unit_equipped_items(actor, eq_items);
                        if (n_eq > 0) {
                            for (int j = 0; j < n_eq; j++) {
                                if (j > 0) putchar(',');
                                print_json_str(eq_items[j]);
                            }
                        } else if (found_hb) {
                            for (int j = 0; j < found_hb->n_items; j++) {
                                if (j > 0) putchar(',');
                                print_json_str(found_hb->items[j]);
                            }
                        }
                        printf("]}");
                    }
                }
                free(ebuf);
            }
        }
    }

    // Scoreboard (all 8 players)
    printf("],\"scoreboard\":[");
    if (valid_ptr(vm->vm_scoreboard)) {
        uint8_t sb[0x170];
        if (vm_read(vm->vm_scoreboard, sb, sizeof(sb)) == sizeof(sb)) {
            uint64_t arr_ptr = *(uint64_t *)(sb + 0x140);
            uint32_t arr_num = *(uint32_t *)(sb + 0x148);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 16) {
                uint64_t items[16];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t av[0x230];
                        if (!valid_ptr(items[i]) || vm_read(items[i], av, sizeof(av)) != sizeof(av)) continue;
                        uint64_t army_ptr = *(uint64_t *)(av + 0x178);
                        char pname[128];
                        read_ftext(*(uint64_t *)(av + 0x198), pname, sizeof(pname));
                        int32_t php = *(int32_t *)(av + 0x1e4);
                        float plv = *(float *)(av + 0x1ec);
                        int is_local = av[0x1f0] & 1;
                        int cstatus = av[0x208];
                        int32_t pstreak = *(int32_t *)(av + 0x228);
                        int32_t bench_sz = 0, board_sz = 0;
                        if (valid_ptr(army_ptr)) {
                            int32_t szs[2] = {0, 0};
                            if (vm_read(army_ptr + 0x740, szs, 8) == 8) {
                                bench_sz = szs[0];
                                board_sz = szs[1];
                            }
                        }
                        if (!first) putchar(',');
                        first = 0;
                        printf("{\"name\":");
                        print_json_str(pname);
                        printf(",\"hp\":%d,\"level\":%d,\"streak\":%d,\"is_local\":%s,\"combat_status\":%d,\"bench_size\":%d,\"board_size\":%d,\"board_units\":[",
                               php, (int)plv, pstreak, is_local ? "true" : "false", cstatus, bench_sz, board_sz);
                        if (!is_local && php > 0 && valid_ptr(army_ptr)) {
                            uint8_t eab[16];
                            if (vm_read(army_ptr + 0x8b0, eab, sizeof(eab)) == sizeof(eab)) {
                                uint64_t earr = *(uint64_t *)(eab + 0);
                                uint32_t enum_ = *(uint32_t *)(eab + 8);
                                if (valid_ptr(earr) && enum_ > 0 && enum_ <= 36) {
                                    uint8_t *eb = malloc((size_t)enum_ * 0xa8);
                                    if (eb && vm_read(earr, eb, (size_t)enum_ * 0xa8) == (ssize_t)(enum_ * 0xa8)) {
                                        int ufirst = 1;
                                        for (uint32_t ui = 0; ui < enum_; ui++) {
                                            uint8_t *ee = eb + ui * 0xa8;
                                            uint64_t eact = *(uint64_t *)(ee + 0x10);
                                            uint8_t eloc = ee[0x18];
                                            int32_t eslot = *(int32_t *)(ee + 0x1c);
                                            if (eloc != 1 || eslot < 0 || eslot >= 28 || !valid_ptr(eact)) continue;
                                            uint64_t eadata = 0;
                                            if (vm_read(eact + 0x588, &eadata, 8) != 8 || !valid_ptr(eadata)) continue;
                                            uint8_t edu[0x20];
                                            if (vm_read(eadata, edu, sizeof(edu)) != sizeof(edu)) continue;
                                            char edname[96] = {0};
                                            resolve_fname(*(uint32_t *)(edu + 0x18), edname, sizeof(edname));
                                            if (!edname[0]) continue;
                                            int32_t estars = 1;
                                            HBInfo *e_hb = NULL;
                                            for (int h = 0; h < hb_cnt; h++) {
                                                if (hb_map[h].actor == eact) {
                                                    e_hb = &hb_map[h];
                                                    estars = hb_map[h].stars;
                                                    break;
                                                }
                                            }
                                            if (!ufirst) putchar(',');
                                            ufirst = 0;
                                            printf("{\"slot\":%d,\"stars\":%d,", eslot, estars);
                                            if (e_hb && e_hb->max_hp > 0.0f) {
                                                printf("\"hp\":%.1f,\"max_hp\":%.1f,\"shield\":%.1f,\"mana\":%.1f,\"max_mana\":%.1f,",
                                                       e_hb->hp, e_hb->max_hp, e_hb->shield, e_hb->mana, e_hb->max_mana);
                                            }
                                            printf("\"data\":");
                                            print_json_str(edname);
                                            printf(",\"items\":[");
                                            char eeq_items[3][64];
                                            int n_eeq = read_unit_equipped_items(eact, eeq_items);
                                            if (n_eeq > 0) {
                                                for (int j = 0; j < n_eeq; j++) {
                                                    if (j > 0) putchar(',');
                                                    print_json_str(eeq_items[j]);
                                                }
                                            } else if (e_hb) {
                                                for (int j = 0; j < e_hb->n_items; j++) {
                                                    if (j > 0) putchar(',');
                                                    print_json_str(e_hb->items[j]);
                                                }
                                            }
                                            printf("]}");
                                        }
                                        printf("],\"bench_units\":[");
                                        int bfirst = 1;
                                        for (uint32_t ui = 0; ui < enum_; ui++) {
                                            uint8_t *ee = eb + ui * 0xa8;
                                            uint64_t eact = *(uint64_t *)(ee + 0x10);
                                            uint8_t eloc = ee[0x18];
                                            int32_t eslot = *(int32_t *)(ee + 0x1c);
                                            if (eloc != 2 || eslot < 0 || eslot >= 12 || !valid_ptr(eact)) continue;
                                            uint64_t eadata = 0;
                                            if (vm_read(eact + 0x588, &eadata, 8) != 8 || !valid_ptr(eadata)) continue;
                                            uint8_t edu[0x20];
                                            if (vm_read(eadata, edu, sizeof(edu)) != sizeof(edu)) continue;
                                            char edname[96] = {0};
                                            resolve_fname(*(uint32_t *)(edu + 0x18), edname, sizeof(edname));
                                            if (!edname[0]) continue;
                                            int32_t estars = 1;
                                            HBInfo *e_hb = NULL;
                                            for (int h = 0; h < hb_cnt; h++) {
                                                if (hb_map[h].actor == eact) {
                                                    e_hb = &hb_map[h];
                                                    estars = hb_map[h].stars;
                                                    break;
                                                }
                                            }
                                            if (!bfirst) putchar(',');
                                            bfirst = 0;
                                            printf("{\"slot\":%d,\"stars\":%d,\"data\":", eslot, estars);
                                            print_json_str(edname);
                                            printf(",\"items\":[");
                                            char beq_items[3][64];
                                            int n_beq = read_unit_equipped_items(eact, beq_items);
                                            if (n_beq > 0) {
                                                for (int j = 0; j < n_beq; j++) {
                                                    if (j > 0) putchar(',');
                                                    print_json_str(beq_items[j]);
                                                }
                                            } else if (e_hb) {
                                                for (int j = 0; j < e_hb->n_items; j++) {
                                                    if (j > 0) putchar(',');
                                                    print_json_str(e_hb->items[j]);
                                                }
                                            }
                                            printf("]}");
                                        }
                                    } else {
                                        printf("],\"bench_units\":[");
                                    }
                                    if (eb) free(eb);
                                } else {
                                    printf("],\"bench_units\":[");
                                }
                            } else {
                                printf("],\"bench_units\":[");
                            }
                        } else {
                            printf("],\"bench_units\":[");
                        }
                        printf("]}");
                    }
                }
            }
        }
    }
    // Close scoreboard array, then emit item_actors, grids, loots, carousel_units, camera
    putchar(']');

    // Item actors from TFTArmyItemsViewModel (+0x150 Items -> TFTItemViewModel +0x180 ItemActors)
    printf(",\"item_actors\":[");
    if (valid_ptr(vm->vm_items)) {
        uint8_t ib[0x178];
        if (vm_read(vm->vm_items, ib, sizeof(ib)) == sizeof(ib)) {
            uint64_t arr_ptr = *(uint64_t *)(ib + 0x150);
            uint32_t arr_num = *(uint32_t *)(ib + 0x158);
            if (valid_ptr(arr_ptr) && arr_num > 0 && arr_num <= 32) {
                uint64_t items[32];
                if (vm_read(arr_ptr, items, arr_num * 8) == (ssize_t)(arr_num * 8)) {
                    int first = 1;
                    for (uint32_t i = 0; i < arr_num; i++) {
                        uint8_t iv[0x190];
                        if (!valid_ptr(items[i]) || vm_read(items[i], iv, sizeof(iv)) != sizeof(iv)) continue;
                        char iname[128];
                        read_ftext(*(uint64_t *)(iv + 0x160), iname, sizeof(iname));
                        uint64_t ia_ptr = *(uint64_t *)(iv + 0x180);
                        uint32_t ia_num = *(uint32_t *)(iv + 0x188);
                        if (!valid_ptr(ia_ptr) || ia_num == 0 || ia_num > 16) continue;
                        uint64_t actors[16];
                        if (vm_read(ia_ptr, actors, ia_num * 8) != (ssize_t)(ia_num * 8)) continue;
                        for (uint32_t j = 0; j < ia_num; j++) {
                            if (!valid_ptr(actors[j])) continue;
                            double ipos[3] = {0, 0, 0};
                            int has_ipos = read_actor_pos(actors[j], ipos);
                            if (!first) putchar(',');
                            first = 0;
                            printf("{\"slot\":%u,\"actor\":\"0x%llx\",\"name\":", i, (unsigned long long)actors[j]);
                            print_json_str(iname);
                            if (has_ipos) printf(",\"pos\":[%.1f,%.1f,%.1f]", ipos[0], ipos[1], ipos[2]);
                            putchar('}');
                        }
                    }
                }
            }
        }
    }
    putchar(']');

    // Read Camera POV & Local PlayerState early so we match local TFTArena & TFTCarouselParticipation
    double cam_loc[3] = {0, 0, 0}, cam_rot[3] = {0, 0, 0};
    float cam_fov = 0.0f;
    int cam_ok = 0;
    uint64_t local_ps = 0, local_priv = 0;
    if (valid_ptr(vm->vm_gvc)) {
        uint64_t gi = 0, lp_arr = 0, lp0 = 0, pc = 0, cm = 0;
        uint32_t lp_num = 0;
        if (vm_read(vm->vm_gvc + 0x78, &gi, 8) == 8 && valid_ptr(gi) &&
            vm_read(gi + 0x38, &lp_arr, 8) == 8 && valid_ptr(lp_arr) &&
            vm_read(gi + 0x40, &lp_num, 4) == 4 && lp_num > 0 &&
            vm_read(lp_arr, &lp0, 8) == 8 && valid_ptr(lp0) &&
            vm_read(lp0 + 0x30, &pc, 8) == 8 && valid_ptr(pc)) {
            if (vm_read(pc + 0x430, &local_ps, 8) == 8 && valid_ptr(local_ps)) {
                vm_read(local_ps + 0x508, &local_priv, 8);
            }
            if (vm_read(pc + 0x4e0, &cm, 8) == 8 && valid_ptr(cm)) {
                uint8_t pov[0x60];
                if (vm_read(cm + 0x1680, pov, sizeof(pov)) == sizeof(pov)) {
                    memcpy(cam_loc, pov + 0x00, 24);
                    memcpy(cam_rot, pov + 0x18, 24);
                    cam_fov = *(float *)(pov + 0x30);
                    if (cam_fov > 10.0f && cam_fov < 170.0f && cam_loc[0] == cam_loc[0] && cam_rot[0] == cam_rot[0]) {
                        cam_ok = 1;
                    }
                }
            }
        }
    }

    // Home Board & Bench TFTGrid pointers from TFTArenaSubsystem (+0x1b0 Arenas)
    uint64_t board_grid = 0, bench_grid = 0;
    double best_arena_loc[3] = {0, 0, 0};
    int has_arena_loc = 0;
    if (valid_ptr(vm->sub_arena)) {
        uint8_t ab[0x10];
        if (vm_read(vm->sub_arena + 0x1b0, ab, sizeof(ab)) == sizeof(ab)) {
            uint64_t a_ptr = *(uint64_t *)(ab + 0);
            uint32_t a_num = *(uint32_t *)(ab + 8);
            if (valid_ptr(a_ptr) && a_num > 0 && a_num <= 16) {
                uint64_t arenas[16];
                if (vm_read(a_ptr, arenas, a_num * 8) == (ssize_t)(a_num * 8)) {
                    double best_d2 = 1e30;
                    uint64_t best_arena = 0;
                    for (uint32_t ai = 0; ai < a_num; ai++) {
                        if (!valid_ptr(arenas[ai])) continue;
                        double aloc[3] = {0, 0, 0};
                        if (vm_read(arenas[ai] + 0x678, aloc, 24) != 24) continue;
                        if (cam_ok) {
                            double dx = aloc[0] - cam_loc[0];
                            double dy = aloc[1] - cam_loc[1];
                            double d2 = dx * dx + dy * dy;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_arena = arenas[ai];
                                memcpy(best_arena_loc, aloc, 24);
                                has_arena_loc = 1;
                            }
                        } else if (!best_arena) {
                            best_arena = arenas[ai];
                            memcpy(best_arena_loc, aloc, 24);
                            has_arena_loc = 1;
                        }
                    }
                    if (valid_ptr(best_arena)) {
                        uint64_t hb = 0, gb = 0;
                        if (vm_read(best_arena + 0x690, &hb, 8) == 8 && valid_ptr(hb)) bench_grid = hb;
                        if (vm_read(best_arena + 0x6a0, &gb, 8) == 8 && valid_ptr(gb)) board_grid = gb;
                    }
                }
            }
        }
    }
    printf(",\"board_grid\":\"0x%llx\",\"bench_grid\":\"0x%llx\"",
           (unsigned long long)board_grid, (unsigned long long)bench_grid);
    emit_grid_slots("board_slots", board_grid, 28);
    emit_grid_slots("bench_slots", bench_grid, 12);

    // Special hexes / K/DA spotlight / Beach Pop modifiers from TFTArmy.GridSlotModifiers (+0x8e0)
    printf(",\"buff_slots\":[");
    if (valid_ptr(local_army_ptr)) {
        uint8_t mb[16];
        if (vm_read(local_army_ptr + 0x8e0, mb, sizeof(mb)) == sizeof(mb)) {
            uint64_t mptr = *(uint64_t *)(mb + 0);
            uint32_t mnum = *(uint32_t *)(mb + 8);
            if (valid_ptr(mptr) && mnum > 0 && mnum <= 28) {
                uint8_t mods[28 * 0x40];
                if (vm_read(mptr, mods, (size_t)mnum * 0x40) == (ssize_t)(mnum * 0x40)) {
                    int bfirst = 1;
                    for (uint32_t mi = 0; mi < mnum; mi++) {
                        uint8_t *m = mods + mi * 0x40;
                        uint64_t gslot = *(uint64_t *)(m + 0x00);
                        uint64_t mdata = *(uint64_t *)(m + 0x10);
                        int32_t sidx = -1;
                        if (!valid_ptr(gslot) || vm_read(gslot + 0x688, &sidx, 4) != 4 || sidx < 0 || sidx >= 28) continue;
                        char mname[96] = {0};
                        if (valid_ptr(mdata)) {
                            uint32_t mfid = 0;
                            if (vm_read(mdata + 0x18, &mfid, 4) == 4) resolve_fname(mfid, mname, sizeof(mname));
                        }
                        if (!bfirst) putchar(',');
                        bfirst = 0;
                        printf("{\"slot\":%d,\"mod\":", sidx);
                        print_json_str(mname);
                        putchar('}');
                    }
                }
            }
        }
    }
    putchar(']');

    // Active Encounter from TFTEncounterSubsystem (+0x0b8 CurrentEncounter -> +0x588 Data)
    char enc_name[96] = {0};
    if (valid_ptr(vm->sub_encounter)) {
        uint64_t enc_act = 0;
        if (vm_read(vm->sub_encounter + 0x0b8, &enc_act, 8) != 8 || !valid_ptr(enc_act)) {
            uint8_t earr[16];
            if (vm_read(vm->sub_encounter + 0x0a8, earr, 16) == 16) {
                uint64_t ep = *(uint64_t *)(earr + 0);
                uint32_t en = *(uint32_t *)(earr + 8);
                if (valid_ptr(ep) && en > 0) vm_read(ep, &enc_act, 8);
            }
        }
        if (valid_ptr(enc_act)) {
            uint64_t edata = 0;
            if (vm_read(enc_act + 0x588, &edata, 8) == 8 && valid_ptr(edata)) {
                uint32_t efid = 0;
                if (vm_read(edata + 0x18, &efid, 4) == 4) resolve_fname(efid, enc_name, sizeof(enc_name));
            }
        }
    }
    printf(",\"encounter\":");
    if (enc_name[0]) print_json_str(enc_name);
    else printf("null");

    // Active Loots (Orbs) from TFTLootSubsystem.ActiveLoot (+0x0b0 TSet<TFTLoot*>)
    printf(",\"loots\":[");
    uint64_t loot_cands[2] = { vm->sub_loot_world, vm->sub_loot_player };
    int loot_first = 1;
    uint64_t seen_loots[64];
    int n_seen_loots = 0;
    for (int li = 0; li < 2; li++) {
        if (!valid_ptr(loot_cands[li])) continue;
        uint8_t lb[0x40];
        if (vm_read(loot_cands[li] + 0x0b0, lb, sizeof(lb)) != sizeof(lb)) continue;
        uint64_t data_ptr = *(uint64_t *)(lb + 0x00);
        int32_t num_el = *(int32_t *)(lb + 0x08);
        uint32_t *inline_mask = (uint32_t *)(lb + 0x10);
        if (!valid_ptr(data_ptr) || num_el <= 0 || num_el > 64) continue;
        uint8_t elem_buf[64 * 16];
        if (vm_read(data_ptr, elem_buf, (size_t)num_el * 16) != (ssize_t)(num_el * 16)) continue;
        for (int32_t k = 0; k < num_el; k++) {
            if (!((inline_mask[k >> 5] >> (k & 31)) & 1u)) continue;
            uint64_t loot_actor = *(uint64_t *)(elem_buf + k * 16);
            if (!valid_ptr(loot_actor)) continue;
            int dup = 0;
            for (int s = 0; s < n_seen_loots; s++) if (seen_loots[s] == loot_actor) { dup = 1; break; }
            if (dup) continue;
            seen_loots[n_seen_loots++] = loot_actor;
            uint8_t lf[0x6c8];
            if (vm_read(loot_actor, lf, sizeof(lf)) != sizeof(lf)) continue;
            if (lf[0x69a] & 1) continue; // bLootCollected
            double lpos[3] = {0, 0, 0};
            if (!read_actor_pos(loot_actor, lpos)) {
                memcpy(lpos, lf + 0x6a8, 24); // DropPoint fallback
            }
            if (!loot_first) putchar(',');
            loot_first = 0;
            printf("{\"actor\":\"0x%llx\",\"pos\":[%.1f,%.1f,%.1f]}",
                   (unsigned long long)loot_actor, lpos[0], lpos[1], lpos[2]);
        }
    }
    // Client-side fallback: scan UWorld->PersistentLevel (+0x30)->Actors (+0xa0) for ALL live TFTLoot actors (Orbs + BP_GoldCoin_C coins!) on our arena
    if (n_seen_loots == 0 && valid_ptr(vm->vm_gvc) && stage_num > 0) {
        uint64_t world = 0, plevel = 0;
        if (vm_read(vm->vm_gvc + 0x70, &world, 8) == 8 && valid_ptr(world) &&
            vm_read(world + 0x30, &plevel, 8) == 8 && valid_ptr(plevel)) {
            uint8_t lab[16];
            if (vm_read(plevel + 0xa0, lab, 16) == 16) {
                uint64_t laptr = *(uint64_t *)(lab + 0);
                uint32_t lanum = *(uint32_t *)(lab + 8);
                if (valid_ptr(laptr) && lanum > 0 && lanum <= 8192) {
                    uint64_t *lacts = malloc((size_t)lanum * 8);
                    if (lacts && vm_read(laptr, lacts, (size_t)lanum * 8) == (ssize_t)(lanum * 8)) {
                        uint64_t memo_cls[32] = {0};
                        uint8_t  memo_ok[32]  = {0};
                        int n_memo = 0;
                        for (uint32_t ai = 0; ai < lanum && n_seen_loots < 48; ai++) {
                            uint64_t act = lacts[ai];
                            if (!valid_ptr(act)) continue;
                            uint8_t ah[0x20];
                            if (vm_read(act, ah, sizeof(ah)) != sizeof(ah)) continue;
                            uint64_t acls = *(uint64_t *)(ah + 0x10);
                            if (!valid_ptr(acls)) continue;
                            int is_loot = -1;
                            for (int mi = 0; mi < n_memo; mi++) {
                                if (memo_cls[mi] == acls) { is_loot = memo_ok[mi]; break; }
                            }
                            char anm[64] = {0};
                            if (is_loot < 0) {
                                is_loot = 0;
                                if (valid_ptr(vm->cls_tftloot)) {
                                    uint64_t cur_c = acls;
                                    for (int hop = 0; hop < 4 && valid_ptr(cur_c); hop++) {
                                        if (cur_c == vm->cls_tftloot) { is_loot = 1; break; }
                                        uint64_t sup = 0;
                                        if (vm_read(cur_c + 0x40, &sup, 8) != 8) break;
                                        cur_c = sup;
                                    }
                                } else {
                                    resolve_fname(*(uint32_t *)(ah + 0x18), anm, sizeof(anm));
                                    if (strncmp(anm, "TFTLoot", 7) == 0 || strstr(anm, "Orb_C") || strstr(anm, "Coin_C") || strstr(anm, "LootOrb"))
                                        is_loot = 1;
                                }
                                if (n_memo < 32) {
                                    memo_cls[n_memo] = acls;
                                    memo_ok[n_memo]  = (uint8_t)is_loot;
                                    n_memo++;
                                }
                            }
                            if (!is_loot) continue;
                            if (!anm[0]) resolve_fname(*(uint32_t *)(ah + 0x18), anm, sizeof(anm));
                            uint8_t lf[0x6c8];
                            if (vm_read(act, lf, sizeof(lf)) != sizeof(lf)) continue;
                            if (lf[0x69a] & 1) continue; // bLootCollected
                            double lpos[3] = {0, 0, 0};
                            double dpt[3] = {0, 0, 0};
                            memcpy(dpt, lf + 0x6a8, 24);
                            int has_dpt = (dpt[0] > 10.0 || dpt[0] < -10.0 || dpt[1] > 10.0 || dpt[1] < -10.0);
                            if (!read_actor_pos(act, lpos) || (has_dpt && lpos[2] > 100.0)) {
                                if (has_dpt) memcpy(lpos, dpt, 24);
                            }
                            if (has_arena_loc) {
                                double dx = lpos[0] - best_arena_loc[0];
                                double dy = lpos[1] - best_arena_loc[1];
                                if (dx < -3500.0 || dx > 3500.0 || dy < -3500.0 || dy > 3500.0) continue;
                            }
                            if (n_seen_loots < 64) seen_loots[n_seen_loots++] = act;
                            if (!loot_first) putchar(',');
                            loot_first = 0;
                            printf("{\"actor\":\"0x%llx\",\"pos\":[%.1f,%.1f,%.1f],\"kind\":",
                                   (unsigned long long)act, lpos[0], lpos[1], lpos[2]);
                            print_json_str(anm);
                            putchar('}');
                        }
                    }
                    if (lacts) free(lacts);
                }
            }
        }
    }
    putchar(']');

    // Carousel Units & Exact Participation State from TFTCarouselSubsystem (+0x1f8 Elements TArray<TFTCarouselInstance>)
    int c_has_tact = 0, c_picked = 0, c_released = 1;
    double c_tact_pos[3] = {0, 0, 0};
    printf(",\"carousel_units\":[");
    if (valid_ptr(vm->sub_carousel) && carousel_vis) {
        uint8_t cb[0x20];
        if (vm_read(vm->sub_carousel + 0x1f8, cb, sizeof(cb)) == sizeof(cb)) {
            uint64_t el_ptr = *(uint64_t *)(cb + 0x00);
            uint32_t el_num = *(uint32_t *)(cb + 0x08);
            if (valid_ptr(el_ptr) && el_num > 0 && el_num <= 8) {
                uint8_t inst_buf[8 * 0x70];
                if (vm_read(el_ptr, inst_buf, (size_t)el_num * 0x70) == (ssize_t)(el_num * 0x70)) {
                    int cfirst = 1;
                    // Use last carousel instance
                    uint8_t *inst = inst_buf + (el_num - 1) * 0x70;
                    uint64_t claimed_champs[16] = {0};
                    int n_claimed = 0;
                    uint64_t part_ptr = *(uint64_t *)(inst + 0x20);
                    uint32_t part_num = *(uint32_t *)(inst + 0x28);
                    if (valid_ptr(part_ptr) && part_num > 0 && part_num <= 16) {
                        uint8_t pbuf[16 * 0x68];
                        if (vm_read(part_ptr, pbuf, (size_t)part_num * 0x68) == (ssize_t)(part_num * 0x68)) {
                            for (uint32_t pi = 0; pi < part_num; pi++) {
                                uint8_t *pe = pbuf + pi * 0x68;
                                uint64_t p_player = *(uint64_t *)(pe + 0x00);
                                uint64_t p_tact   = *(uint64_t *)(pe + 0x10);
                                uint64_t p_prison = *(uint64_t *)(pe + 0x18);
                                uint64_t p_champ  = *(uint64_t *)(pe + 0x58);
                                if (valid_ptr(p_champ) && n_claimed < 16) {
                                    claimed_champs[n_claimed++] = p_champ;
                                }
                                if ((valid_ptr(local_ps) && p_player == local_ps) ||
                                    (valid_ptr(local_priv) && p_player == local_priv)) {
                                    c_picked = ((pe[0x44] & 1) || (pe[0x45] & 1) || valid_ptr(p_champ)) ? 1 : 0;
                                    if (valid_ptr(p_tact) && read_actor_pos(p_tact, c_tact_pos)) {
                                        c_has_tact = 1;
                                    }
                                    if (valid_ptr(p_prison)) {
                                        uint8_t pb[0x120];
                                        if (vm_read(p_prison, pb, sizeof(pb)) == sizeof(pb)) {
                                            int p_hidden = (pb[0x60] & 0x80) != 0;
                                            int p_destr  = (pb[0x11c] & 0x02) != 0;
                                            c_released = (p_hidden || p_destr) ? 1 : 0;
                                        } else {
                                            c_released = 0;
                                        }
                                    } else {
                                        c_released = 1;
                                    }
                                }
                            }
                        }
                    }
                    uint64_t sp_ptr = *(uint64_t *)(inst + 0x10);
                    uint32_t sp_num = *(uint32_t *)(inst + 0x18);
                    if (valid_ptr(sp_ptr) && sp_num > 0 && sp_num <= 24) {
                        uint64_t cactors[24];
                        if (vm_read(sp_ptr, cactors, sp_num * 8) == (ssize_t)(sp_num * 8)) {
                            for (uint32_t ci = 0; ci < sp_num; ci++) {
                                uint64_t ca = cactors[ci];
                                if (!valid_ptr(ca)) continue;
                                double cpos[3] = {0, 0, 0};
                                if (!read_actor_pos(ca, cpos)) continue;
                                int is_claimed = 0;
                                for (int k_c = 0; k_c < n_claimed; k_c++) {
                                    if (claimed_champs[k_c] == ca) { is_claimed = 1; break; }
                                }
                                if (!is_claimed) {
                                    uint64_t owner_p = 0;
                                    if (vm_read(ca + 0x668, &owner_p, 8) == 8 && valid_ptr(owner_p)) {
                                        is_claimed = 1;
                                    }
                                }
                                char dname[128] = {0};
                                uint64_t adata = 0;
                                if (vm_read(ca + 0x588, &adata, 8) == 8 && valid_ptr(adata)) {
                                    uint8_t du[0x20];
                                    if (vm_read(adata, du, sizeof(du)) == sizeof(du))
                                        resolve_fname(*(uint32_t *)(du + 0x18), dname, sizeof(dname));
                                }
                                HBInfo *found_hb = NULL;
                                for (int h = 0; h < hb_cnt; h++) {
                                    if (hb_map[h].actor == ca) { found_hb = &hb_map[h]; break; }
                                }
                                if (!cfirst) putchar(',');
                                cfirst = 0;
                                printf("{\"actor\":\"0x%llx\",\"claimed\":%s,\"data\":",
                                       (unsigned long long)ca, is_claimed ? "true" : "false");
                                print_json_str(dname);
                                printf(",\"pos\":[%.1f,%.1f,%.1f],\"items\":[", cpos[0], cpos[1], cpos[2]);
                                char ceq_items[3][64];
                                int n_ceq = read_unit_equipped_items(ca, ceq_items);
                                if (n_ceq > 0) {
                                    for (int j = 0; j < n_ceq; j++) {
                                        if (j > 0) putchar(',');
                                        print_json_str(ceq_items[j]);
                                    }
                                } else if (found_hb) {
                                    for (int j = 0; j < found_hb->n_items; j++) {
                                        if (j > 0) putchar(',');
                                        print_json_str(found_hb->items[j]);
                                    }
                                }
                                printf("]}");
                            }
                        }
                    }
                }
            }
        }
    }
    putchar(']');
    printf(",\"carousel_state\":{\"picked\":%s,\"released\":%s,\"tactician_pos\":",
           c_picked ? "true" : "false", c_released ? "true" : "false");
    if (c_has_tact) {
        printf("[%.1f,%.1f,%.1f]}", c_tact_pos[0], c_tact_pos[1], c_tact_pos[2]);
    } else {
        printf("null}");
    }

    // Emit Camera POV
    printf(",\"camera\":");
    if (cam_ok) {
        printf("{\"loc\":[%.2f,%.2f,%.2f],\"rot\":[%.3f,%.3f,%.3f],\"fov\":%.2f}",
               cam_loc[0], cam_loc[1], cam_loc[2], cam_rot[0], cam_rot[1], cam_rot[2], cam_fov);
    } else {
        printf("null");
    }

    // Emit In-Game Error / Notification Toasts (TFTToastsViewModel +0x140 ActiveToast & TFTToastSubsystem +0x0a0..+0x0c0)
    int toast_active = 0;
    uint8_t toast_style = 0;
    char toast_hdr[256] = {0}, toast_body[256] = {0};
    char toast_last_id[128] = {0}, toast_last_pkg[160] = {0};
    uint64_t toast_last_owner = 0;
    uint64_t eff_toasts_vm = vm->vm_toasts;
    if (valid_ptr(vm->sub_toast)) {
        uint8_t tsb[0xc8];
        if (vm_read(vm->sub_toast, tsb, sizeof(tsb)) == sizeof(tsb)) {
            if (!valid_ptr(eff_toasts_vm)) {
                uint64_t tvm = *(uint64_t *)(tsb + 0x038);
                if (valid_ptr(tvm)) eff_toasts_vm = tvm;
            }
            toast_last_owner = *(uint64_t *)(tsb + 0x0a0);
            resolve_fname(*(uint32_t *)(tsb + 0x0b0), toast_last_pkg, sizeof(toast_last_pkg));
            resolve_fname(*(uint32_t *)(tsb + 0x0b8), toast_last_id, sizeof(toast_last_id));
            if (strcmp(toast_last_id, "None") == 0) toast_last_id[0] = '\0';
            if (strcmp(toast_last_pkg, "None") == 0) toast_last_pkg[0] = '\0';
        }
    }
    if (valid_ptr(eff_toasts_vm)) {
        uint64_t act_toast = 0;
        if (vm_read(eff_toasts_vm + 0x140, &act_toast, 8) == 8 && valid_ptr(act_toast)) {
            uint8_t tvb[0x198];
            if (vm_read(act_toast, tvb, sizeof(tvb)) == sizeof(tvb)) {
                toast_active = 1;
                toast_style = tvb[0x140];
                read_ftext(*(uint64_t *)(tvb + 0x170), toast_hdr, sizeof(toast_hdr));
                read_ftext(*(uint64_t *)(tvb + 0x180), toast_body, sizeof(toast_body));
            }
        }
    }
    printf(",\"toast\":{\"active\":%s,\"style\":%u,\"header\":",
           toast_active ? "true" : "false", (unsigned)toast_style);
    print_json_str(toast_hdr);
    printf(",\"body\":");
    print_json_str(toast_body);
    printf(",\"last_id\":");
    print_json_str(toast_last_id);
    printf(",\"last_pkg\":");
    print_json_str(toast_last_pkg);
    printf(",\"last_owner\":\"0x%llx\"}", (unsigned long long)toast_last_owner);

    // Emit Combat Recap (TFTCombatRecapViewModel: +0x190 LocalArmy, +0x198 OpponentArmy)
    printf(",\"combat_recap\":");
    if (valid_ptr(vm->vm_combat_recap)) {
        uint8_t cr[0x1a8];
        if (vm_read(vm->vm_combat_recap, cr, sizeof(cr)) == sizeof(cr)) {
            uint64_t local_recap = *(uint64_t *)(cr + 0x190);
            uint64_t opp_recap   = *(uint64_t *)(cr + 0x198);
            printf("{\"vis\":%s,\"local\":", (cr[0x1a0] & 1) ? "true" : "false");
            emit_recap_army(local_recap);
            printf(",\"opponent\":");
            emit_recap_army(opp_recap);
            putchar('}');
        } else {
            printf("null");
        }
    } else {
        printf("null");
    }

    printf("}\n");
    fflush(stdout);
}

static int run_once(VMCache *vm, int *has_vm, int force_rescan) {
    static int late_scan_cd = 0;
    if (!*has_vm || force_rescan || vm->pid != target_pid || vm->base != target_base) {
        if (!force_rescan && load_cache(vm, (int32_t)target_pid, target_base)) {
            refresh_guobj_chunks(target_base);
            *has_vm = 1;
            emit_state_json(vm, 1);
            return 1;
        }
        discover_vms(vm, (int32_t)target_pid, target_base);
        *has_vm = 1;
        emit_state_json(vm, 0);
        return 1;
    }
    // Verify lobby/shop still valid; if game moved into match and stage/players missing, rescan
    if (!vm->vm_stage || !vm->vm_players || !vm->vm_scoreboard ||
        (vm->vm_lobby && !verify_vm_class(vm->vm_lobby, "TFTLobbyViewModel"))) {
        discover_vms(vm, (int32_t)target_pid, target_base);
        emit_state_json(vm, 0);
        return 1;
    }
    // Periodically scan tail chunks if late-spawned match VMs (traits/items/armory/augments/healthbars) are missing
    if ((!vm->vm_traits || !vm->vm_items || !vm->vm_armory || !vm->vm_augments || !vm->vm_healthbars ||
         !vm->vm_gvc || !vm->sub_carousel || !vm->sub_arena || !vm->sub_encounter ||
         !vm->vm_toasts || !vm->sub_toast || !vm->vm_combat_recap ||
         (!vm->sub_loot_world && !vm->sub_loot_player)) && (++late_scan_cd % 20) == 1) {
        uint32_t tail = g_num_chk > 2 ? (g_num_chk - 2) : 0;
        discover_vms_range(vm, (int32_t)target_pid, target_base, tail);
    }
    refresh_guobj_chunks(target_base);
    emit_state_json(vm, 1);
    return 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    // Optional --offsets <fname_hex> <guobj_hex> at end
    for (int i = 1; i + 2 < argc; i++) {
        if (strcmp(argv[i], "--offsets") == 0) {
            g_fnamepool_off = strtoull(argv[i+1], NULL, 0);
            g_guobj_off     = strtoull(argv[i+2], NULL, 0);
            argc = i;
            break;
        }
    }

    if (argc >= 2 && strcmp(argv[1], "daemon") == 0) {
        VMCache vm;
        memset(&vm, 0, sizeof(vm));
        int has_vm = 0;
        char line[256];
        while (fgets(line, sizeof(line), stdin)) {
            int rescan = (strstr(line, "rescan") != NULL);
            pid_t new_pid = -1;
            uint64_t new_base = 0;
            unsigned long long arg_pid = 0, arg_base = 0;
            if (sscanf(line, "%llu %llx", &arg_pid, &arg_base) == 2 && arg_pid > 0 && arg_base > 0) {
                new_pid = (pid_t)arg_pid;
                new_base = (uint64_t)arg_base;
            } else if (target_pid <= 0 || !valid_ptr(vm.vm_lobby) || !verify_vm_class(vm.vm_lobby, "TFTLobbyViewModel")) {
                if (find_tft_pid_and_base(&new_pid, &new_base) == 0) {
                    // found
                }
            } else {
                new_pid = target_pid;
                new_base = target_base;
            }
            if (new_pid <= 0 || !new_base) {
                printf("{\"error\":\"no_process\"}\n");
                fflush(stdout);
                continue;
            }
            if (new_pid != target_pid || new_base != target_base) {
                target_pid = new_pid;
                target_base = new_base;
                init_fnames(target_base);
                has_vm = 0;
            }
            run_once(&vm, &has_vm, rescan);
        }
        return 0;
    }

    alarm(10);
    if (argc < 3) {
        fprintf(stderr, "usage: %s <pid> <libUnreal_base_hex> [--rescan] [--offsets F G]\n", argv[0]);
        return 2;
    }
    target_pid = (pid_t)atol(argv[1]);
    target_base = strtoull(argv[2], NULL, 0);
    int force_rescan = (argc >= 4 && strcmp(argv[3], "--rescan") == 0);
    init_fnames(target_base);

    VMCache vm;
    memset(&vm, 0, sizeof(vm));
    int has_vm = 0;
    run_once(&vm, &has_vm, force_rescan);
    return 0;
}
