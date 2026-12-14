// tft_rpc.c — Stealth zero-socket root client for TFT UE5 RpcRing via process_vm_readv/writev.
// Reads ring address from /data/adb/modules/tft_ue5_bridge/.ring (0600, hidden by SUSFS),
// or falls back to scanning 4KB anonymous rw-p pages of the TFT PID for kRingMagic.
//
// Build:
//   aarch64-linux-android34-clang -O2 -o tft_rpc tft_rpc.c
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#define RING_MAGIC 0x54465452494e4731ULL
#define RING_FILE  "/data/adb/modules/tft_ue5_bridge/.ring"
#define PKG_NAME   "com.riotgames.league.teamfighttacticsvn"

typedef struct __attribute__((aligned(64))) {
    uint64_t magic;
    int32_t  pid;
    uint32_t ready;
    uint64_t seq;
    uint64_t ack;
    uint64_t ticks;
    char cmd[512];
    char resp[512];
} RpcRing;

static pid_t g_pid = -1;
static uint64_t g_ring_addr = 0;

static int vm_read(uint64_t addr, void *buf, size_t len) {
    struct iovec loc = { .iov_base = buf, .iov_len = len };
    struct iovec rem = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    return process_vm_readv(g_pid, &loc, 1, &rem, 1, 0) == (ssize_t)len ? 0 : -1;
}

static int vm_write(uint64_t addr, const void *buf, size_t len) {
    struct iovec loc = { .iov_base = (void *)buf, .iov_len = len };
    struct iovec rem = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    return process_vm_writev(g_pid, &loc, 1, &rem, 1, 0) == (ssize_t)len ? 0 : -1;
}

static pid_t find_tft_pid(void) {
    FILE *fp = popen("pidof " PKG_NAME, "r");
    if (!fp) return -1;
    char buf[64] = {0};
    pid_t pid = -1;
    if (fgets(buf, sizeof(buf), fp)) pid = (pid_t)atol(buf);
    pclose(fp);
    return pid > 0 ? pid : -1;
}

static int scan_proc_for_ring(pid_t pid) {
    char mpath[64];
    snprintf(mpath, sizeof(mpath), "/proc/%d/maps", (int)pid);
    FILE *fp = fopen(mpath, "r");
    if (!fp) return -1;
    g_pid = pid;
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long start = 0, end = 0;
        char perms[8] = {0};
        if (sscanf(line, "%llx-%llx %7s", &start, &end, perms) != 3) continue;
        if (strcmp(perms, "rw-p") != 0) continue;
        if (strchr(line, '/') || strchr(line, '[')) continue;
        unsigned long long sz = end - start;
        if (sz < 4096ULL || sz > 262144ULL) continue;
        for (unsigned long long a = start; a < end; a += 4096ULL) {
            RpcRing hdr;
            if (vm_read(a, &hdr, 64) == 0 && hdr.magic == RING_MAGIC && hdr.pid == pid && hdr.ready) {
                g_ring_addr = a;
                fclose(fp);
                return 0;
            }
        }
    }
    fclose(fp);
    return -1;
}

static int load_ring(void) {
    FILE *fp = fopen(RING_FILE, "r");
    if (fp) {
        int pid = 0;
        unsigned long long ticks = 0, addr = 0;
        int n = fscanf(fp, "%d %llu %llx", &pid, &ticks, &addr);
        fclose(fp);
        if (n == 3 && pid > 0 && addr >= 0x1000000000ULL) {
            char proc_path[64];
            snprintf(proc_path, sizeof(proc_path), "/proc/%d", pid);
            if (access(proc_path, F_OK) == 0) {
                g_pid = (pid_t)pid;
                g_ring_addr = (uint64_t)addr;
                RpcRing hdr;
                if (vm_read(g_ring_addr, &hdr, 64) == 0 && hdr.magic == RING_MAGIC && hdr.pid == g_pid && hdr.ready)
                    return 0;
            }
        }
    }
    pid_t pid = find_tft_pid();
    if (pid > 0) return scan_proc_for_ring(pid);
    return -1;
}

static int exec_rpc(const char *cmd, char *resp, size_t resp_sz) {
    if (g_pid <= 0 || !g_ring_addr) {
        if (load_ring() != 0) return -1;
    }
    RpcRing cur;
    if (vm_read(g_ring_addr, &cur, sizeof(cur)) != 0 || cur.magic != RING_MAGIC || !cur.ready) {
        if (load_ring() != 0 || vm_read(g_ring_addr, &cur, sizeof(cur)) != 0 || !cur.ready)
            return -1;
    }

    char cmd_buf[512];
    memset(cmd_buf, 0, sizeof(cmd_buf));
    snprintf(cmd_buf, sizeof(cmd_buf), "%s", cmd);

    uint64_t next_seq = cur.seq + 1;
    if (vm_write(g_ring_addr + offsetof(RpcRing, cmd), cmd_buf, sizeof(cmd_buf)) != 0) return -1;
    if (vm_write(g_ring_addr + offsetof(RpcRing, seq), &next_seq, sizeof(next_seq)) != 0) return -1;

    for (int i = 0; i < 600; i++) {
        uint64_t ack = 0;
        if (vm_read(g_ring_addr + offsetof(RpcRing, ack), &ack, sizeof(ack)) != 0) return -1;
        if (ack == next_seq) {
            char rbuf[512];
            if (vm_read(g_ring_addr + offsetof(RpcRing, resp), rbuf, sizeof(rbuf)) != 0) return -1;
            rbuf[sizeof(rbuf) - 1] = '\0';
            snprintf(resp, resp_sz, "%s", rbuf);
            return 0;
        }
        usleep(1000);
    }
    return -2;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <daemon | ping | cmd...>\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "daemon") == 0) {
        setvbuf(stdout, NULL, _IONBF, 0);
        char line[512], resp[512];
        while (fgets(line, sizeof(line), stdin)) {
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            int rc = exec_rpc(line, resp, sizeof(resp));
            if (rc == -1) printf("{\"ok\":false,\"err\":\"bridge_not_ready\"}\n");
            else if (rc == -2) printf("{\"ok\":false,\"err\":\"gamethread_timeout\"}\n");
            else printf("%s\n", resp);
        }
        return 0;
    }

    char cmd[512] = {0};
    size_t pos = 0;
    for (int i = 1; i < argc; i++) {
        int n = snprintf(cmd + pos, sizeof(cmd) - pos, "%s%s", (i > 1 ? " " : ""), argv[i]);
        if (n < 0 || (size_t)n >= sizeof(cmd) - pos) break;
        pos += (size_t)n;
    }
    char resp[512];
    int rc = exec_rpc(cmd, resp, sizeof(resp));
    if (rc == -1) { printf("{\"ok\":false,\"err\":\"bridge_not_ready\"}\n"); return 1; }
    if (rc == -2) { printf("{\"ok\":false,\"err\":\"gamethread_timeout\"}\n"); return 1; }
    printf("%s\n", resp);
    return 0;
}
