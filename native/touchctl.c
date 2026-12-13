// touchctl.c — Root kernel-level evdev touch injector for Mi 10S (2340x1080 landscape).
// Writes Type-B multi-touch events directly to the hardware touchscreen evdev
// ("fts", max_x=1079, max_y=2339) with dynamic display rotation support
// (rotation 0/1/2/3 via `dumpsys display` or `setrot <r>` in daemon mode).
//
// Build:
//   aarch64-linux-android34-clang -O2 -o touchctl touchctl.c
// Usage:
//   touchctl probe
//   touchctl tap <lx> <ly>
//   touchctl swipe <lx1> <ly1> <lx2> <ly2> <ms>
//   touchctl daemon   (reads "tap x y", "swipe x1 y1 x2 y2 ms", "setrot r" from stdin)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>
#include <time.h>
#include <sys/ioctl.h>
#include <linux/input.h>

static int ev_fd = -1;
static int phys_max_x = 1079;
static int phys_max_y = 2339;
static int display_rot = 1; // default ROTATION_90 (standard landscape)
static int next_tid = 100;

static int detect_rotation(void) {
    FILE *fp = popen("dumpsys display 2>/dev/null | grep -m1 'mOverrideDisplayInfo'", "r");
    if (!fp) return display_rot;
    char buf[1024];
    int rot = display_rot;
    if (fgets(buf, sizeof(buf), fp)) {
        const char *p = strstr(buf, "rotation ");
        if (p) {
            int r = atoi(p + 9);
            if (r >= 0 && r <= 3) rot = r;
        }
    }
    pclose(fp);
    return rot;
}

static int find_touch_device(char *out_path, size_t sz) {
    DIR *d = opendir("/dev/input");
    if (!d) return -1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "event", 5) != 0) continue;
        char path[128];
        snprintf(path, sizeof(path), "/dev/input/%s", de->d_name);
        int fd = open(path, O_RDWR);
        if (fd < 0) continue;
        char name[128] = {0};
        ioctl(fd, EVIOCGNAME(sizeof(name)), name);
        struct input_absinfo abs_x = {0}, abs_y = {0};
        int has_x = (ioctl(fd, EVIOCGABS(ABS_MT_POSITION_X), &abs_x) == 0 && abs_x.maximum > 0);
        int has_y = (ioctl(fd, EVIOCGABS(ABS_MT_POSITION_Y), &abs_y) == 0 && abs_y.maximum > 0);
        if (has_x && has_y && (strstr(name, "fts") || abs_y.maximum >= 1800)) {
            phys_max_x = abs_x.maximum;
            phys_max_y = abs_y.maximum;
            snprintf(out_path, sz, "%s", path);
            close(fd);
            closedir(d);
            return 0;
        }
        close(fd);
    }
    closedir(d);
    return -1;
}

static void emit(uint16_t type, uint16_t code, int32_t value) {
    struct input_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = type;
    ev.code = code;
    ev.value = value;
    (void)write(ev_fd, &ev, sizeof(ev));
}

static int clamp_int(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// Convert logical screen (lx, ly) to hardware portrait panel (hx, hy) for current rotation
static void map_coords(int lx, int ly, int *hx, int *hy) {
    if (display_rot == 0) {
        *hx = clamp_int(lx, 0, phys_max_x);
        *hy = clamp_int(ly, 0, phys_max_y);
    } else if (display_rot == 2) {
        *hx = phys_max_x - clamp_int(lx, 0, phys_max_x);
        *hy = phys_max_y - clamp_int(ly, 0, phys_max_y);
    } else if (display_rot == 3) { // ROTATION_270
        *hx = clamp_int(ly, 0, phys_max_x);
        *hy = phys_max_y - clamp_int(lx, 0, phys_max_y);
    } else { // display_rot == 1 (ROTATION_90)
        *hx = phys_max_x - clamp_int(ly, 0, phys_max_x);
        *hy = clamp_int(lx, 0, phys_max_y);
    }
}

static void touch_down(int lx, int ly) {
    int hx, hy;
    map_coords(lx, ly, &hx, &hy);
    int tid = next_tid++;
    if (next_tid > 60000) next_tid = 100;
    emit(EV_ABS, ABS_MT_SLOT, 0);
    emit(EV_ABS, ABS_MT_TRACKING_ID, tid);
    emit(EV_ABS, ABS_MT_POSITION_X, hx);
    emit(EV_ABS, ABS_MT_POSITION_Y, hy);
    emit(EV_KEY, BTN_TOUCH, 1);
    emit(EV_SYN, SYN_REPORT, 0);
}

static void touch_move(int lx, int ly) {
    int hx, hy;
    map_coords(lx, ly, &hx, &hy);
    emit(EV_ABS, ABS_MT_SLOT, 0);
    emit(EV_ABS, ABS_MT_POSITION_X, hx);
    emit(EV_ABS, ABS_MT_POSITION_Y, hy);
    emit(EV_SYN, SYN_REPORT, 0);
}

static void touch_up(void) {
    emit(EV_ABS, ABS_MT_SLOT, 0);
    emit(EV_ABS, ABS_MT_TRACKING_ID, -1);
    emit(EV_KEY, BTN_TOUCH, 0);
    emit(EV_SYN, SYN_REPORT, 0);
}

static void do_tap(int lx, int ly) {
    touch_down(lx, ly);
    usleep(28000);
    touch_up();
}

static void do_swipe(int x1, int y1, int x2, int y2, int ms) {
    if (ms < 30) ms = 30;
    int steps = ms / 12;
    if (steps < 4) steps = 4;
    if (steps > 80) steps = 80;
    useconds_t step_us = (useconds_t)((ms * 1000) / steps);

    touch_down(x1, y1);
    usleep(step_us);
    for (int i = 1; i <= steps; i++) {
        int cx = x1 + ((x2 - x1) * i) / steps;
        int cy = y1 + ((y2 - y1) * i) / steps;
        touch_move(cx, cy);
        usleep(step_us);
    }
    touch_up();
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <probe|tap|swipe|daemon>\n", argv[0]);
        return 2;
    }
    char dev[128] = {0};
    if (find_touch_device(dev, sizeof(dev)) < 0) {
        fprintf(stderr, "touch device not found\n");
        return 1;
    }
    display_rot = detect_rotation();
    if (strcmp(argv[1], "probe") == 0) {
        printf("dev=%s max_x=%d max_y=%d rot=%d\n", dev, phys_max_x, phys_max_y, display_rot);
        return 0;
    }
    ev_fd = open(dev, O_WRONLY);
    if (ev_fd < 0) {
        perror("open evdev");
        return 1;
    }
    if (strcmp(argv[1], "tap") == 0 && argc >= 4) {
        do_tap(atoi(argv[2]), atoi(argv[3]));
    } else if (strcmp(argv[1], "swipe") == 0 && argc >= 7) {
        do_swipe(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
    } else if (strcmp(argv[1], "daemon") == 0) {
        char line[256];
        int op_cnt = 0;
        while (fgets(line, sizeof(line), stdin)) {
            int x1, y1, x2, y2, ms, r;
            if (sscanf(line, "setrot %d", &r) == 1 && r >= 0 && r <= 3) {
                display_rot = r;
            } else if (sscanf(line, "tap %d %d", &x1, &y1) == 2) {
                if ((++op_cnt % 40) == 0) display_rot = detect_rotation();
                do_tap(x1, y1);
            } else if (sscanf(line, "swipe %d %d %d %d %d", &x1, &y1, &x2, &y2, &ms) == 5) {
                if ((++op_cnt % 40) == 0) display_rot = detect_rotation();
                do_swipe(x1, y1, x2, y2, ms);
            }
        }
    }
    close(ev_fd);
    return 0;
}
