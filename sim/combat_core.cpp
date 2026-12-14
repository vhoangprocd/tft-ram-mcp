// combat_core.cpp — High-speed, deterministic C++17 8x7 Hex-Grid TFT Set 19 Combat Engine.
// Build: g++ -O3 -std=c++17 -shared -fPIC -o libtft_combat.so combat_core.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int GRID_ROWS = 8; // Team 0: rows 0..3 (row 3 = front), Team 1: rows 4..7 (row 4 = front)
constexpr int GRID_COLS = 7;
constexpr int MAX_UNITS = 32;
constexpr float DT = 0.1f;
constexpr float MAX_COMBAT_TIME = 45.0f;
constexpr float OVERTIME_START = 30.0f;

// Spell kinds (must match sim/catalog.py)
constexpr int SPELL_MAGIC_SINGLE = 0;
constexpr int SPELL_MAGIC_AOE = 1;
constexpr int SPELL_PHYS_SINGLE = 2;
constexpr int SPELL_PHYS_AOE = 3;
constexpr int SPELL_TANK_SHIELD_HEAL = 4;
constexpr int SPELL_SUPPORT_HEAL_BUFF = 5;
constexpr int SPELL_ASSASSIN_BURST = 6;

// Item passives (must match sim/catalog.py)
constexpr int P_SHOJIN = 1;
constexpr int P_BLUE_BUFF = 2;
constexpr int P_GUINSOO = 3;
constexpr int P_ARCHANGEL = 4;
constexpr int P_JG = 5;
constexpr int P_IE = 6;
constexpr int P_GARGOYLE = 7;
constexpr int P_WARMOG = 8;
constexpr int P_SUNFIRE = 9;
constexpr int P_MORELLO = 10;
constexpr int P_RED_BUFF = 11;
constexpr int P_VOID_STAFF = 12;
constexpr int P_LAST_WHISPER = 13;
constexpr int P_EVENSHROUD = 14;
constexpr int P_IONIC_SPARK = 15;
constexpr int P_BLOODTHIRSTER = 16;
constexpr int P_EDGE_OF_NIGHT = 17;
constexpr int P_TITANS = 18;
constexpr int P_NASHORS = 19;
constexpr int P_GUNBLADE = 20;
constexpr int P_DRAGONS_CLAW = 21;
constexpr int P_BRAMBLE = 22;
constexpr int P_PROTECTORS_VOW = 23;
constexpr int P_STEADFAST = 24;
constexpr int P_CROWNGUARD = 25;
constexpr int P_ADAPTIVE_HELM = 26;
constexpr int P_QUICKSILVER = 27;
constexpr int P_GIANT_SLAYER = 28;
constexpr int P_STERAKS = 29;
constexpr int P_KRAKENS = 30;
constexpr int P_SPIRIT_VISAGE = 31;
constexpr int P_GUARDBREAKER = 34;
constexpr int P_HOJ = 35;
constexpr int P_MANAZANE = 40;
constexpr int P_ZHONYAS = 41;
constexpr int P_FISHBONES = 42;
constexpr int P_SNIPERS_FOCUS = 43;
constexpr int P_HULLCRUSHER = 44;
constexpr int P_DEATHS_DEFIANCE = 45;
constexpr int P_TRINITY_FORCE = 46;
constexpr int P_WITS_END = 47;
constexpr int P_LICH_BANE = 48;
constexpr int P_MOGULS_MAIL = 49;
constexpr int P_ZEPHYR = 54;
constexpr int P_SHROUD = 55;

struct Projectile {
    int src_i;
    int dst_i;
    float dmg;
    int dmg_type;
    bool can_crit;
    float eta_t;
    bool apply_wits;
    bool apply_lich;
    bool apply_redbuff;
    float true_ratio;
    float lich_dmg;
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline float uniform01() {
        return static_cast<float>((next_u64() >> 40) & 0xFFFFFFu) / 16777216.0f;
    }
};

// Odd-r offset hex grid -> exact cube distance
inline int hex_dist(int r1, int c1, int r2, int c2) {
    int x1 = c1 - ((r1 - (r1 & 1)) >> 1);
    int z1 = r1;
    int y1 = -x1 - z1;
    int x2 = c2 - ((r2 - (r2 & 1)) >> 1);
    int z2 = r2;
    int y2 = -x2 - z2;
    int dx = x1 > x2 ? (x1 - x2) : (x2 - x1);
    int dy = y1 > y2 ? (y1 - y2) : (y2 - y1);
    int dz = z1 > z2 ? (z1 - z2) : (z2 - z1);
    int m = dx > dy ? dx : dy;
    return m > dz ? m : dz;
}

inline void hex_neighbors(int r, int c, int out_r[6], int out_c[6], int &cnt) {
    static const int dr_even[6] = {-1, -1, 0, 0, 1, 1};
    static const int dc_even[6] = {-1, 0, -1, 1, -1, 0};
    static const int dr_odd[6]  = {-1, -1, 0, 0, 1, 1};
    static const int dc_odd[6]  = {0, 1, -1, 1, 0, 1};
    const int *dr = (r & 1) ? dr_odd : dr_even;
    const int *dc = (r & 1) ? dc_odd : dc_even;
    cnt = 0;
    for (int i = 0; i < 6; i++) {
        int nr = r + dr[i];
        int nc = c + dc[i];
        if (nr >= 0 && nr < GRID_ROWS && nc >= 0 && nc < GRID_COLS) {
            out_r[cnt] = nr;
            out_c[cnt] = nc;
            cnt++;
        }
    }
}

// Shortest-path BFS on 8x7 hex grid: returns first step (out_r, out_c) toward any hex within `req_range` of (tr, tc)
inline bool bfs_next_step(
    const int grid[GRID_ROWS][GRID_COLS],
    int sr, int sc, int tr, int tc, int req_range,
    int &out_r, int &out_c
) {
    bool vis[GRID_ROWS][GRID_COLS] = {{false}};
    int first_r[GRID_ROWS][GRID_COLS];
    int first_c[GRID_ROWS][GRID_COLS];
    int qr[64], qc[64], qh = 0, qt = 0;
    vis[sr][sc] = true;
    int nr[6], nc[6], ncnt = 0;
    hex_neighbors(sr, sc, nr, nc, ncnt);
    for (int k = 0; k < ncnt; k++) {
        if (grid[nr[k]][nc[k]] != -1) continue;
        vis[nr[k]][nc[k]] = true;
        first_r[nr[k]][nc[k]] = nr[k];
        first_c[nr[k]][nc[k]] = nc[k];
        if (hex_dist(nr[k], nc[k], tr, tc) <= req_range) {
            out_r = nr[k];
            out_c = nc[k];
            return true;
        }
        qr[qt] = nr[k];
        qc[qt] = nc[k];
        qt++;
    }
    int best_r = -1, best_c = -1, best_d = hex_dist(sr, sc, tr, tc);
    while (qh < qt) {
        int cr = qr[qh], cc = qc[qh];
        qh++;
        int cd = hex_dist(cr, cc, tr, tc);
        if (cd < best_d) {
            best_d = cd;
            best_r = first_r[cr][cc];
            best_c = first_c[cr][cc];
        }
        hex_neighbors(cr, cc, nr, nc, ncnt);
        for (int k = 0; k < ncnt; k++) {
            int rr = nr[k], cc2 = nc[k];
            if (vis[rr][cc2] || grid[rr][cc2] != -1) continue;
            vis[rr][cc2] = true;
            first_r[rr][cc2] = first_r[cr][cc];
            first_c[rr][cc2] = first_c[cr][cc];
            if (hex_dist(rr, cc2, tr, tc) <= req_range) {
                out_r = first_r[rr][cc2];
                out_c = first_c[rr][cc2];
                return true;
            }
            if (qt < 64) {
                qr[qt] = rr;
                qc[qt] = cc2;
                qt++;
            }
        }
    }
    if (best_r >= 0) {
        out_r = best_r;
        out_c = best_c;
        return true;
    }
    return false;
}

} // namespace

extern "C" {

struct CombatUnitIn {
    int32_t team;          // 0 or 1
    int32_t unit_id;       // catalog uid
    int32_t row;           // 0..3 (local perspective; team 1 is mirrored onto 7-row, 6-col)
    int32_t col;           // 0..6
    int32_t star;          // 1..4
    int32_t cost;          // 1..7
    int32_t range;         // 1..5
    int32_t spell_kind;
    int32_t spell_targets;
    int32_t is_assassin;
    int32_t is_tank;
    int32_t can_spell_crit;
    int32_t passives[3];   // item passive IDs
    float max_hp;
    float ad;
    float ap;              // base 100.0 + bonus
    float attack_speed;
    float armor;
    float mr;
    float crit_chance;
    float crit_mult;
    float max_mana;
    float start_mana;
    float mana_regen;
    float omnivamp;
    float dmg_amp;
    float durability;
    float true_dmg_ratio;  // e.g. True Damage trait bonus
    float hp_regen_per_s;  // e.g. Beach Pop / Dragon's Claw
    float juggernaut_dr_extra; // extra durability at low HP
    float spell_dmg;
    float spell_heal;
    float spell_shield;
    float spell_stun_s;
    float spell_durability;
    float start_shield;
    int32_t is_baron;
    int32_t is_dash;
    int32_t is_line_aoe;
    int32_t has_knockback;
};

struct CombatResultOut {
    int32_t winner;           // 0 = team 0 wins, 1 = team 1 wins, -1 = draw
    int32_t surviving_team0;
    int32_t surviving_team1;
    int32_t surviving_cost_sum0;
    int32_t surviving_cost_sum1;
    float duration_s;
    float total_dmg_team0;
    float total_dmg_team1;
    float unit_dmg_dealt[MAX_UNITS];
    float unit_hp_remaining[MAX_UNITS];
};

struct UnitState {
    CombatUnitIn in;
    int row, col;
    bool alive;
    float hp, max_hp, shield;
    float ad, ap, as_base, as_bonus, armor, mr;
    float crit_chance, crit_mult;
    float mana, max_mana, mana_regen;
    float omnivamp, dmg_amp, durability;
    float atk_cd, move_cd, stun_t, untarget_t, cast_lock_t;
    float sunder_t, shred_t, burn_t, wound_t, nashor_t, guard_amp_t, dura_buff_t, crownguard_t;
    float dura_buff_val;
    int target_idx;
    int titan_stacks;
    int kraken_stacks;
    int mogul_stacks;
    int casts_done;
    bool bt_procced, eon_procced, vow_procced, sterak_procced, crownguard_procced;
    bool zhonya_procced, manazane_procced, lich_ready;
    float manazane_t, stasis_t, dd_bleed_pool;
    bool has_shojin, has_blue, has_guinsoo, has_archangel, has_gargoyle;
    bool has_sunfire, has_morello, has_redbuff, has_void, has_lw, has_evenshroud, has_ionic;
    bool has_bt, has_eon, has_titans, has_nashors, has_gunblade, has_dclaw, has_bramble;
    bool has_vow, has_steadfast, has_crownguard, has_adaptive, has_qss, has_gs, has_sterak;
    bool has_kraken, has_visage, has_guardbreaker, has_hoj;
    bool has_manazane, has_zhonyas, has_fishbones, has_snipers, has_hullcrusher;
    bool has_dd, has_wits_end, has_lich_bane, has_moguls;
    float bramble_cd, dclaw_cd, sunfire_cd, archangel_cd, qss_cd, adaptive_cd;
    float dmg_dealt;
};

void simulate_combat_c(
    const CombatUnitIn *units_in,
    int32_t num_units,
    uint64_t seed,
    CombatResultOut *out
) {
    std::memset(out, 0, sizeof(*out));
    int n = std::min(std::max(0, static_cast<int>(num_units)), MAX_UNITS);
    if (n == 0) {
        out->winner = -1;
        return;
    }

    Rng rng(seed);
    UnitState us[MAX_UNITS];
    int grid[GRID_ROWS][GRID_COLS];
    for (int r = 0; r < GRID_ROWS; r++)
        for (int c = 0; c < GRID_COLS; c++)
            grid[r][c] = -1;

    for (int i = 0; i < n; i++) {
        UnitState &u = us[i];
        std::memset(&u, 0, sizeof(u));
        u.in = units_in[i];
        int lr = std::max(0, std::min(3, static_cast<int>(u.in.row)));
        int lc = std::max(0, std::min(6, static_cast<int>(u.in.col)));
        if (u.in.team == 0) {
            u.row = lr;
            u.col = lc;
        } else {
            // Mirror Team 1 across board center so Team 1 frontline (local row 3) is on row 4 facing Team 0's row 3!
            u.row = 7 - lr;
            u.col = 6 - lc;
        }
        // Resolve duplicate hex placement cleanly
        if (grid[u.row][u.col] != -1) {
            int r_lo = (u.in.team == 0) ? 0 : 4;
            int r_hi = (u.in.team == 0) ? 3 : 7;
            bool placed = false;
            for (int r = r_lo; r <= r_hi && !placed; r++) {
                for (int c = 0; c < GRID_COLS && !placed; c++) {
                    if (grid[r][c] == -1) {
                        u.row = r;
                        u.col = c;
                        placed = true;
                    }
                }
            }
        }
        grid[u.row][u.col] = i;

        u.alive = true;
        u.max_hp = std::max(50.0f, u.in.max_hp);
        u.ad = std::max(10.0f, u.in.ad);
        u.ap = std::max(100.0f, u.in.ap);
        u.as_base = std::max(0.35f, u.in.attack_speed);
        u.armor = u.in.armor;
        u.mr = u.in.mr;
        u.crit_chance = u.in.crit_chance;
        u.crit_mult = std::max(1.25f, u.in.crit_mult);
        u.max_mana = u.in.max_mana;
        u.mana = u.in.start_mana;
        u.mana_regen = u.in.mana_regen;
        u.omnivamp = u.in.omnivamp;
        u.dmg_amp = std::max(0.5f, u.in.dmg_amp);
        u.durability = std::max(0.0f, std::min(0.80f, u.in.durability));
        u.shield = std::max(0.0f, u.in.start_shield);
        u.target_idx = -1;

        for (int k = 0; k < 3; k++) {
            int p = u.in.passives[k];
            if (p == P_SHOJIN) u.has_shojin = true;
            else if (p == P_BLUE_BUFF) { u.has_blue = true; if (u.max_mana > 20.0f) u.max_mana -= 10.0f; }
            else if (p == P_GUINSOO) u.has_guinsoo = true;
            else if (p == P_ARCHANGEL) u.has_archangel = true;
            else if (p == P_JG || p == P_IE) u.in.can_spell_crit = 1;
            else if (p == P_GARGOYLE) u.has_gargoyle = true;
            else if (p == P_WARMOG) u.max_hp *= 1.18f;
            else if (p == P_SUNFIRE) u.has_sunfire = true;
            else if (p == P_MORELLO) u.has_morello = true;
            else if (p == P_RED_BUFF) { u.has_redbuff = true; u.dmg_amp += 0.06f; }
            else if (p == P_VOID_STAFF) u.has_void = true;
            else if (p == P_LAST_WHISPER) u.has_lw = true;
            else if (p == P_EVENSHROUD) u.has_evenshroud = true;
            else if (p == P_IONIC_SPARK) u.has_ionic = true;
            else if (p == P_BLOODTHIRSTER) { u.has_bt = true; u.omnivamp += 0.20f; }
            else if (p == P_EDGE_OF_NIGHT) u.has_eon = true;
            else if (p == P_TITANS) u.has_titans = true;
            else if (p == P_NASHORS) u.has_nashors = true;
            else if (p == P_GUNBLADE) { u.has_gunblade = true; u.omnivamp += 0.20f; }
            else if (p == P_DRAGONS_CLAW) { u.has_dclaw = true; u.max_hp *= 1.09f; }
            else if (p == P_BRAMBLE) { u.has_bramble = true; u.max_hp *= 1.07f; }
            else if (p == P_PROTECTORS_VOW) u.has_vow = true;
            else if (p == P_STEADFAST) u.has_steadfast = true;
            else if (p == P_CROWNGUARD) { u.has_crownguard = true; u.shield += u.max_hp * 0.25f; u.crownguard_t = 8.0f; }
            else if (p == P_ADAPTIVE_HELM) {
                u.has_adaptive = true;
                if (lr >= 2) { u.armor += 40.0f; u.mr += 40.0f; }
                else { u.ap += 15.0f; }
            }
            else if (p == P_QUICKSILVER) u.has_qss = true;
            else if (p == P_GIANT_SLAYER) u.has_gs = true;
            else if (p == P_STERAKS) u.has_sterak = true;
            else if (p == P_KRAKENS) u.has_kraken = true;
            else if (p == P_SPIRIT_VISAGE) { u.has_visage = true; u.durability = std::min(0.80f, u.durability + 0.10f); }
            else if (p == P_GUARDBREAKER) u.has_guardbreaker = true;
            else if (p == P_HOJ) {
                u.has_hoj = true;
                if (rng.uniform01() < 0.5f) { u.ad *= 1.30f; u.ap += 30.0f; u.omnivamp += 0.12f; }
                else { u.ad *= 1.15f; u.ap += 15.0f; u.omnivamp += 0.24f; }
            }
            else if (p == P_MANAZANE) u.has_manazane = true;
            else if (p == P_ZHONYAS) u.has_zhonyas = true;
            else if (p == P_FISHBONES) { u.has_fishbones = true; u.in.range = std::min(7, u.in.range * 2); }
            else if (p == P_SNIPERS_FOCUS) { u.has_snipers = true; u.in.range = std::min(7, u.in.range + 1); }
            else if (p == P_HULLCRUSHER) u.has_hullcrusher = true;
            else if (p == P_DEATHS_DEFIANCE) { u.has_dd = true; u.omnivamp += 0.25f; }
            else if (p == P_TRINITY_FORCE) {
                u.max_hp += 330.0f; u.ad *= 1.33f; u.ap += 33.0f; u.as_bonus += 0.33f; u.armor += 33.0f; u.mr += 33.0f;
            }
            else if (p == P_WITS_END) u.has_wits_end = true;
            else if (p == P_LICH_BANE) u.has_lich_bane = true;
            else if (p == P_MOGULS_MAIL) u.has_moguls = true;
        }
        // Excess crit chance -> crit damage conversion (official Riot 0.5x table)
        if (u.crit_chance > 1.0f) {
            u.crit_mult += (u.crit_chance - 1.0f) * 0.5f;
            u.crit_chance = 1.0f;
        }
        u.hp = u.max_hp;
        // Small staggered opening attack delay (0.05..0.25s)
        u.atk_cd = 0.05f + 0.18f * rng.uniform01();
    }

    // Combat-start Hullcrusher isolation check & Zephyr / Shroud of Stillness mirror effects!
    for (int i = 0; i < n; i++) {
        UnitState &u = us[i];
        if (u.has_hullcrusher) {
            bool has_adj_ally = false;
            for (int j = 0; j < n; j++) {
                if (i != j && us[j].in.team == u.in.team && hex_dist(u.row, u.col, us[j].row, us[j].col) == 1) {
                    has_adj_ally = true;
                    break;
                }
            }
            if (!has_adj_ally) {
                u.max_hp += 600.0f;
                u.hp += 600.0f;
                u.armor += 40.0f;
                u.mr += 40.0f;
            }
        }
        for (int pk = 0; pk < 3; pk++) {
            if (u.in.passives[pk] == P_ZEPHYR) {
                // Banish enemy closest to mirrored hex (7-row, 6-col) for 5.0s!
                int mr = 7 - u.row, mc = 6 - u.col;
                int bj = -1, bd = 999;
                for (int j = 0; j < n; j++) {
                    if (us[j].in.team == u.in.team || us[j].in.is_baron || us[j].has_qss) continue;
                    int d = hex_dist(mr, mc, us[j].row, us[j].col);
                    if (d < bd) { bd = d; bj = j; }
                }
                if (bj >= 0) {
                    us[bj].stasis_t = std::max(us[bj].stasis_t, 5.0f);
                    us[bj].untarget_t = std::max(us[bj].untarget_t, 5.0f);
                }
            } else if (u.in.passives[pk] == P_SHROUD) {
                // Mana-reave (+30% max mana on 1st cast) enemies in same/adjacent column!
                for (int j = 0; j < n; j++) {
                    if (us[j].in.team != u.in.team && std::abs(us[j].col - u.col) <= 1 && us[j].max_mana > 0.0f) {
                        us[j].max_mana *= 1.30f;
                    }
                }
            }
        }
    }

    // Combat-start assassin jumps onto enemy backline row
    for (int i = 0; i < n; i++) {
        UnitState &u = us[i];
        if (!u.in.is_assassin) continue;
        int jump_row = (u.in.team == 0) ? 7 : 0;
        int best_c = -1, best_dc = 99;
        for (int c = 0; c < GRID_COLS; c++) {
            if (grid[jump_row][c] == -1) {
                int dc = std::abs(c - u.col);
                if (dc < best_dc) { best_dc = dc; best_c = c; }
            }
        }
        if (best_c >= 0) {
            grid[u.row][u.col] = -1;
            u.row = jump_row;
            u.col = best_c;
            grid[u.row][u.col] = i;
            u.atk_cd += 0.45f; // jump travel time
        }
    }

    auto apply_heal = [&](UnitState &u, float amount, float overtime_heal_mult) {
        if (!u.alive || amount <= 0.0f) return;
        float mult = (u.wound_t > 0.0f) ? 0.67f : 1.0f;
        mult *= overtime_heal_mult;
        u.hp = std::min(u.max_hp, u.hp + amount * mult);
    };

    auto deal_damage = [&](int src_i, int dst_i, float raw_dmg, int dmg_type, bool can_crit, float ot_dmg_mult, float ot_heal_mult) -> float {
        // dmg_type: 0 = physical, 1 = magic, 2 = true
        UnitState &dst = us[dst_i];
        if (!dst.alive || dst.stasis_t > 0.0f || raw_dmg <= 0.0f) return 0.0f;
        UnitState *src = (src_i >= 0) ? &us[src_i] : nullptr;

        float amp = src ? (src->dmg_amp + (src->guard_amp_t > 0.0f ? 0.15f : 0.0f)) : 1.0f;
        if (src && src->has_gs && dst.max_hp >= 1750.0f) amp += 0.20f;
        if (src && src->has_snipers) {
            amp += 0.09f * static_cast<float>(hex_dist(src->row, src->col, dst.row, dst.col));
        }
        amp *= ot_dmg_mult;

        float dmg = raw_dmg * amp;
        if (src && can_crit && rng.uniform01() < src->crit_chance) {
            float cm = src->crit_mult;
            if (dst.has_bramble) cm = 1.0f + (cm - 1.0f) * 0.75f;
            dmg *= cm;
        }

        // Apply Armor / MR mitigation
        float pre_mit = dmg;
        float post_mit = dmg;
        if (dmg_type == 0) {
            float eff_arm = dst.armor;
            if (dst.has_gargoyle) {
                int attackers = 0;
                for (int k = 0; k < n; k++)
                    if (us[k].alive && us[k].in.team != dst.in.team && us[k].target_idx == dst_i) attackers++;
                eff_arm += 10.0f * attackers;
            }
            if (dst.sunder_t > 0.0f) eff_arm *= 0.70f;
            eff_arm = std::max(0.0f, eff_arm);
            post_mit = dmg * (100.0f / (100.0f + eff_arm));
        } else if (dmg_type == 1) {
            float eff_mr = dst.mr;
            if (dst.has_gargoyle) {
                int attackers = 0;
                for (int k = 0; k < n; k++)
                    if (us[k].alive && us[k].in.team != dst.in.team && us[k].target_idx == dst_i) attackers++;
                eff_mr += 10.0f * attackers;
            }
            if (dst.shred_t > 0.0f) eff_mr *= 0.70f;
            eff_mr = std::max(0.0f, eff_mr);
            post_mit = dmg * (100.0f / (100.0f + eff_mr));
        }

        // Durability reduction (base + Juggernaut missing HP + Steadfast Heart + cast durability)
        float dr = dst.durability;
        if (dst.in.juggernaut_dr_extra > 0.0f) {
            float miss_frac = 1.0f - (dst.hp / dst.max_hp);
            dr += dst.in.juggernaut_dr_extra * miss_frac;
        }
        if (dst.has_steadfast) dr += (dst.hp > dst.max_hp * 0.5f) ? 0.15f : 0.08f;
        if (dst.dura_buff_t > 0.0f) dr += dst.dura_buff_val;
        dr = std::max(0.0f, std::min(0.80f, dr));
        if (dmg_type != 2) post_mit *= (1.0f - dr);

        // Guardbreaker proc on hitting shield
        if (src && src->has_guardbreaker && dst.shield > 0.0f) {
            src->guard_amp_t = 3.0f;
        }

        // Death's Defiance: 50% of incoming non-bleed damage deferred over 4s non-lethal bleed
        if (dst.has_dd && src_i >= 0) {
            float defer = post_mit * 0.50f;
            post_mit -= defer;
            dst.dd_bleed_pool += defer;
        }

        // Apply to shield then HP
        float rem = post_mit;
        if (dst.shield > 0.0f) {
            float abs_s = std::min(dst.shield, rem);
            dst.shield -= abs_s;
            rem -= abs_s;
        }
        dst.hp -= rem;

        // Mogul's Mail stacking Armor/MR/HP on damage taken (up to 35 stacks)
        if (dst.has_moguls && dst.mogul_stacks < 35) {
            dst.mogul_stacks++;
            dst.armor += 1.0f;
            dst.mr += 1.0f;
            dst.max_hp += 5.0f;
            dst.hp += 5.0f;
        }

        // Mana from damage taken (official Riot formula: 1% pre + 3% post, cap 42.5)
        if (dst.max_mana > 0.0f && dst.cast_lock_t <= 0.0f) {
            float mg = std::min(42.5f, 0.01f * pre_mit + 0.03f * post_mit);
            dst.mana = std::min(dst.max_mana, dst.mana + mg);
        }

        // Titan's Resolve stack on taking damage
        if (dst.has_titans && dst.titan_stacks < 25) {
            dst.titan_stacks++;
            dst.ad *= 1.018f;
            dst.ap += 2.0f;
            if (dst.titan_stacks == 25) { dst.armor += 20.0f; dst.mr += 20.0f; }
        }

        // On-damage debuffs & procs
        if (src) {
            src->dmg_dealt += post_mit;
            if (dmg_type == 0 && src->has_lw) dst.sunder_t = std::max(dst.sunder_t, 3.0f);
            if (dmg_type == 1 && src->has_void) dst.shred_t = std::max(dst.shred_t, 3.0f);
            if (src->omnivamp > 0.0f) {
                apply_heal(*src, post_mit * src->omnivamp, ot_heal_mult);
            }
            if (src->has_gunblade) {
                int best_ally = -1;
                float low_frac = 2.0f;
                for (int k = 0; k < n; k++) {
                    if (us[k].alive && us[k].in.team == src->in.team) {
                        float fr = us[k].hp / us[k].max_hp;
                        if (fr < low_frac) { low_frac = fr; best_ally = k; }
                    }
                }
                if (best_ally >= 0) apply_heal(us[best_ally], post_mit * 0.22f, ot_heal_mult);
            }
        }

        // HP threshold item procs (Edge of Night @ 60%, Sterak's @ 60%, BT @ 40%, Protector's Vow @ 40%)
        if (dst.hp > 0.0f) {
            float hfr = dst.hp / dst.max_hp;
            if (dst.has_eon && !dst.eon_procced && hfr <= 0.60f) {
                dst.eon_procced = true;
                dst.untarget_t = 1.5f;
                dst.burn_t = 0.0f;
                dst.wound_t = 0.0f;
                dst.as_bonus += 0.15f;
                for (int k = 0; k < n; k++) if (us[k].target_idx == dst_i) us[k].target_idx = -1;
            }
            if (dst.has_sterak && !dst.sterak_procced && hfr <= 0.60f) {
                dst.sterak_procced = true;
                float add_hp = dst.max_hp * 0.25f;
                dst.max_hp += add_hp;
                dst.hp += add_hp;
                dst.ad *= 1.35f;
            }
            if (dst.has_bt && !dst.bt_procced && hfr <= 0.40f) {
                dst.bt_procced = true;
                dst.shield += dst.max_hp * 0.25f * ot_heal_mult;
            }
            if (dst.has_vow && !dst.vow_procced && hfr <= 0.40f) {
                dst.vow_procced = true;
                dst.shield += dst.max_hp * 0.25f * ot_heal_mult;
                dst.armor += 20.0f;
                dst.mr += 20.0f;
            }
            if (dst.has_zhonyas && !dst.zhonya_procced && hfr <= 0.40f) {
                dst.zhonya_procced = true;
                dst.stasis_t = 2.5f;
                dst.untarget_t = 2.5f;
                dst.burn_t = 0.0f;
                dst.wound_t = 0.0f;
                for (int k = 0; k < n; k++) if (us[k].target_idx == dst_i) us[k].target_idx = -1;
            }
        } else {
            dst.alive = false;
            dst.hp = 0.0f;
            grid[dst.row][dst.col] = -1;
            if (src && src->has_blue && src->max_mana > 0.0f) {
                src->mana = std::min(src->max_mana, src->mana + 10.0f);
                src->dmg_amp += 0.05f;
            }
        }
        return post_mit;
    };

    // Main tick loop (dt = 0.1s up to 45s) with in-flight projectile queue
    std::vector<Projectile> projs;
    projs.reserve(64);
    float t = 0.0f;
    for (int step = 0; step < static_cast<int>(MAX_COMBAT_TIME / DT); step++, t += DT) {
        int alive0 = 0, alive1 = 0;
        for (int i = 0; i < n; i++) {
            if (us[i].alive) {
                if (us[i].in.team == 0) alive0++;
                else alive1++;
            }
        }
        if (alive0 == 0 || alive1 == 0) break;

        // Riot Overtime ramp (t >= 30s)
        float ot_as_mult = 1.0f, ot_dmg_mult = 1.0f, ot_heal_mult = 1.0f;
        if (t >= OVERTIME_START) {
            float ot_s = t - OVERTIME_START;
            ot_as_mult = std::pow(1.10f, std::min(15.0f, ot_s));
            ot_dmg_mult = 1.0f + 0.10f * ot_s;
            ot_heal_mult = std::max(0.25f, 1.0f - 0.06f * ot_s);
        }

        // Advance in-flight ranged projectiles (models real flight delay, overkill & mid-flight stasis/EoN dodge!)
        for (size_t pi = 0; pi < projs.size(); ) {
            projs[pi].eta_t -= DT;
            if (projs[pi].eta_t <= 0.0f) {
                Projectile pr = projs[pi];
                projs[pi] = projs.back();
                projs.pop_back();
                if (pr.dst_i >= 0 && us[pr.dst_i].alive && us[pr.dst_i].stasis_t <= 0.0f) {
                    deal_damage(pr.src_i, pr.dst_i, pr.dmg, pr.dmg_type, pr.can_crit, ot_dmg_mult, ot_heal_mult);
                    if (pr.apply_wits && pr.src_i >= 0 && us[pr.dst_i].alive) {
                        float wd = deal_damage(pr.src_i, pr.dst_i, 42.0f + us[pr.src_i].in.cost * 14.0f, 1, false, ot_dmg_mult, ot_heal_mult);
                        if (us[pr.src_i].alive) apply_heal(us[pr.src_i], wd * 0.35f, ot_heal_mult);
                    }
                    if (pr.apply_lich && pr.src_i >= 0 && us[pr.dst_i].alive) {
                        deal_damage(pr.src_i, pr.dst_i, pr.lich_dmg, 1, us[pr.src_i].in.can_spell_crit != 0, ot_dmg_mult, ot_heal_mult);
                    }
                    if (pr.true_ratio > 0.0f && us[pr.dst_i].alive) {
                        deal_damage(pr.src_i, pr.dst_i, pr.dmg * pr.true_ratio, 2, false, ot_dmg_mult, ot_heal_mult);
                    }
                    if (pr.apply_redbuff && us[pr.dst_i].alive) {
                        us[pr.dst_i].burn_t = std::max(us[pr.dst_i].burn_t, 5.0f);
                        us[pr.dst_i].wound_t = std::max(us[pr.dst_i].wound_t, 5.0f);
                    }
                }
            } else {
                pi++;
            }
        }

        // Aura checks (Evenshroud / Ionic Spark 2-hex aura) every 0.5s
        if (step % 5 == 0) {
            for (int i = 0; i < n; i++) {
                if (!us[i].alive) continue;
                if (us[i].has_evenshroud || us[i].has_ionic) {
                    for (int j = 0; j < n; j++) {
                        if (!us[j].alive || us[j].in.team == us[i].in.team) continue;
                        if (hex_dist(us[i].row, us[i].col, us[j].row, us[j].col) <= 2) {
                            if (us[i].has_evenshroud) us[j].sunder_t = std::max(us[j].sunder_t, 0.8f);
                            if (us[i].has_ionic) us[j].shred_t = std::max(us[j].shred_t, 0.8f);
                        }
                    }
                }
            }
        }

        for (int i = 0; i < n; i++) {
            UnitState &u = us[i];
            if (!u.alive) continue;

            // Tick timers & periodic effects
            if (u.stasis_t > 0.0f) {
                u.stasis_t = std::max(0.0f, u.stasis_t - DT);
                if (u.untarget_t > 0.0f) u.untarget_t = std::max(0.0f, u.untarget_t - DT);
                continue;
            }
            if (u.dd_bleed_pool > 0.0f) {
                float tick_b = std::min(u.dd_bleed_pool, (u.dd_bleed_pool * 0.25f + 5.0f) * DT);
                u.dd_bleed_pool -= tick_b;
                u.hp = std::max(1.0f, u.hp - tick_b); // non-lethal Death's Defiance bleed
            }
            if (u.manazane_t > 0.0f && u.max_mana > 0.0f) {
                u.manazane_t = std::max(0.0f, u.manazane_t - DT);
                u.mana = std::min(u.max_mana, u.mana + 24.0f * DT); // +120 mana over 5s
            }
            if (u.stun_t > 0.0f) u.stun_t = std::max(0.0f, u.stun_t - DT);
            if (u.untarget_t > 0.0f) u.untarget_t = std::max(0.0f, u.untarget_t - DT);
            if (u.cast_lock_t > 0.0f) u.cast_lock_t = std::max(0.0f, u.cast_lock_t - DT);
            if (u.sunder_t > 0.0f) u.sunder_t = std::max(0.0f, u.sunder_t - DT);
            if (u.shred_t > 0.0f) u.shred_t = std::max(0.0f, u.shred_t - DT);
            if (u.wound_t > 0.0f) u.wound_t = std::max(0.0f, u.wound_t - DT);
            if (u.nashor_t > 0.0f) u.nashor_t = std::max(0.0f, u.nashor_t - DT);
            if (u.guard_amp_t > 0.0f) u.guard_amp_t = std::max(0.0f, u.guard_amp_t - DT);
            if (u.dura_buff_t > 0.0f) u.dura_buff_t = std::max(0.0f, u.dura_buff_t - DT);
            if (u.crownguard_t > 0.0f) {
                u.crownguard_t -= DT;
                if (u.crownguard_t <= 0.0f && !u.crownguard_procced) {
                    u.crownguard_procced = true;
                    u.ap += 25.0f;
                }
            }

            // Passive mana & HP regen
            if (u.max_mana > 0.0f && u.cast_lock_t <= 0.0f && u.mana_regen > 0.0f) {
                u.mana = std::min(u.max_mana, u.mana + u.mana_regen * DT);
            }
            if (u.in.hp_regen_per_s > 0.0f) {
                apply_heal(u, u.in.hp_regen_per_s * DT, ot_heal_mult);
            }
            if (u.has_visage) {
                apply_heal(u, (u.max_hp - u.hp) * 0.025f * DT, ot_heal_mult);
            }
            if (u.burn_t > 0.0f) {
                u.burn_t = std::max(0.0f, u.burn_t - DT);
                deal_damage(-1, i, u.max_hp * 0.01f * DT, 2, false, 1.0f, ot_heal_mult);
                if (!u.alive) continue;
            }
            if (u.has_guinsoo) {
                u.as_bonus += 0.07f * DT;
            }
            if (u.has_archangel) {
                u.archangel_cd += DT;
                if (u.archangel_cd >= 5.0f) { u.archangel_cd -= 5.0f; u.ap += 20.0f; }
            }
            if (u.has_qss && t <= 15.0f) {
                u.qss_cd += DT;
                if (u.qss_cd >= 2.0f) { u.qss_cd -= 2.0f; u.as_bonus += 0.03f; }
            }
            if (u.has_dclaw) {
                u.dclaw_cd += DT;
                if (u.dclaw_cd >= 2.0f) { u.dclaw_cd -= 2.0f; apply_heal(u, u.max_hp * 0.025f, ot_heal_mult); }
            }
            if (u.has_adaptive && u.in.row < 2) {
                u.adaptive_cd += DT;
                if (u.adaptive_cd >= 3.0f && u.max_mana > 0.0f) {
                    u.adaptive_cd -= 3.0f;
                    u.mana = std::min(u.max_mana, u.mana + 10.0f);
                }
            }
            if (u.has_sunfire) {
                u.sunfire_cd += DT;
                if (u.sunfire_cd >= 2.0f) {
                    u.sunfire_cd -= 2.0f;
                    // Exact Riot Sunfire: prioritize an unburned enemy within 2 hexes before re-burning!
                    int pick_sf = -1;
                    for (int j = 0; j < n; j++) {
                        if (us[j].alive && us[j].in.team != u.in.team && hex_dist(u.row, u.col, us[j].row, us[j].col) <= 2) {
                            if (us[j].burn_t <= 0.1f) { pick_sf = j; break; }
                            if (pick_sf < 0) pick_sf = j;
                        }
                    }
                    if (pick_sf >= 0) {
                        us[pick_sf].burn_t = std::max(us[pick_sf].burn_t, 8.0f);
                        us[pick_sf].wound_t = std::max(us[pick_sf].wound_t, 8.0f);
                    }
                }
            }
            if (u.has_bramble) {
                u.bramble_cd += DT;
                if (u.bramble_cd >= 2.0f) {
                    u.bramble_cd -= 2.0f;
                    for (int j = 0; j < n; j++) {
                        if (us[j].alive && us[j].in.team != u.in.team && hex_dist(u.row, u.col, us[j].row, us[j].col) <= 1) {
                            deal_damage(i, j, 100.0f, 1, false, ot_dmg_mult, ot_heal_mult);
                        }
                    }
                }
            }

            if (u.stun_t > 0.0f) continue;

            // Target acquisition: keep target if alive & targetable & in range, else find nearest targetable enemy
            int tgt = u.target_idx;
            if (tgt < 0 || !us[tgt].alive || us[tgt].untarget_t > 0.0f ||
                hex_dist(u.row, u.col, us[tgt].row, us[tgt].col) > u.in.range) {
                int best_j = -1, best_d = 999;
                for (int j = 0; j < n; j++) {
                    if (!us[j].alive || us[j].in.team == u.in.team || us[j].untarget_t > 0.0f) continue;
                    int d = hex_dist(u.row, u.col, us[j].row, us[j].col);
                    if (d < best_d) { best_d = d; best_j = j; }
                }
                u.target_idx = best_j;
                tgt = best_j;
            }
            if (tgt < 0) continue;

            int dist = hex_dist(u.row, u.col, us[tgt].row, us[tgt].col);
            // BFS shortest-path movement step if out of attack range
            if (dist > u.in.range) {
                u.move_cd -= DT;
                if (u.move_cd <= 0.0f) {
                    int next_r = -1, next_c = -1;
                    if (bfs_next_step(grid, u.row, u.col, us[tgt].row, us[tgt].col, u.in.range, next_r, next_c)) {
                        grid[u.row][u.col] = -1;
                        u.row = next_r;
                        u.col = next_c;
                        grid[u.row][u.col] = i;
                        u.move_cd = 0.40f;
                    } else {
                        u.move_cd = 0.20f;
                    }
                }
                continue;
            }

            // Spell cast when mana is full!
            if (u.max_mana > 0.0f && u.mana >= u.max_mana && u.cast_lock_t <= 0.0f) {
                u.mana = 0.0f;
                u.casts_done++;
                u.cast_lock_t = 0.40f;
                if (u.has_nashors) u.nashor_t = 5.0f;
                if (u.has_manazane && !u.manazane_procced) { u.manazane_procced = true; u.manazane_t = 5.0f; }
                if (u.has_lich_bane) u.lich_ready = true;

                // Enemy Ionic Spark zap on cast
                for (int j = 0; j < n; j++) {
                    if (us[j].alive && us[j].in.team != u.in.team && us[j].has_ionic &&
                        hex_dist(u.row, u.col, us[j].row, us[j].col) <= 2) {
                        deal_damage(j, i, u.max_mana * 1.6f, 1, false, ot_dmg_mult, ot_heal_mult);
                    }
                }
                if (!u.alive) continue;

                // Baron Nashor One Monster Band stat steal on first cast
                if (u.in.is_baron && u.casts_done == 1) {
                    float steal = (u.in.star >= 2) ? 0.22f : 0.06f;
                    for (int j = 0; j < n; j++) {
                        if (us[j].alive && us[j].in.team != u.in.team) {
                            us[j].ad *= (1.0f - steal);
                            us[j].ap *= (1.0f - steal);
                            us[j].as_base *= (1.0f - steal);
                        }
                    }
                    u.ad *= (1.0f + steal);
                    u.ap += 35.0f * (u.in.star >= 2 ? 2.0f : 1.0f);
                }

                float ap_mult = u.ap / 100.0f;
                float ad_mult = u.ad / std::max(25.0f, u.in.ad);
                bool scrit = (u.in.can_spell_crit != 0);

                if (u.in.spell_shield > 0.0f) {
                    u.shield += u.in.spell_shield * ap_mult * ot_heal_mult;
                }
                if (u.in.spell_heal > 0.0f) {
                    if (u.in.spell_kind == SPELL_SUPPORT_HEAL_BUFF) {
                        int low_a = i;
                        float lf = u.hp / u.max_hp;
                        int best_carry = -1;
                        float best_pow = -1.0f;
                        for (int k = 0; k < n; k++) {
                            if (us[k].alive && us[k].in.team == u.in.team) {
                                float fr = us[k].hp / us[k].max_hp;
                                if (fr < lf) { lf = fr; low_a = k; }
                                if (k != i) {
                                    float pw = us[k].ad + us[k].ap * 0.8f;
                                    if (pw > best_pow) { best_pow = pw; best_carry = k; }
                                }
                            }
                        }
                        apply_heal(us[low_a], u.in.spell_heal * ap_mult, ot_heal_mult);
                        if (best_carry >= 0) {
                            us[best_carry].as_bonus = std::min(1.5f, us[best_carry].as_bonus + 0.15f);
                        }
                    } else {
                        apply_heal(u, u.in.spell_heal * ap_mult, ot_heal_mult);
                    }
                }
                if (u.in.spell_durability > 0.0f) {
                    u.dura_buff_val = u.in.spell_durability;
                    u.dura_buff_t = 3.0f;
                }

                // Spell damage targets
                if (u.in.spell_dmg > 0.0f) {
                    int dtype = (u.in.spell_kind == SPELL_PHYS_SINGLE || u.in.spell_kind == SPELL_PHYS_AOE || u.in.spell_kind == SPELL_ASSASSIN_BURST) ? 0 : 1;
                    float sdmg = u.in.spell_dmg * (dtype == 0 ? ad_mult : ap_mult);
                    int max_t = std::max(1, static_cast<int>(u.in.spell_targets));
                    if (u.in.is_line_aoe) max_t = std::max(max_t, 4);
                    // Assassin burst prioritizes vulnerable backline/low-HP target within range+2!
                    int primary_tgt = tgt;
                    if (u.in.spell_kind == SPELL_ASSASSIN_BURST) {
                        float best_prio = -1e9f;
                        for (int j = 0; j < n; j++) {
                            if (!us[j].alive || us[j].in.team == u.in.team || us[j].untarget_t > 0.0f) continue;
                            int dj = hex_dist(u.row, u.col, us[j].row, us[j].col);
                            if (dj <= u.in.range + 2) {
                                float pr = (1.0f - us[j].hp / us[j].max_hp) * 2.0f + (us[j].in.is_tank ? 0.0f : 1.5f) - 0.15f * dj;
                                if (pr > best_prio) { best_prio = pr; primary_tgt = j; }
                            }
                        }
                    }
                    int targets[6];
                    int nt = 0;
                    targets[nt++] = primary_tgt;
                    if (max_t > 1) {
                        float vx = static_cast<float>(us[primary_tgt].col - u.col);
                        float vy = static_cast<float>(us[primary_tgt].row - u.row);
                        float vlen = std::max(0.01f, std::hypot(vx, vy));
                        for (int j = 0; j < n && nt < max_t && nt < 6; j++) {
                            if (j == primary_tgt || !us[j].alive || us[j].in.team == u.in.team || us[j].untarget_t > 0.0f) continue;
                            if (u.in.is_line_aoe) {
                                // Directional line/cone ray check along caster -> target up to 5 hexes
                                float wx = static_cast<float>(us[j].col - u.col);
                                float wy = static_cast<float>(us[j].row - u.row);
                                float proj = (wx * vx + wy * vy) / vlen;
                                float perp = std::fabs(wx * vy - wy * vx) / vlen;
                                if (proj > 0.0f && proj <= 5.0f && perp <= 1.35f) {
                                    targets[nt++] = j;
                                }
                            } else if (hex_dist(us[primary_tgt].row, us[primary_tgt].col, us[j].row, us[j].col) <= 2) {
                                targets[nt++] = j;
                            }
                        }
                    }
                    float split = (nt > 3) ? 0.72f : ((nt > 1) ? 0.80f : 1.0f);
                    for (int ti = 0; ti < nt; ti++) {
                        int tj = targets[ti];
                        deal_damage(i, tj, sdmg * split, dtype, scrit, ot_dmg_mult, ot_heal_mult);
                        if (u.in.true_dmg_ratio > 0.0f && us[tj].alive) {
                            deal_damage(i, tj, sdmg * split * u.in.true_dmg_ratio, 2, false, ot_dmg_mult, ot_heal_mult);
                        }
                        if (u.has_morello && us[tj].alive) {
                            us[tj].burn_t = std::max(us[tj].burn_t, 8.0f);
                            us[tj].wound_t = std::max(us[tj].wound_t, 8.0f);
                        }
                        if (u.in.spell_stun_s > 0.0f && us[tj].alive && !(us[tj].has_qss && t <= 15.0f) && !us[tj].in.is_baron) {
                            us[tj].stun_t = std::max(us[tj].stun_t, u.in.spell_stun_s);
                        }
                        // Knockback displacement (pushes primary target 1 hex away onto open hex!)
                        if (ti == 0 && u.in.has_knockback && us[tj].alive && !us[tj].in.is_baron && !(us[tj].has_qss && t <= 15.0f)) {
                            int kr[6], kc[6], kcnt = 0;
                            hex_neighbors(us[tj].row, us[tj].col, kr, kc, kcnt);
                            int bk = -1, bd = hex_dist(u.row, u.col, us[tj].row, us[tj].col);
                            for (int kk = 0; kk < kcnt; kk++) {
                                if (grid[kr[kk]][kc[kk]] != -1) continue;
                                int d2 = hex_dist(u.row, u.col, kr[kk], kc[kk]);
                                if (d2 > bd) { bd = d2; bk = kk; }
                            }
                            if (bk >= 0) {
                                grid[us[tj].row][us[tj].col] = -1;
                                us[tj].row = kr[bk];
                                us[tj].col = kc[bk];
                                grid[us[tj].row][us[tj].col] = tj;
                            }
                        }
                    }
                }
                // Mobile champion Dash on cast (ranged kites away from melee; melee flanks enemy!)
                if (u.in.is_dash && u.alive && !u.in.is_baron) {
                    int dr_n[6], dc_n[6], dcnt = 0;
                    hex_neighbors(u.row, u.col, dr_n, dc_n, dcnt);
                    int best_dk = -1;
                    int best_score = -999;
                    for (int dk = 0; dk < dcnt; dk++) {
                        if (grid[dr_n[dk]][dc_n[dk]] != -1) continue;
                        int d_t = hex_dist(dr_n[dk], dc_n[dk], us[tgt].row, us[tgt].col);
                        int sc_d = (u.in.range >= 3) ? d_t : (10 - d_t);
                        if (sc_d > best_score) { best_score = sc_d; best_dk = dk; }
                    }
                    if (best_dk >= 0) {
                        grid[u.row][u.col] = -1;
                        u.row = dr_n[best_dk];
                        u.col = dc_n[best_dk];
                        grid[u.row][u.col] = i;
                    }
                }
                continue;
            }

            // Basic attack (melee instant; ranged spawns real in-flight Projectile!)
            u.atk_cd -= DT;
            if (u.atk_cd <= 0.0f) {
                float eff_as = std::min(5.0f, u.as_base * (1.0f + u.as_bonus + (u.nashor_t > 0.0f ? 0.40f : 0.0f)) * ot_as_mult);
                u.atk_cd = 1.0f / std::max(0.25f, eff_as);
                int atk_tgt = tgt;
                if (u.has_fishbones) {
                    int enemies[MAX_UNITS], ne = 0;
                    for (int j = 0; j < n; j++)
                        if (us[j].alive && us[j].in.team != u.in.team && us[j].untarget_t <= 0.0f) enemies[ne++] = j;
                    if (ne > 0) atk_tgt = enemies[rng.next_u64() % ne];
                }
                int atk_dist = hex_dist(u.row, u.col, us[atk_tgt].row, us[atk_tgt].col);
                bool use_lich = u.lich_ready;
                if (use_lich) u.lich_ready = false;
                if (u.in.range >= 2 && atk_dist >= 2) {
                    Projectile pr{};
                    pr.src_i = i;
                    pr.dst_i = atk_tgt;
                    pr.dmg = u.ad;
                    pr.dmg_type = 0;
                    pr.can_crit = true;
                    pr.eta_t = std::min(0.40f, 0.08f * static_cast<float>(atk_dist));
                    pr.apply_wits = u.has_wits_end;
                    pr.apply_lich = use_lich;
                    pr.apply_redbuff = u.has_redbuff;
                    pr.true_ratio = u.in.true_dmg_ratio;
                    pr.lich_dmg = use_lich ? ((180.0f + u.in.cost * 55.0f) * (u.ap / 100.0f)) : 0.0f;
                    projs.push_back(pr);
                } else {
                    deal_damage(i, atk_tgt, u.ad, 0, true, ot_dmg_mult, ot_heal_mult);
                    if (u.has_wits_end && us[atk_tgt].alive) {
                        float w_dmg = deal_damage(i, atk_tgt, 42.0f + u.in.cost * 14.0f, 1, false, ot_dmg_mult, ot_heal_mult);
                        apply_heal(u, w_dmg * 0.35f, ot_heal_mult);
                    }
                    if (use_lich && us[atk_tgt].alive) {
                        deal_damage(i, atk_tgt, (180.0f + u.in.cost * 55.0f) * (u.ap / 100.0f), 1, u.in.can_spell_crit != 0, ot_dmg_mult, ot_heal_mult);
                    }
                    if (u.in.true_dmg_ratio > 0.0f && us[atk_tgt].alive) {
                        deal_damage(i, atk_tgt, u.ad * u.in.true_dmg_ratio, 2, false, ot_dmg_mult, ot_heal_mult);
                    }
                    if (u.has_redbuff && us[atk_tgt].alive) {
                        us[atk_tgt].burn_t = std::max(us[atk_tgt].burn_t, 5.0f);
                        us[atk_tgt].wound_t = std::max(us[atk_tgt].wound_t, 5.0f);
                    }
                }
                if (u.has_kraken && u.kraken_stacks < 30) {
                    u.kraken_stacks++;
                    u.ad += u.in.ad * 0.04f;
                }
                if (u.has_titans && u.titan_stacks < 25) {
                    u.titan_stacks++;
                    u.ad *= 1.018f;
                    u.ap += 2.0f;
                    if (u.titan_stacks == 25) { u.armor += 20.0f; u.mr += 20.0f; }
                }
                if (u.max_mana > 0.0f && u.cast_lock_t <= 0.0f) {
                    float mg = u.has_shojin ? 15.0f : 10.0f;
                    u.mana = std::min(u.max_mana, u.mana + mg);
                }
            }
        }
    }

    int s0 = 0, s1 = 0, cs0 = 0, cs1 = 0;
    float td0 = 0.0f, td1 = 0.0f;
    for (int i = 0; i < n; i++) {
        out->unit_dmg_dealt[i] = us[i].dmg_dealt;
        out->unit_hp_remaining[i] = us[i].alive ? us[i].hp : 0.0f;
        if (us[i].in.team == 0) {
            td0 += us[i].dmg_dealt;
            if (us[i].alive) { s0++; cs0 += us[i].in.cost; }
        } else {
            td1 += us[i].dmg_dealt;
            if (us[i].alive) { s1++; cs1 += us[i].in.cost; }
        }
    }
    out->surviving_team0 = s0;
    out->surviving_team1 = s1;
    out->surviving_cost_sum0 = cs0;
    out->surviving_cost_sum1 = cs1;
    out->duration_s = t;
    out->total_dmg_team0 = td0;
    out->total_dmg_team1 = td1;
    if (s0 > 0 && s1 == 0) out->winner = 0;
    else if (s1 > 0 && s0 == 0) out->winner = 1;
    else out->winner = -1; // draw (both teams take damage!)
}

} // extern "C"
