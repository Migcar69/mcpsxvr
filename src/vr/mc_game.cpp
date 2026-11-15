// Magic Carpet (PAL, SLES-00211): game-specific knowledge used by the 3D capture / VR layer.
#include "mc_game.h"

#include "../core/pgxp.h"
#include "scene.h"

#include <algorithm>
#include <cstring>
#include <cmath>

using namespace psx;

namespace mc {

constexpr s32 PITCH_LIMIT = 128;  // the game's own range of the pitch argument (negative = looking up)

// Sky renderer (0x8006f140..): the 16x16 grid of sky dome points is projected
// four at a time by 0x8006fd4c (RTPT + RTPS), which stores the screen positions to sp+40/48/56/64.
// The caller then mirrors each y (y' = 2*c - y, 0x8006f308..0x8006f354) before copying x and y
// halfword by halfword into the GPU packet. The mirror is plain arithmetic, so the vertex tags
// are lost there; we save them right after the projection and put them back after the mirror.
constexpr u32 PC_SKY_PROJECTED = 0x8006f2ec;  // just returned from 0x8006fd4c
constexpr u32 PC_SKY_MIRRORED = 0x8006f358;   // y halves rewritten, packet copy follows
constexpr int SKY_SXY_OFS[4] = {40, 48, 56, 64};

static u32 sky_vid[4];

static void on_sky_projected() {
    u32 sp = M.cpu.r[29];
    for (int i = 0; i < 4; i++) {
        u32 a = sp + SKY_SXY_OFS[i];
        sky_vid[i] = shadow_vid(a, read32(a));
    }
}

static void on_sky_mirrored() {
    u32 sp = M.cpu.r[29];
    for (int i = 0; i < 4; i++) {
        u32 a = sp + SKY_SXY_OFS[i];
        pgxp_store(a, read32(a), sky_vid[i]);
    }
}

// Near ground tiles (0x8006d8d0..): the four projected corners (0x800c0518, 4 bytes each: x, y) are
// copied by 0x800769c4 into a 9x9 grid of 16-byte entries (a1 = 0x8009da4c; corners at entries 0, 8, 72, 80)
// and the inner points are made by halving screen positions, (a + b) >> 1, to keep affine texturing from
// warping. Those midpoints carry no 3D position; give each grid point the bilinear blend of the corners'
// 3D positions instead, i.e. the real surface of the tile (and correctly mapped texture in VR).
constexpr u32 PC_SUBDIV_ENTRY = 0x800769c4;
constexpr u32 PC_SUBDIV_RETURN = 0x8006d91c;  // its only caller, right after the call
static bool subdiv_ok;
static u32 subdiv_grid;
static Vert3 subdiv_corner[4];

static void on_subdiv_entry() {
    u32 src = M.cpu.r[4];
    subdiv_grid = M.cpu.r[5];
    subdiv_ok = true;
    for (int i = 0; i < 4; i++) {
        u32 a = src + 4 * i;
        u32 vid = shadow_vid(a, read32(a));
        if (!vid_valid(vid)) { subdiv_ok = false; return; }
        const Vert3 &p = vid_get(vid);
        if (p.kind != 1 || g_vframe - p.frame > 1) { subdiv_ok = false; return; }
        subdiv_corner[i] = p;
    }
}

static void on_subdiv_return() {
    if (!subdiv_ok) return;
    subdiv_ok = false;
    const Vert3 *c = subdiv_corner;
    for (int r = 0; r <= 8; r++)
        for (int k = 0; k <= 8; k++) {
            float u = k / 8.0f, v = r / 8.0f;
            float w0 = (1 - u) * (1 - v), w1 = u * (1 - v), w2 = (1 - u) * v, w3 = u * v;
            float x = w0 * c[0].x + w1 * c[1].x + w2 * c[2].x + w3 * c[3].x;
            float y = w0 * c[0].y + w1 * c[1].y + w2 * c[2].y + w3 * c[3].y;
            float z = w0 * c[0].z + w1 * c[1].z + w2 * c[2].z + w3 * c[3].z;
            u32 a = subdiv_grid + (r * 9 + k) * 16;
            u32 vid = vid_new(x, y, z, 1);
            g_vring[(vid - 1) & (VRING - 1)].frame = c[0].frame;
            pgxp_store(a, read32(a), vid);
        }
}

// Object sprites: 0x8005e41c / 0x8005e7cc project the object's position (RotTransPers into 0x80098bbc),
// store the anchor on screen at gp+2400 (x) / gp+2404 (y, minus the look up/down shift), and the sprite's
// four corners are then built around it with the view roll (0x8005de98..) and handed to 0x8006dd08 in a0.
// Tag the corners as derived from the object's projected point: the scene redraws the sprite as a plane at
// that depth.
constexpr u32 PC_OBJ_ANCHOR[2] = {0x8005e440, 0x8005e7f0};  // anchor just stored
constexpr u32 PC_SPRITE_EMIT = 0x8006dd08;
constexpr u32 OBJ_SXY = 0x80098bbc;
static u32 obj_vid;  // projected point of the object whose sprite comes next (0 = none pending)

static void on_obj_anchor() { obj_vid = shadow_vid(OBJ_SXY, read32(OBJ_SXY)); }

static void on_sprite_emit() {
    u32 vid = obj_vid;
    obj_vid = 0;  // one sprite per projected object; anything else emitted here stays untracked
    if (!vid_valid(vid)) return;
    vid = (vid & ~VID_DERIVED) | VID_DERIVED;
    u32 corners = M.cpu.r[4];
    for (int i = 0; i < 4; i++) {
        u32 a = corners + 4 * i;
        u32 w = read32(a);
        pgxp_store(a, w, vid);
        // the emitter copies x and y separately: tag the halves too
        if (HalfShadow *h = half_shadow_at(a)) *h = {(u16)w, vid};
        if (HalfShadow *h = half_shadow_at(a + 2)) *h = {(u16)(w >> 16), vid};
    }
}

// View: 0x8005d2e8 is the 3D renderer, called once per drawn frame by 0x8005ed20 with the camera in its
// arguments: a0/a1 position, a2 heading (0..2047 per turn, growing to the right), stack +16 pitch, +20 roll (the
// carpet banking in turns). Ground and objects are projected with a heading-only matrix (0x800c1198): the pitch
// is a vertical shear of the picture, shift = -pitch * (half word at 0x80098ac0) / 256 pixels (gp+1572), which
// the capture removes - so the captured world is always level, and looking up or down only changes which band of
// it the game draws. Only the drawn view comes from these arguments: the carpet's own heading, pitch and the
// game logic are untouched. VR adds the head's yaw, shears the picture to the head's pitch, levels the roll.
constexpr u32 PC_RENDER = 0x8005d2e8;
constexpr u32 SHEAR_SCALE = 0x80098ac0;  // pixels of shear per 256 units of pitch (320)
bool g_view_log = false;
static bool view_on = false, view_level = true;
static s32 view_add_yaw = 0;  // game heading units
static float view_pitch_rad = 0;
static float view_yaw_units = 0;  // head yaw relative to the carpet, game units (not rounded)
u64 g_render_count = 0;
static s32 game_yaw = 0, game_pitch = 0;  // the carpet's own view, before VR changes it

static float shear_per_unit() {
    u16 k = read16(SHEAR_SCALE);
    return (k ? k : 320) / 256.0f;
}

// pitch argument that shears the picture so that its centre looks 'pitch_up' radians up, for projection H
static s32 pitch_arg_for(float pitch_up, float h) {
    float t = tanf(std::max(-1.4f, std::min(1.4f, pitch_up)));
    s32 p = (s32)lroundf(-h * t / shear_per_unit());
    return std::max(-PITCH_LIMIT, std::min(PITCH_LIMIT, p));
}

// The landscape: 256 x 256 cells (index y * 256 + x, the world wraps), one byte per cell in each map. The renderer
// only draws the cells within ~20 cells of the camera (fogged beyond 14); the VR layer draws the rest from these.
constexpr u32 MAP_HEIGHT = 0x800c326c;  // ground height, units of 32
constexpr u32 MAP_TEX = 0x800d3270;     // ground texture: 16x16 tile (id & 15, id >> 4) in page 0x15
constexpr u32 MAP_FLAGS = 0x800e4fb8;   // bit 3 water (waves); bits 4..6 texture orientation
constexpr u32 MAP_SHADE = 0x800f4fb8;   // brightness
constexpr u32 CLUT_TABLE_PTR = 0x80098ba4;  // -> per texture id: CLUT x = 384 + (b & 3) * 64, y = 256 + (b >> 2)
constexpr u16 GROUND_TPAGE = 0x15;          // 4-bit, x 320, y 256
constexpr u32 WAVE_TABLE = 0x8007cc1c;      // 2048 words: sine, << 8
constexpr int MAP_BYTES = 4 * 65536 + 256 + 2048 * 4;

static void record_world(u32 sp) {
    if (!g_capture) return;
    s32 *cam = g_game_cam_pending;
    cam[0] = (s32)(M.cpu.r[4] & 0xffff);  // camera x, z (cell = high byte)
    cam[1] = (s32)(M.cpu.r[5] & 0xffff);
    cam[2] = (s32)(M.cpu.r[6] & 0x7ff);   // heading as drawn (VR yaw included)
    cam[3] = (s32)M.cpu.r[7];             // camera height
    std::vector<u8> &data = g_game_data_pending;
    data.resize(MAP_BYTES);
    const u32 maps[4] = {MAP_HEIGHT, MAP_TEX, MAP_FLAGS, MAP_SHADE};
    for (int i = 0; i < 4; i++) memcpy(data.data() + i * 65536, M.ram + (maps[i] & 0x1fffff), 65536);
    u32 ct = read32(CLUT_TABLE_PTR);
    for (int i = 0; i < 256; i++) data[4 * 65536 + i] = read8(ct + i);
    memcpy(data.data() + 4 * 65536 + 256, M.ram + (WAVE_TABLE & 0x1fffff), 2048 * 4);
    // water phase (0x8005d80c): word 10172 of the current player's block, block = *(0x80098a60) + index * 2020
    u32 base = read32(0x80098a60);
    cam[4] = (s32)read32(base + (s16)read16(base + 8) * 2020 + 10172);
    g_game_cam_pending_valid = true;
    // the look up/down shift this frame gets (0x8005d3dc: gp+1572 = pitch * half word 0x80098ac0 >> 8, subtracted
    // from every projected y)
    s32 pitch = (s32)read32(sp + 16);
    g_game_yshift_pending = -((pitch * (s32)read16(SHEAR_SCALE)) >> 8);
    g_game_yshift_pending_valid = true;
    (void)sp;
}

// ---- far landscape
// The game draws the ground only within ~20 cells (35 m) of the camera, fogged from ~14 cells. In VR the rest of
// the map is drawn from the same data the game uses, the way it draws a cell: texture id -> 16x16 tile of page 0x15
// with its CLUT, orientation (flip x / flip z / swap) from the flags, brightness from the shade map, height * 32.
// World to the game's camera space (found by matching the captured ground): d = cell * 256 - camera (wrapped),
// X = c * dx + s * dz, Z = s * dx - c * dz (a mirror: the map's z grows towards the viewer), Y = height - h * 32.
// Cells the game drew unfogged keep its primitives; fogged ones are replaced, so the view reads clear to the horizon.
static int g_far_radius = 64;   // cells (~112 m, just past the end of the haze at 100 m)
static int g_far_fine = 40;     // full detail inside this radius, 2x2 cells per quad beyond

static void far_terrain(const CapFrame &fr, std::vector<uint8_t> &hide, std::vector<scene::ExtraPrim> &extra) {
    if (!fr.game_cam_valid || (int)fr.game_data.size() < MAP_BYTES || g_far_radius <= 0) return;
    const u8 *H = fr.game_data.data(), *T = H + 65536, *F = H + 2 * 65536, *S = H + 3 * 65536, *CT = H + 4 * 65536;
    const s32 *WAVE = (const s32 *)(CT + 256);
    const s32 phase = fr.game_cam[4] << 6;
    const s32 cx = fr.game_cam[0], cz = fr.game_cam[1], ch = fr.game_cam[3];
    const float a = fr.game_cam[2] * (6.2831853f / 2048.0f), c = cosf(a), s = sinf(a);
    // the game's fogged ground is dropped (redrawn here unfogged); its clear ground stays and is drawn over this layer
    for (size_t i = 0; i < fr.prims.size(); i++) {
        const CapPrim &p = fr.prims[i];
        if (!p.textured || (p.tpage & 0x1ff) != GROUND_TPAGE || p.nv != 4) continue;
        int umin = 255, vmin = 255;
        for (int j = 0; j < 4; j++) { umin = std::min<int>(umin, p.v[j].u); vmin = std::min<int>(vmin, p.v[j].v); }
        int tex = (vmin & 0xf0) | (umin >> 4);
        if (((p.clut >> 6) & 0x1ff) != 256 + (CT[tex] >> 2)) hide[i] = 1;  // fog level > 0
    }
    const int ccx = cx >> 8, ccz = cz >> 8;
    // water cells bob like the game's: y += (sin(x * 128 + phase) >> 8) * (sin(z * 128 + phase) >> 8) >> 10
    auto wave = [&](int gx, int gz) {
        if (!(F[gz * 256 + gx] & 8)) return 0;
        s32 a = WAVE[(gx * 128 + phase) & 0x7ff] >> 8, b = WAVE[(gz * 128 + phase) & 0x7ff] >> 8;
        return (a * b) >> 10;
    };
    auto add_quad = [&](int x0, int z0, int step, int sink) {
        int ix = x0 & 255, iz = z0 & 255;
        int tex = T[iz * 256 + ix], fl = (F[iz * 256 + ix] >> 4) & 7;
        scene::ExtraPrim e = {};
        CapPrim &p = e.p;
        p.kind = CapPrim::QUAD;
        p.nv = 4;
        p.textured = p.gouraud = true;
        p.tpage = GROUND_TPAGE;
        u8 cb = CT[tex];
        p.clut = (u16)(((384 + (cb & 3) * 64) >> 4) | ((256 + (cb >> 2)) << 6));
        for (int j = 0; j < 4; j++) {
            int lx = j & 1, lz = j >> 1;  // corner order: (x0,z0) (x1,z0) (x0,z1) (x1,z1)
            int gx = (x0 + lx * step) & 255, gz = (z0 + lz * step) & 255;
            int cell = gz * 256 + gx;
            // texture orientation: bit 0 flips x, bit 1 flips z, bit 2 swaps them
            int tu = (fl & 1) ? 1 - lx : lx, tv = (fl & 2) ? 1 - lz : lz;
            if (fl & 4) std::swap(tu, tv);
            p.v[j].u = (u8)((tex & 15) * 16 + tu * 15);
            p.v[j].v = (u8)((tex & 0xf0) + tv * 15);
            int col = std::max(0, std::min(255, 64 + 4 * (47 - (int)S[cell])));
            p.v[j].r = p.v[j].g = p.v[j].b = (u8)col;
            // camera-relative position, wrapped around the 256-cell world
            float dx = (float)(s16)(u16)((x0 + lx * step) * 256 - cx);
            float dz = (float)(s16)(u16)((z0 + lz * step) * 256 - cz);
            e.pos[j][0] = c * dx + s * dz;
            e.pos[j][1] = (float)(ch - H[cell] * 32 + wave(gx, gz) + sink);
            e.pos[j][2] = s * dx - c * dz;
        }
        extra.push_back(e);
    };
    const int R = g_far_radius, R2 = R * R, F2 = g_far_fine * g_far_fine;
    // 2x2 blocks on even cells: full detail near the camera, one quad per block further out. The whole map is laid
    // a little under the game's own ground (which wins where both exist, and has no gaps showing through); the
    // detail rings overlap by one block and the coarse one sits lower, so their seam has no cracks either.
    const int bx0 = (ccx - R) & ~1, bz0 = (ccz - R) & ~1, FO2 = (g_far_fine + 3) * (g_far_fine + 3);
    for (int z0 = bz0; z0 < ccz + R; z0 += 2)
        for (int x0 = bx0; x0 < ccx + R; x0 += 2) {
            int dx = x0 + 1 - ccx, dz = z0 + 1 - ccz, d2 = dx * dx + dz * dz;
            if (d2 > R2) continue;
            if (d2 >= F2) add_quad(x0, z0, 2, 24);
            if (d2 < FO2)
                for (int j = 0; j < 4; j++) add_quad(x0 + (j & 1), z0 + (j >> 1), 1, 8);
        }
}

// ---- far objects
// Objects are drawn cell by cell from the renderer's 21 x 40 ground grid (0x8005e1c8, a0 = grid entry: +36 the
// cell's first object, +42 a flag that must be 0), so nothing beyond ~20 cells exists on screen. After the grid
// (0x8005dcc0) the VR layer calls that same routine for the cells further out, with the cull radius (gp+1592)
// widened; the game projects, animates and emits them as usual and the capture places them in 3D. The renderer's
// own fog (gp+1604/1608: objects and ground fade to the fog CLUTs from 15 cells) is switched off for the frame;
// the VR haze covers the distance instead. Sprites further than the ordering table reaches (0x8006dfc8: slot =
// 800 - depth) are kept in its last slot.
constexpr u32 PC_FOG_SET = 0x8005d710;    // right after the renderer stored its cull / fog distances
constexpr u32 PC_OBJ_CELL = 0x8005e1c8;   // draw the objects of one grid cell
constexpr u32 PC_GRID_DONE = 0x8005dcc0;  // all grid cells drawn
constexpr u32 PC_SPRITE_OT = 0x8006dfc8;  // s4 = sprite depth, slot = 0x320 - s4
constexpr u32 MAP_OBJECTS = 0x800a0114;   // u16 per cell: first object (0 = none)
static int g_far_objects = 57;            // cells (~100 m)
// View distance (VR options): 0 = the game's own (its fog from ~14 cells, nothing past ~20), 1 = the VR far view
// (terrain to 64 cells, objects to 57); in between the VR distances shrink towards the game's.
void set_view_distance(float t) {
    t = std::max(0.0f, std::min(1.0f, t));
    if (t <= 0.001f) { g_far_radius = 0; g_far_objects = 0; return; }
    g_far_radius = (int)lroundf(20 + 44 * t);
    g_far_objects = (int)lroundf(20 + 37 * t);
}
static bool far_pass = false;
static u8 obj_done[1024];                 // object chains the game drew this frame (by first object index)

static void on_fog_set() {
    if (!g_capture || g_far_objects <= 0) return;
    u32 gp = M.cpu.r[28];
    write32(gp + 1604, 0x7fffffff);
    write32(gp + 1608, 0x7fffffff);
    memset(obj_done, 0, sizeof obj_done);
}

static void on_obj_cell() {
    if (far_pass) return;
    u16 head = read16(M.cpu.r[4] + 36);
    if (head < sizeof obj_done) obj_done[head] = 1;
}

static void on_sprite_ot() {
    if ((s32)M.cpu.r[20] > 0x31f) M.cpu.r[20] = 0x31f;
}
// The other emitters compute the same slot (a0 = 0x320 - depth) and then store into the ordering table at
// 0x8009e7c8: for far objects (deeper than the game ever drew) the slot went negative and the link was written
// BEFORE the table, over the sound voice table at 0x8009e698 (voices then looked taken for good and the sound
// effects died out). The slot is kept inside the table, right before it is scaled by 4.
constexpr u32 PC_OT_SLOT[] = {0x8006ce1c, 0x8006d260, 0x8006dc70, 0x8006e0d8};
static void on_ot_slot() {
    s32 slot = (s32)M.cpu.r[4];
    if (slot < 1) M.cpu.r[4] = 1;
    else if (slot > 0x320) M.cpu.r[4] = 0x320;
}

// Mana balls (things of class 10 / 39) show their owner's colour by their sprite (+86), which 0x8002ddec sets from
// the owner (+160) and the amount (+156). The game only runs it for balls near the player (it never showed the far
// ones), so a ball taken by an enemy far away kept its old colour in VR until the player came near. Before the far
// objects are drawn, the same routine is run for every mana ball (it only changes the sprite when it differs).
constexpr u32 PC_MANA_LOOK = 0x8002ddec;
static void refresh_mana_looks(u32 sp_below) {
    u32 base = read32(0x80098a60);  // the game's block (things at +26408, 184 bytes each)
    if ((base >> 24) != 0x80) return;
    u32 T = base + 26408;
    u32 saved_sp = M.cpu.r[29];
    M.cpu.r[29] = sp_below;  // below the renderer's frame
    for (int i = 0; i < 1000; i++) {
        u32 t = T + i * 184;
        if (read8(t + 64) != 10 || read8(t + 65) != 39) continue;
        cpu_call(PC_MANA_LOOK, t, 0, true);
    }
    M.cpu.r[29] = saved_sp;
}

// Enemy activation: groups of creatures (the soldiers' armies...) only wake up while the player is within 24 cells
// of them: 0x8004ca08 compares the squared distance with 0x023fffff ((24 * 256)^2 - 1) and then keeps the group's
// +58 above zero; asleep (+71 = 1, after +26 runs out) they stand still. The game showed ~20 cells, so they were
// awake whenever seen; with the wider VR view they could be seen asleep far away. Option (VR menu): wake them
// within the far view instead (a harder game: armies come from further away).
constexpr u32 PC_WAKE_CMP = 0x8004ca18;  // slt v1, v1, v0: v1 = the squared waking distance
static bool g_wide_activation = false;
void set_wide_activation(bool on) { g_wide_activation = on; }
bool wide_activation() { return g_wide_activation; }
static void on_wake_cmp() {
    if (!g_wide_activation) return;
    // only creatures (class 5): the same check runs for the camps that spawn the armies (class 9), which must
    // not be woken early (the army then never appears)
    static const bool dbg = getenv("MCVR_WAKE_LOG") != nullptr;
    if (dbg) logf("wake check: thing %08x class %d/%d dist2 %u", M.cpu.r[16], read8(M.cpu.r[16] + 64), read8(M.cpu.r[16] + 65), M.cpu.r[2]);
    // only the armies (class 5, leaders 2 / soldiers 9): the same check runs for every group, and waking the
    // others early (other creatures, the camps the armies come from) changed the level: the army never appeared
    u8 cls = read8(M.cpu.r[16] + 64), sub = read8(M.cpu.r[16] + 65);
    if (cls != 5 || (sub != 2 && sub != 9)) return;
    static const int test_r = getenv("MCVR_WIDE_R") ? atoi(getenv("MCVR_WIDE_R")) : 0;
    u32 r = (u32)(test_r ? test_r : std::max(24, g_far_objects)) * 256;
    M.cpu.r[3] = r * r - 1;
}

static void on_grid_done() {
    static const bool mana_fix = !getenv("MCVR_NO_MANAFIX"), mana_test = getenv("MCVR_MANAFIX_TEST") != nullptr;
    if (mana_fix && ((g_capture && g_far_objects > 0) || mana_test)) refresh_mana_looks(M.cpu.r[29] - 0x100);
    if (!g_capture || g_far_objects <= 0) return;
    u32 gp = M.cpu.r[28], sp = M.cpu.r[29];
    u32 cull = read32(gp + 1592);
    u32 r = (u32)g_far_objects * 256;
    write32(gp + 1592, r * r);
    const int ccx = (u16)read16(gp + 1612) >> 8, ccz = (u16)read16(gp + 1616) >> 8;
    const u32 entry = sp - 0x80;  // below the renderer's frame, above the called routine's
    far_pass = true;
    const int R = g_far_objects;
    for (int dz = -R; dz <= R; dz++)
        for (int dx = -R; dx <= R; dx++) {
            if (dx * dx + dz * dz > R * R) continue;
            int cell = ((ccz + dz) & 255) * 256 + ((ccx + dx) & 255);
            u16 head = read16(MAP_OBJECTS + cell * 2);
            if (!head || (head < sizeof obj_done && obj_done[head])) continue;
            for (int i = 0; i < 44; i += 4) write32(entry + i, 0);
            write16(entry + 36, head);
            cpu_call(PC_OBJ_CELL, entry, 0, true);
        }
    far_pass = false;
    write32(gp + 1592, cull);
    if (g_view_log) {
        int n = 0, done = 0;
        for (int i = 0; i < 65536; i++) n += read16(MAP_OBJECTS + i * 2) != 0;
        for (u8 d : obj_done) done += d;
        logf("far objects: cells with objects %d, drawn by the game %d, cam cell %d,%d (%d %d)", n, done, ccx, ccz, read16(gp + 1612), read16(gp + 1616));
    }
}

// ---- spells aimed by hand
// Things live at *(0x80098a60) + 26408, 184 bytes each; the player's is the half word at block + 10164 (block =
// base + index * 2020, index = half word at base + 8). Things are updated by 0x8004286c..: per class (byte +64) and
// state (bytes +64 / +70) a routine from the table at 0x80077ce0 is called (jalr at 0x800428ec, a0 = s0 = thing). The player's
// spells are things of class 12 (byte +64; the byte after it is the spell) whose half word +42 is their caster; when one is launched (e.g. the fireball,
// 0x8004da48) the projectile takes the caster's heading (+30, 0..2047, growing to the right) and pitch (+32,
// negative = up). While such a spell is updated the VR layer lends the caster the aiming hand's direction, and puts
// the carpet's own back right after: flight is untouched, spells go where the hand points.
constexpr u32 PC_THING_CALL = 0x800428ec, PC_THING_RET = 0x800428f4;
constexpr u32 GAME_BASE_PTR = 0x80098a60;
static bool aim_on = false;
static float aim_yaw_rel = 0, aim_pitch_up = 0;
static u32 aim_thing = 0;
static u16 aim_saved[2];
static bool aim_lent = false;
u64 g_spell_aims = 0;

static u32 player_thing(u32 &base) {
    base = read32(GAME_BASE_PTR);
    if ((base & 0x1fffff) == 0 || (base >> 24) != 0x80) return 0;
    s16 idx = (s16)read16(base + 8);
    if (idx < 0 || idx > 7) return 0;
    u16 t = read16(base + idx * 2020 + 10164);
    if (t >= 1000) return 0;
    return base + 26408 + t * 184;
}

u32 player_addr() { u32 b; return player_thing(b); }

static void on_thing_call() {
    aim_lent = false;
    if (!aim_on) return;
    u32 thing = M.cpu.r[16], base;
    if (read8(thing + 64) != 12) return;  // not a spell (class byte +64: 12 spell, 3 carpet, 9 effect...)
    u32 player = player_thing(base);
    if (!player || read16(thing + 42) != (player - base - 26408) / 184) return;
    aim_thing = player;
    aim_saved[0] = read16(player + 30);
    aim_saved[1] = read16(player + 32);
    const float k = 2048.0f / 6.2831853f;
    s32 yaw = (s32)lroundf(game_yaw + aim_yaw_rel * k) & 0x7ff;  // the heading the carpet is drawn with
    s32 pitch = (s32)lroundf(-std::max(-1.3f, std::min(1.3f, aim_pitch_up)) * k) & 0x7ff;
    write16(player + 30, (u16)yaw);
    write16(player + 32, (u16)pitch);
    aim_lent = true;
}

static void on_thing_ret() {
    if (!aim_lent) return;
    aim_lent = false;
    write16(aim_thing + 30, aim_saved[0]);
    write16(aim_thing + 32, aim_saved[1]);
    g_spell_aims++;
}

// ---- spell selection
// The spell bar (L1 held) shows 24 cells, 12 per row, 24 x 16 pixels from (16, 208); cell i shows spell
// order[i] (bytes at 0x8007b384, read by the bar's drawing code 0x80027440). The player's record
// (*(player + 180)) lists the spells owned: +548 words = spell things in the order they were found, +692 half words
// = the thing of each spell id (0 = not owned). The two hands cast the owned spell at list index +908 (half word:
// square, the left side) and +910 (circle, the right side) (0x80046960..: their casts are offset 512 to the left
// / right). The bar's cursor is the byte at 0x800982e0.
constexpr u32 SPELL_ORDER = 0x8007b384, SPELL_CURSOR = 0x800982e0;
bool spell_cell_owned(int cell) {
    u32 base, player = player_thing(base);
    if (!player || cell < 0 || cell >= 24) return false;
    u32 rec = read32(player + 180);
    if ((rec >> 24) != 0x80) return false;
    int id = read8(SPELL_ORDER + cell);
    return id < 24 && read16(rec + 692 + id * 2) != 0;
}
bool spell_assign(int cell, int hand) {
    u32 base, player = player_thing(base);
    if (!player || !spell_cell_owned(cell)) return false;
    u32 rec = read32(player + 180);
    u16 thing = read16(rec + 692 + read8(SPELL_ORDER + cell) * 2);
    for (int j = 0; j < 24; j++)
        if (read32(rec + 548 + j * 4) == thing) {
            write16(rec + (hand ? 910 : 908), (u16)j);
            return true;
        }
    return false;
}
// The bar is shown while the byte at block + 11254 is 2 (0x800273e8; block = base + index * 2020); L1 toggles it.
bool spell_bar_open() {
    u32 base = read32(GAME_BASE_PTR);
    if ((base >> 24) != 0x80) return false;
    return read8(base + (s16)read16(base + 8) * 2020 + 11254) == 2;
}
void spell_hover(int cell) {
    if (cell >= 0 && cell < 24) write8(SPELL_CURSOR, (u8)cell);
}

void set_spell_aim(bool on, float yaw_right, float pitch_up) {
    aim_on = on;
    aim_yaw_rel = yaw_right;
    aim_pitch_up = pitch_up;
}

// Spells start from the hand: a new projectile is placed by 0x8004d154 (a0 = caster, a1 = projectile, a3 = caster
// position): it copies the caster's position into a vector at sp+16, shifts it 256 units to the left or right
// (caster flags 0x100 / 0x200: the two spell hands) and moves the projectile (and its linked parts) there; the
// caller then raises it by the caster's half word +84. For the player's projectiles that vector is replaced, just
// before it is used (0x8004d1f0, 0x8004d2d0, 0x8004d31c), by the VR hand's position in the world.
constexpr u32 PC_LAUNCH = 0x8004d154;
constexpr u32 PC_LAUNCH_PLACE[3] = {0x8004d1f0, 0x8004d2d0, 0x8004d31c};
static bool origin_on = false;
static float origin_off[3];  // metres from the game camera: world x, world z, up
static s32 cam_world[3];     // last drawn camera: x, z, height
static u32 launch_caster = 0;
u64 g_hand_launches = 0;

unsigned long long hand_launches() { return g_hand_launches; }
void camera_world(float &x, float &z, float &h) { x = (float)cam_world[0]; z = (float)cam_world[1]; h = (float)cam_world[2]; }

void set_spell_origin(bool on, float dx_m, float dz_m, float up_m) {
    origin_on = on;
    origin_off[0] = dx_m;
    origin_off[1] = dz_m;
    origin_off[2] = up_m;
}

static u32 launch_projectile = 0;
static void on_launch() {
    launch_caster = M.cpu.r[4];
    launch_projectile = M.cpu.r[5];
}

// The game moves a fireball ~384 units (2.6 m) per logic step and draws a frame every few steps, so the first
// time it is seen it is already metres past the hand. The first drawn frame after a launch therefore shows it
// back just in front of the hand (it then flies on from there: one step late, ~70 ms).
struct Launched {
    u32 thing;
    s16 spawn[3];  // where it was placed (x, z, y as stored)
    s16 hand[3];   // where it is shown first
    int age;
};
static Launched launched[8];
static int n_launched = 0;


static void on_launch_place() {
    if (!origin_on || !launch_caster) return;
    u32 base, player = player_thing(base);
    if (launch_caster != player) return;
    const float k = scene::UNITS_PER_METER;
    u32 v = M.cpu.r[29] + 16;
    write16(v, (u16)(cam_world[0] + (s32)lroundf(origin_off[0] * k)));
    write16(v + 2, (u16)(cam_world[1] + (s32)lroundf(origin_off[1] * k)));
    s32 y = cam_world[2] + (s32)lroundf(origin_off[2] * k) - (s16)read16(player + 84);
    write16(v + 4, (u16)y);
    g_hand_launches++;
    // remember it: first seen next to the hand, a quarter metre along the aim
    if (n_launched < 8 && launch_projectile) {
        const float kk = 2048.0f / 6.2831853f;
        float th = (game_yaw + aim_yaw_rel * kk) * (6.2831853f / 2048.0f), ph = aim_pitch_up;
        float d = 0.25f * k;
        for (int i = 0; i < n_launched; i++)
            if (launched[i].thing == launch_projectile) n_launched = i;  // placed again: replace the entry
        Launched &L = launched[n_launched++];
        L.thing = launch_projectile;
        L.age = 0;
        L.spawn[0] = (s16)read16(v); L.spawn[1] = (s16)read16(v + 2); L.spawn[2] = (s16)y;
        L.hand[0] = (s16)(L.spawn[0] + lroundf(sinf(th) * cosf(ph) * d));
        L.hand[1] = (s16)(L.spawn[1] - lroundf(cosf(th) * cosf(ph) * d));
        L.hand[2] = (s16)(cam_world[2] + (s32)lroundf(origin_off[2] * k) + lroundf(sinf(ph) * d));
    }
}

constexpr u32 PC_MOVE_THING = 0x80042c40;  // (thing, vector x,z,y): moves it, keeping the map's object lists right
static void show_launched_at_hand() {
    if (!n_launched) return;
    u32 vec = M.cpu.r[29] - 0x20;  // below the caller's frame (the call runs further down)
    int keep = 0;
    for (int i = 0; i < n_launched; i++) {
        Launched L = launched[i];
        s16 x = (s16)read16(L.thing + 72), z = (s16)read16(L.thing + 74);
        if (x == L.spawn[0] && z == L.spawn[1]) {  // not moved yet: still at the hand, look again next frame
            if (++L.age < 6) launched[keep++] = L;
            continue;
        }
        write16(vec, (u16)L.hand[0]);
        write16(vec + 2, (u16)L.hand[1]);
        write16(vec + 4, (u16)L.hand[2]);
        cpu_call(PC_MOVE_THING, L.thing, vec, true);
    }
    n_launched = keep;
}

// Flight ceiling: the player's movement (0x80044d94..) keeps the carpet within (half word +10 of the thing's type
// record, *(thing + 176)) units of the ground below: past it the climb is cancelled and a still carpet sinks back.
// The player's record (0x8007a8b4 on the first level) has 1024 (~7 m); raised at the player's request.
// The same half word is every creature's own ceiling over the ground (0x80043134 pushes them down past it): the
// flying ones (1280..1792, the enemy wizards 768) could always reach a player kept below 1024, but not one up to
// 3072, so bees and the like stayed underneath. They are raised by as much as the player's ceiling is (creature
// records 0x8007a954 + sub * 32; ground creatures, 256 or less, stay as they are).
static int g_ceiling = 3072;  // ~21 m (MCVR_CEILING / VR options; 1024 = the game's own, ~7 m)
constexpr u32 TYPE_PLAYER = 0x8007a8b4, TYPE_WIZARD = 0x8007a8d4, TYPE_CREATURES = 0x8007a954;
static void raise_ceiling() {
    int ceiling = g_ceiling > 0 ? g_ceiling : 1024;
    u32 base, player = player_thing(base);
    if (player) {
        u32 type = read32(player + 176);
        if ((type >> 24) == 0x80) {
            s16 cur = (s16)read16(type + 10);
            static s16 written = 0;
            if ((cur == 1024 || cur == written) && cur != ceiling) write16(type + 10, (u16)ceiling), written = (s16)ceiling;
        }
    }
    // enemies: originals remembered the first time, then kept at original + the player's extra height
    static s16 orig[19];
    static bool have_orig = false;
    u32 rec[19];
    rec[0] = TYPE_WIZARD;
    for (int i = 0; i < 18; i++) rec[i + 1] = TYPE_CREATURES + i * 32;
    if (!have_orig) {
        for (int i = 0; i < 19; i++) orig[i] = (s16)read16(rec[i] + 10);
        have_orig = true;
    }
    static const bool no_enemy_raise = getenv("MCVR_NO_ENEMY_RAISE") != nullptr;  // (tests: the game's own)
    for (int i = 0; i < 19; i++) {
        if (orig[i] < 512 || no_enemy_raise) continue;  // walks on the ground
        s16 want = (s16)std::min(32000, orig[i] + std::max(0, ceiling - 1024));
        if ((s16)read16(rec[i] + 10) != want) write16(rec[i] + 10, (u16)want);
    }
}
void set_ceiling(int units) { g_ceiling = units; }
int ceiling() { return g_ceiling > 0 ? g_ceiling : 1024; }

// Vertical flight: the player's height is the half word at +76 (x +72, z +74; height grows upwards, the ground is
// MAP_HEIGHT * 32). Moving it directly lets the carpet rise or sink straight up / down (the game's own climb follows
// the nose, at most ~37 degrees). Kept between just above the ground and the ceiling, like the game's movement does.
static s32 fly_y, fly_ground, fly_top;
static float fly_vy;
void climb(float units) {
    static float acc = 0;
    u32 base, p = player_thing(base);
    if (!p || units == 0) { acc = 0; return; }
    acc += units;
    int d = (int)acc;
    acc -= (float)d;
    if (!d) return;
    s32 y = (s16)read16(p + 76);
    int gx = (u16)read16(p + 72) >> 8, gz = (u16)read16(p + 74) >> 8, g = 0;
    for (int j = 0; j < 4; j++)
        g = std::max<int>(g, read8(MAP_HEIGHT + (((gz + (j >> 1)) & 255) * 256 + ((gx + (j & 1)) & 255))) * 32);
    int top = g + (g_ceiling > 0 ? g_ceiling : 1024), bottom = g + 64;
    fly_y = y; fly_ground = g; fly_top = top;
    if (d > 0) y = std::min(y + d, std::max(y, top));
    else y = std::max(y + d, std::min(y, bottom));
    write16(p + 76, (u16)y);
}

// Flight split between forward and vertical (left hand tilt): 'up' = sine of the tilt (-1 straight down .. 1 straight
// up), 'push' = how far the stick is pushed forward (0..1). The carpet's speed is the half word +140 (rising to the
// maximum +142 = 80 while forward is held; it keeps its value when released, back brakes) : it is capped to
// cos(tilt) of the maximum, and the rest goes straight up / down (eased in and out like the carpet's own
// acceleration). Returns whether forward may be held this frame (it would push the speed past the cap). Once per
// emulated frame.
static float g_lift = 0;
void set_lift(float v) { g_lift = std::max(-1.0f, std::min(1.0f, v)); }

// The carpet's speed (+140: -80..80 in steps of 16; forward adds a step per game logic frame while held, back takes
// one, released it stays) and its maximum (+142, 80).
int player_speed() {
    u32 base, p = player_thing(base);
    return p ? (s16)read16(p + 140) : 0;
}
int player_max_speed() {
    u32 base, p = player_thing(base);
    s16 m = p ? (s16)read16(p + 142) : 0;
    return m > 0 ? m : 80;
}

// The stick sets the carpet's speed as the PS1's forward / back keys do, in the game's own steps: how far it is
// tilted picks one of the 5 speeds forward (or back), centred = stop. Forward / back is held until the carpet is
// there (one step per game logic frame), then released (the game keeps a speed by itself).
unsigned short speed_keys(float along) {
    static int level = 0;
    float a = fabsf(along);
    // 5 levels past a 15% dead zone, with a little hysteresis between them
    float pos = a < 0.15f ? 0.0f : (a - 0.15f) / 0.85f * 5.0f;
    int want = (int)ceilf(std::min(5.0f, pos));
    if (want != std::abs(level) && (want > std::abs(level) ? pos > std::abs(level) + 0.15f : pos < std::abs(level) - 0.15f + 1.0f))
        level = want;
    if (a < 0.15f) level = 0;
    int sgn = along < 0 ? -1 : 1;
    int step = std::max(1, player_max_speed() / 5);
    int target = sgn * std::abs(level) * step;
    int sp = player_speed();
    if (sp <= target - step) return PAD_FORWARD;
    if (sp >= target + step) return PAD_BACK;
    return 0;
}

bool fly_split(float up, float push) {
    static float vy = 0;
    u32 base, p = player_thing(base);
    if (!p) { vy = 0; return true; }
    up = std::max(-1.0f, std::min(1.0f, up));
    push = std::max(-1.0f, std::min(1.0f, push));  // back = the exact reverse of forward (down instead of up)
    s16 mx = (s16)read16(p + 142);
    if (mx <= 0) mx = 80;
    float target = up * push * mx * 0.49f + g_lift * mx * 0.4f;  // + straight up / down (right stick)
    vy += (target - vy) * 0.08f;
    if (fabsf(vy) < 0.05f) vy = 0;
    fly_vy = vy;
    climb(vy);
    if (push == 0 || up == 0) return true;
    // the speed (positive forward, negative back) is kept within cos(tilt) of the maximum in the pushed direction
    float cap = mx * sqrtf(std::max(0.0f, 1 - up * up));
    float dir = push > 0 ? 1.0f : -1.0f;
    float sp = dir * (s16)read16(p + 140);  // speed along the pushed direction
    if (sp > cap) {  // slow down towards the cap (like braking, not at once)
        float to = std::max(cap, sp - 6.0f);
        write16(p + 140, (u16)(s16)lroundf(dir * to));
        return false;
    }
    return sp < cap - 8;  // forward / back add 16 at a time: past the cap it is braked back to it
}

// The game's sound voices (0x80070ed4 decides whether one is busy): 12 bytes each from 0x8009e698: +0 byte sound
// (0 = free), +4 word expiry (the counter 0x80098bd8 + 120 when started; -1 = until stopped, loops), +8 priority.
constexpr u32 SND_VOICES = 0x8009e698, SND_CLOCK = 0x80098bd8;
const char *sound_state() {
    static char b[200];
    u32 now = read32(SND_CLOCK);
    int busy = 0, forever = 0;
    char ids[80] = {};
    int k = 0;
    for (int v = 0; v < 24; v++) {
        u32 e = SND_VOICES + v * 12;
        u8 id = read8(e);
        u32 exp = read32(e + 4);
        if (id && now < exp) {
            busy++;
            if (exp == 0xffffffffu) forever++;
            // * = loop (until stopped); ! = expiry further than the 120 ticks the game ever sets (corrupted?)
            if (k < 70) k += snprintf(ids + k, sizeof ids - k, "%d%s ", id, exp == 0xffffffffu ? "*" : exp > now + 121 ? "!" : "");
        }
    }
    snprintf(b, sizeof b, "clock %u busy %d loops %d [%s]", now, busy, forever, ids);
    return b;
}

// Once per emulated frame: a voice entry the game could never have written (expiry beyond now + 120 and not a
// loop) is logged with the whole table and the last writes into it (who wrote it: pc / ra, inside a cpu_call?).
void sound_check() {
    static u32 reported[24];
    u32 now = read32(SND_CLOCK);
    for (int v = 0; v < 24; v++) {
        u32 e = SND_VOICES + v * 12;
        u8 id = read8(e);
        u32 exp = read32(e + 4);
        bool odd = id && exp != 0xffffffffu && exp > now + 121;
        if (!odd) { reported[v] = 0; continue; }
        if (reported[v] == exp) continue;
        reported[v] = exp;
        logf("sound table: voice %d id %d expiry %u > clock %u + 120 (prio %08x)", v, id, exp, now, read32(e + 8));
        for (int w = 0; w < 24; w++) {
            u32 ew = SND_VOICES + w * 12;
            logf("  voice %2d: id %3d expiry %10u prio %08x", w, read8(ew), read32(ew + 4), read32(ew + 8));
        }
        WriteRec recs[64];
        int n = write_ring_get(recs, 64);
        for (int i = 0; i < n; i++)
            logf("  write f %llu pc %08x ra %08x [%08x] <- %08x (%d)%s", (unsigned long long)recs[i].frame, recs[i].pc,
                 recs[i].ra, recs[i].addr, recs[i].value, recs[i].size, recs[i].in_call ? " IN CPU_CALL" : "");
        // the game only ever sets now + 120 (or -1 / 0): such a voice would stay taken for good and, once all of
        // them are, sound effects stop. Free it (MCVR_SOUNDFIX=0: leave it, to study it).
        static const bool fix = !getenv("MCVR_SOUNDFIX") || atoi(getenv("MCVR_SOUNDFIX")) != 0;
        if (fix) {
            write32(e + 4, now);
            reported[v] = 0;
            logf("  voice %d freed", v);
        }
    }
}

const char *fly_state() {
    static char b[160];
    u32 base, p = player_thing(base);
    snprintf(b, sizeof b, "player %s y %d ground %d top %d speed %d vy %.1f", p ? "ok" : "none", fly_y, fly_ground,
             fly_top, p ? (s16)read16(p + 140) : 0, fly_vy);
    return b;
}

static void on_render_entry() {
    u32 sp = M.cpu.r[29];
    raise_ceiling();
    show_launched_at_hand();
    g_render_count++;
    game_yaw = (s32)(M.cpu.r[6] & 0x7ff);
    game_pitch = (s32)read32(sp + 16);
    cam_world[0] = (s32)(M.cpu.r[4] & 0xffff);
    cam_world[1] = (s32)(M.cpu.r[5] & 0xffff);
    cam_world[2] = (s32)M.cpu.r[7];
    if (view_on) {
        // Hysteresis: the game's camera only follows the head once it has moved by more than ~0.5 degrees (yaw) or
        // a few pixels of shear (pitch). The headset shows the true head direction anyway (the captured world is
        // placed with the heading it was drawn with); without this the never perfectly still head makes the game
        // redraw every frame from a slightly different angle, and its whole-pixel sprites shimmer.
        static s32 drawn_yaw = -1, drawn_pitch = 0;
        float want = (float)M.cpu.r[6] + view_yaw_units;
        float d = want - (float)drawn_yaw;
        while (d > 1024) d -= 2048;
        while (d < -1024) d += 2048;
        static const float hyst = getenv("MCVR_NOHYST") ? 0.0f : 2.5f;
        if (drawn_yaw < 0 || fabsf(d) > hyst) drawn_yaw = (s32)lroundf(want) & 0x7ff;
        M.cpu.r[6] = (u32)drawn_yaw;
        float h = (float)(g_gte_h_override ? g_gte_h_override : (u16)M.gte.ctrl[26]);
        s32 pitch = pitch_arg_for(view_pitch_rad, h);
        if (std::abs(pitch - drawn_pitch) > (hyst > 0 ? 2 : 0)) drawn_pitch = pitch;
        write32(sp + 16, (u32)drawn_pitch);
        if (view_level) write32(sp + 20, 0);
    }
    record_world(sp);
    if (g_view_log && g_render_count % 10 == 0)
        logf("render: x %d y %d yaw %d a3 %d pitch %d roll %d s0 %d", (s32)M.cpu.r[4], (s32)M.cpu.r[5], (s32)M.cpu.r[6],
             (s32)M.cpu.r[7], (s32)read32(sp + 16), (s32)read32(sp + 20), (s32)read32(sp + 24));
}

void set_view(float yaw_right, float pitch_up, bool level_roll) {
    const float two_pi = 6.2831853f;
    view_on = true;
    view_level = level_roll;
    view_add_yaw = (s32)lroundf(yaw_right * 2048.0f / two_pi);
    view_yaw_units = yaw_right * 2048.0f / two_pi;
    view_pitch_rad = pitch_up;
    // stamp the frames built from now on with the view actually used (16-bit angle units, like the capture expects);
    // the captured world is level whatever the pitch, so only the yaw matters
    g_cam_inject[0] = view_add_yaw * 32;
    g_cam_inject[1] = 0;
}

void clear_view() {
    view_on = false;
    g_cam_inject[0] = g_cam_inject[1] = 0;
}

u64 render_count() { return g_render_count; }

float game_pitch_up() {
    // the game's own picture centre, with its own H (spells and climbing follow it)
    float h = (float)(g_gte_h_game ? g_gte_h_game : 205);
    return atanf(-game_pitch * shear_per_unit() / h);
}
float game_heading() { return game_yaw * 6.2831853f / 2048.0f; }

// Turn the carpet towards a heading 'err' radians to its right (call once per emulated frame). The carpet has
// angular momentum (it keeps turning for a while after the button is released), so the turn rate is fed back:
// it aims at err - rate * lead, which brakes in time instead of swinging past the target.
float g_steer_lead = 22.0f;  // frames of the current turn rate (tuned headless: settles without swinging past)
float g_steer_dead = 0.12f;  // radians (~7 degrees: glancing aside does not turn the carpet)
unsigned short steer_toward(float err) {
    static float prev = 0, rate = 0, acc = 0;
    static bool have = false;
    static bool env = (getenv("MCVR_STEER_LEAD") && (g_steer_lead = (float)atof(getenv("MCVR_STEER_LEAD"))), true);
    (void)env;
    float h = game_heading();
    if (have) {
        float d = h - prev;
        while (d > 3.14159265f) d -= 6.2831853f;
        while (d < -3.14159265f) d += 6.2831853f;
        rate += (d - rate) * 0.5f;
    }
    prev = h;
    have = true;
    float u = err - rate * g_steer_lead;
    float amount = std::min(1.0f, std::fabs(u) / 0.3f);
    if (std::fabs(u) < g_steer_dead) { acc = 0; return 0; }
    acc += amount;  // pulses: a small correction turns gently
    if (acc < 1) return 0;
    acc -= 1;
    return u > 0 ? PAD_TURN_R : PAD_TURN_L;
}

// Pitch the carpet towards 'target' radians (positive = nose up) with look up / down, once per emulated frame.
// Measured: holding a button turns the nose at a steady rate up to about +-37 degrees; nose up stays where it is
// left, nose down drifts back towards level. So the button is held while the pitch is outside a small band
// around the target, with the (lagging) drawn pitch's rate fed forward so it stops in time.
float g_pitch_lead = 3.0f;
unsigned short pitch_toward(float target) {
    static float prev = 0, rate = 0;
    static bool have = false;
    static bool env = (getenv("MCVR_PITCH_LEAD") && (g_pitch_lead = (float)atof(getenv("MCVR_PITCH_LEAD"))), true);
    (void)env;
    float p = game_pitch_up();
    if (have) rate += ((p - prev) - rate) * 0.5f;
    prev = p;
    have = true;
    float u = target - (p + rate * g_pitch_lead);
    if (std::fabs(u) < 0.06f) return 0;
    return u > 0 ? PAD_LOOK_UP : PAD_LOOK_DOWN;
}

void install_capture_hooks() {
    write_ring_watch(SND_VOICES, SND_VOICES + 24 * 12 - 1);
    cpu_add_hook(PC_RENDER, on_render_entry);
    scene::set_world_extra(far_terrain);
    cpu_add_hook(PC_THING_CALL, on_thing_call);
    cpu_add_hook(PC_LAUNCH, on_launch);
    for (u32 pc : PC_LAUNCH_PLACE) cpu_add_hook(pc, on_launch_place);
    cpu_add_hook(PC_THING_RET, on_thing_ret);
    cpu_add_hook(PC_FOG_SET, on_fog_set);
    cpu_add_hook(PC_OBJ_CELL, on_obj_cell);
    cpu_add_hook(PC_GRID_DONE, on_grid_done);
    cpu_add_hook(PC_SPRITE_OT, on_sprite_ot);
    cpu_add_hook(PC_WAKE_CMP, on_wake_cmp);
    if (getenv("MCVR_WIDE_ACT")) g_wide_activation = atoi(getenv("MCVR_WIDE_ACT")) != 0;
    if (!getenv("MCVR_NO_OTFIX")) for (u32 pc : PC_OT_SLOT) cpu_add_hook(pc, on_ot_slot);  // (env: test without)
    if (const char *e = getenv("MCVR_FAR_OBJ")) g_far_objects = atoi(e);
    if (const char *e = getenv("MCVR_CEILING")) g_ceiling = atoi(e);
    if (const char *e = getenv("MCVR_FAR")) g_far_radius = atoi(e);
    cpu_add_hook(PC_OBJ_ANCHOR[0], on_obj_anchor);
    cpu_add_hook(PC_OBJ_ANCHOR[1], on_obj_anchor);
    cpu_add_hook(PC_SPRITE_EMIT, on_sprite_emit);
    scene::set_sprite_mode(scene::SpriteMode::DepthPlane);
    cpu_add_hook(PC_SUBDIV_ENTRY, on_subdiv_entry);
    cpu_add_hook(PC_SUBDIV_RETURN, on_subdiv_return);
    // PAL 320x256 view: the world is projected around (160,128)
    g_world_ofx = 160 << 16;
    g_world_ofy = 128 << 16;
    // The ground goes through libgte RotTransPers (0x80061138) one point at a time; its y is then moved by
    // the look up/down shear, which the capture undoes on its own (promote_shifted_vertices).
    static const uint32_t sky[] = {0x8006fd68, 0x8006fd94};
    scene::set_sky_pcs(sky, 2);
    cpu_add_hook(PC_SKY_PROJECTED, on_sky_projected);
    cpu_add_hook(PC_SKY_MIRRORED, on_sky_mirrored);
}

}  // namespace mc

