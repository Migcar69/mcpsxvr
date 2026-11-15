// Windows frontend: window + D3D11 presentation, XAudio2 sound, keyboard/XInput pad.
// Also supports a headless test mode used during development:
//   mcvr.exe --frames N [--shot file.bmp] [--vram file.bmp] [--input "frame:buttons,..."]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <xaudio2.h>
#include <xinput.h>
#include <mmdeviceapi.h>
#include <functiondiscoverykeys_devpkey.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <array>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "../core/psx.h"
#include "../core/capture.h"
#include "../vr/scene.h"
#include "../vr/mc_game.h"
#include "../vr/vr_hands.h"
namespace vrhands { bool preview_bmp(ID3D11Device *, ID3D11DeviceContext *, const char *, float, float); }

using namespace psx;

namespace psx {
bool cdrom_read_file(const std::string &path, std::vector<u8> &out);
bool hw_take_vblank();
extern u64 g_frame_end;
extern std::map<u32, u32> g_pc_hist;
extern bool g_pc_sample;
extern std::map<u32, u32> g_call_hist;
extern bool g_call_log;
static int g_calls_from = -1, g_calls_to = -1;
// --trace-pc addr[,addr...]: print a0..a3 / ra each time the game executes one of these instructions (first 200)
static void trace_pc_hook() {
    static int n = 0;
    if (++n > 20000) return;
    printf("trace pc %08x: a0 %08x a1 %08x a2 %08x a3 %08x ra %08x\n", M.cpu.pc, M.cpu.r[4], M.cpu.r[5], M.cpu.r[6],
           M.cpu.r[7], M.cpu.r[31]);
}  // --calls from,to: log call targets in that frame range
extern bool g_log_bios;
}

// PsyQ PadRead bit layout (pressed = 1)
enum : u16 {
    PAD_L2 = 1 << 0, PAD_R2 = 1 << 1, PAD_L1 = 1 << 2, PAD_R1 = 1 << 3,
    PAD_TRI = 1 << 4, PAD_CIR = 1 << 5, PAD_X = 1 << 6, PAD_SQR = 1 << 7,
    PAD_SEL = 1 << 8, PAD_START = 1 << 11, PAD_UP = 1 << 12, PAD_RIGHT = 1 << 13, PAD_DOWN = 1 << 14,
    PAD_LEFT = 1 << 15,
};

static std::string exe_dir() {
    char buf[MAX_PATH];
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string s = buf;
    return s.substr(0, s.find_last_of("\\/") + 1);
}

// The disc image: the usual names first, then any .cue in the working folder, the program's folder or the two
// above it (one whose name mentions Magic Carpet preferred), so the image need not be renamed.
static std::string find_cue() {
    const char *cands[] = {"Magic Carpet (Europe) (En,Fr,De,Es,Sv).cue", "game.cue"};
    std::vector<std::string> dirs = {"", exe_dir(), exe_dir() + "..\\", exe_dir() + "..\\..\\"};
    for (auto &d : dirs)
        for (auto c : cands) {
            std::string p = d + c;
            if (GetFileAttributesA(p.c_str()) != INVALID_FILE_ATTRIBUTES) return p;
        }
    for (auto &d : dirs) {
        std::string any, named;
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA((d + "*.cue").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) continue;
        do {
            std::string n = fd.cFileName, low = n;
            for (char &c : low) c = (char)tolower((unsigned char)c);
            if (any.empty()) any = d + n;
            if (named.empty() && low.find("magic") != std::string::npos && low.find("carpet") != std::string::npos) named = d + n;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
        if (!named.empty()) return named;
        if (!any.empty()) return any;
    }
    return "";
}

// Messages for the player (a window); in the test mode without a window they only go to the console and the log.
static bool g_headless = false;
static void tell(const std::string &msg, bool error) {
    logf("%s", msg.c_str());
    if (g_headless) { printf("%s\n", msg.c_str()); return; }
    MessageBoxA(nullptr, msg.c_str(), "Magic Carpet VR", MB_OK | (error ? MB_ICONERROR : MB_ICONWARNING));
}

static bool boot(const std::string &cue) {
    M.ram = new u8[RAM_SIZE]();
    if (cue.empty()) {
        tell("Disc image not found.\n\nPut the .cue and .bin files of Magic Carpet (European release, SLES-00211) "
             "in the program's folder, or start it with --cue path\\to\\disc.cue.", true);
        return false;
    }
    if (!cdrom_open(cue)) {
        tell("Cannot open the disc image:\n" + cue +
             "\n\nA .cue with its .bin files is needed (full 2352-byte sector copies). .iso, .chd and .pbp are not "
             "supported: convert them to .bin/.cue first.", true);
        return false;
    }
    std::vector<u8> sys, exe;
    std::string boot_name = "SLES_002.11";
    if (cdrom_read_file("SYSTEM.CNF", sys)) {
        std::string s(sys.begin(), sys.end());
        size_t p = s.find("cdrom:");
        if (p != std::string::npos) {
            size_t a = s.find_first_not_of("\\", p + 6);
            size_t b = s.find_first_of(";\r\n", a);
            boot_name = s.substr(a, b - a);
        }
    }
    // The mod knows this executable only (every address found in the game's code is of the European disc)
    if (boot_name != "SLES_002.11") {
        tell("This disc is not the supported release of Magic Carpet.\n\nFound: " + boot_name + " (" + cue +
             ")\nNeeded: Magic Carpet, European PAL release (SLES-00211).\n\nOther releases have the game code at "
             "different addresses and the mod cannot work with them.", true);
        return false;
    }
    if (!cdrom_read_file(boot_name, exe) || exe.size() < 0x800) {
        tell("Cannot read the game's executable from the disc (" + boot_name + "): the image is damaged or "
             "incomplete.", true);
        return false;
    }
    {
        u32 h = 2166136261u;  // FNV-1a of the whole executable, as on the known good disc
        for (u8 c : exe) h = (h ^ c) * 16777619u;
        if (h != 0xa1bceec1u || exe.size() != 1163264)
            tell("Warning: the game's executable (" + boot_name + ") differs from the one the mod was made for "
                 "(maybe another revision or a modified disc). The game starts anyway, but VR may not work "
                 "properly.", false);
    }
    u32 pc, gp, taddr, tsize, sp, spoff;
    memcpy(&pc, &exe[0x10], 4);
    memcpy(&gp, &exe[0x14], 4);
    memcpy(&taddr, &exe[0x18], 4);
    memcpy(&tsize, &exe[0x1c], 4);
    memcpy(&sp, &exe[0x30], 4);
    memcpy(&spoff, &exe[0x34], 4);
    memcpy(ram_ptr(taddr), &exe[0x800], std::min<size_t>(tsize, exe.size() - 0x800));
    gpu_init();
    spu_init();
    mdec_init();
    cdrom_init();
    pad_init();
    bios_init();
    hw_init();
    cpu_reset(pc, gp, sp ? sp + spoff : 0x801ffff0);
    logf("boot %s pc=%08x", boot_name.c_str(), pc);
    return true;
}

// ------------------------------------------------------------------ image output
static void display_to_rgba(std::vector<u32> &px, int &w, int &h) {
    DisplayInfo d = gpu_display();
    w = d.w;
    h = d.h;
    px.assign((size_t)w * h, 0xff000000);
    if (!d.enabled) return;
    const u16 *vr = gpu_vram();
    for (int y = 0; y < h; y++) {
        int vy = (d.y + y) & 511;
        if (d.rgb24) {
            const u8 *row = (const u8 *)(vr + vy * 1024);
            for (int x = 0; x < w; x++) {
                size_t o = (size_t)(d.x * 2 + x * 3) % 2048;
                u8 r = row[o], g = row[(o + 1) % 2048], b = row[(o + 2) % 2048];
                px[(size_t)y * w + x] = 0xff000000 | r | (g << 8) | (b << 16);
            }
        } else {
            for (int x = 0; x < w; x++) {
                u16 p = vr[vy * 1024 + ((d.x + x) & 1023)];
                u32 r = (p & 31) << 3, g = ((p >> 5) & 31) << 3, b = ((p >> 10) & 31) << 3;
                px[(size_t)y * w + x] = 0xff000000 | r | (g << 8) | (b << 16);
            }
        }
    }
}

static void save_bmp(const char *path, const std::vector<u32> &px, int w, int h) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int row = w * 3, pad = (4 - row % 4) % 4;
    u32 size = 54 + (row + pad) * h;
    u8 hdr[54] = {'B', 'M'};
    memcpy(hdr + 2, &size, 4);
    u32 off = 54, ihs = 40, planes_bpp = 1 | (24 << 16);
    memcpy(hdr + 10, &off, 4);
    memcpy(hdr + 14, &ihs, 4);
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    memcpy(hdr + 26, &planes_bpp, 4);
    fwrite(hdr, 1, 54, f);
    for (int y = h - 1; y >= 0; y--) {
        for (int x = 0; x < w; x++) {
            u32 p = px[(size_t)y * w + x];
            u8 bgr[3] = {(u8)(p >> 16), (u8)(p >> 8), (u8)p};
            fwrite(bgr, 1, 3, f);
        }
        u8 z[3] = {0, 0, 0};
        fwrite(z, 1, pad, f);
    }
    fclose(f);
}

static void save_vram_bmp(const char *path) {
    std::vector<u32> px(1024 * 512);
    const u16 *vr = gpu_vram();
    for (int i = 0; i < 1024 * 512; i++) {
        u16 p = vr[i];
        px[i] = ((p & 31) << 3) | ((((p >> 5) & 31) << 3) << 8) | ((((p >> 10) & 31) << 3) << 16);
    }
    save_bmp(path, px, 1024, 512);
}

// ------------------------------------------------------------------ headless mode
static std::map<int, u16> parse_input_script(const std::string &s) {
    // "120:start,300:x,301:" -> buttons held from that frame on (empty = release)
    std::map<int, u16> m;
    static const std::map<std::string, u16> names = {
        {"start", PAD_START}, {"select", PAD_SEL}, {"x", PAD_X}, {"o", PAD_CIR}, {"tri", PAD_TRI},
        {"sqr", PAD_SQR}, {"up", PAD_UP}, {"down", PAD_DOWN}, {"left", PAD_LEFT}, {"right", PAD_RIGHT},
        {"l1", PAD_L1}, {"l2", PAD_L2}, {"r1", PAD_R1}, {"r2", PAD_R2}};
    size_t i = 0;
    while (i < s.size()) {
        size_t c = s.find(',', i);
        std::string item = s.substr(i, c == std::string::npos ? std::string::npos : c - i);
        size_t colon = item.find(':');
        if (colon != std::string::npos) {
            int fr = atoi(item.substr(0, colon).c_str());
            u16 b = 0;
            std::string btns = item.substr(colon + 1);
            size_t j = 0;
            while (j < btns.size()) {
                size_t pl = btns.find('+', j);
                std::string nm = btns.substr(j, pl == std::string::npos ? std::string::npos : pl - j);
                auto it = names.find(nm);
                if (it != names.end()) b |= it->second;
                if (pl == std::string::npos) break;
                j = pl + 1;
            }
            m[fr] = b;
        }
        if (c == std::string::npos) break;
        i = c + 1;
    }
    return m;
}

namespace psx { void spu_dump_voices(); extern bool g_log_cd; extern const char *g_log_name; }
void spu_dump_voices_pub() { psx::spu_dump_voices(); }
namespace psx { void spu_stats(char *, int); }
void spu_stats_pub(char *b, int n) { psx::spu_stats(b, n); }
static FILE *g_wav = nullptr;
static int g_rwatch_frame = -1;  // --rwatch lo-hi@frame
static unsigned g_rwatch_range[2];
static const char *g_preview = nullptr;
static float g_mc_view[2];
static bool g_mc_view_on = false;
namespace psx { extern u32 g_dbg_derived[4]; }
static std::vector<int> g_ramdump_frames;
struct Poke { u32 addr; u16 val; int frame; bool once; };
// --poke addr=value@frame (hex addr; value decimal or 0x-hex), applied every frame from then on, or only on that
// frame with a trailing ! (e.g. links in object lists, which the game itself keeps changing)
static std::vector<Poke> g_pokes;

// Render the last captured frame in 3D from several cameras (development check of the VR renderer)
static void preview_3d(const char *prefix) {
    static ID3D11Device *d = nullptr;  // one device for every preview of the run
    static ID3D11DeviceContext *c = nullptr;
    if (!d) {
        if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &d,
                                     nullptr, &c)))
            return;
        if (!scene::init(d, c)) { printf("scene init failed\n"); return; }
    }
    printf("derived seen %u, not-world %u, frame-mismatch %u (delta %d)\n", psx::g_dbg_derived[0], psx::g_dbg_derived[1], psx::g_dbg_derived[2], (int)psx::g_dbg_derived[3]);
    auto tu0 = std::chrono::steady_clock::now();
    bool is3d = false;
    for (int k = 0; k < (getenv("MCVR_PREVIEW_EVERY") ? 1 : 20); k++) is3d = scene::update(g_cap_done, gpu_vram());
    printf("scene update: %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count() / 20);
    {
        char hn[512];
        snprintf(hn, sizeof hn, "%s_hud.bmp", prefix);
        scene::hud_bmp(hn);
    }
    auto &stt = scene::stats();
    printf("preview: 3d=%d world=%d sprites=%d (anchored %d, fitted %d) hud=%d dropped=%d\n", is3d, stt.world_prims, stt.sprite_prims, stt.anchored, stt.fitted,
           stt.hud_prims, stt.dropped);
    struct Cam { const char *name; Mat4 pose; float fov; } cams[] = {
        {"game", mat_identity(), 64.0f},
        {"side", mat_mul(mat_translate(1.2f, 0.4f, 0.5f), mat_rot_y(0.6f)), 90.0f},
        {"low", mat_mul(mat_translate(0.6f, -1.2f, -0.5f), mat_rot_y(0.25f)), 90.0f},
        {"top", mat_mul(mat_translate(0.0f, 6.0f, -4.0f), mat_rot_x(-1.45f)), 90.0f},
        {"wide", mat_identity(), 110.0f},
        {"head", mat_mul(mat_rot_y(-g_cap_done.cam_yaw * (6.2831853f / 65536.0f)), mat_rot_x(g_cap_done.cam_pitch * (6.2831853f / 65536.0f))), 100.0f},
    };
    // PREVIEW_CAM=x,y,z,yaw_deg,pitch_deg,fov: one more view (metres in the scene, yaw positive = left) -> _custom.bmp
    if (const char *pc = getenv("PREVIEW_CAM")) {
        float x = 0, y = 0, z = 0, yw = 0, pt = 0, fov = 30;
        sscanf(pc, "%f,%f,%f,%f,%f,%f", &x, &y, &z, &yw, &pt, &fov);
        char nm[512];
        snprintf(nm, sizeof nm, "%s_custom.bmp", prefix);
        float fy = g_cap_done.cam_yaw * (6.2831853f / 65536.0f), fp = g_cap_done.cam_pitch * (6.2831853f / 65536.0f);
        scene::preview_bmp(nm, 640, 480, mat_mul(mat_translate(x, y, z), mat_mul(mat_rot_y(yw * 0.0174533f), mat_rot_x(pt * 0.0174533f))), fov,
                           mat_mul(mat_rot_y(-fy), mat_rot_x(fp)));
    }
    for (auto &cm : cams) {
        char nm[512];
        snprintf(nm, sizeof nm, "%s_%s.bmp", prefix, cm.name);
        float fy = g_cap_done.cam_yaw * (6.2831853f / 65536.0f), fp = g_cap_done.cam_pitch * (6.2831853f / 65536.0f);
        scene::preview_bmp(nm, 640, 480, cm.pose, cm.fov, mat_mul(mat_rot_y(-fy), mat_rot_x(fp)));
    }
}

static const char *g_capdump = nullptr;

static void dump_capture(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    const CapFrame &fr = g_cap_done;
    fprintf(f, "frame %llu y_shift %d prims %zu ofx %f ofy %f h %d disp %d,%d %dx%d\n", (unsigned long long)fr.number,
            fr.y_shift, fr.prims.size(), fr.gte_ofx / 65536.0, fr.gte_ofy / 65536.0, fr.gte_h, fr.disp_x, fr.disp_y, fr.disp_w,
            fr.disp_h);
    fprintf(f, "game_cam %d %d %d %d valid %d\n", fr.game_cam[0], fr.game_cam[1], fr.game_cam[2], fr.game_cam[3],
            fr.game_cam_valid);
    if (!fr.game_data.empty()) {
        std::string bp = std::string(path) + ".map";
        if (FILE *b = fopen(bp.c_str(), "wb")) { fwrite(fr.game_data.data(), 1, fr.game_data.size(), b); fclose(b); }
    }
    for (size_t i = 0; i < fr.prims.size(); i++) {
        const CapPrim &p = fr.prims[i];
        fprintf(f, "%4zu k%d node %08x tex%d g%d semi%d/%d tp %03x clut %04x tw %05x off %d,%d uv", i, p.kind, p.node,
                p.textured, p.gouraud, p.semi, p.blend, p.tpage, p.clut, p.tw, p.off_x, p.off_y);
        for (int k = 0; k < p.nv; k++) fprintf(f, " %d,%d", p.v[k].u, p.v[k].v);
        fprintf(f, " |");
        for (int k = 0; k < p.nv; k++) {
            const CapVert &v = p.v[k];
            if (v.has3d) fprintf(f, " (%d,%d)[%.0f %.0f %.0f @%x c%d]", v.sx, v.sy, v.x, v.y, v.z, v.src_pc, v.r);
            else if (v.derived) fprintf(f, " (%d,%d)<%.0f %.0f %.0f @%x>", v.sx, v.sy, v.ax, v.ay, v.az, v.src_pc);
            else if (v.hud_reproj) fprintf(f, " (%d,%d)H[%.0f %.0f %.0f @%x]", v.sx, v.sy, v.x, v.y, v.z, v.src_pc);
            else fprintf(f, " (%d,%d){%x}", v.sx, v.sy, v.addr);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}


static int run_headless(int frames, const char *shot, const char *vram_shot, const std::string &input,
                        int shot_every) {
    auto script = parse_input_script(input);
    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames && !M.quit; f++) {
        static u16 script_pad = 0;
        auto it = script.find(f);
        if (it != script.end()) g_pad_buttons = script_pad = it->second;
        for (auto &pk : g_pokes)
            if (pk.once ? f == pk.frame : f >= pk.frame) write16(pk.addr, pk.val);
        if (g_rwatch_frame >= 0 && f == g_rwatch_frame) { extern u32 g_rwatch_pub(u32, u32); g_rwatch_pub(g_rwatch_range[0], g_rwatch_range[1]); }
        g_call_log = f >= g_calls_from && f < g_calls_to;
        // development: head steering test. MCVR_STEER_TEST=frame,head_deg[,x|tri]: from that frame on the head looks
        // head_deg right of the carpet's initial heading, the forward button is held and the carpet is turned towards
        // the head like the VR frontend does; the heading and position are printed.
        static const char *steer = getenv("MCVR_STEER_TEST");
        if (steer) {
            static int sf = -1;
            static float target = 0, base = 0;
            static u16 fwd = PAD_TRI;
            if (sf < 0) {
                char b[8] = {};
                sscanf(steer, "%d,%f,%7s", &sf, &target, b);
                target *= 0.0174533f;
                if (!strcmp(b, "x")) fwd = PAD_X;
            }
            if (f == sf) base = mc::game_heading();
            if (f >= sf) {
                float carpet = mc::game_heading(), rel = base + target - carpet;
                while (rel > 3.14159265f) rel -= 6.2831853f;
                while (rel < -3.14159265f) rel += 6.2831853f;
                mc::set_view(rel, 0);
                u16 pad = script_pad | fwd;
                pad |= mc::steer_toward(rel);
                g_pad_buttons = pad;
                if ((f - sf) % 10 == 0) {
                    u32 base_ptr = read32(0x80098a60);
                    u32 cam = base_ptr + read16(base_ptr + 10168) * 14 + 10742;
                    printf("steer f %d carpet %.1f deg rel %.1f pos %d %d\n", f, carpet * 57.2958f, rel * 57.2958f,
                           (s16)read16(cam), (s16)read16(cam + 2));
                }
            }
        }
        // development: MCVR_PITCH_TEST=frame,deg: from that frame on the carpet is pitched to deg (positive = up)
        static const char *ptest = getenv("MCVR_PITCH_TEST");
        if (ptest) {
            static int pf = -1;
            static float pt = 0;
            if (pf < 0) { sscanf(ptest, "%d,%f", &pf, &pt); pt *= 0.0174533f; }
            if (f >= pf) {
                g_pad_buttons = script_pad | mc::pitch_toward(pt) | (getenv("MCVR_PITCH_FWD") ? PAD_TRI : 0);
                if (getenv("MCVR_PDUMP") && (f - pf) % 10 == 0 && mc::player_addr()) {
                    u32 p = mc::player_addr();
                    printf("pd %d:", f);
                    for (int o = 0; o < 184; o += 2) if (o < 60 || o >= 86) printf(" %d=%d", o, (s16)read16(p + o));
                    printf("\n");
                }
                if ((f - pf) % 5 == 0) printf("pitch f %d game %.1f deg\n", f, mc::game_pitch_up() * 57.2958f);
            }
        }
        // development: MCVR_DUTY_TEST=frame,duty: forward held for that fraction of the frames
        static const char *dtest = getenv("MCVR_DUTY_TEST");
        if (dtest) {
            int df = 0;
            float du = 1;
            sscanf(dtest, "%d,%f", &df, &du);
            static float acc = 0;
            if (f >= df) {
                acc += du;
                bool on = acc >= 1;
                if (on) acc -= 1;
                g_pad_buttons = (u16)(script_pad | (on ? PAD_TRI : 0));
                if ((f - df) % 25 == 0 && mc::player_addr())
                    printf("duty f %d z %d\n", f, (s16)read16(mc::player_addr() + 74));
            }
        }
        // development: MCVR_SPLIT_TEST=frame,deg: forward held, flight split by a hand tilted deg (up positive)
        static const char *sptest = getenv("MCVR_SPLIT_TEST");
        if (sptest) {
            int sf = 0;
            float deg = 0, push = 1;
            sscanf(sptest, "%d,%f,%f", &sf, &deg, &push);
            if (f >= sf) {
                if (const char *lt = getenv("MCVR_LIFT")) mc::set_lift((float)atof(lt));  // right stick y
                bool ok = mc::fly_split(sinf(deg * 0.0174533f), push);
                g_pad_buttons = (u16)(script_pad | (ok ? (push > 0 ? PAD_TRI : PAD_X) : 0));
                if ((f - sf) % 25 == 0 && mc::player_addr())
                    printf("split f %d y %d z %d v %d\n", f, (s16)read16(mc::player_addr() + 76),
                           (s16)read16(mc::player_addr() + 74), (s16)read16(mc::player_addr() + 140));
            }
        }
        // development: MCVR_SPUSTAT=n: SPU state every n frames
        static const char *spust = getenv("MCVR_SPUSTAT");
        if (spust && f % atoi(spust) == 0) {
            extern void spu_stats_pub(char *, int);
            char b[256];
            spu_stats_pub(b, sizeof b);
            printf("spu f %d %s | %s\n", f, b, mc::sound_state());
        }
        // development: MCVR_CLIMB_TEST=frame,units[,frames]: straight up / down by units per frame
        static const char *ctest = getenv("MCVR_CLIMB_TEST");
        if (ctest) {
            int cf = 0, n = 100000;
            float cu = 0;
            sscanf(ctest, "%d,%f,%d", &cf, &cu, &n);
            if (f >= cf && f < cf + n) mc::climb(cu);
            if (f >= cf && (f - cf) % 10 == 0 && mc::player_addr())
                printf("climb f %d y %d z %d\n", f, (s16)read16(mc::player_addr() + 76), (s16)read16(mc::player_addr() + 74));
        }
        // development: MCVR_THING_POKE=frame,class,sub,offset,value: at that frame, a half word of every thing of
        // that class / sub class (bytes +64 / +65); MCVR_THING_LOG=class,sub,offset: print it every 10 frames
        if (const char *tp = getenv("MCVR_THING_POKE")) {
            int tf = 0, tc = 0, ts = 0, to = 0, tv = 0;
            sscanf(tp, "%d,%d,%d,%d,%d", &tf, &tc, &ts, &to, &tv);
            if (f == tf) {
                u32 T = read32(0x80098a60) + 26408;
                for (int i = 0; i < 1000; i++)
                    if (read8(T + i * 184 + 64) == tc && read8(T + i * 184 + 65) == ts) write16(T + i * 184 + to, (u16)tv);
            }
        }
        if (const char *tl = getenv("MCVR_THING_LOG")) {
            int tc = 0, ts = 0, to = 0;
            sscanf(tl, "%d,%d,%d", &tc, &ts, &to);
            if (f % 10 == 0) {
                u32 T = read32(0x80098a60) + 26408;
                printf("things f %d:", f);
                for (int i = 0; i < 1000; i++)
                    if (read8(T + i * 184 + 64) == tc && read8(T + i * 184 + 65) == ts)
                        printf(" %d@%d,%d=%d", i, read16(T + i * 184 + 72) >> 8, read16(T + i * 184 + 74) >> 8, (s16)read16(T + i * 184 + to));
                printf("\n");
            }
        }
        // development: MCVR_CREATURE_LOG=every: creatures (class 5): index, sub class, cell, distance to the player in
        // cells, anim (+86) and frame (+88), every n frames
        if (const char *cl = getenv("MCVR_CREATURE_LOG")) {
            int every = atoi(cl);
            if (every > 0 && f % every == 0 && mc::player_addr()) {
                u32 T = read32(0x80098a60) + 26408, pl = mc::player_addr();
                int px = read16(pl + 72), pz = read16(pl + 74);
                printf("crt f %d player %d,%d y %d:", f, px >> 8, pz >> 8, (s16)read16(pl + 76));
                for (int i = 0; i < 1000; i++) {
                    u32 t = T + i * 184;
                    if (read8(t + 64) != 5) continue;
                    int x = read16(t + 72), z = read16(t + 74);
                    int dx = (s16)(u16)(x - px) >> 8, dz = (s16)(u16)(z - pz) >> 8;
                    printf(" %d/%d@%d,%d(%d)y%ds%d.%d.%da%d.%d", i, read8(t + 65), x, z, (int)sqrtf((float)(dx * dx + dz * dz)), (s16)read16(t + 76), read8(t + 70), read8(t + 71), read8(t + 63),
                           (s16)read16(t + 86), read16(t + 88));
                }
                printf("\n");
            }
        }
        // development: MCVR_SPEED_TEST=frame:tilt,frame:tilt,...: the stick tilt held from each frame (speed_keys), the
        // carpet's speed printed every 10 frames
        if (const char *st = getenv("MCVR_SPEED_TEST")) {
            static float tilt = 0;
            static bool on = false;
            for (const char *q = st; q && *q;) {
                int fr = 0;
                float v = 0;
                if (sscanf(q, "%d:%f", &fr, &v) == 2 && fr == f) tilt = v, on = true;
                q = strchr(q, ',');
                if (q) q++;
            }
            if (on) {
                g_pad_buttons = (u16)((g_pad_buttons & ~(mc::PAD_FORWARD | mc::PAD_BACK)) | mc::speed_keys(tilt));
                if (f % 10 == 0) printf("speed f %d tilt %.2f speed %d\n", f, tilt, mc::player_speed());
            }
        }
        // development: MCVR_TELEPORT=frame,x,z: from that frame the player is held at x, z (world units)
        if (const char *tp = getenv("MCVR_TELEPORT")) {
            int tf = 0, tx = 0, tz = 0, tyaw = -1;  // (optional 4th: heading 0..2047, held too)
            sscanf(tp, "%d,%d,%d,%d", &tf, &tx, &tz, &tyaw);
            if (f >= tf && mc::player_addr()) {
                write16(mc::player_addr() + 72, (u16)tx);
                write16(mc::player_addr() + 74, (u16)tz);
                if (tyaw >= 0) write16(mc::player_addr() + 30, (u16)tyaw);
            }
        }
        // development: MCVR_MANA_OWNER=frame,owner: every mana ball (thing class 2/0) gets that owner (+66)
        if (const char *mo = getenv("MCVR_MANA_OWNER")) {
            int mf = 0, ow = 0;
            sscanf(mo, "%d,%d", &mf, &ow);
            if (f >= mf) {
                u32 base = read32(0x80098a60), T = base + 26408;
                for (int i = 0; i < 1000; i++) {
                    u32 t = T + i * 184;
                    static const int sub = getenv("MCVR_MANA_SUB") ? atoi(getenv("MCVR_MANA_SUB")) : 1;
                    if (read8(t + 64) == 2 && read8(t + 65) == sub) write16(t + 66, (u16)ow);
                }
            }
        }
        cpu_run_frame();
        static const bool sndcheck = getenv("MCVR_SNDCHECK") != nullptr;  // development: the sound table watch
        if (sndcheck) mc::sound_check();
        // development: MCVR_HEADNOISE=deg: a head that is never quite still (random yaw / pitch of that size)
        static const char *hnoise = getenv("MCVR_HEADNOISE");
        if (hnoise) {
            float amp = (float)atof(hnoise) * 0.0174533f;
            mc::set_view(amp * (rand() / (float)RAND_MAX * 2 - 1), amp * (rand() / (float)RAND_MAX * 2 - 1));
        }
        // development: MCVR_SPELL_TEST=frame,cell,hand: give the spell bar's cell to a hand at that frame
        static const char *stest = getenv("MCVR_SPELL_TEST");
        if (stest) {
            int sf = 0, cell = 0, hand = 0;
            sscanf(stest, "%d,%d,%d", &sf, &cell, &hand);
            if (f == sf) printf("spell test: cell %d owned %d assigned %d\n", cell, (int)mc::spell_cell_owned(cell), (int)mc::spell_assign(cell, hand));
        }
        // development: MCVR_HEADSWEEP=amp_deg,period_frames: the head turns left and right
        static const char *hsweep = getenv("MCVR_HEADSWEEP");
        if (hsweep) {
            float amp = 30, per = 200;
            sscanf(hsweep, "%f,%f", &amp, &per);
            mc::set_view(amp * 0.0174533f * sinf(f * 6.2831853f / per), 0.7f * sinf(f * 6.2831853f / (per * 0.7f)));
        }
        // development: MCVR_PREVIEW_EVERY=n,from: 3D previews (pv_<frame>_*.bmp) every n frames
        static const char *pevery = getenv("MCVR_PREVIEW_EVERY");
        if (pevery) {
            int n = 50, from = 0;
            sscanf(pevery, "%d,%d", &n, &from);
            if (f >= from && (f - from) % n == 0 && g_capture) {
                char nm[64];
                snprintf(nm, sizeof nm, "pv_%05d", f);
                preview_3d(nm);
            }
        }
        // development: MCVR_CAPSEQ=from_frame: dump every new capture from that frame on (capseq_<n>.txt)
        static const char *capseq = getenv("MCVR_CAPSEQ");
        if (capseq && f >= atoi(capseq)) {
            static u64 last_cap = 0;
            if (g_cap_done.number != last_cap) {
                last_cap = g_cap_done.number;
                char nm[64];
                snprintf(nm, sizeof nm, "capseq_%05d.txt", f);
                if (!getenv("MCVR_SCENECHK")) dump_capture(nm);
                else {  // only rebuild the scene (its check prints suspicious primitives)
                    static ID3D11Device *d = nullptr;
                    static ID3D11DeviceContext *c = nullptr;
                    if (!d && SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                                          D3D11_SDK_VERSION, &d, nullptr, &c)))
                        scene::init(d, c);
                    printf("SCENECHK frame %d\n", f);
                    if (d) scene::update(g_cap_done, gpu_vram());
                }
            }
        }
        if (f + 1 == g_calls_to) {
            FILE *cf = fopen("calls.txt", "w");
            for (auto &c : g_call_hist) fprintf(cf, "%08x %u\n", c.first, c.second);
            fclose(cf);
        }
        for (int rf : g_ramdump_frames)
            if (rf == f) {
                char nm[256];
                snprintf(nm, sizeof nm, "ram_%05d.bin", f);
                FILE *rfp = fopen(nm, "wb");
                if (rfp) { fwrite(M.ram, 1, RAM_SIZE, rfp); fclose(rfp); }
            }
        s16 tmp[2048 * 2];
        int got;
        while ((got = spu_fetch(tmp, 2048)) > 0) {
            if (g_wav) fwrite(tmp, 4, got, g_wav);
            if (got < 2048) break;
        }
        if (shot_every > 0 && f % shot_every == 0 && shot) {
            std::vector<u32> px;
            int w, h;
            display_to_rgba(px, w, h);
            char nm[512];
            snprintf(nm, sizeof nm, "%s_%05d.bmp", shot, f);
            save_bmp(nm, px, w, h);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    printf("ran %d frames in %.2fs (%.1f fps), pc=%08x\n", frames, secs, frames / secs, M.cpu.pc);
    if (shot && shot_every <= 0) {
        std::vector<u32> px;
        int w, h;
        display_to_rgba(px, w, h);
        save_bmp(shot, px, w, h);
    }
    if (vram_shot) save_vram_bmp(vram_shot);
    if (g_capdump) dump_capture(g_capdump);
    if (g_preview) preview_3d(g_preview);
    extern void spu_dump_voices_pub();
    spu_dump_voices_pub();
    if (g_pc_sample) {
        std::vector<std::pair<u32, u32>> v(g_pc_hist.begin(), g_pc_hist.end());
        std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second > b.second; });
        for (size_t i = 0; i < v.size() && i < 25; i++) printf("  %08x %u\n", v[i].first, v[i].second);
    }
    return 0;
}

// ------------------------------------------------------------------ D3D11 presenter
static ID3D11Device *dev;
static ID3D11DeviceContext *ctx;
static IDXGISwapChain *swap;
static ID3D11RenderTargetView *rtv;
static ID3D11Texture2D *frame_tex;
static ID3D11ShaderResourceView *frame_srv;
static ID3D11VertexShader *vs;
static ID3D11PixelShader *ps;
static ID3D11SamplerState *sampler;
static int tex_w = 0, tex_h = 0;
static HWND hwnd;

static const char *shader_src = R"(
Texture2D tex : register(t0);
SamplerState smp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut vs_main(uint id : SV_VertexID) {
    VSOut o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uv;
    return o;
}
float4 ps_main(VSOut i) : SV_Target { return tex.Sample(smp, i.uv); }
)";

static bool d3d_init(HWND h) {
    DXGI_SWAP_CHAIN_DESC sd = {};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = h;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    if (FAILED(D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                             D3D11_SDK_VERSION, &sd, &swap, &dev, nullptr, &ctx)))
        return false;
    ID3D11Texture2D *bb;
    swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&bb);
    dev->CreateRenderTargetView(bb, nullptr, &rtv);
    bb->Release();
    ID3DBlob *vsb, *psb, *err;
    if (FAILED(D3DCompile(shader_src, strlen(shader_src), nullptr, nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vsb,
                          &err)))
        return false;
    if (FAILED(D3DCompile(shader_src, strlen(shader_src), nullptr, nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &psb,
                          &err)))
        return false;
    dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
    dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);
    D3D11_SAMPLER_DESC smp = {};
    smp.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    smp.AddressU = smp.AddressV = smp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    dev->CreateSamplerState(&smp, &sampler);
    return true;
}

static void d3d_resize() {
    if (!swap) return;
    ctx->OMSetRenderTargets(0, nullptr, nullptr);
    rtv->Release();
    swap->ResizeBuffers(0, 0, 0, DXGI_FORMAT_UNKNOWN, 0);
    ID3D11Texture2D *bb;
    swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&bb);
    dev->CreateRenderTargetView(bb, nullptr, &rtv);
    bb->Release();
}

static void d3d_present_frame() {
    std::vector<u32> px;
    int w, h;
    display_to_rgba(px, w, h);
    if (w != tex_w || h != tex_h) {
        if (frame_srv) frame_srv->Release();
        if (frame_tex) frame_tex->Release();
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w;
        td.Height = h;
        td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        dev->CreateTexture2D(&td, nullptr, &frame_tex);
        dev->CreateShaderResourceView(frame_tex, nullptr, &frame_srv);
        tex_w = w;
        tex_h = h;
    }
    ctx->UpdateSubresource(frame_tex, 0, nullptr, px.data(), w * 4, 0);
    RECT rc;
    GetClientRect(hwnd, &rc);
    float cw = (float)(rc.right - rc.left), ch = (float)(rc.bottom - rc.top);
    // 4:3 letterbox
    float vw = cw, vh = cw * 3.0f / 4.0f;
    if (vh > ch) { vh = ch; vw = ch * 4.0f / 3.0f; }
    D3D11_VIEWPORT vp = {(cw - vw) / 2, (ch - vh) / 2, vw, vh, 0, 1};
    float black[4] = {0, 0, 0, 1};
    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ctx->ClearRenderTargetView(rtv, black);
    ctx->RSSetViewports(1, &vp);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->IASetInputLayout(nullptr);
    ctx->VSSetShader(vs, nullptr, 0);
    ctx->PSSetShader(ps, nullptr, 0);
    ctx->PSSetShaderResources(0, 1, &frame_srv);
    ctx->PSSetSamplers(0, 1, &sampler);
    ctx->Draw(3, 0);
    swap->Present(0, 0);
}

// ------------------------------------------------------------------ audio
// Audio output device: --audio "<name part>" picks a device; in VR mode we prefer the headset.
std::string g_audio_filter;
bool g_audio_prefer_vr = false;

static std::wstring pick_audio_device() {
    IMMDeviceEnumerator *en = nullptr;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator),
                                (void **)&en)))
        return L"";
    auto name_of = [](IMMDevice *d) {
        std::wstring name;
        IPropertyStore *ps;
        if (SUCCEEDED(d->OpenPropertyStore(STGM_READ, &ps))) {
            PROPVARIANT v;
            PropVariantInit(&v);
            if (SUCCEEDED(ps->GetValue(PKEY_Device_FriendlyName, &v)) && v.pwszVal) name = v.pwszVal;
            PropVariantClear(&v);
            ps->Release();
        }
        return name;
    };
    IMMDevice *def = nullptr;
    if (SUCCEEDED(en->GetDefaultAudioEndpoint(eRender, eConsole, &def))) {
        logf("audio: default device: %ls", name_of(def).c_str());
        def->Release();
    }
    std::wstring chosen, chosen_name;
    IMMDeviceCollection *col = nullptr;
    if (SUCCEEDED(en->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &col))) {
        UINT n = 0;
        col->GetCount(&n);
        static const wchar_t *vr_words[] = {L"Index", L"Rift", L"Oculus", L"Quest", L"Meta", L"Steam Streaming",
                                            L"Virtual Desktop", L"Pico", L"Vive", L"HMD", L"Reverb", L"Bigscreen",
                                            L"Pimax", L"VR"};
        std::wstring filt(g_audio_filter.begin(), g_audio_filter.end());
        for (UINT i = 0; i < n; i++) {
            IMMDevice *d;
            if (FAILED(col->Item(i, &d))) continue;
            LPWSTR id = nullptr;
            d->GetId(&id);
            std::wstring name = name_of(d);
            logf("audio: device %u: %ls", i, name.c_str());
            bool match = false;
            if (!filt.empty()) match = name.find(filt) != std::wstring::npos;
            else if (g_audio_prefer_vr)
                for (auto w : vr_words) match |= name.find(w) != std::wstring::npos;
            if (match && chosen.empty() && id) { chosen = id; chosen_name = name; }
            if (id) CoTaskMemFree(id);
            d->Release();
        }
        col->Release();
    }
    en->Release();
    if (!chosen.empty()) logf("audio: using %ls", chosen_name.c_str());
    else logf("audio: using the Windows default device");
    return chosen;
}

struct AudioOut : IXAudio2VoiceCallback {
    IXAudio2 *xa = nullptr;
    IXAudio2MasteringVoice *master = nullptr;
    IXAudio2SourceVoice *voice = nullptr;
    std::vector<std::vector<s16>> bufs;
    int next = 0;
    bool init() {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        HRESULT hr = XAudio2Create(&xa, 0, XAUDIO2_DEFAULT_PROCESSOR);
        if (FAILED(hr)) { logf("audio: XAudio2Create failed %08x", (unsigned)hr); return false; }
        std::wstring dev = pick_audio_device();
        hr = xa->CreateMasteringVoice(&master, 0, 0, 0, dev.empty() ? nullptr : dev.c_str());
        if (FAILED(hr) && !dev.empty()) hr = xa->CreateMasteringVoice(&master);
        if (FAILED(hr)) { logf("audio: CreateMasteringVoice failed %08x", (unsigned)hr); return false; }
        WAVEFORMATEX wf = {};
        wf.wFormatTag = WAVE_FORMAT_PCM;
        wf.nChannels = 2;
        wf.nSamplesPerSec = 44100;
        wf.wBitsPerSample = 16;
        wf.nBlockAlign = 4;
        wf.nAvgBytesPerSec = 44100 * 4;
        if (FAILED(xa->CreateSourceVoice(&voice, &wf, 0, 2.0f, this))) return false;
        bufs.resize(8);
        voice->Start();
        return true;
    }
    void pump() {
        XAUDIO2_VOICE_STATE st;
        voice->GetState(&st);
        // The emulation runs on the PC's clock, the sound card on its own: sound made and not yet played used to pile
        // up (up to 0.74 s late after stalls). The backlog beyond what is queued is kept under 100 ms (cut to 33 ms).
        static int dropped = 0, peak = 0;
        static auto last_log = std::chrono::steady_clock::now();
        int pend = spu_pending();
        peak = std::max(peak, pend);
        if (pend > 4410) dropped += spu_drop(pend - 1470);
        auto now = std::chrono::steady_clock::now();
        if (now - last_log > std::chrono::seconds(10)) {
            if (peak > 2205 || dropped) logf("audio: waiting up to %d ms, dropped %d ms in 10 s", peak * 1000 / 44100, dropped * 1000 / 44100);
            peak = 0, dropped = 0, last_log = now;
        }
        while (st.BuffersQueued < 4) {
            auto &b = bufs[next];
            b.resize(735 * 2);
            spu_fetch(b.data(), 735);
            XAUDIO2_BUFFER xb = {};
            xb.AudioBytes = (UINT32)(b.size() * 2);
            xb.pAudioData = (const BYTE *)b.data();
            voice->SubmitSourceBuffer(&xb);
            next = (next + 1) % (int)bufs.size();
            st.BuffersQueued++;
        }
    }
    void STDMETHODCALLTYPE OnVoiceProcessingPassStart(UINT32) override {}
    void STDMETHODCALLTYPE OnVoiceProcessingPassEnd() override {}
    void STDMETHODCALLTYPE OnStreamEnd() override {}
    void STDMETHODCALLTYPE OnBufferStart(void *) override {}
    void STDMETHODCALLTYPE OnBufferEnd(void *) override {}
    void STDMETHODCALLTYPE OnLoopEnd(void *) override {}
    void STDMETHODCALLTYPE OnVoiceError(void *, HRESULT) override {}
};

// ------------------------------------------------------------------ input
static u16 poll_input() {
    u16 b = 0;
    auto key = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
    if (GetForegroundWindow() == hwnd) {
        if (key(VK_UP) || key('W')) b |= PAD_UP;
        if (key(VK_DOWN) || key('S')) b |= PAD_DOWN;
        if (key(VK_LEFT) || key('A')) b |= PAD_LEFT;
        if (key(VK_RIGHT) || key('D')) b |= PAD_RIGHT;
        if (key(VK_RETURN)) b |= PAD_START;
        if (key(VK_BACK)) b |= PAD_SEL;
        if (key('K') || key(VK_SPACE)) b |= PAD_TRI;  // fly forward
        if (key('L')) b |= PAD_CIR;
        if (key('J')) b |= PAD_SQR;
        if (key('I')) b |= PAD_X;  // fly backwards
        if (key('Q')) b |= PAD_L1;
        if (key('E')) b |= PAD_R1;
        if (key('1')) b |= PAD_L2;
        if (key('3')) b |= PAD_R2;
    }
    XINPUT_STATE xs;
    if (XInputGetState(0, &xs) == ERROR_SUCCESS) {
        WORD w = xs.Gamepad.wButtons;
        if (w & XINPUT_GAMEPAD_DPAD_UP || xs.Gamepad.sThumbLY > 16000) b |= PAD_UP;
        if (w & XINPUT_GAMEPAD_DPAD_DOWN || xs.Gamepad.sThumbLY < -16000) b |= PAD_DOWN;
        if (w & XINPUT_GAMEPAD_DPAD_LEFT || xs.Gamepad.sThumbLX < -16000) b |= PAD_LEFT;
        if (w & XINPUT_GAMEPAD_DPAD_RIGHT || xs.Gamepad.sThumbLX > 16000) b |= PAD_RIGHT;
        if (w & XINPUT_GAMEPAD_START) b |= PAD_START;
        if (w & XINPUT_GAMEPAD_BACK) b |= PAD_SEL;
        if (w & XINPUT_GAMEPAD_A) b |= PAD_X;
        if (w & XINPUT_GAMEPAD_B) b |= PAD_CIR;
        if (w & XINPUT_GAMEPAD_X) b |= PAD_SQR;
        if (w & XINPUT_GAMEPAD_Y) b |= PAD_TRI;
        if (w & XINPUT_GAMEPAD_LEFT_SHOULDER) b |= PAD_L1;
        if (w & XINPUT_GAMEPAD_RIGHT_SHOULDER) b |= PAD_R1;
        if (xs.Gamepad.bLeftTrigger > 100) b |= PAD_L2;
        if (xs.Gamepad.bRightTrigger > 100) b |= PAD_R2;
    }
    return b;
}

static LRESULT CALLBACK wndproc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_DESTROY: PostQuitMessage(0); return 0;
    case WM_SIZE: d3d_resize(); return 0;
    default: return DefWindowProcA(h, msg, wp, lp);
    }
}

// ------------------------------------------------------------------ services for the VR frontend
static AudioOut g_audio;
void frontend_get_frame(std::vector<u32> &px, int &w, int &h) { display_to_rgba(px, w, h); }
bool frontend_audio_init() { return g_audio.init(); }
void frontend_audio_pump() { g_audio.pump(); }
u16 frontend_poll_xinput() { return poll_input(); }  // keyboard part is inactive without a focused window

int vr_main(int argc, char **argv);  // vr/vr_main.cpp

int main(int argc, char **argv) {
    int frames = -1, shot_every = 0;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--frames")) g_headless = true;
    const char *shot = nullptr, *vram_shot = nullptr;
    std::string input, cue;
    bool vr = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--frames" && i + 1 < argc) {
            frames = atoi(argv[++i]);
            psx::g_log_name = "mcvr_test.log";  // test runs keep the game's own log
        }
        else if (a == "--shot" && i + 1 < argc) shot = argv[++i];
        else if (a == "--shot-every" && i + 1 < argc) shot_every = atoi(argv[++i]);
        else if (a == "--vram" && i + 1 < argc) vram_shot = argv[++i];
        else if (a == "--rawaudio" && i + 1 < argc) g_wav = fopen(argv[++i], "wb");
        else if (a == "--logcd") psx::g_log_cd = true;
        else if (a == "--input" && i + 1 < argc) input = argv[++i];
        else if (a == "--input-file" && i + 1 < argc) {  // the input script from a file (long scripts)
            if (FILE *inf = fopen(argv[++i], "rb")) {
                char buf[4096];
                size_t got;
                while ((got = fread(buf, 1, sizeof buf, inf)) > 0) input.append(buf, got);
                fclose(inf);
                while (!input.empty() && (unsigned char)input.back() < 32) input.pop_back();
            }
        }
        else if (a == "--cue" && i + 1 < argc) cue = argv[++i];
        else if (a == "--trace") g_trace = true;
        else if (a == "--pcs") g_pc_sample = true;
        else if (a == "--trace-pc" && i + 1 < argc) {
            for (char *t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) cpu_add_hook((u32)strtoul(t, nullptr, 16), trace_pc_hook);
        }
        else if (a == "--calls" && i + 1 < argc) sscanf(argv[++i], "%d,%d", &g_calls_from, &g_calls_to);
        else if (a == "--rwatch" && i + 1 < argc) {
            sscanf(argv[++i], "%x-%x@%d", &g_rwatch_range[0], &g_rwatch_range[1], &g_rwatch_frame);
            g_rwatch_range[0] &= 0x1fffffff;
            g_rwatch_range[1] &= 0x1fffffff;
        }
        else if (a == "--watch" && i + 1 < argc) {
            extern u32 g_watch_lo_pub(u32, u32);
            unsigned lo, hi;
            if (sscanf(argv[++i], "%x-%x", &lo, &hi) == 2) g_watch_lo_pub(lo & 0x1fffffff, hi & 0x1fffffff);
        }
        else if (a == "--poke" && i + 1 < argc) {
            unsigned ad, val;
            int fr = 0;
            const char *arg = argv[++i];
            if (sscanf(arg, "%x=%i@%d", &ad, (int *)&val, &fr) >= 2) g_pokes.push_back({ad, (u16)val, fr, strchr(arg, '!') != nullptr});
        }
        else if (a == "--ramdump" && i + 1 < argc) {
            for (char *t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) g_ramdump_frames.push_back(atoi(t));
        }
        else if (a == "--gte-h" && i + 1 < argc) g_gte_h_override = (u16)atoi(argv[++i]);
        else if (a == "--mc-view-log") mc::g_view_log = true;
        else if (a == "--mc-aim" && i + 1 < argc) {  // yaw_deg,pitch_deg: spells aimed there (testing)
            float y = 0, p = 0;
            sscanf(argv[++i], "%f,%f", &y, &p);
            mc::set_spell_aim(true, y * 0.0174533f, p * 0.0174533f);
            // testing: start from a right hand 30 cm right, 40 cm below and 40 cm ahead of the eyes (heading 0)
            if (getenv("MCVR_TEST_HAND")) mc::set_spell_origin(true, 0.3f, -0.4f, -0.4f);
        }
        else if (a == "--mc-view" && i + 1 < argc) {  // yaw_deg,pitch_deg: fixed head orientation (testing)
            float y = 0, p = 0;
            sscanf(argv[++i], "%f,%f", &y, &p);
            g_mc_view[0] = y * 0.0174533f; g_mc_view[1] = p * 0.0174533f; g_mc_view_on = true;
        }
        else if (a == "--hands-preview" && i + 1 < argc) {  // file.bmp[,trigger,squeeze]: draw the VR hands
            char fn[512] = {};
            float tr = 0, sq = 0;
            sscanf(argv[++i], "%511[^,],%f,%f", fn, &tr, &sq);
            ID3D11Device *d;
            ID3D11DeviceContext *c;
            if (SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &d,
                                            nullptr, &c)))
                printf("hands preview: %d\n", (int)vrhands::preview_bmp(d, c, fn, tr, sq));
            return 0;
        }
        else if (a == "--preview3d" && i + 1 < argc) g_preview = argv[++i], g_pgxp = g_capture = true;
        else if (a == "--capdump" && i + 1 < argc) g_capdump = argv[++i], g_pgxp = g_capture = true;
        else if (a == "--logbios") g_log_bios = true;
        else if (a == "--vr") vr = true;
        else if (a == "--audio" && i + 1 < argc) g_audio_filter = argv[++i];
    }
    if (cue.empty()) cue = find_cue();
    if (!boot(cue)) {
        fprintf(stderr, "boot failed (cue: %s)\n", cue.c_str());
        return 1;
    }
    mc::install_capture_hooks();
    if (g_mc_view_on) mc::set_view(g_mc_view[0], g_mc_view[1]);
    if (frames >= 0) return run_headless(frames, shot, vram_shot, input, shot_every);
    if (vr) return vr_main(argc, argv);

    WNDCLASSA wc = {};
    wc.lpfnWndProc = wndproc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.lpszClassName = "MCPSX";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);
    RECT r = {0, 0, 960, 720};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    hwnd = CreateWindowA("MCPSX", "Magic Carpet VR", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                         CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr,
                         wc.hInstance, nullptr);
    if (!d3d_init(hwnd)) {
        MessageBoxA(hwnd, "Direct3D 11 init failed", "Magic Carpet VR", MB_OK);
        return 1;
    }
    AudioOut audio;
    bool have_audio = audio.init();

    using clk = std::chrono::steady_clock;
    const auto frame_dur = std::chrono::nanoseconds(1000000000 / FRAME_HZ);
    auto next = clk::now();
    MSG msg;
    while (!M.quit) {
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) M.quit = true;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        g_pad_buttons = poll_input();
        cpu_run_frame();
        if (have_audio) audio.pump();
        d3d_present_frame();
        next += frame_dur;
        auto now = clk::now();
        if (next > now) std::this_thread::sleep_until(next);
        else if (now - next > std::chrono::milliseconds(100)) next = now;
    }
    return 0;
}
