// OpenXR frontend (D3D11) for Magic Carpet. In flight the world is redrawn in true stereo 3D from the captured
// primitives (scene.cpp), with the game's view driven by the headset (mc_game.cpp); menus, the map and movies
// are shown on a virtual screen. The VR controllers drive the game's own pad controls, so flight, physics and
// rules stay the original ones.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#define XR_USE_PLATFORM_WIN32
#define XR_USE_GRAPHICS_API_D3D11
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../core/psx.h"
#include "../core/capture.h"
#include "scene.h"
#include "mc_game.h"
#include "vr_hands.h"
#include "vr_glove.h"
#include "vr_carpet.h"

using namespace psx;
namespace psx {
void spu_stats(char *out, int n);
void spu_dump_voices();
extern u64 g_spu_kon;
}

// provided by platform/main_win32.cpp
void frontend_get_frame(std::vector<u32> &px, int &w, int &h);
bool frontend_audio_init();
void frontend_audio_pump();
u16 frontend_poll_xinput();

namespace {

using namespace mc;  // pad bits and control names

void fail(const char *what, XrResult r = XR_SUCCESS) {
    char buf[512];
    snprintf(buf, sizeof buf, "OpenXR error: %s (XrResult %d)", what, (int)r);
    logf("%s", buf);
    fprintf(stderr, "%s\n", buf);
    MessageBoxA(nullptr, buf, "Magic Carpet VR", MB_OK | MB_ICONERROR);
}

#define XRCHECK(call)                       \
    do {                                    \
        XrResult _r = (call);               \
        if (XR_FAILED(_r)) {                \
            fail(#call, _r);                \
            return 1;                       \
        }                                   \
    } while (0)

// ---------------------------------------------------------------- math helpers (see xmath.h)
Mat4 mul(const Mat4 &a, const Mat4 &b) { return mat_mul(a, b); }
Mat4 identity() { return mat_identity(); }
Mat4 projection(const XrFovf &fov, float n, float f) {
    return mat_frustum(tanf(fov.angleLeft), tanf(fov.angleRight), tanf(fov.angleDown), tanf(fov.angleUp), n, f);
}
Mat4 pose_matrix(const XrPosef &p) {
    return mat_pose(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w, p.position.x, p.position.y,
                    p.position.z);
}
Mat4 view_from_pose(const XrPosef &p) { return mat_rigid_inverse(pose_matrix(p)); }

// ---------------------------------------------------------------- D3D11 resources
ID3D11Device *dev;
ID3D11DeviceContext *ctx;
ID3D11VertexShader *vs;
ID3D11PixelShader *ps;
ID3D11Buffer *cbuf;
ID3D11SamplerState *sampler;
ID3D11RasterizerState *raster;
ID3D11BlendState *bs_none, *bs_alpha;
ID3D11DepthStencilState *ds_off;
ID3D11Texture2D *game_tex;
ID3D11ShaderResourceView *game_srv;
int game_w = 0, game_h = 0;
bool srgb = false;

const char *shader_src = R"(
cbuffer C : register(b0) { row_major float4x4 mvp; float4 uvr; };
Texture2D tex : register(t0);
SamplerState smp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut vs_main(uint id : SV_VertexID) {
    float2 c[6] = { float2(-1,-1), float2(-1,1), float2(1,1), float2(-1,-1), float2(1,1), float2(1,-1) };
    VSOut o;
    o.pos = mul(mvp, float4(c[id], 0, 1));
    o.uv = uvr.xy + float2(c[id].x * 0.5 + 0.5, 0.5 - c[id].y * 0.5) * uvr.zw;
    return o;
}
float4 ps_main(VSOut i) : SV_Target { return tex.Sample(smp, i.uv); }
)";

bool create_pipeline() {
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    if (FAILED(D3DCompile(shader_src, strlen(shader_src), nullptr, nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vsb,
                          &err)))
        return false;
    if (FAILED(D3DCompile(shader_src, strlen(shader_src), nullptr, nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &psb,
                          &err)))
        return false;
    dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
    dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(Mat4) + 16;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    dev->CreateBuffer(&bd, nullptr, &cbuf);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    dev->CreateSamplerState(&sd, &sampler);
    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    dev->CreateRasterizerState(&rd, &raster);
    D3D11_BLEND_DESC bld = {};
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev->CreateBlendState(&bld, &bs_none);
    auto &rt = bld.RenderTarget[0];
    rt.BlendEnable = TRUE;
    rt.SrcBlend = D3D11_BLEND_SRC_ALPHA;
    rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    rt.BlendOp = D3D11_BLEND_OP_ADD;
    rt.SrcBlendAlpha = D3D11_BLEND_ONE;
    rt.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    dev->CreateBlendState(&bld, &bs_alpha);
    D3D11_DEPTH_STENCIL_DESC dsd = {};
    dev->CreateDepthStencilState(&dsd, &ds_off);
    return true;
}

// Textured quad (unit square scaled by the model matrix); alpha = blend with the texture's alpha.
// Textured quad showing the sub-rectangle (u0,v0)-(u1,v1) of the texture.
void draw_quad_uv(const Mat4 &mvp, ID3D11ShaderResourceView *srv, bool alpha, float u0, float v0, float u1, float v1) {
    struct { Mat4 m; float uv[4]; } cb = {mvp, {u0, v0, u1 - u0, v1 - v0}};
    ctx->UpdateSubresource(cbuf, 0, nullptr, &cb, 0, 0);
    ctx->RSSetState(raster);
    ctx->OMSetBlendState(alpha ? bs_alpha : bs_none, nullptr, 0xffffffff);
    ctx->OMSetDepthStencilState(ds_off, 0);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->IASetInputLayout(nullptr);
    ctx->VSSetShader(vs, nullptr, 0);
    ctx->VSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetShader(ps, nullptr, 0);
    ctx->PSSetShaderResources(0, 1, &srv);
    ctx->PSSetSamplers(0, 1, &sampler);
    ctx->Draw(6, 0);
    ctx->OMSetBlendState(bs_none, nullptr, 0xffffffff);
}

void draw_quad(const Mat4 &mvp, ID3D11ShaderResourceView *srv, bool alpha) { draw_quad_uv(mvp, srv, alpha, 0, 0, 1, 1); }

void upload_game_frame() {
    std::vector<u32> px;
    int w, h;
    frontend_get_frame(px, w, h);
    if (w != game_w || h != game_h) {
        if (game_srv) game_srv->Release();
        if (game_tex) game_tex->Release();
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w;
        td.Height = h;
        td.MipLevels = td.ArraySize = 1;
        td.Format = srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        dev->CreateTexture2D(&td, nullptr, &game_tex);
        dev->CreateShaderResourceView(game_tex, nullptr, &game_srv);
        game_w = w;
        game_h = h;
    }
    ctx->UpdateSubresource(game_tex, 0, nullptr, px.data(), w * 4, 0);
}

// ---------------------------------------------------------------- input actions
// Buttons go straight to pad bits; the sticks are turned into the game's movement keys in flight_pad().
enum Btn { B_CIRCLE, B_CROSS, B_SQUARE, B_TRIANGLE, B_START, B_SELECT, B_L1, B_R1, B_COUNT };
const u16 BTN_BITS[B_COUNT] = {PAD_CIR, PAD_X, PAD_SQR, PAD_TRI, PAD_START, PAD_SEL, PAD_L1, PAD_R1};
const char *BTN_NAMES[B_COUNT] = {"circle", "cross", "square", "triangle", "start", "select", "l1", "r1"};
const char *BTN_LABELS[B_COUNT] = {"Cast spell (circle)", "Cross / forward", "Square", "Triangle / back",
                                   "Pause (start)", "Map (select)", "Spell menu (L1)", "R1"};

struct Input {
    XrActionSet set = XR_NULL_HANDLE;
    XrAction move = XR_NULL_HANDLE, turn = XR_NULL_HANDLE, recenter = XR_NULL_HANDLE, lclick = XR_NULL_HANDLE;
    XrAction btn[B_COUNT] = {};
    // per hand (subaction paths left / right): poses for the visible hands and the spell aim, finger values
    XrAction grip_pose = XR_NULL_HANDLE, aim_pose = XR_NULL_HANDLE, trigger = XR_NULL_HANDLE, squeeze = XR_NULL_HANDLE;
    XrPath hand_path[2] = {XR_NULL_PATH, XR_NULL_PATH};
    XrSpace grip_space[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE}, aim_space[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
};
Input in;

XrPath path(XrInstance inst, const char *s) {
    XrPath p;
    xrStringToPath(inst, s, &p);
    return p;
}

void suggest(XrInstance inst, const char *profile, std::vector<std::pair<XrAction, const char *>> b) {
    std::vector<XrActionSuggestedBinding> v;
    for (auto &x : b) v.push_back({x.first, path(inst, x.second)});
    XrInteractionProfileSuggestedBinding s = {XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
    s.interactionProfile = path(inst, profile);
    s.suggestedBindings = v.data();
    s.countSuggestedBindings = (uint32_t)v.size();
    XrResult r = xrSuggestInteractionProfileBindings(inst, &s);
    if (XR_FAILED(r)) logf("binding suggestion for %s failed (%d)", profile, (int)r);
}

XrAction make_action(XrActionType t, const char *name, const char *label, bool per_hand = false) {
    XrActionCreateInfo ci = {XR_TYPE_ACTION_CREATE_INFO};
    ci.actionType = t;
    if (per_hand) {
        ci.countSubactionPaths = 2;
        ci.subactionPaths = in.hand_path;
    }
    strcpy(ci.actionName, name);
    strcpy(ci.localizedActionName, label);
    XrAction a = XR_NULL_HANDLE;
    xrCreateAction(in.set, &ci, &a);
    return a;
}

bool create_actions(XrInstance inst, XrSession sess) {
    XrActionSetCreateInfo si = {XR_TYPE_ACTION_SET_CREATE_INFO};
    strcpy(si.actionSetName, "flight");
    strcpy(si.localizedActionSetName, "Flight");
    if (XR_FAILED(xrCreateActionSet(inst, &si, &in.set))) return false;
    in.move = make_action(XR_ACTION_TYPE_VECTOR2F_INPUT, "move", "Fly / sidestep");
    in.turn = make_action(XR_ACTION_TYPE_VECTOR2F_INPUT, "turn", "Turn / D-pad");
    in.recenter = make_action(XR_ACTION_TYPE_BOOLEAN_INPUT, "recenter", "Recenter view (hold)");
    in.lclick = make_action(XR_ACTION_TYPE_BOOLEAN_INPUT, "lclick", "Pause (click) / VR options (hold)");
    for (int i = 0; i < B_COUNT; i++) in.btn[i] = make_action(XR_ACTION_TYPE_BOOLEAN_INPUT, BTN_NAMES[i], BTN_LABELS[i]);
    in.hand_path[0] = path(inst, "/user/hand/left");
    in.hand_path[1] = path(inst, "/user/hand/right");
    in.grip_pose = make_action(XR_ACTION_TYPE_POSE_INPUT, "grip_pose", "Hand", true);
    in.aim_pose = make_action(XR_ACTION_TYPE_POSE_INPUT, "aim_pose", "Spell aim", true);
    in.trigger = make_action(XR_ACTION_TYPE_FLOAT_INPUT, "finger_index", "Index finger", true);
    in.squeeze = make_action(XR_ACTION_TYPE_FLOAT_INPUT, "finger_grip", "Fingers", true);
    XrAction *b = in.btn;
    // the same hand poses and finger values on every controller type
    static std::vector<std::string> keep;
    keep.reserve(64);
    auto hands = [&](std::vector<std::pair<XrAction, const char *>> v, const char *trig, const char *sq) {
        for (int h = 0; h < 2; h++) {
            std::string side = h ? "/user/hand/right/input/" : "/user/hand/left/input/";
            keep.push_back(side + "grip/pose");
            v.push_back({in.grip_pose, keep.back().c_str()});
            keep.push_back(side + "aim/pose");
            v.push_back({in.aim_pose, keep.back().c_str()});
            if (trig) { keep.push_back(side + trig); v.push_back({in.trigger, keep.back().c_str()}); }
            if (sq) { keep.push_back(side + sq); v.push_back({in.squeeze, keep.back().c_str()}); }
        }
        return v;
    };
    suggest(inst, "/interaction_profiles/oculus/touch_controller", hands(
            {{in.move, "/user/hand/left/input/thumbstick"},
             {in.turn, "/user/hand/right/input/thumbstick"},
             {in.recenter, "/user/hand/right/input/thumbstick/click"},
             {b[B_CIRCLE], "/user/hand/right/input/trigger/value"},
             {b[B_SQUARE], "/user/hand/left/input/trigger/value"},
             {b[B_CROSS], "/user/hand/right/input/a/click"},
             {b[B_TRIANGLE], "/user/hand/right/input/b/click"},
             {b[B_L1], "/user/hand/left/input/x/click"},
             {b[B_SELECT], "/user/hand/left/input/y/click"},
             {b[B_START], "/user/hand/left/input/menu/click"},
             {in.lclick, "/user/hand/left/input/thumbstick/click"},
             {b[B_R1], "/user/hand/right/input/squeeze/value"}}, "trigger/value", "squeeze/value"));
    suggest(inst, "/interaction_profiles/valve/index_controller", hands(
            {{in.move, "/user/hand/left/input/thumbstick"},
             {in.turn, "/user/hand/right/input/thumbstick"},
             {in.recenter, "/user/hand/right/input/thumbstick/click"},
             {b[B_CIRCLE], "/user/hand/right/input/trigger/value"},
             {b[B_SQUARE], "/user/hand/left/input/trigger/value"},
             {b[B_CROSS], "/user/hand/right/input/a/click"},
             {b[B_TRIANGLE], "/user/hand/right/input/b/click"},
             {b[B_L1], "/user/hand/left/input/a/click"},
             {b[B_SELECT], "/user/hand/left/input/b/click"},
             {in.lclick, "/user/hand/left/input/thumbstick/click"},
             {b[B_R1], "/user/hand/right/input/squeeze/value"}}, "trigger/value", "squeeze/value"));
    suggest(inst, "/interaction_profiles/htc/vive_controller", hands(
            {{in.move, "/user/hand/left/input/trackpad"},
             {in.turn, "/user/hand/right/input/trackpad"},
             {b[B_CIRCLE], "/user/hand/right/input/trigger/click"},
             {b[B_SQUARE], "/user/hand/left/input/trigger/click"},
             {b[B_CROSS], "/user/hand/right/input/trackpad/click"},
             {b[B_L1], "/user/hand/left/input/squeeze/click"},
             {b[B_R1], "/user/hand/right/input/squeeze/click"},
             {b[B_START], "/user/hand/left/input/menu/click"},
             {b[B_SELECT], "/user/hand/right/input/menu/click"}}, "trigger/value", "squeeze/click"));
    suggest(inst, "/interaction_profiles/khr/simple_controller", hands(
            {{b[B_CIRCLE], "/user/hand/right/input/select/click"},
             {b[B_CROSS], "/user/hand/left/input/select/click"},
             {b[B_START], "/user/hand/left/input/menu/click"},
             {b[B_SELECT], "/user/hand/right/input/menu/click"}}, nullptr, nullptr));
    for (int h = 0; h < 2; h++) {
        XrActionSpaceCreateInfo asi = {XR_TYPE_ACTION_SPACE_CREATE_INFO};
        asi.subactionPath = in.hand_path[h];
        asi.poseInActionSpace.orientation.w = 1;
        asi.action = in.grip_pose;
        xrCreateActionSpace(sess, &asi, &in.grip_space[h]);
        asi.action = in.aim_pose;
        xrCreateActionSpace(sess, &asi, &in.aim_space[h]);
    }
    XrSessionActionSetsAttachInfo at = {XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    at.countActionSets = 1;
    at.actionSets = &in.set;
    return XR_SUCCEEDED(xrAttachSessionActionSets(sess, &at));
}

float stick_move[2], stick_turn[2];  // x right, y forward
bool recenter_state = false, lclick_state = false;

bool get_bool(XrSession sess, XrAction a) {
    XrActionStateGetInfo gi = {XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = a;
    XrActionStateBoolean st = {XR_TYPE_ACTION_STATE_BOOLEAN};
    return XR_SUCCEEDED(xrGetActionStateBoolean(sess, &gi, &st)) && st.isActive && st.currentState;
}

void get_stick(XrSession sess, XrAction a, float out[2]) {
    out[0] = out[1] = 0;
    XrActionStateGetInfo gi = {XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = a;
    XrActionStateVector2f st = {XR_TYPE_ACTION_STATE_VECTOR2F};
    if (XR_SUCCEEDED(xrGetActionStateVector2f(sess, &gi, &st)) && st.isActive) {
        out[0] = st.currentState.x;
        out[1] = st.currentState.y;
    }
}

float get_float(XrSession sess, XrAction a, XrPath sub) {
    XrActionStateGetInfo gi = {XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = a;
    gi.subactionPath = sub;
    XrActionStateFloat st = {XR_TYPE_ACTION_STATE_FLOAT};
    return XR_SUCCEEDED(xrGetActionStateFloat(sess, &gi, &st)) && st.isActive ? st.currentState : 0.0f;
}

// Hands in LOCAL space at the predicted display time
void locate_hands(XrSession sess, XrSpace local, XrTime t, vrhands::HandState hs[2]) {
    for (int h = 0; h < 2; h++) {
        hs[h].valid = false;
        hs[h].point = false;  // set again each frame while the hand is at the spell panel
        XrSpaceLocation g = {XR_TYPE_SPACE_LOCATION}, a = {XR_TYPE_SPACE_LOCATION};
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT | XR_SPACE_LOCATION_POSITION_VALID_BIT;
        if (in.grip_space[h] && XR_SUCCEEDED(xrLocateSpace(in.grip_space[h], local, t, &g)) &&
            (g.locationFlags & need) == need) {
            hs[h].valid = true;
            hs[h].grip = pose_matrix(g.pose);
            hs[h].aim = hs[h].grip;
            if (XR_SUCCEEDED(xrLocateSpace(in.aim_space[h], local, t, &a)) && (a.locationFlags & need) == need)
                hs[h].aim = pose_matrix(a.pose);
        }
        hs[h].trigger = get_float(sess, in.trigger, in.hand_path[h]);
        hs[h].squeeze = get_float(sess, in.squeeze, in.hand_path[h]);
    }
}

u16 poll_actions(XrSession sess) {
    XrActiveActionSet aas = {in.set, XR_NULL_PATH};
    XrActionsSyncInfo sync = {XR_TYPE_ACTIONS_SYNC_INFO};
    sync.countActiveActionSets = 1;
    sync.activeActionSets = &aas;
    stick_move[0] = stick_move[1] = stick_turn[0] = stick_turn[1] = 0;
    recenter_state = false;
    if (XR_FAILED(xrSyncActions(sess, &sync))) return 0;
    u16 pad = 0;
    for (int i = 0; i < B_COUNT; i++)
        if (get_bool(sess, in.btn[i])) pad |= BTN_BITS[i];
    get_stick(sess, in.move, stick_move);
    get_stick(sess, in.turn, stick_turn);
    recenter_state = get_bool(sess, in.recenter);
    lclick_state = get_bool(sess, in.lclick);
    return pad;
}

// The game's controls are digital, and it reads the pad only on its own logic frames (every 2-3 video frames), so
// short on/off pulses for a half-pushed stick were caught or missed at random: the carpet did not do what the
// stick said. A stick direction is now simply pressed past 35% and released under 25% (no flicker in between).
struct Pulse {
    bool on = false;
    bool step(float amount) {  // amount 0..1, called once per emulated frame
        on = on ? amount > 0.25f : amount > 0.35f;
        return on;
    }
};

// Sticks and head -> pad bits, once per emulated frame.
//  left stick: forward / back (triangle / cross) and sidestep (L2 / R2)
//  right stick: x turns the carpet (left / right); y pitches it in flight (up = climb), D-pad up / down in menus
//  left hand: pointing up / down pitches the carpet (when the right stick y is released)
//  head yaw (flying forward, right stick x released): the carpet turns towards where the head faces, so pushing
//  forward always flies where the player looks; the world stays put while it turns (see world_yaw in vr_main).
bool g_head_steer = true;
bool g_hand_climb = false;  // MCVR_HAND_CLIMB=1: climb with the left hand's tilt instead of the right stick
float wrap_pi(float a) {
    while (a > 3.14159265f) a -= 6.2831853f;
    while (a < -3.14159265f) a += 6.2831853f;
    return a;
}
bool turning_by_stick() { return fabsf(stick_turn[0]) >= 0.2f; }
// Left hand pitch (aim ray, radians, up positive) -> carpet pitch: level inside a dead zone, then the further the
// hand points up / down the more the carpet climbs / dives. NaN = no left hand.
float g_left_pitch = NAN, g_left_pitch_raw = NAN;  // as used (0 while held) / as measured
bool g_panel_open = false;  // the spell panel is up
constexpr float PITCH_DEAD = 0.26f, PITCH_GAIN = 1.0f, PITCH_MAX = 0.62f;  // 15 degrees, 1:1, game limit ~37
u16 flight_pad(float head_yaw_rel, bool flying) {
    static Pulse fwd, back, sl, sr, tl, tr, up, down, ml, mr, mu, md;
    u16 pad = 0;
    if (!flying) {
        // menus, map, pause: either stick moves the selection (D-pad), A confirms (cross), B goes back (triangle)
        float x = fabsf(stick_move[0]) > fabsf(stick_turn[0]) ? stick_move[0] : stick_turn[0];
        float y = fabsf(stick_move[1]) > fabsf(stick_turn[1]) ? stick_move[1] : stick_turn[1];
        if (mu.step(y)) pad |= PAD_UP;
        if (md.step(-y)) pad |= PAD_DOWN;
        if (ml.step(-x)) pad |= PAD_LEFT;
        if (mr.step(x)) pad |= PAD_RIGHT;
        mc::steer_toward(0);  // keep the steering's turn-rate estimate running
        return pad;
    }
    // The left stick moves relative to where the player looks (forward = the gaze, right = the player's right), so
    // turning round physically does not swap the directions: turn it into the carpet's frame.
    float stick_x = stick_move[0], stick_y = stick_move[1];
    {
        float c = cosf(head_yaw_rel), sn = sinf(head_yaw_rel);
        stick_move[1] = stick_y * c - stick_x * sn;  // along the carpet
        stick_move[0] = stick_x * c + stick_y * sn;  // to the carpet's right
    }
    // the steering controller tracks the carpet's turn rate every frame, so call it even when not steering
    u16 steer = mc::steer_toward(head_yaw_rel);
    // Climbing / sinking: the right stick's y (default) moves the carpet straight up / down, at any speed and also
    // standing still; the nose stays level. MCVR_HAND_CLIMB=1 brings back the left hand: its tilt splits the flight
    // between forward and up / down while the left stick pushes forward / back (level, inside the dead zone = only
    // forward, pointing straight up / down = straight up / down; back = the exact reverse).
    float ry = stick_turn[1];
    float lift = fabsf(ry) > 0.3f ? (fabsf(ry) - 0.3f) / 0.7f * (ry > 0 ? 1.0f : -1.0f) : 0.0f;
    mc::set_lift(g_hand_climb ? 0.0f : lift);
    bool hand_split = g_hand_climb && fabsf(stick_turn[1]) <= 0.2f && !std::isnan(g_left_pitch);
    float split_up = 0;
    if (hand_split) {
        float a = fabsf(g_left_pitch) - PITCH_DEAD;
        float e = a > 0 ? std::min(1.0f, a / (1.5707963f - PITCH_DEAD)) * 1.5707963f : 0.0f;
        split_up = sinf(e) * (g_left_pitch > 0 ? 1.0f : -1.0f);
    }
    // back is the exact reverse of forward: hand up + back = down and backwards, hand down + back = up
    float push = stick_y > 0.2f ? std::min(1.0f, stick_y) : stick_y < -0.2f ? std::max(-1.0f, stick_y) : 0.0f;
    bool fwd_ok = mc::fly_split(hand_split ? split_up : 0.0f, push);
    {
        // log (once a second at most) why a tilted left hand with the stick pushed may not climb / sink
        static int log_wait = 0;
        if (log_wait > 0) log_wait--;
        if (g_hand_climb && push != 0 && !std::isnan(g_left_pitch_raw) && fabsf(g_left_pitch_raw) > PITCH_DEAD && log_wait == 0) {
            log_wait = 50;
            logf("hand flight: tilt %.0f deg used %.0f split %.2f right-stick-y %.2f %s", g_left_pitch_raw * 57.3f,
                 (std::isnan(g_left_pitch) ? 0.0f : g_left_pitch) * 57.3f, split_up, stick_turn[1], mc::fly_state());
        }
    }
    if (g_panel_open) {  // the spell bar is up: D-pad left / right / up / down would move its cursor
        if (fwd.step(stick_move[1])) pad |= PAD_FORWARD;
        if (back.step(-stick_move[1])) pad |= PAD_BACK;
        if (sl.step(-stick_move[0])) pad |= PAD_STRAFE_L;
        if (sr.step(stick_move[0])) pad |= PAD_STRAFE_R;
        stick_move[0] = stick_x;
        stick_move[1] = stick_y;
        return pad;
    }
    // head steering only while clearly flying forward (not sidestepping, not turning with the stick)
    if (flying && g_head_steer && stick_y > 0.5f && fabsf(stick_x) < 0.5f && !turning_by_stick()) pad |= steer;
    // standing still (left stick released): turning round (not a glance) turns the carpet under the feet too,
    // until it faces the gaze again
    static bool idle_turn = false;
    bool idle = fabsf(stick_x) < 0.2f && fabsf(stick_y) < 0.2f && !turning_by_stick();
    if (!idle || !g_head_steer) idle_turn = false;
    else if (fabsf(head_yaw_rel) > 0.45f) idle_turn = true;
    else if (fabsf(head_yaw_rel) < 0.06f) idle_turn = false;
    if (flying && idle_turn) pad |= steer;
    if (fwd.step(stick_move[1]) && (fwd_ok || push <= 0)) pad |= PAD_FORWARD;
    if (back.step(-stick_move[1]) && (fwd_ok || push >= 0)) pad |= PAD_BACK;
    if (sl.step(-stick_move[0])) pad |= PAD_STRAFE_L;
    if (sr.step(stick_move[0])) pad |= PAD_STRAFE_R;
    if (tl.step(-stick_turn[0])) pad |= PAD_TURN_L;
    if (tr.step(stick_turn[0])) pad |= PAD_TURN_R;
    if (flying) {
        // the nose stays level: climbing is straight up / down (fly_split); the head only chooses what is drawn
        (void)up; (void)down;
        pad |= mc::pitch_toward(0);
    }
    stick_move[0] = stick_x;
    stick_move[1] = stick_y;
    return pad;
}

// The game's level select cheat (Triangle Triangle Circle Square Triangle Circle Triangle Square in its Options
// screen) sets this byte; then the Options list a "Level Number" line. Found by comparing RAM with and without it.
constexpr u32 LEVEL_SELECT_FLAG = 0x80098718;

// ---------------------------------------------------------------- VR options (pause menu)
// In the game's pause menu (Start in flight) X opens a VR options panel: the stick picks a line, A changes it,
// B or X closes it. Saved to vr_options.ini next to the game.
bool g_pause_menu = false;   // the game's pause menu is up (Start in flight)
bool g_vr_menu_open = false; // the VR options panel is up (the game gets no input meanwhile)
int g_menu_swallow = 0;      // emulated frames the game still gets no input after the panel closed (B / X)
struct VrOptions {
    bool carpet = false;  // the rug under the feet
    bool laser = true;    // the aim ray from the casting hand
    int view = 4;               // view distance: 0 the game's own (its fog) .. 4 the VR far view
    int ceiling = 4;            // flight ceiling: 0 the game's 1024 (~7 m) .. 4 3072 (~21 m), steps of 512
    bool level_select = false;  // the game's level select cheat (Options: "Level Number")
    float wave_speed = 8.193f;  // pace of the carpet's waves (set in the tuning session, "Regola tappeto.bat")
    float wave_amp = 0.0614f;   // their height at the rug's edges, metres (same session)
    void apply() const {
        // armies wake within the view: the game's 24 cells with its own view, the far view's otherwise
        mc::set_wide_activation(view > 0);
        mc::set_view_distance(view / 4.0f);
        float t = view / 4.0f;
        if (view == 0) scene::set_fog(0, 0);  // the game's own fog
        else scene::set_fog(25 + 10 * t, 35 + 65 * t);
        mc::set_ceiling(1024 + 512 * ceiling);
        vrcarpet::set_wave_amp(wave_amp);
    }
    void load() {
        if (FILE *f = fopen("vr_options.ini", "r")) {
            char line[128];
            while (fgets(line, sizeof line, f)) {
                int v = 0;
                if (sscanf(line, "carpet=%d", &v) == 1) carpet = v != 0;
                else if (sscanf(line, "laser=%d", &v) == 1) laser = v != 0;
                else if (sscanf(line, "level_select=%d", &v) == 1) level_select = v != 0;
                float fv = 0;
                if (sscanf(line, "wave_speed=%f", &fv) == 1) wave_speed = std::max(0.05f, std::min(20.0f, fv));
                if (sscanf(line, "wave_amp=%f", &fv) == 1) wave_amp = std::max(0.005f, std::min(0.5f, fv));
                else if (sscanf(line, "view=%d", &v) == 1) view = std::max(0, std::min(4, v));
                else if (sscanf(line, "ceiling=%d", &v) == 1) ceiling = std::max(0, std::min(4, v));
            }
            fclose(f);
        }
    }
    void save() const {
        if (FILE *f = fopen("vr_options.ini", "w")) {
            fprintf(f, "carpet=%d\nlaser=%d\nview=%d\nceiling=%d\nlevel_select=%d\nwave_speed=%.3f\nwave_amp=%.4f\n",
                    carpet ? 1 : 0, laser ? 1 : 0, view, ceiling, level_select ? 1 : 0, wave_speed, wave_amp);
            fclose(f);
        }
    }
};

// A panel of text drawn with GDI into a texture (redrawn only when it changes).
struct TextPanel {
    int w = 0, h = 0;
    ID3D11Texture2D *tex = nullptr;
    ID3D11ShaderResourceView *srv = nullptr;
    std::string shown;
    // lines: '\t' splits a label from its value; a line starting with '>' is highlighted; '#' = title
    void render(const std::vector<std::string> &lines, int pw, int ph) {
        std::string key;
        for (auto &l : lines) key += l + "\n";
        if (srv && key == shown && pw == w && ph == h) return;
        shown = key;
        if (!tex || pw != w || ph != h) {
            if (srv) srv->Release(), srv = nullptr;
            if (tex) tex->Release(), tex = nullptr;
            w = pw, h = ph;
            D3D11_TEXTURE2D_DESC td = {};
            td.Width = w;
            td.Height = h;
            td.MipLevels = td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex))) return;
            dev->CreateShaderResourceView(tex, nullptr, &srv);
        }
        BITMAPINFO bi = {};
        bi.bmiHeader.biSize = sizeof bi.bmiHeader;
        bi.bmiHeader.biWidth = w;
        bi.bmiHeader.biHeight = -h;  // top-down
        bi.bmiHeader.biPlanes = 1;
        bi.bmiHeader.biBitCount = 32;
        void *bits = nullptr;
        HDC dc = CreateCompatibleDC(nullptr);
        HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
        HGDIOBJ old = SelectObject(dc, bmp);
        RECT all = {0, 0, w, h};
        HBRUSH bg = CreateSolidBrush(RGB(22, 26, 52));
        FillRect(dc, &all, bg);
        DeleteObject(bg);
        RECT frame = {4, 4, w - 4, h - 4};
        HBRUSH gold = CreateSolidBrush(RGB(200, 160, 60));
        FrameRect(dc, &frame, gold);
        DeleteObject(gold);
        int lh = h / (int)std::max<size_t>(lines.size() + 1, 1);
        HFONT font = CreateFontA(-(lh * 6 / 10), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY,
                                 0, "Segoe UI");
        HGDIOBJ oldf = SelectObject(dc, font);
        SetBkMode(dc, TRANSPARENT);
        for (size_t i = 0; i < lines.size(); i++) {
            std::string l = lines[i];
            bool hi = !l.empty() && l[0] == '>', title = !l.empty() && l[0] == '#';
            if (hi || title) l = l.substr(1);
            int y = (int)(lh / 2 + i * lh);
            if (hi) {
                RECT bar = {14, y, w - 14, y + lh};
                HBRUSH b = CreateSolidBrush(RGB(70, 60, 130));
                FillRect(dc, &bar, b);
                DeleteObject(b);
            }
            SetTextColor(dc, title ? RGB(240, 200, 90) : hi ? RGB(255, 255, 255) : RGB(190, 195, 215));
            size_t tab = l.find('\t');
            RECT r = {30, y, w - 30, y + lh};
            if (title) {
                DrawTextA(dc, l.c_str(), -1, &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            } else {
                DrawTextA(dc, l.substr(0, tab).c_str(), -1, &r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                if (tab != std::string::npos) {
                    SetTextColor(dc, hi ? RGB(255, 230, 120) : RGB(220, 190, 110));
                    DrawTextA(dc, l.substr(tab + 1).c_str(), -1, &r, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
                }
            }
        }
        GdiFlush();
        uint8_t *p = (uint8_t *)bits;
        for (int i = 0; i < w * h; i++) p[i * 4 + 3] = 255;
        ctx->UpdateSubresource(tex, 0, nullptr, bits, w * 4, 0);
        SelectObject(dc, oldf);
        DeleteObject(font);
        SelectObject(dc, old);
        DeleteObject(bmp);
        DeleteDC(dc);
    }
};

// ---------------------------------------------------------------- desktop window
// Shows the game on the monitor while it is played in the headset (for recording videos). 16:9, 80% of the
// usable desktop height; closing it ends the game. MCVR_NO_WINDOW=1: none.
bool g_mirror_closed = false;
LRESULT CALLBACK mirror_proc(HWND w, UINT m, WPARAM wp, LPARAM lp) {
    if (m == WM_CLOSE) { g_mirror_closed = true; return 0; }
    return DefWindowProcA(w, m, wp, lp);
}
struct Mirror {
    HWND wnd = nullptr;
    IDXGISwapChain1 *sc = nullptr;
    ID3D11RenderTargetView *rtv = nullptr;
    ID3D11DepthStencilView *dsv = nullptr;
    int w = 0, h = 0;
    bool srgb = false;
    bool ready() const { return sc && rtv; }
    bool create(ID3D11Device *d, IDXGIFactory1 *f1, bool srgb_rtv) {
        srgb = srgb_rtv;
        WNDCLASSA wc = {};
        wc.lpfnWndProc = mirror_proc;
        wc.hInstance = GetModuleHandleA(nullptr);
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
        wc.lpszClassName = "mcvr_mirror";
        RegisterClassA(&wc);
        RECT work;
        SystemParametersInfoA(SPI_GETWORKAREA, 0, &work, 0);
        int uw = work.right - work.left, uh = work.bottom - work.top;
        int ch = uh * 8 / 10, cw = std::min(uw * 9 / 10, ch * 16 / 9);
        ch = cw * 9 / 16;
        DWORD style = WS_OVERLAPPEDWINDOW;
        RECT r = {0, 0, cw, ch};
        AdjustWindowRect(&r, style, FALSE);
        int ww = r.right - r.left, wh = r.bottom - r.top;
        wnd = CreateWindowA("mcvr_mirror", "Magic Carpet VR", style, work.left + (uw - ww) / 2, work.top + (uh - wh) / 2,
                            ww, wh, nullptr, nullptr, wc.hInstance, nullptr);
        if (!wnd) return false;
        IDXGIFactory2 *f2 = nullptr;
        if (FAILED(f1->QueryInterface(__uuidof(IDXGIFactory2), (void **)&f2))) return false;
        DXGI_SWAP_CHAIN_DESC1 sd = {};
        sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sd.SampleDesc.Count = 1;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.BufferCount = 2;
        sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        HRESULT hr = f2->CreateSwapChainForHwnd(d, wnd, &sd, nullptr, nullptr, &sc);
        f2->Release();
        if (FAILED(hr)) { sc = nullptr; return false; }
        ShowWindow(wnd, SW_SHOWNORMAL);
        fit(d);
        return ready();
    }
    // follow the window's size (it may be resized or maximised)
    void fit(ID3D11Device *d) {
        RECT r;
        GetClientRect(wnd, &r);
        int nw = std::max(1, (int)(r.right - r.left)), nh = std::max(1, (int)(r.bottom - r.top));
        if (rtv && nw == w && nh == h) return;
        if (rtv) rtv->Release(), rtv = nullptr;
        if (dsv) dsv->Release(), dsv = nullptr;
        if (FAILED(sc->ResizeBuffers(0, nw, nh, DXGI_FORMAT_UNKNOWN, 0))) return;
        w = nw, h = nh;
        ID3D11Texture2D *back = nullptr;
        if (FAILED(sc->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back))) return;
        D3D11_RENDER_TARGET_VIEW_DESC rd = {};
        rd.Format = srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
        rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
        d->CreateRenderTargetView(back, &rd, &rtv);
        back->Release();
        D3D11_TEXTURE2D_DESC dd = {};
        dd.Width = w;
        dd.Height = h;
        dd.MipLevels = dd.ArraySize = 1;
        dd.Format = DXGI_FORMAT_D32_FLOAT;
        dd.SampleDesc.Count = 1;
        dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        ID3D11Texture2D *dtex = nullptr;
        if (SUCCEEDED(d->CreateTexture2D(&dd, nullptr, &dtex))) {
            d->CreateDepthStencilView(dtex, nullptr, &dsv);
            dtex->Release();
        }
    }
};

struct SwapImage {
    ID3D11Texture2D *tex;
    ID3D11RenderTargetView *rtv;
};
struct EyeSwap {
    XrSwapchain sc;
    int w, h;
    std::vector<SwapImage> imgs;
    ID3D11DepthStencilView *dsv = nullptr;
};

}  // namespace

int vr_main(int, char **) {
    // ---- instance
    const char *exts[] = {XR_KHR_D3D11_ENABLE_EXTENSION_NAME};
    XrInstanceCreateInfo ci = {XR_TYPE_INSTANCE_CREATE_INFO};
    strcpy(ci.applicationInfo.applicationName, "Magic Carpet PSX VR");
    ci.applicationInfo.applicationVersion = 1;
    strcpy(ci.applicationInfo.engineName, "mcvr");
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = exts;
    XrInstance inst;
    XRCHECK(xrCreateInstance(&ci, &inst));
    {
        XrInstanceProperties ip = {XR_TYPE_INSTANCE_PROPERTIES};
        xrGetInstanceProperties(inst, &ip);
        logf("OpenXR runtime: %s %u.%u.%u", ip.runtimeName, XR_VERSION_MAJOR(ip.runtimeVersion),
             XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion));
    }
    XrSystemGetInfo sgi = {XR_TYPE_SYSTEM_GET_INFO};
    sgi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    XrSystemId sys;
    XRCHECK(xrGetSystem(inst, &sgi, &sys));

    // ---- D3D11 device on the headset's adapter
    PFN_xrGetD3D11GraphicsRequirementsKHR getReq = nullptr;
    XRCHECK(xrGetInstanceProcAddr(inst, "xrGetD3D11GraphicsRequirementsKHR", (PFN_xrVoidFunction *)&getReq));
    XrGraphicsRequirementsD3D11KHR req = {XR_TYPE_GRAPHICS_REQUIREMENTS_D3D11_KHR};
    XRCHECK(getReq(inst, sys, &req));
    IDXGIFactory1 *factory;
    CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **)&factory);
    IDXGIAdapter1 *adapter = nullptr, *a;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
        DXGI_ADAPTER_DESC1 d;
        a->GetDesc1(&d);
        if (memcmp(&d.AdapterLuid, &req.adapterLuid, sizeof(LUID)) == 0) { adapter = a; break; }
        a->Release();
    }
    D3D_FEATURE_LEVEL fl = std::max(req.minFeatureLevel, D3D_FEATURE_LEVEL_11_0);
    if (FAILED(D3D11CreateDevice(adapter, adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
                                 &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
        fail("D3D11CreateDevice");
        return 1;
    }

    // ---- session
    XrGraphicsBindingD3D11KHR gb = {XR_TYPE_GRAPHICS_BINDING_D3D11_KHR};
    gb.device = dev;
    XrSessionCreateInfo sci = {XR_TYPE_SESSION_CREATE_INFO};
    sci.next = &gb;
    sci.systemId = sys;
    XrSession sess;
    XRCHECK(xrCreateSession(inst, &sci, &sess));

    XrReferenceSpaceCreateInfo rs = {XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rs.poseInReferenceSpace.orientation.w = 1;
    XrSpace space;
    XRCHECK(xrCreateReferenceSpace(sess, &rs, &space));

    // ---- swapchains
    uint32_t nfmt;
    xrEnumerateSwapchainFormats(sess, 0, &nfmt, nullptr);
    std::vector<int64_t> fmts(nfmt);
    xrEnumerateSwapchainFormats(sess, nfmt, &nfmt, fmts.data());
    int64_t fmt = fmts.empty() ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : fmts[0];
    for (int64_t f : fmts)
        if (f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) { fmt = f; break; }
    srgb = fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;

    uint32_t nviews;
    xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &nviews, nullptr);
    std::vector<XrViewConfigurationView> vcv(nviews, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, nviews, &nviews, vcv.data());
    std::vector<EyeSwap> eyes(nviews);
    for (uint32_t e = 0; e < nviews; e++) {
        XrSwapchainCreateInfo sc = {XR_TYPE_SWAPCHAIN_CREATE_INFO};
        sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        sc.format = fmt;
        sc.sampleCount = 1;
        sc.width = vcv[e].recommendedImageRectWidth;
        sc.height = vcv[e].recommendedImageRectHeight;
        sc.faceCount = sc.arraySize = sc.mipCount = 1;
        XRCHECK(xrCreateSwapchain(sess, &sc, &eyes[e].sc));
        eyes[e].w = sc.width;
        eyes[e].h = sc.height;
        uint32_t n;
        xrEnumerateSwapchainImages(eyes[e].sc, 0, &n, nullptr);
        std::vector<XrSwapchainImageD3D11KHR> imgs(n, {XR_TYPE_SWAPCHAIN_IMAGE_D3D11_KHR});
        xrEnumerateSwapchainImages(eyes[e].sc, n, &n, (XrSwapchainImageBaseHeader *)imgs.data());
        for (auto &im : imgs) {
            D3D11_RENDER_TARGET_VIEW_DESC rd = {};
            rd.Format = (DXGI_FORMAT)fmt;
            rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
            ID3D11RenderTargetView *rtv;
            dev->CreateRenderTargetView(im.texture, &rd, &rtv);
            eyes[e].imgs.push_back({im.texture, rtv});
        }
        D3D11_TEXTURE2D_DESC dd = {};
        dd.Width = eyes[e].w;
        dd.Height = eyes[e].h;
        dd.MipLevels = dd.ArraySize = 1;
        dd.Format = DXGI_FORMAT_D32_FLOAT;
        dd.SampleDesc.Count = 1;
        dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        ID3D11Texture2D *dtex;
        dev->CreateTexture2D(&dd, nullptr, &dtex);
        dev->CreateDepthStencilView(dtex, nullptr, &eyes[e].dsv);
    }
    logf("VR: %u views %dx%d, format %lld", nviews, eyes[0].w, eyes[0].h, (long long)fmt);
    Mirror mirror;
    if (!getenv("MCVR_NO_WINDOW")) {
        if (mirror.create(dev, factory, srgb)) logf("desktop window: %dx%d", mirror.w, mirror.h);
        else logf("desktop window: not available");
    }

    if (!create_pipeline()) { fail("shader compile"); return 1; }
    if (!vrhands::init(dev, ctx)) { fail("hands shader compile"); return 1; }
    // VR options (pause menu, X): saved in vr_options.ini; MCVR_CARPET=0/1 overrides the carpet
    VrOptions opt;
    opt.load();
    if (const char *e = getenv("MCVR_CARPET")) opt.carpet = atoi(e) != 0;
    // Carpet tuning session ("Regola tappeto.bat", MCVR_CARPET_TUNE=1): the carpet on, the grips set the waves'
    // pace (right faster, left slower, one step per squeeze), saved at once; a small panel shows it.
    const bool carpet_tune = getenv("MCVR_CARPET_TUNE") != nullptr;
    if (carpet_tune) opt.carpet = true;
    opt.apply();
    TextPanel tune_panel;
    Mat4 tune_pose = identity();
    bool carpet_inited = false, carpet_ok = false;
    auto carpet_on = [&]() {
        if (opt.carpet && !carpet_inited) carpet_inited = true, carpet_ok = vrcarpet::init(dev, ctx);
        return opt.carpet && carpet_ok;
    };
    bool have_carpet = carpet_on();
    TextPanel menu_panel, hint_panel;
    int menu_sel = 0;
    Mat4 menu_pose = identity(), hint_pose = identity();
    bool prev_pause = false;
    // the real floor (STAGE space) for the carpet under the player's feet; LOCAL starts at the eyes
    XrReferenceSpaceCreateInfo ssi = {XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    ssi.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE;
    ssi.poseInReferenceSpace.orientation.w = 1;
    XrSpace stage_space = XR_NULL_HANDLE;
    if (XR_FAILED(xrCreateReferenceSpace(sess, &ssi, &stage_space))) stage_space = XR_NULL_HANDLE;
    float floor_y = -1.6f;  // without a stage: a standing player's floor below the starting eye height
    // carpet motion: wind from the flight speed, bank from the turn rate
    float carpet_wind = 0, carpet_bank = 0, prev_cx = 0, prev_cz = 0, prev_carpet_heading = 0;
    float carpet_vx = 0, carpet_vz = 0, carpet_turn = 0;  // the rug's own frame, for the fringes
    bool carpet_init = false;
    auto carpet_clock = std::chrono::steady_clock::now();
    if (!scene::init(dev, ctx)) { fail("scene shader compile"); return 1; }
    // True 3D: track vertices, capture primitives, widen the game's field of view, drive its view.
    g_pgxp = g_capture = true;
    if (!g_gte_h_override) g_gte_h_override = 120;  // ~106 deg horizontal, ~93 deg vertical (PAL 320x256)
    XrReferenceSpaceCreateInfo vsi = {XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    vsi.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
    vsi.poseInReferenceSpace.orientation.w = 1;
    XrSpace view_space;
    XRCHECK(xrCreateReferenceSpace(sess, &vsi, &view_space));
    u64 last_cap = 0, last_cap_emu = 0, last_render = 0, last_render_emu = 0;
    float head_yaw = 0, head_pitch = 0, yaw_ref = 0;
    // LOCAL yaw of the game's world: LOCAL heading = game heading + world_yaw. It stays fixed while the carpet turns
    // towards the head (the world does not swing around the player), and moves with the stick turn (smooth turning).
    float world_yaw = 0, prev_heading = 0;
    bool world_init = false;
    if (const char *e = getenv("MCVR_HEADSTEER")) g_head_steer = atoi(e) != 0;
    if (const char *e = getenv("MCVR_HAND_CLIMB")) g_hand_climb = atoi(e) != 0;
    Mat4 head_mat = identity();
    bool is3d = false, prev_recenter = false;
    vrhands::HandState hands[2];
    int aim_hand = 1;  // the hand whose trigger cast last: spells follow it
    // Spell panel: the X button (left controller) opens the game's spell bar on a panel in front of the player;
    // touching a spell with a hand's index finger gives it to that hand (left = square, right = circle).
    bool panel_open = false, panel_touch[2] = {false, false};
    Mat4 panel_pose = identity();  // LOCAL, unscaled; the panel is PANEL_W x PANEL_H around its origin
    const float PANEL_W = 0.58f, PANEL_H = PANEL_W * 40.0f / 304.0f;  // the bar: screen x 8..312, y 202..242
    u16 prev_buttons = 0, prev_l1 = 0, prev_calib_buttons = 0;
    // A spell leaving a hand flings it open: when the launch counter grows, the casting hand opens and relaxes.
    unsigned long long prev_launches = mc::hand_launches();
    std::chrono::steady_clock::time_point opened_at[2] = {std::chrono::steady_clock::now() - std::chrono::seconds(10),
                                                          std::chrono::steady_clock::now() - std::chrono::seconds(10)};
    // Experimental: spells along the palm. "Calibra mira palmo.bat" (MCVR_CALIB_AIM=1) shows a laser from the right
    // hand straight ahead; holding the hand as for a cast along it and pulling the right trigger stores that
    // direction in grip space (palm_aim.txt), which then replaces the default below (the left hand mirrored).
    // The default is the author's calibration (PS VR2 Sense controllers): spells leave along the palm.
    bool calib_mode = getenv("MCVR_CALIB_AIM") != nullptr;
    float calib_dir[3] = {0, 0, -1};
    bool calib_dir_set = false;
    float palm_dir[3] = {-0.758691f, -0.639696f, -0.123196f};
    bool have_palm_dir = true;
    if (FILE *pf = fopen("palm_aim.txt", "r")) {
        have_palm_dir = fscanf(pf, "%f %f %f", &palm_dir[0], &palm_dir[1], &palm_dir[2]) == 3;
        fclose(pf);
        if (have_palm_dir) logf("palm aim: %.3f %.3f %.3f (grip space, right hand)", palm_dir[0], palm_dir[1], palm_dir[2]);
    }
    if (calib_mode) logf("palm aim calibration: hold the right hand as for a cast along the laser and pull the trigger");
    float frame_yaw = 0, frame_pitch = 0, frame_abs_yaw = 0;
    bool frame_abs_valid = false;
    ID3D11ShaderResourceView *hud_srv = nullptr;
    if (!create_actions(inst, sess)) logf("VR: action setup failed, controller input disabled");
    bool have_audio = frontend_audio_init();

    // ---- main loop
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    u64 emu_frames = 0;
    bool running = false, quit = false;
    while (!quit && !M.quit) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageA(&msg);
        if (g_mirror_closed) break;  // the desktop window was closed: end the game
        XrEventDataBuffer ev = {XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(inst, &ev) == XR_SUCCESS) {
            if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                auto *sc = (XrEventDataSessionStateChanged *)&ev;
                logf("VR: session state %d", (int)sc->state);
                if (sc->state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi = {XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    xrBeginSession(sess, &bi);
                    running = true;
                    t0 = clk::now();
                    emu_frames = 0;
                } else if (sc->state == XR_SESSION_STATE_STOPPING) {
                    xrEndSession(sess);
                    running = false;
                } else if (sc->state == XR_SESSION_STATE_EXITING || sc->state == XR_SESSION_STATE_LOSS_PENDING) {
                    quit = true;
                }
            } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                quit = true;
            }
            ev = {XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (!running) {
            Sleep(10);
            continue;
        }

        XrFrameState fs = {XR_TYPE_FRAME_STATE};
        if (XR_FAILED(xrWaitFrame(sess, nullptr, &fs))) break;
        xrBeginFrame(sess, nullptr);

        // Head orientation in LOCAL space
        {
            XrSpaceLocation loc = {XR_TYPE_SPACE_LOCATION};
            if (XR_SUCCEEDED(xrLocateSpace(view_space, space, fs.predictedDisplayTime, &loc)) &&
                (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) {
                const XrQuaternionf &q = loc.pose.orientation;
                // forward = R * (0,0,-1)
                float fx = -2 * (q.x * q.z + q.y * q.w), fy = -2 * (q.y * q.z - q.x * q.w);
                float fz = -(1 - 2 * (q.x * q.x + q.y * q.y));
                head_yaw = atan2f(fx, -fz);
                head_pitch = asinf(std::max(-1.0f, std::min(1.0f, fy)));
                head_mat = pose_matrix(loc.pose);
            }
        }
        u16 buttons = poll_actions(sess);
        // Stick clicks: the left one clicked = Start (the game's pause), held 0.6 s = the VR options panel (open /
        // close, anywhere: the game waits meanwhile); the right one held 0.6 s = recenter.
        bool vr_menu_toggle = false, recenter_now = false;
        {
            static clk::time_point ldown, rdown, start_until;
            static bool lprev = false, rprev = false, lfired = false, rfired = false;
            auto now = clk::now();
            const auto HOLD = std::chrono::milliseconds(600);
            if (lclick_state && !lprev) ldown = now, lfired = false;
            if (lclick_state && !lfired && now - ldown >= HOLD) lfired = true, vr_menu_toggle = true;
            if (!lclick_state && lprev && !lfired) start_until = now + std::chrono::milliseconds(150);  // a click
            lprev = lclick_state;
            if (now < start_until) buttons |= PAD_START;
            if (recenter_state && !rprev) rdown = now, rfired = false;
            if (recenter_state && !rfired && now - rdown >= HOLD) rfired = true, recenter_now = true;
            rprev = recenter_state;
        }
        // VR options panel: the stick picks, A changes, B (or the left stick held again) closes
        {
            static u16 prev_vr_buttons = 0;
            static int stick_dir = 0;
            u16 pressed = (u16)(buttons & ~prev_vr_buttons);
            prev_vr_buttons = buttons;
            float sy = fabsf(stick_move[1]) > fabsf(stick_turn[1]) ? stick_move[1] : stick_turn[1];
            int dir = sy > 0.6f ? 1 : sy < -0.6f ? -1 : (fabsf(sy) < 0.3f ? 0 : stick_dir);
            int step = dir != stick_dir ? dir : 0;
            stick_dir = dir;
            static int stick_xdir = 0;
            float sx = fabsf(stick_move[0]) > fabsf(stick_turn[0]) ? stick_move[0] : stick_turn[0];
            int xdir = sx > 0.6f ? 1 : sx < -0.6f ? -1 : (fabsf(sx) < 0.3f ? 0 : stick_xdir);
            int xstep = xdir != stick_xdir ? xdir : 0;
            stick_xdir = xdir;
            // where the panels appear: ahead of the head, a little low, when the pause starts / the panel opens
            auto ahead = [&](float dist, float down) {
                float hx = head_mat.m[0][3], hy = head_mat.m[1][3], hz = head_mat.m[2][3];
                return mul(mat_translate(hx + sinf(head_yaw) * dist, hy - down, hz - cosf(head_yaw) * dist), mat_rot_y(-head_yaw));
            };
            (void)prev_pause;
            (void)hint_pose;
            if (!g_vr_menu_open && vr_menu_toggle) {
                g_vr_menu_open = true;
                menu_sel = 0;
                menu_pose = ahead(1.0f, 0.12f);
            } else if (g_vr_menu_open) {
                if ((pressed & PAD_TRI) || vr_menu_toggle) g_vr_menu_open = false, g_menu_swallow = 12;
                const int N = 5;
                if (step) menu_sel = (menu_sel - step + N) % N;  // stick up = previous line
                // A changes the line (sliders step up and wrap), the stick left / right moves it either way
                int change = (pressed & PAD_X) ? 1 : xstep;
                if (change) {
                    if (menu_sel == 0) opt.carpet = !opt.carpet;
                    if (menu_sel == 1) opt.laser = !opt.laser;
                    if (menu_sel == 2) opt.view = (pressed & PAD_X) ? (opt.view + 1) % 5 : std::max(0, std::min(4, opt.view + change));
                    if (menu_sel == 3) opt.ceiling = (pressed & PAD_X) ? (opt.ceiling + 1) % 5 : std::max(0, std::min(4, opt.ceiling + change));
                    if (menu_sel == 4) {
                        opt.level_select = !opt.level_select;
                        if (!opt.level_select) write8(LEVEL_SELECT_FLAG, 0);
                    }
                    opt.apply();
                    opt.save();
                    have_carpet = carpet_on();
                }
            }
            if (g_vr_menu_open) {
                static const char *view_names[5] = {"<  ORIGINAL  >", "<  25%  >", "<  50%  >", "<  75%  >", "<  MAXIMUM  >"};
                static const char *ceiling_names[5] = {"<  7 m (ORIGINAL)  >", "<  10 m  >", "<  14 m  >", "<  17 m  >",
                                                       "<  21 m  >"};
                std::vector<std::string> lines = {
                    "#VR OPTIONS",
                    std::string(menu_sel == 0 ? ">" : "") + "Carpet under your feet\t" + (opt.carpet ? "ON" : "OFF"),
                    std::string(menu_sel == 1 ? ">" : "") + "Aim laser\t" + (opt.laser ? "ON" : "OFF"),
                    std::string(menu_sel == 2 ? ">" : "") + "View distance\t" + view_names[opt.view],
                    std::string(menu_sel == 3 ? ">" : "") + "Maximum height\t" + ceiling_names[opt.ceiling],
                    std::string(menu_sel == 4 ? ">" : "") + "Cheat Mode\t" + (opt.level_select ? "ON" : "OFF"),
                    "Stick: choose / adjust     A: change     B: close"};
                menu_panel.render(lines, 1024, 640);
            }
        }
        // Recenter: the direction the head faces now becomes the carpet's forward
        // the carpet's forward in LOCAL: its heading in the game placed in the world's frame
        float carpet = mc::game_heading();
        if (!world_init) { world_yaw = -carpet; prev_heading = carpet; world_init = true; }
        if (recenter_now) world_yaw = head_yaw - carpet;  // look ahead = carpet ahead (right stick held)
        yaw_ref = carpet + world_yaw;
        prev_recenter = recenter_state;
        float view_yaw = head_yaw - yaw_ref;
        while (view_yaw > 3.14159265f) view_yaw -= 6.2831853f;
        while (view_yaw < -3.14159265f) view_yaw += 6.2831853f;
        // The game draws what the head looks at: carpet heading + head yaw, head pitch, level horizon.
        mc::set_view(view_yaw, head_pitch);
        // Spells go where the casting hand points (right trigger = circle, left trigger = square)
        locate_hands(sess, space, fs.predictedDisplayTime, hands);
        if ((buttons & ~prev_buttons) & PAD_CIR) aim_hand = 1;
        if ((buttons & ~prev_buttons) & PAD_SQR) aim_hand = 0;
        prev_buttons = buttons;
        g_left_pitch = NAN;
        if (hands[0].valid) g_left_pitch = asinf(std::max(-1.0f, std::min(1.0f, -hands[0].aim.m[1][2])));
        // While the spell panel is in use the left hand reaches for it, not for the carpet: its pitch is ignored,
        // and after closing only counts again once the hand is back near level (else the carpet would keep diving
        // into the ground and the stick would seem dead).
        static bool pitch_held = false;
        // aiming the left hand's spell is not steering: its trigger (and half a second after) freezes the pitch
        static auto left_cast = clk::now() - std::chrono::seconds(10);
        if (hands[0].trigger > 0.3f) left_cast = clk::now();
        bool casting = clk::now() - left_cast < std::chrono::milliseconds(500);
        // (the hand only steers while the stick pushes forward, so after the panel / a cast it counts again at once:
        // waiting for it to come back level made climbing seem dead at times)
        pitch_held = panel_open || casting;
        g_left_pitch_raw = g_left_pitch;
        if (pitch_held) g_left_pitch = 0;
        // hand animation: a launch opens the hand that cast it (fast), then it relaxes back
        if (mc::hand_launches() != prev_launches) {
            prev_launches = mc::hand_launches();
            opened_at[aim_hand] = clk::now();
        }
        for (int h = 0; h < 2; h++) {
            float t = std::chrono::duration<float>(clk::now() - opened_at[h]).count();
            hands[h].open = t < 0.06f ? t / 0.06f : t < 0.2f ? 1.0f : t < 0.55f ? 1.0f - (t - 0.2f) / 0.35f : 0.0f;
        }
        // palm aim (experimental): the stored grip-space direction, mirrored across X for the left hand
        if (have_palm_dir && !calib_mode)
            for (int h = 0; h < 2; h++) {
                if (!hands[h].valid) continue;
                float d[3] = {h ? palm_dir[0] : -palm_dir[0], palm_dir[1], palm_dir[2]};
                // frame with -Z along d, origin 6 cm along it from the grip (out of the palm)
                float z[3] = {-d[0], -d[1], -d[2]}, up[3] = {0, 1, 0};
                if (fabsf(z[1]) > 0.95f) up[1] = 0, up[2] = 1;
                float x[3] = {up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]};
                float xl = sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                for (float &c : x) c /= xl;
                float y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
                Mat4 m = identity();
                for (int r = 0; r < 3; r++) { m.m[r][0] = x[r]; m.m[r][1] = y[r]; m.m[r][2] = z[r]; m.m[r][3] = d[r] * 0.06f; }
                hands[h].aim = mul(hands[h].grip, m);
            }
        if (calib_mode && hands[1].valid) {
            // the laser: from the right hand, straight ahead where the head looked when calibration began, level
            if (!calib_dir_set) {
                calib_dir[0] = sinf(head_yaw); calib_dir[1] = 0; calib_dir[2] = -cosf(head_yaw);
                calib_dir_set = true;
            }
            Mat4 m = identity();
            float z[3] = {-calib_dir[0], 0, -calib_dir[2]}, y[3] = {0, 1, 0};
            float x[3] = {y[1] * z[2], 0, -y[1] * z[0]};
            for (int r = 0; r < 3; r++) { m.m[r][0] = x[r]; m.m[r][1] = y[r]; m.m[r][2] = z[r]; m.m[r][3] = hands[1].grip.m[r][3]; }
            hands[1].aim = m;
            aim_hand = 1;
            if ((buttons & ~prev_calib_buttons) & PAD_CIR) {
                // the laser's direction in the right grip's frame (transpose of its rotation)
                const Mat4 &g = hands[1].grip;
                for (int c = 0; c < 3; c++)
                    palm_dir[c] = g.m[0][c] * calib_dir[0] + g.m[1][c] * calib_dir[1] + g.m[2][c] * calib_dir[2];
                if (FILE *pf = fopen("palm_aim.txt", "w")) {
                    fprintf(pf, "%f %f %f\n", palm_dir[0], palm_dir[1], palm_dir[2]);
                    fclose(pf);
                }
                logf("palm aim calibrated: %.3f %.3f %.3f (grip space, right hand)", palm_dir[0], palm_dir[1], palm_dir[2]);
                have_palm_dir = true;
                calib_mode = false;
            }
        }
        prev_calib_buttons = buttons;
        bool in_flight = emu_frames - last_render_emu < 25;
        // X (left controller) opens the spell panel on the left, within easy reach of the left hand; A (right
        // controller, unused in flight) opens it on the right. Either button closes it.
        u16 panel_press = in_flight ? (u16)((buttons & ~prev_l1) & (PAD_L1 | PAD_X)) : (u16)((buttons & ~prev_l1) & PAD_L1);
        if (g_pause_menu || g_vr_menu_open) panel_press = 0;  // X is the VR options' key in the pause menu
        if (panel_press) {
            if (!panel_open && in_flight) {
                // 35 cm ahead of the eyes, 32 cm lower and 20 cm to that hand's side, turned a little towards the
                // middle and tilted back like a lectern
                float side = (panel_press & PAD_X) ? 1.0f : -1.0f;
                int ch = (panel_press & PAD_X) ? 1 : 0;  // the hand whose button called it
                float io[3], idir[3];
                bool have_finger = hands[ch].valid && vrglove::index_ray(ch, hands[ch], io, idir);
                if (!have_finger && hands[ch].valid) {
                    // no glove model: the controller's pointing direction instead
                    const Mat4 &a = hands[ch].aim;
                    for (int c = 0; c < 3; c++) { io[c] = a.m[c][3]; idir[c] = -a.m[c][2]; }
                    have_finger = true;
                }
                if (have_finger) {
                    // perpendicular to where that hand's index finger points: 15 cm beyond the fingertip, facing it
                    // (kept upright, tilt limited so it stays readable)
                    float dx = idir[0], dy = idir[1], dz = idir[2];
                    float ayaw = atan2f(dx, -dz);
                    float apitch = std::max(-1.2f, std::min(0.4f, asinf(std::max(-1.0f, std::min(1.0f, dy)))));
                    float cp = cosf(apitch), sp = sinf(apitch);
                    float ox = io[0] + sinf(ayaw) * cp * 0.15f, oy = io[1] + sp * 0.15f,
                          oz = io[2] - cosf(ayaw) * cp * 0.15f;
                    panel_pose = mul(mat_translate(ox, oy, oz), mul(mat_rot_y(-ayaw), mat_rot_x(apitch)));
                } else {
                    float hx = head_mat.m[0][3], hy = head_mat.m[1][3], hz = head_mat.m[2][3];
                    float fx = sinf(head_yaw), fz = -cosf(head_yaw), rx = cosf(head_yaw), rz = sinf(head_yaw);
                    panel_pose = mul(mat_translate(hx + fx * 0.35f + rx * side * 0.2f, hy - 0.32f, hz + fz * 0.35f + rz * side * 0.2f),
                                     mul(mat_rot_y(-head_yaw - side * 0.3f), mat_rot_x(-0.75f)));
                }
                panel_open = true;
                panel_touch[0] = panel_touch[1] = true;  // no touch until a finger has been outside once
            } else {
                panel_open = false;
            }
        }
        prev_l1 = buttons;
        if (!in_flight) panel_open = false;
        g_panel_open = panel_open;
        if (panel_open) {
            Mat4 inv = mat_rigid_inverse(panel_pose);
            for (int h = 0; h < 2; h++) {
                if (!hands[h].valid) continue;
                // index fingertip of the hand as drawn, pointing (the hand points by itself near the panel)
                vrhands::HandState pointing = hands[h];
                pointing.point = true;
                pointing.squeeze = 1;
                pointing.open = 0;
                float p[3];
                if (!vrglove::index_tip(h, pointing, p)) {
                    float side = h ? 1.0f : -1.0f, tx = side * 0.036f, ty = -0.095f, tz = -0.023f;
                    const Mat4 &g = hands[h].grip;
                    for (int c = 0; c < 3; c++) p[c] = g.m[c][0] * tx + g.m[c][1] * ty + g.m[c][2] * tz + g.m[c][3];
                }
                float l[3];
                for (int c = 0; c < 3; c++) l[c] = inv.m[c][0] * p[0] + inv.m[c][1] * p[1] + inv.m[c][2] * p[2] + inv.m[c][3];
                bool inside = fabsf(l[0]) < PANEL_W / 2 && fabsf(l[1]) < PANEL_H / 2;
                // within reach of the panel: the hand points (drawn with the index out, the others closed)
                if (fabsf(l[0]) < PANEL_W / 2 + 0.12f && fabsf(l[1]) < PANEL_H / 2 + 0.12f && l[2] < 0.2f && l[2] > -0.1f) {
                    hands[h].point = true;
                    hands[h].squeeze = 1;
                    hands[h].open = 0;
                }
                // pressed: the fingertip at the panel's face or pushed through it (up to 15 cm). A thin band round the
                // face missed quick or deep presses, and a press landing between two cells was lost: now the first
                // owned cell under the finger while it is pressed is chosen (sliding onto one also works).
                bool touching = inside && l[2] < 0.02f && l[2] > -0.15f;
                int cell = -1;
                if (inside) {
                    float sx = 8 + (l[0] / PANEL_W + 0.5f) * 304, sy = 202 + (0.5f - l[1] / PANEL_H) * 40;
                    int col = (int)floorf((sx - SPELL_BAR_X) / SPELL_CELL_W), row = (int)floorf((sy - SPELL_BAR_Y) / SPELL_CELL_H);
                    if (col >= 0 && col < 12 && row >= 0 && row < 2) cell = row * 12 + col;
                }
                if (cell >= 0 && fabsf(l[2]) < 0.12f) mc::spell_hover(cell);
                if (!touching) panel_touch[h] = false;  // released: the next press may choose
                else if (!panel_touch[h] && cell >= 0 && mc::spell_assign(cell, h)) {
                    panel_touch[h] = true;
                    panel_open = false;  // chosen: the panel goes away
                    logf("spell panel: cell %d -> %s hand", cell, h ? "right" : "left");
                }
            }
        }
        if (hands[aim_hand].valid) {
            const Mat4 &a = hands[aim_hand].aim;
            float fx = -a.m[0][2], fy = -a.m[1][2], fz = -a.m[2][2];
            float yaw = atan2f(fx, -fz) - yaw_ref;
            while (yaw > 3.14159265f) yaw -= 6.2831853f;
            while (yaw < -3.14159265f) yaw += 6.2831853f;
            mc::set_spell_aim(true, yaw, asinf(std::max(-1.0f, std::min(1.0f, fy))));
            // and start from a hand's width in front of the hand. The game camera sits at the LOCAL origin and its
            // world is turned by world_yaw (LOCAL heading = game heading + world_yaw): turn the hand back by it.
            float px = a.m[0][3] + fx * 0.1f, py = a.m[1][3] + fy * 0.1f, pz = a.m[2][3] + fz * 0.1f;
            float cw = cosf(world_yaw), sw = sinf(world_yaw);
            mc::set_spell_origin(true, px * cw + pz * sw, pz * cw - px * sw, py);
        } else {
            mc::set_spell_aim(false);
            mc::set_spell_origin(false);
        }

        // the carpet under the feet: floor height, wind (speed over the ground) and bank (turn rate)
        if (have_carpet) {
            if (stage_space) {
                XrSpaceLocation sl = {XR_TYPE_SPACE_LOCATION};
                if (XR_SUCCEEDED(xrLocateSpace(stage_space, space, fs.predictedDisplayTime, &sl)) &&
                    (sl.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT))
                    floor_y = sl.pose.position.y;
            }
            auto now = std::chrono::steady_clock::now();
            float dt = std::min(0.1f, std::chrono::duration<float>(now - carpet_clock).count());
            carpet_clock = now;
            float cx, cz, ch;
            mc::camera_world(cx, cz, ch);
            float heading = mc::game_heading();
            if (carpet_init && dt > 0) {
                float dx = (float)(int16_t)(int)(cx - prev_cx), dz = (float)(int16_t)(int)(cz - prev_cz);
                float speed = sqrtf(dx * dx + dz * dz) / scene::UNITS_PER_METER / dt;  // m/s
                carpet_wind += (std::min(1.0f, speed / 12.0f) - carpet_wind) * std::min(1.0f, dt * 2);
                float turn = wrap_pi(heading - prev_carpet_heading) / dt;  // rad/s, positive = right
                float bank = std::max(-0.1f, std::min(0.1f, -turn * 0.12f));
                carpet_bank += (bank - carpet_bank) * std::min(1.0f, dt * 3);
                // velocity in the rug's frame for the fringes (world -> camera: right = c*dx + s*dz, ahead = s*dx - c*dz;
                // the rug's +z is back); the game moves the camera only on its frames, so it is smoothed
                float c = cosf(heading), s = sinf(heading), k = 1.0f / scene::UNITS_PER_METER / dt;
                float vr = (c * dx + s * dz) * k, vf = (s * dx - c * dz) * k;
                carpet_vx += (vr - carpet_vx) * std::min(1.0f, dt * 5);
                carpet_vz += (-vf - carpet_vz) * std::min(1.0f, dt * 5);
                // turning right pulls the strands outwards = to the left
                carpet_turn += (-turn * speed * 0.1f - carpet_turn) * std::min(1.0f, dt * 5);
            }
            prev_cx = cx; prev_cz = cz; prev_carpet_heading = heading;
            carpet_init = true;
            static float carpet_time = 0;
            carpet_time += dt * opt.wave_speed;  // the waves' pace (tuning session)
            vrcarpet::update(carpet_time, carpet_wind, carpet_vx, carpet_vz, carpet_turn, dt);
            if (carpet_tune) {
                // one step per squeeze (pressed past 75%, released under 50%)
                static bool lg = false, rg = false;
                bool l = hands[0].valid && (hands[0].squeeze > 0.75f || (lg && hands[0].squeeze > 0.5f));
                bool r = hands[1].valid && (hands[1].squeeze > 0.75f || (rg && hands[1].squeeze > 0.5f));
                bool changed = false;
                if (r && !rg) opt.wave_speed = std::min(20.0f, opt.wave_speed * 1.25f), changed = true;
                if (l && !lg) opt.wave_speed = std::max(0.05f, opt.wave_speed / 1.25f), changed = true;
                lg = l, rg = r;
                // right stick up / down: higher / lower waves (one step per push); not passed on to the flight
                static int sdir = 0;
                float sy = stick_turn[1];
                int d = sy > 0.6f ? 1 : sy < -0.6f ? -1 : (fabsf(sy) < 0.3f ? 0 : sdir);
                if (d != sdir && d != 0) {
                    opt.wave_amp = d > 0 ? std::min(0.5f, opt.wave_amp * 1.25f) : std::max(0.005f, opt.wave_amp / 1.25f);
                    vrcarpet::set_wave_amp(opt.wave_amp);
                    changed = true;
                }
                sdir = d;
                stick_turn[1] = 0;
                if (changed) {
                    opt.save();
                    logf("carpet waves: speed %.3f, height %.3f m", opt.wave_speed, opt.wave_amp);
                }
                char sp[32], am[32];
                snprintf(sp, sizeof sp, "%.2f x", opt.wave_speed);
                snprintf(am, sizeof am, "%.1f cm", opt.wave_amp * 100);
                tune_panel.render({"#CARPET WAVES", std::string("Speed\t") + sp, std::string("Height (edges)\t") + am,
                                   "Grips: right faster / left slower", "Right stick: up higher / down lower",
                                   "(saved at once)"}, 768, 448);
                // below the view, ahead of the head
                float hx = head_mat.m[0][3], hy = head_mat.m[1][3], hz = head_mat.m[2][3];
                tune_pose = mul(mat_translate(hx + sinf(head_yaw) * 1.1f, hy - 0.45f, hz - cosf(head_yaw) * 1.1f),
                                mat_rot_y(-head_yaw));
            }
        }

        // Emulation runs at the PAL 50Hz cadence, decoupled from the headset refresh.
        double elapsed = std::chrono::duration<double>(clk::now() - t0).count();
        u64 due = (u64)(elapsed * FRAME_HZ);
        if (due > emu_frames + 4) emu_frames = due - 4;
        bool ran = false;
        if (g_vr_menu_open) emu_frames = due;  // the VR options panel is up: the game waits (no catching up after)
        while (emu_frames < due) {
            bool flying = emu_frames - last_render_emu < 25;  // the 3D view was drawn within half a second
            // The pause menu (Start: "continue" / "quit") is drawn over the still running 3D view, so it looked
            // like flight and the stick sent flight keys (back = cross = confirm). Start in flight switches the
            // controls to the menu ones (sticks = D-pad, A = cross, B = triangle) until Start again or a choice
            // (A); the view stopping (quit) ends it too.
            {
                bool &pause_menu = g_pause_menu;
                static int menu_leaving = 0;  // frames the menu controls stay on after A, so the game gets it
                static u16 prev_menu_buttons = 0;
                u16 pressed = (u16)(buttons & ~prev_menu_buttons);
                prev_menu_buttons = buttons;
                if (g_vr_menu_open) pressed = 0;  // the VR options panel takes the buttons
                if (!flying) pause_menu = false, menu_leaving = 0;
                else if (pressed & PAD_START) pause_menu = !pause_menu;
                else if (pause_menu && (pressed & PAD_X)) pause_menu = false, menu_leaving = 15;  // A: the choice
                if (menu_leaving > 0) menu_leaving--;
                if (pause_menu || menu_leaving > 0) flying = false;
            }
            // in flight A / B (cross / triangle) would fly backwards / forwards: only the left stick does that
            u16 b = flying ? (u16)(buttons & ~(PAD_FORWARD | PAD_BACK)) : buttons;
            // In flight X opens the touch panel. The game's spell bar (which the panel shows) is toggled by an L1
            // press: tap L1 whenever the bar's state differs from the panel's, then give the game time to react.
            // In flight B (unused there: it would be Triangle = forward) = L1 + R1 together: the game's "lower castle"
            // (it does not toggle the spell bar). In menus B stays Triangle.
            bool castle = flying && (buttons & PAD_TRI);
            if (carpet_tune) b = (u16)(b & ~PAD_R1);  // the right grip sets the waves' pace here
            if (flying) {
                static int l1_tap = 0, l1_wait = 0;
                b = (u16)(b & ~PAD_L1);
                if (castle) { b |= PAD_L1 | PAD_R1; l1_tap = 0; l1_wait = 15; }
                else if (l1_tap > 0) { b |= PAD_L1; l1_tap--; }
                else if (l1_wait > 0) l1_wait--;
                else if (mc::spell_bar_open() != panel_open) { l1_tap = 5; l1_wait = 15; }
            }
            g_pad_buttons = b | flight_pad(view_yaw, flying) | frontend_poll_xinput();
            if (g_vr_menu_open || g_menu_swallow > 0) g_pad_buttons = 0;  // the game waits while the VR options are up
            if (g_menu_swallow > 0) g_menu_swallow--;
            if (opt.level_select) write8(LEVEL_SELECT_FLAG, 1);  // as if the cheat had been entered
            cpu_run_frame();
            emu_frames++;
            // sound watch (effects once went silent in level 3 with the music still on): SPU state in the log every
            // minute, and the voices in detail when no sound effect has started for 20 s during flight
            {
                mc::sound_check();
                static u64 last_kon = 0, quiet_since = 0;
                if (g_spu_kon != last_kon) { last_kon = g_spu_kon; quiet_since = emu_frames; }
                if (emu_frames % 3000 == 0) {
                    char sb[256];
                    spu_stats(sb, sizeof sb);
                    logf("spu: %s | game: %s", sb, mc::sound_state());
                }
                if (flying && emu_frames - quiet_since == 1000) {
                    logf("spu: no sound effect started for 20 s while flying | game: %s", mc::sound_state());
                    spu_dump_voices();
                }
            }
            if (mc::render_count() != last_render) {
                last_render = mc::render_count();
                last_render_emu = emu_frames;
            }
            ran = true;
        }
        {
            // a stick turn rotates the world around the player (it keeps its LOCAL forward); any other turn of the
            // carpet (towards the head, or by the game itself) leaves the world where it is
            float carpet_now = mc::game_heading();
            if (turning_by_stick()) world_yaw = wrap_pi(world_yaw - wrap_pi(carpet_now - prev_heading));
            prev_heading = carpet_now;
        }
        if (ran) {
            upload_game_frame();
            if (have_audio) frontend_audio_pump();
        }
        if (g_cap_done.number != last_cap) {
            last_cap = g_cap_done.number;
            last_cap_emu = emu_frames;
            is3d = scene::update(g_cap_done, gpu_vram());
            frame_yaw = g_cap_done.cam_yaw * (6.2831853f / 65536.0f);
            frame_abs_valid = g_cap_done.game_cam_valid;
            frame_abs_yaw = g_cap_done.game_cam[2] * (6.2831853f / 2048.0f);  // heading it was drawn with
            frame_pitch = g_cap_done.cam_pitch * (6.2831853f / 65536.0f);
            hud_srv = scene::render_hud(srgb);
        }
        // Menus, the map and movies are not 3D views: show the game's screen instead.
        bool show3d = is3d && emu_frames - last_cap_emu < 20 && emu_frames - last_render_emu < 25;

        std::vector<XrCompositionLayerProjectionView> pviews(nviews, {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW});
        XrCompositionLayerProjection layer = {XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        bool rendered = false;
        if (fs.shouldRender) {
            XrViewLocateInfo li = {XR_TYPE_VIEW_LOCATE_INFO};
            li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
            li.displayTime = fs.predictedDisplayTime;
            li.space = space;
            XrViewState vstate = {XR_TYPE_VIEW_STATE};
            std::vector<XrView> views(nviews, {XR_TYPE_VIEW});
            uint32_t nv;
            xrLocateViews(sess, &li, &vstate, nviews, &nv, views.data());
            if ((vstate.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) && game_srv) {
                // The captured world lives in the game camera's space; that camera looked where the head looked
                // when the frame was built (yaw from the recentered forward, pitch), so place it there in LOCAL.
                float cam_local_yaw = frame_abs_valid ? frame_abs_yaw + world_yaw : frame_yaw + yaw_ref;
                Mat4 scene_to_local = mul(mat_rot_y(-cam_local_yaw), mat_rot_x(frame_pitch));
                // HUD: the game's 2D overlay on a panel 1.3m in front of that camera, ~52 degrees wide and 7 degrees
                // below the horizon (tilted to face the eyes), so its corners (the map) are easy to look at
                const float hud_dist = 1.3f, hud_half_w = hud_dist * 0.49f, hud_down = 0.122f;  // tan(7 deg)
                Mat4 hud_model = mul(mat_translate(head_mat.m[0][3], head_mat.m[1][3], head_mat.m[2][3]),
                                     mul(scene_to_local, mul(mat_rot_x(-hud_down), mul(mat_translate(0, 0, -hud_dist),
                                                         mat_scale(hud_half_w, hud_half_w * 0.8f, 1)))));
                // Virtual screen for menus/movies: 2.4m x 1.92m (5:4), 2.2m ahead of the recentered forward
                Mat4 screen_model = mul(mat_rot_y(-yaw_ref), mul(mat_translate(0, 0, -2.2f), mat_scale(1.2f, 0.96f, 1)));
                // everything one view shows (an eye, or the desktop window), into rtv / dsv of w x h pixels
                auto draw_view = [&](ID3D11RenderTargetView *rtv, ID3D11DepthStencilView *dsv, int w, int h,
                                     const Mat4 &view_proj) {
                    // in flight, whatever the game did not draw (beyond its view) reads as distant haze
                    float clear[4] = {0.02f, 0.02f, 0.03f, 1};
                    if (show3d) {
                        // the game's own backdrop colour (it fills the screen with it before drawing the sky)
                        float bd[3] = {0.55f, 0.58f, 0.78f};
                        scene::backdrop_color(bd);
                        for (int c = 0; c < 3; c++) clear[c] = srgb ? powf(bd[c], 2.2f) : bd[c];
                    }
                    ctx->ClearRenderTargetView(rtv, clear);
                    ctx->ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);
                    ctx->OMSetRenderTargets(1, &rtv, dsv);
                    D3D11_VIEWPORT vp = {0, 0, (float)w, (float)h, 0, 1};
                    ctx->RSSetViewports(1, &vp);
                    if (show3d) {
                        scene::draw_world(mul(view_proj, scene_to_local), srgb);
                        if (have_carpet) {
                            // under the feet, on the floor, along the carpet's heading, banking in turns
                            Mat4 carpet_pose = mul(mat_translate(0, floor_y + 0.02f, 0),
                                                   mul(mat_rot_y(-yaw_ref), mat_rot_z(carpet_bank)));
                            vrcarpet::draw(view_proj, carpet_pose, srgb);
                        }
                        if (hud_srv) {
                            if (mc::spell_bar_open()) {
                                // the bar is shown on the touch panel only: crop it off the bottom of the HUD
                                const float f = 200.0f / 256.0f;
                                draw_quad_uv(mul(view_proj, mul(hud_model, mul(mat_translate(0, 1 - f, 0), mat_scale(1, f, 1)))),
                                             hud_srv, true, 0, 0, 1, f);
                            } else {
                                draw_quad(mul(view_proj, hud_model), hud_srv, true);
                            }
                        }
                    } else {
                        draw_quad(mul(view_proj, screen_model), game_srv, false);
                    }
                    if (panel_open && hud_srv)
                        draw_quad_uv(mul(view_proj, mul(panel_pose, mat_scale(PANEL_W / 2, PANEL_H / 2, 1))), hud_srv, true,
                                     8 / 320.0f, 202 / 256.0f, 312 / 320.0f, 242 / 256.0f);
                    // the VR options panel / its hint in the pause menu
                    if (carpet_tune && tune_panel.srv)
                        draw_quad(mul(view_proj, mul(tune_pose, mat_scale(0.24f, 0.14f, 1))), tune_panel.srv, false);
                    if (g_vr_menu_open && menu_panel.srv)
                        draw_quad(mul(view_proj, mul(menu_pose, mat_scale(0.4f, 0.25f, 1))), menu_panel.srv, false);
                    vrhands::draw(view_proj, hands, show3d && opt.laser ? 2 : -1, srgb);  // both hands aim
                };
                for (uint32_t e = 0; e < nviews; e++) {
                    uint32_t idx;
                    XrSwapchainImageAcquireInfo ai = {XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
                    xrAcquireSwapchainImage(eyes[e].sc, &ai, &idx);
                    XrSwapchainImageWaitInfo wi = {XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
                    wi.timeout = XR_INFINITE_DURATION;
                    xrWaitSwapchainImage(eyes[e].sc, &wi);
                    draw_view(eyes[e].imgs[idx].rtv, eyes[e].dsv, eyes[e].w, eyes[e].h,
                              mul(projection(views[e].fov, 0.03f, 400.0f), view_from_pose(views[e].pose)));
                    XrSwapchainImageReleaseInfo ri = {XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
                    xrReleaseSwapchainImage(eyes[e].sc, &ri);
                    pviews[e].pose = views[e].pose;
                    pviews[e].fov = views[e].fov;
                    pviews[e].subImage.swapchain = eyes[e].sc;
                    pviews[e].subImage.imageRect = {{0, 0}, {eyes[e].w, eyes[e].h}};
                }
                layer.space = space;
                layer.viewCount = nviews;
                layer.views = pviews.data();
                rendered = true;
                // The desktop window (for videos): its own view from the head, as wide as both eyes see together,
                // as tall as the window's 16:9 shape leaves; menus and movies fill it with the game's screen.
                if (mirror.ready() && !IsIconic(mirror.wnd)) {
                    mirror.fit(dev);
                    if (show3d) {
                        float l = 0, r = 0, mid = 0;
                        for (uint32_t e = 0; e < nviews; e++) {
                            l = std::min(l, tanf(views[e].fov.angleLeft));
                            r = std::max(r, tanf(views[e].fov.angleRight));
                            mid += (tanf(views[e].fov.angleUp) + tanf(views[e].fov.angleDown)) / (2.0f * nviews);
                        }
                        if (r - l < 0.1f) l = -1, r = 1;
                        float half = (r - l) / 2 * mirror.h / (float)mirror.w;
                        XrFovf fov = {atanf(l), atanf(r), atanf(mid + half), atanf(mid - half)};
                        draw_view(mirror.rtv, mirror.dsv, mirror.w, mirror.h,
                                  mul(projection(fov, 0.03f, 400.0f), mat_rigid_inverse(head_mat)));
                    } else {
                        float black[4] = {0, 0, 0, 1};
                        ctx->ClearRenderTargetView(mirror.rtv, black);
                        ctx->OMSetRenderTargets(1, &mirror.rtv, nullptr);
                        D3D11_VIEWPORT vp = {0, 0, (float)mirror.w, (float)mirror.h, 0, 1};
                        ctx->RSSetViewports(1, &vp);
                        float sx = 1.25f * mirror.h / mirror.w, sy = 1;  // the game's 320 x 256 picture
                        if (sx > 1) sy = 1 / sx, sx = 1;
                        draw_quad(mat_scale(sx, sy, 1), game_srv, false);
                    }
                    mirror.sc->Present(0, 0);
                }
            }
        }
        const XrCompositionLayerBaseHeader *layers[1] = {(XrCompositionLayerBaseHeader *)&layer};
        XrFrameEndInfo fe = {XR_TYPE_FRAME_END_INFO};
        fe.displayTime = fs.predictedDisplayTime;
        fe.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        fe.layerCount = rendered ? 1 : 0;
        fe.layers = layers;
        xrEndFrame(sess, &fe);
    }
    xrDestroySession(sess);
    xrDestroyInstance(inst);
    return 0;
}
