// Realistic VR hands: our own skinned hand model, made at start (build_own) with the same skeleton as the hand models
// that ship with SteamVR (resources/rendermodels/vr_glove); those can still be loaded from the player's own SteamVR
// installation and are preferred when present (nothing of them is copied into this project, and their sci-fi
// glove textures are not used); PSXVR_OWN_HANDS=1 forces our own model. (From the Medal of Honor VR port.) Here the hand is bare skin with the wizard's robe
// sleeve (blue, gold trim at the wrist) round the wrist and forearm, in daylight. The skeleton (wrist + 5 fingers, 3 phalanges each) is posed every frame from the
// controller (index finger <- trigger, the other fingers <- grip) and the mesh is skinned on the CPU.
#include "vr_glove.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <shlwapi.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <array>
#include <functional>
#include <map>
#include <tuple>
#include <string>
#include <vector>

#include "../core/psx.h"

#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "shlwapi.lib")

namespace vrglove {

namespace {

// ---------------------------------------------------------------- minimal JSON
struct Json {
    enum Type { NUL, NUM, STR, ARR, OBJ, BOOL } type = NUL;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json &operator[](const char *k) const {
        static Json none;
        for (auto &kv : obj)
            if (kv.first == k) return kv.second;
        return none;
    }
    const Json &operator[](int i) const {
        static Json none;
        return i >= 0 && (size_t)i < arr.size() ? arr[(size_t)i] : none;
    }
    bool has(const char *k) const {
        for (auto &kv : obj)
            if (kv.first == k) return true;
        return false;
    }
    int i(int def = 0) const { return type == NUM ? (int)num : def; }
    double d(double def = 0) const { return type == NUM ? num : def; }
};

struct JsonParser {
    const char *p, *e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    std::string string() {
        std::string s;
        p++;  // "
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                p++;
                char c = *p++;
                if (c == 'n') s += '\n';
                else if (c == 't') s += '\t';
                else if (c == 'u') { p += 4; s += '?'; }
                else s += c;
            } else {
                s += *p++;
            }
        }
        p++;
        return s;
    }
    Json value() {
        ws();
        Json j;
        if (p >= e) return j;
        if (*p == '{') {
            j.type = Json::OBJ;
            p++;
            ws();
            if (*p == '}') { p++; return j; }
            while (p < e) {
                ws();
                std::string k = string();
                ws();
                p++;  // :
                j.obj.push_back({k, value()});
                ws();
                if (*p == ',') { p++; continue; }
                p++;  // }
                break;
            }
        } else if (*p == '[') {
            j.type = Json::ARR;
            p++;
            ws();
            if (*p == ']') { p++; return j; }
            while (p < e) {
                j.arr.push_back(value());
                ws();
                if (*p == ',') { p++; continue; }
                p++;  // ]
                break;
            }
        } else if (*p == '"') {
            j.type = Json::STR;
            j.str = string();
        } else if (*p == 't' || *p == 'f') {
            j.type = Json::BOOL;
            j.num = *p == 't';
            p += *p == 't' ? 4 : 5;
        } else if (*p == 'n') {
            p += 4;
        } else {
            j.type = Json::NUM;
            char *end;
            j.num = strtod(p, &end);
            p = end;
        }
        return j;
    }
};

// ---------------------------------------------------------------- glove model
struct Bone {
    std::string name;
    int parent = -1;
    float t[3], q[4];  // rest translation / rotation (local)
    int curl = -1;     // which finger drives it (0 thumb, 1 index, 2 middle, 3 ring, 4 pinky), -1 = none
    int seg = 0;       // 0 = proximal .. 2 = distal
};

struct GV {  // skinned vertex
    float p[3], n[3], t[4], uv[2];
};

struct Glove {
    bool ok = false, right = false;
    std::vector<Bone> bones;              // glTF nodes
    std::vector<int> joints;              // skin joint -> node
    std::vector<Mat4> ibm;                // inverse bind matrices
    std::vector<float> pos, nrm, tan, uv; // rest mesh
    std::vector<uint16_t> jnt;            // 4 per vertex
    std::vector<float> wgt;               // 4 per vertex
    std::vector<uint32_t> idx;
    ID3D11ShaderResourceView *color = nullptr, *normal = nullptr;
    ID3D11Buffer *vb = nullptr, *ib = nullptr;
    std::vector<GV> out;
};

ID3D11Device *dev;
ID3D11DeviceContext *ctx;
ID3D11VertexShader *vs;
ID3D11PixelShader *ps;
ID3D11InputLayout *layout;
ID3D11Buffer *cbuf;
ID3D11SamplerState *sampler;
ID3D11RasterizerState *raster;
ID3D11DepthStencilState *ds;
ID3D11BlendState *bs;
Glove glove[2];  // 0 = left, 1 = right

struct CB {
    Mat4 vp;
    uint32_t srgb, pad[3];
};

const char *src = R"(
cbuffer C : register(b0) { row_major float4x4 vp; uint srgb; uint3 pad; };
Texture2D albedo : register(t0);
Texture2D nmap : register(t1);
SamplerState smp : register(s0);
struct VI { float3 p : POSITION; float3 n : NORMAL; float4 t : TANGENT; float2 uv : TEXCOORD0; };
struct VO { float4 p : SV_Position; float3 n : NORMAL; float4 t : TANGENT; float2 uv : TEXCOORD0; };
VO vs_main(VI i) { VO o; o.p = mul(vp, float4(i.p, 1)); o.n = i.n; o.t = i.t; o.uv = i.uv; return o; }
float4 ps_main(VO i) : SV_Target {
    // material in uv.x: 0 skin, 1 sleeve, 2 cuff (interpolated between them along the sleeve's edge)
    float m = i.uv.x < 0.5 ? 0 : i.uv.x < 1.5 ? 1 : 2;  // sharp edges between the materials
    // the wizard's robe: blue cloth, a gold trim at the wrist
    float3 skin = float3(0.80, 0.56, 0.42), cloth = float3(0.17, 0.12, 0.42), cuff = float3(0.85, 0.66, 0.26);
    float3 c = m < 1 ? lerp(skin, cloth, m) : lerp(cloth, cuff, m - 1);
    float3 n = normalize(i.n);
    float3 sun = normalize(float3(0.35, 0.85, 0.4));
    float d = dot(n, sun);
    float wrap = saturate((d + 0.4) / 1.4);
    float sky = 0.5 + 0.5 * n.y;
    // daylight (Magic Carpet's skies): warm sun, blue sky light
    float3 light = float3(1.0, 0.95, 0.86) * wrap * 0.8 + lerp(float3(0.22, 0.2, 0.2), float3(0.32, 0.36, 0.46), sky);
    float skin_amt = saturate(1 - m);
    // skin lets warm light through near the shadow line; the cuff shines a little
    float3 sss = float3(0.32, 0.10, 0.05) * saturate(1 - abs(d)) * skin_amt;
    float3 h = normalize(sun + float3(0, 0.2, 1));
    float spec = pow(saturate(dot(n, h)), m > 1.5 ? 40 : 16) * (m > 1.5 ? 0.6 : 0.06 * skin_amt) * saturate(d * 4);  // gold shines
    c = c * light + c * sss + spec;
    if (srgb) c = pow(saturate(c), 2.2);
    return float4(c, 1);
}
)";

// ---------------------------------------------------------------- loading
std::string steamvr_dir() {
    // %LOCALAPPDATA%\openvr\openvrpaths.vrpath -> "runtime" : [ "C:\\...\\SteamVR" ]
    char buf[MAX_PATH];
    if (GetEnvironmentVariableA("LOCALAPPDATA", buf, MAX_PATH)) {
        std::string fn = std::string(buf) + "\\openvr\\openvrpaths.vrpath";
        if (FILE *f = fopen(fn.c_str(), "rb")) {
            std::string s;
            char tmp[4096];
            size_t n;
            while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) s.append(tmp, n);
            fclose(f);
            JsonParser jp{s.data(), s.data() + s.size()};
            Json j = jp.value();
            const Json &rt = j["runtime"];
            if (rt.type == Json::ARR && !rt.arr.empty() && rt[0].type == Json::STR) return rt[0].str;
        }
    }
    return "C:\\Program Files (x86)\\Steam\\steamapps\\common\\SteamVR";
}

ID3D11ShaderResourceView *decode_image(const uint8_t *data, size_t size, int max_side) {
    static IWICImagingFactory *wic = nullptr;
    if (!wic) {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic)))) return nullptr;
    }
    IStream *st = SHCreateMemStream(data, (UINT)size);
    if (!st) return nullptr;
    IWICBitmapDecoder *dec = nullptr;
    IWICBitmapFrameDecode *frame = nullptr;
    IWICBitmapScaler *scaler = nullptr;
    IWICFormatConverter *conv = nullptr;
    ID3D11ShaderResourceView *srv = nullptr;
    UINT w = 0, h = 0;
    if (SUCCEEDED(wic->CreateDecoderFromStream(st, nullptr, WICDecodeMetadataCacheOnDemand, &dec)) &&
        SUCCEEDED(dec->GetFrame(0, &frame)) && SUCCEEDED(frame->GetSize(&w, &h))) {
        UINT tw = w, th = h;
        while ((int)tw > max_side || (int)th > max_side) { tw /= 2; th /= 2; }
        if (SUCCEEDED(wic->CreateBitmapScaler(&scaler)) &&
            SUCCEEDED(scaler->Initialize(frame, tw, th, WICBitmapInterpolationModeFant)) &&
            SUCCEEDED(wic->CreateFormatConverter(&conv)) &&
            SUCCEEDED(conv->Initialize(scaler, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0,
                                       WICBitmapPaletteTypeCustom))) {
            std::vector<uint8_t> px((size_t)tw * th * 4);
            if (SUCCEEDED(conv->CopyPixels(nullptr, tw * 4, (UINT)px.size(), px.data()))) {
                D3D11_TEXTURE2D_DESC td = {};
                td.Width = tw;
                td.Height = th;
                td.MipLevels = 0;  // full chain, generated below
                td.ArraySize = 1;
                td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                td.SampleDesc.Count = 1;
                td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
                td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
                ID3D11Texture2D *tex = nullptr;
                if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &tex))) {
                    ctx->UpdateSubresource(tex, 0, nullptr, px.data(), tw * 4, 0);
                    dev->CreateShaderResourceView(tex, nullptr, &srv);
                    if (srv) ctx->GenerateMips(srv);
                    tex->Release();
                }
            }
        }
    }
    if (conv) conv->Release();
    if (scaler) scaler->Release();
    if (frame) frame->Release();
    if (dec) dec->Release();
    st->Release();
    return srv;
}

float side_of(const Glove &g) { return g.right ? 1.0f : -1.0f; }

bool load(Glove &g, const std::string &fn) {
    FILE *f = fopen(fn.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> d;
    fseek(f, 0, SEEK_END);
    d.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    size_t got = fread(d.data(), 1, d.size(), f);
    fclose(f);
    if (got != d.size() || d.size() < 20 || memcmp(d.data(), "glTF", 4)) return false;
    uint32_t jlen;
    memcpy(&jlen, d.data() + 12, 4);
    JsonParser jp{(const char *)d.data() + 20, (const char *)d.data() + 20 + jlen};
    Json j = jp.value();
    size_t bin = 20 + jlen + 8;
    auto view = [&](int bvi, size_t &off, size_t &stride) {
        const Json &bv = j["bufferViews"][bvi];
        off = bin + (size_t)bv["byteOffset"].i();
        stride = (size_t)bv["byteStride"].i();
    };
    // read accessor as floats (count x n), converting the integer types
    auto accessor = [&](int ai, int &n) {
        const Json &a = j["accessors"][ai];
        const std::string &type = a["type"].str;
        n = type == "SCALAR" ? 1 : type == "VEC2" ? 2 : type == "VEC3" ? 3 : type == "VEC4" ? 4 : 16;
        int ct = a["componentType"].i(), count = a["count"].i();
        size_t off, stride;
        view(a["bufferView"].i(), off, stride);
        off += (size_t)a["byteOffset"].i();
        size_t cs = ct == 5126 || ct == 5125 ? 4 : ct == 5123 || ct == 5122 ? 2 : 1;
        if (!stride) stride = cs * n;
        std::vector<double> v((size_t)count * n);
        for (int k = 0; k < count; k++)
            for (int c = 0; c < n; c++) {
                const uint8_t *s = d.data() + off + k * stride + c * cs;
                double x = 0;
                if (ct == 5126) { float fv; memcpy(&fv, s, 4); x = fv; }
                else if (ct == 5125) { uint32_t u; memcpy(&u, s, 4); x = u; }
                else if (ct == 5123) { uint16_t u; memcpy(&u, s, 2); x = u; }
                else if (ct == 5122) { int16_t u; memcpy(&u, s, 2); x = u; }
                else x = *s;
                v[(size_t)k * n + c] = x;
            }
        return v;
    };
    // nodes
    const Json &nodes = j["nodes"];
    g.bones.resize(nodes.arr.size());
    for (size_t k = 0; k < nodes.arr.size(); k++) {
        const Json &nd = nodes[k];
        Bone &b = g.bones[k];
        b.name = nd["name"].str;
        for (int c = 0; c < 3; c++) b.t[c] = (float)nd["translation"][c].d(0);
        for (int c = 0; c < 4; c++) b.q[c] = (float)nd["rotation"][c].d(c == 3 ? 1 : 0);
        if (!nd.has("rotation")) { b.q[0] = b.q[1] = b.q[2] = 0; b.q[3] = 1; }
        for (auto &ch : nd["children"].arr) g.bones[(size_t)ch.i()].parent = (int)k;
        static const char *fingers[5] = {"thumb", "index", "middle", "ring", "pinky"};
        for (int fi = 0; fi < 5; fi++) {
            std::string pre = std::string("finger_") + fingers[fi] + "_";
            if (b.name.compare(0, pre.size(), pre) == 0 && b.name.size() > pre.size() && isdigit((unsigned char)b.name[pre.size()])) {
                b.curl = fi;
                b.seg = b.name[pre.size()] - '0';
            }
        }
    }
    // skin
    const Json &skin = j["skins"][0];
    for (auto &jn : skin["joints"].arr) g.joints.push_back(jn.i());
    int n;
    std::vector<double> ibm = accessor(skin["inverseBindMatrices"].i(), n);
    for (size_t k = 0; k < g.joints.size() && (k + 1) * 16 <= ibm.size(); k++) {
        Mat4 m;
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) m.m[r][c] = (float)ibm[k * 16 + c * 4 + r];  // glTF is column-major
        g.ibm.push_back(m);
    }
    // mesh
    const Json &prim = j["meshes"][0]["primitives"][0];
    const Json &at = prim["attributes"];
    auto tofloat = [](const std::vector<double> &v) { return std::vector<float>(v.begin(), v.end()); };
    g.pos = tofloat(accessor(at["POSITION"].i(), n));
    g.nrm = tofloat(accessor(at["NORMAL"].i(), n));
    if (at.has("TANGENT")) g.tan = tofloat(accessor(at["TANGENT"].i(), n));
    g.uv = tofloat(accessor(at["TEXCOORD_0"].i(), n));
    std::vector<double> jv = accessor(at["JOINTS_0"].i(), n);
    g.jnt.assign(jv.begin(), jv.end());
    g.wgt = tofloat(accessor(at["WEIGHTS_0"].i(), n));
    // some vertices' weights add up to nearly 2: normalise, or those vertices are pulled away from the origin of the
    // space the hand is in (stretched polygons pointing one way)
    for (size_t k = 0; k + 3 < g.wgt.size(); k += 4) {
        float sum = g.wgt[k] + g.wgt[k + 1] + g.wgt[k + 2] + g.wgt[k + 3];
        if (sum > 1e-6f)
            for (int c = 0; c < 4; c++) g.wgt[k + c] /= sum;
    }
    std::vector<double> iv = accessor(prim["indices"].i(), n);
    g.idx.assign(iv.begin(), iv.end());
    size_t nv = g.pos.size() / 3;
    if (g.tan.size() != nv * 4) g.tan.assign(nv * 4, 0), [&] { for (size_t k = 0; k < nv; k++) g.tan[k * 4] = 1, g.tan[k * 4 + 3] = 1; }();
    // textures: base colour and normal map (downscaled to 1024)
    const Json &mat = j["materials"][0];
    auto image = [&](int tex) -> ID3D11ShaderResourceView * {
        const Json &img = j["images"][j["textures"][tex]["source"].i()];
        if (!img.has("bufferView")) return nullptr;
        size_t off, stride;
        view(img["bufferView"].i(), off, stride);
        return decode_image(d.data() + off, (size_t)j["bufferViews"][img["bufferView"].i()]["byteLength"].i(), 1024);
    };
    (void)mat;
    (void)image;
    // Keep only the hand itself: the model's other pieces (a strap and a tab at the wrist) and the glove's cuff
    // would cut through the sleeve and flicker. Pieces = triangles connected through shared (welded) positions.
    nv = g.pos.size() / 3;
    {
        std::map<std::tuple<long, long, long>, int> weld;
        std::vector<int> wid(nv), parent;
        for (size_t k = 0; k < nv; k++) {
            auto key = std::make_tuple(lroundf(g.pos[k * 3] * 1e5f), lroundf(g.pos[k * 3 + 1] * 1e5f), lroundf(g.pos[k * 3 + 2] * 1e5f));
            auto it = weld.find(key);
            if (it == weld.end()) { it = weld.emplace(key, (int)parent.size()).first; parent.push_back((int)parent.size()); }
            wid[k] = it->second;
        }
        std::function<int(int)> root = [&](int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
        for (size_t t = 0; t + 2 < g.idx.size(); t += 3) {
            int a = root(wid[g.idx[t]]), b = root(wid[g.idx[t + 1]]), c = root(wid[g.idx[t + 2]]);
            parent[a] = b;
            parent[root(b)] = root(c);
        }
        std::map<int, int> count;
        for (size_t t = 0; t + 2 < g.idx.size(); t += 3) count[root(wid[g.idx[t]])]++;
        int best = -1, best_n = 0;
        for (auto &kv : count) if (kv.second > best_n) best_n = kv.second, best = kv.first;
        std::vector<uint32_t> keep;
        for (size_t t = 0; t + 2 < g.idx.size(); t += 3) {
            if (root(wid[g.idx[t]]) != best) continue;
            float zmax = std::max({g.pos[g.idx[t] * 3 + 2], g.pos[g.idx[t + 1] * 3 + 2], g.pos[g.idx[t + 2] * 3 + 2]});
            if (zmax < 0.006f) continue;  // the glove's cuff: inside the sleeve
            keep.insert(keep.end(), {g.idx[t], g.idx[t + 1], g.idx[t + 2]});
        }
        g.idx.swap(keep);
    }
    for (size_t k = 0; k < nv; k++) { g.uv[k * 2] = 0; g.uv[k * 2 + 1] = 0; }  // all skin
    return true;
}

// ---------------------------------------------------------------- our own hand (no SteamVR on the PC)
// Without SteamVR's models the hand is made here: a skeleton with the same bones, names and axes as SteamVR's hand
// skeleton (so posing, the fingers closing on the guns, the fingertip and the sleeve work as with those models) and a
// smooth skin round it: the palm, the thumb and the fingers as rounded cones blended into one surface (a distance
// field, turned into triangles on a 3 mm grid), each vertex bound to the bones it lies on.
float sd_round_cone(const float p[3], const float a[3], const float b[3], float r1, float r2) {
    // distance to a cone with spherical ends (Inigo Quilez, "distance functions")
    float ba[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, pa[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    float l2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2], rr = r1 - r2, a2 = l2 - rr * rr, il2 = 1.0f / l2;
    float y = pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2], z = y - l2;
    float q[3] = {pa[0] * l2 - ba[0] * y, pa[1] * l2 - ba[1] * y, pa[2] * l2 - ba[2] * y};
    float x2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2], y2 = y * y * l2, z2 = z * z * l2;
    float k = (rr > 0 ? 1.0f : rr < 0 ? -1.0f : 0.0f) * rr * rr * x2;
    if ((z > 0 ? 1.0f : -1.0f) * a2 * z2 > k) return sqrtf(x2 + z2) * il2 - r2;
    if ((y > 0 ? 1.0f : -1.0f) * a2 * y2 < k) return sqrtf(x2 + y2) * il2 - r1;
    return (sqrtf(x2 * a2 * il2) + y * rr) * il2 - r1;
}

float smin(float a, float b, float k) {
    float h = std::max(k - fabsf(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

struct Cone { float a[3], b[3], ra, rb; };

// The right hand in the glove frame (metres): fingers +Z, thumb +Y, palm towards +X. Per finger: the metacarpal's
// base, the knuckle, the two finger joints, the fingertip bone; the axis the finger bends about.
struct FingerDef { const char *name; float j[5][3]; float bend[3]; float r[4]; };
const FingerDef finger_def[4] = {
    {"index", {{0.001f, 0.021f, 0.014f}, {-0.011f, 0.037f, 0.085f}, {0.001f, 0.038f, 0.126f}, {0.018f, 0.037f, 0.149f}, {0.035f, 0.035f, 0.165f}},
     {0.19f, 0.977f, -0.09f}, {0.0128f, 0.0115f, 0.0101f, 0.0090f}},
    {"middle", {{-0.002f, 0.007f, 0.016f}, {-0.016f, 0.009f, 0.085f}, {-0.005f, 0.009f, 0.127f}, {0.013f, 0.008f, 0.155f}, {0.032f, 0.006f, 0.172f}},
     {0.085f, 0.996f, -0.015f}, {0.0130f, 0.0120f, 0.0106f, 0.0094f}},
    {"ring", {{-0.001f, -0.007f, 0.016f}, {-0.010f, -0.013f, 0.081f}, {0.002f, -0.020f, 0.119f}, {0.018f, -0.023f, 0.142f}, {0.035f, -0.025f, 0.157f}},
     {-0.035f, 0.985f, 0.175f}, {0.0124f, 0.0115f, 0.0102f, 0.0090f}},
    {"pinky", {{0.002f, -0.019f, 0.015f}, {0.002f, -0.038f, 0.075f}, {0.008f, -0.043f, 0.103f}, {0.016f, -0.046f, 0.119f}, {0.027f, -0.046f, 0.134f}},
     {-0.24f, 0.94f, 0.24f}, {0.0115f, 0.0098f, 0.0089f, 0.0080f}},
};
// the thumb: its base (it bends a little there too), the two joints, the tip
const float thumb_j[4][3] = {{0.018f, 0.029f, 0.025f}, {0.028f, 0.054f, 0.054f}, {0.039f, 0.060f, 0.085f}, {0.050f, 0.056f, 0.113f}};
const float thumb_bend[3] = {0.937f, 0.018f, -0.348f};
const float thumb_r[4] = {0.0150f, 0.0140f, 0.0125f, 0.0110f};
// The bones run nearer the back of the fingers: the flesh (the pads) is on the palm's side. How far the middle of the
// finger is from the bone, towards the palm, at each joint (knuckle .. tip), for the fingers and for the thumb.
const float finger_off[4] = {0.0065f, 0.0050f, 0.0045f, 0.0040f};
const float thumb_off[4] = {0.0040f, 0.0040f, 0.0050f, 0.0050f};

void quat_of(const Mat4 &m, float q[4]) {
    float tr = m.m[0][0] + m.m[1][1] + m.m[2][2];
    if (tr > 0) {
        float s = sqrtf(tr + 1) * 2;
        q[3] = 0.25f * s, q[0] = (m.m[2][1] - m.m[1][2]) / s, q[1] = (m.m[0][2] - m.m[2][0]) / s, q[2] = (m.m[1][0] - m.m[0][1]) / s;
    } else if (m.m[0][0] > m.m[1][1] && m.m[0][0] > m.m[2][2]) {
        float s = sqrtf(1 + m.m[0][0] - m.m[1][1] - m.m[2][2]) * 2;
        q[3] = (m.m[2][1] - m.m[1][2]) / s, q[0] = 0.25f * s, q[1] = (m.m[0][1] + m.m[1][0]) / s, q[2] = (m.m[0][2] + m.m[2][0]) / s;
    } else if (m.m[1][1] > m.m[2][2]) {
        float s = sqrtf(1 + m.m[1][1] - m.m[0][0] - m.m[2][2]) * 2;
        q[3] = (m.m[0][2] - m.m[2][0]) / s, q[0] = (m.m[0][1] + m.m[1][0]) / s, q[1] = 0.25f * s, q[2] = (m.m[1][2] + m.m[2][1]) / s;
    } else {
        float s = sqrtf(1 + m.m[2][2] - m.m[0][0] - m.m[1][1]) * 2;
        q[3] = (m.m[1][0] - m.m[0][1]) / s, q[0] = (m.m[0][2] + m.m[2][0]) / s, q[1] = (m.m[1][2] + m.m[2][1]) / s, q[2] = 0.25f * s;
    }
}

bool build_own(Glove &g) {
    const float sx = g.right ? 1.0f : -1.0f;  // the left hand is the mirror image across X
    const char *suf = g.right ? "r" : "l";
    // ---- skeleton: bone frames in the model (right hand's coordinates; mirrored at the end)
    struct B { std::string name; int parent; float p[3]; float x[3], z[3]; int curl, seg; };
    std::vector<B> bs;
    auto frame = [](const float from[3], const float to[3], const float bend[3], float x[3], float z[3]) {
        float d[3] = {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
        float l = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int c = 0; c < 3; c++) x[c] = -d[c] / l;  // bone X points back, from the tip towards the wrist
        float dz = bend[0] * x[0] + bend[1] * x[1] + bend[2] * x[2];
        for (int c = 0; c < 3; c++) z[c] = bend[c] - dz * x[c];
        float lz = sqrtf(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
        for (int c = 0; c < 3; c++) z[c] /= lz;
    };
    bs.push_back({std::string("wrist_") + suf, -1, {0, 0, 0}, {1, 0, 0}, {0, 0, 1}, -1, 0});
    {
        int parent = 0;
        for (int s = 0; s < 4; s++) {
            B b;
            b.name = s < 3 ? "finger_thumb_" + std::to_string(s) + "_" + suf : std::string("finger_thumb_") + suf + "_end";
            b.parent = parent;
            memcpy(b.p, thumb_j[s], sizeof b.p);
            frame(thumb_j[std::min(s, 2)], thumb_j[std::min(s, 2) + 1], thumb_bend, b.x, b.z);
            b.curl = s < 3 ? 0 : -1;
            b.seg = s;
            parent = (int)bs.size();
            bs.push_back(b);
        }
    }
    for (int f = 0; f < 4; f++) {
        const FingerDef &fd = finger_def[f];
        int parent = 0;
        for (int s = 0; s < 5; s++) {
            B b;
            std::string n = std::string("finger_") + fd.name + "_";
            b.name = s == 0 ? n + "meta_" + suf : s < 4 ? n + std::to_string(s - 1) + "_" + suf : n + suf + "_end";
            b.parent = parent;
            memcpy(b.p, fd.j[s], sizeof b.p);
            frame(fd.j[std::min(s, 3)], fd.j[std::min(s, 3) + 1], fd.bend, b.x, b.z);
            b.curl = s >= 1 && s <= 3 ? f + 1 : -1;
            b.seg = s - 1;
            parent = (int)bs.size();
            bs.push_back(b);
        }
    }
    std::vector<Mat4> G(bs.size());
    for (size_t k = 0; k < bs.size(); k++) {
        B &b = bs[k];
        float x[3] = {b.x[0], b.x[1], b.x[2]}, z[3] = {b.z[0], b.z[1], b.z[2]}, p[3] = {b.p[0], b.p[1], b.p[2]};
        float y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};  // Z x X
        if (!g.right && k > 0) {  // mirror image (as SteamVR's left hand), kept a rotation: each axis mirrored and
            x[1] = -x[1], x[2] = -x[2];  // turned round (M = mirror across X: X' = -MX, Z' = -MZ, Y' = Z' x X' = -MY)
            y[1] = -y[1], y[2] = -y[2];
            z[1] = -z[1], z[2] = -z[2];
            p[0] = -p[0];
        }
        Mat4 m = mat_identity();
        for (int r = 0; r < 3; r++) m.m[r][0] = x[r], m.m[r][1] = y[r], m.m[r][2] = z[r], m.m[r][3] = p[r];
        G[k] = m;
    }
    g.bones.resize(bs.size());
    g.joints.clear();
    g.ibm.clear();
    for (size_t k = 0; k < bs.size(); k++) {
        Bone &b = g.bones[k];
        b.name = bs[k].name;
        b.parent = bs[k].parent;
        b.curl = bs[k].curl;
        b.seg = bs[k].seg;
        Mat4 local = b.parent >= 0 ? mat_mul(mat_rigid_inverse(G[(size_t)b.parent]), G[k]) : G[k];
        quat_of(local, b.q);
        for (int c = 0; c < 3; c++) b.t[c] = local.m[c][3];
        g.joints.push_back((int)k);
        g.ibm.push_back(mat_rigid_inverse(G[k]));
    }
    // ---- the skin's shapes (right hand). Group 0: the palm (moves with the wrist), 1: thumb, 2..5: the fingers.
    std::vector<Cone> palm;
    for (int f = 0; f < 4; f++) {  // the metacarpals, from the wrist to the knuckles
        const FingerDef &fd = finger_def[f];
        Cone c = {{fd.j[0][0], fd.j[0][1], fd.j[0][2] - 0.006f}, {fd.j[1][0], fd.j[1][1], fd.j[1][2]}, 0.0125f, fd.r[0] - 0.0008f};
        palm.push_back(c);
    }
    palm.push_back({{0.0f, -0.020f, 0.006f}, {0.0f, 0.020f, 0.006f}, 0.0150f, 0.0150f});       // the wrist
    palm.push_back({{0.0f, 0.0f, 0.006f}, {0.0f, 0.0f, -0.02f}, 0.016f, 0.016f});             // into the sleeve
    palm.push_back({{0.005f, -0.019f, 0.024f}, {0.003f, 0.016f, 0.050f}, 0.0115f, 0.0115f});  // the hollow's flesh
    palm.push_back({{0.006f, -0.036f, 0.068f}, {0.002f, 0.036f, 0.077f}, 0.0100f, 0.0100f}); // pads under the knuckles
    palm.push_back({{0.006f, -0.026f, 0.018f}, {0.002f, -0.032f, 0.060f}, 0.0105f, 0.0095f}); // the little finger's heel
    palm.push_back({{0.006f, 0.012f, 0.014f},                                                 // the thumb's heel
                    {thumb_j[0][0] + 0.4f * (thumb_j[1][0] - thumb_j[0][0]), thumb_j[0][1] + 0.4f * (thumb_j[1][1] - thumb_j[0][1]),
                     thumb_j[0][2] + 0.4f * (thumb_j[1][2] - thumb_j[0][2])}, 0.013f, 0.0125f});
    // the web between the thumb and the index (it was a deep notch): flesh from the thumb's base knuckle to the
    // index's knuckle, and a fuller filling under it towards the wrist
    {
        auto along = [](const float a[3], const float b[3], float t, float out[3]) {
            for (int c = 0; c < 3; c++) out[c] = a[c] + t * (b[c] - a[c]);
        };
        const FingerDef &ix = finger_def[0];
        Cone web, fill;
        along(thumb_j[0], thumb_j[1], 0.85f, web.a);
        along(ix.j[0], ix.j[1], 0.80f, web.b);
        web.ra = 0.0100f, web.rb = 0.0090f;
        along(thumb_j[0], thumb_j[1], 0.40f, fill.a);
        along(ix.j[0], ix.j[1], 0.45f, fill.b);
        fill.ra = 0.0125f, fill.rb = 0.0110f;
        palm.push_back(web);
        palm.push_back(fill);
    }
    // digit cones: [digit][segment], each bound to that segment's bone (index into bs)
    std::vector<Cone> seg[5];
    int seg_bone[5][3];
    auto tip = [](const float a[3], const float b[3], float out[3]) {  // the tip bone sits 1.5 mm inside the round end
        float d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, l = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int c = 0; c < 3; c++) out[c] = b[c] - d[c] / l * 0.0015f;
    };
    auto to_palm = [](Cone &c, const B &b, float oa, float ob) {  // the palm's side of a bone: -Y (= -(Z x X))
        float y[3] = {b.z[1] * b.x[2] - b.z[2] * b.x[1], b.z[2] * b.x[0] - b.z[0] * b.x[2], b.z[0] * b.x[1] - b.z[1] * b.x[0]};
        for (int q = 0; q < 3; q++) c.a[q] -= y[q] * oa, c.b[q] -= y[q] * ob;
    };
    for (int s = 0; s < 3; s++) {
        Cone c;
        memcpy(c.a, thumb_j[s], sizeof c.a);
        if (s < 2) memcpy(c.b, thumb_j[s + 1], sizeof c.b); else tip(thumb_j[2], thumb_j[3], c.b);
        c.ra = thumb_r[s], c.rb = thumb_r[s + 1];
        to_palm(c, bs[(size_t)(1 + s)], thumb_off[s], thumb_off[s + 1]);
        seg[0].push_back(c);
        seg_bone[0][s] = 1 + s;
    }
    for (int f = 0; f < 4; f++) {
        const FingerDef &fd = finger_def[f];
        for (int s = 0; s < 3; s++) {
            Cone c;
            memcpy(c.a, fd.j[s + 1], sizeof c.a);
            if (s < 2) memcpy(c.b, fd.j[s + 2], sizeof c.b); else tip(fd.j[3], fd.j[4], c.b);
            c.ra = fd.r[s], c.rb = fd.r[s + 1];
            to_palm(c, bs[(size_t)(5 + f * 5 + 1 + s)], finger_off[s], finger_off[s + 1]);
            seg[f + 1].push_back(c);
            seg_bone[f + 1][s] = 5 + f * 5 + 1 + s;
        }
    }
    auto cone_d = [](const Cone &c, const float p[3]) { return sd_round_cone(p, c.a, c.b, c.ra, c.rb); };
    auto palm_d = [&](const float p[3]) {
        float d = 1e9f;
        for (const Cone &c : palm) d = smin(d, cone_d(c, p), 0.016f);
        return d;
    };
    auto digit_d = [&](int i, const float p[3]) {
        float d = 1e9f;
        for (const Cone &c : seg[i]) d = smin(d, cone_d(c, p), 0.004f);
        return d;
    };
    // each digit melts into the palm (more at the thumb's web), never into its neighbours
    auto field = [&](const float p[3], int *owner) {
        float dp = palm_d(p), best = 1e9f;
        for (int i = 0; i < 5; i++) {
            float d = smin(dp, digit_d(i, p), i == 0 ? 0.016f : 0.009f);
            if (d < best) best = d, *owner = i;
        }
        return best;
    };
    // ---- surface nets on a 3 mm grid (box: the hand from just inside the sleeve to the fingertips)
    float h = 0.003f;
    if (const char *e = getenv("PSXVR_HAND_GRID")) h = (float)atof(e) / 1000;  // (testing: the grid's step, mm)
    const float o[3] = {-0.035f, -0.062f, -0.006f}, hi[3] = {0.07f, 0.086f, 0.187f};
    const int NX = (int)((hi[0] - o[0]) / h) + 2, NY = (int)((hi[1] - o[1]) / h) + 2, NZ = (int)((hi[2] - o[2]) / h) + 2;
    std::vector<float> v((size_t)NX * NY * NZ);
    auto at = [&](int i, int j, int k) -> float & { return v[((size_t)k * NY + j) * NX + i]; };
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++) {
                float p[3] = {o[0] + i * h, o[1] + j * h, o[2] + k * h};
                int own;
                at(i, j, k) = field(p, &own);
            }
    std::vector<int> cell((size_t)NX * NY * NZ, -1);
    auto cid = [&](int i, int j, int k) -> int & { return cell[((size_t)k * NY + j) * NX + i]; };
    std::vector<float> P, N;
    std::vector<int> owner;
    auto grad = [&](const float p[3], float n[3]) {
        const float e = 0.0004f;
        int own;
        for (int c = 0; c < 3; c++) {
            float a[3] = {p[0], p[1], p[2]}, b[3] = {p[0], p[1], p[2]};
            a[c] += e, b[c] -= e;
            n[c] = (field(a, &own) - field(b, &own)) / (2 * e);
        }
    };
    static const int corner[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    static const int edge[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (int k = 0; k + 1 < NZ; k++)
        for (int j = 0; j + 1 < NY; j++)
            for (int i = 0; i + 1 < NX; i++) {
                float cv[8];
                int in = 0;
                for (int c = 0; c < 8; c++) in += (cv[c] = at(i + corner[c][0], j + corner[c][1], k + corner[c][2])) < 0;
                if (in == 0 || in == 8) continue;
                float p[3] = {}, cnt = 0;
                for (auto &e : edge) {
                    float a = cv[e[0]], b = cv[e[1]];
                    if ((a < 0) == (b < 0)) continue;
                    float t = a / (a - b);
                    const int ijk[3] = {i, j, k};
                    for (int c = 0; c < 3; c++)
                        p[c] += o[c] + h * (ijk[c] + corner[e[0]][c] + t * (corner[e[1]][c] - corner[e[0]][c]));
                    cnt++;
                }
                for (int c = 0; c < 3; c++) p[c] /= cnt;
                float n[3];
                for (int it = 0; it < 3; it++) {  // onto the surface
                    int own;
                    float d = field(p, &own);
                    grad(p, n);
                    float l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                    if (l2 < 1e-6f) break;
                    for (int c = 0; c < 3; c++) p[c] -= d * n[c] / l2;
                }
                grad(p, n);
                float l = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                for (int c = 0; c < 3; c++) n[c] = l > 0 ? n[c] / l : 0;
                int own = 0;
                field(p, &own);
                cid(i, j, k) = (int)owner.size();
                P.insert(P.end(), {p[0], p[1], p[2]});
                N.insert(N.end(), {n[0], n[1], n[2]});
                owner.push_back(own);
            }
    std::vector<uint32_t> idx;
    auto quad = [&](int a, int b, int c, int d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        if (flip) std::swap(b, d);
        auto d2 = [&](int u, int w) {
            float s = 0;
            for (int q = 0; q < 3; q++) s += (P[u * 3 + q] - P[w * 3 + q]) * (P[u * 3 + q] - P[w * 3 + q]);
            return s;
        };
        if (d2(a, c) < d2(b, d)) idx.insert(idx.end(), {(uint32_t)a, (uint32_t)b, (uint32_t)c, (uint32_t)a, (uint32_t)c, (uint32_t)d});
        else idx.insert(idx.end(), {(uint32_t)a, (uint32_t)b, (uint32_t)d, (uint32_t)b, (uint32_t)c, (uint32_t)d});
    };
    for (int k = 1; k + 1 < NZ; k++)
        for (int j = 1; j + 1 < NY; j++)
            for (int i = 1; i + 1 < NX; i++) {
                bool in = at(i, j, k) < 0;
                // an edge from inside to outside along +axis: the outward side is +axis (counter-clockwise seen from it)
                if (in != (at(i + 1, j, k) < 0)) quad(cid(i, j - 1, k - 1), cid(i, j, k - 1), cid(i, j, k), cid(i, j - 1, k), !in);
                if (in != (at(i, j + 1, k) < 0)) quad(cid(i - 1, j, k - 1), cid(i - 1, j, k), cid(i, j, k), cid(i, j, k - 1), !in);
                if (in != (at(i, j, k + 1) < 0)) quad(cid(i - 1, j - 1, k), cid(i, j - 1, k), cid(i, j, k), cid(i - 1, j, k), !in);
            }
    // ---- skin weights: the palm (the wrist bone) and the bones of the digit the vertex belongs to, by how close the
    // vertex is to each one's shape (joints bend smoothly between the two bones either side)
    size_t nv = owner.size();
    g.pos.assign(nv * 3, 0), g.nrm.assign(nv * 3, 0), g.tan.assign(nv * 4, 0), g.uv.assign(nv * 2, 0);
    g.jnt.assign(nv * 4, 0), g.wgt.assign(nv * 4, 0);
    for (size_t vi = 0; vi < nv; vi++) {
        const float *p = &P[vi * 3];
        int dg = owner[vi];
        float d[4] = {palm_d(p), cone_d(seg[dg][0], p), cone_d(seg[dg][1], p), cone_d(seg[dg][2], p)};
        int bone[4] = {0, seg_bone[dg][0], seg_bone[dg][1], seg_bone[dg][2]};
        float dm = std::min({d[0], d[1], d[2], d[3]}), sum = 0, w[4];
        for (int q = 0; q < 4; q++) sum += w[q] = expf(-(d[q] - dm) / 0.003f);
        for (int q = 0; q < 4; q++) {
            g.jnt[vi * 4 + q] = (uint16_t)bone[q];
            g.wgt[vi * 4 + q] = w[q] / sum;
        }
        g.pos[vi * 3] = p[0] * sx, g.pos[vi * 3 + 1] = p[1], g.pos[vi * 3 + 2] = p[2];
        g.nrm[vi * 3] = N[vi * 3] * sx, g.nrm[vi * 3 + 1] = N[vi * 3 + 1], g.nrm[vi * 3 + 2] = N[vi * 3 + 2];
        g.tan[vi * 4] = 1, g.tan[vi * 4 + 3] = 1;
    }
    if (!g.right)  // the mirror turns the triangles inside out
        for (size_t t = 0; t + 2 < idx.size(); t += 3) std::swap(idx[t + 1], idx[t + 2]);
    g.idx.swap(idx);
    // check: the triangles face the way of the normals (counter-clockwise from outside, as SteamVR's models)
    int agree = 0;
    for (size_t t = 0; t + 2 < g.idx.size(); t += 3) {
        const float *a = &g.pos[g.idx[t] * 3], *b = &g.pos[g.idx[t + 1] * 3], *c = &g.pos[g.idx[t + 2] * 3];
        float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        float cr[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const float *n = &g.nrm[g.idx[t] * 3];
        agree += cr[0] * n[0] + cr[1] * n[1] + cr[2] * n[2] > 0 ? 1 : -1;
    }
    if (const char *fn = getenv("PSXVR_HAND_OBJ"))  // (testing: the hand at rest as a Wavefront .obj)
        if (FILE *f = fopen((std::string(fn) + "_" + suf + ".obj").c_str(), "w")) {
            for (size_t q = 0; q < nv; q++) fprintf(f, "v %f %f %f\n", g.pos[q * 3], g.pos[q * 3 + 1], g.pos[q * 3 + 2]);
            for (size_t t = 0; t + 2 < g.idx.size(); t += 3) fprintf(f, "f %u %u %u\n", g.idx[t] + 1, g.idx[t + 1] + 1, g.idx[t + 2] + 1);
            fclose(f);
        }
    psx::logf("own hand (%s): %d vertices, %d triangles, winding %d", suf, (int)nv, (int)(g.idx.size() / 3), agree);
    return nv > 0;
}

bool finish(Glove &g) {
    size_t nv = g.pos.size() / 3;
    // the sleeve: an open tube of cloth round the forearm, from the cuff towards the elbow, bound to the wrist
    {
        int wrist = 0;
        for (size_t k = 0; k < g.joints.size(); k++)
            if (g.bones[(size_t)g.joints[k]].name.compare(0, 6, "wrist_") == 0) wrist = (int)k;
        // rings: the cuff from 1.6 cm up the wrist (covering the hand's open edge) to 0.4 cm, then the sleeve
        const int S = 24, R = 9;
        static const float ring_z[R] = {0.016f, 0.004f, 0.0035f, -0.03f, -0.07f, -0.11f, -0.15f, -0.19f, -0.23f};
        uint32_t first = (uint32_t)nv;
        for (int r = 0; r < R; r++) {
            float z = ring_z[r], f = std::max(0.0f, -z) / 0.23f;
            float rx = 0.037f + f * 0.016f, ry = 0.045f + f * 0.014f;  // flatter across the palm than across
            for (int k = 0; k < S; k++) {
                float a = 6.2831853f * k / S, ca = cosf(a), sa = sinf(a);
                float px = ca * rx + (side_of(g) * 0.004f), py = sa * ry + 0.004f;
                g.pos.insert(g.pos.end(), {px, py, z});
                float nx = ca / rx, ny = sa / ry, l = sqrtf(nx * nx + ny * ny);
                g.nrm.insert(g.nrm.end(), {nx / l, ny / l, 0});
                g.tan.insert(g.tan.end(), {0, 0, 1, 1});
                g.uv.insert(g.uv.end(), {r < 2 ? 2.0f : 1.0f, 0});
                g.jnt.insert(g.jnt.end(), {(uint16_t)wrist, 0, 0, 0});
                g.wgt.insert(g.wgt.end(), {1, 0, 0, 0});
            }
        }
        for (int r = 0; r + 1 < R; r++)
            for (int k = 0; k < S; k++) {
                uint32_t a0 = first + r * S + k, a1 = first + r * S + (k + 1) % S, b0 = a0 + S, b1 = a1 + S;
                g.idx.insert(g.idx.end(), {a0, a1, b0, a1, b1, b0});
            }
        // inside of the sleeve (same rings, normals inwards, reversed faces, shadowed cloth) and a dark disk across
        // it just under the hand, so looking into the sleeve shows cloth, not the sky through the arm
        size_t outer = first, ring_n = (size_t)R * S;
        uint32_t inner = (uint32_t)(g.pos.size() / 3);
        for (size_t k = 0; k < ring_n; k++) {
            size_t v = outer + k;
            g.pos.insert(g.pos.end(), {g.pos[v * 3] * 0.97f, g.pos[v * 3 + 1] * 0.97f, g.pos[v * 3 + 2]});
            g.nrm.insert(g.nrm.end(), {-g.nrm[v * 3], -g.nrm[v * 3 + 1], 0});
            g.tan.insert(g.tan.end(), {0, 0, 1, 1});
            g.uv.insert(g.uv.end(), {k < (size_t)2 * S ? 2.0f : 1.0f, 0});
            g.jnt.insert(g.jnt.end(), {(uint16_t)wrist, 0, 0, 0});
            g.wgt.insert(g.wgt.end(), {1, 0, 0, 0});
        }
        for (int r = 0; r + 1 < R; r++)
            for (int k = 0; k < S; k++) {
                uint32_t a0 = inner + r * S + k, a1 = inner + r * S + (k + 1) % S, b0 = a0 + S, b1 = a1 + S;
                g.idx.insert(g.idx.end(), {a0, b0, a1, a1, b0, b1});
            }
        uint32_t centre = (uint32_t)(g.pos.size() / 3);
        float cz = 0.002f;
        g.pos.insert(g.pos.end(), {side_of(g) * 0.004f, 0.004f, cz});
        g.nrm.insert(g.nrm.end(), {0, 0, 1});
        g.tan.insert(g.tan.end(), {1, 0, 0, 1});
        g.uv.insert(g.uv.end(), {1.0f, 0});
        g.jnt.insert(g.jnt.end(), {(uint16_t)wrist, 0, 0, 0});
        g.wgt.insert(g.wgt.end(), {1, 0, 0, 0});
        for (int k = 0; k < S; k++) {
            float a = 6.2831853f * k / S;
            g.pos.insert(g.pos.end(), {cosf(a) * 0.036f + side_of(g) * 0.004f, sinf(a) * 0.044f + 0.004f, cz});
            g.nrm.insert(g.nrm.end(), {0, 0, 1});
            g.tan.insert(g.tan.end(), {1, 0, 0, 1});
            g.uv.insert(g.uv.end(), {1.0f, 0});
            g.jnt.insert(g.jnt.end(), {(uint16_t)wrist, 0, 0, 0});
            g.wgt.insert(g.wgt.end(), {1, 0, 0, 0});
        }
        for (int k = 0; k < S; k++) {
            uint32_t a = centre + 1 + k, b = centre + 1 + (k + 1) % S;
            g.idx.insert(g.idx.end(), {centre, a, b, centre, b, a});  // both faces
        }
        nv = g.pos.size() / 3;
    }
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = (UINT)(nv * sizeof(GV));
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    dev->CreateBuffer(&bd, nullptr, &g.vb);
    D3D11_BUFFER_DESC ibd = {};
    ibd.ByteWidth = (UINT)(g.idx.size() * 4);
    ibd.Usage = D3D11_USAGE_IMMUTABLE;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA sd = {g.idx.data()};
    dev->CreateBuffer(&ibd, &sd, &g.ib);
    g.out.resize(nv);
    return g.vb && g.ib;
}

// ---------------------------------------------------------------- posing
// The glove's own frame: fingers along +Z, thumb towards +Y, palm towards +X for the right hand (-X for the left,
// its mirror image), metres, wrist at the origin. OpenXR grip space: -Z along the handle from the little finger
// to the thumb (held naturally it points forward and up), +X to the right, +Y = Z x X; the palm faces -X (right
// hand) / +X (left). Holding a controller the handle crosses the palm diagonally: the fingers run forward along it
// and down round it, the palm faces the handle and the wrist is at the little-finger end, behind it.
Mat4 glove_to_grip(float side) {
    // glove axes in grip space
    // Both models share the axes (fingers +Z, thumb +Y); the left one is already the mirror image (palm towards -X),
    // so the same rotation serves both: glove +X -> grip -X puts the right palm towards -X and the left one towards +X.
    float F[3] = {0, -0.55f, -0.835f};               // glove +Z: fingers
    float X[3] = {-1, 0, 0};                         // glove +X
    float Y[3] = {F[1] * X[2] - F[2] * X[1], F[2] * X[0] - F[0] * X[2], F[0] * X[1] - F[1] * X[0]};  // Z x X
    Mat4 m = mat_identity();
    for (int r = 0; r < 3; r++) { m.m[r][0] = X[r]; m.m[r][1] = Y[r]; m.m[r][2] = F[r]; }
    // the handle (grip origin) passes through the hollow of the fist: 3 cm out of the palm, 7.5 cm up the hand
    float h[3] = {side * 0.032f, 0.012f, 0.075f};
    for (int r = 0; r < 3; r++) m.m[r][3] = -(m.m[r][0] * h[0] + m.m[r][1] * h[1] + m.m[r][2] * h[2]);
    return m;
}

// The fingers' curl for the hand's state (radians about each bone's local Z, which bends it towards the palm)
void base_curl(const vrhands::HandState &h, float curl[5]) {
    curl[0] = 0.15f + 0.35f * h.squeeze;             // thumb rests on top
    curl[1] = h.point ? 0.02f : 0.12f + 1.0f * h.squeeze;  // index: with the others, or pointing
    curl[2] = curl[3] = curl[4] = 0.15f + 1.15f * h.squeeze;
    if (h.pistol) {  // round the pistol's grip: three fingers closed, the thumb along the side, index on the trigger
        curl[0] = 0.5f;
        curl[1] = 0.45f + 0.45f * h.trigger;
        curl[2] = curl[3] = curl[4] = 1.25f;
    }
    // the hand flung open (HandState::open) (fingers straight, a little bent back)
    for (int f = 0; f < 5; f++) curl[f] += (-0.12f - curl[f]) * std::min(1.0f, std::max(0.0f, h.open));
}

// Global (model space) matrices of every bone for these curls
std::vector<Mat4> pose_bones_c(const Glove &g, const float curl[5]) {
    static const float seg_k[3] = {0.85f, 1.15f, 0.8f};
    std::vector<Mat4> global(g.bones.size());
    std::vector<bool> done(g.bones.size(), false);
    std::function<const Mat4 &(int)> get = [&](int k) -> const Mat4 & {
        if (done[k]) return global[k];
        const Bone &b = g.bones[k];
        Mat4 local = mat_pose(b.q[0], b.q[1], b.q[2], b.q[3], b.t[0], b.t[1], b.t[2]);
        if (b.curl >= 0) {
            float a = curl[b.curl] * seg_k[std::min(b.seg, 2)];
            if (b.curl == 0 && b.seg == 0) a *= 0.4f;  // thumb base: little
            local = mat_mul(local, mat_rot_z(a));
        }
        global[k] = b.parent >= 0 ? mat_mul(get(b.parent), local) : local;
        done[k] = true;
        return global[k];
    };
    for (size_t k = 0; k < g.bones.size(); k++) get((int)k);
    return global;
}

std::vector<Mat4> pose_bones(const Glove &g, const vrhands::HandState &h) {
    float curl[5];
    base_curl(h, curl);
    return pose_bones_c(g, curl);
}

// ---------------------------------------------------------------- fingers on the held gun
// Closing at a fixed angle the fingers went into the thicker grips (the Thompson's, the Garand's wrist, the bazooka's)
// and through a fore-end held with the other hand. Each finger now closes only until it touches the gun's surface: its
// joints and fingertip (and the midpoints between them) are spheres of the finger's thickness, tried against the
// model's triangles near the hand (in the gun's frame) while the curl grows in small steps from open, then refined.
// Points touching already with the hand open (the base of the fingers against the palm's side of a grip) are left out.
float pt_tri_d2(const float p[3], const float *a, const float *b, const float *c) {
    // closest point on a triangle (Ericson, Real-Time Collision Detection 5.1.5)
    float ab[3], ac[3], ap[3], q[3];
    for (int i = 0; i < 3; i++) ab[i] = b[i] - a[i], ac[i] = c[i] - a[i], ap[i] = p[i] - a[i];
    auto dot = [](const float *u, const float *v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; };
    auto d2 = [&](const float *x) {
        float dx = p[0] - x[0], dy = p[1] - x[1], dz = p[2] - x[2];
        return dx * dx + dy * dy + dz * dz;
    };
    float d1 = dot(ab, ap), d2v = dot(ac, ap);
    if (d1 <= 0 && d2v <= 0) return d2(a);
    float bp[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return d2(b);
    float vc = d1 * d4 - d3 * d2v;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        float v = d1 / (d1 - d3);
        for (int i = 0; i < 3; i++) q[i] = a[i] + v * ab[i];
        return d2(q);
    }
    float cp[3] = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return d2(c);
    float vb = d5 * d2v - d1 * d6;
    if (vb <= 0 && d2v >= 0 && d6 <= 0) {
        float w = d2v / (d2v - d6);
        for (int i = 0; i < 3; i++) q[i] = a[i] + w * ac[i];
        return d2(q);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        for (int i = 0; i < 3; i++) q[i] = b[i] + w * (c[i] - b[i]);
        return d2(q);
    }
    float den = 1.0f / (va + vb + vc), v = vb * den, w = vc * den;
    for (int i = 0; i < 3; i++) q[i] = a[i] + ab[i] * v + ac[i] * w;
    return d2(q);
}

void fit_fingers(const Glove &g, const vrhands::HandState &h, float side, const Mat4 &gun, const vrhands::PistolModel *pm,
                 float curl[5]) {
    // (off: the user preferred the fixed closing - PSXVR_FINGER_FIT=1 to try it)
    static const bool off = getenv("PSXVR_FINGER_FIT") == nullptr;
    if (off || !pm || !pm->mesh || pm->nverts < 3) return;
    static const bool tlog = getenv("PSXVR_FITLOG") != nullptr;
    LARGE_INTEGER t0, t1, fq;
    QueryPerformanceCounter(&t0);
    struct Done {
        bool log; LARGE_INTEGER &t0, &t1, &fq; const float *curl;
        ~Done() {
            if (!log) return;
            QueryPerformanceCounter(&t1), QueryPerformanceFrequency(&fq);
            psx::logf("finger fit: %.3f ms, curls %.2f %.2f %.2f %.2f %.2f", (t1.QuadPart - t0.QuadPart) * 1000.0 / fq.QuadPart,
                      curl[0], curl[1], curl[2], curl[3], curl[4]);
        }
    } done_log{tlog, t0, t1, fq, curl};
    // glove model space -> the gun's frame
    Mat4 rel = mat_mul(mat_rigid_inverse(gun), mat_mul(h.grip, glove_to_grip(side)));
    // the last result of this hand: kept while the hand has not moved on the gun (1 mm, ~0.6 degrees) and the wanted
    // curls are the same (the hand at the grip stays put: fitted once, not every frame)
    struct Last { const vrhands::PistolModel *pm = nullptr; Mat4 rel; float in[5], out[5]; };
    static Last last[2];
    Last &L = last[side > 0 ? 1 : 0];
    if (L.pm == pm) {
        bool same = true;
        for (int r = 0; r < 3 && same; r++)
            for (int c2 = 0; c2 < 4 && same; c2++) same = fabsf(L.rel.m[r][c2] - rel.m[r][c2]) < (c2 == 3 ? 0.001f : 0.01f);
        for (int f = 0; f < 5 && same; f++) same = fabsf(L.in[f] - curl[f]) < 0.01f;
        if (same) {
            memcpy(curl, L.out, sizeof L.out);
            return;
        }
    }
    L.pm = pm, L.rel = rel;
    memcpy(L.in, curl, sizeof L.in);
    struct Store { Last &L; float *curl; ~Store() { memcpy(L.out, curl, sizeof L.out); } } store{L, curl};
    // the model's triangles, each with a sphere round it (made once per model), and those within 20 cm of the wrist
    struct Tri { float v[9], c[3], r; };
    static const vrhands::PistolModel *tris_of = nullptr;
    static std::vector<Tri> all;
    if (tris_of != pm) {
        tris_of = pm;
        all.clear();
        for (int i = 0; i + 2 < pm->nverts; i += 3) {
            Tri t;
            for (int k = 0; k < 3; k++)
                for (int r = 0; r < 3; r++) t.v[k * 3 + r] = pm->mesh[8 * (i + k) + r];
            for (int r = 0; r < 3; r++) t.c[r] = (t.v[r] + t.v[3 + r] + t.v[6 + r]) / 3;
            t.r = 0;
            for (int k = 0; k < 3; k++) {
                float dx = t.v[k * 3] - t.c[0], dy = t.v[k * 3 + 1] - t.c[1], dz = t.v[k * 3 + 2] - t.c[2];
                t.r = std::max(t.r, sqrtf(dx * dx + dy * dy + dz * dz));
            }
            all.push_back(t);
        }
    }
    static std::vector<const Tri *> gun_tris;
    gun_tris.clear();
    float wx = rel.m[0][3], wy = rel.m[1][3], wz = rel.m[2][3];
    for (const Tri &t : all) {
        float dx = t.c[0] - wx, dy = t.c[1] - wy, dz = t.c[2] - wz, lim = 0.20f + t.r;
        if (dx * dx + dy * dy + dz * dz < lim * lim) gun_tris.push_back(&t);
    }
    if (gun_tris.empty()) return;
    // each finger's segments: a bone it drives and that bone's child
    static std::map<const Glove *, std::vector<std::pair<int, int>>> segs_of;
    auto &segs = segs_of[&g];
    if (segs.empty())
        for (size_t k = 0; k < g.bones.size(); k++) {
            if (g.bones[k].curl < 0) continue;
            for (size_t c = 0; c < g.bones.size(); c++)
                if (g.bones[c].parent == (int)k) { segs.push_back({(int)k, (int)c}); break; }
        }
    static const float rad[5] = {0.0090f, 0.0078f, 0.0080f, 0.0076f, 0.0068f};
    auto points = [&](const std::vector<Mat4> &G, int f, std::vector<std::array<float, 3>> &out) {
        out.clear();
        for (auto &sg : segs) {
            if (g.bones[sg.first].curl != f) continue;
            const Mat4 &A = G[sg.first], &B = G[sg.second];
            for (float t : {0.0f, 0.5f, 1.0f}) {
                if (t == 0 && g.bones[sg.first].seg == 0) continue;  // the knuckle does not move with the curl
                float l[3] = {A.m[0][3] + (B.m[0][3] - A.m[0][3]) * t, A.m[1][3] + (B.m[1][3] - A.m[1][3]) * t,
                              A.m[2][3] + (B.m[2][3] - A.m[2][3]) * t};
                std::array<float, 3> q;
                for (int r = 0; r < 3; r++) q[r] = rel.m[r][0] * l[0] + rel.m[r][1] * l[1] + rel.m[r][2] * l[2] + rel.m[r][3];
                out.push_back(q);
            }
        }
    };
    auto touching = [&](const std::array<float, 3> &q, float r) {
        float r2 = r * r;
        for (const Tri *t : gun_tris) {
            float dx = q[0] - t->c[0], dy = q[1] - t->c[1], dz = q[2] - t->c[2], lim = t->r + r;
            if (dx * dx + dy * dy + dz * dz >= lim * lim) continue;  // too far for any point of it
            if (pt_tri_d2(q.data(), t->v, t->v + 3, t->v + 6) < r2) return true;
        }
        return false;
    };
    std::vector<std::array<float, 3>> pts;
    for (int f = 0; f < 5; f++) {
        float target = curl[f], lo = std::min(target, f == 0 ? 0.10f : 0.15f);
        if (target <= lo + 0.01f) continue;
        float c[5];
        memcpy(c, curl, sizeof c);
        c[f] = lo;
        points(pose_bones_c(g, c), f, pts);
        std::vector<bool> skip(pts.size());
        for (size_t i = 0; i < pts.size(); i++) skip[i] = touching(pts[i], rad[f]);
        auto hits = [&](float a) {
            c[f] = a;
            points(pose_bones_c(g, c), f, pts);
            for (size_t i = 0; i < pts.size() && i < skip.size(); i++)
                if (!skip[i] && touching(pts[i], rad[f])) return true;
            return false;
        };
        float ok = lo;
        bool stopped = false;
        for (float a = lo + 0.06f; ; a += 0.06f) {
            float t = std::min(a, target);
            if (hits(t)) {  // between ok and t: three halvings
                float bad = t;
                for (int k = 0; k < 3; k++) {
                    float m = (ok + bad) / 2;
                    if (hits(m)) bad = m; else ok = m;
                }
                stopped = true;
                break;
            }
            ok = t;
            if (t >= target) break;
        }
        curl[f] = stopped ? ok : target;
    }
}

void pose_and_skin(Glove &g, const vrhands::HandState &h, float side, const Mat4 *gun, const vrhands::PistolModel *pm) {
    float curl[5];
    base_curl(h, curl);
    if (gun) fit_fingers(g, h, side, *gun, pm, curl);
    std::vector<Mat4> global = pose_bones_c(g, curl);
    auto get = [&](int k) -> const Mat4 & { return global[k]; };
    Mat4 world = mat_mul(h.grip, glove_to_grip(side));
    std::vector<Mat4> jm(g.joints.size());
    for (size_t k = 0; k < g.joints.size() && k < g.ibm.size(); k++) jm[k] = mat_mul(world, mat_mul(get(g.joints[k]), g.ibm[k]));
    size_t nv = g.pos.size() / 3;
    for (size_t v = 0; v < nv; v++) {
        float M[3][4] = {};
        for (int i = 0; i < 4; i++) {
            float w = g.wgt[v * 4 + i];
            if (w <= 0) continue;
            const Mat4 &J = jm[std::min<size_t>(g.jnt[v * 4 + i], jm.size() - 1)];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 4; c++) M[r][c] += w * J.m[r][c];
        }
        GV &o = g.out[v];
        const float *p = &g.pos[v * 3], *n = &g.nrm[v * 3], *t = &g.tan[v * 4];
        for (int r = 0; r < 3; r++) {
            o.p[r] = M[r][0] * p[0] + M[r][1] * p[1] + M[r][2] * p[2] + M[r][3];
            o.n[r] = M[r][0] * n[0] + M[r][1] * n[1] + M[r][2] * n[2];
            o.t[r] = M[r][0] * t[0] + M[r][1] * t[1] + M[r][2] * t[2];
        }
        o.t[3] = t[3];
        o.uv[0] = g.uv[v * 2];
        o.uv[1] = g.uv[v * 2 + 1];
    }
}

}  // namespace

bool init(ID3D11Device *d, ID3D11DeviceContext *c) {
    dev = d;
    ctx = c;
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    if (FAILED(D3DCompile(src, strlen(src), "glove", nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vsb, &err)) ||
        FAILED(D3DCompile(src, strlen(src), "glove", nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &psb, &err))) {
        if (err) psx::logf("glove shader: %s", (const char *)err->GetBufferPointer());
        return false;
    }
    dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
    dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);
    D3D11_INPUT_ELEMENT_DESC el[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TANGENT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 40, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    dev->CreateInputLayout(el, 4, vsb->GetBufferPointer(), vsb->GetBufferSize(), &layout);
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(CB);
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    dev->CreateBuffer(&bd, nullptr, &cbuf);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_ANISOTROPIC;
    sd.MaxAnisotropy = 8;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    dev->CreateSamplerState(&sd, &sampler);
    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_BACK;  // the model has layered shells (pads over the knuckles): hide their insides
    rd.FrontCounterClockwise = TRUE;  // glTF winding
    rd.DepthClipEnable = TRUE;
    dev->CreateRasterizerState(&rd, &raster);
    D3D11_DEPTH_STENCIL_DESC dd = {};
    dd.DepthEnable = TRUE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    dev->CreateDepthStencilState(&dd, &ds);
    D3D11_BLEND_DESC bld = {};
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev->CreateBlendState(&bld, &bs);
    std::string dir = steamvr_dir() + "\\resources\\rendermodels\\vr_glove\\";
    glove[1].right = true;
    // SteamVR's hand models when the player's SteamVR has them; our own model otherwise (no SteamVR, other runtimes).
    // PSXVR_OWN_HANDS=1 forces our own model.
    static const bool own = getenv("PSXVR_OWN_HANDS") != nullptr;
    bool steam = !own && load(glove[0], dir + "vr_glove_left_model.glb") && load(glove[1], dir + "vr_glove_right_model.glb");
    if (!steam) {
        glove[0] = Glove();
        glove[1] = Glove();
        glove[1].right = true;
    }
    bool ok = steam || (build_own(glove[0]) && build_own(glove[1]));
    ok = ok && finish(glove[0]) && finish(glove[1]);
    glove[0].ok = glove[1].ok = ok;
    psx::logf("VR hands: %s (%s)", steam ? "SteamVR's models" : ok ? "own model" : "simple hands", dir.c_str());
    return ok;
}

bool ready() { return glove[0].ok && glove[1].ok; }

bool index_tip(int hand, const vrhands::HandState &h, float out[3]) {
    if (!ready() || hand < 0 || hand > 1 || !h.valid) return false;
    const Glove &g = glove[hand];
    int tip = -1;
    for (size_t k = 0; k < g.bones.size(); k++)
        if (g.bones[k].name.find("finger_index_") == 0 && g.bones[k].name.find("_end") != std::string::npos) tip = (int)k;
    if (tip < 0) return false;
    std::vector<Mat4> global = pose_bones(g, h);
    Mat4 m = mat_mul(mat_mul(h.grip, glove_to_grip(hand ? 1.0f : -1.0f)), global[(size_t)tip]);
    // the end bone sits inside the finger pad: half a centimetre further along the finger
    float dir[3] = {m.m[0][0], m.m[1][0], m.m[2][0]};  // bone x (towards the tip is -x on the right, +x on the left)
    float sgn = hand ? -1.0f : 1.0f;
    for (int c = 0; c < 3; c++) out[c] = m.m[c][3] + dir[c] * sgn * 0.005f;
    return true;
}

bool index_ray(int hand, const vrhands::HandState &h, float origin[3], float dir[3]) {
    if (!ready() || hand < 0 || hand > 1 || !h.valid) return false;
    const Glove &g = glove[hand];
    int base = -1;
    for (size_t k = 0; k < g.bones.size(); k++)
        if (g.bones[k].name.find("finger_index_0") == 0) base = (int)k;
    if (base < 0) return false;
    vrhands::HandState p = h;
    p.point = true;
    p.squeeze = 1;
    p.open = 0;
    float tip[3];
    if (!index_tip(hand, p, tip)) return false;
    std::vector<Mat4> global = pose_bones(g, p);
    Mat4 m = mat_mul(mat_mul(p.grip, glove_to_grip(hand ? 1.0f : -1.0f)), global[(size_t)base]);
    float len = 0;
    for (int c = 0; c < 3; c++) { dir[c] = tip[c] - m.m[c][3]; len += dir[c] * dir[c]; }
    len = sqrtf(len);
    if (len < 1e-4f) return false;
    for (int c = 0; c < 3; c++) { dir[c] /= len; origin[c] = tip[c]; }
    return true;
}

void draw(const Mat4 &view_proj, const vrhands::HandState hands[2], bool srgb) {
    if (!ready()) return;
    CB cb = {view_proj, srgb ? 1u : 0u, {0, 0, 0}};
    ctx->UpdateSubresource(cbuf, 0, nullptr, &cb, 0, 0);
    ctx->IASetInputLayout(layout);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs, nullptr, 0);
    ctx->VSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetShader(ps, nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetSamplers(0, 1, &sampler);
    ctx->RSSetState(raster);
    ctx->OMSetBlendState(bs, nullptr, 0xffffffff);
    ctx->OMSetDepthStencilState(ds, 0);
    // the gun held by a hand: both hands' fingers close on it (the other hand's on its fore-end or magazine)
    const vrhands::PistolModel *pm = vrhands::held_model();
    int gh = hands[0].valid && hands[0].pistol ? 0 : (hands[1].valid && hands[1].pistol ? 1 : -1);
    Mat4 gun = gh >= 0 ? vrhands::gun_frame(hands[gh]) : mat_identity();
    for (int h = 0; h < 2; h++) {
        if (!hands[h].valid) continue;
        Glove &g = glove[h];
        // drawn once per eye: skinned again only when the hand has changed since the last time (the other eye)
        const vrhands::HandState &hs = hands[h];
        bool fit = gh >= 0 && pm;
        struct Key { Mat4 grip, gun; float tr, sq, op; bool point, pistol, fit; const void *pm; bool set = false; };
        static Key last[2];
        Key &k = last[h];
        bool same = k.set && !memcmp(&k.grip, &hs.grip, sizeof(Mat4)) && k.tr == hs.trigger && k.sq == hs.squeeze &&
                    k.op == hs.open && k.point == hs.point && k.pistol == hs.pistol && k.fit == fit && k.pm == pm &&
                    (!fit || !memcmp(&k.gun, &gun, sizeof(Mat4)));
        if (!same) {
            k.grip = hs.grip, k.gun = gun, k.tr = hs.trigger, k.sq = hs.squeeze, k.op = hs.open, k.point = hs.point;
            k.pistol = hs.pistol, k.fit = fit, k.pm = pm, k.set = true;
            pose_and_skin(g, hs, h ? 1.0f : -1.0f, fit ? &gun : nullptr, pm);
            D3D11_MAPPED_SUBRESOURCE ms;
            if (FAILED(ctx->Map(g.vb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) { k.set = false; continue; }
            memcpy(ms.pData, g.out.data(), g.out.size() * sizeof(GV));
            ctx->Unmap(g.vb, 0);
        }
        UINT stride = sizeof(GV), off = 0;
        ctx->IASetVertexBuffers(0, 1, &g.vb, &stride, &off);
        ctx->IASetIndexBuffer(g.ib, DXGI_FORMAT_R32_UINT, 0);
        ctx->DrawIndexed((UINT)g.idx.size(), 0, 0);
    }
}

}  // namespace vrglove
